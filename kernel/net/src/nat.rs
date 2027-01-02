//! IPv4 NAT, Masquerade, and Forwarding State Machine
//!
//! Provides per-namespace IPv4 packet forwarding control and stateful Network
//! Address Translation (SNAT, Masquerade, DNAT) tightly coordinated with
//! connection tracking:
//!
//! - **PREROUTING** (`apply_prerouting_nat`):
//!   1. Checks reverse-SNAT/Masquerade table for return packets belonging to an
//!      existing outbound translated flow and rewrites `(dst_ip, dst_port)` back
//!      to the original internal endpoint.
//!   2. Otherwise evaluates DNAT rules and rewrites `(dst_ip, dst_port)` while
//!      recording a bidirectional binding for reply reverse-DNAT.
//! - **POSTROUTING** (`apply_postrouting_nat`):
//!   1. Checks reverse-DNAT table for replies from a DNAT'd target and restores
//!      `(src_ip, src_port)` to the original public destination.
//!   2. Otherwise evaluates SNAT/Masquerade rules matching `(src_ip, out_ifindex)`
//!      and rewrites `(src_ip, src_port)` (dynamically selecting `out_ip` for
//!      Masquerade and allocating a collision-free ephemeral port when needed).
//! - All IPv4, TCP, UDP (RFC 768 `0x0000 -> 0xFFFF`), and ICMP Echo checksums
//!   are recomputed in-place after every rewrite.
//! - All retained state uses `mm::AdmittedMap` / `mm::AdmittedVec` under
//!   `HeapClass::NetnsConfig`, bounded by `MAX_NAT_RULES` and `MAX_NAT_ENTRIES`,
//!   swept on timer ticks (`nat_sweep`) and drained on namespace teardown
//!   (`nat_drain_ns`).

use alloc::string::String;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use mm::{AdmittedMap, AdmittedVec, HeapClass};
use spin::RwLock;

use crate::ipv4::{compute_checksum, Ipv4Addr, Ipv4Proto, IPV4_HEADER_MIN_LEN};
use crate::route::{mask_v4_prefix, IFINDEX_LO};
use crate::tcp::{compute_tcp_checksum, verify_tcp_checksum};
use crate::udp::compute_udp_checksum;

/// Maximum NAT rules per network namespace.
pub const MAX_NAT_RULES_PER_NS: usize = 64;

/// Maximum active NAT translation bindings across all namespaces.
pub const MAX_NAT_ENTRIES: usize = 16_384;

/// Per-namespace NAT binding quota for non-root namespaces (root reserves the remainder).
pub const MAX_NAT_ENTRIES_PER_NS: usize = 4096;

/// Per-inside-source NAT binding quota (`MAX_NAT_ENTRIES / 8 = 2048`) so one
/// container or host behind a shared namespace (such as ns 0 masquerade)
/// cannot monopolize the table and evict other containers' flows.
pub const MAX_NAT_ENTRIES_PER_SRC: usize = MAX_NAT_ENTRIES / 8;

/// Aggregate cap for all non-root namespaces combined so root (`ns_id == 0`) always
/// retains at least `MAX_NAT_ENTRIES_PER_NS` dedicated NAT binding slots.
const MAX_NON_ROOT_NAT_ENTRIES: usize = MAX_NAT_ENTRIES - MAX_NAT_ENTRIES_PER_NS;

/// Maximum live namespaces tracked in the per-namespace NAT/forwarding map.
pub const MAX_NAT_NAMESPACES: usize = 256;

/// Legacy/closing idle expiry timeout (120 seconds, matches TCP TIME_WAIT).
pub const NAT_BINDING_TTL_MS: u64 = 120_000;

/// Conntrack-aligned idle timeouts per protocol and lifecycle state.
pub const NAT_TCP_UNREPLIED_TTL_MS: u64 = 60_000;
pub const NAT_TCP_SYN_RECV_TTL_MS: u64 = 60_000;
pub const NAT_TCP_ESTABLISHED_TTL_MS: u64 = 432_000_000; // 5 days
pub const NAT_TCP_CLOSING_TTL_MS: u64 = NAT_BINDING_TTL_MS;
pub const NAT_UDP_UNREPLIED_TTL_MS: u64 = 30_000;
pub const NAT_UDP_REPLIED_TTL_MS: u64 = 180_000; // 3 minutes
pub const NAT_ICMP_TTL_MS: u64 = 30_000;

const LIST_NONE: u32 = u32::MAX;

/// Intrusive eviction queue classes ordered from most to least evictable.
const CLASS_UNREPLIED: usize = 0;
const CLASS_CLOSING: usize = 1;
const CLASS_PROTECTED: usize = 2;

/// Bound lazy re-classification work per eviction so write-lock hold time is O(1).
const MAX_LAZY_RECLASSIFY: usize = 64;

/// Bound head probes when scanning queues for already-expired entries first.
const MAX_EXPIRED_HEAD_PROBES: usize = 4;

/// TCP flag bits used for NAT flow lifecycle tracking.
const TCP_FLAG_FIN: u8 = 0x01;
const TCP_FLAG_SYN: u8 = 0x02;
const TCP_FLAG_RST: u8 = 0x04;
const TCP_FLAG_ACK: u8 = 0x10;

/// Ephemeral source port range used when SNAT/Masquerade resolves collisions.
const NAT_PORT_MIN: u16 = 49152;
const NAT_PORT_MAX: u16 = 65535;

/// Errors returned by NAT configuration commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NatError {
    InvalidArgument,
    TableFull,
    NoMemory,
}

/// Configured NAT rule action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NatRule {
    /// Dynamic source NAT using the egress interface's primary IPv4 address.
    /// `out_ifindex == 0` matches any egress interface.
    Masquerade {
        src_net: Ipv4Addr,
        prefix_len: u8,
        out_ifindex: u32,
    },
    /// Static source NAT rewriting matching sources to `to_ip`.
    /// `out_ifindex == 0` matches any egress interface.
    Snat {
        src_net: Ipv4Addr,
        prefix_len: u8,
        out_ifindex: u32,
        to_ip: Ipv4Addr,
    },
    /// Destination NAT rewriting `(proto, dst_ip, dst_port)` to `(to_ip, to_port)`.
    /// `dst_port == 0` matches any port (preserving original port when `to_port == 0`).
    Dnat {
        proto: u8,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        to_ip: Ipv4Addr,
        to_port: u16,
    },
}

/// Direction of a NAT translation entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NatKind {
    Snat,
    Dnat,
}

// Match conntrack's ICMP pseudo-ports: (Echo identifier, type << 8 | code).
const ECHO_REQUEST: u16 = (crate::icmp::ICMP_TYPE_ECHO_REQUEST as u16) << 8;
const ECHO_REPLY: u16 = (crate::icmp::ICMP_TYPE_ECHO_REPLY as u16) << 8;

/// Normalized directional 5-tuple used to index active NAT bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NatTuple {
    ns_id: u64,
    proto: u8,
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    src_port: u16,
    dst_port: u16,
}

impl NatTuple {
    fn is_icmp(self) -> bool {
        self.proto == Ipv4Proto::Icmp as u8
    }

    /// DNAT rules match and rewrite the Echo identifier, never the type/code.
    fn dnat_port(self) -> u16 {
        if self.is_icmp() {
            self.src_port
        } else {
            self.dst_port
        }
    }

    fn with_snat(self, ip: Ipv4Addr, port: u16) -> Self {
        Self {
            src_ip: ip.0,
            src_port: port,
            ..self
        }
    }

    #[cfg(feature = "conntrack")]
    fn flow_key(self) -> crate::conntrack::FlowKey {
        crate::conntrack::FlowKey::from_packet(
            self.ns_id,
            self.proto,
            Ipv4Addr(self.src_ip),
            Ipv4Addr(self.dst_ip),
            self.src_port,
            self.dst_port,
        )
        .0
    }

    /// Build the exact return key for both collision probes and publication.
    fn expected_reply(self) -> Self {
        Self {
            src_ip: self.dst_ip,
            dst_ip: self.src_ip,
            src_port: self.dnat_port(),
            dst_port: if self.is_icmp() {
                ECHO_REPLY
            } else {
                self.src_port
            },
            ..self
        }
    }

    /// Lowest possible `NatTuple` belonging to `ns_id` for O(log N) range seeks.
    #[inline]
    const fn ns_min(ns_id: u64) -> Self {
        Self {
            ns_id,
            proto: 0,
            src_ip: [0; 4],
            dst_ip: [0; 4],
            src_port: 0,
            dst_port: 0,
        }
    }

    /// Highest possible `NatTuple` belonging to `ns_id` for O(log N) range seeks.
    #[inline]
    const fn ns_max(ns_id: u64) -> Self {
        Self {
            ns_id,
            proto: u8::MAX,
            src_ip: [u8::MAX; 4],
            dst_ip: [u8::MAX; 4],
            src_port: u16::MAX,
            dst_port: u16::MAX,
        }
    }
}

/// Protocol/connection lifecycle state for a NAT binding, mirroring conntrack
/// timeout classes and eviction resistance.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NatFlowState {
    Unreplied = 0,
    Replied = 1,
    TcpEstablished = 2,
    Closing = 3,
}

impl NatFlowState {
    #[inline]
    const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Unreplied,
            1 => Self::Replied,
            2 => Self::TcpEstablished,
            _ => Self::Closing,
        }
    }

    #[inline]
    const fn list_class(self) -> usize {
        match self {
            Self::Unreplied => CLASS_UNREPLIED,
            Self::Closing => CLASS_CLOSING,
            Self::Replied | Self::TcpEstablished => CLASS_PROTECTED,
        }
    }

    #[inline]
    fn ttl_ms(self, proto: u8) -> u64 {
        match Ipv4Proto::from_raw(proto) {
            Some(Ipv4Proto::Tcp) => match self {
                Self::Unreplied => NAT_TCP_UNREPLIED_TTL_MS,
                Self::Replied => NAT_TCP_SYN_RECV_TTL_MS,
                Self::TcpEstablished => NAT_TCP_ESTABLISHED_TTL_MS,
                Self::Closing => NAT_TCP_CLOSING_TTL_MS,
            },
            Some(Ipv4Proto::Udp) => match self {
                Self::Unreplied | Self::Closing => NAT_UDP_UNREPLIED_TTL_MS,
                Self::Replied | Self::TcpEstablished => NAT_UDP_REPLIED_TTL_MS,
            },
            Some(Ipv4Proto::Icmp) => NAT_ICMP_TTL_MS,
            _ => NAT_UDP_UNREPLIED_TTL_MS,
        }
    }
}

#[inline]
fn initial_nat_flow_state(proto: u8, tcp_flags: u8) -> NatFlowState {
    if Ipv4Proto::from_raw(proto) == Some(Ipv4Proto::Tcp)
        && (tcp_flags & (TCP_FLAG_FIN | TCP_FLAG_RST)) != 0
    {
        NatFlowState::Closing
    } else {
        NatFlowState::Unreplied
    }
}

#[inline]
fn advance_nat_flow_state(
    cur: NatFlowState,
    proto: u8,
    tcp_flags: u8,
    is_reply: bool,
) -> NatFlowState {
    match Ipv4Proto::from_raw(proto) {
        Some(Ipv4Proto::Tcp) => {
            if (tcp_flags & (TCP_FLAG_FIN | TCP_FLAG_RST)) != 0 {
                return NatFlowState::Closing;
            }
            match cur {
                NatFlowState::Closing => NatFlowState::Closing,
                NatFlowState::TcpEstablished => NatFlowState::TcpEstablished,
                NatFlowState::Unreplied => {
                    if is_reply {
                        if (tcp_flags & TCP_FLAG_SYN) != 0 {
                            NatFlowState::Replied
                        } else if (tcp_flags & TCP_FLAG_ACK) != 0 {
                            NatFlowState::TcpEstablished
                        } else {
                            NatFlowState::Replied
                        }
                    } else {
                        NatFlowState::Unreplied
                    }
                }
                NatFlowState::Replied => {
                    if (tcp_flags & TCP_FLAG_ACK) != 0 && (tcp_flags & TCP_FLAG_SYN) == 0 {
                        NatFlowState::TcpEstablished
                    } else {
                        NatFlowState::Replied
                    }
                }
            }
        }
        _ => {
            if is_reply && cur == NatFlowState::Unreplied {
                NatFlowState::Replied
            } else {
                cur
            }
        }
    }
}

/// Active bidirectional NAT translation binding.
#[derive(Debug, Clone, Copy)]
pub struct NatBinding {
    kind: NatKind,
    orig: NatTuple,
    /// Forward-translated tuple `(nat_src, nat_dst, nat_sport, nat_dport)`.
    translated: NatTuple,
    /// Return path with swapped endpoints, or the translated ID and Echo Reply type.
    reply: NatTuple,
    last_seen_ms: u64,
    state: NatFlowState,
}

#[derive(Debug, Clone, Copy)]
struct ListLinks {
    prev: u32,
    next: u32,
}

impl ListLinks {
    const NONE: Self = Self {
        prev: LIST_NONE,
        next: LIST_NONE,
    };
}

#[derive(Debug, Clone, Copy)]
struct ListHead {
    head: u32,
    tail: u32,
    len: usize,
}

impl ListHead {
    const EMPTY: Self = Self {
        head: LIST_NONE,
        tail: LIST_NONE,
        len: 0,
    };
}

#[derive(Debug, Clone, Copy)]
struct EvictQueues {
    queues: [ListHead; 3],
    total: usize,
}

impl EvictQueues {
    const EMPTY: Self = Self {
        queues: [ListHead::EMPTY; 3],
        total: 0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListDim {
    Ns,
    Src,
    NonRoot,
}

#[derive(Debug, Clone, Copy)]
enum EvictTarget {
    Ns(u64),
    Src(u64, [u8; 4]),
    NonRoot,
}

impl EvictTarget {
    #[inline]
    const fn dim(self) -> ListDim {
        match self {
            Self::Ns(_) => ListDim::Ns,
            Self::Src(_, _) => ListDim::Src,
            Self::NonRoot => ListDim::NonRoot,
        }
    }
}

struct NatSlot {
    binding: NatBinding,
    /// Updated atomically under `NAT_STATE.read()` on hits.
    last_seen_ms: AtomicU64,
    /// Encodes `NatFlowState as u8`; updated atomically under `NAT_STATE.read()` on hits.
    state: AtomicU8,
    ns_links: ListLinks,
    ns_class: u8,
    src_links: ListLinks,
    src_class: u8,
    non_root_links: ListLinks,
    non_root_class: u8,
}

impl NatSlot {
    fn new(binding: NatBinding) -> Self {
        let initial_class = binding.state.list_class() as u8;
        Self {
            last_seen_ms: AtomicU64::new(binding.last_seen_ms),
            state: AtomicU8::new(binding.state as u8),
            binding,
            ns_links: ListLinks::NONE,
            ns_class: initial_class,
            src_links: ListLinks::NONE,
            src_class: initial_class,
            non_root_links: ListLinks::NONE,
            non_root_class: initial_class,
        }
    }

    #[inline]
    fn current_state(&self) -> NatFlowState {
        NatFlowState::from_u8(self.state.load(Ordering::Acquire))
    }

    #[inline]
    fn last_seen(&self) -> u64 {
        self.last_seen_ms.load(Ordering::Relaxed)
    }

    #[inline]
    fn is_expired(&self, now_ms: u64) -> bool {
        let state = self.current_state();
        let last_seen = self.last_seen();
        now_ms.saturating_sub(last_seen) >= state.ttl_ms(self.binding.orig.proto)
    }

    #[inline]
    fn record_hit(&self, now_ms: u64, proto: u8, tcp_flags: u8, is_reply: bool) {
        let _ = self.last_seen_ms.fetch_max(now_ms, Ordering::Relaxed);
        let _ = self
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |raw| {
                let cur = NatFlowState::from_u8(raw);
                let next = advance_nat_flow_state(cur, proto, tcp_flags, is_reply);
                if next != cur {
                    Some(next as u8)
                } else {
                    None
                }
            });
    }

    #[inline]
    fn links(&self, dim: ListDim) -> ListLinks {
        match dim {
            ListDim::Ns => self.ns_links,
            ListDim::Src => self.src_links,
            ListDim::NonRoot => self.non_root_links,
        }
    }

    #[inline]
    fn links_mut(&mut self, dim: ListDim) -> &mut ListLinks {
        match dim {
            ListDim::Ns => &mut self.ns_links,
            ListDim::Src => &mut self.src_links,
            ListDim::NonRoot => &mut self.non_root_links,
        }
    }

    #[inline]
    fn class(&self, dim: ListDim) -> usize {
        match dim {
            ListDim::Ns => self.ns_class as usize,
            ListDim::Src => self.src_class as usize,
            ListDim::NonRoot => self.non_root_class as usize,
        }
    }

    #[inline]
    fn set_class(&mut self, dim: ListDim, class: usize) {
        match dim {
            ListDim::Ns => self.ns_class = class as u8,
            ListDim::Src => self.src_class = class as u8,
            ListDim::NonRoot => self.non_root_class = class as u8,
        }
    }
}

enum SlotEntry {
    Occupied(NatSlot),
    Vacant { next_free: u32 },
}

#[inline]
fn slot_ref(slots: &[SlotEntry], idx: u32) -> Option<&NatSlot> {
    match slots.get(idx as usize) {
        Some(SlotEntry::Occupied(slot)) => Some(slot),
        _ => None,
    }
}

#[inline]
fn slot_mut(slots: &mut [SlotEntry], idx: u32) -> Option<&mut NatSlot> {
    match slots.get_mut(idx as usize) {
        Some(SlotEntry::Occupied(slot)) => Some(slot),
        _ => None,
    }
}

fn list_push_back(slots: &mut [SlotEntry], list: &mut ListHead, idx: u32, dim: ListDim) {
    let old_tail = list.tail;
    if let Some(slot) = slot_mut(slots, idx) {
        *slot.links_mut(dim) = ListLinks {
            prev: old_tail,
            next: LIST_NONE,
        };
    } else {
        return;
    }
    if old_tail != LIST_NONE {
        if let Some(tail_slot) = slot_mut(slots, old_tail) {
            tail_slot.links_mut(dim).next = idx;
        }
    } else {
        list.head = idx;
    }
    list.tail = idx;
    list.len = list.len.saturating_add(1);
}

fn list_unlink(slots: &mut [SlotEntry], list: &mut ListHead, idx: u32, dim: ListDim) {
    let links = match slot_ref(slots, idx) {
        Some(slot) => slot.links(dim),
        None => return,
    };
    if links.prev != LIST_NONE {
        if let Some(prev_slot) = slot_mut(slots, links.prev) {
            prev_slot.links_mut(dim).next = links.next;
        }
    } else if list.head == idx {
        list.head = links.next;
    }
    if links.next != LIST_NONE {
        if let Some(next_slot) = slot_mut(slots, links.next) {
            next_slot.links_mut(dim).prev = links.prev;
        }
    } else if list.tail == idx {
        list.tail = links.prev;
    }
    if let Some(slot) = slot_mut(slots, idx) {
        *slot.links_mut(dim) = ListLinks::NONE;
    }
    list.len = list.len.saturating_sub(1);
}

/// Per-namespace IPv4 forwarding flag + NAT rules.
struct NsNatConfig {
    ip_forward: bool,
    rules: AdmittedVec<NatRule>,
}

impl NsNatConfig {
    const fn new() -> Self {
        Self {
            ip_forward: false,
            rules: AdmittedVec::new(HeapClass::NetnsConfig),
        }
    }
}

struct NatState {
    ns_configs: AdmittedMap<u64, NsNatConfig>,
    /// Slot slab owning all live NAT bindings (indexed by `u32`).
    slots: AdmittedVec<SlotEntry>,
    free_head: u32,
    /// Forward lookup: original 5-tuple -> slot index.
    by_orig: AdmittedMap<NatTuple, u32>,
    /// Reverse lookup: expected reply 5-tuple -> slot index.
    by_reply: AdmittedMap<NatTuple, u32>,
    /// Per-namespace O(1) eviction queues & binding counts.
    ns_queues: AdmittedMap<u64, EvictQueues>,
    /// Per-`(ns_id, orig.src_ip)` O(1) eviction queues & binding counts.
    src_queues: AdmittedMap<(u64, [u8; 4]), EvictQueues>,
    /// Global non-root (`ns_id != 0`) O(1) eviction queues & binding count.
    non_root_queues: EvictQueues,
    next_ephemeral_port: u16,
    max_entries: usize,
    max_per_ns: usize,
    max_non_root: usize,
    max_per_src: usize,
    #[cfg(test)]
    evict_visits: usize,
}

impl NatState {
    const fn new() -> Self {
        Self {
            ns_configs: AdmittedMap::new(HeapClass::NetnsConfig),
            slots: AdmittedVec::new(HeapClass::NetnsConfig),
            free_head: LIST_NONE,
            by_orig: AdmittedMap::new(HeapClass::NetnsConfig),
            by_reply: AdmittedMap::new(HeapClass::NetnsConfig),
            ns_queues: AdmittedMap::new(HeapClass::NetnsConfig),
            src_queues: AdmittedMap::new(HeapClass::NetnsConfig),
            non_root_queues: EvictQueues::EMPTY,
            next_ephemeral_port: NAT_PORT_MIN,
            max_entries: MAX_NAT_ENTRIES,
            max_per_ns: MAX_NAT_ENTRIES_PER_NS,
            max_non_root: MAX_NON_ROOT_NAT_ENTRIES,
            max_per_src: MAX_NAT_ENTRIES_PER_SRC,
            #[cfg(test)]
            evict_visits: 0,
        }
    }

    #[cfg(test)]
    const fn with_limits(max_entries: usize, max_per_ns: usize, max_per_src: usize) -> Self {
        let mut st = Self::new();
        st.max_entries = max_entries;
        st.max_per_ns = max_per_ns;
        st.max_non_root = max_entries.saturating_sub(max_per_ns);
        st.max_per_src = max_per_src;
        st
    }

    #[inline]
    fn get_slot(&self, idx: u32) -> Option<&NatSlot> {
        slot_ref(self.slots.as_slice(), idx)
    }

    #[inline]
    fn reply_slot(&self, key: &NatTuple, kind: NatKind) -> Option<&NatSlot> {
        if key.is_icmp() && key.dst_port != ECHO_REPLY {
            return None;
        }
        let slot = self.get_slot(*self.by_reply.get(key)?)?;
        (slot.binding.kind == kind).then_some(slot)
    }

    #[inline]
    fn refresh_any_active(&self) {
        let active = !self.ns_configs.is_empty() || !self.by_orig.is_empty();
        NAT_ANY_ACTIVE.store(active, Ordering::Release);
    }

    fn unlink_slot_from_queues(&mut self, idx: u32, orig: NatTuple) {
        let (ns_class, src_class, non_root_class) = match self.get_slot(idx) {
            Some(slot) => (
                slot.class(ListDim::Ns),
                slot.class(ListDim::Src),
                slot.class(ListDim::NonRoot),
            ),
            None => return,
        };

        let remove_ns = if let Some(q) = self.ns_queues.get_mut(&orig.ns_id) {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut q.queues[ns_class],
                idx,
                ListDim::Ns,
            );
            q.total = q.total.saturating_sub(1);
            q.total == 0
        } else {
            false
        };
        if remove_ns {
            self.ns_queues.remove(&orig.ns_id);
        }

        let src_key = (orig.ns_id, orig.src_ip);
        let remove_src = if let Some(q) = self.src_queues.get_mut(&src_key) {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut q.queues[src_class],
                idx,
                ListDim::Src,
            );
            q.total = q.total.saturating_sub(1);
            q.total == 0
        } else {
            false
        };
        if remove_src {
            self.src_queues.remove(&src_key);
        }

        if orig.ns_id != 0 {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut self.non_root_queues.queues[non_root_class],
                idx,
                ListDim::NonRoot,
            );
            self.non_root_queues.total = self.non_root_queues.total.saturating_sub(1);
        }
    }

    fn reclassify_slot_all_dims(&mut self, idx: u32, target_class: usize) {
        let (orig, ns_class, src_class, non_root_class) = match self.get_slot(idx) {
            Some(slot) => (
                slot.binding.orig,
                slot.class(ListDim::Ns),
                slot.class(ListDim::Src),
                slot.class(ListDim::NonRoot),
            ),
            None => return,
        };

        if ns_class != target_class {
            if let Some(q) = self.ns_queues.get_mut(&orig.ns_id) {
                list_unlink(
                    self.slots.as_mut_slice(),
                    &mut q.queues[ns_class],
                    idx,
                    ListDim::Ns,
                );
                list_push_back(
                    self.slots.as_mut_slice(),
                    &mut q.queues[target_class],
                    idx,
                    ListDim::Ns,
                );
            }
            if let Some(slot) = slot_mut(self.slots.as_mut_slice(), idx) {
                slot.set_class(ListDim::Ns, target_class);
            }
        }

        if src_class != target_class {
            let src_key = (orig.ns_id, orig.src_ip);
            if let Some(q) = self.src_queues.get_mut(&src_key) {
                list_unlink(
                    self.slots.as_mut_slice(),
                    &mut q.queues[src_class],
                    idx,
                    ListDim::Src,
                );
                list_push_back(
                    self.slots.as_mut_slice(),
                    &mut q.queues[target_class],
                    idx,
                    ListDim::Src,
                );
            }
            if let Some(slot) = slot_mut(self.slots.as_mut_slice(), idx) {
                slot.set_class(ListDim::Src, target_class);
            }
        }

        if orig.ns_id != 0 && non_root_class != target_class {
            list_unlink(
                self.slots.as_mut_slice(),
                &mut self.non_root_queues.queues[non_root_class],
                idx,
                ListDim::NonRoot,
            );
            list_push_back(
                self.slots.as_mut_slice(),
                &mut self.non_root_queues.queues[target_class],
                idx,
                ListDim::NonRoot,
            );
            if let Some(slot) = slot_mut(self.slots.as_mut_slice(), idx) {
                slot.set_class(ListDim::NonRoot, target_class);
            }
        }
    }

    fn remove_slot(&mut self, idx: u32) -> bool {
        let (orig, reply) = match self.get_slot(idx) {
            Some(slot) => (slot.binding.orig, slot.binding.reply),
            None => return false,
        };
        self.unlink_slot_from_queues(idx, orig);
        let removed_orig = self.by_orig.remove(&orig).is_some();
        let removed_reply = self.by_reply.remove(&reply).is_some();
        if self.by_orig.is_empty() && self.by_reply.is_empty() {
            self.slots.clear();
            self.free_head = LIST_NONE;
        } else if let Some(entry) = self.slots.as_mut_slice().get_mut(idx as usize) {
            *entry = SlotEntry::Vacant {
                next_free: self.free_head,
            };
            self.free_head = idx;
        }
        removed_orig || removed_reply
    }

    fn remove_binding_pair(&mut self, orig: &NatTuple, reply: &NatTuple) -> bool {
        if let Some(&idx) = self.by_orig.get(orig) {
            return self.remove_slot(idx);
        }
        if let Some(&idx) = self.by_reply.get(reply) {
            return self.remove_slot(idx);
        }
        false
    }

    fn ensure_ns_config(&mut self, ns_id: u64) -> Result<&mut NsNatConfig, NatError> {
        if self.ns_configs.get(&ns_id).is_none() {
            if self.ns_configs.len() >= MAX_NAT_NAMESPACES {
                return Err(NatError::TableFull);
            }
            self.ns_configs
                .try_insert_unowned(ns_id, NsNatConfig::new())
                .map_err(|_| NatError::NoMemory)?;
        }
        self.ns_configs.get_mut(&ns_id).ok_or(NatError::NoMemory)
    }

    /// Pick a collision-free SNAT source port or Echo ID, preferring the original.
    fn alloc_snat_port(&mut self, orig: NatTuple, nat_src: Ipv4Addr) -> Option<u16> {
        let preferred_port = orig.src_port;
        let is_free = |by_reply: &AdmittedMap<NatTuple, u32>, port: u16| -> bool {
            let translated = orig.with_snat(nat_src, port);
            let reply = translated.expected_reply();
            if by_reply.get(&reply).is_some() {
                return false;
            }
            #[cfg(feature = "conntrack")]
            {
                // TCP/UDP normalize to one key. Echo keeps its ID on the
                // sender side in both directions, so probe both wire tuples.
                let ct = crate::conntrack::conntrack_table();
                if ct.contains_flow(&translated.flow_key())
                    || (orig.is_icmp() && ct.contains_flow(&reply.flow_key()))
                {
                    return false;
                }
            }
            true
        };

        if preferred_port != 0 && is_free(&self.by_reply, preferred_port) {
            return Some(preferred_port);
        }
        // Bound per-packet probe attempts under global `NAT_STATE.write()` so
        // SNAT port exhaustion cannot execute 16k+ conntrack lookups while
        // holding the global write lock. Advance `next_ephemeral_port` past the
        // probed window on failure so subsequent packets explore fresh ranges.
        const MAX_SNAT_PORT_PROBES: usize = 256;
        let span = (NAT_PORT_MAX - NAT_PORT_MIN) as usize + 1;
        let probes = span.min(MAX_SNAT_PORT_PROBES);
        let start = self.next_ephemeral_port;
        for offset in 0..probes {
            let port = NAT_PORT_MIN
                + (((start.saturating_sub(NAT_PORT_MIN)) as usize + offset) % span) as u16;
            if is_free(&self.by_reply, port) {
                self.next_ephemeral_port = if port == NAT_PORT_MAX {
                    NAT_PORT_MIN
                } else {
                    port + 1
                };
                return Some(port);
            }
        }
        self.next_ephemeral_port =
            NAT_PORT_MIN + (((start.saturating_sub(NAT_PORT_MIN)) as usize + probes) % span) as u16;
        None
    }

    #[inline]
    fn queue_head(&self, target: EvictTarget, class: usize) -> u32 {
        match target {
            EvictTarget::Ns(ns_id) => self
                .ns_queues
                .get(&ns_id)
                .map_or(LIST_NONE, |q| q.queues[class].head),
            EvictTarget::Src(ns_id, src_ip) => self
                .src_queues
                .get(&(ns_id, src_ip))
                .map_or(LIST_NONE, |q| q.queues[class].head),
            EvictTarget::NonRoot => self.non_root_queues.queues[class].head,
        }
    }

    /// Scan up to `MAX_EXPIRED_HEAD_PROBES` entries at the head of `class` for an
    /// already-expired binding, lazily re-classifying entries whose atomic state
    /// advanced under `NAT_STATE.read()`.
    fn find_expired_head(
        &mut self,
        target: EvictTarget,
        class: usize,
        now_ms: u64,
        reclassify_budget: &mut usize,
    ) -> Option<u32> {
        let dim = target.dim();
        let mut cur = self.queue_head(target, class);
        let mut checked_same_class = 0usize;
        while cur != LIST_NONE && checked_same_class < MAX_EXPIRED_HEAD_PROBES {
            #[cfg(test)]
            {
                self.evict_visits += 1;
            }
            let (next, expired, actual_class) = match self.get_slot(cur) {
                Some(slot) => (
                    slot.links(dim).next,
                    slot.is_expired(now_ms),
                    slot.current_state().list_class(),
                ),
                None => break,
            };
            if expired {
                return Some(cur);
            }
            if actual_class != class {
                if *reclassify_budget == 0 {
                    break;
                }
                *reclassify_budget -= 1;
                self.reclassify_slot_all_dims(cur, actual_class);
                cur = next;
                continue;
            }
            checked_same_class += 1;
            cur = next;
        }
        None
    }

    /// Pop the first evictable entry from `class` (`CLASS_UNREPLIED` or `CLASS_CLOSING`),
    /// lazily migrating promoted entries out of `class` in O(1) amortized time.
    fn find_evictable_in_class(
        &mut self,
        target: EvictTarget,
        class: usize,
        now_ms: u64,
        reclassify_budget: &mut usize,
    ) -> Option<u32> {
        let dim = target.dim();
        loop {
            let cur = self.queue_head(target, class);
            if cur == LIST_NONE {
                return None;
            }
            #[cfg(test)]
            {
                self.evict_visits += 1;
            }
            let (expired, actual_class) = match self.get_slot(cur) {
                Some(slot) => (slot.is_expired(now_ms), slot.current_state().list_class()),
                None => return None,
            };
            if expired || actual_class == class {
                return Some(cur);
            }
            if *reclassify_budget == 0 {
                return None;
            }
            *reclassify_budget -= 1;
            self.reclassify_slot_all_dims(cur, actual_class);
            let _ = dim;
        }
    }

    /// O(1) state-aware victim selection:
    /// 1. Expired bindings across all classes.
    /// 2. Unreplied bindings.
    /// 3. Closing bindings.
    /// Never evicts live `Replied` / `TcpEstablished` bindings.
    fn evict_from_target(&mut self, target: EvictTarget, now_ms: u64) -> bool {
        let mut budget = MAX_LAZY_RECLASSIFY;

        // 1. Prefer expired bindings first (and lazily re-classify stale heads).
        for class in [CLASS_UNREPLIED, CLASS_CLOSING, CLASS_PROTECTED] {
            if let Some(victim) = self.find_expired_head(target, class, now_ms, &mut budget) {
                return self.remove_slot(victim);
            }
        }

        // 2. Evict oldest Unreplied binding.
        if let Some(victim) =
            self.find_evictable_in_class(target, CLASS_UNREPLIED, now_ms, &mut budget)
        {
            return self.remove_slot(victim);
        }

        // 3. Evict oldest Closing binding.
        if let Some(victim) =
            self.find_evictable_in_class(target, CLASS_CLOSING, now_ms, &mut budget)
        {
            return self.remove_slot(victim);
        }

        // 4. Refuse rather than evicting live Replied / TcpEstablished bindings.
        false
    }

    /// Evict an eligible binding belonging to `ns_id` in O(1) time.
    fn evict_oldest_for_ns(&mut self, ns_id: u64, now_ms: u64) -> bool {
        self.evict_from_target(EvictTarget::Ns(ns_id), now_ms)
    }

    /// Evict an eligible binding belonging to `(ns_id, src_ip)` in O(1) time.
    fn evict_oldest_for_src(&mut self, ns_id: u64, src_ip: [u8; 4], now_ms: u64) -> bool {
        self.evict_from_target(EvictTarget::Src(ns_id, src_ip), now_ms)
    }

    /// Evict an eligible binding belonging to any non-root namespace in O(1) time.
    fn evict_oldest_non_root(&mut self, now_ms: u64) -> bool {
        self.evict_from_target(EvictTarget::NonRoot, now_ms)
    }

    #[inline]
    fn count_bindings_for_ns(&self, ns_id: u64) -> usize {
        self.ns_queues.get(&ns_id).map_or(0, |q| q.total)
    }

    #[inline]
    fn count_bindings_for_src(&self, ns_id: u64, src_ip: [u8; 4]) -> usize {
        self.src_queues.get(&(ns_id, src_ip)).map_or(0, |q| q.total)
    }

    #[inline]
    fn count_non_root_bindings(&self) -> usize {
        self.non_root_queues.total
    }

    fn has_binding_collision(&self, orig: &NatTuple, reply: &NatTuple) -> bool {
        self.by_orig.get(orig).is_some() || self.by_reply.get(reply).is_some()
    }

    fn insert_binding(&mut self, binding: NatBinding, now_ms: u64) -> bool {
        if self.has_binding_collision(&binding.orig, &binding.reply) {
            return false;
        }
        let ns_id = binding.orig.ns_id;
        let src_ip = binding.orig.src_ip;
        let src_limit = if ns_id == 0 {
            self.max_per_src
        } else {
            self.max_per_src.min(self.max_per_ns)
        };

        // 1. Enforce per-inside-source quota first so one noisy container only
        //    evicts its own unreplied/closing flows and cannot evict other hosts.
        if src_limit > 0 && self.count_bindings_for_src(ns_id, src_ip) >= src_limit {
            if !self.evict_oldest_for_src(ns_id, src_ip, now_ms) {
                return false;
            }
        }

        // 2. Enforce per-namespace quota and aggregate non-root cap so root
        //    (`ns_id == 0`) can never be starved by non-root namespaces.
        if ns_id != 0 {
            if self.count_bindings_for_ns(ns_id) >= self.max_per_ns {
                if !self.evict_oldest_for_ns(ns_id, now_ms) {
                    return false;
                }
            }
            if self.count_non_root_bindings() >= self.max_non_root {
                if !self.evict_oldest_for_ns(ns_id, now_ms) && !self.evict_oldest_non_root(now_ms) {
                    return false;
                }
            }
        }

        // 3. Enforce global binding cap (state-aware; never evicts live established).
        if self.by_orig.len() >= self.max_entries {
            let evicted = self.evict_oldest_for_ns(ns_id, now_ms)
                || (ns_id == 0 && self.evict_oldest_non_root(now_ms));
            if !evicted {
                return false;
            }
        }

        // 4. Pre-reserve all admitted backing before mutating any structure.
        let need_ns_queue = self.ns_queues.get(&ns_id).is_none();
        let src_key = (ns_id, src_ip);
        let need_src_queue = self.src_queues.get(&src_key).is_none();
        let need_slot_push = self.free_head == LIST_NONE;
        if self.by_orig.try_reserve_unowned(1).is_err()
            || self.by_reply.try_reserve_unowned(1).is_err()
            || (need_ns_queue && self.ns_queues.try_reserve_unowned(1).is_err())
            || (need_src_queue && self.src_queues.try_reserve_unowned(1).is_err())
            || (need_slot_push && self.slots.try_reserve_unowned(1).is_err())
        {
            return false;
        }
        if need_ns_queue
            && self
                .ns_queues
                .insert_unique_reserved(ns_id, EvictQueues::EMPTY)
                .is_err()
        {
            return false;
        }
        if need_src_queue
            && self
                .src_queues
                .insert_unique_reserved(src_key, EvictQueues::EMPTY)
                .is_err()
        {
            if need_ns_queue {
                self.ns_queues.remove(&ns_id);
            }
            return false;
        }

        let initial_class = binding.state.list_class();
        let slot_idx = if self.free_head != LIST_NONE {
            let idx = self.free_head;
            let next_free = match self.slots.as_slice().get(idx as usize) {
                Some(SlotEntry::Vacant { next_free }) => *next_free,
                _ => LIST_NONE,
            };
            self.free_head = next_free;
            self.slots.as_mut_slice()[idx as usize] = SlotEntry::Occupied(NatSlot::new(binding));
            idx
        } else {
            let idx = self.slots.len() as u32;
            if self
                .slots
                .push_reserved(SlotEntry::Occupied(NatSlot::new(binding)))
                .is_err()
            {
                if need_ns_queue {
                    self.ns_queues.remove(&ns_id);
                }
                if need_src_queue {
                    self.src_queues.remove(&src_key);
                }
                return false;
            }
            idx
        };

        if self
            .by_orig
            .insert_unique_reserved(binding.orig, slot_idx)
            .is_err()
        {
            self.slots.as_mut_slice()[slot_idx as usize] = SlotEntry::Vacant {
                next_free: self.free_head,
            };
            self.free_head = slot_idx;
            if need_ns_queue {
                self.ns_queues.remove(&ns_id);
            }
            if need_src_queue {
                self.src_queues.remove(&src_key);
            }
            return false;
        }
        if self
            .by_reply
            .insert_unique_reserved(binding.reply, slot_idx)
            .is_err()
        {
            self.by_orig.remove(&binding.orig);
            self.slots.as_mut_slice()[slot_idx as usize] = SlotEntry::Vacant {
                next_free: self.free_head,
            };
            self.free_head = slot_idx;
            if need_ns_queue {
                self.ns_queues.remove(&ns_id);
            }
            if need_src_queue {
                self.src_queues.remove(&src_key);
            }
            return false;
        }

        if let Some(q) = self.ns_queues.get_mut(&ns_id) {
            list_push_back(
                self.slots.as_mut_slice(),
                &mut q.queues[initial_class],
                slot_idx,
                ListDim::Ns,
            );
            q.total = q.total.saturating_add(1);
        }
        if let Some(q) = self.src_queues.get_mut(&src_key) {
            list_push_back(
                self.slots.as_mut_slice(),
                &mut q.queues[initial_class],
                slot_idx,
                ListDim::Src,
            );
            q.total = q.total.saturating_add(1);
        }
        if ns_id != 0 {
            list_push_back(
                self.slots.as_mut_slice(),
                &mut self.non_root_queues.queues[initial_class],
                slot_idx,
                ListDim::NonRoot,
            );
            self.non_root_queues.total = self.non_root_queues.total.saturating_add(1);
        }

        true
    }

    fn prune_empty_ns_config(&mut self, ns_id: u64) {
        let should_remove = self
            .ns_configs
            .get(&ns_id)
            .is_some_and(|c| !c.ip_forward && c.rules.is_empty());
        if should_remove {
            self.ns_configs.remove(&ns_id);
        }
    }
}

/// Validate that `ip` is a valid unicast host IPv4 address for NAT rule targets.
#[inline]
fn is_valid_nat_host_ip(ip: Ipv4Addr) -> bool {
    !ip.is_unspecified()
        && !ip.is_broadcast()
        && !ip.is_multicast()
        && !ip.is_loopback()
        && ip.0[0] != 0
}

static NAT_ANY_ACTIVE: AtomicBool = AtomicBool::new(false);
static NAT_STATE: RwLock<NatState> = RwLock::new(NatState::new());
#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! {
    static NAT_WRITE_LOCK_ACQUIRES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
#[inline]
fn nat_write_lock_acquires() -> usize {
    NAT_WRITE_LOCK_ACQUIRES.with(|c| c.get())
}

#[inline]
fn lock_nat_write() -> spin::RwLockWriteGuard<'static, NatState> {
    #[cfg(test)]
    NAT_WRITE_LOCK_ACQUIRES.with(|c| c.set(c.get().wrapping_add(1)));
    NAT_STATE.write()
}

/// Fast check returning `true` iff `ns_id` has IPv4 forwarding enabled,
/// at least one NAT rule, or any active NAT translation binding.
#[inline]
pub fn has_nat_or_forward(ns_id: u64) -> bool {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let state = NAT_STATE.read();
    if state
        .ns_configs
        .get(&ns_id)
        .is_some_and(|c| c.ip_forward || !c.rules.is_empty())
    {
        return true;
    }
    state.count_bindings_for_ns(ns_id) > 0
}

/// Enable or disable IPv4 packet forwarding for `ns_id`.
pub fn set_ip_forward(ns_id: u64, enabled: bool) -> Result<(), NatError> {
    let mut state = lock_nat_write();
    if !enabled && state.ns_configs.get(&ns_id).is_none() {
        state.refresh_any_active();
        return Ok(());
    }
    let cfg = state.ensure_ns_config(ns_id)?;
    cfg.ip_forward = enabled;
    if enabled {
        NAT_ANY_ACTIVE.store(true, Ordering::Release);
    } else {
        state.prune_empty_ns_config(ns_id);
        state.refresh_any_active();
    }
    Ok(())
}

/// Returns `true` iff IPv4 packet forwarding is enabled in `ns_id`.
#[inline]
pub fn is_ip_forward_enabled(ns_id: u64) -> bool {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    NAT_STATE
        .read()
        .ns_configs
        .get(&ns_id)
        .is_some_and(|cfg| cfg.ip_forward)
}

/// Add a NAT rule to `ns_id`.
pub fn nat_add_rule(ns_id: u64, rule: NatRule) -> Result<(), NatError> {
    let validated = match rule {
        NatRule::Masquerade {
            src_net,
            prefix_len,
            out_ifindex,
        } => {
            if prefix_len > 32 || out_ifindex == IFINDEX_LO {
                return Err(NatError::InvalidArgument);
            }
            NatRule::Masquerade {
                src_net: mask_v4_prefix(src_net, prefix_len),
                prefix_len,
                out_ifindex,
            }
        }
        NatRule::Snat {
            src_net,
            prefix_len,
            out_ifindex,
            to_ip,
        } => {
            if prefix_len > 32 || out_ifindex == IFINDEX_LO || !is_valid_nat_host_ip(to_ip) {
                return Err(NatError::InvalidArgument);
            }
            NatRule::Snat {
                src_net: mask_v4_prefix(src_net, prefix_len),
                prefix_len,
                out_ifindex,
                to_ip,
            }
        }
        NatRule::Dnat {
            proto,
            dst_ip,
            dst_port,
            to_ip,
            to_port,
        } => {
            if !is_valid_nat_host_ip(dst_ip) || !is_valid_nat_host_ip(to_ip) {
                return Err(NatError::InvalidArgument);
            }
            NatRule::Dnat {
                proto,
                dst_ip,
                dst_port,
                to_ip,
                to_port,
            }
        }
    };

    let rule_oif = match validated {
        NatRule::Masquerade { out_ifindex, .. } | NatRule::Snat { out_ifindex, .. } => out_ifindex,
        NatRule::Dnat { .. } => 0,
    };
    let commit = || {
        let mut state = lock_nat_write();
        let cfg = state.ensure_ns_config(ns_id)?;
        if cfg.rules.len() >= MAX_NAT_RULES_PER_NS {
            state.prune_empty_ns_config(ns_id);
            return Err(NatError::TableFull);
        }
        if cfg.rules.try_reserve_unowned(1).is_err() || cfg.rules.push_reserved(validated).is_err()
        {
            state.prune_empty_ns_config(ns_id);
            return Err(NatError::NoMemory);
        }
        NAT_ANY_ACTIVE.store(true, Ordering::Release);
        Ok(())
    };
    if rule_oif != 0 && crate::is_virtual_ifindex(rule_oif) {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        if !crate::virtual_ifindex_exists_in_ns(ns_id, rule_oif) {
            return Err(NatError::InvalidArgument);
        }
        commit()
    } else {
        commit()
    }
}

/// Flush all NAT rules and active bindings belonging to `ns_id` (preserves `ip_forward`).
pub fn nat_flush_ns(ns_id: u64) {
    let mut state = lock_nat_write();
    if let Some(cfg) = state.ns_configs.get_mut(&ns_id) {
        cfg.rules.clear();
    }
    state.prune_empty_ns_config(ns_id);
    drain_bindings_for_ns(&mut state, ns_id);
    state.refresh_any_active();
}

/// Remove all NAT state (rules, forwarding flag, and bindings) when `ns_id` is destroyed.
pub fn nat_drain_ns(ns_id: u64) {
    let mut state = lock_nat_write();
    state.ns_configs.remove(&ns_id);
    drain_bindings_for_ns(&mut state, ns_id);
    state.refresh_any_active();
}

/// Purge all active NAT bindings in `ns_id` that reference `ip` (original or translated).
///
/// Zero-allocation stack batch loop so cleanup cannot fail under OOM.
pub fn nat_purge_ip(ns_id: u64, ip: Ipv4Addr) {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    // Fast read-only precheck so link/address teardown in namespaces with no
    // active NAT bindings never contends on the global `NAT_STATE` write lock.
    {
        let state = NAT_STATE.read();
        let has_binding = state
            .by_orig
            .range((
                core::ops::Bound::Included(NatTuple::ns_min(ns_id)),
                core::ops::Bound::Included(NatTuple::ns_max(ns_id)),
            ))
            .next()
            .is_some();
        if !has_binding {
            return;
        }
    }
    let ip_bytes = ip.0;
    let mut state = lock_nat_write();
    drain_bindings_in_range(
        &mut state,
        core::ops::Bound::Included(NatTuple::ns_min(ns_id)),
        core::ops::Bound::Included(NatTuple::ns_max(ns_id)),
        |k, slot| {
            let b = &slot.binding;
            k.ns_id == ns_id
                && (b.orig.src_ip == ip_bytes
                    || b.orig.dst_ip == ip_bytes
                    || b.translated.src_ip == ip_bytes
                    || b.translated.dst_ip == ip_bytes)
        },
    );
    state.refresh_any_active();
}

/// Purge NAT rules explicitly bound to `out_ifindex` in `ns_id` (e.g. on veth delete/move).
pub fn nat_purge_ifindex(ns_id: u64, ifindex: u32) {
    if ifindex == 0 || !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    // Fast read-only precheck so link teardown in namespaces without NAT config
    // never contends on the global `NAT_STATE` write lock.
    {
        let state = NAT_STATE.read();
        if !state.ns_configs.contains_key(&ns_id) {
            return;
        }
    }
    let mut state = lock_nat_write();
    if let Some(cfg) = state.ns_configs.get_mut(&ns_id) {
        cfg.rules.retain(|rule| match *rule {
            NatRule::Masquerade { out_ifindex, .. } | NatRule::Snat { out_ifindex, .. } => {
                out_ifindex != ifindex
            }
            NatRule::Dnat { .. } => true,
        });
    }
    state.prune_empty_ns_config(ns_id);
    state.refresh_any_active();
}

/// Zero-allocation single-pass cursor batch removal of matching slots.
fn drain_bindings_in_range<F>(
    state: &mut NatState,
    min_bound: core::ops::Bound<NatTuple>,
    max_bound: core::ops::Bound<NatTuple>,
    mut pred: F,
) -> usize
where
    F: FnMut(&NatTuple, &NatSlot) -> bool,
{
    let mut total = 0usize;
    let mut cursor: Option<NatTuple> = None;
    loop {
        let mut batch: [u32; 32] = [LIST_NONE; 32];
        let mut count = 0usize;
        let mut last_seen: Option<NatTuple> = None;
        let lower = match cursor {
            Some(prev) => core::ops::Bound::Excluded(prev),
            None => min_bound,
        };
        for (k, &slot_idx) in state.by_orig.range((lower, max_bound)) {
            last_seen = Some(*k);
            if let Some(slot) = state.get_slot(slot_idx) {
                if pred(k, slot) {
                    batch[count] = slot_idx;
                    count += 1;
                    if count == batch.len() {
                        break;
                    }
                }
            }
        }
        if count == 0 {
            break;
        }
        cursor = last_seen;
        for &slot_idx in &batch[..count] {
            if state.remove_slot(slot_idx) {
                total += 1;
            }
        }
    }
    total
}

fn drain_bindings_matching<F>(state: &mut NatState, pred: F) -> usize
where
    F: FnMut(&NatTuple, &NatSlot) -> bool,
{
    drain_bindings_in_range(
        state,
        core::ops::Bound::Unbounded,
        core::ops::Bound::Unbounded,
        pred,
    )
}

fn drain_bindings_for_ns(state: &mut NatState, ns_id: u64) {
    let _ = drain_bindings_in_range(
        state,
        core::ops::Bound::Included(NatTuple::ns_min(ns_id)),
        core::ops::Bound::Included(NatTuple::ns_max(ns_id)),
        |_, _| true,
    );
}

/// Expire idle NAT bindings using conntrack-aligned per-protocol/state timeouts
/// (zero heap allocation).
pub fn nat_sweep(now_ms: u64) -> usize {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    let mut state = lock_nat_write();
    let expired = drain_bindings_matching(&mut state, |_, slot| slot.is_expired(now_ms));
    if expired > 0 {
        state.refresh_any_active();
    }
    expired
}

/// Extract `(ihl_bytes, total_len, proto, src_ip, dst_ip, src_port, dst_port, tcp_flags)`
/// from a validated non-fragmented IPv4 packet slice.
///
/// Rejects invalid IP version, any IPv4 fragment (`MF=1` or `frag_off != 0`),
/// truncated L4 headers, and unsupported/non-Echo ICMP packets.
fn extract_ipv4_tuple_with_flags(
    pkt: &[u8],
) -> Option<(usize, usize, u8, Ipv4Addr, Ipv4Addr, u16, u16, u8)> {
    if pkt.len() < IPV4_HEADER_MIN_LEN || (pkt[0] >> 4) != 4 {
        return None;
    }
    let ihl = ((pkt[0] & 0x0f) as usize) * 4;
    if ihl < IPV4_HEADER_MIN_LEN || ihl > pkt.len() {
        return None;
    }
    let total_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
    if total_len < ihl || total_len > pkt.len() {
        return None;
    }
    // Reject ALL IPv4 fragments (both MF=1 first fragments and frag_off != 0).
    let frag_flags_off = u16::from_be_bytes([pkt[6], pkt[7]]) & 0x3fff;
    if frag_flags_off != 0 {
        return None;
    }
    let proto = pkt[9];
    let src_ip = Ipv4Addr([pkt[12], pkt[13], pkt[14], pkt[15]]);
    let dst_ip = Ipv4Addr([pkt[16], pkt[17], pkt[18], pkt[19]]);
    let l4 = &pkt[ihl..total_len];
    let (sport, dport, tcp_flags) = match Ipv4Proto::from_raw(proto) {
        Some(Ipv4Proto::Tcp) if l4.len() >= 20 => {
            let data_off = ((l4[12] >> 4) as usize) * 4;
            if data_off < 20 || data_off > l4.len() {
                return None;
            }
            (
                u16::from_be_bytes([l4[0], l4[1]]),
                u16::from_be_bytes([l4[2], l4[3]]),
                l4[13],
            )
        }
        Some(Ipv4Proto::Udp) if l4.len() >= 8 => {
            let udp_len = u16::from_be_bytes([l4[4], l4[5]]) as usize;
            if udp_len < 8 || udp_len > l4.len() {
                return None;
            }
            (
                u16::from_be_bytes([l4[0], l4[1]]),
                u16::from_be_bytes([l4[2], l4[3]]),
                0,
            )
        }
        Some(Ipv4Proto::Icmp) if l4.len() >= 8 => {
            if !matches!(
                l4[0],
                crate::icmp::ICMP_TYPE_ECHO_REQUEST | crate::icmp::ICMP_TYPE_ECHO_REPLY
            ) {
                return None;
            }
            // Keep even a nonzero code in the key. It matches neither valid
            // direction, and a source policy can still fail closed.
            let type_code = u16::from_be_bytes([l4[0], l4[1]]);
            let id = u16::from_be_bytes([l4[4], l4[5]]);
            (id, type_code, 0)
        }
        _ => return None,
    };
    Some((
        ihl, total_len, proto, src_ip, dst_ip, sport, dport, tcp_flags,
    ))
}

/// Extract `(ihl_bytes, total_len, proto, src_ip, dst_ip, src_port, dst_port)` from a
/// validated non-fragmented IPv4 packet slice.
fn extract_ipv4_tuple(pkt: &[u8]) -> Option<(usize, usize, u8, Ipv4Addr, Ipv4Addr, u16, u16)> {
    let (ihl, total_len, proto, src_ip, dst_ip, sport, dport, _) =
        extract_ipv4_tuple_with_flags(pkt)?;
    Some((ihl, total_len, proto, src_ip, dst_ip, sport, dport))
}

/// Verify L4 checksum on already-parsed header bounds without re-parsing IPv4.
fn verify_l4_checksum_parsed(
    pkt: &[u8],
    ihl: usize,
    total_len: usize,
    proto: u8,
    old_src: Ipv4Addr,
    old_dst: Ipv4Addr,
) -> bool {
    let l4 = &pkt[ihl..total_len];
    match Ipv4Proto::from_raw(proto) {
        Some(Ipv4Proto::Tcp) => verify_tcp_checksum(old_src, old_dst, l4),
        Some(Ipv4Proto::Udp) => {
            let udp_len = u16::from_be_bytes([l4[4], l4[5]]) as usize;
            let old_cksum = u16::from_be_bytes([l4[6], l4[7]]);
            old_cksum != 0 && compute_udp_checksum(old_src, old_dst, &l4[..udp_len]) == 0
        }
        Some(Ipv4Proto::Icmp) => compute_checksum(l4, l4.len()) == 0,
        Some(Ipv4Proto::Igmp) | None => false,
    }
}

/// Quick header-only check used to detect fragmented/malformed packets that would
/// match an active SNAT/Masquerade or DNAT rule so callers can fail closed.
fn is_ipv4_fragment(pkt: &[u8]) -> bool {
    pkt.len() >= IPV4_HEADER_MIN_LEN
        && (pkt[0] >> 4) == 4
        && (u16::from_be_bytes([pkt[6], pkt[7]]) & 0x3fff) != 0
}

/// Verify the existing L4 checksum (and reject zero UDP checksums) without
/// mutating `pkt`. Used before NAT binding insertion/eviction so corrupt
/// packets can never evict live bindings or acquire forged checksums.
fn verify_l4_checksum(pkt: &[u8]) -> bool {
    let Some((ihl, total_len, proto, old_src, old_dst, _, _)) = extract_ipv4_tuple(pkt) else {
        return false;
    };
    verify_l4_checksum_parsed(pkt, ihl, total_len, proto, old_src, old_dst)
}

/// Rewrite IPv4/L4 fields and checksums after the caller has already verified
/// the incoming L4 checksum and header bounds.
fn rewrite_ipv4_packet_verified(
    pkt: &mut [u8],
    ihl: usize,
    total_len: usize,
    proto: u8,
    new_src: Ipv4Addr,
    new_dst: Ipv4Addr,
    new_sport: Option<u16>,
    new_dport: Option<u16>,
) -> bool {
    pkt[12..16].copy_from_slice(&new_src.0);
    pkt[16..20].copy_from_slice(&new_dst.0);
    pkt[10] = 0;
    pkt[11] = 0;
    let ip_cksum = compute_checksum(&pkt[..ihl], ihl);
    pkt[10..12].copy_from_slice(&ip_cksum.to_be_bytes());

    let l4 = &mut pkt[ihl..total_len];
    match Ipv4Proto::from_raw(proto) {
        Some(Ipv4Proto::Tcp) => {
            if let Some(sp) = new_sport {
                l4[0..2].copy_from_slice(&sp.to_be_bytes());
            }
            if let Some(dp) = new_dport {
                l4[2..4].copy_from_slice(&dp.to_be_bytes());
            }
            l4[16] = 0;
            l4[17] = 0;
            let cksum = compute_tcp_checksum(new_src, new_dst, l4);
            l4[16..18].copy_from_slice(&cksum.to_be_bytes());
        }
        Some(Ipv4Proto::Udp) => {
            let udp_len = u16::from_be_bytes([l4[4], l4[5]]) as usize;
            let udp_slice = &mut l4[..udp_len];
            if let Some(sp) = new_sport {
                udp_slice[0..2].copy_from_slice(&sp.to_be_bytes());
            }
            if let Some(dp) = new_dport {
                udp_slice[2..4].copy_from_slice(&dp.to_be_bytes());
            }
            udp_slice[6] = 0;
            udp_slice[7] = 0;
            let raw_cksum = compute_udp_checksum(new_src, new_dst, udp_slice);
            // RFC 768: computed checksum of 0 must be transmitted as 0xFFFF.
            let cksum = if raw_cksum == 0 { 0xffff } else { raw_cksum };
            udp_slice[6..8].copy_from_slice(&cksum.to_be_bytes());
        }
        Some(Ipv4Proto::Icmp) => {
            if let Some(id) = new_sport.or(new_dport) {
                l4[4..6].copy_from_slice(&id.to_be_bytes());
            }
            l4[2] = 0;
            l4[3] = 0;
            let cksum = compute_checksum(l4, l4.len());
            l4[2..4].copy_from_slice(&cksum.to_be_bytes());
        }
        Some(Ipv4Proto::Igmp) | None => return false,
    }
    true
}

/// Recompute IPv4 header checksum and L4 (TCP/UDP/ICMP) checksum in-place after
/// rewriting `new_src`/`new_dst` and optional `new_sport`/`new_dport`.
///
/// Verifies the incoming L4 checksum (and rejects zero UDP checksums) BEFORE
/// rewriting so corrupted packets can never have valid checksums forged onto them.
pub fn rewrite_ipv4_packet(
    pkt: &mut [u8],
    new_src: Ipv4Addr,
    new_dst: Ipv4Addr,
    new_sport: Option<u16>,
    new_dport: Option<u16>,
) -> bool {
    let Some((ihl, total_len, proto, old_src, old_dst, _, _)) = extract_ipv4_tuple(pkt) else {
        return false;
    };
    if !verify_l4_checksum_parsed(pkt, ihl, total_len, proto, old_src, old_dst) {
        return false;
    }
    rewrite_ipv4_packet_verified(
        pkt, ihl, total_len, proto, new_src, new_dst, new_sport, new_dport,
    )
}

/// Decrement IPv4 TTL in-place and apply an RFC 1624 incremental header checksum
/// update. Returns `false` if TTL was `<= 1` (packet must be dropped) or header
/// is malformed.
pub fn decrement_ipv4_ttl(pkt: &mut [u8]) -> bool {
    if pkt.len() < IPV4_HEADER_MIN_LEN || (pkt[0] >> 4) != 4 {
        return false;
    }
    let ihl = ((pkt[0] & 0x0f) as usize) * 4;
    if ihl < IPV4_HEADER_MIN_LEN || ihl > pkt.len() {
        return false;
    }
    if pkt[8] <= 1 {
        return false;
    }
    // RFC 1624 incremental update for decrementing high byte of word 4 (TTL, proto):
    // subtracting 0x0100 from the data adds 0x0100 to the one's-complement checksum.
    pkt[8] -= 1;
    let old_cksum = u16::from_be_bytes([pkt[10], pkt[11]]) as u32;
    let mut sum = old_cksum + 0x0100;
    sum = (sum & 0xffff) + (sum >> 16);
    let new_cksum = if sum == 0xffff { 0 } else { sum as u16 };
    pkt[10..12].copy_from_slice(&new_cksum.to_be_bytes());
    true
}

/// Outcome of [`apply_prerouting_nat`].
#[derive(Debug, Clone, Copy)]
pub enum NatPreroutingOutcome {
    /// No NAT binding or rule matched; packet was not modified.
    Unmodified,
    /// Reverse-SNAT/Masquerade was applied for an established outbound flow's reply.
    ReverseReply,
    /// Forward DNAT was applied using an existing committed DNAT binding.
    DnatExisting,
    /// Forward DNAT matched a rule and rewrote the packet, returning a pending
    /// binding that MUST be committed via [`commit_nat_binding`] only AFTER
    /// the firewall accepts the packet.
    DnatPending(NatBinding),
    /// Packet matched a NAT rule/binding or fragmented NAT flow that could not
    /// be safely translated (corrupt L4 checksum, collision, exhaustion, OOM):
    /// caller MUST fail closed and drop the packet.
    Drop,
}

impl NatPreroutingOutcome {
    #[inline]
    pub const fn is_reverse_reply(self) -> bool {
        matches!(self, Self::ReverseReply)
    }

    #[inline]
    pub const fn is_drop(self) -> bool {
        matches!(self, Self::Drop)
    }

    #[inline]
    pub const fn pending_binding(self) -> Option<NatBinding> {
        match self {
            Self::DnatPending(b) => Some(b),
            _ => None,
        }
    }
}

/// Outcome of [`apply_postrouting_nat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NatPostroutingOutcome {
    /// No NAT binding or rule matched; packet was not modified.
    Unmodified,
    /// Source NAT / Masquerade / reverse-DNAT was applied successfully.
    Translated,
    /// Packet matched an SNAT/Masquerade rule or binding, or was an untranslatable
    /// fragment matching an active SNAT rule, and could not be translated
    /// (missing egress IP, port exhaustion, table full, corrupt checksum, OOM):
    /// caller MUST fail closed and drop the packet rather than leaking raw IPs.
    Drop,
}

/// Commit a pending DNAT binding returned by [`apply_prerouting_nat`] once the
/// firewall has authorized the forward packet. Returns `false` if the binding
/// can no longer be inserted (collision/exhaustion/OOM), in which case the caller
/// must drop the packet.
pub fn commit_nat_binding(binding: NatBinding) -> bool {
    let mut state = lock_nat_write();
    let inserted = state.insert_binding(binding, binding.last_seen_ms);
    if inserted {
        NAT_ANY_ACTIVE.store(true, Ordering::Release);
    }
    inserted
}

/// Check whether `pkt` matches an existing DNAT reverse-reply binding in `ns_id`
/// (before POSTROUTING rewrites its source back to the public DNAT address).
pub fn has_reverse_dnat_binding(ns_id: u64, pkt: &[u8]) -> bool {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let Some((_, _, proto, src_ip, dst_ip, sport, dport)) = extract_ipv4_tuple(pkt) else {
        return false;
    };
    let key = NatTuple {
        ns_id,
        proto,
        src_ip: src_ip.0,
        dst_ip: dst_ip.0,
        src_port: sport,
        dst_port: dport,
    };
    NAT_STATE.read().reply_slot(&key, NatKind::Dnat).is_some()
}

/// Look up the pre-DNAT original destination `(orig_dst_ip, orig_dst_port)` for
/// a connected socket tuple `(client_ip, client_port) -> (local_ip, local_port)`
/// in network namespace `ns_id` (`SOL_IP` / `SO_ORIGINAL_DST`).
pub fn lookup_original_dst(
    ns_id: u64,
    proto: u8,
    client_ip: Ipv4Addr,
    client_port: u16,
    local_ip: Ipv4Addr,
    local_port: u16,
) -> Option<(Ipv4Addr, u16)> {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let reply_key = NatTuple {
        ns_id,
        proto,
        src_ip: local_ip.0,
        dst_ip: client_ip.0,
        src_port: local_port,
        dst_port: client_port,
    };
    let state = NAT_STATE.read();
    let slot = state.reply_slot(&reply_key, NatKind::Dnat)?;
    Some((
        Ipv4Addr(slot.binding.orig.dst_ip),
        slot.binding.orig.dnat_port(),
    ))
}

/// Return the number of configured NAT rules in `ns_id`.
pub fn nat_rule_count(ns_id: u64) -> usize {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    let state = NAT_STATE.read();
    state
        .ns_configs
        .get(&ns_id)
        .map(|cfg| cfg.rules.len())
        .unwrap_or(0)
}

/// PREROUTING NAT hook (runs on validated ingress IPv4 packets before routing decision).
///
/// 1. If the packet is a reply to an existing SNAT/Masquerade binding, rewrites
///    destination `(dst_ip, dst_port)` back to the original internal source.
/// 2. Else if the packet matches an existing DNAT binding or DNAT rule, rewrites
///    destination `(dst_ip, dst_port)` to the DNAT target (deferring new DNAT
///    binding commit to [`commit_nat_binding`] until after firewall evaluation).
///
/// Runs entirely under `NAT_STATE.read()` — existing-binding hits refresh
/// `last_seen_ms` and protocol state atomically without taking the write lock.
pub fn apply_prerouting_nat(ns_id: u64, pkt: &mut [u8], now_ms: u64) -> NatPreroutingOutcome {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return NatPreroutingOutcome::Unmodified;
    }
    let Some((ihl, total_len, proto, src_ip, dst_ip, sport, dport, tcp_flags)) =
        extract_ipv4_tuple_with_flags(pkt)
    else {
        // Fail closed on fragments targeting a DNAT destination IP or active NAT ns.
        if is_ipv4_fragment(pkt) {
            let dst_ip = Ipv4Addr([pkt[16], pkt[17], pkt[18], pkt[19]]);
            let state = NAT_STATE.read();
            let matches_dnat_ip = state.ns_configs.get(&ns_id).is_some_and(|cfg| {
                cfg.rules
                    .as_slice()
                    .iter()
                    .any(|r| matches!(*r, NatRule::Dnat { dst_ip: d, .. } if d == dst_ip))
            });
            let has_snat_reply = state
                .by_reply
                .range(NatTuple::ns_min(ns_id)..=NatTuple::ns_max(ns_id))
                .any(|(k, &idx)| {
                    k.dst_ip == dst_ip.0
                        && state
                            .get_slot(idx)
                            .is_some_and(|s| s.binding.kind == NatKind::Snat)
                });
            if matches_dnat_ip || has_snat_reply {
                return NatPreroutingOutcome::Drop;
            }
        }
        return NatPreroutingOutcome::Unmodified;
    };
    let key = NatTuple {
        ns_id,
        proto,
        src_ip: src_ip.0,
        dst_ip: dst_ip.0,
        src_port: sport,
        dst_port: dport,
    };

    // Verify checksum lazily before mutating any binding state or taking any write lock.
    let mut cksum_verified: Option<bool> = None;
    let mut check_l4_cksum = || -> bool {
        *cksum_verified.get_or_insert_with(|| {
            verify_l4_checksum_parsed(pkt, ihl, total_len, proto, src_ip, dst_ip)
        })
    };

    let state = NAT_STATE.read();

    // 1. Reverse-SNAT/Masquerade on reply traffic (read-lock only).
    if let Some(slot) = state.reply_slot(&key, NatKind::Snat) {
        if !check_l4_cksum() {
            return NatPreroutingOutcome::Drop;
        }
        slot.record_hit(now_ms, proto, tcp_flags, true);
        let orig_src = Ipv4Addr(slot.binding.orig.src_ip);
        let orig_sport = slot.binding.orig.src_port;
        drop(state);
        return if rewrite_ipv4_packet_verified(
            pkt,
            ihl,
            total_len,
            proto,
            src_ip,
            orig_src,
            None,
            Some(orig_sport),
        ) {
            NatPreroutingOutcome::ReverseReply
        } else {
            NatPreroutingOutcome::Drop
        };
    }

    // An unmatched Echo Reply may be local traffic, but cannot start DNAT.
    if key.is_icmp() && key.dst_port != ECHO_REQUEST {
        return NatPreroutingOutcome::Unmodified;
    }

    // 2. Existing DNAT binding on forward traffic (read-lock only).
    if let Some(&idx) = state.by_orig.get(&key) {
        if let Some(slot) = state.get_slot(idx) {
            if slot.binding.kind == NatKind::Dnat {
                if !check_l4_cksum() {
                    return NatPreroutingOutcome::Drop;
                }
                slot.record_hit(now_ms, proto, tcp_flags, false);
                let target_ip = Ipv4Addr(slot.binding.translated.dst_ip);
                let target_port = slot.binding.translated.dnat_port();
                drop(state);
                return if rewrite_ipv4_packet_verified(
                    pkt,
                    ihl,
                    total_len,
                    proto,
                    src_ip,
                    target_ip,
                    None,
                    Some(target_port),
                ) {
                    NatPreroutingOutcome::DnatExisting
                } else {
                    NatPreroutingOutcome::Drop
                };
            }
        }
    }

    // 3. New DNAT rule evaluation (binding returned pending until firewall permits).
    let matched_dnat = state.ns_configs.get(&ns_id).and_then(|cfg| {
        cfg.rules.as_slice().iter().find_map(|rule| match *rule {
            NatRule::Dnat {
                proto: r_proto,
                dst_ip: r_dst,
                dst_port: r_dport,
                to_ip,
                to_port,
            } => {
                if (r_proto == 0 || r_proto == proto)
                    && r_dst == dst_ip
                    && (r_dport == 0 || r_dport == key.dnat_port())
                {
                    let final_port = if to_port == 0 {
                        key.dnat_port()
                    } else {
                        to_port
                    };
                    Some((to_ip, final_port))
                } else {
                    None
                }
            }
            _ => None,
        })
    });

    if let Some((to_ip, to_port)) = matched_dnat {
        if !check_l4_cksum() {
            return NatPreroutingOutcome::Drop;
        }
        let translated = NatTuple {
            dst_ip: to_ip.0,
            src_port: if key.is_icmp() { to_port } else { sport },
            dst_port: if key.is_icmp() { dport } else { to_port },
            ..key
        };
        let reply = translated.expected_reply();
        if state.has_binding_collision(&key, &reply) {
            return NatPreroutingOutcome::Drop;
        }
        let binding = NatBinding {
            kind: NatKind::Dnat,
            orig: key,
            translated,
            reply,
            last_seen_ms: now_ms,
            state: initial_nat_flow_state(proto, tcp_flags),
        };
        drop(state);
        return if rewrite_ipv4_packet_verified(
            pkt,
            ihl,
            total_len,
            proto,
            src_ip,
            to_ip,
            None,
            Some(to_port),
        ) {
            NatPreroutingOutcome::DnatPending(binding)
        } else {
            NatPreroutingOutcome::Drop
        };
    }

    NatPreroutingOutcome::Unmodified
}

/// POSTROUTING NAT hook (runs on egress / forwarded IPv4 packets once `out_ifindex`
/// and its primary IPv4 address `out_ip` are selected).
///
/// 1. If the packet is a reply to an existing DNAT binding, rewrites source
///    `(src_ip, src_port)` back to the original public destination (read-lock only).
/// 2. Else if the packet matches an existing SNAT/Masquerade binding, rewrites
///    source `(src_ip, src_port)` to the translated external address (read-lock only).
/// 3. Else verifies the L4 checksum before acquiring `NAT_STATE.write()` to allocate
///    a port and insert a new SNAT/Masquerade binding.
///
/// Fails closed (`NatPostroutingOutcome::Drop`) whenever a rule matches but
/// translation cannot succeed (preventing private-IP leaks).
pub fn apply_postrouting_nat(
    ns_id: u64,
    out_ifindex: u32,
    out_ip: Option<Ipv4Addr>,
    pkt: &mut [u8],
    now_ms: u64,
) -> NatPostroutingOutcome {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return NatPostroutingOutcome::Unmodified;
    }
    let Some((ihl, total_len, proto, src_ip, dst_ip, sport, dport, tcp_flags)) =
        extract_ipv4_tuple_with_flags(pkt)
    else {
        // Fail closed on fragmented packets matching an SNAT/Masquerade rule.
        if is_ipv4_fragment(pkt) {
            let src_ip = Ipv4Addr([pkt[12], pkt[13], pkt[14], pkt[15]]);
            let state = NAT_STATE.read();
            let matches_snat = state.ns_configs.get(&ns_id).is_some_and(|cfg| {
                cfg.rules.as_slice().iter().any(|rule| match *rule {
                    NatRule::Masquerade {
                        src_net,
                        prefix_len,
                        out_ifindex: rule_oif,
                    }
                    | NatRule::Snat {
                        src_net,
                        prefix_len,
                        out_ifindex: rule_oif,
                        ..
                    } => {
                        (rule_oif == 0 || rule_oif == out_ifindex)
                            && mask_v4_prefix(src_ip, prefix_len) == src_net
                    }
                    NatRule::Dnat { .. } => false,
                })
            });
            if matches_snat {
                return NatPostroutingOutcome::Drop;
            }
        }
        return NatPostroutingOutcome::Unmodified;
    };
    let key = NatTuple {
        ns_id,
        proto,
        src_ip: src_ip.0,
        dst_ip: dst_ip.0,
        src_port: sport,
        dst_port: dport,
    };

    // Helper to match an SNAT/Masquerade rule in `state`.
    let match_snat_rule = |state: &NatState| -> Option<Option<Ipv4Addr>> {
        state.ns_configs.get(&ns_id).and_then(|cfg| {
            cfg.rules.as_slice().iter().find_map(|rule| match *rule {
                NatRule::Masquerade {
                    src_net,
                    prefix_len,
                    out_ifindex: rule_oif,
                } => {
                    if (rule_oif == 0 || rule_oif == out_ifindex)
                        && mask_v4_prefix(src_ip, prefix_len) == src_net
                    {
                        Some(out_ip)
                    } else {
                        None
                    }
                }
                NatRule::Snat {
                    src_net,
                    prefix_len,
                    out_ifindex: rule_oif,
                    to_ip,
                } => {
                    if (rule_oif == 0 || rule_oif == out_ifindex)
                        && mask_v4_prefix(src_ip, prefix_len) == src_net
                    {
                        Some(Some(to_ip))
                    } else {
                        None
                    }
                }
                NatRule::Dnat { .. } => None,
            })
        })
    };

    // Phase 1: Read-lock fast path for existing bindings and rule pre-check.
    let matched_rule_opt: Option<Option<Ipv4Addr>> = {
        let state = NAT_STATE.read();

        // 1. Reverse-DNAT on reply traffic from internal server (read-lock only).
        if let Some(slot) = state.reply_slot(&key, NatKind::Dnat) {
            if !verify_l4_checksum_parsed(pkt, ihl, total_len, proto, src_ip, dst_ip) {
                return NatPostroutingOutcome::Drop;
            }
            slot.record_hit(now_ms, proto, tcp_flags, true);
            let orig_dst = Ipv4Addr(slot.binding.orig.dst_ip);
            let orig_dport = slot.binding.orig.dnat_port();
            drop(state);
            return if rewrite_ipv4_packet_verified(
                pkt,
                ihl,
                total_len,
                proto,
                orig_dst,
                dst_ip,
                Some(orig_dport),
                None,
            ) {
                NatPostroutingOutcome::Translated
            } else {
                NatPostroutingOutcome::Drop
            };
        }

        // 2. Existing SNAT/Masquerade binding on forward traffic (read-lock only).
        if let Some(&idx) = state.by_orig.get(&key) {
            if let Some(slot) = state.get_slot(idx) {
                if slot.binding.kind == NatKind::Snat {
                    if !verify_l4_checksum_parsed(pkt, ihl, total_len, proto, src_ip, dst_ip) {
                        return NatPostroutingOutcome::Drop;
                    }
                    slot.record_hit(now_ms, proto, tcp_flags, false);
                    let nat_src = Ipv4Addr(slot.binding.translated.src_ip);
                    let nat_sport = slot.binding.translated.src_port;
                    drop(state);
                    return if rewrite_ipv4_packet_verified(
                        pkt,
                        ihl,
                        total_len,
                        proto,
                        nat_src,
                        dst_ip,
                        Some(nat_sport),
                        None,
                    ) {
                        NatPostroutingOutcome::Translated
                    } else {
                        NatPostroutingOutcome::Drop
                    };
                }
            }
        }

        match_snat_rule(&state)
    };

    let Some(opt_nat_src) = matched_rule_opt else {
        return NatPostroutingOutcome::Unmodified;
    };

    // Never create forward state for an unmatched Echo Reply. When a source
    // rule matched, fail closed so the private source cannot escape untranslated.
    if key.is_icmp() && key.dst_port != ECHO_REQUEST {
        return NatPostroutingOutcome::Drop;
    }

    // Phase 2: Verify L4 checksum and egress IP BEFORE taking `NAT_STATE.write()`
    // so corrupt or unroutable packets never contend on the write lock or evict rows.
    if !verify_l4_checksum_parsed(pkt, ihl, total_len, proto, src_ip, dst_ip) {
        return NatPostroutingOutcome::Drop;
    }
    if opt_nat_src.filter(|&ip| is_valid_nat_host_ip(ip)).is_none() {
        return NatPostroutingOutcome::Drop;
    }

    // Phase 3: Write lock strictly for new SNAT/Masquerade binding creation.
    let mut state = lock_nat_write();

    // Re-check for concurrent creation while we dropped the read lock.
    if let Some(&idx) = state.by_orig.get(&key) {
        if let Some(slot) = state.get_slot(idx) {
            if slot.binding.kind == NatKind::Snat {
                slot.record_hit(now_ms, proto, tcp_flags, false);
                let nat_src = Ipv4Addr(slot.binding.translated.src_ip);
                let nat_sport = slot.binding.translated.src_port;
                drop(state);
                return if rewrite_ipv4_packet_verified(
                    pkt,
                    ihl,
                    total_len,
                    proto,
                    nat_src,
                    dst_ip,
                    Some(nat_sport),
                    None,
                ) {
                    NatPostroutingOutcome::Translated
                } else {
                    NatPostroutingOutcome::Drop
                };
            }
        }
    }

    let Some(opt_nat_src) = match_snat_rule(&state) else {
        return NatPostroutingOutcome::Unmodified;
    };
    let Some(nat_src) = opt_nat_src.filter(|&ip| is_valid_nat_host_ip(ip)) else {
        return NatPostroutingOutcome::Drop;
    };
    let Some(nat_sport) = state.alloc_snat_port(key, nat_src) else {
        return NatPostroutingOutcome::Drop;
    };
    let translated = key.with_snat(nat_src, nat_sport);
    let reply = translated.expected_reply();
    let binding = NatBinding {
        kind: NatKind::Snat,
        orig: key,
        translated,
        reply,
        last_seen_ms: now_ms,
        state: initial_nat_flow_state(proto, tcp_flags),
    };
    if !state.insert_binding(binding, now_ms) {
        return NatPostroutingOutcome::Drop;
    }
    NAT_ANY_ACTIVE.store(true, Ordering::Release);
    drop(state);

    if rewrite_ipv4_packet_verified(
        pkt,
        ihl,
        total_len,
        proto,
        nat_src,
        dst_ip,
        Some(nat_sport),
        None,
    ) {
        NatPostroutingOutcome::Translated
    } else {
        let mut st = lock_nat_write();
        st.remove_binding_pair(&binding.orig, &binding.reply);
        st.refresh_any_active();
        NatPostroutingOutcome::Drop
    }
}

/// Parse an IPv4 dotted-quad literal (`a.b.c.d`).
fn parse_ipv4_str(s: &str) -> Option<Ipv4Addr> {
    let mut octets = [0u8; 4];
    let mut idx = 0usize;
    for part in s.split('.') {
        if idx >= 4 {
            return None;
        }
        octets[idx] = part.parse::<u8>().ok()?;
        idx += 1;
    }
    if idx == 4 {
        Some(Ipv4Addr(octets))
    } else {
        None
    }
}

/// Parse an IPv4 CIDR string (`a.b.c.d/len`).
fn parse_cidr_str(s: &str) -> Option<(Ipv4Addr, u8)> {
    let (ip_str, pfx_str) = s.split_once('/')?;
    let ip = parse_ipv4_str(ip_str)?;
    let pfx = pfx_str.parse::<u8>().ok()?;
    if pfx > 32 {
        return None;
    }
    Some((ip, pfx))
}

/// Parse `a.b.c.d:port`.
fn parse_ip_port_str(s: &str) -> Option<(Ipv4Addr, u16)> {
    let (ip_str, port_str) = s.split_once(':')?;
    let ip = parse_ipv4_str(ip_str)?;
    let port = port_str.parse::<u16>().ok()?;
    Some((ip, port))
}

/// Try to handle a NAT / forwarding control command written to `/proc/net/firewall`.
///
/// Supported syntax:
/// - `forward on` / `forward off`
/// - `masquerade <src_cidr> [oif <ifindex>]`
/// - `snat <src_cidr> <to_ip> [oif <ifindex>]`
/// - `dnat <tcp|udp|icmp|any> <dst_ip:port> <to_ip:port>`
/// - `nat flush`
///
/// Returns `None` if `line` is not a NAT/forwarding command (so the caller falls
/// through to the standard firewall rule parser).
pub fn try_apply_nat_control_command(ns_id: u64, line: &str) -> Option<Result<(), NatError>> {
    let mut tokens = line.split_whitespace();
    let verb = tokens.next()?;
    match verb {
        "forward" => {
            let arg = match tokens.next() {
                Some(a) if tokens.next().is_none() => a,
                _ => return Some(Err(NatError::InvalidArgument)),
            };
            let enabled = match arg {
                "on" | "1" => true,
                "off" | "0" => false,
                _ => return Some(Err(NatError::InvalidArgument)),
            };
            Some(set_ip_forward(ns_id, enabled))
        }
        "masquerade" => {
            let Some((src_net, prefix_len)) = tokens.next().and_then(parse_cidr_str) else {
                return Some(Err(NatError::InvalidArgument));
            };
            let out_ifindex = match tokens.next() {
                None => 0,
                Some("oif") => match tokens.next().and_then(|s| s.parse::<u32>().ok()) {
                    Some(idx) if tokens.next().is_none() => idx,
                    _ => return Some(Err(NatError::InvalidArgument)),
                },
                _ => return Some(Err(NatError::InvalidArgument)),
            };
            Some(nat_add_rule(
                ns_id,
                NatRule::Masquerade {
                    src_net,
                    prefix_len,
                    out_ifindex,
                },
            ))
        }
        "snat" => {
            let Some((src_net, prefix_len)) = tokens.next().and_then(parse_cidr_str) else {
                return Some(Err(NatError::InvalidArgument));
            };
            let Some(to_ip) = tokens.next().and_then(parse_ipv4_str) else {
                return Some(Err(NatError::InvalidArgument));
            };
            let out_ifindex = match tokens.next() {
                None => 0,
                Some("oif") => match tokens.next().and_then(|s| s.parse::<u32>().ok()) {
                    Some(idx) if tokens.next().is_none() => idx,
                    _ => return Some(Err(NatError::InvalidArgument)),
                },
                _ => return Some(Err(NatError::InvalidArgument)),
            };
            Some(nat_add_rule(
                ns_id,
                NatRule::Snat {
                    src_net,
                    prefix_len,
                    out_ifindex,
                    to_ip,
                },
            ))
        }
        "dnat" => {
            let proto = match tokens.next() {
                Some("tcp") => Ipv4Proto::Tcp as u8,
                Some("udp") => Ipv4Proto::Udp as u8,
                Some("icmp") => Ipv4Proto::Icmp as u8,
                Some("any") => 0,
                _ => return Some(Err(NatError::InvalidArgument)),
            };
            let Some((dst_ip, dst_port)) = tokens.next().and_then(parse_ip_port_str) else {
                return Some(Err(NatError::InvalidArgument));
            };
            let Some((to_ip, to_port)) = tokens.next().and_then(parse_ip_port_str) else {
                return Some(Err(NatError::InvalidArgument));
            };
            if tokens.next().is_some() {
                return Some(Err(NatError::InvalidArgument));
            }
            Some(nat_add_rule(
                ns_id,
                NatRule::Dnat {
                    proto,
                    dst_ip,
                    dst_port,
                    to_ip,
                    to_port,
                },
            ))
        }
        "nat" => {
            if tokens.next() == Some("flush") && tokens.next().is_none() {
                nat_flush_ns(ns_id);
                Some(Ok(()))
            } else {
                Some(Err(NatError::InvalidArgument))
            }
        }
        _ => None,
    }
}

/// Format per-namespace IPv4 forwarding and NAT rules for `/proc/net/firewall`
/// (fallible, bounded by `max_bytes`, formatting outside `NAT_STATE` lock).
pub fn format_nat_status(ns_id: u64, max_bytes: usize) -> Result<String, NatError> {
    if max_bytes == 0 || !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return Ok(String::new());
    }
    let mut rules_snap: [Option<NatRule>; MAX_NAT_RULES_PER_NS] = [None; MAX_NAT_RULES_PER_NS];
    let mut rule_count = 0usize;
    let (ip_forward, active_bindings) = {
        let state = NAT_STATE.read();
        let Some(cfg) = state.ns_configs.get(&ns_id) else {
            return Ok(String::new());
        };
        for &r in cfg.rules.as_slice() {
            if rule_count < MAX_NAT_RULES_PER_NS {
                rules_snap[rule_count] = Some(r);
                rule_count += 1;
            }
        }
        let bindings = state.count_bindings_for_ns(ns_id);
        (cfg.ip_forward, bindings)
    };

    let mut out = String::new();
    let reserve = (rule_count.saturating_mul(80).saturating_add(64)).min(max_bytes);
    out.try_reserve(reserve).map_err(|_| NatError::NoMemory)?;

    let mut line = String::new();
    line.try_reserve(96).map_err(|_| NatError::NoMemory)?;
    let _ = writeln!(
        &mut line,
        "ip_forward: {} nat_rules: {} nat_bindings: {}",
        if ip_forward { 1 } else { 0 },
        rule_count,
        active_bindings
    );
    if line.len() <= max_bytes {
        out.try_reserve(line.len())
            .map_err(|_| NatError::NoMemory)?;
        out.push_str(&line);
    }

    for rule in rules_snap[..rule_count].iter().flatten() {
        line.clear();
        match *rule {
            NatRule::Masquerade {
                src_net,
                prefix_len,
                out_ifindex,
            } => {
                let _ = writeln!(
                    &mut line,
                    "nat masquerade {}.{}.{}.{}/{} oif {}",
                    src_net.0[0], src_net.0[1], src_net.0[2], src_net.0[3], prefix_len, out_ifindex
                );
            }
            NatRule::Snat {
                src_net,
                prefix_len,
                out_ifindex,
                to_ip,
            } => {
                let _ = writeln!(
                    &mut line,
                    "nat snat {}.{}.{}.{}/{} -> {}.{}.{}.{} oif {}",
                    src_net.0[0],
                    src_net.0[1],
                    src_net.0[2],
                    src_net.0[3],
                    prefix_len,
                    to_ip.0[0],
                    to_ip.0[1],
                    to_ip.0[2],
                    to_ip.0[3],
                    out_ifindex
                );
            }
            NatRule::Dnat {
                proto,
                dst_ip,
                dst_port,
                to_ip,
                to_port,
            } => {
                let _ = writeln!(
                    &mut line,
                    "nat dnat proto={} {}.{}.{}.{}:{} -> {}.{}.{}.{}:{}",
                    proto,
                    dst_ip.0[0],
                    dst_ip.0[1],
                    dst_ip.0[2],
                    dst_ip.0[3],
                    dst_port,
                    to_ip.0[0],
                    to_ip.0[1],
                    to_ip.0[2],
                    to_ip.0[3],
                    to_port
                );
            }
        }
        if out.len().saturating_add(line.len()) > max_bytes {
            break;
        }
        out.try_reserve(line.len())
            .map_err(|_| NatError::NoMemory)?;
        out.push_str(&line);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn lock_nat_test_serial() -> spin::MutexGuard<'static, ()> {
    tests::NAT_TEST_SERIAL.lock()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipv4::{build_ipv4_header, parse_ipv4};
    use crate::udp::{build_udp_datagram, parse_udp};

    pub(super) static NAT_TEST_SERIAL: spin::Mutex<()> = spin::Mutex::new(());

    fn make_udp_ipv4_packet(
        src: Ipv4Addr,
        dst: Ipv4Addr,
        sport: u16,
        dport: u16,
        payload: &[u8],
    ) -> alloc::vec::Vec<u8> {
        let udp = build_udp_datagram(src, dst, sport, dport, payload).expect("build udp");
        let ip = build_ipv4_header(src, dst, Ipv4Proto::Udp, udp.len() as u16, 64);
        let mut pkt = alloc::vec::Vec::new();
        pkt.extend_from_slice(&ip);
        pkt.extend_from_slice(udp.as_slice());
        pkt
    }

    fn echo(src: Ipv4Addr, dst: Ipv4Addr, kind: u8, id: u16) -> [u8; 28] {
        let mut pkt = [0; 28];
        pkt[..20].copy_from_slice(&build_ipv4_header(src, dst, Ipv4Proto::Icmp, 8, 64));
        pkt[20] = kind;
        pkt[24..26].copy_from_slice(&id.to_be_bytes());
        pkt[27] = 1;
        let sum = compute_checksum(&pkt[20..], 8);
        pkt[22..24].copy_from_slice(&sum.to_be_bytes());
        pkt
    }

    #[cfg(feature = "conntrack")]
    #[test]
    fn nat_echo_snat_checks_conntrack_in_the_actual_reply_direction() {
        use crate::conntrack::{conntrack_table, ct_process_icmp, GLOBAL_CONNTRACK_TEST_LOCK};

        let _serial = GLOBAL_CONNTRACK_TEST_LOCK.lock();
        let ns = 916_204;
        let public = Ipv4Addr([192, 0, 2, 10]);
        let peer = Ipv4Addr([198, 51, 100, 6]);
        let request = NatTuple {
            ns_id: ns,
            proto: Ipv4Proto::Icmp as u8,
            src_ip: [10, 0, 0, 2],
            dst_ip: peer.0,
            src_port: 0x1234,
            dst_port: ECHO_REQUEST,
        };
        let mut state = NatState::new();
        let id = request.src_port;
        for (src, dst, kind) in [(public, peer, 8), (peer, public, 0)] {
            assert_eq!(state.alloc_snat_port(request, public), Some(id));
            let result = ct_process_icmp(ns, src, dst, kind, 0, id, 8, 100);
            assert!(!result.resource_exhausted);
            let chosen = state.alloc_snat_port(request, public).unwrap();
            assert_eq!(conntrack_table().drain_ns(ns), 1);
            assert_ne!(chosen, id, "existing Echo type {kind} must reserve its ID");
        }
    }

    #[test]
    fn nat_echo_snat_only_replies_reverse_and_only_requests_create_state() {
        let _serial = NAT_TEST_SERIAL.lock();
        let ns = 916_201;
        let private = Ipv4Addr([10, 0, 0, 2]);
        let public = Ipv4Addr([192, 0, 2, 10]);
        let peer = Ipv4Addr([198, 51, 100, 6]);
        let net = Ipv4Addr([10, 0, 0, 0]);
        let id = 0x1234;
        for rule in [
            NatRule::Snat {
                src_net: net,
                prefix_len: 24,
                out_ifindex: 0,
                to_ip: public,
            },
            NatRule::Masquerade {
                src_net: net,
                prefix_len: 24,
                out_ifindex: 0,
            },
        ] {
            nat_add_rule(ns, rule).unwrap();
            let mut orphan = echo(private, peer, 0, id);
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut orphan, 10),
                NatPostroutingOutcome::Drop
            );
            assert_eq!(orphan, echo(private, peer, 0, id));
            assert_eq!(NAT_STATE.read().count_bindings_for_ns(ns), 0);

            // A malformed Echo code cannot bypass a matching source policy
            // by looking like an unsupported protocol.
            let mut malformed = echo(private, peer, 8, id);
            malformed[21] = 1;
            malformed[22..24].fill(0);
            let checksum = compute_checksum(&malformed[20..], 8);
            malformed[22..24].copy_from_slice(&checksum.to_be_bytes());
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut malformed, 11),
                NatPostroutingOutcome::Drop
            );
            assert_eq!(NAT_STATE.read().count_bindings_for_ns(ns), 0);

            let mut request = echo(private, peer, 8, id);
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut request, 20),
                NatPostroutingOutcome::Translated
            );
            assert_eq!(request, echo(public, peer, 8, id));
            let mut incoming = echo(peer, public, 8, id);
            assert!(matches!(
                apply_prerouting_nat(ns, &mut incoming, 30),
                NatPreroutingOutcome::Unmodified
            ));
            assert_eq!(incoming, echo(peer, public, 8, id));
            {
                let state = NAT_STATE.read();
                let (&key, &idx) = state
                    .by_orig
                    .range(NatTuple::ns_min(ns)..=NatTuple::ns_max(ns))
                    .next()
                    .unwrap();
                let slot = state.get_slot(idx).unwrap();
                assert_eq!((key.src_port, key.dst_port), (id, 0x0800));
                assert_eq!(
                    (slot.binding.reply.src_port, slot.binding.reply.dst_port),
                    (id, 0)
                );
                assert_eq!(slot.current_state(), NatFlowState::Unreplied);
                assert_eq!(slot.last_seen(), 20);
            }

            // A second client with the same identifier must reserve a distinct
            // reply key. Both legitimate replies must restore the original ID.
            let other = Ipv4Addr([10, 0, 0, 3]);
            let mut second = echo(other, peer, 8, id);
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut second, 40),
                NatPostroutingOutcome::Translated
            );
            let translated_id = u16::from_be_bytes([second[24], second[25]]);
            assert_ne!(translated_id, id);
            for (client, wire_id) in [(private, id), (other, translated_id)] {
                let mut reply = echo(peer, public, 0, wire_id);
                assert!(apply_prerouting_nat(ns, &mut reply, 50).is_reverse_reply());
                assert_eq!(reply, echo(peer, client, 0, id));
            }
            nat_drain_ns(ns);
        }
    }

    #[test]
    fn nat_echo_dnat_preserves_and_remaps_identifiers_without_reversing_requests() {
        let _serial = NAT_TEST_SERIAL.lock();
        let ns = 916_202;
        let client = Ipv4Addr([198, 51, 100, 3]);
        let public = Ipv4Addr([192, 0, 2, 5]);
        let server = Ipv4Addr([10, 0, 0, 8]);
        let id = 0x3456;
        for (match_id, to_id) in [(0, 0), (id, 0x4567)] {
            nat_add_rule(
                ns,
                NatRule::Dnat {
                    proto: Ipv4Proto::Icmp as u8,
                    dst_ip: public,
                    dst_port: match_id,
                    to_ip: server,
                    to_port: to_id,
                },
            )
            .unwrap();
            let mut orphan = echo(client, public, 0, id);
            assert!(matches!(
                apply_prerouting_nat(ns, &mut orphan, 1),
                NatPreroutingOutcome::Unmodified
            ));
            assert_eq!(orphan, echo(client, public, 0, id));
            assert_eq!(NAT_STATE.read().count_bindings_for_ns(ns), 0);

            let target_id = if to_id == 0 { id } else { to_id };
            let mut request = echo(client, public, 8, id);
            let pending = apply_prerouting_nat(ns, &mut request, 2)
                .pending_binding()
                .unwrap();
            assert_eq!(request, echo(client, server, 8, target_id));
            assert!(commit_nat_binding(pending));
            let mut again = echo(client, public, 8, id);
            assert!(matches!(
                apply_prerouting_nat(ns, &mut again, 3),
                NatPreroutingOutcome::DnatExisting
            ));
            assert_eq!(again, request);

            let mut wrong = echo(server, client, 8, target_id);
            assert!(!has_reverse_dnat_binding(ns, &wrong));
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut wrong, 4),
                NatPostroutingOutcome::Unmodified
            );
            assert_eq!(wrong, echo(server, client, 8, target_id));
            let mut reply = echo(server, client, 0, target_id);
            assert!(has_reverse_dnat_binding(ns, &reply));
            assert_eq!(
                apply_postrouting_nat(ns, 2, Some(public), &mut reply, 5),
                NatPostroutingOutcome::Translated
            );
            assert_eq!(reply, echo(public, client, 0, id));
            nat_drain_ns(ns);
        }
    }

    #[test]
    fn nat_shared_growth_is_unowned_and_last_binding_releases_slab() {
        let _serial = NAT_TEST_SERIAL.lock();
        let owner = crate::TestHeapOwner::enter(916_203);
        let base = 916_210;
        for i in 0..17u8 {
            let ns = base + i as u64;
            nat_add_rule(
                ns,
                NatRule::Masquerade {
                    src_net: Ipv4Addr([10, 0, 0, 0]),
                    prefix_len: 24,
                    out_ifindex: 0,
                },
            )
            .unwrap();
            assert!(commit_nat_binding(mk_test_binding(
                ns,
                Ipv4Proto::Udp as u8,
                [10, 0, 0, i + 1],
                1200,
                1200,
                10,
                NatFlowState::Unreplied
            )));
        }
        {
            let state = NAT_STATE.read();
            assert!(state.slots.len() >= 17);
            assert!(state.by_orig.len() >= 17 && state.by_reply.len() >= 17);
            assert!(state.ns_queues.len() >= 17 && state.src_queues.len() >= 17);
            owner.assert_bytes(0);
        }
        for i in 0..17 {
            nat_drain_ns(base + i);
        }
        let state = NAT_STATE.read();
        assert!(state.by_orig.is_empty() && state.by_reply.is_empty());
        assert_eq!(state.slots.capacity(), 0);
        assert_eq!(state.free_head, LIST_NONE);
        owner.assert_bytes(0);
    }

    #[test]
    fn nat_masquerade_forward_and_reverse_reply_with_checksums() {
        let _serial = NAT_TEST_SERIAL.lock();
        mm::publish_heap_budgets();
        let ns_id = 910_001;
        nat_drain_ns(ns_id);

        let (oif_a, _oif_b) =
            crate::veth::create_veth_pair(ns_id, "nat0", ns_id, "nat1").expect("create nat veth");
        set_ip_forward(ns_id, true).expect("enable forward");
        assert!(is_ip_forward_enabled(ns_id));
        let cmd = alloc::format!("masquerade 10.200.0.0/24 oif {}", oif_a);
        try_apply_nat_control_command(ns_id, &cmd)
            .expect("recognized command")
            .expect("add masquerade rule");

        let client_ip = Ipv4Addr([10, 200, 0, 2]);
        let router_ext_ip = Ipv4Addr([10, 0, 2, 15]);
        let server_ip = Ipv4Addr([10, 0, 2, 100]);

        // Outbound packet from client -> server gets Masqueraded to router_ext_ip.
        let mut out_pkt = make_udp_ipv4_packet(client_ip, server_ip, 50000, 8080, b"hello-nat");
        assert_eq!(
            apply_postrouting_nat(ns_id, oif_a, Some(router_ext_ip), &mut out_pkt, 1_000),
            NatPostroutingOutcome::Translated
        );
        // Masquerade without egress IP must fail closed (Drop), never leaking raw private IP.
        let mut no_ip_pkt = make_udp_ipv4_packet(client_ip, server_ip, 50001, 8080, b"noleak");
        assert_eq!(
            apply_postrouting_nat(ns_id, oif_a, None, &mut no_ip_pkt, 1_000),
            NatPostroutingOutcome::Drop
        );
        let (ip_hdr, _, l4) = parse_ipv4(&out_pkt).expect("valid rewritten IPv4");
        assert_eq!(ip_hdr.src, router_ext_ip);
        assert_eq!(ip_hdr.dst, server_ip);
        let (udp_hdr, body) = parse_udp(l4, ip_hdr.src, ip_hdr.dst).expect("valid rewritten UDP");
        assert_eq!(udp_hdr.src_port, 50000);
        assert_eq!(udp_hdr.dst_port, 8080);
        assert_eq!(body, b"hello-nat");

        // Reply packet from server -> router_ext_ip gets reverse-translated back to client_ip.
        let mut reply_pkt =
            make_udp_ipv4_packet(server_ip, router_ext_ip, 8080, 50000, b"reply-ok");
        assert!(apply_prerouting_nat(ns_id, &mut reply_pkt, 1_500).is_reverse_reply());
        let (rip_hdr, _, rl4) = parse_ipv4(&reply_pkt).expect("valid reverse IPv4");
        assert_eq!(rip_hdr.src, server_ip);
        assert_eq!(rip_hdr.dst, client_ip);
        let (rudp_hdr, rbody) =
            parse_udp(rl4, rip_hdr.src, rip_hdr.dst).expect("valid reverse UDP");
        assert_eq!(rudp_hdr.src_port, 8080);
        assert_eq!(rudp_hdr.dst_port, 50000);
        assert_eq!(rbody, b"reply-ok");

        // Second internal host using the SAME source port gets a collision-free ephemeral port!
        let client2_ip = Ipv4Addr([10, 200, 0, 3]);
        let mut out2 = make_udp_ipv4_packet(client2_ip, server_ip, 50000, 8080, b"host2");
        assert_eq!(
            apply_postrouting_nat(ns_id, oif_a, Some(router_ext_ip), &mut out2, 2_000),
            NatPostroutingOutcome::Translated
        );
        let (ip2, _, l42) = parse_ipv4(&out2).expect("valid host2 IPv4");
        let (udp2, _) = parse_udp(l42, ip2.src, ip2.dst).expect("valid host2 UDP");
        assert_ne!(udp2.src_port, 50000);
        assert!(udp2.src_port >= NAT_PORT_MIN);

        // Sweep expires unreplied UDP after NAT_UDP_UNREPLIED_TTL_MS (30s) while
        // keeping the replied UDP binding alive until NAT_UDP_REPLIED_TTL_MS (180s).
        assert_eq!(nat_sweep(2_000 + NAT_UDP_UNREPLIED_TTL_MS + 1), 1);
        assert_eq!(nat_sweep(1_500 + NAT_UDP_REPLIED_TTL_MS + 1), 1);
        nat_drain_ns(ns_id);
        let _ = crate::veth::delete_veth_link(ns_id, oif_a);
    }

    #[test]
    fn nat_dnat_forward_and_reverse_reply() {
        let _serial = NAT_TEST_SERIAL.lock();
        mm::publish_heap_budgets();
        let ns_id = 910_002;
        nat_drain_ns(ns_id);

        try_apply_nat_control_command(ns_id, "dnat udp 10.0.2.15:8080 10.200.0.2:80")
            .expect("recognized dnat")
            .expect("add dnat");

        let ext_client = Ipv4Addr([192, 168, 1, 50]);
        let pub_ip = Ipv4Addr([10, 0, 2, 15]);
        let internal_srv = Ipv4Addr([10, 200, 0, 2]);

        let mut req = make_udp_ipv4_packet(ext_client, pub_ip, 44444, 8080, b"ping");
        let pending = apply_prerouting_nat(ns_id, &mut req, 500)
            .pending_binding()
            .expect("dnat pending binding before firewall commit");
        // Before commit, reverse-DNAT must not exist yet (prevents pre-firewall bypass).
        let mut resp = make_udp_ipv4_packet(internal_srv, ext_client, 80, 44444, b"pong");
        assert!(!has_reverse_dnat_binding(ns_id, &resp));
        assert!(commit_nat_binding(pending));
        assert!(has_reverse_dnat_binding(ns_id, &resp));
        assert_eq!(
            lookup_original_dst(
                ns_id,
                Ipv4Proto::Udp as u8,
                ext_client,
                44444,
                internal_srv,
                80
            ),
            Some((pub_ip, 8080))
        );
        assert_eq!(nat_rule_count(ns_id), 1);

        let (ip_hdr, _, l4) = parse_ipv4(&req).expect("valid dnat IPv4");
        assert_eq!(ip_hdr.dst, internal_srv);
        let (udp_hdr, _) = parse_udp(l4, ip_hdr.src, ip_hdr.dst).expect("valid dnat UDP");
        assert_eq!(udp_hdr.dst_port, 80);

        assert_eq!(
            apply_postrouting_nat(ns_id, 2, Some(pub_ip), &mut resp, 600),
            NatPostroutingOutcome::Translated
        );
        let (rip, _, rl4) = parse_ipv4(&resp).expect("valid reverse dnat IPv4");
        assert_eq!(rip.src, pub_ip);
        let (rudp, _) = parse_udp(rl4, rip.src, rip.dst).expect("valid reverse dnat UDP");
        assert_eq!(rudp.src_port, 8080);

        nat_drain_ns(ns_id);
    }

    #[test]
    fn nat_non_root_accounting_range_eviction_and_cursor_drain() {
        mm::publish_heap_budgets();
        let mut st = NatState::new();
        let mk = |ns_id: u64, sport: u16, ts: u64| {
            let orig = NatTuple {
                ns_id,
                proto: Ipv4Proto::Udp as u8,
                src_ip: [10, 0, (ns_id & 0xff) as u8, 2],
                dst_ip: [198, 51, 100, 1],
                src_port: sport,
                dst_port: 53,
            };
            let translated = NatTuple {
                src_ip: [192, 0, 2, 1],
                src_port: sport,
                ..orig
            };
            let reply = NatTuple {
                ns_id,
                proto: Ipv4Proto::Udp as u8,
                src_ip: [198, 51, 100, 1],
                dst_ip: [192, 0, 2, 1],
                src_port: 53,
                dst_port: sport,
            };
            NatBinding {
                kind: NatKind::Snat,
                orig,
                translated,
                reply,
                last_seen_ms: ts,
                state: NatFlowState::Unreplied,
            }
        };

        // Insert 10 root bindings + 40 ns=1 bindings + 10 ns=2 bindings (exercises >32 batch drain).
        for p in 1000..1010u16 {
            assert!(st.insert_binding(mk(0, p, p as u64), p as u64));
        }
        for p in 2000..2040u16 {
            assert!(st.insert_binding(mk(1, p, p as u64), p as u64));
        }
        for p in 3000..3010u16 {
            assert!(st.insert_binding(mk(2, p, p as u64), p as u64));
        }
        assert_eq!(st.count_bindings_for_ns(0), 10);
        assert_eq!(st.count_bindings_for_ns(1), 40);
        assert_eq!(st.count_bindings_for_ns(2), 10);
        assert_eq!(st.count_non_root_bindings(), 50);

        // Evict oldest in ns=1 and oldest across non-root namespaces (must never touch root ns=0).
        assert!(st.evict_oldest_for_ns(1, 5_000));
        assert_eq!(st.count_bindings_for_ns(1), 39);
        assert_eq!(st.count_non_root_bindings(), 49);
        assert!(st.evict_oldest_non_root(5_000));
        assert_eq!(st.count_bindings_for_ns(1), 38);
        assert_eq!(st.count_bindings_for_ns(0), 10);
        assert_eq!(st.count_non_root_bindings(), 48);

        // Multi-batch cursor drain on ns=1 (>32 entries) leaves root and ns=2 intact.
        drain_bindings_for_ns(&mut st, 1);
        assert_eq!(st.count_bindings_for_ns(1), 0);
        assert_eq!(st.count_bindings_for_ns(0), 10);
        assert_eq!(st.count_bindings_for_ns(2), 10);
        assert_eq!(st.count_non_root_bindings(), 10);

        // Predicate drain across remaining entries keeps root count consistent.
        let removed = drain_bindings_matching(&mut st, |k, _| k.ns_id == 2);
        assert_eq!(removed, 10);
        assert_eq!(st.count_non_root_bindings(), 0);
        assert_eq!(st.by_orig.len(), 10);
        assert_eq!(st.by_reply.len(), 10);
    }

    fn make_tcp_ipv4_packet(
        src: Ipv4Addr,
        dst: Ipv4Addr,
        sport: u16,
        dport: u16,
        flags: u8,
        payload: &[u8],
    ) -> alloc::vec::Vec<u8> {
        let tcp_len = 20 + payload.len();
        let mut tcp = alloc::vec![0u8; tcp_len];
        tcp[0..2].copy_from_slice(&sport.to_be_bytes());
        tcp[2..4].copy_from_slice(&dport.to_be_bytes());
        tcp[12] = 5 << 4; // 20-byte header
        tcp[13] = flags;
        tcp[14..16].copy_from_slice(&65535u16.to_be_bytes());
        tcp[20..].copy_from_slice(payload);
        let cksum = compute_tcp_checksum(src, dst, &tcp);
        tcp[16..18].copy_from_slice(&cksum.to_be_bytes());
        let ip = build_ipv4_header(src, dst, Ipv4Proto::Tcp, tcp.len() as u16, 64);
        let mut pkt = alloc::vec::Vec::new();
        pkt.extend_from_slice(&ip);
        pkt.extend_from_slice(&tcp);
        pkt
    }

    fn mk_test_binding(
        ns_id: u64,
        proto: u8,
        src_ip: [u8; 4],
        sport: u16,
        nat_sport: u16,
        ts: u64,
        state: NatFlowState,
    ) -> NatBinding {
        let orig = NatTuple {
            ns_id,
            proto,
            src_ip,
            dst_ip: [198, 51, 100, 1],
            src_port: sport,
            dst_port: 80,
        };
        let translated = NatTuple {
            ns_id,
            proto,
            src_ip: [192, 0, 2, 1],
            dst_ip: [198, 51, 100, 1],
            src_port: nat_sport,
            dst_port: 80,
        };
        let reply = NatTuple {
            ns_id,
            proto,
            src_ip: [198, 51, 100, 1],
            dst_ip: [192, 0, 2, 1],
            src_port: 80,
            dst_port: nat_sport,
        };
        NatBinding {
            kind: NatKind::Snat,
            orig,
            translated,
            reply,
            last_seen_ms: ts,
            state,
        }
    }

    #[test]
    fn nat_eviction_is_constant_time_and_hits_skip_write_lock() {
        let _serial = NAT_TEST_SERIAL.lock();
        mm::publish_heap_budgets();

        // 1. O(1) eviction visit count across distinct table sizes (64 vs 512):
        // inserting past full capacity must visit a constant number of rows.
        for cap in [64usize, 512usize] {
            let per_src = cap / 8;
            let mut st = NatState::with_limits(cap, cap / 4, per_src);
            for i in 0..cap {
                let src_idx = (i / per_src) as u8;
                let port = 10_000 + (i as u16);
                let b = mk_test_binding(
                    0,
                    Ipv4Proto::Udp as u8,
                    [10, 10, src_idx, 2],
                    port,
                    port,
                    1_000 + i as u64,
                    NatFlowState::Unreplied,
                );
                assert!(st.insert_binding(b, 1_000 + i as u64));
            }
            assert_eq!(st.by_orig.len(), cap);
            st.evict_visits = 0;

            // Insert one more from a fresh source -> hits global cap and evicts in O(1).
            let extra = mk_test_binding(
                0,
                Ipv4Proto::Udp as u8,
                [10, 10, 99, 2],
                40_000,
                40_000,
                5_000,
                NatFlowState::Unreplied,
            );
            assert!(st.insert_binding(extra, 5_000));
            assert_eq!(st.by_orig.len(), cap);
            assert!(
                st.evict_visits <= MAX_EXPIRED_HEAD_PROBES + 2,
                "expected O(1) eviction visits for cap={cap}, got {}",
                st.evict_visits
            );
        }

        // 2. Hits on existing SNAT/DNAT bindings (forward + reply) and corrupt packets
        // must NEVER take `NAT_STATE.write()`, and draining all NAT state must clear
        // `NAT_ANY_ACTIVE`.
        let ns_id = 910_101;
        nat_drain_ns(ns_id);
        let (oif, _peer) = crate::veth::create_veth_pair(ns_id, "natev0", ns_id, "natev1")
            .expect("create nat eviction veth");
        let client_ip = Ipv4Addr([10, 201, 0, 2]);
        let ext_ip = Ipv4Addr([10, 0, 2, 16]);
        let server_ip = Ipv4Addr([10, 0, 2, 101]);
        nat_add_rule(
            ns_id,
            NatRule::Masquerade {
                src_net: Ipv4Addr([10, 201, 0, 0]),
                prefix_len: 24,
                out_ifindex: oif,
            },
        )
        .expect("add masq");

        // Corrupt packet matching SNAT rule must fail closed BEFORE taking write lock.
        let mut bad_pkt = make_udp_ipv4_packet(client_ip, server_ip, 51000, 8080, b"corrupt");
        let last = bad_pkt.len() - 1;
        bad_pkt[last] ^= 0xff;
        let writes_before = nat_write_lock_acquires();
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut bad_pkt, 1_000),
            NatPostroutingOutcome::Drop
        );
        assert_eq!(
            nat_write_lock_acquires(),
            writes_before,
            "corrupt packet must not acquire NAT_STATE write lock"
        );

        // First valid forward packet creates the binding (1 write lock).
        let mut p1 = make_udp_ipv4_packet(client_ip, server_ip, 51001, 8080, b"first");
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut p1, 1_000),
            NatPostroutingOutcome::Translated
        );

        // Subsequent forward & reply hits must take ZERO write locks.
        let writes_after_create = nat_write_lock_acquires();
        let mut p2 = make_udp_ipv4_packet(client_ip, server_ip, 51001, 8080, b"second");
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut p2, 2_000),
            NatPostroutingOutcome::Translated
        );
        let mut r1 = make_udp_ipv4_packet(server_ip, ext_ip, 8080, 51001, b"reply");
        assert!(apply_prerouting_nat(ns_id, &mut r1, 2_500).is_reverse_reply());
        assert_eq!(
            nat_write_lock_acquires(),
            writes_after_create,
            "existing binding forward and reply hits must use read lock only"
        );

        nat_drain_ns(ns_id);
        let _ = crate::veth::veth_drain_ns(ns_id);
        // Verify NAT_ANY_ACTIVE resets once no configs or bindings remain anywhere.
        let empty = {
            let st = NAT_STATE.read();
            st.ns_configs.is_empty() && st.by_orig.is_empty()
        };
        if empty {
            assert!(!NAT_ANY_ACTIVE.load(Ordering::Acquire));
        }
    }

    #[test]
    fn nat_per_source_quota_and_state_protection_preserve_replied_tcp() {
        mm::publish_heap_budgets();
        let cap = 256usize;
        let per_src = cap / 8; // 32 per source
        let mut st = NatState::with_limits(cap, cap / 4, per_src);

        // Source B creates 1 TCP binding and receives a reply (Replied -> protected).
        let src_b = [10, 20, 0, 2];
        let b_binding = mk_test_binding(
            0,
            Ipv4Proto::Tcp as u8,
            src_b,
            40_001,
            40_001,
            1_000,
            NatFlowState::Unreplied,
        );
        assert!(st.insert_binding(b_binding, 1_000));
        // Simulate reply hit under read lock advancing state to Replied (and then Established).
        let b_slot = *st.by_orig.get(&b_binding.orig).expect("B present");
        st.get_slot(b_slot).unwrap().record_hit(
            1_010,
            Ipv4Proto::Tcp as u8,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            true,
        );
        assert_eq!(
            st.get_slot(b_slot).unwrap().current_state(),
            NatFlowState::Replied
        );

        // 1. Source A floods > cap (512) UDP flows in ns 0: per-source quota caps
        // source A to `per_src` and evicts only source A's own unreplied flows.
        let src_a = [10, 20, 0, 1];
        for i in 0..512u16 {
            let flood = mk_test_binding(
                0,
                Ipv4Proto::Udp as u8,
                src_a,
                20_000 + i,
                20_000 + i,
                2_000 + i as u64,
                NatFlowState::Unreplied,
            );
            assert!(st.insert_binding(flood, 2_000 + i as u64));
        }
        assert_eq!(st.count_bindings_for_src(0, src_a), per_src);
        assert!(
            st.by_orig.get(&b_binding.orig).is_some(),
            "source A flood must never evict source B's replied TCP binding"
        );

        // 2. Even when 8 distinct sources fill the entire ns 0 table (`cap` rows)
        // with unreplied UDP flows and overflow it, source B's replied TCP binding
        // is lazily moved to Protected and survives while an unreplied flow is evicted.
        let mut port = 30_000u16;
        for src_id in 10u8..20u8 {
            for _ in 0..per_src {
                port += 1;
                let flood = mk_test_binding(
                    0,
                    Ipv4Proto::Udp as u8,
                    [10, 21, src_id, 2],
                    port,
                    port,
                    5_000 + port as u64,
                    NatFlowState::Unreplied,
                );
                let _ = st.insert_binding(flood, 5_000 + port as u64);
            }
        }
        assert_eq!(st.by_orig.len(), cap);
        assert!(
            st.by_orig.get(&b_binding.orig).is_some(),
            "multi-source unreplied flood must not evict source B's replied TCP binding"
        );

        // 3. When all slots are protected (TcpEstablished) and unexpired, a new flow
        // must be refused rather than evicting any established binding.
        let mut full_prot = NatState::with_limits(16, 4, 8);
        for i in 0..16u16 {
            let src = [10, 30, (i / 8) as u8, 2];
            let est = mk_test_binding(
                0,
                Ipv4Proto::Tcp as u8,
                src,
                1000 + i,
                1000 + i,
                1_000,
                NatFlowState::TcpEstablished,
            );
            assert!(full_prot.insert_binding(est, 1_000));
        }
        let intruder = mk_test_binding(
            0,
            Ipv4Proto::Udp as u8,
            [10, 30, 9, 2],
            9999,
            9999,
            2_000,
            NatFlowState::Unreplied,
        );
        assert!(
            !full_prot.insert_binding(intruder, 2_000),
            "must refuse new flow when all existing bindings are live established"
        );
        assert_eq!(full_prot.by_orig.len(), 16);
    }

    #[test]
    fn nat_eviction_priority_prefers_expired_then_unreplied_then_closing() {
        mm::publish_heap_budgets();
        let mut st = NatState::with_limits(4, 4, 4);
        let src = [10, 40, 0, 2];

        let b_est = mk_test_binding(
            0,
            Ipv4Proto::Tcp as u8,
            src,
            5001,
            5001,
            100_000,
            NatFlowState::TcpEstablished,
        );
        let b_closing = mk_test_binding(
            0,
            Ipv4Proto::Tcp as u8,
            src,
            5002,
            5002,
            100_000,
            NatFlowState::Closing,
        );
        let b_unreplied = mk_test_binding(
            0,
            Ipv4Proto::Udp as u8,
            src,
            5003,
            5003,
            100_000,
            NatFlowState::Unreplied,
        );
        let b_expired = mk_test_binding(
            0,
            Ipv4Proto::Udp as u8,
            src,
            5004,
            5004,
            1_000, // expired at now=100_000 (>30s)
            NatFlowState::Unreplied,
        );

        assert!(st.insert_binding(b_est, 100_000));
        assert!(st.insert_binding(b_closing, 100_000));
        assert!(st.insert_binding(b_unreplied, 100_000));
        assert!(st.insert_binding(b_expired, 100_000));

        // 1st eviction at t=100_000 must pick b_expired (even though b_unreplied was inserted earlier).
        assert!(st.evict_oldest_for_src(0, src, 100_000));
        assert!(st.by_orig.get(&b_expired.orig).is_none());
        assert!(st.by_orig.get(&b_unreplied.orig).is_some());
        assert!(st.by_orig.get(&b_closing.orig).is_some());
        assert!(st.by_orig.get(&b_est.orig).is_some());

        // 2nd eviction must pick b_unreplied before b_closing.
        assert!(st.evict_oldest_for_src(0, src, 100_000));
        assert!(st.by_orig.get(&b_unreplied.orig).is_none());
        assert!(st.by_orig.get(&b_closing.orig).is_some());
        assert!(st.by_orig.get(&b_est.orig).is_some());

        // 3rd eviction must pick b_closing.
        assert!(st.evict_oldest_for_src(0, src, 100_000));
        assert!(st.by_orig.get(&b_closing.orig).is_none());
        assert!(st.by_orig.get(&b_est.orig).is_some());

        // 4th eviction must refuse rather than evict live TcpEstablished.
        assert!(!st.evict_oldest_for_src(0, src, 100_000));
        assert!(st.by_orig.get(&b_est.orig).is_some());
    }

    #[test]
    fn nat_tcp_established_survives_121s_idle_and_matches_conntrack_timeouts() {
        let _serial = NAT_TEST_SERIAL.lock();
        mm::publish_heap_budgets();
        let ns_id = 910_102;
        nat_drain_ns(ns_id);
        let (oif, _peer) = crate::veth::create_veth_pair(ns_id, "nattcp0", ns_id, "nattcp1")
            .expect("create nat tcp veth");

        let client_ip = Ipv4Addr([10, 202, 0, 2]);
        let ext_ip = Ipv4Addr([10, 0, 2, 17]);
        let server_ip = Ipv4Addr([10, 0, 2, 102]);
        nat_add_rule(
            ns_id,
            NatRule::Masquerade {
                src_net: Ipv4Addr([10, 202, 0, 0]),
                prefix_len: 24,
                out_ifindex: oif,
            },
        )
        .expect("add masq");

        // 3-way TCP handshake: SYN -> SYN-ACK -> ACK => TcpEstablished.
        let mut syn = make_tcp_ipv4_packet(client_ip, server_ip, 52000, 443, TCP_FLAG_SYN, &[]);
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut syn, 1_000),
            NatPostroutingOutcome::Translated
        );
        let mut syn_ack = make_tcp_ipv4_packet(
            server_ip,
            ext_ip,
            443,
            52000,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            &[],
        );
        assert!(apply_prerouting_nat(ns_id, &mut syn_ack, 1_010).is_reverse_reply());
        let mut ack = make_tcp_ipv4_packet(client_ip, server_ip, 52000, 443, TCP_FLAG_ACK, &[]);
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut ack, 1_020),
            NatPostroutingOutcome::Translated
        );

        // Idle for 121 seconds (> legacy 120s TTL): must NOT be swept!
        assert_eq!(nat_sweep(1_020 + 121_000), 0);

        // Remote server sends data first after 121s idle -> still reverse-translated!
        let mut late_reply =
            make_tcp_ipv4_packet(server_ip, ext_ip, 443, 52000, TCP_FLAG_ACK, b"still-alive");
        assert!(apply_prerouting_nat(ns_id, &mut late_reply, 1_020 + 121_000).is_reverse_reply());
        let (ip_hdr, _, _) = parse_ipv4(&late_reply).expect("valid late reply");
        assert_eq!(ip_hdr.dst, client_ip);

        // Idle for 5 days -> expires matching conntrack's 5-day ESTABLISHED timeout.
        assert_eq!(
            nat_sweep(1_020 + 121_000 + NAT_TCP_ESTABLISHED_TTL_MS - 1),
            0
        );
        assert_eq!(nat_sweep(1_020 + 121_000 + NAT_TCP_ESTABLISHED_TTL_MS), 1);

        // FIN transitions an established TCP flow to Closing (120s TTL).
        let mut syn2 = make_tcp_ipv4_packet(client_ip, server_ip, 52001, 443, TCP_FLAG_SYN, &[]);
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut syn2, 10_000),
            NatPostroutingOutcome::Translated
        );
        let mut syn_ack2 = make_tcp_ipv4_packet(
            server_ip,
            ext_ip,
            443,
            52001,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            &[],
        );
        assert!(apply_prerouting_nat(ns_id, &mut syn_ack2, 10_010).is_reverse_reply());
        let mut ack2 = make_tcp_ipv4_packet(client_ip, server_ip, 52001, 443, TCP_FLAG_ACK, &[]);
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut ack2, 10_020),
            NatPostroutingOutcome::Translated
        );
        let mut fin2 = make_tcp_ipv4_packet(
            client_ip,
            server_ip,
            52001,
            443,
            TCP_FLAG_FIN | TCP_FLAG_ACK,
            &[],
        );
        assert_eq!(
            apply_postrouting_nat(ns_id, oif, Some(ext_ip), &mut fin2, 10_030),
            NatPostroutingOutcome::Translated
        );
        assert_eq!(nat_sweep(10_030 + NAT_TCP_CLOSING_TTL_MS - 1), 0);
        assert_eq!(nat_sweep(10_030 + NAT_TCP_CLOSING_TTL_MS), 1);

        nat_drain_ns(ns_id);
        let _ = crate::veth::veth_drain_ns(ns_id);
    }
}
