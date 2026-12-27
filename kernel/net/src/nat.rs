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
use core::sync::atomic::{AtomicBool, Ordering};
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

/// Aggregate cap for all non-root namespaces combined so root (`ns_id == 0`) always
/// retains at least `MAX_NAT_ENTRIES_PER_NS` dedicated NAT binding slots.
const MAX_NON_ROOT_NAT_ENTRIES: usize = MAX_NAT_ENTRIES - MAX_NAT_ENTRIES_PER_NS;

/// Maximum live namespaces tracked in the per-namespace NAT/forwarding map.
pub const MAX_NAT_NAMESPACES: usize = 256;

/// Idle expiry timeout for NAT translation bindings (120 seconds).
pub const NAT_BINDING_TTL_MS: u64 = 120_000;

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

/// Active bidirectional NAT translation binding.
#[derive(Debug, Clone, Copy)]
pub struct NatBinding {
    kind: NatKind,
    orig: NatTuple,
    /// Forward-translated tuple `(nat_src, nat_dst, nat_sport, nat_dport)`.
    translated: NatTuple,
    /// Expected return-path tuple `(nat_dst, nat_src, nat_dport, nat_sport)`.
    reply: NatTuple,
    last_seen_ms: u64,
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
    /// Forward lookup: original 5-tuple -> active binding.
    by_orig: AdmittedMap<NatTuple, NatBinding>,
    /// Reverse lookup: expected reply 5-tuple -> active binding.
    by_reply: AdmittedMap<NatTuple, NatBinding>,
    /// O(1) maintained count of active bindings belonging to non-root namespaces (`ns_id != 0`).
    non_root_binding_count: usize,
    next_ephemeral_port: u16,
}

impl NatState {
    const fn new() -> Self {
        Self {
            ns_configs: AdmittedMap::new(HeapClass::NetnsConfig),
            by_orig: AdmittedMap::new(HeapClass::NetnsConfig),
            by_reply: AdmittedMap::new(HeapClass::NetnsConfig),
            non_root_binding_count: 0,
            next_ephemeral_port: NAT_PORT_MIN,
        }
    }

    #[inline]
    fn remove_binding_pair(&mut self, orig: &NatTuple, reply: &NatTuple) -> bool {
        let removed_orig = self.by_orig.remove(orig).is_some();
        let removed_reply = self.by_reply.remove(reply).is_some();
        if removed_orig && orig.ns_id != 0 {
            self.non_root_binding_count = self.non_root_binding_count.saturating_sub(1);
        }
        removed_orig || removed_reply
    }

    fn ensure_ns_config(&mut self, ns_id: u64) -> Result<&mut NsNatConfig, NatError> {
        if self.ns_configs.get(&ns_id).is_none() {
            if self.ns_configs.len() >= MAX_NAT_NAMESPACES {
                return Err(NatError::TableFull);
            }
            self.ns_configs
                .try_insert(ns_id, NsNatConfig::new())
                .map_err(|_| NatError::NoMemory)?;
        }
        self.ns_configs.get_mut(&ns_id).ok_or(NatError::NoMemory)
    }

    /// Pick a collision-free SNAT source port (or ICMP Echo ID), preferring `preferred_port`.
    fn alloc_snat_port(
        &mut self,
        ns_id: u64,
        proto: u8,
        nat_src: Ipv4Addr,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        preferred_port: u16,
    ) -> Option<u16> {
        let is_icmp = Ipv4Proto::from_raw(proto) == Some(Ipv4Proto::Icmp);
        let reply_candidate = |port: u16| NatTuple {
            ns_id,
            proto,
            src_ip: dst_ip.0,
            dst_ip: nat_src.0,
            src_port: if is_icmp { port } else { dst_port },
            dst_port: port,
        };
        let is_free = |by_reply: &AdmittedMap<NatTuple, NatBinding>, port: u16| -> bool {
            if by_reply.get(&reply_candidate(port)).is_some() {
                return false;
            }
            #[cfg(feature = "conntrack")]
            {
                if is_icmp {
                    // `ct_process_icmp` keys ICMP Echo with src_port = echo_id and
                    // dst_port = ((icmp_type << 8) | icmp_code): 0x0800 (Request) / 0x0000 (Reply).
                    let (req_key, _) = crate::conntrack::FlowKey::from_packet(
                        ns_id, proto, nat_src, dst_ip, port, 0x0800,
                    );
                    let (rep_key, _) = crate::conntrack::FlowKey::from_packet(
                        ns_id, proto, nat_src, dst_ip, port, 0x0000,
                    );
                    if crate::conntrack::conntrack_table().contains_flow(&req_key)
                        || crate::conntrack::conntrack_table().contains_flow(&rep_key)
                    {
                        return false;
                    }
                } else {
                    let (ct_key, _) = crate::conntrack::FlowKey::from_packet(
                        ns_id, proto, nat_src, dst_ip, port, dst_port,
                    );
                    if crate::conntrack::conntrack_table().contains_flow(&ct_key) {
                        return false;
                    }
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

    /// Evict the oldest binding belonging to `ns_id` (if any) to enforce per-ns quota.
    fn evict_oldest_for_ns(&mut self, ns_id: u64) -> bool {
        let mut oldest: Option<(NatTuple, NatTuple, u64)> = None;
        for (k, b) in self
            .by_orig
            .range(NatTuple::ns_min(ns_id)..=NatTuple::ns_max(ns_id))
        {
            if oldest.map_or(true, |(_, _, ts)| b.last_seen_ms < ts) {
                oldest = Some((*k, b.reply, b.last_seen_ms));
            }
        }
        if let Some((orig_k, reply_k, _)) = oldest {
            self.remove_binding_pair(&orig_k, &reply_k)
        } else {
            false
        }
    }

    /// Evict the oldest binding belonging to any non-root namespace.
    fn evict_oldest_non_root(&mut self) -> bool {
        let mut oldest: Option<(NatTuple, NatTuple, u64)> = None;
        for (k, b) in self.by_orig.range(NatTuple::ns_min(1)..) {
            if oldest.map_or(true, |(_, _, ts)| b.last_seen_ms < ts) {
                oldest = Some((*k, b.reply, b.last_seen_ms));
            }
        }
        if let Some((orig_k, reply_k, _)) = oldest {
            self.remove_binding_pair(&orig_k, &reply_k)
        } else {
            false
        }
    }

    fn count_bindings_for_ns(&self, ns_id: u64) -> usize {
        self.by_orig
            .range(NatTuple::ns_min(ns_id)..=NatTuple::ns_max(ns_id))
            .count()
    }

    #[inline]
    fn count_non_root_bindings(&self) -> usize {
        self.non_root_binding_count
    }

    fn has_binding_collision(&self, orig: &NatTuple, reply: &NatTuple) -> bool {
        self.by_orig.get(orig).is_some() || self.by_reply.get(reply).is_some()
    }

    fn insert_binding(&mut self, binding: NatBinding) -> bool {
        if self.has_binding_collision(&binding.orig, &binding.reply) {
            return false;
        }
        let ns_id = binding.orig.ns_id;
        if ns_id != 0 {
            // Enforce per-namespace quota and aggregate non-root cap so root (`ns_id == 0`)
            // can never be starved by non-root namespaces.
            if self.count_bindings_for_ns(ns_id) >= MAX_NAT_ENTRIES_PER_NS {
                if !self.evict_oldest_for_ns(ns_id) {
                    return false;
                }
            }
            if self.count_non_root_bindings() >= MAX_NON_ROOT_NAT_ENTRIES {
                if !self.evict_oldest_for_ns(ns_id) && !self.evict_oldest_non_root() {
                    return false;
                }
            }
        }
        if self.by_orig.len() >= MAX_NAT_ENTRIES {
            let evicted =
                self.evict_oldest_for_ns(ns_id) || (ns_id == 0 && self.evict_oldest_non_root());
            if !evicted {
                return false;
            }
        }
        if self.by_orig.try_reserve(1).is_err() || self.by_reply.try_reserve(1).is_err() {
            return false;
        }
        if self.by_orig.try_insert(binding.orig, binding).is_err() {
            return false;
        }
        if self.by_reply.try_insert(binding.reply, binding).is_err() {
            self.by_orig.remove(&binding.orig);
            return false;
        }
        if binding.orig.ns_id != 0 {
            self.non_root_binding_count = self.non_root_binding_count.saturating_add(1);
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
    let found = state
        .by_orig
        .range(NatTuple::ns_min(ns_id)..=NatTuple::ns_max(ns_id))
        .next()
        .is_some();
    found
}

/// Enable or disable IPv4 packet forwarding for `ns_id`.
pub fn set_ip_forward(ns_id: u64, enabled: bool) -> Result<(), NatError> {
    let mut state = NAT_STATE.write();
    if !enabled && state.ns_configs.get(&ns_id).is_none() {
        return Ok(());
    }
    let cfg = state.ensure_ns_config(ns_id)?;
    cfg.ip_forward = enabled;
    if enabled {
        NAT_ANY_ACTIVE.store(true, Ordering::Release);
    } else {
        state.prune_empty_ns_config(ns_id);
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
        let mut state = NAT_STATE.write();
        let cfg = state.ensure_ns_config(ns_id)?;
        if cfg.rules.len() >= MAX_NAT_RULES_PER_NS {
            return Err(NatError::TableFull);
        }
        cfg.rules
            .try_push(validated)
            .map_err(|_| NatError::NoMemory)?;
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
    let mut state = NAT_STATE.write();
    if let Some(cfg) = state.ns_configs.get_mut(&ns_id) {
        cfg.rules.clear();
    }
    state.prune_empty_ns_config(ns_id);
    drain_bindings_for_ns(&mut state, ns_id);
}

/// Remove all NAT state (rules, forwarding flag, and bindings) when `ns_id` is destroyed.
pub fn nat_drain_ns(ns_id: u64) {
    let mut state = NAT_STATE.write();
    state.ns_configs.remove(&ns_id);
    drain_bindings_for_ns(&mut state, ns_id);
}

/// Purge all active NAT bindings in `ns_id` that reference `ip` (original or translated).
///
/// Zero-allocation stack batch loop so cleanup cannot fail under OOM.
pub fn nat_purge_ip(ns_id: u64, ip: Ipv4Addr) {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let ip_bytes = ip.0;
    let mut state = NAT_STATE.write();
    drain_bindings_matching(&mut state, |k, b| {
        k.ns_id == ns_id
            && (b.orig.src_ip == ip_bytes
                || b.orig.dst_ip == ip_bytes
                || b.translated.src_ip == ip_bytes
                || b.translated.dst_ip == ip_bytes)
    });
}

/// Purge NAT rules explicitly bound to `out_ifindex` in `ns_id` (e.g. on veth delete/move).
pub fn nat_purge_ifindex(ns_id: u64, ifindex: u32) {
    if ifindex == 0 || !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut state = NAT_STATE.write();
    if let Some(cfg) = state.ns_configs.get_mut(&ns_id) {
        cfg.rules.retain(|rule| match *rule {
            NatRule::Masquerade { out_ifindex, .. } | NatRule::Snat { out_ifindex, .. } => {
                out_ifindex != ifindex
            }
            NatRule::Dnat { .. } => true,
        });
    }
    state.prune_empty_ns_config(ns_id);
}

/// Zero-allocation single-pass cursor batch removal of matching `(by_orig, by_reply)` pairs.
fn drain_bindings_in_range<F>(
    state: &mut NatState,
    min_bound: core::ops::Bound<NatTuple>,
    max_bound: core::ops::Bound<NatTuple>,
    mut pred: F,
) -> usize
where
    F: FnMut(&NatTuple, &NatBinding) -> bool,
{
    let mut total = 0usize;
    let mut cursor: Option<NatTuple> = None;
    loop {
        let mut batch: [Option<(NatTuple, NatTuple)>; 32] = [None; 32];
        let mut count = 0usize;
        let mut last_seen: Option<NatTuple> = None;
        let lower = match cursor {
            Some(prev) => core::ops::Bound::Excluded(prev),
            None => min_bound,
        };
        for (k, b) in state.by_orig.range((lower, max_bound)) {
            last_seen = Some(*k);
            if pred(k, b) {
                batch[count] = Some((*k, b.reply));
                count += 1;
                if count == batch.len() {
                    break;
                }
            }
        }
        if count == 0 {
            break;
        }
        cursor = last_seen;
        for pair in &batch[..count] {
            if let Some((orig_k, reply_k)) = *pair {
                if state.remove_binding_pair(&orig_k, &reply_k) {
                    total += 1;
                }
            }
        }
    }
    total
}

fn drain_bindings_matching<F>(state: &mut NatState, pred: F) -> usize
where
    F: FnMut(&NatTuple, &NatBinding) -> bool,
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

/// Expire idle NAT bindings older than `NAT_BINDING_TTL_MS` (zero heap allocation).
pub fn nat_sweep(now_ms: u64) -> usize {
    if !NAT_ANY_ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    let mut state = NAT_STATE.write();
    drain_bindings_matching(&mut state, |_, b| {
        now_ms.saturating_sub(b.last_seen_ms) >= NAT_BINDING_TTL_MS
    })
}

/// Extract `(ihl_bytes, total_len, proto, src_ip, dst_ip, src_port, dst_port)` from a
/// validated non-fragmented IPv4 packet slice.
///
/// Rejects invalid IP version, any IPv4 fragment (`MF=1` or `frag_off != 0`),
/// truncated L4 headers, and unsupported/non-Echo ICMP packets.
fn extract_ipv4_tuple(pkt: &[u8]) -> Option<(usize, usize, u8, Ipv4Addr, Ipv4Addr, u16, u16)> {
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
    let (sport, dport) = match Ipv4Proto::from_raw(proto) {
        Some(Ipv4Proto::Tcp) if l4.len() >= 20 => {
            let data_off = ((l4[12] >> 4) as usize) * 4;
            if data_off < 20 || data_off > l4.len() {
                return None;
            }
            (
                u16::from_be_bytes([l4[0], l4[1]]),
                u16::from_be_bytes([l4[2], l4[3]]),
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
            )
        }
        Some(Ipv4Proto::Icmp) if l4.len() >= 8 && (l4[0] == 8 || l4[0] == 0) => {
            // ICMP Echo Request (8) / Reply (0): use Echo Identifier for both ports
            // so symmetric reply lookup matches the same flow.
            let id = u16::from_be_bytes([l4[4], l4[5]]);
            (id, id)
        }
        _ => return None,
    };
    Some((ihl, total_len, proto, src_ip, dst_ip, sport, dport))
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
    if !verify_l4_checksum(pkt) {
        return false;
    }
    let Some((ihl, total_len, proto, _, _, _, _)) = extract_ipv4_tuple(pkt) else {
        return false;
    };

    // Update IPv4 src/dst and recompute IPv4 header checksum.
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
    let mut state = NAT_STATE.write();
    state.insert_binding(binding)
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
    let state = NAT_STATE.read();
    state
        .by_reply
        .get(&key)
        .is_some_and(|b| b.kind == NatKind::Dnat)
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
    let binding = state.by_reply.get(&reply_key)?;
    if binding.kind != NatKind::Dnat {
        return None;
    }
    Some((Ipv4Addr(binding.orig.dst_ip), binding.orig.dst_port))
}

/// Return the number of configured NAT rules in `ns_id`.
pub fn nat_rule_count(ns_id: u64) -> usize {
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
pub fn apply_prerouting_nat(ns_id: u64, pkt: &mut [u8], now_ms: u64) -> NatPreroutingOutcome {
    let Some((_, _, proto, src_ip, dst_ip, sport, dport)) = extract_ipv4_tuple(pkt) else {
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
                .iter()
                .any(|(k, b)| k.ns_id == ns_id && b.kind == NatKind::Snat && k.dst_ip == dst_ip.0);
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

    // Fast read-only check when this namespace has neither rules nor active bindings.
    {
        let state = NAT_STATE.read();
        let has_rules = state
            .ns_configs
            .get(&ns_id)
            .is_some_and(|c| !c.rules.is_empty());
        if !has_rules && state.by_reply.get(&key).is_none() && state.by_orig.get(&key).is_none() {
            return NatPreroutingOutcome::Unmodified;
        }
    }

    let mut state = NAT_STATE.write();

    // 1. Reverse-SNAT/Masquerade on reply traffic.
    if let Some(binding) = state.by_reply.get_mut(&key) {
        if binding.kind == NatKind::Snat {
            binding.last_seen_ms = now_ms;
            let orig_src = Ipv4Addr(binding.orig.src_ip);
            let orig_sport = binding.orig.src_port;
            let orig_key = binding.orig;
            if let Some(orig_b) = state.by_orig.get_mut(&orig_key) {
                orig_b.last_seen_ms = now_ms;
            }
            drop(state);
            return if rewrite_ipv4_packet(pkt, src_ip, orig_src, None, Some(orig_sport)) {
                NatPreroutingOutcome::ReverseReply
            } else {
                NatPreroutingOutcome::Drop
            };
        }
    }

    // 2. Existing DNAT binding on forward traffic.
    if let Some(binding) = state.by_orig.get_mut(&key) {
        if binding.kind == NatKind::Dnat {
            binding.last_seen_ms = now_ms;
            let target_ip = Ipv4Addr(binding.translated.dst_ip);
            let target_port = binding.translated.dst_port;
            let reply_key = binding.reply;
            if let Some(reply_b) = state.by_reply.get_mut(&reply_key) {
                reply_b.last_seen_ms = now_ms;
            }
            drop(state);
            return if rewrite_ipv4_packet(pkt, src_ip, target_ip, None, Some(target_port)) {
                NatPreroutingOutcome::DnatExisting
            } else {
                NatPreroutingOutcome::Drop
            };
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
                    && (r_dport == 0 || r_dport == dport)
                {
                    let final_port = if to_port == 0 { dport } else { to_port };
                    Some((to_ip, final_port))
                } else {
                    None
                }
            }
            _ => None,
        })
    });

    if let Some((to_ip, to_port)) = matched_dnat {
        let is_icmp = Ipv4Proto::from_raw(proto) == Some(Ipv4Proto::Icmp);
        let translated = NatTuple {
            ns_id,
            proto,
            src_ip: src_ip.0,
            dst_ip: to_ip.0,
            src_port: if is_icmp { to_port } else { sport },
            dst_port: to_port,
        };
        let reply = NatTuple {
            ns_id,
            proto,
            src_ip: to_ip.0,
            dst_ip: src_ip.0,
            src_port: to_port,
            dst_port: if is_icmp { to_port } else { sport },
        };
        if state.has_binding_collision(&key, &reply) {
            return NatPreroutingOutcome::Drop;
        }
        let binding = NatBinding {
            kind: NatKind::Dnat,
            orig: key,
            translated,
            reply,
            last_seen_ms: now_ms,
        };
        drop(state);
        return if rewrite_ipv4_packet(pkt, src_ip, to_ip, None, Some(to_port)) {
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
///    `(src_ip, src_port)` back to the original public destination.
/// 2. Else if the packet matches an existing SNAT/Masquerade binding or rule,
///    rewrites source `(src_ip, src_port)` to the translated external address.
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
    let Some((_, _, proto, src_ip, dst_ip, sport, dport)) = extract_ipv4_tuple(pkt) else {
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

    // Fast read-only bypass when namespace has no rules and no matching binding.
    {
        let state = NAT_STATE.read();
        let has_rules = state
            .ns_configs
            .get(&ns_id)
            .is_some_and(|c| !c.rules.is_empty());
        if !has_rules && state.by_reply.get(&key).is_none() && state.by_orig.get(&key).is_none() {
            return NatPostroutingOutcome::Unmodified;
        }
    }

    let mut state = NAT_STATE.write();

    // 1. Reverse-DNAT on reply traffic from internal server.
    if let Some(binding) = state.by_reply.get_mut(&key) {
        if binding.kind == NatKind::Dnat {
            binding.last_seen_ms = now_ms;
            let orig_dst = Ipv4Addr(binding.orig.dst_ip);
            let orig_dport = binding.orig.dst_port;
            let orig_key = binding.orig;
            if let Some(orig_b) = state.by_orig.get_mut(&orig_key) {
                orig_b.last_seen_ms = now_ms;
            }
            drop(state);
            return if rewrite_ipv4_packet(pkt, orig_dst, dst_ip, Some(orig_dport), None) {
                NatPostroutingOutcome::Translated
            } else {
                NatPostroutingOutcome::Drop
            };
        }
    }

    // 2. Existing SNAT/Masquerade binding on forward traffic.
    if let Some(binding) = state.by_orig.get_mut(&key) {
        if binding.kind == NatKind::Snat {
            binding.last_seen_ms = now_ms;
            let nat_src = Ipv4Addr(binding.translated.src_ip);
            let nat_sport = binding.translated.src_port;
            let reply_key = binding.reply;
            if let Some(reply_b) = state.by_reply.get_mut(&reply_key) {
                reply_b.last_seen_ms = now_ms;
            }
            drop(state);
            return if rewrite_ipv4_packet(pkt, nat_src, dst_ip, Some(nat_sport), None) {
                NatPostroutingOutcome::Translated
            } else {
                NatPostroutingOutcome::Drop
            };
        }
    }

    // 3. New SNAT / Masquerade rule evaluation.
    // Distinguish "rule matched (even if out_ip is missing)" from "no rule matched"
    // so a Masquerade rule without an egress IP fails closed rather than leaking raw IPs.
    let matched_rule: Option<Option<Ipv4Addr>> = state.ns_configs.get(&ns_id).and_then(|cfg| {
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
    });

    if let Some(opt_nat_src) = matched_rule {
        // Verify incoming L4 checksum BEFORE allocating a port or evicting/inserting
        // a NAT binding so corrupt packets can never disturb live NAT state.
        if !verify_l4_checksum(pkt) {
            return NatPostroutingOutcome::Drop;
        }
        let Some(nat_src) = opt_nat_src.filter(|&ip| is_valid_nat_host_ip(ip)) else {
            return NatPostroutingOutcome::Drop;
        };
        let Some(nat_sport) = state.alloc_snat_port(ns_id, proto, nat_src, dst_ip, dport, sport)
        else {
            return NatPostroutingOutcome::Drop;
        };
        let is_icmp = Ipv4Proto::from_raw(proto) == Some(Ipv4Proto::Icmp);
        let translated = NatTuple {
            ns_id,
            proto,
            src_ip: nat_src.0,
            dst_ip: dst_ip.0,
            src_port: nat_sport,
            dst_port: if is_icmp { nat_sport } else { dport },
        };
        let reply = NatTuple {
            ns_id,
            proto,
            src_ip: dst_ip.0,
            dst_ip: nat_src.0,
            src_port: if is_icmp { nat_sport } else { dport },
            dst_port: nat_sport,
        };
        let binding = NatBinding {
            kind: NatKind::Snat,
            orig: key,
            translated,
            reply,
            last_seen_ms: now_ms,
        };
        if !state.insert_binding(binding) {
            return NatPostroutingOutcome::Drop;
        }
        drop(state);
        return if rewrite_ipv4_packet(pkt, nat_src, dst_ip, Some(nat_sport), None) {
            NatPostroutingOutcome::Translated
        } else {
            // Roll back binding if L4 checksum verification failed.
            let mut st = NAT_STATE.write();
            st.remove_binding_pair(&binding.orig, &binding.reply);
            NatPostroutingOutcome::Drop
        };
    }

    NatPostroutingOutcome::Unmodified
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
        let bindings = state
            .by_orig
            .iter()
            .filter(|(k, _)| k.ns_id == ns_id)
            .count();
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
mod tests {
    use super::*;
    use crate::ipv4::{build_ipv4_header, parse_ipv4};
    use crate::udp::{build_udp_datagram, parse_udp};

    static NAT_TEST_SERIAL: spin::Mutex<()> = spin::Mutex::new(());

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

        // Sweep expires idle entries after NAT_BINDING_TTL_MS.
        assert_eq!(nat_sweep(1_000 + NAT_BINDING_TTL_MS + 5_000), 2);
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
            }
        };

        // Insert 10 root bindings + 40 ns=1 bindings + 10 ns=2 bindings (exercises >32 batch drain).
        for p in 1000..1010u16 {
            assert!(st.insert_binding(mk(0, p, p as u64)));
        }
        for p in 2000..2040u16 {
            assert!(st.insert_binding(mk(1, p, p as u64)));
        }
        for p in 3000..3010u16 {
            assert!(st.insert_binding(mk(2, p, p as u64)));
        }
        assert_eq!(st.count_bindings_for_ns(0), 10);
        assert_eq!(st.count_bindings_for_ns(1), 40);
        assert_eq!(st.count_bindings_for_ns(2), 10);
        assert_eq!(st.count_non_root_bindings(), 50);

        // Evict oldest in ns=1 and oldest across non-root namespaces (must never touch root ns=0).
        assert!(st.evict_oldest_for_ns(1));
        assert_eq!(st.count_bindings_for_ns(1), 39);
        assert_eq!(st.count_non_root_bindings(), 49);
        assert!(st.evict_oldest_non_root());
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
}
