//! Virtual Ethernet (`veth`) Interface Pair Registry
//!
//! Provides Linux-compatible virtual Ethernet pairs connecting two network
//! namespaces (or two endpoints in the same namespace). Frames transmitted out
//! one endpoint are delivered directly into its peer endpoint's owning network
//! namespace without touching physical NIC DMA rings.
//!
//! # Locking & Accounting
//! - All retained metadata lives in `mm::AdmittedMap` / `mm::AdmittedVec` under
//!   `HeapClass::NetnsConfig`.
//! - `VETH_REGISTRY` is a pure leaf `RwLock` (never held while invoking
//!   `process_frame`, route table locks, or socket locks).
//! - Endpoint interface indices start at `IFINDEX_VETH_BASE (3)`, strictly
//!   disjoint from `IFINDEX_LO (1)` and `IFINDEX_ETH0 (2)`.

use alloc::string::String;
use alloc::vec::Vec;
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::RwLock;

use crate::ethernet::EthAddr;
use crate::ipv4::Ipv4Addr;
use crate::route::{
    DEFAULT_ETH_MTU, IFF_BROADCAST, IFF_MULTICAST, IFF_RUNNING, IFF_UP, MAX_ETH_MTU, MIN_ETH_MTU,
};

/// First interface index allocated to virtual Ethernet endpoints (`lo=1`, `eth0=2`).
pub const IFINDEX_VETH_BASE: u32 = 3;
/// Exclusive upper bound of virtual Ethernet interface indices (disjoint from bridges/tuntap).
pub const IFINDEX_VETH_END: u32 = 0x0100_0000;

/// Returns `true` iff `ifindex` belongs to the `veth` interface range.
#[inline]
pub const fn is_veth_ifindex(ifindex: u32) -> bool {
    ifindex >= IFINDEX_VETH_BASE && ifindex < IFINDEX_VETH_END
}

/// Maximum length of a Linux interface name (`IFNAMSIZ - 1`, excluding NUL).
pub const MAX_IFNAME_LEN: usize = 15;

/// Global upper bound on live `veth` endpoints (512 pairs) to bound kernel memory.
pub const MAX_VETH_ENDPOINTS: usize = 1024;
/// Maximum `veth` endpoints shared by all child namespaces of a host UID.
pub const MAX_VETH_ENDPOINTS_PER_NS: usize = MAX_VETH_ENDPOINTS / 4; // 256
/// Global `veth` endpoint slots reserved exclusively for the root namespace (`ns_id == 0`).
pub const VETH_ROOT_RESERVE: usize = MAX_VETH_ENDPOINTS / 4; // 256

/// Maximum IPv4 addresses assigned to a single `veth` endpoint.
pub const MAX_VETH_ADDRS_PER_LINK: usize = 8;

/// Errors returned by `veth` management operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VethError {
    InvalidName,
    InvalidAddress,
    InvalidPrefix,
    InvalidMtu,
    NameExists,
    AddrExists,
    NotFound,
    TableFull,
    NoMemory,
}

/// One IPv4 address + CIDR prefix assigned to a `veth` endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VethIpv4Addr {
    pub addr: Ipv4Addr,
    pub prefix_len: u8,
}

/// Immutable snapshot of one `veth` endpoint (returned outside `VETH_REGISTRY` lock).
#[derive(Debug, Clone)]
pub struct VethLinkSnapshot {
    pub ifindex: u32,
    pub peer_ifindex: u32,
    pub peer_ns_id: u64,
    pub net_ns_id: u64,
    pub name: String,
    pub mac: EthAddr,
    pub flags: u16,
    pub mtu: u32,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub addrs: Vec<VethIpv4Addr>,
}

/// Target peer metadata returned when transmitting a frame across a live `veth` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VethTxPeer {
    pub src_ifindex: u32,
    pub src_mac: EthAddr,
    pub src_ip: Option<Ipv4Addr>,
    pub peer_ifindex: u32,
    pub peer_ns_id: u64,
    pub peer_mac: EthAddr,
    pub mtu: u32,
}

/// Result of deleting a `veth` link (both endpoints are torn down).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeletedVethPair {
    pub local_ns_id: u64,
    pub local_ifindex: u32,
    pub peer_ns_id: u64,
    pub peer_ifindex: u32,
    pub peer_name: [u8; 16],
    pub peer_name_len: usize,
    pub peer_mac: EthAddr,
    pub peer_mtu: u32,
    pub peer_flags: u16,
    pub local_vlans: crate::vlan::DrainedVlans,
    pub peer_vlans: crate::vlan::DrainedVlans,
}

impl DeletedVethPair {
    #[inline]
    pub fn peer_name_str(&self) -> &str {
        core::str::from_utf8(&self.peer_name[..self.peer_name_len]).unwrap_or("")
    }
}

/// Internal per-endpoint state stored inside `VETH_REGISTRY`.
struct VethEndpoint {
    ifindex: u32,
    peer_ifindex: u32,
    quota_owner: Option<u32>,
    net_ns_id: u64,
    name: AdmittedString,
    mac: EthAddr,
    /// Administrative flags (`IFF_UP`, `IFF_BROADCAST`, `IFF_MULTICAST`).
    /// Effective carrier (`IFF_RUNNING`) is computed dynamically from both peers.
    admin_flags: u16,
    mtu: u32,
    addrs: AdmittedVec<VethIpv4Addr>,
    tx_packets: u64,
    tx_bytes: u64,
    rx_packets: u64,
    rx_bytes: u64,
}

struct VethRegistry {
    endpoints: AdmittedMap<u32, VethEndpoint>,
    next_ifindex_hint: u32,
}

impl VethRegistry {
    const fn new() -> Self {
        Self {
            endpoints: AdmittedMap::new(HeapClass::NetnsConfig),
            next_ifindex_hint: IFINDEX_VETH_BASE,
        }
    }

    /// Allocate the lowest free `veth` interface index at or after
    /// `self.next_ifindex_hint`, wrapping cleanly across
    /// `[IFINDEX_VETH_BASE, IFINDEX_VETH_END)` so create/delete loops recycle
    /// deleted indices without exhausting the global space.
    fn alloc_ifindex(&mut self, exclude: Option<u32>) -> Result<u32, VethError> {
        let range_len = IFINDEX_VETH_END - IFINDEX_VETH_BASE;
        let mut candidate = if self.next_ifindex_hint >= IFINDEX_VETH_BASE
            && self.next_ifindex_hint < IFINDEX_VETH_END
        {
            self.next_ifindex_hint
        } else {
            IFINDEX_VETH_BASE
        };
        for _ in 0..range_len {
            if Some(candidate) != exclude && !self.endpoints.contains_key(&candidate) {
                self.next_ifindex_hint = if candidate + 1 < IFINDEX_VETH_END {
                    candidate + 1
                } else {
                    IFINDEX_VETH_BASE
                };
                return Ok(candidate);
            }
            candidate = if candidate + 1 < IFINDEX_VETH_END {
                candidate + 1
            } else {
                IFINDEX_VETH_BASE
            };
        }
        Err(VethError::TableFull)
    }

    fn has_name_in_ns(&self, ns_id: u64, name: &str) -> bool {
        self.endpoints
            .iter()
            .any(|(_, ep)| ep.net_ns_id == ns_id && ep.name.as_str() == name)
    }

    fn effective_flags(&self, ep: &VethEndpoint) -> u16 {
        let mut flags = ep.admin_flags;
        let peer_up = self
            .endpoints
            .get(&ep.peer_ifindex)
            .is_some_and(|p| (p.admin_flags & IFF_UP) != 0);
        if (ep.admin_flags & IFF_UP) != 0 && peer_up {
            flags |= IFF_RUNNING;
        } else {
            flags &= !IFF_RUNNING;
        }
        flags
    }

    fn snapshot_endpoint(&self, ep: &VethEndpoint) -> Result<VethLinkSnapshot, VethError> {
        let peer_ns_id = self
            .endpoints
            .get(&ep.peer_ifindex)
            .map(|p| p.net_ns_id)
            .unwrap_or(ep.net_ns_id);
        let mut name = String::new();
        name.try_reserve_exact(ep.name.len())
            .map_err(|_| VethError::NoMemory)?;
        name.push_str(ep.name.as_str());
        let mut addrs = Vec::new();
        addrs
            .try_reserve_exact(ep.addrs.len())
            .map_err(|_| VethError::NoMemory)?;
        addrs.extend_from_slice(ep.addrs.as_slice());
        Ok(VethLinkSnapshot {
            ifindex: ep.ifindex,
            peer_ifindex: ep.peer_ifindex,
            peer_ns_id,
            net_ns_id: ep.net_ns_id,
            name,
            mac: ep.mac,
            flags: self.effective_flags(ep),
            mtu: ep.mtu,
            tx_packets: ep.tx_packets,
            tx_bytes: ep.tx_bytes,
            rx_packets: ep.rx_packets,
            rx_bytes: ep.rx_bytes,
            addrs,
        })
    }
}

static VETH_REGISTRY: RwLock<VethRegistry> = RwLock::new(VethRegistry::new());

/// Returns `true` iff any `veth` endpoint in `ns_id` currently owns `name`.
pub fn veth_name_exists_in_ns(ns_id: u64, name: &str) -> bool {
    VETH_REGISTRY.read().has_name_in_ns(ns_id, name)
}

/// Returns `true` iff `ifindex` is an existing `veth` endpoint in `ns_id`.
pub fn veth_exists_in_ns(ns_id: u64, ifindex: u32) -> bool {
    VETH_REGISTRY
        .read()
        .endpoints
        .get(&ifindex)
        .is_some_and(|ep| ep.net_ns_id == ns_id)
}

/// Derive a deterministic locally-administered unicast MAC address (`02:00:5e:..`)
/// from an endpoint's interface index.
#[inline]
fn mac_for_ifindex(ifindex: u32) -> EthAddr {
    let b = ifindex.to_be_bytes();
    EthAddr([0x02, 0x00, 0x5e, b[1], b[2], b[3]])
}

/// Validate a Linux interface name (`1..=15` ASCII graphic chars, no `/`, NUL,
/// whitespace, and not colliding with reserved built-in names `lo`/`eth0`).
pub fn validate_ifname(name: &str) -> Result<(), VethError> {
    if name.is_empty() || name.len() > MAX_IFNAME_LEN {
        return Err(VethError::InvalidName);
    }
    if name == "lo" || name == "eth0" || name == "." || name == ".." {
        return Err(VethError::NameExists);
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_graphic() && b != b'/' && b != b':')
    {
        return Err(VethError::InvalidName);
    }
    Ok(())
}

/// Create a linked `veth` pair `(name_a in ns_a, name_b in ns_b)`.
///
/// Both endpoints start administratively DOWN (`IFF_BROADCAST | IFF_MULTICAST`,
/// matching Linux `ip link add type veth`), or callers may immediately bring them
/// UP via [`set_veth_flags`]. Returns `(ifindex_a, ifindex_b)`.
pub fn create_veth_pair(
    ns_a: u64,
    name_a: &str,
    ns_b: u64,
    name_b: &str,
) -> Result<(u32, u32), VethError> {
    validate_ifname(name_a)?;
    validate_ifname(name_b)?;
    if ns_a == ns_b && name_a == name_b {
        return Err(VethError::NameExists);
    }

    let admitted_a = AdmittedString::try_from_str(HeapClass::NetnsConfig, name_a)
        .map_err(|_| VethError::NoMemory)?;
    let admitted_b = AdmittedString::try_from_str(HeapClass::NetnsConfig, name_b)
        .map_err(|_| VethError::NoMemory)?;

    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    if crate::bridge::bridge_name_exists_in_ns(ns_a, name_a)
        || crate::tuntap::tuntap_name_exists_in_ns(ns_a, name_a)
        || crate::vlan::vlan_name_exists_in_ns(ns_a, name_a)
        || crate::bridge::bridge_name_exists_in_ns(ns_b, name_b)
        || crate::tuntap::tuntap_name_exists_in_ns(ns_b, name_b)
        || crate::vlan::vlan_name_exists_in_ns(ns_b, name_b)
    {
        return Err(VethError::NameExists);
    }

    let mut reg = VETH_REGISTRY.write();
    if reg.endpoints.len().saturating_add(2) > MAX_VETH_ENDPOINTS {
        return Err(VethError::TableFull);
    }
    let owner_a = crate::socket::quota_owner(ns_a);
    let owner_b = crate::socket::quota_owner(ns_b);
    if !crate::socket::link_share_fits(
        reg.endpoints.values().map(|ep| ep.quota_owner),
        [owner_a, owner_b],
        MAX_VETH_ENDPOINTS_PER_NS,
        MAX_VETH_ENDPOINTS - VETH_ROOT_RESERVE,
    ) {
        return Err(VethError::TableFull);
    }
    if reg.has_name_in_ns(ns_a, name_a) || reg.has_name_in_ns(ns_b, name_b) {
        return Err(VethError::NameExists);
    }
    reg.endpoints
        .try_reserve(2)
        .map_err(|_| VethError::NoMemory)?;

    let idx_a = reg.alloc_ifindex(None)?;
    let idx_b = reg.alloc_ifindex(Some(idx_a))?;

    let ep_a = VethEndpoint {
        quota_owner: owner_a,
        ifindex: idx_a,
        peer_ifindex: idx_b,
        net_ns_id: ns_a,
        name: admitted_a,
        mac: mac_for_ifindex(idx_a),
        admin_flags: IFF_BROADCAST | IFF_MULTICAST,
        mtu: DEFAULT_ETH_MTU,
        addrs: AdmittedVec::new(HeapClass::NetnsConfig),
        tx_packets: 0,
        tx_bytes: 0,
        rx_packets: 0,
        rx_bytes: 0,
    };
    let ep_b = VethEndpoint {
        quota_owner: owner_b,
        ifindex: idx_b,
        peer_ifindex: idx_a,
        net_ns_id: ns_b,
        name: admitted_b,
        mac: mac_for_ifindex(idx_b),
        admin_flags: IFF_BROADCAST | IFF_MULTICAST,
        mtu: DEFAULT_ETH_MTU,
        addrs: AdmittedVec::new(HeapClass::NetnsConfig),
        tx_packets: 0,
        tx_bytes: 0,
        rx_packets: 0,
        rx_bytes: 0,
    };

    if reg.endpoints.try_insert(idx_a, ep_a).is_err() {
        return Err(VethError::NoMemory);
    }
    if reg.endpoints.try_insert(idx_b, ep_b).is_err() {
        reg.endpoints.remove(&idx_a);
        return Err(VethError::NoMemory);
    }
    Ok((idx_a, idx_b))
}

/// Delete a `veth` endpoint in `ns_id` along with its linked peer endpoint.
pub fn delete_veth_link(ns_id: u64, ifindex: u32) -> Result<DeletedVethPair, VethError> {
    let mut local_ips = [Ipv4Addr::UNSPECIFIED; MAX_VETH_ADDRS_PER_LINK];
    let mut local_ip_len = 0usize;
    let mut peer_ips = [Ipv4Addr::UNSPECIFIED; MAX_VETH_ADDRS_PER_LINK];
    let mut peer_ip_len = 0usize;
    let deleted = {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        let deleted = {
            let mut reg = VETH_REGISTRY.write();
            let peer_ifindex = match reg.endpoints.get(&ifindex) {
                Some(ep) if ep.net_ns_id == ns_id => ep.peer_ifindex,
                _ => return Err(VethError::NotFound),
            };
            let local = reg.endpoints.remove(&ifindex).ok_or(VethError::NotFound)?;
            for a in local.addrs.as_slice() {
                if local_ip_len < local_ips.len() {
                    local_ips[local_ip_len] = a.addr;
                    local_ip_len += 1;
                }
            }
            let (peer_ns_id, peer_name, peer_name_len, peer_mac, peer_mtu, peer_flags) =
                if let Some(peer) = reg.endpoints.remove(&peer_ifindex) {
                    for a in peer.addrs.as_slice() {
                        if peer_ip_len < peer_ips.len() {
                            peer_ips[peer_ip_len] = a.addr;
                            peer_ip_len += 1;
                        }
                    }
                    let mut pbuf = [0u8; 16];
                    let pb = peer.name.as_str().as_bytes();
                    let plen = pb.len().min(15);
                    pbuf[..plen].copy_from_slice(&pb[..plen]);
                    (
                        peer.net_ns_id,
                        pbuf,
                        plen,
                        peer.mac,
                        peer.mtu,
                        peer.admin_flags,
                    )
                } else {
                    (ns_id, [0u8; 16], 0, EthAddr::ZERO, DEFAULT_ETH_MTU, 0)
                };
            DeletedVethPair {
                local_ns_id: local.net_ns_id,
                local_ifindex: ifindex,
                peer_ns_id,
                peer_ifindex,
                peer_name,
                peer_name_len,
                peer_mac,
                peer_mtu,
                peer_flags,
                local_vlans: crate::vlan::DrainedVlans::EMPTY,
                peer_vlans: crate::vlan::DrainedVlans::EMPTY,
            }
        };
        // Detach deleted veth endpoints from any master bridge and cascade-delete
        // any VLAN sub-interfaces under VIRTUAL_IFACE_ADMIN_LOCK
        // (after releasing VETH_REGISTRY, preserving strict admin -> leaf lock ordering).
        crate::bridge::detach_bridge_port(deleted.local_ifindex);
        crate::bridge::detach_bridge_port(deleted.peer_ifindex);
        let mut deleted = deleted;
        deleted.local_vlans =
            crate::vlan::delete_vlans_for_parent(deleted.local_ns_id, deleted.local_ifindex);
        deleted.peer_vlans =
            crate::vlan::delete_vlans_for_parent(deleted.peer_ns_id, deleted.peer_ifindex);
        deleted
    };
    crate::purge_deleted_ifindex_refs(deleted.local_ns_id, deleted.local_ifindex);
    for &ip in &local_ips[..local_ip_len] {
        crate::nat::nat_purge_ip(deleted.local_ns_id, ip);
    }
    crate::purge_deleted_ifindex_refs(deleted.peer_ns_id, deleted.peer_ifindex);
    for &ip in &peer_ips[..peer_ip_len] {
        crate::nat::nat_purge_ip(deleted.peer_ns_id, ip);
    }
    Ok(deleted)
}

/// Move a `veth` endpoint from `cur_ns_id` into `target_ns_id`.
///
/// Mirrors Linux `dev_change_net_namespace`: rejects name collision in
/// `target_ns_id`, clears IPv4 addresses assigned in the old namespace, and
/// transitions `net_ns_id` atomically while preserving the peer linkage.
pub fn move_veth_to_ns(
    cur_ns_id: u64,
    ifindex: u32,
    target_ns_id: u64,
) -> Result<crate::vlan::DrainedVlans, VethError> {
    let mut old_ips = [Ipv4Addr::UNSPECIFIED; MAX_VETH_ADDRS_PER_LINK];
    let mut old_ip_len = 0usize;
    let cascade_vlans = {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        // Read the endpoint name first so we can check bridge/tuntap collisions without nesting locks.
        let mut name_buf = [0u8; MAX_IFNAME_LEN];
        let name_len = {
            let reg = VETH_REGISTRY.read();
            match reg.endpoints.get(&ifindex) {
                Some(ep) if ep.net_ns_id == cur_ns_id => {
                    if cur_ns_id == target_ns_id {
                        return Ok(crate::vlan::DrainedVlans::EMPTY);
                    }
                    let bytes = ep.name.as_str().as_bytes();
                    let n = bytes.len().min(MAX_IFNAME_LEN);
                    name_buf[..n].copy_from_slice(&bytes[..n]);
                    n
                }
                _ => return Err(VethError::NotFound),
            }
        };
        let name_str = core::str::from_utf8(&name_buf[..name_len]).unwrap_or("");
        if crate::bridge::bridge_name_exists_in_ns(target_ns_id, name_str)
            || crate::tuntap::tuntap_name_exists_in_ns(target_ns_id, name_str)
            || crate::vlan::vlan_name_exists_in_ns(target_ns_id, name_str)
        {
            return Err(VethError::NameExists);
        }
        {
            let mut reg = VETH_REGISTRY.write();
            let quota_owner = crate::socket::quota_owner(target_ns_id);
            if !crate::socket::link_share_fits(
                reg.endpoints
                    .iter()
                    .filter(|(idx, _)| **idx != ifindex)
                    .map(|(_, ep)| ep.quota_owner),
                [quota_owner, None],
                MAX_VETH_ENDPOINTS_PER_NS,
                MAX_VETH_ENDPOINTS - VETH_ROOT_RESERVE,
            ) {
                return Err(VethError::TableFull);
            }
            if reg.has_name_in_ns(target_ns_id, name_str) {
                return Err(VethError::NameExists);
            }
            if let Some(ep) = reg.endpoints.get_mut(&ifindex) {
                for a in ep.addrs.as_slice() {
                    if old_ip_len < old_ips.len() {
                        old_ips[old_ip_len] = a.addr;
                        old_ip_len += 1;
                    }
                }
                ep.net_ns_id = target_ns_id;
                ep.quota_owner = quota_owner;
                ep.addrs.clear();
                // Linux brings moved veth devices DOWN in the destination namespace
                // until explicitly configured there; keep admin_flags clear of IFF_UP.
                ep.admin_flags &= !IFF_UP;
            } else {
                return Err(VethError::NotFound);
            }
        }
        // Detach from any bridge and cascade-delete VLAN sub-interfaces in `cur_ns_id`.
        crate::bridge::detach_bridge_port_in_ns(cur_ns_id, ifindex);
        crate::vlan::delete_vlans_for_parent(cur_ns_id, ifindex)
    };
    crate::purge_deleted_ifindex_refs(cur_ns_id, ifindex);
    for &ip in &old_ips[..old_ip_len] {
        crate::nat::nat_purge_ip(cur_ns_id, ip);
    }
    Ok(cascade_vlans)
}

/// Update administrative flags (currently `IFF_UP`) on a `veth` endpoint.
pub fn set_veth_flags(
    ns_id: u64,
    ifindex: u32,
    flags: u16,
    change_mask: u16,
) -> Result<u16, VethError> {
    let mut reg = VETH_REGISTRY.write();
    {
        let ep = reg
            .endpoints
            .get_mut(&ifindex)
            .filter(|ep| ep.net_ns_id == ns_id)
            .ok_or(VethError::NotFound)?;
        let mask = change_mask & IFF_UP;
        ep.admin_flags = (ep.admin_flags & !mask) | (flags & mask);
    }
    let ep = reg.endpoints.get(&ifindex).ok_or(VethError::NotFound)?;
    Ok(reg.effective_flags(ep))
}

/// Update the MTU on a `veth` endpoint.
pub fn set_veth_mtu(ns_id: u64, ifindex: u32, mtu: u32) -> Result<(), VethError> {
    if !(MIN_ETH_MTU..=MAX_ETH_MTU).contains(&mtu) {
        return Err(VethError::InvalidMtu);
    }
    let mut reg = VETH_REGISTRY.write();
    let ep = reg
        .endpoints
        .get_mut(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
        .ok_or(VethError::NotFound)?;
    ep.mtu = mtu;
    Ok(())
}

/// Assign an IPv4 address (`addr/prefix_len`) to a `veth` endpoint.
pub fn add_veth_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), VethError> {
    if prefix_len == 0 || prefix_len > 32 {
        return Err(VethError::InvalidPrefix);
    }
    if addr.is_unspecified() || addr.is_broadcast() || addr.is_multicast() || addr.is_loopback() {
        return Err(VethError::InvalidAddress);
    }
    let mut reg = VETH_REGISTRY.write();
    let ep = reg
        .endpoints
        .get_mut(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
        .ok_or(VethError::NotFound)?;
    if ep
        .addrs
        .as_slice()
        .iter()
        .any(|a| a.addr == addr && a.prefix_len == prefix_len)
    {
        return Err(VethError::AddrExists);
    }
    if ep.addrs.len() >= MAX_VETH_ADDRS_PER_LINK {
        return Err(VethError::TableFull);
    }
    ep.addrs
        .try_push(VethIpv4Addr { addr, prefix_len })
        .map_err(|_| VethError::NoMemory)
}

/// Remove an IPv4 address (`addr/prefix_len`) from a `veth` endpoint.
pub fn del_veth_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), VethError> {
    {
        let mut reg = VETH_REGISTRY.write();
        let ep = reg
            .endpoints
            .get_mut(&ifindex)
            .filter(|ep| ep.net_ns_id == ns_id)
            .ok_or(VethError::NotFound)?;
        let pos = ep
            .addrs
            .as_slice()
            .iter()
            .position(|a| a.addr == addr && a.prefix_len == prefix_len)
            .ok_or(VethError::NotFound)?;
        let _ = ep.addrs.remove(pos);
    }
    crate::nat::nat_purge_ip(ns_id, addr);
    Ok(())
}

/// List snapshots of all `veth` endpoints owned by `ns_id` (ordered by `ifindex`).
pub fn list_veth_links(ns_id: u64) -> Result<Vec<VethLinkSnapshot>, VethError> {
    let reg = VETH_REGISTRY.read();
    let mut out = Vec::new();
    for (_, ep) in reg.endpoints.iter() {
        if ep.net_ns_id == ns_id {
            out.try_reserve(1).map_err(|_| VethError::NoMemory)?;
            out.push(reg.snapshot_endpoint(ep)?);
        }
    }
    Ok(out)
}

/// Look up a single `veth` endpoint snapshot in `ns_id` by interface index.
pub fn lookup_veth_by_index(ns_id: u64, ifindex: u32) -> Result<VethLinkSnapshot, VethError> {
    let reg = VETH_REGISTRY.read();
    let ep = reg
        .endpoints
        .get(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
        .ok_or(VethError::NotFound)?;
    reg.snapshot_endpoint(ep)
}

/// Copy the `veth` interface name for `(ns_id, ifindex)` into `out` without heap allocation.
pub fn copy_veth_name(ns_id: u64, ifindex: u32, out: &mut [u8; 16]) -> usize {
    let reg = VETH_REGISTRY.read();
    let Some(ep) = reg
        .endpoints
        .get(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
    else {
        return 0;
    };
    let bytes = ep.name.as_bytes();
    let n = bytes.len().min(15);
    out[..n].copy_from_slice(&bytes[..n]);
    n
}

/// Look up a single `veth` endpoint snapshot in `ns_id` by interface name.
pub fn lookup_veth_by_name(ns_id: u64, name: &str) -> Result<VethLinkSnapshot, VethError> {
    let reg = VETH_REGISTRY.read();
    for (_, ep) in reg.endpoints.iter() {
        if ep.net_ns_id == ns_id && ep.name.as_str() == name {
            return reg.snapshot_endpoint(ep);
        }
    }
    Err(VethError::NotFound)
}

/// Returns `true` iff `ip` is assigned to any `veth` endpoint in `ns_id`.
pub fn is_local_veth_ip(ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = VETH_REGISTRY.read();
    let found = reg
        .endpoints
        .iter()
        .any(|(_, ep)| ep.net_ns_id == ns_id && ep.addrs.as_slice().iter().any(|a| a.addr == ip));
    found
}

/// Return the primary IPv4 address assigned to `(ns_id, ifindex)`, if any.
pub fn veth_primary_ip(ns_id: u64, ifindex: u32) -> Option<Ipv4Addr> {
    let reg = VETH_REGISTRY.read();
    reg.endpoints
        .get(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
        .and_then(|ep| ep.addrs.as_slice().first().map(|a| a.addr))
}

/// Return the MAC address of `(ns_id, ifindex)` if it exists in `ns_id`.
pub fn veth_mac(ns_id: u64, ifindex: u32) -> Option<EthAddr> {
    let reg = VETH_REGISTRY.read();
    reg.endpoints
        .get(&ifindex)
        .filter(|ep| ep.net_ns_id == ns_id)
        .map(|ep| ep.mac)
}

/// Resolve peer delivery info for transmitting a packet out `(ns_id, ifindex)`.
///
/// Returns `None` if the endpoint does not exist in `ns_id`, if its peer is
/// missing, or if either endpoint is administratively DOWN (`!IFF_UP`).
pub fn resolve_veth_tx_peer(ns_id: u64, ifindex: u32) -> Option<VethTxPeer> {
    let reg = VETH_REGISTRY.read();
    let src = reg.endpoints.get(&ifindex)?;
    if src.net_ns_id != ns_id || (src.admin_flags & IFF_UP) == 0 {
        return None;
    }
    let peer = reg.endpoints.get(&src.peer_ifindex)?;
    if (peer.admin_flags & IFF_UP) == 0 {
        return None;
    }
    Some(VethTxPeer {
        src_ifindex: src.ifindex,
        src_mac: src.mac,
        src_ip: src.addrs.as_slice().first().map(|a| a.addr),
        peer_ifindex: peer.ifindex,
        peer_ns_id: peer.net_ns_id,
        peer_mac: peer.mac,
        mtu: src.mtu.min(peer.mtu),
    })
}

/// Increment TX counter on `src_ifindex` and RX counter on `peer_ifindex`.
pub fn record_veth_transfer(src_ifindex: u32, peer_ifindex: u32, frame_bytes: usize) {
    let bytes = frame_bytes as u64;
    let mut reg = VETH_REGISTRY.write();
    if let Some(src) = reg.endpoints.get_mut(&src_ifindex) {
        src.tx_packets = src.tx_packets.saturating_add(1);
        src.tx_bytes = src.tx_bytes.saturating_add(bytes);
    }
    if let Some(peer) = reg.endpoints.get_mut(&peer_ifindex) {
        peer.rx_packets = peer.rx_packets.saturating_add(1);
        peer.rx_bytes = peer.rx_bytes.saturating_add(bytes);
    }
}

/// Heap-backed (fallibly admitted) result of [`veth_drain_ns`], keeping the
/// return value tiny on the kernel stack and avoiding fixed-array truncation
/// when peer endpoints carry cascading VLANs.
pub struct DrainedVethPeers {
    peers: AdmittedVec<(u64, u32)>,
}

impl DrainedVethPeers {
    #[inline]
    pub fn as_slice(&self) -> &[(u64, u32)] {
        self.peers.as_slice()
    }
}

/// Drain all `veth` endpoints owned by a dying namespace `ns_id` and tear down
/// their peers in other namespaces (matching Linux `veth_dellink` on netns exit),
/// invoking `on_removed(peer_ns_id, removed_ifindex)` for every removed peer
/// endpoint and cascading VLAN strictly outside `VIRTUAL_IFACE_ADMIN_LOCK` and
/// `VETH_REGISTRY`.
///
/// Performs zero heap allocations and uses a tiny single-endpoint stack working
/// set so namespace teardown can never lose NAT/route cleanup under OOM or bloat
/// the kernel stack.
pub fn veth_drain_ns_each<F>(ns_id: u64, mut on_removed: F)
where
    F: FnMut(u64, u32),
{
    loop {
        let mut peer_info: Option<(u64, u32)> = None;
        let mut peer_ips = [Ipv4Addr::UNSPECIFIED; MAX_VETH_ADDRS_PER_LINK];
        let mut peer_ip_len = 0usize;
        let mut drained_vlans = crate::vlan::DrainedVlans::EMPTY;
        let mut drained_any = false;

        {
            let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
            {
                let mut reg = VETH_REGISTRY.write();
                let next_idx = reg
                    .endpoints
                    .iter()
                    .find(|(_, ep)| ep.net_ns_id == ns_id)
                    .map(|(&idx, _)| idx);
                if let Some(idx) = next_idx {
                    if let Some(ep) = reg.endpoints.remove(&idx) {
                        drained_any = true;
                        if let Some(peer) = reg.endpoints.remove(&ep.peer_ifindex) {
                            if peer.net_ns_id != ns_id {
                                peer_info = Some((peer.net_ns_id, peer.ifindex));
                                for a in peer.addrs.as_slice() {
                                    if peer_ip_len < peer_ips.len() {
                                        peer_ips[peer_ip_len] = a.addr;
                                        peer_ip_len += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Detach the peer port from any surviving bridge and cascade-delete
            // its VLANs under VIRTUAL_IFACE_ADMIN_LOCK before releasing the lock.
            if let Some((peer_ns_id, peer_ifindex)) = peer_info {
                crate::bridge::detach_bridge_port_in_ns(peer_ns_id, peer_ifindex);
                drained_vlans = crate::vlan::delete_vlans_for_parent(peer_ns_id, peer_ifindex);
            }
        }

        if let Some((peer_ns_id, peer_ifindex)) = peer_info {
            crate::purge_deleted_ifindex_refs(peer_ns_id, peer_ifindex);
            on_removed(peer_ns_id, peer_ifindex);
            for &vidx in drained_vlans.as_slice() {
                crate::purge_deleted_ifindex_refs(peer_ns_id, vidx);
                on_removed(peer_ns_id, vidx);
            }
            for &ip in &peer_ips[..peer_ip_len] {
                crate::nat::nat_purge_ip(peer_ns_id, ip);
            }
        }

        if !drained_any {
            break;
        }
    }
}

/// Drain all `veth` endpoints owned by a dying namespace `ns_id` and return the
/// collected `(peer_ns_id, peer_ifindex)` records in a heap-backed [`DrainedVethPeers`].
/// Callers that require zero-allocation guaranteed route cleanup (such as
/// `NetNamespace::drop`) should use [`veth_drain_ns_each`] directly.
pub fn veth_drain_ns(ns_id: u64) -> DrainedVethPeers {
    let mut peers: AdmittedVec<(u64, u32)> = AdmittedVec::new(HeapClass::NetnsConfig);
    veth_drain_ns_each(ns_id, |peer_ns_id, peer_ifindex| {
        let _ = peers.try_push((peer_ns_id, peer_ifindex));
    });
    DrainedVethPeers { peers }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_share_counts_both_endpoints_and_reserves_root_slots() {
        // Sibling namespaces are charged together, even across a pair.
        let a = Some(0);
        let b = Some(2);
        let c = Some(3);
        let fits = |current: &[Option<u32>], additions| {
            crate::socket::link_share_fits(current.iter().copied(), additions, 2, 6)
        };
        assert!(!fits(&[a], [a, a]));
        assert!(fits(&[a], [a, b]));
        assert!(!fits(&[a, a], [b, a]));
        assert!(fits(&[a, a], [b, b]));
        assert!(!fits(&[a, a, b, b, c, c], [Some(4), None]));
        assert!(fits(&[a, a, b, b, c, c], [None, None]));
    }

    #[test]
    fn veth_lifecycle_move_addrs_and_drain() {
        mm::publish_heap_budgets();

        // Use high synthetic namespace IDs so parallel tests do not collide.
        let ns_a = 900_001;
        let ns_b = 900_002;
        let (a_idx, b_idx) =
            create_veth_pair(ns_a, "veth0", ns_a, "veth1").expect("create veth pair");
        assert!(a_idx >= IFINDEX_VETH_BASE);
        assert!(b_idx >= IFINDEX_VETH_BASE);
        assert_ne!(a_idx, b_idx);

        // Duplicate name rejected in same ns.
        assert_eq!(
            create_veth_pair(ns_a, "veth0", ns_a, "veth2"),
            Err(VethError::NameExists)
        );
        // Reserved names rejected.
        assert_eq!(
            create_veth_pair(ns_a, "lo", ns_a, "veth2"),
            Err(VethError::NameExists)
        );

        // Move veth1 into ns_b.
        move_veth_to_ns(ns_a, b_idx, ns_b).expect("move peer to ns_b");
        assert!(lookup_veth_by_name(ns_a, "veth1").is_err());
        let b_snap = lookup_veth_by_name(ns_b, "veth1").expect("veth1 in ns_b");
        assert_eq!(b_snap.ifindex, b_idx);
        assert_eq!(b_snap.peer_ifindex, a_idx);
        assert_eq!(b_snap.peer_ns_id, ns_a);

        // Carrier (IFF_RUNNING) is only set when BOTH endpoints are IFF_UP.
        assert!(resolve_veth_tx_peer(ns_a, a_idx).is_none());
        let f_a = set_veth_flags(ns_a, a_idx, IFF_UP, IFF_UP).expect("up a");
        assert_eq!(f_a & IFF_RUNNING, 0);
        assert!(resolve_veth_tx_peer(ns_a, a_idx).is_none());
        let f_b = set_veth_flags(ns_b, b_idx, IFF_UP, IFF_UP).expect("up b");
        assert_ne!(f_b & IFF_RUNNING, 0);

        // Assign IPv4 addresses and verify local IP lookup + TX peer resolution.
        add_veth_ipv4(ns_a, a_idx, Ipv4Addr([10, 200, 0, 1]), 24).expect("addr a");
        add_veth_ipv4(ns_b, b_idx, Ipv4Addr([10, 200, 0, 2]), 24).expect("addr b");
        assert!(is_local_veth_ip(ns_a, Ipv4Addr([10, 200, 0, 1])));
        assert!(!is_local_veth_ip(ns_a, Ipv4Addr([10, 200, 0, 2])));

        let tx = resolve_veth_tx_peer(ns_a, a_idx).expect("live peer");
        assert_eq!(tx.peer_ns_id, ns_b);
        assert_eq!(tx.peer_ifindex, b_idx);
        assert_eq!(tx.src_ip, Some(Ipv4Addr([10, 200, 0, 1])));

        // Namespace teardown drains veth1 and also removes its peer veth0 in ns_a.
        let removed_peers = veth_drain_ns(ns_b);
        assert_eq!(removed_peers.as_slice(), &[(ns_a, a_idx)]);
        assert!(lookup_veth_by_index(ns_a, a_idx).is_err());
        assert!(lookup_veth_by_index(ns_b, b_idx).is_err());
    }

    #[test]
    fn veth_ifindex_wraps_recycles_and_purges_cached_refs() {
        mm::publish_heap_budgets();

        // 1. Registry-level wrap-around and live-slot skipping.
        let mut reg = VethRegistry::new();
        reg.next_ifindex_hint = IFINDEX_VETH_END - 1;
        let first = reg.alloc_ifindex(None).expect("alloc last id");
        assert_eq!(first, IFINDEX_VETH_END - 1);
        let second = reg.alloc_ifindex(Some(first)).expect("wrap to base");
        assert_eq!(second, IFINDEX_VETH_BASE);

        // Insert a live endpoint at IFINDEX_VETH_BASE + 1 and verify it is skipped.
        let occupied = IFINDEX_VETH_BASE + 1;
        let ep = VethEndpoint {
            quota_owner: None,
            ifindex: occupied,
            peer_ifindex: first,
            net_ns_id: 901_001,
            name: AdmittedString::try_from_str(HeapClass::NetnsConfig, "keep0").unwrap(),
            mac: mac_for_ifindex(occupied),
            admin_flags: IFF_BROADCAST,
            mtu: DEFAULT_ETH_MTU,
            addrs: AdmittedVec::new(HeapClass::NetnsConfig),
            tx_packets: 0,
            tx_bytes: 0,
            rx_packets: 0,
            rx_bytes: 0,
        };
        reg.endpoints.try_insert(occupied, ep).unwrap();
        let third = reg.alloc_ifindex(None).expect("skip occupied slot");
        assert_eq!(third, IFINDEX_VETH_BASE + 2);

        // Removing the live endpoint allows a later wrap to recycle its id.
        reg.endpoints.remove(&occupied);
        reg.next_ifindex_hint = occupied;
        assert_eq!(reg.alloc_ifindex(None), Ok(occupied));

        // 2. End-to-end delete purges packet_sock, IGMP, and MLD bindings.
        let ns = 901_002;
        let (a_idx, _b_idx) = create_veth_pair(ns, "vrec0", ns, "vrec1").expect("create veth pair");
        let psock = crate::packet_sock::create_packet_socket(
            ns,
            crate::packet_sock::PacketSockKind::PacketRaw,
            crate::packet_sock::ETH_P_ALL,
        )
        .expect("create packet socket");
        crate::packet_sock::bind_packet_ll(psock, a_idx, 0).expect("bind packet socket");
        let mcast_v4 = Ipv4Addr::new(239, 10, 10, 1);
        let mcast_v6 =
            crate::ipv6::Ipv6Addr([0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x99, 0x01]);
        assert_eq!(crate::igmp::join_group(ns, mcast_v4, a_idx), Ok(true));
        assert_eq!(crate::mld::join_group_v6(ns, mcast_v6, a_idx), Ok(true));

        delete_veth_link(ns, a_idx).expect("delete veth");

        let (_, _, _, bound_after, _) =
            crate::packet_sock::get_packet_socket_info(psock).expect("sock still exists");
        assert_eq!(bound_after, crate::packet_sock::DEAD_IFINDEX);
        assert!(!crate::igmp::is_member(ns, mcast_v4));
        assert!(!crate::mld::is_explicit_member_v6(ns, a_idx, mcast_v6));
        crate::packet_sock::close_packet_socket(psock);
    }
}
