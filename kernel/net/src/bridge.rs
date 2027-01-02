//! Linux-Compatible Layer-2 Learning Bridge (`bridge`)
//!
//! Provides software Layer-2 Ethernet bridges scoped to a single network
//! namespace. Enslaved member ports (`veth` endpoints or `TAP` devices) share a
//! broadcast domain with automatic source-MAC learning, aging forwarding
//! database (FDB), unicast forwarding, unknown-unicast/broadcast flooding, and
//! bridge-interface IPv4 gateway addressing (e.g. `br0` / `docker0`).
//!
//! # Locking & Accounting
//! - All retained metadata lives in `mm::AdmittedMap` / `mm::AdmittedVec` /
//!   `mm::AdmittedString` under `HeapClass::NetnsConfig`.
//! - `BRIDGE_REGISTRY` is a pure leaf `RwLock` (never held while invoking
//!   `process_frame`, `VETH_REGISTRY`, `TUNTAP_REGISTRY`, route table locks, or
//!   socket locks).
//! - Bridge interface indices occupy `[IFINDEX_BRIDGE_BASE, IFINDEX_BRIDGE_END)`,
//!   strictly disjoint from `lo`, `eth0`, `veth`, and `tuntap`.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::RwLock;

/// Minimum elapsed time before refreshing an unchanged FDB / IP-MAC entry's
/// timestamp under `BRIDGE_REGISTRY.write()`, keeping steady-state packets on
/// the shared read lock (#457 `net-filter-l2l3-13`).
const FDB_REFRESH_INTERVAL_MS: u64 = 1_000;

use crate::ethernet::EthAddr;
use crate::ipv4::Ipv4Addr;
use crate::route::{
    DEFAULT_ETH_MTU, IFF_BROADCAST, IFF_MULTICAST, IFF_RUNNING, IFF_UP, MAX_ETH_MTU, MIN_ETH_MTU,
};
use crate::veth::validate_ifname;

/// First interface index allocated to Layer-2 bridge devices.
pub const IFINDEX_BRIDGE_BASE: u32 = 0x0100_0000;
/// Exclusive upper bound of Layer-2 bridge interface indices.
pub const IFINDEX_BRIDGE_END: u32 = 0x0200_0000;

/// Global upper bound on live bridge devices across all namespaces.
pub const MAX_BRIDGES: usize = 32;
/// Maximum bridges shared by all child namespaces of a host UID.
pub const MAX_BRIDGES_PER_NS: usize = MAX_BRIDGES / 4; // 8
/// Bridge slots reserved for the root namespace (`ns_id == 0`).
pub const BRIDGE_ROOT_RESERVE: usize = MAX_BRIDGES / 4; // 8
/// Maximum enslaved member ports per bridge.
pub const MAX_BRIDGE_PORTS: usize = 32;
/// Maximum explicit allowed source IPv4 addresses bound to a single bridge port.
pub const MAX_PORT_ALLOWED_IPS: usize = 8;
/// Maximum IPv4 addresses assigned to a single bridge device.
pub const MAX_BRIDGE_ADDRS: usize = 8;
/// Maximum FDB MAC entries per bridge.
pub const MAX_BRIDGE_FDB_ENTRIES: usize = 256;
/// Default FDB entry aging timeout (300 seconds, matching Linux `BR_DEFAULT_AGEING_TIME`).
pub const DEFAULT_FDB_AGING_MS: u64 = 300_000;

/// Returns `true` iff `ifindex` belongs to the Layer-2 bridge range.
#[inline]
pub const fn is_bridge_ifindex(ifindex: u32) -> bool {
    ifindex >= IFINDEX_BRIDGE_BASE && ifindex < IFINDEX_BRIDGE_END
}

/// Errors returned by bridge management operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeError {
    InvalidName,
    InvalidAddress,
    InvalidPrefix,
    InvalidMtu,
    InvalidPort,
    NameExists,
    AddrExists,
    AlreadyEnslaved,
    NotFound,
    TableFull,
    NoMemory,
}

/// One IPv4 address + CIDR prefix assigned to a bridge interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BridgeIpv4Addr {
    pub addr: Ipv4Addr,
    pub prefix_len: u8,
}

/// One learned Forwarding Database (FDB) entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdbEntry {
    pub port_ifindex: u32,
    pub last_seen_ms: u64,
}

/// Immutable snapshot of one bridge device (returned outside `BRIDGE_REGISTRY`).
#[derive(Debug, Clone)]
pub struct BridgeLinkSnapshot {
    pub ifindex: u32,
    pub net_ns_id: u64,
    pub name: String,
    pub mac: EthAddr,
    pub flags: u16,
    pub mtu: u32,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub addrs: Vec<BridgeIpv4Addr>,
    pub ports: Vec<u32>,
}

/// Fixed-capacity stack result describing L2 forwarding targets for a frame
/// traversing a bridge (zero heap allocation on the packet fast path).
#[derive(Debug, Clone, Copy)]
pub struct BridgeForwardPlan {
    pub bridge_ifindex: u32,
    pub bridge_link_gen: u64,
    pub bridge_mac: EthAddr,
    pub bridge_mtu: u32,
    pub bridge_up: bool,
    pub deliver_local: bool,
    pub egress_ports: [u32; MAX_BRIDGE_PORTS],
    pub egress_port_gens: [u64; MAX_BRIDGE_PORTS],
    pub egress_count: usize,
}

impl BridgeForwardPlan {
    #[inline]
    pub fn egress_slice(&self) -> &[u32] {
        &self.egress_ports[..self.egress_count]
    }

    #[inline]
    pub fn egress_gens_slice(&self) -> &[u64] {
        &self.egress_port_gens[..self.egress_count]
    }
}

/// Fixed-capacity stack result returned by [`bridge_drain_ns`].
#[derive(Debug, Clone, Copy)]
pub struct DrainedBridges {
    pub ifindices: [u32; MAX_BRIDGES],
    pub len: usize,
}

impl DrainedBridges {
    const fn empty() -> Self {
        Self {
            ifindices: [0; MAX_BRIDGES],
            len: 0,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.ifindices[..self.len]
    }
}

struct BridgeDevice {
    ifindex: u32,
    link_gen: u64,
    quota_owner: Option<u32>,
    net_ns_id: u64,
    name: AdmittedString,
    mac: EthAddr,
    admin_flags: u16,
    mtu: u32,
    addrs: AdmittedVec<BridgeIpv4Addr>,
    ports: AdmittedVec<u32>,
    fdb: AdmittedMap<EthAddr, FdbEntry>,
    /// Learned `(src_ip -> (src_mac, port_ifindex, last_seen_ms))` neighbor hints
    /// so host-originated and inter-port unicast IPv4 traffic resolves to the
    /// exact learned peer MAC instead of flooding all sibling bridge ports.
    ip_mac: AdmittedMap<u32, (EthAddr, u32, u64)>,
    /// Optional per-port source IPv4 allowlist (`port_ifindex -> allowed_ips`).
    /// When non-empty for a port, frames whose source IPv4 is not listed are
    /// dropped before learning/forwarding (#457 net-filter-l2l3-7).
    port_allowed_ips: AdmittedMap<u32, AdmittedVec<u32>>,
    /// Count of rejected IP->MAC spoofing / cross-port overwrite attempts.
    ip_mac_conflicts: AtomicU64,
    tx_packets: AtomicU64,
    tx_bytes: AtomicU64,
    rx_packets: AtomicU64,
    rx_bytes: AtomicU64,
}

impl BridgeDevice {
    /// Called under both the read lock and, after a lock upgrade, the write
    /// lock. A MAC can be learned into either table first. A fresh FDB hit
    /// gives the owner directly. On a miss or expiry, an IPv4 hint may still
    /// be live (including after FDB eviction), so check those bounded rows too.
    fn accepts_source_mac(&self, port: u32, mac: EthAddr, now_ms: u64) -> bool {
        let live = |owner: u32, seen: u64| {
            now_ms.saturating_sub(seen) <= DEFAULT_FDB_AGING_MS && self.ports.contains(&owner)
        };
        let conflict = match self.fdb.get(&mac) {
            Some(entry) if live(entry.port_ifindex, entry.last_seen_ms) => {
                entry.port_ifindex != port
            }
            _ => self.ip_mac.iter().any(|(_, &(other, owner, seen))| {
                other == mac && owner != port && live(owner, seen)
            }),
        };
        if conflict {
            self.ip_mac_conflicts.fetch_add(1, Ordering::Relaxed);
        }
        !conflict
    }
}

struct BridgeRegistry {
    bridges: AdmittedMap<u32, BridgeDevice>,
    /// Reverse index: `port_ifindex -> (net_ns_id, bridge_ifindex, port_link_gen)`
    /// for O(log N) master lookup and generation-pinned forwarding.
    port_master: AdmittedMap<u32, (u64, u32, u64)>,
    next_ifindex_hint: u32,
}

impl BridgeRegistry {
    const fn new() -> Self {
        Self {
            bridges: AdmittedMap::new(HeapClass::NetnsConfig),
            port_master: AdmittedMap::new(HeapClass::NetnsConfig),
            next_ifindex_hint: IFINDEX_BRIDGE_BASE,
        }
    }

    /// Allocate the lowest free bridge interface index at or after
    /// `self.next_ifindex_hint`, wrapping cleanly across
    /// `[IFINDEX_BRIDGE_BASE, IFINDEX_BRIDGE_END)`.
    fn alloc_ifindex(&mut self) -> Result<u32, BridgeError> {
        self.alloc_ifindex_with(crate::is_ifindex_retiring)
    }

    fn alloc_ifindex_with(
        &mut self,
        is_retiring: impl Fn(u32) -> bool,
    ) -> Result<u32, BridgeError> {
        let range_len = IFINDEX_BRIDGE_END - IFINDEX_BRIDGE_BASE;
        let mut candidate = if self.next_ifindex_hint >= IFINDEX_BRIDGE_BASE
            && self.next_ifindex_hint < IFINDEX_BRIDGE_END
        {
            self.next_ifindex_hint
        } else {
            IFINDEX_BRIDGE_BASE
        };
        for _ in 0..range_len {
            if !self.bridges.contains_key(&candidate) && !is_retiring(candidate) {
                self.next_ifindex_hint = if candidate + 1 < IFINDEX_BRIDGE_END {
                    candidate + 1
                } else {
                    IFINDEX_BRIDGE_BASE
                };
                return Ok(candidate);
            }
            candidate = if candidate + 1 < IFINDEX_BRIDGE_END {
                candidate + 1
            } else {
                IFINDEX_BRIDGE_BASE
            };
        }
        Err(BridgeError::TableFull)
    }

    fn has_name_in_ns(&self, ns_id: u64, name: &str) -> bool {
        self.bridges
            .iter()
            .any(|(_, br)| br.net_ns_id == ns_id && br.name.as_str() == name)
    }

    fn effective_flags(br: &BridgeDevice) -> u16 {
        let mut flags = br.admin_flags;
        if (br.admin_flags & IFF_UP) != 0 {
            flags |= IFF_RUNNING;
        } else {
            flags &= !IFF_RUNNING;
        }
        flags
    }

    fn snapshot_bridge(br: &BridgeDevice) -> Result<BridgeLinkSnapshot, BridgeError> {
        let mut name = String::new();
        name.try_reserve_exact(br.name.len())
            .map_err(|_| BridgeError::NoMemory)?;
        name.push_str(br.name.as_str());

        let mut addrs = Vec::new();
        addrs
            .try_reserve_exact(br.addrs.len())
            .map_err(|_| BridgeError::NoMemory)?;
        addrs.extend_from_slice(br.addrs.as_slice());

        let mut ports = Vec::new();
        ports
            .try_reserve_exact(br.ports.len())
            .map_err(|_| BridgeError::NoMemory)?;
        ports.extend_from_slice(br.ports.as_slice());

        Ok(BridgeLinkSnapshot {
            ifindex: br.ifindex,
            net_ns_id: br.net_ns_id,
            name,
            mac: br.mac,
            flags: Self::effective_flags(br),
            mtu: br.mtu,
            tx_packets: br.tx_packets.load(Ordering::Relaxed),
            tx_bytes: br.tx_bytes.load(Ordering::Relaxed),
            rx_packets: br.rx_packets.load(Ordering::Relaxed),
            rx_bytes: br.rx_bytes.load(Ordering::Relaxed),
            addrs,
            ports,
        })
    }
}

static BRIDGE_REGISTRY: RwLock<BridgeRegistry> = RwLock::new(BridgeRegistry::new());

#[inline]
fn mac_for_bridge_ifindex(ifindex: u32) -> EthAddr {
    let b = ifindex.to_be_bytes();
    EthAddr([0x02, 0x42, 0xac, b[1], b[2], b[3]])
}

#[inline]
fn is_unicast_learnable_mac(mac: EthAddr) -> bool {
    !mac.is_multicast() && !mac.is_zero()
}

/// Returns `true` iff any bridge in `ns_id` currently owns `name`.
pub fn bridge_name_exists_in_ns(ns_id: u64, name: &str) -> bool {
    BRIDGE_REGISTRY.read().has_name_in_ns(ns_id, name)
}

/// Create a new Layer-2 bridge device in `ns_id` (starts administratively DOWN).
pub fn create_bridge(ns_id: u64, name: &str) -> Result<u32, BridgeError> {
    validate_ifname(name).map_err(|e| match e {
        crate::veth::VethError::NameExists => BridgeError::NameExists,
        _ => BridgeError::InvalidName,
    })?;

    let admitted_name = AdmittedString::try_from_str(HeapClass::NetnsConfig, name)
        .map_err(|_| BridgeError::NoMemory)?;

    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    if crate::veth::veth_name_exists_in_ns(ns_id, name)
        || crate::tuntap::tuntap_name_exists_in_ns(ns_id, name)
        || crate::vlan::vlan_name_exists_in_ns(ns_id, name)
    {
        return Err(BridgeError::NameExists);
    }

    let mut reg = BRIDGE_REGISTRY.write();
    if reg
        .bridges
        .len()
        .saturating_add(crate::retiring_count_for_kind(crate::RetireKind::Bridge))
        >= MAX_BRIDGES
    {
        return Err(BridgeError::TableFull);
    }
    let quota_owner = crate::socket::quota_owner(ns_id);
    let (retiring_tenants, retiring_counts) =
        crate::retiring_share_counts(crate::RetireKind::Bridge, [quota_owner, None]);
    if !crate::socket::link_share_fits_with_retiring(
        reg.bridges.values().map(|br| br.quota_owner),
        [quota_owner, None],
        MAX_BRIDGES_PER_NS,
        MAX_BRIDGES - BRIDGE_ROOT_RESERVE,
        retiring_tenants,
        retiring_counts,
    ) {
        return Err(BridgeError::TableFull);
    }
    if reg.has_name_in_ns(ns_id, name) {
        return Err(BridgeError::NameExists);
    }
    reg.bridges
        .try_reserve(1)
        .map_err(|_| BridgeError::NoMemory)?;

    let ifindex = reg.alloc_ifindex()?;
    let br = BridgeDevice {
        quota_owner,
        ifindex,
        link_gen: crate::alloc_virtual_link_gen(),
        net_ns_id: ns_id,
        name: admitted_name,
        mac: mac_for_bridge_ifindex(ifindex),
        admin_flags: IFF_BROADCAST | IFF_MULTICAST,
        mtu: DEFAULT_ETH_MTU,
        addrs: AdmittedVec::new(HeapClass::NetnsConfig),
        ports: AdmittedVec::new(HeapClass::NetnsConfig),
        fdb: AdmittedMap::new(HeapClass::NetnsConfig),
        ip_mac: AdmittedMap::new(HeapClass::NetnsConfig),
        port_allowed_ips: AdmittedMap::new(HeapClass::NetnsConfig),
        ip_mac_conflicts: AtomicU64::new(0),
        tx_packets: AtomicU64::new(0),
        tx_bytes: AtomicU64::new(0),
        rx_packets: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
    };
    reg.bridges
        .try_insert(ifindex, br)
        .map_err(|_| BridgeError::NoMemory)?;
    Ok(ifindex)
}

/// Delete a bridge in `ns_id`, detaching all enslaved ports and clearing its
/// IPv4 addresses from the NAT local-IP cache.
pub fn delete_bridge(
    ns_id: u64,
    ifindex: u32,
) -> Result<(crate::vlan::DrainedVlans, crate::IfindexRetireGuard), BridgeError> {
    let mut local_ips = [Ipv4Addr::UNSPECIFIED; MAX_BRIDGE_ADDRS];
    let mut local_ip_len = 0usize;

    let (cascade_vlans, guard) = {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        let guard = {
            let mut reg = BRIDGE_REGISTRY.write();
            let quota_owner = match reg.bridges.get(&ifindex) {
                Some(br) if br.net_ns_id == ns_id => br.quota_owner,
                _ => return Err(BridgeError::NotFound),
            };
            let guard = crate::IfindexRetireGuard::new_token();
            guard.reserve_deleted(crate::RetireKind::Bridge, ifindex, ns_id, quota_owner);
            let br = reg.bridges.remove(&ifindex).ok_or(BridgeError::NotFound)?;
            for &port_ifindex in br.ports.as_slice() {
                reg.port_master.remove(&port_ifindex);
            }
            for a in br.addrs.as_slice() {
                if local_ip_len < local_ips.len() {
                    local_ips[local_ip_len] = a.addr;
                    local_ip_len += 1;
                }
            }
            guard
        };
        let vlans = crate::vlan::remove_vlans_for_parent_locked(ns_id, ifindex);
        (vlans, guard)
    };

    crate::purge_deleted_ifindex_refs(ns_id, ifindex);
    crate::vlan::purge_drained_vlan_refs(ns_id, &cascade_vlans);
    for &ip in &local_ips[..local_ip_len] {
        crate::nat::nat_purge_ip(ns_id, ip);
    }
    Ok((cascade_vlans, guard))
}

/// Enslave a member port (`veth` or `TAP`) to `bridge_ifindex` within `ns_id`.
pub fn add_bridge_port(
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
) -> Result<(), BridgeError> {
    if !is_bridge_ifindex(bridge_ifindex) || is_bridge_ifindex(port_ifindex) {
        return Err(BridgeError::InvalidPort);
    }

    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();

    // Verify the port exists in `ns_id` and is L2-capable (veth or TAP), allocation-free.
    let port_valid = if crate::veth::is_veth_ifindex(port_ifindex) {
        crate::veth::veth_exists_in_ns(ns_id, port_ifindex)
    } else if crate::tuntap::is_tuntap_ifindex(port_ifindex) {
        crate::tuntap::is_tuntap_tap_in_ns(ns_id, port_ifindex)
    } else {
        false
    };
    if !port_valid {
        return Err(BridgeError::InvalidPort);
    }
    let port_link_gen =
        crate::ifindex_link_generation(ns_id, port_ifindex).ok_or(BridgeError::InvalidPort)?;

    let mut reg = BRIDGE_REGISTRY.write();
    if let Some(&(existing_ns, existing_br, _)) = reg.port_master.get(&port_ifindex) {
        if existing_ns == ns_id && existing_br == bridge_ifindex {
            return Ok(());
        }
        return Err(BridgeError::AlreadyEnslaved);
    }

    // Ensure the target bridge exists and has room before mutating `port_master`.
    {
        let br = reg
            .bridges
            .get(&bridge_ifindex)
            .filter(|b| b.net_ns_id == ns_id)
            .ok_or(BridgeError::NotFound)?;
        if br.ports.len() >= MAX_BRIDGE_PORTS {
            return Err(BridgeError::TableFull);
        }
    }

    reg.port_master
        .try_reserve(1)
        .map_err(|_| BridgeError::NoMemory)?;
    {
        let br = reg
            .bridges
            .get_mut(&bridge_ifindex)
            .ok_or(BridgeError::NotFound)?;
        br.ports
            .try_push(port_ifindex)
            .map_err(|_| BridgeError::NoMemory)?;
    }
    if reg
        .port_master
        .try_insert(port_ifindex, (ns_id, bridge_ifindex, port_link_gen))
        .is_err()
    {
        if let Some(br) = reg.bridges.get_mut(&bridge_ifindex) {
            if let Some(pos) = br.ports.as_slice().iter().position(|&p| p == port_ifindex) {
                br.ports.remove(pos);
            }
        }
        return Err(BridgeError::NoMemory);
    }
    Ok(())
}

/// Preflight and reserve destination bridge capacity for enslaving `port_ifindex`
/// into `bridge_ifindex` in `ns_id`. Caller MUST hold `VIRTUAL_IFACE_ADMIN_LOCK`
/// across both this call and the matching [`commit_reserved_bridge_port_admin_locked`]
/// call so no concurrent operation can delete the bridge or consume its reserved slot.
pub(crate) fn preflight_reserve_bridge_port_admin_locked(
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
) -> Result<(), BridgeError> {
    if !is_bridge_ifindex(bridge_ifindex) || is_bridge_ifindex(port_ifindex) {
        return Err(BridgeError::InvalidPort);
    }
    let mut reg = BRIDGE_REGISTRY.write();
    if let Some(&(existing_ns, existing_br, _)) = reg.port_master.get(&port_ifindex) {
        if existing_ns == ns_id && existing_br == bridge_ifindex {
            return Ok(());
        }
        if existing_ns == ns_id {
            return Err(BridgeError::AlreadyEnslaved);
        }
    }
    let port_already_present = {
        let br = reg
            .bridges
            .get(&bridge_ifindex)
            .filter(|b| b.net_ns_id == ns_id)
            .ok_or(BridgeError::NotFound)?;
        let present = br.ports.as_slice().contains(&port_ifindex);
        if !present && br.ports.len() >= MAX_BRIDGE_PORTS {
            return Err(BridgeError::TableFull);
        }
        present
    };
    reg.port_master
        .ensure_capacity_for(1)
        .map_err(|_| BridgeError::NoMemory)?;
    if !port_already_present {
        let br = reg
            .bridges
            .get_mut(&bridge_ifindex)
            .ok_or(BridgeError::NotFound)?;
        br.ports.try_reserve(1).map_err(|_| BridgeError::NoMemory)?;
    }
    Ok(())
}

/// Infallibly detach any bridge enslavement in `old_ns_id` and commit the
/// destination bridge port enslavement previously reserved by
/// [`preflight_reserve_bridge_port_admin_locked`] under the same
/// `VIRTUAL_IFACE_ADMIN_LOCK` critical section.
pub(crate) fn commit_reserved_bridge_port_admin_locked(
    old_ns_id: u64,
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
    port_link_gen: u64,
) {
    let mut reg = BRIDGE_REGISTRY.write();
    let old_bridge = if let Some(entry) = reg.port_master.get_mut(&port_ifindex) {
        if entry.0 == old_ns_id {
            let prev_br = entry.1;
            *entry = (ns_id, bridge_ifindex, port_link_gen);
            Some(prev_br)
        } else {
            None
        }
    } else {
        let inserted = reg
            .port_master
            .insert_unique_reserved(port_ifindex, (ns_id, bridge_ifindex, port_link_gen));
        debug_assert!(
            inserted.is_ok(),
            "preflight_reserve_bridge_port_admin_locked must reserve port_master capacity"
        );
        None
    };
    if let Some(prev_br) = old_bridge {
        if let Some(br) = reg.bridges.get_mut(&prev_br) {
            if let Some(pos) = br.ports.as_slice().iter().position(|&p| p == port_ifindex) {
                br.ports.remove(pos);
            }
            purge_port_learned_entries(br, port_ifindex);
        }
    }
    if let Some(br) = reg
        .bridges
        .get_mut(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)
    {
        if !br.ports.as_slice().contains(&port_ifindex) {
            let pushed = br.ports.push_reserved(port_ifindex);
            debug_assert!(
                pushed.is_ok(),
                "preflight_reserve_bridge_port_admin_locked must reserve br.ports capacity"
            );
        }
    }
}

/// Purge FDB and IP->MAC entries referencing `port_ifindex` using small fixed
/// stack batches (keeps stack usage minimal on the 16 KiB guarded kernel stack).
fn purge_port_learned_entries(br: &mut BridgeDevice, port_ifindex: u32) {
    loop {
        let mut stale_macs = [EthAddr::ZERO; 32];
        let mut stale_len = 0usize;
        for (&mac, entry) in br.fdb.iter() {
            if entry.port_ifindex == port_ifindex {
                stale_macs[stale_len] = mac;
                stale_len += 1;
                if stale_len == stale_macs.len() {
                    break;
                }
            }
        }
        if stale_len == 0 {
            break;
        }
        for &mac in &stale_macs[..stale_len] {
            br.fdb.remove(&mac);
        }
    }
    loop {
        let mut stale_ips = [0u32; 32];
        let mut stale_len = 0usize;
        for (&ip, &(_, port, _)) in br.ip_mac.iter() {
            if port == port_ifindex {
                stale_ips[stale_len] = ip;
                stale_len += 1;
                if stale_len == stale_ips.len() {
                    break;
                }
            }
        }
        if stale_len == 0 {
            break;
        }
        for &ip in &stale_ips[..stale_len] {
            br.ip_mac.remove(&ip);
        }
    }
    br.port_allowed_ips.remove(&port_ifindex);
}

/// Detach a port from its master bridge regardless of namespace (used on device destruction).
/// Also purges all FDB and learned IP->MAC entries pointing to `port_ifindex`.
pub fn detach_bridge_port(port_ifindex: u32) {
    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    let mut reg = BRIDGE_REGISTRY.write();
    let Some((_, bridge_ifindex, _)) = reg.port_master.remove(&port_ifindex) else {
        return;
    };
    if let Some(br) = reg.bridges.get_mut(&bridge_ifindex) {
        if let Some(pos) = br.ports.as_slice().iter().position(|&p| p == port_ifindex) {
            br.ports.remove(pos);
        }
        purge_port_learned_entries(br, port_ifindex);
    }
}

/// Detach a port from its master bridge ONLY if the port is currently enslaved inside `ns_id`.
/// Serialized under `VIRTUAL_IFACE_ADMIN_LOCK` so concurrent detaches cannot reclaim capacity
/// reserved by an in-flight namespace migration preflight.
pub fn detach_bridge_port_in_ns(ns_id: u64, port_ifindex: u32) {
    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    detach_bridge_port_in_ns_admin_locked(ns_id, port_ifindex);
}

/// Internal variant of [`detach_bridge_port_in_ns`] for callers already holding
/// `VIRTUAL_IFACE_ADMIN_LOCK`.
pub(crate) fn detach_bridge_port_in_ns_admin_locked(ns_id: u64, port_ifindex: u32) {
    let mut reg = BRIDGE_REGISTRY.write();
    let matches_ns = reg
        .port_master
        .get(&port_ifindex)
        .is_some_and(|&(owner_ns, _, _)| owner_ns == ns_id);
    if !matches_ns {
        return;
    }
    let Some((_, bridge_ifindex, _)) = reg.port_master.remove(&port_ifindex) else {
        return;
    };
    if let Some(br) = reg.bridges.get_mut(&bridge_ifindex) {
        if let Some(pos) = br.ports.as_slice().iter().position(|&p| p == port_ifindex) {
            br.ports.remove(pos);
        }
        purge_port_learned_entries(br, port_ifindex);
    }
}

/// Return the master bridge `ifindex` for `port_ifindex` inside `ns_id`, if enslaved.
pub fn bridge_master_of(ns_id: u64, port_ifindex: u32) -> Option<u32> {
    bridge_master_of_gen(ns_id, port_ifindex, None)
}

/// Return the master bridge `ifindex` for `port_ifindex` inside `ns_id`,
/// optionally verifying the enslaved port's `link_gen`.
pub fn bridge_master_of_gen(
    ns_id: u64,
    port_ifindex: u32,
    expected_port_gen: Option<u64>,
) -> Option<u32> {
    let reg = BRIDGE_REGISTRY.read();
    reg.port_master
        .get(&port_ifindex)
        .and_then(|&(owner_ns, br_idx, port_gen)| {
            (owner_ns == ns_id && expected_port_gen.map_or(true, |g| port_gen == g))
                .then_some(br_idx)
        })
}

/// Update administrative flags (`IFF_UP`) on a bridge device.
pub fn set_bridge_flags(
    ns_id: u64,
    ifindex: u32,
    new_flags: u16,
    change_mask: u16,
) -> Result<u16, BridgeError> {
    let mut reg = BRIDGE_REGISTRY.write();
    let br = reg
        .bridges
        .get_mut(&ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .ok_or(BridgeError::NotFound)?;
    if (change_mask & IFF_UP) != 0 {
        if (new_flags & IFF_UP) != 0 {
            br.admin_flags |= IFF_UP;
        } else {
            br.admin_flags &= !IFF_UP;
        }
    }
    Ok(BridgeRegistry::effective_flags(br))
}

/// Update the MTU on a bridge device.
pub fn set_bridge_mtu(ns_id: u64, ifindex: u32, mtu: u32) -> Result<(), BridgeError> {
    if !(MIN_ETH_MTU..=MAX_ETH_MTU).contains(&mtu) {
        return Err(BridgeError::InvalidMtu);
    }
    let mut reg = BRIDGE_REGISTRY.write();
    let br = reg
        .bridges
        .get_mut(&ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .ok_or(BridgeError::NotFound)?;
    br.mtu = mtu;
    Ok(())
}

/// Assign an IPv4 address (`addr/prefix_len`) to a bridge device.
pub fn add_bridge_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), BridgeError> {
    if addr.is_unspecified() || addr.is_loopback() || addr.is_broadcast() || addr.is_multicast() {
        return Err(BridgeError::InvalidAddress);
    }
    if prefix_len == 0 || prefix_len > 32 {
        return Err(BridgeError::InvalidPrefix);
    }
    let mut reg = BRIDGE_REGISTRY.write();
    let br = reg
        .bridges
        .get_mut(&ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .ok_or(BridgeError::NotFound)?;
    if br
        .addrs
        .as_slice()
        .iter()
        .any(|a| a.addr == addr && a.prefix_len == prefix_len)
    {
        return Err(BridgeError::AddrExists);
    }
    if br.addrs.len() >= MAX_BRIDGE_ADDRS {
        return Err(BridgeError::TableFull);
    }
    br.addrs
        .try_push(BridgeIpv4Addr { addr, prefix_len })
        .map_err(|_| BridgeError::NoMemory)?;
    Ok(())
}

/// Remove an IPv4 address from a bridge device.
pub fn del_bridge_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), BridgeError> {
    {
        let mut reg = BRIDGE_REGISTRY.write();
        let br = reg
            .bridges
            .get_mut(&ifindex)
            .filter(|b| b.net_ns_id == ns_id)
            .ok_or(BridgeError::NotFound)?;
        let pos = br
            .addrs
            .as_slice()
            .iter()
            .position(|a| a.addr == addr && (prefix_len == 0 || a.prefix_len == prefix_len))
            .ok_or(BridgeError::NotFound)?;
        br.addrs.remove(pos);
    }
    crate::nat::nat_purge_ip(ns_id, addr);
    Ok(())
}

/// List snapshots of all bridge devices in `ns_id`.
pub fn list_bridges(ns_id: u64) -> Result<Vec<BridgeLinkSnapshot>, BridgeError> {
    let reg = BRIDGE_REGISTRY.read();
    let mut out = Vec::new();
    for (_, br) in reg.bridges.iter() {
        if br.net_ns_id == ns_id {
            out.try_reserve(1).map_err(|_| BridgeError::NoMemory)?;
            out.push(BridgeRegistry::snapshot_bridge(br)?);
        }
    }
    Ok(out)
}

/// Look up a bridge snapshot in `ns_id` by `ifindex`.
pub fn lookup_bridge_by_index(ns_id: u64, ifindex: u32) -> Result<BridgeLinkSnapshot, BridgeError> {
    let reg = BRIDGE_REGISTRY.read();
    let br = reg
        .bridges
        .get(&ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .ok_or(BridgeError::NotFound)?;
    BridgeRegistry::snapshot_bridge(br)
}

/// Copy the bridge interface name for `(ns_id, ifindex)` into `out` without heap allocation.
pub fn copy_bridge_name(ns_id: u64, ifindex: u32, out: &mut [u8; 16]) -> usize {
    let reg = BRIDGE_REGISTRY.read();
    let Some(br) = reg.bridges.get(&ifindex).filter(|b| b.net_ns_id == ns_id) else {
        return 0;
    };
    let bytes = br.name.as_bytes();
    let n = bytes.len().min(15);
    out[..n].copy_from_slice(&bytes[..n]);
    n
}

/// Look up a bridge snapshot in `ns_id` by interface name.
pub fn lookup_bridge_by_name(ns_id: u64, name: &str) -> Result<BridgeLinkSnapshot, BridgeError> {
    let reg = BRIDGE_REGISTRY.read();
    let br = reg
        .bridges
        .iter()
        .find_map(|(_, b)| (b.net_ns_id == ns_id && b.name.as_str() == name).then_some(b))
        .ok_or(BridgeError::NotFound)?;
    BridgeRegistry::snapshot_bridge(br)
}

/// Returns `true` iff `ip` is assigned to any bridge device in `ns_id`.
pub fn is_local_bridge_ip(ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = BRIDGE_REGISTRY.read();
    let found = reg
        .bridges
        .iter()
        .any(|(_, b)| b.net_ns_id == ns_id && b.addrs.as_slice().iter().any(|a| a.addr == ip));
    found
}

/// Returns `true` iff `ip` is the directed subnet broadcast address of any
/// bridge interface address in `ns_id`.
pub fn is_local_bridge_broadcast(ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = BRIDGE_REGISTRY.read();
    let found = reg.bridges.iter().any(|(_, b)| {
        b.net_ns_id == ns_id
            && b.addrs
                .as_slice()
                .iter()
                .any(|a| crate::stack::is_directed_subnet_broadcast(a.addr, a.prefix_len, ip))
    });
    found
}

/// Return the primary IPv4 address assigned to bridge `ifindex` in `ns_id`.
pub fn bridge_primary_ip(ns_id: u64, ifindex: u32) -> Option<Ipv4Addr> {
    let reg = BRIDGE_REGISTRY.read();
    let br = reg.bridges.get(&ifindex).filter(|b| b.net_ns_id == ns_id)?;
    br.addrs.as_slice().first().map(|a| a.addr)
}

/// Allocation-free check whether bridge `ifindex` currently exists in `ns_id`.
#[inline]
pub fn bridge_exists_in_ns(ns_id: u64, ifindex: u32) -> bool {
    bridge_link_gen_in_ns(ns_id, ifindex).is_some()
}

/// Allocation-free lookup of the live monotonic link generation for bridge `ifindex` in `ns_id`.
#[inline]
pub fn bridge_link_gen_in_ns(ns_id: u64, ifindex: u32) -> Option<u64> {
    BRIDGE_REGISTRY
        .read()
        .bridges
        .get(&ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .map(|b| b.link_gen)
}

/// Return the MAC address of bridge `ifindex` in `ns_id`.
pub fn bridge_mac(ns_id: u64, ifindex: u32) -> Option<EthAddr> {
    bridge_mac_gen(ns_id, ifindex, None)
}

/// Return the MAC address of bridge `ifindex` in `ns_id`, optionally pinning
/// `expected_gen` under the same `BRIDGE_REGISTRY` read guard.
pub fn bridge_mac_gen(ns_id: u64, ifindex: u32, expected_gen: Option<u64>) -> Option<EthAddr> {
    let reg = BRIDGE_REGISTRY.read();
    reg.bridges
        .get(&ifindex)
        .filter(|b| b.net_ns_id == ns_id && expected_gen.map_or(true, |g| b.link_gen == g))
        .map(|b| b.mac)
}

/// Bind an explicit set of allowed source IPv4 addresses to an enslaved bridge
/// port (`addrs.is_empty()` clears the port's allowlist). Frames arriving on
/// `port_ifindex` whose source IPv4 is not in its allowlist are dropped before
/// neighbor learning and forwarding (#457 net-filter-l2l3-7).
pub fn set_bridge_port_allowed_ipv4(
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
    addrs: &[Ipv4Addr],
) -> Result<(), BridgeError> {
    if addrs.len() > MAX_PORT_ALLOWED_IPS {
        return Err(BridgeError::TableFull);
    }
    for &addr in addrs {
        if addr.is_unspecified() || addr.is_loopback() || addr.is_broadcast() || addr.is_multicast()
        {
            return Err(BridgeError::InvalidAddress);
        }
    }
    let mut reg = BRIDGE_REGISTRY.write();
    let br = reg
        .bridges
        .get_mut(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .ok_or(BridgeError::NotFound)?;
    if !br.ports.as_slice().contains(&port_ifindex) {
        return Err(BridgeError::InvalidPort);
    }
    if addrs.is_empty() {
        br.port_allowed_ips.remove(&port_ifindex);
        return Ok(());
    }
    let mut list = AdmittedVec::new(HeapClass::NetnsConfig);
    list.try_reserve_exact(addrs.len())
        .map_err(|_| BridgeError::NoMemory)?;
    for &addr in addrs {
        let key = u32::from_be_bytes(addr.0);
        if !list.as_slice().contains(&key) {
            list.push_reserved(key).map_err(|_| BridgeError::NoMemory)?;
        }
    }
    br.port_allowed_ips
        .try_insert(port_ifindex, list)
        .map_err(|_| BridgeError::NoMemory)?;
    // Purge any previously learned IP->MAC bindings on this port that are no
    // longer permitted by the updated allowlist so stale entries cannot keep
    // steering traffic or blocking legitimate relearning on another port.
    loop {
        let mut stale = [0u32; 32];
        let mut n = 0usize;
        if let Some(allowed) = br.port_allowed_ips.get(&port_ifindex) {
            for (&ip, &(_, port, _)) in br.ip_mac.iter() {
                if port == port_ifindex && !allowed.as_slice().contains(&ip) {
                    stale[n] = ip;
                    n += 1;
                    if n == stale.len() {
                        break;
                    }
                }
            }
        }
        if n == 0 {
            break;
        }
        for &ip in &stale[..n] {
            br.ip_mac.remove(&ip);
        }
    }
    Ok(())
}

/// Return the number of rejected bridge IPv4->MAC spoofing / cross-port
/// conflict attempts recorded on `bridge_ifindex`.
pub fn bridge_ip_mac_conflicts(ns_id: u64, bridge_ifindex: u32) -> u64 {
    let reg = BRIDGE_REGISTRY.read();
    reg.bridges
        .get(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)
        .map(|b| b.ip_mac_conflicts.load(Ordering::Relaxed))
        .unwrap_or(0)
}

/// Record a learned `(src_ip -> (src_mac, port_ifindex))` binding on `bridge_ifindex`.
///
/// Returns `false` if the frame must be dropped before FDB learning and
/// forwarding: either `port_ifindex` has an explicit source-IP allowlist that
/// rejects `src_ip`, or `src_ip` or `src_mac` has a fresh binding owned by another
/// still-enslaved port (closing both IP->MAC and FDB cross-port hijacking,
/// `#457 net-filter-l2l3-7`).
pub fn bridge_learn_ipv4_mac(
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
    src_ip: Ipv4Addr,
    src_mac: EthAddr,
    now_ms: u64,
) -> bool {
    bridge_learn_ipv4_mac_gen(
        ns_id,
        bridge_ifindex,
        port_ifindex,
        None,
        src_ip,
        src_mac,
        now_ms,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bridge_learn_ipv4_mac_gen(
    ns_id: u64,
    bridge_ifindex: u32,
    port_ifindex: u32,
    expected_port_gen: Option<u64>,
    src_ip: Ipv4Addr,
    src_mac: EthAddr,
    now_ms: u64,
) -> bool {
    let ip_key = u32::from_be_bytes(src_ip.0);
    // Fast path: check under shared read lock so steady-state packets whose
    // `(ip -> mac, port)` is already fresh do not take `BRIDGE_REGISTRY.write()`
    // (#457 `net-filter-l2l3-13`).
    {
        let reg = BRIDGE_REGISTRY.read();
        let Some(br) = reg
            .bridges
            .get(&bridge_ifindex)
            .filter(|b| b.net_ns_id == ns_id)
        else {
            return true;
        };
        if !br.ports.as_slice().contains(&port_ifindex) {
            return true;
        }
        if let Some(expected_gen) = expected_port_gen {
            if !reg
                .port_master
                .get(&port_ifindex)
                .is_some_and(|&(owner_ns, br_idx, g)| {
                    owner_ns == ns_id && br_idx == bridge_ifindex && g == expected_gen
                })
            {
                return false;
            }
        }
        if let Some(allowed) = br.port_allowed_ips.get(&port_ifindex) {
            if !allowed.as_slice().contains(&ip_key) {
                br.ip_mac_conflicts.fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }
        if !br.accepts_source_mac(port_ifindex, src_mac, now_ms) {
            return false;
        }
        if src_ip.is_unspecified()
            || src_ip.is_loopback()
            || src_ip.is_broadcast()
            || src_ip.is_multicast()
            || !is_unicast_learnable_mac(src_mac)
            || src_mac == br.mac
        {
            return true;
        }
        if let Some(&(old_mac, old_port, old_ts)) = br.ip_mac.get(&ip_key) {
            let old_fresh = now_ms.saturating_sub(old_ts) <= DEFAULT_FDB_AGING_MS;
            let old_port_present = br.ports.as_slice().contains(&old_port);
            if old_port != port_ifindex && old_fresh && old_port_present {
                br.ip_mac_conflicts.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            if old_mac == src_mac
                && old_port == port_ifindex
                && now_ms.saturating_sub(old_ts) < FDB_REFRESH_INTERVAL_MS
            {
                return true;
            }
        }
    }

    let mut reg = BRIDGE_REGISTRY.write();
    let BridgeRegistry {
        bridges,
        port_master,
        ..
    } = &mut *reg;
    let Some(br) = bridges
        .get_mut(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)
    else {
        return true;
    };
    if !br.ports.as_slice().contains(&port_ifindex) {
        return true;
    }
    if let Some(expected_gen) = expected_port_gen {
        if !port_master
            .get(&port_ifindex)
            .is_some_and(|&(owner_ns, br_idx, g)| {
                owner_ns == ns_id && br_idx == bridge_ifindex && g == expected_gen
            })
        {
            return false;
        }
    }
    // Enforce explicit per-port source IPv4 allowlist BEFORE skipping
    // non-learnable MACs or special IPs so spoofed frames cannot bypass the
    // allowlist by using a non-learnable or bridge-owned source MAC.
    if let Some(allowed) = br.port_allowed_ips.get(&port_ifindex) {
        if !allowed.as_slice().contains(&ip_key) {
            br.ip_mac_conflicts.fetch_add(1, Ordering::Relaxed);
            return false;
        }
    }
    if !br.accepts_source_mac(port_ifindex, src_mac, now_ms) {
        return false;
    }
    if src_ip.is_unspecified()
        || src_ip.is_loopback()
        || src_ip.is_broadcast()
        || src_ip.is_multicast()
        || !is_unicast_learnable_mac(src_mac)
        || src_mac == br.mac
    {
        return true;
    }
    if let Some(&(_, old_port, old_ts)) = br.ip_mac.get(&ip_key) {
        let old_fresh = now_ms.saturating_sub(old_ts) <= DEFAULT_FDB_AGING_MS;
        let old_port_present = br.ports.as_slice().contains(&old_port);
        if old_port != port_ifindex && old_fresh && old_port_present {
            br.ip_mac_conflicts.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if let Some(existing) = br.ip_mac.get_mut(&ip_key) {
            *existing = (src_mac, port_ifindex, now_ms);
        }
        return true;
    }
    if br.ip_mac.len() >= MAX_BRIDGE_FDB_ENTRIES {
        let evict_ip = br
            .ip_mac
            .iter()
            .find(|(_, &(_, port, ts))| {
                now_ms.saturating_sub(ts) > DEFAULT_FDB_AGING_MS
                    || !br.ports.as_slice().contains(&port)
            })
            .map(|(&ip, _)| ip)
            .or_else(|| {
                br.ip_mac
                    .iter()
                    .min_by_key(|(_, &(_, _, ts))| ts)
                    .map(|(&ip, _)| ip)
            });
        if let Some(old_ip) = evict_ip {
            br.ip_mac.remove(&old_ip);
        }
    }
    let _ = br
        .ip_mac
        .try_insert_unowned(ip_key, (src_mac, port_ifindex, now_ms));
    true
}

/// Look up a learned peer MAC for `dst_ip` on `bridge_ifindex` (if fresh and port still enslaved).
pub fn bridge_lookup_ipv4_mac(
    ns_id: u64,
    bridge_ifindex: u32,
    dst_ip: Ipv4Addr,
    now_ms: u64,
) -> Option<EthAddr> {
    let reg = BRIDGE_REGISTRY.read();
    let br = reg
        .bridges
        .get(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)?;
    let ip_key = u32::from_be_bytes(dst_ip.0);
    let &(mac, port, ts) = br.ip_mac.get(&ip_key)?;
    if now_ms.saturating_sub(ts) <= DEFAULT_FDB_AGING_MS && br.ports.as_slice().contains(&port) {
        Some(mac)
    } else {
        None
    }
}

/// Account accepted egress frame counters on a bridge after MTU & NAT checks pass.
///
/// Uses `BRIDGE_REGISTRY.read()` with atomic counters (#457 `net-filter-l2l3-13`).
pub fn record_bridge_tx(ns_id: u64, bridge_ifindex: u32, frame_bytes: usize) {
    let reg = BRIDGE_REGISTRY.read();
    if let Some(br) = reg
        .bridges
        .get(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id)
    {
        br.tx_packets.fetch_add(1, Ordering::Relaxed);
        br.tx_bytes.fetch_add(frame_bytes as u64, Ordering::Relaxed);
    }
}

/// Compute Layer-2 forwarding plan for a frame entering `bridge_ifindex`
/// (either arriving on enslaved `ingress_port = Some(port)` or originated locally
/// by the bridge interface itself with `ingress_port = None`).
///
/// Learns `(src_mac -> ingress_port)` in the bridge FDB, ages stale FDB entries,
/// enforces the bridge MTU before accounting RX counters, and returns a
/// zero-allocation stack [`BridgeForwardPlan`].
pub fn bridge_forward_decision(
    ns_id: u64,
    bridge_ifindex: u32,
    ingress_port: Option<u32>,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    frame_bytes: usize,
    now_ms: u64,
) -> Option<BridgeForwardPlan> {
    bridge_forward_decision_gen(
        ns_id,
        bridge_ifindex,
        None,
        ingress_port,
        src_mac,
        dst_mac,
        frame_bytes,
        now_ms,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bridge_forward_decision_gen(
    ns_id: u64,
    bridge_ifindex: u32,
    expected_gen: Option<u64>,
    ingress_port: Option<u32>,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    frame_bytes: usize,
    now_ms: u64,
) -> Option<BridgeForwardPlan> {
    bridge_forward_decision_with_gens(
        ns_id,
        bridge_ifindex,
        expected_gen,
        ingress_port.map(|p| (p, None)),
        src_mac,
        dst_mac,
        frame_bytes,
        now_ms,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bridge_forward_decision_with_gens(
    ns_id: u64,
    bridge_ifindex: u32,
    expected_gen: Option<u64>,
    ingress_port: Option<(u32, Option<u64>)>,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    frame_bytes: usize,
    now_ms: u64,
) -> Option<BridgeForwardPlan> {
    // Fast path under shared read lock: when FDB does not need insertion,
    // port movement, >=1s refresh, or stale-destination eviction, compute the
    // full forwarding plan and update atomic RX counters without taking
    // `BRIDGE_REGISTRY.write()` (#457 `net-filter-l2l3-13`).
    {
        let reg = BRIDGE_REGISTRY.read();
        let br = reg
            .bridges
            .get(&bridge_ifindex)
            .filter(|b| b.net_ns_id == ns_id && expected_gen.map_or(true, |g| b.link_gen == g))?;
        let checked_ingress = if let Some((port, port_gen)) = ingress_port {
            if !br.ports.as_slice().contains(&port) {
                return None;
            }
            if let Some(expected_port_gen) = port_gen {
                if !reg
                    .port_master
                    .get(&port)
                    .is_some_and(|&(owner_ns, br_idx, g)| {
                        owner_ns == ns_id && br_idx == bridge_ifindex && g == expected_port_gen
                    })
                {
                    return None;
                }
            }
            Some(port)
        } else {
            None
        };

        let bridge_up = (br.admin_flags & IFF_UP) != 0;
        if !bridge_up {
            return Some(BridgeForwardPlan {
                bridge_ifindex,
                bridge_link_gen: br.link_gen,
                bridge_mac: br.mac,
                bridge_mtu: br.mtu,
                bridge_up: false,
                deliver_local: false,
                egress_ports: [0; MAX_BRIDGE_PORTS],
                egress_port_gens: [0; MAX_BRIDGE_PORTS],
                egress_count: 0,
            });
        }
        let max_frame_bytes =
            crate::ethernet::ETH_HEADER_LEN + crate::ethernet::ETH_VLAN_TAG_LEN + br.mtu as usize;
        if frame_bytes > max_frame_bytes {
            return Some(BridgeForwardPlan {
                bridge_ifindex,
                bridge_link_gen: br.link_gen,
                bridge_mac: br.mac,
                bridge_mtu: br.mtu,
                bridge_up: true,
                deliver_local: false,
                egress_ports: [0; MAX_BRIDGE_PORTS],
                egress_port_gens: [0; MAX_BRIDGE_PORTS],
                egress_count: 0,
            });
        }

        let needs_fdb_learn = if let Some(port) = checked_ingress {
            if !br.accepts_source_mac(port, src_mac, now_ms) {
                return None;
            }
            if is_unicast_learnable_mac(src_mac) && src_mac != br.mac {
                match br.fdb.get(&src_mac) {
                    Some(existing) => {
                        existing.port_ifindex != port
                            || now_ms.saturating_sub(existing.last_seen_ms)
                                >= FDB_REFRESH_INTERVAL_MS
                    }
                    None => true,
                }
            } else {
                false
            }
        } else {
            false
        };
        let needs_dst_evict = !dst_mac.is_multicast()
            && !dst_mac.is_zero()
            && !(checked_ingress.is_some() && dst_mac == br.mac)
            && br.fdb.get(&dst_mac).is_some_and(|entry| {
                now_ms.saturating_sub(entry.last_seen_ms) > DEFAULT_FDB_AGING_MS
                    || !br.ports.as_slice().contains(&entry.port_ifindex)
            });

        if !needs_fdb_learn && !needs_dst_evict {
            if checked_ingress.is_some() {
                br.rx_packets.fetch_add(1, Ordering::Relaxed);
                br.rx_bytes.fetch_add(frame_bytes as u64, Ordering::Relaxed);
            }
            let mut plan = BridgeForwardPlan {
                bridge_ifindex,
                bridge_link_gen: br.link_gen,
                bridge_mac: br.mac,
                bridge_mtu: br.mtu,
                bridge_up: true,
                deliver_local: false,
                egress_ports: [0; MAX_BRIDGE_PORTS],
                egress_port_gens: [0; MAX_BRIDGE_PORTS],
                egress_count: 0,
            };
            if checked_ingress.is_some() && dst_mac == br.mac {
                plan.deliver_local = true;
                return Some(plan);
            }
            if !dst_mac.is_multicast() && !dst_mac.is_zero() {
                if let Some(&entry) = br.fdb.get(&dst_mac) {
                    if checked_ingress != Some(entry.port_ifindex) {
                        plan.egress_ports[0] = entry.port_ifindex;
                        plan.egress_port_gens[0] = reg
                            .port_master
                            .get(&entry.port_ifindex)
                            .map_or(0, |&(_, _, g)| g);
                        plan.egress_count = 1;
                    }
                    return Some(plan);
                }
            }
            if checked_ingress.is_some() {
                plan.deliver_local = true;
            }
            for &port in br.ports.as_slice() {
                if checked_ingress == Some(port) {
                    continue;
                }
                if plan.egress_count < MAX_BRIDGE_PORTS {
                    plan.egress_ports[plan.egress_count] = port;
                    plan.egress_port_gens[plan.egress_count] =
                        reg.port_master.get(&port).map_or(0, |&(_, _, g)| g);
                    plan.egress_count += 1;
                }
            }
            return Some(plan);
        }
    }

    let mut reg = BRIDGE_REGISTRY.write();
    let BridgeRegistry {
        bridges,
        port_master,
        ..
    } = &mut *reg;
    let br = bridges
        .get_mut(&bridge_ifindex)
        .filter(|b| b.net_ns_id == ns_id && expected_gen.map_or(true, |g| b.link_gen == g))?;
    let ingress_port = if let Some((port, port_gen)) = ingress_port {
        if !br.ports.as_slice().contains(&port) {
            return None;
        }
        if let Some(expected_port_gen) = port_gen {
            if !port_master
                .get(&port)
                .is_some_and(|&(owner_ns, br_idx, g)| {
                    owner_ns == ns_id && br_idx == bridge_ifindex && g == expected_port_gen
                })
            {
                return None;
            }
        }
        Some(port)
    } else {
        None
    };

    let bridge_up = (br.admin_flags & IFF_UP) != 0;
    if !bridge_up {
        return Some(BridgeForwardPlan {
            bridge_ifindex,
            bridge_link_gen: br.link_gen,
            bridge_mac: br.mac,
            bridge_mtu: br.mtu,
            bridge_up: false,
            deliver_local: false,
            egress_ports: [0; MAX_BRIDGE_PORTS],
            egress_port_gens: [0; MAX_BRIDGE_PORTS],
            egress_count: 0,
        });
    }

    // Allow +4B 802.1Q VLAN tag overhead over Ethernet header + bridge MTU (1518B for 1500B MTU).
    let max_frame_bytes =
        crate::ethernet::ETH_HEADER_LEN + crate::ethernet::ETH_VLAN_TAG_LEN + br.mtu as usize;
    if frame_bytes > max_frame_bytes {
        return Some(BridgeForwardPlan {
            bridge_ifindex,
            bridge_link_gen: br.link_gen,
            bridge_mac: br.mac,
            bridge_mtu: br.mtu,
            bridge_up: true,
            deliver_local: false,
            egress_ports: [0; MAX_BRIDGE_PORTS],
            egress_port_gens: [0; MAX_BRIDGE_PORTS],
            egress_count: 0,
        });
    }

    // Account RX counters on ingress (TX counters are committed via `record_bridge_tx`
    // only after callers complete MTU and POSTROUTING NAT checks).
    if let Some(port) = ingress_port {
        // Revalidate before RX accounting or any change to either table.
        if !br.accepts_source_mac(port, src_mac, now_ms) {
            return None;
        }
        br.rx_packets.fetch_add(1, Ordering::Relaxed);
        br.rx_bytes.fetch_add(frame_bytes as u64, Ordering::Relaxed);
    }

    // 1. Source MAC learning when arriving from an enslaved port (never learn bridge's own MAC).
    if let Some(port) = ingress_port {
        if is_unicast_learnable_mac(src_mac) && src_mac != br.mac {
            if let Some(existing) = br.fdb.get_mut(&src_mac) {
                existing.port_ifindex = port;
                existing.last_seen_ms = now_ms;
            } else {
                if br.fdb.len() >= MAX_BRIDGE_FDB_ENTRIES {
                    // Evict the oldest FDB entry so learning stays bounded.
                    let oldest_mac = br
                        .fdb
                        .iter()
                        .min_by_key(|(_, e)| e.last_seen_ms)
                        .map(|(&m, _)| m);
                    if let Some(old) = oldest_mac {
                        br.fdb.remove(&old);
                    }
                }
                let _ = br.fdb.try_insert_unowned(
                    src_mac,
                    FdbEntry {
                        port_ifindex: port,
                        last_seen_ms: now_ms,
                    },
                );
            }
        }
    }

    let mut plan = BridgeForwardPlan {
        bridge_ifindex,
        bridge_link_gen: br.link_gen,
        bridge_mac: br.mac,
        bridge_mtu: br.mtu,
        bridge_up: true,
        deliver_local: false,
        egress_ports: [0; MAX_BRIDGE_PORTS],
        egress_port_gens: [0; MAX_BRIDGE_PORTS],
        egress_count: 0,
    };

    // 2. Destination addressed directly to the bridge's own MAC -> local delivery only.
    if ingress_port.is_some() && dst_mac == br.mac {
        plan.deliver_local = true;
        return Some(plan);
    }

    // 3. Learned unicast lookup (if destination is unicast).
    if !dst_mac.is_multicast() && !dst_mac.is_zero() {
        let learned = br.fdb.get(&dst_mac).copied();
        if let Some(entry) = learned {
            if now_ms.saturating_sub(entry.last_seen_ms) <= DEFAULT_FDB_AGING_MS {
                // Verify target port is still enslaved to this bridge.
                if br.ports.as_slice().contains(&entry.port_ifindex) {
                    if ingress_port != Some(entry.port_ifindex) {
                        plan.egress_ports[0] = entry.port_ifindex;
                        plan.egress_port_gens[0] = port_master
                            .get(&entry.port_ifindex)
                            .map_or(0, |&(_, _, g)| g);
                        plan.egress_count = 1;
                    }
                    // Unicast hit on another port: no local delivery unless dst_mac == bridge_mac.
                    return Some(plan);
                } else {
                    br.fdb.remove(&dst_mac);
                }
            } else {
                br.fdb.remove(&dst_mac);
            }
        }
    }

    // 4. Broadcast, multicast, or unknown unicast -> flood to all member ports except ingress.
    //    Also allow local delivery when arriving from a port so IP packets routed via the
    //    bridge gateway IP (even if destination MAC wasn't the bridge MAC) are received.
    if ingress_port.is_some() {
        plan.deliver_local = true;
    }
    for &port in br.ports.as_slice() {
        if ingress_port == Some(port) {
            continue;
        }
        if plan.egress_count < MAX_BRIDGE_PORTS {
            plan.egress_ports[plan.egress_count] = port;
            plan.egress_port_gens[plan.egress_count] =
                port_master.get(&port).map_or(0, |&(_, _, g)| g);
            plan.egress_count += 1;
        }
    }

    Some(plan)
}

/// Drain all bridges owned by a dying namespace `ns_id`.
pub fn bridge_drain_ns(ns_id: u64) -> DrainedBridges {
    let mut drained = DrainedBridges::empty();
    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    let mut reg = BRIDGE_REGISTRY.write();
    for (&ifindex, br) in reg.bridges.iter() {
        if br.net_ns_id == ns_id && drained.len < MAX_BRIDGES {
            drained.ifindices[drained.len] = ifindex;
            drained.len += 1;
        }
    }
    for &ifindex in drained.as_slice() {
        if let Some(br) = reg.bridges.remove(&ifindex) {
            for &port in br.ports.as_slice() {
                reg.port_master.remove(&port);
            }
        }
    }
    // Also scrub any port_master records belonging to `ns_id` in bounded 32-element batches.
    loop {
        let mut orphan_ports = [0u32; 32];
        let mut orphan_len = 0usize;
        for (&port, &(owner_ns, _, _)) in reg.port_master.iter() {
            if owner_ns == ns_id {
                orphan_ports[orphan_len] = port;
                orphan_len += 1;
                if orphan_len == orphan_ports.len() {
                    break;
                }
            }
        }
        if orphan_len == 0 {
            break;
        }
        for &port in &orphan_ports[..orphan_len] {
            reg.port_master.remove(&port);
        }
    }
    drained
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_lifecycle_fdb_learning_aging_and_drain() {
        let ns = 8201;
        let br_idx = create_bridge(ns, "br0").expect("create br0");
        assert!(is_bridge_ifindex(br_idx));
        assert_eq!(create_bridge(ns, "br0"), Err(BridgeError::NameExists));
        assert_eq!(create_bridge(ns, "lo"), Err(BridgeError::NameExists));

        // Create two veth pairs in `ns` and enslave one end of each to `br0`.
        let (v1, _p1) =
            crate::veth::create_veth_pair(ns, "brveth1", ns, "brpeer1").expect("veth pair 1");
        let (v2, _p2) =
            crate::veth::create_veth_pair(ns, "brveth2", ns, "brpeer2").expect("veth pair 2");

        add_bridge_port(ns, br_idx, v1).expect("enslave v1");
        add_bridge_port(ns, br_idx, v2).expect("enslave v2");
        assert_eq!(bridge_master_of(ns, v1), Some(br_idx));
        assert_eq!(bridge_master_of(ns, v2), Some(br_idx));

        // Bridge down -> no forwarding.
        let mac_a = EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x01]);
        let mac_b = EthAddr([0x02, 0xbb, 0x00, 0x00, 0x00, 0x02]);
        let down_plan =
            bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 64, 1000).unwrap();
        assert!(!down_plan.bridge_up);
        assert!(down_plan.egress_slice().is_empty());

        // Bring bridge UP and add gateway IP.
        set_bridge_flags(ns, br_idx, IFF_UP, IFF_UP).expect("br0 up");
        add_bridge_ipv4(ns, br_idx, Ipv4Addr([172, 17, 0, 1]), 24).expect("br0 ip");
        assert!(is_local_bridge_ip(ns, Ipv4Addr([172, 17, 0, 1])));

        // First frame from mac_a on v1 to unknown mac_b -> learns mac_a->v1 and floods to v2.
        let p1 = bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 64, 1000).unwrap();
        assert!(p1.bridge_up);
        assert!(p1.deliver_local);
        assert_eq!(p1.egress_slice(), &[v2]);

        // Reply from mac_b on v2 to learned mac_a -> unicast ONLY to v1, not local.
        let p2 = bridge_forward_decision(ns, br_idx, Some(v2), mac_b, mac_a, 64, 1100).unwrap();
        assert!(!p2.deliver_local);
        assert_eq!(p2.egress_slice(), &[v1]);

        // Frame after FDB aging (> 300_000 ms) floods again.
        let p3 = bridge_forward_decision(
            ns,
            br_idx,
            Some(v2),
            mac_b,
            mac_a,
            64,
            1000 + DEFAULT_FDB_AGING_MS + 1,
        )
        .unwrap();
        assert!(p3.deliver_local);
        assert_eq!(p3.egress_slice(), &[v1]);

        // Hairpin prevention: mac_b learned on v2 -> frame from v2 to mac_b is dropped.
        let p4 = bridge_forward_decision(
            ns,
            br_idx,
            Some(v2),
            mac_b,
            mac_b,
            64,
            1000 + DEFAULT_FDB_AGING_MS + 2,
        )
        .unwrap();
        assert!(!p4.deliver_local);
        assert!(p4.egress_slice().is_empty());

        // Cleanup via drain.
        let drained = bridge_drain_ns(ns);
        assert_eq!(drained.as_slice(), &[br_idx]);
        assert_eq!(bridge_master_of(ns, v1), None);
        let _ = crate::veth::veth_drain_ns(ns);
    }

    #[test]
    fn bridge_ifindex_wraps_and_skips_live_entries() {
        mm::publish_heap_budgets();
        let mut reg = BridgeRegistry::new();
        reg.next_ifindex_hint = IFINDEX_BRIDGE_END - 1;
        assert_eq!(
            reg.alloc_ifindex_with(|_| false),
            Ok(IFINDEX_BRIDGE_END - 1)
        );
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(IFINDEX_BRIDGE_BASE));

        let occupied = IFINDEX_BRIDGE_BASE + 1;
        let br = BridgeDevice {
            quota_owner: None,
            ifindex: occupied,
            link_gen: crate::alloc_virtual_link_gen(),
            net_ns_id: 902_001,
            name: AdmittedString::try_from_str(HeapClass::NetnsConfig, "brkeep").unwrap(),
            mac: mac_for_bridge_ifindex(occupied),
            admin_flags: IFF_BROADCAST,
            mtu: DEFAULT_ETH_MTU,
            addrs: AdmittedVec::new(HeapClass::NetnsConfig),
            ports: AdmittedVec::new(HeapClass::NetnsConfig),
            fdb: AdmittedMap::new(HeapClass::NetnsConfig),
            ip_mac: AdmittedMap::new(HeapClass::NetnsConfig),
            port_allowed_ips: AdmittedMap::new(HeapClass::NetnsConfig),
            ip_mac_conflicts: AtomicU64::new(0),
            tx_packets: AtomicU64::new(0),
            tx_bytes: AtomicU64::new(0),
            rx_packets: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
        };
        reg.bridges.try_insert(occupied, br).unwrap();
        assert_eq!(
            reg.alloc_ifindex_with(|_| false),
            Ok(IFINDEX_BRIDGE_BASE + 2)
        );

        reg.bridges.remove(&occupied);
        reg.next_ifindex_hint = occupied;
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(occupied));
    }

    #[test]
    fn bridge_forward_decision_rejects_detached_ingress_port_and_prevents_fdb_relearn() {
        mm::publish_heap_budgets();
        let ns = 906_101;
        let br = create_bridge(ns, "brdet0").expect("create bridge");
        set_bridge_flags(ns, br, IFF_UP, IFF_UP).expect("bridge up");
        let (v1, v2) = crate::veth::create_veth_pair(ns, "bvdet0", ns, "bvdet1").expect("veth");
        add_bridge_port(ns, br, v1).expect("add v1");
        add_bridge_port(ns, br, v2).expect("add v2");

        // Detach `v1` and verify an in-flight forwarding decision referencing `v1`
        // is rejected instead of re-learning a stale FDB entry.
        detach_bridge_port_in_ns(ns, v1);
        let stale_mac = EthAddr([0x02, 0xde, 0xad, 0xbe, 0xef, 0x01]);
        assert!(bridge_forward_decision(
            ns,
            br,
            Some(v1),
            stale_mac,
            EthAddr::BROADCAST,
            64,
            1_000,
        )
        .is_none());

        // A frame from enslaved `v2` addressed to `stale_mac` must NOT unicast to
        // detached `v1` (proving `stale_mac` was never re-learned).
        let plan = bridge_forward_decision(
            ns,
            br,
            Some(v2),
            EthAddr([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]),
            stale_mac,
            64,
            1_001,
        )
        .expect("v2 still enslaved");
        assert!(!plan.egress_slice().contains(&v1));

        let _ = delete_bridge(ns, br);
        let _ = crate::veth::delete_veth_link(ns, v1);
    }

    #[test]
    fn bridge_ip_mac_rejects_cross_port_spoof_until_expiry_or_detach() {
        let ns = 8202;
        let br_idx = create_bridge(ns, "brsec0").expect("create brsec0");
        let (v1, _p1) =
            crate::veth::create_veth_pair(ns, "secveth1", ns, "secpeer1").expect("veth1");
        let (v2, _p2) =
            crate::veth::create_veth_pair(ns, "secveth2", ns, "secpeer2").expect("veth2");
        add_bridge_port(ns, br_idx, v1).expect("enslave v1");
        add_bridge_port(ns, br_idx, v2).expect("enslave v2");
        set_bridge_flags(ns, br_idx, IFF_UP, IFF_UP).expect("brsec0 up");

        let ip_b = Ipv4Addr([172, 18, 0, 2]);
        let ip_c = Ipv4Addr([172, 18, 0, 3]);
        let mac_a = EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x11]);
        let mac_b = EthAddr([0x02, 0xbb, 0x00, 0x00, 0x00, 0x22]);

        // Port 2 legitimately learns IP_B -> MAC_B and FDB MAC_B -> v2.
        assert!(bridge_learn_ipv4_mac(ns, br_idx, v2, ip_b, mac_b, 1_000));
        let _ = bridge_forward_decision(ns, br_idx, Some(v2), mac_b, EthAddr::BROADCAST, 64, 1_000);
        assert_eq!(bridge_lookup_ipv4_mac(ns, br_idx, ip_b, 1_000), Some(mac_b));

        // Port 1 attempts to hijack IP_B (with either MAC_A or victim MAC_B):
        // fresh binding on port 2 must NOT be overwritten, frame is rejected
        // (`false`) so caller drops it before FDB learning, conflict counter
        // increments, and unicast to MAC_B still egresses exclusively via port 2.
        assert!(!bridge_learn_ipv4_mac(ns, br_idx, v1, ip_b, mac_a, 2_000));
        assert!(!bridge_learn_ipv4_mac(ns, br_idx, v1, ip_b, mac_b, 2_005));
        assert_eq!(bridge_lookup_ipv4_mac(ns, br_idx, ip_b, 2_005), Some(mac_b));
        assert_eq!(bridge_ip_mac_conflicts(ns, br_idx), 2);
        let fwd = bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 64, 2_005).unwrap();
        assert_eq!(fwd.egress_slice(), &[v2]);

        // After the old entry expires (> DEFAULT_FDB_AGING_MS), port 1 can claim IP_B.
        let after_age = 1_000 + DEFAULT_FDB_AGING_MS + 1;
        assert!(bridge_learn_ipv4_mac(
            ns, br_idx, v1, ip_b, mac_a, after_age
        ));
        assert_eq!(
            bridge_lookup_ipv4_mac(ns, br_idx, ip_b, after_age),
            Some(mac_a)
        );

        // Detaching port 2 purges its IP_C binding immediately so port 1 can claim it.
        assert!(bridge_learn_ipv4_mac(
            ns,
            br_idx,
            v2,
            ip_c,
            mac_b,
            after_age + 10
        ));
        assert_eq!(
            bridge_lookup_ipv4_mac(ns, br_idx, ip_c, after_age + 10),
            Some(mac_b)
        );
        detach_bridge_port_in_ns(ns, v2);
        assert_eq!(
            bridge_lookup_ipv4_mac(ns, br_idx, ip_c, after_age + 20),
            None
        );
        assert!(bridge_learn_ipv4_mac(
            ns,
            br_idx,
            v1,
            ip_c,
            mac_a,
            after_age + 20
        ));
        assert_eq!(
            bridge_lookup_ipv4_mac(ns, br_idx, ip_c, after_age + 20),
            Some(mac_a)
        );

        let _ = bridge_drain_ns(ns);
        let _ = crate::veth::veth_drain_ns(ns);
    }

    #[test]
    fn bridge_source_mac_owner_survives_sibling_frames_until_aging_or_detach() {
        let ns = 916_301;
        let br = create_bridge(ns, "br916").unwrap();
        let (a, _) = crate::veth::create_veth_pair(ns, "va916", ns, "pa916").unwrap();
        let (b, _) = crate::veth::create_veth_pair(ns, "vb916", ns, "pb916").unwrap();
        add_bridge_port(ns, br, a).unwrap();
        add_bridge_port(ns, br, b).unwrap();
        set_bridge_flags(ns, br, IFF_UP, IFF_UP).unwrap();
        let ip_a = Ipv4Addr([10, 9, 16, 1]);
        let ip_b = Ipv4Addr([10, 9, 16, 2]);
        set_bridge_port_allowed_ipv4(ns, br, b, &[ip_b]).unwrap();
        let mac = EthAddr([2, 0, 0, 9, 16, 1]);
        let forward = |port, now| {
            bridge_forward_decision(ns, br, Some(port), mac, EthAddr::BROADCAST, 64, now)
        };
        let t = 1_000;

        // An IPv4 hint alone pins the MAC, even for a sibling using its own
        // authorized address or sending an L2 frame without IPv4 learning.
        assert!(bridge_learn_ipv4_mac(ns, br, a, ip_a, mac, t));
        assert!(!bridge_learn_ipv4_mac(ns, br, b, ip_b, mac, t + 1));
        assert!(forward(b, t + 1).is_none());
        assert!(forward(a, t).is_some());

        let boundary = t + DEFAULT_FDB_AGING_MS;
        assert!(forward(b, boundary).is_none());
        assert!(!bridge_learn_ipv4_mac(ns, br, b, ip_b, mac, boundary));
        assert_eq!(bridge_ip_mac_conflicts(ns, br), 4);
        assert_eq!(bridge_lookup_ipv4_mac(ns, br, ip_b, boundary), None);
        assert_eq!(bridge_lookup_ipv4_mac(ns, br, ip_a, boundary), Some(mac));
        let plan = bridge_forward_decision(ns, br, None, EthAddr::ZERO, mac, 64, boundary).unwrap();
        assert_eq!(plan.egress_slice(), &[a]);
        assert_eq!(lookup_bridge_by_index(ns, br).unwrap().rx_packets, 1);

        // Rejection did not refresh either timestamp. Learn on B via L2 alone,
        // then ensure the FDB by itself also blocks cross-port IPv4 learning.
        let later = boundary + 1;
        assert!(forward(b, later).is_some());
        assert!(!bridge_learn_ipv4_mac(ns, br, a, ip_a, mac, later));
        assert!(forward(a, later).is_none());
        assert!(bridge_learn_ipv4_mac(ns, br, b, ip_b, mac, later));
        assert_eq!(bridge_ip_mac_conflicts(ns, br), 6);
        detach_bridge_port_in_ns(ns, b);
        assert!(bridge_learn_ipv4_mac(ns, br, a, ip_a, mac, later));
        assert!(forward(a, later).is_some());
        assert_eq!(bridge_ip_mac_conflicts(ns, br), 6);
        let _ = bridge_drain_ns(ns);
        let _ = crate::veth::veth_drain_ns(ns);
    }

    #[test]
    fn bridge_shared_learning_growth_excludes_caller_and_uid() {
        let ns = 916_302;
        let br = create_bridge(ns, "brmem916").unwrap();
        let (port, _) = crate::veth::create_veth_pair(ns, "vmem916", ns, "pmem916").unwrap();
        add_bridge_port(ns, br, port).unwrap();
        set_bridge_flags(ns, br, IFF_UP, IFF_UP).unwrap();
        let owner = crate::TestHeapOwner::enter(ns as u32);
        for i in 1..=17 {
            let ip = Ipv4Addr([10, 9, 16, i]);
            let mac = EthAddr([2, 0, 0, 9, 16, i]);
            assert!(bridge_learn_ipv4_mac(ns, br, port, ip, mac, 1));
            assert!(
                bridge_forward_decision(ns, br, Some(port), mac, EthAddr::BROADCAST, 64, 1)
                    .is_some()
            );
        }
        {
            let reg = BRIDGE_REGISTRY.read();
            let device = reg.bridges.get(&br).unwrap();
            assert_eq!(device.ip_mac.len(), 17);
            assert_eq!(device.fdb.len(), 17);
            owner.assert_bytes(0);
        }
        let _ = bridge_drain_ns(ns);
        let _ = crate::veth::veth_drain_ns(ns);
    }

    #[test]
    fn bridge_port_allowed_ipv4_drops_unauthorized_source_before_learning() {
        let ns = 8203;
        let br_idx = create_bridge(ns, "brsec1").expect("create brsec1");
        let (v1, _p1) =
            crate::veth::create_veth_pair(ns, "alwveth1", ns, "alwpeer1").expect("veth1");
        add_bridge_port(ns, br_idx, v1).expect("enslave v1");

        let ip_a = Ipv4Addr([172, 19, 0, 10]);
        let ip_b = Ipv4Addr([172, 19, 0, 20]);
        let mac_a = EthAddr([0x02, 0xaa, 0x00, 0x00, 0x00, 0x33]);

        set_bridge_port_allowed_ipv4(ns, br_idx, v1, &[ip_a]).expect("bind allowed IP_A");

        // Spoofed source IP_B on port v1 is rejected before learning, even with
        // a non-learnable (zero/multicast) or bridge-owned source MAC.
        let br_mac = bridge_mac(ns, br_idx).expect("bridge mac");
        assert!(!bridge_learn_ipv4_mac(ns, br_idx, v1, ip_b, mac_a, 1_000));
        assert!(!bridge_learn_ipv4_mac(
            ns,
            br_idx,
            v1,
            ip_b,
            EthAddr::ZERO,
            1_002
        ));
        assert!(!bridge_learn_ipv4_mac(ns, br_idx, v1, ip_b, br_mac, 1_004));
        assert_eq!(bridge_lookup_ipv4_mac(ns, br_idx, ip_b, 1_004), None);
        assert_eq!(bridge_ip_mac_conflicts(ns, br_idx), 3);

        // Authorized source IP_A on port v1 is accepted and learned.
        assert!(bridge_learn_ipv4_mac(ns, br_idx, v1, ip_a, mac_a, 1_010));
        assert_eq!(bridge_lookup_ipv4_mac(ns, br_idx, ip_a, 1_010), Some(mac_a));

        // Updating v1's allowlist to [ip_b] immediately purges the previously
        // learned, now-disallowed ip_a binding on v1.
        set_bridge_port_allowed_ipv4(ns, br_idx, v1, &[ip_b]).expect("switch allowed IP to IP_B");
        assert_eq!(bridge_lookup_ipv4_mac(ns, br_idx, ip_a, 1_020), None);

        let _ = bridge_drain_ns(ns);
        let _ = crate::veth::veth_drain_ns(ns);
    }

    #[test]
    fn bridge_steady_state_fast_paths_use_read_lock_and_refresh_fdb_at_interval() {
        mm::publish_heap_budgets();
        let ns = 82_457;
        let br_idx = create_bridge(ns, "brrl0").expect("create brrl0");
        let (v1, _p1) =
            crate::veth::create_veth_pair(ns, "rlveth1", ns, "rlpeer1").expect("veth pair 1");
        let (v2, _p2) =
            crate::veth::create_veth_pair(ns, "rlveth2", ns, "rlpeer2").expect("veth pair 2");
        add_bridge_port(ns, br_idx, v1).expect("enslave v1");
        add_bridge_port(ns, br_idx, v2).expect("enslave v2");
        set_bridge_flags(ns, br_idx, IFF_UP, IFF_UP).expect("brrl0 up");

        let br_gen = bridge_link_gen_in_ns(ns, br_idx);
        let (v1_gen, v2_gen) = {
            let reg = BRIDGE_REGISTRY.read();
            (
                reg.port_master.get(&v1).map(|&(_, _, g)| g),
                reg.port_master.get(&v2).map(|&(_, _, g)| g),
            )
        };
        assert!(br_gen.is_some());
        assert!(v1_gen.is_some());
        assert!(v2_gen.is_some());

        let mac_a = EthAddr([0x02, 0xaa, 0x45, 0x70, 0x00, 0x01]);
        let mac_b = EthAddr([0x02, 0xbb, 0x45, 0x70, 0x00, 0x02]);
        let ip_a = Ipv4Addr([172, 20, 45, 1]);
        let ip_a_key = u32::from_be_bytes(ip_a.0);
        let t0 = 1_000u64;

        // Cold learning takes the write lock and populates FDB + IP-MAC tables.
        let p_init_a = bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 64, t0).unwrap();
        assert_eq!(p_init_a.egress_slice(), &[v2]);
        let p_init_b = bridge_forward_decision(ns, br_idx, Some(v2), mac_b, mac_a, 64, t0).unwrap();
        assert_eq!(p_init_b.egress_slice(), &[v1]);
        assert!(bridge_learn_ipv4_mac_gen(
            ns, br_idx, v1, v1_gen, ip_a, mac_a, t0
        ));

        // Hold a concurrent `BRIDGE_REGISTRY.read()` guard on the SAME thread:
        // every steady-state fast path MUST complete via shared read lock and
        // atomic counter updates without deadlocking on `.write()`.
        {
            let _read_guard = BRIDGE_REGISTRY.read();
            let p1 = bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 128, t0 + 500)
                .expect("steady forward decision under read lock");
            assert!(!p1.deliver_local);
            assert_eq!(p1.egress_slice(), &[v2]);

            let p2 = bridge_forward_decision_gen(
                ns,
                br_idx,
                br_gen,
                Some(v2),
                mac_b,
                mac_a,
                256,
                t0 + FDB_REFRESH_INTERVAL_MS - 1,
            )
            .expect("steady forward_decision_gen under read lock");
            assert!(!p2.deliver_local);
            assert_eq!(p2.egress_slice(), &[v1]);

            let p3 = bridge_forward_decision_with_gens(
                ns,
                br_idx,
                br_gen,
                Some((v1, v1_gen)),
                mac_a,
                mac_b,
                64,
                t0 + FDB_REFRESH_INTERVAL_MS - 1,
            )
            .expect("steady forward_decision_with_gens under read lock");
            assert!(!p3.deliver_local);
            assert_eq!(p3.egress_slice(), &[v2]);

            assert!(bridge_learn_ipv4_mac_gen(
                ns,
                br_idx,
                v1,
                v1_gen,
                ip_a,
                mac_a,
                t0 + FDB_REFRESH_INTERVAL_MS - 1,
            ));
            // Spoof rejection also stays on the read-lock fast path with atomic conflict count.
            assert!(!bridge_learn_ipv4_mac_gen(
                ns,
                br_idx,
                v2,
                v2_gen,
                ip_a,
                mac_b,
                t0 + FDB_REFRESH_INTERVAL_MS - 1,
            ));

            record_bridge_tx(ns, br_idx, 300);
            record_bridge_tx(ns, br_idx, 400);

            let snap = lookup_bridge_by_index(ns, br_idx).expect("snapshot under read lock");
            assert_eq!(snap.rx_packets, 5);
            assert_eq!(snap.rx_bytes, 64 + 64 + 128 + 256 + 64);
            assert_eq!(snap.tx_packets, 2);
            assert_eq!(snap.tx_bytes, 700);
            assert_eq!(bridge_ip_mac_conflicts(ns, br_idx), 1);

            let br = _read_guard.bridges.get(&br_idx).expect("bridge entry");
            assert_eq!(br.fdb.get(&mac_a).unwrap().last_seen_ms, t0);
            assert_eq!(br.ip_mac.get(&ip_a_key).unwrap().2, t0);
        }

        // At `t0 + FDB_REFRESH_INTERVAL_MS`, slow path refreshes FDB and IP-MAC timestamps.
        let t_refresh = t0 + FDB_REFRESH_INTERVAL_MS;
        let p_ref = bridge_forward_decision(ns, br_idx, Some(v1), mac_a, mac_b, 64, t_refresh)
            .expect("refresh forward decision");
        assert_eq!(p_ref.egress_slice(), &[v2]);
        assert!(bridge_learn_ipv4_mac_gen(
            ns, br_idx, v1, v1_gen, ip_a, mac_a, t_refresh
        ));

        {
            let reg = BRIDGE_REGISTRY.read();
            let br = reg.bridges.get(&br_idx).expect("bridge entry");
            assert_eq!(br.fdb.get(&mac_a).unwrap().last_seen_ms, t_refresh);
            assert_eq!(br.ip_mac.get(&ip_a_key).unwrap().2, t_refresh);
        }
        let snap_after = lookup_bridge_by_index(ns, br_idx).expect("snapshot after refresh");
        assert_eq!(snap_after.rx_packets, 6);
        assert_eq!(snap_after.rx_bytes, 64 + 64 + 128 + 256 + 64 + 64);
        assert_eq!(snap_after.tx_packets, 2);
        assert_eq!(snap_after.tx_bytes, 700);

        // Refreshed timestamp keeps `mac_a` live past `t0 + DEFAULT_FDB_AGING_MS`.
        let p_live = bridge_forward_decision(
            ns,
            br_idx,
            Some(v2),
            mac_b,
            mac_a,
            64,
            t0 + DEFAULT_FDB_AGING_MS + 1,
        )
        .expect("refreshed FDB remains live");
        assert!(!p_live.deliver_local);
        assert_eq!(p_live.egress_slice(), &[v1]);

        let _ = bridge_drain_ns(ns);
        let _ = crate::veth::veth_drain_ns(ns);
    }
}
