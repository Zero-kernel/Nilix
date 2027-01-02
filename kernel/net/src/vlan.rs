//! IEEE 802.1Q VLAN Virtual Network Interfaces
//!
//! Provides Linux-compatible 802.1Q VLAN sub-interfaces attached to a parent
//! device (`eth0`, `veth`, `bridge`, or `tuntap`) within the same network
//! namespace, using disjoint ifindexes `[0x0300_0000, 0x0400_0000)`.
//!
//! # Security & Admission
//!
//! - All retained maps/vectors use aggregate-admitted containers (`AdmittedMap` /
//!   `AdmittedVec`) charged to `HeapClass::SocketObject`.
//! - Control-plane create/delete acquires `crate::VIRTUAL_IFACE_ADMIN_LOCK` to
//!   guarantee namespace-wide interface name uniqueness without nesting registry
//!   locks. RX/TX fast paths take only the leaf `VLAN_REGISTRY` read lock.
//! - Rejects reserved VLAN IDs `0` and `4095`, rejects `lo` and nested VLAN-on-VLAN
//!   parents, and cascades deletion when a parent interface is removed or moved.

use core::sync::atomic::{AtomicU64, Ordering};
use spin::RwLock;

use crate::admitted::{AdmittedMap, AdmittedVec};
use crate::ethernet::{EthAddr, VLAN_ID_MAX, VLAN_ID_MIN};
use crate::ipv4::Ipv4Addr;
use crate::route::{IFF_BROADCAST, IFF_MULTICAST, IFF_RUNNING, IFF_UP, MAX_ETH_MTU, MIN_ETH_MTU};
use mm::HeapClass;

/// First dynamically allocated VLAN ifindex (disjoint from `veth`, `bridge`, `tuntap`).
pub const VLAN_IFINDEX_MIN: u32 = 0x0300_0000;

/// Exclusive upper bound for VLAN ifindexes.
pub const VLAN_IFINDEX_MAX: u32 = 0x0400_0000;

/// Maximum VLAN interfaces per network namespace.
pub const MAX_VLANS_PER_NS: usize = 64;

/// Maximum VLAN interfaces globally across all namespaces.
pub const MAX_VLANS_TOTAL: usize = 256;
/// Keep one full VLAN share available to the initial network namespace.
pub const VLAN_ROOT_RESERVE: usize = MAX_VLANS_TOTAL / 4;

/// Maximum IPv4 addresses assigned to a single VLAN interface.
pub const MAX_VLAN_ADDRS: usize = 8;

/// Maximum Linux interface name length (excluding NUL).
pub const MAX_VLAN_NAME_LEN: usize = 15;

/// Default VLAN flags at creation (down until brought up via rtnetlink/ioctl).
const VLAN_DEFAULT_FLAGS: u16 = IFF_BROADCAST | IFF_MULTICAST;

/// Returns `true` iff `ifindex` belongs to the VLAN virtual interface range.
#[inline]
pub const fn is_vlan_ifindex(ifindex: u32) -> bool {
    ifindex >= VLAN_IFINDEX_MIN && ifindex < VLAN_IFINDEX_MAX
}

/// Errors returned by VLAN control-plane operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlanError {
    /// Invalid interface name, MTU, prefix, or parent device.
    InvalidArg,
    /// VLAN ID outside IEEE 802.1Q valid range (`1..=4094`).
    InvalidVlanId,
    /// Duplicate interface name or duplicate `(parent, vid)` in namespace.
    AlreadyExists,
    /// Target VLAN or parent interface was not found.
    NotFound,
    /// Table capacity or heap admission exhausted.
    NoMemory,
}

/// IPv4 address + prefix length assigned to a VLAN interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VlanAddr {
    pub addr: Ipv4Addr,
    pub prefix_len: u8,
}

/// Immutable snapshot of a VLAN interface for rtnetlink / ioctl / inspection.
#[derive(Debug, Clone)]
pub struct VlanSnapshot {
    pub ifindex: u32,
    pub net_ns_id: u64,
    pub parent_ifindex: u32,
    pub vlan_id: u16,
    pub name: [u8; 16],
    pub name_len: usize,
    pub mac: EthAddr,
    pub mtu: u32,
    pub flags: u16,
    pub addrs: [Option<VlanAddr>; MAX_VLAN_ADDRS],
    pub addr_count: usize,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
}

impl VlanSnapshot {
    /// Borrow the interface name as UTF-8.
    pub fn name_str(&self) -> &str {
        core::str::from_utf8(&self.name[..self.name_len]).unwrap_or("")
    }

    /// Return primary IPv4 address if any is configured.
    pub fn primary_ip(&self) -> Option<Ipv4Addr> {
        self.addrs[0].map(|a| a.addr)
    }
}

/// Resolved TX metadata for a live UP VLAN interface.
#[derive(Debug, Clone, Copy)]
pub struct VlanTxTarget {
    pub vlan_ifindex: u32,
    pub link_gen: u64,
    pub parent_ifindex: u32,
    pub parent_link_gen: u64,
    pub vlan_id: u16,
    pub mtu: u32,
    pub mac: EthAddr,
    pub src_ip: Option<Ipv4Addr>,
}

struct VlanEntry {
    ifindex: u32,
    link_gen: u64,
    quota_owner: Option<u32>,
    net_ns_id: u64,
    parent_ifindex: u32,
    parent_link_gen: u64,
    vlan_id: u16,
    name: [u8; 16],
    name_len: usize,
    mac: EthAddr,
    mtu: u32,
    flags: u16,
    addrs: [Option<VlanAddr>; MAX_VLAN_ADDRS],
    addr_count: usize,
    tx_packets: AtomicU64,
    tx_bytes: AtomicU64,
    rx_packets: AtomicU64,
    rx_bytes: AtomicU64,
}

impl VlanEntry {
    fn name_bytes(&self) -> &[u8] {
        &self.name[..self.name_len]
    }

    fn snapshot(&self) -> VlanSnapshot {
        VlanSnapshot {
            ifindex: self.ifindex,
            net_ns_id: self.net_ns_id,
            parent_ifindex: self.parent_ifindex,
            vlan_id: self.vlan_id,
            name: self.name,
            name_len: self.name_len,
            mac: self.mac,
            mtu: self.mtu,
            flags: self.flags,
            addrs: self.addrs,
            addr_count: self.addr_count,
            tx_packets: self.tx_packets.load(Ordering::Relaxed),
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_packets: self.rx_packets.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
        }
    }
}

struct VlanRegistry {
    by_index: AdmittedMap<u32, VlanEntry>,
    next_ifindex_hint: u32,
}

impl VlanRegistry {
    const fn new() -> Self {
        Self {
            by_index: AdmittedMap::new(HeapClass::SocketObject),
            next_ifindex_hint: VLAN_IFINDEX_MIN,
        }
    }

    /// Allocate the lowest free VLAN interface index at or after
    /// `self.next_ifindex_hint`, wrapping cleanly across
    /// `[VLAN_IFINDEX_MIN, VLAN_IFINDEX_MAX)`.
    fn alloc_ifindex(&mut self) -> Result<u32, VlanError> {
        self.alloc_ifindex_with(crate::is_ifindex_retiring)
    }

    fn alloc_ifindex_with(&mut self, is_retiring: impl Fn(u32) -> bool) -> Result<u32, VlanError> {
        let range_len = VLAN_IFINDEX_MAX - VLAN_IFINDEX_MIN;
        let mut candidate = if self.next_ifindex_hint >= VLAN_IFINDEX_MIN
            && self.next_ifindex_hint < VLAN_IFINDEX_MAX
        {
            self.next_ifindex_hint
        } else {
            VLAN_IFINDEX_MIN
        };
        for _ in 0..range_len {
            if !self.by_index.contains_key(&candidate) && !is_retiring(candidate) {
                self.next_ifindex_hint = if candidate + 1 < VLAN_IFINDEX_MAX {
                    candidate + 1
                } else {
                    VLAN_IFINDEX_MIN
                };
                return Ok(candidate);
            }
            candidate = if candidate + 1 < VLAN_IFINDEX_MAX {
                candidate + 1
            } else {
                VLAN_IFINDEX_MIN
            };
        }
        Err(VlanError::NoMemory)
    }
}

static VLAN_REGISTRY: RwLock<VlanRegistry> = RwLock::new(VlanRegistry::new());

fn validate_vlan_name(name: &str) -> Result<([u8; 16], usize), VlanError> {
    crate::veth::validate_ifname(name).map_err(|e| match e {
        crate::veth::VethError::NameExists => VlanError::AlreadyExists,
        _ => VlanError::InvalidArg,
    })?;
    let bytes = name.as_bytes();
    let mut buf = [0u8; 16];
    buf[..bytes.len()].copy_from_slice(bytes);
    Ok((buf, bytes.len()))
}

/// Check if a VLAN interface named `name` already exists in `net_ns_id`.
pub fn vlan_name_exists_in_ns(net_ns_id: u64, name: &str) -> bool {
    let reg = VLAN_REGISTRY.read();
    let found = reg
        .by_index
        .values()
        .any(|e| e.net_ns_id == net_ns_id && e.name_bytes() == name.as_bytes());
    found
}

/// Zero-allocation check whether VLAN `ifindex` currently exists in `net_ns_id`.
pub fn vlan_exists_in_ns(net_ns_id: u64, ifindex: u32) -> bool {
    vlan_link_gen_in_ns(net_ns_id, ifindex).is_some()
}

/// Allocation-free lookup of the live monotonic link generation for VLAN `ifindex` in `net_ns_id`.
#[inline]
pub fn vlan_link_gen_in_ns(net_ns_id: u64, ifindex: u32) -> Option<u64> {
    VLAN_REGISTRY
        .read()
        .by_index
        .get(&ifindex)
        .filter(|e| e.net_ns_id == net_ns_id)
        .map(|e| e.link_gen)
}

/// Update the inherited hardware MAC address on all VLAN interfaces in
/// `net_ns_id` whose parent is `parent_ifindex`.
///
/// Allocation-free and infallible: updates `entry.mac` in place under
/// `VLAN_REGISTRY.write()` so surviving `IFINDEX_ETH0` VLANs track the
/// active primary physical NIC's MAC after a multi-NIC ownership change.
pub fn update_vlans_mac_for_parent(net_ns_id: u64, parent_ifindex: u32, mac: EthAddr) -> usize {
    if mac.is_zero() {
        return 0;
    }
    let mut reg = VLAN_REGISTRY.write();
    let mut updated = 0usize;
    for (_, entry) in reg.by_index.iter_mut() {
        if entry.net_ns_id == net_ns_id
            && entry.parent_ifindex == parent_ifindex
            && entry.mac != mac
        {
            entry.mac = mac;
            updated += 1;
        }
    }
    updated
}

/// Create a new 802.1Q VLAN sub-interface in `net_ns_id` attached to `parent_ifindex`.
pub fn create_vlan(
    net_ns_id: u64,
    name: &str,
    parent_ifindex: u32,
    vlan_id: u16,
    parent_mac: EthAddr,
    parent_mtu: u32,
) -> Result<u32, VlanError> {
    if !(VLAN_ID_MIN..=VLAN_ID_MAX).contains(&vlan_id) {
        return Err(VlanError::InvalidVlanId);
    }
    // Reject loopback, zero, bridge, and nested VLAN-on-VLAN parents.
    if parent_ifindex == 0
        || parent_ifindex == crate::route::IFINDEX_LO
        || is_vlan_ifindex(parent_ifindex)
        || crate::bridge::is_bridge_ifindex(parent_ifindex)
    {
        return Err(VlanError::InvalidArg);
    }
    let (name_buf, name_len) = validate_vlan_name(name)?;

    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();

    // Verify parent currently exists in `net_ns_id` (and for tuntap, is Layer-2 TAP,
    // never Layer-3 TUN) under VIRTUAL_IFACE_ADMIN_LOCK to prevent parent delete/move TOCTOU.
    let parent_valid = if parent_ifindex == crate::route::IFINDEX_ETH0 {
        true
    } else if crate::veth::is_veth_ifindex(parent_ifindex) {
        crate::veth::veth_exists_in_ns(net_ns_id, parent_ifindex)
    } else if crate::tuntap::is_tuntap_ifindex(parent_ifindex) {
        crate::tuntap::is_tuntap_tap_in_ns(net_ns_id, parent_ifindex)
    } else {
        false
    };
    if !parent_valid {
        return Err(VlanError::NotFound);
    }
    let parent_link_gen =
        crate::ifindex_link_generation(net_ns_id, parent_ifindex).ok_or(VlanError::NotFound)?;

    // Verify namespace-wide name uniqueness across sibling virtual registries
    // using zero-allocation checks (never bypassed by OOM) before locking VLAN_REGISTRY.
    if crate::veth::veth_name_exists_in_ns(net_ns_id, name)
        || crate::bridge::bridge_name_exists_in_ns(net_ns_id, name)
        || crate::tuntap::tuntap_name_exists_in_ns(net_ns_id, name)
    {
        return Err(VlanError::AlreadyExists);
    }

    let mut reg = VLAN_REGISTRY.write();
    if reg
        .by_index
        .len()
        .saturating_add(crate::retiring_count_for_kind(crate::RetireKind::Vlan))
        >= MAX_VLANS_TOTAL
    {
        return Err(VlanError::NoMemory);
    }
    let mut ns_count = 0usize;
    for entry in reg.by_index.values() {
        if entry.net_ns_id != net_ns_id {
            continue;
        }
        ns_count += 1;
        if entry.name_bytes() == &name_buf[..name_len] {
            return Err(VlanError::AlreadyExists);
        }
        if entry.parent_ifindex == parent_ifindex && entry.vlan_id == vlan_id {
            return Err(VlanError::AlreadyExists);
        }
    }
    let quota_owner = crate::socket::quota_owner(net_ns_id);
    let (retiring_tenants, retiring_counts) =
        crate::retiring_share_counts(crate::RetireKind::Vlan, [quota_owner, None]);
    let retiring_ns_count =
        crate::retiring_count_for_kind_in_ns(crate::RetireKind::Vlan, net_ns_id);
    // Keep the per-namespace bound (live + retiring) for root and DrainedVlans.
    if ns_count.saturating_add(retiring_ns_count) >= MAX_VLANS_PER_NS
        || !crate::socket::link_share_fits_with_retiring(
            reg.by_index.values().map(|vlan| vlan.quota_owner),
            [quota_owner, None],
            MAX_VLANS_PER_NS,
            MAX_VLANS_TOTAL - VLAN_ROOT_RESERVE,
            retiring_tenants,
            retiring_counts,
        )
    {
        return Err(VlanError::NoMemory);
    }

    reg.by_index
        .ensure_capacity_for(1)
        .map_err(|_| VlanError::NoMemory)?;
    let ifindex = reg.alloc_ifindex()?;
    let mac = if parent_mac.is_zero() {
        let idx_bytes = ifindex.to_be_bytes();
        EthAddr([
            0x02,
            0x81,
            idx_bytes[0],
            idx_bytes[1],
            idx_bytes[2],
            idx_bytes[3],
        ])
    } else {
        parent_mac
    };
    let mtu = parent_mtu.clamp(MIN_ETH_MTU, MAX_ETH_MTU);

    let entry = VlanEntry {
        quota_owner,
        ifindex,
        link_gen: crate::alloc_virtual_link_gen(),
        net_ns_id,
        parent_ifindex,
        parent_link_gen,
        vlan_id,
        name: name_buf,
        name_len,
        mac,
        mtu,
        flags: VLAN_DEFAULT_FLAGS,
        addrs: [None; MAX_VLAN_ADDRS],
        addr_count: 0,
        tx_packets: AtomicU64::new(0),
        tx_bytes: AtomicU64::new(0),
        rx_packets: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
    };
    reg.by_index
        .insert_unique_reserved(ifindex, entry)
        .map_err(|_| VlanError::NoMemory)?;
    Ok(ifindex)
}

/// Fixed-capacity stack result for zero-allocation [`delete_vlans_for_parent`].
///
/// Compact (`272` bytes) so it fits safely inside Nilix's 16 KiB guarded kernel
/// stack even when embedded twice inside `DeletedVethPair`. Holds a non-`Copy`
/// [`crate::IfindexRetireGuard`] keeping removed VLAN `ifindex` values reserved
/// until the caller completes route and XDP cleanup and drops this value.
#[derive(Debug)]
pub struct DrainedVlans {
    ifindices: [u32; MAX_VLANS_PER_NS],
    len: usize,
    _retire_guard: crate::IfindexRetireGuard,
}

impl DrainedVlans {
    pub const EMPTY: Self = Self {
        ifindices: [0u32; MAX_VLANS_PER_NS],
        len: 0,
        _retire_guard: crate::IfindexRetireGuard::EMPTY,
    };

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.ifindices[..self.len]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

/// Delete a VLAN interface by `ifindex` in `net_ns_id`.
///
/// Returns an [`crate::IfindexRetireGuard`] that keeps `ifindex` unavailable
/// for recycling until the caller finishes external route and XDP cleanup.
pub fn delete_vlan(net_ns_id: u64, ifindex: u32) -> Result<crate::IfindexRetireGuard, VlanError> {
    let mut removed_ips = [Ipv4Addr::UNSPECIFIED; MAX_VLAN_ADDRS];
    let mut removed_ip_len = 0usize;
    let guard = {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        let mut reg = VLAN_REGISTRY.write();
        let quota_owner = match reg.by_index.get(&ifindex) {
            Some(e) if e.net_ns_id == net_ns_id => e.quota_owner,
            _ => return Err(VlanError::NotFound),
        };
        let guard = crate::IfindexRetireGuard::new_token();
        guard.reserve_deleted(crate::RetireKind::Vlan, ifindex, net_ns_id, quota_owner);
        if let Some(entry) = reg.by_index.remove(&ifindex) {
            for a in entry.addrs[..entry.addr_count].iter().flatten() {
                if removed_ip_len < removed_ips.len() {
                    removed_ips[removed_ip_len] = a.addr;
                    removed_ip_len += 1;
                }
            }
        }
        guard
    };
    crate::purge_deleted_ifindex_refs(net_ns_id, ifindex);
    for &ip in &removed_ips[..removed_ip_len] {
        crate::nat::nat_purge_ip(net_ns_id, ip);
    }
    Ok(guard)
}

/// Phase 1 parent-cascade VLAN removal for callers that ALREADY hold
/// `VIRTUAL_IFACE_ADMIN_LOCK`.
///
/// Reserves every removed VLAN's `ifindex` inside the returned [`DrainedVlans`]
/// guard before removing it from `VLAN_REGISTRY` and purges local NAT IPs,
/// while deferring socket/multicast/packet-socket reference purges to
/// [`purge_drained_vlan_refs`] strictly outside `VIRTUAL_IFACE_ADMIN_LOCK`.
pub(crate) fn remove_vlans_for_parent_locked(net_ns_id: u64, parent_ifindex: u32) -> DrainedVlans {
    let mut drained = DrainedVlans::EMPTY;
    loop {
        let mut batch = [0u32; 8];
        let mut batch_len = 0usize;
        let mut batch_ips = [Ipv4Addr::UNSPECIFIED; 8 * MAX_VLAN_ADDRS];
        let mut batch_ip_len = 0usize;
        {
            let mut reg = VLAN_REGISTRY.write();
            for (&idx, entry) in reg.by_index.iter() {
                if entry.net_ns_id == net_ns_id && entry.parent_ifindex == parent_ifindex {
                    batch[batch_len] = idx;
                    batch_len += 1;
                    if batch_len == batch.len() {
                        break;
                    }
                }
            }
            if batch_len > 0 && drained._retire_guard.token() == 0 {
                drained._retire_guard = crate::IfindexRetireGuard::new_token();
            }
            for &idx in &batch[..batch_len] {
                let owner = reg.by_index.get(&idx).and_then(|e| e.quota_owner);
                drained._retire_guard.reserve_deleted(
                    crate::RetireKind::Vlan,
                    idx,
                    net_ns_id,
                    owner,
                );
                if let Some(entry) = reg.by_index.remove(&idx) {
                    if drained.len < drained.ifindices.len() {
                        drained.ifindices[drained.len] = idx;
                        drained.len += 1;
                    }
                    for a in entry.addrs[..entry.addr_count].iter().flatten() {
                        if batch_ip_len < batch_ips.len() {
                            batch_ips[batch_ip_len] = a.addr;
                            batch_ip_len += 1;
                        }
                    }
                }
            }
        }
        if batch_len == 0 {
            break;
        }
        for &ip in &batch_ips[..batch_ip_len] {
            crate::nat::nat_purge_ip(net_ns_id, ip);
        }
    }
    drained
}

/// Phase 1 parent-cascade VLAN removal for callers that do NOT hold
/// `VIRTUAL_IFACE_ADMIN_LOCK` (e.g. physical NIC moves holding `eth0_config_lock`).
///
/// Callers MUST invoke [`purge_drained_vlan_refs`] strictly outside
/// `eth0_config_lock` and `VIRTUAL_IFACE_ADMIN_LOCK` before dropping the
/// returned [`DrainedVlans`].
pub fn remove_vlans_for_parent(net_ns_id: u64, parent_ifindex: u32) -> DrainedVlans {
    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    remove_vlans_for_parent_locked(net_ns_id, parent_ifindex)
}

/// Phase 2 cached-reference purge for VLANs returned by [`remove_vlans_for_parent`]
/// or [`remove_vlans_for_parent_locked`]. Must be called outside
/// `VIRTUAL_IFACE_ADMIN_LOCK` and `eth0_config_lock` while `drained` is alive.
pub fn purge_drained_vlan_refs(net_ns_id: u64, drained: &DrainedVlans) {
    for &idx in drained.as_slice() {
        crate::purge_deleted_ifindex_refs(net_ns_id, idx);
    }
}

/// Cascade-delete all VLAN interfaces attached to `parent_ifindex` in `net_ns_id`.
///
/// Performs zero heap allocations and bounded stack batching so parent teardown
/// can never orphan VLANs under OOM or overflow the 16 KiB guarded kernel stack.
/// Returns removed VLAN ifindexes (holding their retiring reservations) so
/// callers can purge routes, detach XDP, and emit netlink notifications.
pub fn delete_vlans_for_parent(net_ns_id: u64, parent_ifindex: u32) -> DrainedVlans {
    let drained = remove_vlans_for_parent(net_ns_id, parent_ifindex);
    purge_drained_vlan_refs(net_ns_id, &drained);
    drained
}

/// Remove all VLAN interfaces owned by `net_ns_id` during namespace teardown.
pub fn vlan_drain_ns(net_ns_id: u64) {
    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
    let mut reg = VLAN_REGISTRY.write();
    reg.by_index.retain(|_, e| e.net_ns_id != net_ns_id);
}

/// Look up a VLAN interface snapshot by `ifindex` within `net_ns_id`.
pub fn lookup_vlan_by_index(net_ns_id: u64, ifindex: u32) -> Result<VlanSnapshot, VlanError> {
    let reg = VLAN_REGISTRY.read();
    let entry = reg.by_index.get(&ifindex).ok_or(VlanError::NotFound)?;
    if entry.net_ns_id != net_ns_id {
        return Err(VlanError::NotFound);
    }
    Ok(entry.snapshot())
}

/// Look up a VLAN interface snapshot by name within `net_ns_id`.
pub fn lookup_vlan_by_name(net_ns_id: u64, name: &str) -> Result<VlanSnapshot, VlanError> {
    let reg = VLAN_REGISTRY.read();
    for entry in reg.by_index.values() {
        if entry.net_ns_id == net_ns_id && entry.name_bytes() == name.as_bytes() {
            return Ok(entry.snapshot());
        }
    }
    Err(VlanError::NotFound)
}

/// List all VLAN interfaces in `net_ns_id`.
pub fn list_vlans_in_ns(net_ns_id: u64) -> Result<AdmittedVec<VlanSnapshot>, VlanError> {
    let reg = VLAN_REGISTRY.read();
    let mut out = AdmittedVec::new(HeapClass::SocketObject);
    for entry in reg.by_index.values() {
        if entry.net_ns_id == net_ns_id {
            out.ensure_capacity_for(1)
                .map_err(|_| VlanError::NoMemory)?;
            let _ = out.push_reserved(entry.snapshot());
        }
    }
    Ok(out)
}

/// Update administrative flags (e.g. `IFF_UP`) on a VLAN interface.
pub fn set_vlan_flags(
    net_ns_id: u64,
    ifindex: u32,
    flags: u16,
    change: u16,
) -> Result<(), VlanError> {
    let mut reg = VLAN_REGISTRY.write();
    let entry = reg.by_index.get_mut(&ifindex).ok_or(VlanError::NotFound)?;
    if entry.net_ns_id != net_ns_id {
        return Err(VlanError::NotFound);
    }
    if (change & IFF_UP) != 0 {
        if (flags & IFF_UP) != 0 {
            entry.flags |= IFF_UP | IFF_RUNNING;
        } else {
            entry.flags &= !(IFF_UP | IFF_RUNNING);
        }
    }
    Ok(())
}

/// Update MTU on a VLAN interface.
pub fn set_vlan_mtu(net_ns_id: u64, ifindex: u32, mtu: u32) -> Result<(), VlanError> {
    if !(MIN_ETH_MTU..=MAX_ETH_MTU).contains(&mtu) {
        return Err(VlanError::InvalidArg);
    }
    let mut reg = VLAN_REGISTRY.write();
    let entry = reg.by_index.get_mut(&ifindex).ok_or(VlanError::NotFound)?;
    if entry.net_ns_id != net_ns_id {
        return Err(VlanError::NotFound);
    }
    entry.mtu = mtu;
    Ok(())
}

/// Assign an IPv4 address + prefix length to a VLAN interface.
pub fn add_vlan_addr(
    net_ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), VlanError> {
    if addr.is_unspecified()
        || addr.is_loopback()
        || addr.is_multicast()
        || addr.is_broadcast()
        || prefix_len == 0
        || prefix_len > 32
    {
        return Err(VlanError::InvalidArg);
    }
    let mut reg = VLAN_REGISTRY.write();
    let entry = reg.by_index.get_mut(&ifindex).ok_or(VlanError::NotFound)?;
    if entry.net_ns_id != net_ns_id {
        return Err(VlanError::NotFound);
    }
    for slot in entry.addrs[..entry.addr_count].iter().flatten() {
        if slot.addr == addr && slot.prefix_len == prefix_len {
            return Err(VlanError::AlreadyExists);
        }
    }
    if entry.addr_count >= MAX_VLAN_ADDRS {
        return Err(VlanError::NoMemory);
    }
    entry.addrs[entry.addr_count] = Some(VlanAddr { addr, prefix_len });
    entry.addr_count += 1;
    Ok(())
}

/// Remove an IPv4 address from a VLAN interface.
pub fn del_vlan_addr(
    net_ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), VlanError> {
    {
        let mut reg = VLAN_REGISTRY.write();
        let entry = reg.by_index.get_mut(&ifindex).ok_or(VlanError::NotFound)?;
        if entry.net_ns_id != net_ns_id {
            return Err(VlanError::NotFound);
        }
        let pos = entry.addrs[..entry.addr_count]
            .iter()
            .position(|slot| slot.is_some_and(|a| a.addr == addr && a.prefix_len == prefix_len))
            .ok_or(VlanError::NotFound)?;
        for i in pos..entry.addr_count.saturating_sub(1) {
            entry.addrs[i] = entry.addrs[i + 1];
        }
        entry.addr_count -= 1;
        entry.addrs[entry.addr_count] = None;
    }
    crate::nat::nat_purge_ip(net_ns_id, addr);
    Ok(())
}

/// Fast-path RX demux: find an UP VLAN interface matching `(net_ns_id, parent_ifindex, vlan_id)`.
pub fn lookup_vlan_by_parent_and_vid(
    net_ns_id: u64,
    parent_ifindex: u32,
    vlan_id: u16,
) -> Option<u32> {
    lookup_vlan_by_parent_and_vid_gen(net_ns_id, parent_ifindex, vlan_id).map(|(idx, _)| idx)
}

pub fn lookup_vlan_by_parent_and_vid_gen(
    net_ns_id: u64,
    parent_ifindex: u32,
    vlan_id: u16,
) -> Option<(u32, u64)> {
    lookup_vlan_by_parent_and_vid_checked(net_ns_id, parent_ifindex, None, vlan_id, None)
}

/// Look up an UP VLAN sub-interface by `(net_ns_id, parent_ifindex, vlan_id)`,
/// optionally verifying `expected_parent_gen` and `expected_vlan` (`(vlan_ifindex, vlan_link_gen)`)
/// under the same `VLAN_REGISTRY` read guard.
pub fn lookup_vlan_by_parent_and_vid_checked(
    net_ns_id: u64,
    parent_ifindex: u32,
    expected_parent_gen: Option<u64>,
    vlan_id: u16,
    expected_vlan: Option<(u32, u64)>,
) -> Option<(u32, u64)> {
    let reg = VLAN_REGISTRY.read();
    for entry in reg.by_index.values() {
        if entry.net_ns_id == net_ns_id
            && entry.parent_ifindex == parent_ifindex
            && entry.vlan_id == vlan_id
            && (entry.flags & IFF_UP) != 0
            && expected_parent_gen.map_or(true, |pg| entry.parent_link_gen == pg)
            && expected_vlan.map_or(true, |(vi, vg)| entry.ifindex == vi && entry.link_gen == vg)
        {
            return Some((entry.ifindex, entry.link_gen));
        }
    }
    None
}

/// Fast-path TX lookup: resolve parent, VLAN ID, MTU, MAC, and primary IP for an UP VLAN.
/// Allocation-free lookup of `(mac, parent_ifindex)` for VLAN `ifindex` in `net_ns_id`.
pub fn vlan_mac_and_parent(net_ns_id: u64, ifindex: u32) -> Option<(EthAddr, u32)> {
    let reg = VLAN_REGISTRY.read();
    reg.by_index
        .get(&ifindex)
        .filter(|e| e.net_ns_id == net_ns_id)
        .map(|e| (e.mac, e.parent_ifindex))
}

pub fn resolve_vlan_tx(net_ns_id: u64, ifindex: u32) -> Option<VlanTxTarget> {
    resolve_vlan_tx_gen(net_ns_id, ifindex, None)
}

/// Resolve TX metadata for VLAN `ifindex` in `net_ns_id`, optionally verifying
/// `expected_gen` under the same `VLAN_REGISTRY` read guard.
pub fn resolve_vlan_tx_gen(
    net_ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
) -> Option<VlanTxTarget> {
    let reg = VLAN_REGISTRY.read();
    let entry = reg.by_index.get(&ifindex)?;
    if entry.net_ns_id != net_ns_id
        || (entry.flags & IFF_UP) == 0
        || expected_gen.is_some_and(|g| entry.link_gen != g)
    {
        return None;
    }
    Some(VlanTxTarget {
        vlan_ifindex: entry.ifindex,
        link_gen: entry.link_gen,
        parent_ifindex: entry.parent_ifindex,
        parent_link_gen: entry.parent_link_gen,
        vlan_id: entry.vlan_id,
        mtu: entry.mtu,
        mac: entry.mac,
        src_ip: entry.addrs[0].map(|a| a.addr),
    })
}

/// Returns `true` iff `ip` is assigned to the specific UP VLAN interface `vlan_ifindex`
/// in `net_ns_id`. Used for strict per-VLAN ingress isolation.
pub fn vlan_has_ip(net_ns_id: u64, vlan_ifindex: u32, ip: Ipv4Addr) -> bool {
    let reg = VLAN_REGISTRY.read();
    let found = reg.by_index.get(&vlan_ifindex).is_some_and(|entry| {
        entry.net_ns_id == net_ns_id
            && (entry.flags & IFF_UP) != 0
            && entry.addrs[..entry.addr_count]
                .iter()
                .flatten()
                .any(|a| a.addr == ip)
    });
    found
}

/// Returns `true` iff `ip` is assigned to any UP VLAN interface in `net_ns_id`.
pub fn is_local_vlan_ip(net_ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = VLAN_REGISTRY.read();
    let found = reg.by_index.values().any(|entry| {
        entry.net_ns_id == net_ns_id
            && (entry.flags & IFF_UP) != 0
            && entry.addrs[..entry.addr_count]
                .iter()
                .flatten()
                .any(|a| a.addr == ip)
    });
    found
}

/// Returns `true` iff `ip` is the directed subnet broadcast address of any
/// UP VLAN interface address in `net_ns_id`.
pub fn is_local_vlan_broadcast(net_ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = VLAN_REGISTRY.read();
    let found = reg.by_index.values().any(|entry| {
        entry.net_ns_id == net_ns_id
            && (entry.flags & IFF_UP) != 0
            && entry.addrs[..entry.addr_count]
                .iter()
                .flatten()
                .any(|a| crate::stack::is_directed_subnet_broadcast(a.addr, a.prefix_len, ip))
    });
    found
}

/// Return the primary IPv4 address of a VLAN interface in `net_ns_id`.
pub fn vlan_primary_ip(net_ns_id: u64, ifindex: u32) -> Option<Ipv4Addr> {
    let reg = VLAN_REGISTRY.read();
    let entry = reg.by_index.get(&ifindex)?;
    if entry.net_ns_id != net_ns_id {
        return None;
    }
    entry.addrs[0].map(|a| a.addr)
}

/// Record TX packet/byte stats on a VLAN interface.
pub fn record_vlan_tx(net_ns_id: u64, ifindex: u32, bytes: usize) {
    let reg = VLAN_REGISTRY.read();
    if let Some(entry) = reg.by_index.get(&ifindex) {
        if entry.net_ns_id == net_ns_id {
            entry.tx_packets.fetch_add(1, Ordering::Relaxed);
            entry.tx_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
}

/// Record RX packet/byte stats on a VLAN interface.
pub fn record_vlan_rx(net_ns_id: u64, ifindex: u32, bytes: usize) {
    let reg = VLAN_REGISTRY.read();
    if let Some(entry) = reg.by_index.get(&ifindex) {
        if entry.net_ns_id == net_ns_id {
            entry.rx_packets.fetch_add(1, Ordering::Relaxed);
            entry.rx_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }
}

/// Serializes hosted tests that manipulate VLANs in the root namespace (`ns == 0`).
#[cfg(test)]
pub(crate) static ROOT_VLAN_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlan_lifecycle_demux_and_parent_cascade() {
        mm::publish_heap_budgets();
        let ns = 88_201;
        let parent = crate::route::IFINDEX_ETH0;
        let mac = EthAddr([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0x01]);

        // Reject reserved VLAN IDs 0 and 4095, and loopback parent.
        assert_eq!(
            create_vlan(ns, "v0", parent, 0, mac, 1500),
            Err(VlanError::InvalidVlanId)
        );
        assert_eq!(
            create_vlan(ns, "v4095", parent, 4095, mac, 1500),
            Err(VlanError::InvalidVlanId)
        );
        assert_eq!(
            create_vlan(ns, "lo.10", crate::route::IFINDEX_LO, 10, mac, 1500),
            Err(VlanError::InvalidArg)
        );

        let vid100 = create_vlan(ns, "eth0.100", parent, 100, mac, 1500).expect("create vlan 100");
        assert!(is_vlan_ifindex(vid100));

        // Duplicate name or duplicate (parent, vid) rejected.
        assert_eq!(
            create_vlan(ns, "eth0.100", parent, 101, mac, 1500),
            Err(VlanError::AlreadyExists)
        );
        assert_eq!(
            create_vlan(ns, "alt.100", parent, 100, mac, 1500),
            Err(VlanError::AlreadyExists)
        );

        // Nested VLAN-on-VLAN rejected.
        assert_eq!(
            create_vlan(ns, "nested", vid100, 200, mac, 1500),
            Err(VlanError::InvalidArg)
        );

        // Down VLAN is invisible to RX demux and TX resolve.
        assert_eq!(lookup_vlan_by_parent_and_vid(ns, parent, 100), None);
        assert!(resolve_vlan_tx(ns, vid100).is_none());

        set_vlan_flags(ns, vid100, IFF_UP, IFF_UP).expect("up");
        add_vlan_addr(ns, vid100, Ipv4Addr::new(10, 100, 0, 1), 24).expect("add addr");
        assert_eq!(lookup_vlan_by_parent_and_vid(ns, parent, 100), Some(vid100));
        assert!(is_local_vlan_ip(ns, Ipv4Addr::new(10, 100, 0, 1)));
        let tx = resolve_vlan_tx(ns, vid100).expect("tx target");
        assert_eq!(tx.parent_ifindex, parent);
        assert_eq!(tx.vlan_id, 100);
        assert_eq!(tx.mac, mac);
        assert_eq!(tx.src_ip, Some(Ipv4Addr::new(10, 100, 0, 1)));
        assert!(vlan_exists_in_ns(ns, vid100));

        // Primary physical NIC change refreshes inherited VLAN MAC in place.
        let new_mac = EthAddr([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0x99]);
        assert_eq!(update_vlans_mac_for_parent(ns, parent, new_mac), 1);
        assert_eq!(
            resolve_vlan_tx(ns, vid100)
                .expect("tx after mac update")
                .mac,
            new_mac
        );
        assert_eq!(lookup_vlan_by_index(ns, vid100).expect("snap").mac, new_mac);

        // Parent cascade deletion removes the VLAN cleanly.
        let removed = delete_vlans_for_parent(ns, parent);
        assert_eq!(removed.as_slice(), &[vid100]);
        assert!(!vlan_exists_in_ns(ns, vid100));
        assert_eq!(
            lookup_vlan_by_index(ns, vid100).err(),
            Some(VlanError::NotFound)
        );
        assert!(!is_local_vlan_ip(ns, Ipv4Addr::new(10, 100, 0, 1)));
    }

    #[test]
    fn vlan_ifindex_wraps_and_skips_live_entries() {
        mm::publish_heap_budgets();
        let mut reg = VlanRegistry::new();
        reg.next_ifindex_hint = VLAN_IFINDEX_MAX - 1;
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(VLAN_IFINDEX_MAX - 1));
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(VLAN_IFINDEX_MIN));

        let occupied = VLAN_IFINDEX_MIN + 1;
        let mut name = [0u8; 16];
        name[..4].copy_from_slice(b"vlk0");
        let entry = VlanEntry {
            ifindex: occupied,
            link_gen: crate::alloc_virtual_link_gen(),
            quota_owner: None,
            net_ns_id: 903_001,
            parent_ifindex: crate::route::IFINDEX_ETH0,
            parent_link_gen: 0,
            vlan_id: 10,
            name,
            name_len: 4,
            mac: EthAddr([0x02, 0x81, 0, 0, 0, 1]),
            mtu: 1500,
            flags: IFF_BROADCAST,
            addrs: [None; MAX_VLAN_ADDRS],
            addr_count: 0,
            tx_packets: AtomicU64::new(0),
            tx_bytes: AtomicU64::new(0),
            rx_packets: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
        };
        reg.by_index.ensure_capacity_for(1).unwrap();
        let _ = reg.by_index.insert_unique_reserved(occupied, entry);
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(VLAN_IFINDEX_MIN + 2));

        reg.by_index.remove(&occupied);
        reg.next_ifindex_hint = occupied;
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(occupied));
    }

    #[test]
    fn vlan_root_live_plus_retiring_quota_enforced() {
        mm::publish_heap_budgets();
        let _root_lock = ROOT_VLAN_TEST_LOCK.lock();

        struct CleanupRootVlans(alloc::vec::Vec<u32>);
        impl Drop for CleanupRootVlans {
            fn drop(&mut self) {
                for &idx in &self.0 {
                    let _ = delete_vlan(0, idx);
                }
            }
        }

        let mut created = CleanupRootVlans(alloc::vec::Vec::new());
        let mac = EthAddr([0x02, 0x81, 0x00, 0x00, 0x77, 0x01]);
        let mut vid = 3000u16;
        // Fill root namespace up to `MAX_VLANS_PER_NS`.
        loop {
            let name = alloc::format!("rq{}", vid);
            match create_vlan(0, &name, crate::route::IFINDEX_ETH0, vid, mac, 1500) {
                Ok(idx) => {
                    created.0.push(idx);
                    vid += 1;
                }
                Err(VlanError::NoMemory) => break,
                Err(other) => panic!("unexpected create_vlan error: {:?}", other),
            }
            assert!(
                created.0.len() <= MAX_VLANS_PER_NS,
                "root VLAN creation exceeded MAX_VLANS_PER_NS"
            );
        }
        assert!(
            !created.0.is_empty(),
            "must create at least one root VLAN to test retiring boundary"
        );

        // Delete one root VLAN but hold its retirement guard; live + retiring
        // must still hit `MAX_VLANS_PER_NS` and reject a replacement creation.
        let retired_idx = created.0.pop().unwrap();
        let retire_guard = delete_vlan(0, retired_idx).expect("delete root vlan");
        let extra_name = alloc::format!("rq{}", vid);
        assert_eq!(
            create_vlan(0, &extra_name, crate::route::IFINDEX_ETH0, vid, mac, 1500),
            Err(VlanError::NoMemory),
            "retiring root VLAN must continue counting against MAX_VLANS_PER_NS"
        );

        // Once the retirement guard drops, the freed slot becomes available again.
        drop(retire_guard);
        let replacement = create_vlan(0, &extra_name, crate::route::IFINDEX_ETH0, vid, mac, 1500)
            .expect("root VLAN creation succeeds after retire guard drops");
        created.0.push(replacement);
    }
}
