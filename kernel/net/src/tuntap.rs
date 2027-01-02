//! Virtual TUN (Layer-3) and TAP (Layer-2) Network Devices (`/dev/net/tun`)
//!
//! Provides Linux-compatible TUN/TAP interfaces allowing userspace daemons
//! (VPNs, overlay tunnels, CNI plugins) to read packets routed out a virtual
//! network interface and write packets directly into the kernel network stack.
//!
//! # Locking & Accounting
//! - Metadata lives in `mm::AdmittedMap` / `mm::AdmittedVec` / `mm::AdmittedString`
//!   under `HeapClass::NetnsConfig`.
//! - Queued RX packet payloads live in `mm::AdmittedDeque<AdmittedVec<u8>>`
//!   under `HeapClass::SocketPayload`, strictly bounded per device.
//! - `TUNTAP_REGISTRY` is a pure leaf `RwLock` (never held while invoking
//!   `process_frame`, `VETH_REGISTRY`, `BRIDGE_REGISTRY`, route, or socket locks).

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use mm::{AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::{Once, RwLock};

use crate::ethernet::{EthAddr, ETHERTYPE_IPV4, ETHERTYPE_IPV6};
use crate::ipv4::Ipv4Addr;
use crate::route::{
    DEFAULT_ETH_MTU, IFF_BROADCAST, IFF_MULTICAST, IFF_RUNNING, IFF_UP, MAX_ETH_MTU, MIN_ETH_MTU,
};
use crate::veth::{validate_ifname, MAX_IFNAME_LEN};

/// First interface index allocated to TUN/TAP devices.
pub const IFINDEX_TUNTAP_BASE: u32 = 0x0200_0000;
/// Exclusive upper bound of TUN/TAP interface indices.
pub const IFINDEX_TUNTAP_END: u32 = 0x0300_0000;

/// Linux `IFF_POINTOPOINT` flag (set on Layer-3 TUN devices).
pub const IFF_POINTOPOINT: u16 = 0x0010;
/// Linux `IFF_NOARP` flag (set on Layer-3 TUN devices).
pub const IFF_NOARP: u16 = 0x0080;

/// Linux `TUNSETIFF` ioctl (`_IOW('T', 202, int)`).
pub const TUNSETIFF: u32 = 0x4004_54CA;
/// Linux `TUNSETPERSIST` ioctl (`_IOW('T', 203, int)`).
pub const TUNSETPERSIST: u32 = 0x4004_54CB;
/// Linux `TUNGETFEATURES` ioctl (`_IOR('T', 207, unsigned int)`).
pub const TUNGETFEATURES: u32 = 0x8004_54CF;
/// Linux `TUNGETIFF` ioctl (`_IOR('T', 210, unsigned int)`).
pub const TUNGETIFF: u32 = 0x8004_54D2;

/// Linux `TUNSETIFF` flags.
pub const IFF_TUN: u16 = 0x0001;
pub const IFF_TAP: u16 = 0x0002;
pub const IFF_NO_PI: u16 = 0x1000;
pub const IFF_TUN_EXCL: u16 = 0x8000;

/// Size of the 4-byte `struct tun_pi { u16 flags; u16 proto; }` header.
pub const TUN_PI_LEN: usize = 4;

/// Global upper bound on live TUN/TAP devices across all namespaces.
pub const MAX_TUNTAP_DEVICES: usize = 64;
/// Maximum TUN/TAP devices owned by a single non-root namespace.
pub const MAX_TUNTAP_PER_NS: usize = MAX_TUNTAP_DEVICES / 4; // 16
/// TUN/TAP slots reserved for the root namespace (`ns_id == 0`).
pub const TUNTAP_ROOT_RESERVE: usize = MAX_TUNTAP_DEVICES / 4; // 16
/// Maximum IPv4 addresses assigned to a single TUN/TAP device.
pub const MAX_TUNTAP_ADDRS: usize = 8;
/// Maximum queued RX packets per TUN/TAP device.
pub const MAX_TUNTAP_RX_PACKETS: usize = 64;
/// Maximum queued RX bytes per TUN/TAP device (128 KiB).
pub const MAX_TUNTAP_RX_BYTES: usize = 128 * 1024;
/// Maximum single packet length accepted on TUN/TAP write/read.
pub const MAX_TUNTAP_PACKET_BYTES: usize = 65536;

/// Returns `true` iff `ifindex` belongs to the TUN/TAP range.
#[inline]
pub const fn is_tuntap_ifindex(ifindex: u32) -> bool {
    ifindex >= IFINDEX_TUNTAP_BASE && ifindex < IFINDEX_TUNTAP_END
}

/// Layer-3 TUN vs Layer-2 TAP mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TunTapMode {
    Tun,
    Tap,
}

/// Errors returned by TUN/TAP management and I/O operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TunTapError {
    InvalidName,
    InvalidFlags,
    InvalidAddress,
    InvalidPrefix,
    InvalidMtu,
    InvalidPacket,
    NameExists,
    AddrExists,
    Busy,
    NotFound,
    WouldBlock,
    LinkDown,
    TableFull,
    NoMemory,
}

/// One IPv4 address + CIDR prefix assigned to a TUN/TAP device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TunTapIpv4Addr {
    pub addr: Ipv4Addr,
    pub prefix_len: u8,
}

/// Immutable snapshot of one TUN/TAP device (returned outside `TUNTAP_REGISTRY`).
#[derive(Debug, Clone)]
pub struct TunTapLinkSnapshot {
    pub dev_id: u64,
    pub ifindex: u32,
    pub net_ns_id: u64,
    pub name: String,
    pub mode: TunTapMode,
    pub no_pi: bool,
    pub mac: EthAddr,
    pub flags: u16,
    pub mtu: u32,
    pub persistent: bool,
    pub attached: bool,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub addrs: Vec<TunTapIpv4Addr>,
}

/// Result returned when attaching an open `/dev/net/tun` handle via `TUNSETIFF`.
#[derive(Debug, Clone)]
pub struct TunTapAttachInfo {
    pub dev_id: u64,
    pub ifindex: u32,
    pub name: String,
    pub mode: TunTapMode,
    pub no_pi: bool,
}

/// Hook invoked outside `TUNTAP_REGISTRY` whenever a TUN/TAP device's readiness changes.
static TUNTAP_WAKE_HOOK: Once<fn(u64)> = Once::new();

/// Register the kernel wait-key wakeup callback for TUN/TAP devices (called at boot).
pub fn register_tuntap_wake_hook(hook: fn(u64)) {
    TUNTAP_WAKE_HOOK.call_once(|| hook);
}

#[inline]
fn wake_tuntap_waiters(dev_id: u64) {
    if let Some(hook) = TUNTAP_WAKE_HOOK.get() {
        hook(dev_id);
    }
}

struct TunTapDevice {
    dev_id: u64,
    ifindex: u32,
    link_gen: u64,
    net_ns_id: u64,
    name: AdmittedString,
    mode: TunTapMode,
    no_pi: bool,
    mac: EthAddr,
    admin_flags: u16,
    mtu: u32,
    persistent: bool,
    attached: bool,
    addrs: AdmittedVec<TunTapIpv4Addr>,
    /// Packets sent by the kernel stack waiting for userspace `read()`.
    rx_queue: AdmittedDeque<AdmittedVec<u8>>,
    rx_queued_bytes: usize,
    /// Number of popped packets currently in-flight outside `TUNTAP_REGISTRY`
    /// awaiting userspace copy-out commit (protects rollback capacity & bounds).
    in_flight_reads: usize,
    in_flight_bytes: usize,
    tx_packets: AtomicU64,
    tx_bytes: AtomicU64,
    rx_packets: AtomicU64,
    rx_bytes: AtomicU64,
}

struct TunTapRegistry {
    devices: AdmittedMap<u32, TunTapDevice>,
    next_ifindex_hint: u32,
}

impl TunTapRegistry {
    const fn new() -> Self {
        Self {
            devices: AdmittedMap::new(HeapClass::NetnsConfig),
            next_ifindex_hint: IFINDEX_TUNTAP_BASE,
        }
    }

    /// Allocate the lowest free TUN/TAP interface index at or after
    /// `self.next_ifindex_hint`, wrapping cleanly across
    /// `[IFINDEX_TUNTAP_BASE, IFINDEX_TUNTAP_END)`.
    fn alloc_ifindex(&mut self) -> Result<u32, TunTapError> {
        self.alloc_ifindex_with(crate::is_ifindex_retiring)
    }

    fn alloc_ifindex_with(
        &mut self,
        is_retiring: impl Fn(u32) -> bool,
    ) -> Result<u32, TunTapError> {
        let range_len = IFINDEX_TUNTAP_END - IFINDEX_TUNTAP_BASE;
        let mut candidate = if self.next_ifindex_hint >= IFINDEX_TUNTAP_BASE
            && self.next_ifindex_hint < IFINDEX_TUNTAP_END
        {
            self.next_ifindex_hint
        } else {
            IFINDEX_TUNTAP_BASE
        };
        for _ in 0..range_len {
            if !self.devices.contains_key(&candidate) && !is_retiring(candidate) {
                self.next_ifindex_hint = if candidate + 1 < IFINDEX_TUNTAP_END {
                    candidate + 1
                } else {
                    IFINDEX_TUNTAP_BASE
                };
                return Ok(candidate);
            }
            candidate = if candidate + 1 < IFINDEX_TUNTAP_END {
                candidate + 1
            } else {
                IFINDEX_TUNTAP_BASE
            };
        }
        Err(TunTapError::TableFull)
    }

    fn has_name_in_ns(&self, ns_id: u64, name: &str) -> bool {
        self.devices
            .iter()
            .any(|(_, d)| d.net_ns_id == ns_id && d.name.as_str() == name)
    }

    fn effective_flags(dev: &TunTapDevice) -> u16 {
        let mut flags = dev.admin_flags;
        if (dev.admin_flags & IFF_UP) != 0 && dev.attached {
            flags |= IFF_RUNNING;
        } else {
            flags &= !IFF_RUNNING;
        }
        flags
    }

    fn snapshot_device(dev: &TunTapDevice) -> Result<TunTapLinkSnapshot, TunTapError> {
        let mut name = String::new();
        name.try_reserve_exact(dev.name.len())
            .map_err(|_| TunTapError::NoMemory)?;
        name.push_str(dev.name.as_str());

        let mut addrs = Vec::new();
        addrs
            .try_reserve_exact(dev.addrs.len())
            .map_err(|_| TunTapError::NoMemory)?;
        addrs.extend_from_slice(dev.addrs.as_slice());

        Ok(TunTapLinkSnapshot {
            dev_id: dev.dev_id,
            ifindex: dev.ifindex,
            net_ns_id: dev.net_ns_id,
            name,
            mode: dev.mode,
            no_pi: dev.no_pi,
            mac: dev.mac,
            flags: Self::effective_flags(dev),
            mtu: dev.mtu,
            persistent: dev.persistent,
            attached: dev.attached,
            tx_packets: dev.tx_packets.load(Ordering::Relaxed),
            tx_bytes: dev.tx_bytes.load(Ordering::Relaxed),
            rx_packets: dev.rx_packets.load(Ordering::Relaxed),
            rx_bytes: dev.rx_bytes.load(Ordering::Relaxed),
            addrs,
        })
    }
}

static NEXT_TUNTAP_DEV_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_AUTO_TUN_SEQ: AtomicU64 = AtomicU64::new(0);
static NEXT_AUTO_TAP_SEQ: AtomicU64 = AtomicU64::new(0);
static TUNTAP_REGISTRY: RwLock<TunTapRegistry> = RwLock::new(TunTapRegistry::new());

fn alloc_tuntap_dev_id() -> Result<u64, TunTapError> {
    NEXT_TUNTAP_DEV_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| TunTapError::TableFull)
}

#[inline]
fn mac_for_tuntap_ifindex(ifindex: u32) -> EthAddr {
    let b = ifindex.to_be_bytes();
    EthAddr([0x02, 0x54, 0x00, b[1], b[2], b[3]])
}

/// Returns `true` iff any TUN/TAP device in `ns_id` owns `name`.
pub fn tuntap_name_exists_in_ns(ns_id: u64, name: &str) -> bool {
    TUNTAP_REGISTRY.read().has_name_in_ns(ns_id, name)
}

/// Returns `true` iff `ifindex` is a TAP (Layer-2) device in `ns_id`.
pub fn is_tuntap_tap_in_ns(ns_id: u64, ifindex: u32) -> bool {
    let reg = TUNTAP_REGISTRY.read();
    reg.devices
        .get(&ifindex)
        .is_some_and(|d| d.net_ns_id == ns_id && d.mode == TunTapMode::Tap)
}

/// Attach or create a TUN/TAP device in `ns_id` for `TUNSETIFF`.
///
/// If `requested_name` is empty or contains `%d`, automatically allocates
/// `tun<N>` / `tap<N>`. If an unattached persistent device with the exact name
/// already exists in `ns_id` with matching mode (and `IFF_TUN_EXCL` is not set),
/// re-attaches to it.
pub fn attach_or_create_tuntap(
    ns_id: u64,
    requested_name: &str,
    flags: u16,
) -> Result<TunTapAttachInfo, TunTapError> {
    let is_tun = (flags & IFF_TUN) != 0;
    let is_tap = (flags & IFF_TAP) != 0;
    if is_tun == is_tap {
        return Err(TunTapError::InvalidFlags);
    }
    let mode = if is_tun {
        TunTapMode::Tun
    } else {
        TunTapMode::Tap
    };
    let no_pi = (flags & IFF_NO_PI) != 0;
    let excl = (flags & IFF_TUN_EXCL) != 0;

    let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();

    // Generate automatic name when empty or containing `%d` without any infallible heap growth.
    let resolved_name: String = if requested_name.is_empty() || requested_name.contains("%d") {
        let (prefix, suffix) = if requested_name.is_empty() {
            (
                match mode {
                    TunTapMode::Tun => "tun",
                    TunTapMode::Tap => "tap",
                },
                "",
            )
        } else if let Some(idx) = requested_name.find("%d") {
            let p = &requested_name[..idx];
            let s = &requested_name[idx + 2..];
            // Reject multiple format specifiers or overly long templates before consuming sequence IDs.
            if s.contains('%') || p.contains('%') || p.len() + s.len() + 1 > MAX_IFNAME_LEN {
                return Err(TunTapError::InvalidName);
            }
            (p, s)
        } else {
            return Err(TunTapError::InvalidName);
        };
        // Validate template with a probe digit before touching global counters.
        let mut probe_buf = [0u8; MAX_IFNAME_LEN];
        let mut probe_len = 0usize;
        if prefix.len() + 1 + suffix.len() > MAX_IFNAME_LEN {
            return Err(TunTapError::InvalidName);
        }
        probe_buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
        probe_len += prefix.len();
        probe_buf[probe_len] = b'0';
        probe_len += 1;
        probe_buf[probe_len..probe_len + suffix.len()].copy_from_slice(suffix.as_bytes());
        probe_len += suffix.len();
        let probe_str =
            core::str::from_utf8(&probe_buf[..probe_len]).map_err(|_| TunTapError::InvalidName)?;
        if validate_ifname(probe_str).is_err() {
            return Err(TunTapError::InvalidName);
        }

        let counter = match mode {
            TunTapMode::Tun => &NEXT_AUTO_TUN_SEQ,
            TunTapMode::Tap => &NEXT_AUTO_TAP_SEQ,
        };
        let mut name_buf = [0u8; MAX_IFNAME_LEN];
        let mut name_len = 0usize;
        let mut found = false;
        for _ in 0..MAX_TUNTAP_DEVICES * 2 {
            let seq = counter
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |c| c.checked_add(1))
                .map_err(|_| TunTapError::TableFull)?;
            // Format `seq` into a small stack decimal buffer.
            let mut digits = [0u8; 20];
            let mut d_pos = digits.len();
            let mut n = seq;
            loop {
                d_pos -= 1;
                digits[d_pos] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            let digit_slice = &digits[d_pos..];
            let total_len = prefix.len() + digit_slice.len() + suffix.len();
            if total_len > MAX_IFNAME_LEN {
                return Err(TunTapError::InvalidName);
            }
            name_buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
            name_buf[prefix.len()..prefix.len() + digit_slice.len()].copy_from_slice(digit_slice);
            name_buf[prefix.len() + digit_slice.len()..total_len]
                .copy_from_slice(suffix.as_bytes());
            let Ok(cand) = core::str::from_utf8(&name_buf[..total_len]) else {
                return Err(TunTapError::InvalidName);
            };
            if validate_ifname(cand).is_ok()
                && !crate::veth::veth_name_exists_in_ns(ns_id, cand)
                && !crate::bridge::bridge_name_exists_in_ns(ns_id, cand)
                && !crate::vlan::vlan_name_exists_in_ns(ns_id, cand)
                && !TUNTAP_REGISTRY.read().has_name_in_ns(ns_id, cand)
            {
                name_len = total_len;
                found = true;
                break;
            }
        }
        if !found {
            return Err(TunTapError::TableFull);
        }
        let chosen =
            core::str::from_utf8(&name_buf[..name_len]).map_err(|_| TunTapError::InvalidName)?;
        let mut s = String::new();
        s.try_reserve_exact(chosen.len())
            .map_err(|_| TunTapError::NoMemory)?;
        s.push_str(chosen);
        s
    } else {
        validate_ifname(requested_name).map_err(|e| match e {
            crate::veth::VethError::NameExists => TunTapError::NameExists,
            _ => TunTapError::InvalidName,
        })?;
        let mut s = String::new();
        s.try_reserve_exact(requested_name.len())
            .map_err(|_| TunTapError::NoMemory)?;
        s.push_str(requested_name);
        s
    };

    // Check name collisions with veth/bridge first.
    if crate::veth::veth_name_exists_in_ns(ns_id, &resolved_name)
        || crate::bridge::bridge_name_exists_in_ns(ns_id, &resolved_name)
        || crate::vlan::vlan_name_exists_in_ns(ns_id, &resolved_name)
    {
        return Err(TunTapError::NameExists);
    }

    let mut reg = TUNTAP_REGISTRY.write();

    // Check if an existing TUN/TAP with this name already exists in `ns_id`.
    if let Some((_, existing)) = reg
        .devices
        .iter_mut()
        .find(|(_, d)| d.net_ns_id == ns_id && d.name.as_str() == resolved_name.as_str())
    {
        if excl {
            return Err(TunTapError::NameExists);
        }
        if existing.mode != mode {
            return Err(TunTapError::InvalidFlags);
        }
        if existing.attached {
            return Err(TunTapError::Busy);
        }
        existing.attached = true;
        existing.no_pi = no_pi;
        return Ok(TunTapAttachInfo {
            dev_id: existing.dev_id,
            ifindex: existing.ifindex,
            name: resolved_name,
            mode: existing.mode,
            no_pi: existing.no_pi,
        });
    }

    if reg
        .devices
        .len()
        .saturating_add(crate::retiring_count_for_kind(crate::RetireKind::TunTap))
        >= MAX_TUNTAP_DEVICES
    {
        return Err(TunTapError::TableFull);
    }
    if ns_id != 0 {
        let mut ns_count = 0usize;
        let mut non_root_total = 0usize;
        for dev in reg.devices.values() {
            if dev.net_ns_id != 0 {
                non_root_total += 1;
                if dev.net_ns_id == ns_id {
                    ns_count += 1;
                }
            }
        }
        let (retiring_ns, retiring_non_root) = crate::retiring_tuntap_counts(ns_id);
        if ns_count.saturating_add(retiring_ns) >= MAX_TUNTAP_PER_NS
            || non_root_total.saturating_add(retiring_non_root)
                >= MAX_TUNTAP_DEVICES.saturating_sub(TUNTAP_ROOT_RESERVE)
        {
            return Err(TunTapError::TableFull);
        }
    }

    let admitted_name = AdmittedString::try_from_str(HeapClass::NetnsConfig, &resolved_name)
        .map_err(|_| TunTapError::NoMemory)?;
    reg.devices
        .try_reserve(1)
        .map_err(|_| TunTapError::NoMemory)?;

    let ifindex = reg.alloc_ifindex()?;
    let dev_id = alloc_tuntap_dev_id()?;
    let admin_flags = match mode {
        TunTapMode::Tun => IFF_POINTOPOINT | IFF_NOARP | IFF_MULTICAST,
        TunTapMode::Tap => IFF_BROADCAST | IFF_MULTICAST,
    };

    let dev = TunTapDevice {
        dev_id,
        ifindex,
        link_gen: crate::alloc_virtual_link_gen(),
        net_ns_id: ns_id,
        name: admitted_name,
        mode,
        no_pi,
        mac: mac_for_tuntap_ifindex(ifindex),
        admin_flags,
        mtu: DEFAULT_ETH_MTU,
        persistent: false,
        attached: true,
        addrs: AdmittedVec::new(HeapClass::NetnsConfig),
        rx_queue: AdmittedDeque::new(HeapClass::SocketPayload),
        rx_queued_bytes: 0,
        in_flight_reads: 0,
        in_flight_bytes: 0,
        tx_packets: AtomicU64::new(0),
        tx_bytes: AtomicU64::new(0),
        rx_packets: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
    };
    reg.devices
        .try_insert(ifindex, dev)
        .map_err(|_| TunTapError::NoMemory)?;

    Ok(TunTapAttachInfo {
        dev_id,
        ifindex,
        name: resolved_name,
        mode,
        no_pi,
    })
}

/// Toggle persistence (`TUNSETPERSIST`) on an attached TUN/TAP device.
pub fn set_tuntap_persist(ns_id: u64, ifindex: u32, persist: bool) -> Result<(), TunTapError> {
    let mut reg = TUNTAP_REGISTRY.write();
    let dev = reg
        .devices
        .get_mut(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    dev.persistent = persist;
    Ok(())
}

/// Detach the owning `/dev/net/tun` FD. If non-persistent, deletes the device
/// and returns `(true, dev_id, cascade_vlans, retire_guard)` so callers can
/// purge routes, detach XDP, and release the retiring `ifindex` reservation.
pub fn detach_tuntap(
    ns_id: u64,
    ifindex: u32,
) -> (
    bool,
    Option<u64>,
    crate::vlan::DrainedVlans,
    crate::IfindexRetireGuard,
) {
    let mut local_ips = [Ipv4Addr::UNSPECIFIED; MAX_TUNTAP_ADDRS];
    let mut local_ip_len = 0usize;
    let mut deleted = false;
    let mut dev_id = None;
    let mut cascade_vlans = crate::vlan::DrainedVlans::EMPTY;
    let mut guard = crate::IfindexRetireGuard::EMPTY;

    {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        {
            let mut reg = TUNTAP_REGISTRY.write();
            if let Some(dev) = reg.devices.get_mut(&ifindex) {
                if dev.net_ns_id == ns_id {
                    dev_id = Some(dev.dev_id);
                    dev.attached = false;
                    // Flush stale queued packets on detach (matches Linux `tun_detach` so
                    // detached persistent devices do not pin SocketPayload memory or deliver
                    // packets framed under an outdated `IFF_NO_PI` setting on re-attach).
                    while dev.rx_queue.pop_front_retaining_capacity().is_some() {}
                    if dev.in_flight_reads == 0 {
                        dev.rx_queue.reclaim_empty_capacity();
                    }
                    dev.rx_queued_bytes = 0;
                    if !dev.persistent {
                        let tok = crate::IfindexRetireGuard::new_token();
                        tok.reserve_deleted(
                            crate::RetireKind::TunTap,
                            ifindex,
                            ns_id,
                            crate::socket::quota_owner(ns_id),
                        );
                        if let Some(removed) = reg.devices.remove(&ifindex) {
                            deleted = true;
                            guard = tok;
                            for a in removed.addrs.as_slice() {
                                if local_ip_len < local_ips.len() {
                                    local_ips[local_ip_len] = a.addr;
                                    local_ip_len += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if deleted {
            crate::bridge::detach_bridge_port_in_ns_admin_locked(ns_id, ifindex);
            cascade_vlans = crate::vlan::remove_vlans_for_parent_locked(ns_id, ifindex);
        }
    }

    if deleted {
        crate::purge_deleted_ifindex_refs(ns_id, ifindex);
        crate::vlan::purge_drained_vlan_refs(ns_id, &cascade_vlans);
        for &ip in &local_ips[..local_ip_len] {
            crate::nat::nat_purge_ip(ns_id, ip);
        }
    }
    if let Some(id) = dev_id {
        wake_tuntap_waiters(id);
    }
    (deleted, dev_id, cascade_vlans, guard)
}

/// Enqueue a packet from the kernel network stack into a TUN/TAP device's RX
/// queue for userspace `read()`.
///
/// For `Tun`, `payload` is a raw IPv4/IPv6 packet.
/// For `Tap`, `payload` is a full Ethernet frame.
pub fn enqueue_kernel_to_tuntap(
    ns_id: u64,
    ifindex: u32,
    payload: &[u8],
    ethertype: u16,
) -> Result<(), TunTapError> {
    enqueue_kernel_to_tuntap_gen(ns_id, ifindex, None, payload, ethertype)
}

/// Enqueue a packet from the kernel network stack into a TUN/TAP device's RX
/// queue, optionally verifying `expected_gen` under the same `TUNTAP_REGISTRY`
/// write guard that commits the packet.
pub fn enqueue_kernel_to_tuntap_gen(
    ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
    payload: &[u8],
    ethertype: u16,
) -> Result<(), TunTapError> {
    if payload.is_empty() || payload.len() > MAX_TUNTAP_PACKET_BYTES {
        return Err(TunTapError::InvalidPacket);
    }

    // Preflight device state, MTU, PI framing, and queue capacity under a shared
    // read lock so packet buffer allocation and payload copy happen strictly
    // outside `TUNTAP_REGISTRY.write()` (#457 `net-filter-l2l3-13`).
    let (need_pi, total_len) = {
        let reg = TUNTAP_REGISTRY.read();
        let dev = reg
            .devices
            .get(&ifindex)
            .filter(|d| d.net_ns_id == ns_id && expected_gen.map_or(true, |g| d.link_gen == g))
            .ok_or(TunTapError::NotFound)?;
        if (dev.admin_flags & IFF_UP) == 0 || !dev.attached {
            return Err(TunTapError::LinkDown);
        }
        let vlan_overhead = if dev.mode == TunTapMode::Tap
            && (ethertype == crate::ethernet::ETHERTYPE_VLAN
                || (payload.len() >= crate::ethernet::ETH_HEADER_LEN
                    && u16::from_be_bytes([payload[12], payload[13]])
                        == crate::ethernet::ETHERTYPE_VLAN))
        {
            crate::ethernet::ETH_VLAN_TAG_LEN
        } else {
            0
        };
        let max_payload = match dev.mode {
            TunTapMode::Tun => dev.mtu as usize,
            TunTapMode::Tap => crate::ethernet::ETH_HEADER_LEN + vlan_overhead + dev.mtu as usize,
        };
        if payload.len() > max_payload {
            return Err(TunTapError::InvalidPacket);
        }
        let need_pi = !dev.no_pi;
        let total_len = payload
            .len()
            .checked_add(if need_pi { TUN_PI_LEN } else { 0 })
            .ok_or(TunTapError::InvalidPacket)?;
        if dev.rx_queue.len().saturating_add(dev.in_flight_reads) >= MAX_TUNTAP_RX_PACKETS
            || dev
                .rx_queued_bytes
                .saturating_add(dev.in_flight_bytes)
                .saturating_add(total_len)
                > MAX_TUNTAP_RX_BYTES
        {
            return Err(TunTapError::WouldBlock);
        }
        (need_pi, total_len)
    };

    let mut buf = AdmittedVec::new(HeapClass::SocketPayload);
    buf.try_reserve_exact(total_len)
        .map_err(|_| TunTapError::NoMemory)?;
    if need_pi {
        let pi_proto = ethertype.to_be_bytes();
        buf.try_extend_from_slice(&[0u8, 0u8, pi_proto[0], pi_proto[1]])
            .map_err(|_| TunTapError::NoMemory)?;
    }
    buf.try_extend_from_slice(payload)
        .map_err(|_| TunTapError::NoMemory)?;

    let wake_dev_id = {
        let mut reg = TUNTAP_REGISTRY.write();
        let dev = reg
            .devices
            .get_mut(&ifindex)
            .filter(|d| d.net_ns_id == ns_id && expected_gen.map_or(true, |g| d.link_gen == g))
            .ok_or(TunTapError::NotFound)?;
        if (dev.admin_flags & IFF_UP) == 0 || !dev.attached {
            return Err(TunTapError::LinkDown);
        }
        let vlan_overhead = if dev.mode == TunTapMode::Tap
            && (ethertype == crate::ethernet::ETHERTYPE_VLAN
                || (payload.len() >= crate::ethernet::ETH_HEADER_LEN
                    && u16::from_be_bytes([payload[12], payload[13]])
                        == crate::ethernet::ETHERTYPE_VLAN))
        {
            crate::ethernet::ETH_VLAN_TAG_LEN
        } else {
            0
        };
        let max_payload = match dev.mode {
            TunTapMode::Tun => dev.mtu as usize,
            TunTapMode::Tap => crate::ethernet::ETH_HEADER_LEN + vlan_overhead + dev.mtu as usize,
        };
        if payload.len() > max_payload || (!dev.no_pi != need_pi) {
            return Err(TunTapError::InvalidPacket);
        }
        if dev.rx_queue.len().saturating_add(dev.in_flight_reads) >= MAX_TUNTAP_RX_PACKETS
            || dev
                .rx_queued_bytes
                .saturating_add(dev.in_flight_bytes)
                .saturating_add(total_len)
                > MAX_TUNTAP_RX_BYTES
        {
            return Err(TunTapError::WouldBlock);
        }

        dev.rx_queue
            .try_push_back(buf)
            .map_err(|_| TunTapError::NoMemory)?;
        dev.rx_queued_bytes = dev.rx_queued_bytes.saturating_add(total_len);
        dev.tx_packets.fetch_add(1, Ordering::Relaxed);
        dev.tx_bytes
            .fetch_add(payload.len() as u64, Ordering::Relaxed);
        dev.dev_id
    };

    wake_tuntap_waiters(wake_dev_id);
    Ok(())
}

/// Pop the next queued packet for userspace `read()` on `/dev/net/tun`.
/// Truncates cleanly into `dst` if `dst.len() < packet.len()` (Linux datagram semantics).
pub fn dequeue_tuntap_rx(ns_id: u64, ifindex: u32, dst: &mut [u8]) -> Result<usize, TunTapError> {
    dequeue_tuntap_rx_with_commit(ns_id, ifindex, dst, |_| Ok::<(), ()>(())).map_err(|r| match r {
        Ok(e) => e,
        Err(()) => TunTapError::InvalidPacket,
    })
}

/// Transactional dequeue: copies the front packet into `dst` under lock, drops
/// the lock before running `commit(&dst[..copy_len])`, and restores the packet
/// to the front of the queue if `commit` fails (e.g. `EFAULT`).
pub fn dequeue_tuntap_rx_with_commit<E, F>(
    ns_id: u64,
    ifindex: u32,
    dst: &mut [u8],
    commit: F,
) -> Result<usize, Result<TunTapError, E>>
where
    F: FnOnce(&[u8]) -> Result<(), E>,
{
    let (pkt, pkt_len) = {
        let mut reg = TUNTAP_REGISTRY.write();
        let dev = reg
            .devices
            .get_mut(&ifindex)
            .filter(|d| d.net_ns_id == ns_id)
            .ok_or(Ok(TunTapError::NotFound))?;
        let Some(pkt) = dev.rx_queue.pop_front_retaining_capacity() else {
            return Err(Ok(TunTapError::WouldBlock));
        };
        let pkt_len = pkt.len();
        dev.rx_queued_bytes = dev.rx_queued_bytes.saturating_sub(pkt_len);
        dev.in_flight_reads = dev.in_flight_reads.saturating_add(1);
        dev.in_flight_bytes = dev.in_flight_bytes.saturating_add(pkt_len);
        (pkt, pkt_len)
    };
    let copy_len = pkt_len.min(dst.len());
    dst[..copy_len].copy_from_slice(&pkt.as_slice()[..copy_len]);
    if let Err(err) = commit(&dst[..copy_len]) {
        let wake_id = {
            let mut reg = TUNTAP_REGISTRY.write();
            if let Some(dev) = reg
                .devices
                .get_mut(&ifindex)
                .filter(|d| d.net_ns_id == ns_id)
            {
                dev.in_flight_reads = dev.in_flight_reads.saturating_sub(1);
                dev.in_flight_bytes = dev.in_flight_bytes.saturating_sub(pkt_len);
                let restored = dev
                    .rx_queue
                    .push_front_reserved(pkt)
                    .or_else(|p| dev.rx_queue.try_push_front(p).map_err(|(_, p)| p))
                    .is_ok();
                if restored {
                    dev.rx_queued_bytes = dev.rx_queued_bytes.saturating_add(pkt_len);
                    Some(dev.dev_id)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(dev_id) = wake_id {
            wake_tuntap_waiters(dev_id);
        }
        return Err(Err(err));
    }
    let mut reg = TUNTAP_REGISTRY.write();
    if let Some(dev) = reg
        .devices
        .get_mut(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
    {
        dev.in_flight_reads = dev.in_flight_reads.saturating_sub(1);
        dev.in_flight_bytes = dev.in_flight_bytes.saturating_sub(pkt_len);
        if dev.rx_queue.is_empty() && dev.in_flight_reads == 0 {
            dev.rx_queue.reclaim_empty_capacity();
        }
    }
    Ok(copy_len)
}

/// Return `true` iff at least one packet is queued for userspace `read()`.
pub fn tuntap_has_rx(ns_id: u64, ifindex: u32) -> bool {
    let reg = TUNTAP_REGISTRY.read();
    reg.devices
        .get(&ifindex)
        .is_some_and(|d| d.net_ns_id == ns_id && !d.rx_queue.is_empty())
}

/// Validate a userspace `write()` into a TUN/TAP device (checking link-up, attachment,
/// PI framing, and MTU), returning `(mode, no_pi, mtu, mac)` so `net::stack` can inject
/// the frame outside locks. Call [`record_tuntap_rx_accepted`] after successful injection.
pub fn prepare_tuntap_user_write(
    ns_id: u64,
    ifindex: u32,
    raw: &[u8],
) -> Result<(TunTapMode, bool, u32, EthAddr), TunTapError> {
    let raw_len = raw.len();
    let reg = TUNTAP_REGISTRY.read();
    let dev = reg
        .devices
        .get(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    if (dev.admin_flags & IFF_UP) == 0 || !dev.attached {
        return Err(TunTapError::LinkDown);
    }
    let pi_len = if dev.no_pi { 0 } else { TUN_PI_LEN };
    if raw_len <= pi_len || raw_len > MAX_TUNTAP_PACKET_BYTES {
        return Err(TunTapError::InvalidPacket);
    }
    let payload = &raw[pi_len..];
    let payload_len = payload.len();
    let vlan_overhead = if dev.mode == TunTapMode::Tap
        && payload_len >= crate::ethernet::ETH_HEADER_LEN
        && u16::from_be_bytes([payload[12], payload[13]]) == crate::ethernet::ETHERTYPE_VLAN
    {
        crate::ethernet::ETH_VLAN_TAG_LEN
    } else {
        0
    };
    let max_payload = match dev.mode {
        TunTapMode::Tun => dev.mtu as usize,
        TunTapMode::Tap => crate::ethernet::ETH_HEADER_LEN + vlan_overhead + dev.mtu as usize,
    };
    if payload_len > max_payload {
        return Err(TunTapError::InvalidPacket);
    }
    Ok((dev.mode, dev.no_pi, dev.mtu, dev.mac))
}

/// Commit RX packet/byte counters on a TUN/TAP device after userspace frame injection succeeds.
///
/// Uses `TUNTAP_REGISTRY.read()` with atomic counters (#457 `net-filter-l2l3-13`).
pub fn record_tuntap_rx_accepted(ns_id: u64, ifindex: u32, payload_len: usize) {
    let reg = TUNTAP_REGISTRY.read();
    if let Some(dev) = reg.devices.get(&ifindex).filter(|d| d.net_ns_id == ns_id) {
        dev.rx_packets.fetch_add(1, Ordering::Relaxed);
        dev.rx_bytes
            .fetch_add(payload_len as u64, Ordering::Relaxed);
    }
}

/// Update administrative flags (`IFF_UP`) on a TUN/TAP device.
pub fn set_tuntap_flags(
    ns_id: u64,
    ifindex: u32,
    new_flags: u16,
    change_mask: u16,
) -> Result<u16, TunTapError> {
    let mut reg = TUNTAP_REGISTRY.write();
    let dev = reg
        .devices
        .get_mut(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    if (change_mask & IFF_UP) != 0 {
        if (new_flags & IFF_UP) != 0 {
            dev.admin_flags |= IFF_UP;
        } else {
            dev.admin_flags &= !IFF_UP;
        }
    }
    Ok(TunTapRegistry::effective_flags(dev))
}

/// Update the MTU on a TUN/TAP device.
pub fn set_tuntap_mtu(ns_id: u64, ifindex: u32, mtu: u32) -> Result<(), TunTapError> {
    if !(MIN_ETH_MTU..=MAX_ETH_MTU).contains(&mtu) {
        return Err(TunTapError::InvalidMtu);
    }
    let mut reg = TUNTAP_REGISTRY.write();
    let dev = reg
        .devices
        .get_mut(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    dev.mtu = mtu;
    Ok(())
}

/// Assign an IPv4 address (`addr/prefix_len`) to a TUN/TAP device.
pub fn add_tuntap_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), TunTapError> {
    if addr.is_unspecified() || addr.is_loopback() || addr.is_broadcast() || addr.is_multicast() {
        return Err(TunTapError::InvalidAddress);
    }
    if prefix_len == 0 || prefix_len > 32 {
        return Err(TunTapError::InvalidPrefix);
    }
    let mut reg = TUNTAP_REGISTRY.write();
    let dev = reg
        .devices
        .get_mut(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    if dev
        .addrs
        .as_slice()
        .iter()
        .any(|a| a.addr == addr && a.prefix_len == prefix_len)
    {
        return Err(TunTapError::AddrExists);
    }
    if dev.addrs.len() >= MAX_TUNTAP_ADDRS {
        return Err(TunTapError::TableFull);
    }
    dev.addrs
        .try_push(TunTapIpv4Addr { addr, prefix_len })
        .map_err(|_| TunTapError::NoMemory)?;
    Ok(())
}

/// Remove an IPv4 address from a TUN/TAP device.
pub fn del_tuntap_ipv4(
    ns_id: u64,
    ifindex: u32,
    addr: Ipv4Addr,
    prefix_len: u8,
) -> Result<(), TunTapError> {
    {
        let mut reg = TUNTAP_REGISTRY.write();
        let dev = reg
            .devices
            .get_mut(&ifindex)
            .filter(|d| d.net_ns_id == ns_id)
            .ok_or(TunTapError::NotFound)?;
        let pos = dev
            .addrs
            .as_slice()
            .iter()
            .position(|a| a.addr == addr && (prefix_len == 0 || a.prefix_len == prefix_len))
            .ok_or(TunTapError::NotFound)?;
        dev.addrs.remove(pos);
    }
    crate::nat::nat_purge_ip(ns_id, addr);
    Ok(())
}

/// List snapshots of all TUN/TAP devices in `ns_id`.
pub fn list_tuntap_links(ns_id: u64) -> Result<Vec<TunTapLinkSnapshot>, TunTapError> {
    let reg = TUNTAP_REGISTRY.read();
    let mut out = Vec::new();
    for (_, dev) in reg.devices.iter() {
        if dev.net_ns_id == ns_id {
            out.try_reserve(1).map_err(|_| TunTapError::NoMemory)?;
            out.push(TunTapRegistry::snapshot_device(dev)?);
        }
    }
    Ok(out)
}

/// Allocation-free check whether TUN/TAP `ifindex` currently exists in `ns_id`.
#[inline]
pub fn tuntap_exists_in_ns(ns_id: u64, ifindex: u32) -> bool {
    tuntap_link_gen_in_ns(ns_id, ifindex).is_some()
}

/// Allocation-free lookup of the live monotonic link generation for TUN/TAP `ifindex` in `ns_id`.
#[inline]
pub fn tuntap_link_gen_in_ns(ns_id: u64, ifindex: u32) -> Option<u64> {
    TUNTAP_REGISTRY
        .read()
        .devices
        .get(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .map(|d| d.link_gen)
}

/// Look up a TUN/TAP snapshot in `ns_id` by `ifindex`.
pub fn lookup_tuntap_by_index(ns_id: u64, ifindex: u32) -> Result<TunTapLinkSnapshot, TunTapError> {
    let reg = TUNTAP_REGISTRY.read();
    let dev = reg
        .devices
        .get(&ifindex)
        .filter(|d| d.net_ns_id == ns_id)
        .ok_or(TunTapError::NotFound)?;
    TunTapRegistry::snapshot_device(dev)
}

/// Copy the TUN/TAP interface name for `(ns_id, ifindex)` into `out` without heap allocation.
pub fn copy_tuntap_name(ns_id: u64, ifindex: u32, out: &mut [u8; 16]) -> usize {
    let reg = TUNTAP_REGISTRY.read();
    let Some(dev) = reg.devices.get(&ifindex).filter(|d| d.net_ns_id == ns_id) else {
        return 0;
    };
    let bytes = dev.name.as_bytes();
    let n = bytes.len().min(15);
    out[..n].copy_from_slice(&bytes[..n]);
    n
}

/// Look up a TUN/TAP snapshot in `ns_id` by interface name.
pub fn lookup_tuntap_by_name(ns_id: u64, name: &str) -> Result<TunTapLinkSnapshot, TunTapError> {
    let reg = TUNTAP_REGISTRY.read();
    let dev = reg
        .devices
        .iter()
        .find_map(|(_, d)| (d.net_ns_id == ns_id && d.name.as_str() == name).then_some(d))
        .ok_or(TunTapError::NotFound)?;
    TunTapRegistry::snapshot_device(dev)
}

/// Returns `true` iff `ip` is assigned to any TUN/TAP device in `ns_id`.
pub fn is_local_tuntap_ip(ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = TUNTAP_REGISTRY.read();
    let found = reg
        .devices
        .iter()
        .any(|(_, d)| d.net_ns_id == ns_id && d.addrs.as_slice().iter().any(|a| a.addr == ip));
    found
}

/// Returns `true` iff `ip` is the directed subnet broadcast address of any
/// TUN/TAP interface address in `ns_id`.
pub fn is_local_tuntap_broadcast(ns_id: u64, ip: Ipv4Addr) -> bool {
    let reg = TUNTAP_REGISTRY.read();
    let found = reg.devices.iter().any(|(_, d)| {
        d.net_ns_id == ns_id
            && d.addrs
                .as_slice()
                .iter()
                .any(|a| crate::stack::is_directed_subnet_broadcast(a.addr, a.prefix_len, ip))
    });
    found
}

/// Return the primary IPv4 address assigned to TUN/TAP `ifindex` in `ns_id`.
pub fn tuntap_primary_ip(ns_id: u64, ifindex: u32) -> Option<Ipv4Addr> {
    let reg = TUNTAP_REGISTRY.read();
    let dev = reg.devices.get(&ifindex).filter(|d| d.net_ns_id == ns_id)?;
    dev.addrs.as_slice().first().map(|a| a.addr)
}

/// Return `(mode, mtu, mac, primary_ip)` for an UP & attached TUN/TAP egress target.
pub fn resolve_tuntap_tx(
    ns_id: u64,
    ifindex: u32,
) -> Option<(TunTapMode, u32, EthAddr, Option<Ipv4Addr>)> {
    resolve_tuntap_tx_gen(ns_id, ifindex, None)
}

/// Resolve TX metadata for TUN/TAP `ifindex` in `ns_id`, optionally verifying
/// `expected_gen` under the same `TUNTAP_REGISTRY` read guard.
pub fn resolve_tuntap_tx_gen(
    ns_id: u64,
    ifindex: u32,
    expected_gen: Option<u64>,
) -> Option<(TunTapMode, u32, EthAddr, Option<Ipv4Addr>)> {
    let reg = TUNTAP_REGISTRY.read();
    let dev = reg
        .devices
        .get(&ifindex)
        .filter(|d| d.net_ns_id == ns_id && expected_gen.map_or(true, |g| d.link_gen == g))?;
    if (dev.admin_flags & IFF_UP) == 0 || !dev.attached {
        return None;
    }
    Some((
        dev.mode,
        dev.mtu,
        dev.mac,
        dev.addrs.as_slice().first().map(|a| a.addr),
    ))
}

/// Drain all TUN/TAP devices owned by a dying namespace `ns_id`.
pub fn tuntap_drain_ns(ns_id: u64) {
    let mut removed_ids = [0u64; MAX_TUNTAP_DEVICES];
    let mut removed_ifindices = [0u32; MAX_TUNTAP_DEVICES];
    let mut len = 0usize;

    {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        {
            let mut reg = TUNTAP_REGISTRY.write();
            for (&ifindex, dev) in reg.devices.iter() {
                if dev.net_ns_id == ns_id && len < MAX_TUNTAP_DEVICES {
                    removed_ifindices[len] = ifindex;
                    removed_ids[len] = dev.dev_id;
                    len += 1;
                }
            }
            for &ifindex in &removed_ifindices[..len] {
                reg.devices.remove(&ifindex);
            }
        }

        for &ifindex in &removed_ifindices[..len] {
            crate::bridge::detach_bridge_port_in_ns_admin_locked(ns_id, ifindex);
        }
    }

    for &id in &removed_ids[..len] {
        wake_tuntap_waiters(id);
    }
}

/// Extract EtherType from a Layer-3 IP packet (IPv4 or IPv6) for `tun_pi`.
#[inline]
pub fn detect_ip_ethertype(pkt: &[u8]) -> Option<u16> {
    let version = pkt.first()? >> 4;
    match version {
        4 => Some(ETHERTYPE_IPV4),
        6 => Some(ETHERTYPE_IPV6),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuntap_lifecycle_pi_framing_and_drain() {
        let ns = 8301;
        let info = attach_or_create_tuntap(ns, "tun0", IFF_TUN).expect("create tun0");
        assert!(is_tuntap_ifindex(info.ifindex));
        assert_eq!(info.name, "tun0");
        assert_eq!(info.mode, TunTapMode::Tun);
        assert!(!info.no_pi);

        // Busy while attached.
        assert_eq!(
            attach_or_create_tuntap(ns, "tun0", IFF_TUN).unwrap_err(),
            TunTapError::Busy
        );

        // Down -> enqueue fails with LinkDown.
        assert_eq!(
            enqueue_kernel_to_tuntap(ns, info.ifindex, &[0x45; 20], ETHERTYPE_IPV4),
            Err(TunTapError::LinkDown)
        );

        // Bring UP & enqueue packet -> read includes 4-byte tun_pi header.
        set_tuntap_flags(ns, info.ifindex, IFF_UP, IFF_UP).expect("up");
        add_tuntap_ipv4(ns, info.ifindex, Ipv4Addr([10, 8, 0, 1]), 24).expect("ip");
        assert!(is_local_tuntap_ip(ns, Ipv4Addr([10, 8, 0, 1])));

        let pkt = [
            0x45u8, 0, 0, 20, 0, 0, 0, 0, 64, 1, 0, 0, 10, 8, 0, 1, 10, 8, 0, 2,
        ];
        enqueue_kernel_to_tuntap(ns, info.ifindex, &pkt, ETHERTYPE_IPV4).expect("enqueue");
        assert!(tuntap_has_rx(ns, info.ifindex));

        let mut out = [0u8; 64];
        let n = dequeue_tuntap_rx(ns, info.ifindex, &mut out).expect("dequeue");
        assert_eq!(n, TUN_PI_LEN + pkt.len());
        assert_eq!(&out[..4], &[0, 0, 0x08, 0x00]);
        assert_eq!(&out[4..n], &pkt);
        assert!(!tuntap_has_rx(ns, info.ifindex));

        // Non-persistent detach deletes the interface.
        let (deleted, _, _, _guard) = detach_tuntap(ns, info.ifindex);
        assert!(deleted);
        assert!(lookup_tuntap_by_index(ns, info.ifindex).is_err());
    }

    #[test]
    fn tuntap_ifindex_wraps_and_skips_live_entries() {
        mm::publish_heap_budgets();
        let mut reg = TunTapRegistry::new();
        reg.next_ifindex_hint = IFINDEX_TUNTAP_END - 1;
        assert_eq!(
            reg.alloc_ifindex_with(|_| false),
            Ok(IFINDEX_TUNTAP_END - 1)
        );
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(IFINDEX_TUNTAP_BASE));

        let occupied = IFINDEX_TUNTAP_BASE + 1;
        let dev = TunTapDevice {
            dev_id: 999,
            ifindex: occupied,
            link_gen: crate::alloc_virtual_link_gen(),
            net_ns_id: 904_001,
            name: AdmittedString::try_from_str(HeapClass::NetnsConfig, "tunkeep").unwrap(),
            mode: TunTapMode::Tun,
            no_pi: false,
            mac: mac_for_tuntap_ifindex(occupied),
            admin_flags: IFF_POINTOPOINT | IFF_NOARP,
            mtu: DEFAULT_ETH_MTU,
            persistent: false,
            attached: true,
            addrs: AdmittedVec::new(HeapClass::NetnsConfig),
            rx_queue: AdmittedDeque::new(HeapClass::SocketPayload),
            rx_queued_bytes: 0,
            in_flight_reads: 0,
            in_flight_bytes: 0,
            tx_packets: AtomicU64::new(0),
            tx_bytes: AtomicU64::new(0),
            rx_packets: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
        };
        reg.devices.try_insert(occupied, dev).unwrap();
        assert_eq!(
            reg.alloc_ifindex_with(|_| false),
            Ok(IFINDEX_TUNTAP_BASE + 2)
        );

        reg.devices.remove(&occupied);
        reg.next_ifindex_hint = occupied;
        assert_eq!(reg.alloc_ifindex_with(|_| false), Ok(occupied));
    }

    #[test]
    fn tuntap_persistent_detach_reattach_and_ns_drain_scoped_bridge_cleanup() {
        mm::publish_heap_budgets();
        let ns_a = 907_101;
        let ns_b = 907_102;
        let br_a = crate::bridge::create_bridge(ns_a, "brtap0").expect("create br_a");
        let br_b = crate::bridge::create_bridge(ns_b, "brtap1").expect("create br_b");
        let (v_other, _) =
            crate::veth::create_veth_pair(ns_b, "vtapb0", ns_b, "vtapb1").expect("veth b");
        crate::bridge::add_bridge_port(ns_b, br_b, v_other).expect("enslave ns_b port");

        let info =
            attach_or_create_tuntap(ns_a, "tappers0", IFF_TAP | IFF_NO_PI).expect("create tap");
        set_tuntap_persist(ns_a, info.ifindex, true).expect("set persistent");
        crate::bridge::add_bridge_port(ns_a, br_a, info.ifindex).expect("enslave tap");

        // Detaching a persistent TAP keeps the device and its bridge enslavement.
        let (deleted, _, _, _guard) = detach_tuntap(ns_a, info.ifindex);
        assert!(!deleted);
        assert!(tuntap_exists_in_ns(ns_a, info.ifindex));
        assert_eq!(
            crate::bridge::bridge_master_of(ns_a, info.ifindex),
            Some(br_a)
        );

        // Reattaching succeeds with the same ifindex.
        let reattached = attach_or_create_tuntap(ns_a, "tappers0", IFF_TAP | IFF_NO_PI)
            .expect("reattach persistent tap");
        assert_eq!(reattached.ifindex, info.ifindex);

        // Namespace drain removes persistent devices and detaches only `ns_a`'s bridge port.
        tuntap_drain_ns(ns_a);
        assert!(!tuntap_exists_in_ns(ns_a, info.ifindex));
        assert_eq!(crate::bridge::bridge_master_of(ns_a, info.ifindex), None);
        assert_eq!(crate::bridge::bridge_master_of(ns_b, v_other), Some(br_b));

        let _ = crate::bridge::delete_bridge(ns_a, br_a);
        let _ = crate::bridge::delete_bridge(ns_b, br_b);
        let _ = crate::veth::delete_veth_link(ns_b, v_other);
    }

    #[test]
    fn tuntap_record_rx_accepted_uses_read_lock_and_updates_atomic_counters() {
        mm::publish_heap_budgets();
        let ns = 908_458;
        let info = attach_or_create_tuntap(ns, "tunrl0", IFF_TUN).expect("create tunrl0");

        {
            let _read_guard = TUNTAP_REGISTRY.read();
            record_tuntap_rx_accepted(ns, info.ifindex, 128);
            record_tuntap_rx_accepted(ns, info.ifindex, 256);
            // Mismatched namespace must not affect counters.
            record_tuntap_rx_accepted(ns + 1, info.ifindex, 999);

            let snap = lookup_tuntap_by_index(ns, info.ifindex).expect("snapshot under read lock");
            assert_eq!(snap.rx_packets, 2);
            assert_eq!(snap.rx_bytes, 384);
            assert_eq!(snap.tx_packets, 0);
            assert_eq!(snap.tx_bytes, 0);
        }

        tuntap_drain_ns(ns);
    }
}
