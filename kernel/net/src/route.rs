//! Per-namespace IPv4 and IPv6 routing table & interface configuration.
//!
//! Provides bounded, longest-prefix-match (LPM) routing tables with lowest-metric
//! tie-breaking for both IPv4 and IPv6, plus Linux-compatible netmask/prefix
//! validation and interface flag constants (`IFF_*`, `RTF_*`).

use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use crate::ipv4::Ipv4Addr;
use crate::ipv6::Ipv6Addr;
use crate::stack::NetConfigSnapshot;

/// Interface index for loopback (`lo`).
pub const IFINDEX_LO: u32 = 1;
/// Interface index for primary Ethernet interface (`eth0`).
pub const IFINDEX_ETH0: u32 = 2;

/// Linux `IFF_*` interface flags (`<net/if.h>`).
pub const IFF_UP: u16 = 0x0001;
pub const IFF_BROADCAST: u16 = 0x0002;
pub const IFF_LOOPBACK: u16 = 0x0008;
pub const IFF_RUNNING: u16 = 0x0040;
pub const IFF_MULTICAST: u16 = 0x1000;

/// Linux `RTF_*` route flags (`<net/route.h>`).
pub const RTF_UP: u16 = 0x0001;
pub const RTF_GATEWAY: u16 = 0x0002;
pub const RTF_HOST: u16 = 0x0004;

/// Maximum IPv4 routes per network namespace (bounded to prevent DoS).
pub const MAX_ROUTES_V4: usize = 1024;
/// Maximum IPv6 routes per network namespace (bounded to prevent DoS).
pub const MAX_ROUTES_V6: usize = 1024;

/// Default MTU values.
pub const DEFAULT_LO_MTU: u32 = 65536;
pub const DEFAULT_ETH_MTU: u32 = 1500;
pub const MIN_LO_MTU: u32 = 68;
pub const MAX_LO_MTU: u32 = 65536;
pub const MIN_ETH_MTU: u32 = 576;
pub const MAX_ETH_MTU: u32 = 1500;

/// Errors returned by route table mutations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteError {
    InvalidPrefix,
    InvalidAddress,
    InvalidGateway,
    Exists,
    NotFound,
    TableFull,
}

/// Convert a prefix length (`0..=32`) to an IPv4 netmask.
#[inline]
pub const fn netmask_from_prefix_len(prefix_len: u8) -> Ipv4Addr {
    if prefix_len == 0 {
        return Ipv4Addr([0, 0, 0, 0]);
    }
    if prefix_len >= 32 {
        return Ipv4Addr([255, 255, 255, 255]);
    }
    let mask = u32::MAX << (32 - prefix_len as u32);
    Ipv4Addr(mask.to_be_bytes())
}

/// Validate a contiguous IPv4 netmask and return its prefix length (`0..=32`).
/// Non-contiguous masks (e.g., `255.0.255.0`) return `None`.
#[inline]
pub const fn prefix_len_from_netmask(mask: Ipv4Addr) -> Option<u8> {
    let raw = u32::from_be_bytes(mask.0);
    let ones = raw.leading_ones() as u8;
    let reconstructed = if ones == 0 {
        0u32
    } else if ones >= 32 {
        u32::MAX
    } else {
        u32::MAX << (32 - ones as u32)
    };
    if raw == reconstructed {
        Some(ones)
    } else {
        None
    }
}

/// Mask an IPv4 address to its `prefix_len`-bit network prefix (`0..=32`).
#[inline]
pub const fn mask_v4_prefix(addr: Ipv4Addr, prefix_len: u8) -> Ipv4Addr {
    let mask = u32::from_be_bytes(netmask_from_prefix_len(prefix_len).0);
    let raw = u32::from_be_bytes(addr.0);
    Ipv4Addr((raw & mask).to_be_bytes())
}

/// One IPv4 route entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv4RouteEntry {
    pub dst: Ipv4Addr,
    pub prefix_len: u8,
    pub gateway: Option<Ipv4Addr>,
    pub ifindex: u32,
    pub metric: u32,
    pub flags: u16,
}

impl Ipv4RouteEntry {
    #[inline]
    pub fn matches(&self, target: Ipv4Addr) -> bool {
        mask_v4_prefix(target, self.prefix_len) == self.dst
    }
}

/// One IPv6 route entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv6RouteEntry {
    pub dst: Ipv6Addr,
    pub prefix_len: u8,
    pub gateway: Option<Ipv6Addr>,
    pub ifindex: u32,
    pub metric: u32,
    pub flags: u16,
}

impl Ipv6RouteEntry {
    #[inline]
    pub fn matches(&self, target: Ipv6Addr) -> bool {
        target.matches_prefix(self.dst, self.prefix_len)
    }
}

/// Result of an IPv4 longest-prefix-match route lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteLookupV4 {
    Local,
    OnLink { ifindex: u32 },
    Gateway { gw: Ipv4Addr, ifindex: u32 },
    Unreachable,
}

/// Result of an IPv6 longest-prefix-match route lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteLookupV6 {
    Local,
    OnLink { ifindex: u32 },
    Gateway { gw: Ipv6Addr, ifindex: u32 },
    Unreachable,
}

/// Per-namespace bounded IPv4 + IPv6 routing table.
#[derive(Debug, Clone)]
pub struct RouteTable {
    v4: Vec<Ipv4RouteEntry>,
    v6: Vec<Ipv6RouteEntry>,
    /// Auto-installed connected IPv4 subnet route on `IFINDEX_ETH0` (if any),
    /// tracked explicitly so `sync_connected_and_default` replaces only the
    /// previous address-derived route and never deletes user-added metric-0
    /// routes on `eth0`.
    auto_connected_v4: Option<(Ipv4Addr, u8)>,
    /// Auto-installed default IPv4 gateway on `IFINDEX_ETH0` (if any).
    auto_default_gw_v4: Option<Ipv4Addr>,
}

impl RouteTable {
    /// Create a loopback-only routing table (`127.0.0.0/8 -> lo`, `::1/128 -> lo`).
    /// Used by freshly created child `NetNamespace` instances before any NIC is attached.
    pub fn new_loopback_only() -> Self {
        let mut t = Self {
            v4: Vec::new(),
            v6: Vec::new(),
            auto_connected_v4: None,
            auto_default_gw_v4: None,
        };
        let _ = t.add_v4(Ipv4RouteEntry {
            dst: Ipv4Addr([127, 0, 0, 0]),
            prefix_len: 8,
            gateway: None,
            ifindex: IFINDEX_LO,
            metric: 0,
            flags: RTF_UP,
        });
        let _ = t.add_v6(Ipv6RouteEntry {
            dst: Ipv6Addr::LOOPBACK,
            prefix_len: 128,
            gateway: None,
            ifindex: IFINDEX_LO,
            metric: 0,
            flags: RTF_UP | RTF_HOST,
        });
        t
    }

    /// Create a default routing table for a configured namespace snapshot
    /// (`lo` + connected IPv4 subnet + default gateway + `::1/128` + `fe80::/64`).
    pub fn default_for_config(cfg: &NetConfigSnapshot) -> Self {
        let mut t = Self::new_loopback_only();
        t.sync_connected_and_default(cfg);
        t
    }

    /// Synchronize the connected `eth0` subnet route, default IPv4 gateway route,
    /// and link-local `fe80::/64` IPv6 route with `cfg`.
    /// Preserves any user-added custom routes (including explicit metric-0 routes
    /// on `IFINDEX_ETH0`) by replacing only routes that this method itself
    /// inserted from the previous address configuration.
    pub fn sync_connected_and_default(&mut self, cfg: &NetConfigSnapshot) {
        let _ = self.try_sync_connected_and_default(cfg);
    }

    /// Fallible version of [`Self::sync_connected_and_default`] that verifies
    /// table capacity and reserves backing storage BEFORE mutating any route,
    /// returning `Err(RouteError::TableFull)` with the table unchanged if the
    /// required connected/default routes cannot fit.
    pub fn try_sync_connected_and_default(
        &mut self,
        cfg: &NetConfigSnapshot,
    ) -> Result<(), RouteError> {
        if cfg.subnet_prefix_len == 0 || cfg.subnet_prefix_len > 32 {
            return Err(RouteError::InvalidPrefix);
        }

        let is_prev_auto_connected = |r: &Ipv4RouteEntry| {
            self.auto_connected_v4
                .is_some_and(|(prev_net, prev_prefix)| {
                    r.ifindex == IFINDEX_ETH0
                        && r.gateway.is_none()
                        && r.metric == 0
                        && r.dst == prev_net
                        && r.prefix_len == prev_prefix
                })
        };
        let is_prev_auto_default = |r: &Ipv4RouteEntry| {
            self.auto_default_gw_v4.is_some_and(|prev_gw| {
                r.ifindex == IFINDEX_ETH0
                    && r.prefix_len == 0
                    && r.dst == Ipv4Addr::UNSPECIFIED
                    && r.gateway == Some(prev_gw)
                    && r.metric == 100
            })
        };

        let subnet = mask_v4_prefix(cfg.our_ip, cfg.subnet_prefix_len);
        let connected = Ipv4RouteEntry {
            dst: subnet,
            prefix_len: cfg.subnet_prefix_len,
            gateway: None,
            ifindex: IFINDEX_ETH0,
            metric: 0,
            flags: RTF_UP,
        };
        let default_rt = (!cfg.gateway_ip.is_unspecified()).then_some(Ipv4RouteEntry {
            dst: Ipv4Addr::UNSPECIFIED,
            prefix_len: 0,
            gateway: Some(cfg.gateway_ip),
            ifindex: IFINDEX_ETH0,
            metric: 100,
            flags: RTF_UP | RTF_GATEWAY,
        });

        let mut removed = 0usize;
        let mut connected_already_present = false;
        let mut default_already_present = false;
        for r in &self.v4 {
            if is_prev_auto_connected(r) || is_prev_auto_default(r) {
                removed += 1;
                continue;
            }
            if r.dst == connected.dst
                && r.prefix_len == connected.prefix_len
                && r.gateway == connected.gateway
                && r.metric == connected.metric
                && r.ifindex == connected.ifindex
            {
                connected_already_present = true;
            }
            if let Some(ref def) = default_rt {
                if r.dst == def.dst
                    && r.prefix_len == def.prefix_len
                    && r.gateway == def.gateway
                    && r.metric == def.metric
                    && r.ifindex == def.ifindex
                {
                    default_already_present = true;
                }
            }
        }

        let needed = usize::from(!connected_already_present)
            + usize::from(default_rt.is_some() && !default_already_present);
        let after_remove = self.v4.len().saturating_sub(removed);
        if after_remove.saturating_add(needed) > MAX_ROUTES_V4 {
            return Err(RouteError::TableFull);
        }
        if needed > 0 {
            self.v4
                .try_reserve(needed)
                .map_err(|_| RouteError::TableFull)?;
        }

        // Capacity is guaranteed from here on: remove only previously auto-installed
        // routes, then insert and mark ONLY routes actually inserted by this call.
        if let Some((prev_net, prev_prefix)) = self.auto_connected_v4.take() {
            self.v4.retain(|r| {
                !(r.ifindex == IFINDEX_ETH0
                    && r.gateway.is_none()
                    && r.metric == 0
                    && r.dst == prev_net
                    && r.prefix_len == prev_prefix)
            });
        }
        if let Some(prev_gw) = self.auto_default_gw_v4.take() {
            self.v4.retain(|r| {
                !(r.ifindex == IFINDEX_ETH0
                    && r.prefix_len == 0
                    && r.dst == Ipv4Addr::UNSPECIFIED
                    && r.gateway == Some(prev_gw)
                    && r.metric == 100)
            });
        }

        if !connected_already_present && self.add_v4(connected).is_ok() {
            self.auto_connected_v4 = Some((subnet, cfg.subnet_prefix_len));
        }
        if let Some(def) = default_rt {
            if !default_already_present && self.add_v4(def).is_ok() {
                self.auto_default_gw_v4 = Some(cfg.gateway_ip);
            }
        }

        // Ensure IPv6 link-local `fe80::/64` route on eth0 is present.
        let has_ll = self.v6.iter().any(|r| {
            r.dst == Ipv6Addr::LINK_LOCAL_PREFIX && r.prefix_len == 64 && r.ifindex == IFINDEX_ETH0
        });
        if !has_ll {
            let _ = self.add_v6(Ipv6RouteEntry {
                dst: Ipv6Addr::LINK_LOCAL_PREFIX,
                prefix_len: 64,
                gateway: None,
                ifindex: IFINDEX_ETH0,
                metric: 256,
                flags: RTF_UP,
            });
        }
        Ok(())
    }

    /// Add an IPv4 route with strict validation and duplicate/capacity checks.
    pub fn add_v4(&mut self, mut entry: Ipv4RouteEntry) -> Result<(), RouteError> {
        if entry.prefix_len > 32 {
            return Err(RouteError::InvalidPrefix);
        }
        entry.dst = mask_v4_prefix(entry.dst, entry.prefix_len);
        if let Some(gw) = entry.gateway {
            if gw.is_unspecified() || gw.is_broadcast() || gw.is_multicast() || gw.is_loopback() {
                return Err(RouteError::InvalidGateway);
            }
            entry.flags |= RTF_GATEWAY;
        } else {
            entry.flags &= !RTF_GATEWAY;
        }
        entry.flags |= RTF_UP;
        if entry.prefix_len == 32 {
            entry.flags |= RTF_HOST;
        }
        if self.v4.iter().any(|r| {
            r.dst == entry.dst
                && r.prefix_len == entry.prefix_len
                && r.gateway == entry.gateway
                && r.metric == entry.metric
                && r.ifindex == entry.ifindex
        }) {
            return Err(RouteError::Exists);
        }
        if self.v4.len() >= MAX_ROUTES_V4 {
            return Err(RouteError::TableFull);
        }
        self.v4.try_reserve(1).map_err(|_| RouteError::TableFull)?;
        self.v4.push(entry);
        Ok(())
    }

    /// Remove all IPv4 and IPv6 routes referencing `ifindex` (used when a `veth`
    /// endpoint is deleted or moved to another network namespace).
    pub fn remove_routes_for_ifindex(&mut self, ifindex: u32) {
        self.v4.retain(|r| r.ifindex != ifindex);
        self.v6.retain(|r| r.ifindex != ifindex);
        if ifindex == IFINDEX_ETH0 {
            self.auto_connected_v4 = None;
            self.auto_default_gw_v4 = None;
        }
    }

    /// Allocation-free removal of only the auto-installed default IPv4 gateway
    /// on `IFINDEX_ETH0` (used during MAC rebinding when a child namespace's
    /// primary physical NIC changes without altering its subnet).
    pub fn clear_auto_default_gateway_v4(&mut self) {
        if let Some(prev_gw) = self.auto_default_gw_v4.take() {
            self.v4.retain(|r| {
                !(r.ifindex == IFINDEX_ETH0
                    && r.prefix_len == 0
                    && r.dst == Ipv4Addr::UNSPECIFIED
                    && r.gateway == Some(prev_gw)
                    && r.metric == 100)
            });
        }
    }

    /// Return a fallible heap-accounted snapshot of all IPv4 routes.
    pub fn try_list_v4(&self) -> Result<mm::AdmittedVec<Ipv4RouteEntry>, RouteError> {
        let mut out = mm::AdmittedVec::new(mm::HeapClass::NetnsConfig);
        out.try_reserve(self.v4.len())
            .map_err(|_| RouteError::TableFull)?;
        for &entry in &self.v4 {
            out.try_push(entry).map_err(|_| RouteError::TableFull)?;
        }
        Ok(out)
    }

    /// Return a fallible heap-accounted snapshot of IPv4 routes excluding `excluded_ifindex`.
    pub fn try_list_v4_excluding_ifindex(
        &self,
        excluded_ifindex: u32,
    ) -> Result<mm::AdmittedVec<Ipv4RouteEntry>, RouteError> {
        let count = self
            .v4
            .iter()
            .filter(|r| r.ifindex != excluded_ifindex)
            .count();
        let mut out = mm::AdmittedVec::new(mm::HeapClass::NetnsConfig);
        out.try_reserve(count).map_err(|_| RouteError::TableFull)?;
        for &entry in &self.v4 {
            if entry.ifindex != excluded_ifindex {
                out.try_push(entry).map_err(|_| RouteError::TableFull)?;
            }
        }
        Ok(out)
    }

    /// Delete a matching IPv4 route (`gateway == None` matches any gateway for `(dst, prefix_len)`).
    pub fn del_v4(
        &mut self,
        dst: Ipv4Addr,
        prefix_len: u8,
        gateway: Option<Ipv4Addr>,
    ) -> Result<(), RouteError> {
        self.del_v4_scoped(dst, prefix_len, gateway, None)
    }

    /// Delete a matching IPv4 route optionally restricted to `ifindex`.
    pub fn del_v4_scoped(
        &mut self,
        dst: Ipv4Addr,
        prefix_len: u8,
        gateway: Option<Ipv4Addr>,
        ifindex: Option<u32>,
    ) -> Result<(), RouteError> {
        self.del_v4_filtered(dst, prefix_len, gateway, ifindex, None, false)
    }

    /// Delete an IPv4 route optionally restricted to `ifindex`, excluding
    /// retained `IFINDEX_ETH0` routes while no physical NIC is owned by this
    /// namespace (matching `lookup_v4_excluding_eth0` and
    /// `try_list_v4_excluding_eth0`).
    pub fn del_v4_scoped_excluding_eth0(
        &mut self,
        dst: Ipv4Addr,
        prefix_len: u8,
        gateway: Option<Ipv4Addr>,
        ifindex: Option<u32>,
    ) -> Result<(), RouteError> {
        self.del_v4_filtered(dst, prefix_len, gateway, ifindex, None, true)
    }

    /// Delete the first visible route matching the prefix and all supplied filters.
    /// A missing metric preserves the insertion-order behavior of scoped deletes.
    pub fn del_v4_filtered(
        &mut self,
        dst: Ipv4Addr,
        prefix_len: u8,
        gateway: Option<Ipv4Addr>,
        ifindex: Option<u32>,
        metric: Option<u32>,
        exclude_eth0: bool,
    ) -> Result<(), RouteError> {
        if prefix_len > 32 {
            return Err(RouteError::InvalidPrefix);
        }
        if exclude_eth0 && ifindex == Some(IFINDEX_ETH0) {
            return Err(RouteError::NotFound);
        }
        let masked = mask_v4_prefix(dst, prefix_len);
        let pos = self.v4.iter().position(|r| {
            (!exclude_eth0 || r.ifindex != IFINDEX_ETH0)
                && r.dst == masked
                && r.prefix_len == prefix_len
                && gateway.map_or(true, |g| r.gateway == Some(g))
                && ifindex.map_or(true, |idx| r.ifindex == idx)
                && metric.is_none_or(|m| r.metric == m)
        });
        match pos {
            Some(idx) => {
                let removed = self.v4.remove(idx);
                if removed.ifindex == IFINDEX_ETH0 {
                    if self.auto_connected_v4 == Some((removed.dst, removed.prefix_len))
                        && removed.gateway.is_none()
                        && removed.metric == 0
                    {
                        self.auto_connected_v4 = None;
                    }
                    if removed.prefix_len == 0
                        && removed.dst == Ipv4Addr::UNSPECIFIED
                        && removed.metric == 100
                        && self.auto_default_gw_v4.is_some()
                        && removed.gateway == self.auto_default_gw_v4
                    {
                        self.auto_default_gw_v4 = None;
                    }
                }
                Ok(())
            }
            None => Err(RouteError::NotFound),
        }
    }

    /// Longest-prefix-match IPv4 route lookup with lowest-metric tie-breaking.
    pub fn lookup_v4(&self, dst: Ipv4Addr, our_ip: Option<Ipv4Addr>) -> RouteLookupV4 {
        self.lookup_v4_filtered(dst, our_ip, None)
    }

    /// Longest-prefix-match IPv4 route lookup excluding any route on `excluded_ifindex`.
    pub fn lookup_v4_excluding_ifindex(
        &self,
        dst: Ipv4Addr,
        our_ip: Option<Ipv4Addr>,
        excluded_ifindex: u32,
    ) -> RouteLookupV4 {
        self.lookup_v4_filtered(dst, our_ip, Some(excluded_ifindex))
    }

    fn lookup_v4_filtered(
        &self,
        dst: Ipv4Addr,
        our_ip: Option<Ipv4Addr>,
        excluded_ifindex: Option<u32>,
    ) -> RouteLookupV4 {
        if dst.is_unspecified() || dst.is_broadcast() || dst.is_multicast() {
            return RouteLookupV4::Unreachable;
        }
        if dst.is_loopback() || our_ip == Some(dst) {
            return RouteLookupV4::Local;
        }

        let mut best: Option<&Ipv4RouteEntry> = None;
        for route in &self.v4 {
            if (route.flags & RTF_UP) == 0
                || excluded_ifindex == Some(route.ifindex)
                || !route.matches(dst)
            {
                continue;
            }
            let replace = match best {
                None => true,
                Some(cur) => {
                    route.prefix_len > cur.prefix_len
                        || (route.prefix_len == cur.prefix_len && route.metric < cur.metric)
                }
            };
            if replace {
                best = Some(route);
            }
        }

        match best {
            None => RouteLookupV4::Unreachable,
            Some(r) if r.ifindex == IFINDEX_LO => RouteLookupV4::Local,
            Some(r) => match r.gateway {
                Some(gw) => RouteLookupV4::Gateway {
                    gw,
                    ifindex: r.ifindex,
                },
                None => RouteLookupV4::OnLink { ifindex: r.ifindex },
            },
        }
    }

    /// Add an IPv6 route with strict validation and duplicate/capacity checks.
    pub fn add_v6(&mut self, mut entry: Ipv6RouteEntry) -> Result<(), RouteError> {
        if entry.prefix_len > 128 {
            return Err(RouteError::InvalidPrefix);
        }
        entry.dst = entry.dst.mask_prefix(entry.prefix_len);
        if let Some(gw) = entry.gateway {
            if gw.is_unspecified() || gw.is_multicast() || gw.is_loopback() {
                return Err(RouteError::InvalidGateway);
            }
            entry.flags |= RTF_GATEWAY;
        } else {
            entry.flags &= !RTF_GATEWAY;
        }
        entry.flags |= RTF_UP;
        if entry.prefix_len == 128 {
            entry.flags |= RTF_HOST;
        }
        if self.v6.iter().any(|r| {
            r.dst == entry.dst
                && r.prefix_len == entry.prefix_len
                && r.gateway == entry.gateway
                && r.metric == entry.metric
                && r.ifindex == entry.ifindex
        }) {
            return Err(RouteError::Exists);
        }
        if self.v6.len() >= MAX_ROUTES_V6 {
            return Err(RouteError::TableFull);
        }
        self.v6.try_reserve(1).map_err(|_| RouteError::TableFull)?;
        self.v6.push(entry);
        Ok(())
    }

    /// Delete a matching IPv6 route.
    pub fn del_v6(
        &mut self,
        dst: Ipv6Addr,
        prefix_len: u8,
        gateway: Option<Ipv6Addr>,
    ) -> Result<(), RouteError> {
        if prefix_len > 128 {
            return Err(RouteError::InvalidPrefix);
        }
        let masked = dst.mask_prefix(prefix_len);
        let pos = self.v6.iter().position(|r| {
            r.dst == masked
                && r.prefix_len == prefix_len
                && gateway.map_or(true, |g| r.gateway == Some(g))
        });
        match pos {
            Some(idx) => {
                self.v6.remove(idx);
                Ok(())
            }
            None => Err(RouteError::NotFound),
        }
    }

    /// Longest-prefix-match IPv6 route lookup with lowest-metric tie-breaking.
    pub fn lookup_v6(
        &self,
        dst: Ipv6Addr,
        our_global: Option<Ipv6Addr>,
        our_link_local: Option<Ipv6Addr>,
    ) -> RouteLookupV6 {
        if dst.is_unspecified() {
            return RouteLookupV6::Unreachable;
        }
        if dst.is_loopback() || our_global == Some(dst) || our_link_local == Some(dst) {
            return RouteLookupV6::Local;
        }

        let mut best: Option<&Ipv6RouteEntry> = None;
        for route in &self.v6 {
            if (route.flags & RTF_UP) == 0 || !route.matches(dst) {
                continue;
            }
            let replace = match best {
                None => true,
                Some(cur) => {
                    route.prefix_len > cur.prefix_len
                        || (route.prefix_len == cur.prefix_len && route.metric < cur.metric)
                }
            };
            if replace {
                best = Some(route);
            }
        }

        match best {
            None => RouteLookupV6::Unreachable,
            Some(r) if r.ifindex == IFINDEX_LO => RouteLookupV6::Local,
            Some(r) => match r.gateway {
                Some(gw) => RouteLookupV6::Gateway {
                    gw,
                    ifindex: r.ifindex,
                },
                None => RouteLookupV6::OnLink { ifindex: r.ifindex },
            },
        }
    }

    pub fn routes_v4(&self) -> &[Ipv4RouteEntry] {
        &self.v4
    }

    pub fn routes_v6(&self) -> &[Ipv6RouteEntry] {
        &self.v6
    }
}

// ============================================================================
// Lockless Generation-Stamped RCU/Seqlock FIB Snapshot (`FibRcuTable`)
// ============================================================================

/// Maximum bounded seqlock retries before a reader falls back to the writer lock.
const FIB_SEQLOCK_MAX_RETRIES: usize = 16;

struct AtomicFibV4Slot {
    /// `[0..32]` dst IPv4 (be u32), `[32..40]` prefix_len, `[40]` has_gw, `[48..64]` flags.
    w0: AtomicU64,
    /// `[0..32]` gateway IPv4 (be u32), `[32..64]` ifindex.
    w1: AtomicU64,
    /// `[0..32]` metric.
    w2: AtomicU64,
}

impl AtomicFibV4Slot {
    const fn zeroed() -> Self {
        Self {
            w0: AtomicU64::new(0),
            w1: AtomicU64::new(0),
            w2: AtomicU64::new(0),
        }
    }

    #[inline]
    fn store(&self, e: Ipv4RouteEntry) {
        let dst_u32 = u32::from_be_bytes(e.dst.0) as u64;
        let (has_gw, gw_u32) = match e.gateway {
            Some(g) => (1u64, u32::from_be_bytes(g.0) as u64),
            None => (0u64, 0u64),
        };
        let w0 =
            dst_u32 | ((e.prefix_len as u64) << 32) | (has_gw << 40) | ((e.flags as u64) << 48);
        let w1 = gw_u32 | ((e.ifindex as u64) << 32);
        self.w0.store(w0, Ordering::Relaxed);
        self.w1.store(w1, Ordering::Relaxed);
        self.w2.store(e.metric as u64, Ordering::Relaxed);
    }

    #[inline]
    fn load(&self) -> Ipv4RouteEntry {
        let w0 = self.w0.load(Ordering::Relaxed);
        let w1 = self.w1.load(Ordering::Relaxed);
        let w2 = self.w2.load(Ordering::Relaxed);
        let dst = Ipv4Addr((w0 as u32).to_be_bytes());
        let prefix_len = ((w0 >> 32) & 0xff) as u8;
        let has_gw = ((w0 >> 40) & 1) != 0;
        let flags = ((w0 >> 48) & 0xffff) as u16;
        let gateway = if has_gw {
            Some(Ipv4Addr((w1 as u32).to_be_bytes()))
        } else {
            None
        };
        let ifindex = (w1 >> 32) as u32;
        let metric = w2 as u32;
        Ipv4RouteEntry {
            dst,
            prefix_len,
            gateway,
            ifindex,
            metric,
            flags,
        }
    }
}

struct AtomicFibV6Slot {
    dst_hi: AtomicU64,
    dst_lo: AtomicU64,
    gw_hi: AtomicU64,
    gw_lo: AtomicU64,
    /// `[0..8]` prefix_len, `[8]` has_gw, `[16..32]` flags, `[32..64]` ifindex.
    meta: AtomicU64,
    metric: AtomicU64,
}

impl AtomicFibV6Slot {
    const fn zeroed() -> Self {
        Self {
            dst_hi: AtomicU64::new(0),
            dst_lo: AtomicU64::new(0),
            gw_hi: AtomicU64::new(0),
            gw_lo: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            metric: AtomicU64::new(0),
        }
    }

    #[inline]
    fn store(&self, e: Ipv6RouteEntry) {
        let dst_hi = u64::from_be_bytes([
            e.dst.0[0], e.dst.0[1], e.dst.0[2], e.dst.0[3], e.dst.0[4], e.dst.0[5], e.dst.0[6],
            e.dst.0[7],
        ]);
        let dst_lo = u64::from_be_bytes([
            e.dst.0[8],
            e.dst.0[9],
            e.dst.0[10],
            e.dst.0[11],
            e.dst.0[12],
            e.dst.0[13],
            e.dst.0[14],
            e.dst.0[15],
        ]);
        let (has_gw, gw_hi, gw_lo) = match e.gateway {
            Some(g) => (
                1u64,
                u64::from_be_bytes([
                    g.0[0], g.0[1], g.0[2], g.0[3], g.0[4], g.0[5], g.0[6], g.0[7],
                ]),
                u64::from_be_bytes([
                    g.0[8], g.0[9], g.0[10], g.0[11], g.0[12], g.0[13], g.0[14], g.0[15],
                ]),
            ),
            None => (0u64, 0u64, 0u64),
        };
        let meta = (e.prefix_len as u64)
            | (has_gw << 8)
            | ((e.flags as u64) << 16)
            | ((e.ifindex as u64) << 32);
        self.dst_hi.store(dst_hi, Ordering::Relaxed);
        self.dst_lo.store(dst_lo, Ordering::Relaxed);
        self.gw_hi.store(gw_hi, Ordering::Relaxed);
        self.gw_lo.store(gw_lo, Ordering::Relaxed);
        self.meta.store(meta, Ordering::Relaxed);
        self.metric.store(e.metric as u64, Ordering::Relaxed);
    }

    #[inline]
    fn load(&self) -> Ipv6RouteEntry {
        let dst_hi = self.dst_hi.load(Ordering::Relaxed).to_be_bytes();
        let dst_lo = self.dst_lo.load(Ordering::Relaxed).to_be_bytes();
        let mut dst = [0u8; 16];
        dst[..8].copy_from_slice(&dst_hi);
        dst[8..].copy_from_slice(&dst_lo);

        let meta = self.meta.load(Ordering::Relaxed);
        let prefix_len = (meta & 0xff) as u8;
        let has_gw = ((meta >> 8) & 1) != 0;
        let flags = ((meta >> 16) & 0xffff) as u16;
        let ifindex = (meta >> 32) as u32;
        let gateway = if has_gw {
            let gw_hi = self.gw_hi.load(Ordering::Relaxed).to_be_bytes();
            let gw_lo = self.gw_lo.load(Ordering::Relaxed).to_be_bytes();
            let mut gw = [0u8; 16];
            gw[..8].copy_from_slice(&gw_hi);
            gw[8..].copy_from_slice(&gw_lo);
            Some(Ipv6Addr(gw))
        } else {
            None
        };
        let metric = self.metric.load(Ordering::Relaxed) as u32;
        Ipv6RouteEntry {
            dst: Ipv6Addr(dst),
            prefix_len,
            gateway,
            ifindex,
            metric,
            flags,
        }
    }
}

/// Writer-side scratch for [`FibRcuTable::publish`] kept inside `publish_lock`
/// (in `.bss`) so publishing 1,024 IPv4/IPv6 routes puts zero arrays on the
/// kernel stack.
struct FibRcuPublishScratch {
    v4_order: [u16; MAX_ROUTES_V4],
    v6_order: [u16; MAX_ROUTES_V6],
}

impl FibRcuPublishScratch {
    const fn zeroed() -> Self {
        Self {
            v4_order: [0u16; MAX_ROUTES_V4],
            v6_order: [0u16; MAX_ROUTES_V6],
        }
    }
}

/// Collect live routes and sort only their indices in the writer's scratch.
/// The original index makes the order total, preserving first-inserted ties
/// even though the in-place heapsort is unstable. Iterative sifting bounds
/// work to O(n log n) without recursion or a temporary buffer.
#[inline(always)]
fn build_fib_order<T, const N: usize>(
    routes: &[T],
    order: &mut [u16; N],
    mut fields: impl FnMut(&T) -> (u16, u8, u32),
) -> usize {
    const { assert!(N <= u16::MAX as usize + 1) };
    let mut len = 0;
    for (i, route) in routes.iter().take(N).enumerate() {
        if fields(route).0 & RTF_UP != 0 {
            order[len] = i as u16;
            len += 1;
        }
    }

    let order = &mut order[..len];
    let mut key = |i: u16| {
        let (_, prefix, metric) = fields(&routes[i as usize]);
        (core::cmp::Reverse(prefix), metric, i)
    };

    // One forward pass also handles a leading loopback route followed
    // by longer prefixes in metric order, with at most len - 1 swaps.
    let mut changed = false;
    for i in 1..len {
        if key(order[i - 1]) > key(order[i]) {
            order.swap(i - 1, i);
            changed = true;
        }
    }
    if !changed || order.is_sorted_by(|&a, &b| key(a) <= key(b)) {
        return len;
    }

    // Heapify from the last parent to the root. Once built, each pass
    // moves the least preferred route to the end and repairs the root.
    let mut start = len / 2;
    let mut end = len;
    while end > 1 {
        if start > 0 {
            start -= 1;
        } else {
            end -= 1;
            order.swap(0, end);
        }
        let mut root = start;
        while root < end / 2 {
            let mut child = 2 * root + 1;
            if child + 1 < end && key(order[child]) < key(order[child + 1]) {
                child += 1;
            }
            if key(order[root]) >= key(order[child]) {
                break;
            }
            order.swap(root, child);
            root = child;
        }
    }
    len
}

/// Lockless, zero-allocation, seqlock-stamped FIB lookup table for IPv4 & IPv6.
///
/// Writers (serialized by the owning `Mutex<RouteTable>`) call [`Self::publish`]
/// after mutating the routing table; entries are pre-sorted by
/// `(prefix_len DESC, metric ASC, insertion index ASC)` so the reader's
/// first matching prefix is immediately the LPM winner.
///
/// Readers execute [`Self::try_lookup_v4`] / [`Self::try_lookup_v6`] with zero
/// locks, zero atomic writes, zero heap allocations, and zero `unsafe`.
pub struct FibRcuTable {
    /// Generation sequence: `0` = unpublished, odd = writer active,
    /// even `>= 2` = published and consistent.
    seq: AtomicU64,
    /// Serializes concurrent `publish(&self, ..)` writers and owns sort scratch.
    publish_lock: spin::Mutex<FibRcuPublishScratch>,
    v4_len: AtomicUsize,
    v6_len: AtomicUsize,
    v4: [AtomicFibV4Slot; MAX_ROUTES_V4],
    v6: [AtomicFibV6Slot; MAX_ROUTES_V6],
}

impl FibRcuTable {
    /// Create a new unpublished lockless FIB snapshot.
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            publish_lock: spin::Mutex::new(FibRcuPublishScratch::zeroed()),
            v4_len: AtomicUsize::new(0),
            v6_len: AtomicUsize::new(0),
            v4: [const { AtomicFibV4Slot::zeroed() }; MAX_ROUTES_V4],
            v6: [const { AtomicFibV6Slot::zeroed() }; MAX_ROUTES_V6],
        }
    }

    /// Current generation counter (`0` until first [`Self::publish`]).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Publish a fresh pre-sorted snapshot of `table`.
    ///
    /// Serializes concurrent writers via `publish_lock`; readers remain lockless.
    pub fn publish(&self, table: &RouteTable) {
        let mut scratch = self.publish_lock.lock();
        let v4_out = build_fib_order(&table.v4, &mut scratch.v4_order, |r| {
            (r.flags, r.prefix_len, r.metric)
        });
        let v6_out = build_fib_order(&table.v6, &mut scratch.v6_order, |r| {
            (r.flags, r.prefix_len, r.metric)
        });

        // Begin seqlock write section (seq becomes odd).
        let cur = self.seq.load(Ordering::Relaxed);
        let odd = cur.wrapping_add(1) | 1;
        self.seq.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);

        for (dst_idx, &src_idx) in scratch.v4_order.iter().take(v4_out).enumerate() {
            self.v4[dst_idx].store(table.v4[src_idx as usize]);
        }
        self.v4_len.store(v4_out, Ordering::Relaxed);

        for (dst_idx, &src_idx) in scratch.v6_order.iter().take(v6_out).enumerate() {
            self.v6[dst_idx].store(table.v6[src_idx as usize]);
        }
        self.v6_len.store(v6_out, Ordering::Relaxed);

        // End seqlock write section (seq becomes even >= 2).
        fence(Ordering::Release);
        self.seq.store(odd.wrapping_add(1), Ordering::Release);
    }

    /// Lockless IPv4 longest-prefix-match lookup.
    ///
    /// Returns `Some(result)` on a consistent snapshot read, or `None` if the
    /// table has not been published yet or a writer stayed active across
    /// [`FIB_SEQLOCK_MAX_RETRIES`] retries (caller falls back to `Mutex<RouteTable>`).
    pub fn try_lookup_v4(&self, dst: Ipv4Addr, our_ip: Option<Ipv4Addr>) -> Option<RouteLookupV4> {
        if dst.is_unspecified() || dst.is_broadcast() || dst.is_multicast() {
            return Some(RouteLookupV4::Unreachable);
        }
        if dst.is_loopback() || our_ip == Some(dst) {
            return Some(RouteLookupV4::Local);
        }
        for _ in 0..FIB_SEQLOCK_MAX_RETRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let len = self.v4_len.load(Ordering::Relaxed).min(MAX_ROUTES_V4);
            let mut result = RouteLookupV4::Unreachable;
            for slot in &self.v4[..len] {
                let entry = slot.load();
                if entry.prefix_len <= 32 && (entry.flags & RTF_UP) != 0 && entry.matches(dst) {
                    result = if entry.ifindex == IFINDEX_LO {
                        RouteLookupV4::Local
                    } else if let Some(gw) = entry.gateway {
                        RouteLookupV4::Gateway {
                            gw,
                            ifindex: entry.ifindex,
                        }
                    } else {
                        RouteLookupV4::OnLink {
                            ifindex: entry.ifindex,
                        }
                    };
                    break;
                }
            }
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return Some(result);
            }
            core::hint::spin_loop();
        }
        None
    }

    /// Lockless IPv6 longest-prefix-match lookup.
    pub fn try_lookup_v6(
        &self,
        dst: Ipv6Addr,
        our_global: Option<Ipv6Addr>,
        our_link_local: Option<Ipv6Addr>,
    ) -> Option<RouteLookupV6> {
        if dst.is_unspecified() {
            return Some(RouteLookupV6::Unreachable);
        }
        if dst.is_loopback() || our_global == Some(dst) || our_link_local == Some(dst) {
            return Some(RouteLookupV6::Local);
        }
        for _ in 0..FIB_SEQLOCK_MAX_RETRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let len = self.v6_len.load(Ordering::Relaxed).min(MAX_ROUTES_V6);
            let mut result = RouteLookupV6::Unreachable;
            for slot in &self.v6[..len] {
                let entry = slot.load();
                if entry.prefix_len <= 128 && (entry.flags & RTF_UP) != 0 && entry.matches(dst) {
                    result = if entry.ifindex == IFINDEX_LO {
                        RouteLookupV6::Local
                    } else if let Some(gw) = entry.gateway {
                        RouteLookupV6::Gateway {
                            gw,
                            ifindex: entry.ifindex,
                        }
                    } else {
                        RouteLookupV6::OnLink {
                            ifindex: entry.ifindex,
                        }
                    };
                    break;
                }
            }
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return Some(result);
            }
            core::hint::spin_loop();
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ethernet::EthAddr;

    #[test]
    fn netmask_prefix_conversion_rejects_non_contiguous() {
        assert_eq!(prefix_len_from_netmask(Ipv4Addr([0, 0, 0, 0])), Some(0));
        assert_eq!(prefix_len_from_netmask(Ipv4Addr([255, 0, 0, 0])), Some(8));
        assert_eq!(
            prefix_len_from_netmask(Ipv4Addr([255, 255, 255, 0])),
            Some(24)
        );
        assert_eq!(
            prefix_len_from_netmask(Ipv4Addr([255, 255, 255, 255])),
            Some(32)
        );
        assert_eq!(prefix_len_from_netmask(Ipv4Addr([255, 0, 255, 0])), None);
        assert_eq!(netmask_from_prefix_len(24), Ipv4Addr([255, 255, 255, 0]));
        assert_eq!(netmask_from_prefix_len(0), Ipv4Addr([0, 0, 0, 0]));
    }

    #[test]
    fn route_table_v4_lpm_metric_and_delete() {
        let cfg = NetConfigSnapshot {
            our_ip: Ipv4Addr([10, 0, 2, 15]),
            our_mac: EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]),
            gateway_ip: Ipv4Addr([10, 0, 2, 2]),
            gateway_mac: EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]),
            subnet_prefix_len: 24,
        };
        let mut rt = RouteTable::default_for_config(&cfg);

        // Local, on-link, and default gateway classification.
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([127, 0, 0, 1]), Some(cfg.our_ip)),
            RouteLookupV4::Local
        );
        assert_eq!(
            rt.lookup_v4(cfg.our_ip, Some(cfg.our_ip)),
            RouteLookupV4::Local
        );
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([10, 0, 2, 99]), Some(cfg.our_ip)),
            RouteLookupV4::OnLink {
                ifindex: IFINDEX_ETH0
            }
        );
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([8, 8, 8, 8]), Some(cfg.our_ip)),
            RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 2]),
                ifindex: IFINDEX_ETH0,
            }
        );

        // More-specific /16 route overrides default /0.
        rt.add_v4(Ipv4RouteEntry {
            dst: Ipv4Addr([192, 168, 0, 0]),
            prefix_len: 16,
            gateway: Some(Ipv4Addr([10, 0, 2, 200])),
            ifindex: IFINDEX_ETH0,
            metric: 50,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([192, 168, 1, 5]), Some(cfg.our_ip)),
            RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 200]),
                ifindex: IFINDEX_ETH0,
            }
        );

        // Lower-metric tie-breaker for same prefix length.
        rt.add_v4(Ipv4RouteEntry {
            dst: Ipv4Addr([192, 168, 0, 0]),
            prefix_len: 16,
            gateway: Some(Ipv4Addr([10, 0, 2, 201])),
            ifindex: IFINDEX_ETH0,
            metric: 10,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([192, 168, 1, 5]), Some(cfg.our_ip)),
            RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 201]),
                ifindex: IFINDEX_ETH0,
            }
        );

        // Duplicate and invalid gateway rejected.
        assert_eq!(
            rt.add_v4(Ipv4RouteEntry {
                dst: Ipv4Addr([192, 168, 0, 0]),
                prefix_len: 16,
                gateway: Some(Ipv4Addr([10, 0, 2, 201])),
                ifindex: IFINDEX_ETH0,
                metric: 10,
                flags: RTF_UP | RTF_GATEWAY,
            }),
            Err(RouteError::Exists)
        );
        assert_eq!(
            rt.add_v4(Ipv4RouteEntry {
                dst: Ipv4Addr([1, 2, 3, 0]),
                prefix_len: 24,
                gateway: Some(Ipv4Addr([224, 0, 0, 1])),
                ifindex: IFINDEX_ETH0,
                metric: 0,
                flags: RTF_UP,
            }),
            Err(RouteError::InvalidGateway)
        );

        // Delete specific gateway route falls back to metric-50 route.
        rt.del_v4(
            Ipv4Addr([192, 168, 0, 0]),
            16,
            Some(Ipv4Addr([10, 0, 2, 201])),
        )
        .unwrap();
        assert_eq!(
            rt.lookup_v4(Ipv4Addr([192, 168, 1, 5]), Some(cfg.our_ip)),
            RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 200]),
                ifindex: IFINDEX_ETH0,
            }
        );
    }

    #[test]
    fn route_table_v4_metric_delete_respects_hidden_eth0() {
        let mut table = RouteTable::new_loopback_only();
        let hidden = Ipv4RouteEntry {
            dst: Ipv4Addr([198, 51, 100, 0]),
            prefix_len: 24,
            gateway: None,
            ifindex: IFINDEX_ETH0,
            metric: 80,
            flags: RTF_UP,
        };
        let visible = Ipv4RouteEntry {
            ifindex: IFINDEX_LO,
            metric: 20,
            ..hidden
        };
        table.add_v4(hidden).unwrap();
        table.add_v4(visible).unwrap();

        // An exact metric must neither expose eth0 nor fall back to the visible route.
        assert_eq!(
            table.del_v4_filtered(hidden.dst, 24, None, None, Some(80), true),
            Err(RouteError::NotFound)
        );
        assert!(table.routes_v4().contains(&hidden));
        assert!(table.routes_v4().contains(&visible));

        table
            .del_v4_filtered(hidden.dst, 24, None, None, Some(80), false)
            .unwrap();
        assert!(!table.routes_v4().contains(&hidden));
        assert!(table.routes_v4().contains(&visible));
    }

    #[test]
    fn route_table_v6_lpm_lookup() {
        let mut rt = RouteTable::new_loopback_only();
        let ll = Ipv6Addr::from_eui64(EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])).unwrap();
        assert_eq!(
            rt.lookup_v6(Ipv6Addr::LOOPBACK, None, Some(ll)),
            RouteLookupV6::Local
        );
        assert_eq!(rt.lookup_v6(ll, None, Some(ll)), RouteLookupV6::Local);

        let prefix = Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let gw = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        rt.add_v6(Ipv6RouteEntry {
            dst: prefix,
            prefix_len: 32,
            gateway: Some(gw),
            ifindex: IFINDEX_ETH0,
            metric: 100,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();
        let dst = Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 42]);
        assert_eq!(
            rt.lookup_v6(dst, None, Some(ll)),
            RouteLookupV6::Gateway {
                gw,
                ifindex: IFINDEX_ETH0
            }
        );
    }

    #[test]
    fn fib_rcu_table_lockless_lookup_matches_route_table_and_updates_generation() {
        let cfg = NetConfigSnapshot {
            our_ip: Ipv4Addr([10, 0, 2, 15]),
            our_mac: EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]),
            gateway_ip: Ipv4Addr([10, 0, 2, 2]),
            gateway_mac: EthAddr([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]),
            subnet_prefix_len: 24,
        };
        let mut rt = RouteTable::default_for_config(&cfg);
        let fib = FibRcuTable::new();
        assert_eq!(fib.generation(), 0);
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([8, 8, 8, 8]), Some(cfg.our_ip)),
            None
        );

        // Publish initial routes and verify lockless LPM matches RouteTable.
        fib.publish(&rt);
        let g1 = fib.generation();
        assert!(g1 >= 2 && (g1 & 1) == 0);
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([10, 0, 2, 55]), Some(cfg.our_ip)),
            Some(rt.lookup_v4(Ipv4Addr([10, 0, 2, 55]), Some(cfg.our_ip)))
        );
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([8, 8, 8, 8]), Some(cfg.our_ip)),
            Some(RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 2]),
                ifindex: IFINDEX_ETH0,
            })
        );

        // Add overlapping /16 routes with different metrics: lower metric wins first.
        rt.add_v4(Ipv4RouteEntry {
            dst: Ipv4Addr([172, 16, 0, 0]),
            prefix_len: 16,
            gateway: Some(Ipv4Addr([10, 0, 2, 50])),
            ifindex: IFINDEX_ETH0,
            metric: 80,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();
        rt.add_v4(Ipv4RouteEntry {
            dst: Ipv4Addr([172, 16, 0, 0]),
            prefix_len: 16,
            gateway: Some(Ipv4Addr([10, 0, 2, 51])),
            ifindex: IFINDEX_ETH0,
            metric: 20,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();
        // Add an IPv6 /32 route too.
        let v6_prefix = Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let v6_gw = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9]);
        rt.add_v6(Ipv6RouteEntry {
            dst: v6_prefix,
            prefix_len: 32,
            gateway: Some(v6_gw),
            ifindex: IFINDEX_ETH0,
            metric: 50,
            flags: RTF_UP | RTF_GATEWAY,
        })
        .unwrap();

        fib.publish(&rt);
        assert!(fib.generation() > g1 && (fib.generation() & 1) == 0);
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([172, 16, 5, 9]), Some(cfg.our_ip)),
            Some(RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 51]),
                ifindex: IFINDEX_ETH0,
            })
        );
        let v6_dst = Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(
            fib.try_lookup_v6(v6_dst, None, None),
            Some(RouteLookupV6::Gateway {
                gw: v6_gw,
                ifindex: IFINDEX_ETH0,
            })
        );

        // Delete the lower-metric route and republish: falls back to metric 80.
        rt.del_v4(
            Ipv4Addr([172, 16, 0, 0]),
            16,
            Some(Ipv4Addr([10, 0, 2, 51])),
        )
        .unwrap();
        fib.publish(&rt);
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([172, 16, 5, 9]), Some(cfg.our_ip)),
            Some(RouteLookupV4::Gateway {
                gw: Ipv4Addr([10, 0, 2, 50]),
                ifindex: IFINDEX_ETH0,
            })
        );
    }

    #[test]
    fn fib_order_matches_stable_sort_with_bounded_work() {
        let mut order = [0u16; MAX_ROUTES_V4];
        let max = order.len();
        for n in [0, 1, 2, 3, 31, 32, 33, 64, 128, 256, 257, 512, max] {
            let mut check = |make_key: fn(usize) -> (u8, u32), linear: bool| {
                let routes: Vec<_> = (0..n).map(make_key).collect();
                let mut expected: Vec<_> = (0..n as u16).collect();
                expected.sort_by_key(|&i| {
                    let (prefix, metric) = routes[i as usize];
                    (u8::MAX - prefix, metric)
                });

                let mut reads = 0;
                let len = build_fib_order(&routes, &mut order, |&(prefix, metric)| {
                    reads += 1;
                    (RTF_UP, prefix, metric)
                });
                assert_eq!(&order[..len], expected);

                // One filter and two adjacent scans cost at most 5n reads.
                // At most n/2 + n sifts read up to four keys per level.
                let height = if linear { 0 } else { n.max(1).ilog2() as usize };
                assert!(reads <= n * (5 + 6 * height), "n={n}, reads={reads}");
            };
            check(|i| (16, i as u32), true);
            check(|i| (16, u32::MAX - i as u32), false);
            check(|_| (16, u32::MAX), true);
            check(|i| (if i == 0 { 8 } else { 16 }, i as u32), true);
            check(
                |i| (if i == 0 { 8 } else { 16 }, u32::MAX - i as u32),
                false,
            );
            check(|i| ((i % 5 * 32) as u8, (i % 3) as u32), false);
        }
    }

    #[test]
    fn fib_rcu_publish_matches_route_table_across_mixed_family_updates() {
        let mut rt = RouteTable::new_loopback_only();
        let fib = FibRcuTable::new();
        let v4 = Ipv4Addr([10, 1, 2, 3]);
        let v6 = Ipv6Addr([0x20, 1, 0xd, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        // Equal-cost routes deliberately have descending interface indices.
        for (ifindex, prefix_len, metric) in
            [(9, 16, 0), (8, 24, 50), (7, 24, 5), (6, 24, 5), (5, 24, 1)]
        {
            rt.add_v4(Ipv4RouteEntry {
                dst: v4,
                prefix_len,
                gateway: None,
                ifindex,
                metric,
                flags: RTF_UP,
            })
            .unwrap();
            rt.add_v6(Ipv6RouteEntry {
                dst: v6,
                prefix_len: prefix_len * 4,
                gateway: None,
                ifindex,
                metric,
                flags: RTF_UP,
            })
            .unwrap();
        }

        let check = |rt: &RouteTable, v4_if, v6_if| {
            let generation = fib.generation();
            fib.publish(rt);
            assert_eq!(fib.generation(), generation + 2);
            let slow4 = rt.lookup_v4(v4, None);
            let slow6 = rt.lookup_v6(v6, None, None);
            assert_eq!(slow4, RouteLookupV4::OnLink { ifindex: v4_if });
            assert_eq!(slow6, RouteLookupV6::OnLink { ifindex: v6_if });
            assert_eq!(fib.try_lookup_v4(v4, None), Some(slow4));
            assert_eq!(fib.try_lookup_v6(v6, None, None), Some(slow6));
        };
        check(&rt, 5, 5);
        rt.v4.last_mut().unwrap().flags &= !RTF_UP;
        check(&rt, 7, 5);
        assert_eq!(fib.v4_len.load(Ordering::Relaxed), rt.v4.len() - 1);
        rt.v6.last_mut().unwrap().flags &= !RTF_UP;
        check(&rt, 7, 7);
        assert_eq!(fib.v6_len.load(Ordering::Relaxed), rt.v6.len() - 1);
        rt.remove_routes_for_ifindex(7);
        check(&rt, 6, 6);
    }

    #[test]
    fn fib_rcu_publish_handles_more_than_256_routes_without_u8_wrap() {
        let mut rt = RouteTable::new_loopback_only();
        for i in 0..300u32 {
            let b1 = ((i >> 8) & 0xff) as u8;
            let b2 = (i & 0xff) as u8;
            rt.add_v4(Ipv4RouteEntry {
                dst: Ipv4Addr([10, b1, b2, 0]),
                prefix_len: 24,
                gateway: Some(Ipv4Addr([192, 168, b1, b2])),
                ifindex: IFINDEX_ETH0,
                metric: 100,
                flags: RTF_UP | RTF_GATEWAY,
            })
            .expect("add route");
        }
        let fib = alloc::boxed::Box::new(FibRcuTable::new());
        fib.publish(&rt);
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([10, 1, 43, 9]), None),
            Some(RouteLookupV4::Gateway {
                gw: Ipv4Addr([192, 168, 1, 43]),
                ifindex: IFINDEX_ETH0,
            })
        );
        assert_eq!(
            fib.try_lookup_v4(Ipv4Addr([10, 0, 0, 7]), None),
            Some(RouteLookupV4::Gateway {
                gw: Ipv4Addr([192, 168, 0, 0]),
                ifindex: IFINDEX_ETH0,
            })
        );
    }
}
