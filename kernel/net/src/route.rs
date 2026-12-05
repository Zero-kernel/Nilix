//! Per-namespace IPv4 and IPv6 routing table & interface configuration.
//!
//! Provides bounded, longest-prefix-match (LPM) routing tables with lowest-metric
//! tie-breaking for both IPv4 and IPv6, plus Linux-compatible netmask/prefix
//! validation and interface flag constants (`IFF_*`, `RTF_*`).

use alloc::vec::Vec;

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
pub const MAX_ROUTES_V4: usize = 64;
/// Maximum IPv6 routes per network namespace (bounded to prevent DoS).
pub const MAX_ROUTES_V6: usize = 64;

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
}

impl RouteTable {
    /// Create a loopback-only routing table (`127.0.0.0/8 -> lo`, `::1/128 -> lo`).
    /// Used by freshly created child `NetNamespace` instances before any NIC is attached.
    pub fn new_loopback_only() -> Self {
        let mut t = Self {
            v4: Vec::new(),
            v6: Vec::new(),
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
    /// Preserves any user-added custom routes while replacing the auto-connected
    /// / default gateway entries on `IFINDEX_ETH0`.
    pub fn sync_connected_and_default(&mut self, cfg: &NetConfigSnapshot) {
        if cfg.subnet_prefix_len == 0 || cfg.subnet_prefix_len > 32 {
            return;
        }
        // Remove previous connected eth0 route (metric 0, no gateway) and default route (0/0 on eth0).
        self.v4.retain(|r| {
            !(r.ifindex == IFINDEX_ETH0
                && ((r.gateway.is_none() && r.metric == 0)
                    || (r.prefix_len == 0 && r.dst == Ipv4Addr::UNSPECIFIED)))
        });

        let subnet = mask_v4_prefix(cfg.our_ip, cfg.subnet_prefix_len);
        let _ = self.add_v4(Ipv4RouteEntry {
            dst: subnet,
            prefix_len: cfg.subnet_prefix_len,
            gateway: None,
            ifindex: IFINDEX_ETH0,
            metric: 0,
            flags: RTF_UP,
        });
        if !cfg.gateway_ip.is_unspecified() {
            let _ = self.add_v4(Ipv4RouteEntry {
                dst: Ipv4Addr::UNSPECIFIED,
                prefix_len: 0,
                gateway: Some(cfg.gateway_ip),
                ifindex: IFINDEX_ETH0,
                metric: 100,
                flags: RTF_UP | RTF_GATEWAY,
            });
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
        if prefix_len > 32 {
            return Err(RouteError::InvalidPrefix);
        }
        let masked = mask_v4_prefix(dst, prefix_len);
        let pos = self.v4.iter().position(|r| {
            r.dst == masked
                && r.prefix_len == prefix_len
                && gateway.map_or(true, |g| r.gateway == Some(g))
                && ifindex.map_or(true, |idx| r.ifindex == idx)
        });
        match pos {
            Some(idx) => {
                self.v4.remove(idx);
                Ok(())
            }
            None => Err(RouteError::NotFound),
        }
    }

    /// Longest-prefix-match IPv4 route lookup with lowest-metric tie-breaking.
    pub fn lookup_v4(&self, dst: Ipv4Addr, our_ip: Option<Ipv4Addr>) -> RouteLookupV4 {
        if dst.is_unspecified() || dst.is_broadcast() || dst.is_multicast() {
            return RouteLookupV4::Unreachable;
        }
        if dst.is_loopback() || our_ip == Some(dst) {
            return RouteLookupV4::Local;
        }

        let mut best: Option<&Ipv4RouteEntry> = None;
        for route in &self.v4 {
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
}
