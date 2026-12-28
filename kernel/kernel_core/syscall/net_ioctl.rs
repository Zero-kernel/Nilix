//! Socket network-interface and routing-table `ioctl(2)` handlers (N4.5, #68).
//!
//! Implements standard Linux x86-64 `SIOC*` ioctls on `AF_INET`/`AF_INET6` sockets,
//! scoped strictly to the caller's network namespace and capability-gated for all
//! state mutations (`CAP_NET_ADMIN` / `CAP_SYS_ADMIN` / host root).

use super::abi::{
    IfConf, IfReq, RtEntry, SockAddrIn, AF_INET, ARPHRD_ETHER, ARPHRD_LOOPBACK, SIOCADDRT,
    SIOCDELRT, SIOCGIFADDR, SIOCGIFBRDADDR, SIOCGIFCONF, SIOCGIFFLAGS, SIOCGIFHWADDR, SIOCGIFINDEX,
    SIOCGIFMTU, SIOCGIFNAME, SIOCGIFNETMASK, SIOCGIFTXQLEN, SIOCGIFVLAN, SIOCSIFADDR, SIOCSIFFLAGS,
    SIOCSIFMTU, SIOCSIFNETMASK, SIOCSIFTXQLEN, SIOCSIFVLAN,
};
use super::socket::{resolve_socket, socket_handle_from_fd};
use super::{SyscallError, SyscallResult};
use crate::net_namespace::NetNamespace;
use crate::process::{current_has_cap_rights, current_pid, get_process};
use alloc::sync::Arc;
use net::{
    netmask_from_prefix_len, prefix_len_from_netmask, Ipv4Addr, Ipv4RouteEntry, NetConfigSnapshot,
    RouteError, IFF_LOOPBACK, IFF_RUNNING, IFF_UP, IFINDEX_ETH0, IFINDEX_LO, RTF_GATEWAY, RTF_HOST,
    RTF_UP,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NetIface {
    Lo,
    Eth0,
}

#[inline]
fn is_socket_net_ioctl(cmd: u64) -> bool {
    matches!(
        cmd,
        SIOCGIFNAME
            | SIOCGIFCONF
            | SIOCGIFFLAGS
            | SIOCSIFFLAGS
            | SIOCGIFADDR
            | SIOCSIFADDR
            | SIOCGIFBRDADDR
            | SIOCGIFNETMASK
            | SIOCSIFNETMASK
            | SIOCGIFMTU
            | SIOCSIFMTU
            | SIOCGIFHWADDR
            | SIOCGIFINDEX
            | SIOCGIFTXQLEN
            | SIOCSIFTXQLEN
            | SIOCGIFVLAN
            | SIOCSIFVLAN
            | SIOCADDRT
            | SIOCDELRT
    )
}

#[inline]
fn require_net_admin_in(ns: &NetNamespace) -> Result<(), SyscallError> {
    if crate::net_namespace::current_has_net_admin_in(ns) {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

#[inline]
fn map_route_err(err: RouteError) -> SyscallError {
    match err {
        RouteError::InvalidPrefix | RouteError::InvalidAddress | RouteError::InvalidGateway => {
            SyscallError::EINVAL
        }
        RouteError::Exists => SyscallError::EEXIST,
        RouteError::NotFound => SyscallError::ESRCH,
        RouteError::TableFull => SyscallError::ENOMEM,
    }
}

fn parse_ifname(raw: &[u8; 16]) -> Option<&str> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    core::str::from_utf8(&raw[..end]).ok()
}

fn write_ifname(dst: &mut [u8; 16], name: &str) {
    dst.fill(0);
    let bytes = name.as_bytes();
    let n = bytes.len().min(15);
    dst[..n].copy_from_slice(&bytes[..n]);
}

fn ns_eth0_config(ns: &NetNamespace) -> Option<NetConfigSnapshot> {
    if !ns.has_physical_eth0() {
        return None;
    }
    if ns.is_root() {
        Some(net::network_config())
    } else {
        ns.net_config()
    }
}

fn ns_has_eth0(ns: &NetNamespace) -> bool {
    ns.has_physical_eth0()
}

fn resolve_iface_by_name(ns: &NetNamespace, raw_name: &[u8; 16]) -> Result<NetIface, SyscallError> {
    match parse_ifname(raw_name) {
        Some("lo") => Ok(NetIface::Lo),
        Some("eth0") if ns_has_eth0(ns) => Ok(NetIface::Eth0),
        _ => Err(SyscallError::ENODEV),
    }
}

fn resolve_iface_by_index(ns: &NetNamespace, idx: i32) -> Result<NetIface, SyscallError> {
    match idx as u32 {
        IFINDEX_LO => Ok(NetIface::Lo),
        IFINDEX_ETH0 if ns_has_eth0(ns) => Ok(NetIface::Eth0),
        _ => Err(SyscallError::ENODEV),
    }
}

fn encode_sockaddr_in_bytes(ip: [u8; 4], port: u16) -> [u8; 16] {
    let sa = SockAddrIn::from_addr(ip, port);
    let mut out = [0u8; 16];
    out[0..2].copy_from_slice(&sa.sin_family.to_ne_bytes());
    out[2..4].copy_from_slice(&sa.sin_port.to_ne_bytes());
    out[4..8].copy_from_slice(&sa.sin_addr);
    out
}

fn decode_sockaddr_in_bytes(raw: &[u8; 16]) -> Option<Ipv4Addr> {
    let family = u16::from_ne_bytes([raw[0], raw[1]]);
    if family != AF_INET as u16 {
        return None;
    }
    Some(Ipv4Addr([raw[4], raw[5], raw[6], raw[7]]))
}

fn compute_broadcast_v4(ip: Ipv4Addr, prefix_len: u8) -> Ipv4Addr {
    if prefix_len == 0 || prefix_len >= 31 {
        return Ipv4Addr([255, 255, 255, 255]);
    }
    let mask = u32::MAX << (32 - u32::from(prefix_len));
    let ip_u32 = u32::from_be_bytes(ip.octets());
    Ipv4Addr(((ip_u32 & mask) | !mask).to_be_bytes())
}

fn read_ifreq(arg: u64) -> Result<IfReq, SyscallError> {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; core::mem::size_of::<IfReq>()];
    crate::usercopy::copy_from_user_safe(&mut buf, arg as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let mut ifr = IfReq::default();
    ifr.ifr_name.copy_from_slice(&buf[0..16]);
    ifr.ifr_data.copy_from_slice(&buf[16..40]);
    Ok(ifr)
}

fn write_ifreq(arg: u64, ifr: &IfReq) -> Result<(), SyscallError> {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; core::mem::size_of::<IfReq>()];
    buf[0..16].copy_from_slice(&ifr.ifr_name);
    buf[16..40].copy_from_slice(&ifr.ifr_data);
    crate::usercopy::copy_to_user_safe(arg as *mut u8, &buf).map_err(|_| SyscallError::EFAULT)
}

fn read_ifconf(arg: u64) -> Result<IfConf, SyscallError> {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; core::mem::size_of::<IfConf>()];
    crate::usercopy::copy_from_user_safe(&mut buf, arg as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(IfConf {
        ifc_len: i32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]),
        _pad: u32::from_ne_bytes([buf[4], buf[5], buf[6], buf[7]]),
        ifc_buf: u64::from_ne_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]),
    })
}

fn write_ifconf(arg: u64, ifc: &IfConf) -> Result<(), SyscallError> {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; core::mem::size_of::<IfConf>()];
    buf[0..4].copy_from_slice(&ifc.ifc_len.to_ne_bytes());
    buf[4..8].copy_from_slice(&ifc._pad.to_ne_bytes());
    buf[8..16].copy_from_slice(&ifc.ifc_buf.to_ne_bytes());
    crate::usercopy::copy_to_user_safe(arg as *mut u8, &buf).map_err(|_| SyscallError::EFAULT)
}

fn read_rtentry(arg: u64) -> Result<RtEntry, SyscallError> {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; core::mem::size_of::<RtEntry>()];
    crate::usercopy::copy_from_user_safe(&mut buf, arg as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(decode_rtentry_bytes(&buf))
}

fn decode_rtentry_bytes(buf: &[u8; 120]) -> RtEntry {
    let mut rt_dst = [0u8; 16];
    let mut rt_gateway = [0u8; 16];
    let mut rt_genmask = [0u8; 16];
    let mut rt_pad4 = [0u8; 6];
    let mut pad_dev = [0u8; 6];
    let mut pad_tail = [0u8; 6];
    rt_dst.copy_from_slice(&buf[8..24]);
    rt_gateway.copy_from_slice(&buf[24..40]);
    rt_genmask.copy_from_slice(&buf[40..56]);
    rt_pad4.copy_from_slice(&buf[74..80]);
    pad_dev.copy_from_slice(&buf[82..88]);
    pad_tail.copy_from_slice(&buf[114..120]);
    RtEntry {
        rt_pad1: u64::from_ne_bytes(buf[0..8].try_into().unwrap()),
        rt_dst,
        rt_gateway,
        rt_genmask,
        rt_flags: u16::from_ne_bytes([buf[56], buf[57]]),
        rt_pad2: i16::from_ne_bytes([buf[58], buf[59]]),
        _pad2_align: u32::from_ne_bytes(buf[60..64].try_into().unwrap()),
        rt_pad3: u64::from_ne_bytes(buf[64..72].try_into().unwrap()),
        rt_tos: buf[72],
        rt_class: buf[73],
        rt_pad4,
        rt_metric: i16::from_ne_bytes([buf[80], buf[81]]),
        _pad_dev: pad_dev,
        rt_dev: u64::from_ne_bytes(buf[88..96].try_into().unwrap()),
        rt_mtu: u64::from_ne_bytes(buf[96..104].try_into().unwrap()),
        rt_window: u64::from_ne_bytes(buf[104..112].try_into().unwrap()),
        rt_irtt: u16::from_ne_bytes([buf[112], buf[113]]),
        _pad_tail: pad_tail,
    }
}

fn parse_rtentry_to_route(
    rt: &RtEntry,
    ns: &NetNamespace,
) -> Result<(Ipv4RouteEntry, Option<Ipv4Addr>), SyscallError> {
    let dst = decode_sockaddr_in_bytes(&rt.rt_dst).ok_or(SyscallError::EAFNOSUPPORT)?;
    let prefix_len = if (rt.rt_flags & RTF_HOST) != 0 {
        32
    } else {
        let mask_family = u16::from_ne_bytes([rt.rt_genmask[0], rt.rt_genmask[1]]);
        if mask_family == 0 && rt.rt_genmask == [0u8; 16] {
            0
        } else if mask_family == AF_INET as u16 {
            let mask = Ipv4Addr([
                rt.rt_genmask[4],
                rt.rt_genmask[5],
                rt.rt_genmask[6],
                rt.rt_genmask[7],
            ]);
            prefix_len_from_netmask(mask).ok_or(SyscallError::EINVAL)?
        } else {
            return Err(SyscallError::EINVAL);
        }
    };

    let gateway = if (rt.rt_flags & RTF_GATEWAY) != 0 {
        let gw = decode_sockaddr_in_bytes(&rt.rt_gateway).ok_or(SyscallError::EINVAL)?;
        if gw.is_unspecified() {
            return Err(SyscallError::EINVAL);
        }
        Some(gw)
    } else {
        None
    };

    let ifindex = if rt.rt_dev != 0 {
        // Bounded byte-by-byte C-string read so a short name near a page boundary
        // does not spuriously fault on the next unmapped page.
        let mut dev_buf = [0u8; 16];
        for (i, slot) in dev_buf.iter_mut().enumerate() {
            let mut b = [0u8; 1];
            crate::usercopy::copy_from_user_safe(&mut b, (rt.rt_dev as usize + i) as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            *slot = b[0];
            if b[0] == 0 {
                break;
            }
        }
        match resolve_iface_by_name(ns, &dev_buf) {
            Ok(NetIface::Lo) => IFINDEX_LO,
            Ok(NetIface::Eth0) => IFINDEX_ETH0,
            Err(_) => {
                let name = parse_ifname(&dev_buf).ok_or(SyscallError::ENODEV)?;
                let ns_id = ns.id().0;
                if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, name) {
                    v.ifindex
                } else if let Ok(b) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                    b.ifindex
                } else if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                    t.ifindex
                } else if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                    v.ifindex
                } else {
                    return Err(SyscallError::ENODEV);
                }
            }
        }
    } else if dst.is_loopback() {
        IFINDEX_LO
    } else if ns_has_eth0(ns) {
        IFINDEX_ETH0
    } else {
        return Err(SyscallError::ENODEV);
    };

    let metric = if rt.rt_metric > 0 {
        (rt.rt_metric as u32).saturating_sub(1)
    } else {
        0
    };
    let flags = (rt.rt_flags & (RTF_UP | RTF_GATEWAY | RTF_HOST)) | RTF_UP;

    Ok((
        Ipv4RouteEntry {
            dst,
            prefix_len,
            gateway,
            ifindex,
            metric,
            flags,
        },
        gateway,
    ))
}

fn current_net_namespace() -> Result<Arc<NetNamespace>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let guard = proc.lock();
    Ok(guard.net_ns.clone())
}

/// Dispatch `SIOC*` ioctls if `fd` refers to an `AF_INET`/`AF_INET6` socket.
///
/// Returns `None` if `fd` is not an INET socket so `sys_ioctl` continues normal
/// TTY/device ioctl dispatch.
pub(super) fn try_socket_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    // Only intercept socket interface-config / routing SIOC* commands; generic
    // fd ioctls (FIONBIO, FIOASYNC, FIOCLEX, FIONCLEX, ...) fall through to sys_ioctl.
    if !is_socket_net_ioctl(cmd) {
        return None;
    }

    // Intercept if fd is a valid INET/INET6, AF_PACKET, or AF_INET SOCK_RAW socket.
    match socket_handle_from_fd(fd) {
        Ok((cap_id, socket_id, _nonblock)) => {
            if let Err(e) = resolve_socket(cap_id, socket_id) {
                return Some(Err(e));
            }
        }
        Err(SyscallError::ENOTSOCK) => match super::packet_sock::try_packet_handle_from_fd(fd) {
            Ok(Some((cap_id, packet_id, _))) => {
                if let Err(e) = super::packet_sock::resolve_packet_socket(cap_id, packet_id) {
                    return Some(Err(e));
                }
            }
            Ok(None) => return None,
            Err(e) => return Some(Err(e)),
        },
        Err(SyscallError::EBADF) => return None,
        Err(e) => return Some(Err(e)),
    }

    Some(handle_net_ioctl(cmd, arg))
}

fn handle_net_ioctl(cmd: u64, arg: u64) -> SyscallResult {
    let ns = current_net_namespace()?;

    match cmd {
        SIOCGIFCONF => {
            let mut ifc = read_ifconf(arg)?;
            if ifc.ifc_len < 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut entries = [IfReq::default(); 16];
            let mut total_ifaces = 0usize;

            // 1. lo (127.0.0.1)
            write_ifname(&mut entries[total_ifaces].ifr_name, "lo");
            entries[total_ifaces].ifr_data[0..16]
                .copy_from_slice(&encode_sockaddr_in_bytes([127, 0, 0, 1], 0));
            total_ifaces += 1;

            // 2. eth0 (when present, configured, and administratively UP)
            if (ns.eth0_flags() & IFF_UP) != 0 {
                if let Some(cfg) = ns_eth0_config(&ns) {
                    write_ifname(&mut entries[total_ifaces].ifr_name, "eth0");
                    entries[total_ifaces].ifr_data[0..16]
                        .copy_from_slice(&encode_sockaddr_in_bytes(cfg.our_ip.octets(), 0));
                    total_ifaces += 1;
                }
            }

            // 3. UP VLAN interfaces with assigned IPv4 addresses
            if let Ok(vlans) = net::vlan::list_vlans_in_ns(ns.id().0) {
                for v in vlans.iter() {
                    if total_ifaces >= entries.len() {
                        break;
                    }
                    if (v.flags & IFF_UP) != 0 {
                        if let Some(ip) = v.primary_ip() {
                            write_ifname(&mut entries[total_ifaces].ifr_name, v.name_str());
                            entries[total_ifaces].ifr_data[0..16]
                                .copy_from_slice(&encode_sockaddr_in_bytes(ip.octets(), 0));
                            total_ifaces += 1;
                        }
                    }
                }
            }

            let entry_size = core::mem::size_of::<IfReq>();
            if ifc.ifc_buf == 0 {
                ifc.ifc_len = (total_ifaces * entry_size) as i32;
                write_ifconf(arg, &ifc)?;
                return Ok(0);
            }

            let max_entries = (ifc.ifc_len as usize) / entry_size;
            let count = total_ifaces.min(max_entries);
            for (i, entry) in entries.iter().take(count).enumerate() {
                let dst = (ifc.ifc_buf as usize)
                    .checked_add(i * entry_size)
                    .ok_or(SyscallError::EFAULT)?;
                write_ifreq(dst as u64, entry)?;
            }
            ifc.ifc_len = (count * entry_size) as i32;
            write_ifconf(arg, &ifc)?;
            Ok(0)
        }
        SIOCGIFNAME => {
            let mut ifr = read_ifreq(arg)?;
            let idx = i32::from_ne_bytes([
                ifr.ifr_data[0],
                ifr.ifr_data[1],
                ifr.ifr_data[2],
                ifr.ifr_data[3],
            ]);
            if let Ok(iface) = resolve_iface_by_index(&ns, idx) {
                match iface {
                    NetIface::Lo => write_ifname(&mut ifr.ifr_name, "lo"),
                    NetIface::Eth0 => write_ifname(&mut ifr.ifr_name, "eth0"),
                }
            } else if idx > 0 {
                let ns_id = ns.id().0;
                let u_idx = idx as u32;
                if let Ok(v) = net::veth::lookup_veth_by_index(ns_id, u_idx) {
                    write_ifname(&mut ifr.ifr_name, v.name.as_str());
                } else if let Ok(b) = net::bridge::lookup_bridge_by_index(ns_id, u_idx) {
                    write_ifname(&mut ifr.ifr_name, b.name.as_str());
                } else if let Ok(t) = net::tuntap::lookup_tuntap_by_index(ns_id, u_idx) {
                    write_ifname(&mut ifr.ifr_name, t.name.as_str());
                } else if let Ok(v) = net::vlan::lookup_vlan_by_index(ns_id, u_idx) {
                    write_ifname(&mut ifr.ifr_name, v.name_str());
                } else {
                    return Err(SyscallError::ENODEV);
                }
            } else {
                return Err(SyscallError::ENODEV);
            }
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCGIFINDEX => {
            let mut ifr = read_ifreq(arg)?;
            let idx = if let Ok(iface) = resolve_iface_by_name(&ns, &ifr.ifr_name) {
                match iface {
                    NetIface::Lo => IFINDEX_LO as i32,
                    NetIface::Eth0 => IFINDEX_ETH0 as i32,
                }
            } else {
                let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                let ns_id = ns.id().0;
                if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, name) {
                    v.ifindex as i32
                } else if let Ok(b) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                    b.ifindex as i32
                } else if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                    t.ifindex as i32
                } else if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                    v.ifindex as i32
                } else {
                    return Err(SyscallError::ENODEV);
                }
            };
            ifr.ifr_data[0..4].copy_from_slice(&idx.to_ne_bytes());
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCGIFFLAGS => {
            let mut ifr = read_ifreq(arg)?;
            let flags: u16 = if let Ok(iface) = resolve_iface_by_name(&ns, &ifr.ifr_name) {
                match iface {
                    NetIface::Lo => IFF_UP | IFF_LOOPBACK | IFF_RUNNING,
                    NetIface::Eth0 => ns.eth0_flags(),
                }
            } else {
                let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                let ns_id = ns.id().0;
                if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, name) {
                    v.flags
                } else if let Ok(b) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                    b.flags
                } else if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                    t.flags
                } else if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                    v.flags
                } else {
                    return Err(SyscallError::ENODEV);
                }
            };
            ifr.ifr_data[0..2].copy_from_slice(&flags.to_ne_bytes());
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCSIFFLAGS => {
            require_net_admin_in(&ns)?;
            let ifr = read_ifreq(arg)?;
            let req_flags = u16::from_ne_bytes([ifr.ifr_data[0], ifr.ifr_data[1]]);
            match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => {
                    // Loopback stays UP in Nilix namespaces; accept no-op UP or reject down.
                    if (req_flags & IFF_UP) == 0 {
                        return Err(SyscallError::EINVAL);
                    }
                    Ok(0)
                }
                Ok(NetIface::Eth0) => {
                    let _ = ns.set_eth0_flags(req_flags);
                    Ok(0)
                }
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                        net::vlan::set_vlan_flags(ns_id, v.ifindex, req_flags, IFF_UP).map_err(
                            |e| match e {
                                net::vlan::VlanError::NotFound => SyscallError::ENODEV,
                                _ => SyscallError::EINVAL,
                            },
                        )?;
                        if let Ok(snap) = net::vlan::lookup_vlan_by_index(ns_id, v.ifindex) {
                            crate::netlink::broadcast_vlan_link_event(ns_id, 16, &snap);
                        }
                        Ok(0)
                    } else {
                        Err(SyscallError::ENODEV)
                    }
                }
            }
        }
        SIOCGIFADDR => {
            let mut ifr = read_ifreq(arg)?;
            let ip = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => [127, 0, 0, 1],
                Ok(NetIface::Eth0) => ns_eth0_config(&ns)
                    .ok_or(SyscallError::EADDRNOTAVAIL)?
                    .our_ip
                    .octets(),
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if let Ok(snap) = net::veth::lookup_veth_by_name(ns_id, name) {
                        snap.addrs
                            .first()
                            .ok_or(SyscallError::EADDRNOTAVAIL)?
                            .addr
                            .octets()
                    } else if let Ok(snap) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                        snap.addrs
                            .first()
                            .ok_or(SyscallError::EADDRNOTAVAIL)?
                            .addr
                            .octets()
                    } else if let Ok(snap) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                        snap.addrs
                            .first()
                            .ok_or(SyscallError::EADDRNOTAVAIL)?
                            .addr
                            .octets()
                    } else if let Ok(snap) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                        snap.primary_ip()
                            .ok_or(SyscallError::EADDRNOTAVAIL)?
                            .octets()
                    } else {
                        return Err(SyscallError::ENODEV);
                    }
                }
            };
            ifr.ifr_data[0..16].copy_from_slice(&encode_sockaddr_in_bytes(ip, 0));
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCSIFADDR => {
            require_net_admin_in(&ns)?;
            let ifr = read_ifreq(arg)?;
            let mut sa = [0u8; 16];
            sa.copy_from_slice(&ifr.ifr_data[0..16]);
            let ip = decode_sockaddr_in_bytes(&sa).ok_or(SyscallError::EINVAL)?;
            match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => {
                    if ip == Ipv4Addr::LOCALHOST {
                        Ok(0)
                    } else {
                        Err(SyscallError::EINVAL)
                    }
                }
                Ok(NetIface::Eth0) => ns.set_eth0_ipv4(ip).map(|_| 0).map_err(map_route_err),
                Err(_) => {
                    if ip.is_unspecified()
                        || ip.is_loopback()
                        || ip.is_multicast()
                        || ip.is_broadcast()
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    let v = net::vlan::lookup_vlan_by_name(ns_id, name)
                        .map_err(|_| SyscallError::ENODEV)?;
                    let prefix_len = v.addrs[0].map(|a| a.prefix_len).unwrap_or(24);
                    let old_primary = v.addrs[0];
                    if let Some(old) = old_primary {
                        let _ =
                            net::vlan::del_vlan_addr(ns_id, v.ifindex, old.addr, old.prefix_len);
                    }
                    if let Err(e) = net::vlan::add_vlan_addr(ns_id, v.ifindex, ip, prefix_len) {
                        if let Some(old) = old_primary {
                            let _ = net::vlan::add_vlan_addr(
                                ns_id,
                                v.ifindex,
                                old.addr,
                                old.prefix_len,
                            );
                        }
                        return Err(match e {
                            net::vlan::VlanError::NotFound => SyscallError::ENODEV,
                            net::vlan::VlanError::NoMemory => SyscallError::ENOMEM,
                            net::vlan::VlanError::AlreadyExists => SyscallError::EEXIST,
                            _ => SyscallError::EINVAL,
                        });
                    }
                    Ok(0)
                }
            }
        }
        SIOCGIFNETMASK => {
            let mut ifr = read_ifreq(arg)?;
            let mask = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => netmask_from_prefix_len(8),
                Ok(NetIface::Eth0) => {
                    let cfg = ns_eth0_config(&ns).ok_or(SyscallError::EADDRNOTAVAIL)?;
                    netmask_from_prefix_len(cfg.subnet_prefix_len)
                }
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    let v = net::vlan::lookup_vlan_by_name(ns_id, name)
                        .map_err(|_| SyscallError::ENODEV)?;
                    let a = v.addrs[0].ok_or(SyscallError::EADDRNOTAVAIL)?;
                    netmask_from_prefix_len(a.prefix_len)
                }
            };
            ifr.ifr_data[0..16].copy_from_slice(&encode_sockaddr_in_bytes(mask.octets(), 0));
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCSIFNETMASK => {
            require_net_admin_in(&ns)?;
            let ifr = read_ifreq(arg)?;
            let mut sa = [0u8; 16];
            sa.copy_from_slice(&ifr.ifr_data[0..16]);
            let mask = decode_sockaddr_in_bytes(&sa).ok_or(SyscallError::EINVAL)?;
            let prefix_len = prefix_len_from_netmask(mask).ok_or(SyscallError::EINVAL)?;
            match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => {
                    if prefix_len == 8 {
                        Ok(0)
                    } else {
                        Err(SyscallError::EINVAL)
                    }
                }
                Ok(NetIface::Eth0) => ns
                    .set_eth0_prefix_len(prefix_len)
                    .map(|_| 0)
                    .map_err(map_route_err),
                Err(_) => {
                    if prefix_len == 0 || prefix_len > 32 {
                        return Err(SyscallError::EINVAL);
                    }
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    let v = net::vlan::lookup_vlan_by_name(ns_id, name)
                        .map_err(|_| SyscallError::ENODEV)?;
                    let old = v.addrs[0].ok_or(SyscallError::EADDRNOTAVAIL)?;
                    let _ = net::vlan::del_vlan_addr(ns_id, v.ifindex, old.addr, old.prefix_len);
                    if let Err(e) = net::vlan::add_vlan_addr(ns_id, v.ifindex, old.addr, prefix_len)
                    {
                        let _ =
                            net::vlan::add_vlan_addr(ns_id, v.ifindex, old.addr, old.prefix_len);
                        return Err(match e {
                            net::vlan::VlanError::NotFound => SyscallError::ENODEV,
                            net::vlan::VlanError::NoMemory => SyscallError::ENOMEM,
                            _ => SyscallError::EINVAL,
                        });
                    }
                    Ok(0)
                }
            }
        }
        SIOCGIFBRDADDR => {
            let mut ifr = read_ifreq(arg)?;
            let brd = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => Ipv4Addr([0, 0, 0, 0]),
                Ok(NetIface::Eth0) => {
                    let cfg = ns_eth0_config(&ns).ok_or(SyscallError::EADDRNOTAVAIL)?;
                    compute_broadcast_v4(cfg.our_ip, cfg.subnet_prefix_len)
                }
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    let v = net::vlan::lookup_vlan_by_name(ns_id, name)
                        .map_err(|_| SyscallError::ENODEV)?;
                    let a = v.addrs[0].ok_or(SyscallError::EADDRNOTAVAIL)?;
                    compute_broadcast_v4(a.addr, a.prefix_len)
                }
            };
            ifr.ifr_data[0..16].copy_from_slice(&encode_sockaddr_in_bytes(brd.octets(), 0));
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCGIFMTU => {
            let mut ifr = read_ifreq(arg)?;
            let mtu = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => ns.lo_mtu() as i32,
                Ok(NetIface::Eth0) => ns.eth0_mtu() as i32,
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if let Ok(snap) = net::veth::lookup_veth_by_name(ns_id, name) {
                        snap.mtu as i32
                    } else if let Ok(snap) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                        snap.mtu as i32
                    } else if let Ok(snap) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                        snap.mtu as i32
                    } else if let Ok(snap) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                        snap.mtu as i32
                    } else {
                        return Err(SyscallError::ENODEV);
                    }
                }
            };
            ifr.ifr_data[0..4].copy_from_slice(&mtu.to_ne_bytes());
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCSIFMTU => {
            require_net_admin_in(&ns)?;
            let ifr = read_ifreq(arg)?;
            let mtu = i32::from_ne_bytes([
                ifr.ifr_data[0],
                ifr.ifr_data[1],
                ifr.ifr_data[2],
                ifr.ifr_data[3],
            ]);
            if mtu <= 0 {
                return Err(SyscallError::EINVAL);
            }
            match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => ns.set_lo_mtu(mtu as u32).map(|_| 0).map_err(map_route_err),
                Ok(NetIface::Eth0) => ns
                    .set_eth0_mtu(mtu as u32)
                    .map(|_| 0)
                    .map_err(map_route_err),
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                        net::vlan::set_vlan_mtu(ns_id, v.ifindex, mtu as u32).map_err(
                            |e| match e {
                                net::vlan::VlanError::NotFound => SyscallError::ENODEV,
                                _ => SyscallError::EINVAL,
                            },
                        )?;
                        if let Ok(snap) = net::vlan::lookup_vlan_by_index(ns_id, v.ifindex) {
                            crate::netlink::broadcast_vlan_link_event(ns_id, 16, &snap);
                        }
                        Ok(0)
                    } else {
                        Err(SyscallError::ENODEV)
                    }
                }
            }
        }
        SIOCGIFTXQLEN => {
            let mut ifr = read_ifreq(arg)?;
            let qlen: i32 = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => ns.lo_txqlen() as i32,
                Ok(NetIface::Eth0) => ns.eth0_txqlen() as i32,
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if net::veth::lookup_veth_by_name(ns_id, name).is_ok()
                        || net::bridge::lookup_bridge_by_name(ns_id, name).is_ok()
                        || net::tuntap::lookup_tuntap_by_name(ns_id, name).is_ok()
                        || net::vlan::lookup_vlan_by_name(ns_id, name).is_ok()
                    {
                        crate::net_namespace::DEFAULT_TX_QUEUE_LEN as i32
                    } else {
                        return Err(SyscallError::ENODEV);
                    }
                }
            };
            ifr.ifr_data[0..4].copy_from_slice(&qlen.to_ne_bytes());
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCSIFTXQLEN => {
            require_net_admin_in(&ns)?;
            let ifr = read_ifreq(arg)?;
            let qlen = i32::from_ne_bytes([
                ifr.ifr_data[0],
                ifr.ifr_data[1],
                ifr.ifr_data[2],
                ifr.ifr_data[3],
            ]);
            if qlen < 0 {
                return Err(SyscallError::EINVAL);
            }
            match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => {
                    ns.set_lo_txqlen(qlen as u32);
                    Ok(0)
                }
                Ok(NetIface::Eth0) => {
                    ns.set_eth0_txqlen(qlen as u32);
                    Ok(0)
                }
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if net::veth::lookup_veth_by_name(ns_id, name).is_ok()
                        || net::bridge::lookup_bridge_by_name(ns_id, name).is_ok()
                        || net::tuntap::lookup_tuntap_by_name(ns_id, name).is_ok()
                        || net::vlan::lookup_vlan_by_name(ns_id, name).is_ok()
                    {
                        Err(SyscallError::EOPNOTSUPP)
                    } else {
                        Err(SyscallError::ENODEV)
                    }
                }
            }
        }
        SIOCGIFHWADDR => {
            let mut ifr = read_ifreq(arg)?;
            let (family, mac) = match resolve_iface_by_name(&ns, &ifr.ifr_name) {
                Ok(NetIface::Lo) => (ARPHRD_LOOPBACK, [0u8; 6]),
                Ok(NetIface::Eth0) => (ARPHRD_ETHER, ns.physical_eth0_mac()),
                Err(_) => {
                    let name = parse_ifname(&ifr.ifr_name).ok_or(SyscallError::ENODEV)?;
                    let ns_id = ns.id().0;
                    if let Ok(snap) = net::veth::lookup_veth_by_name(ns_id, name) {
                        (ARPHRD_ETHER, snap.mac.0)
                    } else if let Ok(snap) = net::bridge::lookup_bridge_by_name(ns_id, name) {
                        (ARPHRD_ETHER, snap.mac.0)
                    } else if let Ok(snap) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
                        match snap.mode {
                            net::tuntap::TunTapMode::Tap => (ARPHRD_ETHER, snap.mac.0),
                            net::tuntap::TunTapMode::Tun => {
                                (net::packet_sock::ARPHRD_NONE, [0u8; 6])
                            }
                        }
                    } else if let Ok(snap) = net::vlan::lookup_vlan_by_name(ns_id, name) {
                        (ARPHRD_ETHER, snap.mac.0)
                    } else {
                        return Err(SyscallError::ENODEV);
                    }
                }
            };
            ifr.ifr_data.fill(0);
            ifr.ifr_data[0..2].copy_from_slice(&family.to_ne_bytes());
            ifr.ifr_data[2..8].copy_from_slice(&mac);
            write_ifreq(arg, &ifr)?;
            Ok(0)
        }
        SIOCGIFVLAN | SIOCSIFVLAN => {
            // Linux `struct vlan_ioctl_args`: cmd (4B @ 0), device1 (24B @ 4),
            // union { device2 (24B) | VID (4B) } @ 28, ... total >= 52B.
            const VLAN_IOCTL_ARGS_LEN: usize = 52;
            const ADD_VLAN_CMD: i32 = 0;
            const DEL_VLAN_CMD: i32 = 1;
            const GET_VLAN_REALDEV_NAME_CMD: i32 = 8;
            const GET_VLAN_VID_CMD: i32 = 9;

            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            super::validate_user_ptr(arg as *const u8, VLAN_IOCTL_ARGS_LEN)?;
            let mut raw = [0u8; VLAN_IOCTL_ARGS_LEN];
            super::copy_from_user(&mut raw, arg as *const u8)?;
            let vcmd = i32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let dev1_end = raw[4..28].iter().position(|&b| b == 0).unwrap_or(24);
            let dev1 =
                core::str::from_utf8(&raw[4..4 + dev1_end]).map_err(|_| SyscallError::EINVAL)?;
            let ns_id = ns.id().0;

            match (cmd, vcmd) {
                (SIOCSIFVLAN, ADD_VLAN_CMD) => {
                    require_net_admin_in(&ns)?;
                    let vid = u32::from_ne_bytes([raw[28], raw[29], raw[30], raw[31]]);
                    if vid > u16::MAX as u32 {
                        return Err(SyscallError::EINVAL);
                    }
                    let mut digits = [0u8; 5];
                    let mut dlen = 0usize;
                    let mut n = vid;
                    if n == 0 {
                        digits[0] = b'0';
                        dlen = 1;
                    } else {
                        while n > 0 && dlen < digits.len() {
                            digits[dlen] = b'0' + (n % 10) as u8;
                            n /= 10;
                            dlen += 1;
                        }
                        digits[..dlen].reverse();
                    }
                    // Format `<dev1>.<vid>` without silent truncation; reject names > 15 bytes.
                    let total_name_len = dev1.len().saturating_add(1).saturating_add(dlen);
                    if total_name_len > 15 {
                        return Err(SyscallError::EINVAL);
                    }
                    let mut name_buf = [0u8; 16];
                    let mut pos = 0usize;
                    name_buf[..dev1.len()].copy_from_slice(dev1.as_bytes());
                    pos += dev1.len();
                    name_buf[pos] = b'.';
                    pos += 1;
                    name_buf[pos..pos + dlen].copy_from_slice(&digits[..dlen]);
                    pos += dlen;
                    let vlan_name =
                        core::str::from_utf8(&name_buf[..pos]).map_err(|_| SyscallError::EINVAL)?;
                    let map_vlan = |e: net::vlan::VlanError| match e {
                        net::vlan::VlanError::InvalidArg | net::vlan::VlanError::InvalidVlanId => {
                            SyscallError::EINVAL
                        }
                        net::vlan::VlanError::AlreadyExists => SyscallError::EEXIST,
                        net::vlan::VlanError::NotFound => SyscallError::ENODEV,
                        net::vlan::VlanError::NoMemory => SyscallError::ENOMEM,
                    };
                    let created_idx = if dev1 == "eth0" {
                        ns.with_eth0_config_lock(|| {
                            if !ns.has_physical_eth0() {
                                return Err(SyscallError::ENODEV);
                            }
                            if !ns.is_root() && ns.net_config().is_none() {
                                return Err(SyscallError::ENETDOWN);
                            }
                            net::vlan::create_vlan(
                                ns_id,
                                vlan_name,
                                IFINDEX_ETH0,
                                vid as u16,
                                net::EthAddr(ns.physical_eth0_mac()),
                                ns.eth0_mtu(),
                            )
                            .map_err(map_vlan)
                        })?
                    } else {
                        let (parent_idx, parent_mac, parent_mtu) =
                            if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, dev1) {
                                (v.ifindex, v.mac, v.mtu)
                            } else if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, dev1) {
                                if t.mode != net::tuntap::TunTapMode::Tap {
                                    return Err(SyscallError::EINVAL);
                                }
                                (t.ifindex, t.mac, t.mtu)
                            } else if net::bridge::bridge_name_exists_in_ns(ns_id, dev1) {
                                return Err(SyscallError::EINVAL);
                            } else {
                                return Err(SyscallError::ENODEV);
                            };
                        net::vlan::create_vlan(
                            ns_id, vlan_name, parent_idx, vid as u16, parent_mac, parent_mtu,
                        )
                        .map_err(map_vlan)?
                    };
                    if let Ok(snap) = net::vlan::lookup_vlan_by_index(ns_id, created_idx) {
                        crate::netlink::broadcast_vlan_link_event(ns_id, 16, &snap);
                    }
                    crate::netlink::emit_netdev_uevent(ns_id, "add", vlan_name, created_idx);
                    Ok(0)
                }
                (SIOCSIFVLAN, DEL_VLAN_CMD) => {
                    require_net_admin_in(&ns)?;
                    let snap = net::vlan::lookup_vlan_by_name(ns_id, dev1)
                        .map_err(|_| SyscallError::ENODEV)?;
                    let _retire_guard = net::vlan::delete_vlan(ns_id, snap.ifindex)
                        .map_err(|_| SyscallError::ENODEV)?;
                    ns.cleanup_deleted_ifindex(snap.ifindex);
                    crate::netlink::broadcast_vlan_link_event(ns_id, 17, &snap);
                    crate::netlink::emit_netdev_uevent(
                        ns_id,
                        "remove",
                        snap.name_str(),
                        snap.ifindex,
                    );
                    Ok(0)
                }
                (SIOCGIFVLAN, GET_VLAN_VID_CMD) => {
                    let snap = net::vlan::lookup_vlan_by_name(ns_id, dev1)
                        .map_err(|_| SyscallError::ENODEV)?;
                    raw[28..32].copy_from_slice(&(snap.vlan_id as u32).to_ne_bytes());
                    super::validate_user_ptr_mut(arg as *mut u8, VLAN_IOCTL_ARGS_LEN)?;
                    super::copy_to_user(arg as *mut u8, &raw)?;
                    Ok(0)
                }
                (SIOCGIFVLAN, GET_VLAN_REALDEV_NAME_CMD) => {
                    let snap = net::vlan::lookup_vlan_by_name(ns_id, dev1)
                        .map_err(|_| SyscallError::ENODEV)?;
                    raw[28..52].fill(0);
                    let parent_name_buf: [u8; 16];
                    let parent_name: &str = if snap.parent_ifindex == IFINDEX_ETH0 {
                        "eth0"
                    } else if let Ok(v) =
                        net::veth::lookup_veth_by_index(ns_id, snap.parent_ifindex)
                    {
                        let mut b = [0u8; 16];
                        let s = v.name.as_bytes();
                        let n = s.len().min(15);
                        b[..n].copy_from_slice(&s[..n]);
                        parent_name_buf = b;
                        core::str::from_utf8(&parent_name_buf[..n]).unwrap_or("")
                    } else if let Ok(br) =
                        net::bridge::lookup_bridge_by_index(ns_id, snap.parent_ifindex)
                    {
                        let mut b = [0u8; 16];
                        let s = br.name.as_bytes();
                        let n = s.len().min(15);
                        b[..n].copy_from_slice(&s[..n]);
                        parent_name_buf = b;
                        core::str::from_utf8(&parent_name_buf[..n]).unwrap_or("")
                    } else if let Ok(t) =
                        net::tuntap::lookup_tuntap_by_index(ns_id, snap.parent_ifindex)
                    {
                        let mut b = [0u8; 16];
                        let s = t.name.as_bytes();
                        let n = s.len().min(15);
                        b[..n].copy_from_slice(&s[..n]);
                        parent_name_buf = b;
                        core::str::from_utf8(&parent_name_buf[..n]).unwrap_or("")
                    } else {
                        return Err(SyscallError::ENODEV);
                    };
                    let pbytes = parent_name.as_bytes();
                    let n = pbytes.len().min(23);
                    raw[28..28 + n].copy_from_slice(&pbytes[..n]);
                    super::validate_user_ptr_mut(arg as *mut u8, VLAN_IOCTL_ARGS_LEN)?;
                    super::copy_to_user(arg as *mut u8, &raw)?;
                    Ok(0)
                }
                _ => Err(SyscallError::EINVAL),
            }
        }
        SIOCADDRT => {
            require_net_admin_in(&ns)?;
            let rt = read_rtentry(arg)?;
            let (entry, _gw) = parse_rtentry_to_route(&rt, &ns)?;
            ns.add_v4_route(entry).map(|_| 0).map_err(|e| {
                if (entry.ifindex == IFINDEX_ETH0 || net::is_virtual_ifindex(entry.ifindex))
                    && e == RouteError::NotFound
                {
                    SyscallError::ENODEV
                } else {
                    map_route_err(e)
                }
            })
        }
        SIOCDELRT => {
            require_net_admin_in(&ns)?;
            let rt = read_rtentry(arg)?;
            let (entry, gw) = parse_rtentry_to_route(&rt, &ns)?;
            ns.del_v4_route(entry.dst, entry.prefix_len, gw)
                .map(|_| 0)
                .map_err(map_route_err)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtentry_decode_and_broadcast_math() {
        let mut raw = [0u8; 120];
        let dst = encode_sockaddr_in_bytes([192, 168, 50, 0], 0);
        let gw = encode_sockaddr_in_bytes([10, 0, 2, 2], 0);
        let mask = encode_sockaddr_in_bytes([255, 255, 255, 0], 0);
        raw[8..24].copy_from_slice(&dst);
        raw[24..40].copy_from_slice(&gw);
        raw[40..56].copy_from_slice(&mask);
        raw[56..58].copy_from_slice(&(RTF_UP | RTF_GATEWAY).to_ne_bytes());
        raw[80..82].copy_from_slice(&11i16.to_ne_bytes());

        let rt = decode_rtentry_bytes(&raw);
        let (entry, parsed_gw) =
            parse_rtentry_to_route(&rt, &crate::net_namespace::ROOT_NET_NAMESPACE)
                .expect("parse rtentry");
        assert_eq!(entry.dst, Ipv4Addr([192, 168, 50, 0]));
        assert_eq!(entry.prefix_len, 24);
        assert_eq!(parsed_gw, Some(Ipv4Addr([10, 0, 2, 2])));
        assert_eq!(entry.metric, 10);
        assert_eq!(entry.ifindex, IFINDEX_ETH0);

        assert_eq!(
            compute_broadcast_v4(Ipv4Addr([10, 0, 2, 15]), 24),
            Ipv4Addr([10, 0, 2, 255])
        );
        assert_eq!(
            compute_broadcast_v4(Ipv4Addr([10, 83, 0, 5]), 26),
            Ipv4Addr([10, 83, 0, 63])
        );
    }
}
