//! Syscall Layer for `AF_PACKET`, `AF_INET` `SOCK_RAW`, and `/dev/net/tun` ioctls
//!
//! Bridges POSIX socket syscalls (`socket`, `bind`, `getsockname`, `sendto`,
//! `recvfrom`, `sendmsg`, `recvmsg`, `setsockopt`, `getsockopt`, `read`,
//! `write`) to [`crate::packet_sock`] and [`net::packet_sock`], and handles
//! `/dev/net/tun` control ioctls (`TUNSETIFF`, `TUNGETIFF`, `TUNSETPERSIST`,
//! `TUNGETFEATURES`).

use alloc::sync::Arc;
use mm::{AdmittedVec, HeapClass};

use super::*;
use crate::packet_sock::{self, map_packet_sock_err, PacketSocketState};
use crate::wait_key::{PollWaitGuard, WaitKey};

/// Linux `AF_PACKET` address family constant.
pub(super) const AF_PACKET: u32 = 17;
/// Linux `SOCK_RAW` / `SOCK_DGRAM` socket type constants.
const PKT_SOCK_DGRAM: u32 = 2;
const PKT_SOCK_RAW: u32 = 3;

/// Linux `MSG_*` flags supported on packet/raw sockets.
const PKT_MSG_PEEK: u32 = 0x02;
const PKT_MSG_TRUNC: u32 = 0x20;
const PKT_MSG_DONTWAIT: u32 = 0x40;
const PKT_MSG_NOSIGNAL: u32 = 0x4000;

/// Linux `SOL_SOCKET` / `IPPROTO_IP` option constants.
const PKT_SOL_SOCKET: i32 = 1;
const PKT_IPPROTO_IP: i32 = 0;
const PKT_SO_TYPE: i32 = 3;
const PKT_SO_ERROR: i32 = 4;
const PKT_SO_SNDBUF: i32 = 7;
const PKT_SO_RCVBUF: i32 = 8;
const PKT_SO_RCVTIMEO: i32 = 20;
const PKT_SO_PROTOCOL: i32 = 38;
const PKT_SO_DOMAIN: i32 = 39;

/// Build an authorized `lsm::ProcessCtx` for the current task (outside PCB lock).
fn current_lsm_process_ctx() -> Result<lsm::ProcessCtx, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (tgid, creds_arc) = {
        let proc = proc_arc.lock();
        (proc.tgid, proc.shared_credentials())
    };
    let auth = creds_arc.begin_authorization();
    let creds = auth.read();
    Ok(lsm::ProcessCtx::new(
        pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid,
    ))
}

/// Check whether `fd` in the current process refers to a `PacketSocketFile`.
pub(super) fn try_packet_handle_from_fd(
    fd: i32,
) -> Result<Option<(cap::CapId, u64, bool)>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let Some(pkt_file) = fd_obj.as_any().downcast_ref::<PacketSocketFile>() else {
        return Ok(None);
    };
    Ok(Some((
        pkt_file.cap_id_val(),
        pkt_file.packet_id,
        pkt_file.is_nonblocking_fast(),
    )))
}

/// Resolve, capability-check, and netns-isolate a `PacketSocketState` by `(cap_id, packet_id)`.
pub(super) fn resolve_packet_socket(
    cap_id: cap::CapId,
    packet_id: u64,
) -> Result<(cap::CapEntry, Arc<PacketSocketState>), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (entry, caller_ns_id) = {
        let proc = process.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        (entry, proc.net_ns.id())
    };
    match &entry.object {
        cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
        _ => return Err(SyscallError::ENOTSOCK),
    }
    let sock = packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?;
    if sock.net_ns_id() != caller_ns_id {
        return Err(SyscallError::EACCES);
    }
    Ok((entry, sock))
}

/// Shared socket creation/publication helper for `AF_PACKET` and `AF_INET` `SOCK_RAW`.
fn create_and_install_packet_socket(
    domain: u32,
    clean_ty: u32,
    protocol: u32,
    kind: net::packet_sock::PacketSockKind,
    eth_protocol_host: u16,
    cloexec: bool,
    nonblock: bool,
) -> SyscallResult {
    if !crate::net_namespace::current_has_net_raw() {
        return Err(SyscallError::EPERM);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (tgid, net_ns, cap_authority, credentials) = {
        let proc = process.lock();
        (
            proc.tgid,
            Arc::clone(&proc.net_ns),
            proc.capability_table_authority(),
            proc.shared_credentials(),
        )
    };

    let auth = credentials.begin_authorization();
    {
        let creds = auth.read();
        let task_ctx =
            lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid);
        let net_ctx = lsm::NetCtx {
            socket_id: 0,
            proto: protocol as u16,
            local: 0,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: None,
        };
        lsm::hook_net_socket(&task_ctx, &net_ctx).map_err(lsm_error_to_syscall)?;
    }

    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let sock = packet_sock::create_packet_socket_state(
        net_ns,
        domain,
        clean_ty,
        protocol,
        kind,
        eth_protocol_host,
        nonblock,
    )?;

    let rights = cap::CapRights::READ | cap::CapRights::WRITE | cap::CapRights::BIND;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::PacketSocket(cap::Socket::new(sock.id, sock.net_ns_id().raw())),
        rights,
        cap::CapFlags::empty(),
    );

    let install_res = {
        let mut proc = process.lock();
        let Some(fd) = proc.reserve_fd_with_cloexec(cloexec) else {
            drop(proc);
            drop(auth);
            packet_sock::remove_packet_socket(sock.id);
            return Err(SyscallError::EMFILE);
        };
        match prepare_cap_allocation_authorized(&mut proc, &cap_authority, auth) {
            Ok(capability) => {
                let cap_id = capability.cap_id();
                let grant = capability.install(cap_entry);
                let desc = descriptor.finalize(PacketSocketFile::new_with_sock(cap_id, &sock));
                if proc.install_reserved_fd(fd, desc).is_err() {
                    panic!("prepared AF_PACKET/SOCK_RAW FD publication invariant failed");
                }
                let audited = grant.audit();
                debug_assert_eq!(cap_id, audited);
                Ok(fd as usize)
            }
            Err(e) => {
                let _ = proc.cancel_fd_reservation(fd);
                Err(e)
            }
        }
    };

    match install_res {
        Ok(fd) => Ok(fd),
        Err(e) => {
            packet_sock::remove_packet_socket(sock.id);
            Err(e)
        }
    }
}

/// `socket(AF_PACKET, SOCK_RAW | SOCK_DGRAM | flags, protocol)`
pub(super) fn sys_packet_socket(type_: i32, protocol: i32) -> SyscallResult {
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    let kind = match clean_ty {
        PKT_SOCK_RAW => net::packet_sock::PacketSockKind::PacketRaw,
        PKT_SOCK_DGRAM => net::packet_sock::PacketSockKind::PacketDgram,
        _ => return Err(SyscallError::EPROTOTYPE),
    };
    // Linux passes `protocol` in network byte order (`htons(ETH_P_ALL)`, etc.).
    let proto_u16 = (protocol as u32) as u16;
    let eth_protocol_host = u16::from_be(proto_u16);
    create_and_install_packet_socket(
        AF_PACKET,
        clean_ty,
        proto_u16 as u32,
        kind,
        eth_protocol_host,
        cloexec,
        nonblock,
    )
}

/// `socket(AF_INET, SOCK_RAW | flags, protocol)`
pub(super) fn sys_inet_raw_socket(type_: i32, protocol: i32) -> SyscallResult {
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    if clean_ty != PKT_SOCK_RAW {
        return Err(SyscallError::EPROTOTYPE);
    }
    if protocol <= 0 || protocol > 255 {
        return Err(SyscallError::EPROTONOSUPPORT);
    }
    let proto_u8 = protocol as u8;
    let hdrincl = proto_u8 == net::packet_sock::IPPROTO_RAW;
    create_and_install_packet_socket(
        AF_INET,
        clean_ty,
        protocol as u32,
        net::packet_sock::PacketSockKind::InetRaw {
            proto: proto_u8,
            hdrincl,
        },
        0,
        cloexec,
        nonblock,
    )
}

/// Verify that `ifindex` exists inside `ns`.
fn verify_ifindex_in_ns(ns: &crate::net_namespace::NetNamespace, ifindex: u32) -> bool {
    let ns_id = ns.id().0;
    if ifindex == net::IFINDEX_LO {
        return true;
    }
    if ifindex == net::IFINDEX_ETH0 {
        return ns.has_physical_eth0();
    }
    if net::is_virtual_ifindex(ifindex) {
        return net::virtual_ifindex_exists_in_ns(ns_id, ifindex);
    }
    false
}

/// Return source MAC address for `ifindex` inside `ns`.
fn interface_mac_in_ns(ns: &crate::net_namespace::NetNamespace, ifindex: u32) -> net::EthAddr {
    let ns_id = ns.id().0;
    if net::veth::is_veth_ifindex(ifindex) {
        return net::veth::veth_mac(ns_id, ifindex).unwrap_or(net::EthAddr::ZERO);
    }
    if net::bridge::is_bridge_ifindex(ifindex) {
        return net::bridge::bridge_mac(ns_id, ifindex).unwrap_or(net::EthAddr::ZERO);
    }
    if net::tuntap::is_tuntap_ifindex(ifindex) {
        return net::tuntap::lookup_tuntap_by_index(ns_id, ifindex)
            .map(|s| s.mac)
            .unwrap_or(net::EthAddr::ZERO);
    }
    if net::vlan::is_vlan_ifindex(ifindex) {
        if let Some((mac, parent_ifindex)) = net::vlan::vlan_mac_and_parent(ns_id, ifindex) {
            if mac != net::EthAddr::ZERO {
                return mac;
            }
            if parent_ifindex != 0
                && parent_ifindex != ifindex
                && !net::vlan::is_vlan_ifindex(parent_ifindex)
            {
                return interface_mac_in_ns(ns, parent_ifindex);
            }
        }
        return net::EthAddr::ZERO;
    }
    if ifindex == net::IFINDEX_ETH0 {
        return net::EthAddr(ns.physical_eth0_mac());
    }
    net::EthAddr::ZERO
}

fn read_sockaddr_ll(
    addr: *const u8,
    addrlen: u32,
) -> Result<net::packet_sock::SockAddrLl, SyscallError> {
    if addr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if (addrlen as usize) < core::mem::size_of::<net::packet_sock::SockAddrLl>() {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(addr, core::mem::size_of::<net::packet_sock::SockAddrLl>())?;
    let mut raw = [0u8; 20];
    copy_from_user(&mut raw, addr)?;
    Ok(net::packet_sock::SockAddrLl {
        sll_family: u16::from_ne_bytes([raw[0], raw[1]]),
        sll_protocol: u16::from_ne_bytes([raw[2], raw[3]]),
        sll_ifindex: i32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
        sll_hatype: u16::from_ne_bytes([raw[8], raw[9]]),
        sll_pkttype: raw[10],
        sll_halen: raw[11],
        sll_addr: [
            raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
        ],
    })
}

fn write_sockaddr_ll(
    sa: &net::packet_sock::SockAddrLl,
    addr: *mut u8,
    addrlen: *mut u32,
) -> Result<(), SyscallError> {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(addrlen as *mut u8, 4)?;
    let mut len_raw = [0u8; 4];
    copy_from_user(&mut len_raw, addrlen as *const u8)?;
    let user_len_i32 = i32::from_ne_bytes(len_raw);
    if user_len_i32 < 0 {
        return Err(SyscallError::EINVAL);
    }
    let user_len = user_len_i32 as usize;

    let mut raw = [0u8; 20];
    raw[0..2].copy_from_slice(&sa.sll_family.to_ne_bytes());
    raw[2..4].copy_from_slice(&sa.sll_protocol.to_ne_bytes());
    raw[4..8].copy_from_slice(&sa.sll_ifindex.to_ne_bytes());
    raw[8..10].copy_from_slice(&sa.sll_hatype.to_ne_bytes());
    raw[10] = sa.sll_pkttype;
    raw[11] = sa.sll_halen;
    raw[12..20].copy_from_slice(&sa.sll_addr);

    let copy_len = user_len.min(raw.len());
    if copy_len > 0 {
        validate_user_ptr_mut(addr, copy_len)?;
        copy_to_user(addr, &raw[..copy_len])?;
    }
    copy_to_user(addrlen as *mut u8, &(raw.len() as u32).to_ne_bytes())?;
    Ok(())
}

fn read_sockaddr_in_ipv4(addr: *const u8, addrlen: u32) -> Result<net::Ipv4Addr, SyscallError> {
    if addr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if (addrlen as usize) < 16 {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(addr, 16)?;
    let mut raw = [0u8; 16];
    copy_from_user(&mut raw, addr)?;
    let family = u16::from_ne_bytes([raw[0], raw[1]]);
    if family as u32 != AF_INET {
        return Err(SyscallError::EAFNOSUPPORT);
    }
    Ok(net::Ipv4Addr([raw[4], raw[5], raw[6], raw[7]]))
}

fn write_sockaddr_in_ipv4(
    ip: net::Ipv4Addr,
    addr: *mut u8,
    addrlen: *mut u32,
) -> Result<(), SyscallError> {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(addrlen as *mut u8, 4)?;
    let mut len_raw = [0u8; 4];
    copy_from_user(&mut len_raw, addrlen as *const u8)?;
    let user_len_i32 = i32::from_ne_bytes(len_raw);
    if user_len_i32 < 0 {
        return Err(SyscallError::EINVAL);
    }
    let user_len = user_len_i32 as usize;

    let mut raw = [0u8; 16];
    raw[0..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
    raw[4..8].copy_from_slice(&ip.0);
    let copy_len = user_len.min(raw.len());
    if copy_len > 0 {
        validate_user_ptr_mut(addr, copy_len)?;
        copy_to_user(addr, &raw[..copy_len])?;
    }
    copy_to_user(addrlen as *mut u8, &(raw.len() as u32).to_ne_bytes())?;
    Ok(())
}

/// `bind(fd, addr, addrlen)` for `AF_PACKET` and `AF_INET` `SOCK_RAW`.
pub(super) fn sys_packet_bind(
    cap_id: cap::CapId,
    packet_id: u64,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_packet_socket(cap_id, packet_id)?;
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_bind(&task_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let (_, kind, _, _, _) =
        net::packet_sock::get_packet_socket_info(sock.id).ok_or(SyscallError::EBADF)?;

    match kind {
        net::packet_sock::PacketSockKind::PacketRaw
        | net::packet_sock::PacketSockKind::PacketDgram => {
            let sa = read_sockaddr_ll(addr, addrlen)?;
            if sa.sll_family != net::packet_sock::AF_PACKET {
                return Err(SyscallError::EINVAL);
            }
            if sa.sll_ifindex < 0 {
                return Err(SyscallError::EINVAL);
            }
            let ifindex = sa.sll_ifindex as u32;
            if ifindex != 0 && !verify_ifindex_in_ns(&sock.net_ns, ifindex) {
                return Err(SyscallError::ENODEV);
            }
            let proto_host = u16::from_be(sa.sll_protocol);
            net::packet_sock::bind_packet_ll(sock.id, ifindex, proto_host)
                .map_err(map_packet_sock_err)?;
            Ok(0)
        }
        net::packet_sock::PacketSockKind::InetRaw { .. } => {
            let ip = read_sockaddr_in_ipv4(addr, addrlen)?;
            let ns_id = sock.net_ns.id().0;
            if !ip.is_unspecified()
                && !ip.is_loopback()
                && !net::stack::is_local_virtual_ip(ns_id, ip)
            {
                let eth0_ip = if sock.net_ns.has_physical_eth0() {
                    sock.net_ns
                        .net_config()
                        .or_else(|| (ns_id == 0).then(net::network_config))
                        .map(|c| c.our_ip)
                } else {
                    None
                };
                if eth0_ip != Some(ip) {
                    return Err(SyscallError::EADDRNOTAVAIL);
                }
            }
            net::packet_sock::bind_raw_ipv4(sock.id, ip).map_err(map_packet_sock_err)?;
            Ok(0)
        }
    }
}

pub(super) fn sys_packet_bind_for_process(
    process_arc: &ProcessArc,
    cap_id: cap::CapId,
    packet_id: u64,
    addr_ptr: usize,
    addrlen: u32,
    copy_addr: &mut dyn FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    let (entry, caller_ns_id, task_ctx) = {
        let proc = process_arc.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let task_ctx = lsm_process_ctx_from_credentials(&proc, &creds);
        drop(creds);
        (entry, proc.net_ns.id(), task_ctx)
    };
    let sock = packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?;
    if sock.net_ns_id() != caller_ns_id {
        return Err(SyscallError::EACCES);
    }
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_bind(&task_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let (_, kind, _, _, _) =
        net::packet_sock::get_packet_socket_info(sock.id).ok_or(SyscallError::EBADF)?;

    match kind {
        net::packet_sock::PacketSockKind::PacketRaw
        | net::packet_sock::PacketSockKind::PacketDgram => {
            if addr_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            if (addrlen as usize) < core::mem::size_of::<net::packet_sock::SockAddrLl>() {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 20];
            copy_addr(addr_ptr, &mut raw)?;
            let sa = net::packet_sock::SockAddrLl {
                sll_family: u16::from_ne_bytes([raw[0], raw[1]]),
                sll_protocol: u16::from_ne_bytes([raw[2], raw[3]]),
                sll_ifindex: i32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
                sll_hatype: u16::from_ne_bytes([raw[8], raw[9]]),
                sll_pkttype: raw[10],
                sll_halen: raw[11],
                sll_addr: [
                    raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
                ],
            };
            if sa.sll_family != net::packet_sock::AF_PACKET {
                return Err(SyscallError::EINVAL);
            }
            if sa.sll_ifindex < 0 {
                return Err(SyscallError::EINVAL);
            }
            let ifindex = sa.sll_ifindex as u32;
            if ifindex != 0 && !verify_ifindex_in_ns(&sock.net_ns, ifindex) {
                return Err(SyscallError::ENODEV);
            }
            let proto_host = u16::from_be(sa.sll_protocol);
            net::packet_sock::bind_packet_ll(sock.id, ifindex, proto_host)
                .map_err(map_packet_sock_err)?;
            Ok(0)
        }
        net::packet_sock::PacketSockKind::InetRaw { .. } => {
            if addr_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            if (addrlen as usize) < 16 {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 16];
            copy_addr(addr_ptr, &mut raw)?;
            let family = u16::from_ne_bytes([raw[0], raw[1]]);
            if family as u32 != AF_INET {
                return Err(SyscallError::EAFNOSUPPORT);
            }
            let ip = net::Ipv4Addr([raw[4], raw[5], raw[6], raw[7]]);
            let ns_id = sock.net_ns.id().0;
            if !ip.is_unspecified()
                && !ip.is_loopback()
                && !net::stack::is_local_virtual_ip(ns_id, ip)
            {
                let eth0_ip = if sock.net_ns.has_physical_eth0() {
                    sock.net_ns
                        .net_config()
                        .or_else(|| (ns_id == 0).then(net::network_config))
                        .map(|c| c.our_ip)
                } else {
                    None
                };
                if eth0_ip != Some(ip) {
                    return Err(SyscallError::EADDRNOTAVAIL);
                }
            }
            net::packet_sock::bind_raw_ipv4(sock.id, ip).map_err(map_packet_sock_err)?;
            Ok(0)
        }
    }
}

/// Build the Linux `sockaddr_ll` returned by `getsockname(2)` for an
/// `AF_PACKET` socket bound to `(ns_id, eth_proto, bound_ifindex)`.
fn build_packet_getsockname_ll(
    net_ns: &crate::net_namespace::NetNamespace,
    ns_id: u64,
    eth_proto: u16,
    bound_ifindex: u32,
) -> net::packet_sock::SockAddrLl {
    let live_bound = bound_ifindex != 0 && bound_ifindex != net::packet_sock::DEAD_IFINDEX;
    let is_l3_tun = live_bound
        && net::tuntap::is_tuntap_ifindex(bound_ifindex)
        && !net::tuntap::is_tuntap_tap_in_ns(ns_id, bound_ifindex);
    let mac = if live_bound && !is_l3_tun {
        interface_mac_in_ns(net_ns, bound_ifindex)
    } else {
        net::EthAddr::ZERO
    };
    let mut sll_addr = [0u8; 8];
    sll_addr[0..6].copy_from_slice(&mac.0);
    net::packet_sock::SockAddrLl {
        sll_family: net::packet_sock::AF_PACKET,
        sll_protocol: eth_proto.to_be(),
        sll_ifindex: bound_ifindex as i32,
        sll_hatype: if bound_ifindex == net::IFINDEX_LO {
            net::packet_sock::ARPHRD_LOOPBACK
        } else if bound_ifindex == net::packet_sock::DEAD_IFINDEX {
            0
        } else if is_l3_tun {
            net::packet_sock::ARPHRD_NONE
        } else {
            net::packet_sock::ARPHRD_ETHER
        },
        sll_pkttype: 0,
        sll_halen: if is_l3_tun || bound_ifindex == net::packet_sock::DEAD_IFINDEX {
            0
        } else {
            6
        },
        sll_addr,
    }
}

/// `getsockname(fd, addr, addrlen)` for `AF_PACKET` and `AF_INET` `SOCK_RAW`.
pub(super) fn sys_packet_getsockname(
    sock: Arc<PacketSocketState>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    let (ns_id, kind, eth_proto, bound_ifindex, bound_ipv4) =
        net::packet_sock::get_packet_socket_info(sock.id).ok_or(SyscallError::EBADF)?;
    match kind {
        net::packet_sock::PacketSockKind::PacketRaw
        | net::packet_sock::PacketSockKind::PacketDgram => {
            let sa = build_packet_getsockname_ll(&sock.net_ns, ns_id, eth_proto, bound_ifindex);
            write_sockaddr_ll(&sa, addr, addrlen)?;
            Ok(0)
        }
        net::packet_sock::PacketSockKind::InetRaw { .. } => {
            write_sockaddr_in_ipv4(bound_ipv4, addr, addrlen)?;
            Ok(0)
        }
    }
}

/// Compute RFC 1071 16-bit one's-complement IPv4 header checksum.
fn ipv4_header_checksum(hdr: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i + 1 < hdr.len() {
        if i != 10 {
            sum += u16::from_be_bytes([hdr[i], hdr[i + 1]]) as u32;
        }
        i += 2;
    }
    if i < hdr.len() {
        sum += (hdr[i] as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// Core send routine shared by `sendto`, `sendmsg`, and `write` on packet/raw sockets.
pub(super) fn send_packet_buffer(
    sock: &PacketSocketState,
    data: &[u8],
    dest_addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if data.is_empty() || data.len() > net::packet_sock::MAX_PACKET_FRAME_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let (ns_id, kind, eth_protocol, bound_ifindex, bound_ipv4) =
        net::packet_sock::get_packet_socket_info(sock.id).ok_or(SyscallError::EBADF)?;

    match kind {
        net::packet_sock::PacketSockKind::PacketRaw => {
            let target_ifindex = if !dest_addr.is_null() && addrlen > 0 {
                let sa = read_sockaddr_ll(dest_addr, addrlen)?;
                if sa.sll_family != net::packet_sock::AF_PACKET || sa.sll_ifindex <= 0 {
                    return Err(SyscallError::EINVAL);
                }
                sa.sll_ifindex as u32
            } else if bound_ifindex != 0 {
                bound_ifindex
            } else {
                return Err(SyscallError::EDESTADDRREQ);
            };
            if !verify_ifindex_in_ns(&sock.net_ns, target_ifindex) {
                return Err(SyscallError::ENODEV);
            }
            net::stack::transmit_packet_frame(ns_id, target_ifindex, data).map_err(
                |e| match e {
                    net::TxError::InvalidBuffer => SyscallError::EINVAL,
                    net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
                    net::TxError::LinkDown => SyscallError::ENETDOWN,
                    net::TxError::FirewallDenied => SyscallError::EPERM,
                    net::TxError::QueueFull => SyscallError::ENOBUFS,
                    net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
                    _ => SyscallError::EIO,
                },
            )?;
            Ok(data.len())
        }
        net::packet_sock::PacketSockKind::PacketDgram => {
            let (target_ifindex, dst_mac, proto_host) = if !dest_addr.is_null() && addrlen > 0 {
                let sa = read_sockaddr_ll(dest_addr, addrlen)?;
                if sa.sll_family != net::packet_sock::AF_PACKET || sa.sll_ifindex <= 0 {
                    return Err(SyscallError::EINVAL);
                }
                let p = u16::from_be(sa.sll_protocol);
                let eff_proto = if p != 0 { p } else { eth_protocol };
                let mac = net::EthAddr([
                    sa.sll_addr[0],
                    sa.sll_addr[1],
                    sa.sll_addr[2],
                    sa.sll_addr[3],
                    sa.sll_addr[4],
                    sa.sll_addr[5],
                ]);
                (sa.sll_ifindex as u32, mac, eff_proto)
            } else {
                return Err(SyscallError::EDESTADDRREQ);
            };
            if !verify_ifindex_in_ns(&sock.net_ns, target_ifindex) {
                return Err(SyscallError::ENODEV);
            }
            let is_l3_tun = net::tuntap::is_tuntap_ifindex(target_ifindex)
                && !net::tuntap::is_tuntap_tap_in_ns(ns_id, target_ifindex);
            if is_l3_tun {
                net::stack::transmit_packet_frame(ns_id, target_ifindex, data).map_err(
                    |e| match e {
                        net::TxError::InvalidBuffer => SyscallError::EINVAL,
                        net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
                        net::TxError::LinkDown => SyscallError::ENETDOWN,
                        net::TxError::FirewallDenied => SyscallError::EPERM,
                        net::TxError::QueueFull => SyscallError::ENOBUFS,
                        net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
                        _ => SyscallError::EIO,
                    },
                )?;
                return Ok(data.len());
            }
            let src_mac = interface_mac_in_ns(&sock.net_ns, target_ifindex);
            let mut frame = AdmittedVec::new(HeapClass::SocketPayload);
            let total = 14usize
                .checked_add(data.len())
                .ok_or(SyscallError::EMSGSIZE)?;
            frame
                .try_reserve_exact(total)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut hdr = [0u8; 14];
            hdr[0..6].copy_from_slice(&dst_mac.0);
            hdr[6..12].copy_from_slice(&src_mac.0);
            hdr[12..14].copy_from_slice(&proto_host.to_be_bytes());
            frame
                .try_extend_from_slice(&hdr)
                .map_err(|_| SyscallError::ENOMEM)?;
            frame
                .try_extend_from_slice(data)
                .map_err(|_| SyscallError::ENOMEM)?;
            net::stack::transmit_packet_frame(ns_id, target_ifindex, frame.as_slice()).map_err(
                |e| match e {
                    net::TxError::InvalidBuffer => SyscallError::EINVAL,
                    net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
                    net::TxError::LinkDown => SyscallError::ENETDOWN,
                    net::TxError::FirewallDenied => SyscallError::EPERM,
                    net::TxError::QueueFull => SyscallError::ENOBUFS,
                    net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
                    _ => SyscallError::EIO,
                },
            )?;
            Ok(data.len())
        }
        net::packet_sock::PacketSockKind::InetRaw { proto, hdrincl } => {
            if hdrincl {
                if data.len() < 20 || data.len() > 65535 {
                    return Err(SyscallError::EINVAL);
                }
                let ver = data[0] >> 4;
                let ihl = ((data[0] & 0x0F) as usize) * 4;
                if ver != 4 || ihl < 20 || ihl > data.len() {
                    return Err(SyscallError::EINVAL);
                }
                let mut pkt = AdmittedVec::new(HeapClass::SocketPayload);
                pkt.try_reserve_exact(data.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                pkt.try_extend_from_slice(data)
                    .map_err(|_| SyscallError::ENOMEM)?;
                // Fill total length & checksum in network byte order (matching Linux IP_HDRINCL).
                let total_be = (data.len() as u16).to_be_bytes();
                let s = pkt.as_mut_slice();
                s[2] = total_be[0];
                s[3] = total_be[1];
                if s[12..16] == [0, 0, 0, 0] {
                    let dst_ip = net::Ipv4Addr([s[16], s[17], s[18], s[19]]);
                    let src_ip = if !bound_ipv4.is_unspecified() {
                        bound_ipv4
                    } else {
                        net::stack::select_source_ip(None, dst_ip, ns_id)
                    };
                    s[12..16].copy_from_slice(&src_ip.0);
                }
                let csum = ipv4_header_checksum(&s[..ihl]);
                let csum_be = csum.to_be_bytes();
                s[10] = csum_be[0];
                s[11] = csum_be[1];

                net::stack::transmit_raw_ipv4(ns_id, pkt.as_slice()).map_err(|e| match e {
                    net::TxError::InvalidBuffer => SyscallError::EINVAL,
                    net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
                    net::TxError::LinkDown => SyscallError::ENETUNREACH,
                    net::TxError::FirewallDenied => SyscallError::EPERM,
                    net::TxError::QueueFull => SyscallError::ENOBUFS,
                    net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
                    _ => SyscallError::EIO,
                })?;
                Ok(data.len())
            } else {
                if dest_addr.is_null() || addrlen == 0 {
                    return Err(SyscallError::EDESTADDRREQ);
                }
                let dst_ip = read_sockaddr_in_ipv4(dest_addr, addrlen)?;
                let total_len = 20usize
                    .checked_add(data.len())
                    .ok_or(SyscallError::EMSGSIZE)?;
                if total_len > 65535 {
                    return Err(SyscallError::EMSGSIZE);
                }
                let src_ip = if !bound_ipv4.is_unspecified() {
                    bound_ipv4
                } else {
                    net::stack::select_source_ip(None, dst_ip, ns_id)
                };
                if src_ip.is_unspecified() {
                    return Err(SyscallError::ENETUNREACH);
                }
                let mut hdr = [0u8; 20];
                hdr[0] = 0x45;
                hdr[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
                hdr[8] = 64; // default TTL
                hdr[9] = proto;
                hdr[12..16].copy_from_slice(&src_ip.0);
                hdr[16..20].copy_from_slice(&dst_ip.0);
                let csum = ipv4_header_checksum(&hdr);
                hdr[10..12].copy_from_slice(&csum.to_be_bytes());

                let mut pkt = AdmittedVec::new(HeapClass::SocketPayload);
                pkt.try_reserve_exact(total_len)
                    .map_err(|_| SyscallError::ENOMEM)?;
                pkt.try_extend_from_slice(&hdr)
                    .map_err(|_| SyscallError::ENOMEM)?;
                pkt.try_extend_from_slice(data)
                    .map_err(|_| SyscallError::ENOMEM)?;

                net::stack::transmit_raw_ipv4(ns_id, pkt.as_slice()).map_err(|e| match e {
                    net::TxError::InvalidBuffer => SyscallError::EINVAL,
                    net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
                    net::TxError::LinkDown => SyscallError::ENETUNREACH,
                    net::TxError::FirewallDenied => SyscallError::EPERM,
                    net::TxError::QueueFull => SyscallError::ENOBUFS,
                    net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
                    _ => SyscallError::EIO,
                })?;
                Ok(data.len())
            }
        }
    }
}

/// `sendto(fd, buf, len, flags, dest_addr, addrlen)` for packet/raw sockets.
pub(super) fn sys_packet_sendto(
    cap_id: cap::CapId,
    sock: Arc<PacketSocketState>,
    buf: *const u8,
    len: usize,
    flags: u32,
    dest_addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if flags & !(PKT_MSG_DONTWAIT | PKT_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if len == 0 || len > net::packet_sock::MAX_PACKET_FRAME_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_send(&task_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    validate_user_ptr(buf, len)?;
    let mut kbuf = AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, len)
        .map_err(|_| SyscallError::ENOMEM)?;
    copy_from_user(kbuf.as_mut_slice(), buf)?;
    send_packet_buffer(&sock, kbuf.as_slice(), dest_addr, addrlen)
}

/// Shared transactional blocking receive loop for `AF_PACKET` and `AF_INET`
/// `SOCK_RAW` sockets.
///
/// Honors `O_NONBLOCK`/`MSG_DONTWAIT`, `SO_RCVTIMEO` (monotonic deadline ->
/// `EAGAIN`), `EINTR` on pending signals, and rolls the packet back to the
/// front of the socket's RX queue if `commit` returns an error (e.g. `EFAULT`).
pub(super) fn packet_recv_with_commit_blocking<T, F>(
    sock: &PacketSocketState,
    dst: &mut [u8],
    peek: bool,
    dontwait: bool,
    mut commit: F,
) -> Result<T, SyscallError>
where
    F: FnMut(&[u8], usize, net::packet_sock::CapturedMeta) -> Result<T, SyscallError>,
{
    let deadline_ns: Option<u64> = if dontwait {
        None
    } else {
        let us = sock.rcvtimeo_us();
        if us > 0 {
            Some(crate::time::monotonic_ns().saturating_add(us.saturating_mul(1000)))
        } else {
            None
        }
    };
    let key = WaitKey::PacketSocket(sock.id);

    loop {
        if sock.is_closed() {
            return Err(SyscallError::EBADF);
        }
        match net::packet_sock::recv_packet_socket_with_commit(
            sock.id,
            dst,
            peek,
            |slice, orig_len, meta| commit(slice, orig_len, meta),
        ) {
            Ok(val) => return Ok(val),
            Err(Err(commit_err)) => return Err(commit_err),
            Err(Ok(net::packet_sock::PacketSockError::WouldBlock)) => {
                if dontwait {
                    return Err(SyscallError::EAGAIN);
                }
                if current_pid().is_some_and(crate::signal::has_pending_signals) {
                    return Err(SyscallError::EINTR);
                }
                let rem_ns = if let Some(dl) = deadline_ns {
                    let now = crate::time::monotonic_ns();
                    if now >= dl {
                        return Err(SyscallError::EAGAIN);
                    }
                    Some(dl.saturating_sub(now))
                } else {
                    None
                };
                if let Some(wait_guard) = PollWaitGuard::try_acquire(&[key]) {
                    wait_guard.prepare_scan();
                    // Recheck after registration: close may have notified
                    // between WouldBlock and prepare_scan.
                    if sock.is_closed() {
                        return Err(SyscallError::EBADF);
                    }
                    if net::packet_sock::packet_socket_has_rx(sock.id) {
                        continue;
                    }
                    if current_pid().is_some_and(crate::signal::has_pending_signals) {
                        return Err(SyscallError::EINTR);
                    }
                    let outcome = wait_guard.wait_with_timeout(rem_ns);
                    if sock.is_closed() {
                        return Err(SyscallError::EBADF);
                    }
                    match outcome {
                        net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                        net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                        net::WaitOutcome::Woken
                        | net::WaitOutcome::Closed
                        | net::WaitOutcome::NoProcess => {}
                    }
                } else {
                    crate::scheduler_hook::force_reschedule();
                }
            }
            Err(Ok(err)) => return Err(map_packet_sock_err(err)),
        }
    }
}

/// `recvfrom(fd, buf, len, flags, src_addr, addrlen)` for packet/raw sockets.
pub(super) fn sys_packet_recvfrom(
    cap_id: cap::CapId,
    sock: Arc<PacketSocketState>,
    nonblock: bool,
    buf: *mut u8,
    len: usize,
    flags: u32,
    src_addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if flags & !(PKT_MSG_PEEK | PKT_MSG_TRUNC | PKT_MSG_DONTWAIT | PKT_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(&task_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let peek = (flags & PKT_MSG_PEEK) != 0;
    let trunc_ret = (flags & PKT_MSG_TRUNC) != 0;
    let dontwait = nonblock || (flags & PKT_MSG_DONTWAIT) != 0;

    let copy_cap = len.min(net::packet_sock::MAX_PACKET_FRAME_BYTES);
    let mut kbuf = if copy_cap > 0 {
        validate_user_ptr_mut(buf, copy_cap)?;
        AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, copy_cap)
            .map_err(|_| SyscallError::ENOMEM)?
    } else {
        AdmittedVec::new(HeapClass::SocketPayload)
    };

    packet_recv_with_commit_blocking(
        &sock,
        kbuf.as_mut_slice(),
        peek,
        dontwait,
        |slice, orig_len, meta| {
            if !slice.is_empty() {
                copy_to_user(buf, slice)?;
            }
            if !src_addr.is_null() {
                if sock.domain == AF_PACKET {
                    let mut sll_addr = [0u8; 8];
                    sll_addr[0..6].copy_from_slice(&meta.src_mac.0);
                    let sa = net::packet_sock::SockAddrLl {
                        sll_family: net::packet_sock::AF_PACKET,
                        sll_protocol: meta.protocol_be,
                        sll_ifindex: meta.ifindex as i32,
                        sll_hatype: meta.hatype,
                        sll_pkttype: meta.pkttype,
                        sll_halen: if meta.hatype == net::packet_sock::ARPHRD_NONE {
                            0
                        } else {
                            6
                        },
                        sll_addr,
                    };
                    write_sockaddr_ll(&sa, src_addr, addrlen)?;
                } else {
                    write_sockaddr_in_ipv4(meta.src_ipv4, src_addr, addrlen)?;
                }
            }
            Ok(if trunc_ret { orig_len } else { slice.len() })
        },
    )
}

/// `sendmsg(fd, msg, flags)` for packet/raw sockets using an already-resolved
/// socket snapshot (`#449` kc-socket-syscalls-15: zero extra `Process` locks).
pub(super) fn sys_packet_sendmsg_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<PacketSocketState>,
    task_ctx: &lsm::ProcessCtx,
    msg: *const MsgHdr,
    flags: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(PKT_MSG_DONTWAIT | PKT_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let hdr = read_msghdr_from_user(msg)?;
    if hdr.msg_controllen != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
    let total_len = iovec_total_len(&iov_array)?;
    if total_len == 0 || total_len > net::packet_sock::MAX_PACKET_FRAME_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_send(task_ctx, &lsm_ctx, total_len).map_err(lsm_error_to_syscall)?;

    let mut flat = AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, total_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut off = 0usize;
    for iov in iov_array.iter() {
        if iov.iov_len == 0 {
            continue;
        }
        validate_user_ptr(iov.iov_base as *const u8, iov.iov_len)?;
        copy_from_user(
            &mut flat.as_mut_slice()[off..off + iov.iov_len],
            iov.iov_base as *const u8,
        )?;
        off += iov.iov_len;
    }
    send_packet_buffer(sock, flat.as_slice(), hdr.msg_name, hdr.msg_namelen)
}

/// `recvmsg(fd, msg, flags)` for packet/raw sockets using an already-resolved
/// socket snapshot (`#449` kc-socket-syscalls-15: zero extra `Process` locks).
pub(super) fn sys_packet_recvmsg_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<PacketSocketState>,
    nonblock: bool,
    task_ctx: &lsm::ProcessCtx,
    msg: *mut MsgHdr,
    flags: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(PKT_MSG_PEEK | PKT_MSG_TRUNC | PKT_MSG_DONTWAIT | PKT_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut hdr = read_msghdr_from_user(msg as *const MsgHdr)?;
    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
    let total_cap = iovec_total_len(&iov_array)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(task_ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;

    let copy_cap = total_cap.min(net::packet_sock::MAX_PACKET_FRAME_BYTES);
    let mut kbuf = if copy_cap > 0 {
        AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, copy_cap)
            .map_err(|_| SyscallError::ENOMEM)?
    } else {
        AdmittedVec::new(HeapClass::SocketPayload)
    };

    let peek = (flags & PKT_MSG_PEEK) != 0;
    let trunc_ret = (flags & PKT_MSG_TRUNC) != 0;
    let dontwait = nonblock || (flags & PKT_MSG_DONTWAIT) != 0;

    packet_recv_with_commit_blocking(
        sock,
        kbuf.as_mut_slice(),
        peek,
        dontwait,
        |slice, orig_len, meta| {
            let mut rem = slice;
            for iov in iov_array.iter() {
                if rem.is_empty() {
                    break;
                }
                let n = rem.len().min(iov.iov_len);
                if n > 0 {
                    validate_user_ptr_mut(iov.iov_base as *mut u8, n)?;
                    copy_to_user(iov.iov_base as *mut u8, &rem[..n])?;
                    rem = &rem[n..];
                }
            }

            let out_namelen = if !hdr.msg_name.is_null() {
                if sock.domain == AF_PACKET {
                    let mut sll_addr = [0u8; 8];
                    sll_addr[0..6].copy_from_slice(&meta.src_mac.0);
                    let sa = net::packet_sock::SockAddrLl {
                        sll_family: net::packet_sock::AF_PACKET,
                        sll_protocol: meta.protocol_be,
                        sll_ifindex: meta.ifindex as i32,
                        sll_hatype: meta.hatype,
                        sll_pkttype: meta.pkttype,
                        sll_halen: if meta.hatype == net::packet_sock::ARPHRD_NONE {
                            0
                        } else {
                            6
                        },
                        sll_addr,
                    };
                    let mut raw = [0u8; 20];
                    raw[0..2].copy_from_slice(&sa.sll_family.to_ne_bytes());
                    raw[2..4].copy_from_slice(&sa.sll_protocol.to_ne_bytes());
                    raw[4..8].copy_from_slice(&sa.sll_ifindex.to_ne_bytes());
                    raw[8..10].copy_from_slice(&sa.sll_hatype.to_ne_bytes());
                    raw[10] = sa.sll_pkttype;
                    raw[11] = sa.sll_halen;
                    raw[12..20].copy_from_slice(&sa.sll_addr);
                    let n = (hdr.msg_namelen as usize).min(raw.len());
                    if n > 0 {
                        validate_user_ptr_mut(hdr.msg_name as *mut u8, n)?;
                        copy_to_user(hdr.msg_name as *mut u8, &raw[..n])?;
                    }
                    Some(raw.len() as u32)
                } else {
                    let mut raw = [0u8; 16];
                    raw[0..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
                    raw[4..8].copy_from_slice(&meta.src_ipv4.0);
                    let n = (hdr.msg_namelen as usize).min(raw.len());
                    if n > 0 {
                        validate_user_ptr_mut(hdr.msg_name as *mut u8, n)?;
                        copy_to_user(hdr.msg_name as *mut u8, &raw[..n])?;
                    }
                    Some(raw.len() as u32)
                }
            } else {
                None
            };
            let out_flags = if orig_len > slice.len() {
                PKT_MSG_TRUNC as i32
            } else {
                0
            };
            write_msghdr_out_fields(msg, out_namelen, out_flags)?;
            Ok(if trunc_ret { orig_len } else { slice.len() })
        },
    )
}

/// `setsockopt(fd, level, optname, optval, optlen)` for packet/raw sockets.
pub(super) fn sys_packet_setsockopt(
    cap_id: cap::CapId,
    sock: Arc<PacketSocketState>,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
) -> SyscallResult {
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_setsockopt(&task_ctx, &lsm_ctx, level, optname).map_err(lsm_error_to_syscall)?;

    if (optlen as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    let read_i32_opt = || -> Result<i32, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 4 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(optval, 4)?;
        let mut raw = [0u8; 4];
        copy_from_user(&mut raw, optval)?;
        Ok(i32::from_ne_bytes(raw))
    };

    match (level, optname) {
        (PKT_SOL_SOCKET, SO_SNDLOWAT) if sock.domain == AF_INET => {
            socket::reject_sndlowat_option(optlen, read_i32_opt)
        }
        (PKT_SOL_SOCKET, SO_LINGER) if sock.domain == AF_INET => {
            socket::set_linger_option(&sock.linger, optlen, |bytes| copy_from_user(bytes, optval))
        }
        (PKT_SOL_SOCKET, SO_DETACH_BPF) => {
            net::packet_sock::set_packet_socket_bpf_filter(sock.id, None).map_err(
                |err| match err {
                    net::packet_sock::PacketSockError::NotFound => SyscallError::ENOENT,
                    other => map_packet_sock_err(other),
                },
            )?;
            Ok(0)
        }
        (PKT_SOL_SOCKET, SO_ATTACH_FILTER) => {
            let filter = uring_security::build_socket_cbpf_filter_from_user(optval, optlen)?;
            net::packet_sock::set_packet_socket_bpf_filter(sock.id, Some(filter))
                .map_err(map_packet_sock_err)?;
            Ok(0)
        }
        (PKT_SOL_SOCKET, SO_ATTACH_BPF) => {
            let prog_fd = read_i32_opt()?;
            let filter = uring_security::build_socket_bpf_filter_from_fd(prog_fd)?;
            net::packet_sock::set_packet_socket_bpf_filter(sock.id, Some(filter))
                .map_err(map_packet_sock_err)?;
            Ok(0)
        }
        (PKT_SOL_SOCKET, PKT_SO_RCVTIMEO) => {
            if optval.is_null() {
                return Err(SyscallError::EFAULT);
            }
            if (optlen as usize) < 16 {
                return Err(SyscallError::EINVAL);
            }
            validate_user_ptr(optval, 16)?;
            let mut tv = [0u8; 16];
            copy_from_user(&mut tv, optval)?;
            let tv_sec =
                i64::from_ne_bytes([tv[0], tv[1], tv[2], tv[3], tv[4], tv[5], tv[6], tv[7]]);
            let tv_usec =
                i64::from_ne_bytes([tv[8], tv[9], tv[10], tv[11], tv[12], tv[13], tv[14], tv[15]]);
            if tv_sec < 0 || !(0..1_000_000).contains(&tv_usec) {
                return Err(SyscallError::EINVAL);
            }
            let total_us = (tv_sec as u64)
                .saturating_mul(1_000_000)
                .saturating_add(tv_usec as u64);
            sock.set_rcvtimeo_us(total_us);
            Ok(0)
        }
        (PKT_IPPROTO_IP, net::packet_sock::IP_HDRINCL) => {
            if sock.domain != AF_INET {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            net::packet_sock::set_raw_hdrincl(sock.id, val != 0).map_err(map_packet_sock_err)?;
            Ok(0)
        }
        // No legacy iptables backend. Reject before checking CAP_NET_ADMIN or reading optval.
        (PKT_IPPROTO_IP, IPT_SO_SET_REPLACE | IPT_SO_SET_ADD_COUNTERS) => {
            Err(SyscallError::ENOPROTOOPT)
        }
        (PKT_SOL_SOCKET, SO_BROADCAST) => {
            set_broadcast_opt(read_i32_opt(), |enabled| sock.set_broadcast(enabled))
        }
        (PKT_SOL_SOCKET, PKT_SO_RCVBUF) => {
            let val = read_i32_opt()?;
            sock.set_rcvbuf((val.max(0) as u32).saturating_mul(2));
            Ok(0)
        }
        (PKT_SOL_SOCKET, PKT_SO_SNDBUF) => {
            let val = read_i32_opt()?;
            sock.set_sndbuf((val.max(0) as u32).saturating_mul(2));
            Ok(0)
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

/// Dispatch a packet/raw `getsockopt(2)` option after `optlen` validation,
/// writing exact-sized response payloads through `write_exact`.
pub(super) fn dispatch_packet_getsockopt<F>(
    sock: &PacketSocketState,
    level: i32,
    optname: i32,
    user_len: usize,
    optval_is_null: bool,
    mut write_exact: F,
) -> SyscallResult
where
    F: FnMut(&[u8]) -> SyscallResult,
{
    match (level, optname) {
        (PKT_SOL_SOCKET, SO_BROADCAST) => {
            // Linux returns as many bytes of the integer as the caller requested.
            let bytes = i32::from(sock.broadcast()).to_ne_bytes();
            let len = user_len.min(bytes.len());
            if len != 0 && optval_is_null {
                return Err(SyscallError::EFAULT);
            }
            write_exact(&bytes[..len])
        }
        (PKT_SOL_SOCKET, SO_SNDLOWAT) if sock.domain == AF_INET => {
            if optval_is_null && user_len != 0 {
                return Err(SyscallError::EFAULT);
            }
            socket::get_sndlowat_option(user_len, write_exact)
        }
        (PKT_SOL_SOCKET, SO_LINGER) if sock.domain == AF_INET => {
            if optval_is_null && user_len != 0 {
                return Err(SyscallError::EFAULT);
            }
            socket::get_linger_option(&sock.linger, user_len, write_exact)
        }
        (PKT_SOL_SOCKET, PKT_SO_RCVTIMEO) => {
            if optval_is_null {
                return Err(SyscallError::EFAULT);
            }
            if user_len < 16 {
                return Err(SyscallError::EINVAL);
            }
            let total_us = sock.rcvtimeo_us();
            let tv_sec = (total_us / 1_000_000) as i64;
            let tv_usec = (total_us % 1_000_000) as i64;
            let mut tv = [0u8; 16];
            tv[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
            tv[8..16].copy_from_slice(&tv_usec.to_ne_bytes());
            write_exact(&tv)
        }
        (PKT_IPPROTO_IP, net::packet_sock::IP_HDRINCL) => {
            let (_, kind, _, _, _) =
                net::packet_sock::get_packet_socket_info(sock.id).ok_or(SyscallError::EBADF)?;
            let val = match kind {
                net::packet_sock::PacketSockKind::InetRaw { hdrincl, .. } => i32::from(hdrincl),
                _ => return Err(SyscallError::ENOPROTOOPT),
            };
            if optval_is_null {
                return Err(SyscallError::EFAULT);
            }
            if user_len < 4 {
                return Err(SyscallError::EINVAL);
            }
            write_exact(&val.to_ne_bytes())
        }
        // Linux without ip_tables has no table or revision handlers.
        (
            PKT_IPPROTO_IP,
            IPT_SO_GET_INFO
            | IPT_SO_GET_ENTRIES
            | IPT_SO_GET_REVISION_MATCH
            | IPT_SO_GET_REVISION_TARGET,
        ) => Err(SyscallError::ENOPROTOOPT),
        (
            PKT_SOL_SOCKET,
            PKT_SO_TYPE | PKT_SO_DOMAIN | PKT_SO_PROTOCOL | PKT_SO_ERROR | PKT_SO_RCVBUF
            | PKT_SO_SNDBUF,
        ) => {
            if optval_is_null {
                return Err(SyscallError::EFAULT);
            }
            if user_len < 4 {
                return Err(SyscallError::EINVAL);
            }
            let val: i32 = match optname {
                PKT_SO_TYPE => sock.sock_type as i32,
                PKT_SO_DOMAIN => sock.domain as i32,
                PKT_SO_PROTOCOL => sock.protocol as i32,
                PKT_SO_ERROR => 0,
                PKT_SO_RCVBUF => sock.rcvbuf() as i32,
                PKT_SO_SNDBUF => sock.sndbuf() as i32,
                _ => return Err(SyscallError::ENOPROTOOPT),
            };
            write_exact(&val.to_ne_bytes())
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

/// `getsockopt(fd, level, optname, optval, optlen)` for packet/raw sockets.
pub(super) fn sys_packet_getsockopt(
    sock: Arc<PacketSocketState>,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
) -> SyscallResult {
    if optlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(optlen as *mut u8, 4)?;
    let mut len_raw = [0u8; 4];
    copy_from_user(&mut len_raw, optlen as *const u8)?;
    let provided_len = socket::validate_getsockopt_optlen(u32::from_ne_bytes(len_raw))?;

    dispatch_packet_getsockopt(
        &sock,
        level,
        optname,
        provided_len as usize,
        optval.is_null(),
        |data| {
            if !data.is_empty() {
                validate_user_ptr_mut(optval, data.len())?;
                copy_to_user(optval, data)?;
            }
            copy_to_user(optlen as *mut u8, &(data.len() as u32).to_ne_bytes())?;
            Ok(0)
        },
    )
}

// ============================================================================
// `/dev/net/tun` ioctl Dispatch (`TUNSETIFF`, `TUNGETIFF`, `TUNSETPERSIST`, `TUNGETFEATURES`)
// ============================================================================

/// Lookup cloned `TunTapEndpoint` for `fd` under ONE `Process` lock, returning
/// it strictly OUTSIDE the lock so `Arc<TunTapHandle>` never drops under PCB lock.
fn lookup_tuntap_endpoint(fd: i32) -> Result<Option<crate::tuntap::TunTapEndpoint>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process_arc| {
        let proc = process_arc.lock();
        let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        Ok(descriptor.tuntap_endpoint())
    })
    .ok_or(SyscallError::ESRCH)?
}

/// Dispatch `/dev/net/tun` ioctl commands (`TUNSETIFF`, `TUNGETIFF`,
/// `TUNSETPERSIST`, `TUNGETFEATURES`). Returns `None` if `fd` is not `/dev/net/tun`.
pub(super) fn try_tuntap_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    let ep = match lookup_tuntap_endpoint(fd) {
        Ok(Some(ep)) => ep,
        Ok(None) => return None,
        Err(err) => return Some(Err(err)),
    };

    // Mask to 32-bit ioctl request code (musl sign-extends negative 32-bit ioctls).
    let cmd32 = cmd as u32;
    const IFREQ_SIZE: usize = 40;

    Some(match cmd32 {
        net::tuntap::TUNSETIFF => {
            if arg == 0 {
                return Some(Err(SyscallError::EFAULT));
            }
            // Validate output `ifreq` writability BEFORE mutating device state.
            if let Err(e) = validate_user_ptr_mut(arg as *mut u8, IFREQ_SIZE) {
                return Some(Err(e));
            }
            let mut ifr = [0u8; IFREQ_SIZE];
            if let Err(e) = copy_from_user(&mut ifr, arg as *const u8) {
                return Some(Err(e));
            }
            let nul_pos = ifr[..16].iter().position(|&b| b == 0).unwrap_or(16);
            let req_name = match core::str::from_utf8(&ifr[..nul_pos]) {
                Ok(s) => s,
                Err(_) => return Some(Err(SyscallError::EINVAL)),
            };
            let flags = u16::from_ne_bytes([ifr[16], ifr[17]]);
            let assigned_name = match ep.set_iff(req_name, flags) {
                Ok(n) => n,
                Err(e) => return Some(Err(e)),
            };
            ifr[..16].fill(0);
            let bytes = assigned_name.as_bytes();
            let copy_n = bytes.len().min(15);
            ifr[..copy_n].copy_from_slice(&bytes[..copy_n]);
            if let Err(e) = copy_to_user(arg as *mut u8, &ifr) {
                ep.rollback_set_iff();
                return Some(Err(e));
            }
            Ok(0)
        }
        net::tuntap::TUNGETIFF => {
            if arg == 0 {
                return Some(Err(SyscallError::EFAULT));
            }
            let (name, flags) = match ep.get_iff() {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let mut ifr = [0u8; IFREQ_SIZE];
            let bytes = name.as_bytes();
            let copy_n = bytes.len().min(15);
            ifr[..copy_n].copy_from_slice(&bytes[..copy_n]);
            ifr[16..18].copy_from_slice(&flags.to_ne_bytes());
            if let Err(e) = validate_user_ptr_mut(arg as *mut u8, IFREQ_SIZE)
                .and_then(|()| copy_to_user(arg as *mut u8, &ifr))
            {
                return Some(Err(e));
            }
            Ok(0)
        }
        net::tuntap::TUNSETPERSIST => ep.set_persist(arg != 0).map(|()| 0),
        net::tuntap::TUNGETFEATURES => {
            if arg == 0 {
                return Some(Err(SyscallError::EFAULT));
            }
            let features = crate::tuntap::TUNTAP_SUPPORTED_FEATURES;
            validate_user_ptr_mut(arg as *mut u8, 4)
                .and_then(|()| copy_to_user(arg as *mut u8, &features.to_ne_bytes()))
                .map(|()| 0)
        }
        _ => Err(SyscallError::ENOTTY),
    })
}

#[cfg(all(test, feature = "host_harness"))]
mod dead_ifindex_abi_tests {
    use super::*;

    #[test]
    fn issue_908_packet_close_wakes_receiver_before_last_arc_drops() {
        use crate::epoll::{self, EpollTarget, EPOLLIN};
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let sock = packet_sock::create_packet_socket_state(
            crate::net_namespace::root_net_namespace(),
            AF_PACKET,
            PKT_SOCK_RAW,
            0,
            net::packet_sock::PacketSockKind::PacketRaw,
            net::packet_sock::ETH_P_ALL,
            false,
        )
        .unwrap();
        let id = sock.id;
        let key = WaitKey::PacketSocket(id);
        let ep = epoll::create_epoll_instance().unwrap();
        epoll::epoll_ctl_add(
            &ep,
            9,
            key,
            908,
            EpollTarget::PacketSocket {
                packet_id: id,
                caller_ns_id: sock.net_ns_id(),
            },
            EPOLLIN,
            0,
        )
        .unwrap();
        let guard = PollWaitGuard::try_acquire(&[key]).unwrap();
        guard.prepare_scan();
        assert!(!sock.is_closed());
        assert!(net::packet_sock::get_packet_socket_info(id).is_some());
        packet_sock::remove_packet_socket(id);
        assert!(sock.is_closed());
        assert!(guard.try_consume_wakeup_for_test());
        assert!(net::packet_sock::get_packet_socket_info(id).is_none());
        assert_eq!(
            epoll::epoll_ctl_del(&ep, 9, key, false),
            Err(SyscallError::ENOENT)
        );
        assert_eq!(
            packet_recv_with_commit_blocking(&sock, &mut [0; 1], false, false, |_, _, _| Ok(())),
            Err(SyscallError::EBADF)
        );
        guard.prepare_scan();
        packet_sock::remove_packet_socket(id);
        drop(sock);
        assert!(!guard.try_consume_wakeup_for_test());
        epoll::close_epoll_instance(ep.id);
    }

    #[test]
    fn packet_sock_dead_ifindex_getsockname_matches_linux_abi() {
        mm::publish_heap_budgets();
        let ns = crate::net_namespace::NetNamespace::new_child(Arc::clone(
            &crate::net_namespace::ROOT_NET_NAMESPACE,
        ))
        .expect("create child netns");
        let ns_id = ns.id().0;

        let (v_idx, _) =
            net::veth::create_veth_pair(ns_id, "pktabi0", ns_id, "pktabi1").expect("create veth");
        let sock_id = net::packet_sock::create_packet_socket(
            ns_id,
            net::packet_sock::PacketSockKind::PacketRaw,
            net::packet_sock::ETH_P_ALL,
        )
        .expect("create packet sock");
        net::packet_sock::bind_packet_ll(sock_id, v_idx, net::packet_sock::ETH_P_ALL)
            .expect("bind packet sock");

        let live_sa = build_packet_getsockname_ll(&ns, ns_id, net::packet_sock::ETH_P_ALL, v_idx);
        assert_eq!(live_sa.sll_ifindex, v_idx as i32);
        assert_eq!(live_sa.sll_hatype, net::packet_sock::ARPHRD_ETHER);
        assert_eq!(live_sa.sll_halen, 6);

        let _deleted = net::veth::delete_veth_link(ns_id, v_idx).expect("delete veth");
        let (_, _, eth_proto, bound_after, _) =
            net::packet_sock::get_packet_socket_info(sock_id).expect("sock info");
        assert_eq!(bound_after, net::packet_sock::DEAD_IFINDEX);

        let dead_sa = build_packet_getsockname_ll(&ns, ns_id, eth_proto, bound_after);
        assert_eq!(dead_sa.sll_family, net::packet_sock::AF_PACKET);
        assert_eq!(dead_sa.sll_ifindex, -1);
        assert_eq!(dead_sa.sll_hatype, 0);
        assert_eq!(dead_sa.sll_halen, 0);
        assert_eq!(dead_sa.sll_addr, [0u8; 8]);

        net::packet_sock::close_packet_socket(sock_id);
    }
}
