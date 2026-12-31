//! Syscall Layer for `AF_NETLINK` (`NETLINK_ROUTE`) Control Sockets
//!
//! Bridges POSIX socket syscalls (`socket`, `bind`, `connect`, `getsockname`,
//! `getpeername`, `sendto`, `recvfrom`, `sendmsg`, `recvmsg`, `setsockopt`,
//! `getsockopt`, `read`, `write`, `readv`, `writev`) to [`crate::netlink`].
//!
//! Matches Linux `sock_net(sk)` semantics: an `AF_NETLINK` socket stays pinned
//! to the `NetNamespace` in which it was created so container runtimes/CNI can
//! hold FDs across `setns(CLONE_NEWNET)` while every operation is mediated by
//! capability rights, LSM `hook_net_*`, and root-userns `CAP_NET_ADMIN`.

use alloc::sync::Arc;
use mm::{AdmittedVec, HeapClass};

use super::*;
use crate::netlink::{
    self, NetlinkCallerCaps, NetlinkSocketState, MAX_NETLINK_REQ_BYTES, NETLINK_ADD_MEMBERSHIP,
    NETLINK_AUDIT, NETLINK_DROP_MEMBERSHIP, SOL_NETLINK,
};
use crate::wait_key::{PollWaitGuard, WaitKey};

/// Linux `SOCK_RAW` socket type constant.
const SOCK_RAW: u32 = 3;
/// Linux `SOCK_DGRAM` socket type constant.
const SOCK_DGRAM: u32 = 2;

/// Linux `MSG_PEEK` / `MSG_CTRUNC` / `MSG_TRUNC` / `MSG_DONTWAIT` / `MSG_NOSIGNAL` / `MSG_CMSG_CLOEXEC` flags.
const NL_MSG_PEEK: u32 = 0x02;
const NL_MSG_CTRUNC: i32 = 0x08;
const NL_MSG_TRUNC: u32 = 0x20;
const NL_MSG_DONTWAIT: u32 = 0x40;
const NL_MSG_NOSIGNAL: u32 = 0x4000;
const NL_MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;

/// Resolve the caller's namespace-local TGID (falling back to global `tgid`)
/// so `nl_pid` / `nlmsg_pid` never leak host PIDs into child PID namespaces.
pub(super) fn caller_ns_tgid() -> u32 {
    let Some(pid) = current_pid() else {
        return 0;
    };
    let Some(proc_arc) = get_process(pid) else {
        return pid as u32;
    };
    let proc = proc_arc.lock();
    crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(proc.tgid) as u32
}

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

/// Check whether `fd` in the current process refers to a `NetlinkSocketFile`.
///
/// Lock-free with respect to `NETLINK_TABLE` and never drops an `Arc<NetlinkSocketState>`
/// while holding `process.lock()`.
pub(super) fn try_netlink_handle_from_fd(
    fd: i32,
) -> Result<Option<(cap::CapId, u64, bool)>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let Some(nl_file) = fd_obj.as_any().downcast_ref::<NetlinkSocketFile>() else {
        return Ok(None);
    };
    Ok(Some((
        nl_file.cap_id_val(),
        nl_file.netlink_id,
        nl_file.is_nonblocking_fast(),
    )))
}

/// Resolve and capability-check a `NetlinkSocketState` by `(cap_id, netlink_id)`.
pub(super) fn resolve_netlink_socket(
    cap_id: cap::CapId,
    netlink_id: u64,
) -> Result<(cap::CapEntry, Arc<NetlinkSocketState>), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let entry = {
        let proc = process.lock();
        proc.capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?
    };
    match &entry.object {
        cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
        _ => return Err(SyscallError::ENOTSOCK),
    }
    let sock = netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?;
    Ok((entry, sock))
}

/// Return `true` iff the current process belongs to the root user namespace and
/// holds `CAP_NET_ADMIN` / `CAP_SYS_ADMIN` / `CapRights::ADMIN`.
#[inline]
pub(super) fn caller_has_net_admin() -> bool {
    crate::net_namespace::current_has_net_admin()
}

/// `socket(AF_NETLINK, SOCK_RAW | SOCK_DGRAM | flags, NETLINK_ROUTE)`
pub(super) fn sys_netlink_socket(type_: i32, protocol: i32) -> SyscallResult {
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    if clean_ty != SOCK_RAW && clean_ty != SOCK_DGRAM {
        return Err(SyscallError::EPROTOTYPE);
    }
    let proto = protocol as u32;
    if !netlink::is_supported_netlink_protocol(proto) {
        return Err(SyscallError::EPROTONOSUPPORT);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (tgid, net_ns, user_ns, cap_authority, credentials, has_cap_admin) = {
        let proc = process.lock();
        (
            proc.tgid,
            Arc::clone(&proc.net_ns),
            Arc::clone(&proc.user_ns),
            proc.capability_table_authority(),
            proc.shared_credentials(),
            proc.has_cap_rights(cap::CapRights::ADMIN),
        )
    };

    // Acquire credential authorization BEFORE locking `process` (prevents spurious EAGAIN
    // during concurrent credential updates), snapshot opener capabilities for
    // CVE-2014-0181 enforcement, and run LSM `hook_net_socket`.
    let auth = credentials.begin_authorization();
    let (opener_caps, opener_audit_read, opener_host_uid) = {
        let creds = auth.read();
        let task_ctx =
            lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid);
        let net_ctx = lsm::NetCtx {
            socket_id: 0,
            proto: 16,
            local: 0,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: None,
        };
        lsm::hook_net_socket(&task_ctx, &net_ctx).map_err(lsm_error_to_syscall)?;
        let (caps, audit_read) =
            NetlinkCallerCaps::from_opener(proto, &net_ns, &user_ns, &creds, has_cap_admin);
        let (host_uid, _) = creds.host_effective_ids(&user_ns);
        (caps, audit_read, host_uid)
    };

    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let status_flags = if nonblock {
        crate::process::FILE_STATUS_NONBLOCK
    } else {
        0
    };
    let sock = netlink::create_netlink_socket_for_host_uid(
        net_ns,
        user_ns,
        clean_ty,
        proto,
        status_flags,
        opener_caps,
        opener_audit_read,
        opener_host_uid,
    )?;

    let rights = cap::CapRights::READ | cap::CapRights::WRITE | cap::CapRights::BIND;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::NetlinkSocket(cap::Socket::new(sock.id, sock.net_ns_id().raw())),
        rights,
        cap::CapFlags::empty(),
    );

    let install_res = {
        let mut proc = process.lock();
        let Some(fd) = proc.reserve_fd_with_cloexec(cloexec) else {
            drop(proc);
            drop(auth);
            netlink::close_netlink_socket(sock.id);
            return Err(SyscallError::EMFILE);
        };
        match prepare_cap_allocation_authorized(&mut proc, &cap_authority, auth) {
            Ok(capability) => {
                let cap_id = capability.cap_id();
                let grant = capability.install(cap_entry);
                let desc = descriptor.finalize(NetlinkSocketFile::new_with_sock(cap_id, &sock));
                if proc.install_reserved_fd(fd, desc).is_err() {
                    panic!("prepared AF_NETLINK FD publication invariant failed");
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
            netlink::close_netlink_socket(sock.id);
            Err(e)
        }
    }
}

/// Read `struct sockaddr_nl` (12 bytes) safely from userspace.
fn read_sockaddr_nl(addr: *const u8, addrlen: u32) -> Result<SockAddrNl, SyscallError> {
    if addr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if (addrlen as usize) < core::mem::size_of::<SockAddrNl>() {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(addr, core::mem::size_of::<SockAddrNl>())?;
    let mut raw = [0u8; 12];
    copy_from_user(&mut raw, addr)?;
    Ok(SockAddrNl {
        nl_family: u16::from_ne_bytes([raw[0], raw[1]]),
        nl_pad: u16::from_ne_bytes([raw[2], raw[3]]),
        nl_pid: u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
        nl_groups: u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
    })
}

/// Write `struct sockaddr_nl` (12 bytes) to `(addr, addrlen)` following POSIX truncation rules.
fn write_sockaddr_nl(
    sa: &SockAddrNl,
    addr: *mut u8,
    addrlen: *mut u32,
) -> Result<(), SyscallError> {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(addrlen as *mut u8, 4)?;
    let mut len_raw = [0u8; 4];
    copy_from_user(&mut len_raw, addrlen as *const u8)?;
    let user_cap = u32::from_ne_bytes(len_raw);
    if (user_cap as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut bytes = [0u8; 12];
    bytes[0..2].copy_from_slice(&sa.nl_family.to_ne_bytes());
    bytes[2..4].copy_from_slice(&sa.nl_pad.to_ne_bytes());
    bytes[4..8].copy_from_slice(&sa.nl_pid.to_ne_bytes());
    bytes[8..12].copy_from_slice(&sa.nl_groups.to_ne_bytes());
    let copy_len = core::cmp::min(user_cap as usize, bytes.len());
    if copy_len > 0 {
        validate_user_ptr_mut(addr, copy_len)?;
        copy_to_user(addr, &bytes[..copy_len])?;
    }
    let full_len = (bytes.len() as u32).to_ne_bytes();
    copy_to_user(addrlen as *mut u8, &full_len)?;
    Ok(())
}

/// `bind(fd, &sockaddr_nl, sizeof(sockaddr_nl))`
pub(super) fn sys_netlink_bind(
    cap_id: cap::CapId,
    netlink_id: u64,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    let sa = read_sockaddr_nl(addr, addrlen)?;
    if sa.nl_family != AF_NETLINK as u16 {
        return Err(SyscallError::EINVAL);
    }
    if sock.protocol == NETLINK_AUDIT
        && sa.nl_groups != 0
        && !(sock.opener_audit_read && crate::net_namespace::current_has_audit_read())
    {
        return Err(SyscallError::EPERM);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_bind(&task_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let caller_tgid = caller_ns_tgid();
    sock.bind(sa.nl_pid, sa.nl_groups, caller_tgid)?;
    Ok(0)
}

pub(super) fn sys_netlink_bind_for_process(
    process_arc: &ProcessArc,
    cap_id: cap::CapId,
    netlink_id: u64,
    addr_ptr: usize,
    addrlen: u32,
    copy_addr: &mut dyn FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    let (entry, task_ctx, has_audit_read, caller_tgid) = {
        let proc = process_arc.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let task_ctx = lsm_process_ctx_from_credentials(&proc, &creds);
        let has_audit_read = proc.user_ns.is_root()
            && (proc.has_cap_rights(cap::CapRights::ADMIN)
                || creds.has_cap(crate::process::CAP_AUDIT_READ));
        drop(creds);
        let caller_tgid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
            .unwrap_or(proc.tgid) as u32;
        (entry, task_ctx, has_audit_read, caller_tgid)
    };
    let sock = netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?;
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    if addr_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    if (addrlen as usize) < core::mem::size_of::<SockAddrNl>() {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; 12];
    copy_addr(addr_ptr, &mut raw)?;
    let sa = SockAddrNl {
        nl_family: u16::from_ne_bytes([raw[0], raw[1]]),
        nl_pad: u16::from_ne_bytes([raw[2], raw[3]]),
        nl_pid: u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
        nl_groups: u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
    };
    if sa.nl_family != AF_NETLINK as u16 {
        return Err(SyscallError::EINVAL);
    }
    if sock.protocol == NETLINK_AUDIT
        && sa.nl_groups != 0
        && !(sock.opener_audit_read && has_audit_read)
    {
        return Err(SyscallError::EPERM);
    }
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_bind(&task_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;
    sock.bind(sa.nl_pid, sa.nl_groups, caller_tgid)?;
    Ok(0)
}

/// `connect(fd, &sockaddr_nl, sizeof(sockaddr_nl))` — allows connecting to kernel (`nl_pid == 0`).
pub(super) fn sys_netlink_connect(
    cap_id: cap::CapId,
    netlink_id: u64,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let sa = read_sockaddr_nl(addr, addrlen)?;
    if sa.nl_family != AF_NETLINK as u16 {
        return Err(SyscallError::EAFNOSUPPORT);
    }
    if sa.nl_pid != 0 {
        return Err(SyscallError::ECONNREFUSED);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_connect(&task_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;
    let _ = sock.ensure_port_id(caller_ns_tgid());
    Ok(0)
}

/// `getsockname(fd, &sockaddr_nl, &addrlen)`
pub(super) fn sys_netlink_getsockname(
    sock: Arc<NetlinkSocketState>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    let sa = SockAddrNl {
        nl_family: AF_NETLINK as u16,
        nl_pad: 0,
        nl_pid: sock.port_id.load(core::sync::atomic::Ordering::Acquire),
        nl_groups: sock.groups.load(core::sync::atomic::Ordering::Acquire),
    };
    write_sockaddr_nl(&sa, addr, addrlen)?;
    Ok(0)
}

/// `getpeername(fd, &sockaddr_nl, &addrlen)` — returns kernel peer (`nl_pid == 0`).
pub(super) fn sys_netlink_getpeername(
    _sock: Arc<NetlinkSocketState>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    let sa = SockAddrNl {
        nl_family: AF_NETLINK as u16,
        nl_pad: 0,
        nl_pid: 0,
        nl_groups: 0,
    };
    write_sockaddr_nl(&sa, addr, addrlen)?;
    Ok(0)
}

/// `sendto(fd, buf, len, flags, dest_addr, addrlen)` on `AF_NETLINK`.
pub(super) fn sys_netlink_sendto(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<NetlinkSocketState>,
    buf: *const u8,
    len: usize,
    flags: u32,
    dest_addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(NL_MSG_DONTWAIT | NL_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !dest_addr.is_null() && addrlen > 0 {
        let sa = read_sockaddr_nl(dest_addr, addrlen)?;
        if sa.nl_family != AF_NETLINK as u16 {
            return Err(SyscallError::EINVAL);
        }
        // Only kernel destination (`nl_pid == 0`) is supported.
        if sa.nl_pid != 0 {
            return Err(SyscallError::ECONNREFUSED);
        }
    }
    if len == 0 {
        return Err(SyscallError::EINVAL);
    }
    if len > MAX_NETLINK_REQ_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_send(&task_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    validate_user_ptr(buf, len)?;
    let mut kbuf = AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, len)
        .map_err(|_| SyscallError::ENOMEM)?;
    copy_from_user(kbuf.as_mut_slice(), buf)?;

    let caller_pid = caller_ns_tgid();
    let caps = NetlinkCallerCaps::from_current_process_for_socket(&sock);
    netlink::handle_netlink_send_with_caps(&sock, kbuf.as_slice(), caller_pid, caps)
}

/// Blocking-aware transactional Netlink receive helper.
///
/// Mirrors `packet_recv_with_commit_blocking`: loops on `WaitKey::NetlinkSocket`
/// when `!dontwait` and `rx_queue` is empty, returning `EINTR` on pending signals
/// and immediately propagating non-empty `on_msg` errors (`EFAULT`/`EINVAL`).
pub(super) fn netlink_recv_with_commit_blocking<T, F>(
    sock: &NetlinkSocketState,
    peek: bool,
    dontwait: bool,
    mut on_msg: F,
) -> Result<T, SyscallError>
where
    F: FnMut(&[u8], u32) -> Result<T, SyscallError>,
{
    let key = WaitKey::NetlinkSocket(sock.id);
    loop {
        match sock.try_recv_with_commit(peek, |msg, grp| on_msg(msg, grp)) {
            Ok(Some(val)) => return Ok(val),
            Ok(None) => {
                if dontwait {
                    return Err(SyscallError::EAGAIN);
                }
                if current_pid().is_some_and(crate::signal::has_pending_signals) {
                    return Err(SyscallError::EINTR);
                }
                if let Some(wait_guard) = PollWaitGuard::try_acquire(&[key]) {
                    wait_guard.prepare_scan();
                    if sock.peek_message_len().is_some() {
                        continue;
                    }
                    if current_pid().is_some_and(crate::signal::has_pending_signals) {
                        return Err(SyscallError::EINTR);
                    }
                    match wait_guard.wait_with_timeout(None) {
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
            Err(e) => return Err(e),
        }
    }
}

/// `recvfrom(fd, buf, len, flags, src_addr, addrlen)` on `AF_NETLINK`.
///
/// Transactional via `recv_with_commit`: any `EFAULT`/`EINVAL` restores the
/// message to the front of `rx_queue` with zero message loss.
pub(super) fn sys_netlink_recvfrom(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<NetlinkSocketState>,
    nonblock: bool,
    buf: *mut u8,
    len: usize,
    flags: u32,
    src_addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(NL_MSG_PEEK | NL_MSG_TRUNC | NL_MSG_DONTWAIT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(&task_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let peek = (flags & NL_MSG_PEEK) != 0;
    let trunc_ret = (flags & NL_MSG_TRUNC) != 0;
    let dontwait = nonblock || (flags & NL_MSG_DONTWAIT) != 0;

    netlink_recv_with_commit_blocking(&sock, peek, dontwait, |msg, src_groups| {
        let full_len = msg.len();
        let copy_len = core::cmp::min(len, full_len);
        if copy_len > 0 {
            validate_user_ptr_mut(buf, copy_len)?;
            copy_to_user(buf, &msg[..copy_len])?;
        }
        if !src_addr.is_null() {
            let kernel_sa = SockAddrNl {
                nl_family: AF_NETLINK as u16,
                nl_pad: 0,
                nl_pid: 0, // Kernel sender
                nl_groups: src_groups,
            };
            write_sockaddr_nl(&kernel_sa, src_addr, addrlen)?;
        }
        Ok(if trunc_ret { full_len } else { copy_len })
    })
}

/// `sendmsg(fd, msg, flags)` on `AF_NETLINK` using an already-resolved socket
/// snapshot (`#449` kc-socket-syscalls-15: zero extra `Process` locks).
pub(super) fn sys_netlink_sendmsg_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<NetlinkSocketState>,
    task_ctx: &lsm::ProcessCtx,
    msg: *const MsgHdr,
    flags: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(NL_MSG_DONTWAIT | NL_MSG_NOSIGNAL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let hdr = read_msghdr_from_user(msg)?;
    if hdr.msg_controllen != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if !hdr.msg_name.is_null() && hdr.msg_namelen > 0 {
        let sa = read_sockaddr_nl(hdr.msg_name, hdr.msg_namelen)?;
        if sa.nl_family != AF_NETLINK as u16 {
            return Err(SyscallError::EINVAL);
        }
        if sa.nl_pid != 0 {
            return Err(SyscallError::ECONNREFUSED);
        }
    }
    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
    let total_len = iovec_total_len(&iov_array)?;
    if total_len == 0 {
        return Err(SyscallError::EINVAL);
    }
    if total_len > MAX_NETLINK_REQ_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_send(task_ctx, &lsm_ctx, total_len).map_err(lsm_error_to_syscall)?;

    let mut kbuf = AdmittedVec::<u8>::try_zeroed(HeapClass::SocketPayload, total_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut off = 0usize;
    for iov in iov_array.iter() {
        if iov.iov_len == 0 {
            continue;
        }
        validate_user_ptr(iov.iov_base as *const u8, iov.iov_len)?;
        copy_from_user(
            &mut kbuf.as_mut_slice()[off..off + iov.iov_len],
            iov.iov_base as *const u8,
        )?;
        off += iov.iov_len;
    }

    let caller_pid = caller_ns_tgid();
    let caps = NetlinkCallerCaps::from_current_process_for_socket(sock);
    netlink::handle_netlink_send_with_caps(sock, kbuf.as_slice(), caller_pid, caps)
}

/// `recvmsg(fd, msg, flags)` on `AF_NETLINK` using an already-resolved socket
/// snapshot (`#449` kc-socket-syscalls-15: zero extra `Process` locks).
///
/// Transactional via `recv_with_commit`: any `EFAULT`/`EINVAL` restores the
/// message to the front of `rx_queue` with zero message loss and wakes readers.
pub(super) fn sys_netlink_recvmsg_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<NetlinkSocketState>,
    nonblock: bool,
    task_ctx: &lsm::ProcessCtx,
    msg: *mut MsgHdr,
    flags: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if flags & !(NL_MSG_PEEK | NL_MSG_TRUNC | NL_MSG_DONTWAIT | NL_MSG_CMSG_CLOEXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let hdr = read_msghdr_from_user(msg as *const MsgHdr)?;
    if (hdr.msg_namelen as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }
    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
    let total_cap = iovec_total_len(&iov_array)?;
    if total_cap > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(task_ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;

    let peek = (flags & NL_MSG_PEEK) != 0;
    let trunc_ret = (flags & NL_MSG_TRUNC) != 0;
    let dontwait = nonblock || (flags & NL_MSG_DONTWAIT) != 0;
    let mut caller_user_ns: Option<Arc<crate::user_namespace::UserNamespace>> = None;

    netlink_recv_with_commit_blocking(sock, peek, dontwait, |data, src_groups| {
        let full_len = data.len();
        let mut copied = 0usize;
        for iov in iov_array.iter() {
            if copied >= full_len {
                break;
            }
            if iov.iov_len == 0 {
                continue;
            }
            let n = core::cmp::min(iov.iov_len, full_len - copied);
            validate_user_ptr_mut(iov.iov_base as *mut u8, n)?;
            copy_to_user(iov.iov_base as *mut u8, &data[copied..copied + n])?;
            copied += n;
        }

        let out_namelen = if !hdr.msg_name.is_null() {
            let kernel_sa = SockAddrNl {
                nl_family: AF_NETLINK as u16,
                nl_pad: 0,
                nl_pid: 0,
                nl_groups: src_groups,
            };
            let mut bytes = [0u8; 12];
            bytes[0..2].copy_from_slice(&kernel_sa.nl_family.to_ne_bytes());
            bytes[8..12].copy_from_slice(&kernel_sa.nl_groups.to_ne_bytes());
            let name_copy = core::cmp::min(hdr.msg_namelen as usize, bytes.len());
            if name_copy > 0 {
                validate_user_ptr_mut(hdr.msg_name, name_copy)?;
                copy_to_user(hdr.msg_name, &bytes[..name_copy])?;
            }
            Some(bytes.len() as u32)
        } else {
            None
        };
        let mut out_flags = if copied < full_len {
            NL_MSG_TRUNC as i32
        } else {
            0
        };
        let mut out_controllen = 0usize;
        if sock.passcred() {
            // Linux x86-64 `struct cmsghdr` (16B) + `struct ucred { pid: 0, uid, gid }` (12B),
            // padded to `CMSG_SPACE(12) == 32` bytes. Translate kernel GLOBAL_ROOT_UID/GID (0)
            // through the receiver's UserNamespace (overflowid 65534 if unmapped).
            const CMSG_LEN_UCRED: usize = 28;
            const CMSG_SPACE_UCRED: usize = 32;
            const SCM_CREDENTIALS: i32 = 2;
            if hdr.msg_controllen >= CMSG_LEN_UCRED {
                if hdr.msg_control.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                // Populate lazily so zero extra `Process` locks occur when
                // `SO_PASSCRED` is off AND concurrent enabling while blocked
                // cannot fabricate overflow credentials `(65534, 65534)`.
                if caller_user_ns.is_none() {
                    caller_user_ns = current_pid()
                        .and_then(get_process)
                        .map(|p| Arc::clone(&p.lock().user_ns));
                }
                let (ns_uid, ns_gid) = match caller_user_ns.as_ref() {
                    Some(uns) => (
                        uns.map_uid_to_ns(0).unwrap_or(65534),
                        uns.map_gid_to_ns(0).unwrap_or(65534),
                    ),
                    None => (65534, 65534),
                };
                let mut cmsg = [0u8; CMSG_SPACE_UCRED];
                cmsg[0..8].copy_from_slice(&(CMSG_LEN_UCRED as u64).to_ne_bytes());
                cmsg[8..12].copy_from_slice(&(SOL_SOCKET as i32).to_ne_bytes());
                cmsg[12..16].copy_from_slice(&SCM_CREDENTIALS.to_ne_bytes());
                // ucred.pid = 0 (kernel sender) at bytes 16..20
                cmsg[20..24].copy_from_slice(&ns_uid.to_ne_bytes());
                cmsg[24..28].copy_from_slice(&ns_gid.to_ne_bytes());
                let write_len = hdr.msg_controllen.min(CMSG_SPACE_UCRED);
                validate_user_ptr_mut(hdr.msg_control, write_len)?;
                copy_to_user(hdr.msg_control, &cmsg[..write_len])?;
                out_controllen = write_len;
            } else {
                out_flags |= NL_MSG_CTRUNC;
            }
        }
        unix_sock::write_msghdr_out_fields_full(msg, out_namelen, out_controllen, out_flags)?;

        Ok(if trunc_ret { full_len } else { copied })
    })
}

/// `setsockopt(fd, level, optname, optval, optlen)` on `AF_NETLINK`.
pub(super) fn sys_netlink_setsockopt(
    cap_id: cap::CapId,
    sock: Arc<NetlinkSocketState>,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
) -> SyscallResult {
    if (optlen as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }
    if optlen > 0 {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        validate_user_ptr(optval, optlen as usize)?;
    }
    let task_ctx = current_lsm_process_ctx()?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_setsockopt(&task_ctx, &lsm_ctx, level, optname).map_err(lsm_error_to_syscall)?;

    // Accept standard SOL_SOCKET buffer sizing, SO_PASSCRED, BPF filters, and SOL_NETLINK
    // option flags cleanly so standard netlink/udev client libraries (`iproute2`, `libudev`/
    // `sd-device`, `netlink`, musl, glibc) succeed.
    const SOL_SOCKET: i32 = 1;
    const SO_SNDBUF: i32 = 7;
    const SO_RCVBUF: i32 = 8;
    const SO_PASSCRED: i32 = 16;
    const SO_ATTACH_FILTER: i32 = 26;
    const SO_DETACH_BPF: i32 = 27;
    const SO_SNDBUFFORCE: i32 = 32;
    const SO_RCVBUFFORCE: i32 = 33;
    const SO_ATTACH_BPF: i32 = 50;
    match level {
        SOL_SOCKET
            if matches!(
                optname,
                SO_SNDBUF | SO_RCVBUF | SO_SNDBUFFORCE | SO_RCVBUFFORCE
            ) =>
        {
            if (optlen as usize) < 4 {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        SOL_SOCKET if optname == SO_PASSCRED => {
            if (optlen as usize) < 4 {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, optval)?;
            sock.set_passcred(i32::from_ne_bytes(raw) != 0);
            Ok(0)
        }
        SOL_SOCKET if optname == SO_ATTACH_FILTER => {
            let filter = uring_security::build_socket_cbpf_filter_from_user(optval, optlen)?;
            sock.set_bpf_filter(filter);
            Ok(0)
        }
        SOL_SOCKET if optname == SO_ATTACH_BPF => {
            if (optlen as usize) < 4 {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, optval)?;
            let prog_fd = i32::from_ne_bytes(raw);
            let filter = uring_security::build_socket_bpf_filter_from_fd(prog_fd)?;
            sock.set_bpf_filter(filter);
            Ok(0)
        }
        SOL_SOCKET if optname == SO_DETACH_BPF => {
            if sock.detach_bpf_filter() {
                Ok(0)
            } else {
                Err(SyscallError::ENOENT)
            }
        }
        SOL_NETLINK => {
            if (optlen as usize) < 4 {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, optval)?;
            let val = i32::from_ne_bytes(raw);
            match optname {
                NETLINK_ADD_MEMBERSHIP => {
                    if sock.protocol == NETLINK_AUDIT
                        && !(sock.opener_audit_read
                            && crate::net_namespace::current_has_audit_read())
                    {
                        return Err(SyscallError::EPERM);
                    }
                    sock.add_membership(val)?;
                    Ok(0)
                }
                NETLINK_DROP_MEMBERSHIP => {
                    sock.drop_membership(val)?;
                    Ok(0)
                }
                // NETLINK_CAP_ACK (10), NETLINK_EXT_ACK (11), NETLINK_GET_STRICT_CHK (12)
                10 | 11 | 12 => Ok(0),
                _ => Err(SyscallError::ENOPROTOOPT),
            }
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

/// `getsockopt(fd, level, optname, optval, optlen)` on `AF_NETLINK`.
pub(super) fn sys_netlink_getsockopt(
    sock: Arc<NetlinkSocketState>,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
) -> SyscallResult {
    if optval.is_null() || optlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(optlen as *mut u8, 4)?;
    let mut len_bytes = [0u8; 4];
    copy_from_user(&mut len_bytes, optlen as *const u8)?;
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }
    const SOL_SOCKET: i32 = 1;
    const SO_TYPE: i32 = 3;
    const SO_ERROR: i32 = 4;
    const SO_SNDBUF: i32 = 7;
    const SO_RCVBUF: i32 = 8;
    const SO_PASSCRED: i32 = 16;
    const SO_PROTOCOL: i32 = 38;
    const SO_DOMAIN: i32 = 39;
    let val: i32 = match (level, optname) {
        (SOL_SOCKET, SO_TYPE) => sock.sock_type as i32,
        (SOL_SOCKET, SO_ERROR) => 0,
        (SOL_SOCKET, SO_SNDBUF) => 16 * 1024,
        (SOL_SOCKET, SO_RCVBUF) => 128 * 1024,
        (SOL_SOCKET, SO_PASSCRED) => i32::from(sock.passcred()),
        (SOL_SOCKET, SO_PROTOCOL) => sock.protocol as i32,
        (SOL_SOCKET, SO_DOMAIN) => crate::netlink::AF_NETLINK as i32,
        _ => return Err(SyscallError::ENOPROTOOPT),
    };
    let bytes = val.to_ne_bytes();
    let copy_len = core::cmp::min(provided_len as usize, bytes.len());
    if copy_len > 0 {
        validate_user_ptr_mut(optval, copy_len)?;
        copy_to_user(optval, &bytes[..copy_len])?;
    }
    copy_to_user(optlen as *mut u8, &(copy_len as u32).to_ne_bytes())?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn audit_449_netlink_recvmsg_lazily_resolves_user_ns_on_concurrent_passcred() {
        use crate::process::{self, Process, ProcessNameSnapshot};
        use crate::user_namespace::{UidGidMapping, UserNamespace};
        use core::sync::atomic::{AtomicBool, Ordering};

        mm::publish_heap_budgets();
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        // Activate a simulated non-boot user CR3 so `copy_from_user`/`copy_to_user`
        // operate cleanly on host test stack buffers.
        const TEST_BOOT_CR3: u64 = 0x1000_0000;
        const TEST_USER_CR3: u64 = 0x2000_0000;
        let prev_boot_cr3 = process::swap_boot_cr3_phys_for_test(TEST_BOOT_CR3);
        let prev_active_cr3 = mm::tlb_shootdown::current_cpu_cr3();
        mm::tlb_shootdown::track_cr3_switch(TEST_USER_CR3);

        let [pid] = process::reserve_test_pids();
        let proc_arc = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("audit-449-nl", ""),
            120,
        )
        .expect("netlink test pcb");

        struct Cleanup {
            pid: ProcessId,
            prev_pid: Option<ProcessId>,
            proc_arc: ProcessArc,
            prev_boot_cr3: u64,
            prev_active_cr3: u64,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.prev_pid);
                process::remove_process_for_test(self.pid, &self.proc_arc);
                mm::tlb_shootdown::track_cr3_switch(self.prev_active_cr3);
                let _ = process::swap_boot_cr3_phys_for_test(self.prev_boot_cr3);
            }
        }
        process::insert_process_for_test(pid, proc_arc.clone());
        let _cleanup = Cleanup {
            pid,
            prev_pid: current_pid(),
            proc_arc: proc_arc.clone(),
            prev_boot_cr3,
            prev_active_cr3,
        };
        process::set_current_pid(Some(pid));

        // Build a child UserNamespace mapping kernel host root (0, 0) -> (777, 888)
        // so lazy translation returns exact mapped credentials rather than (65534, 65534)
        // or hardcoded (0, 0).
        let root_user_ns = Arc::clone(&proc_arc.lock().user_ns);
        let child_user_ns =
            UserNamespace::new_child(Arc::clone(&root_user_ns)).expect("child user_ns");
        child_user_ns
            .set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 777,
                    host_id: 0,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("uid_map");
        child_user_ns
            .set_gid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 888,
                    host_id: 0,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("gid_map");

        let net_ns = Arc::clone(&proc_arc.lock().net_ns);
        let task_ctx = lsm::ProcessCtx::new(pid, pid, 0, 0, 0, 0);

        struct ConcurrentPasscredHooks {
            target: spin::Mutex<Option<(Arc<NetlinkSocketState>, u32, &'static [u8])>>,
            fired: AtomicBool,
        }
        impl net::SocketWaitHooks for ConcurrentPasscredHooks {
            fn wait(&self, _queue: &net::WaitQueue, _timeout_ns: Option<u64>) -> net::WaitOutcome {
                if let Some((sock, group_bit, payload)) = self.target.lock().take() {
                    assert!(
                        !sock.passcred(),
                        "SO_PASSCRED must still be off when blocking wait begins"
                    );
                    sock.set_passcred(true);
                    crate::netlink::broadcast_netlink_group(
                        crate::netlink::NETLINK_ROUTE,
                        sock.net_ns_id().raw(),
                        group_bit,
                        payload,
                    );
                    self.fired.store(true, Ordering::SeqCst);
                }
                net::WaitOutcome::Woken
            }
            fn wait_since(
                &self,
                queue: &net::WaitQueue,
                _expected_epoch: u64,
                timeout_ns: Option<u64>,
            ) -> net::WaitOutcome {
                self.wait(queue, timeout_ns)
            }
            fn wake_one(&self, _queue: &net::WaitQueue) {}
            fn wake_all(&self, _queue: &net::WaitQueue) {}
            fn get_ticks(&self) -> u64 {
                crate::get_ticks()
            }
            fn monotonic_ns(&self) -> u64 {
                crate::time::monotonic_ns()
            }
            fn realtime_ns(&self) -> u64 {
                crate::time::realtime_ns()
            }
        }

        static HOOKS: ConcurrentPasscredHooks = ConcurrentPasscredHooks {
            target: spin::Mutex::new(None),
            fired: AtomicBool::new(false),
        };
        struct ClearHooksTarget;
        impl Drop for ClearHooksTarget {
            fn drop(&mut self) {
                *HOOKS.target.lock() = None;
            }
        }
        let _clear_target = ClearHooksTarget;
        let _hooks_guard = net::install_socket_wait_hooks_for_test(&HOOKS);

        // Verify both child user_ns (mapped to 777:888) and root user_ns (0:0).
        const GROUP_BIT: u32 = 1 << 29;
        for (user_ns, expected_uid, expected_gid, payload) in [
            (
                Arc::clone(&child_user_ns),
                777u32,
                888u32,
                b"nl-child-passcred".as_slice(),
            ),
            (
                Arc::clone(&root_user_ns),
                0u32,
                0u32,
                b"nl-root-passcred".as_slice(),
            ),
        ] {
            proc_arc.lock().user_ns = Arc::clone(&user_ns);
            let sock = crate::netlink::create_netlink_socket_in_user_ns(
                Arc::clone(&net_ns),
                Arc::clone(&user_ns),
                SOCK_DGRAM,
                crate::netlink::NETLINK_ROUTE,
                0,
                NetlinkCallerCaps::all(false),
                false,
            )
            .expect("create netlink socket");
            sock.bind(0, GROUP_BIT, pid as u32)
                .expect("bind netlink group");
            assert!(!sock.passcred());

            let cap_entry = cap::CapEntry::with_flags(
                cap::CapObject::NetlinkSocket(cap::Socket::new(sock.id, sock.net_ns_id().raw())),
                cap::CapRights::READ | cap::CapRights::WRITE,
                cap::CapFlags::empty(),
            );

            HOOKS.fired.store(false, Ordering::SeqCst);
            *HOOKS.target.lock() = Some((Arc::clone(&sock), GROUP_BIT, payload));

            let mut rx_buf = [0u8; 64];
            let iov = [Iovec {
                iov_base: rx_buf.as_mut_ptr() as *const u8,
                iov_len: rx_buf.len(),
            }];
            let mut cmsg_buf = [0u8; 32];
            let mut msg = MsgHdr {
                msg_name: core::ptr::null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: iov.as_ptr(),
                msg_iovlen: iov.len(),
                msg_control: cmsg_buf.as_mut_ptr(),
                msg_controllen: cmsg_buf.len(),
                msg_flags: 0,
                _pad1: 0,
            };

            let recvd = sys_netlink_recvmsg_resolved(
                cap::CapId(1),
                &cap_entry,
                &sock,
                false,
                &task_ctx,
                &mut msg as *mut MsgHdr,
                0,
            )
            .expect("sys_netlink_recvmsg_resolved");

            assert!(HOOKS.fired.load(Ordering::SeqCst));
            assert_eq!(recvd, payload.len());
            assert_eq!(&rx_buf[..recvd], payload);
            assert_eq!(msg.msg_controllen, 32);
            assert_eq!(msg.msg_flags, 0);

            let cmsg_len = u64::from_ne_bytes(cmsg_buf[0..8].try_into().unwrap());
            let cmsg_level = i32::from_ne_bytes(cmsg_buf[8..12].try_into().unwrap());
            let cmsg_type = i32::from_ne_bytes(cmsg_buf[12..16].try_into().unwrap());
            let ucred_pid = u32::from_ne_bytes(cmsg_buf[16..20].try_into().unwrap());
            let ucred_uid = u32::from_ne_bytes(cmsg_buf[20..24].try_into().unwrap());
            let ucred_gid = u32::from_ne_bytes(cmsg_buf[24..28].try_into().unwrap());

            assert_eq!(cmsg_len, 28);
            assert_eq!(cmsg_level, 1); // SOL_SOCKET
            assert_eq!(cmsg_type, 2); // SCM_CREDENTIALS
            assert_eq!(ucred_pid, 0);
            assert_eq!(
                (ucred_uid, ucred_gid),
                (expected_uid, expected_gid),
                "lazy caller_user_ns lookup must translate kernel creds instead of (65534, 65534)"
            );

            crate::netlink::close_netlink_socket(sock.id);
        }
    }
}
