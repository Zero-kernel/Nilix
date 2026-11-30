//! Syscall family module: `AF_UNIX` / `socketpair` / `SCM_RIGHTS` (N4.1).
//!
//! Bridges Linux x86_64 socket syscalls for `AF_UNIX` descriptors to
//! `crate::unix_socket`, preserving Nilix's exact capability, LSM, heap
//! admission, `RF180-37` preflight publication, and lock-ordering invariants.

use super::*;
use crate::unix_socket::{
    self, FsSocketKey, InFlightFd, UnixAbstractName, UnixBoundAddr, UnixPathBuf, UnixPeerCred,
    UnixSockType, UnixSocketState, SCM_MAX_FD, UNIX_MAX_MSG_BYTES, UNIX_PATH_MAX,
};
use alloc::sync::Arc;
use mm::{AdmittedVec, HeapClass};

// ============================================================================
// Wire Helpers: sockaddr_un, cmsghdr, ucred
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(super) enum ParsedUnixAddr {
    /// `AF_UNSPEC` (used to disconnect a connected `SOCK_DGRAM` socket).
    Unspec,
    /// `addrlen == 2` (unnamed `AF_UNIX` address).
    Unnamed,
    /// Abstract namespace (`sun_path[0] == 0`, `addrlen > 2`).
    Abstract(UnixAbstractName),
    /// Filesystem pathname (`sun_path[0] != 0`, NUL-terminated or `addrlen`-bounded).
    Pathname(UnixPathBuf),
}

pub(super) fn read_sockaddr_un(
    user_addr: *const u8,
    addrlen: u32,
) -> Result<ParsedUnixAddr, SyscallError> {
    if user_addr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let len = addrlen as usize;
    if !(2..=(2 + UNIX_PATH_MAX)).contains(&len) {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(user_addr, len)?;
    let mut raw = [0u8; 2 + UNIX_PATH_MAX];
    copy_from_user(&mut raw[..len], user_addr)?;

    let family = u16::from_ne_bytes([raw[0], raw[1]]);
    if family == AF_UNSPEC as u16 {
        return Ok(ParsedUnixAddr::Unspec);
    }
    if family != AF_UNIX as u16 {
        return Err(SyscallError::EAFNOSUPPORT);
    }
    if len == 2 {
        return Ok(ParsedUnixAddr::Unnamed);
    }
    if raw[2] == 0 {
        let name = UnixAbstractName::from_slice(&raw[3..len]).ok_or(SyscallError::EINVAL)?;
        return Ok(ParsedUnixAddr::Abstract(name));
    }

    // Filesystem path: slice up to first NUL byte or end of `len`.
    let path_slice = &raw[2..len];
    let end = path_slice
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(path_slice.len());
    if end == 0 {
        return Err(SyscallError::EINVAL);
    }
    let _ = core::str::from_utf8(&path_slice[..end]).map_err(|_| SyscallError::EINVAL)?;
    let path = UnixPathBuf::from_slice(&path_slice[..end]).ok_or(SyscallError::ENAMETOOLONG)?;
    Ok(ParsedUnixAddr::Pathname(path))
}

pub(super) fn write_sockaddr_un(
    bound: &UnixBoundAddr,
    user_addr: *mut u8,
    user_len: *mut u32,
) -> Result<(), SyscallError> {
    if user_addr.is_null() {
        return Ok(());
    }
    if user_len.is_null() {
        return Err(SyscallError::EFAULT);
    }

    validate_user_ptr_mut(user_len as *mut u8, 4)?;
    let mut len_bytes = [0u8; 4];
    copy_from_user(&mut len_bytes, user_len as *const u8)?;
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    let mut wire = [0u8; 2 + UNIX_PATH_MAX];
    let actual_len = bound.encode_wire(&mut wire);
    let copy_len = (provided_len as usize).min(actual_len);
    if copy_len > 0 {
        validate_user_ptr_mut(user_addr, copy_len)?;
        copy_to_user(user_addr, &wire[..copy_len])?;
    }
    copy_to_user(user_len as *mut u8, &(actual_len as u32).to_ne_bytes())?;
    Ok(())
}

#[inline]
const fn cmsg_align(len: usize) -> usize {
    (len + 7) & !7
}

const CMSG_HDR_LEN: usize = core::mem::size_of::<CMsgHdr>(); // 16

#[inline]
fn current_peer_cred() -> Result<UnixPeerCred, SyscallError> {
    let ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    Ok(UnixPeerCred {
        pid: ctx.tgid as i32,
        uid: ctx.euid,
        gid: ctx.egid,
    })
}

/// Write `msg_namelen` (optional), `msg_controllen`, and `msg_flags` back to
/// user `struct msghdr`.
pub(super) fn write_msghdr_out_fields_full(
    user_msg: *mut MsgHdr,
    out_namelen: Option<u32>,
    out_controllen: usize,
    out_flags: i32,
) -> Result<(), SyscallError> {
    let base = user_msg as usize;
    if let Some(namelen) = out_namelen {
        let ptr = base
            .checked_add(core::mem::offset_of!(MsgHdr, msg_namelen))
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        validate_user_ptr_mut(ptr, 4)?;
        copy_to_user(ptr, &namelen.to_ne_bytes())?;
    }
    let ctrl_ptr = base
        .checked_add(core::mem::offset_of!(MsgHdr, msg_controllen))
        .ok_or(SyscallError::EFAULT)? as *mut u8;
    validate_user_ptr_mut(ctrl_ptr, 8)?;
    copy_to_user(ctrl_ptr, &out_controllen.to_ne_bytes())?;

    let flags_ptr = base
        .checked_add(core::mem::offset_of!(MsgHdr, msg_flags))
        .ok_or(SyscallError::EFAULT)? as *mut u8;
    validate_user_ptr_mut(flags_ptr, 4)?;
    copy_to_user(flags_ptr, &out_flags.to_ne_bytes())?;
    Ok(())
}

// ============================================================================
// Handle Lookup & Preflight Publication (RF180-37)
// ============================================================================

/// Returns `Some((cap_id, unix_id, nonblock))` iff `fd` is a `UnixSocketFile`.
pub(super) fn try_unix_handle_from_fd(
    fd: i32,
) -> Result<Option<(cap::CapId, u64, bool)>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (cap_id, unix_id) = {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let Some(unix) = fd_obj.as_any().downcast_ref::<UnixSocketFile>() else {
            return Ok(None);
        };
        (unix.cap_id_val(), unix.unix_id)
    };

    let sock = unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?;
    let nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
    Ok(Some((cap_id, unix_id, nonblock)))
}

/// Resolve and capability-verify a `UnixSocketState`.
pub(super) fn resolve_unix_socket(
    cap_id: cap::CapId,
    unix_id: u64,
) -> Result<(cap::CapEntry, Arc<UnixSocketState>), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let entry = {
        let proc = process.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        entry
    };
    let sock = unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?;
    Ok((entry, sock))
}

struct PreparedUnixPublication<'a> {
    descriptor: crate::process::PreparedFileDescriptor<UnixSocketFile>,
    fd_reservation: FdPublicationReservation,
    capability: AuthorizedCapReservation<'a>,
    net_ns_id: cap::NamespaceId,
}

impl PreparedUnixPublication<'_> {
    #[inline]
    fn process_context(&self) -> &lsm::ProcessCtx {
        self.capability.process_context()
    }

    #[inline]
    fn net_ns_id(&self) -> cap::NamespaceId {
        self.net_ns_id
    }

    fn commit(
        self,
        cap_entry: cap::CapEntry,
        socket: &Arc<UnixSocketState>,
        nonblocking: bool,
    ) -> (i32, cap::CapId) {
        let Self {
            descriptor,
            fd_reservation,
            capability,
            net_ns_id: _,
        } = self;
        socket.set_file_status_flags(if nonblocking {
            crate::process::FILE_STATUS_NONBLOCK
        } else {
            0
        });
        let cap_id = capability.cap_id();
        let grant = capability.install(cap_entry);
        let desc = descriptor.finalize(UnixSocketFile::new(cap_id, socket.id));
        let fd = match fd_reservation.install(desc) {
            Ok(fd) => fd,
            Err(_desc) => panic!("RF180-37: prepared AF_UNIX FD publication invariant failed"),
        };
        let audited_cap_id = grant.audit();
        debug_assert_eq!(cap_id, audited_cap_id);
        (fd, cap_id)
    }
}

fn prepare_unix_publication<'a>(
    process: ProcessArc,
    cap_authority: &'a crate::process::CapabilityTableAuthority,
    cloexec: bool,
) -> Result<PreparedUnixPublication<'a>, SyscallError> {
    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let (credentials, net_ns_id) = {
        let proc = process.lock();
        (proc.shared_credentials(), proc.net_ns.id())
    };
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, cap_authority, authorization)?
    };
    Ok(PreparedUnixPublication {
        descriptor,
        fd_reservation,
        capability,
        net_ns_id,
    })
}

fn unix_default_rights(ty: UnixSockType) -> cap::CapRights {
    let mut rights = cap::CapRights::READ
        | cap::CapRights::WRITE
        | cap::CapRights::BIND
        | cap::CapRights::CONNECT;
    if ty.is_connection_oriented() {
        rights |= cap::CapRights::LISTEN | cap::CapRights::ACCEPT;
    }
    rights
}

/// Resolve a `ParsedUnixAddr` target for `connect` / `sendto`.
fn resolve_unix_target(
    caller_ns: cap::NamespaceId,
    addr: ParsedUnixAddr,
) -> Result<Arc<UnixSocketState>, SyscallError> {
    match addr {
        ParsedUnixAddr::Unspec | ParsedUnixAddr::Unnamed => Err(SyscallError::EINVAL),
        ParsedUnixAddr::Abstract(name) => {
            unix_socket::lookup_unix_by_abstract(caller_ns, name).ok_or(SyscallError::ECONNREFUSED)
        }
        ParsedUnixAddr::Pathname(path_buf) => {
            let path_str =
                core::str::from_utf8(path_buf.as_bytes()).map_err(|_| SyscallError::EINVAL)?;
            let ext = get_vfs_extended_callbacks()?;
            let (stat, _mnt_id) = (ext.stat_at)(AT_FDCWD, path_str, true, false)?;
            if (stat.mode & 0o170000) != S_IFSOCK {
                return Err(SyscallError::ECONNREFUSED);
            }
            // Linux DAC: connecting/sending to a pathname AF_UNIX socket
            // requires write permission on the socket inode.
            if !crate::current_is_host_root() {
                let cred = current_peer_cred()?;
                let mode = stat.mode & 0o777;
                let allowed = if cred.uid == stat.uid {
                    (mode & 0o200) != 0
                } else if cred.gid == stat.gid {
                    (mode & 0o020) != 0
                } else {
                    (mode & 0o002) != 0
                };
                if !allowed {
                    return Err(SyscallError::EACCES);
                }
            }
            let key = FsSocketKey {
                dev: stat.dev,
                ino: stat.ino,
            };
            unix_socket::lookup_unix_by_fs_key(key).ok_or(SyscallError::ECONNREFUSED)
        }
    }
}

#[inline]
fn maybe_deliver_sigpipe(flags: u32) {
    if (flags & MSG_NOSIGNAL) == 0 {
        if let Some(pid) = current_pid() {
            let _ = crate::signal::send_signal_kernel(pid, crate::signal::Signal::SIGPIPE);
        }
    }
}

#[inline]
fn resolve_unix_timeout(
    sock: &UnixSocketState,
    nonblock: bool,
    flags: u32,
    is_send: bool,
) -> Option<u64> {
    if nonblock || (flags & MSG_DONTWAIT) != 0 {
        return Some(0);
    }
    let us = if is_send {
        sock.sndtimeo_us()
    } else {
        sock.rcvtimeo_us()
    };
    if us > 0 {
        Some(us.saturating_mul(1000))
    } else {
        None
    }
}

// ============================================================================
// SCM_RIGHTS Control Message Codec & Transactional FD Install
// ============================================================================

/// Parse `msg_control` from userspace and extract detached `InFlightFd`s for
/// `SCM_RIGHTS`. Drops any staged FDs outside locks on error.
fn parse_sendmsg_control(
    process: &ProcessArc,
    msg_control: *const u8,
    msg_controllen: usize,
) -> Result<AdmittedVec<InFlightFd>, SyscallError> {
    let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
    if msg_controllen == 0 {
        return Ok(rights);
    }
    if msg_control.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // Bound control buffer to prevent oversized staging allocations.
    const MAX_CONTROL_BYTES: usize = 4096;
    if msg_controllen > MAX_CONTROL_BYTES {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(msg_control, msg_controllen)?;
    let mut buf = try_admitted_zeroed_buffer(HeapClass::SocketPayload, msg_controllen)?;
    copy_from_user(&mut buf, msg_control)?;

    // First pass: decode cmsg headers and collect raw fd numbers without holding
    // Process lock.
    let mut raw_fds = [0i32; SCM_MAX_FD];
    let mut fd_count = 0usize;
    let mut offset = 0usize;

    while offset < buf.len() {
        if buf.len() - offset < CMSG_HDR_LEN {
            return Err(SyscallError::EINVAL);
        }
        let cmsg_len = usize::from_ne_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]);
        let cmsg_level = i32::from_ne_bytes([
            buf[offset + 8],
            buf[offset + 9],
            buf[offset + 10],
            buf[offset + 11],
        ]);
        let cmsg_type = i32::from_ne_bytes([
            buf[offset + 12],
            buf[offset + 13],
            buf[offset + 14],
            buf[offset + 15],
        ]);

        if cmsg_len < CMSG_HDR_LEN || cmsg_len > buf.len() - offset {
            return Err(SyscallError::EINVAL);
        }
        let data = &buf[offset + CMSG_HDR_LEN..offset + cmsg_len];

        match (cmsg_level, cmsg_type) {
            (SOL_SOCKET, SCM_RIGHTS) => {
                if data.len() % 4 != 0 {
                    return Err(SyscallError::EINVAL);
                }
                let n = data.len() / 4;
                if fd_count.saturating_add(n) > SCM_MAX_FD {
                    return Err(SyscallError::EINVAL);
                }
                for i in 0..n {
                    let b = i * 4;
                    let fd = i32::from_ne_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
                    if fd < 0 {
                        return Err(SyscallError::EBADF);
                    }
                    raw_fds[fd_count] = fd;
                    fd_count += 1;
                }
            }
            (SOL_SOCKET, SCM_CREDENTIALS) => {
                if data.len() != core::mem::size_of::<UCred>() {
                    return Err(SyscallError::EINVAL);
                }
                let pid = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                let uid = u32::from_ne_bytes([data[4], data[5], data[6], data[7]]);
                let gid = u32::from_ne_bytes([data[8], data[9], data[10], data[11]]);
                let me = current_peer_cred()?;
                if !crate::current_is_host_root()
                    && (pid != me.pid || uid != me.uid || gid != me.gid)
                {
                    return Err(SyscallError::EPERM);
                }
            }
            _ => return Err(SyscallError::EINVAL),
        }

        let step = cmsg_align(cmsg_len);
        if step == 0 || offset.checked_add(step).is_none() {
            return Err(SyscallError::EINVAL);
        }
        offset += step;
    }

    if fd_count == 0 {
        return Ok(rights);
    }

    rights
        .try_reserve_exact(fd_count)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Second pass: under ONE Process lock, validate every FD + capability and
    // create detached clones. On error, release `proc` lock BEFORE dropping
    // `rights` (avoids lock inversion if a FileDescriptor::drop runs).
    let mut leftover_fd: Option<InFlightFd> = None;
    let collect_err = {
        let proc = process.lock();
        let mut err: Option<SyscallError> = None;
        for &fd in &raw_fds[..fd_count] {
            let Some(fd_obj) = proc.get_fd(fd) else {
                err = Some(SyscallError::EBADF);
                break;
            };
            let cap_entry = match fd_obj.cap_id() {
                Some(cid) => match proc.capability_lookup(cid) {
                    Ok(entry) => Some(entry),
                    Err(e) => {
                        err = Some(cap_error_to_syscall(e));
                        break;
                    }
                },
                None => None,
            };
            let unix_id = fd_obj
                .as_any()
                .downcast_ref::<UnixSocketFile>()
                .map(|u| u.unix_id);
            let detached = match fd_obj.try_clone_detached_for_transfer() {
                Ok(d) => d,
                Err(()) => {
                    err = Some(SyscallError::ENOMEM);
                    break;
                }
            };
            match InFlightFd::try_new(detached, cap_entry, unix_id) {
                Ok(inflight) => {
                    if let Err((_, returned)) = rights.try_push(inflight) {
                        leftover_fd = Some(returned);
                        err = Some(SyscallError::ENOMEM);
                        break;
                    }
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        err
    };

    drop(leftover_fd);
    if let Some(e) = collect_err {
        drop(rights);
        return Err(e);
    }

    Ok(rights)
}

// ============================================================================
// Syscall Implementations
// ============================================================================

/// Create an `AF_UNIX` socket (`socket(AF_UNIX, type, protocol)`).
pub(super) fn sys_unix_socket(type_: i32, protocol: i32) -> SyscallResult {
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    let ty = UnixSockType::from_raw(clean_ty).ok_or(SyscallError::EPROTOTYPE)?;

    if protocol != 0 {
        return Err(SyscallError::EPROTONOSUPPORT);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let cap_authority = { process.lock().capability_table_authority() };

    let (prepared, socket) = socket_publish_after_preflight(
        || prepare_unix_publication(process.clone(), &cap_authority, cloexec),
        |prepared| {
            let lsm_ctx = lsm::NetCtx {
                socket_id: 0,
                proto: 1,
                local: 0,
                local_port: 0,
                remote: 0,
                remote_port: 0,
                cap: None,
            };
            lsm::hook_net_socket(prepared.process_context(), &lsm_ctx)
                .map_err(lsm_error_to_syscall)?;
            unix_socket::create_unix_socket(ty, prepared.net_ns_id(), *prepared.process_context())
        },
    )?;

    let rights = unix_default_rights(ty);
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::UnixSocket(cap::Socket::new(socket.id, socket.net_ns_id.raw())),
        rights,
        cap::CapFlags::empty(),
    );
    let (fd, _cap_id) = prepared.commit(cap_entry, &socket, nonblock);
    Ok(fd as usize)
}

/// Linux `socketpair(2)` (syscall 53).
pub(super) fn sys_socketpair(
    domain: i32,
    type_: i32,
    protocol: i32,
    sv: *mut i32,
) -> SyscallResult {
    if domain as u32 != AF_UNIX {
        return Err(SyscallError::EAFNOSUPPORT);
    }
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    let ty = UnixSockType::from_raw(clean_ty).ok_or(SyscallError::EPROTOTYPE)?;

    if protocol != 0 {
        return Err(SyscallError::EPROTONOSUPPORT);
    }
    if sv.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(sv as *mut u8, 8)?;
    verify_user_memory(sv as *const u8, 8, true)?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let cred = current_peer_cred()?;
    let cap_authority = { process.lock().capability_table_authority() };

    // RF180-37: preflight BOTH descriptors + caps before creating the pair.
    let prepared0 = prepare_unix_publication(process.clone(), &cap_authority, cloexec)?;
    let prepared1 = prepare_unix_publication(process.clone(), &cap_authority, cloexec)?;

    // Mandatory LSM mediation for socket creation.
    let lsm_ctx = lsm::NetCtx {
        socket_id: 0,
        proto: 1,
        local: 0,
        local_port: 0,
        remote: 0,
        remote_port: 0,
        cap: None,
    };
    lsm::hook_net_socket(prepared0.process_context(), &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let (sock0, sock1) = unix_socket::create_unix_socketpair(
        ty,
        prepared0.net_ns_id(),
        *prepared0.process_context(),
        cred,
    )?;

    let rights = unix_default_rights(ty);
    let entry0 = cap::CapEntry::with_flags(
        cap::CapObject::UnixSocket(cap::Socket::new(sock0.id, sock0.net_ns_id.raw())),
        rights,
        cap::CapFlags::empty(),
    );
    let entry1 = cap::CapEntry::with_flags(
        cap::CapObject::UnixSocket(cap::Socket::new(sock1.id, sock1.net_ns_id.raw())),
        rights,
        cap::CapFlags::empty(),
    );

    let (fd0, _cap0) = prepared0.commit(entry0, &sock0, nonblock);
    let (fd1, _cap1) = prepared1.commit(entry1, &sock1, nonblock);

    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&fd0.to_ne_bytes());
    out[4..8].copy_from_slice(&fd1.to_ne_bytes());
    if let Err(e) = copy_to_user(sv as *mut u8, &out) {
        // Clean up both published FDs if concurrent unmap caused a copyout fault.
        let removed0 = { process.lock().remove_fd(fd0) };
        let removed1 = { process.lock().remove_fd(fd1) };
        drop(removed0);
        drop(removed1);
        return Err(e);
    }

    Ok(0)
}

pub(super) fn sys_unix_bind(
    cap_id: cap::CapId,
    unix_id: u64,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    if sock.bound_addr() != UnixBoundAddr::Unbound {
        return Err(SyscallError::EINVAL);
    }

    let parsed = read_sockaddr_un(addr, addrlen)?;
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_bind(&proc_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    match parsed {
        ParsedUnixAddr::Unspec | ParsedUnixAddr::Unnamed => Err(SyscallError::EINVAL),
        ParsedUnixAddr::Abstract(name) => {
            unix_socket::bind_unix_abstract(&sock, name)?;
            Ok(0)
        }
        ParsedUnixAddr::Pathname(path_buf) => {
            let path_str =
                core::str::from_utf8(path_buf.as_bytes()).map_err(|_| SyscallError::EINVAL)?;
            let ext = get_vfs_extended_callbacks()?;
            // VFS.create_at applies the current process umask to permission bits.
            let mode = S_IFSOCK | 0o777;
            match (ext.create_at)(AT_FDCWD, path_str, mode) {
                Ok(()) => {}
                Err(SyscallError::EEXIST) => return Err(SyscallError::EADDRINUSE),
                Err(e) => return Err(e),
            }
            let (stat, _mnt_id) = match (ext.stat_at)(AT_FDCWD, path_str, false, false) {
                Ok(pair) => pair,
                Err(e) => {
                    let _ = (ext.unlink_at)(AT_FDCWD, path_str, Some(false));
                    return Err(e);
                }
            };
            let key = FsSocketKey {
                dev: stat.dev,
                ino: stat.ino,
            };
            if let Err(e) = unix_socket::bind_unix_pathname(&sock, key, path_buf) {
                let _ = (ext.unlink_at)(AT_FDCWD, path_str, Some(false));
                return Err(e);
            }
            Ok(0)
        }
    }
}

pub(super) fn sys_unix_listen(cap_id: cap::CapId, unix_id: u64, backlog: i32) -> SyscallResult {
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::LISTEN) {
        return Err(SyscallError::EACCES);
    }
    let effective_backlog = if backlog <= 0 { 1u32 } else { backlog as u32 };
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_listen(&proc_ctx, &lsm_ctx, effective_backlog).map_err(lsm_error_to_syscall)?;

    unix_socket::listen_unix(&sock, effective_backlog)?;
    Ok(0)
}

pub(super) fn sys_unix_accept(
    cap_id: cap::CapId,
    unix_id: u64,
    listener_nonblock: bool,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !sock.ty.is_connection_oriented() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if !entry.rights.allows(cap::CapRights::ACCEPT) {
        return Err(SyscallError::EACCES);
    }
    if !sock.is_listening() {
        return Err(SyscallError::EINVAL);
    }
    if !addr.is_null() && addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let cap_authority = { process.lock().capability_table_authority() };
    let cloexec = (accept_flags & SOCK_CLOEXEC) != 0;
    let child_nonblock = (accept_flags & SOCK_NONBLOCK) != 0;

    const ACCEPT_LOST_RACE_YIELD_THRESHOLD: u32 = 16;
    let mut lost_races: u32 = 0;

    let (prepared, child) = loop {
        let attempt = accept_after_preflight(
            sock.has_pending_accept(),
            || prepare_unix_publication(process.clone(), &cap_authority, cloexec),
            || sock.pop_pending_accept(),
        )?;
        match attempt {
            AcceptPublicationAttempt::Ready { prepared, child } => break (prepared, child),
            AcceptPublicationAttempt::LostRace => {
                lost_races += 1;
                if lost_races >= ACCEPT_LOST_RACE_YIELD_THRESHOLD {
                    if listener_nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    lost_races = 0;
                    if let Some(p) = current_pid().and_then(get_process) {
                        p.lock().enter_ready_at(crate::get_ticks());
                    }
                    yield_with_deferred_work();
                }
                continue;
            }
            AcceptPublicationAttempt::NotReady => {
                if listener_nonblock {
                    return Err(SyscallError::EAGAIN);
                }
                match sock.accept_wait_queue().wait_with_timeout(None) {
                    net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
                    net::WaitOutcome::Closed => return Err(SyscallError::ECONNABORTED),
                    net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                    net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                }
            }
        }
    };

    // Mandatory LSM accept mediation.
    let lsm_ctx = child.lsm_ctx(Some(cap_id));
    if let Err(e) = lsm::hook_net_accept(prepared.process_context(), &lsm_ctx) {
        unix_socket::close_unix_socket(child.id);
        return Err(lsm_error_to_syscall(e));
    }

    // Capability monotonicity: accepted child gets (READ|WRITE) & listener rights.
    let child_rights = (cap::CapRights::READ | cap::CapRights::WRITE) & entry.rights;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::UnixSocket(cap::Socket::new(child.id, child.net_ns_id.raw())),
        child_rights,
        cap::CapFlags::empty(),
    );
    let (new_fd, _new_cap) = prepared.commit(cap_entry, &child, child_nonblock);

    if !addr.is_null() {
        let peer_addr = child.peer_bound_addr().unwrap_or(UnixBoundAddr::Unbound);
        let _ = write_sockaddr_un(&peer_addr, addr, addrlen);
    }

    Ok(new_fd as usize)
}

pub(super) fn sys_unix_connect(
    cap_id: cap::CapId,
    unix_id: u64,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::CONNECT) {
        return Err(SyscallError::EACCES);
    }

    let parsed = read_sockaddr_un(addr, addrlen)?;
    if matches!(parsed, ParsedUnixAddr::Unspec) {
        unix_socket::disconnect_unix_dgram(&sock)?;
        return Ok(0);
    }

    let target = resolve_unix_target(sock.net_ns_id, parsed)?;
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let mut lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm_ctx.remote = target.bound_addr().lsm_hash();
    lsm::hook_net_connect(&proc_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let cred = current_peer_cred()?;
    unix_socket::connect_unix(&sock, &target, cred, target.creator)?;
    Ok(0)
}

pub(super) fn sys_unix_sendto(
    cap_id: cap::CapId,
    unix_id: u64,
    nonblock: bool,
    buf: *const u8,
    len: usize,
    flags: u32,
    dest_addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    if len > UNIX_MAX_MSG_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }

    let explicit_target = if !dest_addr.is_null() && addrlen != 0 {
        let parsed = read_sockaddr_un(dest_addr, addrlen)?;
        Some(resolve_unix_target(sock.net_ns_id, parsed)?)
    } else {
        None
    };

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let mut lsm_ctx = sock.lsm_ctx(Some(cap_id));
    if let Some(ref t) = explicit_target {
        lsm_ctx.remote = t.bound_addr().lsm_hash();
    }
    lsm::hook_net_send(&proc_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let mut data = AdmittedVec::new(HeapClass::SocketPayload);
    if len > 0 {
        validate_user_ptr(buf, len)?;
        let mut staging = try_admitted_zeroed_buffer(HeapClass::SocketPayload, len)?;
        copy_from_user(&mut staging, buf)?;
        data = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, staging.as_slice())
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let cred = current_peer_cred()?;
    let timeout = resolve_unix_timeout(&sock, nonblock, flags, true);
    let res = unix_socket::send_unix_message(
        &sock,
        explicit_target,
        data,
        AdmittedVec::new(HeapClass::SocketPayload),
        cred,
        timeout,
    );
    if matches!(res, Err(SyscallError::EPIPE)) {
        maybe_deliver_sigpipe(flags);
    }
    res
}

pub(super) fn sys_unix_sendmsg(
    cap_id: cap::CapId,
    unix_id: u64,
    nonblock: bool,
    msg: *const MsgHdr,
    flags: u32,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }

    let hdr = read_msghdr_from_user(msg)?;
    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;

    let explicit_target = if !hdr.msg_name.is_null() && hdr.msg_namelen != 0 {
        let parsed = read_sockaddr_un(hdr.msg_name as *const u8, hdr.msg_namelen)?;
        Some(resolve_unix_target(sock.net_ns_id, parsed)?)
    } else {
        None
    };

    let staging = gather_iovecs_from_user(
        &iov_array,
        HeapClass::SocketPayload,
        UNIX_MAX_MSG_BYTES,
        SyscallError::EMSGSIZE,
    )?;
    let data = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, staging.as_slice())
        .map_err(|_| SyscallError::ENOMEM)?;
    drop(staging);

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let mut lsm_ctx = sock.lsm_ctx(Some(cap_id));
    if let Some(ref t) = explicit_target {
        lsm_ctx.remote = t.bound_addr().lsm_hash();
    }
    lsm::hook_net_send(&proc_ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let rights = parse_sendmsg_control(&process, hdr.msg_control as *const u8, hdr.msg_controllen)?;

    let cred = current_peer_cred()?;
    let timeout = resolve_unix_timeout(&sock, nonblock, flags, true);
    let res = unix_socket::send_unix_message(&sock, explicit_target, data, rights, cred, timeout);
    if matches!(res, Err(SyscallError::EPIPE)) {
        maybe_deliver_sigpipe(flags);
    }
    res
}

pub(super) fn sys_unix_recvfrom(
    cap_id: cap::CapId,
    unix_id: u64,
    nonblock: bool,
    buf: *mut u8,
    len: usize,
    flags: u32,
    src_addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_PEEK)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if len > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if !src_addr.is_null() && addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if len != 0 {
        validate_user_ptr_mut(buf, len)?;
    }

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(&proc_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let is_peek = (flags & MSG_PEEK) != 0;
    let timeout = resolve_unix_timeout(&sock, nonblock, flags, false);
    let staged = unix_socket::begin_unix_recv(&sock, len, is_peek, timeout)?;

    let copy_res: Result<usize, SyscallError> = (|| {
        if !src_addr.is_null() && !staged.chunk().eof {
            write_sockaddr_un(&staged.chunk().sender_addr, src_addr, addrlen)?;
        }
        let data = staged.chunk().data.as_slice();
        if !data.is_empty() {
            copy_to_user(buf, data)?;
        }
        Ok(data.len())
    })();

    match copy_res {
        Ok(n) => {
            unix_socket::commit_unix_recv(&sock, staged);
            Ok(n)
        }
        Err(e) => {
            unix_socket::rollback_unix_recv(&sock, staged);
            Err(e)
        }
    }
}

/// Shared vectored receive core for `sys_readv` and `sys_recvmsg` on `AF_UNIX`.
pub(super) fn recv_unix_into_iovecs(
    cap_id: cap::CapId,
    unix_id: u64,
    nonblock: bool,
    iovs: &[Iovec],
    total_cap: usize,
    flags: u32,
    msg_name_out: Option<(*mut u8, u32)>,
    msg_control_out: Option<(*mut u8, usize)>,
    msg_hdr_user: Option<*mut MsgHdr>,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_PEEK | MSG_CMSG_CLOEXEC)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if total_cap > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if total_cap != 0 {
        validate_iovecs_writable(iovs, total_cap)?;
    }

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(&proc_ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;

    let is_peek = (flags & MSG_PEEK) != 0;
    let cmsg_cloexec = (flags & MSG_CMSG_CLOEXEC) != 0;
    let timeout = resolve_unix_timeout(&sock, nonblock, flags, false);
    let mut staged = unix_socket::begin_unix_recv(&sock, total_cap, is_peek, timeout)?;

    let pid = match current_pid() {
        Some(p) => p,
        None => {
            unix_socket::rollback_unix_recv(&sock, staged);
            return Err(SyscallError::ESRCH);
        }
    };
    let process = match get_process(pid) {
        Some(p) => p,
        None => {
            unix_socket::rollback_unix_recv(&sock, staged);
            return Err(SyscallError::ESRCH);
        }
    };

    // Determine how many SCM_RIGHTS FDs fit in caller's msg_control buffer.
    let total_rights = staged.chunk().rights.len();
    let (ctrl_ptr, ctrl_cap) = msg_control_out.unwrap_or((core::ptr::null_mut(), 0));
    let max_fds = if !ctrl_ptr.is_null() && ctrl_cap >= CMSG_HDR_LEN + 4 {
        (ctrl_cap - CMSG_HDR_LEN) / 4
    } else {
        0
    };
    let deliver_count = total_rights.min(max_fds);
    let ctrunc = deliver_count < total_rights;

    // Preflight FD + capability reservations BEFORE any usercopy or commit so
    // EMFILE / ENOMEM / EACCES leaves the message & rights intact in rx_queue!
    let cap_authority = { process.lock().capability_table_authority() };
    let mut fd_reservations = AdmittedVec::<FdPublicationReservation>::new(HeapClass::BlockingIo);
    let mut cap_reservations =
        AdmittedVec::<Option<AuthorizedCapReservation<'_>>>::new(HeapClass::BlockingIo);

    let preflight_res: Result<usize, SyscallError> = (|| {
        if deliver_count > 0 {
            let payload_bytes = deliver_count * 4;
            let raw_cmsg_len = CMSG_HDR_LEN + payload_bytes;
            let write_bytes = cmsg_align(raw_cmsg_len).min(ctrl_cap);
            validate_user_ptr_mut(ctrl_ptr, write_bytes)?;
            verify_user_memory(ctrl_ptr as *const u8, write_bytes, true)?;

            fd_reservations
                .try_reserve_exact(deliver_count)
                .map_err(|_| SyscallError::ENOMEM)?;
            cap_reservations
                .try_reserve_exact(deliver_count)
                .map_err(|_| SyscallError::ENOMEM)?;

            let credentials = { process.lock().shared_credentials() };
            for i in 0..deliver_count {
                let fd_res = FdPublicationReservation::try_new(process.clone(), cmsg_cloexec)?;
                let cap_res = if staged.chunk().rights.as_slice()[i].cap_entry.is_some() {
                    let auth = credentials.begin_authorization();
                    let proc = process.lock();
                    Some(prepare_cap_allocation_authorized(
                        &proc,
                        &cap_authority,
                        auth,
                    )?)
                } else {
                    None
                };
                fd_reservations
                    .try_push(fd_res)
                    .map_err(|_| SyscallError::ENOMEM)?;
                cap_reservations
                    .try_push(cap_res)
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }

        // Copy payload into user iovecs before committing FD reservations.
        let data = staged.chunk().data.as_slice();
        if !data.is_empty() {
            copy_slice_to_iovecs(iovs, data)?;
        }

        // Copy optional sender address into msg_name.
        let mut out_namelen: Option<u32> = None;
        if let Some((name_ptr, name_cap)) = msg_name_out {
            if !name_ptr.is_null() && !staged.chunk().eof {
                let mut wire = [0u8; 2 + UNIX_PATH_MAX];
                let actual_len = staged.chunk().sender_addr.encode_wire(&mut wire);
                let write_len = (name_cap as usize).min(actual_len);
                if write_len > 0 {
                    validate_user_ptr_mut(name_ptr, write_len)?;
                    copy_to_user(name_ptr, &wire[..write_len])?;
                }
                out_namelen = Some(actual_len as u32);
            }
        }

        // Validate msg_hdr output fields writable before committing FDs.
        if let Some(user_msg) = msg_hdr_user {
            validate_user_ptr_mut(user_msg as *mut u8, core::mem::size_of::<MsgHdr>())?;
            verify_user_memory(user_msg as *const u8, core::mem::size_of::<MsgHdr>(), true)?;
        }

        // Infallible commit phase: install transferred FDs + capabilities and
        // serialize the SOL_SOCKET / SCM_RIGHTS cmsghdr.
        let mut out_controllen = 0usize;
        if deliver_count > 0 {
            let mut rights = staged.take_rights();
            let mut installed_fds = [0i32; SCM_MAX_FD];
            let mut idx = 0usize;

            // Pop reservations from the front in order by reversing into a stack
            // or consuming rights via remove(0) (deliver_count <= 16).
            while idx < deliver_count {
                let inflight = rights.remove(0).expect("deliver_count <= rights.len()");
                let fd_res = fd_reservations.remove(0).expect("fd_res present");
                let cap_res = cap_reservations.remove(0).expect("cap_res present");

                if let (Some(cap_entry), Some(cap_res)) = (inflight.cap_entry, cap_res) {
                    let new_cap_id = cap_res.cap_id();
                    let grant = cap_res.install(cap_entry);
                    inflight.descriptor.set_cap_id(new_cap_id);
                    let _ = grant.audit();
                }

                let new_fd = match fd_res.install(inflight.descriptor) {
                    Ok(fd) => fd,
                    Err(_) => {
                        panic!("RF180-37: prepared SCM_RIGHTS FD publication invariant failed")
                    }
                };
                installed_fds[idx] = new_fd;
                idx += 1;
            }
            // Drop any remaining truncated FDs outside locks.
            drop(rights);

            let cmsg_len = CMSG_HDR_LEN + deliver_count * 4;
            let write_len = cmsg_align(cmsg_len).min(ctrl_cap);
            let mut cmsg_buf = [0u8; CMSG_HDR_LEN + SCM_MAX_FD * 4 + 8];
            cmsg_buf[0..8].copy_from_slice(&cmsg_len.to_ne_bytes());
            cmsg_buf[8..12].copy_from_slice(&SOL_SOCKET.to_ne_bytes());
            cmsg_buf[12..16].copy_from_slice(&SCM_RIGHTS.to_ne_bytes());
            for i in 0..deliver_count {
                let off = CMSG_HDR_LEN + i * 4;
                cmsg_buf[off..off + 4].copy_from_slice(&installed_fds[i].to_ne_bytes());
            }
            copy_to_user(ctrl_ptr, &cmsg_buf[..write_len])?;
            out_controllen = write_len;
        }

        let mut out_flags: i32 = 0;
        if staged.chunk().truncated {
            out_flags |= MSG_TRUNC as i32;
        }
        if staged.chunk().eor {
            out_flags |= MSG_EOR as i32;
        }
        if ctrunc {
            out_flags |= MSG_CTRUNC as i32;
        }
        if let Some(user_msg) = msg_hdr_user {
            write_msghdr_out_fields_full(user_msg, out_namelen, out_controllen, out_flags)?;
        }

        Ok(staged.chunk().data.len())
    })();

    drop(cap_reservations);
    drop(fd_reservations);

    match preflight_res {
        Ok(copied) => {
            unix_socket::commit_unix_recv(&sock, staged);
            Ok(copied)
        }
        Err(e) => {
            unix_socket::rollback_unix_recv(&sock, staged);
            Err(e)
        }
    }
}

pub(super) fn sys_unix_getsockname(
    cap_id: cap::CapId,
    unix_id: u64,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    let (_entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let bound = sock.bound_addr();
    write_sockaddr_un(&bound, addr, addrlen)?;
    Ok(0)
}

pub(super) fn sys_unix_getpeername(
    cap_id: cap::CapId,
    unix_id: u64,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    let (_entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let peer = sock.peer_bound_addr()?;
    write_sockaddr_un(&peer, addr, addrlen)?;
    Ok(0)
}

pub(super) fn sys_unix_setsockopt(
    cap_id: cap::CapId,
    unix_id: u64,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
) -> SyscallResult {
    let (_entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_setsockopt(&proc_ctx, &lsm_ctx, level, optname).map_err(lsm_error_to_syscall)?;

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
        let mut bytes = [0u8; 4];
        copy_from_user(&mut bytes, optval)?;
        Ok(i32::from_ne_bytes(bytes))
    };

    let read_timeval_us = || -> Result<u64, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 16 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(optval, 16)?;
        let mut bytes = [0u8; 16];
        copy_from_user(&mut bytes, optval)?;
        let tv_sec = i64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let tv_usec = i64::from_ne_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000).contains(&tv_usec) {
            return Err(SyscallError::EINVAL);
        }
        Ok((tv_sec as u64)
            .saturating_mul(1_000_000)
            .saturating_add(tv_usec as u64))
    };

    match (level, optname) {
        (SOL_SOCKET, SO_RCVBUF) => {
            let val = read_i32_opt()?;
            sock.set_rcvbuf(if val < 0 { 0 } else { val as u32 });
            Ok(0)
        }
        (SOL_SOCKET, SO_SNDBUF) => {
            let val = read_i32_opt()?;
            sock.set_sndbuf(if val < 0 { 0 } else { val as u32 });
            Ok(0)
        }
        (SOL_SOCKET, SO_RCVTIMEO) => {
            sock.set_rcvtimeo_us(read_timeval_us()?);
            Ok(0)
        }
        (SOL_SOCKET, SO_SNDTIMEO) => {
            sock.set_sndtimeo_us(read_timeval_us()?);
            Ok(0)
        }
        (SOL_SOCKET, SO_PASSCRED) => {
            sock.set_passcred(read_i32_opt()? != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_REUSEADDR) => {
            let _ = read_i32_opt()?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

pub(super) fn sys_unix_getsockopt(
    cap_id: cap::CapId,
    unix_id: u64,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
) -> SyscallResult {
    let (_entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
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

    let write_bytes = |data: &[u8]| -> SyscallResult {
        let write_len = (provided_len as usize).min(data.len());
        if write_len > 0 {
            validate_user_ptr_mut(optval, write_len)?;
            copy_to_user(optval, &data[..write_len])?;
        }
        copy_to_user(optlen as *mut u8, &(write_len as u32).to_ne_bytes())?;
        Ok(0)
    };
    let write_i32 = |v: i32| -> SyscallResult { write_bytes(&v.to_ne_bytes()) };

    match (level, optname) {
        (SOL_SOCKET, SO_TYPE) => write_i32(sock.ty.to_raw()),
        (SOL_SOCKET, SO_ERROR) => write_i32(sock.take_pending_error()),
        (SOL_SOCKET, SO_RCVBUF) => write_i32(sock.rcvbuf() as i32),
        (SOL_SOCKET, SO_SNDBUF) => write_i32(sock.sndbuf() as i32),
        (SOL_SOCKET, SO_PASSCRED) => write_i32(i32::from(sock.passcred())),
        (SOL_SOCKET, SO_ACCEPTCONN) => write_i32(i32::from(sock.is_listening())),
        (SOL_SOCKET, SO_PEERCRED) => {
            let cred = sock.peer_cred().unwrap_or(UnixPeerCred {
                pid: 0,
                uid: u32::MAX,
                gid: u32::MAX,
            });
            let mut buf = [0u8; 12];
            buf[0..4].copy_from_slice(&cred.pid.to_ne_bytes());
            buf[4..8].copy_from_slice(&cred.uid.to_ne_bytes());
            buf[8..12].copy_from_slice(&cred.gid.to_ne_bytes());
            write_bytes(&buf)
        }
        (SOL_SOCKET, SO_RCVTIMEO | SO_SNDTIMEO) => {
            let us = if optname == SO_RCVTIMEO {
                sock.rcvtimeo_us()
            } else {
                sock.sndtimeo_us()
            };
            let tv_sec = (us / 1_000_000) as i64;
            let tv_usec = (us % 1_000_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
            buf[8..16].copy_from_slice(&tv_usec.to_ne_bytes());
            write_bytes(&buf)
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

pub(super) fn sys_unix_shutdown(cap_id: cap::CapId, unix_id: u64, how: i32) -> SyscallResult {
    if !(0..=2).contains(&how) {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    if how != 0 && !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_shutdown(&proc_ctx, &lsm_ctx, how).map_err(lsm_error_to_syscall)?;

    unix_socket::shutdown_unix(&sock, how)?;
    Ok(0)
}
