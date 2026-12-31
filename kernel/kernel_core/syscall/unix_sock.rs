//! Syscall family module: `AF_UNIX` / `socketpair` / `SCM_RIGHTS`.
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

fn decode_sockaddr_un_slice(raw: &[u8]) -> Result<ParsedUnixAddr, SyscallError> {
    let len = raw.len();
    if !(2..=(2 + UNIX_PATH_MAX)).contains(&len) {
        return Err(SyscallError::EINVAL);
    }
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
    decode_sockaddr_un_slice(&raw[..len])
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
const CRED_CMSG_LEN: usize = CMSG_HDR_LEN + core::mem::size_of::<UCred>(); // 28
const CRED_CMSG_SPACE: usize = cmsg_align(CRED_CMSG_LEN); // 32

/// Snapshot the calling process's canonical host credentials (`host_tgid`,
/// host-mapped `euid`/`egid`) AND S7 effective-host-UID quota principal from
/// ONE authorized `(Credentials, UserNamespace)` snapshot so a concurrent
/// `CLONE_THREAD` `setresuid` can never split `SO_PEERCRED` from quota ownership.
fn current_host_peer_cred_and_principal(
) -> Result<(UnixPeerCred, mm::resource_ledger::ResourcePrincipal), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let mut creds_arc = {
        let proc = process.lock();
        proc.shared_credentials()
    };
    let (host_tgid, host_uid, host_gid, in_initial_user_ns) = loop {
        let auth = creds_arc.begin_authorization();
        let verified = {
            let proc = process.lock();
            let live_creds = proc.shared_credentials();
            if Arc::ptr_eq(&live_creds, &creds_arc) {
                Ok((proc.tgid, Arc::clone(&proc.user_ns)))
            } else {
                Err(live_creds)
            }
        };
        match verified {
            Ok((host_tgid, user_ns)) => {
                let creds = auth.read();
                let (host_uid, host_gid) = creds.host_effective_ids(&user_ns);
                break (host_tgid, host_uid, host_gid, user_ns.is_root());
            }
            Err(next_creds) => {
                drop(auth);
                creds_arc = next_creds;
                core::hint::spin_loop();
            }
        }
    };
    let peer_cred = UnixPeerCred {
        host_tgid,
        host_uid,
        host_gid,
    };
    let principal = match host_uid {
        Some(uid) => {
            mm::resource_ledger::ResourcePrincipal::effective_host_uid(uid, in_initial_user_ns)
        }
        None => mm::resource_ledger::ResourcePrincipal::effective_host_uid(
            mm::resource_ledger::UNMAPPED_HOST_UID,
            false,
        ),
    };
    Ok((peer_cred, principal))
}

/// Snapshot the calling process's canonical host credentials (`host_tgid`,
/// host-mapped `euid`/`egid`) using the same origin-aware credential and
/// user-namespace snapshot as `SO_PEERCRED` and AF_UNIX quota accounting.
fn current_host_peer_cred() -> Result<UnixPeerCred, SyscallError> {
    current_host_peer_cred_and_principal().map(|(cred, _)| cred)
}

/// Translate canonical host `UnixPeerCred` into the calling process's owning
/// PID namespace (`0` if not visible) and user namespace (`65534` if unmapped).
fn translate_peer_cred_for_caller(cred: UnixPeerCred) -> Result<UCred, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (owning_pid_ns, user_ns) = {
        let proc = process.lock();
        let pid_ns = proc.pid_ns_chain.last().map(|m| m.ns.clone());
        (pid_ns, proc.user_ns.clone())
    };
    let ns_pid = if cred.host_tgid == 0 {
        0i32
    } else if let Some(pid_ns) = owning_pid_ns {
        if pid_ns.is_root() {
            cred.host_tgid as i32
        } else {
            pid_ns.lookup_ns_pid(cred.host_tgid).unwrap_or(0) as i32
        }
    } else {
        cred.host_tgid as i32
    };
    let ns_uid = cred
        .host_uid
        .and_then(|u| user_ns.map_uid_to_ns(u))
        .unwrap_or(65534);
    let ns_gid = cred
        .host_gid
        .and_then(|g| user_ns.map_gid_to_ns(g))
        .unwrap_or(65534);
    Ok(UCred {
        pid: ns_pid,
        uid: ns_uid,
        gid: ns_gid,
    })
}

/// Translate an explicit `(pid, uid, gid)` passed via `SCM_CREDENTIALS` from
/// the sender's namespaces into canonical host `UnixPeerCred`.
fn host_peer_cred_from_caller_ucred(
    pid_ns_val: i32,
    uid_ns_val: u32,
    gid_ns_val: u32,
) -> Result<UnixPeerCred, SyscallError> {
    let cur = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(cur).ok_or(SyscallError::ESRCH)?;
    let (owning_pid_ns, user_ns) = {
        let proc = process.lock();
        let pid_ns = proc.pid_ns_chain.last().map(|m| m.ns.clone());
        (pid_ns, proc.user_ns.clone())
    };
    let host_tgid = if pid_ns_val <= 0 {
        0usize
    } else if let Some(pid_ns) = owning_pid_ns {
        if pid_ns.is_root() {
            pid_ns_val as usize
        } else {
            pid_ns.lookup_global(pid_ns_val as usize).unwrap_or(0)
        }
    } else {
        pid_ns_val as usize
    };
    Ok(UnixPeerCred {
        host_tgid,
        host_uid: user_ns.map_uid_from_ns(uid_ns_val),
        host_gid: user_ns.map_gid_from_ns(gid_ns_val),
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
// Handle Lookup & Preflight Publication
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

/// Resolve and capability-verify a `UnixSocketState`, enforcing network
/// namespace isolation (`sock.net_ns_id == caller_ns_id`, matching `resolve_socket`).
pub(super) fn resolve_unix_socket(
    cap_id: cap::CapId,
    unix_id: u64,
) -> Result<(cap::CapEntry, Arc<UnixSocketState>), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (entry, caller_ns_id) = {
        let proc = process.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        (entry, proc.net_ns.id())
    };
    let sock = unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?;
    if sock.net_ns_id != caller_ns_id {
        return Err(SyscallError::EACCES);
    }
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
    fn fd(&self) -> i32 {
        self.fd_reservation.fd()
    }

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
        let desc = descriptor.finalize(UnixSocketFile::new_with_sock(cap_id, socket));
        let fd = match fd_reservation.install(desc) {
            Ok(fd) => fd,
            Err(_desc) => panic!("RF180-37: prepared AF_UNIX FD publication invariant failed"),
        };
        let audited_cap_id = grant.audit();
        debug_assert_eq!(cap_id, audited_cap_id);
        (fd, cap_id)
    }
}

fn prepare_unix_publication_with_auth<'a>(
    process: ProcessArc,
    cap_authority: &'a crate::process::CapabilityTableAuthority,
    authorization: crate::process::CredentialAuthorization,
    cloexec: bool,
) -> Result<PreparedUnixPublication<'a>, SyscallError> {
    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let (net_ns_id, capability) = {
        let proc = process.lock();
        let ns_id = proc.net_ns.id();
        let cap_res = prepare_cap_allocation_authorized(&proc, cap_authority, authorization)?;
        (ns_id, cap_res)
    };
    Ok(PreparedUnixPublication {
        descriptor,
        fd_reservation,
        capability,
        net_ns_id,
    })
}

fn prepare_unix_publication<'a>(
    process: ProcessArc,
    cap_authority: &'a crate::process::CapabilityTableAuthority,
    cloexec: bool,
) -> Result<PreparedUnixPublication<'a>, SyscallError> {
    let credentials = { process.lock().shared_credentials() };
    let authorization = credentials.begin_authorization();
    prepare_unix_publication_with_auth(process, cap_authority, authorization, cloexec)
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
            // VFS.resolve_socket_at atomically resolves the inode, verifies
            // S_IFSOCK, checks full Linux DAC write permission (host-mapped
            // creds + supplementary groups), and runs LSM file permission.
            let stat = (ext.resolve_socket_at)(AT_FDCWD, path_str)?;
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
            let _ = crate::signal::send_signal_kernel_thread(pid, crate::signal::Signal::SIGPIPE);
        }
    }
}

#[inline]
pub(super) fn resolve_unix_timeout(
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

/// Parse `msg_control` from userspace, extract detached `InFlightFd`s for
/// `SCM_RIGHTS` (enforcing `CapFlags::NOXFER` and LSM `DELEGATE` mediation),
/// and return any validated explicit `SCM_CREDENTIALS` in canonical host form.
/// Drops any staged FDs outside locks on error.
fn parse_sendmsg_control(
    process: &ProcessArc,
    proc_ctx: &lsm::ProcessCtx,
    msg_control: *const u8,
    msg_controllen: usize,
) -> Result<(AdmittedVec<InFlightFd>, Option<UnixPeerCred>), SyscallError> {
    let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
    if msg_controllen == 0 {
        return Ok((rights, None));
    }
    if msg_control.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // Bound control buffer to prevent oversized staging allocations (Linux
    // `sysctl_optmem_max = 81920`, returning ENOBUFS when exceeded).
    const MAX_CONTROL_BYTES: usize = 81_920;
    if msg_controllen > MAX_CONTROL_BYTES {
        return Err(SyscallError::ENOBUFS);
    }
    validate_user_ptr(msg_control, msg_controllen)?;
    let mut buf = try_admitted_zeroed_buffer(HeapClass::SocketPayload, msg_controllen)?;
    copy_from_user(&mut buf, msg_control)?;

    // First pass: decode cmsg headers and collect raw fd numbers without holding
    // Process lock (heap-backed so SCM_MAX_FD = 253 adds zero stack frame bloat).
    let mut raw_fds: AdmittedVec<i32> = AdmittedVec::new(HeapClass::SocketPayload);
    let mut explicit_cred: Option<UnixPeerCred> = None;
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
                if raw_fds.len().saturating_add(n) > SCM_MAX_FD {
                    return Err(SyscallError::EINVAL);
                }
                raw_fds.try_reserve(n).map_err(|_| SyscallError::ENOMEM)?;
                for i in 0..n {
                    let b = i * 4;
                    let fd = i32::from_ne_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
                    if fd < 0 {
                        return Err(SyscallError::EBADF);
                    }
                    raw_fds.try_push(fd).map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            (SOL_SOCKET, SCM_CREDENTIALS) => {
                if data.len() != core::mem::size_of::<UCred>() {
                    return Err(SyscallError::EINVAL);
                }
                let pid = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                let uid = u32::from_ne_bytes([data[4], data[5], data[6], data[7]]);
                let gid = u32::from_ne_bytes([data[8], data[9], data[10], data[11]]);
                let me_host = current_host_peer_cred()?;
                let me_ns = translate_peer_cred_for_caller(me_host)?;
                // P-8 (Linux net/core/scm.c scm_check_creds): spoofing SCM_CREDENTIALS
                // fields requires the matching root-ns capability (CAP_SYS_ADMIN for pid,
                // CAP_SETUID for uid, CAP_SETGID for gid) or root-ns CapRights::ADMIN,
                // never bare euid == 0.
                let pid_ok = pid == me_ns.pid
                    || crate::process::current_has_root_cap_or_admin(crate::process::CAP_SYS_ADMIN);
                let uid_ok = uid == me_ns.uid
                    || crate::process::current_has_root_cap_or_admin(crate::process::CAP_SETUID);
                let gid_ok = gid == me_ns.gid
                    || crate::process::current_has_root_cap_or_admin(crate::process::CAP_SETGID);
                if !pid_ok || !uid_ok || !gid_ok {
                    return Err(SyscallError::EPERM);
                }
                if pid == me_ns.pid && uid == me_ns.uid && gid == me_ns.gid {
                    explicit_cred = Some(me_host);
                } else {
                    explicit_cred = Some(host_peer_cred_from_caller_ucred(pid, uid, gid)?);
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

    let fd_count = raw_fds.len();
    if fd_count == 0 {
        return Ok((rights, explicit_cred));
    }

    rights
        .try_reserve_exact(fd_count)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Second pass: under ONE Process lock, validate every FD + capability
    // (rejecting CapFlags::NOXFER), create fresh CapEntry snapshots (refcount=1),
    // and collect source CapIds for LSM DELEGATE mediation outside Process lock.
    // Pre-reserve outside Process lock so no heap allocation happens under lock.
    let mut delegate_caps: AdmittedVec<cap::CapId> = AdmittedVec::new(HeapClass::SocketPayload);
    delegate_caps
        .try_reserve_exact(fd_count)
        .map_err(|_| SyscallError::ENOMEM)?;
    let sender_principal = crate::resource_owner::current_effective_host_principal();
    let mut leftover_fd: Option<InFlightFd> = None;
    let collect_err = {
        let proc = process.lock();
        let mut err: Option<SyscallError> = None;
        for &fd in raw_fds.as_slice() {
            let Some(fd_obj) = proc.get_fd(fd) else {
                err = Some(SyscallError::EBADF);
                break;
            };
            // A ring can own Unix files through armed poll requests even
            // when fixed-file registration rejects them. Its edges are not
            // represented in the Unix rights graph. Reject before cloning.
            if fd_obj.as_any().is::<super::uring_security::IoUringFile>() {
                err = Some(SyscallError::EINVAL);
                break;
            }
            let cap_entry = match fd_obj.cap_id() {
                Some(cid) => match proc.capability_lookup(cid) {
                    Ok(entry) => {
                        if entry.flags.contains(cap::CapFlags::NOXFER) {
                            err = Some(SyscallError::EPERM);
                            break;
                        }
                        if delegate_caps.try_push(cid).is_err() {
                            err = Some(SyscallError::ENOMEM);
                            break;
                        }
                        // Fresh CapEntry starts with refcount = 1 (never inherit
                        // the sender's dup refcount, which would leak the receiver's
                        // capability slot on close).
                        Some(cap::CapEntry::with_flags(
                            entry.object.clone(),
                            entry.rights,
                            entry.flags,
                        ))
                    }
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
            match InFlightFd::try_new_for_principal(detached, cap_entry, unix_id, sender_principal)
            {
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

    // Mandatory LSM mediation for every delegated capability (outside Process lock).
    for &cid in delegate_caps.as_slice() {
        if let Err(e) = lsm::hook_task_cap_modify(proc_ctx, cid, lsm::cap_op::DELEGATE) {
            drop(rights);
            return Err(lsm_error_to_syscall(e));
        }
    }

    Ok((rights, explicit_cred))
}

// ============================================================================
// Syscall Implementations
// ============================================================================

/// Single-PCB-lock fast path for `socket(AF_UNIX, type, protocol)` on cached
/// root-user-ns tasks when LSM is permissive-noop. Eliminates 2 `PROCESS_TABLE`
/// reads and 5 redundant `Process.lock()` acquisitions while preserving exact
/// capability-table admission, FD reservation, and audit invariants.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_unix_socket_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    creds: crate::process::CredentialIds,
    net_ns_id_raw: u64,
    type_: i32,
    protocol: i32,
) -> Option<SyscallResult> {
    if !lsm::is_permissive_noop() {
        return None;
    }
    let raw_ty = type_ as u32;
    let cloexec = (raw_ty & SOCK_CLOEXEC) != 0;
    let nonblock = (raw_ty & SOCK_NONBLOCK) != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    let ty = match UnixSockType::from_raw(clean_ty) {
        Some(t) => t,
        None => return Some(Err(SyscallError::EPROTOTYPE)),
    };
    if protocol != 0 {
        return Some(Err(SyscallError::EPROTONOSUPPORT));
    }

    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(()) => return Some(Err(SyscallError::ENOMEM)),
    };
    let creator_ctx = lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid);
    let creator_cred = UnixPeerCred {
        host_tgid: tgid,
        host_uid: Some(creds.euid),
        host_gid: Some(creds.egid),
    };
    let socket = match unix_socket::create_unix_socket(
        ty,
        cap::NamespaceId::new(net_ns_id_raw),
        creator_ctx,
        creator_cred,
    ) {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
    };
    if nonblock {
        socket.set_file_status_flags(crate::process::FILE_STATUS_NONBLOCK);
    }

    let rights = unix_default_rights(ty);
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::UnixSocket(cap::Socket::new(socket.id, socket.net_ns_id.raw())),
        rights,
        cap::CapFlags::empty(),
    );
    let mut descriptor = Some(descriptor);
    let mut cap_entry = Some(cap_entry);
    let installed = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let credentials = proc.shared_credentials();
        let authorization = credentials
            .try_begin_authorization()
            .ok_or(SyscallError::EAGAIN)?;
        let fd = proc
            .reserve_fd_with_cloexec(cloexec)
            .ok_or(SyscallError::EMFILE)?;
        let cap_authority = proc.capability_table_authority();
        let capability =
            match prepare_cap_allocation_authorized(proc, &cap_authority, authorization) {
                Ok(c) => c,
                Err(e) => {
                    let _ = proc.cancel_fd_reservation(fd);
                    return Err(e);
                }
            };
        let cap_id = capability.cap_id();
        let grant = capability.install(cap_entry.take().expect("unix cap_entry"));
        let desc = descriptor
            .take()
            .expect("unix descriptor")
            .finalize(UnixSocketFile::new_with_sock(cap_id, &socket));
        if proc.install_reserved_fd(fd, desc).is_err() {
            panic!("RF180-37: prepared AF_UNIX FD publication invariant failed");
        }
        let audited_cap_id = grant.audit();
        debug_assert_eq!(cap_id, audited_cap_id);
        Ok(fd as usize)
    });
    match installed {
        Some(Ok(fd)) => Some(Ok(fd)),
        Some(Err(e)) => {
            unix_socket::close_unix_socket(socket.id);
            drop(socket);
            Some(Err(e))
        }
        None => {
            unix_socket::close_unix_socket(socket.id);
            drop(socket);
            None
        }
    }
}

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
    let (creator_cred, creator_principal) = current_host_peer_cred_and_principal()?;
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
            unix_socket::create_unix_socket_for_principal(
                ty,
                prepared.net_ns_id(),
                *prepared.process_context(),
                creator_cred,
                creator_principal,
            )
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
    let (cred, quota_principal) = current_host_peer_cred_and_principal()?;
    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };

    // Acquire ONE CredentialAuthorization and derive the second so
    // a concurrent setuid/credentials writer can never deadlock against two
    // independent begin_authorization() calls on the same thread.
    let auth0 = credentials.begin_authorization();
    let auth1 = auth0.derive();
    let prepared0 =
        prepare_unix_publication_with_auth(process.clone(), &cap_authority, auth0, cloexec)?;
    let prepared1 =
        prepare_unix_publication_with_auth(process.clone(), &cap_authority, auth1, cloexec)?;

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

    let (sock0, sock1) = unix_socket::create_unix_socketpair_for_principal(
        ty,
        prepared0.net_ns_id(),
        *prepared0.process_context(),
        cred,
        quota_principal,
    )?;

    // Copy reserved FD numbers to user `sv` BEFORE publishing either descriptor
    // into `fd_table`. If copyout faults (e.g., concurrent munmap), we simply
    // close the unpublished sockets and drop the reservations cleanly — never
    // racing against a sibling thread that could close/replace a published FD!
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&prepared0.fd().to_ne_bytes());
    out[4..8].copy_from_slice(&prepared1.fd().to_ne_bytes());
    if let Err(e) = copy_to_user(sv as *mut u8, &out) {
        unix_socket::close_unix_socket(sock0.id);
        unix_socket::close_unix_socket(sock1.id);
        drop(prepared1);
        drop(prepared0);
        return Err(e);
    }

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

    let (_fd0, _cap0) = prepared0.commit(entry0, &sock0, nonblock);
    let (_fd1, _cap1) = prepared1.commit(entry1, &sock1, nonblock);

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
            // VFS.create_socket_at atomically creates the S_IFSOCK inode
            // and returns both its stat and a reference to that same inode.
            let mode = S_IFSOCK | 0o777;
            let (stat, pin) = match (ext.create_socket_at)(AT_FDCWD, path_str, mode) {
                Ok(s) => s,
                Err(SyscallError::EEXIST) => return Err(SyscallError::EADDRINUSE),
                Err(e) => return Err(e),
            };
            let key = FsSocketKey {
                dev: stat.dev,
                ino: stat.ino,
            };
            if let Err(e) = unix_socket::bind_unix_pathname(&sock, key, path_buf, &pin) {
                // Only unlink if the path still points to the exact inode we created.
                let _ = (ext.unlink_if_ino_at)(AT_FDCWD, path_str, key);
                return Err(e);
            }
            Ok(0)
        }
    }
}

pub(super) fn sys_unix_bind_for_process(
    process_arc: &ProcessArc,
    cap_id: cap::CapId,
    unix_id: u64,
    addr_ptr: usize,
    addrlen: u32,
    copy_addr: &mut dyn FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    let (entry, caller_ns_id, proc_ctx) = {
        let proc = process_arc.lock();
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let ctx = lsm_process_ctx_from_credentials(&proc, &creds);
        drop(creds);
        (entry, proc.net_ns.id(), ctx)
    };
    let sock = unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?;
    if sock.net_ns_id != caller_ns_id {
        return Err(SyscallError::EACCES);
    }
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    if sock.bound_addr() != UnixBoundAddr::Unbound {
        return Err(SyscallError::EINVAL);
    }
    if addr_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    let len = addrlen as usize;
    if !(2..=(2 + UNIX_PATH_MAX)).contains(&len) {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; 2 + UNIX_PATH_MAX];
    copy_addr(addr_ptr, &mut raw[..len])?;
    let parsed = decode_sockaddr_un_slice(&raw[..len])?;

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
            let cb = get_vfs_process_context_callbacks()?;
            let mode = S_IFSOCK | 0o777;
            let (stat, pin) = match (cb.create_socket_at)(process_arc, AT_FDCWD, path_str, mode) {
                Ok(s) => s,
                Err(SyscallError::EEXIST) => return Err(SyscallError::EADDRINUSE),
                Err(e) => return Err(e),
            };
            let key = FsSocketKey {
                dev: stat.dev,
                ino: stat.ino,
            };
            if let Err(e) = unix_socket::bind_unix_pathname(&sock, key, path_buf, &pin) {
                let _ = (cb.unlink_if_ino_at)(process_arc, AT_FDCWD, path_str, key);
                return Err(e);
            }
            Ok(0)
        }
    }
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
    sys_unix_accept_resolved(
        cap_id,
        entry,
        sock,
        listener_nonblock,
        addr,
        addrlen,
        accept_flags,
    )
}

pub(super) fn sys_unix_accept_resolved(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<crate::unix_socket::UnixSocketState>,
    listener_nonblock: bool,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    sys_unix_accept_resolved_for_proc(
        None,
        cap_id,
        entry,
        sock,
        listener_nonblock,
        addr,
        addrlen,
        accept_flags,
    )
    .map(|(fd, _)| fd)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sys_unix_accept_resolved_for_proc(
    target_proc: Option<&ProcessArc>,
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<crate::unix_socket::UnixSocketState>,
    listener_nonblock: bool,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> Result<(usize, cap::CapId), SyscallError> {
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

    let process = match target_proc {
        Some(p) => Arc::clone(p),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            get_process(pid).ok_or(SyscallError::ESRCH)?
        }
    };
    let cap_authority = { process.lock().capability_table_authority() };
    let cloexec = (accept_flags & SOCK_CLOEXEC) != 0;
    let child_nonblock = (accept_flags & SOCK_NONBLOCK) != 0;

    const ACCEPT_LOST_RACE_YIELD_THRESHOLD: u32 = 16;
    let mut lost_races: u32 = 0;

    let (prepared, child) = loop {
        // Snapshot wake_epoch BEFORE checking accept_queue so a concurrent
        // connect() wakeup cannot be missed between NotReady and sleep (#449).
        let accept_epoch = sock.accept_wait_queue().wake_epoch();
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
                match sock.accept_wait_queue().wait_since(accept_epoch, None) {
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
    let (new_fd, new_cap) = prepared.commit(cap_entry, &child, child_nonblock);

    if !addr.is_null() {
        let peer_addr = child.peer_bound_addr().unwrap_or(UnixBoundAddr::Unbound);
        let _ = write_sockaddr_un(&peer_addr, addr, addrlen);
    }

    Ok((new_fd as usize, new_cap))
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

    let (cred, client_principal) = current_host_peer_cred_and_principal()?;
    unix_socket::connect_unix_for_principal(
        &sock,
        &target,
        cred,
        client_principal,
        target.creator,
    )?;
    Ok(0)
}

/// Vectored `writev(2)` on an already-pinned `AF_UNIX` socket: gathers all
/// iovecs into a single message without re-consulting the capability table
/// (preserving capability validity across concurrent final `close(fd)`).
pub(super) fn sys_unix_writev_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<unix_socket::UnixSocketState>,
    nonblock: bool,
    cred: unix_socket::UnixPeerCred,
    proc_ctx: &lsm::ProcessCtx,
    iovs: &[Iovec],
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }

    let staging = if sock.ty == UnixSockType::Stream {
        super::fs::gather_iovecs_from_user_clamped(
            iovs,
            HeapClass::SocketPayload,
            UNIX_MAX_MSG_BYTES,
        )?
    } else {
        gather_iovecs_from_user(
            iovs,
            HeapClass::SocketPayload,
            UNIX_MAX_MSG_BYTES,
            SyscallError::EMSGSIZE,
        )?
    };
    let data = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, staging.as_slice())
        .map_err(|_| SyscallError::ENOMEM)?;
    drop(staging);

    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_send(proc_ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;

    let timeout = resolve_unix_timeout(sock, nonblock, 0, true);
    let res = unix_socket::send_unix_message(
        sock,
        None,
        data,
        AdmittedVec::new(HeapClass::SocketPayload),
        cred,
        timeout,
    );
    if matches!(res, Err(SyscallError::EPIPE)) {
        maybe_deliver_sigpipe(0);
    }
    res
}

#[inline(never)]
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
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let cred = current_host_peer_cred()?;
    sys_unix_sendto_resolved(
        cap_id, entry, sock, nonblock, proc_ctx, cred, buf, len, flags, dest_addr, addrlen,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn sys_unix_sendto_resolved(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<UnixSocketState>,
    nonblock: bool,
    proc_ctx: lsm::ProcessCtx,
    cred: UnixPeerCred,
    buf: *const u8,
    len: usize,
    flags: u32,
    dest_addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let len = if sock.ty == UnixSockType::Stream {
        len.min(UNIX_MAX_MSG_BYTES)
    } else if len > UNIX_MAX_MSG_BYTES {
        return Err(SyscallError::EMSGSIZE);
    } else {
        len
    };

    let explicit_target = if !dest_addr.is_null() && addrlen != 0 {
        let parsed = read_sockaddr_un(dest_addr, addrlen)?;
        Some(resolve_unix_target(sock.net_ns_id, parsed)?)
    } else {
        None
    };

    let mut lsm_ctx = sock.lsm_ctx(Some(cap_id));
    if let Some(ref t) = explicit_target {
        lsm_ctx.remote = t.bound_addr().lsm_hash();
    }
    lsm::hook_net_send(&proc_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let timeout = resolve_unix_timeout(&sock, nonblock, flags, true);
    let send_deadline = unix_socket::UnixWaitDeadline::from_timeout_ns(timeout);

    // Fast zero-alloc, zero-intermediate-copy path for plain `SOCK_STREAM` sends
    // (no explicit target): copies directly from user memory into the peer's
    // circular byte ring buffer without holding spinlocks across usercopy.
    if sock.ty == UnixSockType::Stream && explicit_target.is_none() {
        if len > 0 {
            validate_user_ptr(buf, len)?;
        }
        match unix_socket::send_unix_stream_direct(&sock, len, cred, timeout, |off, dst| {
            let src = (buf as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(dst, src)
        }) {
            Ok(Some(n)) => return Ok(n),
            Ok(None) => {
                // Fallback (e.g., peer has SO_PASSCRED or pending rx_queue msgs).
            }
            Err(e) => {
                if matches!(e, SyscallError::EPIPE) {
                    maybe_deliver_sigpipe(flags);
                }
                return Err(e);
            }
        }
    } else if sock.ty == UnixSockType::Dgram && explicit_target.is_none() {
        if len > 0 {
            validate_user_ptr(buf, len)?;
        }
        match unix_socket::send_unix_dgram_direct(&sock, len, timeout, |off, dst| {
            let src = (buf as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(dst, src)
        }) {
            Ok(Some(n)) => return Ok(n),
            Ok(None) => {}
            Err(e) => {
                if matches!(e, SyscallError::EPIPE) {
                    maybe_deliver_sigpipe(flags);
                }
                return Err(e);
            }
        }
    }

    // Single-allocation path for DGRAM/SEQPACKET and fallback stream sends.
    // Forward `send_deadline` directly so payload alloc/copy time is charged
    // against the original absolute deadline and an already-expired deadline
    // still executes one non-blocking readiness check before returning EAGAIN.
    let data = if len > 0 {
        validate_user_ptr(buf, len)?;
        // pre-admit exact payload storage BEFORE allocating.
        let mut admitted = AdmittedVec::try_zeroed(HeapClass::SocketPayload, len)
            .map_err(|_| SyscallError::ENOMEM)?;
        copy_from_user(admitted.as_mut_slice(), buf)?;
        admitted
    } else {
        AdmittedVec::new(HeapClass::SocketPayload)
    };

    let res = unix_socket::send_unix_message_with_deadline(
        &sock,
        explicit_target,
        data,
        AdmittedVec::new(HeapClass::SocketPayload),
        cred,
        send_deadline,
    );
    if matches!(res, Err(SyscallError::EPIPE)) {
        maybe_deliver_sigpipe(flags);
    }
    res
}

/// `sendmsg` on an already-resolved `AF_UNIX` socket (`#449` kc-socket-syscalls-15:
/// zero extra `Process` locks unless `msg_controllen != 0`).
///
/// Returns `(bytes_sent, has_remaining)` so `sendmmsg(2)` can stop the batch
/// after a partial `SOCK_STREAM` write instead of reordering subsequent messages
/// ahead of unsent bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_unix_sendmsg_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<UnixSocketState>,
    nonblock: bool,
    proc_ctx: &lsm::ProcessCtx,
    default_cred: UnixPeerCred,
    msg: *const MsgHdr,
    flags: u32,
) -> Result<(usize, bool), SyscallError> {
    if (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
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

    let requested_len = iov_array
        .iter()
        .try_fold(0usize, |acc, v| acc.checked_add(v.iov_len))
        .ok_or(SyscallError::EINVAL)?;
    let staging = if sock.ty == UnixSockType::Stream {
        super::fs::gather_iovecs_from_user_clamped(
            &iov_array,
            HeapClass::SocketPayload,
            UNIX_MAX_MSG_BYTES,
        )?
    } else {
        gather_iovecs_from_user(
            &iov_array,
            HeapClass::SocketPayload,
            UNIX_MAX_MSG_BYTES,
            SyscallError::EMSGSIZE,
        )?
    };
    let data = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, staging.as_slice())
        .map_err(|_| SyscallError::ENOMEM)?;
    drop(staging);

    if !lsm::is_permissive_noop() {
        let mut lsm_ctx = sock.lsm_ctx(Some(cap_id));
        if let Some(ref t) = explicit_target {
            lsm_ctx.remote = t.bound_addr().lsm_hash();
        }
        lsm::hook_net_send(proc_ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;
    }

    let (rights, explicit_cred) = if hdr.msg_controllen != 0 {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
        parse_sendmsg_control(
            &process,
            proc_ctx,
            hdr.msg_control as *const u8,
            hdr.msg_controllen,
        )?
    } else {
        (AdmittedVec::new(HeapClass::SocketPayload), None)
    };

    let cred = explicit_cred.unwrap_or(default_cred);
    let timeout = resolve_unix_timeout(sock, nonblock, flags, true);
    let res = unix_socket::send_unix_message(sock, explicit_target, data, rights, cred, timeout);
    if matches!(res, Err(SyscallError::EPIPE)) {
        maybe_deliver_sigpipe(flags);
    }
    res.map(|sent| {
        (
            sent,
            sock.ty == UnixSockType::Stream && sent < requested_len,
        )
    })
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
    if (flags & !(MSG_DONTWAIT | MSG_PEEK | MSG_TRUNC)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (entry, sock) = resolve_unix_socket(cap_id, unix_id)?;
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    sys_unix_recvfrom_resolved(
        cap_id, entry, sock, nonblock, proc_ctx, buf, len, flags, src_addr, addrlen,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn sys_unix_recvfrom_resolved(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<UnixSocketState>,
    nonblock: bool,
    proc_ctx: lsm::ProcessCtx,
    buf: *mut u8,
    len: usize,
    flags: u32,
    src_addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_PEEK | MSG_TRUNC)) != 0 {
        return Err(SyscallError::EINVAL);
    }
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

    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(&proc_ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    let is_peek = (flags & MSG_PEEK) != 0;
    let is_trunc = (flags & MSG_TRUNC) != 0;
    let timeout = resolve_unix_timeout(&sock, nonblock, flags, false);
    let recv_deadline = unix_socket::UnixWaitDeadline::from_timeout_ns(timeout);

    // Fast zero-alloc, zero-intermediate-copy path for plain `SOCK_STREAM`
    // receives (no MSG_PEEK, no MSG_TRUNC, no src_addr).
    if sock.ty == UnixSockType::Stream && !is_peek && !is_trunc && src_addr.is_null() && len > 0 {
        if let Some(n) = unix_socket::recv_unix_stream_fast(&sock, len, timeout, |off, slice| {
            let dst = (buf as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(dst, slice)
        })? {
            return Ok(n);
        }
    } else if sock.ty == UnixSockType::Dgram && !is_peek && !is_trunc && src_addr.is_null() {
        if let Some((n, _truncated)) =
            unix_socket::recv_unix_dgram_fast(&sock, len, timeout, |off, slice| {
                let dst = (buf as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(dst, slice)
            })?
        {
            return Ok(n);
        }
    }

    let staged = unix_socket::begin_unix_recv_with_deadline(&sock, len, is_peek, recv_deadline)?;

    let copy_res: Result<usize, SyscallError> = (|| {
        if !src_addr.is_null() && !staged.chunk().eof {
            write_sockaddr_un(&staged.chunk().sender_addr, src_addr, addrlen)?;
        }
        let data = staged.chunk().data.as_slice();
        if !data.is_empty() {
            copy_to_user(buf, data)?;
        }
        let ret_len = if is_trunc && sock.ty.preserves_boundaries() {
            staged.chunk().orig_len
        } else {
            data.len()
        };
        Ok(ret_len)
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

/// Tier-1 fast-leaf connected `AF_UNIX` (`SOCK_STREAM` / `SOCK_DGRAM`) send
/// (`sendto(fd, buf, len, flags, NULL, 0)` or `write(fd, buf, len)`).
///
/// Resolves `UnixSocketFile` + `CapRights::WRITE` under ONE `FilesTable` lock
/// without `Process.lock()`, `PROCESS_TABLE.read()`, or `UNIX_TABLE.read()`,
/// then copies directly from userspace into the peer's lock-free SPSC ring.
/// Returns `None` only BEFORE pinning ownership (e.g. non-`AF_UNIX` FD,
/// unsupported flags, or oversized `len`); once `(cap_id, entry, sock, owner)`
/// is pinned, blocking/`SO_PASSCRED`/`rx_queue`/`SEQPACKET` fallbacks complete
/// directly on that pinned description without a second numeric FD lookup.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_pinned_unix_send_fallback(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    sock: Arc<UnixSocketState>,
    nonblock: bool,
    buf: *const u8,
    len: usize,
    flags: u32,
) -> SyscallResult {
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;
    let cred = current_host_peer_cred()?;
    sys_unix_sendto_resolved(
        cap_id,
        entry,
        sock,
        nonblock,
        proc_ctx,
        cred,
        buf,
        len,
        flags,
        core::ptr::null(),
        0,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_sendto_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    buf: *const u8,
    len: usize,
    flags: u32,
) -> Option<SyscallResult> {
    if files_ptr == 0
        || cap_ptr == 0
        || fd < 0
        || (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0
        || len > UNIX_MAX_MSG_BYTES
    {
        return None;
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_ref = files.get_fd_direct(fd)?;
            let usf = fd_ref.as_any().downcast_ref::<UnixSocketFile>()?;
            let unix_id = usf.unix_id;
            let cap_id = usf.cap_id_val();
            let entry = cap_table
                .with_entry(cap_id, |entry| {
                    if !matches!(&entry.object, cap::CapObject::UnixSocket(h) if h.socket_id == unix_id)
                    {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(cap::CapEntry::with_flags(
                        entry.object.clone(),
                        entry.rights,
                        entry.flags,
                    ))
                })
                .ok()?
                .ok()?;
            if !entry.rights.allows(cap::CapRights::WRITE) {
                return Some(Err(SyscallError::EACCES));
            }
            let sock = usf.cached_sock_upgrade()?;
            if sock.net_ns_id != net_ns_id {
                return None;
            }
            // Pin logical socket ownership across the fast send (and any cold
            // fallback) so a concurrent final close cannot publish peer EOF /
            // FAST_CLOSED mid-copy or cause a second numeric FD lookup.
            let owner = fd_ref.try_clone().ok()?;
            Some(Ok((cap_id, entry, sock, owner)))
        })
    }?;
    let (cap_id, entry, sock, _owner) = match resolved {
        Ok(tuple) => tuple,
        Err(e) => return Some(Err(e)),
    };
    if len > 0 {
        if let Err(e) = validate_user_ptr(buf, len) {
            return Some(Err(e));
        }
    }
    let fd_nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
    let nonblock = fd_nonblock || (flags & MSG_DONTWAIT) != 0;
    let res = match sock.ty {
        UnixSockType::Stream => unix_socket::send_unix_stream_direct_non_yielding(
            &sock,
            len,
            UnixPeerCred::default(),
            |off, dst| {
                let src = (buf as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, dst, src)
                    .map_err(|_| SyscallError::EFAULT)
            },
        ),
        UnixSockType::Dgram => {
            unix_socket::send_unix_dgram_direct(&sock, len, Some(0), |off, dst| {
                let src = (buf as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, dst, src)
                    .map_err(|_| SyscallError::EFAULT)
            })
        }
        UnixSockType::SeqPacket => Ok(None),
    };
    match res {
        Ok(Some(n)) => Some(Ok(n)),
        Ok(None) => Some(finish_pinned_unix_send_fallback(
            cap_id,
            entry,
            sock,
            fd_nonblock,
            buf,
            len,
            flags,
        )),
        Err(SyscallError::EAGAIN) if !nonblock => Some(finish_pinned_unix_send_fallback(
            cap_id,
            entry,
            sock,
            fd_nonblock,
            buf,
            len,
            flags,
        )),
        // Deliver SIGPIPE directly here rather than falling back to a second
        // numeric FD lookup after EPIPE on the already-pinned socket.
        Err(SyscallError::EPIPE) => {
            maybe_deliver_sigpipe(flags);
            Some(Err(SyscallError::EPIPE))
        }
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sys_recvfrom_unix_fast_ex_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    buf: *mut u8,
    len: usize,
    flags: u32,
) -> Option<Result<(usize, bool), SyscallError>> {
    if files_ptr == 0 || cap_ptr == 0 || fd < 0 || (flags & !MSG_DONTWAIT) != 0 || len > MAX_RW_SIZE
    {
        return None;
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_ref = files.get_fd_direct(fd)?;
            let usf = fd_ref.as_any().downcast_ref::<UnixSocketFile>()?;
            let unix_id = usf.unix_id;
            let cap_id = usf.cap_id_val();
            let rights = cap_table
                .with_entry(cap_id, |entry| {
                    if !matches!(&entry.object, cap::CapObject::UnixSocket(h) if h.socket_id == unix_id)
                    {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .ok()?
                .ok()?;
            if !rights.allows(cap::CapRights::READ) {
                return Some(Err(SyscallError::EACCES));
            }
            let sock = usf.cached_sock_upgrade()?;
            if sock.net_ns_id != net_ns_id {
                return None;
            }
            Some(Ok(sock))
        })
    }?;
    let sock = match resolved {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
    };
    if len > 0 {
        if let Err(e) = validate_user_ptr_mut(buf, len) {
            return Some(Err(e));
        }
    }
    let nonblock = (sock.file_status_flags() & 0o4000) != 0 || (flags & MSG_DONTWAIT) != 0;
    let res = match sock.ty {
        UnixSockType::Stream if len > 0 => {
            unix_socket::recv_unix_stream_fast(&sock, len, Some(0), |off, slice| {
                let dst = (buf as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, dst, slice)
                    .map_err(|_| SyscallError::EFAULT)
            })
            .map(|opt| opt.map(|n| (n, false)))
        }
        UnixSockType::Dgram => {
            unix_socket::recv_unix_dgram_fast(&sock, len, Some(0), |off, slice| {
                let dst = (buf as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, dst, slice)
                    .map_err(|_| SyscallError::EFAULT)
            })
        }
        _ => return None,
    };
    match res {
        Ok(Some(pair)) => Some(Ok(pair)),
        Ok(None) => None,
        Err(SyscallError::EAGAIN) if !nonblock => None,
        Err(e) => Some(Err(e)),
    }
}

/// Tier-1 fast-leaf connected `AF_UNIX` (`SOCK_STREAM` / `SOCK_DGRAM`) non-blocking
/// receive (`recvfrom(fd, buf, len, flags, NULL, NULL)` or `read(fd, buf, len)`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_recvfrom_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    buf: *mut u8,
    len: usize,
    flags: u32,
) -> Option<SyscallResult> {
    sys_recvfrom_unix_fast_ex_on_cpu(cpu, pid, files_ptr, cap_ptr, net_ns_id, fd, buf, len, flags)
        .map(|res| res.map(|(n, _truncated)| n))
}

/// Tier-1 fast path for connected `AF_UNIX` `sendmsg(46)` when `msg_iovlen == 1`
/// and no explicit destination or ancillary control data is attached.
#[inline(never)]
pub(super) fn sys_sendmsg_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    msg: *const MsgHdr,
    flags: u32,
) -> Option<SyscallResult> {
    if fd < 0 || (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 || msg.is_null() {
        return None;
    }
    let hdr = match read_msghdr_from_user(msg) {
        Ok(h) => h,
        Err(_) => return None,
    };
    if !hdr.msg_name.is_null()
        || hdr.msg_namelen != 0
        || hdr.msg_controllen != 0
        || hdr.msg_iovlen != 1
        || hdr.msg_iov.is_null()
    {
        return None;
    }
    let mut iov_raw = [0u8; 16];
    if copy_from_user(&mut iov_raw, hdr.msg_iov as *const u8).is_err() {
        return None;
    }
    let base = usize::from_ne_bytes(iov_raw[0..8].try_into().unwrap()) as *const u8;
    let len = usize::from_ne_bytes(iov_raw[8..16].try_into().unwrap());
    let slot = crate::process::try_current_fast_leaf_slot()?;
    let files_ptr = slot.files_table_ptr();
    let cap_ptr = slot.cap_table_ptr();
    let net_ns_id = cap::NamespaceId(slot.net_ns_id());
    if !slot.verify_seqlock() {
        return None;
    }
    sys_sendto_unix_fast_on_cpu(
        cpu, pid, files_ptr, cap_ptr, net_ns_id, fd, base, len, flags,
    )
}

/// Tier-1 fast path for connected `AF_UNIX` `recvmsg(47)` when `msg_iovlen == 1`
/// and no peer-name or control output buffer is requested.
#[inline(never)]
pub(super) fn sys_recvmsg_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    msg: *mut MsgHdr,
    flags: u32,
) -> Option<SyscallResult> {
    if fd < 0 || (flags & !MSG_DONTWAIT) != 0 || msg.is_null() {
        return None;
    }
    let hdr = match read_msghdr_from_user(msg as *const MsgHdr) {
        Ok(h) => h,
        Err(_) => return None,
    };
    if !hdr.msg_name.is_null()
        || hdr.msg_namelen != 0
        || hdr.msg_controllen != 0
        || hdr.msg_iovlen != 1
        || hdr.msg_iov.is_null()
    {
        return None;
    }
    let mut iov_raw = [0u8; 16];
    if copy_from_user(&mut iov_raw, hdr.msg_iov as *const u8).is_err() {
        return None;
    }
    let base = usize::from_ne_bytes(iov_raw[0..8].try_into().unwrap()) as *mut u8;
    let len = usize::from_ne_bytes(iov_raw[8..16].try_into().unwrap());
    let slot = crate::process::try_current_fast_leaf_slot()?;
    let files_ptr = slot.files_table_ptr();
    let cap_ptr = slot.cap_table_ptr();
    let net_ns_id = cap::NamespaceId(slot.net_ns_id());
    if !slot.verify_seqlock() {
        return None;
    }
    let res = sys_recvfrom_unix_fast_ex_on_cpu(
        cpu, pid, files_ptr, cap_ptr, net_ns_id, fd, base, len, flags,
    )?;
    match res {
        Ok((n, truncated)) => {
            // Update `msg_flags` (offset 48 in x86_64 `struct msghdr`) to reflect
            // `MSG_TRUNC` on datagram truncation or clear stale input flags.
            let out_flags: i32 = if truncated { MSG_TRUNC as i32 } else { 0 };
            if out_flags != hdr.msg_flags {
                let Some(flags_addr) = (msg as usize).checked_add(48) else {
                    return Some(Err(SyscallError::EFAULT));
                };
                if let Err(e) = copy_to_user(flags_addr as *mut u8, &out_flags.to_ne_bytes()) {
                    return Some(Err(e));
                }
            }
            Some(Ok(n))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Tier-1 batched fast path for connected `AF_UNIX` `SOCK_DGRAM` `sendmmsg(307)`
/// when messages have single iovecs and no control data or explicit destination.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_sendmmsg_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    msgvec: *mut MMsgHdr,
    vlen: u32,
    flags: u32,
) -> Option<SyscallResult> {
    if fd < 0 || (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0 || msgvec.is_null() {
        return None;
    }
    let count = (vlen as usize).min(1024);
    if count == 0 {
        return Some(Ok(0));
    }
    let resolved = crate::process::with_current_files_and_cap_locked_on_cpu(
        cpu,
        pid,
        |files, cap_table, net_ns_id| {
            let fd_ref = files.get_fd_direct(fd)?;
            let usf = fd_ref.as_any().downcast_ref::<UnixSocketFile>()?;
            let unix_id = usf.unix_id;
            let cap_id = usf.cap_id_val();
            let rights = cap_table
                .with_entry(cap_id, |entry| {
                    if !matches!(&entry.object, cap::CapObject::UnixSocket(h) if h.socket_id == unix_id)
                    {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .ok()?
                .ok()?;
            if !rights.allows(cap::CapRights::WRITE) {
                return Some(Err(SyscallError::EACCES));
            }
            let sock = usf.cached_sock_upgrade()?;
            if sock.net_ns_id != net_ns_id || sock.ty != UnixSockType::Dgram {
                return None;
            }
            Some(Ok(sock))
        },
    )??;
    let sock = match resolved {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
    };
    let nonblock = (sock.file_status_flags() & 0o4000) != 0 || (flags & MSG_DONTWAIT) != 0;
    let base_addr = msgvec as usize;
    let stride = core::mem::size_of::<MMsgHdr>();
    let mut datagrams = 0usize;
    let mut hdr_raw = [0u8; 56];
    let mut iov_raw = [0u8; 16];

    for i in 0..count {
        let Some(elem_addr) = base_addr.checked_add(i.checked_mul(stride)?) else {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        };
        if copy_from_user(&mut hdr_raw, elem_addr as *const u8).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        let msg_name = u64::from_ne_bytes(hdr_raw[0..8].try_into().unwrap());
        let msg_namelen = u32::from_ne_bytes(hdr_raw[8..12].try_into().unwrap());
        let msg_iov = u64::from_ne_bytes(hdr_raw[16..24].try_into().unwrap()) as *const u8;
        let msg_iovlen = u64::from_ne_bytes(hdr_raw[24..32].try_into().unwrap()) as usize;
        let msg_control = u64::from_ne_bytes(hdr_raw[32..40].try_into().unwrap());
        let msg_controllen = u64::from_ne_bytes(hdr_raw[40..48].try_into().unwrap());
        if (msg_name != 0 && msg_namelen != 0)
            || msg_iovlen != 1
            || (msg_control != 0 && msg_controllen != 0)
            || msg_iov.is_null()
        {
            return if datagrams == 0 {
                None
            } else {
                Some(Ok(datagrams))
            };
        }
        if copy_from_user(&mut iov_raw, msg_iov).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        let buf = usize::from_ne_bytes(iov_raw[0..8].try_into().unwrap()) as *const u8;
        let len = usize::from_ne_bytes(iov_raw[8..16].try_into().unwrap());
        if len > UNIX_MAX_MSG_BYTES {
            return if datagrams == 0 {
                None
            } else {
                Some(Ok(datagrams))
            };
        }
        if len > 0 && validate_user_ptr(buf, len).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        match unix_socket::send_unix_dgram_direct(&sock, len, Some(0), |off, dst| {
            let src = (buf as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(dst, src)
        }) {
            Ok(Some(sent)) => {
                let len_ptr = (elem_addr + core::mem::offset_of!(MMsgHdr, msg_len)) as *mut u8;
                let len_u32 = sent.min(u32::MAX as usize) as u32;
                if crate::usercopy::copy_to_user_safe(len_ptr, &len_u32.to_ne_bytes()).is_err() {
                    return Some(if datagrams > 0 {
                        Ok(datagrams)
                    } else {
                        Err(SyscallError::EFAULT)
                    });
                }
                datagrams += 1;
            }
            Ok(None) => {
                return if datagrams == 0 {
                    None
                } else {
                    Some(Ok(datagrams))
                }
            }
            Err(SyscallError::EAGAIN) if !nonblock && datagrams == 0 => return None,
            Err(SyscallError::EPIPE) if (flags & MSG_NOSIGNAL) == 0 && datagrams == 0 => {
                return None;
            }
            Err(e) => return Some(if datagrams > 0 { Ok(datagrams) } else { Err(e) }),
        }
    }
    Some(Ok(datagrams))
}

/// Tier-1 batched fast path for connected `AF_UNIX` `SOCK_DGRAM` `recvmmsg(299)`
/// when non-blocking (or `MSG_DONTWAIT`) with single iovecs and no control/timeout.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_recvmmsg_unix_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    msgvec: *mut MMsgHdr,
    vlen: u32,
    flags: u32,
    timeout: *mut u8,
) -> Option<SyscallResult> {
    if fd < 0 || !timeout.is_null() || (flags & !MSG_DONTWAIT) != 0 || msgvec.is_null() {
        return None;
    }
    let count = (vlen as usize).min(1024);
    if count == 0 {
        return Some(Ok(0));
    }
    let resolved = crate::process::with_current_files_and_cap_locked_on_cpu(
        cpu,
        pid,
        |files, cap_table, net_ns_id| {
            let fd_ref = files.get_fd_direct(fd)?;
            let usf = fd_ref.as_any().downcast_ref::<UnixSocketFile>()?;
            let unix_id = usf.unix_id;
            let cap_id = usf.cap_id_val();
            let rights = cap_table
                .with_entry(cap_id, |entry| {
                    if !matches!(&entry.object, cap::CapObject::UnixSocket(h) if h.socket_id == unix_id)
                    {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .ok()?
                .ok()?;
            if !rights.allows(cap::CapRights::READ) {
                return Some(Err(SyscallError::EACCES));
            }
            let sock = usf.cached_sock_upgrade()?;
            if sock.net_ns_id != net_ns_id || sock.ty != UnixSockType::Dgram {
                return None;
            }
            Some(Ok(sock))
        },
    )??;
    let sock = match resolved {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
    };
    let nonblock = (sock.file_status_flags() & 0o4000) != 0 || (flags & MSG_DONTWAIT) != 0;
    let base_addr = msgvec as usize;
    let stride = core::mem::size_of::<MMsgHdr>();
    let mut datagrams = 0usize;
    let mut hdr_raw = [0u8; 56];
    let mut iov_raw = [0u8; 16];

    for i in 0..count {
        let Some(elem_addr) = base_addr.checked_add(i.checked_mul(stride)?) else {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        };
        if copy_from_user(&mut hdr_raw, elem_addr as *const u8).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        let msg_name = u64::from_ne_bytes(hdr_raw[0..8].try_into().unwrap());
        let msg_namelen = u32::from_ne_bytes(hdr_raw[8..12].try_into().unwrap());
        let msg_iov = u64::from_ne_bytes(hdr_raw[16..24].try_into().unwrap()) as *const u8;
        let msg_iovlen = u64::from_ne_bytes(hdr_raw[24..32].try_into().unwrap()) as usize;
        let msg_control = u64::from_ne_bytes(hdr_raw[32..40].try_into().unwrap());
        let msg_controllen = u64::from_ne_bytes(hdr_raw[40..48].try_into().unwrap());
        let msg_flags_in = i32::from_ne_bytes(hdr_raw[48..52].try_into().unwrap());
        if (msg_name != 0 && msg_namelen != 0)
            || msg_iovlen != 1
            || (msg_control != 0 && msg_controllen != 0)
            || msg_iov.is_null()
        {
            return if datagrams == 0 {
                None
            } else {
                Some(Ok(datagrams))
            };
        }
        if copy_from_user(&mut iov_raw, msg_iov).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        let buf = usize::from_ne_bytes(iov_raw[0..8].try_into().unwrap()) as *mut u8;
        let len = usize::from_ne_bytes(iov_raw[8..16].try_into().unwrap());
        if len > MAX_RW_SIZE {
            return if datagrams == 0 {
                None
            } else {
                Some(Ok(datagrams))
            };
        }
        if len > 0 && validate_user_ptr_mut(buf, len).is_err() {
            return Some(if datagrams > 0 {
                Ok(datagrams)
            } else {
                Err(SyscallError::EFAULT)
            });
        }
        match unix_socket::recv_unix_dgram_fast(&sock, len, Some(0), |off, slice| {
            let dst = (buf as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(dst, slice)
        }) {
            Ok(Some((n, truncated))) => {
                let out_flags: i32 = if truncated { MSG_TRUNC as i32 } else { 0 };
                if out_flags != msg_flags_in {
                    let flags_ptr = (elem_addr + 48) as *mut u8;
                    if crate::usercopy::copy_to_user_safe(flags_ptr, &out_flags.to_ne_bytes())
                        .is_err()
                    {
                        return Some(if datagrams > 0 {
                            Ok(datagrams)
                        } else {
                            Err(SyscallError::EFAULT)
                        });
                    }
                }
                let len_ptr = (elem_addr + core::mem::offset_of!(MMsgHdr, msg_len)) as *mut u8;
                let len_u32 = n.min(u32::MAX as usize) as u32;
                if crate::usercopy::copy_to_user_safe(len_ptr, &len_u32.to_ne_bytes()).is_err() {
                    return Some(if datagrams > 0 {
                        Ok(datagrams)
                    } else {
                        Err(SyscallError::EFAULT)
                    });
                }
                datagrams += 1;
            }
            Ok(None) => {
                return if datagrams == 0 {
                    None
                } else {
                    Some(Ok(datagrams))
                }
            }
            Err(SyscallError::EAGAIN) if !nonblock && datagrams == 0 => return None,
            Err(e) => return Some(if datagrams > 0 { Ok(datagrams) } else { Err(e) }),
        }
    }
    Some(Ok(datagrams))
}

/// Shared vectored receive core for `sys_readv`, `sys_recvmsg`, and `sys_recvmmsg`
/// on an already-resolved `AF_UNIX` socket (`#449` kc-socket-syscalls-15: zero extra
/// `Process` locks unless `SCM_RIGHTS` FDs are actually delivered).
#[allow(clippy::too_many_arguments)]
pub(super) fn recv_unix_into_iovecs_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    sock: &Arc<UnixSocketState>,
    nonblock: bool,
    proc_ctx: &lsm::ProcessCtx,
    iovs: &[Iovec],
    total_cap: usize,
    flags: u32,
    msg_name_out: Option<(*mut u8, u32)>,
    msg_control_out: Option<(*mut u8, usize)>,
    msg_hdr_user: Option<*mut MsgHdr>,
) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_PEEK | MSG_TRUNC | MSG_CMSG_CLOEXEC)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if total_cap > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if total_cap != 0 {
        validate_iovecs_writable(iovs, total_cap)?;
    }

    let lsm_ctx = sock.lsm_ctx(Some(cap_id));
    lsm::hook_net_recv(proc_ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;

    let is_peek = (flags & MSG_PEEK) != 0;
    let is_trunc = (flags & MSG_TRUNC) != 0;
    let cmsg_cloexec = (flags & MSG_CMSG_CLOEXEC) != 0;
    let timeout = resolve_unix_timeout(sock, nonblock, flags, false);
    let mut staged = unix_socket::begin_unix_recv(sock, total_cap, is_peek, timeout)?;

    // Determine ancillary cmsg layout (optional SCM_CREDENTIALS followed by
    // SCM_RIGHTS) and MSG_CTRUNC status.
    let (ctrl_ptr, ctrl_cap) = msg_control_out.unwrap_or((core::ptr::null_mut(), 0));
    let want_cred = sock.passcred() && !staged.chunk().eof && msg_control_out.is_some();
    let (emit_cred, cred_ctrunc, rights_offset, rem_ctrl) = if want_cred {
        if !ctrl_ptr.is_null() && ctrl_cap >= CRED_CMSG_LEN {
            (
                true,
                false,
                CRED_CMSG_SPACE,
                ctrl_cap.saturating_sub(CRED_CMSG_SPACE),
            )
        } else {
            (false, true, 0usize, ctrl_cap)
        }
    } else {
        (false, false, 0usize, ctrl_cap)
    };

    let total_rights = staged.chunk().rights.len();
    let max_fds = if !ctrl_ptr.is_null() && rem_ctrl >= CMSG_HDR_LEN + 4 {
        (rem_ctrl - CMSG_HDR_LEN) / 4
    } else {
        0
    };
    let deliver_count = total_rights.min(max_fds);
    let ctrunc = cred_ctrunc || (deliver_count < total_rights);

    let out_controllen = if emit_cred && deliver_count > 0 {
        let rights_len = cmsg_align(CMSG_HDR_LEN + deliver_count * 4).min(rem_ctrl);
        CRED_CMSG_SPACE + rights_len
    } else if emit_cred {
        CRED_CMSG_SPACE.min(ctrl_cap)
    } else if deliver_count > 0 {
        cmsg_align(CMSG_HDR_LEN + deliver_count * 4).min(ctrl_cap)
    } else {
        0
    };

    // Preflight FD + capability reservations ONLY when `SCM_RIGHTS` FDs are
    // actually delivered so plain AF_UNIX `recvmsg`/`recvmmsg` never re-locks `Process`.
    let cap_authority = if deliver_count > 0 {
        let pid = match current_pid() {
            Some(p) => p,
            None => {
                unix_socket::rollback_unix_recv(sock, staged);
                return Err(SyscallError::ESRCH);
            }
        };
        let process = match get_process(pid) {
            Some(p) => p,
            None => {
                unix_socket::rollback_unix_recv(sock, staged);
                return Err(SyscallError::ESRCH);
            }
        };
        let authority = { process.lock().capability_table_authority() };
        Some((process, authority))
    } else {
        None
    };
    let mut fd_reservations = AdmittedVec::<FdPublicationReservation>::new(HeapClass::BlockingIo);
    let mut cap_reservations =
        AdmittedVec::<Option<AuthorizedCapReservation<'_>>>::new(HeapClass::BlockingIo);

    let preflight_res: Result<usize, SyscallError> = (|| {
        if out_controllen > 0 {
            validate_user_ptr_mut(ctrl_ptr, out_controllen)?;
            verify_user_memory(ctrl_ptr as *const u8, out_controllen, true)?;
        }

        if let Some((ref process, ref cap_authority)) = cap_authority {
            fd_reservations
                .try_reserve_exact(deliver_count)
                .map_err(|_| SyscallError::ENOMEM)?;
            cap_reservations
                .try_reserve_exact(deliver_count)
                .map_err(|_| SyscallError::ENOMEM)?;

            // Acquire ONE CredentialAuthorization and derive per-cap tokens so
            // a concurrent credentials writer can never deadlock against a
            // second begin_authorization() call on the same thread.
            let has_any_cap = staged.chunk().rights.as_slice()[..deliver_count]
                .iter()
                .any(|r| r.cap_entry.is_some());
            let base_auth = if has_any_cap {
                let credentials = { process.lock().shared_credentials() };
                Some(credentials.begin_authorization())
            } else {
                None
            };

            for i in 0..deliver_count {
                let fd_res = FdPublicationReservation::try_new(process.clone(), cmsg_cloexec)?;
                let cap_res = if staged.chunk().rights.as_slice()[i].cap_entry.is_some() {
                    let auth = base_auth.as_ref().expect("base_auth present").derive();
                    let proc = process.lock();
                    Some(prepare_cap_allocation_authorized(
                        &proc,
                        cap_authority,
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

        // Complete ALL fallible usercopy operations BEFORE taking staged rights
        // or committing any FD / capability reservations!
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

        // Serialize ancillary control messages (using the pre-reserved FD
        // numbers) and copy to user msg_control BEFORE committing reservations.
        if out_controllen > 0 {
            let mut cmsg_buf =
                try_admitted_zeroed_buffer(HeapClass::SocketPayload, out_controllen)?;
            if emit_cred {
                let ucred = translate_peer_cred_for_caller(staged.chunk().sender_cred)?;
                cmsg_buf[0..8].copy_from_slice(&CRED_CMSG_LEN.to_ne_bytes());
                cmsg_buf[8..12].copy_from_slice(&SOL_SOCKET.to_ne_bytes());
                cmsg_buf[12..16].copy_from_slice(&SCM_CREDENTIALS.to_ne_bytes());
                cmsg_buf[16..20].copy_from_slice(&ucred.pid.to_ne_bytes());
                cmsg_buf[20..24].copy_from_slice(&ucred.uid.to_ne_bytes());
                cmsg_buf[24..28].copy_from_slice(&ucred.gid.to_ne_bytes());
            }
            if deliver_count > 0 {
                let rights_cmsg_len = CMSG_HDR_LEN + deliver_count * 4;
                cmsg_buf[rights_offset..rights_offset + 8]
                    .copy_from_slice(&rights_cmsg_len.to_ne_bytes());
                cmsg_buf[rights_offset + 8..rights_offset + 12]
                    .copy_from_slice(&SOL_SOCKET.to_ne_bytes());
                cmsg_buf[rights_offset + 12..rights_offset + 16]
                    .copy_from_slice(&SCM_RIGHTS.to_ne_bytes());
                for i in 0..deliver_count {
                    let off = rights_offset + CMSG_HDR_LEN + i * 4;
                    cmsg_buf[off..off + 4]
                        .copy_from_slice(&fd_reservations.as_slice()[i].fd().to_ne_bytes());
                }
            }
            copy_to_user(ctrl_ptr, &cmsg_buf[..out_controllen])?;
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

        // === INFALLIBLE COMMIT POINT ===
        // Every usercopy has succeeded; no error return is possible below.
        let copied_bytes = if is_trunc && sock.ty.preserves_boundaries() {
            staged.chunk().orig_len
        } else {
            staged.chunk().data.len()
        };
        if deliver_count > 0 {
            let mut rights = staged.take_rights();
            for _ in 0..deliver_count {
                let inflight = rights.remove(0).expect("deliver_count <= rights.len()");
                let fd_res = fd_reservations.remove(0).expect("fd_res present");
                let cap_res = cap_reservations.remove(0).expect("cap_res present");

                if let (Some(cap_entry), Some(cap_res)) = (inflight.cap_entry, cap_res) {
                    let new_cap_id = cap_res.cap_id();
                    let fresh_entry = cap::CapEntry::with_flags(
                        cap_entry.object.clone(),
                        cap_entry.rights,
                        cap_entry.flags,
                    );
                    let grant = cap_res.install(fresh_entry);
                    inflight.descriptor.set_cap_id(new_cap_id);
                    let _ = grant.audit();
                }

                let _new_fd = match fd_res.install(inflight.descriptor) {
                    Ok(fd) => fd,
                    Err(_) => {
                        panic!("RF180-37: prepared SCM_RIGHTS FD publication invariant failed")
                    }
                };
            }
            // Drop any remaining truncated FDs outside locks.
            drop(rights);
        }

        Ok(copied_bytes)
    })();

    drop(cap_reservations);
    drop(fd_reservations);

    match preflight_res {
        Ok(copied) => {
            unix_socket::commit_unix_recv(sock, staged);
            Ok(copied)
        }
        Err(e) => {
            unix_socket::rollback_unix_recv(sock, staged);
            Err(e)
        }
    }
}

pub(super) fn sys_unix_getsockname_resolved(
    sock: Arc<crate::unix_socket::UnixSocketState>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let bound = sock.bound_addr();
    write_sockaddr_un(&bound, addr, addrlen)?;
    Ok(0)
}

pub(super) fn sys_unix_getpeername_resolved(
    sock: Arc<crate::unix_socket::UnixSocketState>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let peer = sock.peer_bound_addr()?;
    write_sockaddr_un(&peer, addr, addrlen)?;
    Ok(0)
}

pub(super) fn sys_unix_setsockopt_resolved(
    cap_id: cap::CapId,
    sock: Arc<crate::unix_socket::UnixSocketState>,
    lsm_ctx: Option<lsm::ProcessCtx>,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
) -> SyscallResult {
    if !lsm::is_permissive_noop() {
        let proc_ctx = match lsm_ctx {
            Some(ctx) => ctx,
            None => lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?,
        };
        let net_ctx = sock.lsm_ctx(Some(cap_id));
        lsm::hook_net_setsockopt(&proc_ctx, &net_ctx, level, optname)
            .map_err(lsm_error_to_syscall)?;
    }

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
        (SOL_SOCKET, SO_ATTACH_BPF) => {
            let prog_fd = read_i32_opt()?;
            let filter = uring_security::build_socket_bpf_filter_from_fd(prog_fd)?;
            sock.set_bpf_filter(filter);
            Ok(0)
        }
        (SOL_SOCKET, SO_ATTACH_FILTER) => {
            let filter = uring_security::build_socket_cbpf_filter_from_user(optval, optlen)?;
            sock.set_bpf_filter(filter);
            Ok(0)
        }
        (SOL_SOCKET, SO_DETACH_BPF) => {
            if sock.detach_bpf_filter() {
                Ok(0)
            } else {
                Err(SyscallError::ENOENT)
            }
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

pub(super) fn sys_unix_getsockopt_resolved(
    sock: Arc<crate::unix_socket::UnixSocketState>,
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
        (SOL_SOCKET, SO_DOMAIN) => write_i32(AF_UNIX as i32),
        (SOL_SOCKET, SO_PROTOCOL) => write_i32(0),
        (SOL_SOCKET, SO_ERROR) => write_i32(sock.take_pending_error()),
        (SOL_SOCKET, SO_RCVBUF) => write_i32(sock.rcvbuf() as i32),
        (SOL_SOCKET, SO_SNDBUF) => write_i32(sock.sndbuf() as i32),
        (SOL_SOCKET, SO_PASSCRED) => write_i32(i32::from(sock.passcred())),
        (SOL_SOCKET, SO_ACCEPTCONN) => write_i32(i32::from(sock.is_listening())),
        (SOL_SOCKET, SO_PEERCRED) => {
            let ucred = match sock.peer_cred() {
                Some(host_cred) => translate_peer_cred_for_caller(host_cred)?,
                None => UCred {
                    pid: 0,
                    uid: u32::MAX,
                    gid: u32::MAX,
                },
            };
            let mut buf = [0u8; 12];
            buf[0..4].copy_from_slice(&ucred.pid.to_ne_bytes());
            buf[4..8].copy_from_slice(&ucred.uid.to_ne_bytes());
            buf[8..12].copy_from_slice(&ucred.gid.to_ne_bytes());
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
