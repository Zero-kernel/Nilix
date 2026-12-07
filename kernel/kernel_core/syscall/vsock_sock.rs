//! Linux `AF_VSOCK (40)` Stream Socket Syscall Implementation.
//!
//! Bridges POSIX stream socket syscalls (`socket`, `bind`, `listen`, `accept`,
//! `connect`, `sendto`, `recvfrom`, `read`, `write`, `getsockname`, `getpeername`,
//! `shutdown`) onto [`drivers::virtio_vsock`] credit-based `VirtioVsockHdr` /
//! `VsockConnection` framing, with:
//! - Capability enforcement (`cap_id`, `CapRights`, network namespace) and LSM
//!   security hooks (`hook_net_socket`, `hook_net_bind`, `hook_net_listen`,
//!   `hook_net_accept`, `hook_net_connect`, `hook_net_send`) on every operation;
//! - Acyclic `Weak<VsockEndpoint>` peer links with half-close (`SHUT_WR`) vs
//!   full-close EOF/RST tracking so closing one direction preserves the reverse
//!   direction and closing both ends leaks zero memory;
//! - Lost-wakeup-free blocking `WaitQueue` (`wake_epoch()` + `wait_since()`)
//!   outside `FilesTable` lock for `accept(2)`, `recvfrom(2)`, and `read(2)`;
//! - Pending guest-to-host handshake state + `deliver_host_packet` completion
//!   when a live VirtIO-vsock host transport is registered.

use alloc::collections::VecDeque;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

use drivers::virtio_vsock::{
    self, VirtioVsockHdr, VsockConnState, VsockConnection, AF_VSOCK, VIRTIO_VSOCK_OP_RESPONSE,
    VIRTIO_VSOCK_OP_RST, VIRTIO_VSOCK_OP_SHUTDOWN, VIRTIO_VSOCK_TYPE_STREAM, VMADDR_CID_LOCAL,
};

use super::*;

pub(super) const VSOCK_AF: u32 = AF_VSOCK as u32;
pub const VMADDR_CID_ANY: u32 = u32::MAX;
pub const VMADDR_PORT_ANY: u32 = u32::MAX;

/// Linux `struct sockaddr_vm` size (16 bytes).
pub const SOCKADDR_VM_LEN: usize = 16;

static NEXT_VSOCK_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_vsock_id() -> Result<u64, SyscallError> {
    NEXT_VSOCK_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| SyscallError::ENOMEM)
}

/// Parsed Linux `struct sockaddr_vm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SockAddrVm {
    pub family: u16,
    pub port: u32,
    pub cid: u32,
}

impl SockAddrVm {
    pub fn decode(raw: &[u8]) -> Result<Self, SyscallError> {
        if raw.len() < SOCKADDR_VM_LEN {
            return Err(SyscallError::EINVAL);
        }
        let family = u16::from_le_bytes([raw[0], raw[1]]);
        if family != AF_VSOCK {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let port = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let cid = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        Ok(Self { family, port, cid })
    }

    pub fn encode(&self) -> [u8; SOCKADDR_VM_LEN] {
        let mut out = [0u8; SOCKADDR_VM_LEN];
        out[0..2].copy_from_slice(&self.family.to_le_bytes());
        out[4..8].copy_from_slice(&self.port.to_le_bytes());
        out[8..12].copy_from_slice(&self.cid.to_le_bytes());
        out
    }
}

/// Authorized VSOCK FD resolution carrying capability ID, rights, endpoint, and LSM context.
pub(super) struct ResolvedVsockFd {
    pub cap_id: cap::CapId,
    pub rights: cap::CapRights,
    pub endpoint: Arc<VsockEndpoint>,
    pub nonblock: bool,
    pub ctx: lsm::ProcessCtx,
}

/// Mutable protocol state for one `AF_VSOCK` stream socket endpoint.
pub struct VsockSocketState {
    pub local_cid: u32,
    pub local_port: u32,
    pub peer_cid: u32,
    pub peer_port: u32,
    pub bound: bool,
    pub listening: bool,
    pub backlog: usize,
    pub conn: Option<VsockConnection>,
    /// True when connected over a registered VirtIO-vsock host PCI transport.
    pub remote_transport: bool,
    /// Weak peer link for local (`VMADDR_CID_LOCAL` / same-CID) connected pairs
    /// so connected endpoints never form an `Arc` reference cycle.
    pub peer: Option<Weak<VsockEndpoint>>,
    /// Pending accepted server endpoints waiting for `accept(2)`.
    pub accept_queue: VecDeque<Arc<VsockEndpoint>>,
    /// Peer shut down its write half (`SHUT_WR`): local reads return EOF after
    /// buffered bytes drain, while local writes to the peer remain open.
    pub peer_shut_wr: bool,
    /// Peer fully closed or reset the connection (no further writes possible).
    pub peer_closed: bool,
    pub shut_rd: bool,
    pub shut_wr: bool,
}

impl VsockSocketState {
    fn new() -> Self {
        Self {
            local_cid: virtio_vsock::local_cid() as u32,
            local_port: 0,
            peer_cid: VMADDR_CID_ANY,
            peer_port: VMADDR_PORT_ANY,
            bound: false,
            listening: false,
            backlog: 0,
            conn: None,
            remote_transport: false,
            peer: None,
            accept_queue: VecDeque::new(),
            peer_shut_wr: false,
            peer_closed: false,
            shut_rd: false,
            shut_wr: false,
        }
    }

    fn is_connected(&self) -> bool {
        self.conn
            .as_ref()
            .is_some_and(|c| c.state == VsockConnState::Connected)
    }

    fn readable(&self) -> bool {
        if self.listening {
            return !self.accept_queue.is_empty();
        }
        if self.shut_rd || self.peer_shut_wr || self.peer_closed {
            return true;
        }
        self.conn
            .as_ref()
            .is_some_and(|c| c.rx_available() > 0 || c.state == VsockConnState::Closed)
    }

    fn writable(&self) -> bool {
        if self.shut_wr || self.peer_closed {
            return false;
        }
        self.conn
            .as_ref()
            .is_some_and(|c| c.state == VsockConnState::Connected && c.peer_free_credit() > 0)
    }
}

/// Shared `AF_VSOCK` endpoint pairing locked state with a blocking [`net::WaitQueue`].
pub struct VsockEndpoint {
    pub id: u64,
    pub net_ns_id: cap::NamespaceId,
    pub state: Mutex<VsockSocketState>,
    pub wait_q: net::WaitQueue,
    pub open_handles: AtomicUsize,
}

impl VsockEndpoint {
    fn try_new(
        net_ns_id: cap::NamespaceId,
        state: VsockSocketState,
    ) -> Result<Arc<Self>, SyscallError> {
        let id = alloc_vsock_id()?;
        Arc::try_new(Self {
            id,
            net_ns_id,
            state: Mutex::new(state),
            wait_q: net::WaitQueue::new(mm::HeapClass::SocketObject),
            open_handles: AtomicUsize::new(0),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    /// Unconditionally advance `wait_q`'s wake epoch and wake any sleepers,
    /// closing the lost-wakeup window for callers using `wake_epoch()` + `wait_since()`.
    #[inline]
    fn notify_waiters(&self) {
        self.wait_q.wake_all();
    }

    fn lsm_ctx(&self, cap: Option<cap::CapId>) -> lsm::NetCtx {
        let st = self.state.lock();
        lsm::NetCtx {
            socket_id: self.id,
            proto: AF_VSOCK,
            local: st.local_cid as u64,
            local_port: st.local_port as u16,
            remote: st.peer_cid as u64,
            remote_port: st.peer_port as u16,
            cap,
        }
    }
}

/// Global registry of listening `AF_VSOCK` sockets indexed by `(net_ns_id, bound port)`.
static VSOCK_LISTENERS: Mutex<Vec<(cap::NamespaceId, u32, Arc<VsockEndpoint>)>> =
    Mutex::new(Vec::new());

/// Global registry of bound `(net_ns_id, local_cid, local_port)` tuples preventing duplicate binds.
static VSOCK_BOUND_PORTS: Mutex<Vec<(cap::NamespaceId, u32, u32, Weak<VsockEndpoint>)>> =
    Mutex::new(Vec::new());

/// Active remote (guest-to-host) VSOCK endpoints keyed by `(local_port, peer_cid, peer_port)`.
static VSOCK_HOST_CONNS: Mutex<Vec<(u32, u32, u32, Weak<VsockEndpoint>)>> = Mutex::new(Vec::new());

/// Deliver an incoming VirtIO-vsock host transport packet (`RESPONSE`, `RW`,
/// `CREDIT_UPDATE`, `SHUTDOWN`, `RST`) to the matching local endpoint and wake waiters.
pub fn deliver_host_vsock_packet(hdr: &VirtioVsockHdr, payload: &[u8]) {
    let dst_port = { hdr.dst_port };
    let src_cid = { hdr.src_cid } as u32;
    let src_port = { hdr.src_port };
    let target = {
        let mut conns = VSOCK_HOST_CONNS.lock();
        conns.retain(|(_, _, _, w)| w.strong_count() > 0);
        conns
            .iter()
            .find(|(lp, pc, pp, _)| *lp == dst_port && *pc == src_cid && *pp == src_port)
            .and_then(|(_, _, _, w)| w.upgrade())
    };
    let Some(ep) = target else {
        return;
    };
    {
        let mut st = ep.state.lock();
        let op = { hdr.op };
        let flags = { hdr.flags };
        if op == VIRTIO_VSOCK_OP_SHUTDOWN && (flags & 0x03) == 0x02 {
            // Peer write-only shutdown preserves reverse send direction.
            st.peer_shut_wr = true;
        } else {
            if let Some(conn) = st.conn.as_mut() {
                let _ = conn.on_rx_packet(hdr, payload);
            }
            if op == VIRTIO_VSOCK_OP_RST || op == VIRTIO_VSOCK_OP_SHUTDOWN {
                st.peer_shut_wr = true;
                st.peer_closed = true;
            }
        }
    }
    ep.notify_waiters();
}

/// File descriptor object backing an `AF_VSOCK` socket.
pub struct VsockSocketFile {
    pub cap_id: AtomicU64,
    pub endpoint: Arc<VsockEndpoint>,
    pub nonblock: AtomicBool,
}

impl VsockSocketFile {
    fn new(cap_id: cap::CapId, endpoint: Arc<VsockEndpoint>, nonblock: bool) -> Self {
        // lint-fetch-add: allow (bounded open handle refcount)
        endpoint.open_handles.fetch_add(1, Ordering::AcqRel);
        Self {
            cap_id: AtomicU64::new(cap_id.raw()),
            endpoint,
            nonblock: AtomicBool::new(nonblock),
        }
    }

    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(Ordering::Acquire))
    }

    pub(super) fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Relaxed)
    }
}

impl Drop for VsockSocketFile {
    fn drop(&mut self) {
        let prev = self.endpoint.open_handles.fetch_sub(1, Ordering::AcqRel);
        if prev != 1 {
            return;
        }
        // Final open FD handle closed: unregister any listener, signal peer EOF/RST,
        // and close our own wait queue so no blocked readers/accepters stall.
        let (listening_port, peer_strong, queued_accepts, remote_rst) = {
            let mut st = self.endpoint.state.lock();
            let port = if st.listening {
                st.listening = false;
                Some(st.local_port)
            } else {
                None
            };
            let peer = st.peer.take().and_then(|w| w.upgrade());
            let rst_hdr = if st.remote_transport {
                st.remote_transport = false;
                Some(VirtioVsockHdr {
                    src_cid: st.local_cid as u64,
                    dst_cid: st.peer_cid as u64,
                    src_port: st.local_port,
                    dst_port: st.peer_port,
                    len: 0,
                    sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                    op: VIRTIO_VSOCK_OP_RST,
                    flags: 0,
                    buf_alloc: 0,
                    fwd_cnt: 0,
                })
            } else {
                None
            };
            if let Some(conn) = st.conn.as_mut() {
                conn.state = VsockConnState::Closed;
            }
            let queued = core::mem::take(&mut st.accept_queue);
            (port, peer, queued, rst_hdr)
        };
        if let Some(p) = listening_port {
            VSOCK_LISTENERS
                .lock()
                .retain(|(_, lp, s)| !(*lp == p && Arc::ptr_eq(s, &self.endpoint)));
        }
        VSOCK_BOUND_PORTS.lock().retain(|(_, _, _, w)| {
            w.upgrade()
                .is_some_and(|e| !Arc::ptr_eq(&e, &self.endpoint))
        });
        if let Some(rst) = remote_rst {
            VSOCK_HOST_CONNS.lock().retain(|(_, _, _, w)| {
                w.upgrade()
                    .is_some_and(|e| !Arc::ptr_eq(&e, &self.endpoint))
            });
            if let Some(transport) = virtio_vsock::host_transport() {
                let _ = transport.send_packet(&rst, &[]);
            }
        }
        for pending in queued_accepts {
            let client_peer = {
                let mut pst = pending.state.lock();
                pst.peer.take().and_then(|w| w.upgrade())
            };
            if let Some(client) = client_peer {
                notify_peer_closed(&client);
            }
        }
        if let Some(peer) = peer_strong {
            notify_peer_closed(&peer);
        }
        self.endpoint.wait_q.close();
    }
}

fn notify_peer_shut_wr(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
        pst.peer_shut_wr = true;
    }
    peer.notify_waiters();
}

fn notify_peer_closed(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
        pst.peer_shut_wr = true;
        pst.peer_closed = true;
        if let Some(pconn) = pst.conn.as_mut() {
            let rst = VirtioVsockHdr {
                op: VIRTIO_VSOCK_OP_RST,
                ..VirtioVsockHdr::default()
            };
            let _ = pconn.on_rx_packet(&rst, &[]);
        }
    }
    peer.notify_waiters();
}

impl crate::process::FileOps for VsockSocketFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        // lint-fetch-add: allow (bounded open handle refcount)
        self.endpoint.open_handles.fetch_add(1, Ordering::AcqRel);
        Ok(prepared.finalize(Self {
            cap_id: AtomicU64::new(self.cap_id.load(Ordering::Acquire)),
            endpoint: Arc::clone(&self.endpoint),
            nonblock: AtomicBool::new(self.nonblock.load(Ordering::Relaxed)),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "vsock"
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        self.cap_id.store(id.raw(), Ordering::Release);
    }

    // Keep fast-path hooks returning `None` so `read(2)` and `write(2)` always run
    // outside `FilesTable` lock through `RwFdLookup::Vsock` with full capability + LSM checks.
    fn try_read_fast_uninit(
        &self,
        _dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        None
    }

    fn try_write_fast(&self, _data: &[u8]) -> Option<Result<usize, SyscallError>> {
        None
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.is_nonblock() { 0o4000 } else { 0 })
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        self.nonblock
            .store((flags & 0o4000) != 0, Ordering::Relaxed);
        Ok(())
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        let st = self.endpoint.state.lock();
        let mut ready = 0u16;
        if st.readable() {
            ready |= (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16;
        }
        if st.peer_closed {
            ready |= crate::poll::POLLHUP as u16;
        }
        if st.writable() {
            ready |= (crate::poll::POLLOUT | crate::poll::POLLWRNORM) as u16;
        }
        Some(ready & events)
    }
}

fn vsock_default_rights() -> cap::CapRights {
    cap::CapRights::READ
        | cap::CapRights::WRITE
        | cap::CapRights::BIND
        | cap::CapRights::CONNECT
        | cap::CapRights::LISTEN
        | cap::CapRights::ACCEPT
}

/// Publish an `Arc<VsockEndpoint>` as an FD + mediated capability using the same
/// reserve-FD -> allocate-cap -> install -> audit protocol as `AF_NETLINK`/`AF_UNIX`.
fn publish_vsock_fd(
    endpoint: Arc<VsockEndpoint>,
    rights: cap::CapRights,
    nonblock: bool,
    cloexec: bool,
    run_socket_lsm: bool,
) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (tgid, net_ns_id, cap_authority, credentials) = {
        let proc = process.lock();
        (
            proc.tgid,
            proc.net_ns.id().raw(),
            proc.capability_table_authority(),
            proc.shared_credentials(),
        )
    };

    let auth = credentials.begin_authorization();
    if run_socket_lsm {
        let creds = auth.read();
        let task_ctx =
            lsm::ProcessCtx::new(pid, tgid, creds.uid, creds.gid, creds.euid, creds.egid);
        let net_ctx = lsm::NetCtx {
            socket_id: 0,
            proto: AF_VSOCK,
            local: 0,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: None,
        };
        lsm::hook_net_socket(&task_ctx, &net_ctx).map_err(lsm_error_to_syscall)?;
    }

    let descriptor = FileDescriptor::try_prepare(mm::HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::Socket(cap::Socket::new(endpoint.id, net_ns_id)),
        rights,
        cap::CapFlags::empty(),
    );

    let mut proc = process.lock();
    let Some(fd) = proc.reserve_fd_with_cloexec(cloexec) else {
        return Err(SyscallError::EMFILE);
    };
    let res = match prepare_cap_allocation_authorized(&mut proc, &cap_authority, auth) {
        Ok(capability) => {
            let cap_id = capability.cap_id();
            let grant = capability.install(cap_entry);
            let desc = descriptor.finalize(VsockSocketFile::new(cap_id, endpoint, nonblock));
            if proc.install_reserved_fd(fd, desc).is_err() {
                panic!("prepared AF_VSOCK FD publication invariant failed");
            }
            let audited = grant.audit();
            debug_assert_eq!(cap_id, audited);
            Ok(fd as usize)
        }
        Err(e) => {
            let _ = proc.cancel_fd_reservation(fd);
            Err(e)
        }
    };
    res
}

/// Resolve a `VsockSocketFile` under a held `Process` lock, validating its published
/// `cap_id`, `CapObject::Socket` identity, and network namespace isolation.
pub(super) fn resolve_vsock_from_locked_proc(
    proc: &crate::process::Process,
    vf: &VsockSocketFile,
) -> Result<ResolvedVsockFd, SyscallError> {
    let cap_id = vf.cap_id_val();
    let entry = proc
        .capability_lookup(cap_id)
        .map_err(cap_error_to_syscall)?;
    let caller_ns_id = proc.net_ns.id();
    match &entry.object {
        cap::CapObject::Socket(ref h)
            if h.socket_id == vf.endpoint.id && h.net_ns_id == vf.endpoint.net_ns_id.raw() => {}
        _ => return Err(SyscallError::EBADF),
    }
    if vf.endpoint.net_ns_id != caller_ns_id {
        return Err(SyscallError::EACCES);
    }
    let ctx = lsm_process_ctx_from(proc)?;
    Ok(ResolvedVsockFd {
        cap_id,
        rights: entry.rights,
        endpoint: Arc::clone(&vf.endpoint),
        nonblock: vf.is_nonblock(),
        ctx,
    })
}

pub(super) fn try_vsock_from_fd(fd: i32) -> Result<Option<ResolvedVsockFd>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let Some(vf) = fd_obj.as_any().downcast_ref::<VsockSocketFile>() else {
        return Ok(None);
    };
    Ok(Some(resolve_vsock_from_locked_proc(&proc, vf)?))
}

pub(super) fn sys_vsock_socket(type_: i32, protocol: i32) -> SyscallResult {
    let raw_type = (type_ as u32) & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    if raw_type != 1 {
        // SOCK_STREAM only
        return Err(SyscallError::EPROTONOSUPPORT);
    }
    if protocol != 0 {
        return Err(SyscallError::EPROTONOSUPPORT);
    }
    let nonblock = ((type_ as u32) & SOCK_NONBLOCK) != 0;
    let cloexec = ((type_ as u32) & SOCK_CLOEXEC) != 0;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let net_ns_id = {
        let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let proc = process.lock();
        proc.net_ns.id()
    };
    let endpoint = VsockEndpoint::try_new(net_ns_id, VsockSocketState::new())?;
    publish_vsock_fd(endpoint, vsock_default_rights(), nonblock, cloexec, true)
}

pub(super) fn sys_vsock_bind(
    resolved: &ResolvedVsockFd,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if !resolved.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    if addr.is_null() || (addrlen as usize) < SOCKADDR_VM_LEN {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; SOCKADDR_VM_LEN];
    crate::usercopy::copy_from_user_safe(&mut raw, addr).map_err(|_| SyscallError::EFAULT)?;
    let svm = SockAddrVm::decode(&raw)?;
    let local_cid = virtio_vsock::local_cid() as u32;
    if svm.cid != VMADDR_CID_ANY && svm.cid != VMADDR_CID_LOCAL as u32 && svm.cid != local_cid {
        return Err(SyscallError::EADDRNOTAVAIL);
    }
    let port = if svm.port == VMADDR_PORT_ANY {
        virtio_vsock::alloc_ephemeral_port()
    } else {
        svm.port
    };
    const VSOCK_PRIVILEGED_PORT_LIMIT: u32 = 1024;
    if port < VSOCK_PRIVILEGED_PORT_LIMIT
        && !(crate::current_is_host_root()
            || crate::current_has_cap_rights(cap::CapRights::NET_BIND_SERVICE))
    {
        return Err(SyscallError::EACCES);
    }
    let bind_cid = if svm.cid == VMADDR_CID_ANY {
        local_cid
    } else {
        svm.cid
    };

    let mut lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm_ctx.local = bind_cid as u64;
    lsm_ctx.local_port = port as u16;
    lsm::hook_net_bind(&resolved.ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let ns_id = resolved.endpoint.net_ns_id;
    let mut bound_ports = VSOCK_BOUND_PORTS.lock();
    bound_ports.retain(|(_, _, _, w)| w.strong_count() > 0);
    if bound_ports.iter().any(|(ns, c, p, w)| {
        *ns == ns_id
            && *p == port
            && (*c == bind_cid || *c == VMADDR_CID_ANY || bind_cid == VMADDR_CID_ANY)
            && w.upgrade()
                .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
    }) {
        return Err(SyscallError::EADDRINUSE);
    }
    let mut st = resolved.endpoint.state.lock();
    if st.bound {
        return Err(SyscallError::EINVAL);
    }
    bound_ports.push((ns_id, bind_cid, port, Arc::downgrade(&resolved.endpoint)));
    st.local_cid = bind_cid;
    st.local_port = port;
    st.bound = true;
    Ok(0)
}

pub(super) fn sys_vsock_listen(resolved: &ResolvedVsockFd, backlog: i32) -> SyscallResult {
    if !resolved.rights.allows(cap::CapRights::LISTEN) {
        return Err(SyscallError::EACCES);
    }
    let eff_backlog = backlog.clamp(1, 64) as usize;
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_listen(&resolved.ctx, &lsm_ctx, eff_backlog as u32)
        .map_err(lsm_error_to_syscall)?;

    let ns_id = resolved.endpoint.net_ns_id;
    let mut listeners = VSOCK_LISTENERS.lock();
    let mut st = resolved.endpoint.state.lock();
    if !st.bound {
        return Err(SyscallError::EINVAL);
    }
    let port = st.local_port;
    if listeners
        .iter()
        .any(|(ns, p, s)| *ns == ns_id && *p == port && !Arc::ptr_eq(s, &resolved.endpoint))
    {
        return Err(SyscallError::EADDRINUSE);
    }
    if !listeners
        .iter()
        .any(|(_, _, s)| Arc::ptr_eq(s, &resolved.endpoint))
    {
        listeners.push((ns_id, port, Arc::clone(&resolved.endpoint)));
    }
    st.listening = true;
    st.backlog = eff_backlog;
    Ok(0)
}

pub(super) fn sys_vsock_connect(
    resolved: &ResolvedVsockFd,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if !resolved.rights.allows(cap::CapRights::CONNECT) {
        return Err(SyscallError::EACCES);
    }
    if addr.is_null() || (addrlen as usize) < SOCKADDR_VM_LEN {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; SOCKADDR_VM_LEN];
    crate::usercopy::copy_from_user_safe(&mut raw, addr).map_err(|_| SyscallError::EFAULT)?;
    let svm = SockAddrVm::decode(&raw)?;

    let mut lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm_ctx.remote = svm.cid as u64;
    lsm_ctx.remote_port = svm.port as u16;
    lsm::hook_net_connect(&resolved.ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let local_cid = virtio_vsock::local_cid() as u32;
    let is_local = svm.cid == VMADDR_CID_LOCAL as u32 || svm.cid == local_cid;
    if !is_local {
        // Non-local / host CID connection requires a live VirtIO-vsock PCI transport.
        let Some(transport) = virtio_vsock::host_transport() else {
            return Err(SyscallError::ENETUNREACH);
        };
        let (client_port, req_hdr) = {
            let mut st = resolved.endpoint.state.lock();
            if !st.bound {
                st.local_port = virtio_vsock::alloc_ephemeral_port();
                st.bound = true;
            }
            let client_port = st.local_port;
            let client_conn =
                VsockConnection::new(local_cid as u64, client_port, svm.cid as u64, svm.port);
            let req_hdr = client_conn.build_connect_request();
            st.peer_cid = svm.cid;
            st.peer_port = svm.port;
            st.conn = Some(client_conn);
            st.remote_transport = true;
            st.peer_shut_wr = false;
            st.peer_closed = false;
            (client_port, req_hdr)
        };
        {
            let mut conns = VSOCK_HOST_CONNS.lock();
            conns.retain(|(_, _, _, w)| w.strong_count() > 0);
            conns.push((
                client_port,
                svm.cid,
                svm.port,
                Arc::downgrade(&resolved.endpoint),
            ));
        }
        let epoch_before_send = resolved.endpoint.wait_q.wake_epoch();
        if transport.send_packet(&req_hdr, &[]).is_err() {
            VSOCK_HOST_CONNS.lock().retain(|(_, _, _, w)| {
                w.upgrade()
                    .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
            });
            let mut st = resolved.endpoint.state.lock();
            st.conn = None;
            st.remote_transport = false;
            return Err(SyscallError::ENETUNREACH);
        }
        if resolved.nonblock {
            return Err(SyscallError::EINPROGRESS);
        }
        // Wait for host RESPONSE or RST via `deliver_host_vsock_packet`.
        let mut epoch = epoch_before_send;
        let deadline_ns = crate::time::monotonic_ns().saturating_add(5_000_000_000);
        loop {
            {
                let st = resolved.endpoint.state.lock();
                if let Some(conn) = st.conn.as_ref() {
                    if conn.state == VsockConnState::Connected {
                        return Ok(0);
                    }
                    if conn.state == VsockConnState::Closed || st.peer_closed {
                        return Err(SyscallError::ECONNREFUSED);
                    }
                } else {
                    return Err(SyscallError::ECONNREFUSED);
                }
            }
            let now = crate::time::monotonic_ns();
            if now >= deadline_ns {
                return Err(SyscallError::ETIMEDOUT);
            }
            if let Some(pid) = current_pid() {
                if super::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            match resolved
                .endpoint
                .wait_q
                .wait_since(epoch, Some(deadline_ns - now))
            {
                net::WaitOutcome::Woken => {
                    epoch = resolved.endpoint.wait_q.wake_epoch();
                }
                net::WaitOutcome::TimedOut => return Err(SyscallError::ETIMEDOUT),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::ECONNREFUSED),
                net::WaitOutcome::NoProcess => return Err(SyscallError::EINPROGRESS),
            }
        }
    }

    let ns_id = resolved.endpoint.net_ns_id;
    let listener = {
        let listeners = VSOCK_LISTENERS.lock();
        listeners
            .iter()
            .find(|(ns, p, _)| *ns == ns_id && *p == svm.port)
            .map(|(_, _, s)| Arc::clone(s))
    }
    .ok_or(SyscallError::ECONNREFUSED)?;

    let client_port = {
        let mut st = resolved.endpoint.state.lock();
        if !st.bound {
            st.local_port = virtio_vsock::alloc_ephemeral_port();
            st.bound = true;
        }
        st.local_port
    };

    // Establish credit-tracked bidirectional VsockConnection handshake using VirtioVsockHdr.
    let mut client_conn =
        VsockConnection::new(local_cid as u64, client_port, svm.cid as u64, svm.port);
    let _req_hdr = client_conn.build_connect_request();

    let mut server_conn =
        VsockConnection::new(svm.cid as u64, svm.port, local_cid as u64, client_port);
    let server_resp = VirtioVsockHdr {
        src_cid: svm.cid as u64,
        dst_cid: local_cid as u64,
        src_port: svm.port,
        dst_port: client_port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RESPONSE,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    let client_ack = VirtioVsockHdr {
        src_cid: local_cid as u64,
        dst_cid: svm.cid as u64,
        src_port: client_port,
        dst_port: svm.port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RESPONSE,
        flags: 0,
        buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
        fwd_cnt: 0,
    };
    client_conn
        .on_rx_packet(&server_resp, &[])
        .map_err(|_| SyscallError::ECONNREFUSED)?;
    server_conn
        .on_rx_packet(&client_ack, &[])
        .map_err(|_| SyscallError::ECONNREFUSED)?;

    // Acyclic peer wiring: both endpoints store `Weak<VsockEndpoint>` to their peer.
    let server_ep = VsockEndpoint::try_new(
        ns_id,
        VsockSocketState {
            local_cid: svm.cid,
            local_port: svm.port,
            peer_cid: local_cid,
            peer_port: client_port,
            bound: true,
            listening: false,
            backlog: 0,
            conn: Some(server_conn),
            remote_transport: false,
            peer: Some(Arc::downgrade(&resolved.endpoint)),
            accept_queue: VecDeque::new(),
            peer_shut_wr: false,
            peer_closed: false,
            shut_rd: false,
            shut_wr: false,
        },
    )?;
    let server_weak = Arc::downgrade(&server_ep);

    {
        let mut lst = listener.state.lock();
        if !lst.listening || lst.accept_queue.len() >= lst.backlog.max(1) {
            return Err(SyscallError::ECONNREFUSED);
        }
        lst.accept_queue.push_back(server_ep);
    }
    listener.notify_waiters();

    {
        let mut st = resolved.endpoint.state.lock();
        st.peer_cid = svm.cid;
        st.peer_port = svm.port;
        st.conn = Some(client_conn);
        st.remote_transport = false;
        st.peer = Some(server_weak);
        st.peer_shut_wr = false;
        st.peer_closed = false;
    }

    Ok(0)
}

pub(super) fn sys_vsock_accept(
    resolved: &ResolvedVsockFd,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    if !resolved.rights.allows(cap::CapRights::ACCEPT) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_accept(&resolved.ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let accepted = loop {
        // Snapshot WaitQueue wake epoch BEFORE inspecting accept_queue so no
        // concurrent `connect` wakeup can be missed before parking in `wait_since`.
        let epoch = resolved.endpoint.wait_q.wake_epoch();
        {
            let mut st = resolved.endpoint.state.lock();
            if !st.listening {
                return Err(SyscallError::EINVAL);
            }
            if let Some(ep) = st.accept_queue.pop_front() {
                break ep;
            }
        }
        if resolved.nonblock {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        match resolved.endpoint.wait_q.wait_since(epoch, None) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::Closed => return Err(SyscallError::EINVAL),
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    };

    if !addr.is_null() && !addrlen.is_null() {
        let peer_vm = {
            let st = accepted.state.lock();
            SockAddrVm {
                family: AF_VSOCK,
                port: st.peer_port,
                cid: st.peer_cid,
            }
        };
        let mut len_raw = [0u8; 4];
        crate::usercopy::copy_from_user_safe(&mut len_raw, addrlen as *const u8)
            .map_err(|_| SyscallError::EFAULT)?;
        let avail = u32::from_le_bytes(len_raw) as usize;
        let encoded = peer_vm.encode();
        let copy_n = avail.min(encoded.len());
        if copy_n > 0 {
            crate::usercopy::copy_to_user_safe(addr, &encoded[..copy_n])
                .map_err(|_| SyscallError::EFAULT)?;
        }
        crate::usercopy::copy_to_user_safe(
            addrlen as *mut u8,
            &(SOCKADDR_VM_LEN as u32).to_le_bytes(),
        )
        .map_err(|_| SyscallError::EFAULT)?;
    }

    let nonblock = (accept_flags & SOCK_NONBLOCK) != 0;
    let cloexec = (accept_flags & SOCK_CLOEXEC) != 0;
    // Derive accepted child capability rights strictly from the listener's rights
    // (preventing privilege amplification from a restricted listening socket).
    let child_rights =
        resolved.rights & (cap::CapRights::READ | cap::CapRights::WRITE | cap::CapRights::CONNECT);
    publish_vsock_fd(accepted, child_rights, nonblock, cloexec, false)
}

const VSOCK_MSG_PEEK: u32 = 0x0002;
const VSOCK_MSG_DONTWAIT: u32 = 0x0040;
const VSOCK_MSG_NOSIGNAL: u32 = 0x4000;

fn vsock_send_inner(
    endpoint: &Arc<VsockEndpoint>,
    data: &[u8],
    nonblock: bool,
) -> Result<usize, SyscallError> {
    if data.is_empty() {
        return Ok(0);
    }
    let (hdr, payload, peer_opt, is_remote) = loop {
        let epoch = endpoint.wait_q.wake_epoch();
        let attempt = {
            let mut st = endpoint.state.lock();
            if st.shut_wr || st.peer_closed {
                return Err(SyscallError::EPIPE);
            }
            let is_remote = st.remote_transport;
            let peer_opt = if is_remote {
                None
            } else {
                let peer_weak = st.peer.as_ref().ok_or(SyscallError::ENOTCONN)?;
                let Some(peer) = peer_weak.upgrade() else {
                    st.peer_closed = true;
                    return Err(SyscallError::EPIPE);
                };
                Some(peer)
            };
            let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
            if conn.state != VsockConnState::Connected {
                return Err(SyscallError::EPIPE);
            }
            match conn.build_send_packet(data) {
                Ok((hdr, payload)) => Some((hdr, payload, peer_opt, is_remote)),
                Err(()) => None,
            }
        };
        if let Some(pkt) = attempt {
            break pkt;
        }
        if nonblock {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        match endpoint.wait_q.wait_since(epoch, None) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::Closed => return Err(SyscallError::EPIPE),
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    };
    let n = payload.len();
    if is_remote {
        let transport = virtio_vsock::host_transport().ok_or(SyscallError::ENETUNREACH)?;
        transport
            .send_packet(&hdr, &payload)
            .map_err(|_| SyscallError::EPIPE)?;
        return Ok(n);
    }
    if let Some(peer) = peer_opt {
        {
            let mut p = peer.state.lock();
            if let Some(pconn) = p.conn.as_mut() {
                pconn
                    .on_rx_packet(&hdr, &payload)
                    .map_err(|_| SyscallError::EAGAIN)?;
            }
        }
        peer.notify_waiters();
    }
    Ok(n)
}

fn vsock_recv_inner(
    endpoint: &Arc<VsockEndpoint>,
    buf: &mut [u8],
    nonblock: bool,
    peek: bool,
) -> Result<usize, SyscallError> {
    if buf.is_empty() {
        return Ok(0);
    }
    loop {
        // Snapshot WaitQueue wake epoch BEFORE inspecting rx_queue so a concurrent
        // sender or peer-close cannot race and lose the wakeup before `wait_since`.
        let epoch = endpoint.wait_q.wake_epoch();
        let outcome = {
            let mut st = endpoint.state.lock();
            if st.shut_rd {
                return Ok(0);
            }
            let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
            let n = if peek {
                conn.peek_rx(buf)
            } else {
                conn.read_rx(buf)
            };
            if n > 0 {
                if peek {
                    return Ok(n);
                }
                let credit_hdr = VirtioVsockHdr {
                    src_cid: conn.local_cid,
                    dst_cid: conn.peer_cid,
                    src_port: conn.local_port,
                    dst_port: conn.peer_port,
                    len: 0,
                    sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                    op: drivers::virtio_vsock::VIRTIO_VSOCK_OP_CREDIT_UPDATE,
                    flags: 0,
                    buf_alloc: conn.rx_buf_alloc,
                    fwd_cnt: conn.rx_fwd_cnt,
                };
                let peer = st.peer.as_ref().and_then(|w| w.upgrade());
                let is_remote = st.remote_transport;
                Some((n, peer, is_remote, credit_hdr))
            } else if conn.state == VsockConnState::Closed
                || st.peer_shut_wr
                || st.peer_closed
                || (!st.remote_transport && st.peer.as_ref().is_some_and(|w| w.upgrade().is_none()))
            {
                return Ok(0);
            } else {
                None
            }
        };
        if let Some((n, peer, is_remote, credit_hdr)) = outcome {
            if is_remote {
                if let Some(transport) = virtio_vsock::host_transport() {
                    let _ = transport.send_packet(&credit_hdr, &[]);
                }
            } else if let Some(peer) = peer {
                {
                    let mut p = peer.state.lock();
                    if let Some(pconn) = p.conn.as_mut() {
                        let _ = pconn.on_rx_packet(&credit_hdr, &[]);
                    }
                }
                // Wake any peer writer blocked waiting on RX credit.
                peer.notify_waiters();
            }
            return Ok(n);
        }
        if nonblock {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        match endpoint.wait_q.wait_since(epoch, None) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::Closed => return Ok(0),
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    }
}

pub(super) fn sys_vsock_sendto(
    resolved: &ResolvedVsockFd,
    buf_ptr: *const u8,
    len: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !(VSOCK_MSG_DONTWAIT | VSOCK_MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if !resolved.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_send(&resolved.ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    if len == 0 {
        return Ok(0);
    }
    if buf_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clamped = len.min(64 * 1024);
    let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, clamped)
        .map_err(|_| SyscallError::ENOMEM)?;
    crate::usercopy::copy_from_user_safe(kbuf.as_mut_slice(), buf_ptr)
        .map_err(|_| SyscallError::EFAULT)?;
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    vsock_send_inner(&resolved.endpoint, kbuf.as_slice(), eff_nonblock)
}

pub(super) fn sys_vsock_recvfrom(
    resolved: &ResolvedVsockFd,
    buf_ptr: *mut u8,
    len: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !(VSOCK_MSG_PEEK | VSOCK_MSG_DONTWAIT)) != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if !resolved.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_recv(&resolved.ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    if len == 0 {
        return Ok(0);
    }
    if buf_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clamped = len.min(64 * 1024);
    let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, clamped)
        .map_err(|_| SyscallError::ENOMEM)?;
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    let peek = (flags & VSOCK_MSG_PEEK) != 0;
    let n = vsock_recv_inner(&resolved.endpoint, kbuf.as_mut_slice(), eff_nonblock, peek)?;
    if n > 0 {
        crate::usercopy::copy_to_user_safe(buf_ptr, &kbuf.as_slice()[..n])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(n)
}

pub(super) fn sys_vsock_getsockname(
    resolved: &ResolvedVsockFd,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = resolved.endpoint.state.lock();
        SockAddrVm {
            family: AF_VSOCK,
            port: st.local_port,
            cid: st.local_cid,
        }
    };
    let mut len_raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut len_raw, addrlen as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let avail = u32::from_le_bytes(len_raw) as usize;
    let enc = svm.encode();
    let n = avail.min(enc.len());
    if n > 0 {
        crate::usercopy::copy_to_user_safe(addr, &enc[..n]).map_err(|_| SyscallError::EFAULT)?;
    }
    crate::usercopy::copy_to_user_safe(addrlen as *mut u8, &(SOCKADDR_VM_LEN as u32).to_le_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_vsock_getpeername(
    resolved: &ResolvedVsockFd,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = resolved.endpoint.state.lock();
        if !st.is_connected() {
            return Err(SyscallError::ENOTCONN);
        }
        SockAddrVm {
            family: AF_VSOCK,
            port: st.peer_port,
            cid: st.peer_cid,
        }
    };
    let mut len_raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut len_raw, addrlen as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let avail = u32::from_le_bytes(len_raw) as usize;
    let enc = svm.encode();
    let n = avail.min(enc.len());
    if n > 0 {
        crate::usercopy::copy_to_user_safe(addr, &enc[..n]).map_err(|_| SyscallError::EFAULT)?;
    }
    crate::usercopy::copy_to_user_safe(addrlen as *mut u8, &(SOCKADDR_VM_LEN as u32).to_le_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_vsock_shutdown(resolved: &ResolvedVsockFd, how: i32) -> SyscallResult {
    if !(0..=2).contains(&how) {
        return Err(SyscallError::EINVAL);
    }
    if (how == 0 || how == 2) && !resolved.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    if (how == 1 || how == 2) && !resolved.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_shutdown(&resolved.ctx, &lsm_ctx, how).map_err(lsm_error_to_syscall)?;

    let (peer, remote_shut_hdr) = {
        let mut st = resolved.endpoint.state.lock();
        if how == 0 || how == 2 {
            st.shut_rd = true;
        }
        if how == 1 || how == 2 {
            st.shut_wr = true;
        }
        let remote_hdr = if st.remote_transport {
            let flags = match how {
                0 => 0x01, // VIRTIO_VSOCK_SHUTDOWN_RCV
                1 => 0x02, // VIRTIO_VSOCK_SHUTDOWN_SEND
                _ => 0x03, // both
            };
            Some(VirtioVsockHdr {
                src_cid: st.local_cid as u64,
                dst_cid: st.peer_cid as u64,
                src_port: st.local_port,
                dst_port: st.peer_port,
                len: 0,
                sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                op: VIRTIO_VSOCK_OP_SHUTDOWN,
                flags,
                buf_alloc: 0,
                fwd_cnt: 0,
            })
        } else {
            None
        };
        (st.peer.as_ref().and_then(|w| w.upgrade()), remote_hdr)
    };
    if how == 0 || how == 2 {
        resolved.endpoint.notify_waiters();
    }
    if let Some(hdr) = remote_shut_hdr {
        if let Some(transport) = virtio_vsock::host_transport() {
            let _ = transport.send_packet(&hdr, &[]);
        }
    } else if let Some(p) = peer {
        if how == 1 {
            // Half-close (SHUT_WR): deliver EOF to peer reader while keeping reverse
            // write direction open so peer can still send its reply.
            notify_peer_shut_wr(&p);
        } else if how == 2 {
            // Full duplex shutdown (SHUT_RDWR): close both directions.
            notify_peer_closed(&p);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sockaddr_vm_codec_roundtrip() {
        let addr = SockAddrVm {
            family: AF_VSOCK,
            port: 12345,
            cid: 3,
        };
        let enc = addr.encode();
        assert_eq!(SockAddrVm::decode(&enc), Ok(addr));

        // Verify Weak peer wiring leaves zero reference cycles, SHUT_WR preserves reverse
        // direction, and full close propagates EOF.
        let ns = cap::NamespaceId::new(1);
        let ep_a = VsockEndpoint::try_new(ns, VsockSocketState::new()).expect("ep_a");
        let ep_b = VsockEndpoint::try_new(ns, VsockSocketState::new()).expect("ep_b");
        let weak_a = Arc::downgrade(&ep_a);
        let weak_b = Arc::downgrade(&ep_b);
        ep_a.state.lock().peer = Some(Arc::downgrade(&ep_b));
        ep_b.state.lock().peer = Some(Arc::downgrade(&ep_a));
        let file_a = VsockSocketFile::new(cap::CapId(1), ep_a, true);
        let file_b = VsockSocketFile::new(cap::CapId(2), ep_b, true);

        // Half-close: peer sees peer_shut_wr without peer_closed so reverse writes stay open.
        notify_peer_shut_wr(&file_b.endpoint);
        assert!(file_b.endpoint.state.lock().peer_shut_wr);
        assert!(!file_b.endpoint.state.lock().peer_closed);

        drop(file_a);
        assert!(
            weak_a.upgrade().is_none(),
            "ep_a must drop with zero cycles"
        );
        assert!(
            file_b.endpoint.state.lock().peer_closed,
            "peer close must propagate EOF"
        );
        drop(file_b);
        assert!(
            weak_b.upgrade().is_none(),
            "ep_b must drop with zero cycles"
        );
    }
}
