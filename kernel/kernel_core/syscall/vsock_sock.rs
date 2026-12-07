//! Linux `AF_VSOCK (40)` Stream Socket Syscall Implementation.
//!
//! Bridges POSIX stream socket syscalls (`socket`, `bind`, `listen`, `accept`,
//! `connect`, `sendto`, `recvfrom`, `read`, `write`, `getsockname`, `getpeername`,
//! `shutdown`) onto [`drivers::virtio_vsock`] credit-based `VirtioVsockHdr` /
//! `VsockConnection` framing, with:
//! - LSM socket security hooks (`hook_net_socket`, `hook_net_bind`,
//!   `hook_net_listen`, `hook_net_connect`) and mediated capability FD publication;
//! - Acyclic `Weak<VsockEndpoint>` peer links with explicit peer-close EOF wakeup
//!   so closing one end delivers EOF (`0`) and closing both leaks zero memory;
//! - Blocking `WaitQueue` semantics for `accept(2)` and `recvfrom(2)`/`read(2)`
//!   with signal interruption (`EINTR`) and `O_NONBLOCK` / `MSG_DONTWAIT` support;
//! - Honest non-local CID routing: returns `ENETUNREACH` when no live VirtIO-vsock
//!   host transport is attached.

use alloc::collections::VecDeque;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

use drivers::virtio_vsock::{
    self, VirtioVsockHdr, VsockConnState, VsockConnection, AF_VSOCK, VIRTIO_VSOCK_OP_RESPONSE,
    VIRTIO_VSOCK_OP_RST, VIRTIO_VSOCK_TYPE_STREAM, VMADDR_CID_LOCAL,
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
    /// Weak peer link for local (`VMADDR_CID_LOCAL` / same-CID) connected pairs
    /// so connected endpoints never form an `Arc` reference cycle.
    pub peer: Option<Weak<VsockEndpoint>>,
    /// Pending accepted server endpoints waiting for `accept(2)`.
    pub accept_queue: VecDeque<Arc<VsockEndpoint>>,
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
            peer: None,
            accept_queue: VecDeque::new(),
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
        if self.shut_rd || self.peer_closed {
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
    pub state: Mutex<VsockSocketState>,
    pub wait_q: net::WaitQueue,
    pub notify_seq: AtomicU64,
    pub open_handles: AtomicUsize,
}

impl VsockEndpoint {
    fn try_new(state: VsockSocketState) -> Result<Arc<Self>, SyscallError> {
        let id = alloc_vsock_id()?;
        Arc::try_new(Self {
            id,
            state: Mutex::new(state),
            wait_q: net::WaitQueue::new(mm::HeapClass::SocketObject),
            notify_seq: AtomicU64::new(0),
            open_handles: AtomicUsize::new(0),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    fn notify_waiters(&self) {
        // lint-fetch-add: allow (monotonic wake sequence counter)
        self.notify_seq.fetch_add(1, Ordering::SeqCst);
        if self.wait_q.has_waiters() {
            self.wait_q.wake_all();
        }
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

/// Global registry of listening `AF_VSOCK` sockets indexed by bound port.
static VSOCK_LISTENERS: Mutex<Vec<(u32, Arc<VsockEndpoint>)>> = Mutex::new(Vec::new());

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

    fn is_nonblock(&self) -> bool {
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
        let (listening_port, peer_strong, queued_accepts) = {
            let mut st = self.endpoint.state.lock();
            let port = if st.listening {
                st.listening = false;
                Some(st.local_port)
            } else {
                None
            };
            let peer = st.peer.take().and_then(|w| w.upgrade());
            if let Some(conn) = st.conn.as_mut() {
                conn.state = VsockConnState::Closed;
            }
            let queued = core::mem::take(&mut st.accept_queue);
            (port, peer, queued)
        };
        if let Some(p) = listening_port {
            VSOCK_LISTENERS
                .lock()
                .retain(|(lp, s)| !(*lp == p && Arc::ptr_eq(s, &self.endpoint)));
        }
        // Any unaccepted server endpoints still in the accept queue must notify their
        // already-connected clients before being dropped.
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
        // lint-fetch-add: allow (monotonic wake sequence counter)
        self.endpoint.notify_seq.fetch_add(1, Ordering::SeqCst);
        self.endpoint.wait_q.close();
    }
}

fn notify_peer_closed(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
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

    fn try_read_fast_uninit(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        let len = dst.len().min(4096);
        let mut tmp = [0u8; 4096];
        match vsock_recv_inner(&self.endpoint, &mut tmp[..len], self.is_nonblock()) {
            Ok(n) => {
                for (slot, &b) in dst[..n].iter_mut().zip(&tmp[..n]) {
                    slot.write(b);
                }
                Some(Ok((n, 0)))
            }
            Err(e) => Some(Err(e)),
        }
    }

    fn try_write_fast(&self, data: &[u8]) -> Option<Result<usize, SyscallError>> {
        Some(vsock_send_inner(&self.endpoint, data))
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
        vsock_default_rights(),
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

pub(super) fn try_vsock_from_fd(
    fd: i32,
) -> Result<Option<(Arc<VsockEndpoint>, bool)>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let Some(vf) = fd_obj.as_any().downcast_ref::<VsockSocketFile>() else {
        return Ok(None);
    };
    Ok(Some((Arc::clone(&vf.endpoint), vf.is_nonblock())))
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
    let endpoint = VsockEndpoint::try_new(VsockSocketState::new())?;
    publish_vsock_fd(endpoint, nonblock, cloexec, true)
}

pub(super) fn sys_vsock_bind(
    endpoint: &Arc<VsockEndpoint>,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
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
    let bind_cid = if svm.cid == VMADDR_CID_ANY {
        local_cid
    } else {
        svm.cid
    };

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
    let mut lsm_ctx = endpoint.lsm_ctx(None);
    lsm_ctx.local = bind_cid as u64;
    lsm_ctx.local_port = port as u16;
    lsm::hook_net_bind(&proc_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let mut st = endpoint.state.lock();
    if st.bound {
        return Err(SyscallError::EINVAL);
    }
    st.local_cid = bind_cid;
    st.local_port = port;
    st.bound = true;
    Ok(0)
}

pub(super) fn sys_vsock_listen(endpoint: &Arc<VsockEndpoint>, backlog: i32) -> SyscallResult {
    let eff_backlog = backlog.clamp(1, 64) as usize;
    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
    let lsm_ctx = endpoint.lsm_ctx(None);
    lsm::hook_net_listen(&proc_ctx, &lsm_ctx, eff_backlog as u32).map_err(lsm_error_to_syscall)?;

    let port = {
        let mut st = endpoint.state.lock();
        if !st.bound {
            return Err(SyscallError::EINVAL);
        }
        st.listening = true;
        st.backlog = eff_backlog;
        st.local_port
    };
    let mut listeners = VSOCK_LISTENERS.lock();
    if listeners
        .iter()
        .any(|(p, s)| *p == port && !Arc::ptr_eq(s, endpoint))
    {
        return Err(SyscallError::EADDRINUSE);
    }
    if !listeners.iter().any(|(_, s)| Arc::ptr_eq(s, endpoint)) {
        listeners.push((port, Arc::clone(endpoint)));
    }
    Ok(0)
}

pub(super) fn sys_vsock_connect(
    endpoint: &Arc<VsockEndpoint>,
    addr: *const u8,
    addrlen: u32,
) -> SyscallResult {
    if addr.is_null() || (addrlen as usize) < SOCKADDR_VM_LEN {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; SOCKADDR_VM_LEN];
    crate::usercopy::copy_from_user_safe(&mut raw, addr).map_err(|_| SyscallError::EFAULT)?;
    let svm = SockAddrVm::decode(&raw)?;

    let proc_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
    let mut lsm_ctx = endpoint.lsm_ctx(None);
    lsm_ctx.remote = svm.cid as u64;
    lsm_ctx.remote_port = svm.port as u16;
    lsm::hook_net_connect(&proc_ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let local_cid = virtio_vsock::local_cid() as u32;
    let is_local = svm.cid == VMADDR_CID_LOCAL as u32 || svm.cid == local_cid;
    if !is_local {
        // Non-local / host CID connection requires a live VirtIO-vsock PCI transport.
        let Some(transport) = virtio_vsock::host_transport() else {
            return Err(SyscallError::ENETUNREACH);
        };
        let client_port = {
            let mut st = endpoint.state.lock();
            if !st.bound {
                st.local_port = virtio_vsock::alloc_ephemeral_port();
                st.bound = true;
            }
            st.local_port
        };
        let client_conn =
            VsockConnection::new(local_cid as u64, client_port, svm.cid as u64, svm.port);
        let req_hdr = client_conn.build_connect_request();
        transport
            .send_packet(&req_hdr, &[])
            .map_err(|_| SyscallError::ENETUNREACH)?;
        // Without an asynchronous RX response path installed on the transport,
        // we cannot claim Connected state until the host replies.
        return Err(SyscallError::ECONNREFUSED);
    }

    let listener = {
        let listeners = VSOCK_LISTENERS.lock();
        listeners
            .iter()
            .find(|(p, _)| *p == svm.port)
            .map(|(_, s)| Arc::clone(s))
    }
    .ok_or(SyscallError::ECONNREFUSED)?;

    let client_port = {
        let mut st = endpoint.state.lock();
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
    let server_ep = VsockEndpoint::try_new(VsockSocketState {
        local_cid: svm.cid,
        local_port: svm.port,
        peer_cid: local_cid,
        peer_port: client_port,
        bound: true,
        listening: false,
        backlog: 0,
        conn: Some(server_conn),
        peer: Some(Arc::downgrade(endpoint)),
        accept_queue: VecDeque::new(),
        peer_closed: false,
        shut_rd: false,
        shut_wr: false,
    })?;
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
        let mut st = endpoint.state.lock();
        st.peer_cid = svm.cid;
        st.peer_port = svm.port;
        st.conn = Some(client_conn);
        st.peer = Some(server_weak);
        st.peer_closed = false;
    }

    Ok(0)
}

pub(super) fn sys_vsock_accept(
    endpoint: &Arc<VsockEndpoint>,
    listener_nonblock: bool,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    let accepted = loop {
        let seq = endpoint.notify_seq.load(Ordering::SeqCst);
        {
            let mut st = endpoint.state.lock();
            if !st.listening {
                return Err(SyscallError::EINVAL);
            }
            if let Some(ep) = st.accept_queue.pop_front() {
                break ep;
            }
        }
        if listener_nonblock {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        if endpoint.notify_seq.load(Ordering::SeqCst) != seq {
            continue;
        }
        match endpoint.wait_q.wait_with_timeout(None) {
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
    publish_vsock_fd(accepted, nonblock, cloexec, false)
}

fn vsock_send_inner(endpoint: &Arc<VsockEndpoint>, data: &[u8]) -> Result<usize, SyscallError> {
    if data.is_empty() {
        return Ok(0);
    }
    let (hdr, payload, peer) = {
        let mut st = endpoint.state.lock();
        if st.shut_wr || st.peer_closed {
            return Err(SyscallError::EPIPE);
        }
        let peer_weak = st.peer.as_ref().ok_or(SyscallError::ENOTCONN)?;
        let Some(peer) = peer_weak.upgrade() else {
            st.peer_closed = true;
            return Err(SyscallError::EPIPE);
        };
        let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
        if conn.state != VsockConnState::Connected {
            return Err(SyscallError::EPIPE);
        }
        let (hdr, payload) = conn
            .build_send_packet(data)
            .map_err(|_| SyscallError::EAGAIN)?;
        (hdr, payload, peer)
    };
    let n = payload.len();
    {
        let mut p = peer.state.lock();
        if let Some(pconn) = p.conn.as_mut() {
            pconn
                .on_rx_packet(&hdr, &payload)
                .map_err(|_| SyscallError::EAGAIN)?;
        }
    }
    peer.notify_waiters();
    Ok(n)
}

fn vsock_recv_inner(
    endpoint: &Arc<VsockEndpoint>,
    buf: &mut [u8],
    nonblock: bool,
) -> Result<usize, SyscallError> {
    if buf.is_empty() {
        return Ok(0);
    }
    loop {
        let seq = endpoint.notify_seq.load(Ordering::SeqCst);
        let outcome = {
            let mut st = endpoint.state.lock();
            if st.shut_rd {
                return Ok(0);
            }
            let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
            let n = conn.read_rx(buf);
            if n > 0 {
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
                Some((n, peer, credit_hdr))
            } else if conn.state == VsockConnState::Closed
                || st.peer_closed
                || st.peer.as_ref().is_some_and(|w| w.upgrade().is_none())
            {
                return Ok(0);
            } else {
                None
            }
        };
        if let Some((n, peer, credit_hdr)) = outcome {
            if let Some(peer) = peer {
                let mut p = peer.state.lock();
                if let Some(pconn) = p.conn.as_mut() {
                    let _ = pconn.on_rx_packet(&credit_hdr, &[]);
                }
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
        if endpoint.notify_seq.load(Ordering::SeqCst) != seq {
            continue;
        }
        match endpoint.wait_q.wait_with_timeout(None) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::Closed => return Ok(0),
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    }
}

pub(super) fn sys_vsock_sendto(
    endpoint: &Arc<VsockEndpoint>,
    buf_ptr: *const u8,
    len: usize,
) -> SyscallResult {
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
    vsock_send_inner(endpoint, kbuf.as_slice())
}

pub(super) fn sys_vsock_recvfrom(
    endpoint: &Arc<VsockEndpoint>,
    buf_ptr: *mut u8,
    len: usize,
    nonblock: bool,
) -> SyscallResult {
    if len == 0 {
        return Ok(0);
    }
    if buf_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clamped = len.min(64 * 1024);
    let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, clamped)
        .map_err(|_| SyscallError::ENOMEM)?;
    let n = vsock_recv_inner(endpoint, kbuf.as_mut_slice(), nonblock)?;
    if n > 0 {
        crate::usercopy::copy_to_user_safe(buf_ptr, &kbuf.as_slice()[..n])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(n)
}

pub(super) fn sys_vsock_getsockname(
    endpoint: &Arc<VsockEndpoint>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = endpoint.state.lock();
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
    endpoint: &Arc<VsockEndpoint>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = endpoint.state.lock();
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

pub(super) fn sys_vsock_shutdown(endpoint: &Arc<VsockEndpoint>, how: i32) -> SyscallResult {
    if !(0..=2).contains(&how) {
        return Err(SyscallError::EINVAL);
    }
    let peer = {
        let mut st = endpoint.state.lock();
        if how == 0 || how == 2 {
            st.shut_rd = true;
        }
        if how == 1 || how == 2 {
            st.shut_wr = true;
        }
        st.peer.as_ref().and_then(|w| w.upgrade())
    };
    if how == 0 || how == 2 {
        endpoint.notify_waiters();
    }
    if (how == 1 || how == 2) && peer.is_some() {
        if let Some(p) = peer {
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

        // Verify Weak peer wiring leaves zero reference cycles and delivers peer EOF on drop.
        let ep_a = VsockEndpoint::try_new(VsockSocketState::new()).expect("ep_a");
        let ep_b = VsockEndpoint::try_new(VsockSocketState::new()).expect("ep_b");
        let weak_a = Arc::downgrade(&ep_a);
        let weak_b = Arc::downgrade(&ep_b);
        ep_a.state.lock().peer = Some(Arc::downgrade(&ep_b));
        ep_b.state.lock().peer = Some(Arc::downgrade(&ep_a));
        let file_a = VsockSocketFile::new(cap::CapId(1), ep_a, true);
        let file_b = VsockSocketFile::new(cap::CapId(2), ep_b, true);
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
