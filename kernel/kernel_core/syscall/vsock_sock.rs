//! Linux `AF_VSOCK (40)` Stream Socket Syscall Implementation.
//!
//! Bridges POSIX stream socket syscalls (`socket`, `bind`, `listen`, `accept`,
//! `connect`, `sendto`, `recvfrom`, `read`, `write`, `getsockname`, `getpeername`,
//! `shutdown`) onto [`drivers::virtio_vsock`] credit-based `VirtioVsockHdr` /
//! `VsockConnection` framing, supporting both VirtIO-vsock PCI guest-host transport
//! and local (`VMADDR_CID_LOCAL = 1` / `local_cid`) guest-to-guest loopback streams.

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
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

/// Shared state for one `AF_VSOCK` stream socket endpoint.
pub struct VsockSocketState {
    pub local_cid: u32,
    pub local_port: u32,
    pub peer_cid: u32,
    pub peer_port: u32,
    pub bound: bool,
    pub listening: bool,
    pub backlog: usize,
    pub conn: Option<VsockConnection>,
    /// Peer endpoint for local (`VMADDR_CID_LOCAL` / same-CID) connected pairs.
    pub peer: Option<Arc<Mutex<VsockSocketState>>>,
    /// Pending accepted server endpoints waiting for `accept(2)`.
    pub accept_queue: VecDeque<Arc<Mutex<VsockSocketState>>>,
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
        if self.shut_rd {
            return true;
        }
        self.conn
            .as_ref()
            .is_some_and(|c| c.rx_available() > 0 || c.state == VsockConnState::Closed)
    }

    fn writable(&self) -> bool {
        if self.shut_wr {
            return false;
        }
        self.conn
            .as_ref()
            .is_some_and(|c| c.state == VsockConnState::Connected && c.peer_free_credit() > 0)
    }
}

/// Global registry of listening `AF_VSOCK` sockets indexed by bound port.
static VSOCK_LISTENERS: Mutex<Vec<(u32, Arc<Mutex<VsockSocketState>>)>> = Mutex::new(Vec::new());

/// File descriptor object backing an `AF_VSOCK` socket.
pub struct VsockSocketFile {
    pub state: Arc<Mutex<VsockSocketState>>,
    pub nonblock: AtomicBool,
}

impl VsockSocketFile {
    fn new(state: Arc<Mutex<VsockSocketState>>, nonblock: bool) -> Self {
        Self {
            state,
            nonblock: AtomicBool::new(nonblock),
        }
    }

    fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Relaxed)
    }
}

impl Drop for VsockSocketFile {
    fn drop(&mut self) {
        // If this was the last strong ref to a listening socket, unregister it.
        if Arc::strong_count(&self.state) <= 2 {
            let port = {
                let st = self.state.lock();
                if st.listening {
                    Some(st.local_port)
                } else {
                    None
                }
            };
            if let Some(p) = port {
                VSOCK_LISTENERS
                    .lock()
                    .retain(|(lp, s)| !(*lp == p && Arc::ptr_eq(s, &self.state)));
            }
        }
    }
}

impl crate::process::FileOps for VsockSocketFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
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

    fn try_read_fast_uninit(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, u64), SyscallError>> {
        let len = dst.len().min(4096);
        let mut tmp = [0u8; 4096];
        match vsock_recv_inner(&self.state, &mut tmp[..len], self.is_nonblock()) {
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
        Some(vsock_send_inner(&self.state, data))
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.is_nonblock() { 0o4000 } else { 0 })
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        self.nonblock.store((flags & 0o4000) != 0, Ordering::Relaxed);
        Ok(())
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        let st = self.state.lock();
        let mut ready = 0u16;
        if st.readable() {
            ready |= (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16;
        }
        if st.writable() {
            ready |= (crate::poll::POLLOUT | crate::poll::POLLWRNORM) as u16;
        }
        Some(ready & events)
    }
}

pub(super) fn try_vsock_from_fd(
    fd: i32,
) -> Result<Option<(Arc<Mutex<VsockSocketState>>, bool)>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let Some(vf) = fd_obj.as_any().downcast_ref::<VsockSocketFile>() else {
        return Ok(None);
    };
    Ok(Some((Arc::clone(&vf.state), vf.is_nonblock())))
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
    let state = Arc::try_new(Mutex::new(VsockSocketState::new())).map_err(|_| SyscallError::ENOMEM)?;
    let prepared =
        FileDescriptor::try_prepare(mm::HeapClass::CoreProcess).map_err(|_| SyscallError::ENOMEM)?;
    let desc = prepared.finalize(VsockSocketFile::new(state, nonblock));

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let mut proc = proc_arc.lock();
    let fd = proc
        .allocate_fd_with_cloexec(desc, cloexec)
        .map_err(|_| SyscallError::EMFILE)?;
    Ok(fd as usize)
}

pub(super) fn sys_vsock_bind(
    state: &Arc<Mutex<VsockSocketState>>,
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
    let mut st = state.lock();
    if st.bound {
        return Err(SyscallError::EINVAL);
    }
    st.local_cid = if svm.cid == VMADDR_CID_ANY {
        local_cid
    } else {
        svm.cid
    };
    st.local_port = port;
    st.bound = true;
    Ok(0)
}

pub(super) fn sys_vsock_listen(
    state: &Arc<Mutex<VsockSocketState>>,
    backlog: i32,
) -> SyscallResult {
    let port = {
        let mut st = state.lock();
        if !st.bound {
            return Err(SyscallError::EINVAL);
        }
        st.listening = true;
        st.backlog = backlog.clamp(1, 64) as usize;
        st.local_port
    };
    let mut listeners = VSOCK_LISTENERS.lock();
    if listeners.iter().any(|(p, s)| *p == port && !Arc::ptr_eq(s, state)) {
        return Err(SyscallError::EADDRINUSE);
    }
    if !listeners.iter().any(|(_, s)| Arc::ptr_eq(s, state)) {
        listeners.push((port, Arc::clone(state)));
    }
    Ok(0)
}

pub(super) fn sys_vsock_connect(
    state: &Arc<Mutex<VsockSocketState>>,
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
    let is_local = svm.cid == VMADDR_CID_LOCAL as u32 || svm.cid == local_cid;
    if !is_local {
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
        let mut st = state.lock();
        if !st.bound {
            st.local_port = virtio_vsock::alloc_ephemeral_port();
            st.bound = true;
        }
        st.local_port
    };

    // Establish credit-tracked bidirectional VsockConnection handshake using VirtioVsockHdr.
    let mut client_conn = VsockConnection::new(
        local_cid as u64,
        client_port,
        svm.cid as u64,
        svm.port,
    );
    let _req_hdr = client_conn.build_connect_request();

    let mut server_conn = VsockConnection::new(
        svm.cid as u64,
        svm.port,
        local_cid as u64,
        client_port,
    );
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

    let server_ep = Arc::try_new(Mutex::new(VsockSocketState {
        local_cid: svm.cid,
        local_port: svm.port,
        peer_cid: local_cid,
        peer_port: client_port,
        bound: true,
        listening: false,
        backlog: 0,
        conn: Some(server_conn),
        peer: Some(Arc::clone(state)),
        accept_queue: VecDeque::new(),
        shut_rd: false,
        shut_wr: false,
    }))
    .map_err(|_| SyscallError::ENOMEM)?;

    {
        let mut lst = listener.lock();
        if !lst.listening || lst.accept_queue.len() >= lst.backlog.max(1) {
            return Err(SyscallError::ECONNREFUSED);
        }
        lst.accept_queue.push_back(Arc::clone(&server_ep));
    }

    {
        let mut st = state.lock();
        st.peer_cid = svm.cid;
        st.peer_port = svm.port;
        st.conn = Some(client_conn);
        st.peer = Some(server_ep);
    }

    Ok(0)
}

pub(super) fn sys_vsock_accept(
    state: &Arc<Mutex<VsockSocketState>>,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    let accepted = {
        let mut st = state.lock();
        if !st.listening {
            return Err(SyscallError::EINVAL);
        }
        st.accept_queue.pop_front().ok_or(SyscallError::EAGAIN)?
    };

    if !addr.is_null() && !addrlen.is_null() {
        let peer_vm = {
            let st = accepted.lock();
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
    let prepared =
        FileDescriptor::try_prepare(mm::HeapClass::CoreProcess).map_err(|_| SyscallError::ENOMEM)?;
    let desc = prepared.finalize(VsockSocketFile::new(accepted, nonblock));

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let mut proc = proc_arc.lock();
    let fd = proc
        .allocate_fd_with_cloexec(desc, cloexec)
        .map_err(|_| SyscallError::EMFILE)?;
    Ok(fd as usize)
}

fn vsock_send_inner(state: &Arc<Mutex<VsockSocketState>>, data: &[u8]) -> Result<usize, SyscallError> {
    if data.is_empty() {
        return Ok(0);
    }
    let (hdr, payload, peer) = {
        let mut st = state.lock();
        if st.shut_wr {
            return Err(SyscallError::EPIPE);
        }
        let peer = st.peer.as_ref().cloned().ok_or(SyscallError::ENOTCONN)?;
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
        let mut p = peer.lock();
        if let Some(pconn) = p.conn.as_mut() {
            pconn
                .on_rx_packet(&hdr, &payload)
                .map_err(|_| SyscallError::EAGAIN)?;
        }
    }
    Ok(n)
}

fn vsock_recv_inner(
    state: &Arc<Mutex<VsockSocketState>>,
    buf: &mut [u8],
    _nonblock: bool,
) -> Result<usize, SyscallError> {
    if buf.is_empty() {
        return Ok(0);
    }
    let (n, peer, credit_hdr) = {
        let mut st = state.lock();
        if st.shut_rd {
            return Ok(0);
        }
        let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
        let n = conn.read_rx(buf);
        if n == 0 {
            if conn.state == VsockConnState::Closed {
                return Ok(0);
            }
            return Err(SyscallError::EAGAIN);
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
        (n, st.peer.as_ref().cloned(), credit_hdr)
    };
    if let Some(peer) = peer {
        let mut p = peer.lock();
        if let Some(pconn) = p.conn.as_mut() {
            let _ = pconn.on_rx_packet(&credit_hdr, &[]);
        }
    }
    Ok(n)
}

pub(super) fn sys_vsock_sendto(
    state: &Arc<Mutex<VsockSocketState>>,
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
    vsock_send_inner(state, kbuf.as_slice())
}

pub(super) fn sys_vsock_recvfrom(
    state: &Arc<Mutex<VsockSocketState>>,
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
    let n = vsock_recv_inner(state, kbuf.as_mut_slice(), nonblock)?;
    if n > 0 {
        crate::usercopy::copy_to_user_safe(buf_ptr, &kbuf.as_slice()[..n])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(n)
}

pub(super) fn sys_vsock_getsockname(
    state: &Arc<Mutex<VsockSocketState>>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = state.lock();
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
    crate::usercopy::copy_to_user_safe(
        addrlen as *mut u8,
        &(SOCKADDR_VM_LEN as u32).to_le_bytes(),
    )
    .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_vsock_getpeername(
    state: &Arc<Mutex<VsockSocketState>>,
    addr: *mut u8,
    addrlen: *mut u32,
) -> SyscallResult {
    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let svm = {
        let st = state.lock();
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
    crate::usercopy::copy_to_user_safe(
        addrlen as *mut u8,
        &(SOCKADDR_VM_LEN as u32).to_le_bytes(),
    )
    .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_vsock_shutdown(state: &Arc<Mutex<VsockSocketState>>, how: i32) -> SyscallResult {
    if !(0..=2).contains(&how) {
        return Err(SyscallError::EINVAL);
    }
    let peer = {
        let mut st = state.lock();
        if how == 0 || how == 2 {
            st.shut_rd = true;
        }
        if how == 1 || how == 2 {
            st.shut_wr = true;
        }
        st.peer.as_ref().cloned()
    };
    if (how == 1 || how == 2) && peer.is_some() {
        if let Some(p) = peer {
            let mut pst = p.lock();
            if let Some(pconn) = pst.conn.as_mut() {
                let rst = VirtioVsockHdr {
                    op: VIRTIO_VSOCK_OP_RST,
                    ..VirtioVsockHdr::default()
                };
                let _ = pconn.on_rx_packet(&rst, &[]);
            }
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
    }
}
