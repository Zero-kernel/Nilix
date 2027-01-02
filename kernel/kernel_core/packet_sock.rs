//! `AF_PACKET` (`SOCK_RAW` / `SOCK_DGRAM`) and `AF_INET` `SOCK_RAW` Socket State
//!
//! Manages kernel-side open socket objects for packet and IPv4 raw sockets,
//! mirroring [`crate::netlink::NetlinkSocketState`]:
//! - Pinned to the creator's `NetNamespace` (`sock_net(sk)`).
//! - Tracked in `PACKET_SOCK_TABLE` (`HeapClass::SocketObject`) with fallible
//!   admission before publication.
//! - Lock-free `status_flags` (`Arc<AtomicU32>`) so `fcntl(F_GETFL/F_SETFL)`
//!   and `is_nonblocking_fast()` never acquire `PACKET_SOCK_TABLE` under PCB locks.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedMap, HeapCharge, HeapClass};
use spin::RwLock;

use crate::net_namespace::NetNamespace;
use crate::poll::PollStatus;
use crate::process::FILE_STATUS_NONBLOCK;
use crate::syscall::SyscallError;
use crate::wait_key::{self, WaitKey};

/// Default `SO_RCVBUF` / `SO_SNDBUF` values reported by `getsockopt`.
pub const DEFAULT_PACKET_BUF_BYTES: u32 = 128 * 1024;
pub const MIN_PACKET_BUF_BYTES: u32 = 4096;
pub const MAX_PACKET_BUF_BYTES: u32 = 1024 * 1024;

/// Kernel object representing one live `AF_PACKET` or `AF_INET` `SOCK_RAW` socket.
pub struct PacketSocketState {
    pub id: u64,
    pub net_ns: Arc<NetNamespace>,
    pub domain: u32,
    pub sock_type: u32,
    pub protocol: u32,
    refcount: AtomicU32,
    // An in-flight recv may retain the allocation after the last FD closes.
    closed: AtomicBool,
    status_flags: Arc<AtomicU32>,
    opt_broadcast: AtomicBool,
    rcvbuf_bytes: AtomicU32,
    sndbuf_bytes: AtomicU32,
    rcvtimeo_us: AtomicU64,
    pub(crate) linger: net::socket::SocketLinger,
    _heap_charge: HeapCharge,
}

impl PacketSocketState {
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn close_once(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            net::packet_sock::close_packet_socket(self.id);
            crate::epoll::detach_watches_for_wait_key(WaitKey::PacketSocket(self.id));
            wait_key::notify_wait_key(WaitKey::PacketSocket(self.id));
        }
    }

    #[inline]
    pub fn increment_refcount(&self) -> bool {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                if c == 0 {
                    None
                } else {
                    c.checked_add(1)
                }
            })
            .is_ok()
    }

    #[inline]
    pub fn decrement_refcount(&self) -> u32 {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        prev.saturating_sub(1)
    }
    #[inline]
    pub fn net_ns_id(&self) -> cap::NamespaceId {
        self.net_ns.id()
    }

    #[inline]
    pub fn file_status_flags_arc(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.status_flags)
    }

    #[inline]
    pub fn is_nonblocking(&self) -> bool {
        (self.status_flags.load(Ordering::Acquire) & FILE_STATUS_NONBLOCK) != 0
    }

    #[inline]
    pub fn broadcast(&self) -> bool {
        self.opt_broadcast.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_broadcast(&self, enabled: bool) {
        self.opt_broadcast.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub fn rcvbuf(&self) -> u32 {
        self.rcvbuf_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_rcvbuf(&self, val: u32) {
        self.rcvbuf_bytes.store(
            val.clamp(MIN_PACKET_BUF_BYTES, MAX_PACKET_BUF_BYTES),
            Ordering::Release,
        );
    }

    #[inline]
    pub fn sndbuf(&self) -> u32 {
        self.sndbuf_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_sndbuf(&self, val: u32) {
        self.sndbuf_bytes.store(
            val.clamp(MIN_PACKET_BUF_BYTES, MAX_PACKET_BUF_BYTES),
            Ordering::Release,
        );
    }

    #[inline]
    pub fn rcvtimeo_us(&self) -> u64 {
        self.rcvtimeo_us.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_rcvtimeo_us(&self, us: u64) {
        self.rcvtimeo_us.store(us, Ordering::Release);
    }

    /// Build an `lsm::NetCtx` describing this socket for LSM mediation.
    pub fn lsm_ctx(&self, cap_id: Option<cap::CapId>) -> lsm::NetCtx {
        lsm::NetCtx {
            socket_id: self.id,
            proto: self.protocol as u16,
            local: 0,
            local_port: 0,
            remote: 0,
            remote_port: 0,
            cap: cap_id,
        }
    }

    /// Compute `poll`/`epoll` readiness for this packet/raw socket.
    pub fn poll_readiness(&self) -> PollStatus {
        PollStatus {
            readable: net::packet_sock::packet_socket_has_rx(self.id),
            writable: true,
            hup: false,
            err: false,
            rdhup: false,
        }
    }
}

impl Drop for PacketSocketState {
    fn drop(&mut self) {
        self.close_once();
    }
}

static PACKET_SOCK_TABLE: RwLock<AdmittedMap<u64, Arc<PacketSocketState>>> =
    RwLock::new(AdmittedMap::new(HeapClass::SocketObject));

/// Map `net::packet_sock::PacketSockError` to `SyscallError`.
pub fn map_packet_sock_err(err: net::packet_sock::PacketSockError) -> SyscallError {
    match err {
        net::packet_sock::PacketSockError::NotFound => SyscallError::EBADF,
        net::packet_sock::PacketSockError::NoDevice => SyscallError::ENODEV,
        net::packet_sock::PacketSockError::InvalidArg => SyscallError::EINVAL,
        net::packet_sock::PacketSockError::WouldBlock => SyscallError::EAGAIN,
        net::packet_sock::PacketSockError::TableFull
        | net::packet_sock::PacketSockError::NoMemory => SyscallError::ENOMEM,
    }
}

/// Create and register a new `AF_PACKET` or `AF_INET` `SOCK_RAW` socket.
pub fn create_packet_socket_state(
    net_ns: Arc<NetNamespace>,
    domain: u32,
    sock_type: u32,
    protocol: u32,
    kind: net::packet_sock::PacketSockKind,
    eth_protocol_host: u16,
    nonblock: bool,
) -> Result<Arc<PacketSocketState>, SyscallError> {
    let charge_bytes = arc_charge_bytes::<PacketSocketState>()
        .and_then(|a| {
            arc_charge_bytes::<AtomicU32>().and_then(|b| {
                a.checked_add(b)
                    .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
            })
        })
        .map_err(|_| SyscallError::ENOMEM)?;
    let reservation = try_reserve_heap(HeapClass::SocketObject, charge_bytes)
        .map_err(|_| SyscallError::ENOMEM)?;
    let heap_charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;

    let status_flags = Arc::try_new(AtomicU32::new(if nonblock {
        FILE_STATUS_NONBLOCK
    } else {
        0
    }))
    .map_err(|_| SyscallError::ENOMEM)?;

    let ns_id = net_ns.id().0;
    let id = net::packet_sock::create_packet_socket(ns_id, kind, eth_protocol_host)
        .map_err(map_packet_sock_err)?;

    let sock = match Arc::try_new(PacketSocketState {
        id,
        net_ns,
        domain,
        sock_type,
        protocol,
        refcount: AtomicU32::new(1),
        closed: AtomicBool::new(false),
        status_flags,
        opt_broadcast: AtomicBool::new(false),
        rcvbuf_bytes: AtomicU32::new(DEFAULT_PACKET_BUF_BYTES),
        sndbuf_bytes: AtomicU32::new(DEFAULT_PACKET_BUF_BYTES),
        rcvtimeo_us: AtomicU64::new(0),
        linger: net::socket::SocketLinger::default(),
        _heap_charge: heap_charge,
    }) {
        Ok(s) => s,
        Err(_) => {
            net::packet_sock::close_packet_socket(id);
            return Err(SyscallError::ENOMEM);
        }
    };

    let mut table = PACKET_SOCK_TABLE.write();
    if table.try_insert(id, Arc::clone(&sock)).is_err() {
        drop(table);
        drop(sock);
        return Err(SyscallError::ENOMEM);
    }
    Ok(sock)
}

/// Look up a live `PacketSocketState` by socket ID.
pub fn get_packet_socket(id: u64) -> Option<Arc<PacketSocketState>> {
    PACKET_SOCK_TABLE.read().get(&id).cloned()
}

/// Remove a packet/raw socket from `PACKET_SOCK_TABLE` on close/rollback.
pub fn remove_packet_socket(id: u64) {
    let removed = PACKET_SOCK_TABLE.write().remove(&id);
    // Wake blocked receivers outside the table lock. Their Arc cannot be
    // released until the wait finishes, so Drop alone would never run.
    if let Some(sock) = removed {
        sock.close_once();
    }
}
