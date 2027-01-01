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
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

use drivers::virtio_vsock::{
    self, VirtioVsockHdr, VsockConnState, VsockConnection, VsockRxError, VsockSendError, AF_VSOCK,
    VIRTIO_VSOCK_OP_CREDIT_REQUEST, VIRTIO_VSOCK_OP_CREDIT_UPDATE, VIRTIO_VSOCK_OP_REQUEST,
    VIRTIO_VSOCK_OP_RESPONSE, VIRTIO_VSOCK_OP_RST, VIRTIO_VSOCK_OP_RW, VIRTIO_VSOCK_OP_SHUTDOWN,
    VIRTIO_VSOCK_TYPE_STREAM, VMADDR_CID_LOCAL,
};

use super::*;

pub(super) const VSOCK_AF: u32 = AF_VSOCK as u32;
pub const VMADDR_CID_ANY: u32 = u32::MAX;
pub const VMADDR_PORT_ANY: u32 = u32::MAX;

/// Linux `struct sockaddr_vm` size (16 bytes).
pub const SOCKADDR_VM_LEN: usize = 16;

/// Maximum simultaneously live `AF_VSOCK` endpoints per unprivileged host UID
/// (S7 shared ledger ceiling; initial-`user_ns` host root is exempt).
pub const VSOCK_MAX_SOCKETS_PER_UID: u64 = 256;

static VSOCK_SOCKET_LEDGER: mm::resource_ledger::StaticAtomicLedger<1024> =
    mm::resource_ledger::StaticAtomicLedger::new(mm::resource_ledger::ResourceClass::VsockSocket);

#[inline]
fn current_vsock_quota_principal() -> mm::resource_ledger::ResourcePrincipal {
    if crate::process::current_pid().is_some() {
        crate::resource_owner::current_effective_host_principal()
    } else {
        let uid = mm::heap_admission::current_host_uid().unwrap_or(0);
        mm::resource_ledger::ResourcePrincipal::effective_host_uid(uid, true)
    }
}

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
    /// Original bind CID scope (`VMADDR_CID_ANY`, `VMADDR_CID_LOCAL`, or guest CID).
    pub bind_scope_cid: u32,
    pub local_port: u32,
    pub peer_cid: u32,
    pub peer_port: u32,
    pub bound: bool,
    pub listening: bool,
    /// Set under `state` lock when the final open FD handle (`VsockSocketFile`)
    /// is dropped so concurrent `bind`/`listen`/`connect`/`accept` holding a
    /// cloned `Arc<VsockEndpoint>` fail closed with `EBADF` instead of
    /// publishing a ghost listener or stale registration (`#449`).
    pub closed: bool,
    /// True while `sys_vsock_connect` is transmitting the initial host
    /// `REQUEST` frame outside `state` lock. Final close and handshake timeout
    /// defer `VSOCK_HOST_CONNS`/`VSOCK_BOUND_PORTS` unregistration and `RST`
    /// emission to the connecting thread while true so the tuple cannot be
    /// reused before the compensating `RST` is sent.
    pub connect_tx_in_flight: bool,
    /// True once `sys_vsock_connect` has passed pre-TX validation and is
    /// submitting (or has submitted) `VIRTIO_VSOCK_OP_REQUEST` on the wire.
    /// Prevents a delayed pre-existing `RESPONSE` arriving before `REQUEST`
    /// submission from prematurely marking the socket `Connected`.
    pub connect_req_sent: bool,
    /// True once the current connect attempt received a valid `RESPONSE` and
    /// entered `Connected`, even if a clean `SHUTDOWN` arrived in the same RX
    /// poll batch before blocking `connect()` woke up.
    pub connect_established: bool,
    /// Minimum host RX batch epoch allowed to deliver packets to this
    /// connection attempt. Prevents packets already staged from the RX ring
    /// BEFORE this connection's handshake was submitted to hardware from being
    /// delivered into a replacement connection reusing the same tuple.
    pub connect_min_rx_epoch: u64,
    /// Minimum host RX batch epoch allowed to deliver post-handshake non-RST
    /// stream frames (`OP_RW`, `OP_SHUTDOWN`, `OP_CREDIT_*`) to an inbound
    /// accepted connection. Initialized to `u64::MAX` before `OP_RESPONSE`
    /// posts and lowered to `OP_RESPONSE`'s TX RX-watermark once sent so stale
    /// frames from the same already-drained RX batch cannot pollute the new
    /// connection while a same-batch cancelling `OP_RST` still works.
    pub connect_min_rw_epoch: u64,
    /// Set by final close, timeout expiry, peer RST, or transport reset while
    /// `connect_tx_in_flight` is true so `sys_vsock_connect` tears down the
    /// tuple and emits `RST` after TX.
    pub connect_tx_deferred_teardown: bool,
    /// Set when peer `VIRTIO_VSOCK_OP_RST` arrived while `connect_tx_in_flight`
    /// was true so deferred abort skips transmitting a reciprocal RST.
    pub connect_tx_skip_rst: bool,
    /// Non-consumable deferred teardown errno (`LINUX_ECONNREFUSED`,
    /// `LINUX_ECONNRESET`, or `LINUX_ETIMEDOUT`) preserved independently of
    /// `so_error` so a concurrent `getsockopt(SO_ERROR)` read cannot misclassify
    /// a failed connect TX as `ETIMEDOUT`.
    pub connect_deferred_errno: i32,
    /// Pre-allocated pending-RST slot retained for the full lifetime of a
    /// remote host connection so timeout, RX-error, shutdown, or final-close
    /// teardown never loses a compensating `RST` under simultaneous TX full + OOM.
    pending_rst_reservation: Option<PendingRstReservation>,
    pub backlog: usize,
    /// In-flight host handshakes that have reserved a backlog slot before `RESPONSE` completes.
    pub reserved_backlog: usize,
    pub conn: Option<VsockConnection>,
    // The connection must free the RX ring before its charge is dropped.
    rx_charge: Option<HeapCharge>,
    /// True when connected over a registered VirtIO-vsock host PCI transport.
    pub remote_transport: bool,
    /// Weak peer link for local (`VMADDR_CID_LOCAL` / same-CID) connected pairs
    /// so connected endpoints never form an `Arc` reference cycle.
    pub peer: Option<Weak<VsockEndpoint>>,
    /// Pending accepted server endpoints waiting for `accept(2)`.
    // At most 64 entries, with space reserved by listen for accept rollback.
    pub accept_queue: AdmittedVec<Arc<VsockEndpoint>>,
    /// Peer shut down its write half (`SHUT_WR` / `VIRTIO_VSOCK_SHUTDOWN_SEND`):
    /// local reads return EOF after buffered bytes drain, while local writes remain open.
    pub peer_shut_wr: bool,
    /// Peer shut down its receive half (`SHUT_RD` / `VIRTIO_VSOCK_SHUTDOWN_RCV`):
    /// local writes fail with `EPIPE`, while local reads remain open.
    pub peer_shut_rd: bool,
    /// Peer fully closed or reset the connection (no further writes possible).
    pub peer_closed: bool,
    pub shut_rd: bool,
    pub shut_wr: bool,
    /// Pending asynchronous socket error (positive Linux errno, e.g. `ECONNREFUSED`),
    /// reported via `poll(POLLERR)` and retrieved/cleared by `getsockopt(SOL_SOCKET, SO_ERROR)`.
    pub so_error: i32,
    /// Monotonic deadline (`ns`) for an in-flight remote host `connect()` handshake.
    pub connect_deadline_ns: Option<u64>,
    /// Monotonic generation incremented on each remote connect registration so
    /// deferred or racing expiry cleanup can never remove a newer attempt.
    pub connect_attempt_gen: u64,
    /// True while one `VIRTIO_VSOCK_OP_CREDIT_REQUEST` is outstanding for this stream.
    pub credit_request_sent: bool,
}

impl VsockSocketState {
    fn new() -> Self {
        Self {
            local_cid: virtio_vsock::local_cid() as u32,
            bind_scope_cid: VMADDR_CID_ANY,
            local_port: 0,
            peer_cid: VMADDR_CID_ANY,
            peer_port: VMADDR_PORT_ANY,
            bound: false,
            listening: false,
            closed: false,
            connect_tx_in_flight: false,
            connect_req_sent: false,
            connect_established: false,
            connect_min_rx_epoch: 0,
            connect_min_rw_epoch: 0,
            connect_tx_deferred_teardown: false,
            connect_tx_skip_rst: false,
            connect_deferred_errno: 0,
            pending_rst_reservation: None,
            backlog: 0,
            reserved_backlog: 0,
            conn: None,
            remote_transport: false,
            peer: None,
            accept_queue: AdmittedVec::new(HeapClass::SocketObject),
            rx_charge: None,
            peer_shut_wr: false,
            peer_shut_rd: false,
            peer_closed: false,
            shut_rd: false,
            shut_wr: false,
            so_error: 0,
            connect_deadline_ns: None,
            connect_attempt_gen: 0,
            credit_request_sent: false,
        }
    }

    fn receive(
        &mut self,
        owner: &HeapCharge,
        hdr: &VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<(), VsockRxError> {
        let conn = self.conn.as_mut().ok_or(VsockRxError::InvalidState)?;
        let charge = &mut self.rx_charge;
        conn.on_rx_packet_with_reserve(hdr, payload, |queue, required| {
            // Detached replacement keeps the existing bytes and credit intact
            // until both backing allocation and admission commit succeed.
            let target = required
                .max(queue.capacity().saturating_mul(2))
                .min(VsockConnection::DEFAULT_BUF_ALLOC as usize);
            if required > target {
                return Err(VsockRxError::Overflow);
            }
            let bytes = mm::vec_charge_bytes::<u8>(target).map_err(|_| VsockRxError::NoMem)?;
            let mut reservation = mm::heap_admission::try_reserve_owned(
                HeapClass::SocketPayload,
                bytes,
                owner.owner(),
            )
            .map_err(|_| VsockRxError::NoMem)?;
            let mut replacement = VecDeque::new();
            replacement
                .try_reserve_exact(target)
                .map_err(|_| VsockRxError::NoMem)?;
            reservation
                .resize(
                    mm::vec_charge_bytes::<u8>(replacement.capacity())
                        .map_err(|_| VsockRxError::NoMem)?,
                )
                .map_err(|_| VsockRxError::NoMem)?;
            let admitted = reservation.commit().map_err(|_| VsockRxError::NoMem)?;
            replacement.extend(queue.iter().copied());
            *queue = replacement;
            *charge = Some(admitted);
            Ok(())
        })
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
        if self.shut_wr
            || self.peer_shut_rd
            || self.peer_closed
            || (self.remote_transport && !HOST_TX_READY.load(Ordering::Acquire))
        {
            return false;
        }
        self.conn
            .as_ref()
            .is_some_and(|c| c.state == VsockConnState::Connected && c.peer_free_credit() > 0)
    }

    fn poll_status(&self) -> crate::poll::PollStatus {
        crate::poll::PollStatus {
            readable: self.readable(),
            writable: self.writable() || (!self.listening && self.so_error != 0),
            hup: self.peer_closed,
            err: self.so_error != 0,
            rdhup: self.peer_shut_wr || self.peer_closed,
        }
    }
}

const LINUX_ECONNRESET: i32 = 104;
const LINUX_ETIMEDOUT: i32 = 110;
const LINUX_ECONNREFUSED: i32 = 111;
const VSOCK_CONNECT_TIMEOUT_NS: u64 = 5_000_000_000;

#[inline]
fn vsock_so_error_to_syscall(err: i32) -> SyscallError {
    match err {
        LINUX_ETIMEDOUT => SyscallError::ETIMEDOUT,
        LINUX_ECONNREFUSED => SyscallError::ECONNREFUSED,
        _ => SyscallError::ECONNRESET,
    }
}

/// Monotonic VirtIO-vsock transport generation incremented on every transport
/// reset so pre-reset endpoints can be retired cleanly without dropping newly
/// created post-reset handshakes from `VSOCK_PENDING_CONNECTS`.
static VSOCK_TRANSPORT_GEN: AtomicU64 = AtomicU64::new(1);

/// Outermost TX/reset serialization gate (`VSOCK_TRANSPORT_TX_GATE` ->
/// `VSOCK_BOUND_PORTS` -> `VSOCK_LISTENERS` -> `VSOCK_HOST_CONNS` ->
/// `VSOCK_PENDING_CONNECTS` -> `VSOCK_PENDING_RSTS` -> `endpoint.state`).
///
/// Host control TX paths (`REQUEST`, `RESPONSE`, `RST`, drainer) hold a shared
/// read lock across `(epoch/generation check -> try_send_packet)` while
/// `notify_host_transport_reset` holds the exclusive write lock across
/// generation/epoch advancement and queue clearing so a same-CID reset can
/// never intervene between validation and transmission.
static VSOCK_TRANSPORT_TX_GATE: RwLock<()> = RwLock::new(());

/// Only the PCI queue updates this shared data-admission hint. It is safe
/// to read under an endpoint lock without reaching into the transport.
static HOST_TX_READY: AtomicBool = AtomicBool::new(true);

pub fn set_host_tx_ready(ready: bool) -> bool {
    !HOST_TX_READY.swap(ready, Ordering::AcqRel) && ready
}

/// Record a retryable CREDIT_UPDATE evicted from the PCI FIFO to make room
/// for a terminal RST so the live endpoint re-emits its latest counters once
/// TX space returns. Never replays SHUTDOWN flags across potential port reuse.
pub fn requeue_evicted_control(hdr: &VirtioVsockHdr) {
    if hdr.op != VIRTIO_VSOCK_OP_CREDIT_UPDATE {
        return;
    }
    let ep = {
        let conns = VSOCK_HOST_CONNS.lock();
        conns
            .iter()
            .find(|(lp, pcid, pport, _)| {
                *lp == hdr.src_port && *pcid == hdr.dst_cid as u32 && *pport == hdr.dst_port
            })
            .and_then(|(_, _, _, w)| w.upgrade())
    };
    if let Some(ep) = ep {
        ep.pending_control
            .fetch_or(PENDING_CREDIT, Ordering::AcqRel);
        RETRY_CONTROLS.store(true, Ordering::Release);
    }
}

/// Terminal RST headers deferred when the PCI TX ring is saturated.
/// Reserved entries live in `entries` (bounded by `SocketObject`); unreserved
/// rejection RSTs spill into `inline_unreserved` if heap allocation fails under
/// simultaneous TX backpressure + OOM so rejection RSTs are not silently lost.
///
/// All RST transmission, deduplication, and fallback queuing execute under
/// `VSOCK_PENDING_RSTS.lock()` (strictly ordered `VSOCK_TRANSPORT_TX_GATE` ->
/// `VSOCK_BOUND_PORTS` -> `VSOCK_HOST_CONNS` -> `VSOCK_PENDING_RSTS` ->
/// `VIRTIO_VSOCK_HW`), eliminating out-of-lock TX/enqueue races.
struct PendingRstQueue {
    entries: AdmittedVec<VirtioVsockHdr>,
    /// Fixed zero-allocation fallback slots for unreserved rejection RSTs under OOM.
    inline_unreserved: [Option<VirtioVsockHdr>; 16],
    reserved: usize,
    /// Monotonic reset epoch bumped inside `clear_entries_preserving_reservations()`
    /// while holding `VSOCK_PENDING_RSTS.lock()` so a stale pre-reset reservation
    /// can never enqueue an entry after a transport reset cleared the queue.
    reset_epoch: u64,
    /// Alternates draining priority between `inline_unreserved` and `entries`
    /// so neither class can starve the other under sustained 1-slot TX pressure.
    prefer_inline: bool,
    /// Round-robin cursor across `inline_unreserved` slots so higher indices
    /// cannot be starved under 1-descriptor-per-poll churn.
    inline_cursor: usize,
}

impl PendingRstQueue {
    const fn new() -> Self {
        Self {
            entries: AdmittedVec::new(HeapClass::SocketObject),
            inline_unreserved: [None; 16],
            reserved: 0,
            reset_epoch: 0,
            prefer_inline: false,
            inline_cursor: 0,
        }
    }

    #[inline]
    fn has_any_queued(&self) -> bool {
        !self.entries.is_empty() || self.inline_unreserved.iter().any(Option::is_some)
    }

    /// Remove a matching queued entry from `self.entries` or `self.inline_unreserved`
    /// while retaining backing capacity. Returns true if removed from heap `entries`
    /// (so a caller without a reservation can claim its retained heap slot).
    fn remove_queued_unsent_rst(&mut self, rst: &VirtioVsockHdr) -> bool {
        for slot in &mut self.inline_unreserved {
            if let Some(h) = slot {
                if h.src_cid == rst.src_cid
                    && h.dst_cid == rst.dst_cid
                    && h.src_port == rst.src_port
                    && h.dst_port == rst.dst_port
                {
                    *slot = None;
                    break;
                }
            }
        }
        if let Some(pos) = self.entries.iter().position(|h| {
            h.src_cid == rst.src_cid
                && h.dst_cid == rst.dst_cid
                && h.src_port == rst.src_port
                && h.dst_port == rst.dst_port
        }) {
            let _ = self.entries.remove_retaining_capacity(pos);
            true
        } else {
            false
        }
    }

    #[inline]
    fn has_tuple_conflict(&self, local_port: u32, peer_cid: u32, peer_port: u32) -> bool {
        let peer_cid_u64 = peer_cid as u64;
        self.entries
            .iter()
            .chain(self.inline_unreserved.iter().flatten())
            .any(|h| {
                h.src_port == local_port && h.dst_cid == peer_cid_u64 && h.dst_port == peer_port
            })
    }

    #[inline]
    fn has_exact_unsent_rst(&self, rst: &VirtioVsockHdr) -> bool {
        self.entries
            .iter()
            .chain(self.inline_unreserved.iter().flatten())
            .any(|h| {
                h.src_cid == rst.src_cid
                    && h.dst_cid == rst.dst_cid
                    && h.src_port == rst.src_port
                    && h.dst_port == rst.dst_port
            })
    }

    fn enqueue_unreserved_locked(&mut self, rst: VirtioVsockHdr) {
        if self.has_exact_unsent_rst(&rst) {
            RETRY_CONTROLS.store(true, Ordering::Release);
            return;
        }
        let mut stored = false;
        if let Some(needed) = self.reserved.checked_add(1) {
            if self.entries.try_reserve(needed).is_ok() {
                stored = self.entries.push_reserved(rst).is_ok();
            }
        }
        if !stored {
            if let Some(slot) = self.inline_unreserved.iter_mut().find(|s| s.is_none()) {
                *slot = Some(rst);
                stored = true;
            }
        }
        if stored {
            RETRY_CONTROLS.store(true, Ordering::Release);
        }
    }

    fn try_reserve_slot(
        &mut self,
        charge: &HeapCharge,
    ) -> Result<PendingRstReservation, SyscallError> {
        let needed = self.reserved.checked_add(1).ok_or(SyscallError::ENOMEM)?;
        self.entries
            .try_reserve_for(needed, charge)
            .map_err(|_| SyscallError::ENOMEM)?;
        self.reserved = needed;
        Ok(PendingRstReservation {
            active: true,
            reset_epoch: self.reset_epoch,
        })
    }

    /// Clear queued pre-reset RST headers without releasing backing capacity
    /// while live `PendingRstReservation` guards still rely on reserved slots.
    fn clear_entries_preserving_reservations(&mut self) {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        self.inline_unreserved = [None; 16];
        if self.reserved == 0 {
            self.entries.clear();
        } else {
            // Pop from the back so reset cleanup stays strictly O(n).
            while !self.entries.is_empty() {
                let last = self.entries.len() - 1;
                let _ = self.entries.remove_retaining_capacity(last);
            }
        }
    }

    /// Release retained backing allocation and `SocketObject` heap charge once
    /// the queue is empty and no reservations remain active.
    fn release_if_idle(&mut self) {
        if self.entries.is_empty() && self.reserved == 0 {
            self.entries.clear();
        }
    }
}

/// RAII reservation guaranteeing space for one compensating `RST` inside
/// `VSOCK_PENDING_RSTS` even under simultaneous TX saturation and OOM.
struct PendingRstReservation {
    active: bool,
    reset_epoch: u64,
}

impl PendingRstReservation {
    fn cancel_locked(mut self, pending: &mut PendingRstQueue) {
        if self.active {
            self.active = false;
            pending.reserved = pending.reserved.saturating_sub(1);
            pending.release_if_idle();
        }
    }

    fn commit_locked(mut self, pending: &mut PendingRstQueue, rst: VirtioVsockHdr) {
        self.active = false;
        pending.reserved = pending.reserved.saturating_sub(1);
        if pending.reset_epoch != self.reset_epoch {
            pending.release_if_idle();
            return;
        }
        if !pending.has_exact_unsent_rst(&rst) {
            assert!(pending.entries.push_reserved(rst).is_ok());
        }
        RETRY_CONTROLS.store(true, Ordering::Release);
    }

    #[cfg(test)]
    fn commit(self, rst: VirtioVsockHdr) {
        let mut pending = VSOCK_PENDING_RSTS.lock();
        self.commit_locked(&mut pending, rst);
    }
}

impl Drop for PendingRstReservation {
    fn drop(&mut self) {
        if self.active {
            let mut pending = VSOCK_PENDING_RSTS.lock();
            pending.reserved = pending.reserved.saturating_sub(1);
            pending.release_if_idle();
        }
    }
}

static VSOCK_PENDING_RSTS: Mutex<PendingRstQueue> = Mutex::new(PendingRstQueue::new());

fn drain_pending_rsts(transport: &dyn virtio_vsock::VsockHostTransport) {
    loop {
        let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
        let mut pending = VSOCK_PENDING_RSTS.lock();
        let inline_len = pending.inline_unreserved.len();
        let start = pending.inline_cursor % inline_len;
        let first_inline = (0..inline_len).find_map(|off| {
            let idx = (start + off) % inline_len;
            pending.inline_unreserved[idx].map(|h| (h, Some(idx)))
        });
        let first_entry = pending.entries.first().copied().map(|h| (h, None));
        let (next, inline_idx) = if pending.prefer_inline {
            match first_inline.or(first_entry) {
                Some(pair) => pair,
                None => return,
            }
        } else {
            match first_entry.or(first_inline) {
                Some(pair) => pair,
                None => return,
            }
        };
        let res = transport.try_send_packet(&next, &[]);
        if res == Ok(true) {
            match inline_idx {
                Some(idx) => {
                    pending.inline_unreserved[idx] = None;
                    pending.inline_cursor = (idx + 1) % inline_len;
                }
                None => {
                    let _ = pending.entries.remove_retaining_capacity(0);
                }
            }
            pending.prefer_inline = !pending.prefer_inline;
            pending.release_if_idle();
            drop(pending);
            drop(_tx_gate);
            continue;
        }
        drop(pending);
        drop(_tx_gate);
        if res == Ok(false) {
            RETRY_CONTROLS.store(true, Ordering::Release);
        }
        return;
    }
}

// A control FIFO can fill under sustained backpressure. Preserve at most
// one cumulative credit update and the union of shutdown directions per
// live endpoint. The next TX poll rebuilds the current credit counters.
const PENDING_CREDIT: usize = 4;
static RETRY_CONTROLS: AtomicBool = AtomicBool::new(false);
/// Alternates retry priority between endpoint `SHUTDOWN`/credit controls and
/// `VSOCK_PENDING_RSTS` so neither class can starve the other when only one
/// TX descriptor frees per poll.
static RETRY_ENDPOINTS_FIRST: AtomicBool = AtomicBool::new(false);

fn host_tx_batch(cursor: usize, len: usize) -> core::ops::Range<usize> {
    let end = cursor.min(len);
    end.saturating_sub(16)..end
}

fn claim_control_retry(pending: &AtomicBool, control_ready: bool) -> bool {
    control_ready && pending.swap(false, Ordering::AcqRel)
}

/// Notify pollers even for a TX-only transition. Walk backwards: a retain
/// between batches can only move an unvisited endpoint towards index zero.
/// Duplicate notifications are harmless. Never call a wait hook under the
/// registry or hardware lock.
pub fn service_host_tx(writable_edge: bool, control_ready: bool) {
    let retry = claim_control_retry(&RETRY_CONTROLS, control_ready);
    if !writable_edge && !retry {
        return;
    }
    let endpoints_first = retry && RETRY_ENDPOINTS_FIRST.fetch_xor(true, Ordering::AcqRel);
    if retry && !endpoints_first {
        if let Some(transport) = virtio_vsock::host_transport() {
            drain_pending_rsts(transport.as_ref());
        }
    }
    let mut cursor = VSOCK_HOST_CONNS.lock().len();
    while cursor != 0 {
        let mut batch: [Option<Arc<VsockEndpoint>>; 16] = [const { None }; 16];
        {
            let conns = VSOCK_HOST_CONNS.lock();
            let range = host_tx_batch(cursor, conns.len());
            cursor = range.start;
            for (slot, index) in batch.iter_mut().zip(range) {
                *slot = conns[index].3.upgrade();
            }
        }
        for ep in batch.into_iter().flatten() {
            if retry && ep.pending_control.load(Ordering::Acquire) != 0 {
                if let Some(transport) = virtio_vsock::host_transport() {
                    ep.retry_control(transport.as_ref());
                }
            }
            if writable_edge {
                ep.notify_waiters();
            }
        }
    }
    if retry && endpoints_first {
        if let Some(transport) = virtio_vsock::host_transport() {
            drain_pending_rsts(transport.as_ref());
        }
    }
}

/// Propagate a VirtIO-vsock transport reset (`VIRTIO_VSOCK_EVENT_TRANSPORT_RESET`
/// on queue 2 or malformed TX completion) to every pre-reset host
/// endpoint, waking blocked readers/writers/connects with `ECONNRESET` while
/// preserving existing listeners, refreshing their lookup CIDs, and leaving
/// post-reset connections untouched.
pub fn notify_host_transport_reset(new_cid: Option<u64>) {
    notify_host_transport_reset_with(new_cid, || {});
}

/// Same as [`notify_host_transport_reset`], invoking `on_tx_quiesced` while
/// `VSOCK_TRANSPORT_TX_GATE.write()` is held and after `VSOCK_TRANSPORT_GEN`
/// has advanced (and global registry locks have been released), so the PCI
/// transport can clear its hardware control FIFO with zero in-flight senders.
pub fn notify_host_transport_reset_with<F: FnOnce()>(new_cid: Option<u64>, on_tx_quiesced: F) {
    let _tx_gate = VSOCK_TRANSPORT_TX_GATE.write();
    notify_host_transport_reset_inner(new_cid, on_tx_quiesced);
}

/// Tear down host connections after `try_send_packet` permanently poisons the
/// transport (invoked from inside `try_send_packet`, which may already hold
/// `VSOCK_TRANSPORT_TX_GATE.read()`).
pub fn notify_host_transport_poisoned() {
    notify_host_transport_reset_inner(None, || {});
}

fn notify_host_transport_reset_inner<F: FnOnce()>(new_cid: Option<u64>, on_tx_quiesced: F) {
    // Atomically update the guest CID, bound/listener registries, pending-RST
    // queue, AND transport generation under canonical lock order
    // (`VSOCK_BOUND_PORTS` -> `VSOCK_LISTENERS` -> `VSOCK_HOST_CONNS` ->
    // `VSOCK_PENDING_CONNECTS` -> `VSOCK_PENDING_RSTS`) so outgoing connects
    // sampling `(local_cid, transport_gen)` under those locks can never pair an
    // obsolete CID with the post-reset generation.
    let reset_gen = {
        let mut bound_ports = VSOCK_BOUND_PORTS.lock();
        let mut listeners = VSOCK_LISTENERS.lock();
        let _conns = VSOCK_HOST_CONNS.lock();
        let _pending = VSOCK_PENDING_CONNECTS.lock();
        if let Some(cid) = new_cid {
            if cid >= 3 {
                let old_cid = virtio_vsock::local_cid() as u32;
                let new_cid_u32 = cid as u32;
                virtio_vsock::set_local_cid(cid);
                bound_ports.retain(|(_, _, _, w)| w.strong_count() > 0);
                for (_, bound_cid, _, weak_ep) in bound_ports.iter_mut() {
                    if *bound_cid == old_cid {
                        *bound_cid = new_cid_u32;
                        if let Some(ep) = weak_ep.upgrade() {
                            let mut st = ep.state.lock();
                            if st.local_cid == old_cid {
                                st.local_cid = new_cid_u32;
                            }
                            if st.bind_scope_cid == old_cid {
                                st.bind_scope_cid = new_cid_u32;
                            }
                        }
                    }
                }
                listeners.retain(|(_, _, _, w)| w.strong_count() > 0);
                for (_, scope_cid, _, weak_ep) in listeners.iter_mut() {
                    if *scope_cid != VMADDR_CID_LOCAL as u32 {
                        if *scope_cid == old_cid {
                            *scope_cid = new_cid_u32;
                        }
                        if let Some(ep) = weak_ep.upgrade() {
                            let mut st = ep.state.lock();
                            st.local_cid = new_cid_u32;
                            if st.bind_scope_cid == old_cid {
                                st.bind_scope_cid = new_cid_u32;
                            }
                        }
                    }
                }
            }
        }
        let mut pending_rsts = VSOCK_PENDING_RSTS.lock();
        let prev_gen = VSOCK_TRANSPORT_GEN
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |g| {
                Some(g.saturating_add(1))
            })
            .unwrap_or(1);
        pending_rsts.clear_entries_preserving_reservations();
        prev_gen
    };
    on_tx_quiesced();
    const BATCH_CAP: usize = 16;
    loop {
        let mut batch: [Option<(Arc<VsockEndpoint>, bool, Option<PendingRstReservation>)>;
            BATCH_CAP] = [const { None }; BATCH_CAP];
        let mut batch_len = 0usize;
        {
            let mut conns = VSOCK_HOST_CONNS.lock();
            let mut i = 0usize;
            while i < conns.len() && batch_len < BATCH_CAP {
                match conns[i].3.upgrade() {
                    None => {
                        let last = conns.len() - 1;
                        conns.swap(i, last);
                        conns.pop();
                    }
                    Some(ep) => {
                        if ep.transport_gen.load(Ordering::Acquire) <= reset_gen {
                            let (tx_in_flight, was_pending, dropped_rst_res) = {
                                let mut st = ep.state.lock();
                                if st.connect_tx_in_flight {
                                    st.connect_tx_deferred_teardown = true;
                                    if st.connect_deferred_errno == 0 {
                                        st.connect_deferred_errno = LINUX_ECONNRESET;
                                    }
                                    (true, false, None)
                                } else {
                                    // Detach endpoint from the host transport BEFORE
                                    // removing its tuple from `VSOCK_HOST_CONNS` so a
                                    // concurrent `close()` can never observe
                                    // `remote_transport == true` and emit a stale RST
                                    // after the tuple becomes reusable.
                                    st.remote_transport = false;
                                    st.peer_shut_rd = true;
                                    st.peer_shut_wr = true;
                                    st.peer_closed = true;
                                    st.credit_request_sent = false;
                                    let p = st.connect_deadline_ns.take().is_some();
                                    if st.so_error == 0 {
                                        st.so_error = LINUX_ECONNRESET;
                                    }
                                    if st.connect_deferred_errno == 0 {
                                        st.connect_deferred_errno = LINUX_ECONNRESET;
                                    }
                                    if let Some(conn) = st.conn.as_mut() {
                                        conn.state = VsockConnState::Closed;
                                    }
                                    // Return any held PendingRstReservation to be dropped
                                    // strictly OUTSIDE `conns`/`pending`/`ep.state` locks.
                                    let rst_res = st.pending_rst_reservation.take();
                                    (false, p, rst_res)
                                }
                            };
                            if tx_in_flight {
                                // Keep globally exclusive tuple ownership in
                                // `VSOCK_HOST_CONNS` until the owner finishes
                                // sending/queuing its compensating RST, preventing
                                // cross-namespace tuple reuse across a same-CID reset.
                                i += 1;
                                continue;
                            }
                            let last = conns.len() - 1;
                            conns.swap(i, last);
                            conns.pop();
                            batch[batch_len] = Some((ep, was_pending, dropped_rst_res));
                            batch_len += 1;
                        } else {
                            i += 1;
                        }
                    }
                }
            }
            if batch_len == 0 {
                // Single O(n) pass pruning all pre-reset entries from
                // `VSOCK_PENDING_CONNECTS` while keeping post-reset
                // (`transport_gen > reset_gen`) entries and active
                // deferred-TX connect attempts intact.
                let mut pending = VSOCK_PENDING_CONNECTS.lock();
                pending.retain(|(_, _, w)| {
                    w.upgrade().is_some_and(|e| {
                        e.transport_gen.load(Ordering::Acquire) > reset_gen
                            || e.state.lock().connect_tx_in_flight
                    })
                });
            }
        }
        if batch_len == 0 {
            break;
        }
        for slot in batch.iter_mut().take(batch_len) {
            let Some((ep, was_pending, dropped_rst_res)) = slot.take() else {
                continue;
            };
            drop(dropped_rst_res);
            if was_pending {
                dec_vsock_connecting_count();
            }
            ep.notify_waiters();
        }
    }
}

static VSOCK_CONNECTING_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn dec_vsock_connecting_count() {
    let _ = VSOCK_CONNECTING_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
        Some(v.saturating_sub(1))
    });
}

/// Return `true` iff at least one remote host `connect()` handshake is awaiting a response.
pub fn has_pending_host_connects() -> bool {
    VSOCK_CONNECTING_COUNT.load(Ordering::Acquire) > 0
}

/// Atomic result of checking or forcing expiry on a pending remote host `connect()`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpireOutcome {
    Expired,
    AlreadyConnected,
    AlreadyClosed(i32),
    StillPending,
}

/// Retire a pending remote host `connect()` on `endpoint` if its deadline has elapsed
/// (or unconditionally when `force_now` is true). Decides the winning outcome atomically
/// under `endpoint.state.lock()` so a concurrent host `RESPONSE` and timeout can never
/// both succeed or overwrite each other.
fn expire_endpoint_if_overdue(
    endpoint: &VsockEndpoint,
    force_now: bool,
    clear_so_error: bool,
) -> ExpireOutcome {
    let (rst_tuple, defer_teardown, attempt_gen, rst_reservation) = {
        let mut st = endpoint.state.lock();
        let Some(conn) = st.conn.as_ref() else {
            let err = if clear_so_error {
                core::mem::take(&mut st.so_error)
            } else {
                st.so_error
            };
            return ExpireOutcome::AlreadyClosed(err);
        };
        if st.connect_established || conn.state == VsockConnState::Connected {
            if clear_so_error && conn.state == VsockConnState::Connected {
                st.so_error = 0;
            }
            return ExpireOutcome::AlreadyConnected;
        }
        if conn.state == VsockConnState::Closed || st.peer_closed {
            let err = if clear_so_error {
                let e = core::mem::take(&mut st.so_error);
                let deferred = core::mem::take(&mut st.connect_deferred_errno);
                if e != 0 {
                    e
                } else {
                    deferred
                }
            } else if st.so_error != 0 {
                st.so_error
            } else {
                st.connect_deferred_errno
            };
            return ExpireOutcome::AlreadyClosed(err);
        }
        let Some(deadline) = st.connect_deadline_ns else {
            return ExpireOutcome::StillPending;
        };
        if !force_now && crate::time::monotonic_ns() < deadline {
            return ExpireOutcome::StillPending;
        }
        st.connect_deadline_ns = None;
        st.peer_shut_rd = true;
        st.peer_shut_wr = true;
        st.peer_closed = true;
        if st.connect_deferred_errno == 0 {
            st.connect_deferred_errno = if st.so_error != 0 {
                st.so_error
            } else {
                LINUX_ETIMEDOUT
            };
        }
        st.so_error = if clear_so_error {
            0
        } else if st.so_error == 0 {
            LINUX_ETIMEDOUT
        } else {
            st.so_error
        };
        if let Some(conn) = st.conn.as_mut() {
            conn.state = VsockConnState::Closed;
        }
        let defer = st.connect_tx_in_flight;
        let rst_res = if defer {
            st.connect_tx_deferred_teardown = true;
            None
        } else {
            st.remote_transport = false;
            // Pin tuple in `VSOCK_HOST_CONNS` until our compensating RST is
            // transmitted or committed into our pre-reserved `VSOCK_PENDING_RSTS`
            // slot so neither a replacement connect nor a concurrent transport
            // reset can reuse the tuple before our RST is ordered.
            st.connect_tx_in_flight = true;
            st.pending_rst_reservation.take()
        };
        (
            (
                st.conn
                    .as_ref()
                    .map(|c| c.local_cid)
                    .unwrap_or(st.local_cid as u64),
                st.peer_cid as u64,
                st.local_port,
                st.peer_port,
            ),
            defer,
            st.connect_attempt_gen,
            rst_res,
        )
    };
    dec_vsock_connecting_count();
    unregister_pending_connect(endpoint.id, attempt_gen);
    if !defer_teardown {
        drop(endpoint.connect_tx_lock.lock());
        send_host_rst_reserved(
            rst_tuple.0,
            rst_tuple.1,
            rst_tuple.2,
            rst_tuple.3,
            rst_reservation,
        );
        release_pinned_host_conn(endpoint);
    }
    endpoint.notify_waiters();
    ExpireOutcome::Expired
}

/// Remove only `(endpoint_id, attempt_gen)` (and any dead weak handles) from
/// `VSOCK_PENDING_CONNECTS` so an older attempt's cleanup can never unregister
/// a subsequent connection retry on the same endpoint.
fn unregister_pending_connect(endpoint_id: u64, attempt_gen: u64) {
    VSOCK_PENDING_CONNECTS.lock().retain(|(id, gen, w)| {
        !(*id == endpoint_id && *gen == attempt_gen) && w.strong_count() > 0
    });
}

/// Sweep only pending remote host `connect()` handshakes in zero-allocation fixed stack
/// batches using a monotonic endpoint-ID cursor so dead entries are pruned once and each
/// pending handshake is visited at most once per sweep without scanning established flows.
pub fn expire_overdue_host_connects() {
    if VSOCK_CONNECTING_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    {
        let mut pending = VSOCK_PENDING_CONNECTS.lock();
        pending.retain(|(_, _, w)| w.strong_count() > 0);
        if pending.is_empty() {
            return;
        }
    }
    const BATCH_CAP: usize = 16;
    let mut next_min_id: u64 = 0;
    loop {
        let mut batch: [Option<Arc<VsockEndpoint>>; BATCH_CAP] = [const { None }; BATCH_CAP];
        let mut batch_len = 0usize;
        let done = {
            let pending = VSOCK_PENDING_CONNECTS.lock();
            let start = pending.partition_point(|(id, _, _)| *id < next_min_id);
            let mut idx = start;
            while idx < pending.len() && batch_len < BATCH_CAP {
                let (id, _, ref weak) = pending[idx];
                next_min_id = id.saturating_add(1);
                if let Some(ep) = weak.upgrade() {
                    batch[batch_len] = Some(ep);
                    batch_len += 1;
                }
                idx += 1;
            }
            idx >= pending.len()
        };
        for slot in batch.iter_mut().take(batch_len) {
            if let Some(ep) = slot.take() {
                let _ = expire_endpoint_if_overdue(&ep, false, false);
            }
        }
        if done || VSOCK_CONNECTING_COUNT.load(Ordering::Acquire) == 0 {
            break;
        }
    }
}

/// Shared `AF_VSOCK` endpoint pairing locked state with blocking [`net::WaitQueue`]s.
pub struct VsockEndpoint {
    pub id: u64,
    pub net_ns_id: cap::NamespaceId,
    pub state: Mutex<VsockSocketState>,
    pub wait_q: net::WaitQueue,
    /// Wait queue for competing readers contending on `recv_in_flight` during usercopy.
    pub recv_lock_q: net::WaitQueue,
    pub open_handles: AtomicUsize,
    /// Shared open-file-description `O_NONBLOCK` flag visible across `dup`/`fork`.
    pub nonblock: AtomicBool,
    /// Serializes concurrent transactional `recvfrom`/`recvmsg` calls on dup'd FDs so two
    /// readers never peek and copy the same bytes simultaneously (never held across data waits).
    pub recv_in_flight: AtomicBool,
    /// Transport generation stamped when registered in `VSOCK_HOST_CONNS`.
    pub transport_gen: AtomicU64,
    /// Atomic mirror of `VsockSocketState::connect_attempt_gen` updated under
    /// `VSOCK_HOST_CONNS` + `state` so `deliver_host_vsock_packet` can capture
    /// the exact attempt generation before releasing `VSOCK_HOST_CONNS` and
    /// ignore delayed peer RSTs after a retry increments `connect_attempt_gen`.
    connect_attempt_gen_atomic: AtomicU64,
    /// Serializes initial handshake TX (`REQUEST`/`RESPONSE` pre-TX check +
    /// non-blocking `try_send_packet`) against concurrent `VIRTIO_VSOCK_OP_RST`
    /// delivery on the same endpoint (ordered `VSOCK_TRANSPORT_TX_GATE.read()`
    /// -> `connect_tx_lock` -> `state`).
    connect_tx_lock: Mutex<()>,
    pending_control: AtomicUsize,
    quota_principal: mm::resource_ledger::ResourcePrincipal,
    _socket_quota: mm::resource_ledger::StaticLedgerGuard<'static, 1024>,
    object_charge: HeapCharge,
}

struct RecvInFlightGuard<'a>(&'a VsockEndpoint);
impl Drop for RecvInFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.recv_in_flight.store(false, Ordering::Release);
        self.0.recv_lock_q.wake_all();
    }
}

impl VsockEndpoint {
    fn try_new(
        net_ns_id: cap::NamespaceId,
        state: VsockSocketState,
    ) -> Result<Arc<Self>, SyscallError> {
        let principal = current_vsock_quota_principal();
        let bytes = mm::arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = mm::try_reserve_heap(HeapClass::SocketObject, bytes)
            .map_err(|_| SyscallError::ENOMEM)?;
        Self::new_reserved_for_principal(net_ns_id, state, charge, principal)
    }

    fn accepted(listener: &Self, state: VsockSocketState) -> Result<Arc<Self>, SyscallError> {
        let bytes = mm::arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = listener
            .object_charge
            .try_reserve_more(bytes)
            .map_err(|_| SyscallError::ENOMEM)?;
        Self::new_reserved_for_principal(
            listener.net_ns_id,
            state,
            charge,
            listener.quota_principal,
        )
    }

    #[cfg(test)]
    fn new_reserved(
        net_ns_id: cap::NamespaceId,
        state: VsockSocketState,
        reservation: mm::heap_admission::HeapReservation,
    ) -> Result<Arc<Self>, SyscallError> {
        Self::new_reserved_for_principal(
            net_ns_id,
            state,
            reservation,
            current_vsock_quota_principal(),
        )
    }

    fn new_reserved_for_principal(
        net_ns_id: cap::NamespaceId,
        state: VsockSocketState,
        reservation: mm::heap_admission::HeapReservation,
        principal: mm::resource_ledger::ResourcePrincipal,
    ) -> Result<Arc<Self>, SyscallError> {
        let uid = principal
            .host_uid()
            .unwrap_or(mm::resource_ledger::UNMAPPED_HOST_UID);
        let socket_quota = VSOCK_SOCKET_LEDGER
            .try_reserve_unit(
                uid,
                VSOCK_MAX_SOCKETS_PER_UID,
                principal.eligible_for_root_reserve(),
            )
            .map_err(|_| SyscallError::ENFILE)?;
        let id = alloc_vsock_id()?;
        Arc::try_new(Self {
            object_charge: reservation.commit().map_err(|_| SyscallError::ENOMEM)?,
            quota_principal: principal,
            _socket_quota: socket_quota,
            id,
            net_ns_id,
            state: Mutex::new(state),
            wait_q: net::WaitQueue::new(mm::HeapClass::SocketObject),
            recv_lock_q: net::WaitQueue::new(mm::HeapClass::SocketObject),
            open_handles: AtomicUsize::new(0),
            nonblock: AtomicBool::new(false),
            recv_in_flight: AtomicBool::new(false),
            transport_gen: AtomicU64::new(0),
            connect_attempt_gen_atomic: AtomicU64::new(0),
            connect_tx_lock: Mutex::new(()),
            pending_control: AtomicUsize::new(0),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    /// Transmit a packet for an active host connection while holding
    /// `VSOCK_TRANSPORT_TX_GATE.read()` and `connect_tx_lock`, verifying that
    /// neither a transport reset nor connection teardown/tuple detachment
    /// raced between packet construction and transmission.
    fn try_send_host_packet(
        &self,
        transport: &dyn virtio_vsock::VsockHostTransport,
        expected_gen: u64,
        expected_attempt_gen: u64,
        hdr: &VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<bool, ()> {
        let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
        let _tx_lock = self.connect_tx_lock.lock();
        if expected_gen != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire)
            || self.transport_gen.load(Ordering::Acquire) != expected_gen
        {
            return Err(());
        }
        let mut fresh_hdr = *hdr;
        {
            let st = self.state.lock();
            if st.closed
                || !st.remote_transport
                || st.connect_attempt_gen != expected_attempt_gen
                || ((hdr.op == VIRTIO_VSOCK_OP_RW || hdr.op == VIRTIO_VSOCK_OP_CREDIT_REQUEST)
                    && (st.shut_wr || st.peer_shut_rd || st.peer_closed))
            {
                return Err(());
            }
            // Refresh advertised RX credit counters while holding `connect_tx_lock`
            // so concurrent RX consumption never causes an older header to
            // transmit a regressed `fwd_cnt` on the wire.
            if let Some(conn) = st.conn.as_ref() {
                fresh_hdr.buf_alloc = conn.rx_buf_alloc;
                fresh_hdr.fwd_cnt = conn.rx_fwd_cnt;
            }
        }
        transport.try_send_packet(&fresh_hdr, payload)
    }

    fn send_control(
        &self,
        transport: &dyn virtio_vsock::VsockHostTransport,
        expected_gen: u64,
        expected_attempt_gen: u64,
        hdr: &VirtioVsockHdr,
    ) {
        if self.try_send_host_packet(transport, expected_gen, expected_attempt_gen, hdr, &[])
            == Ok(false)
        {
            let bit = if hdr.op == VIRTIO_VSOCK_OP_SHUTDOWN {
                hdr.flags as usize & 3
            } else {
                PENDING_CREDIT
            };
            // Record retry bits strictly under `state.lock()` after verifying
            // transport and attempt generation so an aborted attempt can never
            // re-inject stale SHUTDOWN/CREDIT bits after a retry cleared them.
            let st = self.state.lock();
            if !st.closed
                && st.remote_transport
                && st.connect_attempt_gen == expected_attempt_gen
                && self.transport_gen.load(Ordering::Acquire) == expected_gen
                && VSOCK_TRANSPORT_GEN.load(Ordering::Acquire) == expected_gen
            {
                self.pending_control.fetch_or(bit, Ordering::AcqRel);
                RETRY_CONTROLS.store(true, Ordering::Release);
            }
        }
    }

    fn retry_control(&self, transport: &dyn virtio_vsock::VsockHostTransport) {
        if self.pending_control.load(Ordering::Acquire) == 0 {
            return;
        }
        let (bits, expected_gen, expected_attempt_gen, mut hdr) = {
            let st = self.state.lock();
            // Extract `pending_control` strictly under `state.lock()` so it is
            // atomically paired with `(transport_gen, connect_attempt_gen)` and
            // cannot steal an aborted attempt's SHUTDOWN bits onto a retry.
            let bits = self.pending_control.swap(0, Ordering::AcqRel);
            if bits == 0
                || st.closed
                || !st.remote_transport
                || !st.is_connected()
                || st.peer_closed
            {
                return;
            }
            let Some(conn) = st.conn.as_ref() else { return };
            let ep_gen = self.transport_gen.load(Ordering::Acquire);
            (
                bits,
                ep_gen,
                st.connect_attempt_gen,
                VirtioVsockHdr {
                    src_cid: conn.local_cid,
                    dst_cid: conn.peer_cid,
                    src_port: conn.local_port,
                    dst_port: conn.peer_port,
                    sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                    op: VIRTIO_VSOCK_OP_CREDIT_UPDATE,
                    buf_alloc: conn.rx_buf_alloc,
                    fwd_cnt: conn.rx_fwd_cnt,
                    ..VirtioVsockHdr::default()
                },
            )
        };
        if bits & PENDING_CREDIT != 0 {
            self.send_control(transport, expected_gen, expected_attempt_gen, &hdr);
        }
        if bits & 3 != 0 {
            hdr.op = VIRTIO_VSOCK_OP_SHUTDOWN;
            hdr.flags = (bits & 3) as u32;
            self.send_control(transport, expected_gen, expected_attempt_gen, &hdr);
        }
    }

    /// Unconditionally advance `wait_q`'s wake epoch, wake blocking socket waiters,
    /// and fire `WaitKey::Vsock(id)` for `poll`/`select`/`epoll`.
    #[inline]
    fn notify_waiters(&self) {
        self.wait_q.wake_all();
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Vsock(self.id));
    }

    fn lsm_ctx(&self, cap: Option<cap::CapId>) -> lsm::NetCtx {
        self.lsm_ctx_with_attempt(cap).0
    }

    /// Snapshot LSM peer metadata and `(transport_gen, connect_attempt_gen)`
    /// atomically under the same `state` lock so send/recv authorization stays
    /// pinned to the exact connection attempt that passed the LSM hook.
    fn lsm_ctx_with_attempt(&self, cap: Option<cap::CapId>) -> (lsm::NetCtx, (u64, u64)) {
        let st = self.state.lock();
        let attempt = (
            self.transport_gen.load(Ordering::Acquire),
            st.connect_attempt_gen,
        );
        let ctx = lsm::NetCtx {
            socket_id: self.id,
            proto: AF_VSOCK,
            local: st.local_cid as u64,
            local_port: st.local_port as u16,
            remote: st.peer_cid as u64,
            remote_port: st.peer_port as u16,
            cap,
        };
        (ctx, attempt)
    }
}

/// Global registry of listening `AF_VSOCK` sockets indexed by
/// `(net_ns_id, bind_scope_cid, bound_port)`. Stores `Weak<VsockEndpoint>` so
/// closing the last descriptor can never leave a leaked strong ghost listener.
static VSOCK_LISTENERS: Mutex<AdmittedVec<(cap::NamespaceId, u32, u32, Weak<VsockEndpoint>)>> =
    Mutex::new(AdmittedVec::new(HeapClass::SocketObject));

/// Global registry of bound `(net_ns_id, local_cid, local_port)` tuples preventing duplicate binds.
static VSOCK_BOUND_PORTS: Mutex<AdmittedVec<(cap::NamespaceId, u32, u32, Weak<VsockEndpoint>)>> =
    Mutex::new(AdmittedVec::new(HeapClass::SocketObject));

/// Active remote (guest-to-host) VSOCK endpoints keyed by `(local_port, peer_cid, peer_port)`.
static VSOCK_HOST_CONNS: Mutex<AdmittedVec<(u32, u32, u32, Weak<VsockEndpoint>)>> =
    Mutex::new(AdmittedVec::new(HeapClass::SocketObject));

/// In-flight remote host `connect()` handshakes sorted by ascending `endpoint.id`,
/// tagged with `connect_attempt_gen` to prevent stale cleanup from unregistering retries.
static VSOCK_PENDING_CONNECTS: Mutex<AdmittedVec<(u64, u64, Weak<VsockEndpoint>)>> =
    Mutex::new(AdmittedVec::new(HeapClass::SocketObject));

/// Transmit an unpinned rejection `RST` (e.g. no listener, bad socket type, or
/// late `RESPONSE` on a closed socket) without racing a replacement connection
/// on the same 4-tuple. Checks `VSOCK_HOST_CONNS` and performs the 44-byte TX
/// or fallback enqueue atomically under `VSOCK_PENDING_RSTS.lock()`.
fn send_host_rst(src_cid: u64, dst_cid: u64, src_port: u32, dst_port: u32, expected_gen: u64) {
    let Some(transport) = virtio_vsock::host_transport() else {
        return;
    };
    let rst = VirtioVsockHdr {
        src_cid,
        dst_cid,
        src_port,
        dst_port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RST,
        flags: 0,
        buf_alloc: 0,
        fwd_cnt: 0,
    };
    let peer_cid_u32 = dst_cid as u32;
    let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
    let conns = VSOCK_HOST_CONNS.lock();
    let mut pending = VSOCK_PENDING_RSTS.lock();
    // Drop stale rejection RSTs if a host transport reset occurred after
    // the incoming packet was sampled and before we acquired the RST lock.
    if VSOCK_TRANSPORT_GEN.load(Ordering::Acquire) != expected_gen {
        return;
    }
    // If a current-generation live host connection that has already reached the
    // wire owns this tuple, never emit an unpinned rejection RST that could
    // reset it. Outgoing attempts that have not yet submitted REQUEST (`!req_sent`)
    // are not live on the wire and must not silence a conflicting inbound REQUEST.
    let tuple_live = conns.iter().any(|(lp, pc, pp, w)| {
        *lp == src_port
            && *pc == peer_cid_u32
            && *pp == dst_port
            && w.upgrade().is_some_and(|e| {
                e.transport_gen.load(Ordering::Acquire) == expected_gen && {
                    let st = e.state.lock();
                    st.remote_transport
                        && (!st.connect_tx_in_flight
                            || st.connect_req_sent
                            || st.connect_established)
                }
            })
    });
    if tuple_live {
        return;
    }
    if pending.has_tuple_conflict(src_port, peer_cid_u32, dst_port) {
        return;
    }
    drop(conns);
    // Preserve FIFO fairness when earlier pending RSTs or SHUTDOWN retries are
    // waiting so repeated incoming REQUEST rejections cannot starve them.
    if pending.has_any_queued() || RETRY_CONTROLS.load(Ordering::Acquire) {
        pending.enqueue_unreserved_locked(rst);
        return;
    }
    if transport.try_send_packet(&rst, &[]) != Ok(true) {
        pending.enqueue_unreserved_locked(rst);
    }
}

fn send_host_rst_reserved(
    src_cid: u64,
    dst_cid: u64,
    src_port: u32,
    dst_port: u32,
    reservation: Option<PendingRstReservation>,
) {
    let rst = VirtioVsockHdr {
        src_cid,
        dst_cid,
        src_port,
        dst_port,
        len: 0,
        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
        op: VIRTIO_VSOCK_OP_RST,
        flags: 0,
        buf_alloc: 0,
        fwd_cnt: 0,
    };
    send_host_rst_reserved_hdr(&rst, reservation);
}

fn send_host_rst_reserved_hdr(
    rst: &VirtioVsockHdr,
    mut reservation: Option<PendingRstReservation>,
) {
    let Some(transport) = virtio_vsock::host_transport() else {
        return;
    };
    let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
    let mut pending = VSOCK_PENDING_RSTS.lock();
    if let Some(ref res) = reservation {
        if pending.reset_epoch != res.reset_epoch {
            reservation.take().unwrap().cancel_locked(&mut pending);
            return;
        }
    }
    let epoch = pending.reset_epoch;
    // Absorb any pre-queued duplicate for this exact tuple atomically under
    // `VSOCK_PENDING_RSTS.lock()` before transmitting so a successful direct TX
    // never leaves a stale duplicate behind and a concurrent rejection cannot
    // interleave between deduplication and TX.
    let removed_dup = pending.remove_queued_unsent_rst(rst);
    if removed_dup && reservation.is_none() {
        pending.reserved = pending.reserved.saturating_add(1);
        reservation = Some(PendingRstReservation {
            active: true,
            reset_epoch: epoch,
        });
    }
    // Keep FIFO fairness with already-queued RSTs and SHUTDOWN retries so
    // failed inbound RESPONSE teardowns cannot starve earlier pending retries.
    let defer_for_fairness =
        pending.has_any_queued() || (!removed_dup && RETRY_CONTROLS.load(Ordering::Acquire));
    if !defer_for_fairness && transport.try_send_packet(rst, &[]) == Ok(true) {
        if let Some(res) = reservation.take() {
            res.cancel_locked(&mut pending);
        }
    } else if let Some(res) = reservation.take() {
        res.commit_locked(&mut pending, *rst);
    } else {
        pending.enqueue_unreserved_locked(*rst);
    }
}

/// Release a host-connection tuple pin under canonical lock order
/// (`VSOCK_BOUND_PORTS` -> `VSOCK_HOST_CONNS` -> `endpoint.state`), also
/// removing any delegated `VSOCK_BOUND_PORTS` registration if a concurrent
/// final `close()` marked `st.closed = true` while the pin was held.
fn release_pinned_host_conn(endpoint: &VsockEndpoint) {
    let ep_ptr = endpoint as *const VsockEndpoint;
    let mut bound_ports = VSOCK_BOUND_PORTS.lock();
    let mut conns = VSOCK_HOST_CONNS.lock();
    let mut st = endpoint.state.lock();
    st.connect_tx_in_flight = false;
    st.connect_tx_deferred_teardown = false;
    st.connect_tx_skip_rst = false;
    conns.retain(|(_, _, _, w)| {
        w.upgrade()
            .is_some_and(|e| !core::ptr::eq(Arc::as_ptr(&e), ep_ptr))
    });
    if st.closed {
        bound_ports.retain(|(_, _, _, w)| {
            w.upgrade()
                .is_some_and(|e| !core::ptr::eq(Arc::as_ptr(&e), ep_ptr))
        });
    }
}

/// Reply with `RST` for an inbound `VIRTIO_VSOCK_OP_REQUEST` that had to be
/// discarded during a same-CID transport reset window, provided the tuple is
/// not currently claimed by an active post-reset host connection.
pub fn reject_dropped_reset_request(hdr: &VirtioVsockHdr) {
    let dst_cid = { hdr.dst_cid };
    let raw_src_cid = { hdr.src_cid };
    let dst_port = { hdr.dst_port };
    let src_port = { hdr.src_port };
    if raw_src_cid > u32::MAX as u64 || dst_cid != virtio_vsock::local_cid() {
        return;
    }
    let cur_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
    send_host_rst(dst_cid, raw_src_cid, dst_port, src_port, cur_gen);
}

/// Deliver an incoming VirtIO-vsock host transport packet (`REQUEST`, `RESPONSE`,
/// `RW`, `CREDIT_UPDATE`, `SHUTDOWN`, `RST`) to the matching local listener or
/// endpoint and wake waiters.
pub fn deliver_host_vsock_packet(hdr: &VirtioVsockHdr, payload: &[u8]) {
    deliver_host_vsock_packet_at_epoch(hdr, payload, u64::MAX);
}

/// Deliver an incoming VirtIO-vsock host transport packet tagged with the
/// hardware RX batch epoch at which it was drained from the RX virtqueue.
pub fn deliver_host_vsock_packet_at_epoch(
    hdr: &VirtioVsockHdr,
    payload: &[u8],
    rx_batch_epoch: u64,
) {
    // Capture the transport generation before inspecting CID/listeners so a
    // pre-reset packet delayed across a same-CID reset fails generation checks
    // both during acceptance and before emitting rejection RSTs.
    let packet_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
    let op = { hdr.op };
    let dst_cid = { hdr.dst_cid };
    let dst_port = { hdr.dst_port };
    let raw_src_cid = { hdr.src_cid };
    let src_port = { hdr.src_port };
    let sock_type = { hdr.sock_type };

    // Discard packets addressed to a superseded guest CID (e.g. buffered across a
    // transport reset/migration) or with a non-32-bit source CID that would
    // alias an existing flow on truncation.
    if dst_cid != virtio_vsock::local_cid() || raw_src_cid > u32::MAX as u64 {
        return;
    }
    let src_cid = raw_src_cid as u32;

    // VirtIO-vsock §5.10.6.4: reject unsupported socket types before listener or
    // active-flow lookup or credit updates (avoiding RST replies to RST packets).
    if sock_type != VIRTIO_VSOCK_TYPE_STREAM {
        if op != VIRTIO_VSOCK_OP_RST {
            send_host_rst(dst_cid, src_cid as u64, dst_port, src_port, packet_gen);
        }
        return;
    }

    // Handle incoming host-initiated stream connections (`VIRTIO_VSOCK_OP_REQUEST`).
    if op == VIRTIO_VSOCK_OP_REQUEST {
        // VirtIO-vsock §5.10.6: REQUEST is a control packet with zero payload.
        if { hdr.len } != 0 || !payload.is_empty() {
            send_host_rst(dst_cid, raw_src_cid, dst_port, src_port, packet_gen);
            return;
        }
        // Only match host-reachable listeners (explicitly excluding `VMADDR_CID_LOCAL`),
        // verifying `packet_gen` and `local_cid()` under `VSOCK_LISTENERS`
        // so a concurrent same-CID reset or CID migration cannot let a pre-reset
        // REQUEST acquire the new transport generation.
        let listener = {
            let mut listeners = VSOCK_LISTENERS.lock();
            if VSOCK_TRANSPORT_GEN.load(Ordering::Acquire) != packet_gen
                || dst_cid != virtio_vsock::local_cid()
            {
                return;
            }
            listeners.retain(|(_, _, _, w)| w.strong_count() > 0);
            listeners.iter().find_map(|(_, scope_cid, p, w)| {
                if *p == dst_port
                    && *scope_cid != VMADDR_CID_LOCAL as u32
                    && (*scope_cid == VMADDR_CID_ANY || *scope_cid == dst_cid as u32)
                {
                    w.upgrade()
                } else {
                    None
                }
            })
        };
        let req_gen = packet_gen;
        let Some(listener) = listener else {
            send_host_rst(dst_cid, src_cid as u64, dst_port, src_port, packet_gen);
            return;
        };
        let Some(transport) = virtio_vsock::host_transport() else {
            return;
        };

        let mut server_conn = VsockConnection::new(dst_cid, dst_port, src_cid as u64, src_port);
        server_conn.state = VsockConnState::Connected;
        server_conn.update_peer_credit(hdr);

        let Ok(server_ep) = VsockEndpoint::accepted(
            &listener,
            VsockSocketState {
                local_cid: dst_cid as u32,
                bind_scope_cid: dst_cid as u32,
                local_port: dst_port,
                peer_cid: src_cid,
                peer_port: src_port,
                bound: true,
                listening: false,
                closed: false,
                connect_tx_in_flight: true,
                connect_req_sent: false,
                connect_established: true,
                connect_min_rx_epoch: rx_batch_epoch,
                connect_min_rw_epoch: u64::MAX,
                connect_tx_deferred_teardown: false,
                connect_tx_skip_rst: false,
                connect_deferred_errno: 0,
                pending_rst_reservation: None,
                backlog: 0,
                reserved_backlog: 0,
                conn: Some(server_conn),
                remote_transport: true,
                peer: None,
                accept_queue: AdmittedVec::new(HeapClass::SocketObject),
                rx_charge: None,
                peer_shut_wr: false,
                peer_shut_rd: false,
                peer_closed: false,
                shut_rd: false,
                shut_wr: false,
                so_error: 0,
                connect_deadline_ns: None,
                connect_attempt_gen: 0,
                credit_request_sent: false,
            },
        ) else {
            send_host_rst(dst_cid, src_cid as u64, dst_port, src_port, packet_gen);
            return;
        };

        // Reserve the 3-tuple, `VSOCK_HOST_CONNS` slot, `VSOCK_PENDING_RSTS`
        // slot, AND `accept_queue` capacity (accounting for all outstanding
        // reservations and any queued or draining pending RST for the same
        // tuple) fallibly BEFORE sending `VIRTIO_VSOCK_OP_RESPONSE` so OOM
        // never panics, a draining RST can never kill a replacement flow, and
        // future teardown of the accepted flow always has a guaranteed RST slot.
        enum InboundReserve {
            Reserved,
            RejectSendRst,
            RejectRstPending,
            TransportReset,
        }
        let reserved = {
            let mut conns = VSOCK_HOST_CONNS.lock();
            let mut pending_rsts = VSOCK_PENDING_RSTS.lock();
            if VSOCK_TRANSPORT_GEN.load(Ordering::Acquire) != req_gen {
                InboundReserve::TransportReset
            } else {
                conns.retain(|(_, _, _, w)| w.strong_count() > 0);
                // During guest CID migration, a pre-migration pinned connection
                // using the superseded `local_cid != dst_cid` does not conflict
                // with a fresh inbound REQUEST addressed to the new `dst_cid`.
                let dup = conns.iter().any(|(lp, pc, pp, w)| {
                    *lp == dst_port
                        && *pc == src_cid
                        && *pp == src_port
                        && w.upgrade().is_some_and(|e| {
                            e.transport_gen.load(Ordering::Acquire) == req_gen
                                || e.state
                                    .lock()
                                    .conn
                                    .as_ref()
                                    .is_some_and(|c| c.local_cid == dst_cid)
                        })
                });
                let rst_conflict = pending_rsts.has_tuple_conflict(dst_port, src_cid, src_port);
                if rst_conflict {
                    // An unsent RST for this exact tuple is still queued in
                    // `VSOCK_PENDING_RSTS`; it will be transmitted next and
                    // reject this request without emitting a duplicate RST.
                    InboundReserve::RejectRstPending
                } else if dup {
                    InboundReserve::RejectSendRst
                } else {
                    let mut lst = listener.state.lock();
                    let needed_additional = lst.reserved_backlog.saturating_add(1);
                    if lst.listening
                        && lst.accept_queue.len().saturating_add(lst.reserved_backlog)
                            < lst.backlog.max(1)
                        // The endpoint initiating growth owns the replacement
                        // registry backing. Never bill the host RX worker.
                        && conns.try_reserve_for(1, &listener.object_charge).is_ok()
                        && lst.accept_queue.capacity()
                            >= lst.accept_queue.len() + needed_additional
                    {
                        if let Ok(rst_res) = pending_rsts.try_reserve_slot(&listener.object_charge)
                        {
                            server_ep.state.lock().pending_rst_reservation = Some(rst_res);
                            server_ep.transport_gen.store(req_gen, Ordering::Release);
                            assert!(conns
                                .push_reserved((
                                    dst_port,
                                    src_cid,
                                    src_port,
                                    Arc::downgrade(&server_ep),
                                ))
                                .is_ok());
                            lst.reserved_backlog = needed_additional;
                            InboundReserve::Reserved
                        } else {
                            InboundReserve::RejectSendRst
                        }
                    } else {
                        InboundReserve::RejectSendRst
                    }
                }
            }
        };
        match reserved {
            InboundReserve::Reserved => {}
            InboundReserve::TransportReset | InboundReserve::RejectRstPending => return,
            InboundReserve::RejectSendRst => {
                send_host_rst(dst_cid, src_cid as u64, dst_port, src_port, packet_gen);
                return;
            }
        }
        let resp = VirtioVsockHdr {
            src_cid: dst_cid,
            dst_cid: src_cid as u64,
            src_port: dst_port,
            dst_port: src_port,
            len: 0,
            sock_type: VIRTIO_VSOCK_TYPE_STREAM,
            op: VIRTIO_VSOCK_OP_RESPONSE,
            flags: 0,
            buf_alloc: VsockConnection::DEFAULT_BUF_ALLOC,
            fwd_cnt: 0,
        };
        let resp_sent = {
            let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
            let _connect_tx_guard = server_ep.connect_tx_lock.lock();
            let was_reset = server_ep.transport_gen.load(Ordering::Acquire)
                != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
            if was_reset {
                Err(true)
            } else if server_ep.state.lock().connect_tx_deferred_teardown {
                // Skip transmitting RESPONSE; preserve compensating RST for
                // pre-TX RX errors while skipping reciprocal RST if peer RST
                // already set `connect_tx_skip_rst`.
                Err(false)
            } else {
                match transport.try_send_packet_with_rx_epoch(&resp, &[]) {
                    Ok(Some(min_rx_epoch)) => {
                        server_ep.state.lock().connect_min_rw_epoch = min_rx_epoch;
                        Ok(())
                    }
                    Ok(None) | Err(()) => Err(false),
                }
            }
        };
        if let Err(was_reset) = resp_sent {
            {
                let mut lst = listener.state.lock();
                lst.reserved_backlog = lst.reserved_backlog.saturating_sub(1);
            }
            let (skip_rst, rst_res) = {
                let mut st = server_ep.state.lock();
                let skip = was_reset || st.connect_tx_skip_rst;
                st.remote_transport = false;
                st.connect_tx_deferred_teardown = false;
                st.connect_tx_skip_rst = false;
                (skip, st.pending_rst_reservation.take())
            };
            if !skip_rst {
                send_host_rst_reserved(dst_cid, src_cid as u64, dst_port, src_port, rst_res);
            } else {
                drop(rst_res);
            }
            release_pinned_host_conn(&server_ep);
            return;
        }
        enum InboundPublishOutcome {
            Published,
            PublishedCleanShutdownRst(Option<PendingRstReservation>),
            Abort(Option<PendingRstReservation>, bool),
        }
        let publish_outcome = {
            let mut lst = listener.state.lock();
            lst.reserved_backlog = lst.reserved_backlog.saturating_sub(1);
            let mut st = server_ep.state.lock();
            let transport_reset = server_ep.transport_gen.load(Ordering::Acquire)
                != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
            if lst.listening && !lst.closed && !st.connect_tx_deferred_teardown && !transport_reset
            {
                assert!(lst.accept_queue.push_reserved(server_ep.clone()).is_ok());
                if st.remote_transport
                    && st.peer_shut_rd
                    && st.peer_shut_wr
                    && st.conn.as_ref().is_none_or(|c| c.rx_available() == 0)
                {
                    // Peer completed a clean bidirectional shutdown with no
                    // queued RX bytes while RESPONSE TX held the tuple pin.
                    // Keep `connect_tx_in_flight = true` across the RST and
                    // tuple detach while still exposing the accepted socket.
                    st.remote_transport = false;
                    InboundPublishOutcome::PublishedCleanShutdownRst(
                        st.pending_rst_reservation.take(),
                    )
                } else {
                    st.connect_tx_in_flight = false;
                    InboundPublishOutcome::Published
                }
            } else {
                let skip_rst = st.connect_tx_skip_rst;
                st.remote_transport = false;
                st.connect_tx_deferred_teardown = false;
                st.connect_tx_skip_rst = false;
                InboundPublishOutcome::Abort(st.pending_rst_reservation.take(), skip_rst)
            }
        };
        match publish_outcome {
            InboundPublishOutcome::Published => {
                listener.notify_waiters();
            }
            InboundPublishOutcome::PublishedCleanShutdownRst(rst_res) => {
                send_host_rst_reserved(dst_cid, src_cid as u64, dst_port, src_port, rst_res);
                release_pinned_host_conn(&server_ep);
                server_ep.notify_waiters();
                listener.notify_waiters();
            }
            InboundPublishOutcome::Abort(abort_rst_res, skip_rst) => {
                if !skip_rst {
                    send_host_rst_reserved(
                        dst_cid,
                        src_cid as u64,
                        dst_port,
                        src_port,
                        abort_rst_res,
                    );
                } else {
                    drop(abort_rst_res);
                }
                release_pinned_host_conn(&server_ep);
            }
        }
        return;
    }

    let target = {
        let mut conns = VSOCK_HOST_CONNS.lock();
        conns.retain(|(_, _, _, w)| w.strong_count() > 0);
        conns.iter().find_map(|(lp, pc, pp, w)| {
            if *lp != dst_port || *pc != src_cid || *pp != src_port {
                return None;
            }
            let ep = w.upgrade()?;
            if ep.transport_gen.load(Ordering::Acquire) != packet_gen {
                return None;
            }
            let attempt_gen = ep.connect_attempt_gen_atomic.load(Ordering::Acquire);
            Some((ep, attempt_gen))
        })
    };
    let Some((ep, target_attempt_gen)) = target else {
        return;
    };
    let mut cleared_connecting_gen: Option<u64> = None;
    let mut reject_late_response = false;
    let mut reset_on_rx_error = false;
    let mut ack_clean_shutdown = false;
    let mut detach_host_conn = false;
    let mut rx_rst_reservation: Option<PendingRstReservation> = None;
    let mut should_notify = true;
    let mut credit_reply: Option<VirtioVsockHdr> = None;
    {
        let _connect_tx_guard = (op == VIRTIO_VSOCK_OP_RST
            || op == VIRTIO_VSOCK_OP_RESPONSE
            || op == VIRTIO_VSOCK_OP_SHUTDOWN)
            .then(|| ep.connect_tx_lock.lock());
        let mut st = ep.state.lock();
        if packet_gen != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire)
            || ep.transport_gen.load(Ordering::Acquire) != packet_gen
            || st.connect_attempt_gen != target_attempt_gen
            || rx_batch_epoch < st.connect_min_rx_epoch
            || (op != VIRTIO_VSOCK_OP_RST && rx_batch_epoch < st.connect_min_rw_epoch)
            || st.conn.as_ref().map(|c| (c.local_cid, c.peer_cid)) != Some((dst_cid, raw_src_cid))
            || dst_cid != virtio_vsock::local_cid()
        {
            return;
        }
        if st.connect_tx_deferred_teardown {
            // Even when close or timeout already requested deferred teardown,
            // record a same-generation peer RST so the owner skips emitting a
            // reciprocal RST on post-TX abort AND detach `remote_transport` so
            // a racing new REQUEST on this tuple is not suppressed as live.
            if op == VIRTIO_VSOCK_OP_RST && st.connect_tx_in_flight {
                st.connect_tx_skip_rst = true;
                st.remote_transport = false;
                st.peer_closed = true;
            }
            return;
        }
        // Ignore packets arriving for an endpoint that has already detached
        // from the host transport or been closed, or whose outgoing REQUEST
        // has not yet been accepted onto hardware.
        if !st.remote_transport
            || st.closed
            || (st.connect_tx_in_flight && !st.connect_req_sent && !st.connect_established)
        {
            return;
        }
        let flags = { hdr.flags };
        let was_connecting = st
            .conn
            .as_ref()
            .is_some_and(|c| c.state == VsockConnState::Connecting);
        if op == VIRTIO_VSOCK_OP_SHUTDOWN {
            if let Some(conn) = st.conn.as_mut() {
                conn.update_peer_credit(hdr);
            }
            // VirtIO-vsock §5.10.6.5:
            //   bit 0 (0x01) = peer will not receive more data -> reject local writes
            //   bit 1 (0x02) = peer will not send more data -> deliver EOF to local reads
            if (flags & 0x01) != 0 {
                st.peer_shut_rd = true;
            }
            if (flags & 0x02) != 0 {
                st.peer_shut_wr = true;
            }
            if (flags & 0x03) == 0 || (st.peer_shut_rd && st.peer_shut_wr) {
                st.peer_shut_rd = true;
                st.peer_shut_wr = true;
                st.peer_closed = true;
                if was_connecting && st.so_error == 0 {
                    st.so_error = LINUX_ECONNREFUSED;
                }
                if st.connect_deadline_ns.take().is_some() {
                    cleared_connecting_gen = Some(st.connect_attempt_gen);
                }
                let local_shut_rd = st.shut_rd;
                let rx_empty = if let Some(conn) = st.conn.as_mut() {
                    conn.state = VsockConnState::Closed;
                    if local_shut_rd {
                        conn.clear_rx();
                    }
                    conn.rx_available() == 0
                } else {
                    true
                };
                // Per VirtIO-vsock stream disconnect protocol: acknowledge a fully
                // shut-down peer with RST and detach the host tuple as soon as no
                // queued RX bytes remain to be drained by the local application.
                // If an outbound REQUEST TX is still in flight, defer tuple release
                // and RST emission to `sys_vsock_connect` to preserve exclusive
                // tuple ownership.
                if st.remote_transport && rx_empty {
                    if st.connect_tx_in_flight {
                        if was_connecting {
                            st.connect_tx_deferred_teardown = true;
                            if st.connect_deferred_errno == 0 {
                                st.connect_deferred_errno = LINUX_ECONNREFUSED;
                            }
                        }
                        // If `!was_connecting`, the handshake already succeeded
                        // (`RESPONSE` arrived) and `sys_vsock_connect`'s post-TX
                        // `CleanShutdownRst` branch will emit the compensating
                        // RST and detach the tuple while still returning Ok(0).
                    } else {
                        st.remote_transport = false;
                        st.connect_tx_in_flight = true;
                        rx_rst_reservation = st.pending_rst_reservation.take();
                        ack_clean_shutdown = true;
                    }
                }
            }
        } else if op == VIRTIO_VSOCK_OP_RESPONSE {
            // Accept RESPONSE strictly while the handshake is still pending;
            // VirtIO-vsock §5.10.6 RESPONSE is a control packet with zero
            // payload, and we only clear the connect deadline if `on_rx_packet`
            // actually transitioned the connection to `Connected`.
            if was_connecting {
                // Reject any delayed RESPONSE that arrived before our outgoing
                // REQUEST was actually submitted on the wire.
                let response_valid = (!st.connect_tx_in_flight || st.connect_req_sent)
                    && { hdr.len } == 0
                    && payload.is_empty();
                let connected = response_valid
                    && st.conn.as_mut().is_some_and(|conn| {
                        conn.on_rx_packet(hdr, payload).is_ok()
                            && conn.state == VsockConnState::Connected
                    });
                if connected {
                    st.connect_established = true;
                    st.so_error = 0;
                    st.credit_request_sent = false;
                    if st.connect_deadline_ns.take().is_some() {
                        cleared_connecting_gen = Some(st.connect_attempt_gen);
                    }
                }
            } else if !st.connect_tx_in_flight
                && st
                    .conn
                    .as_ref()
                    .is_none_or(|c| c.state != VsockConnState::Connected)
            {
                reject_late_response = true;
            }
        } else if op == VIRTIO_VSOCK_OP_CREDIT_REQUEST {
            let mut clear_credit_req = false;
            if let Some(conn) = st.conn.as_mut() {
                if conn.state == VsockConnState::Connected {
                    let _ = conn.on_rx_packet(hdr, payload);
                    if conn.peer_free_credit() > 0 {
                        clear_credit_req = true;
                    }
                    credit_reply = Some(VirtioVsockHdr {
                        src_cid: conn.local_cid,
                        dst_cid: conn.peer_cid,
                        src_port: conn.local_port,
                        dst_port: conn.peer_port,
                        len: 0,
                        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                        op: VIRTIO_VSOCK_OP_CREDIT_UPDATE,
                        flags: 0,
                        buf_alloc: conn.rx_buf_alloc,
                        fwd_cnt: conn.rx_fwd_cnt,
                    });
                }
            }
            if clear_credit_req {
                st.credit_request_sent = false;
            }
        } else {
            let mut clear_credit_req = false;
            let mut zero_credit_update = false;
            let declared_len = { hdr.len } as usize;
            let rx_res = if op == VIRTIO_VSOCK_OP_RW && payload.len() != declared_len {
                // Reject truncated RW descriptors without delivering any partial prefix.
                Err(VsockRxError::Overflow)
            } else if st.conn.is_some() {
                let r = st.receive(&ep.object_charge, hdr, payload);
                if r.is_ok() {
                    if st
                        .conn
                        .as_ref()
                        .is_some_and(|conn| conn.peer_free_credit() > 0)
                    {
                        clear_credit_req = true;
                    } else if op == VIRTIO_VSOCK_OP_CREDIT_UPDATE {
                        zero_credit_update = true;
                    }
                }
                r
            } else {
                Ok(())
            };
            if clear_credit_req {
                st.credit_request_sent = false;
            }
            if zero_credit_update {
                // Keep blocked writers asleep without re-sending CREDIT_REQUEST in a loop
                // when the peer replies with unchanged zero credit.
                should_notify = false;
            }
            if op == VIRTIO_VSOCK_OP_RW && rx_res.is_err() {
                // Never leave a silent data gap in a stream after RX OOM, truncation, or
                // credit overflow: tear down the flow, detach from transport, set ECONNRESET,
                // and send RST.
                st.peer_shut_rd = true;
                st.peer_shut_wr = true;
                st.peer_closed = true;
                if st.connect_deadline_ns.take().is_some() {
                    cleared_connecting_gen = Some(st.connect_attempt_gen);
                }
                if st.so_error == 0 {
                    st.so_error = LINUX_ECONNRESET;
                }
                if st.connect_deferred_errno == 0 {
                    st.connect_deferred_errno = LINUX_ECONNRESET;
                }
                if let Some(conn) = st.conn.as_mut() {
                    conn.state = VsockConnState::Closed;
                }
                if st.connect_tx_in_flight {
                    st.connect_tx_deferred_teardown = true;
                } else {
                    st.remote_transport = false;
                    st.connect_tx_in_flight = true;
                    rx_rst_reservation = st.pending_rst_reservation.take();
                    reset_on_rx_error = true;
                }
            } else if op == VIRTIO_VSOCK_OP_RST {
                // Detach the reset tuple immediately unless an outbound REQUEST TX
                // is still in flight; in that case keep the tuple pinned in
                // `VSOCK_HOST_CONNS` until `sys_vsock_connect` finishes its TX window.
                let rst_errno = if was_connecting {
                    LINUX_ECONNREFUSED
                } else {
                    LINUX_ECONNRESET
                };
                st.remote_transport = false;
                st.peer_shut_rd = true;
                st.peer_shut_wr = true;
                st.peer_closed = true;
                if st.connect_deadline_ns.take().is_some() {
                    cleared_connecting_gen = Some(st.connect_attempt_gen);
                }
                if let Some(conn) = st.conn.as_mut() {
                    conn.state = VsockConnState::Closed;
                }
                if st.so_error == 0 {
                    st.so_error = rst_errno;
                }
                if st.connect_deferred_errno == 0 {
                    st.connect_deferred_errno = rst_errno;
                }
                if st.connect_tx_in_flight {
                    st.connect_tx_deferred_teardown = true;
                    st.connect_tx_skip_rst = true;
                } else {
                    rx_rst_reservation = st.pending_rst_reservation.take();
                    detach_host_conn = true;
                }
            }
        }
    }
    if let Some(attempt_gen) = cleared_connecting_gen {
        dec_vsock_connecting_count();
        unregister_pending_connect(ep.id, attempt_gen);
    }
    if detach_host_conn {
        drop(rx_rst_reservation);
        VSOCK_HOST_CONNS
            .lock()
            .retain(|(_, _, _, w)| w.upgrade().is_some_and(|e| !Arc::ptr_eq(&e, &ep)));
    } else if ack_clean_shutdown || reset_on_rx_error {
        drop(ep.connect_tx_lock.lock());
        send_host_rst_reserved(
            dst_cid,
            src_cid as u64,
            dst_port,
            src_port,
            rx_rst_reservation,
        );
        release_pinned_host_conn(&ep);
        ep.notify_waiters();
        return;
    } else {
        drop(rx_rst_reservation);
    }
    if reject_late_response {
        send_host_rst(dst_cid, src_cid as u64, dst_port, src_port, packet_gen);
        return;
    }
    if let Some(reply_hdr) = credit_reply {
        if let Some(transport) = virtio_vsock::host_transport() {
            ep.send_control(
                transport.as_ref(),
                packet_gen,
                target_attempt_gen,
                &reply_hdr,
            );
        }
    }
    if should_notify {
        ep.notify_waiters();
    }
}

/// File descriptor object backing an `AF_VSOCK` socket.
pub struct VsockSocketFile {
    pub cap_id: AtomicU64,
    pub endpoint: Arc<VsockEndpoint>,
}

impl VsockSocketFile {
    fn new(cap_id: cap::CapId, endpoint: Arc<VsockEndpoint>, nonblock: bool) -> Self {
        // lint-fetch-add: allow (bounded open handle refcount)
        endpoint.open_handles.fetch_add(1, Ordering::AcqRel);
        endpoint.nonblock.store(nonblock, Ordering::Release);
        Self {
            cap_id: AtomicU64::new(cap_id.raw()),
            endpoint,
        }
    }

    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(Ordering::Acquire))
    }

    pub(super) fn is_nonblock(&self) -> bool {
        self.endpoint.nonblock.load(Ordering::Acquire)
    }
}

impl Drop for VsockSocketFile {
    fn drop(&mut self) {
        let prev = self.endpoint.open_handles.fetch_sub(1, Ordering::AcqRel);
        if prev != 1 {
            return;
        }
        // Final open FD handle closed: mark endpoint closed under `state`,
        // unregister any listener/bound port, signal peer EOF/RST, and close
        // our own wait queue so no blocked readers/accepters stall.
        let (peer_strong, queued_accepts, remote_rst, pending_connect_gen, defer_tuple_cleanup) = {
            let mut st = self.endpoint.state.lock();
            st.closed = true;
            st.bound = false;
            st.listening = false;
            let peer = st.peer.take().and_then(|w| w.upgrade());
            let defer = st.connect_tx_in_flight;
            let rst_hdr = if defer {
                st.connect_tx_deferred_teardown = true;
                None
            } else if st.remote_transport {
                st.remote_transport = false;
                // Pin tuple in `VSOCK_HOST_CONNS` until our close RST is sent or
                // committed into our pre-reserved `VSOCK_PENDING_RSTS` slot.
                st.connect_tx_in_flight = true;
                let rst_res = st.pending_rst_reservation.take();
                Some((
                    VirtioVsockHdr {
                        src_cid: st
                            .conn
                            .as_ref()
                            .map(|c| c.local_cid)
                            .unwrap_or(st.local_cid as u64),
                        dst_cid: st.peer_cid as u64,
                        src_port: st.local_port,
                        dst_port: st.peer_port,
                        len: 0,
                        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                        op: VIRTIO_VSOCK_OP_RST,
                        flags: 0,
                        buf_alloc: 0,
                        fwd_cnt: 0,
                    },
                    rst_res,
                ))
            } else {
                None
            };
            let pending_gen = if st.connect_deadline_ns.take().is_some() {
                dec_vsock_connecting_count();
                Some(st.connect_attempt_gen)
            } else {
                None
            };
            if let Some(conn) = st.conn.as_mut() {
                conn.state = VsockConnState::Closed;
            }
            let queued = core::mem::replace(
                &mut st.accept_queue,
                AdmittedVec::new(HeapClass::SocketObject),
            );
            (peer, queued, rst_hdr, pending_gen, defer)
        };
        if let Some(attempt_gen) = pending_connect_gen {
            unregister_pending_connect(self.endpoint.id, attempt_gen);
        }
        VSOCK_LISTENERS.lock().retain(|(_, _, _, w)| {
            w.upgrade()
                .is_some_and(|e| !Arc::ptr_eq(&e, &self.endpoint))
        });
        if let Some((rst, rst_res)) = remote_rst {
            drop(self.endpoint.connect_tx_lock.lock());
            send_host_rst_reserved_hdr(&rst, rst_res);
            release_pinned_host_conn(&self.endpoint);
        } else if !defer_tuple_cleanup {
            VSOCK_BOUND_PORTS.lock().retain(|(_, _, _, w)| {
                w.upgrade()
                    .is_some_and(|e| !Arc::ptr_eq(&e, &self.endpoint))
            });
        }
        for pending in &queued_accepts {
            let (client_peer, pending_rst) = {
                let mut pst = pending.state.lock();
                let rst = if pst.remote_transport {
                    pst.remote_transport = false;
                    pst.connect_tx_in_flight = true;
                    let rst_res = pst.pending_rst_reservation.take();
                    Some((
                        pst.local_cid as u64,
                        pst.peer_cid as u64,
                        pst.local_port,
                        pst.peer_port,
                        rst_res,
                    ))
                } else {
                    None
                };
                (pst.peer.take().and_then(|w| w.upgrade()), rst)
            };
            if let Some((sc, dc, sp, dp, rst_res)) = pending_rst {
                drop(pending.connect_tx_lock.lock());
                send_host_rst_reserved(sc, dc, sp, dp, rst_res);
                release_pinned_host_conn(pending);
            }
            if let Some(client) = client_peer {
                notify_peer_closed(&client);
            }
        }
        if let Some(peer) = peer_strong {
            notify_peer_closed(&peer);
        }
        crate::epoll::detach_watches_for_wait_key(crate::wait_key::WaitKey::Vsock(
            self.endpoint.id,
        ));
        self.endpoint.wait_q.close();
        self.endpoint.wait_q.wake_all();
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Vsock(self.endpoint.id));
    }
}

fn notify_peer_shut_wr(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
        pst.peer_shut_wr = true;
    }
    peer.notify_waiters();
}

fn notify_peer_shut_rd(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
        pst.peer_shut_rd = true;
    }
    peer.notify_waiters();
}

fn notify_peer_closed(peer: &Arc<VsockEndpoint>) {
    {
        let mut pst = peer.state.lock();
        pst.peer_shut_rd = true;
        pst.peer_shut_wr = true;
        pst.peer_closed = true;
        pst.peer = None;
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
        self.endpoint
            .nonblock
            .store((flags & 0o4000) != 0, Ordering::Release);
        Ok(())
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        unsafe fn probe_vsock(ptr: *const ()) -> crate::poll::PollStatus {
            // SAFETY: borrow the weak count owned by the probe without consuming it.
            let weak = core::mem::ManuallyDrop::new(Weak::from_raw(ptr.cast::<VsockEndpoint>()));
            let Some(ep) = weak.upgrade() else {
                return crate::poll::PollStatus {
                    hup: true,
                    ..Default::default()
                };
            };
            let _ = expire_endpoint_if_overdue(&ep, false, false);
            let st = ep.state.lock();
            if st.closed {
                return crate::poll::PollStatus {
                    hup: true,
                    ..Default::default()
                };
            }
            st.poll_status()
        }
        unsafe fn clone_vsock(ptr: *const ()) -> *const () {
            // SAFETY: each cloned probe owns exactly one additional weak count.
            let weak = core::mem::ManuallyDrop::new(Weak::from_raw(ptr.cast::<VsockEndpoint>()));
            Weak::into_raw(Weak::clone(&weak)).cast()
        }
        unsafe fn drop_vsock(ptr: *const ()) {
            // SAFETY: consume this probe's weak count exactly once.
            drop(Weak::from_raw(ptr.cast::<VsockEndpoint>()));
        }
        let ptr = Weak::into_raw(Arc::downgrade(&self.endpoint)).cast();
        // SAFETY: the callbacks above use the same endpoint allocation and
        // only access its state after successfully upgrading the weak handle.
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                ptr,
                probe_vsock,
                probe_vsock,
                clone_vsock,
                drop_vsock,
            )
        };
        crate::poll::PollArm::Dyn {
            probe,
            write_end: false,
            wait_key: Some(crate::wait_key::WaitKey::Vsock(self.endpoint.id)),
        }
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        let status = {
            let st = self.endpoint.state.lock();
            // Never perform synchronous PCI RST or waiter notification while the
            // caller holds `FilesTable.lock()`; fall back to `poll_arm` on expiry.
            if st
                .conn
                .as_ref()
                .is_some_and(|c| c.state == VsockConnState::Connecting)
                && st
                    .connect_deadline_ns
                    .is_some_and(|d| crate::time::monotonic_ns() >= d)
            {
                return None;
            }
            st.poll_status()
        };
        let mut ready = 0u16;
        if status.readable {
            ready |= (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16;
        }
        if status.rdhup {
            ready |= crate::poll::POLLRDHUP as u16;
        }
        if status.writable {
            ready |= (crate::poll::POLLOUT | crate::poll::POLLWRNORM) as u16;
        }
        ready &= events;
        // POSIX/Linux poll(2): POLLERR and POLLHUP are always reported unconditionally.
        if status.err {
            ready |= crate::poll::POLLERR as u16;
        }
        if status.hup {
            ready |= crate::poll::POLLHUP as u16;
        }
        Some(ready)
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
    publish_vsock_fd_for_proc(None, endpoint, rights, nonblock, cloexec, run_socket_lsm)
        .map(|(fd, _)| fd)
}

fn publish_vsock_fd_for_proc(
    target_proc: Option<&ProcessArc>,
    endpoint: Arc<VsockEndpoint>,
    rights: cap::CapRights,
    nonblock: bool,
    cloexec: bool,
    run_socket_lsm: bool,
) -> Result<(usize, cap::CapId), SyscallError> {
    let process = match target_proc {
        Some(p) => Arc::clone(p),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            get_process(pid).ok_or(SyscallError::ESRCH)?
        }
    };
    let (pid, tgid, net_ns_id, cap_authority, credentials) = {
        let proc = process.lock();
        (
            proc.pid,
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
            Ok((fd as usize, cap_id))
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
    resolve_vsock_from_locked_proc_with_fallback(proc, vf, None)
}

pub(super) fn resolve_vsock_from_locked_proc_with_fallback(
    proc: &crate::process::Process,
    vf: &VsockSocketFile,
    fallback_cap: Option<&cap::CapEntry>,
) -> Result<ResolvedVsockFd, SyscallError> {
    let cap_id = vf.cap_id_val();
    let entry = match proc.capability_lookup(cap_id) {
        Ok(entry) => entry,
        Err(err) => match fallback_cap {
            Some(captured) => {
                cap::CapEntry::with_flags(captured.object.clone(), captured.rights, captured.flags)
            }
            None => return Err(cap_error_to_syscall(err)),
        },
    };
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

pub(super) fn try_vsock_from_file_for_proc(
    target_proc: Option<&ProcessArc>,
    fd_obj: &FileDescriptor,
    fallback_cap: Option<&cap::CapEntry>,
) -> Result<Option<ResolvedVsockFd>, SyscallError> {
    let Some(vf) = fd_obj.as_any().downcast_ref::<VsockSocketFile>() else {
        return Ok(None);
    };
    let owned_proc;
    let process = match target_proc {
        Some(p) => p,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            owned_proc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &owned_proc
        }
    };
    let proc = process.lock();
    Ok(Some(resolve_vsock_from_locked_proc_with_fallback(
        &proc,
        vf,
        fallback_cap,
    )?))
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
    let can_bind_privileged =
        crate::process::current_has_root_cap(crate::process::CAP_NET_BIND_SERVICE)
            || crate::current_has_cap_rights(cap::CapRights::NET_BIND_SERVICE);
    sys_vsock_bind_raw(resolved, &raw, can_bind_privileged)
}

pub(super) fn sys_vsock_bind_for_process(
    process_arc: &ProcessArc,
    resolved: &ResolvedVsockFd,
    addr_ptr: usize,
    addrlen: u32,
    copy_addr: &mut dyn FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    if !resolved.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    if addr_ptr == 0 || (addrlen as usize) < SOCKADDR_VM_LEN {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; SOCKADDR_VM_LEN];
    copy_addr(addr_ptr, &mut raw)?;
    let can_bind_privileged = {
        let proc = process_arc.lock();
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let root_cap =
            proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_NET_BIND_SERVICE);
        drop(creds);
        root_cap || proc.has_cap_rights(cap::CapRights::NET_BIND_SERVICE)
    };
    sys_vsock_bind_raw(resolved, &raw, can_bind_privileged)
}

fn sys_vsock_bind_raw(
    resolved: &ResolvedVsockFd,
    raw: &[u8; SOCKADDR_VM_LEN],
    can_bind_privileged: bool,
) -> SyscallResult {
    let svm = SockAddrVm::decode(raw)?;
    let _ = expire_endpoint_if_overdue(&resolved.endpoint, false, false);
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
    // P-7: Privileged vsock port binding requires root-ns CAP_NET_BIND_SERVICE
    // or CapRights::NET_BIND_SERVICE (never bare euid == 0).
    if port < VSOCK_PRIVILEGED_PORT_LIMIT && !can_bind_privileged {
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
    let is_ephemeral = svm.port == VMADDR_PORT_ANY;
    let mut bound_ports = VSOCK_BOUND_PORTS.lock();
    // Revalidate the bind CID and derive wildcard's effective CID under
    // `VSOCK_BOUND_PORTS` (the same lock held by `notify_host_transport_reset`)
    // so a concurrent guest CID migration can never commit an obsolete bind key.
    let live_local_cid = virtio_vsock::local_cid() as u32;
    if svm.cid != VMADDR_CID_ANY && svm.cid != VMADDR_CID_LOCAL as u32 && svm.cid != live_local_cid
    {
        return Err(SyscallError::EADDRNOTAVAIL);
    }
    let bind_cid = if svm.cid == VMADDR_CID_ANY {
        live_local_cid
    } else {
        svm.cid
    };
    bound_ports.retain(|(_, _, _, w)| w.strong_count() > 0);
    let chosen_port = if is_ephemeral {
        let mut picked = None;
        for _ in 0..16_384 {
            let cand = virtio_vsock::alloc_ephemeral_port();
            let in_use = bound_ports.iter().any(|(ns, c, p, w)| {
                *ns == ns_id
                    && *p == cand
                    && (*c == bind_cid || *c == VMADDR_CID_ANY || bind_cid == VMADDR_CID_ANY)
                    && w.upgrade()
                        .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
            });
            if !in_use {
                picked = Some(cand);
                break;
            }
        }
        picked.ok_or(SyscallError::EADDRINUSE)?
    } else {
        if bound_ports.iter().any(|(ns, c, p, w)| {
            *ns == ns_id
                && *p == port
                && (*c == bind_cid || *c == VMADDR_CID_ANY || bind_cid == VMADDR_CID_ANY)
                && w.upgrade()
                    .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
        }) {
            return Err(SyscallError::EADDRINUSE);
        }
        port
    };
    let mut st = resolved.endpoint.state.lock();
    if st.closed {
        return Err(SyscallError::EBADF);
    }
    if st.bound {
        return Err(SyscallError::EINVAL);
    }
    bound_ports
        .try_reserve_for(1, &resolved.endpoint.object_charge)
        .map_err(|_| SyscallError::ENOMEM)?;
    assert!(bound_ports
        .push_reserved((
            ns_id,
            bind_cid,
            chosen_port,
            Arc::downgrade(&resolved.endpoint),
        ))
        .is_ok());
    st.local_cid = bind_cid;
    st.bind_scope_cid = svm.cid;
    st.local_port = chosen_port;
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
    listeners.retain(|(_, _, _, w)| w.strong_count() > 0);
    let mut st = resolved.endpoint.state.lock();
    if st.closed {
        return Err(SyscallError::EBADF);
    }
    if !st.bound {
        return Err(SyscallError::EINVAL);
    }
    if st.conn.is_some() {
        return Err(SyscallError::EINVAL);
    }
    let port = st.local_port;
    let scope_cid = st.bind_scope_cid;
    let externally_visible = scope_cid != VMADDR_CID_LOCAL as u32;
    let conflict = listeners.iter().any(|(ns, sc, p, w)| {
        let Some(existing) = w.upgrade() else {
            return false;
        };
        if *p != port || Arc::ptr_eq(&existing, &resolved.endpoint) {
            return false;
        }
        // Within the same namespace, overlapping CID scopes on the same port collide.
        if *ns == ns_id
            && (*sc == scope_cid || *sc == VMADDR_CID_ANY || scope_cid == VMADDR_CID_ANY)
        {
            return true;
        }
        // Across namespaces, enforce a single host-visible listener per (guest CID, port).
        externally_visible && *sc != VMADDR_CID_LOCAL as u32
    });
    if conflict {
        return Err(SyscallError::EADDRINUSE);
    }
    // Admit the full bounded backlog before publishing the listener. Host
    // receive and accept rollback both reuse the listener's reserved slots.
    let additional = eff_backlog.saturating_sub(st.accept_queue.len());
    st.accept_queue
        .try_reserve_for(additional, &resolved.endpoint.object_charge)
        .map_err(|_| SyscallError::ENOMEM)?;
    if !listeners.iter().any(|(_, _, _, w)| {
        w.upgrade()
            .is_some_and(|e| Arc::ptr_eq(&e, &resolved.endpoint))
    }) {
        listeners
            .try_reserve_for(1, &resolved.endpoint.object_charge)
            .map_err(|_| SyscallError::ENOMEM)?;
        assert!(listeners
            .push_reserved((ns_id, scope_cid, port, Arc::downgrade(&resolved.endpoint)))
            .is_ok());
    }
    st.listening = true;
    st.backlog = eff_backlog;
    // Clear any leftover peer/shutdown state from a previously failed connect
    // attempt so the new listener never reports spurious POLLHUP/POLLRDHUP.
    st.peer_closed = false;
    st.peer_shut_wr = false;
    st.peer_shut_rd = false;
    st.shut_rd = false;
    st.shut_wr = false;
    st.so_error = 0;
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

    let _ = expire_endpoint_if_overdue(&resolved.endpoint, false, false);
    let local_cid = virtio_vsock::local_cid() as u32;
    let ns_id = resolved.endpoint.net_ns_id;
    let is_local = svm.cid == VMADDR_CID_LOCAL as u32 || svm.cid == local_cid;
    if !is_local {
        // Non-local / host CID connection requires a live VirtIO-vsock PCI transport.
        let Some(transport) = virtio_vsock::host_transport() else {
            return Err(SyscallError::ENETUNREACH);
        };
        // Atomically reserve an unused ephemeral port (when unbound) in `VSOCK_BOUND_PORTS`
        // and verify global `(local_port, peer_cid, peer_port)` uniqueness in `VSOCK_HOST_CONNS`
        // across all namespaces before registering the remote connection.
        let (req_hdr, auto_bound_port, deadline_ns, attempt_gen, old_rst_res) = {
            let mut bound_ports = VSOCK_BOUND_PORTS.lock();
            bound_ports.retain(|(_, _, _, w)| w.strong_count() > 0);
            let mut conns = VSOCK_HOST_CONNS.lock();
            conns.retain(|(_, _, _, w)| w.strong_count() > 0);
            let mut pending_connects = VSOCK_PENDING_CONNECTS.lock();
            pending_connects.retain(|(_, _, w)| w.strong_count() > 0);
            // Sample `local_cid` and `VSOCK_TRANSPORT_GEN` together under the
            // same registration locks held by `notify_host_transport_reset` so
            // an outgoing REQUEST can never pair an old CID with a new generation.
            let local_cid = virtio_vsock::local_cid() as u32;
            let cur_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
            if svm.cid == local_cid {
                return Err(SyscallError::EAGAIN);
            }
            // Acquire `VSOCK_PENDING_RSTS` strictly BEFORE `endpoint.state` to
            // preserve canonical global lock order.
            let mut pending_rsts = VSOCK_PENDING_RSTS.lock();
            let mut st = resolved.endpoint.state.lock();
            if st.closed {
                return Err(SyscallError::EBADF);
            }
            if st.listening {
                return Err(SyscallError::EINVAL);
            }
            if st.connect_tx_in_flight {
                return Err(SyscallError::EALREADY);
            }
            if let Some(ref existing) = st.conn {
                return match existing.state {
                    VsockConnState::Connecting => Err(SyscallError::EALREADY),
                    _ => Err(SyscallError::EISCONN),
                };
            }
            if st.peer.is_some() || st.remote_transport {
                return Err(SyscallError::EISCONN);
            }
            // Reserve all registry slots (including a guaranteed pending-RST
            // slot retained for the full lifetime of the host connection)
            // fallibly before mutating endpoint state.
            conns
                .try_reserve_for(1, &resolved.endpoint.object_charge)
                .map_err(|_| SyscallError::ENOMEM)?;
            pending_connects
                .try_reserve_for(1, &resolved.endpoint.object_charge)
                .map_err(|_| SyscallError::ENOMEM)?;
            if !st.bound {
                bound_ports
                    .try_reserve_for(1, &resolved.endpoint.object_charge)
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            let (client_port, auto_bound) = if st.bound {
                let p = st.local_port;
                let dup = conns
                    .iter()
                    .any(|(lp, pc, pp, _)| *lp == p && *pc == svm.cid && *pp == svm.port);
                let rst_conflict = pending_rsts.has_tuple_conflict(p, svm.cid, svm.port);
                if dup || rst_conflict {
                    return Err(SyscallError::EADDRINUSE);
                }
                (p, false)
            } else {
                let mut picked = None;
                for _ in 0..16_384 {
                    let cand = virtio_vsock::alloc_ephemeral_port();
                    let bound_conflict = bound_ports.iter().any(|(ns, c, p, _)| {
                        *ns == ns_id && *p == cand && (*c == local_cid || *c == VMADDR_CID_ANY)
                    });
                    let host_conflict = conns
                        .iter()
                        .any(|(lp, pc, pp, _)| *lp == cand && *pc == svm.cid && *pp == svm.port);
                    let rst_conflict = pending_rsts.has_tuple_conflict(cand, svm.cid, svm.port);
                    if !bound_conflict && !host_conflict && !rst_conflict {
                        picked = Some(cand);
                        break;
                    }
                }
                let p = picked.ok_or(SyscallError::EADDRNOTAVAIL)?;
                (p, true)
            };
            // Reserve the pending-RST slot strictly AFTER all fallible port
            // validation checks so no early return can drop `rst_res` while
            // `pending_rsts` is still locked.
            let rst_res = pending_rsts.try_reserve_slot(&resolved.endpoint.object_charge)?;
            let old_rst = st.pending_rst_reservation.replace(rst_res);
            if auto_bound {
                assert!(bound_ports
                    .push_reserved((
                        ns_id,
                        local_cid,
                        client_port,
                        Arc::downgrade(&resolved.endpoint)
                    ))
                    .is_ok());
                st.local_cid = local_cid;
                st.local_port = client_port;
                st.bound = true;
            }
            let client_conn =
                VsockConnection::new(local_cid as u64, client_port, svm.cid as u64, svm.port);
            let req_hdr = client_conn.build_connect_request();
            let deadline_ns = crate::time::monotonic_ns().saturating_add(VSOCK_CONNECT_TIMEOUT_NS);
            st.peer_cid = svm.cid;
            st.peer_port = svm.port;
            st.conn = Some(client_conn);
            st.remote_transport = true;
            st.shut_rd = false;
            st.shut_wr = false;
            st.credit_request_sent = false;
            st.peer_shut_wr = false;
            st.peer_shut_rd = false;
            st.peer_closed = false;
            st.so_error = 0;
            resolved
                .endpoint
                .pending_control
                .store(0, Ordering::Release);
            st.connect_deadline_ns = Some(deadline_ns);
            st.connect_attempt_gen = st.connect_attempt_gen.wrapping_add(1).max(1);
            let attempt_gen = st.connect_attempt_gen;
            resolved
                .endpoint
                .connect_attempt_gen_atomic
                .store(attempt_gen, Ordering::Release);
            st.connect_tx_in_flight = true;
            st.connect_req_sent = false;
            st.connect_established = false;
            st.connect_min_rx_epoch = 0;
            st.connect_min_rw_epoch = 0;
            st.connect_tx_deferred_teardown = false;
            st.connect_tx_skip_rst = false;
            st.connect_deferred_errno = 0;
            // lint-fetch-add: allow (bounded by active connecting VSOCK sockets)
            VSOCK_CONNECTING_COUNT.fetch_add(1, Ordering::AcqRel);
            resolved
                .endpoint
                .transport_gen
                .store(cur_gen, Ordering::Release);
            let ep_id = resolved.endpoint.id;
            let ins_pos = pending_connects.partition_point(|(id, _, _)| *id < ep_id);
            assert!(pending_connects
                .push_reserved((ep_id, attempt_gen, Arc::downgrade(&resolved.endpoint)))
                .is_ok());
            pending_connects[ins_pos..].rotate_right(1);
            assert!(conns
                .push_reserved((
                    client_port,
                    svm.cid,
                    svm.port,
                    Arc::downgrade(&resolved.endpoint),
                ))
                .is_ok());
            (req_hdr, auto_bound, deadline_ns, attempt_gen, old_rst)
        };
        drop(old_rst_res);
        let epoch_before_send = resolved.endpoint.wait_q.wake_epoch();
        // Send REQUEST under `VSOCK_TRANSPORT_TX_GATE.read()` and the
        // per-endpoint `connect_tx_lock` so a concurrent transport reset or
        // same-generation peer RST either beats TX (handled by the single
        // pre-TX cleanup path below) or is ordered after TX into the post-TX
        // compensating-RST path.
        enum PreTxSendResult {
            Sent,
            WouldBlock,
            TransportErr,
            Aborted,
        }
        let send_res = {
            let _tx_gate = VSOCK_TRANSPORT_TX_GATE.read();
            let _connect_tx_guard = resolved.endpoint.connect_tx_lock.lock();
            // Serialize initial REQUEST TX + `connect_req_sent = true` against
            // concurrent rejection RST checks (`VSOCK_PENDING_RSTS`) so a
            // racing rejection RST can never observe `!connect_req_sent` and
            // then transmit/queue an RST after our REQUEST hits the wire.
            let pending_rsts = VSOCK_PENDING_RSTS.lock();
            let aborted_before_tx = resolved.endpoint.transport_gen.load(Ordering::Acquire)
                != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire)
                || {
                    let st = resolved.endpoint.state.lock();
                    st.closed
                        || st.connect_tx_deferred_teardown
                        || !st
                            .conn
                            .as_ref()
                            .is_some_and(|c| c.state == VsockConnState::Connecting)
                };
            if aborted_before_tx {
                PreTxSendResult::Aborted
            } else if pending_rsts.has_tuple_conflict(req_hdr.src_port, svm.cid, svm.port) {
                PreTxSendResult::WouldBlock
            } else {
                match transport.try_send_packet_with_rx_epoch(&req_hdr, &[]) {
                    Ok(Some(min_rx_epoch)) => {
                        let mut st = resolved.endpoint.state.lock();
                        st.connect_req_sent = true;
                        st.connect_min_rx_epoch = min_rx_epoch;
                        PreTxSendResult::Sent
                    }
                    Ok(None) => PreTxSendResult::WouldBlock,
                    Err(()) => PreTxSendResult::TransportErr,
                }
            }
        };
        if !matches!(send_res, PreTxSendResult::Sent) {
            // Clean up registries and endpoint state atomically under canonical
            // lock order (`VSOCK_BOUND_PORTS` -> `VSOCK_HOST_CONNS` ->
            // `VSOCK_PENDING_CONNECTS` -> `endpoint.state`) so a concurrent
            // bind/connect can never slip in and get unregistered.
            let (err, dropped_rst) = {
                let mut bound_ports = VSOCK_BOUND_PORTS.lock();
                let mut conns = VSOCK_HOST_CONNS.lock();
                let mut pending_connects = VSOCK_PENDING_CONNECTS.lock();
                let mut st = resolved.endpoint.state.lock();
                let transport_reset = resolved.endpoint.transport_gen.load(Ordering::Acquire)
                    != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
                let deferred = st.connect_tx_deferred_teardown;
                let deferred_errno = if st.connect_deferred_errno != 0 {
                    st.connect_deferred_errno
                } else {
                    st.so_error
                };
                let was_closed = st.closed;
                st.connect_tx_in_flight = false;
                st.connect_req_sent = false;
                st.connect_established = false;
                st.connect_tx_deferred_teardown = false;
                st.connect_tx_skip_rst = false;
                st.connect_deferred_errno = 0;
                let dropped_rst = st.pending_rst_reservation.take();
                let pending = st.connect_deadline_ns.take().is_some();
                if pending {
                    dec_vsock_connecting_count();
                }
                pending_connects.retain(|(id, gen, w)| {
                    !(*id == resolved.endpoint.id && *gen == attempt_gen) && w.strong_count() > 0
                });
                conns.retain(|(_, _, _, w)| {
                    w.upgrade()
                        .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
                });
                st.conn = None;
                st.rx_charge = None;
                st.remote_transport = false;
                st.shut_rd = false;
                st.shut_wr = false;
                st.credit_request_sent = false;
                resolved
                    .endpoint
                    .pending_control
                    .store(0, Ordering::Release);
                let (err, keep_auto_bound) = if was_closed {
                    st.peer_shut_rd = true;
                    st.peer_shut_wr = true;
                    st.peer_closed = true;
                    (SyscallError::EBADF, false)
                } else if transport_reset {
                    st.peer_shut_rd = true;
                    st.peer_shut_wr = true;
                    st.peer_closed = true;
                    if st.so_error == 0 {
                        st.so_error = LINUX_ECONNRESET;
                    }
                    (SyscallError::ECONNRESET, false)
                } else if deferred {
                    st.peer_shut_rd = true;
                    st.peer_shut_wr = true;
                    st.peer_closed = true;
                    if deferred_errno == LINUX_ECONNREFUSED {
                        (SyscallError::ECONNREFUSED, false)
                    } else if deferred_errno == LINUX_ECONNRESET {
                        (SyscallError::ECONNRESET, false)
                    } else {
                        (SyscallError::ETIMEDOUT, true)
                    }
                } else if matches!(send_res, PreTxSendResult::Aborted) {
                    st.peer_shut_rd = true;
                    st.peer_shut_wr = true;
                    st.peer_closed = true;
                    (SyscallError::ECONNREFUSED, false)
                } else if matches!(send_res, PreTxSendResult::TransportErr) {
                    (SyscallError::ENETUNREACH, false)
                } else {
                    (SyscallError::EAGAIN, false)
                };
                if was_closed || (!keep_auto_bound && auto_bound_port) {
                    bound_ports.retain(|(_, _, _, w)| {
                        w.upgrade()
                            .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
                    });
                    if !was_closed {
                        st.bound = false;
                        st.local_port = 0;
                    }
                }
                (err, dropped_rst)
            };
            drop(dropped_rst);
            resolved.endpoint.notify_waiters();
            return Err(err);
        }
        // Complete TX window: if final close, timeout expiry, peer RST, or a
        // transport reset occurred while `REQUEST` was being transmitted, keep
        // `connect_tx_in_flight = true` (pinning the tuple exclusively in
        // `VSOCK_HOST_CONNS` even across a concurrent transport reset) until
        // the compensating `RST` has been transmitted or committed into our
        // pre-reserved `VSOCK_PENDING_RSTS` slot.
        enum PostTxOutcome {
            Continue,
            CleanShutdownRst(Option<PendingRstReservation>),
            EstablishedTeardown(Option<PendingRstReservation>, bool),
            Abort(SyscallError, Option<PendingRstReservation>, bool),
        }
        let post_tx = {
            let mut st = resolved.endpoint.state.lock();
            let transport_reset = resolved.endpoint.transport_gen.load(Ordering::Acquire)
                != VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
            if st.connect_established
                && !st.closed
                && (st.connect_tx_deferred_teardown || transport_reset)
            {
                // Handshake already succeeded (`RESPONSE` arrived) before a
                // peer `RST`, RX error, or transport reset occurred during the
                // post-TX window. Preserve `st.conn` (and any already-buffered
                // RX payload) and let `connect()` report success while still
                // finishing tuple teardown and any required RST.
                let skip_rst = transport_reset || st.connect_tx_skip_rst;
                if transport_reset {
                    st.peer_shut_rd = true;
                    st.peer_shut_wr = true;
                    st.peer_closed = true;
                    if st.so_error == 0 {
                        st.so_error = LINUX_ECONNRESET;
                    }
                    if let Some(conn) = st.conn.as_mut() {
                        conn.state = VsockConnState::Closed;
                    }
                }
                st.connect_tx_deferred_teardown = false;
                st.connect_tx_skip_rst = false;
                st.connect_deferred_errno = 0;
                st.remote_transport = false;
                let rst_res = st.pending_rst_reservation.take();
                PostTxOutcome::EstablishedTeardown(rst_res, skip_rst)
            } else if st.closed || st.connect_tx_deferred_teardown || transport_reset {
                let deferred_errno = if st.connect_deferred_errno != 0 {
                    st.connect_deferred_errno
                } else {
                    st.so_error
                };
                let skip_rst = st.connect_tx_skip_rst;
                st.connect_tx_deferred_teardown = false;
                st.connect_tx_skip_rst = false;
                st.connect_deferred_errno = 0;
                st.remote_transport = false;
                st.peer_shut_rd = true;
                st.peer_shut_wr = true;
                st.peer_closed = true;
                let rst_res = st.pending_rst_reservation.take();
                if st.connect_deadline_ns.take().is_some() {
                    dec_vsock_connecting_count();
                }
                if let Some(conn) = st.conn.as_mut() {
                    conn.state = VsockConnState::Closed;
                }
                let err = if st.closed {
                    SyscallError::EBADF
                } else if transport_reset {
                    if st.so_error == 0 {
                        st.so_error = LINUX_ECONNRESET;
                    }
                    SyscallError::ECONNRESET
                } else if deferred_errno == LINUX_ECONNREFUSED {
                    SyscallError::ECONNREFUSED
                } else if deferred_errno == LINUX_ECONNRESET {
                    SyscallError::ECONNRESET
                } else {
                    SyscallError::ETIMEDOUT
                };
                PostTxOutcome::Abort(err, rst_res, skip_rst)
            } else if st.remote_transport
                && st.peer_shut_rd
                && st.peer_shut_wr
                && st.conn.as_ref().is_none_or(|c| c.rx_available() == 0)
            {
                // Handshake already succeeded (`RESPONSE` arrived) and buffered
                // RX bytes were drained via `recv` or `shutdown(SHUT_RD)` while
                // `connect_tx_in_flight` was held. Complete the deferred clean
                // disconnect RST before releasing the tuple pin, while still
                // letting `connect()` report success.
                st.remote_transport = false;
                let rst_res = st.pending_rst_reservation.take();
                PostTxOutcome::CleanShutdownRst(rst_res)
            } else {
                st.connect_tx_in_flight = false;
                PostTxOutcome::Continue
            }
        };
        match post_tx {
            PostTxOutcome::Continue => {}
            PostTxOutcome::CleanShutdownRst(rst_res) => {
                drop(resolved.endpoint.connect_tx_lock.lock());
                let rst = VirtioVsockHdr {
                    src_cid: req_hdr.src_cid,
                    dst_cid: req_hdr.dst_cid,
                    src_port: req_hdr.src_port,
                    dst_port: req_hdr.dst_port,
                    len: 0,
                    sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                    op: VIRTIO_VSOCK_OP_RST,
                    flags: 0,
                    buf_alloc: 0,
                    fwd_cnt: 0,
                };
                send_host_rst_reserved_hdr(&rst, rst_res);
                release_pinned_host_conn(&resolved.endpoint);
                resolved.endpoint.notify_waiters();
                return Ok(0);
            }
            PostTxOutcome::EstablishedTeardown(rst_res, skip_rst) => {
                drop(resolved.endpoint.connect_tx_lock.lock());
                if !skip_rst {
                    let rst = VirtioVsockHdr {
                        src_cid: req_hdr.src_cid,
                        dst_cid: req_hdr.dst_cid,
                        src_port: req_hdr.src_port,
                        dst_port: req_hdr.dst_port,
                        len: 0,
                        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                        op: VIRTIO_VSOCK_OP_RST,
                        flags: 0,
                        buf_alloc: 0,
                        fwd_cnt: 0,
                    };
                    send_host_rst_reserved_hdr(&rst, rst_res);
                } else {
                    drop(rst_res);
                }
                release_pinned_host_conn(&resolved.endpoint);
                resolved.endpoint.notify_waiters();
                return Ok(0);
            }
            PostTxOutcome::Abort(err, rst_res, skip_rst) => {
                drop(resolved.endpoint.connect_tx_lock.lock());
                if !skip_rst {
                    let rst = VirtioVsockHdr {
                        src_cid: req_hdr.src_cid,
                        dst_cid: req_hdr.dst_cid,
                        src_port: req_hdr.src_port,
                        dst_port: req_hdr.dst_port,
                        len: 0,
                        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                        op: VIRTIO_VSOCK_OP_RST,
                        flags: 0,
                        buf_alloc: 0,
                        fwd_cnt: 0,
                    };
                    send_host_rst_reserved_hdr(&rst, rst_res);
                } else {
                    drop(rst_res);
                }
                {
                    let mut bound_ports = VSOCK_BOUND_PORTS.lock();
                    let mut conns = VSOCK_HOST_CONNS.lock();
                    let mut pending_connects = VSOCK_PENDING_CONNECTS.lock();
                    let mut st = resolved.endpoint.state.lock();
                    let was_closed = st.closed;
                    st.connect_tx_in_flight = false;
                    st.connect_req_sent = false;
                    st.connect_established = false;
                    st.connect_tx_deferred_teardown = false;
                    st.conn = None;
                    st.rx_charge = None;
                    st.shut_rd = false;
                    st.shut_wr = false;
                    st.credit_request_sent = false;
                    st.so_error = 0;
                    resolved
                        .endpoint
                        .pending_control
                        .store(0, Ordering::Release);
                    pending_connects.retain(|(id, gen, w)| {
                        !(*id == resolved.endpoint.id && *gen == attempt_gen)
                            && w.strong_count() > 0
                    });
                    conns.retain(|(_, _, _, w)| {
                        w.upgrade()
                            .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
                    });
                    if was_closed || (auto_bound_port && err != SyscallError::ETIMEDOUT) {
                        bound_ports.retain(|(_, _, _, w)| {
                            w.upgrade()
                                .is_some_and(|e| !Arc::ptr_eq(&e, &resolved.endpoint))
                        });
                        if !was_closed {
                            st.bound = false;
                            st.local_port = 0;
                        }
                    }
                }
                resolved.endpoint.notify_waiters();
                return Err(err);
            }
        }
        if resolved.nonblock {
            return Err(SyscallError::EINPROGRESS);
        }
        // Wait for host RESPONSE or RST via `deliver_host_vsock_packet`.
        let mut epoch = epoch_before_send;
        loop {
            transport.poll_rx();
            {
                let mut st = resolved.endpoint.state.lock();
                if st.closed {
                    return Err(SyscallError::EBADF);
                }
                if st.connect_established {
                    if st
                        .conn
                        .as_ref()
                        .is_some_and(|c| c.state == VsockConnState::Connected)
                    {
                        st.so_error = 0;
                    }
                    return Ok(0);
                }
                if let Some(conn) = st.conn.as_ref() {
                    if conn.state == VsockConnState::Connected {
                        st.so_error = 0;
                        st.connect_deferred_errno = 0;
                        return Ok(0);
                    }
                    if conn.state == VsockConnState::Closed || st.peer_closed {
                        let raw_err = if st.so_error != 0 {
                            st.so_error
                        } else {
                            st.connect_deferred_errno
                        };
                        let err = if raw_err != 0 {
                            vsock_so_error_to_syscall(raw_err)
                        } else {
                            SyscallError::ECONNREFUSED
                        };
                        st.so_error = 0;
                        st.connect_deferred_errno = 0;
                        return Err(err);
                    }
                } else {
                    let raw_err = if st.so_error != 0 {
                        st.so_error
                    } else {
                        st.connect_deferred_errno
                    };
                    let err = if raw_err != 0 {
                        vsock_so_error_to_syscall(raw_err)
                    } else {
                        SyscallError::ECONNREFUSED
                    };
                    st.so_error = 0;
                    st.connect_deferred_errno = 0;
                    return Err(err);
                }
            }
            let now = crate::time::monotonic_ns();
            let map_expire_outcome = |outcome: ExpireOutcome| -> Result<usize, SyscallError> {
                match outcome {
                    ExpireOutcome::AlreadyConnected => Ok(0),
                    ExpireOutcome::AlreadyClosed(err) => {
                        if resolved.endpoint.state.lock().closed {
                            Err(SyscallError::EBADF)
                        } else if err != 0 {
                            Err(vsock_so_error_to_syscall(err))
                        } else {
                            Err(SyscallError::ECONNREFUSED)
                        }
                    }
                    ExpireOutcome::Expired | ExpireOutcome::StillPending => {
                        if resolved.endpoint.state.lock().closed {
                            Err(SyscallError::EBADF)
                        } else {
                            Err(SyscallError::ETIMEDOUT)
                        }
                    }
                }
            };
            if now >= deadline_ns {
                return map_expire_outcome(expire_endpoint_if_overdue(
                    &resolved.endpoint,
                    true,
                    true,
                ));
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
                net::WaitOutcome::TimedOut => {
                    if resolved.endpoint.state.lock().closed {
                        return Err(SyscallError::EBADF);
                    }
                    return map_expire_outcome(expire_endpoint_if_overdue(
                        &resolved.endpoint,
                        true,
                        true,
                    ));
                }
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => {
                    return Err(if resolved.endpoint.state.lock().closed {
                        SyscallError::EBADF
                    } else {
                        SyscallError::ECONNREFUSED
                    });
                }
                net::WaitOutcome::NoProcess => return Err(SyscallError::EINPROGRESS),
            }
        }
    }

    let listener = {
        let mut listeners = VSOCK_LISTENERS.lock();
        listeners.retain(|(_, _, _, w)| w.strong_count() > 0);
        listeners.iter().find_map(|(ns, sc, p, w)| {
            if *ns == ns_id && *p == svm.port && (*sc == VMADDR_CID_ANY || *sc == svm.cid) {
                w.upgrade()
            } else {
                None
            }
        })
    }
    .ok_or(SyscallError::ECONNREFUSED)?;

    // Atomically validate the client is unconnected and reserve a `Connecting`
    // state + ephemeral port so concurrent `connect()` calls on the same FD
    // receive `EALREADY`/`EISCONN` instead of clobbering a live peer.
    let (client_port, auto_bound_port, live_local_cid, orig_local_cid) = {
        let mut bound_ports = VSOCK_BOUND_PORTS.lock();
        bound_ports.retain(|(_, _, _, w)| w.strong_count() > 0);
        // Re-sample guest CID under `VSOCK_BOUND_PORTS` so a concurrent
        // CID-changing transport reset cannot leave a stale local CID key
        // or establish a local loopback connection against an obsolete CID.
        let live_local_cid = virtio_vsock::local_cid() as u32;
        if svm.cid != VMADDR_CID_LOCAL as u32 && svm.cid != live_local_cid {
            return Err(SyscallError::EAGAIN);
        }
        let mut st = resolved.endpoint.state.lock();
        if st.closed {
            return Err(SyscallError::EBADF);
        }
        if st.listening {
            return Err(SyscallError::EINVAL);
        }
        if st.connect_tx_in_flight {
            return Err(SyscallError::EALREADY);
        }
        if let Some(ref existing) = st.conn {
            return match existing.state {
                VsockConnState::Connecting => Err(SyscallError::EALREADY),
                _ => Err(SyscallError::EISCONN),
            };
        }
        if st.peer.is_some() || st.remote_transport {
            return Err(SyscallError::EISCONN);
        }
        let auto_bound = if !st.bound {
            bound_ports
                .try_reserve_for(1, &resolved.endpoint.object_charge)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut picked = None;
            for _ in 0..16_384 {
                let cand = virtio_vsock::alloc_ephemeral_port();
                let conflict = bound_ports.iter().any(|(ns, c, p, _)| {
                    *ns == ns_id && *p == cand && (*c == live_local_cid || *c == VMADDR_CID_ANY)
                });
                if !conflict {
                    picked = Some(cand);
                    break;
                }
            }
            let p = picked.ok_or(SyscallError::EADDRNOTAVAIL)?;
            assert!(bound_ports
                .push_reserved((ns_id, live_local_cid, p, Arc::downgrade(&resolved.endpoint)))
                .is_ok());
            st.local_cid = live_local_cid;
            st.bind_scope_cid = live_local_cid;
            st.local_port = p;
            st.bound = true;
            true
        } else {
            false
        };
        let mut connecting = VsockConnection::new(
            live_local_cid as u64,
            st.local_port,
            svm.cid as u64,
            svm.port,
        );
        connecting.state = VsockConnState::Connecting;
        // Publish target peer metadata alongside the new attempt generation so
        // concurrent `lsm_ctx_with_attempt` callers never pair old peer metadata
        // with the new generation.
        st.peer_cid = svm.cid;
        st.peer_port = svm.port;
        st.conn = Some(connecting);
        st.connect_attempt_gen = st.connect_attempt_gen.wrapping_add(1).max(1);
        resolved
            .endpoint
            .connect_attempt_gen_atomic
            .store(st.connect_attempt_gen, Ordering::Release);
        (st.local_port, auto_bound, live_local_cid, st.local_cid)
    };

    let rollback_local_connect = |ep: &Arc<VsockEndpoint>, unbind: bool| {
        if unbind {
            VSOCK_BOUND_PORTS
                .lock()
                .retain(|(_, _, _, w)| w.upgrade().is_some_and(|e| !Arc::ptr_eq(&e, ep)));
        }
        {
            let mut st = ep.state.lock();
            st.peer_cid = VMADDR_CID_ANY;
            st.peer_port = VMADDR_PORT_ANY;
            st.conn = None;
            st.rx_charge = None;
            st.peer = None;
            if unbind {
                st.bound = false;
                st.local_port = 0;
            }
        }
        ep.notify_waiters();
    };

    // Establish credit-tracked bidirectional VsockConnection handshake using VirtioVsockHdr.
    let mut client_conn =
        VsockConnection::new(live_local_cid as u64, client_port, svm.cid as u64, svm.port);
    let _req_hdr = client_conn.build_connect_request();

    let mut server_conn =
        VsockConnection::new(svm.cid as u64, svm.port, live_local_cid as u64, client_port);
    let server_resp = VirtioVsockHdr {
        src_cid: svm.cid as u64,
        dst_cid: live_local_cid as u64,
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
        src_cid: live_local_cid as u64,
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
    if client_conn.on_rx_packet(&server_resp, &[]).is_err()
        || server_conn.on_rx_packet(&client_ack, &[]).is_err()
    {
        rollback_local_connect(&resolved.endpoint, auto_bound_port);
        return Err(SyscallError::ECONNREFUSED);
    }

    // Acyclic peer wiring: both endpoints store `Weak<VsockEndpoint>` to their peer.
    let server_ep = match VsockEndpoint::accepted(
        &listener,
        VsockSocketState {
            local_cid: svm.cid,
            bind_scope_cid: svm.cid,
            local_port: svm.port,
            peer_cid: live_local_cid,
            peer_port: client_port,
            bound: true,
            listening: false,
            closed: false,
            connect_tx_in_flight: false,
            connect_req_sent: false,
            connect_established: true,
            connect_min_rx_epoch: 0,
            connect_min_rw_epoch: 0,
            connect_tx_deferred_teardown: false,
            connect_tx_skip_rst: false,
            connect_deferred_errno: 0,
            pending_rst_reservation: None,
            backlog: 0,
            reserved_backlog: 0,
            conn: Some(server_conn),
            remote_transport: false,
            peer: Some(Arc::downgrade(&resolved.endpoint)),
            accept_queue: AdmittedVec::new(HeapClass::SocketObject),
            rx_charge: None,
            peer_shut_wr: false,
            peer_shut_rd: false,
            peer_closed: false,
            shut_rd: false,
            shut_wr: false,
            so_error: 0,
            connect_deadline_ns: None,
            connect_attempt_gen: 0,
            credit_request_sent: false,
        },
    ) {
        Ok(ep) => ep,
        Err(e) => {
            rollback_local_connect(&resolved.endpoint, auto_bound_port);
            return Err(e);
        }
    };
    let server_weak = Arc::downgrade(&server_ep);

    // Atomically lock client and listener in canonical `endpoint.id` order so
    // final close cannot slip between verifying `!client.closed` and publishing
    // `server_ep` into `listener.accept_queue`.
    if Arc::ptr_eq(&resolved.endpoint, &listener) {
        rollback_local_connect(&resolved.endpoint, auto_bound_port);
        return Err(SyscallError::EINVAL);
    }
    let publish_res: Result<(), SyscallError> = {
        let (mut st, mut lst) = if resolved.endpoint.id < listener.id {
            let st = resolved.endpoint.state.lock();
            let lst = listener.state.lock();
            (st, lst)
        } else {
            let lst = listener.state.lock();
            let st = resolved.endpoint.state.lock();
            (st, lst)
        };
        if st.closed {
            Err(SyscallError::EBADF)
        } else if (svm.cid != VMADDR_CID_LOCAL as u32
            && svm.cid != virtio_vsock::local_cid() as u32)
            || st.local_cid != orig_local_cid
        {
            Err(SyscallError::EAGAIN)
        } else if !lst.listening
            || lst.closed
            || lst.accept_queue.len().saturating_add(lst.reserved_backlog) >= lst.backlog.max(1)
        {
            Err(SyscallError::ECONNREFUSED)
        } else {
            // Reserve capacity for this local entry PLUS all outstanding host/accept
            // reservations so neither this push nor any in-flight host/rollback push
            // can panic under memory pressure.
            let needed = lst.reserved_backlog.saturating_add(1);
            if lst.accept_queue.capacity() < lst.accept_queue.len() + needed {
                Err(SyscallError::ENOMEM)
            } else {
                st.peer_cid = svm.cid;
                st.peer_port = svm.port;
                st.conn = Some(client_conn);
                st.remote_transport = false;
                st.peer = Some(server_weak);
                st.shut_rd = false;
                st.shut_wr = false;
                st.credit_request_sent = false;
                st.so_error = 0;
                st.peer_shut_wr = false;
                st.peer_shut_rd = false;
                st.peer_closed = false;
                resolved
                    .endpoint
                    .pending_control
                    .store(0, Ordering::Release);
                assert!(lst.accept_queue.push_reserved(server_ep).is_ok());
                Ok(())
            }
        }
    };
    if let Err(err) = publish_res {
        rollback_local_connect(&resolved.endpoint, auto_bound_port);
        return Err(err);
    }
    listener.notify_waiters();
    resolved.endpoint.notify_waiters();

    Ok(0)
}

fn rollback_accepted_endpoint(listener: &Arc<VsockEndpoint>, accepted: Arc<VsockEndpoint>) {
    let requeued = {
        let mut lst = listener.state.lock();
        // Release the accept-in-flight reservation acquired when `accepted` was popped;
        // capacity was preserved for it so `push_front` is guaranteed allocation-free.
        lst.reserved_backlog = lst.reserved_backlog.saturating_sub(1);
        if lst.listening && !lst.closed {
            assert!(lst.accept_queue.push_reserved(accepted.clone()).is_ok());
            lst.accept_queue.as_mut_slice().rotate_right(1);
            true
        } else {
            false
        }
    };
    if requeued {
        listener.notify_waiters();
        return;
    }
    // Listener already closed: abort the popped peer so no client sleeps forever.
    let (client_peer, remote_rst) = {
        let mut st = accepted.state.lock();
        let rst = if st.remote_transport {
            st.remote_transport = false;
            st.connect_tx_in_flight = true;
            let rst_res = st.pending_rst_reservation.take();
            Some((
                st.local_cid as u64,
                st.peer_cid as u64,
                st.local_port,
                st.peer_port,
                rst_res,
            ))
        } else {
            None
        };
        (st.peer.take().and_then(|w| w.upgrade()), rst)
    };
    if let Some((sc, dc, sp, dp, rst_res)) = remote_rst {
        drop(accepted.connect_tx_lock.lock());
        send_host_rst_reserved(sc, dc, sp, dp, rst_res);
        release_pinned_host_conn(&accepted);
    }
    if let Some(client) = client_peer {
        notify_peer_closed(&client);
    }
}

pub(super) fn sys_vsock_accept(
    resolved: &ResolvedVsockFd,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    sys_vsock_accept_for_proc(None, resolved, addr, addrlen, accept_flags).map(|(fd, _)| fd)
}

pub(super) fn sys_vsock_accept_for_proc(
    target_proc: Option<&ProcessArc>,
    resolved: &ResolvedVsockFd,
    addr: *mut u8,
    addrlen: *mut u32,
    accept_flags: u32,
) -> Result<(usize, cap::CapId), SyscallError> {
    if !resolved.rights.allows(cap::CapRights::ACCEPT) {
        return Err(SyscallError::EACCES);
    }
    let lsm_ctx = resolved.endpoint.lsm_ctx(Some(resolved.cap_id));
    lsm::hook_net_accept(&resolved.ctx, &lsm_ctx).map_err(lsm_error_to_syscall)?;

    let accepted = loop {
        if let Some(transport) = virtio_vsock::host_transport() {
            transport.poll_rx();
        }
        // Snapshot WaitQueue wake epoch BEFORE inspecting accept_queue so no
        // concurrent `connect` wakeup can be missed before parking in `wait_since`.
        let epoch = resolved.endpoint.wait_q.wake_epoch();
        {
            let mut st = resolved.endpoint.state.lock();
            if st.closed {
                return Err(SyscallError::EBADF);
            }
            if !st.listening {
                return Err(SyscallError::EINVAL);
            }
            if let Some(ep) = st.accept_queue.remove_retaining_capacity(0) {
                // Keep this slot accounted in `reserved_backlog` until FD publication
                // commits so concurrent connects cannot steal its reserved capacity
                // before `rollback_accepted_endpoint` could re-push it.
                st.reserved_backlog = st.reserved_backlog.saturating_add(1);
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
            net::WaitOutcome::Closed => {
                return Err(if resolved.endpoint.state.lock().closed {
                    SyscallError::EBADF
                } else {
                    SyscallError::EINVAL
                });
            }
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    };

    if !addr.is_null() && !addrlen.is_null() {
        let copy_res = (|| -> Result<(), SyscallError> {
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
            Ok(())
        })();
        if let Err(e) = copy_res {
            rollback_accepted_endpoint(&resolved.endpoint, accepted);
            return Err(e);
        }
    }

    let nonblock = (accept_flags & SOCK_NONBLOCK) != 0;
    let cloexec = (accept_flags & SOCK_CLOEXEC) != 0;
    // Derive accepted child capability rights strictly from the listener's rights
    // (preventing privilege amplification from a restricted listening socket).
    let child_rights =
        resolved.rights & (cap::CapRights::READ | cap::CapRights::WRITE | cap::CapRights::CONNECT);
    match publish_vsock_fd_for_proc(
        target_proc,
        Arc::clone(&accepted),
        child_rights,
        nonblock,
        cloexec,
        false,
    ) {
        Ok((fd, cap_id)) => {
            let mut lst = resolved.endpoint.state.lock();
            lst.reserved_backlog = lst.reserved_backlog.saturating_sub(1);
            Ok((fd, cap_id))
        }
        Err(e) => {
            rollback_accepted_endpoint(&resolved.endpoint, accepted);
            Err(e)
        }
    }
}

const VSOCK_MSG_PEEK: u32 = 0x0002;
const VSOCK_MSG_DONTWAIT: u32 = 0x0040;
const VSOCK_MSG_NOSIGNAL: u32 = 0x4000;

fn vsock_send_inner(
    endpoint: &Arc<VsockEndpoint>,
    data: &[u8],
    nonblock: bool,
    initial_attempt: Option<(u64, u64)>,
) -> Result<usize, SyscallError> {
    if data.is_empty() {
        return Ok(0);
    }
    let mut pinned_attempt: Option<(u64, u64)> = initial_attempt;
    let (hdr, payload, peer_opt) = loop {
        let mut epoch = endpoint.wait_q.wake_epoch();
        let (attempt, credit_req) = {
            let mut st = endpoint.state.lock();
            let cur_attempt = (
                endpoint.transport_gen.load(Ordering::Acquire),
                st.connect_attempt_gen,
            );
            match pinned_attempt {
                None => pinned_attempt = Some(cur_attempt),
                Some(expected) if expected != cur_attempt => return Err(SyscallError::EPIPE),
                Some(_) => {}
            }
            if st.shut_wr || st.peer_shut_rd || st.peer_closed {
                return Err(SyscallError::EPIPE);
            }
            let is_remote = st.remote_transport;
            let (peer_opt, transport_opt, send_slice) = if is_remote {
                let transport = virtio_vsock::host_transport().ok_or(SyscallError::ENETUNREACH)?;
                let max_payload = transport.max_payload_bytes().max(1);
                let clamped = &data[..data.len().min(max_payload)];
                (None, Some(transport), clamped)
            } else {
                let peer_weak = st.peer.as_ref().ok_or(SyscallError::ENOTCONN)?;
                let Some(peer) = peer_weak.upgrade() else {
                    st.peer_closed = true;
                    return Err(SyscallError::EPIPE);
                };
                (Some(peer), None, data)
            };
            let already_requested_credit = st.credit_request_sent;
            let tx_gen = endpoint.transport_gen.load(Ordering::Acquire);
            let tx_attempt_gen = st.connect_attempt_gen;
            let (res, req_hdr) = {
                let conn = st.conn.as_mut().ok_or(SyscallError::ENOTCONN)?;
                if conn.state != VsockConnState::Connected {
                    return Err(SyscallError::EPIPE);
                }
                match conn.build_send_packet(send_slice) {
                    Ok((hdr, payload)) => (
                        Some((
                            hdr,
                            payload,
                            peer_opt,
                            transport_opt.map(|t| (t, tx_gen, tx_attempt_gen)),
                        )),
                        None,
                    ),
                    Err(VsockSendError::NoCredit) => {
                        let req = if is_remote && !already_requested_credit {
                            Some(VirtioVsockHdr {
                                src_cid: conn.local_cid,
                                dst_cid: conn.peer_cid,
                                src_port: conn.local_port,
                                dst_port: conn.peer_port,
                                len: 0,
                                sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                                op: VIRTIO_VSOCK_OP_CREDIT_REQUEST,
                                flags: 0,
                                buf_alloc: conn.rx_buf_alloc,
                                fwd_cnt: conn.rx_fwd_cnt,
                            })
                        } else {
                            None
                        };
                        (
                            None,
                            req.zip(transport_opt)
                                .map(|(r, t)| (r, t, tx_gen, tx_attempt_gen)),
                        )
                    }
                    Err(VsockSendError::NoMem) => return Err(SyscallError::ENOMEM),
                    Err(VsockSendError::NotConnected) => return Err(SyscallError::EPIPE),
                }
            };
            if req_hdr.is_some() {
                st.credit_request_sent = true;
            }
            (res, req_hdr)
        };
        let mut retry_tx = false;
        if let Some((hdr, payload, peer_opt, transport)) = attempt {
            let Some((transport, tx_gen, tx_attempt_gen)) = transport else {
                break (hdr, payload, peer_opt);
            };
            let sent = endpoint.try_send_host_packet(
                transport.as_ref(),
                tx_gen,
                tx_attempt_gen,
                &hdr,
                payload,
            );
            if sent == Ok(true) {
                return Ok(payload.len());
            }
            // Undo the unaccepted packet before blocking, strictly if this
            // endpoint still belongs to the same transport and attempt
            // generation so a replacement connection's `tx_cnt` is never rolled back.
            let restored_credit = {
                let mut st = endpoint.state.lock();
                if st.connect_attempt_gen != tx_attempt_gen
                    || endpoint.transport_gen.load(Ordering::Acquire) != tx_gen
                    || !st.remote_transport
                {
                    false
                } else {
                    let was_avail = st.conn.as_ref().is_some_and(|c| c.peer_free_credit() > 0);
                    if let Some(conn) = st.conn.as_mut() {
                        conn.rollback_tx_cnt(payload.len());
                    }
                    !was_avail && st.writable()
                }
            };
            if restored_credit {
                // Only wake waiters when rollback actually restored peer credit
                // while TX is writable; avoid ping-pong wakeups under TX saturation.
                endpoint.notify_waiters();
                epoch = endpoint.wait_q.wake_epoch();
            }
            if sent.is_err() {
                return Err(SyscallError::EPIPE);
            }
            retry_tx = true;
        }
        if let Some((req_hdr, transport, req_gen, req_attempt_gen)) = credit_req {
            let sent = endpoint.try_send_host_packet(
                transport.as_ref(),
                req_gen,
                req_attempt_gen,
                &req_hdr,
                &[],
            );
            if sent != Ok(true) {
                {
                    let mut st = endpoint.state.lock();
                    if st.connect_attempt_gen == req_attempt_gen
                        && endpoint.transport_gen.load(Ordering::Acquire) == req_gen
                        && st.remote_transport
                    {
                        st.credit_request_sent = false;
                    }
                }
                // Only wake another writer when the hardware TX ring is ready;
                // avoid ping-pong wakeups while hardware TX is saturated.
                if HOST_TX_READY.load(Ordering::Acquire) {
                    endpoint.notify_waiters();
                    epoch = endpoint.wait_q.wake_epoch();
                }
                if sent.is_err() {
                    return Err(SyscallError::EPIPE);
                }
                retry_tx = true;
            } else {
                transport.poll_rx();
            }
        }
        if nonblock {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        // TX completions can arrive without an RX wakeup on this endpoint.
        match endpoint
            .wait_q
            .wait_since(epoch, retry_tx.then_some(5_000_000))
        {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::Closed => return Err(SyscallError::EPIPE),
            net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
        }
    };
    let n = payload.len();
    if let Some(peer) = peer_opt {
        {
            let mut p = peer.state.lock();
            if p.conn.is_some() {
                if let Err(err) = p.receive(&peer.object_charge, &hdr, payload) {
                    drop(p);
                    let mut st = endpoint.state.lock();
                    if let Some(conn) = st.conn.as_mut() {
                        conn.rollback_tx_cnt(n);
                    }
                    return Err(match err {
                        VsockRxError::NoMem => SyscallError::ENOMEM,
                        VsockRxError::InvalidState => SyscallError::EPIPE,
                        VsockRxError::Overflow | VsockRxError::Unsupported => SyscallError::EAGAIN,
                    });
                }
            }
        }
        peer.notify_waiters();
    }
    Ok(n)
}

fn vsock_recv_inner_with_commit(
    endpoint: &Arc<VsockEndpoint>,
    max_len: usize,
    nonblock: bool,
    peek: bool,
    initial_attempt: Option<(u64, u64)>,
    commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
) -> Result<usize, SyscallError> {
    vsock_recv_inner_with_partial_commit(
        endpoint,
        max_len,
        nonblock,
        peek,
        initial_attempt,
        &mut |chunk| {
            commit(chunk)?;
            Ok(chunk.len())
        },
    )
}

fn vsock_recv_inner_with_partial_commit(
    endpoint: &Arc<VsockEndpoint>,
    max_len: usize,
    nonblock: bool,
    peek: bool,
    initial_attempt: Option<(u64, u64)>,
    commit: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
) -> Result<usize, SyscallError> {
    if max_len == 0 {
        return Ok(0);
    }
    // Pin to the connection attempt authorized by LSM (or the current attempt
    // for direct unit-test callers) BEFORE potentially parking on `recv_lock_q`.
    let pinned_attempt = match initial_attempt {
        Some(a) => Some(a),
        None => {
            let st = endpoint.state.lock();
            Some((
                endpoint.transport_gen.load(Ordering::Acquire),
                st.connect_attempt_gen,
            ))
        }
    };
    loop {
        // Acquire `recv_in_flight` ONLY while inspecting and copying available data;
        // never hold it across an indefinite data wait, and park competing readers
        // on `recv_lock_q` rather than busy-rescheduling.
        let recv_guard = loop {
            if endpoint
                .recv_in_flight
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                break RecvInFlightGuard(endpoint);
            }
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            let lock_epoch = endpoint.recv_lock_q.wake_epoch();
            if endpoint
                .recv_in_flight
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                break RecvInFlightGuard(endpoint);
            }
            if let Some(pid) = current_pid() {
                if super::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            match endpoint.recv_lock_q.wait_since(lock_epoch, None) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => continue,
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Ok(0),
                net::WaitOutcome::NoProcess => return Err(SyscallError::EAGAIN),
            }
        };

        if let Some(transport) = virtio_vsock::host_transport() {
            transport.poll_rx();
        }
        // Snapshot WaitQueue wake epoch BEFORE inspecting rx_queue so a concurrent
        // sender or peer-close cannot race and lose the wakeup before `wait_since`.
        let epoch = endpoint.wait_q.wake_epoch();
        let peeked = {
            let mut st = endpoint.state.lock();
            let cur_attempt = (
                endpoint.transport_gen.load(Ordering::Acquire),
                st.connect_attempt_gen,
            );
            if pinned_attempt != Some(cur_attempt) {
                return Ok(0);
            }
            if st.shut_rd {
                return Ok(0);
            }
            let conn = st.conn.as_ref().ok_or(SyscallError::ENOTCONN)?;
            let n = conn.rx_available().min(max_len);
            if n > 0 {
                Some(n)
            } else if conn.state == VsockConnState::Closed
                || st.peer_shut_wr
                || st.peer_closed
                || (!st.remote_transport && st.peer.as_ref().is_some_and(|w| w.upgrade().is_none()))
            {
                let pending_err = core::mem::take(&mut st.so_error);
                if pending_err != 0 {
                    return Err(vsock_so_error_to_syscall(pending_err));
                }
                return Ok(0);
            } else {
                None
            }
        };
        if let Some(available) = peeked {
            // Allocate only for data already present. No staged payload is
            // retained while parked on either wait queue.
            let mut buf = AdmittedVec::try_zeroed(HeapClass::SocketPayload, available)
                .map_err(|_| SyscallError::ENOMEM)?;
            let (n, peek_attempt_gen, peek_transport_gen) = {
                let st = endpoint.state.lock();
                let cur_attempt = (
                    endpoint.transport_gen.load(Ordering::Acquire),
                    st.connect_attempt_gen,
                );
                if pinned_attempt != Some(cur_attempt) {
                    return Ok(0);
                }
                if st.shut_rd {
                    return Ok(0);
                }
                let conn = st.conn.as_ref().ok_or(SyscallError::ENOTCONN)?;
                (
                    conn.peek_rx(buf.as_mut_slice()),
                    cur_attempt.1,
                    cur_attempt.0,
                )
            };
            if n == 0 {
                continue;
            }
            // Transactional copyout: if usercopy faults (`EFAULT`), bytes stay intact
            // in `rx_queue` and no credit update is emitted. Partial consumption
            // advances `rx_queue` by the exact accepted byte count only.
            let accepted = commit(&buf[..n])?.min(n);
            if peek || accepted == 0 {
                return Ok(accepted);
            }
            let credit_info = {
                let mut st = endpoint.state.lock();
                if st.connect_attempt_gen != peek_attempt_gen
                    || endpoint.transport_gen.load(Ordering::Acquire) != peek_transport_gen
                {
                    // The connection was replaced after we copied these bytes;
                    // return the bytes read from the prior connection without
                    // consuming from the replacement stream.
                    return Ok(accepted);
                }
                let (consumed, rx_empty, credit_hdr, conn_tuple) = {
                    let Some(conn) = st.conn.as_mut() else {
                        return Ok(accepted);
                    };
                    let consumed = conn.consume_rx(accepted);
                    let rx_empty = conn.rx_available() == 0;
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
                    let conn_tuple = (
                        conn.local_cid,
                        conn.peer_cid,
                        conn.local_port,
                        conn.peer_port,
                    );
                    (consumed, rx_empty, credit_hdr, conn_tuple)
                };
                let clean_shutdown_rst = if st.remote_transport
                    && !st.connect_tx_in_flight
                    && st.peer_shut_rd
                    && st.peer_shut_wr
                    && rx_empty
                {
                    st.remote_transport = false;
                    st.connect_tx_in_flight = true;
                    let rst_res = st.pending_rst_reservation.take();
                    Some((conn_tuple, rst_res))
                } else {
                    None
                };
                let peer = st.peer.as_ref().and_then(|w| w.upgrade());
                let is_remote = st.remote_transport;
                let tx_gen = endpoint.transport_gen.load(Ordering::Acquire);
                let tx_attempt_gen = st.connect_attempt_gen;
                (
                    consumed,
                    peer,
                    is_remote,
                    tx_gen,
                    tx_attempt_gen,
                    credit_hdr,
                    clean_shutdown_rst,
                )
            };
            let (consumed, peer, is_remote, tx_gen, tx_attempt_gen, credit_hdr, clean_shutdown_rst) =
                credit_info;
            if let Some(((lcid, pcid, lport, pport), rst_res)) = clean_shutdown_rst {
                drop(endpoint.connect_tx_lock.lock());
                send_host_rst_reserved(lcid, pcid, lport, pport, rst_res);
                release_pinned_host_conn(endpoint);
            } else if consumed > 0 {
                if is_remote {
                    if let Some(transport) = virtio_vsock::host_transport() {
                        endpoint.send_control(
                            transport.as_ref(),
                            tx_gen,
                            tx_attempt_gen,
                            &credit_hdr,
                        );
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
            }
            // Return the exact byte count accepted by `commit`, even if a
            // concurrent `shutdown(SHUT_RD)` cleared `rx_queue` between
            // `commit` and `consume_rx`.
            return Ok(accepted);
        }
        // Drop `recv_guard` BEFORE sleeping so other readers/pollers never contend
        // on `recv_in_flight` while this reader blocks waiting for incoming data.
        drop(recv_guard);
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
    let (lsm_ctx, auth_attempt) = resolved
        .endpoint
        .lsm_ctx_with_attempt(Some(resolved.cap_id));
    lsm::hook_net_send(&resolved.ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    if len == 0 {
        return Ok(0);
    }
    if buf_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clamped = len.min(64 * 1024);
    let mut kbuf = mm::AdmittedVec::try_zeroed(HeapClass::SocketPayload, clamped)
        .map_err(|_| SyscallError::ENOMEM)?;
    crate::usercopy::copy_from_user_safe(kbuf.as_mut_slice(), buf_ptr)
        .map_err(|_| SyscallError::EFAULT)?;
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    vsock_send_inner(
        &resolved.endpoint,
        kbuf.as_slice(),
        eff_nonblock,
        Some(auth_attempt),
    )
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
    let (lsm_ctx, auth_attempt) = resolved
        .endpoint
        .lsm_ctx_with_attempt(Some(resolved.cap_id));
    lsm::hook_net_recv(&resolved.ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;

    if len == 0 {
        return Ok(0);
    }
    if buf_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let clamped = len.min(64 * 1024);
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    let peek = (flags & VSOCK_MSG_PEEK) != 0;
    let mut commit = |slice: &[u8]| -> Result<(), SyscallError> {
        crate::usercopy::copy_to_user_safe(buf_ptr, slice).map_err(|_| SyscallError::EFAULT)
    };
    vsock_recv_inner_with_commit(
        &resolved.endpoint,
        clamped,
        eff_nonblock,
        peek,
        Some(auth_attempt),
        &mut commit,
    )
}

/// Send a pre-gathered byte slice on a connected `AF_VSOCK` stream (`sendmsg`).
pub(super) fn sys_vsock_send_slice(
    resolved: &ResolvedVsockFd,
    data: &[u8],
    flags: u32,
) -> SyscallResult {
    if (flags & !(VSOCK_MSG_DONTWAIT | VSOCK_MSG_NOSIGNAL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !resolved.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let (lsm_ctx, auth_attempt) = resolved
        .endpoint
        .lsm_ctx_with_attempt(Some(resolved.cap_id));
    lsm::hook_net_send(&resolved.ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;

    if data.is_empty() {
        let st = resolved.endpoint.state.lock();
        let cur_attempt = (
            resolved.endpoint.transport_gen.load(Ordering::Acquire),
            st.connect_attempt_gen,
        );
        if cur_attempt != auth_attempt {
            return Err(SyscallError::EPIPE);
        }
        if st.shut_wr || st.peer_shut_rd || st.peer_closed {
            return Err(SyscallError::EPIPE);
        }
        if !st.is_connected() {
            return Err(SyscallError::ENOTCONN);
        }
        return Ok(0);
    }
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    vsock_send_inner(&resolved.endpoint, data, eff_nonblock, Some(auth_attempt))
}

/// Transactionally receive bytes from a connected `AF_VSOCK` stream into a custom
/// scatter/commit closure (`recvmsg` / `recv_socket_into_iovecs`).
pub(super) fn sys_vsock_recv_with_commit<F>(
    resolved: &ResolvedVsockFd,
    max_len: usize,
    flags: u32,
    commit: &mut F,
) -> SyscallResult
where
    F: FnMut(&[u8]) -> Result<(), SyscallError>,
{
    sys_vsock_recv_with_partial_commit(resolved, max_len, flags, &mut |chunk| {
        commit(chunk)?;
        Ok(chunk.len())
    })
}

pub(super) fn sys_vsock_recv_with_partial_commit<F>(
    resolved: &ResolvedVsockFd,
    max_len: usize,
    flags: u32,
    commit: &mut F,
) -> SyscallResult
where
    F: FnMut(&[u8]) -> Result<usize, SyscallError>,
{
    if (flags & !(VSOCK_MSG_PEEK | VSOCK_MSG_DONTWAIT)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !resolved.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }
    let (lsm_ctx, auth_attempt) = resolved
        .endpoint
        .lsm_ctx_with_attempt(Some(resolved.cap_id));
    lsm::hook_net_recv(&resolved.ctx, &lsm_ctx, max_len).map_err(lsm_error_to_syscall)?;

    if max_len == 0 {
        {
            let st = resolved.endpoint.state.lock();
            if st.conn.is_none() {
                return Err(SyscallError::ENOTCONN);
            }
        }
        let _ = commit(&[])?;
        return Ok(0);
    }
    let clamped = max_len.min(64 * 1024);
    let eff_nonblock = resolved.nonblock || (flags & VSOCK_MSG_DONTWAIT) != 0;
    let peek = (flags & VSOCK_MSG_PEEK) != 0;
    vsock_recv_inner_with_partial_commit(
        &resolved.endpoint,
        clamped,
        eff_nonblock,
        peek,
        Some(auth_attempt),
        commit,
    )
}

/// `getsockopt(2)` handler for `AF_VSOCK` sockets (`SO_ERROR`, `SO_TYPE`, `SO_DOMAIN`, `SO_ACCEPTCONN`).
pub(super) fn sys_vsock_getsockopt(
    resolved: &ResolvedVsockFd,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
) -> SyscallResult {
    const SOL_SOCKET: i32 = 1;
    const SO_TYPE: i32 = 3;
    const SO_ERROR: i32 = 4;
    const SO_ACCEPTCONN: i32 = 30;
    const SO_DOMAIN: i32 = 39;

    if optval.is_null() || optlen.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut len_raw = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut len_raw, optlen as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let provided_len = u32::from_ne_bytes(len_raw);
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    let val: i32 = match (level, optname) {
        (SOL_SOCKET, SO_ERROR) => {
            if let Some(transport) = virtio_vsock::host_transport() {
                transport.poll_rx();
            }
            let _ = expire_endpoint_if_overdue(&resolved.endpoint, false, false);
            let mut st = resolved.endpoint.state.lock();
            core::mem::take(&mut st.so_error)
        }
        (SOL_SOCKET, SO_TYPE) => 1, // SOCK_STREAM
        (SOL_SOCKET, SO_DOMAIN) => AF_VSOCK as i32,
        (SOL_SOCKET, SO_ACCEPTCONN) => i32::from(resolved.endpoint.state.lock().listening),
        _ => return Err(SyscallError::ENOPROTOOPT),
    };

    let bytes = val.to_ne_bytes();
    let write_len = (provided_len as usize).min(bytes.len());
    if write_len > 0 {
        crate::usercopy::copy_to_user_safe(optval, &bytes[..write_len])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    let out_len = (write_len as u32).to_ne_bytes();
    crate::usercopy::copy_to_user_safe(optlen as *mut u8, &out_len)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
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
    let (was_connected, peer, remote_shut_hdr, clean_shutdown_rst) = loop {
        let (lsm_ctx, (auth_transport_gen, auth_attempt_gen)) = resolved
            .endpoint
            .lsm_ctx_with_attempt(Some(resolved.cap_id));
        lsm::hook_net_shutdown(&resolved.ctx, &lsm_ctx, how).map_err(lsm_error_to_syscall)?;

        let mut st = resolved.endpoint.state.lock();
        if resolved.endpoint.transport_gen.load(Ordering::Acquire) != auth_transport_gen
            || st.connect_attempt_gen != auth_attempt_gen
        {
            // Connection attempt rotated while LSM authorization ran; re-authorize
            // against the current connection before applying shutdown.
            continue;
        }
        let connected = st.is_connected();
        let wire_local_cid = st
            .conn
            .as_ref()
            .map(|c| c.local_cid)
            .unwrap_or(st.local_cid as u64);
        if !connected {
            // If the peer already closed both directions while unread RX bytes kept
            // the host tuple alive, `shutdown(SHUT_RD)` discards those unread bytes
            // and completes clean VirtIO-vsock disconnect right away.
            let rst = if (how == 0 || how == 2)
                && st.remote_transport
                && st.peer_shut_rd
                && st.peer_shut_wr
            {
                st.shut_rd = true;
                if let Some(conn) = st.conn.as_mut() {
                    conn.clear_rx();
                }
                if !st.connect_tx_in_flight {
                    st.remote_transport = false;
                    st.connect_tx_in_flight = true;
                    let rst_res = st.pending_rst_reservation.take();
                    Some((
                        wire_local_cid,
                        st.peer_cid as u64,
                        st.local_port,
                        st.peer_port,
                        rst_res,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            break (false, None, None, rst);
        } else {
            if how == 0 || how == 2 {
                st.shut_rd = true;
                if let Some(conn) = st.conn.as_mut() {
                    conn.clear_rx();
                }
            }
            if how == 1 || how == 2 {
                st.shut_wr = true;
            }
            let rst = if (how == 0 || how == 2)
                && st.remote_transport
                && !st.connect_tx_in_flight
                && st.peer_shut_rd
                && st.peer_shut_wr
            {
                st.remote_transport = false;
                st.connect_tx_in_flight = true;
                let rst_res = st.pending_rst_reservation.take();
                Some((
                    wire_local_cid,
                    st.peer_cid as u64,
                    st.local_port,
                    st.peer_port,
                    rst_res,
                ))
            } else {
                None
            };
            let remote_hdr = if rst.is_none() && st.remote_transport {
                let flags = match how {
                    0 => 0x01, // VIRTIO_VSOCK_SHUTDOWN_RCV
                    1 => 0x02, // VIRTIO_VSOCK_SHUTDOWN_SEND
                    _ => 0x03, // both
                };
                let (buf_alloc, fwd_cnt) = st
                    .conn
                    .as_ref()
                    .map(|c| (c.rx_buf_alloc, c.rx_fwd_cnt))
                    .unwrap_or((0, 0));
                let tx_gen = resolved.endpoint.transport_gen.load(Ordering::Acquire);
                let tx_attempt_gen = st.connect_attempt_gen;
                Some((
                    tx_gen,
                    tx_attempt_gen,
                    VirtioVsockHdr {
                        src_cid: wire_local_cid,
                        dst_cid: st.peer_cid as u64,
                        src_port: st.local_port,
                        dst_port: st.peer_port,
                        len: 0,
                        sock_type: VIRTIO_VSOCK_TYPE_STREAM,
                        op: VIRTIO_VSOCK_OP_SHUTDOWN,
                        flags,
                        buf_alloc,
                        fwd_cnt,
                    },
                ))
            } else {
                None
            };
            break (
                true,
                st.peer.as_ref().and_then(|w| w.upgrade()),
                remote_hdr,
                rst,
            );
        }
    };
    if let Some((lcid, pcid, lport, pport, rst_res)) = clean_shutdown_rst {
        drop(resolved.endpoint.connect_tx_lock.lock());
        send_host_rst_reserved(lcid, pcid, lport, pport, rst_res);
        release_pinned_host_conn(&resolved.endpoint);
        resolved.endpoint.notify_waiters();
    }
    if !was_connected {
        return Err(SyscallError::ENOTCONN);
    }
    // Wake local readers AND local writers (e.g. a writer blocked on exhausted peer
    // credit when another thread calls `shutdown(SHUT_WR)` must wake and return EPIPE).
    resolved.endpoint.notify_waiters();
    if let Some((tx_gen, tx_attempt_gen, hdr)) = remote_shut_hdr {
        if let Some(transport) = virtio_vsock::host_transport() {
            resolved
                .endpoint
                .send_control(transport.as_ref(), tx_gen, tx_attempt_gen, &hdr);
        }
    } else if let Some(p) = peer {
        if how == 0 {
            notify_peer_shut_rd(&p);
        } else if how == 1 {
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
    fn issue_908_vsock_watch_is_weak_and_ends_at_final_close() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = VsockEndpoint::try_new(cap::NamespaceId(908), VsockSocketState::new()).unwrap();
        let key = crate::wait_key::WaitKey::Vsock(ep.id);
        let file = VsockSocketFile::new(cap::CapId(1), ep, false);
        let count = Arc::strong_count(&file.endpoint);
        let probe = crate::process::FileOps::poll_arm(&file);
        assert_eq!(Arc::strong_count(&file.endpoint), count);
        crate::epoll::assert_dynamic_watch_lifetime(file, key);
        drop(probe);
    }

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
        // Accepted children inherit the listener principal. RX capacity is
        // charged only when valid payload arrives and retires with the ring.
        let owner = mm::heap_admission::HeapOwner::try_new_for_uid(4242).unwrap();
        let reservation = mm::heap_admission::try_reserve_owned(
            HeapClass::SocketObject,
            mm::arc_charge_bytes::<VsockEndpoint>().unwrap(),
            Some(owner.clone()),
        )
        .unwrap();
        let listener =
            VsockEndpoint::new_reserved(ns, VsockSocketState::new(), reservation).unwrap();
        let baseline = owner.snapshot().used_bytes;
        let mut child = VsockSocketState::new();
        let mut conn = VsockConnection::new(3, 1, 2, 2);
        let mut hdr = conn.build_connect_request();
        conn.state = VsockConnState::Connected;
        hdr.op = VIRTIO_VSOCK_OP_RW;
        hdr.len = 4;
        child.conn = Some(conn);
        let child = VsockEndpoint::accepted(&listener, child).unwrap();
        // Removing a low-index row after notifying the last 16 does not
        // skip an endpoint shifted to the left at the next batch boundary.
        let mut rows: alloc::vec::Vec<usize> = (0..33).collect();
        let last = host_tx_batch(rows.len(), rows.len());
        assert_eq!(last, 17..33);
        rows.remove(0);
        let next = host_tx_batch(last.start, rows.len());
        assert!(rows[next].contains(&16));

        struct FullTransport {
            full: AtomicBool,
            credit: AtomicUsize,
            shutdown: AtomicUsize,
        }
        impl virtio_vsock::VsockHostTransport for FullTransport {
            fn send_packet(&self, _: &VirtioVsockHdr, _: &[u8]) -> Result<(), ()> {
                unreachable!()
            }
            fn try_send_packet(&self, h: &VirtioVsockHdr, _: &[u8]) -> Result<bool, ()> {
                if self.full.load(Ordering::Acquire) {
                    return Ok(false);
                }
                if h.op == VIRTIO_VSOCK_OP_CREDIT_UPDATE {
                    self.credit.store(1, Ordering::Release);
                } else {
                    self.shutdown.store(h.flags as usize, Ordering::Release);
                }
                Ok(true)
            }
        }
        let _reset_guard = vsock_reset_regression_tests::VSOCK_RESET_TEST_LOCK.lock();
        let tx = FullTransport {
            full: AtomicBool::new(true),
            credit: AtomicUsize::new(0),
            shutdown: AtomicUsize::new(0),
        };
        let cur_gen = VSOCK_TRANSPORT_GEN.load(Ordering::Acquire);
        child.transport_gen.store(cur_gen, Ordering::Release);
        let attempt_gen = {
            let mut st = child.state.lock();
            st.remote_transport = true;
            st.connect_attempt_gen
        };
        let mut update = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_CREDIT_UPDATE,
            ..VirtioVsockHdr::default()
        };
        child.send_control(&tx, cur_gen, attempt_gen, &update);
        update.op = VIRTIO_VSOCK_OP_SHUTDOWN;
        for direction in [1, 2] {
            update.flags = direction;
            child.send_control(&tx, cur_gen, attempt_gen, &update);
        }
        child.retry_control(&tx);
        assert_eq!(
            child.pending_control.load(Ordering::Acquire),
            PENDING_CREDIT | 3
        );
        let pending = AtomicBool::new(true);
        assert!(!claim_control_retry(&pending, false));
        assert!(claim_control_retry(&pending, true));
        assert!(!claim_control_retry(&pending, true));
        tx.full.store(false, Ordering::Release);
        child.retry_control(&tx);
        assert_eq!(tx.credit.load(Ordering::Acquire), 1);
        assert_eq!(tx.shutdown.load(Ordering::Acquire), 3);
        assert_eq!(child.pending_control.load(Ordering::Acquire), 0);
        child.state.lock().remote_transport = false;
        let connected = owner.snapshot().used_bytes;
        assert!(connected > baseline);
        for bytes in [b"data", b"more"] {
            child
                .state
                .lock()
                .receive(&child.object_charge, &hdr, bytes)
                .unwrap();
        }
        assert!(owner.snapshot().used_bytes > connected);
        let mut data = [0u8; 8];
        assert_eq!(
            child.state.lock().conn.as_ref().unwrap().peek_rx(&mut data),
            8
        );
        assert_eq!(&data, b"datamore");
        let charged = owner.snapshot().used_bytes;
        assert_eq!(
            vsock_recv_inner_with_commit(&child, 65536, true, false, None, &mut |_| Err(
                SyscallError::EFAULT
            )),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(child.state.lock().conn.as_ref().unwrap().rx_available(), 8);
        assert_eq!(owner.snapshot().used_bytes, charged);
        drop(child);
        assert_eq!(owner.snapshot().used_bytes, baseline);
        drop(listener);
        assert!(owner.is_empty());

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

    #[test]
    fn vsock_listen_close_race_never_leaves_ghost_listener() {
        extern crate std;
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let make_resolved = |ep: &Arc<VsockEndpoint>| ResolvedVsockFd {
            cap_id: cap::CapId(1),
            rights: cap::CapRights::BIND
                | cap::CapRights::LISTEN
                | cap::CapRights::CONNECT
                | cap::CapRights::ACCEPT,
            endpoint: Arc::clone(ep),
            nonblock: true,
            ctx: lsm::ProcessCtx::new(100, 100, 1000, 1000, 1000, 1000),
        };

        const TEST_PORT: u32 = 44_910;
        let ns1 = cap::NamespaceId::new(4491);
        let ns2 = cap::NamespaceId::new(4492);
        let raw_addr = SockAddrVm {
            family: AF_VSOCK,
            port: TEST_PORT,
            cid: VMADDR_CID_ANY,
        }
        .encode();

        // 1. Deterministic post-close listen/bind must fail closed with EBADF
        //    and leave zero entries in VSOCK_LISTENERS or leaked strong Arcs.
        {
            let ep = VsockEndpoint::try_new(ns1, VsockSocketState::new()).expect("ep");
            let weak = Arc::downgrade(&ep);
            let resolved = make_resolved(&ep);
            let file = VsockSocketFile::new(cap::CapId(1), ep, true);
            assert_eq!(sys_vsock_bind_raw(&resolved, &raw_addr, false), Ok(0));

            // Final close runs while another thread still holds `resolved`.
            drop(file);
            assert_eq!(sys_vsock_listen(&resolved, 8), Err(SyscallError::EBADF));
            assert_eq!(
                sys_vsock_bind_raw(&resolved, &raw_addr, false),
                Err(SyscallError::EBADF)
            );
            // Verify VSOCK_LISTENERS actively removed the registration BEFORE
            // dropping the strong `resolved` Arc and without pruning dead weaks.
            assert!(
                !VSOCK_LISTENERS
                    .lock()
                    .iter()
                    .any(|(_, _, p, _)| *p == TEST_PORT),
                "VSOCK_LISTENERS must not retain a ghost listener on TEST_PORT"
            );
            drop(resolved);

            assert!(
                weak.upgrade().is_none(),
                "closed endpoint must not be kept alive by VSOCK_LISTENERS"
            );
        }

        // 2. Concurrent two-thread barrier race: listen() vs final close().
        for _ in 0..200 {
            let ep = VsockEndpoint::try_new(ns1, VsockSocketState::new()).expect("race ep");
            let keep_alive = Arc::clone(&ep);
            let weak = Arc::downgrade(&ep);
            let resolved = make_resolved(&ep);
            let file = VsockSocketFile::new(cap::CapId(1), ep, true);
            assert_eq!(sys_vsock_bind_raw(&resolved, &raw_addr, false), Ok(0));

            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b_listen = std::sync::Arc::clone(&barrier);
            let t_listen = std::thread::spawn(move || {
                b_listen.wait();
                let res = sys_vsock_listen(&resolved, 8);
                assert!(
                    matches!(res, Ok(0) | Err(SyscallError::EBADF)),
                    "unexpected listen outcome during close race: {res:?}"
                );
                drop(resolved);
            });
            barrier.wait();
            drop(file);
            t_listen.join().expect("listen thread join");

            // Check BEFORE dropping `keep_alive` and without calling `retain`
            // so even a leaked weak registration fails immediately.
            assert!(
                !VSOCK_LISTENERS
                    .lock()
                    .iter()
                    .any(|(_, _, p, _)| *p == TEST_PORT),
                "racing close/listen must never leave a ghost listener"
            );
            drop(keep_alive);
            assert!(
                weak.upgrade().is_none(),
                "racing close/listen must never leak the endpoint"
            );
        }

        // 3. Another namespace can immediately bind and listen on TEST_PORT.
        let ep_other = VsockEndpoint::try_new(ns2, VsockSocketState::new()).expect("ns2 ep");
        let resolved_other = make_resolved(&ep_other);
        let file_other = VsockSocketFile::new(cap::CapId(2), ep_other, true);
        assert_eq!(sys_vsock_bind_raw(&resolved_other, &raw_addr, false), Ok(0));
        assert_eq!(sys_vsock_listen(&resolved_other, 8), Ok(0));
        drop(resolved_other);
        drop(file_other);
        assert!(
            !VSOCK_LISTENERS
                .lock()
                .iter()
                .any(|(_, _, p, _)| *p == TEST_PORT),
            "closed ns2 listener must be actively removed from VSOCK_LISTENERS"
        );
    }

    #[test]
    fn vsock_per_uid_socket_and_payload_budgets_isolate_tenants() {
        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId::new(44920);
        let owner_a =
            mm::heap_admission::HeapOwner::try_new_for_uid(44920).expect("vsock tenant A owner");
        let owner_b =
            mm::heap_admission::HeapOwner::try_new_for_uid(44921).expect("vsock tenant B owner");

        let _owner_guard = CurrentOwnerGuard;
        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner_a)));

        let ep_a = VsockEndpoint::try_new(ns, VsockSocketState::new()).expect("tenant A endpoint");
        let ep_bytes = owner_a.snapshot().used_bytes;
        assert!(ep_bytes > 0, "VsockEndpoint must charge SocketObject");

        // Attach a connected stream to ep_a and seed an initial 4-byte payload.
        let mut conn_a = VsockConnection::new(3, 100, 2, 200);
        let mut hdr_a = conn_a.build_connect_request();
        conn_a.state = VsockConnState::Connected;
        hdr_a.op = VIRTIO_VSOCK_OP_RW;
        hdr_a.len = 4;
        ep_a.state.lock().conn = Some(conn_a);
        ep_a.state
            .lock()
            .receive(&ep_a.object_charge, &hdr_a, b"seed")
            .expect("initial rx payload");
        let used_with_seed = owner_a.snapshot().used_bytes;
        assert!(
            used_with_seed > ep_bytes,
            "RX backing must charge SocketPayload to tenant A"
        );

        // Saturate tenant A's remaining per-owner non-exec budget using disjoint
        // classes so global SocketObject/SocketPayload budgets remain untouched
        // for tenant B and any parallel test threads.
        let remaining =
            mm::heap_admission::runtime_owner_non_exec_bytes().saturating_sub(used_with_seed);
        let p_part = (remaining / 2).min(256 * 1024);
        let r_part = (remaining - p_part) / 2;
        let c_part = remaining - p_part - r_part;
        let f_pipe = mm::heap_admission::try_reserve_owned(
            HeapClass::Pipe,
            p_part,
            Some(Arc::clone(&owner_a)),
        )
        .expect("pipe filler");
        let f_ram = mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            r_part,
            Some(Arc::clone(&owner_a)),
        )
        .expect("ramfs filler");
        let f_cov = mm::heap_admission::try_reserve_owned(
            HeapClass::Coverage,
            c_part,
            Some(Arc::clone(&owner_a)),
        )
        .expect("coverage filler");

        // 1. Exhausted tenant A cannot allocate another VsockEndpoint or accept child.
        assert_eq!(
            VsockEndpoint::try_new(ns, VsockSocketState::new()).err(),
            Some(SyscallError::ENOMEM)
        );
        assert_eq!(
            VsockEndpoint::accepted(&ep_a, VsockSocketState::new()).err(),
            Some(SyscallError::ENOMEM)
        );

        // 2. Exhausted tenant A fails RX growth with NoMem while keeping already-queued bytes intact.
        let grow_buf = alloc::vec![0x5au8; 8192];
        let mut grow_hdr = hdr_a;
        grow_hdr.len = grow_buf.len() as u32;
        assert_eq!(
            ep_a.state
                .lock()
                .receive(&ep_a.object_charge, &grow_hdr, &grow_buf),
            Err(VsockRxError::NoMem)
        );
        let mut peek = [0u8; 4];
        assert_eq!(
            ep_a.state.lock().conn.as_ref().unwrap().peek_rx(&mut peek),
            4
        );
        assert_eq!(&peek, b"seed");

        // 3. Tenant B (separate UID) can still allocate endpoints, accept children,
        //    and receive payloads while tenant A is exhausted.
        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner_b)));
        let ep_b = VsockEndpoint::try_new(ns, VsockSocketState::new()).expect("tenant B endpoint");
        let child_b =
            VsockEndpoint::accepted(&ep_b, VsockSocketState::new()).expect("tenant B accepted");
        let mut conn_b = VsockConnection::new(3, 101, 2, 201);
        let mut hdr_b = conn_b.build_connect_request();
        conn_b.state = VsockConnState::Connected;
        hdr_b.op = VIRTIO_VSOCK_OP_RW;
        hdr_b.len = 5;
        child_b.state.lock().conn = Some(conn_b);
        child_b
            .state
            .lock()
            .receive(&child_b.object_charge, &hdr_b, b"hello")
            .expect("tenant B rx must succeed");
        assert!(owner_b.snapshot().used_bytes > 0);

        // 4. Dropping all endpoints and fillers returns both tenants' usage to exact zero.
        drop((child_b, ep_b));
        assert!(owner_b.is_empty());
        drop((f_pipe, f_ram, f_cov, ep_a));
        assert!(owner_a.is_empty());
    }

    #[test]
    fn audit_449_vsock_recv_inner_with_partial_commit_preserves_unread_bytes() {
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId::new(44925);
        let ep = VsockEndpoint::try_new(ns, VsockSocketState::new()).expect("vsock endpoint");
        let mut conn = VsockConnection::new(3, 4490, 2, 4491);
        let mut hdr = conn.build_connect_request();
        conn.state = VsockConnState::Connected;
        hdr.op = VIRTIO_VSOCK_OP_RW;
        hdr.len = 10;
        let initial_fwd_cnt = conn.rx_fwd_cnt;
        ep.state.lock().conn = Some(conn);
        ep.state
            .lock()
            .receive(&ep.object_charge, &hdr, b"0123456789")
            .expect("seed 10-byte stream");
        assert_eq!(ep.state.lock().conn.as_ref().unwrap().rx_available(), 10);

        // 1. Commit returning `Ok(0)` consumes 0 bytes and leaves all 10 queued.
        let mut zero_seen = alloc::vec::Vec::new();
        assert_eq!(
            vsock_recv_inner_with_partial_commit(&ep, 10, true, false, None, &mut |chunk| {
                zero_seen.extend_from_slice(chunk);
                Ok(0)
            }),
            Ok(0)
        );
        assert_eq!(zero_seen.as_slice(), b"0123456789");
        {
            let st = ep.state.lock();
            let c = st.conn.as_ref().unwrap();
            assert_eq!(c.rx_available(), 10);
            assert_eq!(c.rx_fwd_cnt, initial_fwd_cnt);
        }

        // 2. Partial commit returning `Ok(4)` advances rx_queue by exactly 4 bytes,
        //    leaving 6 unread bytes cleanly intact.
        let mut first_seen = alloc::vec::Vec::new();
        assert_eq!(
            vsock_recv_inner_with_partial_commit(&ep, 10, true, false, None, &mut |chunk| {
                first_seen.extend_from_slice(chunk);
                Ok(4)
            }),
            Ok(4)
        );
        assert_eq!(first_seen.as_slice(), b"0123456789");
        {
            let st = ep.state.lock();
            let c = st.conn.as_ref().unwrap();
            assert_eq!(c.rx_available(), 6);
            assert_eq!(c.rx_fwd_cnt, initial_fwd_cnt.wrapping_add(4));
        }

        // 3. Subsequent read returns the remaining 6 bytes cleanly without spurious EAGAIN.
        let mut rest = alloc::vec::Vec::new();
        assert_eq!(
            vsock_recv_inner_with_partial_commit(&ep, 10, true, false, None, &mut |chunk| {
                rest.extend_from_slice(chunk);
                Ok(chunk.len())
            }),
            Ok(6)
        );
        assert_eq!(rest.as_slice(), b"456789");
        {
            let st = ep.state.lock();
            let c = st.conn.as_ref().unwrap();
            assert_eq!(c.rx_available(), 0);
            assert_eq!(c.rx_fwd_cnt, initial_fwd_cnt.wrapping_add(10));
        }

        // 4. Empty non-blocking stream now returns EAGAIN.
        assert_eq!(
            vsock_recv_inner_with_partial_commit(&ep, 10, true, false, None, &mut |chunk| {
                Ok(chunk.len())
            }),
            Err(SyscallError::EAGAIN)
        );
    }
}

#[cfg(test)]
#[path = "../regression_tests/vsock_reset_races.rs"]
mod vsock_reset_regression_tests;
