//! Local domain sockets (`AF_UNIX` / `AF_LOCAL`), `socketpair(2)`, and
//! `SCM_RIGHTS` file-descriptor passing.
//!
//! # Architecture & Safety Invariants
//!
//! - **Zero boot-time heap**: `UNIX_TABLE` is `const`-initialized with
//!   `mm::AdmittedMap::new(HeapClass::SocketObject)`.
//! - **Zero `Arc` cycles**: connected peers reference each other by plain
//!   `peer_id: Option<u64>`, resolved through `UNIX_TABLE`. Closing either end
//!   deterministically removes it from `UNIX_TABLE`, drains its queues outside
//!   all locks, marks the peer `peer_closed = true`, and wakes peer waiters.
//! - **Strict lock hierarchy**:
//!   - NEVER hold two `UnixSocketState::inner` mutexes simultaneously.
//!   - NEVER drop an `InFlightFd` (`FileDescriptor`) or `Arc<UnixSocketState>`
//!     while holding `UNIX_TABLE` or any `UnixSocketState::inner` mutex.
//!   - NEVER hold `UnixSocketState::inner` across `copy_from_user` /
//!     `copy_to_user`, `Process` locks, or blocking `WaitQueue::wait_with_timeout`.
//! - **Acyclic `SCM_RIGHTS` graph**: before enqueuing any `UnixSocketFile` FD
//!   into `target_unix_id`, a bounded stack-only BFS verifies `target_unix_id`
//!   is not reachable from the passed FDs (returning `ELOOP` on self-send or
//!   mutual cycle), making FD-passing reference cycles structurally impossible.
//! - **Heap admission**: socket objects charge `HeapClass::SocketObject`; queued
//!   payloads and in-flight FD arrays charge `HeapClass::SocketPayload`; global
//!   in-flight FDs are additionally capped at [`UNIX_MAX_INFLIGHT_FDS`].

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal, UNMAPPED_HOST_UID,
};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedSet, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::poll::PollStatus;
use crate::process::FileDescriptor;
use crate::syscall::SyscallError;

// ============================================================================
// Constants & Limits
// ============================================================================

/// Maximum simultaneously live `AF_UNIX` sockets globally.
pub const UNIX_MAX_SOCKETS: usize = 4096;
/// Maximum simultaneously live `AF_UNIX` sockets per unprivileged host UID
/// (1/4 of global ceiling so one tenant cannot exhaust the machine table, #449).
pub const UNIX_MAX_SOCKETS_PER_UID: usize = UNIX_MAX_SOCKETS / 4;
/// Global socket slots reserved for host root (UID 0) so colluding unprivileged
/// tenants cannot starve host system services (D-Bus, init, etc.).
pub const UNIX_ROOT_RESERVE_SOCKETS: usize = 256;
/// Maximum pending connections in one listening socket's accept queue (`net.core.somaxconn`).
pub const UNIX_MAX_BACKLOG: usize = 4096;
/// Default socket send/receive queue byte limit (Linux `rmem_default`/`wmem_default` = 212,992 B).
pub const UNIX_DEFAULT_BUF_BYTES: usize = 212_992;
/// Minimum configurable `SO_RCVBUF`/`SO_SNDBUF` (4 KiB).
pub const UNIX_MIN_BUF_BYTES: usize = 4 * 1024;
/// Maximum configurable `SO_RCVBUF`/`SO_SNDBUF` (4 MiB).
pub const UNIX_MAX_BUF_BYTES: usize = 4 * 1024 * 1024;
/// Maximum single datagram / seqpacket / write payload (256 KiB).
pub const UNIX_MAX_MSG_BYTES: usize = 256 * 1024;
/// Maximum queued messages per socket receive queue (Linux `unix_max_dgram_qlen` = 512).
pub const UNIX_MAX_QUEUE_MSGS: usize = 512;
/// Maximum `SCM_RIGHTS` file descriptors in a single `sendmsg(2)` call (Linux `SCM_MAX_FD` = 253).
pub const SCM_MAX_FD: usize = 253;
/// Maximum simultaneously in-flight `SCM_RIGHTS` descriptors across the kernel.
pub const UNIX_MAX_INFLIGHT_FDS: usize = 4096;
/// Maximum simultaneously in-flight `SCM_RIGHTS` descriptors per unprivileged
/// sender host UID (1/4 of global ceiling, #449).
pub const UNIX_MAX_INFLIGHT_FDS_PER_UID: usize = UNIX_MAX_INFLIGHT_FDS / 4;
/// Global in-flight descriptor slots reserved for host root (UID 0).
pub const UNIX_ROOT_RESERVE_INFLIGHT_FDS: usize = 256;
/// Maximum `sun_path` length (Linux `UNIX_PATH_MAX`).
pub const UNIX_PATH_MAX: usize = 108;
/// Maximum abstract name length (`sun_path[1..108]`).
pub const UNIX_ABSTRACT_MAX: usize = UNIX_PATH_MAX - 1;
/// Shutdown bitflags (internal).
pub const SHUT_RD_BIT: u8 = 0x1;
pub const SHUT_WR_BIT: u8 = 0x2;

// ============================================================================
// Types
// ============================================================================

/// Supported `AF_UNIX` socket types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnixSockType {
    /// `SOCK_STREAM` (1): connection-oriented reliable byte stream.
    Stream,
    /// `SOCK_DGRAM` (2): connectionless/connected datagram with message boundaries.
    Dgram,
    /// `SOCK_SEQPACKET` (5): connection-oriented reliable message-boundary stream.
    SeqPacket,
}

impl UnixSockType {
    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Stream => 1,
            Self::Dgram => 2,
            Self::SeqPacket => 5,
        }
    }

    #[inline]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Stream),
            2 => Some(Self::Dgram),
            5 => Some(Self::SeqPacket),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_connection_oriented(self) -> bool {
        matches!(self, Self::Stream | Self::SeqPacket)
    }

    #[inline]
    pub const fn preserves_boundaries(self) -> bool {
        matches!(self, Self::Dgram | Self::SeqPacket)
    }
}

/// Canonical host peer credentials captured at `connect()` / `socketpair()` /
/// `sendmsg()` (`SO_PEERCRED` / `SCM_CREDENTIALS`).
///
/// Always stored in canonical host coordinates (`host_tgid`, host-mapped
/// `euid`/`egid`) and translated into the observer's owning PID and user
/// namespaces when surfaced to userspace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnixPeerCred {
    pub host_tgid: crate::process::ProcessId,
    pub host_uid: Option<u32>,
    pub host_gid: Option<u32>,
}

/// Filesystem socket anchor key: `(dev, ino)` from `VfsStat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FsSocketKey {
    pub dev: u64,
    pub ino: u64,
}

/// Fixed-capacity inline abstract socket name (`sun_path[1..1+len]`, may contain NUL).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnixAbstractName {
    bytes: [u8; UNIX_ABSTRACT_MAX],
    len: u8,
}

impl UnixAbstractName {
    pub fn from_slice(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > UNIX_ABSTRACT_MAX {
            return None;
        }
        let mut bytes = [0u8; UNIX_ABSTRACT_MAX];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

impl core::fmt::Debug for UnixAbstractName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Abstract(len={})", self.len)
    }
}

/// Fixed-capacity inline filesystem path string (without trailing NUL).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct UnixPathBuf {
    bytes: [u8; UNIX_PATH_MAX],
    len: u8,
}

impl UnixPathBuf {
    pub fn from_slice(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > UNIX_PATH_MAX {
            return None;
        }
        let mut bytes = [0u8; UNIX_PATH_MAX];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

impl core::fmt::Debug for UnixPathBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Pathname(len={})", self.len)
    }
}

/// Bound address stored on a `UnixSocketState` (100% `Copy`, zero heap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnixBoundAddr {
    Unbound,
    Pathname { key: FsSocketKey, path: UnixPathBuf },
    Abstract(UnixAbstractName),
}

impl UnixBoundAddr {
    /// Deterministic 64-bit hash for `lsm::NetCtx::local` / `remote`.
    pub fn lsm_hash(&self) -> u64 {
        match self {
            Self::Unbound => 0,
            Self::Pathname { key, .. } => {
                // FNV-1a mix of (dev, ino)
                let mut h = 0xcbf2_9ce4_8422_2325_u64;
                for b in key
                    .dev
                    .to_ne_bytes()
                    .iter()
                    .chain(key.ino.to_ne_bytes().iter())
                {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h
            }
            Self::Abstract(name) => {
                let mut h = 0xcbf2_9ce4_8422_2325_u64;
                h ^= 1;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                for &b in name.as_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h
            }
        }
    }

    /// Encode this address into `(sun_path_bytes, wire_addrlen)` for
    /// `getsockname`/`getpeername`/`accept`/`recvfrom`/`recvmsg`.
    ///
    /// Follows Linux x86_64 `sockaddr_un` conventions:
    /// - `Unbound`: `addrlen = 2` (`offsetof(sockaddr_un, sun_path)`).
    /// - `Pathname`: `path` + NUL terminator (capped at 108 bytes),
    ///   `addrlen = 2 + min(path.len() + 1, 108)`.
    /// - `Abstract`: leading `0u8` + `name.as_bytes()`,
    ///   `addrlen = 2 + 1 + name.len()`.
    pub fn encode_wire(&self, out: &mut [u8; UNIX_PATH_MAX + 2]) -> usize {
        // AF_UNIX = 1 (little-endian u16)
        out[0] = 1;
        out[1] = 0;
        match self {
            Self::Unbound => 2,
            Self::Pathname { path, .. } => {
                let bytes = path.as_bytes();
                let copy_len = bytes.len().min(UNIX_PATH_MAX);
                out[2..2 + copy_len].copy_from_slice(&bytes[..copy_len]);
                if copy_len < UNIX_PATH_MAX {
                    out[2 + copy_len] = 0;
                    2 + copy_len + 1
                } else {
                    2 + UNIX_PATH_MAX
                }
            }
            Self::Abstract(name) => {
                let bytes = name.as_bytes();
                out[2] = 0;
                out[3..3 + bytes.len()].copy_from_slice(bytes);
                3 + bytes.len()
            }
        }
    }
}

/// Connection lifecycle state for an `AF_UNIX` socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnixConnState {
    Unconnected,
    Listening,
    Connected,
    Closed,
}

// ============================================================================
// In-flight SCM_RIGHTS FD Wrapper & Per-UID / Global Quota (S7 ResourceLedger)
// ============================================================================

static UNIX_INFLIGHT_FD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::UnixInflightFd, HeapClass::SocketObject);

const UNIX_INFLIGHT_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    UNIX_MAX_INFLIGHT_FDS as u64,
    UNIX_ROOT_RESERVE_INFLIGHT_FDS as u64,
    UNIX_MAX_INFLIGHT_FDS_PER_UID as u64,
);

#[inline]
fn map_unix_inflight_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ETOOMANYREFS,
    }
}

/// RAII quota token for one in-flight `SCM_RIGHTS` file descriptor, charging
/// both the global ceiling and the sending host UID's share (#449, #685).
struct InFlightQuotaGuard(LedgerGuard<'static>);

impl InFlightQuotaGuard {
    fn try_acquire_principal(principal: ResourcePrincipal) -> Result<Self, SyscallError> {
        UNIX_INFLIGHT_FD_LEDGER
            .try_reserve(principal, 1, UNIX_INFLIGHT_POLICY)
            .map(Self)
            .map_err(map_unix_inflight_ledger_err)
    }

    #[cfg(test)]
    fn try_acquire(sender_host_uid: u32) -> Result<Self, SyscallError> {
        Self::try_acquire_principal(ResourcePrincipal::effective_host_uid(
            sender_host_uid,
            sender_host_uid != UNMAPPED_HOST_UID,
        ))
    }
}

/// Current number of in-flight `SCM_RIGHTS` descriptors (for tests/diagnostics).
#[inline]
pub fn global_inflight_fd_count() -> usize {
    UNIX_INFLIGHT_FD_LEDGER.global_used() as usize
}

/// One detached file descriptor queued in an `AF_UNIX` message via `SCM_RIGHTS`.
pub struct InFlightFd {
    /// Detached `FileDescriptor` (unbound `cap_id` for cap-bearing types).
    pub descriptor: FileDescriptor,
    /// Original capability metadata (object + rights + flags) to re-mint in receiver.
    pub cap_entry: Option<cap::CapEntry>,
    /// If `descriptor` is a `UnixSocketFile`, its `unix_id` (for cycle detection).
    pub unix_id: Option<u64>,
    _quota: InFlightQuotaGuard,
}

/// Map an optional host UID (`None` when unmapped in a user namespace) to a
/// non-root quota bucket key (`u32::MAX`), ensuring unmapped userns processes
/// can never inherit host-root (UID 0) quota exemptions.
#[inline]
fn quota_uid_key(host_uid: Option<u32>) -> u32 {
    host_uid.unwrap_or(u32::MAX)
}

impl InFlightFd {
    pub fn try_new(
        descriptor: FileDescriptor,
        cap_entry: Option<cap::CapEntry>,
        unix_id: Option<u64>,
    ) -> Result<Self, SyscallError> {
        Self::try_new_for_principal(
            descriptor,
            cap_entry,
            unix_id,
            ResourcePrincipal::effective_host_uid(0, true),
        )
    }

    pub fn try_new_for_uid(
        descriptor: FileDescriptor,
        cap_entry: Option<cap::CapEntry>,
        unix_id: Option<u64>,
        sender_host_uid: Option<u32>,
    ) -> Result<Self, SyscallError> {
        let uid = quota_uid_key(sender_host_uid);
        Self::try_new_for_principal(
            descriptor,
            cap_entry,
            unix_id,
            ResourcePrincipal::effective_host_uid(uid, sender_host_uid.is_some()),
        )
    }

    pub fn try_new_for_principal(
        descriptor: FileDescriptor,
        cap_entry: Option<cap::CapEntry>,
        unix_id: Option<u64>,
        sender_principal: ResourcePrincipal,
    ) -> Result<Self, SyscallError> {
        let quota = InFlightQuotaGuard::try_acquire_principal(sender_principal)?;
        Ok(Self {
            descriptor,
            cap_entry,
            unix_id,
            _quota: quota,
        })
    }
}

/// One queued message in an `AF_UNIX` receive queue.
pub struct UnixMessage {
    pub data: AdmittedVec<u8>,
    pub offset: usize,
    pub sender_addr: UnixBoundAddr,
    pub sender_cred: UnixPeerCred,
    pub rights: AdmittedVec<InFlightFd>,
}

impl UnixMessage {
    /// A staged stream receive carries a single set of sender credentials.
    /// recvmsg samples SO_PASSCRED after staging, so keep this boundary even
    /// when the option is disabled while we hold the queue lock.
    #[inline]
    fn continues_stream(&self, sender: UnixPeerCred) -> bool {
        self.rights.is_empty() && self.sender_cred == sender
    }

    #[inline]
    pub fn remaining_len(&self) -> usize {
        self.data.len().saturating_sub(self.offset)
    }

    #[inline]
    pub fn remaining_slice(&self) -> &[u8] {
        let slice = self.data.as_slice();
        if self.offset >= slice.len() {
            &[]
        } else {
            &slice[self.offset..]
        }
    }
}

/// Outcome returned from `recv_with_commit` / `recv_msg_staged`.
pub struct UnixRecvChunk {
    pub data: AdmittedVec<u8>,
    pub sender_addr: UnixBoundAddr,
    pub sender_cred: UnixPeerCred,
    pub rights: AdmittedVec<InFlightFd>,
    /// Real untruncated message length (used by Linux `MSG_TRUNC` on
    /// `SOCK_DGRAM` and `SOCK_SEQPACKET` sockets).
    pub orig_len: usize,
    pub truncated: bool,
    pub eor: bool,
    pub eof: bool,
}

/// Requeue token returned alongside a staged receive so the syscall layer can
/// atomically commit or roll back on usercopy / `EMFILE` / `ENOMEM` errors
/// without holding any socket spinlock during usercopy or process locking.
pub struct StagedUnixRecv {
    pub chunk: UnixRecvChunk,
    /// Original messages popped from `rx_queue` (or remainder if stream partial).
    /// Restored verbatim on rollback; dropped on commit.
    rollback_msgs: AdmittedVec<UnixMessage>,
    /// Remainder of a partially read `SOCK_STREAM` head message, pushed back to
    /// the front of `rx_queue` on commit.
    commit_remainder: Option<UnixMessage>,
    /// Bytes removed from `queued_bytes` if committed.
    committed_bytes: usize,
    /// Whether this receive was a non-consuming `MSG_PEEK`.
    is_peek: bool,
}

impl StagedUnixRecv {
    /// Access the staged receive chunk before committing or rolling back.
    #[inline]
    pub fn chunk(&self) -> &UnixRecvChunk {
        &self.chunk
    }

    /// Take the staged `SCM_RIGHTS` descriptors out during commit (only called
    /// once usercopy and all FD/cap reservations are ready to install).
    #[inline]
    pub fn take_rights(&mut self) -> AdmittedVec<InFlightFd> {
        core::mem::replace(
            &mut self.chunk.rights,
            AdmittedVec::new(HeapClass::SocketPayload),
        )
    }
}

// ============================================================================
// Socket Inner & State
// ============================================================================

/// Default capacity of the per-socket `SOCK_STREAM` byte ring buffer (128 KiB,
/// allowing 2× 64 KiB messages in flight concurrently for pipelined streaming).
/// Allocated lazily on first plain stream write and admitted once under
/// `HeapClass::SocketPayload` so subsequent writes/reads perform zero heap allocations.
const UNIX_STREAM_RING_CAP: usize = 64 * 1024;

/// Fast-path atomic state flags on `UnixSocketState` (`fast_flags: AtomicU8`).
///
/// Synchronized with `SeqCst` against `UnixRingStorage::{tx_busy, rx_busy}` so
/// steady-state plain `SOCK_STREAM` sends/receives execute completely lock-free
/// on cache-line-isolated SPSC ring indices, while `close`, `shutdown`,
/// `SO_PASSCRED`, `SCM_RIGHTS`, and `begin_unix_recv` cleanly quiesce the ring
/// before falling back to `inner.lock()`.
const FAST_CONNECTED: u16 = 1 << 0;
const FAST_RING_READY: u16 = 1 << 1;
const FAST_SLOW_PATH: u16 = 1 << 2;
const FAST_SHUT_RD: u16 = 1 << 3;
const FAST_SHUT_WR: u16 = 1 << 4;
const FAST_PEER_EOF: u16 = 1 << 5;
const FAST_PEER_EPIPE: u16 = 1 << 6;
const FAST_CLOSED: u16 = 1 << 7;
const FAST_DGRAM_RETARGETED: u16 = 1 << 8;

#[repr(align(64))]
struct PaddedTxState {
    tail: AtomicUsize,
    msg_tail: AtomicUsize,
    tx_busy: AtomicBool,
    last_cpu: core::sync::atomic::AtomicU8,
    spin_skip: core::sync::atomic::AtomicU8,
}

#[repr(align(64))]
struct PaddedRxState {
    head: AtomicUsize,
    msg_head: AtomicUsize,
    rx_busy: AtomicBool,
    last_cpu: core::sync::atomic::AtomicU8,
    spin_skip: core::sync::atomic::AtomicU8,
}

/// Cache-line-isolated lock-free SPSC ring backing for plain `AF_UNIX`
/// `SOCK_STREAM` I/O (no `SCM_RIGHTS`, no `SO_PASSCRED`, empty `rx_queue`).
///
/// `cap` is always a power of two (`UNIX_STREAM_RING_CAP = 64 KiB`). `tail` and
/// `head` are monotonic wrapping `usize` byte counters on separate 64-byte cache
/// lines so concurrent producer (`write`) and consumer (`read`) on two vCPUs
/// never dirty each other's hot cache lines or acquire `inner.lock()`.
struct UnixRingStorage {
    base_ptr: *mut u8,
    cap: usize,
    tx: PaddedTxState,
    rx: PaddedRxState,
    /// Pre-admitted under `HeapClass::SocketPayload`. Dropped immediately on
    /// `close_unix_socket` after `FAST_CLOSED` is published and `!tx_busy && !rx_busy`.
    backing: core::cell::UnsafeCell<Option<AdmittedVec<u8>>>,
}

// SAFETY: Disjoint byte spans are strictly serialized by `tx.tx_busy` and
// `rx.rx_busy` plus `fast_flags` Dekker handshakes; `backing` is never resized
// and is only cleared in `close_unix_socket` after `FAST_CLOSED` is published
// and both `tx_busy` and `rx_busy` have quiesced to `false`.
unsafe impl Send for UnixRingStorage {}
unsafe impl Sync for UnixRingStorage {}

impl UnixRingStorage {
    fn try_new(cap: usize) -> Result<Self, SyscallError> {
        debug_assert!(cap.is_power_of_two());
        // pre-admit the full ring backing BEFORE allocating.
        let mut buf = AdmittedVec::try_zeroed(HeapClass::SocketPayload, cap)
            .map_err(|_| SyscallError::ENOMEM)?;
        let base_ptr = buf.as_mut_ptr();
        Ok(Self {
            base_ptr,
            cap,
            tx: PaddedTxState {
                tail: AtomicUsize::new(0),
                msg_tail: AtomicUsize::new(0),
                tx_busy: AtomicBool::new(false),
                last_cpu: core::sync::atomic::AtomicU8::new(u8::MAX),
                spin_skip: core::sync::atomic::AtomicU8::new(0),
            },
            rx: PaddedRxState {
                head: AtomicUsize::new(0),
                msg_head: AtomicUsize::new(0),
                rx_busy: AtomicBool::new(false),
                last_cpu: core::sync::atomic::AtomicU8::new(u8::MAX),
                spin_skip: core::sync::atomic::AtomicU8::new(0),
            },
            backing: core::cell::UnsafeCell::new(Some(buf)),
        })
    }

    /// Coherent linearizable snapshot of unread bytes in the ring.
    ///
    /// Samples `head -> tail -> head2`, retrying whenever a concurrent consumer
    /// advances `head` across the `tail` load. Once `head == head2`, `tail` was
    /// observed while the consumer sat at `head`, so the ring invariant
    /// guarantees `0 <= tail.wrapping_sub(head) <= self.cap`.
    #[inline]
    fn len(&self) -> usize {
        let mut head = self.rx.head.load(Ordering::Acquire);
        loop {
            let tail = self.tx.tail.load(Ordering::Acquire);
            let head2 = self.rx.head.load(Ordering::Acquire);
            if head == head2 {
                let diff = tail.wrapping_sub(head);
                return if diff <= self.cap { diff } else { 0 };
            }
            head = head2;
            core::hint::spin_loop();
        }
    }

    /// Coherent linearizable snapshot of queued datagram count in the ring.
    #[inline]
    fn msg_len(&self) -> usize {
        let mut head = self.rx.msg_head.load(Ordering::Acquire);
        loop {
            let tail = self.tx.msg_tail.load(Ordering::Acquire);
            let head2 = self.rx.msg_head.load(Ordering::Acquire);
            if head == head2 {
                let diff = tail.wrapping_sub(head);
                return if diff <= UNIX_MAX_QUEUE_MSGS { diff } else { 0 };
            }
            head = head2;
            core::hint::spin_loop();
        }
    }

    /// # Safety
    /// Caller must guarantee `start + len <= self.cap`, backing is live, and
    /// no concurrent writer holds a mutable slice overlapping `[start..start + len)`.
    #[inline]
    unsafe fn read_slice(&self, start: usize, len: usize) -> &[u8] {
        debug_assert!(start.checked_add(len).is_some_and(|end| end <= self.cap));
        core::slice::from_raw_parts(self.base_ptr.add(start), len)
    }

    /// # Safety
    /// Caller must guarantee `start + len <= self.cap`, backing is live, and
    /// no concurrent reader or writer accesses `[start..start + len)`.
    #[inline]
    unsafe fn write_ptr(&self, start: usize, len: usize) -> *mut u8 {
        debug_assert!(start.checked_add(len).is_some_and(|end| end <= self.cap));
        self.base_ptr.add(start)
    }

    /// Copy all currently buffered bytes into a freshly admitted `AdmittedVec`
    /// WITHOUT advancing `rx.head` / `rx.msg_head`. Caller must invoke
    /// [`commit_drain_head`] only after all fallible destination allocations
    /// succeed so an `ENOMEM` never loses queued data.
    ///
    /// # Safety
    /// Caller must hold exclusive quiesced access (`FAST_SLOW_PATH` or
    /// `FAST_CLOSED` set and `!tx_busy && !rx_busy`, under `inner.lock()`).
    unsafe fn copy_to_admitted_vec_no_advance(
        &self,
    ) -> Result<(AdmittedVec<u8>, usize), SyscallError> {
        let head = self.rx.head.load(Ordering::Acquire);
        let tail = self.tx.tail.load(Ordering::Acquire);
        let n = tail.wrapping_sub(head);
        // pre-admit exact payload storage BEFORE allocating.
        let mut out = AdmittedVec::try_zeroed(HeapClass::SocketPayload, n)
            .map_err(|_| SyscallError::ENOMEM)?;
        if n > 0 && (*self.backing.get()).is_some() {
            let off = head & (self.cap - 1);
            let first = n.min(self.cap - off);
            let dst = out.as_mut_slice();
            dst[..first].copy_from_slice(self.read_slice(off, first));
            let second = n - first;
            if second > 0 {
                dst[first..n].copy_from_slice(self.read_slice(0, second));
            }
        }
        Ok((out, tail))
    }

    /// Commit a prior [`copy_to_admitted_vec_no_advance`] drain by advancing
    /// both `rx.msg_head` and `rx.head` to match the quiesced producer counters.
    ///
    /// # Safety
    /// Same exclusive quiesced preconditions as [`copy_to_admitted_vec_no_advance`].
    unsafe fn commit_drain_head(&self, tail: usize) {
        self.rx
            .msg_head
            .store(self.tx.msg_tail.load(Ordering::Acquire), Ordering::Release);
        self.rx.head.store(tail, Ordering::Release);
    }

    /// Release the 64 KiB `HeapClass::SocketPayload` backing on socket close.
    ///
    /// # Safety
    /// Caller must have published `FAST_CLOSED` (`SeqCst`) and waited for both
    /// `tx.tx_busy` and `rx.rx_busy` to become `false` (`SeqCst`).
    unsafe fn take_backing(&self) -> Option<AdmittedVec<u8>> {
        self.commit_drain_head(self.tx.tail.load(Ordering::Acquire));
        (*self.backing.get()).take()
    }
}

struct UnixInner {
    /// Used only after exclusive removal from UNIX_TABLE. The closer owns
    /// the list head on its stack, even if dropping another file can sleep.
    close_next: Option<Arc<UnixSocketState>>,
    state: UnixConnState,
    bound: UnixBoundAddr,
    peer_id: Option<u64>,
    /// Incoming SOCK_DGRAM connections. A datagram receiver need not be
    /// connected itself, and may have many senders waiting on its RX space.
    dgram_connected_peers: AdmittedSet<u64>,
    /// Lazily populated weak handle to the connected peer (`peer_id`) so hot
    /// `SOCK_STREAM` sends/receives avoid `UNIX_TABLE.read()` BTreeMap lookups.
    /// Always validated against `peer_id` after `upgrade()` and cannot form cycles.
    peer_weak: Option<alloc::sync::Weak<UnixSocketState>>,
    peer_addr: UnixBoundAddr,
    peer_cred: Option<UnixPeerCred>,
    /// True once the connected peer has been closed.
    peer_closed: bool,
    /// True once the connected peer shut down its write half (`SHUT_WR`),
    /// producing EOF / `POLLRDHUP` on local reads while preserving the reverse
    /// write direction back to the peer.
    peer_shut_wr: bool,
    /// True once the connected peer shut down its read half (`SHUT_RD`),
    /// causing local writes to fail with `EPIPE`.
    peer_shut_rd: bool,
    shut_flags: u8,
    backlog: usize,
    accept_queue: AdmittedDeque<u64>,
    rx_queue: AdmittedDeque<UnixMessage>,
    /// Bytes currently queued in `rx_queue` (excludes lock-free `stream_ring` bytes).
    queued_bytes: usize,
    /// Serializes multi-threaded staged receives without holding the spinlock
    /// across usercopy / FD installation.
    rx_in_progress: bool,
    /// Number of popped `rx_queue` message slots currently held by an active
    /// non-peek staged receive. `send_unix_message` counts these against
    /// `UNIX_MAX_QUEUE_MSGS` and reserves `staged_slots + 1` deque capacity so
    /// commit/rollback push-front is always allocation-free and infallible.
    staged_slots: usize,
    /// Original unread payload length of the front boundary-preserving message
    /// currently popped for a non-peek staged receive, kept visible to
    /// `FIONREAD` until `commit_unix_recv` or `rollback_unix_recv` completes.
    staged_front_len: Option<usize>,
    /// `AF_UNIX` socket IDs currently held in an active staged receive's
    /// `SCM_RIGHTS` array (visible to `check_rights_acyclic` until commit or
    /// rollback releases ownership). Heap-allocated lazily so sockets without
    /// in-flight `AF_UNIX` FDs pay zero bytes for `SCM_MAX_FD = 253`.
    staged_unix_ids: AdmittedVec<u64>,
}

impl UnixInner {
    fn new() -> Self {
        Self {
            close_next: None,
            state: UnixConnState::Unconnected,
            bound: UnixBoundAddr::Unbound,
            peer_id: None,
            dgram_connected_peers: AdmittedSet::new(HeapClass::SocketObject),
            peer_weak: None,
            peer_addr: UnixBoundAddr::Unbound,
            peer_cred: None,
            peer_closed: false,
            peer_shut_wr: false,
            peer_shut_rd: false,
            shut_flags: 0,
            backlog: 0,
            accept_queue: AdmittedDeque::new(HeapClass::SocketObject),
            rx_queue: AdmittedDeque::new(HeapClass::SocketObject),
            queued_bytes: 0,
            rx_in_progress: false,
            staged_slots: 0,
            staged_front_len: None,
            staged_unix_ids: AdmittedVec::new(HeapClass::SocketPayload),
        }
    }
}

/// Core kernel object for an `AF_UNIX` socket.
pub struct UnixSocketState {
    pub id: u64,
    pub ty: UnixSockType,
    pub net_ns_id: cap::NamespaceId,
    pub creator: lsm::ProcessCtx,
    pub creator_cred: UnixPeerCred,
    /// Canonical S7 charging principal for this socket in `UNIX_SOCKET_LEDGER`
    /// (preserves both host UID and `in_initial_user_ns` provenance).
    quota_principal: ResourcePrincipal,
    refcount: AtomicUsize,
    file_status_flags: AtomicU32,
    rcvbuf: AtomicU32,
    sndbuf: AtomicU32,
    rcvtimeo_us: AtomicU64,
    sndtimeo_us: AtomicU64,
    passcred: AtomicBool,
    pending_error: AtomicI32,
    /// Lock-free cached `UnixBoundAddr::lsm_hash()` mirrors of `inner.bound`
    /// and `inner.peer_addr`, updated with `Release` wherever those fields
    /// change so hot `lsm_ctx()` avoids taking `self.inner.lock()`.
    lsm_local_hash: AtomicU64,
    lsm_remote_hash: AtomicU64,
    /// Lock-free SPSC fast-path state bitmask (`FAST_*`).
    fast_flags: core::sync::atomic::AtomicU16,
    /// Immutable-once-set connected peer weak handle for `SOCK_STREAM` fast path.
    fast_peer: spin::Once<alloc::sync::Weak<UnixSocketState>>,
    /// Lazily initialized cache-line-isolated SPSC ring buffer for plain
    /// `SOCK_STREAM` traffic (allocated once under `HeapClass::SocketPayload`).
    ring: spin::Once<UnixRingStorage>,
    rx_wait: net::WaitQueue,
    tx_wait: net::WaitQueue,
    accept_wait: net::WaitQueue,
    has_bpf_filter: AtomicBool,
    bpf_filter: Mutex<Option<Arc<dyn net::SocketBpfFilter>>>,
    /// Monotonic DFS walk generation stamped exclusively under
    /// `SCM_RIGHTS_GRAPH_LOCK` for O(1) visited checks in `check_rights_acyclic`
    /// (`#449` kc-socket-syscalls-13).
    rights_dfs_gen: AtomicU64,
    inner: Mutex<UnixInner>,
    /// Heap charge covering this `Arc<UnixSocketState>` allocation.
    _arc_charge: HeapCharge,
}

impl UnixSocketState {
    fn try_new_arc(
        id: u64,
        ty: UnixSockType,
        net_ns_id: cap::NamespaceId,
        creator: lsm::ProcessCtx,
        creator_cred: UnixPeerCred,
    ) -> Result<Arc<Self>, SyscallError> {
        let uid = quota_uid_key(creator_cred.host_uid);
        Self::try_new_arc_charged(
            id,
            ty,
            net_ns_id,
            creator,
            creator_cred,
            ResourcePrincipal::effective_host_uid(uid, creator_cred.host_uid.is_some()),
        )
    }

    fn try_new_arc_charged(
        id: u64,
        ty: UnixSockType,
        net_ns_id: cap::NamespaceId,
        creator: lsm::ProcessCtx,
        creator_cred: UnixPeerCred,
        quota_principal: ResourcePrincipal,
    ) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            id,
            ty,
            net_ns_id,
            creator,
            creator_cred,
            quota_principal,
            refcount: AtomicUsize::new(1),
            file_status_flags: AtomicU32::new(0),
            rcvbuf: AtomicU32::new(UNIX_DEFAULT_BUF_BYTES as u32),
            sndbuf: AtomicU32::new(UNIX_DEFAULT_BUF_BYTES as u32),
            rcvtimeo_us: AtomicU64::new(0),
            sndtimeo_us: AtomicU64::new(0),
            passcred: AtomicBool::new(false),
            pending_error: AtomicI32::new(0),
            lsm_local_hash: AtomicU64::new(UnixBoundAddr::Unbound.lsm_hash()),
            lsm_remote_hash: AtomicU64::new(UnixBoundAddr::Unbound.lsm_hash()),
            fast_flags: core::sync::atomic::AtomicU16::new(0),
            fast_peer: spin::Once::new(),
            ring: spin::Once::new(),
            rx_wait: net::WaitQueue::new(HeapClass::SocketObject),
            tx_wait: net::WaitQueue::new(HeapClass::SocketObject),
            accept_wait: net::WaitQueue::new(HeapClass::SocketObject),
            has_bpf_filter: AtomicBool::new(false),
            bpf_filter: Mutex::new(None),
            rights_dfs_gen: AtomicU64::new(0),
            inner: Mutex::new(UnixInner::new()),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn set_bpf_filter(&self, filter: Arc<dyn net::SocketBpfFilter>) {
        // Drop any displaced filter strictly outside `self.bpf_filter.lock()` because
        // `KernelJitExecRegion::drop` acquires kernel PT lock + cross-CPU TLB shootdown.
        let old = {
            let mut guard = self.bpf_filter.lock();
            let prev = guard.replace(filter);
            self.has_bpf_filter.store(true, Ordering::Release);
            prev
        };
        drop(old);
        if (self.rcvbuf() as usize) > UNIX_STREAM_RING_CAP {
            let peer_id = self.inner.lock().peer_id;
            self.notify_tx_capacity_growth(peer_id);
        }
    }

    #[inline]
    pub fn detach_bpf_filter(&self) -> bool {
        let old = {
            let mut guard = self.bpf_filter.lock();
            let prev = guard.take();
            self.has_bpf_filter.store(false, Ordering::Release);
            prev
        };
        let had = old.is_some();
        drop(old);
        had
    }

    #[inline]
    pub fn has_bpf_filter(&self) -> bool {
        self.has_bpf_filter.load(Ordering::Acquire)
    }

    #[inline]
    pub fn eval_bpf_filter(&self, pkt: &[u8]) -> Option<usize> {
        if !self.has_bpf_filter.load(Ordering::Acquire) {
            return None;
        }
        let filter = self.bpf_filter.lock().clone()?;
        Some(filter.filter_packet(pkt, &net::BpfPktMeta::default()))
    }

    #[inline]
    fn stream_ring_len(&self) -> usize {
        self.ring.get().map_or(0, |r| r.len())
    }

    #[inline]
    fn ring_msg_len(&self) -> usize {
        self.ring.get().map_or(0, |r| r.msg_len())
    }

    #[inline]
    fn total_queued_bytes(&self, inner: &UnixInner) -> usize {
        inner.queued_bytes.saturating_add(self.stream_ring_len())
    }

    #[inline]
    fn set_fast_bits(&self, bits: u16) {
        self.fast_flags.fetch_or(bits, Ordering::SeqCst);
    }

    #[inline]
    fn clear_fast_bits(&self, bits: u16) {
        self.fast_flags.fetch_and(!bits, Ordering::SeqCst);
    }

    /// Synchronize `FAST_SLOW_PATH` under `self.inner.lock()`.
    #[inline]
    fn sync_slow_flag(&self, inner: &UnixInner) {
        if !inner.rx_queue.is_empty()
            || inner.staged_slots > 0
            || inner.rx_in_progress
            || self.passcred()
        {
            self.set_fast_bits(FAST_SLOW_PATH);
        } else {
            self.clear_fast_bits(FAST_SLOW_PATH);
        }
    }

    #[inline]
    fn ring_is_busy(&self) -> bool {
        self.ring.get().is_some_and(|r| {
            r.tx.tx_busy.load(Ordering::SeqCst) || r.rx.rx_busy.load(Ordering::SeqCst)
        })
    }

    /// Flush any buffered bytes from `self.ring` into `inner.rx_queue` while
    /// holding `self.inner.lock()` and after verifying `!self.ring_is_busy()`
    /// with `FAST_SLOW_PATH` already set.
    fn flush_stream_ring_locked(
        &self,
        inner: &mut UnixInner,
        push_front: bool,
    ) -> Result<(), SyscallError> {
        let Some(ring) = self.ring.get() else {
            return Ok(());
        };
        let n = ring.len();
        if n == 0 {
            return Ok(());
        }
        if self.ty == UnixSockType::Dgram {
            // Unpack framed `[len: u32 LE][payload: len bytes]` datagrams from the
            // SPSC ring back into individual `UnixMessage` entries so slow-path
            // `recvmsg`/`MSG_PEEK`/`SO_PASSCRED` preserve exact message boundaries.
            // Copy without advancing `rx.head` until all allocations and pushes
            // succeed so an `ENOMEM` never loses queued datagrams.
            let (raw, tail) = unsafe { ring.copy_to_admitted_vec_no_advance()? };
            let slice = raw.as_slice();
            let mut pos = 0usize;
            let mut count = 0usize;
            while pos + 4 <= slice.len() {
                let mlen = u32::from_le_bytes([
                    slice[pos],
                    slice[pos + 1],
                    slice[pos + 2],
                    slice[pos + 3],
                ]) as usize;
                pos += 4;
                if pos + mlen > slice.len() {
                    break;
                }
                pos += mlen;
                count += 1;
            }
            if count == 0 {
                unsafe { ring.commit_drain_head(tail) };
                return Ok(());
            }
            let reserve_need = inner.staged_slots.saturating_add(count);
            inner
                .rx_queue
                .try_reserve(reserve_need)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut msgs: AdmittedVec<UnixMessage> = AdmittedVec::new(HeapClass::SocketPayload);
            msgs.try_reserve(count).map_err(|_| SyscallError::ENOMEM)?;
            let mut cursor = 0usize;
            let mut total_payload = 0usize;
            while cursor + 4 <= slice.len() {
                let mlen = u32::from_le_bytes([
                    slice[cursor],
                    slice[cursor + 1],
                    slice[cursor + 2],
                    slice[cursor + 3],
                ]) as usize;
                cursor += 4;
                if cursor + mlen > slice.len() {
                    break;
                }
                let payload = AdmittedVec::try_copy_from_slice(
                    HeapClass::SocketPayload,
                    &slice[cursor..cursor + mlen],
                )
                .map_err(|_| SyscallError::ENOMEM)?;
                cursor += mlen;
                total_payload = total_payload.saturating_add(mlen);
                let _ = msgs.try_push(UnixMessage {
                    data: payload,
                    offset: 0,
                    sender_addr: inner.peer_addr,
                    sender_cred: inner.peer_cred.unwrap_or_default(),
                    rights: AdmittedVec::new(HeapClass::SocketPayload),
                });
            }
            if push_front {
                while let Some(msg) = msgs.pop() {
                    inner
                        .rx_queue
                        .try_push_front(msg)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            } else {
                for msg in msgs.into_iter() {
                    inner
                        .rx_queue
                        .try_push_back(msg)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            inner.queued_bytes = inner.queued_bytes.saturating_add(total_payload);
            unsafe { ring.commit_drain_head(tail) };
            return Ok(());
        }
        let reserve_need = inner.staged_slots.saturating_add(1);
        inner
            .rx_queue
            .try_reserve(reserve_need)
            .map_err(|_| SyscallError::ENOMEM)?;
        // SAFETY: Caller set `FAST_SLOW_PATH` (`SeqCst`), waited until
        // `!tx_busy && !rx_busy`, and holds `self.inner.lock()`.
        let (data, tail) = unsafe { ring.copy_to_admitted_vec_no_advance()? };
        let msg = UnixMessage {
            data,
            offset: 0,
            sender_addr: inner.peer_addr,
            // The plain stream ring carries no per-write credentials. A
            // later SO_PASSCRED must not attribute those bytes to the peer
            // that originally opened this (possibly shared) socket.
            sender_cred: UnixPeerCred::default(),
            rights: AdmittedVec::new(HeapClass::SocketPayload),
        };
        let pushed = if push_front {
            inner.rx_queue.try_push_front(msg)
        } else {
            inner.rx_queue.try_push_back(msg)
        };
        pushed.map_err(|_| SyscallError::ENOMEM)?;
        inner.queued_bytes = inner.queued_bytes.saturating_add(n);
        unsafe { ring.commit_drain_head(tail) };
        Ok(())
    }

    /// Ensure the SPSC ring buffer is allocated (outside `self.inner.lock()`).
    fn ensure_ring_initialized(&self) -> Result<&UnixRingStorage, SyscallError> {
        if let Some(ring) = self.ring.get() {
            return Ok(ring);
        }
        // Keep comfortable per-process `OWNER_NON_EXEC_BYTES` headroom so a
        // compositor/daemon with many AF_UNIX clients does not pin its entire
        // owner budget in optional fast-path rings; callers fall back to
        // `send_unix_message` on `ENOMEM`.
        const MIN_OWNER_NON_EXEC_HEADROOM: usize = 192 * 1024;
        if let Some(rem) = mm::heap_admission::current_owner_non_exec_remaining() {
            if rem < UNIX_STREAM_RING_CAP.saturating_add(MIN_OWNER_NON_EXEC_HEADROOM) {
                return Err(SyscallError::ENOMEM);
            }
        }
        let fresh = UnixRingStorage::try_new(UNIX_STREAM_RING_CAP)?;
        let ring = self.ring.call_once(|| fresh);
        self.set_fast_bits(FAST_RING_READY);
        Ok(ring)
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "UnixSocketState refcount underflow");
        prev.saturating_sub(1)
    }

    #[inline]
    pub fn file_status_flags(&self) -> u32 {
        self.file_status_flags.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_file_status_flags(&self, flags: u32) {
        self.file_status_flags.store(flags, Ordering::Release);
    }

    #[inline]
    pub fn rcvbuf(&self) -> u32 {
        self.rcvbuf.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_rcvbuf(&self, val: u32) {
        let clamped = val.clamp(UNIX_MIN_BUF_BYTES as u32, UNIX_MAX_BUF_BYTES as u32);
        let prev = self.rcvbuf.swap(clamped, Ordering::AcqRel);
        if clamped > prev {
            let peer_id = self.inner.lock().peer_id;
            self.notify_tx_capacity_growth(peer_id);
        }
    }

    #[inline]
    pub fn sndbuf(&self) -> u32 {
        self.sndbuf.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_sndbuf(&self, val: u32) {
        let clamped = val.clamp(UNIX_MIN_BUF_BYTES as u32, UNIX_MAX_BUF_BYTES as u32);
        self.sndbuf.store(clamped, Ordering::Release);
    }

    #[inline]
    pub fn rcvtimeo_us(&self) -> u64 {
        self.rcvtimeo_us.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_rcvtimeo_us(&self, us: u64) {
        self.rcvtimeo_us.store(us, Ordering::Release);
    }

    #[inline]
    pub fn sndtimeo_us(&self) -> u64 {
        self.sndtimeo_us.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_sndtimeo_us(&self, us: u64) {
        self.sndtimeo_us.store(us, Ordering::Release);
    }

    #[inline]
    pub fn passcred(&self) -> bool {
        self.passcred.load(Ordering::Acquire)
    }

    /// Wake writers blocked on `tx_wait` and notify the connected peer's wait key
    /// when switching from the 64 KiB direct ring to `rx_queue` restores writability
    /// (e.g. `MSG_PEEK`, `SO_PASSCRED`, or `SO_ATTACH_FILTER` with `SO_RCVBUF > 64 KiB`).
    #[inline]
    fn notify_tx_capacity_growth(&self, peer_id: Option<u64>) {
        self.tx_wait.wake_all();
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(self.id));
        if self.ty == UnixSockType::Dgram {
            self.notify_dgram_senders();
        } else if let Some(pid) = peer_id {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(pid));
        }
    }

    /// Blocking senders sleep on *our* tx_wait, but poll/epoll subscribe to
    /// each sender's own key. Snapshot sorted IDs in bounded stack batches.
    /// Resume by ID so concurrent removals cannot shift an unseen sender
    /// past the cursor. Never invoke a wakeup callback under an inner lock.
    fn notify_dgram_senders(&self) {
        if self.ty != UnixSockType::Dgram || !crate::wait_key::has_active_watchers() {
            return;
        }
        let mut batch = [0u64; 16];
        let mut start = 0;
        let mut end = u64::MAX;
        loop {
            let mut count = 0;
            {
                let inner = self.inner.lock();
                let senders = &inner.dgram_connected_peers;
                if start == 0 {
                    // Bound this walk even under continuous new connections.
                    let Some(&last) = senders.iter().next_back() else {
                        return;
                    };
                    end = last;
                }
                for &id in senders.range(start..=end).take(batch.len()) {
                    batch[count] = id;
                    count += 1;
                }
            }
            for &id in &batch[..count] {
                // Self-connect disables the fast ring. Slow paths also
                // publish our own key, so avoid synthesizing a second edge.
                if id != self.id {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(id));
                }
            }
            if count < batch.len() || batch[count - 1] == end {
                return;
            }
            start = batch[count - 1] + 1;
        }
    }

    #[inline]
    pub fn set_passcred(&self, enabled: bool) {
        let (notify, peer_id) = {
            let inner = self.inner.lock();
            self.passcred.store(enabled, Ordering::Release);
            self.sync_slow_flag(&inner);
            (
                enabled && (self.rcvbuf() as usize) > UNIX_STREAM_RING_CAP,
                inner.peer_id,
            )
        };
        if notify {
            self.notify_tx_capacity_growth(peer_id);
        }
    }

    #[inline]
    pub fn take_pending_error(&self) -> i32 {
        self.pending_error.swap(0, Ordering::AcqRel)
    }

    #[inline]
    pub fn bound_addr(&self) -> UnixBoundAddr {
        self.inner.lock().bound
    }

    #[inline]
    pub fn is_listening(&self) -> bool {
        self.inner.lock().state == UnixConnState::Listening
    }

    /// Internal `FIONREAD` / `SIOCINQ` implementation for `AF_UNIX` sockets.
    ///
    /// For `SOCK_DGRAM`, serializes the ring-header peek with `flush_stream_ring_locked`
    /// and `close_unix_socket` under `self.inner.lock()` while taking a non-blocking
    /// `rx_busy` lock to exclude lock-free `recv_unix_dgram_fast`. On `rx_busy`
    /// contention, `inner` is released before retrying; when `allow_yield` is
    /// `false` (Tier-1 on-CPU fast path), returns `None` instead of yielding so
    /// the caller falls back to full `sys_ioctl` without migrating CPUs.
    fn fionread_bytes_inner(
        &self,
        allow_yield: bool,
    ) -> Option<Result<usize, crate::syscall::SyscallError>> {
        struct RxBusyGuard<'a> {
            ring: &'a UnixRingStorage,
        }
        impl Drop for RxBusyGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.ring.rx.rx_busy.store(false, Ordering::Release);
            }
        }

        let mut spins = 0usize;
        loop {
            let inner = self.inner.lock();
            if inner.state == UnixConnState::Listening {
                return Some(Err(crate::syscall::SyscallError::EINVAL));
            }
            match self.ty {
                UnixSockType::Stream | UnixSockType::SeqPacket => {
                    return Some(Ok(self.total_queued_bytes(&inner)));
                }
                UnixSockType::Dgram => {
                    if let Some(len) = inner.staged_front_len {
                        return Some(Ok(len));
                    }
                    if let Some(front) = inner.rx_queue.front() {
                        return Some(Ok(front.remaining_len()));
                    }
                    let Some(ring) = self.ring.get() else {
                        return Some(Ok(0));
                    };
                    if (self.fast_flags.load(Ordering::Acquire) & FAST_CLOSED) != 0 {
                        return Some(Ok(0));
                    }
                    if ring
                        .rx
                        .rx_busy
                        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
                        .is_ok()
                    {
                        let _rx_guard = RxBusyGuard { ring };
                        if (self.fast_flags.load(Ordering::SeqCst) & FAST_CLOSED) != 0 {
                            return Some(Ok(0));
                        }
                        let head = ring.rx.head.load(Ordering::Relaxed);
                        let tail = ring.tx.tail.load(Ordering::Acquire);
                        let avail = tail.wrapping_sub(head);
                        if avail < 4 || avail > ring.cap {
                            return Some(Ok(0));
                        }
                        let mask = ring.cap - 1;
                        let hdr_off = head & mask;
                        let mut hdr = [0u8; 4];
                        if hdr_off + 4 <= ring.cap {
                            hdr.copy_from_slice(unsafe { ring.read_slice(hdr_off, 4) });
                        } else {
                            for (i, slot) in hdr.iter_mut().enumerate() {
                                let p = (head.wrapping_add(i)) & mask;
                                *slot = unsafe { ring.read_slice(p, 1)[0] };
                            }
                        }
                        let msg_len = u32::from_le_bytes(hdr) as usize;
                        let out = if msg_len.checked_add(4).is_some_and(|n| n <= avail) {
                            msg_len
                        } else {
                            0
                        };
                        return Some(Ok(out));
                    }
                }
            }
            drop(inner);

            spins = spins.wrapping_add(1);
            if !allow_yield {
                if spins >= 16 {
                    return None;
                }
                core::hint::spin_loop();
            } else if (spins & 0x3f) == 0 {
                crate::cond_resched();
            } else {
                core::hint::spin_loop();
            }
        }
    }

    /// Non-yielding `ioctl(FIONREAD / SIOCINQ)` query for Tier-1 on-CPU paths.
    ///
    /// Returns `None` if a datagram ring reader holds `rx_busy` and yielding
    /// would be required, allowing the caller to fall back to `sys_ioctl`.
    #[inline]
    pub fn try_fionread_bytes_nonblocking(
        &self,
    ) -> Option<Result<usize, crate::syscall::SyscallError>> {
        self.fionread_bytes_inner(false)
    }

    /// Return unread byte count for Linux `ioctl(FIONREAD / SIOCINQ)`.
    ///
    /// - Listening sockets return `EINVAL`.
    /// - `SOCK_STREAM` and `SOCK_SEQPACKET` return total unread payload bytes
    ///   (matching Linux `unix_inq_len`, which sums all queued records for
    ///   `SOCK_SEQPACKET`).
    /// - `SOCK_DGRAM` returns the payload size of the next queued datagram
    ///   (preserving any in-flight staged receive before commit/rollback, then
    ///   checking `rx_queue` and the lock-free SPSC datagram ring).
    #[inline]
    pub fn fionread_bytes(&self) -> Result<usize, crate::syscall::SyscallError> {
        self.fionread_bytes_inner(true)
            .expect("blocking fionread_bytes_inner always resolves")
    }

    #[inline]
    pub fn peer_cred(&self) -> Option<UnixPeerCred> {
        self.inner.lock().peer_cred
    }

    /// Build an `lsm::NetCtx` snapshot for mandatory LSM mediation.
    pub fn lsm_ctx(&self, cap_id: Option<cap::CapId>) -> lsm::NetCtx {
        lsm::NetCtx {
            socket_id: self.id,
            // AF_UNIX uses proto=0 on the wire; encode 1 (AF_UNIX) in NetCtx.proto
            // so LSM policies can distinguish local sockets from TCP(6)/UDP(17).
            proto: 1,
            local: self.lsm_local_hash.load(Ordering::Acquire),
            local_port: 0,
            remote: self.lsm_remote_hash.load(Ordering::Acquire),
            remote_port: 0,
            cap: cap_id,
        }
    }

    /// Peer bound address (for `getpeername(2)`).
    pub fn peer_bound_addr(&self) -> Result<UnixBoundAddr, SyscallError> {
        let peer_id = {
            let inner = self.inner.lock();
            if inner.state != UnixConnState::Connected {
                return Err(SyscallError::ENOTCONN);
            }
            match inner.peer_id {
                Some(id) => id,
                None => return Ok(inner.peer_addr),
            }
        };
        if let Some(peer) = get_unix_socket(peer_id) {
            Ok(peer.bound_addr())
        } else {
            // Peer closed after connect: Linux still reports cached peer address
            // or ENOTCONN if never bound.
            Ok(self.inner.lock().peer_addr)
        }
    }

    /// Non-consuming readiness snapshot for `poll`/`select`.
    pub fn poll_readiness(&self) -> PollStatus {
        let (
            state,
            has_rx,
            has_accept,
            peer_id,
            peer_closed,
            peer_shut_wr,
            peer_shut_rd,
            shut_flags,
        ) = {
            let inner = self.inner.lock();
            (
                inner.state,
                !inner.rx_queue.is_empty() || self.stream_ring_len() > 0,
                !inner.accept_queue.is_empty(),
                inner.peer_id,
                inner.peer_closed,
                inner.peer_shut_wr,
                inner.peer_shut_rd,
                inner.shut_flags,
            )
        };

        let shut_rd = (shut_flags & SHUT_RD_BIT) != 0;
        let shut_wr = (shut_flags & SHUT_WR_BIT) != 0;

        match state {
            UnixConnState::Closed => PollStatus {
                readable: true,
                writable: true,
                hup: true,
                err: false,
                rdhup: true,
            },
            UnixConnState::Listening => PollStatus {
                readable: has_accept,
                writable: false,
                hup: false,
                err: false,
                rdhup: false,
            },
            UnixConnState::Unconnected => {
                if self.ty == UnixSockType::Dgram {
                    PollStatus {
                        readable: has_rx || shut_rd,
                        writable: !shut_wr,
                        hup: false,
                        err: false,
                        rdhup: false,
                    }
                } else {
                    // Unconnected stream/seqpacket: Linux reports POLLHUP (not connected yet)
                    PollStatus {
                        readable: false,
                        writable: !shut_wr,
                        hup: true,
                        err: false,
                        rdhup: false,
                    }
                }
            }
            UnixConnState::Connected => {
                let peer_space = if peer_closed || peer_shut_rd || shut_wr {
                    true
                } else if let Some(pid) = peer_id {
                    if let Some(peer) = get_unix_socket(pid) {
                        let p = peer.inner.lock();
                        let rcvbuf = peer.rcvbuf() as usize;
                        let self_flags = self.fast_flags.load(Ordering::Acquire);
                        let pflags = peer.fast_flags.load(Ordering::Acquire);
                        let dgram_ring_active = peer.ty == UnixSockType::Dgram
                            && (pflags & FAST_RING_READY) != 0
                            && (pflags & (FAST_SLOW_PATH | FAST_DGRAM_RETARGETED)) == 0
                            && (self_flags & FAST_DGRAM_RETARGETED) == 0
                            && !peer.passcred()
                            && !peer.has_bpf_filter();
                        let eff_cap = rcvbuf;
                        let queued_bytes = peer.total_queued_bytes(&p);
                        let has_byte_space = if dgram_ring_active && rcvbuf <= UNIX_STREAM_RING_CAP
                        {
                            // Framed SOCK_DGRAM records use a 4-byte LE header; require room
                            // for at least a 1-byte datagram (or empty ring fallback).
                            queued_bytes == 0 || queued_bytes.saturating_add(4) < eff_cap
                        } else {
                            queued_bytes < eff_cap
                        };
                        // A send to a read-shut datagram destination returns
                        // EPIPE immediately, even while its RX queue is full.
                        (self.ty == UnixSockType::Dgram && (p.shut_flags & SHUT_RD_BIT) != 0)
                            || (p.state != UnixConnState::Closed
                                && p.rx_queue
                                    .len()
                                    .saturating_add(p.staged_slots)
                                    .saturating_add(peer.ring_msg_len())
                                    < UNIX_MAX_QUEUE_MSGS
                                && has_byte_space)
                    } else {
                        true
                    }
                } else {
                    true
                };

                let rdhup = peer_closed || peer_shut_wr || shut_rd;
                let hup = peer_closed || (peer_shut_wr && shut_wr) || (peer_shut_rd && shut_rd);
                // DGRAM recv does not treat peer_closed as EOF when rx_queue is empty,
                // so only connection-oriented sockets (STREAM/SEQPACKET) report POLLIN on peer close.
                let readable = if self.ty.is_connection_oriented() {
                    has_rx || peer_closed || peer_shut_wr || shut_rd
                } else {
                    has_rx || shut_rd
                };
                let writable = peer_space;

                PollStatus {
                    readable,
                    writable,
                    hup,
                    err: false,
                    rdhup,
                }
            }
        }
    }

    /// Wait queue for accept (used by blocking `accept`/`accept4`).
    #[inline]
    pub fn accept_wait_queue(&self) -> &net::WaitQueue {
        &self.accept_wait
    }

    /// Wait queue for receive readiness.
    #[inline]
    pub fn rx_wait_queue(&self) -> &net::WaitQueue {
        &self.rx_wait
    }

    /// Wait queue for send space readiness.
    #[inline]
    pub fn tx_wait_queue(&self) -> &net::WaitQueue {
        &self.tx_wait
    }

    /// True if accept queue currently has at least one pending child socket.
    pub fn has_pending_accept(&self) -> bool {
        !self.inner.lock().accept_queue.is_empty()
    }

    /// Atomically pop one pending accepted child socket id (called AFTER
    /// `RF180-37` FD/cap preflight).
    pub fn pop_pending_accept(&self) -> Result<Option<Arc<UnixSocketState>>, SyscallError> {
        let child_id = {
            let mut inner = self.inner.lock();
            if inner.state != UnixConnState::Listening {
                return Err(SyscallError::EINVAL);
            }
            inner.accept_queue.pop_front_retaining_capacity()
        };
        match child_id {
            Some(id) => match get_unix_socket(id) {
                Some(child) => Ok(Some(child)),
                None => Ok(None),
            },
            None => Ok(None),
        }
    }
}

// ============================================================================
// Global AF_UNIX Registry
// ============================================================================

/// An owning VFS inode reference with the filesystem-specific type erased.
/// The socket registry only needs its lifetime.
pub type SocketInodePin = Arc<dyn Send + Sync>;

struct FsSocketBinding {
    owner: u64,
    _pin: SocketInodePin,
}

/// Shared S7 ledger for `AF_UNIX` socket quotas (effective host UID, 1/4 share,
/// `UNIX_ROOT_RESERVE_SOCKETS` reserved for initial-`user_ns` host root).
static UNIX_SOCKET_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::UnixSocket, HeapClass::SocketObject);

const UNIX_SOCKET_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    UNIX_MAX_SOCKETS as u64,
    UNIX_ROOT_RESERVE_SOCKETS as u64,
    UNIX_MAX_SOCKETS_PER_UID as u64,
);

#[inline]
fn map_unix_socket_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENFILE,
    }
}

struct RegisteredUnixSocket {
    sock: Arc<UnixSocketState>,
    _quota: LedgerGuard<'static>,
}

struct UnixSocketTable {
    sockets: AdmittedMap<u64, RegisteredUnixSocket>,
    fs_bindings: AdmittedMap<FsSocketKey, FsSocketBinding>,
    abstract_bindings: AdmittedMap<(cap::NamespaceId, UnixAbstractName), u64>,
}

impl UnixSocketTable {
    const fn new() -> Self {
        Self {
            sockets: AdmittedMap::new(HeapClass::SocketObject),
            fs_bindings: AdmittedMap::new(HeapClass::SocketObject),
            abstract_bindings: AdmittedMap::new(HeapClass::SocketObject),
        }
    }

    #[cfg(test)]
    fn check_socket_quota(
        total_live: usize,
        uid_live: usize,
        host_uid: u32,
        count: usize,
    ) -> Result<(), SyscallError> {
        let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
        ResourceLedger::check_policy_only(
            total_live as u64,
            uid_live as u64,
            principal,
            count as u64,
            UNIX_SOCKET_POLICY,
        )
        .map_err(map_unix_socket_ledger_err)
    }

    fn try_register_socket(
        &mut self,
        id: u64,
        sock: Arc<UnixSocketState>,
    ) -> Result<(), SyscallError> {
        UNIX_SOCKET_LEDGER
            .check_reserve(sock.quota_principal, 1, UNIX_SOCKET_POLICY)
            .map_err(map_unix_socket_ledger_err)?;
        let prepared = self
            .sockets
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let quota = UNIX_SOCKET_LEDGER
            .try_reserve(sock.quota_principal, 1, UNIX_SOCKET_POLICY)
            .map_err(map_unix_socket_ledger_err)?;
        if let Some(p) = prepared {
            let _ = self.sockets.install_prepared_deferred(p);
        }
        self.sockets
            .insert_unique_reserved(
                id,
                RegisteredUnixSocket {
                    sock,
                    _quota: quota,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)
    }

    fn try_register_socketpair(
        &mut self,
        id0: u64,
        sock0: Arc<UnixSocketState>,
        id1: u64,
        sock1: Arc<UnixSocketState>,
    ) -> Result<(), SyscallError> {
        UNIX_SOCKET_LEDGER
            .check_reserve(sock0.quota_principal, 2, UNIX_SOCKET_POLICY)
            .map_err(map_unix_socket_ledger_err)?;
        let prepared = self
            .sockets
            .prepare_capacity_for(2)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut quota0 = UNIX_SOCKET_LEDGER
            .try_reserve(sock0.quota_principal, 2, UNIX_SOCKET_POLICY)
            .map_err(map_unix_socket_ledger_err)?;
        let quota1 = quota0.split(1).ok_or(SyscallError::ENFILE)?;
        if let Some(p) = prepared {
            let _ = self.sockets.install_prepared_deferred(p);
        }
        if self
            .sockets
            .insert_unique_reserved(
                id0,
                RegisteredUnixSocket {
                    sock: sock0,
                    _quota: quota0,
                },
            )
            .is_err()
        {
            return Err(SyscallError::ENOMEM);
        }
        if self
            .sockets
            .insert_unique_reserved(
                id1,
                RegisteredUnixSocket {
                    sock: sock1,
                    _quota: quota1,
                },
            )
            .is_err()
        {
            let _ = self.sockets.remove(&id0);
            return Err(SyscallError::ENOMEM);
        }
        Ok(())
    }

    // UNIX_TABLE.write() serializes both ends of a datagram retarget with
    // disconnect and close. The caller has already released the sender lock.
    fn unlink_dgram_sender(&self, sender: u64, destination: Option<u64>) {
        if let Some(entry) = destination.and_then(|id| self.sockets.get(&id)) {
            entry
                .sock
                .inner
                .lock()
                .dgram_connected_peers
                .remove(&sender);
        }
    }

    fn unregister_socket(&mut self, id: u64) -> Option<Arc<UnixSocketState>> {
        self.sockets.remove(&id).map(|entry| entry.sock)
    }
}

struct RightsGraphScratch {
    walk_gen: u64,
    seeds: [u64; SCM_MAX_FD],
    stack: [u64; UNIX_MAX_SOCKETS],
    #[cfg(test)]
    last_dfs_pops: usize,
    #[cfg(test)]
    fast_skip_count: usize,
}

impl RightsGraphScratch {
    const fn new() -> Self {
        Self {
            walk_gen: 0,
            seeds: [0u64; SCM_MAX_FD],
            stack: [0u64; UNIX_MAX_SOCKETS],
            #[cfg(test)]
            last_dfs_pops: 0,
            #[cfg(test)]
            fast_skip_count: 0,
        }
    }

    #[inline]
    fn next_walk_gen(&mut self, table: &UnixSocketTable) -> u64 {
        match self.walk_gen.checked_add(1) {
            Some(next) => {
                self.walk_gen = next;
                next
            }
            None => {
                // Wraparound guard (2^64 walks): clear live stamps under
                // `SCM_RIGHTS_GRAPH_LOCK` + `UNIX_TABLE.read()` and restart at 1.
                for entry in table.sockets.values() {
                    entry.sock.rights_dfs_gen.store(0, Ordering::Relaxed);
                }
                self.walk_gen = 1;
                1
            }
        }
    }
}

static UNIX_TABLE: RwLock<UnixSocketTable> = RwLock::new(UnixSocketTable::new());
/// Serializes `check_rights_acyclic` + `rx_queue` / `accept_queue` enqueue so
/// concurrent sends or connects cannot race to form a mutual FD cycle, and
/// houses the fixed 6 KiB DFS scratch arrays in `.bss` (zero kernel stack bloat).
/// Lock order: `SCM_RIGHTS_GRAPH_LOCK` -> `UNIX_TABLE` -> single `UnixSocketState::inner`.
static SCM_RIGHTS_GRAPH_LOCK: Mutex<RightsGraphScratch> = Mutex::new(RightsGraphScratch::new());
static NEXT_UNIX_SOCKET_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_unix_id() -> Result<u64, SyscallError> {
    NEXT_UNIX_SOCKET_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENFILE)
}

/// Snapshot of one live `AF_UNIX` socket for `NETLINK_SOCK_DIAG` (`AF_UNIX`).
#[derive(Debug, Clone, Copy)]
pub struct UnixDiagEntry {
    pub id: u64,
    pub sock_type: u8,
    pub linux_state: u8,
    pub peer_id: Option<u64>,
    pub shutdown_mask: u8,
    pub rqueue: u32,
    pub wqueue: u32,
    pub creator_host_uid: Option<u32>,
    pub bound: UnixBoundAddr,
}

/// Snapshot live `AF_UNIX` sockets belonging to `net_ns_id` matching
/// `states_mask` (`1 << LINUX_TCP_*`).
///
/// Lock-order safe: collects `Arc<UnixSocketState>` handles under
/// `UNIX_TABLE.read()`, releases `UNIX_TABLE`, then inspects each socket's
/// `inner` mutex independently and drops all handles outside every lock.
/// Uses `HeapClass::SocketPayload` so diagnostics never starve `SocketObject`.
pub fn snapshot_unix_diag(
    net_ns_id: u64,
    states_mask: u32,
) -> Result<AdmittedVec<UnixDiagEntry>, SyscallError> {
    let target_ns = cap::NamespaceId(net_ns_id);
    let mut handles: AdmittedVec<Arc<UnixSocketState>> = AdmittedVec::new(HeapClass::SocketPayload);
    {
        let table = UNIX_TABLE.read();
        for entry in table.sockets.values() {
            let sock = &entry.sock;
            if sock.net_ns_id != target_ns {
                continue;
            }
            if handles.len() >= UNIX_MAX_SOCKETS {
                break;
            }
            handles
                .try_push(Arc::clone(sock))
                .map_err(|_| SyscallError::ENOMEM)?;
        }
    }

    let mut out: AdmittedVec<UnixDiagEntry> = AdmittedVec::new(HeapClass::SocketPayload);
    for sock in handles.as_slice() {
        let inner = sock.inner.lock();
        if inner.state == UnixConnState::Closed {
            continue;
        }
        let linux_state = match inner.state {
            UnixConnState::Listening => net::LINUX_TCP_LISTEN,
            UnixConnState::Connected => net::LINUX_TCP_ESTABLISHED,
            UnixConnState::Unconnected | UnixConnState::Closed => net::LINUX_TCP_CLOSE,
        };
        if linux_state >= 32 || (states_mask & (1u32 << linux_state)) == 0 {
            continue;
        }
        let (rqueue, wqueue) = if inner.state == UnixConnState::Listening {
            (inner.accept_queue.len() as u32, inner.backlog as u32)
        } else {
            let ring_bytes = sock.ring.get().map_or(0, |r| r.len());
            let rq = inner.queued_bytes.saturating_add(ring_bytes) as u32;
            (rq, sock.sndbuf())
        };
        let entry = UnixDiagEntry {
            id: sock.id,
            sock_type: sock.ty.to_raw() as u8,
            linux_state,
            peer_id: inner.peer_id,
            shutdown_mask: inner.shut_flags,
            rqueue,
            wqueue,
            creator_host_uid: sock.creator_cred.host_uid,
            bound: inner.bound,
        };
        drop(inner);
        out.try_push(entry).map_err(|_| SyscallError::ENOMEM)?;
    }

    Ok(out)
}

/// Look up a live `AF_UNIX` socket by ID.
pub fn get_unix_socket(id: u64) -> Option<Arc<UnixSocketState>> {
    UNIX_TABLE
        .read()
        .sockets
        .get(&id)
        .map(|entry| Arc::clone(&entry.sock))
}

/// Create a new unbound `AF_UNIX` socket and register it in `UNIX_TABLE`.
pub fn create_unix_socket(
    ty: UnixSockType,
    net_ns_id: cap::NamespaceId,
    creator: lsm::ProcessCtx,
    creator_cred: UnixPeerCred,
) -> Result<Arc<UnixSocketState>, SyscallError> {
    let uid = quota_uid_key(creator_cred.host_uid);
    create_unix_socket_for_principal(
        ty,
        net_ns_id,
        creator,
        creator_cred,
        ResourcePrincipal::effective_host_uid(uid, creator_cred.host_uid.is_some()),
    )
}

/// Create a new unbound `AF_UNIX` socket charged to an explicit canonical S7
/// [`ResourcePrincipal`] (preserving `in_initial_user_ns` provenance).
pub fn create_unix_socket_for_principal(
    ty: UnixSockType,
    net_ns_id: cap::NamespaceId,
    creator: lsm::ProcessCtx,
    creator_cred: UnixPeerCred,
    quota_principal: ResourcePrincipal,
) -> Result<Arc<UnixSocketState>, SyscallError> {
    let id = alloc_unix_id()?;
    let sock = UnixSocketState::try_new_arc_charged(
        id,
        ty,
        net_ns_id,
        creator,
        creator_cred,
        quota_principal,
    )?;

    let reg_res = UNIX_TABLE.write().try_register_socket(id, sock.clone());
    if let Err(err) = reg_res {
        drop(sock);
        return Err(err);
    }
    Ok(sock)
}

/// Create a pre-connected pair of `AF_UNIX` sockets for `socketpair(2)`.
pub fn create_unix_socketpair(
    ty: UnixSockType,
    net_ns_id: cap::NamespaceId,
    creator: lsm::ProcessCtx,
    cred: UnixPeerCred,
) -> Result<(Arc<UnixSocketState>, Arc<UnixSocketState>), SyscallError> {
    let uid = quota_uid_key(cred.host_uid);
    create_unix_socketpair_for_principal(
        ty,
        net_ns_id,
        creator,
        cred,
        ResourcePrincipal::effective_host_uid(uid, cred.host_uid.is_some()),
    )
}

/// Create a pre-connected `socketpair(2)` charged to an explicit canonical S7
/// [`ResourcePrincipal`] (preserving `in_initial_user_ns` provenance).
pub fn create_unix_socketpair_for_principal(
    ty: UnixSockType,
    net_ns_id: cap::NamespaceId,
    creator: lsm::ProcessCtx,
    cred: UnixPeerCred,
    quota_principal: ResourcePrincipal,
) -> Result<(Arc<UnixSocketState>, Arc<UnixSocketState>), SyscallError> {
    let id0 = alloc_unix_id()?;
    let id1 = alloc_unix_id()?;
    let sock0 =
        UnixSocketState::try_new_arc_charged(id0, ty, net_ns_id, creator, cred, quota_principal)?;
    let sock1 =
        UnixSocketState::try_new_arc_charged(id1, ty, net_ns_id, creator, cred, quota_principal)?;

    {
        let mut inner0 = sock0.inner.lock();
        inner0.state = UnixConnState::Connected;
        inner0.peer_id = Some(id1);
        if ty == UnixSockType::Dgram {
            inner0
                .dgram_connected_peers
                .try_insert(id1)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        inner0.peer_weak = Some(Arc::downgrade(&sock1));
        inner0.peer_cred = Some(cred);
    }
    if matches!(ty, UnixSockType::Stream | UnixSockType::Dgram) {
        sock0.fast_peer.call_once(|| Arc::downgrade(&sock1));
        sock0.set_fast_bits(FAST_CONNECTED);
    }
    {
        let mut inner1 = sock1.inner.lock();
        inner1.state = UnixConnState::Connected;
        inner1.peer_id = Some(id0);
        if ty == UnixSockType::Dgram {
            inner1
                .dgram_connected_peers
                .try_insert(id0)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        inner1.peer_weak = Some(Arc::downgrade(&sock0));
        inner1.peer_cred = Some(cred);
    }
    if matches!(ty, UnixSockType::Stream | UnixSockType::Dgram) {
        sock1.fast_peer.call_once(|| Arc::downgrade(&sock0));
        sock1.set_fast_bits(FAST_CONNECTED);
    }

    let reg_res =
        UNIX_TABLE
            .write()
            .try_register_socketpair(id0, sock0.clone(), id1, sock1.clone());
    if let Err(err) = reg_res {
        drop(sock0);
        drop(sock1);
        return Err(err);
    }
    Ok((sock0, sock1))
}

/// Bind an `AF_UNIX` socket to a filesystem `(dev, ino)` anchor.
///
/// The caller holds the newly created inode through any rollback. The
/// binding keeps its own reference until removal, even after unlink.
pub fn bind_unix_pathname(
    sock: &Arc<UnixSocketState>,
    key: FsSocketKey,
    path: UnixPathBuf,
    pin: &SocketInodePin,
) -> Result<(), SyscallError> {
    let mut table = UNIX_TABLE.write();
    // Close removes the socket before draining its inner state.
    if !table
        .sockets
        .get(&sock.id)
        .is_some_and(|registered| Arc::ptr_eq(&registered.sock, sock))
    {
        return Err(SyscallError::EBADF);
    }
    if table.fs_bindings.get(&key).is_some() {
        return Err(SyscallError::EADDRINUSE);
    }
    {
        let mut inner = sock.inner.lock();
        if inner.state == UnixConnState::Closed {
            return Err(SyscallError::EBADF);
        }
        if inner.bound != UnixBoundAddr::Unbound {
            return Err(SyscallError::EINVAL);
        }
        table
            .fs_bindings
            .try_insert(
                key,
                FsSocketBinding {
                    owner: sock.id,
                    _pin: Arc::clone(pin),
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        inner.bound = UnixBoundAddr::Pathname { key, path };
        sock.lsm_local_hash
            .store(inner.bound.lsm_hash(), Ordering::Release);
        if sock.ty == UnixSockType::Dgram {
            // Bound datagram endpoints must record their sender address on each
            // datagram so `recvfrom` sees the bound address instead of `Unbound`.
            sock.set_fast_bits(FAST_DGRAM_RETARGETED);
        }
    }
    Ok(())
}

/// Bind an `AF_UNIX` socket to an abstract namespace address (scoped by `net_ns_id`).
pub fn bind_unix_abstract(
    sock: &Arc<UnixSocketState>,
    name: UnixAbstractName,
) -> Result<(), SyscallError> {
    let mut table = UNIX_TABLE.write();
    // Close unlinks the socket before marking its inner state closed.
    if !table
        .sockets
        .get(&sock.id)
        .is_some_and(|registered| Arc::ptr_eq(&registered.sock, sock))
    {
        return Err(SyscallError::EBADF);
    }
    let map_key = (sock.net_ns_id, name);
    if table.abstract_bindings.get(&map_key).is_some() {
        return Err(SyscallError::EADDRINUSE);
    }
    {
        let mut inner = sock.inner.lock();
        if inner.state == UnixConnState::Closed {
            return Err(SyscallError::EBADF);
        }
        if inner.bound != UnixBoundAddr::Unbound {
            return Err(SyscallError::EINVAL);
        }
        table
            .abstract_bindings
            .try_insert(map_key, sock.id)
            .map_err(|_| SyscallError::ENOMEM)?;
        inner.bound = UnixBoundAddr::Abstract(name);
        sock.lsm_local_hash
            .store(inner.bound.lsm_hash(), Ordering::Release);
        if sock.ty == UnixSockType::Dgram {
            // Bound datagram endpoints must record their sender address on each
            // datagram so `recvfrom` sees the bound address instead of `Unbound`.
            sock.set_fast_bits(FAST_DGRAM_RETARGETED);
        }
    }
    Ok(())
}

/// Mark a bound `SOCK_STREAM` or `SOCK_SEQPACKET` `AF_UNIX` socket as listening.
pub fn listen_unix(sock: &Arc<UnixSocketState>, backlog: u32) -> Result<(), SyscallError> {
    if !sock.ty.is_connection_oriented() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let clamped = (backlog as usize).clamp(1, UNIX_MAX_BACKLOG);
    let mut inner = sock.inner.lock();
    match inner.state {
        UnixConnState::Closed => Err(SyscallError::EBADF),
        UnixConnState::Connected => Err(SyscallError::EINVAL),
        UnixConnState::Listening => {
            inner.backlog = clamped;
            Ok(())
        }
        UnixConnState::Unconnected => {
            if inner.bound == UnixBoundAddr::Unbound {
                return Err(SyscallError::EINVAL);
            }
            inner.backlog = clamped;
            inner.state = UnixConnState::Listening;
            Ok(())
        }
    }
}

/// Look up a bound `AF_UNIX` target socket by filesystem `(dev, ino)` key.
pub fn lookup_unix_by_fs_key(key: FsSocketKey) -> Option<Arc<UnixSocketState>> {
    let table = UNIX_TABLE.read();
    let id = table.fs_bindings.get(&key)?.owner;
    table.sockets.get(&id).map(|entry| Arc::clone(&entry.sock))
}

/// Look up a bound `AF_UNIX` target socket by `(net_ns_id, abstract_name)`.
pub fn lookup_unix_by_abstract(
    net_ns_id: cap::NamespaceId,
    name: UnixAbstractName,
) -> Option<Arc<UnixSocketState>> {
    let table = UNIX_TABLE.read();
    let id = *table.abstract_bindings.get(&(net_ns_id, name))?;
    table.sockets.get(&id).map(|entry| Arc::clone(&entry.sock))
}

/// Disconnect a `SOCK_DGRAM` socket (`connect(AF_UNSPEC)`).
pub fn disconnect_unix_dgram(sock: &Arc<UnixSocketState>) -> Result<(), SyscallError> {
    if sock.ty != UnixSockType::Dgram {
        return Err(SyscallError::EINVAL);
    }
    let table = UNIX_TABLE.write();
    if !table
        .sockets
        .get(&sock.id)
        .is_some_and(|entry| Arc::ptr_eq(&entry.sock, sock))
    {
        return Err(SyscallError::EBADF);
    }
    let mut inner = sock.inner.lock();
    inner.state = UnixConnState::Unconnected;
    let old_peer = inner.peer_id.take();
    inner.peer_weak = None;
    inner.peer_addr = UnixBoundAddr::Unbound;
    sock.lsm_remote_hash
        .store(UnixBoundAddr::Unbound.lsm_hash(), Ordering::Release);
    inner.peer_cred = None;
    inner.peer_closed = false;
    inner.peer_shut_wr = false;
    inner.peer_shut_rd = false;
    sock.set_fast_bits(FAST_DGRAM_RETARGETED);
    sock.clear_fast_bits(FAST_CONNECTED);
    drop(inner);
    table.unlink_dgram_sender(sock.id, old_peer);
    drop(table);
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(sock.id));
    Ok(())
}

/// Connect `client` to `target`.
///
/// - For `SOCK_DGRAM`: sets default destination peer (re-connecting replaces peer).
/// - For `SOCK_STREAM` / `SOCK_SEQPACKET`: validates `target` is listening with
///   matching type and backlog space, allocates the server-side child socket,
///   links `client -> child` BEFORE publishing `child.id` on `target.accept_queue`
///   (so an acceptor can never dequeue and close `child` before `client` is linked),
///   and rolls back `client` + `child` cleanly on queue failure.
pub fn connect_unix(
    client: &Arc<UnixSocketState>,
    target: &Arc<UnixSocketState>,
    client_cred: UnixPeerCred,
    server_creator: lsm::ProcessCtx,
) -> Result<(), SyscallError> {
    let uid = quota_uid_key(client_cred.host_uid);
    connect_unix_for_principal(
        client,
        target,
        client_cred,
        ResourcePrincipal::effective_host_uid(uid, client_cred.host_uid.is_some()),
        server_creator,
    )
}

/// Connect `client` to `target`, charging the server-side accepted child socket
/// against `client_quota_principal` (preserving `in_initial_user_ns`).
pub fn connect_unix_for_principal(
    client: &Arc<UnixSocketState>,
    target: &Arc<UnixSocketState>,
    client_cred: UnixPeerCred,
    client_quota_principal: ResourcePrincipal,
    server_creator: lsm::ProcessCtx,
) -> Result<(), SyscallError> {
    if client.ty != target.ty {
        return Err(SyscallError::EPROTOTYPE);
    }

    if client.ty == UnixSockType::Dgram {
        // Serialize retargets with unlink. Admit the new reverse edge first
        // so ENOMEM preserves the old connection, even for a self-connect.
        let table = UNIX_TABLE.write();
        if !table
            .sockets
            .get(&client.id)
            .is_some_and(|entry| Arc::ptr_eq(&entry.sock, client))
        {
            return Err(SyscallError::EBADF);
        }
        if !table
            .sockets
            .get(&target.id)
            .is_some_and(|entry| Arc::ptr_eq(&entry.sock, target))
        {
            return Err(SyscallError::ECONNREFUSED);
        }
        let target_bound = {
            let mut t = target.inner.lock();
            t.dgram_connected_peers
                .try_insert(client.id)
                .map_err(|_| SyscallError::ENOMEM)?;
            t.bound
        };
        let target_cred = target.creator_cred;
        let mut c = client.inner.lock();
        c.state = UnixConnState::Connected;
        let old_peer = c.peer_id.replace(target.id);
        c.peer_weak = Some(Arc::downgrade(target));
        c.peer_addr = target_bound;
        client
            .lsm_remote_hash
            .store(target_bound.lsm_hash(), Ordering::Release);
        c.peer_cred = Some(target_cred);
        c.peer_closed = false;
        c.peer_shut_wr = false;
        c.peer_shut_rd = false;
        client.set_fast_bits(FAST_DGRAM_RETARGETED);
        drop(c);
        if old_peer != Some(target.id) {
            table.unlink_dgram_sender(client.id, old_peer);
        }
        drop(table);
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(client.id));
        return Ok(());
    }

    // Stream / SeqPacket: check client state first (without holding two locks).
    let client_bound = {
        let c = client.inner.lock();
        match c.state {
            UnixConnState::Closed => return Err(SyscallError::EBADF),
            UnixConnState::Connected => return Err(SyscallError::EISCONN),
            UnixConnState::Listening => return Err(SyscallError::EINVAL),
            UnixConnState::Unconnected => c.bound,
        }
    };

    // Snapshot target listening state + address.
    let target_bound = {
        let t = target.inner.lock();
        if t.state != UnixConnState::Listening {
            return Err(SyscallError::ECONNREFUSED);
        }
        if t.accept_queue.len() >= t.backlog {
            return Err(SyscallError::EAGAIN);
        }
        t.bound
    };
    let target_cred = target.creator_cred;

    // Allocate server-side child socket (refcount=1, owned by listener's accept_queue).
    // Charge quota to the connecting client's host UID so an unprivileged client
    // connecting to a root listener cannot bypass its per-UID socket ceiling (#449).
    let child_id = alloc_unix_id()?;
    let child = UnixSocketState::try_new_arc_charged(
        child_id,
        target.ty,
        target.net_ns_id,
        server_creator,
        target_cred,
        client_quota_principal,
    )?;
    {
        let mut ch = child.inner.lock();
        ch.state = UnixConnState::Connected;
        ch.bound = target_bound;
        ch.peer_id = Some(client.id);
        ch.peer_weak = Some(Arc::downgrade(client));
        ch.peer_addr = client_bound;
        ch.peer_cred = Some(client_cred);
    }
    if child.ty == UnixSockType::Stream {
        child.fast_peer.call_once(|| Arc::downgrade(client));
        child.set_fast_bits(FAST_CONNECTED);
    }
    child
        .lsm_local_hash
        .store(target_bound.lsm_hash(), Ordering::Release);
    child
        .lsm_remote_hash
        .store(client_bound.lsm_hash(), Ordering::Release);

    // Register child in UNIX_TABLE before linking.
    if let Err(err) = UNIX_TABLE
        .write()
        .try_register_socket(child_id, child.clone())
    {
        drop(child);
        return Err(err);
    }

    // Link client -> child BEFORE publishing child into target.accept_queue, so
    // an acceptor can never dequeue and close `child` while `client` is still
    // Unconnected (which would later overwrite `peer_closed` to false).
    let link_res = {
        let mut c = client.inner.lock();
        if c.state != UnixConnState::Unconnected {
            Err(match c.state {
                UnixConnState::Connected => SyscallError::EISCONN,
                UnixConnState::Closed => SyscallError::EBADF,
                _ => SyscallError::EINVAL,
            })
        } else {
            c.state = UnixConnState::Connected;
            c.peer_id = Some(child_id);
            c.peer_weak = Some(Arc::downgrade(&child));
            c.peer_addr = target_bound;
            client
                .lsm_remote_hash
                .store(target_bound.lsm_hash(), Ordering::Release);
            c.peer_cred = Some(target_cred);
            c.peer_closed = false;
            c.peer_shut_wr = false;
            c.peer_shut_rd = false;
            Ok(())
        }
    };
    if let Err(err) = link_res {
        let removed = UNIX_TABLE.write().unregister_socket(child_id);
        drop(removed);
        drop(child);
        return Err(err);
    }

    // Publish child on listener under `SCM_RIGHTS_GRAPH_LOCK` so a concurrent
    // `sendmsg(client, SCM_RIGHTS=[listener])` in the window between linking
    // `client -> child` and enqueueing `child` on `target.accept_queue` cannot
    // form an unreclaimable `listener -> child -> listener` cycle.
    let enqueue_res = {
        let mut graph = SCM_RIGHTS_GRAPH_LOCK.lock();
        if let Err(e) = check_rights_acyclic_seeds(&mut graph, target.id, &[child_id]) {
            Err(e)
        } else {
            let mut t = target.inner.lock();
            if t.state != UnixConnState::Listening {
                Err(SyscallError::ECONNREFUSED)
            } else if t.accept_queue.len() >= t.backlog {
                Err(SyscallError::EAGAIN)
            } else {
                t.accept_queue
                    .try_push_back(child_id)
                    .map_err(|_| SyscallError::ENOMEM)
            }
        }
    };
    if let Err(err) = enqueue_res {
        // Roll back client state first (unless client was concurrently closed),
        // then unregister child and drop any concurrently queued messages outside locks.
        {
            let mut c = client.inner.lock();
            if c.state == UnixConnState::Connected && c.peer_id == Some(child_id) {
                c.state = UnixConnState::Unconnected;
                c.peer_id = None;
                c.peer_weak = None;
                c.peer_addr = UnixBoundAddr::Unbound;
                client
                    .lsm_remote_hash
                    .store(UnixBoundAddr::Unbound.lsm_hash(), Ordering::Release);
                client.clear_fast_bits(FAST_CONNECTED);
                c.peer_cred = None;
                c.peer_closed = false;
                c.peer_shut_wr = false;
                c.peer_shut_rd = false;
            }
        }
        let removed = UNIX_TABLE.write().unregister_socket(child_id);
        let drained = {
            let mut ch = child.inner.lock();
            ch.state = UnixConnState::Closed;
            ch.peer_id = None;
            core::mem::replace(
                &mut ch.rx_queue,
                AdmittedDeque::new(HeapClass::SocketObject),
            )
        };
        drop(drained);
        drop(removed);
        drop(child);
        return Err(err);
    }

    // Only publish `client.fast_peer` (`spin::Once`) and `FAST_CONNECTED` AFTER
    // `target.accept_queue` insertion succeeds so an `EAGAIN`/`ECONNREFUSED`
    // rollback can never permanently poison `client.fast_peer`.
    if client.ty == UnixSockType::Stream {
        let c = client.inner.lock();
        if c.state == UnixConnState::Connected && c.peer_id == Some(child_id) {
            client.fast_peer.call_once(|| Arc::downgrade(&child));
            client.set_fast_bits(FAST_CONNECTED);
        }
    }

    // Wake one waiting acceptor and notify N4.2 wait-key subscribers.
    target.accept_wait.wake_one();
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(target.id));
    Ok(())
}

/// Shutdown read and/or write half of an `AF_UNIX` socket.
pub fn shutdown_unix(sock: &Arc<UnixSocketState>, how: i32) -> Result<(), SyscallError> {
    let bits = match how {
        0 => SHUT_RD_BIT,
        1 => SHUT_WR_BIT,
        2 => SHUT_RD_BIT | SHUT_WR_BIT,
        _ => return Err(SyscallError::EINVAL),
    };

    let peer_id = {
        let mut inner = sock.inner.lock();
        if inner.state == UnixConnState::Closed {
            return Err(SyscallError::EBADF);
        }
        inner.shut_flags |= bits;
        let mut fast = 0u16;
        if (bits & SHUT_RD_BIT) != 0 {
            fast |= FAST_SHUT_RD;
        }
        if (bits & SHUT_WR_BIT) != 0 {
            fast |= FAST_SHUT_WR;
        }
        sock.set_fast_bits(fast);
        inner.peer_id
    };

    if (bits & SHUT_RD_BIT) != 0 {
        sock.rx_wait.wake_all();
        sock.tx_wait.wake_all();
        sock.notify_dgram_senders();
    }
    if (bits & SHUT_WR_BIT) != 0 {
        sock.tx_wait.wake_all();
    }
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(sock.id));

    if let Some(pid) = peer_id {
        if let Some(peer) = get_unix_socket(pid) {
            if sock.ty.is_connection_oriented() {
                let mut p = peer.inner.lock();
                if (bits & SHUT_WR_BIT) != 0 {
                    // Half-close only: peer sees EOF/POLLRDHUP on reads, while
                    // its reverse write direction back to us remains open!
                    p.peer_shut_wr = true;
                    peer.set_fast_bits(FAST_PEER_EOF);
                }
                if (bits & SHUT_RD_BIT) != 0 {
                    p.peer_shut_rd = true;
                    peer.set_fast_bits(FAST_PEER_EPIPE);
                }
                drop(p);
                peer.rx_wait.wake_all();
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(peer.id));
            }
            // Our pending sends may be sleeping on the outgoing destination.
            peer.tx_wait.wake_all();
        }
    }

    Ok(())
}

/// Close and unregister an `AF_UNIX` socket once its `refcount` reaches 0.
///
/// Drops all queued `SCM_RIGHTS` `FileDescriptor`s OUTSIDE all locks.
pub fn close_unix_socket(id: u64) {
    let mut pending = None;
    enqueue_unix_close(id, &mut pending);
    while let Some(sock) = pending.take() {
        pending = sock.inner.lock().close_next.take();
        finish_unix_close(sock, &mut pending);
    }
}

// Claim each socket by removing it before linking it. Duplicate closes can
// never enqueue the same node twice. This path needs no heap allocation.
fn enqueue_unix_close(id: u64, pending: &mut Option<Arc<UnixSocketState>>) {
    let mut retired_binding = None;
    let Some(sock) = ({
        let mut table = UNIX_TABLE.write();
        let removed = table.unregister_socket(id);
        if let Some(ref s) = removed {
            let (bound, peer) = {
                let inner = s.inner.lock();
                (inner.bound, inner.peer_id)
            };
            if s.ty == UnixSockType::Dgram {
                table.unlink_dgram_sender(id, peer);
            }
            match bound {
                UnixBoundAddr::Pathname { key, .. } => {
                    if table
                        .fs_bindings
                        .get(&key)
                        .is_some_and(|binding| binding.owner == id)
                    {
                        retired_binding = table.fs_bindings.remove(&key);
                    }
                }
                UnixBoundAddr::Abstract(name) => {
                    let map_key = (s.net_ns_id, name);
                    if table.abstract_bindings.get(&map_key).copied() == Some(id) {
                        let _ = table.abstract_bindings.remove(&map_key);
                    }
                }
                UnixBoundAddr::Unbound => {}
            }
        }
        removed
    }) else {
        return;
    };

    // Publish FAST_CLOSED before draining so no new lock-free SPSC reader/writer
    // can enter. Reclaim the 64 KiB `SocketPayload` backing eagerly inside
    // `sock.inner.lock()` ONLY when `!sock.ring_is_busy()`; if an in-flight
    // fast-path reader/writer is currently blocked in usercopy (e.g. userfaultfd),
    // never busy-spin here — `UnixRingStorage::drop` frees `backing` cleanly once
    // that caller finishes and drops the last `Arc<UnixSocketState>`.
    sock.set_fast_bits(FAST_CLOSED | FAST_SHUT_RD | FAST_SHUT_WR);
    sock.inner.lock().close_next = pending.take();
    *pending = Some(sock);
    // The final inode release may reap an orphan and perform journal I/O.
    // The registry and socket locks must both be released first.
    drop(retired_binding);
}

fn finish_unix_close(sock: Arc<UnixSocketState>, pending: &mut Option<Arc<UnixSocketState>>) {
    let id = sock.id;
    let (peer_id, mut drained_msgs, drained_children, drained_ring, drained_staged_ids) = {
        let mut inner = sock.inner.lock();
        inner.state = UnixConnState::Closed;
        inner.shut_flags = SHUT_RD_BIT | SHUT_WR_BIT;
        let drained_ring = if !sock.ring_is_busy() {
            sock.ring.get().and_then(|r| {
                // SAFETY: `FAST_CLOSED` is published (`SeqCst`), both `tx_busy`
                // and `rx_busy` are `false` (`SeqCst`), and `sock.inner.lock()`
                // is held with `inner.state = Closed`, so neither fast-path nor
                // slow-path callers can access `backing` again.
                unsafe { r.take_backing() }
            })
        } else {
            None
        };
        let peer_id = inner.peer_id.take();
        let drained_msgs = core::mem::replace(
            &mut inner.rx_queue,
            AdmittedDeque::new(HeapClass::SocketObject),
        );
        inner.queued_bytes = 0;
        inner.staged_slots = 0;
        let drained_staged_ids = core::mem::replace(
            &mut inner.staged_unix_ids,
            AdmittedVec::new(HeapClass::SocketPayload),
        );
        let drained_children = core::mem::replace(
            &mut inner.accept_queue,
            AdmittedDeque::new(HeapClass::SocketObject),
        );
        (
            peer_id,
            drained_msgs,
            drained_children,
            drained_ring,
            drained_staged_ids,
        )
    };
    drop(drained_staged_ids);
    drop(drained_ring);

    // Close and wake all local wait queues.
    sock.rx_wait.close();
    sock.rx_wait.wake_all();
    sock.tx_wait.close();
    sock.tx_wait.wake_all();
    sock.accept_wait.close();
    sock.accept_wait.wake_all();
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(sock.id));

    if sock.ty == UnixSockType::Dgram {
        sock.notify_dgram_senders();
        // The socket has left the table, so new senders cannot attach.
        // Release reverse edges even when a pending syscall retains the Arc.
        let peers = core::mem::replace(
            &mut sock.inner.lock().dgram_connected_peers,
            AdmittedSet::new(HeapClass::SocketObject),
        );
        drop(peers);
    }

    // Notify connected peer before dropping drained_msgs.
    if let Some(pid) = peer_id {
        if let Some(peer) = get_unix_socket(pid) {
            if sock.ty.is_connection_oriented() {
                let mut p = peer.inner.lock();
                p.peer_closed = true;
                p.peer_shut_wr = true;
                p.peer_shut_rd = true;
                peer.set_fast_bits(FAST_PEER_EOF | FAST_PEER_EPIPE);
                drop(p);
                peer.rx_wait.wake_all();
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(peer.id));
            }
            peer.tx_wait.wake_all();
        }
    }

    // Drop any unread messages + in-flight SCM_RIGHTS FDs strictly outside locks.
    // Directly release the actual socket file, not the graph hint. Other
    // descriptors, capability metadata and quota guards keep ordinary Drop.
    while let Some(mut msg) = drained_msgs.pop_front_retaining_capacity() {
        for right in &mut msg.rights {
            if let Some(file) = right
                .descriptor
                .as_any_mut()
                .downcast_mut::<crate::syscall::UnixSocketFile>()
            {
                if let Some(child_id) = file.release_for_close() {
                    enqueue_unix_close(child_id, pending);
                }
            }
        }
    }
    drop(drained_msgs);

    let mut children = drained_children;
    while let Some(child_id) = children.pop_front_retaining_capacity() {
        enqueue_unix_close(child_id, pending);
    }

    crate::epoll::detach_watches_for_wait_key(crate::wait_key::WaitKey::UnixSocket(id));

    drop(sock);
}

// ============================================================================
// Acyclic SCM_RIGHTS Validation
// ============================================================================

/// Verify that enqueuing `rights` into `target_unix_id` cannot introduce a
/// reference cycle among `AF_UNIX` sockets (zero heap allocation, single-lock
/// per step).
///
/// Traverses:
/// 1. Queued `SCM_RIGHTS` descriptors in `rx_queue`
/// 2. Pending unaccepted children in `accept_queue` (owned by the listener)
/// 3. In-flight `SCM_RIGHTS` descriptors currently held by an active staged
///    receive (`staged_unix_ids`) until commit/rollback finishes.
///
/// Callers MUST hold `SCM_RIGHTS_GRAPH_LOCK` across this check and the
/// subsequent `target.rx_queue` enqueue so concurrent sends cannot race into a
/// mutual cycle.
#[inline]
fn has_outgoing_rights_edges_locked(inner: &UnixInner) -> bool {
    if !inner.accept_queue.is_empty() || !inner.staged_unix_ids.is_empty() {
        return true;
    }
    for msg in inner.rx_queue.iter() {
        for r in msg.rights.iter() {
            if r.unix_id.is_some() {
                return true;
            }
        }
    }
    false
}

/// Inspect all outgoing `AF_UNIX` ownership edges of one locked socket under an
/// already-held `UNIX_TABLE.read()` guard, rejecting `target_unix_id` and
/// stamping unseen live children with `walk_gen` in O(1) per edge.
#[inline]
fn visit_outgoing_edges_locked(
    table: &UnixSocketTable,
    inner: &UnixInner,
    target_unix_id: u64,
    walk_gen: u64,
    stack: &mut [u64; UNIX_MAX_SOCKETS],
    sp: &mut usize,
) -> Result<(), SyscallError> {
    const GRAPH_CAP: usize = UNIX_MAX_SOCKETS;
    let mut visit_edge = |child_uid: u64| -> Result<(), SyscallError> {
        if child_uid == target_unix_id {
            return Err(SyscallError::ELOOP);
        }
        if let Some(entry) = table.sockets.get(&child_uid) {
            if entry.sock.rights_dfs_gen.load(Ordering::Relaxed) != walk_gen {
                entry.sock.rights_dfs_gen.store(walk_gen, Ordering::Relaxed);
                if *sp >= GRAPH_CAP {
                    return Err(SyscallError::ELOOP);
                }
                stack[*sp] = child_uid;
                *sp += 1;
            }
        }
        Ok(())
    };
    if !inner.rx_queue.is_empty() {
        for msg in inner.rx_queue.iter() {
            for r in msg.rights.iter() {
                if let Some(child_uid) = r.unix_id {
                    visit_edge(child_uid)?;
                }
            }
        }
    }
    for &child_uid in inner.accept_queue.iter() {
        visit_edge(child_uid)?;
    }
    for &child_uid in inner.staged_unix_ids.as_slice() {
        visit_edge(child_uid)?;
    }
    Ok(())
}

#[inline(never)]
fn check_rights_acyclic(
    scratch: &mut RightsGraphScratch,
    target_unix_id: u64,
    rights: &[InFlightFd],
) -> Result<(), SyscallError> {
    let mut slen = 0usize;
    for fd in rights {
        if let Some(uid) = fd.unix_id {
            if slen < scratch.seeds.len() {
                scratch.seeds[slen] = uid;
                slen += 1;
            } else {
                return Err(SyscallError::ELOOP);
            }
        }
    }
    check_rights_acyclic_from_scratch_seeds(scratch, target_unix_id, slen)
}

#[inline(never)]
fn check_rights_acyclic_from_scratch_seeds(
    scratch: &mut RightsGraphScratch,
    target_unix_id: u64,
    slen: usize,
) -> Result<(), SyscallError> {
    if slen == 0 {
        #[cfg(test)]
        {
            scratch.last_dfs_pops = 0;
            scratch.fast_skip_count = scratch.fast_skip_count.saturating_add(1);
        }
        return Ok(());
    }
    for i in 0..slen {
        if scratch.seeds[i] == target_unix_id {
            return Err(SyscallError::ELOOP);
        }
    }

    // Lock order: `SCM_RIGHTS_GRAPH_LOCK` (held) -> `UNIX_TABLE.read()` -> single `sock.inner`.
    let table = UNIX_TABLE.read();

    // Fast-skip common single-FD case (covers all `connect()` and single-FD `SCM_RIGHTS`)
    // without incrementing `walk_gen` or dirtying `rights_dfs_gen` when the passed
    // socket has no queued rights, no staged IDs, and an empty accept queue.
    if slen == 1 {
        let seed_uid = scratch.seeds[0];
        let Some(entry) = table.sockets.get(&seed_uid) else {
            #[cfg(test)]
            {
                scratch.last_dfs_pops = 0;
                scratch.fast_skip_count = scratch.fast_skip_count.saturating_add(1);
            }
            return Ok(());
        };
        let mut sp = 0usize;
        let walk_gen = {
            let inner = entry.sock.inner.lock();
            if !has_outgoing_rights_edges_locked(&inner) {
                #[cfg(test)]
                {
                    scratch.last_dfs_pops = 0;
                    scratch.fast_skip_count = scratch.fast_skip_count.saturating_add(1);
                }
                return Ok(());
            }
            let wg = scratch.next_walk_gen(&table);
            entry.sock.rights_dfs_gen.store(wg, Ordering::Relaxed);
            visit_outgoing_edges_locked(
                &table,
                &inner,
                target_unix_id,
                wg,
                &mut scratch.stack,
                &mut sp,
            )?;
            wg
        };
        return check_rights_acyclic_dfs(&table, scratch, target_unix_id, walk_gen, sp);
    }

    let walk_gen = scratch.next_walk_gen(&table);
    let mut sp = 0usize;
    for i in 0..slen {
        let seed_uid = scratch.seeds[i];
        let Some(entry) = table.sockets.get(&seed_uid) else {
            continue;
        };
        if entry.sock.rights_dfs_gen.load(Ordering::Relaxed) == walk_gen {
            continue;
        }
        entry.sock.rights_dfs_gen.store(walk_gen, Ordering::Relaxed);
        let inner = entry.sock.inner.lock();
        if has_outgoing_rights_edges_locked(&inner) {
            visit_outgoing_edges_locked(
                &table,
                &inner,
                target_unix_id,
                walk_gen,
                &mut scratch.stack,
                &mut sp,
            )?;
        }
    }
    if sp == 0 {
        #[cfg(test)]
        {
            scratch.last_dfs_pops = 0;
            scratch.fast_skip_count = scratch.fast_skip_count.saturating_add(1);
        }
        return Ok(());
    }
    check_rights_acyclic_dfs(&table, scratch, target_unix_id, walk_gen, sp)
}

#[inline(never)]
fn check_rights_acyclic_seeds(
    scratch: &mut RightsGraphScratch,
    target_unix_id: u64,
    seeds: &[u64],
) -> Result<(), SyscallError> {
    if seeds.len() > scratch.seeds.len() {
        return Err(SyscallError::ELOOP);
    }
    scratch.seeds[..seeds.len()].copy_from_slice(seeds);
    check_rights_acyclic_from_scratch_seeds(scratch, target_unix_id, seeds.len())
}

#[inline(never)]
fn check_rights_acyclic_dfs(
    table: &UnixSocketTable,
    scratch: &mut RightsGraphScratch,
    target_unix_id: u64,
    walk_gen: u64,
    mut sp: usize,
) -> Result<(), SyscallError> {
    #[cfg(test)]
    let mut pops = 0usize;

    while sp > 0 {
        sp -= 1;
        #[cfg(test)]
        {
            pops += 1;
        }
        let cur_id = scratch.stack[sp];
        let Some(entry) = table.sockets.get(&cur_id) else {
            continue;
        };
        let inner = entry.sock.inner.lock();
        visit_outgoing_edges_locked(
            table,
            &inner,
            target_unix_id,
            walk_gen,
            &mut scratch.stack,
            &mut sp,
        )?;
    }

    #[cfg(test)]
    {
        scratch.last_dfs_pops = pops;
    }
    Ok(())
}

/// Single absolute monotonic deadline computed once before an `AF_UNIX` wait
/// loop so spurious wakeups, contention retries, or full-table fallback sleeps
/// never restart `SO_RCVTIMEO` / `SO_SNDTIMEO` (`#449` kc-socket-syscalls-6).
#[derive(Clone, Copy, Debug)]
pub struct UnixWaitDeadline {
    nonblock: bool,
    deadline_ns: Option<u64>,
}

impl UnixWaitDeadline {
    #[inline]
    pub fn from_timeout_ns(timeout_ns: Option<u64>) -> Self {
        match timeout_ns {
            Some(0) => Self {
                nonblock: true,
                deadline_ns: None,
            },
            Some(ns) => Self {
                nonblock: false,
                deadline_ns: Some(crate::time::monotonic_ns().saturating_add(ns)),
            },
            None => Self {
                nonblock: false,
                deadline_ns: None,
            },
        }
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock
    }

    /// True if a finite blocking timeout has already expired.
    #[inline]
    pub fn is_timed_out(&self) -> bool {
        self.deadline_ns
            .is_some_and(|dl| crate::time::monotonic_ns() >= dl)
    }

    /// Remaining wait budget for `WaitQueue::wait_since`: returns `Err(EAGAIN)`
    /// immediately for non-blocking sockets or once the absolute deadline passes.
    #[inline]
    pub fn remaining_ns(&self) -> Result<Option<u64>, SyscallError> {
        if self.nonblock {
            return Err(SyscallError::EAGAIN);
        }
        match self.deadline_ns {
            None => Ok(None),
            Some(dl) => {
                let now = crate::time::monotonic_ns();
                if now >= dl {
                    Err(SyscallError::EAGAIN)
                } else {
                    Ok(Some(dl - now))
                }
            }
        }
    }

    /// Remaining relative timeout to pass into a fallback helper (preserves
    /// `Ok(Some(0))` for non-blocking sockets so the fallback attempts one
    /// non-blocking step, while immediately returning `Err(EAGAIN)` once a
    /// finite deadline has expired).
    #[inline]
    pub fn remaining_timeout_ns(&self) -> Result<Option<u64>, SyscallError> {
        if self.nonblock {
            return Ok(Some(0));
        }
        self.remaining_ns()
    }
}

// ============================================================================
// Send & Receive Data Plane
// ============================================================================

/// Outlined fallback for shrinking a short stream prefix when the sender's
/// `HeapClass::SocketPayload` budget is temporarily full due to the original
/// backing buffer. Kept `#[cold] #[inline(never)]` so the 4 KiB bounce buffer
/// never bloats `send_unix_message`'s stack frame across blocking waits/softirqs.
#[cold]
#[inline(never)]
fn shrink_short_prefix_under_pressure(data: &mut AdmittedVec<u8>, send_len: usize) -> bool {
    let mut stack_buf = [0u8; 4096];
    stack_buf[..send_len].copy_from_slice(&data.as_slice()[..send_len]);
    let old = core::mem::replace(data, AdmittedVec::new(HeapClass::SocketPayload));
    drop(old);
    match AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, &stack_buf[..send_len]) {
        Ok(shrunk) => {
            *data = shrunk;
            true
        }
        Err(_) => false,
    }
}

/// Send a message on `sender` to either its connected peer or an explicit
/// `SOCK_DGRAM` `explicit_target`.
pub fn send_unix_message(
    sender: &Arc<UnixSocketState>,
    explicit_target: Option<Arc<UnixSocketState>>,
    data: AdmittedVec<u8>,
    rights: AdmittedVec<InFlightFd>,
    sender_cred: UnixPeerCred,
    timeout_ns: Option<u64>,
) -> Result<usize, SyscallError> {
    send_unix_message_with_deadline(
        sender,
        explicit_target,
        data,
        rights,
        sender_cred,
        UnixWaitDeadline::from_timeout_ns(timeout_ns),
    )
}

pub fn send_unix_message_with_deadline(
    sender: &Arc<UnixSocketState>,
    explicit_target: Option<Arc<UnixSocketState>>,
    data: AdmittedVec<u8>,
    rights: AdmittedVec<InFlightFd>,
    sender_cred: UnixPeerCred,
    deadline: UnixWaitDeadline,
) -> Result<usize, SyscallError> {
    if data.len() > UNIX_MAX_MSG_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }

    // Resolve destination socket + verify sender write state.
    // Release `sender.inner` BEFORE calling `get_unix_socket` (which takes
    // `UNIX_TABLE.read()`), strictly preserving `UNIX_TABLE -> sock.inner`.
    let (resolved_target, peer_id_opt, sender_bound) = {
        let s = sender.inner.lock();
        if s.state == UnixConnState::Closed {
            return Err(SyscallError::EBADF);
        }
        if (s.shut_flags & SHUT_WR_BIT) != 0 {
            return Err(SyscallError::EPIPE);
        }
        let sender_bound = s.bound;
        match explicit_target {
            Some(t) => {
                if sender.ty != UnixSockType::Dgram {
                    return Err(if s.state == UnixConnState::Connected {
                        SyscallError::EISCONN
                    } else {
                        SyscallError::EOPNOTSUPP
                    });
                }
                if t.ty != UnixSockType::Dgram {
                    return Err(SyscallError::EPROTOTYPE);
                }
                (Some(t), None, sender_bound)
            }
            None => {
                if s.state != UnixConnState::Connected {
                    return Err(if sender.ty == UnixSockType::Dgram {
                        SyscallError::EDESTADDRREQ
                    } else {
                        SyscallError::ENOTCONN
                    });
                }
                if s.peer_closed || s.peer_shut_rd {
                    return Err(SyscallError::EPIPE);
                }
                let peer_id = s.peer_id.ok_or(SyscallError::ENOTCONN)?;
                (None, Some(peer_id), sender_bound)
            }
        }
    };
    let target = match resolved_target {
        Some(t) => t,
        None => {
            get_unix_socket(peer_id_opt.expect("peer_id present")).ok_or(SyscallError::EPIPE)?
        }
    };

    let has_rights = !rights.is_empty();
    let original_payload_len = data.len();
    let mut data = data;
    if let Some(keep) = target.eval_bpf_filter(data.as_slice()) {
        if keep == 0 {
            return Ok(original_payload_len);
        }
        while data.len() > keep {
            let _ = data.pop();
        }
    }
    let payload_len = data.len();
    // Zero-length stream write with no rights is a POSIX no-op (after state check).
    if sender.ty == UnixSockType::Stream && payload_len == 0 && !has_rights {
        return Ok(original_payload_len);
    }

    let mut pending_msg = Some(UnixMessage {
        data,
        offset: 0,
        sender_addr: sender_bound,
        sender_cred,
        rights,
    });

    loop {
        let sflags = sender.fast_flags.load(Ordering::Acquire);
        if (sflags & FAST_CLOSED) != 0 {
            return Err(SyscallError::EBADF);
        }
        if (sflags & FAST_SHUT_WR) != 0 {
            return Err(SyscallError::EPIPE);
        }
        // For sends carrying SCM_RIGHTS, serialize the acyclicity check and
        // rx_queue publication under SCM_RIGHTS_GRAPH_LOCK so concurrent sends
        // cannot race to create a mutual reference cycle.
        enum TryPushOutcome {
            Pushed(usize),
            RingBusy,
            Err(SyscallError),
        }

        let try_push = {
            let mut graph_guard = if has_rights {
                Some(SCM_RIGHTS_GRAPH_LOCK.lock())
            } else {
                None
            };

            let acyclic_res = if let Some(ref mut scratch) = graph_guard {
                let msg_ref = pending_msg.as_ref().expect("pending_msg present");
                check_rights_acyclic(scratch, target.id, msg_ref.rights.as_slice())
            } else {
                Ok(())
            };

            match acyclic_res {
                Err(e) => TryPushOutcome::Err(e),
                Ok(()) => {
                    let mut t = target.inner.lock();
                    if t.state == UnixConnState::Closed || (t.shut_flags & SHUT_RD_BIT) != 0 {
                        TryPushOutcome::Err(SyscallError::EPIPE)
                    } else if target.ty == UnixSockType::Dgram
                        && t.state == UnixConnState::Connected
                        && t.peer_id != Some(sender.id)
                    {
                        // Linux AF_UNIX SOCK_DGRAM: a connected datagram receiver
                        // only accepts messages from its connected peer.
                        TryPushOutcome::Err(SyscallError::EPERM)
                    } else {
                        let rcvbuf = target.rcvbuf() as usize;
                        let total_queued = target.total_queued_bytes(&t);
                        let effective_msgs = t
                            .rx_queue
                            .len()
                            .saturating_add(t.staged_slots)
                            .saturating_add(target.ring_msg_len());
                        let is_stream = sender.ty == UnixSockType::Stream;
                        let has_room = effective_msgs < UNIX_MAX_QUEUE_MSGS
                            && if is_stream {
                                total_queued == 0
                                    || total_queued < rcvbuf
                                    || (payload_len == 0 && total_queued <= rcvbuf)
                            } else {
                                total_queued == 0
                                    || total_queued.saturating_add(payload_len) <= rcvbuf
                            };
                        let reserve_need = t.staged_slots.saturating_add(1);
                        if !has_room {
                            target.sync_slow_flag(&t);
                            TryPushOutcome::Err(SyscallError::EAGAIN)
                        } else {
                            // Publish FAST_SLOW_PATH (`SeqCst`) BEFORE checking
                            // `ring_is_busy()` so Dekker guarantees no lock-free
                            // SPSC reader/writer enters concurrently.
                            target.set_fast_bits(FAST_SLOW_PATH);
                            if target.ring_is_busy() {
                                TryPushOutcome::RingBusy
                            } else if target.flush_stream_ring_locked(&mut t, false).is_err() {
                                target.sync_slow_flag(&t);
                                TryPushOutcome::Err(SyscallError::ENOMEM)
                            } else {
                                // Re-check byte and message limits AFTER quiescing and
                                // flushing the ring so a concurrent fast-path writer
                                // cannot push us past `UNIX_MAX_QUEUE_MSGS` or `rcvbuf`.
                                // For `SOCK_STREAM`, enqueue the prefix that fits so
                                // nonblocking `writev`/`sendmsg` matches `POLLOUT`.
                                let post_msgs = t.rx_queue.len().saturating_add(t.staged_slots);
                                let post_bytes = t.queued_bytes;
                                let send_len = if is_stream {
                                    if post_bytes == 0 {
                                        payload_len
                                    } else {
                                        payload_len.min(rcvbuf.saturating_sub(post_bytes))
                                    }
                                } else {
                                    payload_len
                                };
                                let post_has_room = post_msgs < UNIX_MAX_QUEUE_MSGS
                                    && if is_stream {
                                        if payload_len == 0 {
                                            post_bytes == 0 || post_bytes <= rcvbuf
                                        } else {
                                            send_len > 0
                                        }
                                    } else {
                                        post_bytes == 0
                                            || post_bytes.saturating_add(payload_len) <= rcvbuf
                                    };
                                if !post_has_room {
                                    target.sync_slow_flag(&t);
                                    TryPushOutcome::Err(SyscallError::EAGAIN)
                                } else if t.rx_queue.try_reserve(reserve_need).is_err() {
                                    target.sync_slow_flag(&t);
                                    // Preserve exact rollback/remainder capacity for any
                                    // concurrent staged receive before pushing.
                                    TryPushOutcome::Err(SyscallError::ENOMEM)
                                } else {
                                    let mut msg =
                                        pending_msg.take().expect("pending_msg moved once");
                                    let shrink_ok = if send_len < msg.data.len() {
                                        // Reallocate short stream prefixes to exact size so the
                                        // original 64 KiB backing and owner charge are released
                                        // immediately rather than retained per queued chunk.
                                        if send_len == 0 {
                                            msg.data.clear();
                                            true
                                        } else if let Ok(shrunk) = AdmittedVec::try_copy_from_slice(
                                            HeapClass::SocketPayload,
                                            &msg.data.as_slice()[..send_len],
                                        ) {
                                            msg.data = shrunk;
                                            true
                                        } else if send_len <= 4096 {
                                            shrink_short_prefix_under_pressure(
                                                &mut msg.data,
                                                send_len,
                                            )
                                        } else {
                                            false
                                        }
                                    } else {
                                        true
                                    };
                                    if !shrink_ok {
                                        // Restore `msg` so any SCM_RIGHTS FDs drop strictly
                                        // outside `target.inner.lock()` and `SCM_RIGHTS_GRAPH_LOCK`.
                                        pending_msg = Some(msg);
                                        target.sync_slow_flag(&t);
                                        TryPushOutcome::Err(SyscallError::ENOMEM)
                                    } else {
                                        match t.rx_queue.try_push_back(msg) {
                                            Ok(()) => {
                                                t.queued_bytes =
                                                    t.queued_bytes.saturating_add(send_len);
                                                target.sync_slow_flag(&t);
                                                TryPushOutcome::Pushed(send_len)
                                            }
                                            Err((_err, returned)) => {
                                                pending_msg = Some(returned);
                                                target.sync_slow_flag(&t);
                                                TryPushOutcome::Err(SyscallError::ENOMEM)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        match try_push {
            TryPushOutcome::Pushed(sent_len) => {
                target.rx_wait.wake_one();
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(target.id));
                return Ok(sent_len);
            }
            TryPushOutcome::RingBusy => {
                let _ = deadline.remaining_ns()?;
                if let Some(pid) = crate::process::current_pid() {
                    if crate::syscall::should_interrupt_blocking_wait(pid) {
                        return Err(SyscallError::EINTR);
                    }
                }
                crate::cond_resched();
                continue;
            }
            TryPushOutcome::Err(SyscallError::EAGAIN) => {
                // Non-blocking or expired send returns EAGAIN immediately.
                let rem_ns = deadline.remaining_ns()?;
                // Wait on `target.tx_wait` using the same Dekker waiter-count +
                // wake-epoch protocol as `send_unix_stream_direct_inner`. Every
                // drain/shutdown/close path on either endpoint (including
                // `recv_unix_stream_fast` and `recv_unix_dgram_fast`, which gate
                // wakeups on `sock.tx_wait.has_waiters()`) wakes `target.tx_wait`.
                struct WaiterDec<'a>(&'a net::WaitQueue);
                impl Drop for WaiterDec<'_> {
                    #[inline]
                    fn drop(&mut self) {
                        self.0.dec_waiters();
                    }
                }
                let tx_epoch = target.tx_wait.wake_epoch();
                target.tx_wait.inc_waiters();
                let _wdec = WaiterDec(&target.tx_wait);
                core::sync::atomic::fence(Ordering::SeqCst);
                let sflags_now = sender.fast_flags.load(Ordering::SeqCst);
                if (sflags_now & (FAST_CLOSED | FAST_SHUT_WR)) != 0 {
                    continue;
                }
                let should_retry = {
                    let t = target.inner.lock();
                    if t.state == UnixConnState::Closed || (t.shut_flags & SHUT_RD_BIT) != 0 {
                        true
                    } else {
                        let rcvbuf = target.rcvbuf() as usize;
                        let total_queued = target.total_queued_bytes(&t);
                        let effective_msgs = t
                            .rx_queue
                            .len()
                            .saturating_add(t.staged_slots)
                            .saturating_add(target.ring_msg_len());
                        effective_msgs < UNIX_MAX_QUEUE_MSGS
                            && if sender.ty == UnixSockType::Stream {
                                total_queued == 0
                                    || total_queued < rcvbuf
                                    || (payload_len == 0 && total_queued <= rcvbuf)
                            } else {
                                total_queued == 0
                                    || total_queued.saturating_add(payload_len) <= rcvbuf
                            }
                    }
                };
                if should_retry {
                    continue;
                }
                match target.tx_wait.wait_since(tx_epoch, rem_ns) {
                    net::WaitOutcome::Woken => continue,
                    net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                    net::WaitOutcome::Closed => return Err(SyscallError::EPIPE),
                    net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                    net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                }
            }
            TryPushOutcome::Err(err) => return Err(err),
        }
    }
}

/// Fast lock-free SPSC, zero-alloc, zero-intermediate-copy plain `SOCK_STREAM`
/// write directly from userspace into the peer's cache-line-isolated circular
/// byte ring buffer (no `SCM_RIGHTS`, no `SO_PASSCRED`, empty `rx_queue`).
///
/// Acquires ZERO spinlocks (`sender.inner` and `target.inner` untouched) on
/// steady-state writes. Synchronized via `fast_flags` + `tx_busy` Dekker
/// handshakes so `close`, `shutdown`, `SO_PASSCRED`, `SCM_RIGHTS`, and
/// `begin_unix_recv` quiesce cleanly. On `EFAULT`, `ring.tx.tail` is untouched.
///
/// Returns `Ok(Some(bytes_written))` when handled by the ring buffer, or
/// `Ok(None)` when the caller must fall back to [`send_unix_message`].
#[inline(never)]
pub fn send_unix_stream_direct<F>(
    sender: &Arc<UnixSocketState>,
    len: usize,
    sender_cred: UnixPeerCred,
    timeout_ns: Option<u64>,
    copy_in_fn: F,
) -> Result<Option<usize>, SyscallError>
where
    F: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
{
    send_unix_stream_direct_inner(sender, len, sender_cred, timeout_ns, true, copy_in_fn)
}

/// Non-yielding variant of [`send_unix_stream_direct`] for Tier-1 on-CPU callers
/// that capture `cpu` before usercopy: falls back (`Ok(None)`) immediately on
/// `tx_busy` contention instead of calling `cond_resched()`.
#[inline(never)]
pub fn send_unix_stream_direct_non_yielding<F>(
    sender: &Arc<UnixSocketState>,
    len: usize,
    sender_cred: UnixPeerCred,
    copy_in_fn: F,
) -> Result<Option<usize>, SyscallError>
where
    F: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
{
    send_unix_stream_direct_inner(sender, len, sender_cred, Some(0), false, copy_in_fn)
}

#[inline(never)]
fn send_unix_stream_direct_inner<F>(
    sender: &Arc<UnixSocketState>,
    len: usize,
    _sender_cred: UnixPeerCred,
    timeout_ns: Option<u64>,
    allow_yield: bool,
    mut copy_in_fn: F,
) -> Result<Option<usize>, SyscallError>
where
    F: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
{
    if sender.ty != UnixSockType::Stream {
        return Ok(None);
    }
    if let Some(peer_w) = sender.fast_peer.get() {
        if let Some(peer) = peer_w.upgrade() {
            if peer.has_bpf_filter() {
                return Ok(None);
            }
        }
    }
    let len = len.min(UNIX_MAX_MSG_BYTES);

    let sflags = sender.fast_flags.load(Ordering::Acquire);
    if (sflags & FAST_CLOSED) != 0 {
        return Err(SyscallError::EBADF);
    }
    if (sflags & FAST_SHUT_WR) != 0 {
        return Err(SyscallError::EPIPE);
    }
    if (sflags & FAST_CONNECTED) == 0 {
        return Err(SyscallError::ENOTCONN);
    }
    if (sflags & FAST_PEER_EPIPE) != 0 {
        return Err(SyscallError::EPIPE);
    }

    if len == 0 {
        return Ok(Some(0));
    }

    let target = match sender.fast_peer.get().and_then(|w| w.upgrade()) {
        Some(arc) => arc,
        None => return Err(SyscallError::EPIPE),
    };

    struct TxBusyGuard<'a> {
        ring: &'a UnixRingStorage,
    }
    impl Drop for TxBusyGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            self.ring.tx.tx_busy.store(false, Ordering::Release);
        }
    }

    struct WaiterDec<'a>(&'a net::WaitQueue);
    impl Drop for WaiterDec<'_> {
        #[inline]
        fn drop(&mut self) {
            self.0.dec_waiters();
        }
    }

    let ring = {
        let tflags = target.fast_flags.load(Ordering::Acquire);
        if (tflags & (FAST_CLOSED | FAST_SHUT_RD)) != 0 {
            return Err(SyscallError::EPIPE);
        }
        if (tflags & FAST_SLOW_PATH) != 0 || target.passcred() {
            return Ok(None);
        }
        if (tflags & FAST_RING_READY) != 0 {
            target.ring.get().expect("FAST_RING_READY implies ring")
        } else {
            match target.ensure_ring_initialized() {
                Ok(ring) => ring,
                Err(SyscallError::ENOMEM) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    };

    let deadline = UnixWaitDeadline::from_timeout_ns(timeout_ns);

    loop {
        let tflags = target.fast_flags.load(Ordering::Acquire);
        if (tflags & (FAST_CLOSED | FAST_SHUT_RD)) != 0 {
            return Err(SyscallError::EPIPE);
        }
        if (tflags & FAST_SLOW_PATH) != 0 {
            return Ok(None);
        }

        if ring
            .tx
            .tx_busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            // Tier-1 on-CPU callers (`allow_yield == false`) must fall back
            // before yielding so they never migrate CPUs before an entry-CPU
            // `copy_from_user_safe_on_cpu`. Ordinary full-path callers keep
            // retrying `tx_busy` so nonblocking sends still write available
            // prefixes rather than failing via `send_unix_message`.
            if !allow_yield {
                return Ok(None);
            }
            if deadline.is_timed_out() {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            crate::cond_resched();
            continue;
        }
        let tx_guard = TxBusyGuard { ring };

        // Dekker re-check AFTER publishing `tx_busy = true` (`SeqCst`):
        // guarantees `close_unix_socket` and `flush_stream_ring_locked`
        // cannot reclaim or drain `ring` while we access it.
        let tflags2 = target.fast_flags.load(Ordering::SeqCst);
        if (tflags2 & (FAST_CLOSED | FAST_SHUT_RD)) != 0 {
            drop(tx_guard);
            return Err(SyscallError::EPIPE);
        }
        if (tflags2 & FAST_SLOW_PATH) != 0 {
            drop(tx_guard);
            return Ok(None);
        }

        let tail = ring.tx.tail.load(Ordering::Relaxed);
        let head = ring.rx.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head);
        let rcvbuf = target.rcvbuf.load(Ordering::Relaxed) as usize;
        let eff_cap = ring.cap.min(rcvbuf);
        let avail = eff_cap.saturating_sub(used);

        if avail > 0 {
            let to_write = len.min(avail);
            let off = tail & (ring.cap - 1);
            let first = to_write.min(ring.cap - off);
            let second = to_write - first;
            // SAFETY: `tx_busy == true` and Dekker re-check proved `FAST_CLOSED`
            // and `FAST_SLOW_PATH` are clear, so backing is live and no other
            // writer/flush can run; `[off..off+to_write)` (mod `cap`) is strictly
            // disjoint from `[head..tail)` because `used + to_write <= cap`.
            let copy_res = (|| {
                let s1 =
                    unsafe { core::slice::from_raw_parts_mut(ring.write_ptr(off, first), first) };
                copy_in_fn(0, s1)?;
                if second > 0 {
                    let s2 = unsafe {
                        core::slice::from_raw_parts_mut(ring.write_ptr(0, second), second)
                    };
                    copy_in_fn(first, s2)?;
                }
                Ok(())
            })();
            if let Err(err) = copy_res {
                drop(tx_guard);
                return Err(err);
            }
            // Publish new tail (`SeqCst`) BEFORE Dekker check of `rx_wait.has_waiters()`.
            #[cfg(target_os = "none")]
            ring.tx.last_cpu.store(
                cpu_local::current_cpu_id().min(254) as u8,
                Ordering::Relaxed,
            );
            ring.tx
                .tail
                .store(tail.wrapping_add(to_write), Ordering::SeqCst);
            drop(tx_guard);
            if target.rx_wait.has_waiters() {
                crate::syscall::wake_unix_queue_one_sync(&target.rx_wait);
            }
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(target.id));
            return Ok(Some(to_write));
        }

        drop(tx_guard);
        // When `SO_RCVBUF > ring.cap` (including the 212,992-byte Linux default),
        // spill seamlessly to `send_unix_message` so the 64 KiB ring flushes into
        // `rx_queue` and honors the full `SO_RCVBUF` budget without spurious
        // `EAGAIN` or premature blocking. Once `rx_queue` drains empty,
        // `sync_slow_flag` automatically re-enables the lock-free ring.
        if used < rcvbuf {
            return Ok(None);
        }
        let rem_ns = deadline.remaining_ns()?;
        // Bounded pre-park adaptive poll on SMP: when the peer reader is
        // actively draining on another vCPU (~3 us per 4 KiB read), polling
        // `ring.rx.head` for up to ~20k TSC cycles avoids a full
        // SOCKET_WAITERS + enter_blocked + halt/IPI roundtrip on every chunk
        // while yielding immediately on `need_resched` or state change.
        #[cfg(target_os = "none")]
        if cpu_local::num_online_cpus() > 1 {
            let this_cpu = cpu_local::current_cpu_id().min(254) as u8;
            ring.tx.last_cpu.store(this_cpu, Ordering::Relaxed);
            let skip = ring.tx.spin_skip.load(Ordering::Relaxed);
            let should_spin = ring.rx.last_cpu.load(Ordering::Relaxed) != this_cpu && skip == 0;
            if skip > 0 {
                ring.tx.spin_skip.store(skip - 1, Ordering::Relaxed);
            }
            if should_spin {
                const UNIX_SPIN_TSC_BUDGET: u64 = 24_000;
                const UNIX_SPIN_MAX_ITERS: usize = 512;
                let spin_start = crate::time::read_tsc();
                let mut woke_early = false;
                let mut resched_aborted = false;
                for _ in 0..UNIX_SPIN_MAX_ITERS {
                    if cpu_local::current_cpu()
                        .need_resched
                        .load(Ordering::Relaxed)
                    {
                        resched_aborted = true;
                        break;
                    }
                    let h = ring.rx.head.load(Ordering::Acquire);
                    let cur_eff = ring.cap.min(target.rcvbuf.load(Ordering::Relaxed) as usize);
                    if tail.wrapping_sub(h) < cur_eff
                        || (target.fast_flags.load(Ordering::Acquire)
                            & (FAST_CLOSED | FAST_SHUT_RD | FAST_SLOW_PATH))
                            != 0
                    {
                        woke_early = true;
                        break;
                    }
                    if crate::time::read_tsc().saturating_sub(spin_start) >= UNIX_SPIN_TSC_BUDGET {
                        break;
                    }
                    core::hint::spin_loop();
                }
                if woke_early {
                    ring.tx.spin_skip.store(0, Ordering::Relaxed);
                    continue;
                }
                if !resched_aborted {
                    ring.tx.spin_skip.store(8, Ordering::Relaxed);
                }
            }
        }
        // Dekker-ordered wait on `target.tx_wait` (zero writes to `tx_wait`
        // by reader when no writer is waiting!):
        let tx_epoch = target.tx_wait.wake_epoch();
        target.tx_wait.inc_waiters();
        let _wdec = WaiterDec(&target.tx_wait);
        let cur_head = ring.rx.head.load(Ordering::SeqCst);
        let cur_tail = ring.tx.tail.load(Ordering::SeqCst);
        let cur_eff = ring.cap.min(target.rcvbuf.load(Ordering::Relaxed) as usize);
        let cur_flags = target.fast_flags.load(Ordering::SeqCst);
        if cur_tail.wrapping_sub(cur_head) < cur_eff
            || (cur_flags & (FAST_CLOSED | FAST_SHUT_RD | FAST_SLOW_PATH)) != 0
        {
            continue;
        }
        match target.tx_wait.wait_since(tx_epoch, rem_ns) {
            net::WaitOutcome::Woken => continue,
            net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
            net::WaitOutcome::Closed => return Err(SyscallError::EPIPE),
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
        }
    }
}

/// Fast lock-free SPSC, zero-alloc, zero-intermediate-copy plain `SOCK_STREAM`
/// receive directly from the cache-line-isolated circular byte ring buffer to
/// userspace via transactional `commit_fn`.
///
/// Acquires ZERO spinlocks and touches ZERO peer `Arc` refcounts on steady-state
/// reads (preserving R180-L1 transactional copyout on `EFAULT`).
///
/// Returns `Ok(Some(bytes_read))` (`0` on EOF) when handled by the ring buffer,
/// or `Ok(None)` when the caller must fall back to [`begin_unix_recv`].
#[inline(never)]
pub fn recv_unix_stream_fast<F>(
    sock: &Arc<UnixSocketState>,
    max_len: usize,
    timeout_ns: Option<u64>,
    mut commit_fn: F,
) -> Result<Option<usize>, SyscallError>
where
    F: FnMut(usize, &[u8]) -> Result<(), SyscallError>,
{
    if sock.ty != UnixSockType::Stream || sock.passcred() || max_len == 0 {
        return Ok(None);
    }

    struct RxBusyGuard<'a> {
        ring: &'a UnixRingStorage,
    }
    impl Drop for RxBusyGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            self.ring.rx.rx_busy.store(false, Ordering::Release);
        }
    }

    struct WaiterDec<'a>(&'a net::WaitQueue);
    impl Drop for WaiterDec<'_> {
        #[inline]
        fn drop(&mut self) {
            self.0.dec_waiters();
        }
    }

    let deadline = UnixWaitDeadline::from_timeout_ns(timeout_ns);

    loop {
        let flags = sock.fast_flags.load(Ordering::Acquire);
        if (flags & FAST_CLOSED) != 0 {
            return Err(SyscallError::EBADF);
        }
        if (flags & FAST_CONNECTED) == 0 {
            return Err(SyscallError::ENOTCONN);
        }
        if (flags & FAST_SLOW_PATH) != 0 {
            return Ok(None);
        }

        let Some(ring) = sock.ring.get() else {
            // Ring not yet initialized by first write: check EOF or wait.
            if (flags & (FAST_SHUT_RD | FAST_PEER_EOF)) != 0 {
                return Ok(Some(0));
            }
            let rem_ns = deadline.remaining_ns()?;
            let rx_epoch = sock.rx_wait.wake_epoch();
            sock.rx_wait.inc_waiters();
            let _wdec = WaiterDec(&sock.rx_wait);
            let cur_flags = sock.fast_flags.load(Ordering::SeqCst);
            if sock.ring.get().is_some()
                || (cur_flags & (FAST_CLOSED | FAST_SLOW_PATH | FAST_SHUT_RD | FAST_PEER_EOF)) != 0
            {
                continue;
            }
            match sock.rx_wait.wait_since(rx_epoch, rem_ns) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Closed => return Ok(Some(0)),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        };

        if ring
            .rx
            .rx_busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            if deadline.is_nonblock() || deadline.is_timed_out() {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            crate::cond_resched();
            continue;
        }
        let rx_guard = RxBusyGuard { ring };

        // Dekker re-check AFTER publishing `rx_busy = true` (`SeqCst`).
        let flags2 = sock.fast_flags.load(Ordering::SeqCst);
        if (flags2 & FAST_CLOSED) != 0 {
            drop(rx_guard);
            return Err(SyscallError::EBADF);
        }
        if (flags2 & FAST_SLOW_PATH) != 0 {
            drop(rx_guard);
            return Ok(None);
        }

        let head = ring.rx.head.load(Ordering::Relaxed);
        let tail = ring.tx.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head);

        if avail > 0 {
            let take = max_len.min(avail);
            let off = head & (ring.cap - 1);
            let first = take.min(ring.cap - off);
            let second = take - first;
            // SAFETY: `rx_busy == true` and Dekker re-check proved `FAST_CLOSED`
            // and `FAST_SLOW_PATH` are clear; `[off..off+take)` (mod `cap`) is
            // strictly disjoint from any concurrent writer's tail span because
            // `take <= tail - head` and writers only write at `[tail..)`.
            let copy_res = (|| {
                let s1 = unsafe { ring.read_slice(off, first) };
                commit_fn(0, s1)?;
                if second > 0 {
                    let s2 = unsafe { ring.read_slice(0, second) };
                    commit_fn(first, s2)?;
                }
                Ok(())
            })();
            if let Err(err) = copy_res {
                drop(rx_guard);
                if sock.rx_wait.has_waiters() {
                    sock.rx_wait.wake_one();
                }
                return Err(err);
            }
            // Publish new head (`SeqCst`) BEFORE Dekker check of `sock.tx_wait.has_waiters()`.
            #[cfg(target_os = "none")]
            ring.rx.last_cpu.store(
                cpu_local::current_cpu_id().min(254) as u8,
                Ordering::Relaxed,
            );
            ring.rx
                .head
                .store(head.wrapping_add(take), Ordering::SeqCst);
            drop(rx_guard);
            if sock.tx_wait.has_waiters() {
                crate::syscall::wake_unix_queue_all_sync(&sock.tx_wait);
            }
            if crate::wait_key::has_active_watchers() {
                if let Some(peer) = sock.fast_peer.get().and_then(|w| w.upgrade()) {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(peer.id));
                }
            }
            return Ok(Some(take));
        }

        drop(rx_guard);
        // Empty ring: re-check EOF (`SeqCst`) after observing `tail == head`.
        let eof_flags = sock.fast_flags.load(Ordering::SeqCst);
        if (eof_flags & (FAST_SHUT_RD | FAST_PEER_EOF)) != 0 {
            // Re-check tail once more in case writer wrote right before closing.
            if ring.tx.tail.load(Ordering::SeqCst) != head {
                continue;
            }
            return Ok(Some(0));
        }
        let rem_ns = deadline.remaining_ns()?;
        // Bounded pre-park adaptive poll on SMP: avoid SOCKET_WAITERS +
        // enter_blocked + halt/IPI overhead when the peer writer is actively
        // producing on another vCPU, while yielding immediately on `need_resched`.
        #[cfg(target_os = "none")]
        if cpu_local::num_online_cpus() > 1 {
            let this_cpu = cpu_local::current_cpu_id().min(254) as u8;
            ring.rx.last_cpu.store(this_cpu, Ordering::Relaxed);
            let skip = ring.rx.spin_skip.load(Ordering::Relaxed);
            let should_spin = ring.tx.last_cpu.load(Ordering::Relaxed) != this_cpu && skip == 0;
            if skip > 0 {
                ring.rx.spin_skip.store(skip - 1, Ordering::Relaxed);
            }
            if should_spin {
                const UNIX_SPIN_TSC_BUDGET: u64 = 24_000;
                const UNIX_SPIN_MAX_ITERS: usize = 512;
                let spin_start = crate::time::read_tsc();
                let mut woke_early = false;
                let mut resched_aborted = false;
                for _ in 0..UNIX_SPIN_MAX_ITERS {
                    if cpu_local::current_cpu()
                        .need_resched
                        .load(Ordering::Relaxed)
                    {
                        resched_aborted = true;
                        break;
                    }
                    if ring.tx.tail.load(Ordering::Acquire) != head
                        || (sock.fast_flags.load(Ordering::Acquire)
                            & (FAST_CLOSED | FAST_SLOW_PATH | FAST_SHUT_RD | FAST_PEER_EOF))
                            != 0
                    {
                        woke_early = true;
                        break;
                    }
                    if crate::time::read_tsc().saturating_sub(spin_start) >= UNIX_SPIN_TSC_BUDGET {
                        break;
                    }
                    core::hint::spin_loop();
                }
                if woke_early {
                    ring.rx.spin_skip.store(0, Ordering::Relaxed);
                    continue;
                }
                if !resched_aborted {
                    ring.rx.spin_skip.store(8, Ordering::Relaxed);
                }
            }
        }
        // Dekker-ordered wait on `sock.rx_wait`:
        let rx_epoch = sock.rx_wait.wake_epoch();
        sock.rx_wait.inc_waiters();
        let _wdec = WaiterDec(&sock.rx_wait);
        let cur_tail = ring.tx.tail.load(Ordering::SeqCst);
        let cur_flags = sock.fast_flags.load(Ordering::SeqCst);
        if cur_tail != head
            || (cur_flags & (FAST_CLOSED | FAST_SLOW_PATH | FAST_SHUT_RD | FAST_PEER_EOF)) != 0
        {
            continue;
        }
        match sock.rx_wait.wait_since(rx_epoch, rem_ns) {
            net::WaitOutcome::Woken => continue,
            net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
            net::WaitOutcome::Closed => return Ok(Some(0)),
            net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
            net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
        }
    }
}

/// Fast lock-free SPSC, zero-alloc, zero-intermediate-copy connected `SOCK_DGRAM`
/// write (`socketpair(AF_UNIX, SOCK_DGRAM)` without `SCM_RIGHTS` or `SO_PASSCRED`).
///
/// Frames each datagram as `[len: u32 LE][payload: len bytes]` inside the peer's
/// `UnixRingStorage`, preserving exact message boundaries while eliminating the
/// per-datagram `AdmittedVec` heap alloc/free, `UNIX_TABLE.read()`, and `inner`
/// mutex acquisitions on steady-state datagram RTTs.
#[inline(never)]
pub fn send_unix_dgram_direct<F>(
    sender: &Arc<UnixSocketState>,
    len: usize,
    timeout_ns: Option<u64>,
    mut copy_in_fn: F,
) -> Result<Option<usize>, SyscallError>
where
    F: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
{
    if sender.ty != UnixSockType::Dgram {
        return Ok(None);
    }
    if len > UNIX_MAX_MSG_BYTES {
        return Err(SyscallError::EMSGSIZE);
    }
    let rec_len = match len.checked_add(4) {
        Some(n) if n <= UNIX_STREAM_RING_CAP => n,
        _ => return Ok(None),
    };

    let sflags = sender.fast_flags.load(Ordering::Acquire);
    if (sflags & FAST_CLOSED) != 0 {
        return Err(SyscallError::EBADF);
    }
    if (sflags & FAST_SHUT_WR) != 0 {
        return Err(SyscallError::EPIPE);
    }
    if (sflags & FAST_DGRAM_RETARGETED) != 0 || (sflags & FAST_CONNECTED) == 0 {
        return Ok(None);
    }
    if (sflags & FAST_PEER_EPIPE) != 0 {
        return Err(SyscallError::EPIPE);
    }

    let Some(target) = sender.fast_peer.get().and_then(|w| w.upgrade()) else {
        return Err(SyscallError::EPIPE);
    };
    if target.ty != UnixSockType::Dgram || target.has_bpf_filter() {
        return Ok(None);
    }

    struct TxBusyGuard<'a> {
        ring: &'a UnixRingStorage,
    }
    impl Drop for TxBusyGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            self.ring.tx.tx_busy.store(false, Ordering::Release);
        }
    }

    let ring = {
        let tflags = target.fast_flags.load(Ordering::Acquire);
        if (tflags & (FAST_CLOSED | FAST_SHUT_RD)) != 0 {
            return Err(SyscallError::EPIPE);
        }
        if (tflags & (FAST_SLOW_PATH | FAST_DGRAM_RETARGETED)) != 0 || target.passcred() {
            return Ok(None);
        }
        if (tflags & FAST_RING_READY) != 0 {
            target.ring.get().expect("FAST_RING_READY implies ring")
        } else {
            match target.ensure_ring_initialized() {
                Ok(ring) => ring,
                Err(SyscallError::ENOMEM) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    };

    if ring
        .tx
        .tx_busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
        .is_err()
    {
        return Ok(None);
    }
    let tx_guard = TxBusyGuard { ring };

    // Dekker re-check AFTER publishing `tx_busy = true` (`SeqCst`).
    let sflags2 = sender.fast_flags.load(Ordering::SeqCst);
    if (sflags2 & FAST_DGRAM_RETARGETED) != 0 || (sflags2 & FAST_CONNECTED) == 0 {
        drop(tx_guard);
        return Ok(None);
    }
    let tflags2 = target.fast_flags.load(Ordering::SeqCst);
    if (tflags2 & (FAST_CLOSED | FAST_SHUT_RD)) != 0 {
        drop(tx_guard);
        return Err(SyscallError::EPIPE);
    }
    if (tflags2 & (FAST_SLOW_PATH | FAST_DGRAM_RETARGETED)) != 0 {
        drop(tx_guard);
        return Ok(None);
    }

    let tail = ring.tx.tail.load(Ordering::Relaxed);
    let head = ring.rx.head.load(Ordering::Acquire);
    let msg_tail = ring.tx.msg_tail.load(Ordering::Relaxed);
    let msg_head = ring.rx.msg_head.load(Ordering::Acquire);
    let used = tail.wrapping_sub(head);
    let rcvbuf = target.rcvbuf.load(Ordering::Relaxed) as usize;
    let eff_cap = ring.cap.min(rcvbuf);
    let avail = eff_cap.saturating_sub(used);

    if avail < rec_len || msg_tail.wrapping_sub(msg_head) >= UNIX_MAX_QUEUE_MSGS {
        drop(tx_guard);
        let msg_count = msg_tail.wrapping_sub(msg_head);
        let payload_used = used.saturating_sub(msg_count.saturating_mul(4));
        // Fall back to `send_unix_message` whenever the queue path can admit this
        // datagram: either the ring is empty and only the 4-byte framing header
        // rejected it, OR `SO_RCVBUF > ring.cap` still has payload & slot headroom.
        if msg_count < UNIX_MAX_QUEUE_MSGS
            && (used == 0 || payload_used.saturating_add(len) <= rcvbuf)
        {
            return Ok(None);
        }
        if timeout_ns == Some(0) {
            return Err(SyscallError::EAGAIN);
        }
        return Ok(None);
    }

    let hdr = (len as u32).to_le_bytes();
    let mask = ring.cap - 1;
    let copy_res = (|| {
        // Write 4-byte LE length prefix (handles wraparound cleanly).
        let hdr_off = tail & mask;
        if hdr_off + 4 <= ring.cap {
            // SAFETY: `tx_busy == true`, Dekker verified live ring, span disjoint from reader.
            let dst = unsafe { core::slice::from_raw_parts_mut(ring.write_ptr(hdr_off, 4), 4) };
            dst.copy_from_slice(&hdr);
        } else {
            for (i, &b) in hdr.iter().enumerate() {
                let p = (tail.wrapping_add(i)) & mask;
                unsafe { *ring.write_ptr(p, 1) = b };
            }
        }
        if len > 0 {
            let pay_off = tail.wrapping_add(4) & mask;
            let first = len.min(ring.cap - pay_off);
            let second = len - first;
            let dst1 =
                unsafe { core::slice::from_raw_parts_mut(ring.write_ptr(pay_off, first), first) };
            copy_in_fn(0, dst1)?;
            if second > 0 {
                let dst2 =
                    unsafe { core::slice::from_raw_parts_mut(ring.write_ptr(0, second), second) };
                copy_in_fn(first, dst2)?;
            }
        }
        Ok(())
    })();
    if let Err(err) = copy_res {
        drop(tx_guard);
        return Err(err);
    }

    ring.tx
        .msg_tail
        .store(msg_tail.wrapping_add(1), Ordering::Release);
    ring.tx
        .tail
        .store(tail.wrapping_add(rec_len), Ordering::SeqCst);
    drop(tx_guard);
    if target.rx_wait.has_waiters() {
        target.rx_wait.wake_one();
    }
    if crate::wait_key::has_active_watchers() {
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(target.id));
    }
    Ok(Some(len))
}

/// Fast lock-free SPSC, zero-alloc, zero-intermediate-copy connected `SOCK_DGRAM`
/// receive (no `MSG_PEEK`, no `src_addr`, no `SO_PASSCRED`).
///
/// Reads one framed `[msg_len: u32 LE][payload: msg_len bytes]` datagram from
/// `sock.ring`, copies `min(msg_len, max_len)` directly to userspace, and
/// advances `head` past the full datagram (truncating excess bytes per POSIX).
#[inline(never)]
pub fn recv_unix_dgram_fast<F>(
    sock: &Arc<UnixSocketState>,
    max_len: usize,
    timeout_ns: Option<u64>,
    mut commit_fn: F,
) -> Result<Option<(usize, bool)>, SyscallError>
where
    F: FnMut(usize, &[u8]) -> Result<(), SyscallError>,
{
    if sock.ty != UnixSockType::Dgram || sock.passcred() {
        return Ok(None);
    }

    struct RxBusyGuard<'a> {
        ring: &'a UnixRingStorage,
    }
    impl Drop for RxBusyGuard<'_> {
        #[inline]
        fn drop(&mut self) {
            self.ring.rx.rx_busy.store(false, Ordering::Release);
        }
    }

    let flags = sock.fast_flags.load(Ordering::Acquire);
    if (flags & FAST_CLOSED) != 0 {
        return Err(SyscallError::EBADF);
    }
    if (flags & (FAST_SLOW_PATH | FAST_DGRAM_RETARGETED)) != 0 || (flags & FAST_CONNECTED) == 0 {
        return Ok(None);
    }
    let Some(ring) = sock.ring.get() else {
        if (flags & (FAST_SHUT_RD | FAST_PEER_EOF)) != 0 {
            return Ok(Some((0, false)));
        }
        if timeout_ns == Some(0) {
            return Err(SyscallError::EAGAIN);
        }
        return Ok(None);
    };

    if ring
        .rx
        .rx_busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
        .is_err()
    {
        return Ok(None);
    }
    let rx_guard = RxBusyGuard { ring };

    // Dekker re-check AFTER publishing `rx_busy = true` (`SeqCst`).
    let flags2 = sock.fast_flags.load(Ordering::SeqCst);
    if (flags2 & FAST_CLOSED) != 0 {
        drop(rx_guard);
        return Err(SyscallError::EBADF);
    }
    if (flags2 & (FAST_SLOW_PATH | FAST_DGRAM_RETARGETED)) != 0 {
        drop(rx_guard);
        return Ok(None);
    }

    let head = ring.rx.head.load(Ordering::Relaxed);
    let tail = ring.tx.tail.load(Ordering::Acquire);
    let avail = tail.wrapping_sub(head);
    if avail < 4 {
        drop(rx_guard);
        if avail == 0 {
            let eof_flags = sock.fast_flags.load(Ordering::SeqCst);
            if (eof_flags & (FAST_SHUT_RD | FAST_PEER_EOF)) != 0 {
                return Ok(Some((0, false)));
            }
            if timeout_ns == Some(0) {
                return Err(SyscallError::EAGAIN);
            }
        }
        return Ok(None);
    }

    let mask = ring.cap - 1;
    let hdr_off = head & mask;
    let mut hdr = [0u8; 4];
    if hdr_off + 4 <= ring.cap {
        hdr.copy_from_slice(unsafe { ring.read_slice(hdr_off, 4) });
    } else {
        for (i, slot) in hdr.iter_mut().enumerate() {
            let p = (head.wrapping_add(i)) & mask;
            *slot = unsafe { ring.read_slice(p, 1)[0] };
        }
    }
    let msg_len = u32::from_le_bytes(hdr) as usize;
    let rec_len = match msg_len.checked_add(4) {
        Some(n) if n <= avail => n,
        _ => {
            drop(rx_guard);
            return Ok(None);
        }
    };
    let truncated = msg_len > max_len;
    let take = max_len.min(msg_len);
    if take > 0 {
        let pay_off = head.wrapping_add(4) & mask;
        let first = take.min(ring.cap - pay_off);
        let second = take - first;
        let copy_res = (|| {
            let s1 = unsafe { ring.read_slice(pay_off, first) };
            commit_fn(0, s1)?;
            if second > 0 {
                let s2 = unsafe { ring.read_slice(0, second) };
                commit_fn(first, s2)?;
            }
            Ok(())
        })();
        if let Err(err) = copy_res {
            drop(rx_guard);
            if sock.rx_wait.has_waiters() {
                sock.rx_wait.wake_one();
            }
            return Err(err);
        }
    }

    let msg_head = ring.rx.msg_head.load(Ordering::Relaxed);
    ring.rx
        .msg_head
        .store(msg_head.wrapping_add(1), Ordering::Release);
    ring.rx
        .head
        .store(head.wrapping_add(rec_len), Ordering::SeqCst);
    drop(rx_guard);
    if sock.tx_wait.has_waiters() {
        sock.tx_wait.wake_all();
    }
    sock.notify_dgram_senders();
    Ok(Some((take, truncated)))
}

/// Stage a receive from `sock` without holding any lock across usercopy or FD
/// installation.
///
/// The caller MUST invoke either [`commit_unix_recv`] or [`rollback_unix_recv`]
#[allow(clippy::large_enum_variant)]
enum UnixRecvStep {
    Ready(StagedUnixRecv),
    RingBusy,
    Wait,
}

#[inline(never)]
fn try_stage_unix_recv_step(
    sock: &Arc<UnixSocketState>,
    max_len: usize,
    is_peek: bool,
) -> Result<UnixRecvStep, SyscallError> {
    let mut flushed_ring_peer: Option<Option<u64>> = None;
    let step = {
        let mut inner = sock.inner.lock();
        if inner.state == UnixConnState::Closed {
            return Err(SyscallError::EBADF);
        }
        let shut_rd = (inner.shut_flags & SHUT_RD_BIT) != 0;

        if sock.ring_is_busy() {
            UnixRecvStep::RingBusy
        } else {
            if sock.stream_ring_len() > 0 {
                if let Err(e) = sock.flush_stream_ring_locked(&mut inner, true) {
                    return Err(e);
                }
                flushed_ring_peer = Some(inner.peer_id);
            }

            if inner.rx_queue.is_empty() {
                if shut_rd
                    || (sock.ty.is_connection_oriented()
                        && (inner.peer_closed || inner.peer_shut_wr))
                {
                    // EOF on stream/seqpacket or local SHUT_RD.
                    UnixRecvStep::Ready(StagedUnixRecv {
                        chunk: UnixRecvChunk {
                            data: AdmittedVec::new(HeapClass::SocketPayload),
                            sender_addr: UnixBoundAddr::Unbound,
                            sender_cred: UnixPeerCred::default(),
                            rights: AdmittedVec::new(HeapClass::SocketPayload),
                            orig_len: 0,
                            truncated: false,
                            eor: false,
                            eof: true,
                        },
                        rollback_msgs: AdmittedVec::new(HeapClass::SocketObject),
                        commit_remainder: None,
                        committed_bytes: 0,
                        is_peek,
                    })
                } else {
                    UnixRecvStep::Wait
                }
            } else if sock.ty.preserves_boundaries() {
                // DGRAM / SEQPACKET: atomic 1-message-per-recv.
                if is_peek {
                    let front = inner.rx_queue.front().expect("non-empty rx_queue");
                    let avail = front.remaining_slice();
                    let copy_len = avail.len().min(max_len);
                    let mut out = AdmittedVec::new(HeapClass::SocketPayload);
                    if copy_len > 0 {
                        out.try_extend_from_slice(&avail[..copy_len])
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                    let truncated = avail.len() > max_len;
                    let eor = sock.ty == UnixSockType::SeqPacket && !truncated;
                    UnixRecvStep::Ready(StagedUnixRecv {
                        chunk: UnixRecvChunk {
                            data: out,
                            sender_addr: front.sender_addr,
                            sender_cred: front.sender_cred,
                            rights: AdmittedVec::new(HeapClass::SocketPayload),
                            orig_len: avail.len(),
                            truncated,
                            eor,
                            eof: false,
                        },
                        rollback_msgs: AdmittedVec::new(HeapClass::SocketObject),
                        commit_remainder: None,
                        committed_bytes: 0,
                        is_peek: true,
                    })
                } else {
                    let mut msg = inner
                        .rx_queue
                        .pop_front_retaining_capacity()
                        .expect("non-empty rx_queue");
                    let full_len = msg.remaining_len();
                    let copy_len = full_len.min(max_len);
                    let truncated = full_len > max_len;
                    let eor = sock.ty == UnixSockType::SeqPacket && !truncated;
                    let mut out = AdmittedVec::new(HeapClass::SocketPayload);
                    if copy_len > 0 {
                        if let Err(_) =
                            out.try_extend_from_slice(&msg.remaining_slice()[..copy_len])
                        {
                            let _ = inner.rx_queue.try_push_front(msg);
                            return Err(SyscallError::ENOMEM);
                        }
                    }
                    let sender_addr = msg.sender_addr;
                    let sender_cred = msg.sender_cred;
                    let rights = core::mem::replace(
                        &mut msg.rights,
                        AdmittedVec::new(HeapClass::SocketPayload),
                    );
                    let mut rollback_msgs = AdmittedVec::new(HeapClass::SocketObject);
                    if let Err((_, returned)) = rollback_msgs.try_push(msg) {
                        // Put rights back and restore queue.
                        let mut restored = returned;
                        restored.rights = rights;
                        let _ = inner.rx_queue.try_push_front(restored);
                        return Err(SyscallError::ENOMEM);
                    }
                    // Record staged slot + in-flight AF_UNIX rights before unlock
                    // so concurrent sends preserve deque capacity and see cycle edges.
                    let unix_id_count = rights
                        .as_slice()
                        .iter()
                        .filter(|r| r.unix_id.is_some())
                        .count()
                        .min(SCM_MAX_FD);
                    let mut staged_ids = AdmittedVec::new(HeapClass::SocketPayload);
                    if unix_id_count > 0 {
                        if staged_ids.try_reserve_exact(unix_id_count).is_err() {
                            if let Some(mut restored) = rollback_msgs.pop() {
                                restored.rights = rights;
                                let _ = inner.rx_queue.try_push_front(restored);
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                        for r in rights.as_slice() {
                            if let Some(uid) = r.unix_id {
                                if staged_ids.len() < SCM_MAX_FD {
                                    let _ = staged_ids.try_push(uid);
                                }
                            }
                        }
                    }
                    inner.staged_slots = 1;
                    inner.staged_front_len = Some(full_len);
                    inner.staged_unix_ids = staged_ids;
                    UnixRecvStep::Ready(StagedUnixRecv {
                        chunk: UnixRecvChunk {
                            data: out,
                            sender_addr,
                            sender_cred,
                            rights,
                            orig_len: full_len,
                            truncated,
                            eor,
                            eof: false,
                        },
                        rollback_msgs,
                        commit_remainder: None,
                        committed_bytes: full_len,
                        is_peek: false,
                    })
                }
            } else {
                // SOCK_STREAM coalesces only bytes from the same sender
                // and stops at an SCM_RIGHTS boundary on both paths.
                if is_peek {
                    let mut out = AdmittedVec::new(HeapClass::SocketPayload);
                    let mut sender_addr = UnixBoundAddr::Unbound;
                    let mut sender_cred = UnixPeerCred::default();
                    for (idx, msg) in inner.rx_queue.iter().enumerate() {
                        if idx == 0 {
                            sender_addr = msg.sender_addr;
                            sender_cred = msg.sender_cred;
                        } else if !msg.continues_stream(sender_cred) {
                            break;
                        }
                        let rem = max_len.saturating_sub(out.len());
                        if rem == 0 {
                            break;
                        }
                        let take = msg.remaining_len().min(rem);
                        if take > 0 {
                            out.try_extend_from_slice(&msg.remaining_slice()[..take])
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        if !msg.rights.is_empty() {
                            break;
                        }
                    }
                    let orig_len = out.len();
                    UnixRecvStep::Ready(StagedUnixRecv {
                        chunk: UnixRecvChunk {
                            data: out,
                            sender_addr,
                            sender_cred,
                            rights: AdmittedVec::new(HeapClass::SocketPayload),
                            orig_len,
                            truncated: false,
                            eor: false,
                            eof: false,
                        },
                        rollback_msgs: AdmittedVec::new(HeapClass::SocketObject),
                        commit_remainder: None,
                        committed_bytes: 0,
                        is_peek: true,
                    })
                } else {
                    let mut out = AdmittedVec::new(HeapClass::SocketPayload);
                    let mut rollback_msgs = AdmittedVec::new(HeapClass::SocketObject);
                    let mut commit_remainder: Option<UnixMessage> = None;
                    let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
                    let mut sender_addr = UnixBoundAddr::Unbound;
                    let mut sender_cred = UnixPeerCred::default();
                    let mut committed_bytes = 0usize;
                    let mut first = true;
                    let mut alloc_failed = false;

                    while let Some(front) = inner.rx_queue.front() {
                        if !first && !front.continues_stream(sender_cred) {
                            break;
                        }
                        let rem_cap = max_len.saturating_sub(out.len());
                        if !first && rem_cap == 0 {
                            break;
                        }

                        let mut msg = inner
                            .rx_queue
                            .pop_front_retaining_capacity()
                            .expect("non-empty rx_queue");
                        let avail = msg.remaining_len();
                        let take = avail.min(rem_cap);

                        if first {
                            sender_addr = msg.sender_addr;
                            sender_cred = msg.sender_cred;
                            rights = core::mem::replace(
                                &mut msg.rights,
                                AdmittedVec::new(HeapClass::SocketPayload),
                            );
                        }

                        if take > 0 {
                            if out
                                .try_extend_from_slice(&msg.remaining_slice()[..take])
                                .is_err()
                            {
                                if first {
                                    msg.rights = core::mem::replace(
                                        &mut rights,
                                        AdmittedVec::new(HeapClass::SocketPayload),
                                    );
                                }
                                let _ = inner.rx_queue.try_push_front(msg);
                                alloc_failed = true;
                                break;
                            }
                        }

                        let orig_offset = msg.offset;
                        let has_rights = first && !rights.is_empty();
                        if take < avail {
                            // Partial consumption of this stream chunk: keep a
                            // remainder clone/slice for commit, and save original
                            // (at orig_offset) for rollback.
                            let mut rem_data = AdmittedVec::new(HeapClass::SocketPayload);
                            if rem_data
                                .try_extend_from_slice(&msg.remaining_slice()[take..])
                                .is_err()
                            {
                                if first {
                                    msg.rights = core::mem::replace(
                                        &mut rights,
                                        AdmittedVec::new(HeapClass::SocketPayload),
                                    );
                                }
                                let _ = inner.rx_queue.try_push_front(msg);
                                alloc_failed = true;
                                break;
                            }
                            commit_remainder = Some(UnixMessage {
                                data: rem_data,
                                offset: 0,
                                sender_addr: msg.sender_addr,
                                sender_cred: msg.sender_cred,
                                rights: AdmittedVec::new(HeapClass::SocketPayload),
                            });
                            msg.offset = orig_offset;
                            if let Err((_, returned)) = rollback_msgs.try_push(msg) {
                                let mut restored = returned;
                                if first {
                                    restored.rights = core::mem::replace(
                                        &mut rights,
                                        AdmittedVec::new(HeapClass::SocketPayload),
                                    );
                                }
                                let _ = inner.rx_queue.try_push_front(restored);
                                commit_remainder = None;
                                alloc_failed = true;
                                break;
                            }
                            committed_bytes = committed_bytes.saturating_add(take);
                            break;
                        } else {
                            // Whole message consumed.
                            if let Err((_, returned)) = rollback_msgs.try_push(msg) {
                                let mut restored = returned;
                                if first {
                                    restored.rights = core::mem::replace(
                                        &mut rights,
                                        AdmittedVec::new(HeapClass::SocketPayload),
                                    );
                                }
                                let _ = inner.rx_queue.try_push_front(restored);
                                alloc_failed = true;
                                break;
                            }
                            committed_bytes = committed_bytes.saturating_add(take);
                            first = false;
                            if has_rights || out.len() >= max_len {
                                break;
                            }
                        }
                    }

                    if alloc_failed {
                        // Restore any previously popped messages in reverse order.
                        while let Some(mut m) = rollback_msgs.pop() {
                            if rollback_msgs.is_empty() && !rights.is_empty() {
                                m.rights = core::mem::replace(
                                    &mut rights,
                                    AdmittedVec::new(HeapClass::SocketPayload),
                                );
                            }
                            let _ = inner.rx_queue.try_push_front(m);
                        }
                        return Err(SyscallError::ENOMEM);
                    }

                    // Record staged slots + in-flight AF_UNIX rights before unlock.
                    let unix_id_count = rights
                        .as_slice()
                        .iter()
                        .filter(|r| r.unix_id.is_some())
                        .count()
                        .min(SCM_MAX_FD);
                    let mut staged_ids = AdmittedVec::new(HeapClass::SocketPayload);
                    if unix_id_count > 0 {
                        if staged_ids.try_reserve_exact(unix_id_count).is_err() {
                            while let Some(mut m) = rollback_msgs.pop() {
                                if rollback_msgs.is_empty() && !rights.is_empty() {
                                    m.rights = core::mem::replace(
                                        &mut rights,
                                        AdmittedVec::new(HeapClass::SocketPayload),
                                    );
                                }
                                let _ = inner.rx_queue.try_push_front(m);
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                        for r in rights.as_slice() {
                            if let Some(uid) = r.unix_id {
                                if staged_ids.len() < SCM_MAX_FD {
                                    let _ = staged_ids.try_push(uid);
                                }
                            }
                        }
                    }
                    inner.staged_slots = rollback_msgs.len();
                    inner.staged_unix_ids = staged_ids;

                    let orig_len = out.len();
                    UnixRecvStep::Ready(StagedUnixRecv {
                        chunk: UnixRecvChunk {
                            data: out,
                            sender_addr,
                            sender_cred,
                            rights,
                            orig_len,
                            truncated: false,
                            eor: false,
                            eof: false,
                        },
                        rollback_msgs,
                        commit_remainder,
                        committed_bytes,
                        is_peek: false,
                    })
                }
            }
        }
    };

    if let Some(peer_id) = flushed_ring_peer {
        sock.notify_tx_capacity_growth(peer_id);
    }

    Ok(step)
}

/// after completing usercopy and `SCM_RIGHTS` FD installation!
#[inline(never)]
pub fn begin_unix_recv(
    sock: &Arc<UnixSocketState>,
    max_len: usize,
    is_peek: bool,
    timeout_ns: Option<u64>,
) -> Result<StagedUnixRecv, SyscallError> {
    begin_unix_recv_with_deadline(
        sock,
        max_len,
        is_peek,
        UnixWaitDeadline::from_timeout_ns(timeout_ns),
    )
}

pub fn begin_unix_recv_with_deadline(
    sock: &Arc<UnixSocketState>,
    max_len: usize,
    is_peek: bool,
    deadline: UnixWaitDeadline,
) -> Result<StagedUnixRecv, SyscallError> {
    // RAII guard releases `rx_in_progress` if we exit early with an error
    // and wakes any other reader waiting on `rx_wait`.
    struct RxProgressGuard<'a> {
        sock: &'a UnixSocketState,
        armed: bool,
    }
    impl Drop for RxProgressGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                let drained_ids = {
                    let mut inner = self.sock.inner.lock();
                    inner.rx_in_progress = false;
                    inner.staged_slots = 0;
                    inner.staged_front_len = None;
                    let ids = core::mem::replace(
                        &mut inner.staged_unix_ids,
                        AdmittedVec::new(HeapClass::SocketPayload),
                    );
                    self.sock.sync_slow_flag(&inner);
                    ids
                };
                drop(drained_ids);
                self.sock.rx_wait.wake_one();
            }
        }
    }
    struct WaiterDec<'a>(&'a net::WaitQueue);
    impl Drop for WaiterDec<'_> {
        #[inline]
        fn drop(&mut self) {
            self.0.dec_waiters();
        }
    }
    let mut progress_guard = RxProgressGuard { sock, armed: false };

    let acquire_rx_progress = |pg: &mut RxProgressGuard<'_>| -> Result<(), SyscallError> {
        loop {
            let wait_epoch = pg.sock.rx_wait.wake_epoch();
            let acquired = {
                let mut inner = pg.sock.inner.lock();
                if inner.state == UnixConnState::Closed {
                    return Err(SyscallError::EBADF);
                }
                if pg.sock.ty.is_connection_oriented() && inner.state != UnixConnState::Connected {
                    return Err(SyscallError::ENOTCONN);
                }
                if !inner.rx_in_progress {
                    inner.rx_in_progress = true;
                    pg.sock.set_fast_bits(FAST_SLOW_PATH);
                    true
                } else {
                    false
                }
            };
            if acquired {
                pg.armed = true;
                return Ok(());
            }
            let rem_ns = deadline.remaining_ns()?;
            match pg.sock.rx_wait.wait_since(wait_epoch, rem_ns) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Closed => continue,
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    };

    acquire_rx_progress(&mut progress_guard)?;

    loop {
        match try_stage_unix_recv_step(sock, max_len, is_peek)? {
            UnixRecvStep::Ready(staged) => {
                // Transfer rx_in_progress ownership to the caller (released in
                // commit_unix_recv / rollback_unix_recv).
                progress_guard.armed = false;
                return Ok(staged);
            }
            UnixRecvStep::RingBusy => {
                let _ = deadline.remaining_ns()?;
                if let Some(pid) = crate::process::current_pid() {
                    if crate::syscall::should_interrupt_blocking_wait(pid) {
                        return Err(SyscallError::EINTR);
                    }
                }
                crate::cond_resched();
            }
            UnixRecvStep::Wait => {
                let rem_ns = deadline.remaining_ns()?;
                // Dekker-ordered wait on `sock.rx_wait`:
                // Publish `waiters >= 1` (`SeqCst`) BEFORE clearing
                // `rx_in_progress` and `FAST_SLOW_PATH`, then re-check the
                // ring/queue/EOF state so a fast-path writer cannot deposit
                // data into `sock.ring` and miss `has_waiters()`.
                let wait_epoch = sock.rx_wait.wake_epoch();
                sock.rx_wait.inc_waiters();
                let wdec = WaiterDec(&sock.rx_wait);
                let should_wait = {
                    let mut inner = sock.inner.lock();
                    let shut_rd = (inner.shut_flags & SHUT_RD_BIT) != 0;
                    let eof = shut_rd
                        || (sock.ty.is_connection_oriented()
                            && (inner.peer_closed || inner.peer_shut_wr));
                    if inner.state == UnixConnState::Closed
                        || eof
                        || !inner.rx_queue.is_empty()
                        || sock.ring_is_busy()
                        || sock.stream_ring_len() > 0
                    {
                        false
                    } else {
                        inner.rx_in_progress = false;
                        sock.sync_slow_flag(&inner);
                        true
                    }
                };
                if !should_wait {
                    drop(wdec);
                    continue;
                }
                progress_guard.armed = false;
                let wait_outcome = sock.rx_wait.wait_since(wait_epoch, rem_ns);
                drop(wdec);
                match wait_outcome {
                    net::WaitOutcome::Woken | net::WaitOutcome::Closed => {
                        acquire_rx_progress(&mut progress_guard)?;
                        continue;
                    }
                    net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                    net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                    net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                }
            }
        }
    }
}

/// Commit a staged receive: push any stream remainder back (infallible because
/// capacity for `staged_slots` was preserved), decrement `queued_bytes`,
/// release `rx_in_progress`, wake blocked writers, and drop consumed/discarded
/// buffers & unconsumed rights outside locks.
pub fn commit_unix_recv(sock: &Arc<UnixSocketState>, mut staged: StagedUnixRecv) {
    let freed_slot = !staged.is_peek && !staged.rollback_msgs.is_empty();
    let mut overflow_drop: Option<UnixMessage> = None;
    let (peer_id, drained_staged_ids) = {
        let mut inner = sock.inner.lock();
        let mut drained_ids = AdmittedVec::new(HeapClass::SocketPayload);
        if !staged.is_peek {
            if inner.state != UnixConnState::Closed {
                if let Some(rem) = staged.commit_remainder.take() {
                    if let Err((_, returned)) = inner.rx_queue.try_push_front(rem) {
                        overflow_drop = Some(returned);
                    }
                }
                inner.queued_bytes = inner.queued_bytes.saturating_sub(staged.committed_bytes);
            }
            inner.staged_slots = 0;
            inner.staged_front_len = None;
            drained_ids = core::mem::replace(
                &mut inner.staged_unix_ids,
                AdmittedVec::new(HeapClass::SocketPayload),
            );
        }
        inner.rx_in_progress = false;
        sock.sync_slow_flag(&inner);
        (inner.peer_id, drained_ids)
    };
    drop(drained_staged_ids);

    // Wake any concurrent reader waiting for `rx_in_progress` to clear.
    sock.rx_wait.wake_one();

    // Wake writers blocked on queue space or slot count (both on this socket
    // for DGRAM and on connected peer's tx_wait for STREAM/SEQPACKET).
    if freed_slot || (!staged.is_peek && staged.committed_bytes > 0) {
        sock.tx_wait.wake_all();
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(sock.id));
        if sock.ty == UnixSockType::Dgram {
            sock.notify_dgram_senders();
        } else if let Some(pid) = peer_id {
            if let Some(peer) = get_unix_socket(pid) {
                peer.tx_wait.wake_all();
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::UnixSocket(peer.id));
            }
        }
    }

    // Any remaining unconsumed rights (e.g. truncated by MSG_CTRUNC or recvfrom
    // without msg_control), overflow remainder, and rollback_msgs drop HERE
    // strictly outside all locks!
    drop(overflow_drop);
    drop(staged);
}

/// Roll back a staged receive on usercopy / `EMFILE` / `ENOMEM` error: restores
/// all popped messages and `SCM_RIGHTS` FDs verbatim at the front of `rx_queue`
/// (unless the socket was concurrently closed, in which case all staged messages
/// and `SCM_RIGHTS` FDs drop cleanly outside `sock.inner.lock()`).
pub fn rollback_unix_recv(sock: &Arc<UnixSocketState>, mut staged: StagedUnixRecv) {
    let mut overflow_drop: Option<UnixMessage> = None;
    let drained_staged_ids = {
        let mut inner = sock.inner.lock();
        let mut drained_ids = AdmittedVec::new(HeapClass::SocketPayload);
        if !staged.is_peek {
            if inner.state != UnixConnState::Closed {
                let mut rights = core::mem::replace(
                    &mut staged.chunk.rights,
                    AdmittedVec::new(HeapClass::SocketPayload),
                );
                while let Some(mut msg) = staged.rollback_msgs.pop() {
                    if staged.rollback_msgs.is_empty() && !rights.is_empty() {
                        msg.rights = core::mem::replace(
                            &mut rights,
                            AdmittedVec::new(HeapClass::SocketPayload),
                        );
                    }
                    if let Err((_, returned)) = inner.rx_queue.try_push_front(msg) {
                        overflow_drop = Some(returned);
                        break;
                    }
                }
                if !rights.is_empty() {
                    staged.chunk.rights = rights;
                }
            }
            inner.staged_slots = 0;
            inner.staged_front_len = None;
            drained_ids = core::mem::replace(
                &mut inner.staged_unix_ids,
                AdmittedVec::new(HeapClass::SocketPayload),
            );
        }
        inner.rx_in_progress = false;
        sock.sync_slow_flag(&inner);
        drained_ids
    };
    // Wake any other reader waiting on this socket and drop any un-restored
    // messages / SCM_RIGHTS FDs strictly outside all locks.
    sock.rx_wait.wake_one();
    drop(drained_staged_ids);
    drop(overflow_drop);
    drop(staged);
}

// ============================================================================
// Hosted Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::ConsoleFile;

    // SCM_RIGHTS fixtures must not perturb each other's exact global quota checks.
    static RIGHTS_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_ctx(pid: usize) -> lsm::ProcessCtx {
        lsm::ProcessCtx::new(pid, pid, 1000, 1000, 1000, 1000)
    }

    fn payload(bytes: &[u8]) -> AdmittedVec<u8> {
        AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, bytes).expect("admitted payload")
    }

    fn test_cred(pid: usize, uid: u32, gid: u32) -> UnixPeerCred {
        UnixPeerCred {
            host_tgid: pid,
            host_uid: Some(uid),
            host_gid: Some(gid),
        }
    }

    #[test]
    fn socketpair_stream_and_shutdown_epipe() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cred = test_cred(42, 1000, 1000);
        let (a, b) = create_unix_socketpair(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(42),
            cred,
        )
        .expect("socketpair");

        assert_eq!(a.peer_cred(), Some(cred));
        assert_eq!(b.peer_cred(), Some(cred));

        let sent = send_unix_message(
            &a,
            None,
            payload(b"hello "),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("send 1");
        assert_eq!(sent, 6);
        let sent2 = send_unix_message(
            &a,
            None,
            payload(b"world"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("send 2");
        assert_eq!(sent2, 5);

        // Stream coalescing: single recv gets all 11 bytes.
        let staged = begin_unix_recv(&b, 64, false, Some(0)).expect("recv coalesced");
        assert_eq!(staged.chunk().data.as_slice(), b"hello world");
        assert!(!staged.chunk().eof);
        commit_unix_recv(&b, staged);

        // Shutdown write on A -> EOF + POLLRDHUP on B, EPIPE on A write, while
        // reverse reply direction (B -> A) MUST remain open!
        shutdown_unix(&a, 1).expect("shutdown SHUT_WR");
        let eof = begin_unix_recv(&b, 16, false, Some(0)).expect("eof");
        assert!(eof.chunk().eof);
        assert!(eof.chunk().data.is_empty());
        commit_unix_recv(&b, eof);

        let b_poll = b.poll_readiness();
        assert!(b_poll.readable && b_poll.rdhup && !b_poll.hup && b_poll.writable);

        let reply_sent = send_unix_message(
            &b,
            None,
            payload(b"reply-ok"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("reverse reply after peer SHUT_WR");
        assert_eq!(reply_sent, 8);
        let reply = begin_unix_recv(&a, 16, false, Some(0)).expect("a recv reply");
        assert_eq!(reply.chunk().data.as_slice(), b"reply-ok");
        commit_unix_recv(&a, reply);

        let err = send_unix_message(
            &a,
            None,
            payload(b"x"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        );
        assert_eq!(err, Err(SyscallError::EPIPE));

        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn stream_sender_boundaries_apply_to_peek_commit_and_rollback() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let first = test_cred(42, 101, 202);
        let (tx, rx) = create_unix_socketpair(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(42),
            first,
        )
        .expect("stream pair");
        rx.set_passcred(true);
        for other in [
            test_cred(43, 101, 202),
            test_cred(42, 102, 202),
            test_cred(42, 101, 203),
        ] {
            for (cred, bytes) in [(first, b"ab"), (first, b"cd"), (other, b"ef")] {
                send_unix_message(
                    &tx,
                    None,
                    payload(bytes),
                    AdmittedVec::new(HeapClass::SocketPayload),
                    cred,
                    Some(0),
                )
                .unwrap();
            }
            let peek = begin_unix_recv(&rx, 32, true, Some(0)).unwrap();
            let seen = (peek.chunk().sender_cred, peek.chunk().data.len());
            commit_unix_recv(&rx, peek);
            // recvmsg reads the option after staging. Exercise a toggle
            // in that window as well as a continuously enabled receiver.
            if other.host_gid != first.host_gid {
                rx.set_passcred(false);
            }
            let staged = begin_unix_recv(&rx, 32, false, Some(0)).unwrap();
            rx.set_passcred(true);
            let taken = (staged.chunk().sender_cred, staged.chunk().data.len());
            rollback_unix_recv(&rx, staged);
            assert_eq!([seen, taken], [(first, 4); 2]);
            assert_eq!(rx.fionread_bytes(), Ok(6));
            // A short read leaves one byte from the first sender. The next
            // receive must stop there, even with a larger buffer.
            for (limit, expected, cred) in [
                (3, &b"abc"[..], first),
                (32, b"d", first),
                (32, b"ef", other),
            ] {
                let part = begin_unix_recv(&rx, limit, false, Some(0)).unwrap();
                assert_eq!(part.chunk().data.as_slice(), expected);
                assert_eq!(part.chunk().sender_cred, cred);
                commit_unix_recv(&rx, part);
            }
            assert_eq!(rx.fionread_bytes(), Ok(0));
        }
        close_unix_socket(tx.id);
        close_unix_socket(rx.id);
    }

    #[test]
    fn stream_sender_untracked_ring_bytes_do_not_inherit_peer_credentials() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let peer = test_cred(112, 1000, 1000);
        let (tx, rx) = create_unix_socketpair(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(112),
            peer,
        )
        .expect("stream pair");
        let sent =
            send_unix_stream_direct_non_yielding(&tx, 3, UnixPeerCred::default(), |off, dst| {
                dst.copy_from_slice(&b"old"[off..off + dst.len()]);
                Ok(())
            })
            .unwrap();
        assert_eq!(sent, Some(3));
        rx.set_passcred(true);
        send_unix_message(
            &tx,
            None,
            payload(b"new"),
            AdmittedVec::new(HeapClass::SocketPayload),
            peer,
            Some(0),
        )
        .unwrap();
        for (bytes, cred) in [(b"old", UnixPeerCred::default()), (b"new", peer)] {
            let part = begin_unix_recv(&rx, 32, false, Some(0)).unwrap();
            assert_eq!(part.chunk().sender_cred, cred);
            assert_eq!(part.chunk().data.as_slice(), bytes);
            commit_unix_recv(&rx, part);
        }
        assert_eq!(rx.peer_cred(), Some(peer));
        close_unix_socket(tx.id);
        close_unix_socket(rx.id);
    }

    #[test]
    fn seqpacket_and_dgram_boundaries_and_truncation() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cred = test_cred(77, 0, 0);
        let (a, b) = create_unix_socketpair(
            UnixSockType::SeqPacket,
            cap::NamespaceId(0),
            test_ctx(77),
            cred,
        )
        .expect("seqpacket pair");

        send_unix_message(
            &a,
            None,
            payload(b"packet-one"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("send p1");
        send_unix_message(
            &a,
            None,
            payload(b"packet-two"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("send p2");

        // Partial read truncates packet 1 without merging packet 2.
        let s1 = begin_unix_recv(&b, 6, false, Some(0)).expect("recv p1");
        assert_eq!(s1.chunk().data.as_slice(), b"packet");
        assert!(s1.chunk().truncated);
        assert!(!s1.chunk().eor);
        commit_unix_recv(&b, s1);

        // Second read gets intact packet 2 with MSG_EOR.
        let s2 = begin_unix_recv(&b, 32, false, Some(0)).expect("recv p2");
        assert_eq!(s2.chunk().data.as_slice(), b"packet-two");
        assert!(!s2.chunk().truncated);
        assert!(s2.chunk().eor);
        commit_unix_recv(&b, s2);

        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn issue_908_abstract_bind_during_close_cannot_leak_name() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(908);
        let cred = test_cred(908, 1000, 1000);
        let create = || create_unix_socket(UnixSockType::Dgram, ns, test_ctx(908), cred).unwrap();
        let stale = create();
        let name = UnixAbstractName::from_slice(b"close-before-bind").unwrap();
        // Pause between registry removal and the transition to Closed.
        let mut pending = None;
        enqueue_unix_close(stale.id, &mut pending);
        assert_eq!(bind_unix_abstract(&stale, name), Err(SyscallError::EBADF));
        finish_unix_close(pending.take().unwrap(), &mut pending);
        let replacement = create();
        bind_unix_abstract(&replacement, name).unwrap();
        assert!(Arc::ptr_eq(
            &lookup_unix_by_abstract(ns, name).unwrap(),
            &replacement
        ));
        close_unix_socket(replacement.id);
    }

    #[test]
    fn issue_908_dgram_wakes_all_senders_and_unlinks_old_destinations() {
        use crate::wait_key::{PollWaitGuard, WaitKey};
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(908);
        let cred = test_cred(908, 1000, 1000);
        let create = || create_unix_socket(UnixSockType::Dgram, ns, test_ctx(908), cred).unwrap();
        let rx = create();
        rx.set_rcvbuf(UNIX_MIN_BUF_BYTES as u32);
        let senders: alloc::vec::Vec<_> = (0..17).map(|_| create()).collect();
        let guards: alloc::vec::Vec<_> = senders
            .iter()
            .map(|s| {
                connect_unix(s, &rx, cred, test_ctx(908)).unwrap();
                PollWaitGuard::try_acquire(&[WaitKey::UnixSocket(s.id)]).unwrap()
            })
            .collect();
        let fill = || {
            send_unix_message(
                &senders[0],
                None,
                payload(&[1; UNIX_MIN_BUF_BYTES]),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            )
            .unwrap();
            assert!(senders.iter().all(|s| !s.poll_readiness().writable));
            for guard in &guards {
                guard.prepare_scan();
            }
        };
        let assert_woken = || {
            for guard in &guards {
                assert!(guard.try_consume_wakeup_for_test());
            }
            assert!(senders.iter().all(|s| s.poll_readiness().writable));
        };
        fill();
        let staged = begin_unix_recv(&rx, 1, false, Some(0)).unwrap();
        assert!(!senders[0].poll_readiness().writable);
        commit_unix_recv(&rx, staged);
        assert_woken();
        fill();
        rx.set_rcvbuf(2 * UNIX_MIN_BUF_BYTES as u32);
        assert_woken();
        rx.set_rcvbuf(UNIX_MIN_BUF_BYTES as u32);
        for guard in &guards {
            guard.prepare_scan();
        }
        shutdown_unix(&rx, 0).unwrap();
        assert_woken();

        let other = create();
        let sender = &senders[0];
        connect_unix(sender, &other, cred, test_ctx(908)).unwrap();
        connect_unix(sender, &other, cred, test_ctx(908)).unwrap();
        assert_eq!(other.inner.lock().dgram_connected_peers.len(), 1);
        disconnect_unix_dgram(&senders[1]).unwrap();
        close_unix_socket(senders[2].id);
        assert_eq!(
            rx.inner.lock().dgram_connected_peers.len(),
            senders.len() - 3
        );
        for guard in &guards {
            guard.prepare_scan();
        }
        close_unix_socket(rx.id);
        assert!(rx.inner.lock().dgram_connected_peers.is_empty());
        for (i, guard) in guards.iter().enumerate() {
            assert_eq!(guard.try_consume_wakeup_for_test(), i >= 3);
        }
        connect_unix(sender, sender, cred, test_ctx(908)).unwrap();
        assert!(other.inner.lock().dgram_connected_peers.is_empty());
        disconnect_unix_dgram(sender).unwrap();
        assert!(sender.inner.lock().dgram_connected_peers.is_empty());
        for s in senders {
            close_unix_socket(s.id);
        }
        close_unix_socket(other.id);
    }

    #[test]
    fn issue_908_dgram_ring_drain_wakes_sender() {
        use crate::wait_key::{PollWaitGuard, WaitKey};
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (tx, rx) = create_unix_socketpair(
            UnixSockType::Dgram,
            cap::NamespaceId(908),
            test_ctx(908),
            test_cred(908, 1000, 1000),
        )
        .unwrap();
        let len = UNIX_MIN_BUF_BYTES - 4;
        rx.set_rcvbuf(UNIX_MIN_BUF_BYTES as u32);
        assert_eq!(
            send_unix_dgram_direct(&tx, len, Some(0), |_, dst| {
                dst.fill(1);
                Ok(())
            }),
            Ok(Some(len))
        );
        let guard = PollWaitGuard::try_acquire(&[WaitKey::UnixSocket(tx.id)]).unwrap();
        guard.prepare_scan();
        assert!(!tx.poll_readiness().writable);
        assert_eq!(
            recv_unix_dgram_fast(&rx, len, Some(0), |_, _| Ok(())),
            Ok(Some((len, false)))
        );
        assert!(guard.try_consume_wakeup_for_test());
        assert!(tx.poll_readiness().writable);
        close_unix_socket(tx.id);
        close_unix_socket(rx.id);
    }

    #[test]
    fn abstract_namespace_isolation_and_listen_accept() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let name = UnixAbstractName::from_slice(b"nilix-n4-1-abs").expect("abstract name");
        let s0 = create_unix_socket(
            UnixSockType::Stream,
            cap::NamespaceId(100),
            test_ctx(10),
            test_cred(10, 1000, 1000),
        )
        .expect("s0");
        let s1 = create_unix_socket(
            UnixSockType::Stream,
            cap::NamespaceId(101),
            test_ctx(11),
            test_cred(11, 1000, 1000),
        )
        .expect("s1");

        // Same abstract name in distinct network namespaces must coexist.
        bind_unix_abstract(&s0, name).expect("bind ns 100");
        bind_unix_abstract(&s1, name).expect("bind ns 101");
        // Duplicate bind in same namespace -> EADDRINUSE.
        let dup = create_unix_socket(
            UnixSockType::Stream,
            cap::NamespaceId(100),
            test_ctx(12),
            test_cred(12, 1000, 1000),
        )
        .expect("dup");
        assert_eq!(
            bind_unix_abstract(&dup, name),
            Err(SyscallError::EADDRINUSE)
        );
        close_unix_socket(dup.id);

        listen_unix(&s0, 4).expect("listen");
        let client = create_unix_socket(
            UnixSockType::Stream,
            cap::NamespaceId(100),
            test_ctx(13),
            test_cred(13, 1000, 1000),
        )
        .expect("client");
        let target = lookup_unix_by_abstract(cap::NamespaceId(100), name).expect("lookup");
        assert_eq!(target.id, s0.id);

        let c_cred = test_cred(13, 1000, 1000);
        connect_unix(&client, &target, c_cred, test_ctx(10)).expect("connect");
        assert!(s0.has_pending_accept());
        let accepted = s0.pop_pending_accept().expect("pop").expect("child");
        assert_eq!(accepted.peer_cred(), Some(c_cred));

        // Verify wire encoding of abstract address.
        let mut wire = [0u8; UNIX_PATH_MAX + 2];
        let wlen = s0.bound_addr().encode_wire(&mut wire);
        assert_eq!(wlen, 2 + 1 + b"nilix-n4-1-abs".len());
        assert_eq!(&wire[0..3], &[1, 0, 0]);
        assert_eq!(&wire[3..wlen], b"nilix-n4-1-abs");

        close_unix_socket(accepted.id);
        close_unix_socket(client.id);
        close_unix_socket(s0.id);
        close_unix_socket(s1.id);
        // Abstract bindings must auto-reclaim on close.
        assert!(lookup_unix_by_abstract(cap::NamespaceId(100), name).is_none());
        assert!(lookup_unix_by_abstract(cap::NamespaceId(101), name).is_none());
    }

    /// A descriptor that records where on the stack it is dropped.
    struct StackProbe(Arc<Mutex<alloc::vec::Vec<usize>>>);

    impl crate::process::FileOps for StackProbe {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            Err(())
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
        fn type_name(&self) -> &'static str {
            "StackProbe"
        }
    }

    impl Drop for StackProbe {
        fn drop(&mut self) {
            let here = 0u8;
            self.0
                .lock()
                .push(core::hint::black_box(&here) as *const u8 as usize);
        }
    }

    #[test]
    fn closing_a_deep_scm_rights_chain_uses_constant_stack() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = global_inflight_fd_count();
        let cred = test_cred(99, 0, 0);
        let file = |sock: &Arc<UnixSocketState>| {
            let file = crate::syscall::UnixSocketFile::new_detached_with_sock(
                sock.id,
                Arc::downgrade(sock),
            );
            FileDescriptor::try_new(file, HeapClass::SocketObject).expect("desc")
        };

        // Each socket is referenced only by a descriptor in the next one's queue, and
        // has a probe in its own. Few levels, as other tests share the heap budget.
        const DEPTH: usize = 16;
        let drops = Arc::new(Mutex::new(alloc::vec::Vec::new()));
        let mut ids = alloc::vec::Vec::new();
        let mut held: Option<(u64, FileDescriptor)> = None;
        for _ in 0..DEPTH {
            let (x, y) = create_unix_socketpair(
                UnixSockType::Dgram,
                cap::NamespaceId(0),
                test_ctx(99),
                cred,
            )
            .expect("pair");
            let (x_file, y_file) = (file(&x), file(&y));
            let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
            let probe = FileDescriptor::try_new(StackProbe(drops.clone()), HeapClass::SocketObject)
                .expect("probe");
            let probe = InFlightFd::try_new(probe, None, None).expect("inflight");
            assert!(rights.try_push(probe).is_ok());
            if let Some((id, descriptor)) = held.take() {
                let fd = InFlightFd::try_new(descriptor, None, Some(id)).expect("inflight");
                assert!(rights.try_push(fd).is_ok());
            }
            send_unix_message(&y, None, payload(b"x"), rights, cred, Some(0)).expect("send");
            drop(y_file);
            assert!(get_unix_socket(y.id).is_none());
            ids.push(x.id);
            held = Some((x.id, x_file));
        }
        assert_eq!(global_inflight_fd_count(), before + 2 * DEPTH - 1);
        assert!(drops.lock().is_empty());

        drop(held);
        assert_eq!(global_inflight_fd_count(), before);
        assert!(ids.iter().all(|&id| get_unix_socket(id).is_none()));
        let drops = drops.lock();
        assert_eq!(drops.len(), DEPTH);
        let used = drops.iter().max().unwrap() - drops.iter().min().unwrap();
        assert!(used < 512, "{DEPTH} levels took {used} bytes of stack");
    }

    #[test]
    fn scm_rights_close_drains_nested_socket_files_and_preserves_other_owners() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = global_inflight_fd_count();
        let cred = test_cred(99, 0, 0);
        let ns = cap::NamespaceId(0);
        let leaf = create_unix_socket(UnixSockType::Stream, ns, test_ctx(99), cred).unwrap();
        leaf.increment_refcount(); // one external owner
        let mut head = leaf.clone();
        let mut ids = [0u64; 32];
        for id in &mut ids {
            let (tx, rx) =
                create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(99), cred).unwrap();
            let file = crate::syscall::UnixSocketFile::new_detached_with_sock(
                head.id,
                Arc::downgrade(&head),
            );
            let desc = FileDescriptor::try_new(file, HeapClass::SocketObject).unwrap();
            let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
            assert!(rights
                .try_push(InFlightFd::try_new(desc, None, Some(head.id)).unwrap())
                .is_ok());
            send_unix_message(&tx, None, payload(b"x"), rights, cred, Some(0)).unwrap();
            close_unix_socket(tx.id);
            *id = rx.id;
            head = rx;
        }
        assert_eq!(global_inflight_fd_count(), before + ids.len());
        close_unix_socket(head.id);
        assert!(ids.iter().all(|&id| get_unix_socket(id).is_none()));
        assert_eq!(global_inflight_fd_count(), before);
        assert!(get_unix_socket(leaf.id).is_some());
        assert_eq!(leaf.decrement_refcount(), 0);
        close_unix_socket(leaf.id);
    }

    #[test]
    fn scm_rights_cycle_rejection_rollback_and_close_cleanup() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = global_inflight_fd_count();
        let cred = test_cred(99, 0, 0);
        let (a, b) = create_unix_socketpair(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(99),
            cred,
        )
        .expect("pair");

        // Self-cycle check: sending B's own unix_id into B must fail with ELOOP.
        let self_desc =
            FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::SocketObject)
                .expect("desc");
        let self_fd = InFlightFd::try_new(self_desc, None, Some(b.id)).expect("inflight");
        let mut self_rights = AdmittedVec::new(HeapClass::SocketPayload);
        assert!(self_rights.try_push(self_fd).is_ok());
        assert_eq!(
            send_unix_message(&a, None, payload(b"x"), self_rights, cred, Some(0)),
            Err(SyscallError::ELOOP)
        );
        assert_eq!(global_inflight_fd_count(), before);

        // Normal SCM_RIGHTS send + staged-receive cycle check + rollback capacity
        // preservation + close cleanup.
        let (c, d) = create_unix_socketpair(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(99),
            cred,
        )
        .expect("pair2");

        // Send C into B's rx_queue, then stage a receive of it on B: while staged,
        // sending B into C must STILL be rejected with ELOOP!
        let c_desc =
            FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::SocketObject)
                .expect("desc");
        let c_inflight = InFlightFd::try_new(c_desc, None, Some(c.id)).expect("inflight");
        let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
        assert!(rights.try_push(c_inflight).is_ok());
        send_unix_message(&a, None, payload(b"fd"), rights, cred, Some(0)).expect("send rights");
        assert_eq!(global_inflight_fd_count(), before + 1);

        let staged = begin_unix_recv(&b, 16, false, Some(0)).expect("stage");
        assert_eq!(staged.chunk().rights.len(), 1);

        let b_desc =
            FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::SocketObject)
                .expect("desc");
        let b_inflight = InFlightFd::try_new(b_desc, None, Some(b.id)).expect("inflight");
        let mut rev_rights = AdmittedVec::new(HeapClass::SocketPayload);
        assert!(rev_rights.try_push(b_inflight).is_ok());
        assert_eq!(
            send_unix_message(&d, None, payload(b"cyc"), rev_rights, cred, Some(0)),
            Err(SyscallError::ELOOP)
        );

        // Concurrent sends while staged MUST reserve capacity so rollback never drops.
        send_unix_message(
            &a,
            None,
            payload(b"second"),
            AdmittedVec::new(HeapClass::SocketPayload),
            cred,
            Some(0),
        )
        .expect("concurrent send during staged recv");

        rollback_unix_recv(&b, staged);
        assert_eq!(global_inflight_fd_count(), before + 1);

        // Verify rolled-back message is still at the front intact.
        let again = begin_unix_recv(&b, 16, false, Some(0)).expect("re-recv");
        assert_eq!(again.chunk().data.as_slice(), b"fd");
        assert_eq!(again.chunk().rights.len(), 1);
        rollback_unix_recv(&b, again);

        // Closing B without draining must release all in-flight FDs with zero leak.
        close_unix_socket(a.id);
        close_unix_socket(b.id);
        close_unix_socket(c.id);
        close_unix_socket(d.id);
        assert_eq!(global_inflight_fd_count(), before);
    }

    #[test]
    fn connected_dgram_rejects_third_party_and_accept_queue_cycle() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cred = test_cred(101, 1000, 1000);
        let ns = cap::NamespaceId(200);

        // Connected SOCK_DGRAM receiver must reject third-party sender with EPERM.
        let receiver =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(101), cred).expect("recv");
        let allowed =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(102), cred).expect("allowed");
        let intruder =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(103), cred).expect("intruder");

        connect_unix(&receiver, &allowed, cred, test_ctx(102)).expect("connect recv->allowed");
        assert_eq!(
            send_unix_message(
                &intruder,
                Some(receiver.clone()),
                payload(b"no"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            send_unix_message(
                &allowed,
                Some(receiver.clone()),
                payload(b"ok"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(2)
        );
        close_unix_socket(receiver.id);
        close_unix_socket(allowed.id);
        close_unix_socket(intruder.id);

        // Listener accept_queue edge must be visible to check_rights_acyclic:
        // listener -> pending child -> (sending listener into child must ELOOP).
        let name = UnixAbstractName::from_slice(b"nilix-n4-1-acc-cyc").expect("name");
        let listener =
            create_unix_socket(UnixSockType::Stream, ns, test_ctx(104), cred).expect("listener");
        bind_unix_abstract(&listener, name).expect("bind");
        listen_unix(&listener, 4).expect("listen");
        let client =
            create_unix_socket(UnixSockType::Stream, ns, test_ctx(105), cred).expect("client");
        connect_unix(&client, &listener, cred, test_ctx(104)).expect("connect");

        // Sending listener's unix_id over client -> pending server child creates
        // cycle: child.rx_queue -> listener -> listener.accept_queue -> child.
        let l_desc =
            FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::SocketObject)
                .expect("desc");
        let l_inflight = InFlightFd::try_new(l_desc, None, Some(listener.id)).expect("inflight");
        let mut l_rights = AdmittedVec::new(HeapClass::SocketPayload);
        assert!(l_rights.try_push(l_inflight).is_ok());
        assert_eq!(
            send_unix_message(&client, None, payload(b"loop"), l_rights, cred, Some(0)),
            Err(SyscallError::ELOOP)
        );

        close_unix_socket(client.id);
        close_unix_socket(listener.id);
    }

    #[test]
    fn unix_socket_fionread_stream_dgram_and_listener() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(8842);
        let cred = test_cred(1000, 1000, 1000);
        let (sa, sb) =
            create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(201), cred).expect("pair");
        assert_eq!(sa.fionread_bytes(), Ok(0));
        assert_eq!(
            send_unix_message(
                &sb,
                None,
                payload(b"stream123"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(9)
        );
        assert_eq!(sa.fionread_bytes(), Ok(9));
        // Tier-1 `send_unix_stream_direct_non_yielding` must immediately return
        // `Ok(None)` on `tx_busy` contention without yielding.
        let (fsa, fsb) =
            create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(206), cred).expect("fast");
        let init_sent = send_unix_stream_direct_non_yielding(&fsb, 4, cred, |off, dst| {
            dst.copy_from_slice(&b"ping"[off..off + dst.len()]);
            Ok(())
        })
        .expect("init fast stream send");
        assert_eq!(init_sent, Some(4));
        let stream_ring = fsa.ring.get().expect("stream ring allocated");
        stream_ring.tx.tx_busy.store(true, Ordering::SeqCst);
        let busy_res = send_unix_stream_direct_non_yielding(&fsb, 4, cred, |off, dst| {
            dst.copy_from_slice(&b"pong"[off..off + dst.len()]);
            Ok(())
        });
        stream_ring.tx.tx_busy.store(false, Ordering::SeqCst);
        assert_eq!(busy_res, Ok(None));
        close_unix_socket(fsa.id);
        close_unix_socket(fsb.id);
        close_unix_socket(sa.id);
        close_unix_socket(sb.id);

        let (da, db) =
            create_unix_socketpair(UnixSockType::Dgram, ns, test_ctx(202), cred).expect("dgram");
        assert_eq!(da.fionread_bytes(), Ok(0));
        assert_eq!(
            send_unix_message(
                &db,
                None,
                payload(b"abc"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(3)
        );
        assert_eq!(
            send_unix_message(
                &db,
                None,
                payload(b"123456"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(6)
        );
        // Datagram FIONREAD reports the length of the NEXT datagram, not total sum,
        // and preserves the front record length while a staged receive is in-flight
        // prior to commit or rollback (e.g., during SCM_RIGHTS FD reservation).
        assert_eq!(da.fionread_bytes(), Ok(3));
        let staged = begin_unix_recv(&da, 64, false, Some(0)).expect("stage dgram 1");
        assert_eq!(da.fionread_bytes(), Ok(3));
        rollback_unix_recv(&da, staged);
        assert_eq!(da.fionread_bytes(), Ok(3));
        let staged2 = begin_unix_recv(&da, 64, false, Some(0)).expect("stage dgram 1 again");
        assert_eq!(da.fionread_bytes(), Ok(3));
        commit_unix_recv(&da, staged2);
        assert_eq!(da.fionread_bytes(), Ok(6));
        close_unix_socket(da.id);
        close_unix_socket(db.id);

        // Ring-backed `SOCK_DGRAM` socketpair via `send_unix_dgram_direct` (rx_queue stays empty).
        let (rda, rdb) =
            create_unix_socketpair(UnixSockType::Dgram, ns, test_ctx(204), cred).expect("rdgram");
        assert_eq!(rda.fionread_bytes(), Ok(0));
        let sent1 = send_unix_dgram_direct(&rdb, 5, Some(0), |off, dst| {
            dst.copy_from_slice(&b"hello"[off..off + dst.len()]);
            Ok(())
        })
        .expect("direct dgram 1");
        assert_eq!(sent1, Some(5));
        // Enabling `SO_PASSCRED` sets `FAST_SLOW_PATH` without draining `ring`;
        // `FIONREAD` must still report the 5-byte ring-backed datagram.
        rda.set_passcred(true);
        assert!(rda.inner.lock().rx_queue.is_empty());
        assert_eq!(rda.fionread_bytes(), Ok(5));
        assert_eq!(rda.try_fionread_bytes_nonblocking(), Some(Ok(5)));
        // When `rx_busy` is held by another reader, the Tier-1 non-yielding
        // helper must return `None` (triggering fallback without `cond_resched()`).
        let dgram_ring = rda.ring.get().expect("dgram ring allocated");
        dgram_ring.rx.rx_busy.store(true, Ordering::SeqCst);
        assert_eq!(rda.try_fionread_bytes_nonblocking(), None);
        dgram_ring.rx.rx_busy.store(false, Ordering::SeqCst);
        rda.set_passcred(false);

        let sent2 = send_unix_dgram_direct(&rdb, 9, Some(0), |off, dst| {
            dst.copy_from_slice(&b"123456789"[off..off + dst.len()]);
            Ok(())
        })
        .expect("direct dgram 2");
        assert_eq!(sent2, Some(9));
        assert!(rda.inner.lock().rx_queue.is_empty());
        assert_eq!(rda.fionread_bytes(), Ok(5));
        let mut rbuf = [0u8; 16];
        let recvd1 = recv_unix_dgram_fast(&rda, rbuf.len(), Some(0), |off, src| {
            rbuf[off..off + src.len()].copy_from_slice(src);
            Ok(())
        })
        .expect("recv direct 1");
        assert_eq!(recvd1, Some((5, false)));
        assert_eq!(rda.fionread_bytes(), Ok(9));
        close_unix_socket(rda.id);
        close_unix_socket(rdb.id);

        // `SOCK_SEQPACKET` FIONREAD sums all queued unread payload bytes (Linux `unix_inq_len`).
        let (qa, qb) = create_unix_socketpair(UnixSockType::SeqPacket, ns, test_ctx(205), cred)
            .expect("seqpacket");
        assert_eq!(qa.fionread_bytes(), Ok(0));
        assert_eq!(
            send_unix_message(
                &qb,
                None,
                payload(b"abc"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(3)
        );
        assert_eq!(
            send_unix_message(
                &qb,
                None,
                payload(b"123456"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(6)
        );
        assert_eq!(qa.fionread_bytes(), Ok(9));
        close_unix_socket(qa.id);
        close_unix_socket(qb.id);

        // Coherent `UnixRingStorage::len()` handles wrapping indices and never
        // drops to 0 on a continuously saturated full ring.
        let ring = Arc::new(UnixRingStorage::try_new(64).expect("ring"));
        ring.rx.head.store(usize::MAX - 10, Ordering::Release);
        ring.tx.tail.store(5, Ordering::Release);
        assert_eq!(ring.len(), 16);

        ring.rx.head.store(0, Ordering::Release);
        ring.tx.tail.store(64, Ordering::Release);
        let done = Arc::new(AtomicBool::new(false));
        let ring_rw = Arc::clone(&ring);
        let done_rw = Arc::clone(&done);
        extern crate std;
        let worker = std::thread::spawn(move || {
            let mut h = 0usize;
            let mut t = 64usize;
            while !done_rw.load(Ordering::Relaxed) {
                // Consume 1 byte then immediately refill 1 byte: occupancy stays in [63, 64].
                h = h.wrapping_add(1);
                ring_rw.rx.head.store(h, Ordering::SeqCst);
                t = t.wrapping_add(1);
                ring_rw.tx.tail.store(t, Ordering::SeqCst);
            }
        });
        for _ in 0..50_000 {
            let n = ring.len();
            assert!(
                (63..=64).contains(&n),
                "saturated full ring reported incoherent length {n}"
            );
        }
        done.store(true, Ordering::Relaxed);
        worker.join().expect("ring stress thread");

        let listener =
            create_unix_socket(UnixSockType::Stream, ns, test_ctx(203), cred).expect("listener");
        let name = UnixAbstractName::from_slice(b"nilix-fionread-listen").expect("name");
        bind_unix_abstract(&listener, name).expect("bind");
        listen_unix(&listener, 4).expect("listen");
        assert_eq!(listener.fionread_bytes(), Err(SyscallError::EINVAL));
        close_unix_socket(listener.id);
    }

    #[test]
    fn seqpacket_and_dgram_orig_len_for_msg_trunc() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _rights = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(9912);
        let cred = UnixPeerCred {
            host_tgid: 42,
            host_uid: Some(0),
            host_gid: Some(0),
        };
        let (qa, qb) = create_unix_socketpair(UnixSockType::SeqPacket, ns, test_ctx(991), cred)
            .expect("seqpacket pair");
        assert_eq!(
            send_unix_message(
                &qb,
                None,
                payload(b"0123456789abcdef"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(16)
        );
        // Zero-length MSG_PEEK (used with MSG_TRUNC by runc to query packet size).
        let peeked = begin_unix_recv(&qa, 0, true, Some(0)).expect("zero peek");
        assert_eq!(peeked.chunk().data.len(), 0);
        assert_eq!(peeked.chunk().orig_len, 16);
        assert!(peeked.chunk().truncated);
        commit_unix_recv(&qa, peeked);

        // Partial consuming recv preserves full `orig_len` and sets `truncated`.
        let partial = begin_unix_recv(&qa, 4, false, Some(0)).expect("partial recv");
        assert_eq!(partial.chunk().data.as_slice(), b"0123");
        assert_eq!(partial.chunk().orig_len, 16);
        assert!(partial.chunk().truncated);
        commit_unix_recv(&qa, partial);

        close_unix_socket(qa.id);
        close_unix_socket(qb.id);
    }

    #[test]
    fn batch11a_connect_rollback_fast_peer_close_busy_and_rollback_after_close() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId::new(11101);
        let cred = UnixPeerCred {
            host_tgid: 77,
            host_uid: Some(1000),
            host_gid: Some(1000),
        };
        let listener =
            create_unix_socket(UnixSockType::Stream, ns, test_ctx(1101), cred).expect("listener");
        let name = UnixAbstractName::from_slice(b"batch11a_listen").expect("name");
        bind_unix_abstract(&listener, name).expect("bind");
        listen_unix(&listener, 1).expect("listen backlog 1");

        // Fill backlog slot 1 with client1.
        let c1 = create_unix_socket(UnixSockType::Stream, ns, test_ctx(1102), cred).expect("c1");
        connect_unix(&c1, &listener, cred, test_ctx(1101)).expect("c1 connect fills backlog");

        // P1-3: client2 hits full backlog (EAGAIN) -> rollback must NOT poison `c2.fast_peer`.
        let c2 = create_unix_socket(UnixSockType::Stream, ns, test_ctx(1103), cred).expect("c2");
        assert_eq!(
            connect_unix(&c2, &listener, cred, test_ctx(1101)),
            Err(SyscallError::EAGAIN)
        );

        // Drain slot 1 via accept, then retry c2 -> must connect and stream via fast path!
        let s1 = listener
            .pop_pending_accept()
            .expect("accept s1 ok")
            .expect("s1 present");
        connect_unix(&c2, &listener, cred, test_ctx(1101)).expect("c2 retry connect");
        let s2 = listener
            .pop_pending_accept()
            .expect("accept s2 ok")
            .expect("s2 present");

        let mut wrote = false;
        let send_res = send_unix_stream_direct_inner(&c2, 5, cred, Some(0), false, |off, dst| {
            let src = &b"hello"[off..off + dst.len()];
            dst.copy_from_slice(src);
            wrote = true;
            Ok(())
        });
        assert_eq!(send_res, Ok(Some(5)));
        assert!(wrote);

        // P0-2: close_unix_socket must NOT busy-spin if `tx_busy` is set (simulating
        // an in-flight fast-path usercopy blocked in userfaultfd).
        let s2_ring = s2.ring.get().expect("s2 ring initialized by fast write");
        s2_ring.tx.tx_busy.store(true, Ordering::SeqCst);
        close_unix_socket(s2.id);
        s2_ring.tx.tx_busy.store(false, Ordering::SeqCst);

        // P0-4: rollback_unix_recv after close_unix_socket must not panic/deadlock
        // or re-queue messages into a closed socket.
        assert_eq!(
            send_unix_message(
                &c1,
                None,
                payload(b"staged"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                Some(0),
            ),
            Ok(6)
        );
        let staged = begin_unix_recv(&s1, 6, false, Some(0)).expect("stage recv");
        close_unix_socket(s1.id);
        rollback_unix_recv(&s1, staged);
        assert!(s1.inner.lock().rx_queue.is_empty());

        close_unix_socket(c1.id);
        close_unix_socket(c2.id);
        close_unix_socket(listener.id);
    }

    #[test]
    fn unix_per_uid_socket_and_inflight_fd_quotas_isolate_tenants() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1) In-flight SCM_RIGHTS quota: unprivileged UID 1000 caps at
        //    UNIX_MAX_INFLIGHT_FDS_PER_UID (1024), returning ETOOMANYREFS while
        //    other UIDs (1001 and root UID 0) continue to succeed unimpeded.
        let mut guards_1000 = alloc::vec::Vec::with_capacity(UNIX_MAX_INFLIGHT_FDS_PER_UID);
        for _ in 0..UNIX_MAX_INFLIGHT_FDS_PER_UID {
            guards_1000.push(InFlightQuotaGuard::try_acquire(1000).expect("uid 1000 within cap"));
        }
        assert_eq!(
            InFlightQuotaGuard::try_acquire(1000).err(),
            Some(SyscallError::ETOOMANYREFS)
        );
        let guard_1001 = InFlightQuotaGuard::try_acquire(1001)
            .expect("other unprivileged UID must not be starved");
        let guard_root = InFlightQuotaGuard::try_acquire(0).expect("root UID must not be starved");
        drop(guards_1000);
        drop(guard_1001);
        drop(guard_root);
        // After dropping all guards, UID 1000 recovers and its map entry is cleaned up.
        assert_eq!(
            UNIX_INFLIGHT_FD_LEDGER.owner_used(OwnerKey::EffectiveHostUid(1000)),
            0
        );
        let recovered = InFlightQuotaGuard::try_acquire(1000).expect("uid 1000 recovered");
        drop(recovered);

        // 2) Socket quota boundary contract: per-UID share + root reserve.
        assert_eq!(
            UnixSocketTable::check_socket_quota(
                UNIX_MAX_SOCKETS_PER_UID,
                UNIX_MAX_SOCKETS_PER_UID,
                1000,
                1
            ),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            UnixSocketTable::check_socket_quota(UNIX_MAX_SOCKETS_PER_UID, 0, 1001, 1),
            Ok(())
        );
        assert_eq!(
            UnixSocketTable::check_socket_quota(
                UNIX_MAX_SOCKETS - UNIX_ROOT_RESERVE_SOCKETS,
                0,
                1001,
                1
            ),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            UnixSocketTable::check_socket_quota(
                UNIX_MAX_SOCKETS - UNIX_ROOT_RESERVE_SOCKETS,
                0,
                0,
                1
            ),
            Ok(())
        );

        // 3) End-to-end socket accounting: create_unix_socket, create_unix_socketpair,
        //    and connect_unix (child socket charged to connecting client's host_uid,
        //    NOT root listener) maintain exact per-UID counts and clean up on close.
        let ns = cap::NamespaceId::new(9801);
        let root_cred = UnixPeerCred {
            host_tgid: 1,
            host_uid: Some(0),
            host_gid: Some(0),
        };
        let tenant_cred = UnixPeerCred {
            host_tgid: 2000,
            host_uid: Some(2000),
            host_gid: Some(2000),
        };
        let listener =
            create_unix_socket(UnixSockType::Stream, ns, test_ctx(1), root_cred).expect("listener");
        let name = UnixAbstractName::from_slice(b"quota-test-listener").unwrap();
        bind_unix_abstract(&listener, name).expect("bind");
        listen_unix(&listener, 8).expect("listen");

        let client = create_unix_socket(UnixSockType::Stream, ns, test_ctx(2000), tenant_cred)
            .expect("client");
        let (p0, p1) =
            create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(2000), tenant_cred)
                .expect("pair");
        assert_eq!(
            UNIX_SOCKET_LEDGER.owner_used(OwnerKey::EffectiveHostUid(2000)),
            3
        );

        connect_unix(&client, &listener, tenant_cred, test_ctx(1)).expect("connect");
        // Connecting to root listener creates child socket charged to client UID 2000.
        assert_eq!(
            UNIX_SOCKET_LEDGER.owner_used(OwnerKey::EffectiveHostUid(2000)),
            4
        );
        let accepted = listener
            .pop_pending_accept()
            .expect("pop ok")
            .expect("child present");
        close_unix_socket(accepted.id);
        close_unix_socket(client.id);
        close_unix_socket(p0.id);
        close_unix_socket(p1.id);
        close_unix_socket(listener.id);
        assert_eq!(
            UNIX_SOCKET_LEDGER.owner_used(OwnerKey::EffectiveHostUid(2000)),
            0
        );

        // 4) Nested user_ns root (host UID 0 with `in_initial_user_ns == false`)
        //    must be tracked against per-UID caps and excluded from root reserves.
        let nested_root = ResourcePrincipal::effective_host_uid(0, false);
        let nested_sock = create_unix_socket_for_principal(
            UnixSockType::Stream,
            ns,
            test_ctx(1),
            root_cred,
            nested_root,
        )
        .expect("nested user_ns root socket");
        let (np0, np1) = create_unix_socketpair_for_principal(
            UnixSockType::Stream,
            ns,
            test_ctx(1),
            root_cred,
            nested_root,
        )
        .expect("nested user_ns root socketpair");
        assert_eq!(
            UNIX_SOCKET_LEDGER.owner_used(OwnerKey::EffectiveHostUid(0)),
            3,
            "nested user_ns root sockets must charge EffectiveHostUid(0) rather than bypassing per-UID cap"
        );
        let nested_inflight =
            InFlightQuotaGuard::try_acquire_principal(nested_root).expect("nested inflight");
        assert_eq!(
            UNIX_INFLIGHT_FD_LEDGER.owner_used(OwnerKey::EffectiveHostUid(0)),
            1,
            "nested user_ns root SCM_RIGHTS FD must charge EffectiveHostUid(0)"
        );
        assert_eq!(
            ResourceLedger::check_policy_only(
                (UNIX_MAX_SOCKETS - UNIX_ROOT_RESERVE_SOCKETS) as u64,
                0,
                nested_root,
                1,
                UNIX_SOCKET_POLICY,
            ),
            Err(LedgerError::RootReserveProtected)
        );
        assert_eq!(
            ResourceLedger::check_policy_only(
                (UNIX_MAX_INFLIGHT_FDS - UNIX_ROOT_RESERVE_INFLIGHT_FDS) as u64,
                0,
                nested_root,
                1,
                UNIX_INFLIGHT_POLICY,
            ),
            Err(LedgerError::RootReserveProtected)
        );
        drop(nested_inflight);
        close_unix_socket(np0.id);
        close_unix_socket(np1.id);
        close_unix_socket(nested_sock.id);
        assert_eq!(
            UNIX_SOCKET_LEDGER.owner_used(OwnerKey::EffectiveHostUid(0)),
            0
        );
        assert_eq!(
            UNIX_INFLIGHT_FD_LEDGER.owner_used(OwnerKey::EffectiveHostUid(0)),
            0
        );
    }

    /// Regression test for PR #546: `bind_unix_pathname` must reject an already-
    /// closed/unregistered socket with `EBADF` without inserting an orphan
    /// `FsSocketBinding` or leaking `SocketInodePin`.
    #[test]
    fn bind_unix_pathname_rejects_closed_socket_without_retaining_pin() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let cred = UnixPeerCred {
            host_tgid: 54601,
            host_uid: Some(1000),
            host_gid: Some(1000),
        };
        let sock = create_unix_socket(
            UnixSockType::Stream,
            cap::NamespaceId(0),
            test_ctx(54601),
            cred,
        )
        .expect("create unix socket");
        let sock_id = sock.id;
        // Close removes the socket from `UNIX_TABLE.sockets` while our `Arc`
        // models a racing `bind()` caller that still holds the handle.
        close_unix_socket(sock_id);

        let key = FsSocketKey {
            dev: 0x5460_0001,
            ino: 0x5460_0002,
        };
        let path = UnixPathBuf::from_slice(b"/tmp/pr546-closed-bind.sock").expect("path");
        let pin: SocketInodePin = Arc::new(());
        let weak_pin = Arc::downgrade(&pin);

        assert_eq!(
            bind_unix_pathname(&sock, key, path, &pin),
            Err(SyscallError::EBADF),
            "binding a closed/unregistered unix socket must fail with EBADF"
        );
        drop(pin);
        assert!(
            weak_pin.upgrade().is_none(),
            "rejected bind_unix_pathname must not retain SocketInodePin"
        );
        assert!(
            lookup_unix_by_fs_key(key).is_none(),
            "rejected bind_unix_pathname must not publish an orphan FsSocketBinding"
        );
    }

    #[test]
    fn audit_449_scm_rights_cycle_check_o_v_plus_e_fast_skip_and_wrap() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before_inflight = global_inflight_fd_count();
        let ns = cap::NamespaceId::new(44_913);
        let cred = test_cred(449, 0, 0);

        struct SocketCleanup(alloc::vec::Vec<u64>);
        impl SocketCleanup {
            fn new() -> Self {
                Self(alloc::vec::Vec::new())
            }
            fn track(&mut self, id: u64) {
                self.0.push(id);
            }
            fn drain_now(&mut self) {
                for id in self.0.drain(..) {
                    close_unix_socket(id);
                }
            }
        }
        impl Drop for SocketCleanup {
            fn drop(&mut self) {
                self.drain_now();
            }
        }
        let mut cleanup = SocketCleanup::new();

        // 1. Fast-skip: single socket with empty rx_queue/accept_queue/staged_unix_ids
        //    must skip the DFS completely (0 pops, walk_gen untouched), while still
        //    catching a direct self-cycle (`seed == target`).
        let s_empty =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(449), cred).expect("s_empty");
        cleanup.track(s_empty.id);
        let s_target =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(449), cred).expect("s_target");
        cleanup.track(s_target.id);
        {
            let mut scratch = SCM_RIGHTS_GRAPH_LOCK.lock();
            let gen_before = scratch.walk_gen;
            let skips_before = scratch.fast_skip_count;
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, s_target.id, &[s_empty.id]),
                Ok(())
            );
            assert_eq!(scratch.last_dfs_pops, 0);
            assert_eq!(scratch.fast_skip_count, skips_before + 1);
            assert_eq!(
                scratch.walk_gen, gen_before,
                "single-seed empty socket fast-skip must not advance walk_gen"
            );

            // Direct self-cycle must STILL be rejected even with empty queues.
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, s_empty.id, &[s_empty.id]),
                Err(SyscallError::ELOOP)
            );

            // Multi-seed duplicates of empty sockets also fast-skip the DFS loop.
            let skips_before2 = scratch.fast_skip_count;
            assert_eq!(
                check_rights_acyclic_seeds(
                    &mut scratch,
                    s_target.id,
                    &[s_empty.id, s_empty.id, s_empty.id]
                ),
                Ok(())
            );
            assert_eq!(scratch.last_dfs_pops, 0);
            assert_eq!(scratch.fast_skip_count, skips_before2 + 1);
        }
        cleanup.drain_now();
        drop(s_empty);
        drop(s_target);

        // 2. O(V+E) diamond DAG traversal: every node in a multi-path diamond
        //    chain is visited at most once via `rights_dfs_gen`, and a cycle to
        //    `target` at the tail is rejected with ELOOP.
        //    Keep LAYERS bounded (12 layers = 24 vertices, 2^11 = 2,048 paths)
        //    so peak `HeapClass::SocketObject` usage leaves headroom for
        //    parallel hosted tests sharing the 256 KiB class ceiling.
        const LAYERS: usize = 12;
        let mut nodes: alloc::vec::Vec<Arc<UnixSocketState>> =
            alloc::vec::Vec::with_capacity(LAYERS * 2);
        for _ in 0..(LAYERS * 2) {
            let sock =
                create_unix_socket(UnixSockType::Dgram, ns, test_ctx(449), cred).expect("dag node");
            cleanup.track(sock.id);
            nodes.push(sock);
        }
        let make_inflight = |uid: u64| {
            let desc =
                FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::SocketObject)
                    .expect("desc");
            InFlightFd::try_new(desc, None, Some(uid)).expect("inflight")
        };
        // Connect each layer i -> layer i+1 as a complete 2x2 bipartite diamond
        // (exponential paths = 2^11 = 2,048, but only 24 vertices).
        for l in 0..(LAYERS - 1) {
            let a = &nodes[l * 2];
            let b = &nodes[l * 2 + 1];
            let c_id = nodes[(l + 1) * 2].id;
            let d_id = nodes[(l + 1) * 2 + 1].id;
            for src in [a, b] {
                let mut rights = AdmittedVec::new(HeapClass::SocketPayload);
                assert!(rights.try_push(make_inflight(c_id)).is_ok());
                assert!(rights.try_push(make_inflight(d_id)).is_ok());
                let msg = UnixMessage {
                    data: payload(b"e"),
                    offset: 0,
                    sender_addr: UnixBoundAddr::Unbound,
                    sender_cred: cred,
                    rights,
                };
                assert!(src.inner.lock().rx_queue.try_push_back(msg).is_ok());
            }
        }
        let head_id = nodes[0].id;
        let tail_id = nodes[LAYERS * 2 - 1].id;
        let unrelated =
            create_unix_socket(UnixSockType::Dgram, ns, test_ctx(449), cred).expect("unrelated");
        cleanup.track(unrelated.id);
        {
            let mut scratch = SCM_RIGHTS_GRAPH_LOCK.lock();
            // Acyclic walk across 2^11 diamond paths visits each reachable node
            // at most once (<= 2*LAYERS pops, O(V+E))!
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, unrelated.id, &[head_id]),
                Ok(())
            );
            assert!(
                scratch.last_dfs_pops <= LAYERS * 2,
                "diamond DAG must visit each vertex at most once, got {} pops",
                scratch.last_dfs_pops
            );
            // Sending `head` into `tail` closes a cycle and must fail with ELOOP.
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, tail_id, &[head_id]),
                Err(SyscallError::ELOOP)
            );

            // 3. `walk_gen == u64::MAX` wraparound cleanly resets live stamps and
            //    still detects the cycle.
            let saved_gen = scratch.walk_gen;
            scratch.walk_gen = u64::MAX;
            nodes[0].rights_dfs_gen.store(u64::MAX, Ordering::Relaxed);
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, tail_id, &[head_id]),
                Err(SyscallError::ELOOP)
            );
            assert_eq!(scratch.walk_gen, 1);
            assert_eq!(
                check_rights_acyclic_seeds(&mut scratch, unrelated.id, &[head_id]),
                Ok(())
            );
            scratch.walk_gen = saved_gen.max(2);
        }

        cleanup.drain_now();
        drop(nodes);
        drop(unrelated);
        assert_eq!(global_inflight_fd_count(), before_inflight);
    }

    #[test]
    fn audit_449_unix_wait_deadline_does_not_restart_on_spurious_wakes() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Unit contract of `UnixWaitDeadline`:
        let nb = UnixWaitDeadline::from_timeout_ns(Some(0));
        assert!(nb.is_nonblock());
        assert!(!nb.is_timed_out());
        assert_eq!(nb.remaining_ns(), Err(SyscallError::EAGAIN));
        assert_eq!(nb.remaining_timeout_ns(), Ok(Some(0)));

        let inf = UnixWaitDeadline::from_timeout_ns(None);
        assert!(!inf.is_nonblock());
        assert!(!inf.is_timed_out());
        assert_eq!(inf.remaining_ns(), Ok(None));

        // 2. End-to-end test across `begin_unix_recv`, `recv_unix_stream_fast`,
        //    `send_unix_message`, and `send_unix_stream_direct`: install a test
        //    `SocketWaitHooks` that returns spurious `WaitOutcome::Woken` while
        //    advancing simulated kernel time by 2 ms per call and recording every
        //    `timeout_ns` argument. With a 10 ms timeout, each loop MUST pass
        //    strictly decreasing `remaining_ns` and exit with `EAGAIN` in 5 calls
        //    instead of restarting the relative timeout!
        struct SpuriousWakeHooks {
            calls: core::sync::atomic::AtomicUsize,
            last_timeout_ns: AtomicU64,
            saw_strict_decrease: AtomicBool,
        }
        impl net::SocketWaitHooks for SpuriousWakeHooks {
            fn wait(&self, _queue: &net::WaitQueue, _timeout_ns: Option<u64>) -> net::WaitOutcome {
                net::WaitOutcome::Woken
            }
            fn wait_since(
                &self,
                _queue: &net::WaitQueue,
                _expected_epoch: u64,
                timeout_ns: Option<u64>,
            ) -> net::WaitOutcome {
                let prev = self
                    .last_timeout_ns
                    .swap(timeout_ns.unwrap_or(u64::MAX), Ordering::SeqCst);
                let cur = timeout_ns.unwrap_or(u64::MAX);
                if prev != 0 && cur < prev {
                    self.saw_strict_decrease.store(true, Ordering::SeqCst);
                }
                // lint-fetch-add: allow (hosted test invocation counter)
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n > 50 {
                    // Safety valve in case regression ever broke deadline expiry.
                    return net::WaitOutcome::TimedOut;
                }
                crate::time::on_timer_tick_delta(2);
                net::WaitOutcome::Woken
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

        static HOOKS: SpuriousWakeHooks = SpuriousWakeHooks {
            calls: core::sync::atomic::AtomicUsize::new(0),
            last_timeout_ns: AtomicU64::new(0),
            saw_strict_decrease: AtomicBool::new(false),
        };

        let _hooks_guard = net::install_socket_wait_hooks_for_test(&HOOKS);
        let ns = cap::NamespaceId::new(44_906);
        let cred = test_cred(449, 0, 0);
        let (a, b) =
            create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(449), cred).expect("pair");
        let timeout_10ms = Some(10_000_000u64);

        // (a) `begin_unix_recv` on empty socket with repeated spurious Woken.
        HOOKS.calls.store(0, Ordering::SeqCst);
        HOOKS.last_timeout_ns.store(0, Ordering::SeqCst);
        HOOKS.saw_strict_decrease.store(false, Ordering::SeqCst);
        assert!(matches!(
            begin_unix_recv(&b, 64, false, timeout_10ms),
            Err(SyscallError::EAGAIN)
        ));
        assert!(
            HOOKS.calls.load(Ordering::SeqCst) >= 2 && HOOKS.calls.load(Ordering::SeqCst) < 50,
            "begin_unix_recv must expire on single absolute deadline, calls={}",
            HOOKS.calls.load(Ordering::SeqCst)
        );
        assert!(
            HOOKS.saw_strict_decrease.load(Ordering::SeqCst),
            "begin_unix_recv must pass strictly decreasing remaining_ns"
        );

        // (b) `recv_unix_stream_fast` on empty socket with repeated spurious Woken.
        HOOKS.calls.store(0, Ordering::SeqCst);
        HOOKS.last_timeout_ns.store(0, Ordering::SeqCst);
        HOOKS.saw_strict_decrease.store(false, Ordering::SeqCst);
        let fast_res = recv_unix_stream_fast(&b, 64, timeout_10ms, |_, _| Ok(()));
        assert_eq!(fast_res, Err(SyscallError::EAGAIN));
        assert!(HOOKS.calls.load(Ordering::SeqCst) >= 2 && HOOKS.calls.load(Ordering::SeqCst) < 50);
        assert!(HOOKS.saw_strict_decrease.load(Ordering::SeqCst));

        // (c) `send_unix_stream_direct` and `send_unix_message` on a full peer buffer.
        b.set_rcvbuf(UNIX_MIN_BUF_BYTES as u32);
        let fill = alloc::vec![0xABu8; UNIX_MIN_BUF_BYTES];
        assert_eq!(
            send_unix_stream_direct(&a, fill.len(), cred, Some(0), |off, dst| {
                dst.copy_from_slice(&fill[off..off + dst.len()]);
                Ok(())
            }),
            Ok(Some(fill.len()))
        );

        HOOKS.calls.store(0, Ordering::SeqCst);
        HOOKS.last_timeout_ns.store(0, Ordering::SeqCst);
        HOOKS.saw_strict_decrease.store(false, Ordering::SeqCst);
        assert_eq!(
            send_unix_stream_direct(&a, 16, cred, timeout_10ms, |_, dst| {
                dst.fill(1);
                Ok(())
            }),
            Err(SyscallError::EAGAIN)
        );
        assert!(HOOKS.calls.load(Ordering::SeqCst) >= 2 && HOOKS.calls.load(Ordering::SeqCst) < 50);
        assert!(HOOKS.saw_strict_decrease.load(Ordering::SeqCst));

        HOOKS.calls.store(0, Ordering::SeqCst);
        HOOKS.last_timeout_ns.store(0, Ordering::SeqCst);
        HOOKS.saw_strict_decrease.store(false, Ordering::SeqCst);
        assert_eq!(
            send_unix_message(
                &a,
                None,
                payload(b"blocked-send"),
                AdmittedVec::new(HeapClass::SocketPayload),
                cred,
                timeout_10ms,
            ),
            Err(SyscallError::EAGAIN)
        );
        assert!(HOOKS.calls.load(Ordering::SeqCst) >= 2 && HOOKS.calls.load(Ordering::SeqCst) < 50);
        assert!(HOOKS.saw_strict_decrease.load(Ordering::SeqCst));

        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn audit_449_unix_expired_deadline_still_attempts_one_nonblocking_step() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _serial = RIGHTS_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId::new(44_907);
        let cred = test_cred(449, 1000, 1000);

        // Already-expired finite deadline (`nonblock == false`, `now >= deadline_ns`).
        let expired = UnixWaitDeadline {
            nonblock: false,
            deadline_ns: Some(crate::time::monotonic_ns()),
        };
        assert!(!expired.is_nonblock());
        assert!(expired.is_timed_out());
        assert_eq!(expired.remaining_ns(), Err(SyscallError::EAGAIN));

        for sock_type in [UnixSockType::Stream, UnixSockType::Dgram] {
            let (a, b) = create_unix_socketpair(sock_type, ns, test_ctx(449), cred)
                .expect("unix socketpair");

            // 1. Ready send buffer with an already-expired deadline must perform
            //    one non-blocking attempt and succeed instead of returning EAGAIN.
            assert_eq!(
                send_unix_message_with_deadline(
                    &a,
                    None,
                    payload(b"ready-data"),
                    AdmittedVec::new(HeapClass::SocketPayload),
                    cred,
                    expired,
                ),
                Ok(10)
            );

            // 2. Ready receive queue with an already-expired deadline must perform
            //    one non-blocking attempt and deliver the queued bytes.
            let staged = begin_unix_recv_with_deadline(&b, 64, false, expired)
                .expect("expired deadline must still read queued data");
            assert_eq!(staged.chunk().data.as_slice(), b"ready-data");
            commit_unix_recv(&b, staged);

            // 3. Empty receive queue with an already-expired deadline must return
            //    EAGAIN without blocking.
            assert!(matches!(
                begin_unix_recv_with_deadline(&b, 64, false, expired),
                Err(SyscallError::EAGAIN)
            ));

            // 4. Full receive buffer with an already-expired deadline must return
            //    EAGAIN without blocking.
            b.set_rcvbuf(UNIX_MIN_BUF_BYTES as u32);
            let fill = alloc::vec![0x55u8; UNIX_MIN_BUF_BYTES];
            assert_eq!(
                send_unix_message_with_deadline(
                    &a,
                    None,
                    payload(&fill),
                    AdmittedVec::new(HeapClass::SocketPayload),
                    cred,
                    expired,
                ),
                Ok(fill.len())
            );
            assert_eq!(
                send_unix_message_with_deadline(
                    &a,
                    None,
                    payload(b"overflow"),
                    AdmittedVec::new(HeapClass::SocketPayload),
                    cred,
                    expired,
                ),
                Err(SyscallError::EAGAIN)
            );

            close_unix_socket(a.id);
            close_unix_socket(b.id);
        }
    }
}
