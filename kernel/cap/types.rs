//! Core capability types for Zero-OS.
//!
//! Provides CapId encoding, rights/flags bitmasks, capability objects, and
//! table entry metadata. Generation counters are encoded in the high 32 bits
//! of CapId to defend against use-after-free on slot reuse.
//!
//! # Design Rationale
//!
//! 1. **Generation Counter**: Prevents use-after-free when CapId slots are reused.
//!    Each time a capability is revoked, the generation counter increments,
//!    invalidating any stale CapId references.
//!
//! 2. **Rights Model**: Capabilities carry explicit rights that can only be
//!    reduced (never expanded) during delegation.
//!
//! 3. **Flags**: Control fork/exec behavior (CLOEXEC, CLOFORK) for secure
//!    process inheritance semantics.

extern crate alloc;

use alloc::boxed::Box;
use alloc::sync::Arc;
use core::any::Any;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

// ============================================================================
// Local Type Definitions (to avoid cyclic dependency with kernel_core)
// ============================================================================

/// Process identifier type (matches kernel_core::ProcessId)
pub type ProcessId = usize;

/// File operations trait (matches kernel_core::FileOps)
///
/// This is a local definition to avoid cyclic dependency with kernel_core.
/// The trait must be implemented identically in kernel_core for interop.
pub trait FileOps: Send + Sync {
    /// Clone this file descriptor (for fork)
    fn clone_box(&self) -> Box<dyn FileOps>;

    /// Get Any reference for downcasting
    fn as_any(&self) -> &dyn Any;

    /// Get type name (for debugging)
    fn type_name(&self) -> &'static str;
}

impl fmt::Debug for dyn FileOps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FileOps({})", self.type_name())
    }
}

// ============================================================================
// Namespace Identifier
// ============================================================================

/// Namespace identifier (mount/ipc/net/user/pid/etc.)
///
/// Used to reference isolated namespaces for containerization support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct NamespaceId(pub u64);

impl NamespaceId {
    /// Create a new namespace identifier.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Get the raw u64 value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

// ============================================================================
// Capability Identifier
// ============================================================================

/// Capability identifier: high 48 bits = generation, low 16 bits = slot index.
///
/// # Encoding (R29-4 FIX: Extended from 32-bit to 48-bit generation)
///
/// ```text
/// 63              16 15              0
/// +------------------+----------------+
/// |    Generation    |     Index      |
/// |     (48 bits)    |   (16 bits)    |
/// +------------------+----------------+
/// ```
///
/// - **Index**: Slot in per-process CapTable (max 65536 = MAX_CAP_SLOTS)
/// - **Generation**: Incremented on revocation, prevents use-after-free
///
/// With 48-bit generation (~281 trillion allocations before exhaustion),
/// this provides sufficient headroom for long-running systems.
///
/// # Invalid CapId
///
/// A CapId with value 0 (index=0, generation=0) is considered invalid.
/// Valid generations start from 1.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CapId(pub u64);

impl CapId {
    /// Sentinel invalid capability (generation=0 is never used for valid caps).
    pub const INVALID: CapId = CapId(0);

    /// Construct from (index, generation) parts with extended generation.
    ///
    /// # Arguments
    /// * `index` - Slot index (16 bits, max 65535)
    /// * `generation` - Generation counter (48 bits, will be masked)
    ///
    /// # Safety Note
    ///
    /// Caller must ensure generation >= 1 for valid capabilities.
    #[inline]
    pub const fn from_parts(index: u16, generation: u64) -> Self {
        // Mask generation to 48 bits and combine with 16-bit index
        let gen_masked = generation & 0x0000_FFFF_FFFF_FFFF;
        Self((gen_masked << 16) | (index as u64))
    }

    /// Legacy constructor for 32-bit generation (backward compatibility).
    /// Deprecated: Use from_parts with u64 generation instead.
    #[inline]
    pub const fn from_parts_u32(index: u32, generation: u32) -> Self {
        Self::from_parts(index as u16, generation as u64)
    }

    /// Extract slot index (low 16 bits).
    #[inline]
    pub const fn index(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }

    /// Extract generation counter (high 48 bits).
    #[inline]
    pub const fn generation(self) -> u64 {
        self.0 >> 16
    }

    /// Get raw u64 backing value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Check if this CapId is valid (non-zero generation).
    #[inline]
    pub const fn is_valid(self) -> bool {
        // Generation 0 is reserved for INVALID
        self.generation() > 0
    }
}

impl fmt::Debug for CapId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CapId(gen={}, idx={})", self.generation(), self.index())
    }
}

impl fmt::Display for CapId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.generation(), self.index())
    }
}

// ============================================================================
// Capability Rights
// ============================================================================

bitflags::bitflags! {
    /// Capability rights mask.
    ///
    /// Rights control what operations a capability holder can perform
    /// on the referenced object. Rights can only be reduced during
    /// delegation (monotonic restriction).
    ///
    /// # Standard Rights
    ///
    /// - `READ`: Read data from the object
    /// - `WRITE`: Write data to the object
    /// - `EXEC`: Execute/map as executable
    /// - `IOCTL`: Perform device control operations
    /// - `ADMIN`: Administrative operations (e.g., chmod, chown)
    ///
    /// # Memory Rights
    ///
    /// - `MAP`: mmap the object
    /// - `MAP_EXEC`: mmap with PROT_EXEC (requires EXEC too)
    ///
    /// # Network Rights
    ///
    /// - `BIND`: Bind socket to address
    /// - `CONNECT`: Connect to remote address
    /// - `LISTEN`: Listen for connections
    /// - `ACCEPT`: Accept connections
    ///
    /// # Process Rights
    ///
    /// - `SIGNAL`: Send signals to the process
    /// - `WAIT`: Wait for process termination
    /// - `PTRACE`: Debug/trace the process
    ///
    /// # Special Rights
    ///
    /// - `BYPASS_DAC`: Bypass discretionary access control (root only)
    /// - `BYPASS_MAC`: Bypass mandatory access control (root only)
    #[derive(Default, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct CapRights: u64 {
        // Generic rights (bits 0-4)
        const READ        = 1 << 0;
        const WRITE       = 1 << 1;
        const EXEC        = 1 << 2;
        const IOCTL       = 1 << 3;
        const ADMIN       = 1 << 4;

        // Memory rights (bits 5-6)
        const MAP         = 1 << 5;
        const MAP_EXEC    = 1 << 6;

        // Network rights (bits 7-10, 14)
        const BIND        = 1 << 7;
        const CONNECT     = 1 << 8;
        const LISTEN      = 1 << 9;
        const ACCEPT      = 1 << 10;
        /// Bind to privileged ports (< 1024). Equivalent to Linux CAP_NET_BIND_SERVICE.
        /// This is an ambient authority checked via has_rights(), not per-socket.
        const NET_BIND_SERVICE = 1 << 14;

        // Process rights (bits 11-13)
        const SIGNAL      = 1 << 11;
        const WAIT        = 1 << 12;
        const PTRACE      = 1 << 13;

        // Special rights (bits 30-31)
        const BYPASS_DAC  = 1 << 30;
        const BYPASS_MAC  = 1 << 31;

        // Audit/logging rights (bits 40-41)
        /// Permission to read/export audit logs via audit::snapshot()
        const AUDIT_READ  = 1 << 40;
        /// Permission to configure audit subsystem (e.g., set HMAC keys)
        const AUDIT_WRITE = 1 << 41;

        // Observability rights (bits 42-43)
        /// Permission to read trace counters, tracepoint listings, watchdog status
        const TRACE_READ  = 1 << 42;
        /// Reserved observability bit retained for capability-ABI
        /// stability.
        ///
        /// policy: KCOV is currently host-root-only.  There is no
        /// production mint or delegation path for this bit, and the KCOV
        /// syscall gate intentionally does not treat it as authority.  A
        /// future identity-bound issuance design may consume the bit only
        /// after the authority and revocation protocol has been reviewed.
        const KCOV        = 1 << 43;

        // Convenience combinations
        const RW          = Self::READ.bits() | Self::WRITE.bits();
        const RWX         = Self::RW.bits() | Self::EXEC.bits();
        const ALL_SOCKET  = Self::BIND.bits() | Self::CONNECT.bits() | Self::LISTEN.bits() | Self::ACCEPT.bits();
        const ALL_PROCESS = Self::SIGNAL.bits() | Self::WAIT.bits() | Self::PTRACE.bits();
    }
}

impl CapRights {
    /// Check if self contains all `required` rights.
    #[inline]
    pub fn allows(self, required: CapRights) -> bool {
        self.contains(required)
    }

    /// Restrict rights by masking (AND operation).
    ///
    /// Returns a new CapRights that is the intersection of self and mask.
    /// Used for delegation: `delegated_rights = original_rights.restrict(mask)`
    #[inline]
    pub fn restrict(self, mask: CapRights) -> CapRights {
        self & mask
    }
}

impl fmt::Debug for CapRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Show as hex with flag names
        write!(f, "CapRights({:#x})", self.bits())
    }
}

// ============================================================================
// Capability Flags
// ============================================================================

bitflags::bitflags! {
    /// Per-capability metadata flags controlling fork/exec behavior.
    ///
    /// These flags determine how capabilities are inherited across
    /// fork() and exec() system calls.
    ///
    /// # Default Behavior
    ///
    /// - **Fork**: Capabilities are inherited (copied to child) by default.
    ///   Set `CLOFORK` to prevent inheritance.
    /// - **Exec**: Capabilities are inherited by default.
    ///   Set `CLOEXEC` to revoke on exec.
    #[derive(Default, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct CapFlags: u32 {
        /// Close on exec (like FD_CLOEXEC).
        ///
        /// Capability is revoked when the process calls exec().
        /// Default: capability survives exec.
        const CLOEXEC = 1 << 0;

        /// Do NOT inherit on fork.
        ///
        /// When set, capability is NOT copied to child process after fork().
        /// Default (flag absent): capability IS copied to child.
        ///
        /// # Naming Rationale
        ///
        /// The name "CLOFORK" follows CLOEXEC convention: "close on fork".
        /// This is the opposite of typical UNIX fd behavior where fds
        /// are always inherited unless CLOEXEC is set.
        const CLOFORK = 1 << 1;

        /// Path-only capability (like O_PATH).
        ///
        /// Capability can only be used for path operations,
        /// not for read/write. Useful for directory traversal.
        const O_PATH  = 1 << 2;

        /// Capability cannot be delegated.
        ///
        /// Holder cannot transfer this capability to other processes.
        const NOXFER  = 1 << 3;
    }
}

impl fmt::Debug for CapFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CapFlags({:#x})", self.bits())
    }
}

// ============================================================================
// Capability Object Types
// ============================================================================

/// IPC endpoint identifier (from ipc crate).
pub type EndpointId = u64;

/// Pipe end identifier for capability tracking (U.S2-SLICE-3).
///
/// PLAIN DATA by design (CRITICAL-5): the capability entry must never hold the
/// `Arc<ipc::Pipe>` itself — a CapObject-held Arc would make `revoke()` a
/// potential last-drop of the pipe (close/wake side effects) under whatever
/// lock the revoker holds, and would double-close against `PipeHandle::Drop`.
/// The REAL object handle lives in the fd's `PipeHandle`; this struct carries
/// only identification data, so dropping a revoked slot is side-effect-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pipe {
    /// Pipe identifier (matches `ipc::pipe::PipeId`).
    pub pipe_id: u64,
    /// Which end of the pipe this capability covers.
    pub end_type: PipeEndType,
}

/// Which end of a pipe a `CapObject::Pipe` capability covers (U.S2-SLICE-3).
///
/// Local to the cap crate (cap cannot depend on ipc — dependency direction);
/// `ipc::pipe::PipeEndType` maps 1:1 onto this at the allocation site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeEndType {
    /// Read end (capability carries CapRights::READ).
    Read,
    /// Write end (capability carries CapRights::WRITE).
    Write,
}

/// Regular-file identifier for capability tracking (U.S2-SLICE-3B, RESERVED).
///
/// Same plain-data rationale as [`Pipe`] (CRITICAL-5): identification data
/// only, never an `Arc<Inode>`. No allocation site exists yet — sys_open/
/// sys_openat wire this in SLICE-3B; the variant lands now so the enum shape
/// (and every exhaustive match) is settled in one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegularFile {
    /// Inode number within the owning filesystem.
    pub inode_id: u64,
    /// Filesystem identifier for cross-mount disambiguation.
    pub fs_id: u64,
}

/// Objects referenced by capabilities.
///
/// Each variant represents a different kernel object type that can be
/// protected by capability-based access control.
#[derive(Clone)]
pub enum CapObject {
    /// VFS/fd-backed objects (wraps FileOps for fd_table interop).
    ///
    /// Includes regular files, pipes, sockets, device files, etc.
    /// NOTE: no in-tree construction site today; fd-backed caps use the
    /// plain-data variants (`Socket`, `Pipe`, `RegularFile`) instead, so
    /// slot teardown never runs a `dyn FileOps` Drop under a cap lock.
    File(Arc<dyn FileOps>),

    /// IPC endpoint (message queue endpoint from ipc subsystem).
    Endpoint(EndpointId),

    /// Network socket identity. Plain data keeps capability allocation and
    /// teardown free of a second uncharged Arc allocation.
    Socket(Socket),

    /// AF_UNIX local domain socket identity (plain data, disjoint from
    /// IPv4/IPv6 `CapObject::Socket` so IDs can never alias across domains).
    UnixSocket(Socket),

    /// AF_NETLINK kernel-userspace control socket identity (plain data, disjoint
    /// from `Socket` and `UnixSocket`).
    NetlinkSocket(Socket),

    /// AF_PACKET or AF_INET SOCK_RAW socket identity (plain data, disjoint from
    /// TCP/UDP `Socket`, `UnixSocket`, and `NetlinkSocket`).
    PacketSocket(Socket),

    /// epoll instance identity (plain data, NO Arc).
    Epoll(u64),

    /// Eventfd instance identity (plain data, NO Arc).
    EventFd(u64),

    /// Timerfd instance identity (plain data, NO Arc).
    TimerFd(u64),

    /// Signalfd instance identity (plain data, NO Arc).
    SignalFd(u64),

    /// Pidfd instance identity (plain data, NO Arc).
    PidFd(u64),

    /// Anonymous pipe end (U.S2-SLICE-3: plain data, NO Arc — see [`Pipe`]).
    Pipe(Pipe),

    /// Regular file (U.S2-SLICE-3B RESERVED: plain data, NO Arc).
    RegularFile(RegularFile),

    /// Shared memory region handle.
    Shm(Arc<Shm>),

    /// Timer handle (for timerfd-like functionality).
    Timer(Arc<Timer>),

    /// Process handle (for process control operations).
    Process(ProcessId),

    /// Governing user namespace of a namespace handle. Namespace ID spaces
    /// are per-kind: store the owner user namespace ID, never a raw PID,
    /// mount, network, or IPC namespace number here.
    Namespace(NamespaceId),
}

impl CapObject {
    /// U.S2-SLICE-3: does this capability's lifecycle ride the fd lifecycle?
    ///
    /// fd-BACKED caps are allocated at an fd-install site (sys_socket/
    /// sys_accept → `Socket`, sys_pipe/sys_pipe2 → `Pipe`, SLICE-3B open →
    /// `RegularFile`) with `refcount == number of fds carrying the CapId`;
    /// the generic funnel (`decrement_fd_cap`) revokes at refcount→0. Fork
    /// reconciliation may therefore rewrite/revoke them from the child's fd
    /// histogram (see `reconcile_refcounts_after_fork`).
    ///
    /// NON-fd-backed caps (Endpoint/Process/Namespace/Shm/Timer) have no fd
    /// tied to them; their refcount is NOT an fd count and fork reconcile
    /// must leave them VERBATIM (BV-3 scoping). `File(Arc<dyn FileOps>)` is
    /// deliberately NOT fd-backed here: it has no construction site, and
    /// revoking one from reconcile would drop a `dyn FileOps` under the
    /// parent Process lock (R154-3 inversion class) — excluded fail-safe.
    #[inline]
    pub fn is_fd_backed(&self) -> bool {
        matches!(
            self,
            CapObject::Socket(_)
                | CapObject::UnixSocket(_)
                | CapObject::NetlinkSocket(_)
                | CapObject::PacketSocket(_)
                | CapObject::Epoll(_)
                | CapObject::EventFd(_)
                | CapObject::TimerFd(_)
                | CapObject::SignalFd(_)
                | CapObject::PidFd(_)
                | CapObject::Pipe(_)
                | CapObject::RegularFile(_)
        )
    }
}

impl fmt::Debug for CapObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CapObject::File(fo) => write!(f, "File({})", fo.type_name()),
            CapObject::Endpoint(id) => write!(f, "Endpoint({})", id),
            CapObject::Socket(_) => write!(f, "Socket"),
            CapObject::UnixSocket(s) => {
                write!(f, "UnixSocket(id={}, ns={})", s.socket_id, s.net_ns_id)
            }
            CapObject::NetlinkSocket(s) => {
                write!(f, "NetlinkSocket(id={}, ns={})", s.socket_id, s.net_ns_id)
            }
            CapObject::PacketSocket(s) => {
                write!(f, "PacketSocket(id={}, ns={})", s.socket_id, s.net_ns_id)
            }
            CapObject::Epoll(id) => write!(f, "Epoll(id={})", id),
            CapObject::EventFd(id) => write!(f, "EventFd(id={})", id),
            CapObject::TimerFd(id) => write!(f, "TimerFd(id={})", id),
            CapObject::SignalFd(id) => write!(f, "SignalFd(id={})", id),
            CapObject::PidFd(id) => write!(f, "PidFd(id={})", id),
            CapObject::Pipe(p) => write!(f, "Pipe(id={}, {:?})", p.pipe_id, p.end_type),
            CapObject::RegularFile(rf) => {
                write!(f, "RegularFile(ino={}, fs={})", rf.inode_id, rf.fs_id)
            }
            CapObject::Shm(_) => write!(f, "Shm"),
            CapObject::Timer(_) => write!(f, "Timer"),
            CapObject::Process(pid) => write!(f, "Process({})", pid),
            CapObject::Namespace(ns) => write!(f, "Namespace({})", ns.raw()),
        }
    }
}

// ============================================================================
// Capability Entry
// ============================================================================

/// Capability table entry pairing object, rights, and flags.
///
/// This is the internal representation stored in per-process CapTables.
///
/// # U.S2-SLICE-2: Refcounting
///
/// CapEntry now includes a refcount to support multiple FDs sharing the same
/// CapId (via dup/dup2/fork). The refcount starts at 1 on allocate, increments
/// on dup/fork, and decrements on close. Revocation happens only when refcount
/// reaches 0, fixing the SLICE-1 dup'd socket gap.
#[derive(Debug)]
pub struct CapEntry {
    /// The kernel object this capability references.
    pub object: CapObject,

    /// Rights held by this capability.
    pub rights: CapRights,

    /// Behavioral flags (CLOEXEC, CLOFORK, etc.).
    pub flags: CapFlags,

    /// U.S2-SLICE-2: Reference count for shared ownership (dup/fork).
    /// Starts at 1 on allocate, incremented on dup/fork, decremented on close.
    /// Revocation happens only at refcount→0.
    /// pub(crate) to allow lib.rs to construct CapEntry in Clone/lookup.
    pub(crate) refcount: AtomicUsize,
}

impl CapEntry {
    /// Create a new capability entry with empty flags.
    #[inline]
    pub fn new(object: CapObject, rights: CapRights) -> Self {
        Self {
            object,
            rights,
            flags: CapFlags::empty(),
            refcount: AtomicUsize::new(1),
        }
    }

    /// Create a new capability entry with explicit flags.
    #[inline]
    pub fn with_flags(object: CapObject, rights: CapRights, flags: CapFlags) -> Self {
        Self {
            object,
            rights,
            flags,
            refcount: AtomicUsize::new(1),
        }
    }

    /// U.S2-SLICE-2: Increment reference count (dup/fork).
    ///
    /// Rejects zombie resurrection (`refcount == 0`) and `usize` overflow in
    /// both debug and release builds so a dying or saturated capability slot
    /// can never be resurrected or wrapped.
    #[inline]
    pub fn increment_refcount(&self) -> Result<(), CapError> {
        let result = self
            .refcount
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
                if c == 0 {
                    None
                } else {
                    c.checked_add(1)
                }
            });
        match result {
            Ok(_) => Ok(()),
            Err(0) => Err(CapError::InvalidCapId),
            Err(_) => Err(CapError::OutOfMemory),
        }
    }

    /// U.S2-SLICE-2: Decrement reference count (close).
    /// Returns true if refcount reached 0 (should revoke).
    ///
    /// Zero is terminal.  A duplicate close is rejected without wrapping the
    /// counter or aborting the kernel; the debug assertion keeps the lifetime
    /// bug visible during development while release builds remain fail-safe.
    #[inline]
    pub fn decrement_refcount(&self) -> bool {
        let prev = self
            .refcount
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
                c.checked_sub(1).or(Some(0))
            })
            .unwrap_or(0);
        debug_assert!(prev > 0, "CapEntry refcount underflow: double decrement");

        prev == 1
    }

    /// U.S2-SLICE-2: Get current refcount (for debugging/auditing).
    #[inline]
    pub fn refcount(&self) -> usize {
        self.refcount.load(Ordering::SeqCst)
    }

    /// Check if this capability should be inherited across exec().
    #[inline]
    pub fn inherits_on_exec(&self) -> bool {
        !self.flags.contains(CapFlags::CLOEXEC)
    }

    /// Check if this capability should be inherited across fork().
    #[inline]
    pub fn inherits_on_fork(&self) -> bool {
        !self.flags.contains(CapFlags::CLOFORK)
    }

    /// Check if this capability allows the given rights.
    #[inline]
    pub fn allows(&self, required: CapRights) -> bool {
        self.rights.allows(required)
    }
}

// ============================================================================
// Placeholder Object Handles
// ============================================================================

/// Socket capability handle referencing a socket_table() entry by ID.
///
/// This struct links the capability system to the network socket table.
/// The socket_id corresponds to the `SocketState.id` field in `socket_table()`.
///
/// # R75-1 Enhancement: Network Namespace Isolation
///
/// The `net_ns_id` field identifies which network namespace this socket
/// belongs to. Socket operations validate that the calling process's
/// network namespace matches the socket's namespace, providing true
/// network isolation for containerized workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Socket {
    /// Global socket identifier managed by socket_table()
    pub socket_id: u64,
    /// Network namespace identifier for this socket
    pub net_ns_id: u64,
}

impl Socket {
    /// Create a socket capability handle for a specific socket ID and namespace.
    ///
    /// # Arguments
    ///
    /// * `socket_id` - Global socket identifier from socket_table()
    /// * `net_ns_id` - Network namespace ID (from NetNamespace.id().raw())
    #[inline]
    pub fn new(socket_id: u64, net_ns_id: u64) -> Self {
        Self {
            socket_id,
            net_ns_id,
        }
    }

    /// Create a placeholder socket (socket_id = 0, net_ns_id = 0, invalid).
    /// Used for legacy compatibility; new code should use `new()`.
    #[inline]
    pub fn placeholder() -> Self {
        Self {
            socket_id: 0,
            net_ns_id: 0,
        }
    }
}

/// Placeholder shared memory handle.
#[derive(Debug, Clone)]
pub struct Shm {
    /// Virtual address of the shared mapping.
    pub vaddr: u64,
    /// Size in bytes.
    pub size: usize,
    // Will contain: physical frames, permissions, etc.
}

impl Shm {
    /// Create a placeholder shared memory region.
    pub fn placeholder() -> Self {
        Self { vaddr: 0, size: 0 }
    }
}

/// Placeholder timer handle (for timerfd-like functionality).
#[derive(Debug, Clone)]
pub struct Timer {
    /// Timer ID.
    pub id: u64,
    // Will contain: interval, expiration, callback, etc.
}

impl Timer {
    /// Create a placeholder timer.
    pub fn placeholder() -> Self {
        Self { id: 0 }
    }
}

// ============================================================================
// Error Types
// ============================================================================

/// Capability-related errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapError {
    /// Invalid capability ID (generation mismatch or never existed).
    InvalidCapId,

    /// Capability lacks required rights for the operation.
    InsufficientRights,

    /// Capability table is full, cannot allocate new slot.
    TableFull,

    /// No current process context (called from kernel thread).
    NoCurrentProcess,

    /// Capability cannot be delegated (NOXFER flag set).
    DelegationDenied,

    /// Invalid operation for this object type.
    InvalidOperation,

    /// Generation counter exhausted after 2^32 allocations.
    /// This is a fatal condition - the capability table can no longer be used safely.
    GenerationExhausted,

    /// Heap allocation failed while GROWING the table (distinct from TableFull,
    /// the MAX_CAP_SLOTS hard ceiling). Maps to ENOMEM. Lets `allocate` grow both `slots`
    /// and `free` FALLIBLY before mutating, so the `free.capacity() >= slots.len()` invariant
    /// holds and `apply_cloexec`/`revoke`'s `free.push` can never reallocate (panic) — which
    /// in exec ran PAST the point-of-no-return.
    OutOfMemory,
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CapError::InvalidCapId => write!(f, "invalid capability ID"),
            CapError::InsufficientRights => write!(f, "insufficient capability rights"),
            CapError::TableFull => write!(f, "capability table full"),
            CapError::NoCurrentProcess => write!(f, "no current process context"),
            CapError::DelegationDenied => write!(f, "capability delegation denied"),
            CapError::InvalidOperation => write!(f, "invalid operation for object type"),
            CapError::GenerationExhausted => write!(f, "capability generation counter exhausted"),
            CapError::OutOfMemory => write!(f, "out of memory growing capability table"),
        }
    }
}
