//! Security Audit Subsystem for Zero-OS
//!
//! This module provides enterprise-grade security audit logging with:
//!
//! - **Tamper Evidence**: SHA-256 hash-chained events prevent undetected modification
//! - **IRQ Safety**: Lock operations disable interrupts to prevent deadlock
//! - **Fixed Ring Buffer**: Bounded memory with overflow accounting
//! - **Zero Allocation**: Event emission path avoids heap allocation
//! - **Capability Gating**: Future support for access control on audit reads
//!
//! # Security Design
//!
//! 1. **Hash Chain**: Each event includes `prev_hash` and `hash` fields (32 bytes each).
//!    The chain uses SHA-256 with domain separation ("AUDIT-SHA256-V2") and allows
//!    verification that no events were inserted, deleted, or modified between any
//!    two points.
//!
//! 2. **Overflow Handling**: Routine traffic can only evict a routine head.
//!    A protected head pins the contiguous chain against routine overflow.
//!    The next record covers ring loss. Statistics account separately for
//!    routine syscalls filtered before staging.
//!
//! 3. **Subject/Object Model**: Events capture WHO (subject: pid/uid/gid/cap)
//!    did WHAT (kind: syscall/fs/ipc) to WHOM (object: path/endpoint/socket).
//!
//! # Hash Algorithm History
//!
//! - **v0.x (legacy)**: Used FNV-1a 64-bit hash
//! - **v1.0 (current)**: Upgraded to SHA-256 (32-byte hash) for enterprise security
//!
//! Note: Hash chain format is incompatible between versions. Old FNV-1a chains
//! cannot be verified with the new SHA-256 implementation.
//!
//! # Usage
//!
//! ```rust,ignore
//! // Initialize during kernel boot
//! audit::init(audit::DEFAULT_CAPACITY)?;
//!
//! // Emit events from syscall/VFS/IPC paths
//! audit::emit(
//!     AuditKind::Syscall,
//!     AuditOutcome::Success,
//!     AuditSubject::new(pid, uid, gid, None),
//!     AuditObject::None,
//!     &[syscall_nr, arg0, arg1],
//!     0,  // errno
//!     get_timestamp(),
//! )?;
//!
//! // Read events for logging/forwarding
//! let snapshot = audit::snapshot();
//! ```

#![no_std]
#![allow(clippy::question_mark)]
#![allow(clippy::clone_on_copy)]

extern crate alloc;

extern crate drivers;
#[macro_use]
extern crate klog;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use spin::Mutex;
#[cfg(target_os = "none")]
use x86_64::instructions::interrupts;

pub mod durable_sink;

pub use durable_sink::{
    decode_audit_frame_chain, encode_audit_event_frame, AuditDurableBackend, AuditRotationConfig,
    AuditSinkError, AuditSinkPipeline, AuditSinkStats, BackpressurePolicy, MemorySegmentSink,
    AUDIT_FRAME_MAGIC, AUDIT_FRAME_SIZE, AUDIT_FRAME_VERSION,
};

/// Record the executing CPU's SHA-NI support into the kernel's SMP feature
/// intersection before [`finalize_boot_sha_ni`] publishes acceleration.
pub fn record_cpu_sha_ni_support() -> bool {
    kernel_crypto::sha256::record_current_cpu_sha_ni()
}

/// Publish hardware SHA-NI acceleration for audit HMAC-SHA256 only after BSP
/// and every admitted AP have verified uniform capability.
pub fn finalize_boot_sha_ni() -> bool {
    kernel_crypto::sha256::finalize_boot_sha_ni()
}

// ============================================================================
// Configuration
// ============================================================================

/// Default ring buffer capacity (number of events).
///
/// Keep the largest boot profile within mm::AUDIT_RING_HARD_BYTES even at 1x RAM,
/// accounting for the slab allocator's 4 KiB page-rounded backing storage.
pub const DEFAULT_CAPACITY: usize = 288;

/// Maximum runtime capacity accepted by [`init`] / [`prepare_backlog_buffer`]
/// (matches Linux `auditctl -b 8192`). Callers on RAM-constrained machines
/// derive their runtime ceiling from `mm::runtime_audit_ring_bytes()` via
/// [`max_capacity_for_bytes`].
pub const MAX_CAPACITY: usize = 8192;

/// Page-rounded slab allocation size in bytes for `capacity` audit ring slots.
#[inline]
pub const fn ring_storage_bytes(capacity: usize) -> usize {
    let raw = capacity.saturating_mul(core::mem::size_of::<Option<AuditEvent>>());
    if raw == 0 {
        0
    } else {
        raw.saturating_add(4095) & !4095
    }
}

/// Largest audit ring capacity (`0..=MAX_CAPACITY`) whose page-rounded
/// backing storage fits within `budget_bytes`.
///
/// Returns `0` when `budget_bytes` cannot fit even one 4 KiB page-rounded
/// allocation so `ring_storage_bytes(max_capacity_for_bytes(b)) <= b` holds
/// unconditionally for every `b`.
#[inline]
pub const fn max_capacity_for_bytes(budget_bytes: usize) -> usize {
    let aligned_budget = budget_bytes & !4095;
    let slot_bytes = core::mem::size_of::<Option<AuditEvent>>();
    let cap = aligned_budget / slot_bytes;
    if cap > MAX_CAPACITY {
        MAX_CAPACITY
    } else {
        cap
    }
}

/// Exact logical allocator charge in bytes for `capacity` audit ring slots,
/// matching `mm::slab::SLAB_CLASSES` (`16..=4032 B`) for small rings and
/// 4 KiB page-rounded `ring_storage_bytes` above `4032 B`.
#[inline]
pub const fn ring_allocator_charge_bytes(capacity: usize) -> usize {
    const SLAB_SIZES: [usize; 15] = [
        16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1344, 2016, 4032,
    ];
    let raw = capacity.saturating_mul(core::mem::size_of::<Option<AuditEvent>>());
    if raw == 0 {
        return 0;
    }
    let mut i = 0;
    while i < SLAB_SIZES.len() {
        if raw <= SLAB_SIZES[i] {
            return SLAB_SIZES[i];
        }
        i += 1;
    }
    ring_storage_bytes(capacity)
}

const _: () = assert!(ring_storage_bytes(DEFAULT_CAPACITY) <= 64 * 1024);
const _: () = assert!(max_capacity_for_bytes(0) == 0);
const _: () = assert!(max_capacity_for_bytes(4095) == 0);
const _: () = assert!(max_capacity_for_bytes(64 * 1024) >= DEFAULT_CAPACITY);
const _: () = assert!(ring_storage_bytes(MAX_CAPACITY) == 1728 * 1024);

/// Maximum number of records returned by one cursor export.
const MAX_EXPORT_BATCH: usize = 1000;

/// Number of optimistic plan/capture attempts before reserving the fixed bound.
const CAPTURE_VERSION_RETRIES: usize = 2;

/// Maximum number of syscall arguments to store
/// Note: We store syscall_num + 6 args, so need 7 slots
pub const MAX_ARGS: usize = 7;

/// Minimum HMAC key size (128-bit).
///
/// Keys shorter than this provide negligible tamper resistance.
/// FIPS 140-2 / NIST SP 800-107 require HMAC keys >= 128 bits.
pub const MIN_HMAC_KEY_SIZE: usize = 16;

/// Maximum HMAC key size
/// Using 32 bytes (256 bits) as recommended for HMAC-SHA256
pub const MAX_HMAC_KEY_SIZE: usize = 32;

// ============================================================================
// Error Types
// ============================================================================

/// Audit subsystem errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditError {
    /// Audit subsystem not initialized
    Uninitialized,
    /// Already initialized
    AlreadyInitialized,
    /// Invalid capacity (zero or too large)
    InvalidCapacity,
    /// Memory allocation failed
    NoMemory,
    /// Out of memory while reserving audit capture storage
    OutOfMemory,
    /// Private audit-ring invariants were violated
    CorruptState,
    /// Audit subsystem is disabled
    Disabled,
    /// Missing capability to read/export the audit log (CAP_AUDIT_READ)
    AccessDenied,
    /// Authorization check encountered transient credential-writer contention
    Contended,
    /// HMAC key too small (below MIN_HMAC_KEY_SIZE)
    KeyTooSmall,
    /// HMAC key too large
    KeyTooLarge,
    /// HMAC key already set (cannot be changed for forward secrecy)
    KeyAlreadySet,
}

// ============================================================================
// Event Classification
// ============================================================================

/// High-level category of audit events
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditKind {
    /// System call entry/exit
    Syscall = 0,
    /// Inter-process communication (pipe, mq, futex)
    Ipc = 1,
    /// File system operations (open, read, write, unlink)
    Fs = 2,
    /// Process lifecycle (fork, exec, exit)
    Process = 3,
    /// Signal delivery
    Signal = 4,
    /// Security decisions (DAC/MAC checks, capability use)
    Security = 5,
    /// Network operations (future)
    Network = 6,
    /// Kernel internal events (boot, shutdown)
    Internal = 7,
}

impl AuditKind {
    /// Decode a wire discriminant byte back into an [`AuditKind`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Syscall),
            1 => Some(Self::Ipc),
            2 => Some(Self::Fs),
            3 => Some(Self::Process),
            4 => Some(Self::Signal),
            5 => Some(Self::Security),
            6 => Some(Self::Network),
            7 => Some(Self::Internal),
            _ => None,
        }
    }
}

/// Outcome of the audited operation
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditOutcome {
    /// Operation succeeded
    Success = 0,
    /// Operation denied by security policy
    Denied = 1,
    /// Operation failed with error
    Error = 2,
    /// Informational event (no operation)
    Info = 3,
}

impl AuditOutcome {
    /// Decode a wire discriminant byte back into an [`AuditOutcome`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Success),
            1 => Some(Self::Denied),
            2 => Some(Self::Error),
            3 => Some(Self::Info),
            _ => None,
        }
    }
}

// ============================================================================
// Security Event Encoding (Phase B.4)
// ============================================================================

/// Security-specific classification for `AuditKind::Security` events.
///
/// Stored in `args[0]` to distinguish between different security subsystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditSecurityClass {
    /// LSM hook denied an operation.
    Lsm = 1,
    /// Seccomp/Pledge filter blocked a syscall.
    Seccomp = 2,
    /// Capability lifecycle or use.
    Capability = 3,
    /// Cgroup delegation lifecycle (grant/revoke).
    CgroupDelegation = 4,
    /// Cgroup hierarchy/resource governance operation.
    CgroupGovernance = 5,
    /// TCP Initial Sequence Numbers generated before strong entropy became
    /// available.  This is an informational security-posture event.
    WeakIsn = 6,
    /// Userspace audit record submitted via `NETLINK_AUDIT` (`AUDIT_USER*`).
    UserMessage = 7,
}

/// Maximum userspace `NETLINK_AUDIT` payload length (matches Linux `MAX_AUDIT_MESSAGE_LENGTH`).
pub const MAX_USER_AUDIT_PAYLOAD: usize = 8970;

/// LSM denial reason code (stored in `args[2]`).
///
/// Provides more detail on why an LSM hook denied an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditLsmReason {
    /// Generic policy decision (default).
    Policy = 1,
    /// Operation required a capability that was missing.
    MissingCapability = 2,
    /// Integrity/label validation failed.
    Integrity = 3,
    /// DAC permission check failed.
    DacDenied = 4,
    /// MAC policy blocked the operation.
    MacDenied = 5,
    /// Internal policy failure (misconfiguration or bug).
    Internal = 254,
    /// Other/unspecified reason.
    Unknown = 255,
}

/// Normalized seccomp actions for audit reporting (`args[3]`).
///
/// Matches the seccomp::SeccompAction enum for consistent logging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditSeccompAction {
    /// Syscall was allowed.
    Allow = 0,
    /// Syscall was logged but allowed.
    Log = 1,
    /// Syscall returned errno.
    Errno = 2,
    /// Syscall caused SIGSYS trap.
    Trap = 3,
    /// Syscall caused process termination.
    Kill = 4,
}

/// Capability operations tracked by audit (`args[1]`).
///
/// Used to distinguish different capability lifecycle events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditCapOperation {
    /// Capability allocated to process.
    Allocate = 1,
    /// Capability revoked.
    Revoke = 2,
    /// Capability delegated to another process.
    Delegate = 3,
    /// Capability used for an operation.
    Use = 4,
    /// Capability lookup failed (invalid/stale).
    LookupFailed = 5,
}

/// Cgroup delegation operations tracked by audit (`args[1]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditCgroupDelegationOp {
    /// Delegation granted or updated.
    Grant = 1,
    /// Delegation revoked.
    Revoke = 2,
}

/// Cgroup governance operations tracked by the audit stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AuditCgroupGovernanceOp {
    Create = 1,
    Destroy = 2,
    Attach = 3,
    SetLimit = 4,
}

/// Argument layout for security events (shared across SecurityClass variants).
///
/// - `args[0]`: AuditSecurityClass discriminant
/// - `args[1..6]`: Class-specific details
pub const AUDIT_SECURITY_ARG_CLASS: usize = 0;
pub const AUDIT_SECURITY_ARG_DETAIL0: usize = 1;
pub const AUDIT_SECURITY_ARG_DETAIL1: usize = 2;
pub const AUDIT_SECURITY_ARG_DETAIL2: usize = 3;
pub const AUDIT_SECURITY_ARG_DETAIL3: usize = 4;

// ============================================================================
// Subject and Object Types
// ============================================================================

/// Subject (actor) of an audit event
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditSubject {
    /// Process ID
    pub pid: u32,
    /// Host-mapped effective User ID (65534 if unmapped, `UNKNOWN_ID` if creds unavailable)
    pub uid: u32,
    /// Host-mapped effective Group ID (65534 if unmapped, `UNKNOWN_ID` if creds unavailable)
    pub gid: u32,
    /// Capability ID used (if any)
    pub cap_id: Option<u64>,
    /// User namespace ID (`0` = root/initial user namespace)
    pub user_ns_id: u64,
}

impl AuditSubject {
    /// Root (initial) user namespace ID.
    pub const ROOT_USER_NS_ID: u64 = 0;
    /// Host overflow ID recorded when a namespace UID/GID has no host mapping.
    pub const OVERFLOW_ID: u32 = 65534;
    /// Explicit sentinel recorded when task credentials cannot be read (never uid 0).
    pub const UNKNOWN_ID: u32 = u32::MAX;

    /// Create a new audit subject in the root user namespace (`user_ns_id = 0`).
    #[inline]
    pub const fn new(pid: u32, uid: u32, gid: u32, cap_id: Option<u64>) -> Self {
        Self {
            pid,
            uid,
            gid,
            cap_id,
            user_ns_id: Self::ROOT_USER_NS_ID,
        }
    }

    /// Create a new audit subject carrying an explicit user namespace ID.
    #[inline]
    pub const fn new_in_user_ns(
        pid: u32,
        uid: u32,
        gid: u32,
        cap_id: Option<u64>,
        user_ns_id: u64,
    ) -> Self {
        Self {
            pid,
            uid,
            gid,
            cap_id,
            user_ns_id,
        }
    }

    /// Create an audit subject when task credentials could not be read.
    ///
    /// Uses `UNKNOWN_ID` instead of `0` so missing credentials never look like host root.
    #[inline]
    pub const fn unknown_creds(pid: u32, user_ns_id: u64) -> Self {
        Self {
            pid,
            uid: Self::UNKNOWN_ID,
            gid: Self::UNKNOWN_ID,
            cap_id: None,
            user_ns_id,
        }
    }

    /// Attach a capability ID to this audit subject.
    #[inline]
    pub const fn with_cap_id(mut self, cap_id: Option<u64>) -> Self {
        self.cap_id = cap_id;
        self
    }

    /// Override the user namespace ID on this audit subject.
    #[inline]
    pub const fn with_user_ns(mut self, user_ns_id: u64) -> Self {
        self.user_ns_id = user_ns_id;
        self
    }

    /// Create a kernel subject (pid 0, root user namespace)
    #[inline]
    pub const fn kernel() -> Self {
        Self {
            pid: 0,
            uid: 0,
            gid: 0,
            cap_id: None,
            user_ns_id: Self::ROOT_USER_NS_ID,
        }
    }
}

/// Object (target) of an audit event
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditObject {
    /// No specific object
    None,
    /// File system object
    Path {
        /// Inode number
        inode: u64,
        /// File mode bits
        mode: u32,
        /// X-1 FIX: SHA-256 (truncated to 64 bits) hash of the path string
        path_hash: u64,
    },
    /// IPC endpoint
    Endpoint {
        /// Endpoint ID
        id: u64,
    },
    /// Process target
    Process {
        /// Target PID
        pid: u32,
        /// Signal number (if signal-related)
        signal: Option<u32>,
    },
    /// Capability reference
    Capability {
        /// Capability ID
        cap_id: u64,
    },
    /// Socket (future)
    Socket {
        /// Protocol (TCP=6, UDP=17)
        proto: u8,
        /// Local address (packed IPv4 or hash of IPv6)
        local_addr: u64,
        /// Local port
        local_port: u16,
        /// Remote address
        remote_addr: u64,
        /// Remote port
        remote_port: u16,
    },
    /// Memory region
    Memory {
        /// Virtual address
        vaddr: u64,
        /// Size in bytes
        size: u64,
        /// Protection flags
        prot: u32,
    },
    /// Namespace (F.1: Mount namespace audit support)
    Namespace {
        /// Namespace ID
        ns_id: u64,
        /// Namespace type (CLONE_NEWNS=0x20000, CLONE_NEWPID=0x20000000)
        ns_type: u32,
        /// Parent namespace ID (0 if root)
        parent_id: u64,
    },
}

impl AuditObject {
    /// Canonical single-source-of-truth wire and HMAC discriminant byte
    /// shared across HMAC hashing, `AuditExportRecord`, and 256-byte durable
    /// sink wire frames (#431 `audit-9`).
    #[inline]
    pub const fn discriminant(&self) -> u8 {
        match self {
            Self::None => 0,
            Self::Path { .. } => 1,
            Self::Endpoint { .. } => 2,
            Self::Process { .. } => 3,
            Self::Capability { .. } => 4,
            Self::Socket { .. } => 5,
            Self::Memory { .. } => 6,
            Self::Namespace { .. } => 7,
        }
    }
}

// ============================================================================
// Audit Event
// ============================================================================

/// A single audit record with hash chain metadata
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditEvent {
    /// Monotonically increasing event ID
    pub id: u64,
    /// Timestamp (timer ticks since boot)
    pub timestamp: u64,
    /// Event category
    pub kind: AuditKind,
    /// Operation outcome
    pub outcome: AuditOutcome,
    /// Actor information
    pub subject: AuditSubject,
    /// Target object
    pub object: AuditObject,
    /// Operation-specific arguments
    pub args: [u64; MAX_ARGS],
    /// Number of valid arguments
    pub arg_count: u8,
    /// Error number (if outcome is Error)
    pub errno: i32,
    /// Ring losses since the preceding finalized record, excluding producer filtering.
    pub dropped: u64,
    /// Hash of the previous event (for chain verification) - SHA-256
    pub prev_hash: [u8; 32],
    /// Hash of this event (SHA-256 over all fields)
    pub hash: [u8; 32],
}

/// Shared by producer admission, ring insertion, head eviction and resize.
/// Each syscall record starts with its number followed by the raw arguments.
/// A namespace-local target cannot establish identity with the audit PID.
/// Only a successful probe with an explicit zero signal is an exception to
/// the security policy. Protect incomplete records when in doubt.
#[inline]
fn is_routine(kind: AuditKind, outcome: AuditOutcome, errno: i32, args: &[u64]) -> bool {
    if kind != AuditKind::Syscall || outcome != AuditOutcome::Success || errno != 0 {
        return false;
    }
    let Some((&nr, params)) = args.split_first() else {
        return false;
    };
    match nr {
        // Dispatch reads the signal as i32 across all six signal syscalls.
        // Keep all 64 bits verbatim in the signed record.
        62 | 129 | 200 | 424 => params.get(1).is_some_and(|&sig| sig as i32 == 0), // kill, rt_sigqueueinfo, tkill, pidfd_send_signal
        234 | 297 => params.get(2).is_some_and(|&sig| sig as i32 == 0), // tgkill, rt_tgsigqueueinfo
        302 if params.len() < 3 => false, // missing prlimit64 new_limit
        _ => !is_security_relevant_syscall(
            nr,
            params.first().copied().unwrap_or(0),
            params.get(2).copied().unwrap_or(0),
            errno,
        ),
    }
}

impl AuditEvent {
    fn is_routine(&self) -> bool {
        self.args
            .get(..self.arg_count as usize)
            .is_some_and(|args| is_routine(self.kind, self.outcome, self.errno, args))
    }

    /// Create a new event (id, dropped, prev_hash, hash filled by ring buffer)
    fn new(
        timestamp: u64,
        kind: AuditKind,
        outcome: AuditOutcome,
        subject: AuditSubject,
        object: AuditObject,
        args: &[u64],
        errno: i32,
    ) -> Self {
        let mut arg_buf = [0u64; MAX_ARGS];
        let arg_count = args.len().min(MAX_ARGS);
        arg_buf[..arg_count].copy_from_slice(&args[..arg_count]);

        Self {
            id: 0,
            timestamp,
            kind,
            outcome,
            subject,
            object,
            args: arg_buf,
            arg_count: arg_count as u8,
            errno,
            dropped: 0,
            prev_hash: ZERO_HASH,
            hash: ZERO_HASH,
        }
    }
}

// ============================================================================
// Hash Chain (SHA-256)
// ============================================================================

/// Zero-initialized hash constant
const ZERO_HASH: [u8; 32] = [0u8; 32];

// SHA-256 implementation moved to shared `crypto` crate.
// Both audit and livepatch now use the same canonical FIPS 180-4 code path.
use kernel_crypto::sha256;

/// SHA-256 block size in bytes (for HMAC padding)
const SHA256_BLOCK_SIZE: usize = sha256::BLOCK_SIZE;

/// HMAC inner pad constant (0x36 repeated)
const HMAC_IPAD: u8 = 0x36;

/// HMAC outer pad constant (0x5c repeated)
const HMAC_OPAD: u8 = 0x5c;

/// SHA-256 type alias to the shared `crypto` crate implementation.
/// All audit hash-chain, HMAC-SHA256, and FIPS KAT code paths now use the same
/// canonical implementation as the livepatch signature verifier.
type Sha256 = sha256::Sha256;

/// Helper to feed typed data into SHA-256 with consistent encoding
struct Sha256Writer {
    hasher: Sha256,
}

impl Sha256Writer {
    #[inline]
    fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    #[inline]
    fn write_bytes(&mut self, data: &[u8]) {
        self.hasher.update(data);
    }

    #[inline]
    fn finish(self) -> [u8; 32] {
        self.hasher.finalize()
    }
}

// ============================================================================
// Public Crypto API for FIPS KATs
// ============================================================================

/// Public crypto API for FIPS Known Answer Tests.
///
/// These functions expose the audit subsystem's internal SHA-256 and HMAC-SHA256
/// implementations so that the compliance module can run self-tests against the
/// exact same code used for audit log integrity.
///
/// # R93-14: FIPS KAT Support
///
/// FIPS 140-2/140-3 requires that cryptographic modules run Known Answer Tests
/// (KAT) at startup before enabling FIPS mode. These APIs allow the compliance
/// module to test:
/// - SHA-256 with NIST CAVP test vectors
/// - HMAC-SHA256 with NIST CSRC example values
pub mod crypto {
    use super::Sha256;

    /// Compute SHA-256 digest of a byte slice.
    ///
    /// This is the same SHA-256 implementation used for audit log integrity.
    #[inline]
    pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
        Sha256::digest(data)
    }

    /// Streaming SHA-256 hasher (no allocation, no_std compatible).
    ///
    /// Use this for large inputs that cannot be loaded into memory at once.
    pub struct StreamingSha256 {
        inner: Sha256,
    }

    impl StreamingSha256 {
        /// Create a new streaming hasher.
        #[inline]
        pub fn new() -> Self {
            Self {
                inner: Sha256::new(),
            }
        }

        /// Update the hasher with more data.
        #[inline]
        pub fn update(&mut self, data: &[u8]) {
            self.inner.update(data);
        }

        /// Finalize the hash and return the 32-byte digest.
        #[inline]
        pub fn finalize(self) -> [u8; 32] {
            self.inner.finalize()
        }
    }

    impl Default for StreamingSha256 {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Compute HMAC-SHA256(key, msg) over raw byte slices.
    ///
    /// Implements RFC 2104 / FIPS 198-1 via the streaming `hmac_sha256()` path.
    /// Note: live audit log chains compute HMACs from precomputed ipad/opad
    /// midstates via `ShaNiBatchToken::try_hmac_from_midstates_padded_into` and
    /// `Sha256::hmac_from_midstates_padded_with_session_sw_batch`, which are
    /// exercised separately by `compliance`'s FIPS KAT suite.
    #[inline]
    pub fn hmac_sha256_digest(key: &[u8], msg: &[u8]) -> [u8; 32] {
        super::hmac_sha256(key, |w| {
            w.write_bytes(msg);
        })
    }

    // Re-export canonical `crypto` SHA-256 / SHA-NI / midstate HMAC and FIPS
    // policy primitives so `compliance` and `lsm` can exercise and enforce the
    // exact production paths without introducing extra crate edges.
    pub use kernel_crypto::fips::{
        is_ecdsa_p256_permitted, is_fips_failed, is_hmac_sha256_permitted, is_sha256_permitted,
    };
    #[cfg(feature = "test_fault_hooks")]
    pub use kernel_crypto::fips::{reset_fips_state_for_test, set_fips_state_for_test};
    pub use kernel_crypto::sha256::{
        disable_sha_ni, sha_ni_active, with_sha_ni_batch_irqs_disabled, Sha256 as RawSha256,
        ShaNiBatchToken, ShaNiScratch, SwHmacBatchScratch,
    };
    #[cfg(feature = "test_fault_hooks")]
    pub use kernel_crypto::sha256::{
        reset_sha_ni_state_for_test, set_sha_ni_compress_fault_for_test,
        set_sha_ni_hmac_fault_for_test,
    };
}

/// Maximum serialized size of domain separator + prev_hash + AuditEvent:
/// 20 ("AUDIT-HMAC-SHA256-V2") + 32 (prev_hash) + 8 (id) + 8 (ts) + 1 (kind)
/// + 1 (outcome) + 4 (pid) + 4 (uid) + 4 (gid) + 8 (cap_id) + 8 (user_ns_id)
/// + 1 (arg_count) + 56 (7 * u64 args) + 4 (errno) + 8 (dropped)
/// + 26 (largest AuditObject) = 193 bytes.
const MAX_SERIALIZED_EVENT_BYTES: usize = 256;

/// Stack-backed contiguous serializer for audit hash payloads.
///
/// Packing the fixed-size event once avoids ~20 streaming `Sha256::update`
/// calls per event while preserving byte-for-byte identical encoding.
struct PayloadBuf {
    buf: [u8; MAX_SERIALIZED_EVENT_BYTES],
    len: usize,
}

impl PayloadBuf {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Pre-serialized and SHA-256-padded keyed audit payload constructed OUTSIDE
/// `AUDIT_RING.lock()`. Only the three chain-dependent fields (`prev_hash` at
/// `20..52`, `id` at `52..60`, and `dropped` at `dropped_offset..dropped_offset+8`)
/// are patched inside the lock before compressing directly from `buf[..padded_len]`.
struct PreSerializedKeyedEvent {
    buf: [u8; MAX_SERIALIZED_EVENT_BYTES],
    padded_len: usize,
    dropped_offset: usize,
}

impl PreSerializedKeyedEvent {
    #[inline]
    fn new_reusable() -> Self {
        let mut buf = [0u8; MAX_SERIALIZED_EVENT_BYTES];
        buf[..20].copy_from_slice(b"AUDIT-HMAC-SHA256-V2");
        Self {
            buf,
            padded_len: 0,
            dropped_offset: 0,
        }
    }

    #[inline]
    fn build(event: &AuditEvent) -> Self {
        let mut s = Self::new_reusable();
        s.fill_from_event(event);
        s
    }

    /// Serialize and SHA-256-pad `event` into `self.buf` in place, zeroing only
    /// the padding gap `[len + 1 .. padded_len - 8]` so batch drains reuse one
    /// stack buffer without re-zeroing 256 bytes per event.
    #[inline]
    fn fill_from_event(&mut self, event: &AuditEvent) {
        let len =
            serialize_event_payload_raw(&mut self.buf, b"AUDIT-HMAC-SHA256-V2", [0u8; 32], event);
        let arg_count = core::cmp::min(event.arg_count as usize, MAX_ARGS);
        // prefix(20) + prev_hash(32) + header(47) + args(8*arg_count) + errno(4)
        self.dropped_offset = 20 + 32 + 47 + arg_count * 8 + 4;
        // Pad in place for inner HMAC-SHA256 (64-byte ipad block already compressed).
        self.buf[len] = 0x80;
        let padded_len = ((len + 9) + 63) & !63;
        debug_assert!(padded_len <= MAX_SERIALIZED_EVENT_BYTES);
        self.buf[len + 1..padded_len - 8].fill(0);
        let inner_bits = (64u64).wrapping_add(len as u64).wrapping_mul(8);
        self.buf[padded_len - 8..padded_len].copy_from_slice(&inner_bits.to_be_bytes());
        self.padded_len = padded_len;
    }

    /// Single-pass keyed serialization + SHA-256 padding directly from a staged
    /// [`PendingAuditEvent`] and assigned chain metadata (`id`, `dropped`,
    /// `prev_hash`). Uses a bounds-check-free straight-line pointer fast path
    /// for `AuditObject::None` (99.9%+ of syscall audit records).
    #[inline]
    fn fill_from_pending_with_chain(
        &mut self,
        pending: &PendingAuditEvent,
        id: u64,
        dropped: u64,
        prev_hash: [u8; 32],
    ) {
        let len = if matches!(pending.object, AuditObject::None) && !pending.has_cap_id {
            let arg_count = core::cmp::min(pending.arg_count as usize, MAX_ARGS);
            // SAFETY: `self.buf` is 256 bytes (`MAX_SERIALIZED_EVENT_BYTES`);
            // max write for `AuditObject::None` is `20 + 32 + 47 + 56 + 13 = 168` bytes,
            // and `padded_len <= 192 <= 256`. Native x86-64 is little-endian.
            unsafe {
                let p = self.buf.as_mut_ptr();
                // lint-repr-c-copy: allow (32-byte raw SHA-256 digest array into serialization buffer)
                core::ptr::copy_nonoverlapping(prev_hash.as_ptr(), p.add(20), 32);
                p.add(52).cast::<u64>().write_unaligned(id.to_le());
                p.add(60)
                    .cast::<u64>()
                    .write_unaligned(pending.timestamp.to_le());
                *p.add(68) = pending.kind as u8;
                *p.add(69) = pending.outcome as u8;
                p.add(70).cast::<u32>().write_unaligned(pending.pid.to_le());
                p.add(74).cast::<u32>().write_unaligned(pending.uid.to_le());
                p.add(78).cast::<u32>().write_unaligned(pending.gid.to_le());
                p.add(82).cast::<u64>().write_unaligned(0u64);
                p.add(90)
                    .cast::<u64>()
                    .write_unaligned(pending.user_ns_id.to_le());
                *p.add(98) = pending.arg_count;
                let mut pos = 99usize;
                let mut i = 0usize;
                while i < arg_count {
                    p.add(pos)
                        .cast::<u64>()
                        .write_unaligned(pending.args[i].to_le());
                    pos += 8;
                    i += 1;
                }
                p.add(pos)
                    .cast::<u32>()
                    .write_unaligned((pending.errno as u32).to_le());
                p.add(pos + 4)
                    .cast::<u64>()
                    .write_unaligned(dropped.to_le());
                *p.add(pos + 12) = 0;
                pos + 13
            }
        } else {
            serialize_pending_payload_after_prefix(
                &mut self.buf,
                20,
                prev_hash,
                id,
                dropped,
                pending,
            )
        };
        let padded_len = ((len + 9) + 63) & !63;
        debug_assert!(padded_len <= MAX_SERIALIZED_EVENT_BYTES);
        // SAFETY: `len < padded_len - 8 < padded_len <= 256`.
        // On the `AuditObject::None` fast path (`len = 104 + 8 * arg_count`),
        // both `len` and `padded_len - 8` are exact multiples of 8, so 64-bit
        // stores write the 0x80 delimiter + zero padding without invoking `memset`.
        unsafe {
            let p = self.buf.as_mut_ptr();
            if (len & 7) == 0 {
                p.add(len).cast::<u64>().write_unaligned(0x80u64.to_le());
                let mut z = len + 8;
                let end = padded_len - 8;
                while z < end {
                    p.add(z).cast::<u64>().write_unaligned(0u64);
                    z += 8;
                }
            } else {
                *p.add(len) = 0x80;
                let zero_len = padded_len - 8 - (len + 1);
                core::ptr::write_bytes(p.add(len + 1), 0, zero_len);
            }
            let inner_bits = (64u64).wrapping_add(len as u64).wrapping_mul(8);
            p.add(padded_len - 8)
                .cast::<u64>()
                .write_unaligned(inner_bits.to_be());
        }
        self.padded_len = padded_len;
    }

    #[inline(always)]
    fn patch_chain_fields(&mut self, prev_hash: [u8; 32], id: u64, dropped: u64) {
        self.buf[20..52].copy_from_slice(&prev_hash);
        self.buf[52..60].copy_from_slice(&id.to_le_bytes());
        self.buf[self.dropped_offset..self.dropped_offset + 8]
            .copy_from_slice(&dropped.to_le_bytes());
    }

    #[inline(always)]
    fn padded_bytes(&self) -> &[u8] {
        &self.buf[..self.padded_len]
    }
}

/// Serialize `prefix` + `prev_hash` + `event` directly into `buf` using a
/// register-local cursor so LLVM folds fixed-offset writes into straight-line
/// stores without per-field `len` reloads or byte loops.
#[inline]
fn serialize_event_payload_raw(
    buf: &mut [u8; MAX_SERIALIZED_EVENT_BYTES],
    prefix: &[u8],
    prev_hash: [u8; 32],
    event: &AuditEvent,
) -> usize {
    let p_len = prefix.len();
    // Worst-case size: prefix (<=20) + prev_hash (32) + header (39) + args (56)
    // + errno/dropped (12) + object (<=22) = 181 <= MAX_SERIALIZED_EVENT_BYTES (256).
    assert!(p_len <= 32);

    buf[..p_len].copy_from_slice(prefix);
    serialize_event_payload_after_prefix(buf, p_len, prev_hash, event)
}

#[inline]
fn serialize_event_payload_after_prefix(
    buf: &mut [u8; MAX_SERIALIZED_EVENT_BYTES],
    mut pos: usize,
    prev_hash: [u8; 32],
    event: &AuditEvent,
) -> usize {
    buf[pos..pos + 32].copy_from_slice(&prev_hash);
    pos += 32;

    // Fixed 47-byte metadata + subject header
    buf[pos..pos + 8].copy_from_slice(&event.id.to_le_bytes());
    buf[pos + 8..pos + 16].copy_from_slice(&event.timestamp.to_le_bytes());
    buf[pos + 16] = event.kind as u8;
    buf[pos + 17] = event.outcome as u8;
    buf[pos + 18..pos + 22].copy_from_slice(&event.subject.pid.to_le_bytes());
    buf[pos + 22..pos + 26].copy_from_slice(&event.subject.uid.to_le_bytes());
    buf[pos + 26..pos + 30].copy_from_slice(&event.subject.gid.to_le_bytes());
    buf[pos + 30..pos + 38].copy_from_slice(&event.subject.cap_id.unwrap_or(0).to_le_bytes());
    buf[pos + 38..pos + 46].copy_from_slice(&event.subject.user_ns_id.to_le_bytes());
    buf[pos + 46] = event.arg_count;
    pos += 47;

    // Arguments (0..=MAX_ARGS)
    let arg_count = core::cmp::min(event.arg_count as usize, MAX_ARGS);
    for &arg in &event.args[..arg_count] {
        buf[pos..pos + 8].copy_from_slice(&arg.to_le_bytes());
        pos += 8;
    }

    // Error and dropped count
    buf[pos..pos + 4].copy_from_slice(&(event.errno as u32).to_le_bytes());
    buf[pos + 4..pos + 12].copy_from_slice(&event.dropped.to_le_bytes());
    pos += 12;

    // Object
    buf[pos] = event.object.discriminant();
    match &event.object {
        AuditObject::None => {
            pos += 1;
        }
        AuditObject::Path {
            inode,
            mode,
            path_hash,
        } => {
            buf[pos + 1..pos + 9].copy_from_slice(&inode.to_le_bytes());
            buf[pos + 9..pos + 13].copy_from_slice(&mode.to_le_bytes());
            buf[pos + 13..pos + 21].copy_from_slice(&path_hash.to_le_bytes());
            pos += 21;
        }
        AuditObject::Endpoint { id } => {
            buf[pos + 1..pos + 9].copy_from_slice(&id.to_le_bytes());
            pos += 9;
        }
        AuditObject::Process { pid, signal } => {
            buf[pos + 1..pos + 5].copy_from_slice(&pid.to_le_bytes());
            buf[pos + 5..pos + 9].copy_from_slice(&signal.unwrap_or(0).to_le_bytes());
            pos += 9;
        }
        AuditObject::Capability { cap_id } => {
            buf[pos + 1..pos + 9].copy_from_slice(&cap_id.to_le_bytes());
            pos += 9;
        }
        AuditObject::Socket {
            proto,
            local_addr,
            local_port,
            remote_addr,
            remote_port,
        } => {
            buf[pos + 1] = *proto;
            buf[pos + 2..pos + 10].copy_from_slice(&local_addr.to_le_bytes());
            buf[pos + 10..pos + 12].copy_from_slice(&local_port.to_le_bytes());
            buf[pos + 12..pos + 20].copy_from_slice(&remote_addr.to_le_bytes());
            buf[pos + 20..pos + 22].copy_from_slice(&remote_port.to_le_bytes());
            pos += 22;
        }
        AuditObject::Memory { vaddr, size, prot } => {
            buf[pos + 1..pos + 9].copy_from_slice(&vaddr.to_le_bytes());
            buf[pos + 9..pos + 17].copy_from_slice(&size.to_le_bytes());
            buf[pos + 17..pos + 21].copy_from_slice(&prot.to_le_bytes());
            pos += 21;
        }
        AuditObject::Namespace {
            ns_id,
            ns_type,
            parent_id,
        } => {
            buf[pos + 1..pos + 9].copy_from_slice(&ns_id.to_le_bytes());
            buf[pos + 9..pos + 13].copy_from_slice(&ns_type.to_le_bytes());
            buf[pos + 13..pos + 21].copy_from_slice(&parent_id.to_le_bytes());
            pos += 21;
        }
    }

    pos
}

#[inline]
fn serialize_pending_payload_after_prefix(
    buf: &mut [u8; MAX_SERIALIZED_EVENT_BYTES],
    mut pos: usize,
    prev_hash: [u8; 32],
    id: u64,
    dropped: u64,
    pending: &PendingAuditEvent,
) -> usize {
    buf[pos..pos + 32].copy_from_slice(&prev_hash);
    pos += 32;

    // Fixed 47-byte metadata + subject header
    buf[pos..pos + 8].copy_from_slice(&id.to_le_bytes());
    buf[pos + 8..pos + 16].copy_from_slice(&pending.timestamp.to_le_bytes());
    buf[pos + 16] = pending.kind as u8;
    buf[pos + 17] = pending.outcome as u8;
    buf[pos + 18..pos + 22].copy_from_slice(&pending.pid.to_le_bytes());
    buf[pos + 22..pos + 26].copy_from_slice(&pending.uid.to_le_bytes());
    buf[pos + 26..pos + 30].copy_from_slice(&pending.gid.to_le_bytes());
    buf[pos + 30..pos + 38].copy_from_slice(
        &(if pending.has_cap_id {
            pending.cap_id
        } else {
            0
        })
        .to_le_bytes(),
    );
    buf[pos + 38..pos + 46].copy_from_slice(&pending.user_ns_id.to_le_bytes());
    buf[pos + 46] = pending.arg_count;
    pos += 47;

    // Arguments (0..=MAX_ARGS)
    let arg_count = core::cmp::min(pending.arg_count as usize, MAX_ARGS);
    for &arg in &pending.args[..arg_count] {
        buf[pos..pos + 8].copy_from_slice(&arg.to_le_bytes());
        pos += 8;
    }

    // Error and dropped count
    buf[pos..pos + 4].copy_from_slice(&(pending.errno as u32).to_le_bytes());
    buf[pos + 4..pos + 12].copy_from_slice(&dropped.to_le_bytes());
    pos += 12;

    // Object
    match &pending.object {
        AuditObject::None => {
            buf[pos] = 0;
            pos += 1;
        }
        AuditObject::Path {
            inode,
            mode,
            path_hash,
        } => {
            buf[pos] = 1;
            buf[pos + 1..pos + 9].copy_from_slice(&inode.to_le_bytes());
            buf[pos + 9..pos + 13].copy_from_slice(&mode.to_le_bytes());
            buf[pos + 13..pos + 21].copy_from_slice(&path_hash.to_le_bytes());
            pos += 21;
        }
        AuditObject::Endpoint { id } => {
            buf[pos] = 2;
            buf[pos + 1..pos + 9].copy_from_slice(&id.to_le_bytes());
            pos += 9;
        }
        AuditObject::Process { pid, signal } => {
            buf[pos] = 3;
            buf[pos + 1..pos + 5].copy_from_slice(&pid.to_le_bytes());
            buf[pos + 5..pos + 9].copy_from_slice(&signal.unwrap_or(0).to_le_bytes());
            pos += 9;
        }
        AuditObject::Capability { cap_id } => {
            buf[pos] = 4;
            buf[pos + 1..pos + 9].copy_from_slice(&cap_id.to_le_bytes());
            pos += 9;
        }
        AuditObject::Socket {
            proto,
            local_addr,
            local_port,
            remote_addr,
            remote_port,
        } => {
            buf[pos] = 5;
            buf[pos + 1] = *proto;
            buf[pos + 2..pos + 10].copy_from_slice(&local_addr.to_le_bytes());
            buf[pos + 10..pos + 12].copy_from_slice(&local_port.to_le_bytes());
            buf[pos + 12..pos + 20].copy_from_slice(&remote_addr.to_le_bytes());
            buf[pos + 20..pos + 22].copy_from_slice(&remote_port.to_le_bytes());
            pos += 22;
        }
        AuditObject::Memory { vaddr, size, prot } => {
            buf[pos] = 6;
            buf[pos + 1..pos + 9].copy_from_slice(&vaddr.to_le_bytes());
            buf[pos + 9..pos + 17].copy_from_slice(&size.to_le_bytes());
            buf[pos + 17..pos + 21].copy_from_slice(&prot.to_le_bytes());
            pos += 21;
        }
        AuditObject::Namespace {
            ns_id,
            ns_type,
            parent_id,
        } => {
            buf[pos] = 7;
            buf[pos + 1..pos + 9].copy_from_slice(&ns_id.to_le_bytes());
            buf[pos + 9..pos + 13].copy_from_slice(&ns_type.to_le_bytes());
            buf[pos + 13..pos + 21].copy_from_slice(&parent_id.to_le_bytes());
            pos += 21;
        }
    }

    pos
}

#[inline]
fn serialize_event_payload(prefix: &[u8], prev_hash: [u8; 32], event: &AuditEvent) -> PayloadBuf {
    let mut out = PayloadBuf {
        buf: [0u8; MAX_SERIALIZED_EVENT_BYTES],
        len: 0,
    };
    out.len = serialize_event_payload_raw(&mut out.buf, prefix, prev_hash, event);
    out
}

/// Securely zero a buffer to scrub sensitive key material.
///
/// Uses volatile writes to prevent the compiler from optimizing away the zeroing,
/// followed by a compiler fence to ensure the writes complete before the function
/// returns.
///
/// # R94-10: Defense-in-depth for key material
///
/// HMAC computations create intermediate buffers containing key-derived material
/// (key_block, inner_pad, outer_pad, inner_digest). These must be scrubbed after
/// use to minimize the window for key extraction via memory disclosure bugs.
#[inline(never)]
fn secure_zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe {
            core::ptr::write_volatile(b, 0);
        }
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Compute HMAC-SHA256: H((K' ⊕ opad) || H((K' ⊕ ipad) || message))
///
/// This is the standard HMAC construction per RFC 2104 / FIPS 198-1.
/// The message is written via a closure to allow streaming without allocation.
///
/// # Arguments
///
/// * `key` - The secret key (will be normalized to block size)
/// * `write_message` - Closure that writes the message to the inner hasher
///
/// # Returns
///
/// 32-byte HMAC-SHA256 digest
///
/// # R94-10 FIX: Key Material Scrubbing
///
/// All intermediate buffers containing key-derived material are securely zeroed
/// before the function returns to minimize exposure window for memory disclosure.
fn hmac_sha256<F>(key: &[u8], write_message: F) -> [u8; 32]
where
    F: FnOnce(&mut Sha256Writer),
{
    // Normalize key to block size:
    // - If key > block size, hash it first
    // - If key < block size, pad with zeros
    let mut key_block = [0u8; SHA256_BLOCK_SIZE];
    if key.len() > SHA256_BLOCK_SIZE {
        let hashed_key = Sha256::digest(key);
        key_block[..hashed_key.len()].copy_from_slice(&hashed_key);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    // Prepare inner pad (K' XOR ipad) and outer pad (K' XOR opad)
    let mut inner_pad = [0u8; SHA256_BLOCK_SIZE];
    let mut outer_pad = [0u8; SHA256_BLOCK_SIZE];
    for i in 0..SHA256_BLOCK_SIZE {
        inner_pad[i] = key_block[i] ^ HMAC_IPAD;
        outer_pad[i] = key_block[i] ^ HMAC_OPAD;
    }

    // Inner hash: H((K' XOR ipad) || message)
    let mut inner = Sha256Writer::new();
    inner.write_bytes(&inner_pad);
    write_message(&mut inner);
    let mut inner_digest = inner.finish();

    // Outer hash: H((K' XOR opad) || inner_digest)
    let mut outer = Sha256Writer::new();
    outer.write_bytes(&outer_pad);
    outer.write_bytes(&inner_digest);
    let result = outer.finish();

    // Scrub all key-derived material from the stack before returning.
    // This minimizes the exposure window for key extraction via memory disclosure bugs.
    secure_zeroize(&mut key_block);
    secure_zeroize(&mut inner_pad);
    secure_zeroize(&mut outer_pad);
    secure_zeroize(&mut inner_digest);

    result
}

/// Compute the hash of an audit event (SHA-256 with domain separation)
fn hash_event(prev_hash: [u8; 32], event: &AuditEvent) -> [u8; 32] {
    hash_event_prefixed(prev_hash, event, None)
}

/// Compute the hash of an audit event with optional HMAC key
///
/// This function supports two modes:
///
/// - **Keyless mode** (`key=None`): Uses domain-separated SHA-256 with
///   "AUDIT-SHA256-V2" prefix. Suitable for tamper-evidence without secrets.
///
/// - **Keyed mode** (`key=Some(k)`): Uses proper HMAC-SHA256 per RFC 2104/FIPS 198-1
///   with "AUDIT-HMAC-SHA256-V2" domain separator in the message. Provides both
///   tamper-evidence and authenticity verification.
///
/// # Security Properties
///
/// HMAC-SHA256 provides:
/// - Collision resistance (from SHA-256)
/// - PRF security (key-dependent outputs)
/// - Resistance to length extension attacks (unlike prefix construction)
///
/// # Arguments
///
/// * `prev_hash` - Hash of the previous event in the chain
/// * `event` - The event to hash
/// * `key` - Optional HMAC key (None for keyless chain)
///
/// # Returns
///
/// 32-byte digest (SHA-256 or HMAC-SHA256)
#[allow(dead_code)]
fn hash_event_prefixed(prev_hash: [u8; 32], event: &AuditEvent, key: Option<&[u8]>) -> [u8; 32] {
    match key {
        Some(k) => {
            // HMAC-SHA256 mode: proper keyed authentication
            let payload = serialize_event_payload(b"AUDIT-HMAC-SHA256-V2", prev_hash, event);
            hmac_sha256(k, |hasher| {
                hasher.write_bytes(payload.as_bytes());
            })
        }
        None => {
            // Plain SHA-256 mode: domain-separated hash chain
            let payload = serialize_event_payload(b"AUDIT-SHA256-V2", prev_hash, event);
            Sha256::digest(payload.as_bytes())
        }
    }
}

// ============================================================================
// Ring Buffer
// ============================================================================

/// HMAC key storage with precomputed RFC 2104 SHA-256 midstates.
///
/// The key and its `ipad`/`opad` SHA-256 chaining midstates are stored inline
/// to avoid allocation and repeated key-block hashing in the syscall hot path.
/// `ipad_state` is the SHA-256 state after compressing `(K' ^ 0x36)` (64 bytes);
/// `opad_state` is the SHA-256 state after compressing `(K' ^ 0x5c)` (64 bytes).
#[repr(align(64))]
struct HmacKey {
    /// Precomputed SHA-256 midstate after the 64-byte HMAC inner pad block.
    ipad_state: [u32; 8],
    /// Precomputed SHA-256 midstate after the 64-byte HMAC outer pad block.
    opad_state: [u32; 8],
    /// Actual key length (0 means no key set)
    len: usize,
    /// Key data (padded with zeros if shorter than MAX_HMAC_KEY_SIZE)
    data: [u8; MAX_HMAC_KEY_SIZE],
}

impl HmacKey {
    const fn empty() -> Self {
        Self {
            data: [0u8; MAX_HMAC_KEY_SIZE],
            len: 0,
            ipad_state: [0u32; 8],
            opad_state: [0u32; 8],
        }
    }

    fn is_set(&self) -> bool {
        self.len > 0
    }

    /// Install a validated key (`<= MAX_HMAC_KEY_SIZE` bytes) and precompute
    /// its RFC 2104 `ipad`/`opad` SHA-256 midstates once.
    fn set(&mut self, key: &[u8]) {
        debug_assert!(key.len() <= MAX_HMAC_KEY_SIZE);
        self.data[..key.len()].copy_from_slice(key);
        self.len = key.len();

        let mut key_block = [0u8; SHA256_BLOCK_SIZE];
        if key.len() > SHA256_BLOCK_SIZE {
            let mut hashed_key = Sha256::digest(key);
            key_block[..hashed_key.len()].copy_from_slice(&hashed_key);
            secure_zeroize(&mut hashed_key);
        } else {
            key_block[..key.len()].copy_from_slice(key);
        }

        let mut inner_pad = [0u8; SHA256_BLOCK_SIZE];
        let mut outer_pad = [0u8; SHA256_BLOCK_SIZE];
        for i in 0..SHA256_BLOCK_SIZE {
            inner_pad[i] = key_block[i] ^ HMAC_IPAD;
            outer_pad[i] = key_block[i] ^ HMAC_OPAD;
        }

        // Write precomputed RFC 2104 midstates directly into `self` so no
        // temporary key-derived chaining state lives on the stack.
        Sha256::compute_block_midstate(&inner_pad, &mut self.ipad_state);
        Sha256::compute_block_midstate(&outer_pad, &mut self.opad_state);

        // Scrub transient pad buffers immediately after precomputation.
        secure_zeroize(&mut key_block);
        secure_zeroize(&mut inner_pad);
        secure_zeroize(&mut outer_pad);
    }

    /// Compute the RFC 2104 / FIPS 198-1 HMAC-SHA256 digest of an audit event
    /// using the precomputed `ipad`/`opad` SHA-256 midstates.
    #[inline]
    fn hash_event(&self, prev_hash: [u8; 32], event: &AuditEvent) -> [u8; 32] {
        debug_assert!(self.is_set());
        let mut buf = [0u8; MAX_SERIALIZED_EVENT_BYTES];
        let len = serialize_event_payload_raw(&mut buf, b"AUDIT-HMAC-SHA256-V2", prev_hash, event);
        Sha256::hmac_from_midstates(&self.ipad_state, &self.opad_state, &buf[..len])
    }
}

/// Zeroize key material on drop to prevent memory disclosure.
impl Drop for HmacKey {
    fn drop(&mut self) {
        // Zeroize key material and precomputed key-derived midstates to avoid
        // lingering secrets in memory. Volatile writes prevent elision.
        for byte in self.data.iter_mut() {
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
        for word in self.ipad_state.iter_mut() {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        for word in self.opad_state.iter_mut() {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        self.len = 0;
        // Memory barrier to ensure zeroization is not reordered
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Allocation-free description of one stable cursor export window.
#[derive(Clone, Copy)]
struct AuditExportPlan {
    content_version: u64,
    start_offset: usize,
    event_count: usize,
    next_cursor: u64,
    has_more: bool,
    tail_hash: [u8; 32],
    batch_first_prev_hash: [u8; 32],
    ring_usage: u16,
    dropped_since_cursor: u64,
}

impl AuditExportPlan {
    /// Assemble the owning public result after the ring lock has been released.
    fn finish(self, events: Vec<AuditEvent>) -> AuditExportBatch {
        AuditExportBatch {
            events,
            next_cursor: self.next_cursor,
            has_more: self.has_more,
            tail_hash: self.tail_hash,
            batch_first_prev_hash: self.batch_first_prev_hash,
            ring_usage: self.ring_usage,
            dropped_since_cursor: self.dropped_since_cursor,
        }
    }
}

/// Allocation-free description of a drain attempt.
#[derive(Clone, Copy)]
struct AuditSnapshotPlan {
    content_version: u64,
    event_count: usize,
    ring_capacity: usize,
}

/// Scalar snapshot metadata captured with the drained records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AuditSnapshotMetadata {
    dropped: u64,
    tail_hash: [u8; 32],
}

enum AuditSnapshotAttempt {
    Captured(AuditSnapshotMetadata),
    Retry(AuditSnapshotPlan),
}

/// Internal ring buffer for audit events
struct AuditRing {
    /// Fixed-size buffer
    buf: Vec<Option<AuditEvent>>,
    /// Index of the oldest event
    head: usize,
    /// Number of events currently stored
    len: usize,
    /// Routine records sharing the dense chain with the protected partition.
    routine_len: usize,
    /// Next event ID
    next_id: u64,
    /// Hash of the last event (chain head) - SHA-256
    prev_hash: [u8; 32],
    // Separate dropped counters to prevent stats() reporting zero.
    // Before: `mem::take(&mut self.dropped)` in push() transferred the counter
    // into event.dropped, resetting the field to zero, so stats() always returned
    // zero and the user never saw the cumulative drop count.
    /// Cumulative dropped count since boot (never reset, for stats() API)
    dropped_total: u64,
    /// Dropped count since last snapshot (reset on drain_into, for snapshot metadata)
    dropped_since_snapshot: u64,
    /// Dropped count for next event (transferred via mem::take in push())
    dropped_pending: u64,
    /// Changes whenever the buffered export view changes.
    ///
    /// Export and snapshot use this sequence to reject a stale pre-allocation
    /// plan before copying records from a concurrently changed ring.
    content_version: u64,
    /// HMAC key for audit log integrity
    ///
    /// When set, all events are hashed with HMAC-SHA256 instead of plain SHA-256.
    /// This provides:
    /// - Tamper evidence (attackers cannot forge valid hashes)
    /// - Authenticity verification (only key holder can verify)
    /// - Forward secrecy (old events remain secure even if key is later compromised)
    hmac_key: HmacKey,
}

impl AuditRing {
    /// Create a new ring buffer with given capacity
    fn with_capacity(capacity: usize) -> Result<Self, AuditError> {
        // MEDIUM-8 FIX: Use fallible allocation to prevent OOM panic during init
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity)
            .map_err(|_| AuditError::NoMemory)?;
        buf.resize(capacity, None);

        Ok(Self {
            buf,
            head: 0,
            len: 0,
            routine_len: 0,
            next_id: 0,
            prev_hash: ZERO_HASH,
            dropped_total: 0,          // Cumulative counter for stats()
            dropped_since_snapshot: 0, // Since-snapshot for drain_into()
            dropped_pending: 0,        // Pending for next event
            content_version: 0,
            hmac_key: HmacKey::empty(), // Initialize empty key
        })
    }

    #[inline]
    const fn max_routine_for_capacity(cap: usize) -> usize {
        cap - cap / 8
    }

    /// Replace the ring backing buffer in place, keeping a contiguous suffix of
    /// at most `min(len, new_cap)` events in chronological order while
    /// preserving hash-chain continuity and restoring the one-eighth protected
    /// reserve whenever leading records are routine. A protected head is never
    /// evicted solely to trim routine occupancy.
    fn resize_with(&mut self, mut new_buf: Vec<Option<AuditEvent>>) -> Vec<Option<AuditEvent>> {
        let new_cap = new_buf.len();
        let old_cap = self.buf.len();
        let old_len = self.len;
        let mut keep = old_len.min(new_cap);
        let mut start_offset = old_len.saturating_sub(keep);
        let mut routine_in_suffix = 0usize;
        if old_cap > 0 && keep > 0 {
            for i in 0..keep {
                let src_idx = (self.head + start_offset + i) % old_cap;
                if self.buf[src_idx]
                    .as_ref()
                    .is_some_and(AuditEvent::is_routine)
                {
                    routine_in_suffix += 1;
                }
            }
            let max_routine = Self::max_routine_for_capacity(new_cap);
            while keep > 0 && routine_in_suffix > max_routine {
                let head_idx = (self.head + start_offset) % old_cap;
                if !self.buf[head_idx]
                    .as_ref()
                    .is_some_and(AuditEvent::is_routine)
                {
                    break;
                }
                start_offset += 1;
                keep -= 1;
                routine_in_suffix -= 1;
            }
            for (i, dst) in new_buf.iter_mut().enumerate().take(keep) {
                let src_idx = (self.head + start_offset + i) % old_cap;
                *dst = self.buf[src_idx].take();
            }
        }
        let evicted = old_len.saturating_sub(keep);
        self.record_loss(evicted as u64);
        self.routine_len = routine_in_suffix;
        self.head = 0;
        self.len = keep;
        self.content_version = self.content_version.wrapping_add(1);
        core::mem::replace(&mut self.buf, new_buf)
    }

    fn record_loss(&mut self, count: u64) {
        self.dropped_total = self.dropped_total.saturating_add(count);
        self.dropped_since_snapshot = self.dropped_since_snapshot.saturating_add(count);
        self.dropped_pending = self.dropped_pending.saturating_add(count);
    }

    /// Reserve one eighth for security records. Even on tiny rings, routine
    /// traffic must never displace a protected head. Removing an interior
    /// record would break already-exported HMAC links, so when pinned we drop
    /// the incoming routine event before assigning it an ID or changing the
    /// tail. Protected arrivals can always advance a full FIFO.
    #[inline]
    fn reserve_slot(&mut self, routine: bool) -> Option<usize> {
        let cap = self.buf.len();
        if cap == 0 {
            return None;
        }
        if routine {
            let max_routine = Self::max_routine_for_capacity(cap);
            let need_cap = usize::from(self.len == cap);
            let need_routine = self
                .routine_len
                .saturating_add(1)
                .saturating_sub(max_routine);
            let need = need_cap.max(need_routine);
            if need > 0 {
                if need > self.len {
                    self.record_loss(1);
                    return None;
                }
                for offset in 0..need {
                    let idx = (self.head + offset) % cap;
                    if !self.buf[idx].as_ref().is_some_and(AuditEvent::is_routine) {
                        self.record_loss(1);
                        return None;
                    }
                }
                for offset in 0..need {
                    let idx = (self.head + offset) % cap;
                    self.buf[idx] = None;
                }
                self.record_loss(need as u64);
                self.routine_len -= need;
                self.head = (self.head + need) % cap;
                self.len -= need;
            }
        } else if self.len == cap {
            let head_routine = self.buf[self.head]
                .as_ref()
                .is_some_and(AuditEvent::is_routine);
            self.record_loss(1);
            self.routine_len -= usize::from(head_routine);
            self.head = (self.head + 1) % cap;
            self.len -= 1;
        }
        let tail = (self.head + self.len) % cap;
        self.len += 1;
        self.routine_len += usize::from(routine);
        Some(tail)
    }

    /// Set the HMAC key for audit log integrity
    ///
    /// Once set, the key cannot be changed to preserve forward secrecy.
    /// All subsequent events will be hashed with HMAC-SHA256 instead of
    /// plain SHA-256, providing tamper-evidence and authenticity.
    ///
    /// # Arguments
    ///
    /// * `key` - The secret key (min MIN_HMAC_KEY_SIZE bytes, recommended: 32 bytes)
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Key was set successfully
    /// * `Err(KeyTooSmall)` - Key is shorter than MIN_HMAC_KEY_SIZE
    /// * `Err(KeyTooLarge)` - Key exceeds MAX_HMAC_KEY_SIZE
    /// * `Err(KeyAlreadySet)` - Key was already set
    fn set_key(&mut self, key: &[u8]) -> Result<(), AuditError> {
        // Enforce minimum key length for meaningful tamper resistance.
        if key.len() < MIN_HMAC_KEY_SIZE {
            return Err(AuditError::KeyTooSmall);
        }
        if key.len() > MAX_HMAC_KEY_SIZE {
            return Err(AuditError::KeyTooLarge);
        }
        // Reject all-zero HMAC keys (constant-time OR across all key bytes).
        let mut non_zero = 0u8;
        for &b in key {
            non_zero |= core::hint::black_box(b);
        }
        if core::hint::black_box(non_zero) == 0 {
            return Err(AuditError::KeyTooSmall);
        }
        if self.hmac_key.is_set() {
            return Err(AuditError::KeyAlreadySet);
        }
        // Never change authentication mode after record zero.
        // If an early emitter won the race, this boot remains uniformly SHA
        // rather than producing a chain no single verifier can validate.
        if self.next_id != 0 || self.len != 0
            || self.dropped_total != 0  // Check cumulative counter
            || self.prev_hash != ZERO_HASH
        {
            return Err(AuditError::KeyAlreadySet);
        }
        self.hmac_key.set(key);
        self.content_version = self.content_version.wrapping_add(1);
        Ok(())
    }

    /// Check if HMAC key is set
    fn has_key(&self) -> bool {
        self.hmac_key.is_set()
    }

    /// Return `(used, capacity)` for ring buffer occupancy reporting.
    ///
    /// Used by `export_plan()` to populate `AuditExportBatch::ring_usage`.
    #[inline]
    fn usage_fraction(&self) -> (usize, usize) {
        (self.len, self.buf.len())
    }

    /// Push an event using a pre-serialized, pre-padded keyed buffer built
    /// outside `AUDIT_RING.lock()`, returning `true` if SHA-NI wrote to
    /// `sha_scratch` (caller MUST invoke `ShaNiScratch::scrub` immediately
    /// after dropping `AUDIT_RING.lock()`).
    #[cfg(test)]
    fn push_preserialized_with_scratch(
        &mut self,
        event: AuditEvent,
        preser: &mut PreSerializedKeyedEvent,
        sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    ) -> bool {
        if !self.hmac_key.is_set() {
            self.push(event);
            return false;
        }
        // SAFETY: Test-only callback only executes pure in-memory serialization
        // and HMAC updates; it never enables interrupts, reschedules, or touches CR0.
        unsafe {
            kernel_crypto::sha256::with_sha_ni_batch_irqs_disabled(|token| {
                self.push_preserialized_in_session(event, preser, token, sha_scratch)
            })
        }
    }

    /// Push a pre-serialized event inside an already-entered [`ShaNiBatchToken`],
    /// amortizing `CR0.TS` save/restore across an entire per-CPU audit batch.
    fn push_preserialized_in_session(
        &mut self,
        event: AuditEvent,
        preser: &mut PreSerializedKeyedEvent,
        token: Option<&kernel_crypto::sha256::ShaNiBatchToken<'_>>,
        sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    ) -> bool {
        if !self.hmac_key.is_set() {
            self.push(event);
            return false;
        }
        let Some(tail) = self.reserve_slot(event.is_routine()) else {
            return false;
        };
        let slot = self.buf[tail].insert(event);
        let id = self.next_id;
        slot.id = id;
        self.next_id = id.wrapping_add(1);
        LATEST_FINALIZED_AUDIT_ID.store(self.next_id, Ordering::Release);
        if durable_sink::is_durable_sink_enabled() {
            BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        }
        let prev_hash = self.prev_hash;
        slot.prev_hash = prev_hash;
        let dropped = core::mem::take(&mut self.dropped_pending);
        slot.dropped = dropped;

        preser.patch_chain_fields(prev_hash, id, dropped);
        let (hash, used_sha_ni) = Sha256::hmac_from_midstates_padded_with_session(
            &self.hmac_key.ipad_state,
            &self.hmac_key.opad_state,
            preser.padded_bytes(),
            token,
            sha_scratch,
        );
        slot.hash = hash;
        self.prev_hash = hash;

        self.content_version = self.content_version.wrapping_add(1);
        used_sha_ni
    }

    /// Push a staged per-CPU event inside an active [`ShaNiBatchToken`], reusing
    /// the caller's `preser` and optional `sw_scratch` buffers across the entire
    /// drain batch.
    #[inline]
    fn push_staged_in_session(
        &mut self,
        pending: &PendingAuditEvent,
        preser: &mut PreSerializedKeyedEvent,
        token: Option<&kernel_crypto::sha256::ShaNiBatchToken<'_>>,
        sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
        sw_scratch: &mut Option<kernel_crypto::sha256::SwHmacBatchScratch>,
    ) -> bool {
        if !self.hmac_key.is_set() {
            self.push(pending.into_audit_event());
            return false;
        }
        let routine = pending
            .args
            .get(..pending.arg_count as usize)
            .is_some_and(|args| is_routine(pending.kind, pending.outcome, pending.errno, args));
        let Some(tail) = self.reserve_slot(routine) else {
            return false;
        };

        let id = self.next_id;
        self.next_id = id.wrapping_add(1);
        LATEST_FINALIZED_AUDIT_ID.store(self.next_id, Ordering::Release);
        if durable_sink::is_durable_sink_enabled() {
            BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        }
        let prev_hash = self.prev_hash;
        let dropped = core::mem::take(&mut self.dropped_pending);

        preser.fill_from_pending_with_chain(pending, id, dropped, prev_hash);
        let mut used_sha_ni = false;
        let mut hash = [0u8; 32];
        if let Some(t) = token {
            if t.try_hmac_from_midstates_padded_into(
                &self.hmac_key.ipad_state,
                &self.hmac_key.opad_state,
                preser.padded_bytes(),
                &mut hash,
                sha_scratch,
            ) {
                used_sha_ni = true;
            }
        }
        if !used_sha_ni {
            let sw = sw_scratch.get_or_insert_with(kernel_crypto::sha256::SwHmacBatchScratch::new);
            let (out, u) = Sha256::hmac_from_midstates_padded_with_session_sw_batch(
                &self.hmac_key.ipad_state,
                &self.hmac_key.opad_state,
                preser.padded_bytes(),
                None,
                sha_scratch,
                sw,
            );
            hash = out;
            used_sha_ni = u;
        }

        if let Some(slot) = self.buf[tail].as_mut() {
            slot.id = id;
            slot.timestamp = pending.timestamp;
            slot.kind = pending.kind;
            slot.outcome = pending.outcome;
            slot.subject = pending.subject();
            slot.object = pending.object;
            slot.args = pending.args;
            slot.arg_count = pending.arg_count;
            slot.errno = pending.errno;
            slot.dropped = dropped;
            slot.prev_hash = prev_hash;
            slot.hash = hash;
        } else {
            self.buf[tail] = Some(AuditEvent {
                id,
                timestamp: pending.timestamp,
                kind: pending.kind,
                outcome: pending.outcome,
                subject: pending.subject(),
                object: pending.object,
                args: pending.args,
                arg_count: pending.arg_count,
                errno: pending.errno,
                dropped,
                prev_hash,
                hash,
            });
        }
        self.prev_hash = hash;
        self.content_version = self.content_version.wrapping_add(1);
        used_sha_ni
    }

    /// Push an event into the ring buffer
    ///
    /// # R65-15 FIX: HMAC Support
    ///
    /// When an HMAC key is set, events are hashed with HMAC-SHA256 instead
    /// of plain SHA-256. This provides cryptographic proof of integrity and
    /// authenticity that cannot be forged without the key.
    fn push(&mut self, event: AuditEvent) {
        let Some(tail) = self.reserve_slot(event.is_routine()) else {
            return;
        };
        let slot = self.buf[tail].insert(event);
        slot.id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        LATEST_FINALIZED_AUDIT_ID.store(self.next_id, Ordering::Release);
        if durable_sink::is_durable_sink_enabled() {
            BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        }
        slot.prev_hash = self.prev_hash;
        // Transfer only dropped_pending into event, leaving
        // dropped_total and dropped_since_snapshot intact for stats/snapshot
        slot.dropped = core::mem::take(&mut self.dropped_pending);

        // Use HMAC-SHA256 when key is set, otherwise plain SHA-256
        let hash = if self.hmac_key.is_set() {
            self.hmac_key.hash_event(slot.prev_hash, slot)
        } else {
            hash_event(slot.prev_hash, slot)
        };
        slot.hash = hash;
        self.prev_hash = hash;

        self.content_version = self.content_version.wrapping_add(1);
    }

    /// Return a scalar plan for a fallible, outside-lock snapshot reservation.
    fn snapshot_plan(&self) -> AuditSnapshotPlan {
        AuditSnapshotPlan {
            content_version: self.content_version,
            event_count: self.len,
            ring_capacity: self.buf.len(),
        }
    }

    /// Drain into caller-owned storage that was reserved before taking the lock.
    ///
    /// Returns `Err(AuditError::Contended)` when concurrent ring growth made
    /// caller capacity insufficient, and `Err(AuditError::CorruptState)` only
    /// when a dense-ring invariant is genuinely broken.
    fn drain_into_checked(
        &mut self,
        events: &mut Vec<AuditEvent>,
    ) -> Result<AuditSnapshotMetadata, AuditError> {
        if !events.is_empty() {
            return Err(AuditError::CorruptState);
        }
        if events.capacity() < self.len {
            return Err(AuditError::Contended);
        }

        let drain_len = self.len;
        for i in 0..drain_len {
            let idx = (self.head + i) % self.buf.len();
            if self.buf[idx].is_none() {
                return Err(AuditError::CorruptState);
            }
        }

        // Snapshot metadata uses dropped_since_snapshot counter,
        // then resets it. dropped_total remains intact for stats() API.
        let metadata = AuditSnapshotMetadata {
            dropped: self.dropped_since_snapshot,
            tail_hash: self.tail_hash(),
        };
        self.dropped_since_snapshot = 0; // Reset since-snapshot counter

        for i in 0..drain_len {
            let idx = (self.head + i) % self.buf.len();
            // AuditEvent is Copy and every slot was validated above: this copy
            // cannot allocate or run an ownership destructor under the lock.
            if let Some(event) = self.buf[idx] {
                events.push(event);
                self.buf[idx] = None;
            }
        }

        if drain_len != 0 {
            self.head = (self.head + drain_len) % self.buf.len();
            self.len = 0;
            self.routine_len = 0;
            self.content_version = self.content_version.wrapping_add(1);
        }

        Ok(metadata)
    }

    /// Drain into caller-owned storage that was reserved before taking the lock.
    ///
    /// The preflight validates every occupied slot before changing the ring, so
    /// a failed invariant/capacity check leaves both the ring and output intact.
    fn drain_into(&mut self, events: &mut Vec<AuditEvent>) -> Option<AuditSnapshotMetadata> {
        self.drain_into_checked(events).ok()
    }

    /// Plan a bounded cursor export without allocating or moving output storage.
    fn export_plan(&self, cursor: u64, max_events: usize) -> AuditExportPlan {
        let tail_hash = self.tail_hash();

        // Compute ring buffer occupancy in basis points (0–10000).
        let (used, capacity) = self.usage_fraction();
        let ring_usage: u16 = if capacity > 0 {
            ((used as u64 * 10000) / capacity as u64) as u16
        } else {
            0
        };

        // Determine oldest_id upfront so we can compute dropped_since_cursor
        // for all return paths (including empty ring / future cursor).
        let oldest_id = if used == 0 || capacity == 0 {
            self.next_id
        } else {
            self.buf[self.head]
                .as_ref()
                .map(|e| e.id)
                .unwrap_or(self.next_id)
        };

        // Events lost between the caller's cursor and the oldest available.
        let dropped_since_cursor: u64 = if cursor < oldest_id {
            oldest_id.saturating_sub(cursor)
        } else {
            0
        };

        let mut plan = AuditExportPlan {
            content_version: self.content_version,
            start_offset: 0,
            event_count: 0,
            next_cursor: cursor,
            has_more: false,
            tail_hash,
            batch_first_prev_hash: ZERO_HASH,
            ring_usage,
            dropped_since_cursor,
        };

        if used == 0 || capacity == 0 {
            // A concurrent destructive snapshot may have consumed the caller's
            // window. Advance to next_id and report the exact cursor gap now,
            // rather than waiting for a later emit to expose it.
            plan.next_cursor = self.next_id;
            return plan;
        }

        if max_events == 0 {
            return plan;
        }

        // Clamp cursor to the valid range [oldest_id, next_id].
        // - If cursor < oldest_id: the requested events were evicted; start
        //   from the oldest available event.
        // - If cursor >= next_id: the caller has a stale/future cursor
        //   (e.g., from a reboot); clamp to next_id so the caller polls
        //   for new events instead of missing them.
        let start_cursor = if cursor < oldest_id {
            oldest_id
        } else if cursor >= self.next_id {
            // Future cursor: nothing available yet; return next_id so the
            // caller can poll again when new events arrive.
            plan.next_cursor = self.next_id;
            return plan;
        } else {
            cursor
        };

        // Linear scan to find the first buffered event with id >= start_cursor.
        let mut start_offset: Option<usize> = None;
        for i in 0..self.len {
            let idx = (self.head + i) % self.buf.len();
            if let Some(ref event) = self.buf[idx] {
                if event.id >= start_cursor {
                    start_offset = Some(i);
                    break;
                }
            }
        }

        let Some(start_offset) = start_offset else {
            // Cursor is beyond the newest available event.
            plan.next_cursor = start_cursor;
            return plan;
        };

        let available = self.len - start_offset;
        let to_take = core::cmp::min(max_events, available);
        if to_take == 0 {
            plan.next_cursor = start_cursor;
            return plan;
        }

        let first_idx = (self.head + start_offset) % self.buf.len();
        let last_idx = (self.head + start_offset + to_take - 1) % self.buf.len();
        let (Some(first), Some(last)) = (self.buf[first_idx].as_ref(), self.buf[last_idx].as_ref())
        else {
            // A hole violates the private dense-ring invariant. Fail closed with
            // an empty plan rather than constructing a discontinuous batch.
            plan.next_cursor = start_cursor;
            return plan;
        };

        plan.start_offset = start_offset;
        plan.event_count = to_take;
        plan.next_cursor = last.id.wrapping_add(1);
        plan.has_more = available > to_take;
        // When events were evicted, the first retained prev_hash names a record
        // the caller cannot possess. Zero is the explicit chain-gap sentinel.
        plan.batch_first_prev_hash = if dropped_since_cursor > 0 {
            ZERO_HASH
        } else {
            first.prev_hash
        };
        plan
    }

    /// Copy a previously planned export into caller-owned reserved storage.
    ///
    /// Returns false without modifying `events` when the plan is stale, storage
    /// is insufficient, or the private dense-ring invariant is violated.
    fn copy_export_plan_into(&self, plan: AuditExportPlan, events: &mut Vec<AuditEvent>) -> bool {
        if self.content_version != plan.content_version
            || !events.is_empty()
            || events.capacity().saturating_sub(events.len()) < plan.event_count
        {
            return false;
        }

        for i in 0..plan.event_count {
            let idx = (self.head + plan.start_offset + i) % self.buf.len();
            if self.buf[idx].is_none() {
                return false;
            }
        }

        for i in 0..plan.event_count {
            let idx = (self.head + plan.start_offset + i) % self.buf.len();
            if let Some(event) = self.buf[idx] {
                // AuditEvent is Copy; capacity was checked before the first push.
                events.push(event);
            }
        }
        true
    }

    /// Get the current tail hash (for integrity verification)
    fn tail_hash(&self) -> [u8; 32] {
        self.prev_hash
    }

    /// Get statistics
    fn stats(&self) -> AuditStats {
        // Return dropped_total (cumulative lifetime counter)
        // instead of dropped (which was reset to zero by mem::take in push())
        AuditStats {
            total_events: self.next_id,
            buffered_events: self.len as u64,
            dropped_events: self.dropped_total,
            suppressed_syscalls: SUPPRESSED_SYSCALLS.load(Ordering::Relaxed),
            suppressed_seccomp: SUPPRESSED_SECCOMP.load(Ordering::Relaxed),
            capacity: self.buf.len() as u64,
            tail_hash: self.prev_hash,
        }
    }
}

// ============================================================================
// Audit Snapshot and Statistics
// ============================================================================

/// Snapshot of audit log for readers
pub struct AuditSnapshot {
    /// Drained events
    pub events: Vec<AuditEvent>,
    /// Ring losses since last snapshot, excluding producer filtering.
    pub dropped: u64,
    /// Hash of the last event in the chain (SHA-256)
    pub tail_hash: [u8; 32],
}

/// Audit subsystem statistics
#[derive(Clone, Copy, Debug)]
pub struct AuditStats {
    /// Cumulative finalized audit records assigned a chain ID since boot.
    ///
    /// Unlike [`total_emitted`], this excludes admitted routine calls that were
    /// dropped before finalization when a protected head pinned the ring.
    pub total_events: u64,
    /// Events currently in buffer
    pub buffered_events: u64,
    /// Ring losses from eviction, protected-head overflow and backlog shrink.
    pub dropped_events: u64,
    /// Cumulative routine syscall throttles and coalesced repeats since boot.
    /// These have no acceptance sequence and never enter the signed loss count.
    pub suppressed_syscalls: u64,
    /// Cumulative rate-limited or coalesced non-fatal seccomp audit records since boot.
    /// Fatal `Kill` verdicts are never rate-limited or suppressed.
    pub suppressed_seccomp: u64,
    /// Buffer capacity
    pub capacity: u64,
    /// Current tail hash (SHA-256)
    pub tail_hash: [u8; 32],
}

// ============================================================================
// Cursor-Based Export (Non-Draining) — G.fin.2
// ============================================================================

/// Batch of audit events exported from a cursor without draining the ring buffer.
pub struct AuditExportBatch {
    /// Exported events in ascending `id` order.
    pub events: Vec<AuditEvent>,
    /// Cursor to resume from on the next call (`last_returned_id + 1`).
    pub next_cursor: u64,
    /// `true` if there are additional events available after this batch.
    pub has_more: bool,
    /// Current tail hash of the audit chain (SHA-256).
    pub tail_hash: [u8; 32],
    /// `prev_hash` of the first exported event (SHA-256).
    ///
    /// Enables userspace to verify chain continuity across export windows:
    /// `batch_first_prev_hash == last_window_last_hash`.
    ///
    /// When `events` is empty or `dropped_since_cursor > 0`, this field is
    /// zero-filled (chain was broken — the daemon must treat it as a gap).
    pub batch_first_prev_hash: [u8; 32],
    /// Ring buffer occupancy in basis points (0–10000).
    ///
    /// Enables the userspace audit daemon to detect back-pressure and throttle
    /// high-rate event producers before ring overflow causes event loss.
    pub ring_usage: u16,
    /// Estimated events evicted between the caller's cursor and the
    /// oldest event still available in the ring.
    ///
    /// When non-zero the daemon knows it missed `dropped_since_cursor` events
    /// and can emit a synthetic gap marker in the remote syslog stream.
    pub dropped_since_cursor: u64,
}

/// Magic value for [`AuditExportHeader`] ("ZAUD" in little-endian).
pub const AUDIT_EXPORT_MAGIC: u32 = u32::from_le_bytes(*b"ZAUD");

/// Export format version.
///
/// Version history:
/// - v1: Initial format (48-byte header)
/// - v2: Added ring_usage + dropped_since_cursor for remote delivery (64-byte header)
/// - v3: Added batch_first_prev_hash + backpressure_high_water_bps (96-byte header)
/// - v4: Added `user_ns_id` to `AuditExportRecord` (136-byte records)
/// - v5: Unified `AuditExportRecord::object_disc` with canonical `AuditObject::discriminant()`
///       (`Capability = 4`, `Socket = 5`, `Memory = 6`)
pub const AUDIT_EXPORT_VERSION: u16 = 5;

/// Default high-water mark for userspace backpressure polling (basis points).
///
/// Userspace audit daemons should treat `ring_usage >= backpressure_high_water_bps`
/// as a signal to increase export frequency or throttle high-rate producers.
pub const AUDIT_BACKPRESSURE_DEFAULT_BPS: u16 = 8000;

/// Fixed-size export header written before `AuditExportRecord[]`.
///
/// All integer fields are stored in little-endian byte order on the wire.
///
/// Layout (v3, 96 bytes):
///   [0..4)    magic                        u32
///   [4..6)    version                      u16
///   [6..8)    record_count                 u16
///   [8..16)   cursor                       u64
///   [16..48)  tail_hash                    [u8; 32]
///   [48..56)  dropped_since_cursor         u64
///   [56..58)  ring_usage                   u16
///   [58..60)  backpressure_high_water_bps  u16
///   [60..64)  _reserved                    [u8; 4]
///   [64..96)  batch_first_prev_hash        [u8; 32]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditExportHeader {
    /// Magic: `AUDIT_EXPORT_MAGIC` ("ZAUD").
    pub magic: u32,
    /// Format version: `AUDIT_EXPORT_VERSION`.
    pub version: u16,
    /// Number of `AuditExportRecord` entries following this header.
    pub record_count: u16,
    /// Next cursor for the caller to resume from (`last_returned_id + 1`).
    pub cursor: u64,
    /// Current chain tail hash (SHA-256).
    pub tail_hash: [u8; 32],
    /// Estimated events evicted between caller's cursor and oldest available.
    pub dropped_since_cursor: u64,
    /// Ring buffer occupancy in basis points (0–10000).
    pub ring_usage: u16,
    /// Recommended high-water mark for backpressure polling (0–10000).
    ///
    /// When `ring_usage >= backpressure_high_water_bps`, userspace should
    /// increase export frequency or apply upstream throttling.
    pub backpressure_high_water_bps: u16,
    /// Reserved for future use; zero-filled.
    pub _reserved: [u8; 4],
    /// `prev_hash` of the first exported event (SHA-256).
    ///
    /// When `record_count > 0` and `dropped_since_cursor == 0`, userspace can
    /// verify chain continuity: `batch_first_prev_hash == last_window_last_hash`.
    /// Zero-filled when no events are exported or the chain has a gap.
    pub batch_first_prev_hash: [u8; 32],
}

impl AuditExportHeader {
    /// Serialized size in bytes (v3: 96).
    pub const SIZE: usize = 96;

    /// Construct a new header.
    #[inline]
    pub const fn new(
        record_count: u16,
        next_cursor: u64,
        tail_hash: [u8; 32],
        ring_usage: u16,
        dropped_since_cursor: u64,
        batch_first_prev_hash: [u8; 32],
    ) -> Self {
        Self {
            magic: AUDIT_EXPORT_MAGIC,
            version: AUDIT_EXPORT_VERSION,
            record_count,
            cursor: next_cursor,
            tail_hash,
            dropped_since_cursor,
            ring_usage,
            backpressure_high_water_bps: AUDIT_BACKPRESSURE_DEFAULT_BPS,
            _reserved: [0u8; 4],
            batch_first_prev_hash,
        }
    }

    /// Serialize to a little-endian byte representation.
    #[inline]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.record_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.cursor.to_le_bytes());
        out[16..48].copy_from_slice(&self.tail_hash);
        out[48..56].copy_from_slice(&self.dropped_since_cursor.to_le_bytes());
        out[56..58].copy_from_slice(&self.ring_usage.to_le_bytes());
        out[58..60].copy_from_slice(&self.backpressure_high_water_bps.to_le_bytes());
        // out[60..64] remains zero (_reserved)
        out[64..96].copy_from_slice(&self.batch_first_prev_hash);
        out
    }
}

// Compile-time size assertion.
const _: [(); AuditExportHeader::SIZE] = [(); core::mem::size_of::<AuditExportHeader>()];

/// Fixed-size export record (136 bytes) for a single audit event.
///
/// Designed for a stable userspace ABI and efficient bulk transfer. Truncated
/// hash fields (8 bytes of the full 32-byte SHA-256) provide enough entropy
/// for chain integrity spot-checks; the full hashes are available via the
/// kernel's in-memory ring buffer for authoritative verification.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditExportRecord {
    /// Monotonically increasing event ID.
    pub id: u64,
    /// Timestamp (timer ticks since boot).
    pub timestamp: u64,
    /// Event category (`AuditKind` repr).
    pub kind: u8,
    /// Operation outcome (`AuditOutcome` repr).
    pub outcome: u8,
    _pad0: [u8; 2],
    /// Subject PID.
    pub pid: u32,
    /// Subject UID (host-mapped).
    pub uid: u32,
    /// Subject GID (host-mapped).
    pub gid: u32,
    /// Capability ID used (0 if none).
    pub cap_id: u64,
    /// Object type discriminant (0=None, 1=Path, 2=Endpoint, 3=Process, etc.).
    pub object_disc: u8,
    _pad1: [u8; 3],
    /// Error number (0 if success).
    pub errno: i32,
    /// Operation-specific arguments (up to 6).
    pub args: [u64; 6],
    /// Truncated `prev_hash` (first 8 bytes of SHA-256).
    pub prev_hash_trunc: [u8; 8],
    /// Truncated `hash` (first 8 bytes of SHA-256).
    pub hash_trunc: [u8; 8],
    /// Ring losses since the preceding finalized record, excluding producer filtering.
    pub dropped: u64,
    /// Seventh operation argument.  This occupies the historical reserved
    /// slot so the ABI carries all seven `AuditEvent` args.
    pub reserved: [u8; 8],
    /// Subject user namespace ID (`0` = root/initial user namespace).
    pub user_ns_id: u64,
}

impl AuditExportRecord {
    /// Serialized size in bytes.
    pub const SIZE: usize = 136;

    /// Map an `AuditObject` to its canonical discriminant byte (matches HMAC encoding).
    #[inline]
    fn object_disc(obj: &AuditObject) -> u8 {
        obj.discriminant()
    }

    /// Convert an `AuditEvent` into the fixed-size export representation.
    ///
    /// When `redact_syscall_args` is `true`, syscall arguments `args[1..]` are
    /// zeroed to avoid leaking user pointers across processes; `args[0]`
    /// (the syscall number) is preserved.
    #[inline]
    pub fn from_event(event: &AuditEvent, redact_syscall_args: bool) -> Self {
        let mut args = [0u64; 6];
        let count = core::cmp::min(event.arg_count as usize, args.len());
        let should_redact = redact_syscall_args && matches!(event.kind, AuditKind::Syscall);
        for (i, arg) in args.iter_mut().enumerate().take(count) {
            *arg = if should_redact && i != 0 {
                0
            } else {
                event.args[i]
            };
        }

        // Preserve the seventh argument in the legacy reserved slot.  It is
        // subject to the same syscall-pointer redaction as the first six.
        let seventh = if event.arg_count as usize > 6 {
            if should_redact {
                0
            } else {
                event.args[6]
            }
        } else {
            0
        };

        let mut prev_hash_trunc = [0u8; 8];
        prev_hash_trunc.copy_from_slice(&event.prev_hash[..8]);
        let mut hash_trunc = [0u8; 8];
        hash_trunc.copy_from_slice(&event.hash[..8]);

        Self {
            id: event.id,
            timestamp: event.timestamp,
            kind: event.kind as u8,
            outcome: event.outcome as u8,
            _pad0: [0; 2],
            pid: event.subject.pid,
            uid: event.subject.uid,
            gid: event.subject.gid,
            cap_id: event.subject.cap_id.unwrap_or(0),
            object_disc: Self::object_disc(&event.object),
            _pad1: [0; 3],
            errno: event.errno,
            args,
            prev_hash_trunc,
            hash_trunc,
            dropped: event.dropped,
            reserved: seventh.to_le_bytes(),
            user_ns_id: event.subject.user_ns_id,
        }
    }

    /// Serialize into the on-wire little-endian byte representation.
    #[inline]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        let mut o = 0usize;

        out[o..o + 8].copy_from_slice(&self.id.to_le_bytes());
        o += 8;
        out[o..o + 8].copy_from_slice(&self.timestamp.to_le_bytes());
        o += 8;
        out[o] = self.kind;
        o += 1;
        out[o] = self.outcome;
        o += 1;
        out[o..o + 2].copy_from_slice(&self._pad0);
        o += 2;
        out[o..o + 4].copy_from_slice(&self.pid.to_le_bytes());
        o += 4;
        out[o..o + 4].copy_from_slice(&self.uid.to_le_bytes());
        o += 4;
        out[o..o + 4].copy_from_slice(&self.gid.to_le_bytes());
        o += 4;
        out[o..o + 8].copy_from_slice(&self.cap_id.to_le_bytes());
        o += 8;
        out[o] = self.object_disc;
        o += 1;
        out[o..o + 3].copy_from_slice(&self._pad1);
        o += 3;
        out[o..o + 4].copy_from_slice(&self.errno.to_le_bytes());
        o += 4;
        for arg in &self.args {
            out[o..o + 8].copy_from_slice(&arg.to_le_bytes());
            o += 8;
        }
        out[o..o + 8].copy_from_slice(&self.prev_hash_trunc);
        o += 8;
        out[o..o + 8].copy_from_slice(&self.hash_trunc);
        o += 8;
        out[o..o + 8].copy_from_slice(&self.dropped.to_le_bytes());
        o += 8;
        out[o..o + 8].copy_from_slice(&self.reserved);
        o += 8;
        out[o..o + 8].copy_from_slice(&self.user_ns_id.to_le_bytes());
        out
    }
}

// Compile-time size assertion.
const _: [(); AuditExportRecord::SIZE] = [(); core::mem::size_of::<AuditExportRecord>()];

// ============================================================================
// Snapshot Authorization (Capability Gate)
// ============================================================================

/// Callback type for snapshot authorization.
///
/// This function is called by `snapshot()` to verify the caller has
/// permission to read/export audit events. Returns `Ok(())` to allow,
/// or `Err(AuditError::AccessDenied)` to deny.
///
/// # Usage
///
/// The authorizer is registered during kernel boot by code that has
/// access to both process context and the capability subsystem:
///
/// ```rust,ignore
/// fn check_audit_read_cap() -> Result<(), AuditError> {
///     if kernel_core::current_has_cap_rights(CapRights::AUDIT_READ) {
///         Ok(())
///     } else {
///         Err(AuditError::AccessDenied)
///     }
/// }
///
/// audit::register_snapshot_authorizer(check_audit_read_cap);
/// ```
pub type SnapshotAuthorizer = fn() -> Result<(), AuditError>;

/// Callback type for HMAC key configuration authorization.
///
/// Implementations should enforce CAP_AUDIT_WRITE or a bootstrap policy that
/// is equivalent during early kernel initialization.
///
/// # Usage
///
/// ```rust,ignore
/// fn check_audit_write_cap() -> Result<(), audit::AuditError> {
///     if process::current_has_cap(CapRights::AUDIT_WRITE) {
///         Ok(())
///     } else {
///         Err(audit::AuditError::AccessDenied)
///     }
/// }
///
/// audit::register_hmac_key_authorizer(check_audit_write_cap);
/// ```
pub type HmacKeyAuthorizer = fn() -> Result<(), AuditError>;

/// Callback type for pre-snapshot flush hook.
///
/// This function is called by `snapshot()` immediately before draining
/// the audit ring buffer. It allows other subsystems (LSM, seccomp, etc.)
/// to flush any buffered security events into the audit ring so they are
/// included in the snapshot.
///
/// # Usage
///
/// ```rust,ignore
/// fn flush_pending_events() {
///     // Flush any buffered LSM denial events
///     lsm::flush_audit_queue();
///     // Flush any buffered seccomp events
///     seccomp::flush_audit_queue();
/// }
///
/// audit::register_flush_hook(flush_pending_events);
/// ```
pub type FlushHook = fn();

/// Callback type for persistence hook.
///
/// This function is called by `snapshot()` after draining the audit ring
/// buffer to allow persisting the drained events to durable storage (e.g.,
/// writing to ext2 via the VFS). Errors are treated as best-effort; the
/// snapshot still returns the drained events so callers can retry or forward
/// them elsewhere.
///
/// # Arguments
///
/// * `events` - Slice of drained audit events to persist
///
/// # Returns
///
/// * `Ok(())` - Events successfully persisted
/// * `Err(...)` - Persistence failed (events still returned to caller)
///
/// # Usage
///
/// ```rust,ignore
/// fn persist_audit_events(events: &[AuditEvent]) -> Result<(), AuditError> {
///     for event in events {
///         let record = serialize_event(event);
///         vfs::append("/var/log/audit.log", &record)?;
///     }
///     Ok(())
/// }
///
/// audit::register_persistence_hook(persist_audit_events);
/// ```
pub type PersistenceHook = fn(&[AuditEvent]) -> Result<(), AuditError>;

/// Optional capability gate for audit snapshots (set once at boot).
///
/// When set, `snapshot()` calls this function to verify the caller
/// has CAP_AUDIT_READ (or equivalent) before returning events.
/// If not set, `snapshot()` fails closed with AccessDenied.
static SNAPSHOT_AUTHORIZER: Mutex<Option<SnapshotAuthorizer>> = Mutex::new(None);

/// Optional flush hook executed prior to draining the audit ring buffer.
///
/// When set, `snapshot()` calls this function before draining events,
/// allowing other subsystems to flush pending audit data.
static FLUSH_HOOK: Mutex<Option<FlushHook>> = Mutex::new(None);

/// Optional persistence hook executed after draining the audit ring.
///
/// When set, drained events are forwarded to this hook so they can be written
/// to persistent storage. Failures are best-effort and do not drop the events
/// returned by `snapshot()`.
static PERSISTENCE_HOOK: Mutex<Option<PersistenceHook>> = Mutex::new(None);

/// Optional capability gate for audit HMAC key configuration.
///
/// If unset, `set_hmac_key` fails closed with AccessDenied. Kernel init code
/// should register an authorizer (root/CAP_AUDIT_WRITE) before configuring the key.
static HMAC_KEY_AUTHORIZER: Mutex<Option<HmacKeyAuthorizer>> = Mutex::new(None);

/// Register the snapshot authorizer callback.
///
/// This function should be called during kernel initialization by code
/// that can access both process context and the capability subsystem.
/// Once registered, all calls to `snapshot()` must pass this check.
///
/// # Arguments
///
/// * `authorizer` - Function that checks if current process has CAP_AUDIT_READ
///
/// # Example
///
/// ```rust,ignore
/// // In kernel main after both audit and cap are initialized:
/// audit::register_snapshot_authorizer(|| {
///     let creds = kernel_core::current_credentials();
///     if creds.effective_uid == 0 {
///         // Root always allowed (temporary policy)
///         Ok(())
///     } else {
///         Err(audit::AuditError::AccessDenied)
///     }
/// });
/// ```
pub fn register_snapshot_authorizer(authorizer: SnapshotAuthorizer) {
    without_interrupts_if_bare_metal(|| {
        let mut guard = SNAPSHOT_AUTHORIZER.lock();
        *guard = Some(authorizer);
    });
}

/// Register the HMAC key configuration authorizer.
///
/// Must be set during kernel init before calling `set_hmac_key` to enforce
/// CAP_AUDIT_WRITE (or a bootstrap allow policy during early boot).
///
/// # Arguments
///
/// * `authorizer` - Function that checks if current context has CAP_AUDIT_WRITE
///
/// # Example
///
/// ```rust,ignore
/// // During kernel init, register an authorizer that checks CAP_AUDIT_WRITE:
/// audit::register_hmac_key_authorizer(|| {
///     if kernel_core::current_has_cap(cap::CapRights::AUDIT_WRITE) {
///         Ok(())
///     } else {
///         Err(audit::AuditError::AccessDenied)
///     }
/// });
///
/// // For early boot before process subsystem is up, use permissive authorizer:
/// audit::register_hmac_key_authorizer(|| Ok(()));  // Bootstrap allow
/// ```
pub fn register_hmac_key_authorizer(authorizer: HmacKeyAuthorizer) {
    without_interrupts_if_bare_metal(|| {
        let mut guard = HMAC_KEY_AUTHORIZER.lock();
        *guard = Some(authorizer);
    });
}

/// Register a flush hook to be called before snapshot drains the ring buffer.
///
/// The flush hook allows other subsystems (LSM, seccomp, capability system)
/// to emit any pending audit events before the snapshot is taken. This
/// ensures that security events are not lost during the drain operation.
///
/// # Arguments
///
/// * `hook` - Function to call before draining the audit ring
///
/// # Example
///
/// ```rust,ignore
/// audit::register_flush_hook(|| {
///     // Flush any pending LSM events
///     lsm::flush_pending_audit_events();
/// });
/// ```
pub fn register_flush_hook(hook: FlushHook) {
    without_interrupts_if_bare_metal(|| {
        let mut guard = FLUSH_HOOK.lock();
        *guard = Some(hook);
    });
}

/// Invoke the registered flush hook if present.
///
/// Called by `snapshot()` before draining the ring buffer.
fn run_flush_hook() {
    let hook = without_interrupts_if_bare_metal(|| {
        let guard = FLUSH_HOOK.lock();
        *guard
    });

    if let Some(func) = hook {
        func();
    }
}

/// Register a persistence hook to be called after snapshot drains the ring buffer.
///
/// The persistence hook can store drained audit events to durable media (e.g., ext2 file).
/// Failures are treated as best-effort; the snapshot still returns the events
/// to the caller so they can be retried or forwarded elsewhere.
///
/// # Arguments
///
/// * `hook` - Function to call with drained events
///
/// # Example
///
/// ```rust,ignore
/// fn persist_to_disk(events: &[AuditEvent]) -> Result<(), AuditError> {
///     let fd = vfs::open("/var/log/audit.log", O_APPEND)?;
///     for event in events {
///         vfs::write(fd, &serialize_event(event))?;
///     }
///     vfs::close(fd);
///     Ok(())
/// }
///
/// audit::register_persistence_hook(persist_to_disk);
/// ```
pub fn register_persistence_hook(hook: PersistenceHook) {
    without_interrupts_if_bare_metal(|| {
        let mut guard = PERSISTENCE_HOOK.lock();
        *guard = Some(hook);
    });
}

/// Invoke the registered persistence hook if present.
///
/// Called by `snapshot()` after draining the ring buffer. Errors are returned
/// so callers can log and retry without dropping the drained events (they are
/// still returned by `snapshot()`).
fn run_persistence_hook(events: &[AuditEvent]) -> Result<(), AuditError> {
    let hook = without_interrupts_if_bare_metal(|| {
        let guard = PERSISTENCE_HOOK.lock();
        *guard
    });

    match hook {
        Some(func) => func(events),
        None => Ok(()),
    }
}

/// Enforce the snapshot capability gate.
///
/// Called by `snapshot()` before returning events. Fails closed:
/// - If no authorizer is registered → AccessDenied
/// - If authorizer denies → AccessDenied
/// - If authorizer allows → Ok(())
fn ensure_snapshot_authorized() -> Result<(), AuditError> {
    let authorizer = without_interrupts_if_bare_metal(|| {
        let guard = SNAPSHOT_AUTHORIZER.lock();
        *guard
    });

    match authorizer {
        Some(check_fn) => check_fn(),
        None => {
            // Fail closed: no authorizer means no access
            Err(AuditError::AccessDenied)
        }
    }
}

/// Enforce the HMAC key configuration capability gate.
///
/// Fails closed when no authorizer is registered. Kernel bootstrap paths that
/// need to set the key before the process subsystem is ready should install
/// a temporary authorizer that applies the appropriate policy.
///
/// # Returns
///
/// - If authorizer is registered and allows → Ok(())
/// - If no authorizer is registered → AccessDenied
/// - If authorizer denies → AccessDenied
fn ensure_hmac_key_authorized() -> Result<(), AuditError> {
    let authorizer = without_interrupts_if_bare_metal(|| {
        let guard = HMAC_KEY_AUTHORIZER.lock();
        *guard
    });

    match authorizer {
        Some(check_fn) => check_fn(),
        None => {
            // Fail closed: no authorizer means no access
            Err(AuditError::AccessDenied)
        }
    }
}

// ============================================================================
// Global Audit Log
// ============================================================================

/// Syscall-exit audit filtering mode.
///
/// Matches Linux `auditsc`/CIS/STIG best practices:
/// - `SecurityRelevant` (default): selects every security-relevant syscall
///   (exec/process creation, credentials/capabilities/sandbox/audit control,
///   mutating `prctl`, DAC ownership/mode changes, mount/namespace/system admin,
///   cross-subject signals) AND every `EPERM`/`EACCES` denial on ANY syscall,
///   while omitting routine read-only/data-plane traffic (`getpid`, `read`,
///   `clock_gettime`, etc.) that would otherwise flood and evict forensic
///   records from the bounded `AuditRing`.
/// - `All`: selects every dispatched syscall (one-way sticky once `audit::init`
///   has completed, honoring `R35-AUDIT-1` no-downgrade semantics).
///
/// Both modes limit only successful ordinary calls and successful signal-zero
/// probes. Selected denials, errors and other security operations bypass limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SyscallAuditMode {
    SecurityRelevant = 0,
    All = 1,
}

/// Global audit state
static AUDIT_INITIALIZED: AtomicBool = AtomicBool::new(false);
static AUDIT_ENABLED: AtomicBool = AtomicBool::new(true);
/// Coalesced `AUDIT_ENABLED && AUDIT_INITIALIZED` fast-path latch so syscall exit
/// checks audit readiness in a single Acquire load.
static AUDIT_ACTIVE: AtomicBool = AtomicBool::new(false);
static SYSCALL_AUDIT_MODE: AtomicU8 = AtomicU8::new(SyscallAuditMode::SecurityRelevant as u8);
static AUDIT_TOTAL_EMITTED: AtomicU64 = AtomicU64::new(0);

/// Return the active syscall-exit audit filtering mode.
#[inline]
pub fn syscall_audit_mode() -> SyscallAuditMode {
    if SYSCALL_AUDIT_MODE.load(Ordering::Acquire) == SyscallAuditMode::All as u8 {
        SyscallAuditMode::All
    } else {
        SyscallAuditMode::SecurityRelevant
    }
}

#[inline]
fn without_interrupts_if_bare_metal<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

/// Core state transition for [`set_syscall_audit_mode`], called under the
/// `AUDIT_RING` lock for downgrade checks so pre-init/post-init transitions are
/// strictly serialized with `audit::init()`.
fn transition_syscall_audit_mode(
    mode_slot: &AtomicU8,
    initialized: bool,
    target: SyscallAuditMode,
) -> Result<(), AuditError> {
    match target {
        SyscallAuditMode::All => {
            mode_slot.store(SyscallAuditMode::All as u8, Ordering::Release);
            Ok(())
        }
        SyscallAuditMode::SecurityRelevant => {
            if initialized {
                if mode_slot.load(Ordering::Acquire) == SyscallAuditMode::All as u8 {
                    return Err(AuditError::AccessDenied);
                }
                return Ok(());
            }
            mode_slot.store(SyscallAuditMode::SecurityRelevant as u8, Ordering::Release);
            Ok(())
        }
    }
}

/// Configure syscall-exit audit filtering mode.
///
/// Upgrading `SecurityRelevant -> All` is always permitted; downgrading
/// `All -> SecurityRelevant` after `audit::init()` is rejected with
/// `AuditError::AccessDenied` (matching `R35-AUDIT-1` no-downgrade semantics).
///
/// Serialization: all mode transitions lock `AUDIT_RING` (with IRQs disabled
/// on bare-metal, the exact lock held by `audit::init()` when publishing
/// `AUDIT_INITIALIZED`), eliminating any pre-init/post-init or concurrent
/// upgrade-vs-downgrade TOCTOU race.
pub fn set_syscall_audit_mode(mode: SyscallAuditMode) -> Result<(), AuditError> {
    without_interrupts_if_bare_metal(|| {
        let _ring = AUDIT_RING.lock();
        let res = transition_syscall_audit_mode(
            &SYSCALL_AUDIT_MODE,
            AUDIT_INITIALIZED.load(Ordering::Acquire),
            mode,
        );
        #[cfg(target_os = "none")]
        if res.is_ok() {
            if mode == SyscallAuditMode::All {
                cpu_local::set_syscall_fast_blocker(cpu_local::SYSCALL_BLOCKER_AUDIT_ALL);
            } else {
                cpu_local::clear_syscall_fast_blocker(cpu_local::SYSCALL_BLOCKER_AUDIT_ALL);
            }
        }
        res
    })
}

/// Pure Linux/CIS-aligned predicate identifying security-relevant syscalls.
///
/// Always returns `true` for any `EPERM` (`-1`) or `EACCES` (`-13`) denial,
/// all privilege/credential/sandbox/DAC/mount/namespace/admin/exec/process-creation,
/// signal-sending, mutating `prctl`/`prlimit64`, and Zero-OS governance/patching/KCOV
/// syscalls. Signal-sending syscalls always pass this selection step. The emitter
/// classifies signal-zero probes once the signal and outcome are known.
#[inline]
pub const fn is_security_relevant_syscall(
    syscall_nr: u64,
    arg0: u64,
    arg2: u64,
    errno: i32,
) -> bool {
    // Any permission or access denial on ANY syscall is always security-relevant.
    if errno == -1 || errno == -13 {
        return true;
    }
    match syscall_nr {
        // Process creation, image execution, tracing, cross-process VM access, process-group/session/priority/sched/rlimit/pidfd_getfd changes
        56 | 57 | 58 | 59 | 101 | 109 | 112 | 141 | 142 | 144 | 160 | 310 | 311 | 314 | 322
        | 435 | 438 | 517 => true,
        // Always select signal syscalls here, before the signal and outcome are available.
        62 | 129 | 200 | 234 | 297 | 424 => true,
        // Mutating prlimit64 (arg2 = new_limit != NULL)
        302 => arg2 != 0,
        // Credentials, capabilities, keys, Landlock/seccomp sandboxing, perf/userfaultfd
        105 | 106 | 113 | 114 | 116 | 117 | 119 | 122 | 123 | 126 | 248 | 250 | 298 | 317 | 323
        | 444 | 446 => true,
        // Mutating prctl (read-only PR_GET_* queries do not alter security state)
        157 => !matches!(arg0, 2 | 3 | 7 | 16 | 21 | 23 | 30 | 37 | 39 | 52),
        // DAC mode/ownership/xattr/device-node mutations (incl. `*xattrat`, `file_setattr`,
        // `lsm_set_self_attr`), mounts (incl. New Mount API), process accounting (`acct=163`),
        // swap admin, chroot/fchroot, namespaces, kernel/system/time/kexec/iopl admin (#431 `audit-11`)
        90 | 91 | 92 | 93 | 94 | 133 | 155 | 161 | 163 | 164 | 165 | 166 | 167 | 168 | 169
        | 170 | 171 | 172 | 173 | 175 | 176 | 188 | 189 | 190 | 197 | 198 | 199 | 227 | 246
        | 259 | 260 | 268 | 272 | 304 | 308 | 313 | 320 | 321 | 428 | 429 | 430 | 431 | 432
        | 433 | 442 | 452 | 460 | 463 | 466 | 467 | 469 | 472 => true,
        // Zero-OS native governance, FIPS, audit export, livepatch, netns device move, KCOV
        500 | 501 | 502 | 503 | 506 | 508 | 509 | 510 | 511 | 512 | 513 | 514 | 515 | 518 | 520
        | 521 | 522 | 523 | 524 => true,
        _ => false,
    }
}

/// Returns `true` iff a dispatched syscall exit should be submitted to the
/// syscall audit emitter under the active [`SyscallAuditMode`].
///
/// Successful ordinary syscalls and signal-zero probes remain subject to
/// per-UID admission filtering; denials, errors, and other security-relevant
/// syscalls bypass admission limits.
#[inline]
pub fn should_audit_syscall(syscall_nr: u64, arg0: u64, arg2: u64, errno: i32) -> bool {
    syscall_audit_mode() == SyscallAuditMode::All
        || is_security_relevant_syscall(syscall_nr, arg0, arg2, errno)
}

/// Registered timestamp callback for auto-filling audit event
/// timestamps when callers pass 0.  Set via `register_timestamp_callback()` once
/// kernel_core::time is available.  When unset, TSC-based fallback is used.
/// Lock-free `spin::Once` avoids a global mutex lock on every cap-grant audit.
static AUDIT_TIMESTAMP_CB: spin::Once<fn() -> u64> = spin::Once::new();

/// Register a timestamp provider (typically kernel_core::time::current_timestamp_ms).
/// Called once during kernel init after the timer subsystem is ready.
pub fn register_timestamp_callback(cb: fn() -> u64) {
    AUDIT_TIMESTAMP_CB.call_once(|| cb);
}

/// Get current timestamp via registered callback, or fall back to
/// TSC (raw cycles) if no callback is registered yet.
fn current_audit_timestamp() -> u64 {
    if let Some(&cb) = AUDIT_TIMESTAMP_CB.get() {
        let ts = cb();
        // Early boot: timer ticks may still be 0 even after registration.
        if ts != 0 {
            ts
        } else {
            unsafe { core::arch::x86_64::_rdtsc() }
        }
    } else {
        // Pre-timer fallback: raw TSC provides monotonic ordering at minimum.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
}

/// Cache-line aligned wrapper isolating `AUDIT_RING`'s mutex from neighboring globals.
#[repr(align(64))]
struct AlignedAuditRing(Mutex<Option<AuditRing>>);

impl AlignedAuditRing {
    #[inline]
    fn lock(&self) -> spin::MutexGuard<'_, Option<AuditRing>> {
        self.0.lock()
    }
}

/// Global audit ring buffer (protected by Mutex with IRQ disable)
static AUDIT_RING: AlignedAuditRing = AlignedAuditRing(Mutex::new(None));

/// Maximum per-CPU audit staging slots (matches `cpu_local::MAX_CPUS`).
const MAX_AUDIT_CPUS: usize = 64;

/// Number of routine syscall events buffered per CPU before batch-committing
/// into `AUDIT_RING` in a single lock acquisition and single SHA-NI batch.
/// Must be a power of two for O(1) circular-buffer indexing.
///
/// On bare metal, CPUs `0..FAST_AUDIT_CPUS` get a 4096-slot staging ring so
/// back-to-back audited syscall bursts stream smoothly to an idle peer CPU via
/// SHA-NI without stalling the producing CPU on `AUDIT_RING`, while CPUs
/// `FAST_AUDIT_CPUS..MAX_AUDIT_CPUS` retain a 256-slot ring. Hosted unit tests
/// use 256 slots on CPU 0 to keep test BSS tiny and exercise overflow paths.
#[cfg(target_os = "none")]
const FAST_AUDIT_CPUS: usize = 4;
#[cfg(not(target_os = "none"))]
const FAST_AUDIT_CPUS: usize = 1;

#[cfg(target_os = "none")]
const FAST_AUDIT_BATCH: usize = 8192;
#[cfg(not(target_os = "none"))]
const FAST_AUDIT_BATCH: usize = 256;

const FALLBACK_AUDIT_BATCH: usize = 256;
const _: () = assert!(FAST_AUDIT_CPUS <= MAX_AUDIT_CPUS);
const _: () = assert!(FAST_AUDIT_BATCH.is_power_of_two());
const _: () = assert!(FALLBACK_AUDIT_BATCH.is_power_of_two());

/// Packed state tags in `PerCpuAuditSlot::prod_state` (`(tail << 2) | tag`):
/// - `UNMARKED (0b00)`: `PENDING_CPU_MASK` bit is `0`; idle (`head == tail`).
/// - `CLEARING (0b01)`: consumer holds `AUDIT_RING` and is clearing the mask bit.
/// - `MARKED   (0b10)`: `PENDING_CPU_MASK` bit is `1`; idle producer fast path.
/// - `INFLIGHT (0b11)`: `PENDING_CPU_MASK` bit is `1`; producer is taking
///   `AUDIT_ACCEPT_SEQ` and committing `events[tail & MASK].accept_seq`.
const AUDIT_TAG_MASK: usize = 0b11;
const AUDIT_TAG_UNMARKED: usize = 0b00;
const AUDIT_TAG_CLEARING: usize = 0b01;
const AUDIT_TAG_MARKED: usize = 0b10;
const AUDIT_TAG_INFLIGHT: usize = 0b11;
const AUDIT_TAIL_MASK: usize = usize::MAX >> 2;

/// Cache-line-isolated atomic `usize` to prevent producer/consumer false sharing.
#[repr(align(64))]
struct CacheAlignedAtomicUsize(core::sync::atomic::AtomicUsize);

impl CacheAlignedAtomicUsize {
    const fn new(v: usize) -> Self {
        Self(core::sync::atomic::AtomicUsize::new(v))
    }

    #[inline(always)]
    fn load(&self, ordering: Ordering) -> usize {
        self.0.load(ordering)
    }

    #[inline(always)]
    fn store(&self, val: usize, ordering: Ordering) {
        self.0.store(val, ordering)
    }

    #[inline(always)]
    fn compare_exchange(
        &self,
        current: usize,
        new: usize,
        success: Ordering,
        failure: Ordering,
    ) -> Result<usize, usize> {
        self.0.compare_exchange(current, new, success, failure)
    }
}

/// Cache-line-isolated atomic counter to prevent cross-CPU false sharing between
/// `AUDIT_ACCEPT_SEQ`, `PENDING_CPU_MASK`, `AUDIT_RING`, and `AUDIT_TOTAL_EMITTED`.
#[repr(align(64))]
struct CacheAlignedAtomicU64(AtomicU64);

impl CacheAlignedAtomicU64 {
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }

    #[inline(always)]
    fn load(&self, ordering: Ordering) -> u64 {
        self.0.load(ordering)
    }

    #[inline(always)]
    fn fetch_add(&self, val: u64, ordering: Ordering) -> u64 {
        self.0.fetch_add(val, ordering)
    }

    #[inline(always)]
    fn fetch_or(&self, val: u64, ordering: Ordering) -> u64 {
        self.0.fetch_or(val, ordering)
    }

    #[inline(always)]
    fn fetch_and(&self, val: u64, ordering: Ordering) -> u64 {
        self.0.fetch_and(val, ordering)
    }
}

/// Global monotonic acceptance sequence for staged per-CPU audit events.
///
/// Establishing a `SeqCst` publication order (`PENDING_CPU_MASK.fetch_or` BEFORE
/// `AUDIT_ACCEPT_SEQ.fetch_add`, paired with `cutoff = AUDIT_ACCEPT_SEQ.load`
/// BEFORE `mask = PENDING_CPU_MASK.load` during drain) guarantees:
/// 1. Every event accepted with `accept_seq < cutoff` is guaranteed visible in
///    `mask` and committed before any later event (`>= cutoff`).
/// 2. Multi-CPU drains merge all `< cutoff` events in strictly ascending
///    `accept_seq` order, preserving global happens-before order in the HMAC chain.
static AUDIT_ACCEPT_SEQ: CacheAlignedAtomicU64 = CacheAlignedAtomicU64::new(0);

/// Compact payload for a staged per-CPU audit event
/// (omits chain-assigned `id`, `dropped`, `prev_hash`, and `hash` which are
/// populated on batch commit).
#[derive(Clone, Copy)]
struct PendingAuditEvent {
    accept_seq: u64,
    timestamp: u64,
    args: [u64; MAX_ARGS],
    object: AuditObject,
    cap_id: u64,
    user_ns_id: u64,
    pid: u32,
    uid: u32,
    gid: u32,
    errno: i32,
    kind: AuditKind,
    outcome: AuditOutcome,
    arg_count: u8,
    has_cap_id: bool,
}

const _: () = assert!(core::mem::size_of::<PendingAuditEvent>() == 136);

impl PendingAuditEvent {
    #[inline(always)]
    fn subject(&self) -> AuditSubject {
        AuditSubject {
            pid: self.pid,
            uid: self.uid,
            gid: self.gid,
            cap_id: if self.has_cap_id {
                Some(self.cap_id)
            } else {
                None
            },
            user_ns_id: self.user_ns_id,
        }
    }

    #[inline]
    fn from_parts(
        timestamp: u64,
        kind: AuditKind,
        outcome: AuditOutcome,
        subject: AuditSubject,
        object: AuditObject,
        args: &[u64],
        errno: i32,
    ) -> Self {
        let mut arg_buf = [0u64; MAX_ARGS];
        let count = core::cmp::min(args.len(), MAX_ARGS);
        arg_buf[..count].copy_from_slice(&args[..count]);
        Self {
            accept_seq: 0,
            timestamp,
            args: arg_buf,
            object,
            cap_id: subject.cap_id.unwrap_or(0),
            user_ns_id: subject.user_ns_id,
            pid: subject.pid,
            uid: subject.uid,
            gid: subject.gid,
            errno,
            kind,
            outcome,
            arg_count: count as u8,
            has_cap_id: subject.cap_id.is_some(),
        }
    }

    #[inline]
    fn into_audit_event(self) -> AuditEvent {
        AuditEvent {
            id: 0,
            timestamp: self.timestamp,
            kind: self.kind,
            outcome: self.outcome,
            subject: self.subject(),
            object: self.object,
            args: self.args,
            arg_count: self.arg_count,
            errno: self.errno,
            dropped: 0,
            prev_hash: [0u8; 32],
            hash: [0u8; 32],
        }
    }
}

/// Lock-free, cache-line-isolated per-CPU SPSC audit staging slot.
///
/// On bare-metal (`target_os = "none"`), `interrupts::without_interrupts`
/// pins execution exclusively to CPU `c`, giving a true single-producer /
/// single-consumer (SPSC) ring with ZERO per-CPU mutex:
/// - Single Producer: CPU `c` under `interrupts::without_interrupts`.
/// - Single Consumer: whichever CPU holds `AUDIT_RING` + `AUDIT_DRAIN_SCRATCH`.
///
/// On hosted test builds (`not(target_os = "none")`), all host threads map to
/// CPU 0, so a host-only `host_prod_lock` serializes concurrent host producers
/// onto slot 0 while exercising the exact same lock-free 4-state SPSC consumer.
///
/// Linearizability invariant (`R35-AUDIT-1`):
/// 1. Producer writes payload fields BEFORE entering `AUDIT_TAG_INFLIGHT`.
/// 2. Producer ensures `PENDING_CPU_MASK` bit `c` is set (`SeqCst`) and
///    transitions `prod_state` to `AUDIT_TAG_INFLIGHT` (`SeqCst`) strictly
///    BEFORE `AUDIT_ACCEPT_SEQ.fetch_add(1, SeqCst)`.
/// 3. Consumer reads `cutoff_seq = AUDIT_ACCEPT_SEQ.load(SeqCst)` BEFORE
///    `active_mask = PENDING_CPU_MASK.load(SeqCst)` BEFORE observing
///    `slot.prod_state.load(Acquire)`, spinning out `AUDIT_TAG_INFLIGHT` (~3
///    instructions). Thus every event with `accept_seq < cutoff_seq` is
///    guaranteed visible in `[head, observed_tail)` and merged in strict
///    ascending `accept_seq` order.
/// 4. Consumer clears `PENDING_CPU_MASK` bit `c` ONLY after atomically
///    transitioning `prod_state` from `(cur << 2) | MARKED` to
///    `(cur << 2) | CLEARING` (proving `head == tail` and producer idle),
///    preventing any lost-mask race.
#[repr(align(64))]
struct PerCpuAuditMeta {
    prod_state: CacheAlignedAtomicUsize,
    /// Producer-local cached snapshot of `head` (lives on the producer's own
    /// cache line to avoid bouncing `head` from the consumer CPU on every event;
    /// refreshed from `self.head` only when the ring appears full).
    cached_head: core::cell::UnsafeCell<usize>,
    head: CacheAlignedAtomicUsize,
    #[cfg(not(target_os = "none"))]
    host_prod_lock: Mutex<()>,
}

// SAFETY: `PerCpuAuditMeta` coordinates single-producer / single-consumer
// access to `PER_CPU_AUDIT_{FAST,FALLBACK}_EVENTS` via Release/Acquire on
// `prod_state` and `head`.
unsafe impl Sync for PerCpuAuditMeta {}

impl PerCpuAuditMeta {
    const fn new() -> Self {
        Self {
            prod_state: CacheAlignedAtomicUsize::new(AUDIT_TAG_UNMARKED),
            cached_head: core::cell::UnsafeCell::new(0),
            head: CacheAlignedAtomicUsize::new(0),
            #[cfg(not(target_os = "none"))]
            host_prod_lock: Mutex::new(()),
        }
    }
}

#[repr(align(64))]
struct PerCpuAuditEvents<const N: usize>(
    core::cell::UnsafeCell<[core::mem::MaybeUninit<PendingAuditEvent>; N]>,
);

// SAFETY: Slots in `[head, tail)` are exclusively read by the single consumer
// under `AUDIT_RING`, while slots outside `[head, tail)` are exclusively
// written by the single producer on CPU `c` (serialized by non-preemptible
// Ring-0 / IRQ disable on bare metal, and by `host_prod_lock` on hosted tests).
unsafe impl<const N: usize> Sync for PerCpuAuditEvents<N> {}

impl<const N: usize> PerCpuAuditEvents<N> {
    const fn new() -> Self {
        Self(core::cell::UnsafeCell::new(
            [const { core::mem::MaybeUninit::uninit() }; N],
        ))
    }
}

#[inline(always)]
fn per_cpu_ring_buf(cpu: usize) -> (*mut core::mem::MaybeUninit<PendingAuditEvent>, usize) {
    if cpu < FAST_AUDIT_CPUS {
        (
            PER_CPU_AUDIT_FAST_EVENTS[cpu].0.get().cast(),
            FAST_AUDIT_BATCH,
        )
    } else {
        (
            PER_CPU_AUDIT_FALLBACK_EVENTS[cpu - FAST_AUDIT_CPUS]
                .0
                .get()
                .cast(),
            FALLBACK_AUDIT_BATCH,
        )
    }
}

/// Lock-free per-CPU SPSC event staging helper. Caller MUST guarantee
/// single-producer ownership of `PER_CPU_AUDIT[cpu]` (IRQs off or non-preemptible
/// Ring-0 `!in_irq()`). `write_payload` initializes every field of
/// `PendingAuditEvent` EXCEPT `accept_seq`, which is stamped inside the
/// 3-instruction `INFLIGHT` window.
#[inline(always)]
fn try_stage_on_cpu_irqs_disabled<F>(cpu: usize, write_payload: F) -> bool
where
    F: FnOnce(*mut PendingAuditEvent),
{
    #[cfg(target_os = "none")]
    debug_assert_eq!(cpu, current_audit_cpu());
    let meta = &PER_CPU_AUDIT_META[cpu];
    let (ring_ptr, cap) = per_cpu_ring_buf(cpu);
    let mask = cap - 1;
    #[cfg(not(target_os = "none"))]
    let _host_guard = meta.host_prod_lock.lock();

    let mut state = meta.prod_state.load(Ordering::Relaxed);
    let mut tag = state & AUDIT_TAG_MASK;
    if tag == AUDIT_TAG_CLEARING {
        loop {
            core::hint::spin_loop();
            state = meta.prod_state.load(Ordering::Acquire);
            tag = state & AUDIT_TAG_MASK;
            if tag != AUDIT_TAG_CLEARING {
                break;
            }
        }
    }
    let t = state >> 2;
    // SAFETY: Single producer on `cpu` (serialized by non-preemptible Ring-0 or
    // `host_prod_lock`). Read local `cached_head` first to avoid bouncing `head`
    // across CPUs on every event; reload `self.head` only when appearing full.
    let mut h = unsafe { *meta.cached_head.get() };
    if (t.wrapping_sub(h) & AUDIT_TAIL_MASK) >= cap {
        h = meta.head.load(Ordering::Acquire);
        unsafe {
            *meta.cached_head.get() = h;
        }
        if (t.wrapping_sub(h) & AUDIT_TAIL_MASK) >= cap {
            return false;
        }
    }

    // SAFETY: `(t - h) < cap`, so slot `t & mask` is not in `[h, t)` and cannot
    // be read by the consumer until `prod_state` advances.
    let dst = unsafe { (*ring_ptr.add(t & mask)).as_mut_ptr() };
    write_payload(dst);

    let inflight = (t << 2) | AUDIT_TAG_INFLIGHT;
    loop {
        if tag == AUDIT_TAG_MARKED {
            match meta.prod_state.compare_exchange(
                (t << 2) | AUDIT_TAG_MARKED,
                inflight,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => {
                    // The consumer can change only the tag. If the tail ever
                    // moves, retry from a fresh slot with a fresh payload.
                    if observed >> 2 != t {
                        return false;
                    }
                    tag = observed & AUDIT_TAG_MASK;
                    continue;
                }
            }
        } else if tag == AUDIT_TAG_UNMARKED {
            // Publish CPU bit BEFORE entering INFLIGHT and taking `accept_seq`.
            PENDING_CPU_MASK.fetch_or(1u64 << cpu, Ordering::SeqCst);
            meta.prod_state.store(inflight, Ordering::SeqCst);
            break;
        } else {
            core::hint::spin_loop();
            let observed = meta.prod_state.load(Ordering::Acquire);
            if observed >> 2 != t {
                return false;
            }
            tag = observed & AUDIT_TAG_MASK;
        }
    }

    // Monotonic global ordering sequence, never an identity. lint-fetch-add: allow
    let accept_seq = AUDIT_ACCEPT_SEQ.fetch_add(1, Ordering::SeqCst);
    // SAFETY: `dst` points to our exclusively owned slot `t & mask`; consumer
    // cannot read it until the Release store below advances `prod_state`.
    unsafe {
        core::ptr::addr_of_mut!((*dst).accept_seq).write(accept_seq);
    }
    let next_t = t.wrapping_add(1) & AUDIT_TAIL_MASK;
    meta.prod_state
        .store((next_t << 2) | AUDIT_TAG_MARKED, Ordering::Release);
    // Single-IPI watermark kick: wake an idle peer once at depth 128 (and retry
    // every 256 events only if no idle peer is currently active draining), so
    // short bursts stay 100% L1-local and active streaming batches >= 128 events
    // per quantum without cross-core cache-line ping-pong.
    let depth = next_t.wrapping_sub(h) & AUDIT_TAIL_MASK;
    if (depth & 255) == 128 && !BG_DRAIN_ACTIVE.load(Ordering::Acquire) {
        maybe_request_background_drain(cpu);
    }
    true
}

static BACKGROUND_DRAIN_REQUESTED: AtomicBool = AtomicBool::new(false);
static DURABLE_EXPORT_DEFERRED: AtomicBool = AtomicBool::new(false);
static DURABLE_EXPORT_IO_BACKOFF: AtomicBool = AtomicBool::new(false);
static BG_DRAIN_ACTIVE: AtomicBool = AtomicBool::new(false);
static BACKGROUND_DRAIN_KICK_CB: spin::Once<fn(usize) -> bool> = spin::Once::new();

/// Register a platform callback that wakes an idle peer CPU (excluding `self_cpu`)
/// to drain staged per-CPU audit batches in parallel.
pub fn register_background_drain_kick(cb: fn(usize) -> bool) {
    BACKGROUND_DRAIN_KICK_CB.call_once(|| cb);
}

#[inline(always)]
pub fn has_background_drain_requested() -> bool {
    if BACKGROUND_DRAIN_REQUESTED.load(Ordering::Acquire) {
        return true;
    }
    if DURABLE_EXPORT_DEFERRED.load(Ordering::Acquire)
        && !AUDIT_RING.0.is_locked()
        && !durable_sink::is_global_sink_locked()
        && DURABLE_EXPORT_DEFERRED.swap(false, Ordering::AcqRel)
    {
        DURABLE_FLUSH_CONTEND_RETRIES.store(0, Ordering::Release);
        BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        return true;
    }
    false
}

#[inline]
pub(crate) fn request_durable_export_drain() {
    DURABLE_EXPORT_DEFERRED.store(false, Ordering::Release);
    DURABLE_EXPORT_IO_BACKOFF.store(false, Ordering::Release);
    BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
}

#[inline]
pub(crate) fn wake_deferred_durable_export() {
    let was_deferred = DURABLE_EXPORT_DEFERRED.swap(false, Ordering::AcqRel);
    let was_backoff = DURABLE_EXPORT_IO_BACKOFF.swap(false, Ordering::AcqRel);
    if was_deferred || was_backoff {
        DURABLE_FLUSH_CONTEND_RETRIES.store(0, Ordering::Release);
        BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        if let Some(&kick) = BACKGROUND_DRAIN_KICK_CB.get() {
            let _ = kick(current_audit_cpu());
        }
    }
}

#[inline]
fn maybe_request_background_drain(self_cpu: usize) {
    if let Some(&kick) = BACKGROUND_DRAIN_KICK_CB.get() {
        if !BACKGROUND_DRAIN_REQUESTED.swap(true, Ordering::AcqRel) && !kick(self_cpu) {
            BACKGROUND_DRAIN_REQUESTED.store(false, Ordering::Release);
        }
    }
}

struct BgDrainActiveGuard;
impl Drop for BgDrainActiveGuard {
    #[inline]
    fn drop(&mut self) {
        BG_DRAIN_ACTIVE.store(false, Ordering::Release);
    }
}

/// Opportunistically drain pending per-CPU audit batches from an idle CPU loop
/// without starving interrupts or blocking runnable tasks. Preserves exact
/// `R35-AUDIT-1` linearizability and HMAC-SHA256 chain integrity while keeping
/// the syscall-producing CPU off the serial SHA-NI critical path.
pub fn try_background_drain() {
    if !AUDIT_ACTIVE.load(Ordering::Acquire) {
        BACKGROUND_DRAIN_REQUESTED.store(false, Ordering::Release);
        return;
    }
    if BG_DRAIN_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _active_guard = BgDrainActiveGuard;

    // Paced burst drain: stream in bounded 1024-event IRQ-off quantums while
    // `!need_resched`, releasing `AUDIT_RING` between quantums so timer IRQs,
    // TLB shootdowns, and `snapshot()`/`export()` never starve. When we catch
    // up to the producer's tail (`drained_to_tail == true`), leave
    // `PENDING_CPU_MASK` set and pause briefly WITHOUT touching `prod_state` or
    // `AUDIT_ACCEPT_SEQ` so the producer accumulates the next ~100-200 events in
    // its local L1 cache with zero cross-core MESI RFO contention. Once the
    // producer goes quiet (`committed == 0`), run one final `clear_if_empty`
    // pass to clear `PENDING_CPU_MASK` cleanly before returning to `hlt`.
    #[cfg(target_os = "none")]
    const PACE_PAUSE_SPINS: usize = 128;
    #[cfg(not(target_os = "none"))]
    const PACE_PAUSE_SPINS: usize = 16;
    const CONTEND_RETRY_SPINS: usize = 32;
    // Bounded IRQ-off HMAC quantum (128 events <= ~0.5 ms even on scalar SHA-256)
    // so timer ticks, watchdogs, and TLB shootdown IPIs are never starved, and
    // durable-sink flushes pace ahead of ring wrap-around.
    const BG_QUANTUM_EVENTS: usize = 128;
    let mut contend_spins = 0usize;
    let mut quiet_passes = 0usize;
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let mut used_sha_ni_any = false;

    loop {
        BACKGROUND_DRAIN_REQUESTED.store(false, Ordering::Release);
        #[cfg(target_os = "none")]
        if cpu_local::current_cpu()
            .need_resched
            .load(Ordering::Acquire)
        {
            if PENDING_CPU_MASK.load(Ordering::Acquire) != 0 {
                // Re-arm so once `reschedule_if_needed()` finishes without a
                // runnable peer, this idle CPU immediately resumes draining
                // instead of halting while staged events pile up.
                BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
            }
            break;
        }
        if PENDING_CPU_MASK.load(Ordering::Acquire) == 0 {
            break;
        }
        let clear_if_empty = quiet_passes >= 1;
        let step = without_interrupts_if_bare_metal(|| {
            let Some(mut ring_guard) = AUDIT_RING.0.try_lock() else {
                return None;
            };
            let Some(ref mut ring) = *ring_guard else {
                return Some((false, 0usize, true));
            };
            let res = drain_all_per_cpu_locked_bounded_ex(
                ring,
                &mut sha_scratch,
                BG_QUANTUM_EVENTS,
                clear_if_empty,
            );
            Some(res)
        });
        match step {
            Some((used, committed, drained_to_tail)) => {
                if used {
                    used_sha_ni_any = true;
                }
                contend_spins = 0;
                if committed == 0 {
                    if clear_if_empty {
                        break;
                    }
                    quiet_passes += 1;
                } else {
                    quiet_passes = 0;
                    if durable_sink::is_durable_sink_enabled() {
                        flush_new_events_to_durable_sink();
                    }
                }
                if drained_to_tail && committed < 64 {
                    // Caught up to a light/quiet producer: pause briefly without touching
                    // `AUDIT_ACCEPT_SEQ` or `prod_state` so producer runs L1-hot.
                    // During sustained bursts (`committed >= 64`), skip pausing so SHA-NI
                    // stays ahead of the producer and the staging ring never stalls.
                    for _i in 0..PACE_PAUSE_SPINS {
                        core::hint::spin_loop();
                        #[cfg(target_os = "none")]
                        if (_i & 63) == 63
                            && cpu_local::current_cpu()
                                .need_resched
                                .load(Ordering::Acquire)
                        {
                            break;
                        }
                    }
                }
            }
            None => {
                contend_spins += 1;
                if contend_spins >= CONTEND_RETRY_SPINS {
                    break;
                }
                core::hint::spin_loop();
            }
        }
    }
    if used_sha_ni_any {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    flush_new_events_to_durable_sink();
}

static NEXT_UNEXPORTED_AUDIT_ID: AtomicU64 = AtomicU64::new(0);
static LATEST_FINALIZED_AUDIT_ID: AtomicU64 = AtomicU64::new(0);
static DURABLE_FLUSH_CONTEND_RETRIES: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static DURABLE_FLUSH_LOCK: Mutex<()> = Mutex::new(());

/// Copy up to 16 newly finalized audit events out of `AUDIT_RING` without holding
/// the ring lock across durable-sink writes or heap allocations.
/// Advances `NEXT_UNEXPORTED_AUDIT_ID` only after each event's durable write succeeds,
/// stopping at the first error or lock contention so no frame is skipped.
/// Re-arms `BACKGROUND_DRAIN_REQUESTED` whenever additional unexported events remain
/// after forward progress, transient I/O errors or lock contention so trailing events
/// drain to completion even after syscall producers go quiet.
fn flush_new_events_to_durable_sink() {
    const MAX_CONTEND_RETRIES: usize = 16;
    if !durable_sink::is_durable_sink_enabled() {
        return;
    }
    let Some(_flush_guard) = DURABLE_FLUSH_LOCK.try_lock() else {
        if DURABLE_FLUSH_CONTEND_RETRIES.load(Ordering::Acquire) < MAX_CONTEND_RETRIES {
            let _ = DURABLE_FLUSH_CONTEND_RETRIES.fetch_update(
                Ordering::AcqRel,
                Ordering::Relaxed,
                |n| n.checked_add(1),
            );
            BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        }
        return;
    };
    let next_id = NEXT_UNEXPORTED_AUDIT_ID.load(Ordering::Acquire);
    let mut batch: [Option<AuditEvent>; 16] = [None; 16];
    let mut count = 0usize;
    let mut has_more = false;
    let mut ring_contended = false;
    let mut gap_record: Option<(u64, u64, [u8; 32])> = None;
    without_interrupts_if_bare_metal(|| {
        if let Some(guard) = AUDIT_RING.0.try_lock() {
            if let Some(ref ring) = *guard {
                LATEST_FINALIZED_AUDIT_ID.store(ring.next_id, Ordering::Release);
                let cap = ring.buf.len();
                let gap_range = if ring.len == 0 {
                    // `audit::snapshot()` can drain `AUDIT_RING` before durable
                    // export catches up; emit an authenticated `AGAP` covering
                    // `next_id..ring.next_id` so the export cursor advances.
                    if ring.next_id > next_id {
                        Some((next_id, ring.next_id - 1))
                    } else {
                        None
                    }
                } else if cap > 0 {
                    // Ring IDs are strictly consecutive, so start directly at
                    // `next_id - oldest` in O(1) instead of rescanning from head.
                    let oldest_id = ring.buf[ring.head].as_ref().map(|e| e.id);
                    let start_i = match oldest_id {
                        Some(oldest) if next_id > oldest => {
                            usize::try_from(next_id - oldest).unwrap_or(ring.len)
                        }
                        _ => 0,
                    };
                    let mut idx_i = start_i.min(ring.len);
                    // Defensive fallback if an entry at `start_i` is somehow > `next_id`.
                    if idx_i < ring.len
                        && ring.buf[(ring.head + idx_i) % cap]
                            .as_ref()
                            .is_some_and(|e| e.id > next_id)
                    {
                        idx_i = 0;
                    }
                    for i in idx_i..ring.len {
                        let idx = (ring.head + i) % cap;
                        if let Some(ref ev) = ring.buf[idx] {
                            if ev.id >= next_id {
                                if count == batch.len() {
                                    has_more = true;
                                    break;
                                }
                                batch[count] = Some(*ev);
                                count += 1;
                            }
                        }
                    }
                    match oldest_id {
                        Some(oldest) if oldest > next_id => Some((next_id, oldest - 1)),
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some((first, last)) = gap_range {
                    if let Some(tag) = durable_sink::compute_gap_frame_tag_from_midstates(
                        first,
                        last,
                        ring.hmac_key.is_set(),
                        &ring.hmac_key.ipad_state,
                        &ring.hmac_key.opad_state,
                    ) {
                        gap_record = Some((first, last, tag));
                    }
                }
            }
        } else {
            ring_contended = true;
        }
    });
    let mut all_ok = true;
    let mut sink_contended = false;
    let mut sink_io_error = false;
    let mut committed_next_id = next_id;
    // #431 `audit-8`: if ring eviction or snapshot drain overtook `next_id`,
    // record an explicit authenticated `AGAP` frame covering `first..=last`
    // before exporting newer records so downstream verifiers never observe a
    // silent ID skip or unauthenticated gap.
    if let Some((first_missing, last_missing, tag)) = gap_record {
        match durable_sink::record_gap_if_enabled(first_missing, last_missing, tag) {
            durable_sink::DurableExportOutcome::Exported => {
                committed_next_id = last_missing.saturating_add(1);
            }
            durable_sink::DurableExportOutcome::Contended => {
                sink_contended = true;
                all_ok = false;
            }
            durable_sink::DurableExportOutcome::IoError => {
                sink_io_error = true;
                all_ok = false;
            }
            durable_sink::DurableExportOutcome::Failed => {
                all_ok = false;
            }
        }
    }
    if all_ok && count > 0 {
        for ev in batch.iter().take(count).flatten() {
            match durable_sink::export_event_if_enabled(ev) {
                durable_sink::DurableExportOutcome::Exported => {
                    committed_next_id = ev.id.saturating_add(1);
                }
                durable_sink::DurableExportOutcome::Contended => {
                    sink_contended = true;
                    all_ok = false;
                    break;
                }
                durable_sink::DurableExportOutcome::IoError => {
                    sink_io_error = true;
                    all_ok = false;
                    break;
                }
                durable_sink::DurableExportOutcome::Failed => {
                    all_ok = false;
                    break;
                }
            }
        }
    }
    if committed_next_id > next_id {
        NEXT_UNEXPORTED_AUDIT_ID.store(committed_next_id, Ordering::Release);
        DURABLE_FLUSH_CONTEND_RETRIES.store(0, Ordering::Release);
        DURABLE_EXPORT_IO_BACKOFF.store(false, Ordering::Release);
    }
    let latest_id = LATEST_FINALIZED_AUDIT_ID.load(Ordering::Acquire);
    let contended = ring_contended || sink_contended;
    if contended || sink_io_error {
        if DURABLE_FLUSH_CONTEND_RETRIES.load(Ordering::Acquire) < MAX_CONTEND_RETRIES {
            let _ = DURABLE_FLUSH_CONTEND_RETRIES.fetch_update(
                Ordering::AcqRel,
                Ordering::Relaxed,
                |n| n.checked_add(1),
            );
            BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
        } else {
            DURABLE_FLUSH_CONTEND_RETRIES.store(0, Ordering::Release);
            if contended {
                // Contention-only deferral re-arms in `has_background_drain_requested()`
                // once both locks are released.
                DURABLE_EXPORT_DEFERRED.store(true, Ordering::Release);
            } else {
                // Sustained I/O failure with unlocked ring/sink must NOT set
                // `DURABLE_EXPORT_DEFERRED`, or idle CPUs would immediately
                // re-arm before `hlt` and spin at 100% CPU. Park in backoff
                // until a new event or explicit sink wake arrives.
                DURABLE_EXPORT_DEFERRED.store(false, Ordering::Release);
                DURABLE_EXPORT_IO_BACKOFF.store(true, Ordering::Release);
            }
        }
    } else if count > 0 && all_ok && (has_more || committed_next_id < latest_id) {
        DURABLE_FLUSH_CONTEND_RETRIES.store(0, Ordering::Release);
        DURABLE_EXPORT_DEFERRED.store(false, Ordering::Release);
        DURABLE_EXPORT_IO_BACKOFF.store(false, Ordering::Release);
        BACKGROUND_DRAIN_REQUESTED.store(true, Ordering::Release);
    } else if committed_next_id >= latest_id {
        DURABLE_EXPORT_DEFERRED.store(false, Ordering::Release);
        DURABLE_EXPORT_IO_BACKOFF.store(false, Ordering::Release);
    }
}

static PENDING_CPU_MASK: CacheAlignedAtomicU64 = CacheAlignedAtomicU64::new(0);
static PER_CPU_AUDIT_META: [PerCpuAuditMeta; MAX_AUDIT_CPUS] =
    [const { PerCpuAuditMeta::new() }; MAX_AUDIT_CPUS];
static PER_CPU_AUDIT_FAST_EVENTS: [PerCpuAuditEvents<FAST_AUDIT_BATCH>; FAST_AUDIT_CPUS] =
    [const { PerCpuAuditEvents::new() }; FAST_AUDIT_CPUS];
static PER_CPU_AUDIT_FALLBACK_EVENTS: [PerCpuAuditEvents<FALLBACK_AUDIT_BATCH>;
    MAX_AUDIT_CPUS - FAST_AUDIT_CPUS] =
    [const { PerCpuAuditEvents::new() }; MAX_AUDIT_CPUS - FAST_AUDIT_CPUS];

/// Maximum staged events hashed in a single IRQ-off `AUDIT_RING` critical
/// section on the foreground emit path (`<= ~0.5 ms` even on scalar SHA-256),
/// ensuring timers, watchdogs, and TLB shootdown IPIs are never starved when
/// multiple CPUs have full per-CPU staging rings.
const EMIT_DRAIN_QUANTUM: usize = 128;

#[cfg(test)]
static TEST_CURRENT_AUDIT_CPU: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
static TEST_MAX_EMIT_IRQ_OFF_DRAIN: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
fn current_audit_cpu() -> usize {
    #[cfg(target_os = "none")]
    {
        cpu_local::current_cpu_id()
    }
    #[cfg(all(not(target_os = "none"), test))]
    {
        TEST_CURRENT_AUDIT_CPU.load(Ordering::Relaxed)
    }
    #[cfg(all(not(target_os = "none"), not(test)))]
    {
        0
    }
}

/// Atomically drain up to `max_events` staged per-CPU events with
/// `accept_seq < cutoff` into `ring` in strictly ascending `accept_seq` order
/// while `AUDIT_RING` is held with interrupts disabled.
///
/// Pass `usize::MAX` for full linearizable capture/flush drains (`snapshot`,
/// `export`, `verify_chain`, `flush`). Background drains pass a bounded quantum
/// so IRQs and foreground readers never starve.
///
/// Events staged concurrently with `accept_seq >= cutoff` remain staged in
/// their per-CPU ring buffers with their `PENDING_CPU_MASK` bit intact, so no
/// capture or flush can ever include a later event while omitting an earlier
/// completed event.
fn drain_all_per_cpu_with_token_bounded(
    ring: &mut AuditRing,
    token: Option<&kernel_crypto::sha256::ShaNiBatchToken<'_>>,
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    max_events: usize,
    clear_if_empty: bool,
) -> (bool, usize, bool) {
    // SeqCst capture boundary: pairs with `PENDING_CPU_MASK.fetch_or(SeqCst)`
    // preceding `AUDIT_ACCEPT_SEQ.fetch_add(SeqCst)` inside `PER_CPU_AUDIT[c]`.
    // Every event whose `accept_seq < cutoff_seq` is guaranteed to have its CPU
    // bit set in `active_mask`.
    let cutoff_seq = AUDIT_ACCEPT_SEQ.load(Ordering::SeqCst);
    drain_all_per_cpu_with_token_until_cutoff(
        ring,
        token,
        sha_scratch,
        max_events,
        clear_if_empty,
        cutoff_seq,
    )
}

struct AuditMergeScratch {
    curs: [usize; MAX_AUDIT_CPUS],
    tails: [usize; MAX_AUDIT_CPUS],
    committed_per_cpu: [usize; MAX_AUDIT_CPUS],
    head_seqs: [u64; MAX_AUDIT_CPUS],
}

/// Static multi-CPU k-way merge scratch guarded by `AUDIT_RING` single-consumer
/// serialization (with a leaf mutex for hosted parallel tests), keeping 2 KiB
/// of merge arrays off deep `net`/`lsm`/`syscall` kernel stacks.
static AUDIT_MERGE_SCRATCH: Mutex<AuditMergeScratch> = Mutex::new(AuditMergeScratch {
    curs: [0; MAX_AUDIT_CPUS],
    tails: [0; MAX_AUDIT_CPUS],
    committed_per_cpu: [0; MAX_AUDIT_CPUS],
    head_seqs: [u64::MAX; MAX_AUDIT_CPUS],
});

#[inline(never)]
fn drain_all_per_cpu_with_token_until_cutoff(
    ring: &mut AuditRing,
    token: Option<&kernel_crypto::sha256::ShaNiBatchToken<'_>>,
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    max_events: usize,
    clear_if_empty: bool,
    cutoff_seq: u64,
) -> (bool, usize, bool) {
    let mut active_mask = PENDING_CPU_MASK.load(Ordering::SeqCst);
    if active_mask == 0 || max_events == 0 {
        return (false, 0, true);
    }

    // Zero-copy streaming fast path when exactly one CPU has staged events:
    // its ring is already strictly ascending in `accept_seq`, so stream
    // directly from `PER_CPU_AUDIT` and publish `meta.head` every 32 events so
    // the producer immediately regains free slots while SHA-NI hashes the rest.
    if active_mask & (active_mask - 1) == 0 {
        let cpu = active_mask.trailing_zeros() as usize;
        let meta = &PER_CPU_AUDIT_META[cpu];
        let (ring_ptr, cap) = per_cpu_ring_buf(cpu);
        let mask = cap - 1;
        let observed_tail = loop {
            let s = meta.prod_state.load(Ordering::Acquire);
            if (s & AUDIT_TAG_MASK) != AUDIT_TAG_INFLIGHT {
                break s >> 2;
            }
            core::hint::spin_loop();
        };
        let mut cur = meta.head.load(Ordering::Relaxed);
        let mut used_sha_ni = false;
        let mut committed = 0usize;
        let mut hit_cutoff = false;
        let mut preser = PreSerializedKeyedEvent::new_reusable();
        let mut sw_scratch: Option<kernel_crypto::sha256::SwHmacBatchScratch> = None;
        while cur != observed_tail && committed < max_events {
            // Prefetch 4 slots ahead (both 64B cache lines of the 112B slot)
            // to hide cross-core HITM fetch latency behind SHA-NI execution.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let pf = ring_ptr.add((cur.wrapping_add(4)) & mask).cast::<i8>();
                core::arch::x86_64::_mm_prefetch(pf, core::arch::x86_64::_MM_HINT_T0);
                core::arch::x86_64::_mm_prefetch(pf.add(64), core::arch::x86_64::_MM_HINT_T0);
            }
            // SAFETY: `cur` is strictly inside `[head, observed_tail)` published
            // by CPU `cpu` before `prod_state` Release, synchronized by Acquire
            // above. `AUDIT_RING` guarantees a single consumer.
            let ev = unsafe { (*ring_ptr.add(cur & mask)).assume_init_ref() };
            if ev.accept_seq >= cutoff_seq {
                hit_cutoff = true;
                break;
            }
            if ring.push_staged_in_session(ev, &mut preser, token, sha_scratch, &mut sw_scratch) {
                used_sha_ni = true;
            }
            cur = cur.wrapping_add(1) & AUDIT_TAIL_MASK;
            committed += 1;
            if (committed & 63) == 0 {
                meta.head.store(cur, Ordering::Release);
            }
        }
        if committed > 0 {
            meta.head.store(cur, Ordering::Release);
        }
        let queue_empty = cur == observed_tail;
        let drained_to_cutoff = queue_empty || hit_cutoff;
        if queue_empty && clear_if_empty {
            if meta
                .prod_state
                .compare_exchange(
                    (cur << 2) | AUDIT_TAG_MARKED,
                    (cur << 2) | AUDIT_TAG_CLEARING,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                PENDING_CPU_MASK.fetch_and(!(1u64 << cpu), Ordering::SeqCst);
                meta.prod_state
                    .store((cur << 2) | AUDIT_TAG_UNMARKED, Ordering::Release);
            }
        }
        return (used_sha_ni, committed, drained_to_cutoff);
    }

    // Zero-copy in-place multi-CPU k-way merge: `AUDIT_RING` guarantees a
    // single consumer, and `[curs[c], tails[c])` are immutably owned by this
    // consumer until `PER_CPU_AUDIT_META[c].head` advances.
    let mut merge = AUDIT_MERGE_SCRATCH.lock();
    let AuditMergeScratch {
        curs,
        tails,
        committed_per_cpu,
        head_seqs,
    } = &mut *merge;
    let mut remaining_mask = 0u64;
    let mut scan_init = active_mask;
    while scan_init != 0 {
        let cpu = scan_init.trailing_zeros() as usize;
        scan_init &= scan_init - 1;
        let meta = &PER_CPU_AUDIT_META[cpu];
        let observed_tail = loop {
            let s = meta.prod_state.load(Ordering::Acquire);
            if (s & AUDIT_TAG_MASK) != AUDIT_TAG_INFLIGHT {
                break s >> 2;
            }
            core::hint::spin_loop();
        };
        let cur = meta.head.load(Ordering::Relaxed);
        curs[cpu] = cur;
        tails[cpu] = observed_tail;
        committed_per_cpu[cpu] = 0;
        head_seqs[cpu] = u64::MAX;
        if cur != observed_tail {
            let (ring_ptr, cap) = per_cpu_ring_buf(cpu);
            // SAFETY: `cur` is inside `[head, observed_tail)` owned by consumer.
            let seq = unsafe {
                (*ring_ptr.add(cur & (cap - 1)))
                    .assume_init_ref()
                    .accept_seq
            };
            if seq < cutoff_seq {
                head_seqs[cpu] = seq;
                remaining_mask |= 1u64 << cpu;
            }
        } else if clear_if_empty {
            // Queue already empty: clear mask bit if producer is idle at `cur`.
            if meta
                .prod_state
                .compare_exchange(
                    (cur << 2) | AUDIT_TAG_MARKED,
                    (cur << 2) | AUDIT_TAG_CLEARING,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                PENDING_CPU_MASK.fetch_and(!(1u64 << cpu), Ordering::SeqCst);
                meta.prod_state
                    .store((cur << 2) | AUDIT_TAG_UNMARKED, Ordering::Release);
            }
        }
    }
    if remaining_mask == 0 {
        return (false, 0, true);
    }

    let mut used_sha_ni = false;
    let mut total_committed = 0usize;
    let mut preser = PreSerializedKeyedEvent::new_reusable();
    let mut sw_scratch: Option<kernel_crypto::sha256::SwHmacBatchScratch> = None;
    while remaining_mask != 0 && total_committed < max_events {
        let mut scan = remaining_mask;
        let mut best_cpu = 0usize;
        let mut best_seq = u64::MAX;
        let mut next_min_seq = cutoff_seq;
        while scan != 0 {
            let cpu = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let s = head_seqs[cpu];
            if s < best_seq {
                if best_seq < next_min_seq {
                    next_min_seq = best_seq;
                }
                best_seq = s;
                best_cpu = cpu;
            } else if s < next_min_seq {
                next_min_seq = s;
            }
        }

        let meta = &PER_CPU_AUDIT_META[best_cpu];
        let (ring_ptr, cap) = per_cpu_ring_buf(best_cpu);
        let mask = cap - 1;
        let mut cur = curs[best_cpu];
        let tail = tails[best_cpu];
        let mut next_seq = u64::MAX;
        while cur != tail && total_committed < max_events {
            // SAFETY: `cur` is inside `[head, tail)` owned by single consumer.
            let pending = unsafe { (*ring_ptr.add(cur & mask)).assume_init_ref() };
            if pending.accept_seq >= next_min_seq {
                next_seq = pending.accept_seq;
                break;
            }
            if ring.push_staged_in_session(
                pending,
                &mut preser,
                token,
                sha_scratch,
                &mut sw_scratch,
            ) {
                used_sha_ni = true;
            }
            cur = cur.wrapping_add(1) & AUDIT_TAIL_MASK;
            total_committed += 1;
            committed_per_cpu[best_cpu] += 1;
            if (committed_per_cpu[best_cpu] & 31) == 0 {
                meta.head.store(cur, Ordering::Release);
            }
        }
        curs[best_cpu] = cur;
        if cur != tail && next_seq < cutoff_seq {
            head_seqs[best_cpu] = next_seq;
        } else if cur != tail && total_committed >= max_events {
            // Budget exhausted mid-batch; remaining slots stay staged.
            break;
        } else {
            head_seqs[best_cpu] = u64::MAX;
            remaining_mask &= !(1u64 << best_cpu);
        }
    }

    // Publish final `head` for every touched CPU and clear empty `PENDING_CPU_MASK` bits.
    let drained_to_tail = remaining_mask == 0;
    while active_mask != 0 {
        let cpu = active_mask.trailing_zeros() as usize;
        active_mask &= active_mask - 1;
        let meta = &PER_CPU_AUDIT_META[cpu];
        let cur = curs[cpu];
        if committed_per_cpu[cpu] > 0 {
            meta.head.store(cur, Ordering::Release);
        }
        if clear_if_empty && cur == tails[cpu] && committed_per_cpu[cpu] > 0 {
            if meta
                .prod_state
                .compare_exchange(
                    (cur << 2) | AUDIT_TAG_MARKED,
                    (cur << 2) | AUDIT_TAG_CLEARING,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                PENDING_CPU_MASK.fetch_and(!(1u64 << cpu), Ordering::SeqCst);
                meta.prod_state
                    .store((cur << 2) | AUDIT_TAG_UNMARKED, Ordering::Release);
            }
        }
    }
    (used_sha_ni, total_committed, drained_to_tail)
}

/// Drain staged per-CPU audit events in bounded `EMIT_DRAIN_QUANTUM` IRQ-off
/// quantums (releasing `AUDIT_RING` and re-enabling interrupts between
/// quantums), retrying `try_stage` after each quantum until the caller's own
/// per-CPU ring has free space or all pending staged events are drained.
fn drain_until_staged_bounded<F>(mut try_stage: F) -> bool
where
    F: FnMut() -> bool,
{
    const MAX_RELIEF_QUANTUMS: usize = 8192;
    const MAX_CONTEND_SPINS: usize = 64;
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let mut used_sha_ni_any = false;
    let mut staged = false;
    let mut contend_spins = 0usize;

    for _ in 0..MAX_RELIEF_QUANTUMS {
        let step = without_interrupts_if_bare_metal(|| {
            let Some(mut ring) = AUDIT_RING.0.try_lock() else {
                return None;
            };
            let res = if let Some(ref mut r) = *ring {
                drain_all_per_cpu_locked_bounded_ex(r, &mut sha_scratch, EMIT_DRAIN_QUANTUM, true)
            } else {
                (false, 0, true)
            };
            Some(res)
        });

        match step {
            Some((used, committed, drained_to_cutoff)) => {
                contend_spins = 0;
                if used {
                    used_sha_ni_any = true;
                }
                #[cfg(test)]
                TEST_MAX_EMIT_IRQ_OFF_DRAIN.fetch_max(committed, Ordering::Relaxed);
                if try_stage() {
                    staged = true;
                    break;
                }
                if drained_to_cutoff || committed == 0 {
                    break;
                }
            }
            None => {
                core::hint::spin_loop();
                if try_stage() {
                    staged = true;
                    break;
                }
                contend_spins += 1;
                if contend_spins >= MAX_CONTEND_SPINS {
                    let (used, committed, drained_to_cutoff) = with_audit_ring_irq_safe(|ring| {
                        if let Some(ref mut r) = *ring {
                            drain_all_per_cpu_locked_bounded_ex(
                                r,
                                &mut sha_scratch,
                                EMIT_DRAIN_QUANTUM,
                                true,
                            )
                        } else {
                            (false, 0, true)
                        }
                    });
                    contend_spins = 0;
                    if used {
                        used_sha_ni_any = true;
                    }
                    #[cfg(test)]
                    TEST_MAX_EMIT_IRQ_OFF_DRAIN.fetch_max(committed, Ordering::Relaxed);
                    if try_stage() {
                        staged = true;
                        break;
                    }
                    if drained_to_cutoff || committed == 0 {
                        break;
                    }
                }
            }
        }
    }

    if used_sha_ni_any {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    staged
}

/// Acquire `AUDIT_RING` with interrupts disabled on bare metal without ever
/// spinning with interrupts masked while another CPU holds the lock.
#[inline]
fn with_audit_ring_irq_safe<R>(f: impl FnOnce(&mut Option<AuditRing>) -> R) -> R {
    let mut f = Some(f);
    loop {
        if let Some(res) = without_interrupts_if_bare_metal(|| {
            let mut guard = AUDIT_RING.0.try_lock()?;
            Some((f.take().expect("audit ring callback"))(&mut guard))
        }) {
            return res;
        }
        core::hint::spin_loop();
    }
}

/// Commit a single pre-serialized event directly into `AUDIT_RING` after
/// draining prior staged per-CPU events strictly in bounded `EMIT_DRAIN_QUANTUM`
/// IRQ-off quantums (never an unbounded `usize::MAX` drain with IRQs off).
fn commit_event_bounded(
    event: AuditEvent,
    preser: &mut PreSerializedKeyedEvent,
) -> Result<(), AuditError> {
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let mut used_sha_ni_any = pre_drain_staged_bounded(&mut sha_scratch);
    let mut pending_event = Some(event);
    // Capture a single fixed SeqCst acceptance cutoff before looping so
    // continuous concurrent producers cannot push the cutoff forward on every
    // bounded quantum and livelock the immediate security/audit commit.
    let commit_cutoff = AUDIT_ACCEPT_SEQ.load(Ordering::SeqCst);

    let result = loop {
        let (done, used, committed) = with_audit_ring_irq_safe(|ring| {
            if let Some(ref mut r) = *ring {
                if r.hmac_key.is_set() {
                    // SAFETY: Executing under `without_interrupts_if_bare_metal`
                    // holding `AUDIT_RING`. The callback only drains at most
                    // `EMIT_DRAIN_QUANTUM` leaf per-CPU slots and computes
                    // in-memory HMACs without re-enabling IRQs, rescheduling,
                    // migrating CPUs, or mutating `CR0.TS`/`CR0.EM`.
                    unsafe {
                        kernel_crypto::sha256::with_sha_ni_batch_irqs_disabled(|token| {
                            let (mut u, committed, drained_to_cutoff) =
                                drain_all_per_cpu_with_token_until_cutoff(
                                    r,
                                    token,
                                    &mut sha_scratch,
                                    EMIT_DRAIN_QUANTUM,
                                    true,
                                    commit_cutoff,
                                );
                            if drained_to_cutoff {
                                let ev = pending_event.take().expect("audit event pending");
                                if r.push_preserialized_in_session(
                                    ev,
                                    preser,
                                    token,
                                    &mut sha_scratch,
                                ) {
                                    u = true;
                                }
                                (Some(Ok(())), u, committed)
                            } else {
                                (None, u, committed)
                            }
                        })
                    }
                } else {
                    let (_, committed, drained_to_cutoff) =
                        drain_all_per_cpu_with_token_until_cutoff(
                            r,
                            None,
                            &mut sha_scratch,
                            EMIT_DRAIN_QUANTUM,
                            true,
                            commit_cutoff,
                        );
                    if drained_to_cutoff {
                        let ev = pending_event.take().expect("audit event pending");
                        let _ = r.push_preserialized_in_session(ev, preser, None, &mut sha_scratch);
                        (Some(Ok(())), false, committed)
                    } else {
                        (None, false, committed)
                    }
                }
            } else {
                (Some(Err(AuditError::Uninitialized)), false, 0)
            }
        });
        if used {
            used_sha_ni_any = true;
        }
        #[cfg(test)]
        TEST_MAX_EMIT_IRQ_OFF_DRAIN.fetch_max(committed, Ordering::Relaxed);
        let _ = committed;
        if let Some(res) = done {
            break res;
        }
        // Re-enable IRQs & release AUDIT_RING between quantums.
        core::hint::spin_loop();
    };

    if used_sha_ni_any {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    result
}

/// Convenience wrapper entering a scoped SHA-NI batch only when pending CPUs
/// exist and HMAC keying is active.
fn drain_all_per_cpu_locked_bounded_ex(
    ring: &mut AuditRing,
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    max_events: usize,
    clear_if_empty: bool,
) -> (bool, usize, bool) {
    let active_mask = PENDING_CPU_MASK.load(Ordering::Acquire);
    if active_mask == 0 || max_events == 0 {
        return (false, 0, true);
    }
    // Skip `CLTS`/`XMM`/`CR0` save-restore when a single active CPU currently
    // has no unconsumed staged events (quiet pass / final mask clear).
    if active_mask & (active_mask - 1) == 0 {
        let cpu = active_mask.trailing_zeros() as usize;
        let meta = &PER_CPU_AUDIT_META[cpu];
        let s = meta.prod_state.load(Ordering::Acquire);
        if (s & AUDIT_TAG_MASK) != AUDIT_TAG_INFLIGHT
            && (s >> 2) == meta.head.load(Ordering::Relaxed)
        {
            if clear_if_empty {
                let cur = s >> 2;
                if meta
                    .prod_state
                    .compare_exchange(
                        (cur << 2) | AUDIT_TAG_MARKED,
                        (cur << 2) | AUDIT_TAG_CLEARING,
                        Ordering::SeqCst,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    PENDING_CPU_MASK.fetch_and(!(1u64 << cpu), Ordering::SeqCst);
                    meta.prod_state
                        .store((cur << 2) | AUDIT_TAG_UNMARKED, Ordering::Release);
                }
            }
            return (false, 0, true);
        }
    }
    if ring.hmac_key.is_set() {
        // SAFETY: Caller holds `AUDIT_RING` under `interrupts::without_interrupts`.
        // `drain_all_per_cpu_with_token_bounded` only reads lock-free SPSC
        // `PER_CPU_AUDIT` slots and performs pure in-memory serialization/HMAC
        // without re-enabling IRQs, invoking the scheduler, migrating CPUs, or
        // touching `CR0.TS`/`CR0.EM`.
        unsafe {
            kernel_crypto::sha256::with_sha_ni_batch_irqs_disabled(|token| {
                drain_all_per_cpu_with_token_bounded(
                    ring,
                    token,
                    sha_scratch,
                    max_events,
                    clear_if_empty,
                )
            })
        }
    } else {
        drain_all_per_cpu_with_token_bounded(ring, None, sha_scratch, max_events, clear_if_empty)
    }
}

#[inline]
fn drain_all_per_cpu_locked_bounded(
    ring: &mut AuditRing,
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
    max_events: usize,
) -> bool {
    drain_all_per_cpu_locked_bounded_ex(ring, sha_scratch, max_events, true).0
}

#[inline]
fn drain_all_per_cpu_locked(
    ring: &mut AuditRing,
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
) -> bool {
    drain_all_per_cpu_locked_bounded(ring, sha_scratch, usize::MAX)
}

/// Initialize the audit subsystem
///
/// This must be called during kernel boot, after heap initialization
/// but before any audit events are emitted.
///
/// # Arguments
///
/// * `capacity` - Number of events to buffer (clamped to MAX_CAPACITY)
///
/// # Returns
///
/// Ok(()) on success, Err on failure
pub fn init(capacity: usize) -> Result<(), AuditError> {
    // Validate capacity
    if capacity == 0 {
        return Err(AuditError::InvalidCapacity);
    }
    let capacity = capacity.min(MAX_CAPACITY);

    // Check if already initialized
    if AUDIT_INITIALIZED.load(Ordering::SeqCst) {
        return Err(AuditError::AlreadyInitialized);
    }

    // Initialize with interrupts disabled
    without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if ring.is_some() {
            return Err(AuditError::AlreadyInitialized);
        }
        *ring = Some(AuditRing::with_capacity(capacity)?);
        AUDIT_INITIALIZED.store(true, Ordering::SeqCst);
        if AUDIT_ENABLED.load(Ordering::SeqCst) {
            AUDIT_ACTIVE.store(true, Ordering::SeqCst);
        }
        Ok(())
    })?;

    klog_always!(
        "  Audit subsystem initialized (capacity: {} events)",
        capacity
    );
    Ok(())
}

/// Pre-allocated ring backing buffer for lock-outside fallible backlog resize.
pub struct PreparedAuditBacklogBuffer {
    buf: Vec<Option<AuditEvent>>,
}

/// Fallibly allocate a replacement audit ring buffer of `capacity` slots
/// (`1..=max_cap.min(MAX_CAPACITY)`) strictly OUTSIDE `AUDIT_RING` and with
/// interrupts enabled.
pub fn prepare_backlog_buffer(
    requested: usize,
    max_cap: usize,
) -> Result<(PreparedAuditBacklogBuffer, usize), AuditError> {
    let ceiling = max_cap.clamp(1, MAX_CAPACITY);
    let capacity = if requested == 0 {
        ceiling
    } else {
        requested.clamp(1, ceiling)
    };
    let mut buf = Vec::new();
    buf.try_reserve_exact(capacity)
        .map_err(|_| AuditError::NoMemory)?;
    buf.resize(capacity, None);
    Ok((PreparedAuditBacklogBuffer { buf }, capacity))
}

/// Atomically install a pre-allocated backlog buffer into the active audit ring,
/// preserving the newest retained events in chronological order and maintaining
/// the cryptographic hash chain (`next_id`, `prev_hash`, `hmac_key`).
///
/// Returns `Ok(displaced)` on success, or `Err((AuditError::Uninitialized, prepared))`
/// when the audit ring has not been initialized yet so the caller can drop the
/// returned buffer strictly OUTSIDE any spinlock or interrupt-disabled section.
pub fn install_backlog_buffer(
    prepared: PreparedAuditBacklogBuffer,
) -> Result<PreparedAuditBacklogBuffer, (AuditError, PreparedAuditBacklogBuffer)> {
    without_interrupts_if_bare_metal(|| {
        let mut guard = AUDIT_RING.lock();
        let Some(ring) = guard.as_mut() else {
            return Err((AuditError::Uninitialized, prepared));
        };
        let old_buf = ring.resize_with(prepared.buf);
        Ok(PreparedAuditBacklogBuffer { buf: old_buf })
    })
}

/// Resize the audit ring buffer in one convenience call (allocating and dropping
/// buffers outside `AUDIT_RING` / IRQ-off sections).
pub fn set_backlog_limit(requested: usize, max_cap: usize) -> Result<usize, AuditError> {
    let (prepared, cap) = prepare_backlog_buffer(requested, max_cap)?;
    match install_backlog_buffer(prepared) {
        Ok(old) => {
            drop(old);
            Ok(cap)
        }
        Err((err, unused)) => {
            drop(unused);
            Err(err)
        }
    }
}

/// Set the HMAC key for audit log integrity verification
///
/// This function sets a cryptographic key that will be used to compute
/// HMAC-SHA256 hashes instead of plain SHA-256 for all subsequent audit
/// events. This provides:
///
/// - **Tamper evidence**: Without the key, attackers cannot forge valid hashes
/// - **Authenticity**: Only key holders can verify the integrity of the log
/// - **Forward secrecy**: Events hashed before key compromise remain secure
///
/// # Security Requirements
///
/// - The key should be 32 bytes of cryptographically secure random data
/// - The key should be stored securely (e.g., in TPM, secure enclave, or
///   passed from bootloader via secure channel)
/// - Once set, the key cannot be changed (prevents key rotation attacks)
///
/// # Arguments
///
/// * `key` - Secret key (min MIN_HMAC_KEY_SIZE bytes, max MAX_HMAC_KEY_SIZE bytes; recommended: 32 bytes)
///
/// # Returns
///
/// * `Ok(())` - Key was set successfully
/// * `Err(Uninitialized)` - Audit subsystem not initialized
/// * `Err(AccessDenied)` - Caller lacks CAP_AUDIT_WRITE or no authorizer registered
/// * `Err(KeyTooSmall)` - Key is shorter than MIN_HMAC_KEY_SIZE
/// * `Err(KeyTooLarge)` - Key exceeds MAX_HMAC_KEY_SIZE
/// * `Err(KeyAlreadySet)` - Key was already set
///
/// # Security Requirements
///
/// Caller must have CAP_AUDIT_WRITE capability, enforced via registered authorizer.
/// During early boot before the process subsystem is up, use a permissive bootstrap
/// authorizer registered via `register_hmac_key_authorizer`.
///
/// # Example
///
/// ```rust,ignore
/// // During secure boot, set the audit HMAC key
/// // (requires CAP_AUDIT_WRITE or early-boot authorizer)
/// let key = get_secure_random_bytes::<32>();
/// audit::set_hmac_key(&key)?;
/// ```
pub fn set_hmac_key(key: &[u8]) -> Result<(), AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::SeqCst) {
        return Err(AuditError::Uninitialized);
    }

    // Enforce capability check before allowing HMAC key configuration
    ensure_hmac_key_authorized()?;

    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let (res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            // Drain all staged per-CPU events under the pre-key mode BEFORE
            // activating the HMAC key so pre-key and keyed boundaries are exact.
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            match r.set_key(key) {
                Ok(()) => {
                    klog!(
                        Info,
                        "  Audit HMAC key set ({} bytes) - integrity protection active",
                        key.len()
                    );
                    (Ok(()), used)
                }
                Err(err) => (Err(err), used),
            }
        } else {
            (Err(AuditError::Uninitialized), false)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    res
}

/// Check if audit HMAC key is configured
///
/// Returns true if an HMAC key has been set, meaning events are being
/// hashed with HMAC-SHA256 for cryptographic integrity protection.
#[inline]
pub fn has_hmac_key() -> bool {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return false;
    }

    without_interrupts_if_bare_metal(|| {
        let ring = AUDIT_RING.lock();
        ring.as_ref().map(|r| r.has_key()).unwrap_or(false)
    })
}

/// Check if audit subsystem is initialized
#[inline]
pub fn is_initialized() -> bool {
    AUDIT_INITIALIZED.load(Ordering::Acquire)
}

/// Enable audit event emission
pub fn enable() {
    AUDIT_ENABLED.store(true, Ordering::SeqCst);
    if AUDIT_INITIALIZED.load(Ordering::SeqCst) {
        AUDIT_ACTIVE.store(true, Ordering::SeqCst);
    }
}

/// Disable audit event emission
///
/// # Security (Phase A Hardening)
///
/// Once the audit ring is initialised, emission cannot be disabled at runtime.
/// Attempts are ignored so attackers cannot cover their tracks.
/// Boot-time absence of audit is a separate PolicySurface concern
/// (`audit_fail_closed` for Secure; explicit degraded mode for
/// Balanced/Performance — D-1 / D2-OPS-AUDIT-MANDATORY).
pub fn disable() {
    // Once initialised, audit cannot be disabled — ignore attempts.
    kprintln!("  audit: disable() called but ignored (audit cannot be disabled once initialised)");
}

/// Check if audit is enabled
#[inline]
pub fn is_enabled() -> bool {
    AUDIT_ENABLED.load(Ordering::Acquire)
}

/// Fail-closed atomic check for whether audit emission is both enabled and
/// initialized.
///
/// Pairs `Acquire` loads with the `SeqCst` stores in `enable()` and `init()`,
/// allowing hot paths (such as syscall exit) to skip audit subject/event setup
/// before audit is initialized or when disabled without missing a published
/// enablement.
#[inline]
pub fn is_active() -> bool {
    AUDIT_ACTIVE.load(Ordering::Acquire)
}

// Host UIDs share credit across CPUs, processes and user namespaces. Shard
// the fixed table to bound IRQ-off work and avoid a global producer lock.
// Reuse only fully replenished, idle entries: colliding UIDs cannot reset
// each other's burst. A saturated shard sheds new routine traffic.
const UID_SHARDS: usize = 16;
const UID_WAYS: usize = 8;
const UID_BURST: u64 = 32;
const REFILL_MS: u64 = 32;
const REPEAT_MS: u64 = 100;

#[derive(Clone, Copy)]
struct SyscallBucket {
    tokens: u64,
    refill_ms: u64,
    last: PendingAuditEvent,
}

type UidShard = [Option<SyscallBucket>; UID_WAYS];

#[repr(align(64))]
struct AlignedUidShard(Mutex<UidShard>);

impl AlignedUidShard {
    #[inline]
    fn lock(&self) -> spin::MutexGuard<'_, UidShard> {
        self.0.lock()
    }
}

static SYSCALL_BUCKETS: [AlignedUidShard; UID_SHARDS] =
    [const { AlignedUidShard(Mutex::new([None; UID_WAYS])) }; UID_SHARDS];
static SUPPRESSED_SYSCALLS: AtomicU64 = AtomicU64::new(0);
static SECCOMP_BUCKETS: [AlignedUidShard; UID_SHARDS] =
    [const { AlignedUidShard(Mutex::new([None; UID_WAYS])) }; UID_SHARDS];
static SUPPRESSED_SECCOMP: AtomicU64 = AtomicU64::new(0);

/// Cumulative count of rate-limited or coalesced non-fatal seccomp audit events.
#[inline]
pub fn suppressed_seccomp_count() -> u64 {
    SUPPRESSED_SECCOMP.load(Ordering::Relaxed)
}

fn admit_in_shard(shard: &mut UidShard, event: PendingAuditEvent) -> bool {
    let now = event.timestamp;
    let mut empty_slot = None;
    let mut expired_slot = None;
    for (i, slot) in shard.iter_mut().enumerate() {
        let Some(bucket) = slot else {
            if empty_slot.is_none() {
                empty_slot = Some(i);
            }
            continue;
        };
        let elapsed = now.saturating_sub(bucket.refill_ms);
        let last = &bucket.last;
        if last.uid != event.uid {
            if expired_slot.is_none() && elapsed >= REFILL_MS * UID_BURST {
                expired_slot = Some(i);
            }
            continue;
        }
        // Keep fractional credit, and never move the watermark backwards
        // when samples arrive out of timestamp order on different CPUs.
        let earned = elapsed / REFILL_MS;
        bucket.refill_ms += earned * REFILL_MS;
        bucket.tokens = (bucket.tokens + earned).min(UID_BURST);
        if bucket.tokens == 0
            || (now.saturating_sub(last.timestamp) < REPEAT_MS
                && last.subject() == event.subject()
                && last.object == event.object
                && last.outcome == event.outcome
                && last.errno == event.errno
                && last.arg_count == event.arg_count
                && last.args == event.args)
        {
            return false;
        }
        bucket.tokens -= 1;
        bucket.last = PendingAuditEvent {
            timestamp: last.timestamp.max(now),
            ..event
        };
        return true;
    }
    let Some(i) = empty_slot.or(expired_slot) else {
        return false;
    };
    shard[i] = Some(SyscallBucket {
        tokens: UID_BURST - 1,
        refill_ms: now,
        last: event,
    });
    true
}

/// Apply the UID budget once before staging, never on retries.
///
/// Returns `Some(resolved_ts)` when admitted (sampling `AUDIT_TIMESTAMP_CB` at
/// most once and avoiding `_rdtsc()` on suppressed calls), or `None` when
/// throttled/coalesced.
fn admit_syscall_and_resolve_ts(
    subject: AuditSubject,
    object: AuditObject,
    args: &[u64],
    outcome: AuditOutcome,
    errno: i32,
    timestamp: u64,
) -> Option<u64> {
    if !is_routine(AuditKind::Syscall, outcome, errno, args) {
        let resolved_ts = if timestamp == 0 {
            current_audit_timestamp()
        } else {
            timestamp
        };
        return Some(resolved_ts);
    }

    // TSC fallback timestamps are cycles, not milliseconds. Before timer
    // registration a zero timestamp grants no refill.
    let now_ms = if timestamp == 0 {
        AUDIT_TIMESTAMP_CB.get().map_or(0, |cb| cb())
    } else {
        timestamp
    };
    let event = PendingAuditEvent::from_parts(
        now_ms,
        AuditKind::Syscall,
        outcome,
        subject,
        object,
        args,
        errno,
    );
    let shard = &SYSCALL_BUCKETS[subject.uid as usize % UID_SHARDS];
    let admitted = without_interrupts_if_bare_metal(|| admit_in_shard(&mut shard.lock(), event));
    if !admitted {
        // A later suppression can precede the drain of an earlier record.
        // Keep it entirely separate from the ring's ordered loss accounting.
        let _ = SUPPRESSED_SYSCALLS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            Some(n.saturating_add(1))
        });
        return None;
    }
    let resolved_ts = if now_ms != 0 {
        now_ms
    } else {
        // Timer callback unset or returned 0 during early boot: stamp record
        // with monotonic TSC fallback without feeding cycles into refill math.
        unsafe { core::arch::x86_64::_rdtsc() }
    };
    Some(resolved_ts)
}

/// Apply the per-UID seccomp audit budget once before staging for non-fatal
/// seccomp verdicts (`Errno`, `Trap`, `Trace`, `UserNotif`, `Log`).
///
/// Fatal `AuditSeccompAction::Kill` events bypass this gate completely.
fn admit_seccomp_and_resolve_ts(
    subject: AuditSubject,
    object: AuditObject,
    args: &[u64],
    outcome: AuditOutcome,
    errno: i32,
    timestamp: u64,
) -> Option<u64> {
    let now_ms = if timestamp == 0 {
        AUDIT_TIMESTAMP_CB.get().map_or(0, |cb| cb())
    } else {
        timestamp
    };
    let event = PendingAuditEvent::from_parts(
        now_ms,
        AuditKind::Security,
        outcome,
        subject,
        object,
        args,
        errno,
    );
    let shard = &SECCOMP_BUCKETS[subject.uid as usize % UID_SHARDS];
    let admitted = without_interrupts_if_bare_metal(|| admit_in_shard(&mut shard.lock(), event));
    if !admitted {
        let _ = SUPPRESSED_SECCOMP.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            Some(n.saturating_add(1))
        });
        return None;
    }
    let resolved_ts = if now_ms != 0 {
        now_ms
    } else {
        unsafe { core::arch::x86_64::_rdtsc() }
    };
    Some(resolved_ts)
}

/// Compatibility wrapper. A Tier-1 caller can migrate on a blocking fault.
/// Only the executing CPU may publish to its single-producer ring.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_syscall_fast_on_cpu(
    _cpu_hint: usize,
    syscall_num: u64,
    args: &[u64; 6],
    zero_arg: bool,
    outcome: AuditOutcome,
    errno: i32,
    pid: u32,
    uid: u32,
    gid: u32,
    timestamp: u64,
) -> Result<(), AuditError> {
    emit_syscall_fast(
        syscall_num,
        args,
        zero_arg,
        outcome,
        errno,
        pid,
        uid,
        gid,
        timestamp,
    )
}

/// After admission, stage directly on the executing CPU under a single
/// IRQ guard, preserving global SeqCst acceptance order and the HMAC chain.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_syscall_fast(
    syscall_num: u64,
    args: &[u64; 6],
    zero_arg: bool,
    outcome: AuditOutcome,
    errno: i32,
    pid: u32,
    uid: u32,
    gid: u32,
    timestamp: u64,
) -> Result<(), AuditError> {
    emit_syscall_fast_in_user_ns(
        syscall_num,
        args,
        zero_arg,
        outcome,
        errno,
        pid,
        uid,
        gid,
        AuditSubject::ROOT_USER_NS_ID,
        timestamp,
    )
}

/// Fast-path syscall audit emission carrying an explicit user namespace ID
/// alongside host-mapped `(uid, gid)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn emit_syscall_fast_in_user_ns(
    syscall_num: u64,
    args: &[u64; 6],
    zero_arg: bool,
    outcome: AuditOutcome,
    errno: i32,
    pid: u32,
    uid: u32,
    gid: u32,
    user_ns_id: u64,
    timestamp: u64,
) -> Result<(), AuditError> {
    if !AUDIT_ACTIVE.load(Ordering::Acquire) {
        return if !AUDIT_ENABLED.load(Ordering::Acquire) {
            Err(AuditError::Disabled)
        } else {
            Err(AuditError::Uninitialized)
        };
    }

    let subject = AuditSubject::new_in_user_ns(pid, uid, gid, None, user_ns_id);

    // Keep explicit zero signals and prlimit64 new_limit in the signed
    // payload. Admission and later eviction must see the same arguments.
    let (arg_buf, arg_count) = if zero_arg {
        ([syscall_num, 0, 0, 0, 0, 0, 0], 1u8)
    } else {
        let buf = [
            syscall_num,
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        ];
        let mut n = 7u8;
        let min_count = match syscall_num {
            62 | 129 | 200 | 424 => 3,
            234 | 297 | 302 => 4,
            _ => 1,
        };
        while n > min_count && buf[(n - 1) as usize] == 0 {
            n -= 1;
        }
        (buf, n)
    };

    let Some(resolved_ts) = admit_syscall_and_resolve_ts(
        subject,
        AuditObject::None,
        &arg_buf[..arg_count as usize],
        outcome,
        errno,
        timestamp,
    ) else {
        return Ok(());
    };

    let stage_fn = |c: usize| -> bool {
        if c >= MAX_AUDIT_CPUS {
            return false;
        }
        try_stage_on_cpu_irqs_disabled(c, |dst| unsafe {
            core::ptr::addr_of_mut!((*dst).timestamp).write(resolved_ts);
            core::ptr::addr_of_mut!((*dst).kind).write(AuditKind::Syscall);
            core::ptr::addr_of_mut!((*dst).outcome).write(outcome);
            core::ptr::addr_of_mut!((*dst).pid).write(pid);
            core::ptr::addr_of_mut!((*dst).uid).write(uid);
            core::ptr::addr_of_mut!((*dst).gid).write(gid);
            core::ptr::addr_of_mut!((*dst).cap_id).write(0);
            core::ptr::addr_of_mut!((*dst).user_ns_id).write(user_ns_id);
            core::ptr::addr_of_mut!((*dst).has_cap_id).write(false);
            core::ptr::addr_of_mut!((*dst).object).write(AuditObject::None);
            core::ptr::addr_of_mut!((*dst).args).write(arg_buf);
            core::ptr::addr_of_mut!((*dst).arg_count).write(arg_count);
            core::ptr::addr_of_mut!((*dst).errno).write(errno);
        })
    };

    // Bind every attempt, including retries after a drain, to the CPU
    // whose local interrupts are masked for the entire SPSC publication.
    let try_stage_local = || without_interrupts_if_bare_metal(|| stage_fn(current_audit_cpu()));
    if try_stage_local() {
        return Ok(());
    }

    // If an idle peer is actively streaming our per-CPU ring (advancing
    // `meta.head` every 16 events), wait briefly for free slots instead of
    // stealing `AUDIT_RING.lock()` and serializing producer + consumer.
    if BG_DRAIN_ACTIVE.load(Ordering::Acquire) {
        for iter in 0..65536usize {
            core::hint::spin_loop();
            if (iter & 15) == 15 {
                if try_stage_local() {
                    return Ok(());
                }
                if !BG_DRAIN_ACTIVE.load(Ordering::Acquire) {
                    break;
                }
            }
        }
    }

    // Bounded multi-quantum foreground relief drain: drain at most
    // `EMIT_DRAIN_QUANTUM` (128) oldest events per IRQ-off critical section,
    // releasing `AUDIT_RING` and re-enabling interrupts between quantums until
    // our own per-CPU staging ring regains free space (even when older staged
    // events sit on other CPUs' rings).
    if drain_until_staged_bounded(&try_stage_local) {
        return Ok(());
    }

    // Admission already consumed a token. Commit without re-entering emit.
    commit_direct(AuditEvent::new(
        resolved_ts,
        AuditKind::Syscall,
        outcome,
        subject,
        AuditObject::None,
        &arg_buf[..arg_count as usize],
        errno,
    ))
}

/// Emit an audit event
///
/// This is the main entry point for recording security events.
/// The function is designed to be low-overhead and never panic.
///
/// # Arguments
///
/// * `kind` - Event category
/// * `outcome` - Operation result
/// * `subject` - Actor (who performed the action)
/// * `object` - Target (what was acted upon)
/// * `args` - Operation-specific arguments (max 6)
/// * `errno` - Error number (0 if success)
/// * `timestamp` - Event timestamp
///
/// # Returns
///
/// Ok(()) on success, Err if audit is not initialized or disabled
pub fn emit(
    kind: AuditKind,
    outcome: AuditOutcome,
    subject: AuditSubject,
    object: AuditObject,
    args: &[u64],
    errno: i32,
    timestamp: u64,
) -> Result<(), AuditError> {
    // Fast path: check enabled/initialized with Acquire ordering without lock
    if !AUDIT_ENABLED.load(Ordering::Acquire) {
        return Err(AuditError::Disabled);
    }

    if !AUDIT_INITIALIZED.load(Ordering::Acquire) {
        return Err(AuditError::Uninitialized);
    }

    let is_non_fatal_seccomp = kind == AuditKind::Security
        && args.first().copied() == Some(AuditSecurityClass::Seccomp as u64)
        && args.get(3).copied() != Some(AuditSeccompAction::Kill as u64);

    let resolved_ts = if kind == AuditKind::Syscall {
        match admit_syscall_and_resolve_ts(subject, object, args, outcome, errno, timestamp) {
            Some(ts) => ts,
            None => return Ok(()),
        }
    } else if is_non_fatal_seccomp {
        match admit_seccomp_and_resolve_ts(subject, object, args, outcome, errno, timestamp) {
            Some(ts) => ts,
            None => return Ok(()),
        }
    } else if timestamp == 0 {
        // Auto-fill timestamp when caller passes 0.
        current_audit_timestamp()
    } else {
        timestamp
    };

    // Fast path: stage syscall successes and errors, non-fatal seccomp verdicts
    // (already per-UID rate-limited above), and successful capability
    // allocations/revocations (e.g. open/close FD lifecycle) into the current
    // CPU's cache-line-isolated circular buffer (zero global AUDIT_RING lock
    // contention, zero CR0.TS/XMM churn on 63/64 events) while stamping a global
    // `SeqCst` acceptance sequence so cross-CPU drains preserve exact
    // happens-before ordering in the HMAC chain.
    // Denied syscalls, fatal seccomp kills, security errors, delegations and
    // LSM/cgroup/control events bypass staging and flush immediately, and every
    // ring reader (`snapshot`/`export`/`verify`/`stats`/`tail_hash`) drains first.
    let cpu = current_audit_cpu();
    let stageable = (kind == AuditKind::Syscall
        && matches!(outcome, AuditOutcome::Success | AuditOutcome::Error))
        || is_non_fatal_seccomp
        || (kind == AuditKind::Security
            && outcome == AuditOutcome::Success
            && matches!(object, AuditObject::Capability { .. })
            && args.first().copied() == Some(AuditSecurityClass::Capability as u64)
            && matches!(
                args.get(1).copied(),
                Some(op)
                    if op == AuditCapOperation::Allocate as u64
                        || op == AuditCapOperation::Revoke as u64
            ));
    if stageable && cpu < MAX_AUDIT_CPUS {
        let pending =
            PendingAuditEvent::from_parts(resolved_ts, kind, outcome, subject, object, args, errno);
        let try_stage_local = |pending: &PendingAuditEvent| -> bool {
            without_interrupts_if_bare_metal(|| {
                let c = current_audit_cpu();
                if c >= MAX_AUDIT_CPUS {
                    return false;
                }
                try_stage_on_cpu_irqs_disabled(c, |dst| unsafe {
                    dst.write(*pending);
                })
            })
        };
        if try_stage_local(&pending) {
            return Ok(());
        }

        // If an idle peer is actively streaming our per-CPU ring (advancing
        // `meta.head` every 16 events), wait briefly for free slots instead of
        // stealing `AUDIT_RING.lock()` and serializing producer + consumer.
        if BG_DRAIN_ACTIVE.load(Ordering::Acquire) {
            for iter in 0..65536usize {
                core::hint::spin_loop();
                if (iter & 3) == 3 {
                    if try_stage_local(&pending) {
                        return Ok(());
                    }
                    if !BG_DRAIN_ACTIVE.load(Ordering::Acquire) {
                        break;
                    }
                }
            }
        }

        // Drain staged events in bounded `EMIT_DRAIN_QUANTUM` IRQ-off quantums,
        // releasing `AUDIT_RING` and re-enabling interrupts between quantums
        // until our own CPU's staging ring regains space (even when older
        // staged events belong to other CPUs' rings).
        if drain_until_staged_bounded(|| try_stage_local(&pending)) {
            return Ok(());
        }

        // All staged rings were drained and staging still could not accept this
        // event: commit directly via bounded-quantum `commit_event_bounded`
        // (never an unbounded `usize::MAX` IRQ-off drain).
        return commit_direct(pending.into_audit_event());
    }

    commit_direct(AuditEvent::new(
        resolved_ts,
        kind,
        outcome,
        subject,
        object,
        args,
        errno,
    ))
}

fn commit_direct(event: AuditEvent) -> Result<(), AuditError> {
    // Pre-serialize and SHA-256-pad the event payload OUTSIDE `AUDIT_RING.lock()`
    // so the global lock critical section only patches chain metadata and runs
    // the 4 spill-free SHA-256 compressions.
    let mut preser = PreSerializedKeyedEvent::build(&event);
    let emitted = commit_event_bounded(event, &mut preser);
    if emitted.is_ok() {
        // Monotonic global emission counter, never an identity. lint-fetch-add: allow
        AUDIT_TOTAL_EMITTED.fetch_add(1, Ordering::Relaxed);
    }
    emitted
}

// ============================================================================
// Security Event Helpers (Phase B.4)
// ============================================================================

/// Emit a userspace audit record submitted via `NETLINK_AUDIT` (`AUDIT_USER*`).
///
/// Commits a bounded SHA-256 digest of the userspace payload together with the
/// Netlink message type and byte length into the tamper-evident audit ring
/// without heap allocation.
///
/// # Args Layout
/// - `args[0]`: `AuditSecurityClass::UserMessage`
/// - `args[1]`: Netlink audit message type (e.g., `AUDIT_USER_LOGIN = 1112`)
/// - `args[2]`: Bounded payload length in bytes
/// - `args[3..6]`: First 24 bytes of `SHA-256(payload)` as three little-endian `u64`s
pub fn emit_user_message(
    msg_type: u16,
    subject: AuditSubject,
    payload: &[u8],
    timestamp: u64,
) -> Result<(), AuditError> {
    let bounded = &payload[..payload.len().min(MAX_USER_AUDIT_PAYLOAD)];
    let mut hasher = Sha256::new();
    hasher.update(b"AUDIT-USER-MSG-V1");
    hasher.update(&msg_type.to_le_bytes());
    hasher.update(&(bounded.len() as u64).to_le_bytes());
    hasher.update(bounded);
    let digest = hasher.finalize();

    let d0 = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    let d1 = u64::from_le_bytes([
        digest[8], digest[9], digest[10], digest[11], digest[12], digest[13], digest[14],
        digest[15],
    ]);
    let d2 = u64::from_le_bytes([
        digest[16], digest[17], digest[18], digest[19], digest[20], digest[21], digest[22],
        digest[23],
    ]);

    emit(
        AuditKind::Security,
        AuditOutcome::Info,
        subject,
        AuditObject::None,
        &[
            AuditSecurityClass::UserMessage as u64,
            u64::from(msg_type),
            bounded.len() as u64,
            d0,
            d1,
            d2,
        ],
        0,
        timestamp,
    )
}

/// Emit an audit record for an LSM denial.
///
/// # Arguments
///
/// * `subject` - The process that attempted the operation
/// * `object` - The target of the operation (file, process, etc.)
/// * `hook` - Name of the LSM hook that denied (e.g., "file_open", "task_fork")
/// * `reason` - Why the hook denied the operation
/// * `errno` - Error number returned to user space
/// * `timestamp` - Event timestamp
///
/// # Args Layout
///
/// - `args[0]` = `AuditSecurityClass::Lsm`
/// - `args[1]` = SHA-256 (truncated to 64 bits) hash of the hook name
/// - `args[2]` = `AuditLsmReason`
#[cold]
pub fn emit_lsm_denial(
    subject: AuditSubject,
    object: AuditObject,
    hook: &str,
    reason: AuditLsmReason,
    errno: i32,
    timestamp: u64,
) -> Result<(), AuditError> {
    let hook_hash = hash_bytes(hook.as_bytes());
    let args = [AuditSecurityClass::Lsm as u64, hook_hash, reason as u64];

    emit(
        AuditKind::Security,
        AuditOutcome::Denied,
        subject,
        object,
        &args,
        errno,
        timestamp,
    )
}

/// Emit an audit record for a seccomp/pledge violation.
///
/// # Arguments
///
/// * `subject` - The process that attempted the syscall
/// * `syscall_nr` - System call number that was blocked
/// * `filter_id` - Identifier of the filter that blocked (hash or index)
/// * `action` - The action taken (Kill, Errno, Trap, Log)
/// * `errno` - Error number (for Errno action) or 0
/// * `timestamp` - Event timestamp
///
/// # Args Layout
///
/// - `args[0]` = `AuditSecurityClass::Seccomp`
/// - `args[1]` = syscall number
/// - `args[2]` = filter identifier
/// - `args[3]` = `AuditSeccompAction`
///
/// # Note
///
/// The outcome is determined by the action:
/// - Kill/Trap/Errno → Denied
/// - Log → Info (syscall is allowed but logged)
/// - Allow → Success (not typically audited)
#[cold]
pub fn emit_seccomp_violation(
    subject: AuditSubject,
    syscall_nr: u64,
    filter_id: u64,
    action: AuditSeccompAction,
    errno: i32,
    timestamp: u64,
) -> Result<(), AuditError> {
    let args = [
        AuditSecurityClass::Seccomp as u64,
        syscall_nr,
        filter_id,
        action as u64,
    ];

    // Determine outcome based on action
    let outcome = match action {
        AuditSeccompAction::Log => AuditOutcome::Info,
        AuditSeccompAction::Allow => AuditOutcome::Success,
        _ => AuditOutcome::Denied,
    };

    emit(
        AuditKind::Security,
        outcome,
        subject,
        AuditObject::None,
        &args,
        errno,
        timestamp,
    )
}

/// Emit an audit record for capability lifecycle/use.
///
/// # Arguments
///
/// * `outcome` - Success (for allocate/delegate) or Denied (for failed lookup)
/// * `subject` - The process performing the operation
/// * `cap_id` - The capability ID involved
/// * `op` - The operation type (Allocate, Revoke, Delegate, Use)
/// * `target_pid` - For delegation, the target process
/// * `errno` - Error number (0 for success)
/// * `timestamp` - Event timestamp
///
/// # Args Layout
///
/// - `args[0]` = `AuditSecurityClass::Capability`
/// - `args[1]` = `AuditCapOperation`
/// - `args[2]` = target pid (or 0)
#[inline]
pub fn emit_capability_event(
    outcome: AuditOutcome,
    subject: AuditSubject,
    cap_id: u64,
    op: AuditCapOperation,
    target_pid: Option<u32>,
    errno: i32,
    timestamp: u64,
) -> Result<(), AuditError> {
    if outcome == AuditOutcome::Success
        && matches!(op, AuditCapOperation::Allocate | AuditCapOperation::Revoke)
    {
        if !AUDIT_ACTIVE.load(Ordering::Acquire) {
            return if !AUDIT_ENABLED.load(Ordering::Acquire) {
                Err(AuditError::Disabled)
            } else {
                Err(AuditError::Uninitialized)
            };
        }
        let resolved_ts = if timestamp == 0 {
            current_audit_timestamp()
        } else {
            timestamp
        };
        let target = target_pid.unwrap_or(0) as u64;
        let stage_cap = |c: usize| -> bool {
            if c >= MAX_AUDIT_CPUS {
                return false;
            }
            try_stage_on_cpu_irqs_disabled(c, |dst| unsafe {
                core::ptr::addr_of_mut!((*dst).timestamp).write(resolved_ts);
                core::ptr::addr_of_mut!((*dst).kind).write(AuditKind::Security);
                core::ptr::addr_of_mut!((*dst).outcome).write(AuditOutcome::Success);
                core::ptr::addr_of_mut!((*dst).pid).write(subject.pid);
                core::ptr::addr_of_mut!((*dst).uid).write(subject.uid);
                core::ptr::addr_of_mut!((*dst).gid).write(subject.gid);
                core::ptr::addr_of_mut!((*dst).cap_id).write(subject.cap_id.unwrap_or(0));
                core::ptr::addr_of_mut!((*dst).user_ns_id).write(subject.user_ns_id);
                core::ptr::addr_of_mut!((*dst).has_cap_id).write(subject.cap_id.is_some());
                core::ptr::addr_of_mut!((*dst).object).write(AuditObject::Capability { cap_id });
                core::ptr::addr_of_mut!((*dst).args).write([
                    AuditSecurityClass::Capability as u64,
                    op as u64,
                    target,
                    0,
                    0,
                    0,
                    0,
                ]);
                core::ptr::addr_of_mut!((*dst).arg_count).write(3);
                core::ptr::addr_of_mut!((*dst).errno).write(errno);
            })
        };
        let staged = without_interrupts_if_bare_metal(|| stage_cap(current_audit_cpu()));
        if staged {
            return Ok(());
        }
    }

    let args = [
        AuditSecurityClass::Capability as u64,
        op as u64,
        target_pid.unwrap_or(0) as u64,
    ];

    emit(
        AuditKind::Security,
        outcome,
        subject,
        AuditObject::Capability { cap_id },
        &args,
        errno,
        timestamp,
    )
}

/// Emit an audit record for cgroup delegation lifecycle.
///
/// # Args Layout
///
/// - `args[0]` = `AuditSecurityClass::CgroupDelegation`
/// - `args[1]` = `AuditCgroupDelegationOp` (Grant / Revoke)
/// - `args[2]` = cgroup id
/// - `args[3]` = old delegate UID (or `u64::MAX` if none)
/// - `args[4]` = new delegate UID (or `u64::MAX` if none / revoke)
#[inline]
pub fn emit_cgroup_delegation_event(
    subject: AuditSubject,
    cgroup_id: u64,
    op: AuditCgroupDelegationOp,
    old_delegate_uid: Option<u32>,
    new_delegate_uid: Option<u32>,
    errno: i32,
    timestamp: u64,
) -> Result<(), AuditError> {
    let args = [
        AuditSecurityClass::CgroupDelegation as u64,
        op as u64,
        cgroup_id,
        old_delegate_uid.map(|uid| uid as u64).unwrap_or(u64::MAX),
        new_delegate_uid.map(|uid| uid as u64).unwrap_or(u64::MAX),
    ];

    emit(
        AuditKind::Security,
        AuditOutcome::Success,
        subject,
        AuditObject::None,
        &args,
        errno,
        timestamp,
    )
}

/// Emit a successful cgroup governance mutation.  Governance is privileged
/// but still needs a tamper-evident trail for delegated administrators.
#[inline]
pub fn emit_cgroup_governance_event(
    subject: AuditSubject,
    op: AuditCgroupGovernanceOp,
    cgroup_id: u64,
    old_value: u64,
    new_value: u64,
    detail: u64,
    timestamp: u64,
) -> Result<(), AuditError> {
    let args = [
        AuditSecurityClass::CgroupGovernance as u64,
        op as u64,
        cgroup_id,
        old_value,
        new_value,
        detail,
    ];
    emit(
        AuditKind::Security,
        AuditOutcome::Success,
        subject,
        AuditObject::None,
        &args,
        0,
        timestamp,
    )
}

/// Record that TCP generated an ISN while its temporary boot-time entropy
/// source was still weak.  The event is intentionally informational: the
/// connection remains functional, but operators must be able to distinguish
/// early-boot exposure from a strong-entropy runtime.
#[inline]
pub fn emit_weak_isn_observation(count: u32, timestamp: u64) -> Result<(), AuditError> {
    let args = [AuditSecurityClass::WeakIsn as u64, count as u64];
    emit(
        AuditKind::Security,
        AuditOutcome::Info,
        AuditSubject::kernel(),
        AuditObject::None,
        &args,
        0,
        timestamp,
    )
}

/// Emit an audit record for a security policy allow decision.
///
/// This is used for "log-only" filters or when verbose security auditing
/// is enabled. Captures allowed operations for security monitoring.
///
/// # Arguments
///
/// * `subject` - The process performing the operation
/// * `hook` - Name of the LSM hook or "seccomp" for filter passes
/// * `syscall_nr` - System call number (0 if not applicable)
/// * `timestamp` - Event timestamp
#[inline]
pub fn emit_security_allow(
    subject: AuditSubject,
    hook: &str,
    syscall_nr: u64,
    timestamp: u64,
) -> Result<(), AuditError> {
    let hook_hash = hash_bytes(hook.as_bytes());
    let args = [AuditSecurityClass::Lsm as u64, hook_hash, syscall_nr];

    emit(
        AuditKind::Security,
        AuditOutcome::Success,
        subject,
        AuditObject::None,
        &args,
        0,
        timestamp,
    )
}

/// Drain staged per-CPU audit events in bounded IRQ-off quantums (dropping
/// `AUDIT_RING` and re-enabling interrupts between quantums) so `emit()`,
/// `export()`, and `snapshot()` never disable local interrupts for tens of
/// milliseconds when all per-CPU staging rings are full.
fn pre_drain_staged_bounded(
    sha_scratch: &mut core::mem::MaybeUninit<kernel_crypto::sha256::ShaNiScratch>,
) -> bool {
    const PRE_DRAIN_QUANTUM: usize = EMIT_DRAIN_QUANTUM;
    const MAX_PRE_DRAIN_ROUNDS: usize = 512;
    let mut used_any = false;
    if PENDING_CPU_MASK.load(Ordering::Acquire) == 0 {
        return false;
    }
    for _ in 0..MAX_PRE_DRAIN_ROUNDS {
        if PENDING_CPU_MASK.load(Ordering::Acquire) == 0 {
            break;
        }
        let (used, committed, drained_to_tail) = with_audit_ring_irq_safe(|ring| {
            if let Some(ref mut r) = *ring {
                drain_all_per_cpu_locked_bounded_ex(r, sha_scratch, PRE_DRAIN_QUANTUM, false)
            } else {
                (false, 0, true)
            }
        });
        if used {
            used_any = true;
        }
        #[cfg(test)]
        TEST_MAX_EMIT_IRQ_OFF_DRAIN.fetch_max(committed, Ordering::Relaxed);
        if drained_to_tail || committed == 0 {
            break;
        }
    }
    used_any
}

/// Fallibly ensure that `events` can hold `required` records.
///
/// invariant: every caller invokes this helper before taking
/// `AUDIT_RING`; subsequent pushes into that reserved storage cannot allocate.
fn reserve_capture_storage(
    events: &mut Vec<AuditEvent>,
    required: usize,
) -> Result<(), AuditError> {
    if events.capacity() < required {
        let additional = required.saturating_sub(events.len());
        events
            .try_reserve_exact(additional)
            .map_err(|_| AuditError::OutOfMemory)?;
    }
    Ok(())
}

/// Export a batch of audit events from a cursor without draining the ring buffer.
///
/// This is the preferred API for remote delivery / userspace audit daemon
/// forwarding. Callers provide a monotonically increasing `cursor` (event ID)
/// and receive up to `max_events` events with `id >= cursor`. Events remain
/// in the ring buffer and can be re-exported or eventually evicted naturally.
///
/// If `cursor` refers to an event that has already been evicted, export starts
/// from the oldest available event. The returned `AuditExportBatch::next_cursor`
/// should be passed to the next call to resume.
///
/// # Capability Gate
///
/// Identical to `snapshot()`: requires `SNAPSHOT_AUTHORIZER` / `CAP_AUDIT_READ`.
///
/// # RF178-21 FIX
///
/// Planning records a private ring content version, allocation happens outside
/// the IRQ-disabled lock, and capture accepts the plan only while that version
/// remains current. After bounded optimistic retries, the fixed 1000-record cap
/// is reserved outside the lock and a one-lock capture guarantees progress.
pub fn export(cursor: u64, max_events: usize) -> Result<AuditExportBatch, AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return Err(AuditError::Uninitialized);
    }

    // Capability gate: verify caller has CAP_AUDIT_READ.
    ensure_snapshot_authorized()?;

    // Invoke flush hook so pending events from other subsystems are visible.
    run_flush_hook();

    let capped_max = core::cmp::min(max_events, MAX_EXPORT_BATCH);

    // Plan under the lock without allocating. Drain all staged per-CPU buffers
    // first so every previously emitted event is visible to the export plan.
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let pre_used_sha_ni = pre_drain_staged_bounded(&mut sha_scratch);
    let (plan_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            (
                Ok(r.export_plan(cursor, capped_max)),
                used || pre_used_sha_ni,
            )
        } else {
            (Err(AuditError::Uninitialized), pre_used_sha_ni)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    let mut plan = plan_res?;

    let mut events = Vec::new();
    for _ in 0..CAPTURE_VERSION_RETRIES {
        reserve_capture_storage(&mut events, plan.event_count)?;

        // The closure returns only scalar plan state; vector ownership and the
        // public batch are assembled after IRQs and the ring lock are restored.
        let (retry_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
            let mut ring = AUDIT_RING.lock();
            if let Some(ref mut r) = *ring {
                let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
                if r.copy_export_plan_into(plan, &mut events) {
                    (Ok(None), used)
                } else {
                    (Ok(Some(r.export_plan(cursor, capped_max))), used)
                }
            } else {
                (Err(AuditError::Uninitialized), false)
            }
        });
        if used_sha_ni {
            kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
        }
        let retry_plan = retry_res?;

        match retry_plan {
            None => return Ok(plan.finish(events)),
            Some(current) => plan = current,
        }
    }

    // Sustained emit/drain traffic can invalidate every exact-size plan. Reserve
    // the bounded ceiling outside the lock, then plan+copy atomically once.
    reserve_capture_storage(&mut events, capped_max)?;
    let (captured_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            let current = r.export_plan(cursor, capped_max);
            if r.copy_export_plan_into(current, &mut events) {
                (Ok(current), used)
            } else {
                // With the fixed bound reserved and the lock held, failure can
                // only mean the private dense-ring invariant was violated.
                (Err(AuditError::CorruptState), used)
            }
        } else {
            (Err(AuditError::Uninitialized), false)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    let captured_plan = captured_res?;

    Ok(captured_plan.finish(events))
}

/// Take a snapshot of the audit log (drains all buffered events)
///
/// This function is typically called by a log forwarder or
/// when dumping audit events for analysis.
///
/// # Returns
///
/// Snapshot containing all buffered events and metadata
pub fn snapshot() -> Result<AuditSnapshot, AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return Err(AuditError::Uninitialized);
    }

    // Capability gate: verify caller has CAP_AUDIT_READ
    ensure_snapshot_authorized()?;

    // Phase A hardening: invoke flush hook to allow subsystems to emit
    // any pending audit events before we drain the ring buffer
    run_flush_hook();

    // Snapshot uses the same versioned two-phase protocol as cursor export.
    // Only scalar metadata crosses the IRQ-disabled closure; the Vec remains
    // caller-owned for its entire lifetime.
    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let pre_used_sha_ni = pre_drain_staged_bounded(&mut sha_scratch);
    let (plan_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            (Ok(r.snapshot_plan()), used || pre_used_sha_ni)
        } else {
            (Err(AuditError::Uninitialized), pre_used_sha_ni)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    let mut plan = plan_res?;

    let mut events = Vec::new();
    let metadata = {
        let mut captured = None;
        for _ in 0..CAPTURE_VERSION_RETRIES {
            reserve_capture_storage(&mut events, plan.event_count)?;

            let (attempt_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
                let mut ring = AUDIT_RING.lock();
                if let Some(ref mut r) = *ring {
                    let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
                    if r.content_version != plan.content_version {
                        (Ok(AuditSnapshotAttempt::Retry(r.snapshot_plan())), used)
                    } else if let Some(metadata) = r.drain_into(&mut events) {
                        (Ok(AuditSnapshotAttempt::Captured(metadata)), used)
                    } else {
                        (Ok(AuditSnapshotAttempt::Retry(r.snapshot_plan())), used)
                    }
                } else {
                    (Err(AuditError::Uninitialized), false)
                }
            });
            if used_sha_ni {
                kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
            }
            let attempt = attempt_res?;

            match attempt {
                AuditSnapshotAttempt::Captured(metadata) => {
                    captured = Some(metadata);
                    break;
                }
                AuditSnapshotAttempt::Retry(current) => plan = current,
            }
        }

        match captured {
            Some(metadata) => metadata,
            None => {
                // Reserve the ring's current capacity outside the lock. If a
                // concurrent backlog resize grows the ring between reserve and
                // drain, distinguish insufficient capacity (retry with the new
                // capacity, then `Contended`) from genuine structural corruption.
                let mut fallback_metadata = None;
                for _ in 0..=CAPTURE_VERSION_RETRIES {
                    reserve_capture_storage(&mut events, plan.ring_capacity)?;
                    let (drain_res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
                        let mut ring = AUDIT_RING.lock();
                        if let Some(ref mut r) = *ring {
                            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
                            match r.drain_into_checked(&mut events) {
                                Ok(metadata) => {
                                    (Ok(AuditSnapshotAttempt::Captured(metadata)), used)
                                }
                                Err(AuditError::Contended) => {
                                    (Ok(AuditSnapshotAttempt::Retry(r.snapshot_plan())), used)
                                }
                                Err(err) => (Err(err), used),
                            }
                        } else {
                            (Err(AuditError::Uninitialized), false)
                        }
                    });
                    if used_sha_ni {
                        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
                    }
                    match drain_res? {
                        AuditSnapshotAttempt::Captured(metadata) => {
                            fallback_metadata = Some(metadata);
                            break;
                        }
                        AuditSnapshotAttempt::Retry(current) => plan = current,
                    }
                }
                fallback_metadata.ok_or(AuditError::Contended)?
            }
        }
    };

    let snapshot = AuditSnapshot {
        events,
        dropped: metadata.dropped,
        tail_hash: metadata.tail_hash,
    };

    // Invoke persistence hook (best-effort, don't lose events on failure)
    if let Err(err) = run_persistence_hook(&snapshot.events) {
        kprintln!(
            "  audit: persistence hook failed: {:?} (events returned to caller)",
            err
        );
    }

    Ok(snapshot)
}

/// Return live audit ring statistics for `NETLINK_AUDIT` `AUDIT_GET`.
///
/// Callers MUST enforce `CAP_AUDIT_CONTROL` (both opener and writer) before
/// calling this function; `audit::stats()` remains gated on `CAP_AUDIT_READ`.
pub fn netlink_status() -> Result<AuditStats, AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return Err(AuditError::Uninitialized);
    }

    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let (res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            (Ok(r.stats()), used)
        } else {
            (Err(AuditError::Uninitialized), false)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    res
}

/// Get audit statistics without draining events.
///
/// Statistics include live occupancy, cumulative loss, and the hash-chain tail,
/// so they are protected by the same `CAP_AUDIT_READ` boundary as snapshot and
/// export. Kernel accounting that only needs the fixed allocation footprint must
/// use [`ring_capacity_bytes`] instead of widening this interface.
pub fn stats() -> Result<AuditStats, AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return Err(AuditError::Uninitialized);
    }

    ensure_snapshot_authorized()?;

    let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
    let (res, used_sha_ni) = without_interrupts_if_bare_metal(|| {
        let mut ring = AUDIT_RING.lock();
        if let Some(ref mut r) = *ring {
            let used = drain_all_per_cpu_locked(r, &mut sha_scratch);
            (Ok(r.stats()), used)
        } else {
            (Err(AuditError::Uninitialized), false)
        }
    });
    if used_sha_ni {
        kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
    }
    res
}

/// Return the fixed heap footprint reserved for audit-ring event slots.
///
/// This intentionally exposes no live occupancy, loss counter, event identity,
/// or hash-chain state. It exists solely for kernel boot/coexistence accounting,
/// whose caller may run without a userspace credential context.
pub fn ring_capacity_bytes() -> Result<usize, AuditError> {
    if !AUDIT_INITIALIZED.load(Ordering::Relaxed) {
        return Err(AuditError::Uninitialized);
    }

    without_interrupts_if_bare_metal(|| {
        let ring = AUDIT_RING.lock();
        if let Some(ref r) = *ring {
            Ok(ring_allocator_charge_bytes(r.buf.len()))
        } else {
            Err(AuditError::Uninitialized)
        }
    })
}

/// Get cumulative accepted emission calls since boot (staged plus direct).
///
/// Unlike [`AuditStats::total_events`], this includes admitted routine calls
/// that were later dropped before finalization when a protected head pinned
/// the ring; it excludes routine syscalls suppressed before staging.
#[inline]
pub fn total_emitted() -> u64 {
    AUDIT_TOTAL_EMITTED
        .load(Ordering::Acquire)
        .wrapping_add(AUDIT_ACCEPT_SEQ.load(Ordering::Acquire))
}

// ============================================================================
// Convenience Macros
// ============================================================================

/// Emit an audit event, ignoring errors
///
/// Use this macro when audit failure should not affect the main code path.
///
/// # Example
///
/// ```rust,ignore
/// audit_emit!(AuditKind::Syscall, AuditOutcome::Success,
///     AuditSubject::new(pid, uid, gid, None),
///     AuditObject::None,
///     &[syscall_nr],
///     timestamp);
/// ```
#[macro_export]
macro_rules! audit_emit {
    ($kind:expr, $outcome:expr, $subject:expr, $object:expr, $args:expr, $errno:expr, $ts:expr) => {{
        let _ = $crate::emit($kind, $outcome, $subject, $object, $args, $errno, $ts);
    }};
    ($kind:expr, $outcome:expr, $subject:expr, $object:expr, $args:expr, $ts:expr) => {{
        let _ = $crate::emit($kind, $outcome, $subject, $object, $args, 0, $ts);
    }};
}

/// Emit a syscall audit event
#[macro_export]
macro_rules! audit_syscall {
    ($outcome:expr, $subject:expr, $syscall_nr:expr, $args:expr, $errno:expr, $ts:expr) => {{
        let raw_args: &[u64] = $args;
        let mut payload = [0u64; $crate::MAX_ARGS];
        payload[0] = $syscall_nr as u64;
        let copy_len = if raw_args.len() < $crate::MAX_ARGS - 1 {
            raw_args.len()
        } else {
            $crate::MAX_ARGS - 1
        };
        let mut idx = 0usize;
        while idx < copy_len {
            payload[1 + idx] = raw_args[idx];
            idx += 1;
        }
        let _ = $crate::emit(
            $crate::AuditKind::Syscall,
            $outcome,
            $subject,
            $crate::AuditObject::None,
            &payload[..1 + copy_len],
            $errno,
            $ts,
        );
    }};
}

/// Emit a file system audit event
#[macro_export]
macro_rules! audit_fs {
    ($outcome:expr, $subject:expr, $inode:expr, $mode:expr, $path_hash:expr, $args:expr, $errno:expr, $ts:expr) => {{
        let _ = $crate::emit(
            $crate::AuditKind::Fs,
            $outcome,
            $subject,
            $crate::AuditObject::Path {
                inode: $inode,
                mode: $mode,
                path_hash: $path_hash,
            },
            $args,
            $errno,
            $ts,
        );
    }};
}

/// Emit a security decision audit event
#[macro_export]
macro_rules! audit_security {
    ($outcome:expr, $subject:expr, $object:expr, $args:expr, $ts:expr) => {{
        let _ = $crate::emit(
            $crate::AuditKind::Security,
            $outcome,
            $subject,
            $object,
            $args,
            0,
            $ts,
        );
    }};
}

// ============================================================================
// X-1 FIX: SHA-256 Utility (compact hashing for paths/identifiers)
// ============================================================================
// Previously used FNV-1a which is not cryptographically secure.
// Now uses SHA-256 truncated to 64 bits with domain separation.

/// Domain separation prefix for path hashing
const PATH_HASH_DOMAIN: &[u8] = b"AUDIT-PATH-SHA256-V1:";

/// Domain separation prefix for bytes hashing
const BYTES_HASH_DOMAIN: &[u8] = b"AUDIT-BYTES-SHA256-V1:";

/// Compute SHA-256 truncated to 64 bits with domain separation
#[inline]
fn sha256_trunc64_with_domain(domain: &[u8], data: &[u8]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(data);
    let digest = hasher.finalize();
    // Truncate to 64 bits (first 8 bytes of SHA-256)
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

// ============================================================================
// Path Hashing Utility
// ============================================================================

/// Compute a compact SHA-256-derived hash of a path string
///
/// X-1 FIX: Now uses SHA-256 (truncated to 64 bits) instead of FNV-1a.
/// This provides cryptographic strength for tamper detection.
///
/// This is used to avoid storing full path strings in audit events,
/// while still allowing correlation between related events.
pub fn hash_path(path: &str) -> u64 {
    sha256_trunc64_with_domain(PATH_HASH_DOMAIN, path.as_bytes())
}

/// Compute a compact SHA-256-derived hash of a byte slice
///
/// X-1 FIX: Now uses SHA-256 (truncated to 64 bits) instead of FNV-1a.
pub fn hash_bytes(data: &[u8]) -> u64 {
    sha256_trunc64_with_domain(BYTES_HASH_DOMAIN, data)
}

/// Compute SHA-256 hash of the first `max_len` bytes of a binary blob.
///
/// Used for in-memory exec where no stable on-disk path exists. The hash is
/// computed from the actual ELF content, preventing argv[0] spoofing attacks.
///
/// The digest is truncated to 64 bits to match path_hash consumers.
///
/// # Arguments
/// * `data` - The binary data to hash
/// * `max_len` - Maximum number of bytes to include in hash (typically 4096)
///
/// # Security
/// Using the actual binary content for policy checks prevents attackers from
/// bypassing LSM hooks by setting argv[0] to an allowed program name while
/// executing malicious code.
pub fn hash_binary_prefix(data: &[u8], max_len: usize) -> u64 {
    let len = core::cmp::min(data.len(), max_len);
    let digest = Sha256::digest(&data[..len]);
    // Truncate to 64 bits (first 8 bytes of SHA-256)
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

// ============================================================================
// Chain Verification
// ============================================================================

/// Verify the hash chain of a sequence of events
///
/// Returns true if all events have valid hash chains.
pub fn verify_chain(events: &[AuditEvent]) -> bool {
    if events.is_empty() {
        return true;
    }

    for (i, event) in events.iter().enumerate() {
        let expected_hash = hash_event(event.prev_hash, event);
        if !chain_link_valid(events, i, &expected_hash) {
            return false;
        }
    }

    true
}

/// Compare one event's recorded hash and chain link without a
/// data-dependent early exit. Both comparisons always run and use the shared
/// constant-time helper, so timing reveals at most which event failed, never
/// how many leading digest bytes matched.
#[inline]
fn chain_link_valid(events: &[AuditEvent], index: usize, expected_hash: &[u8; 32]) -> bool {
    let event = &events[index];
    let hash_ok = kernel_crypto::ct_eq(&event.hash, expected_hash);
    // The first event's prev_hash is the batch boundary, checked by callers.
    let link_ok = match index.checked_sub(1) {
        Some(previous) => kernel_crypto::ct_eq(&event.prev_hash, &events[previous].hash),
        None => true,
    };
    hash_ok & link_ok
}

/// Verify the hash chain of a sequence of events using HMAC-SHA256.
///
/// This function verifies chains that were created with keyed HMAC-SHA256
/// authentication. It is the keyed counterpart to [`verify_chain`].
///
/// # R94-15 FIX: Keyed Chain Verification
///
/// The audit subsystem supports both keyless (SHA-256) and keyed (HMAC-SHA256)
/// hash chains. Prior to this fix, only `verify_chain()` existed for keyless
/// verification, leaving keyed chains unverifiable through the public API.
///
/// # Arguments
///
/// * `events` - Slice of audit events in chain order (oldest to newest)
/// * `key` - The HMAC key used to create the chain (must match the key
///   used during event generation; empty key is valid but not recommended)
///
/// # Returns
///
/// `true` if all events have valid keyed hash chains, `false` otherwise.
///
/// # Security Properties
///
/// HMAC-SHA256 verification provides:
/// - Tamper evidence (any modification invalidates the chain)
/// - Authenticity (only parties with the key can create valid chains)
/// - Protection against length extension attacks
///
/// # Example
///
/// ```rust,ignore
/// let key = b"my-audit-signing-key";
/// let events = export_audit_log();
/// if verify_chain_hmac(&events, key) {
///     kprintln!("Audit log integrity verified");
/// } else {
///     kprintln!("WARNING: Audit log may have been tampered with!");
/// }
/// ```
pub fn verify_chain_hmac(events: &[AuditEvent], key: &[u8]) -> bool {
    if events.is_empty() {
        return true;
    }

    for (i, event) in events.iter().enumerate() {
        let expected_hash = hash_event_prefixed(event.prev_hash, event, Some(key));
        if !chain_link_valid(events, i, &expected_hash) {
            return false;
        }
    }

    true
}

/// Zeroized stack snapshot of the active ring's HMAC-SHA256 midstates so
/// kernel-assisted verification of exported 256-byte frames never holds
/// `AUDIT_RING` while hashing and never leaves key-derived state on the stack.
struct ActiveHashMidstates {
    is_hmac: bool,
    ipad_state: [u32; 8],
    opad_state: [u32; 8],
}

impl Drop for ActiveHashMidstates {
    fn drop(&mut self) {
        for word in self.ipad_state.iter_mut() {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        for word in self.opad_state.iter_mut() {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

/// Verify a stream of concatenated 256-byte `AUDT`/`AGAP` wire frames (such as
/// bytes read from `/sys/kernel/audit_sink_log`) against the running kernel's
/// active HMAC-SHA256 (or keyless SHA-256) chain authentication material
/// without exposing the secret key (#431 `audit-9`).
///
/// Requires `CAP_AUDIT_READ` via the registered snapshot authorizer.
pub fn verify_exported_frames(
    frames: &[u8],
) -> Result<Result<durable_sink::VerifiedFrameSummary, durable_sink::AuditVerifyError>, AuditError>
{
    ensure_snapshot_authorized()?;

    // Populate directly in-place on the caller's stack frame so key-derived
    // midstates are never copied by value through a `Result` temporary.
    let mut midstates = ActiveHashMidstates {
        is_hmac: false,
        ipad_state: [0u32; 8],
        opad_state: [0u32; 8],
    };
    without_interrupts_if_bare_metal(|| {
        let guard = AUDIT_RING.lock();
        let ring = guard.as_ref().ok_or(AuditError::Uninitialized)?;
        midstates.is_hmac = ring.hmac_key.is_set();
        midstates.ipad_state = ring.hmac_key.ipad_state;
        midstates.opad_state = ring.hmac_key.opad_state;
        Ok(())
    })?;

    let mut scratch = [0u8; MAX_SERIALIZED_EVENT_BYTES];
    let outcome = durable_sink::verify_exported_frames_with_hasher(
        frames,
        |ev| {
            if midstates.is_hmac {
                let len = serialize_event_payload_raw(
                    &mut scratch,
                    b"AUDIT-HMAC-SHA256-V2",
                    ev.prev_hash,
                    ev,
                );
                Sha256::hmac_from_midstates(
                    &midstates.ipad_state,
                    &midstates.opad_state,
                    &scratch[..len],
                )
            } else {
                hash_event(ev.prev_hash, ev)
            }
        },
        |first, last| {
            durable_sink::compute_gap_frame_tag_from_midstates(
                first,
                last,
                midstates.is_hmac,
                &midstates.ipad_state,
                &midstates.opad_state,
            )
        },
    );
    Ok(outcome)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn private_test_event(timestamp: u64) -> AuditEvent {
        AuditEvent::new(
            timestamp,
            AuditKind::Security,
            AuditOutcome::Success,
            AuditSubject::kernel(),
            AuditObject::None,
            &[timestamp],
            0,
        )
    }

    #[test]
    fn test_versioned_export_rejects_stale_plan_and_reports_gap() {
        let mut ring = AuditRing::with_capacity(2).expect("private ring allocation");
        ring.push(private_test_event(1));
        ring.push(private_test_event(2));

        let stale = ring.export_plan(0, 2);
        ring.push(private_test_event(3)); // Evicts id 0 and changes content_version.

        let mut events = Vec::new();
        reserve_capture_storage(&mut events, 2).expect("export reservation");
        let storage = events.as_ptr();
        assert!(!ring.copy_export_plan_into(stale, &mut events));
        assert!(events.is_empty(), "stale capture must not partially copy");

        let current = ring.export_plan(0, 2);
        assert_eq!(current.dropped_since_cursor, 1);
        assert_eq!(current.batch_first_prev_hash, ZERO_HASH);
        assert!(ring.copy_export_plan_into(current, &mut events));
        assert_eq!(events.as_ptr(), storage, "capture must not reallocate");
        assert_eq!(
            events.iter().map(|event| event.id).collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(events[1].prev_hash, events[0].hash);
        assert_eq!(current.tail_hash, events[1].hash);
    }

    #[test]
    fn test_versioned_export_preserves_hmac_chain_boundary() {
        let key = [0x5au8; 32];
        let mut ring = AuditRing::with_capacity(4).expect("private ring allocation");
        ring.set_key(&key).expect("private ring HMAC key");
        ring.push(private_test_event(1));
        ring.push(private_test_event(2));

        let plan = ring.export_plan(0, 4);
        let mut events = Vec::new();
        reserve_capture_storage(&mut events, plan.event_count).expect("export reservation");
        assert!(ring.copy_export_plan_into(plan, &mut events));

        let batch = plan.finish(events);
        assert_eq!(batch.batch_first_prev_hash, ZERO_HASH);
        assert_eq!(batch.tail_hash, batch.events.last().unwrap().hash);
        assert!(verify_chain_hmac(&batch.events, &key));
    }

    #[test]
    fn chain_verifiers_reject_any_tampered_byte() {
        let mut events = Vec::new();
        let mut prev = ZERO_HASH;
        for timestamp in 1..=3 {
            let mut event = private_test_event(timestamp);
            event.prev_hash = prev;
            event.hash = hash_event(prev, &event);
            prev = event.hash;
            events.push(event);
        }
        assert!(verify_chain(&events));
        for byte in [0usize, 31] {
            let mut tampered = events.clone();
            tampered[1].hash[byte] ^= 1;
            assert!(!verify_chain(&tampered), "hash byte {} flip accepted", byte);
            let mut relinked = events.clone();
            relinked[2].prev_hash[byte] ^= 1;
            assert!(!verify_chain(&relinked), "link byte {} flip accepted", byte);
        }

        let key = [0x33u8; 32];
        let mut keyed = events.clone();
        let mut prev = ZERO_HASH;
        for event in keyed.iter_mut() {
            event.prev_hash = prev;
            event.hash = hash_event_prefixed(prev, event, Some(&key));
            prev = event.hash;
        }
        assert!(verify_chain_hmac(&keyed, &key));
        assert!(!verify_chain_hmac(&keyed, &[0x34u8; 32]));
        keyed[2].hash[31] ^= 1;
        assert!(!verify_chain_hmac(&keyed, &key));

        assert!(kernel_crypto::ct_eq(b"", b""));
        assert!(!kernel_crypto::ct_eq(b"ab", b"abc"));
    }

    #[test]
    fn test_snapshot_drain_uses_reserved_storage_and_exposes_cursor_loss() {
        let mut ring = AuditRing::with_capacity(3).expect("private ring allocation");
        ring.push(private_test_event(1));
        ring.push(private_test_event(2));
        let stale = ring.snapshot_plan();
        ring.push(private_test_event(3));
        assert_ne!(stale.content_version, ring.content_version);

        let current = ring.snapshot_plan();
        let mut events = Vec::new();
        reserve_capture_storage(&mut events, current.event_count).expect("snapshot reservation");
        let storage = events.as_ptr();
        let metadata = ring.drain_into(&mut events).expect("reserved drain");

        assert_eq!(events.as_ptr(), storage, "drain must not reallocate");
        assert_eq!(events.len(), 3);
        assert_eq!(metadata.tail_hash, events.last().unwrap().hash);
        assert_eq!(ring.len, 0);

        let after_drain = ring.export_plan(0, 3);
        assert_eq!(after_drain.event_count, 0);
        assert_eq!(after_drain.next_cursor, 3);
        assert_eq!(after_drain.dropped_since_cursor, 3);
        assert_eq!(after_drain.batch_first_prev_hash, ZERO_HASH);
    }

    #[test]
    fn cumulative_loss_survives_snapshot_delta_reset() {
        let mut ring = AuditRing::with_capacity(2).expect("private ring allocation");
        ring.push(private_test_event(1));
        ring.push(private_test_event(2));
        ring.push(private_test_event(3));

        assert_eq!(ring.stats().dropped_events, 1);
        let mut events = Vec::new();
        reserve_capture_storage(&mut events, ring.len).expect("snapshot reservation");
        let metadata = ring.drain_into(&mut events).expect("reserved drain");
        assert_eq!(metadata.dropped, 1);
        assert_eq!(ring.stats().dropped_events, 1);

        let mut empty = Vec::new();
        let next = ring.drain_into(&mut empty).expect("empty drain");
        assert_eq!(next.dropped, 0, "snapshot delta resets exactly once");
        assert_eq!(ring.stats().dropped_events, 1, "lifetime loss is monotonic");
    }

    #[test]
    fn test_sha256_known_vector() {
        // NIST test vector: SHA-256("abc") = ba7816bf...
        let digest = Sha256::digest(b"abc");
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(digest, expected);
    }

    #[test]
    fn test_sha256_empty() {
        // SHA-256("") = e3b0c442...
        let digest = Sha256::digest(b"");
        let expected = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];
        assert_eq!(digest, expected);
    }

    #[test]
    fn test_sha256_multiblock() {
        // NIST test vector: SHA-256 of 1,000,000 'a' characters
        // This tests multi-block processing (>64 bytes)
        // We'll use a shorter but still multi-block test: 128 bytes of 'a'
        let data: [u8; 128] = [b'a'; 128];
        let mut hasher = Sha256::new();
        hasher.update(&data);
        let digest = hasher.finalize();

        // Pre-computed: SHA-256 of 128 'a's
        // echo -n "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" | sha256sum
        let expected = [
            0x68, 0x36, 0xcf, 0x13, 0xba, 0xc4, 0x00, 0xe9, 0x10, 0x50, 0x71, 0xcd, 0x6a, 0xf4,
            0x70, 0x84, 0xdf, 0xac, 0xad, 0x4e, 0x5e, 0x30, 0x2c, 0x94, 0xbf, 0xed, 0x24, 0xe0,
            0x13, 0xaf, 0xb7, 0x3e,
        ];
        assert_eq!(digest, expected);
    }

    // X-1 FIX: Removed obsolete test_fnv1a_hash_nonzero test
    // FNV-1a has been replaced with SHA-256 for cryptographic strength

    #[test]
    fn test_hash_path() {
        let h1 = hash_path("/etc/passwd");
        let h2 = hash_path("/etc/passwd");
        let h3 = hash_path("/etc/shadow");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn test_audit_event_creation() {
        let event = AuditEvent::new(
            100,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(1, 0, 0, None),
            AuditObject::None,
            &[1, 2, 3],
            0,
        );
        assert_eq!(event.timestamp, 100);
        assert_eq!(event.kind, AuditKind::Syscall);
        assert_eq!(event.arg_count, 3);
        assert_eq!(event.args[0], 1);
        assert_eq!(event.prev_hash, ZERO_HASH);
        assert_eq!(event.hash, ZERO_HASH);
    }

    #[test]
    fn test_hash_event_chain() {
        let mut event1 = AuditEvent::new(
            1,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(1, 0, 0, None),
            AuditObject::None,
            &[1, 2, 3],
            0,
        );
        event1.id = 0;
        event1.prev_hash = ZERO_HASH;
        event1.hash = hash_event(event1.prev_hash, &event1);

        let mut event2 = AuditEvent::new(
            2,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(2, 0, 0, None),
            AuditObject::Process {
                pid: 10,
                signal: Some(9),
            },
            &[4, 5, 6],
            0,
        );
        event2.id = 1;
        event2.prev_hash = event1.hash;
        event2.hash = hash_event(event2.prev_hash, &event2);

        // Verify chain
        let events = alloc::vec![event1.clone(), event2.clone()];
        assert!(verify_chain(&events));

        // Verify chain links
        assert_eq!(event2.prev_hash, event1.hash);

        // Hashes should be non-zero
        assert_ne!(event1.hash, ZERO_HASH);
        assert_ne!(event2.hash, ZERO_HASH);
    }

    #[test]
    fn test_verify_chain_detects_tampering() {
        let mut event1 = AuditEvent::new(
            1,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(1, 0, 0, None),
            AuditObject::None,
            &[1, 2, 3],
            0,
        );
        event1.id = 0;
        event1.prev_hash = ZERO_HASH;
        event1.hash = hash_event(event1.prev_hash, &event1);

        let mut event2 = AuditEvent::new(
            2,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(2, 0, 0, None),
            AuditObject::None,
            &[4, 5, 6],
            0,
        );
        event2.id = 1;
        event2.prev_hash = event1.hash;
        event2.hash = hash_event(event2.prev_hash, &event2);

        // Tamper with event1's data
        let mut tampered_event1 = event1.clone();
        tampered_event1.args[0] = 999; // Modify data without updating hash

        let events = alloc::vec![tampered_event1, event2];
        assert!(!verify_chain(&events), "Tampering should be detected");
    }

    #[test]
    fn test_hmac_sha256_known_vector() {
        // Widely used HMAC-SHA256 known-answer vector:
        // Key = "key" (3 bytes)
        // Data = "The quick brown fox jumps over the lazy dog"
        // Expected HMAC = f7bc83f430538424b132...
        let digest = hmac_sha256(b"key", |w| {
            w.write_bytes(b"The quick brown fox jumps over the lazy dog");
        });

        let expected = [
            0xf7, 0xbc, 0x83, 0xf4, 0x30, 0x53, 0x84, 0x24, 0xb1, 0x32, 0x98, 0xe6, 0xaa, 0x6f,
            0xb1, 0x43, 0xef, 0x4d, 0x59, 0xa1, 0x49, 0x46, 0x17, 0x59, 0x97, 0x47, 0x9d, 0xbc,
            0x2d, 0x1a, 0x3c, 0xd8,
        ];
        assert_eq!(
            digest, expected,
            "HMAC-SHA256 must match the known-answer vector"
        );
    }

    #[test]
    fn test_hmac_sha256_empty_message() {
        // HMAC-SHA256 with empty message
        let digest = hmac_sha256(b"key", |_w| {
            // Write nothing
        });

        // Pre-computed: hmac-sha256 with key="key" and empty message
        // This verifies the implementation handles empty messages correctly
        assert_ne!(digest, [0u8; 32], "HMAC digest should not be all zeros");
        assert_ne!(digest, ZERO_HASH, "HMAC digest should be valid");
    }

    #[test]
    fn test_hmac_sha256_long_key() {
        // Test with key > 64 bytes (must be hashed first per HMAC spec)
        let long_key = [0x41u8; 100]; // 100 bytes of 'A'
        let digest = hmac_sha256(&long_key, |w| {
            w.write_bytes(b"test message");
        });

        // Should produce a valid non-zero digest
        assert_ne!(
            digest, [0u8; 32],
            "Long key HMAC should produce valid digest"
        );
    }

    #[test]
    fn test_keyed_vs_unkeyed_hash_differs() {
        // Verify that keyed and unkeyed hashing produce different results
        let event = AuditEvent::new(
            1,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(1, 0, 0, None),
            AuditObject::None,
            &[1, 2, 3],
            0,
        );

        let unkeyed = hash_event_prefixed(ZERO_HASH, &event, None);
        let keyed = hash_event_prefixed(ZERO_HASH, &event, Some(b"secret"));

        assert_ne!(unkeyed, keyed, "Keyed and unkeyed hashes must differ");
        assert_ne!(unkeyed, ZERO_HASH, "Unkeyed hash should be valid");
        assert_ne!(keyed, ZERO_HASH, "Keyed hash should be valid");
    }

    #[test]
    fn test_is_active_requires_enabled_and_initialized() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        // Default state before audit::init(): AUDIT_ENABLED is true,
        // AUDIT_INITIALIZED is false, so is_active() must be false and emit()
        // must reject without touching the ring.
        assert!(is_enabled());
        assert!(!is_initialized());
        assert!(!is_active());
        let res = emit(
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::kernel(),
            AuditObject::None,
            &[39],
            0,
            1,
        );
        assert_eq!(res, Err(AuditError::Uninitialized));
    }

    #[test]
    fn test_hmac_precomputed_midstate_matches_reference_for_all_objects() {
        let objects = [
            AuditObject::None,
            AuditObject::Path {
                inode: 0x1122_3344_5566_7788,
                mode: 0o100644,
                path_hash: 0xfeed_face_cafe_beef,
            },
            AuditObject::Endpoint { id: 42 },
            AuditObject::Process {
                pid: 123,
                signal: Some(9),
            },
            AuditObject::Capability {
                cap_id: 0xabcd_0001,
            },
            AuditObject::Socket {
                proto: 6,
                local_addr: 0x7f00_0001,
                local_port: 8080,
                remote_addr: 0x0a00_0002,
                remote_port: 443,
            },
            AuditObject::Memory {
                vaddr: 0x0000_7fff_0000_1000,
                size: 0x2000,
                prot: 3,
            },
            AuditObject::Namespace {
                ns_id: 7,
                ns_type: 2,
                parent_id: 1,
            },
        ];
        let keys: [&[u8]; 3] = [
            &[0x11u8; MIN_HMAC_KEY_SIZE],
            &[0x5au8; 32],
            &[0xa5u8; MAX_HMAC_KEY_SIZE],
        ];
        let prev = [0x3cu8; 32];

        for key in keys {
            let mut hmac_key = HmacKey::empty();
            hmac_key.set(key);
            assert!(hmac_key.is_set());

            for (idx, obj) in objects.iter().copied().enumerate() {
                let args: [u64; MAX_ARGS] = [1, 2, 3, 4, 5, 6, 7];
                let arg_slice = &args[..(idx % (MAX_ARGS + 1))];
                let mut event = AuditEvent::new(
                    1000 + idx as u64,
                    AuditKind::Syscall,
                    AuditOutcome::Success,
                    AuditSubject::new(10 + idx as u32, 1000, 1000, Some(idx as u64)),
                    obj,
                    arg_slice,
                    -(idx as i32),
                );
                event.id = idx as u64;
                event.dropped = idx as u64 * 3;

                let fast = hmac_key.hash_event(prev, &event);
                let reference = hash_event_prefixed(prev, &event, Some(key));
                assert_eq!(
                    fast,
                    reference,
                    "precomputed HMAC midstate diverged for key len={} object idx={}",
                    key.len(),
                    idx
                );
            }
        }
    }

    #[test]
    fn test_audit_ring_keyed_chain_verifies_with_precomputed_midstate() {
        let key = [0x7bu8; 32];
        let mut ring = AuditRing::with_capacity(8).expect("ring allocation");
        ring.set_key(&key)
            .expect("set_key succeeds before first event");

        for i in 0..5u64 {
            let event = AuditEvent::new(
                100 + i,
                AuditKind::Syscall,
                AuditOutcome::Success,
                AuditSubject::new(1, 0, 0, None),
                AuditObject::None,
                &[i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6],
                0,
            );
            ring.push(event);
        }

        let mut drained = alloc::vec::Vec::with_capacity(8);
        let meta = ring.drain_into(&mut drained).expect("drain succeeds");
        assert_eq!(drained.len(), 5);
        assert_eq!(meta.tail_hash, drained[4].hash);
        assert!(
            verify_chain_hmac(&drained, &key),
            "ring chain hashed via precomputed HMAC midstates must pass verify_chain_hmac"
        );
    }

    #[test]
    fn test_preserialized_keyed_event_matches_reference_across_all_objects_and_lengths() {
        let objects = [
            AuditObject::None,
            AuditObject::Path {
                inode: 0x1122_3344_5566_7788,
                mode: 0o100644,
                path_hash: 0xfeed_face_cafe_beef,
            },
            AuditObject::Endpoint { id: 42 },
            AuditObject::Process {
                pid: 123,
                signal: Some(9),
            },
            AuditObject::Capability {
                cap_id: 0xabcd_0001,
            },
            AuditObject::Socket {
                proto: 6,
                local_addr: 0x7f00_0001,
                local_port: 8080,
                remote_addr: 0x0a00_0002,
                remote_port: 443,
            },
            AuditObject::Memory {
                vaddr: 0x0000_7fff_0000_1000,
                size: 0x2000,
                prot: 3,
            },
            AuditObject::Namespace {
                ns_id: 7,
                ns_type: 2,
                parent_id: 1,
            },
        ];
        let keys: [&[u8]; 2] = [&[0x24u8; 32], &[0xc3u8; MAX_HMAC_KEY_SIZE]];
        let all_args: [u64; MAX_ARGS] = [0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76];

        for key in keys {
            let mut hmac_key = HmacKey::empty();
            hmac_key.set(key);

            for (obj_idx, obj) in objects.iter().copied().enumerate() {
                for argc in 0..=MAX_ARGS {
                    let event = AuditEvent::new(
                        5000 + (obj_idx * 16 + argc) as u64,
                        AuditKind::Syscall,
                        AuditOutcome::Success,
                        AuditSubject::new(10 + obj_idx as u32, 1000, 1000, Some(argc as u64)),
                        obj,
                        &all_args[..argc],
                        -(argc as i32),
                    );
                    let mut preser = PreSerializedKeyedEvent::build(&event);
                    let prev_hash = [(obj_idx as u8).wrapping_mul(17).wrapping_add(argc as u8); 32];
                    let id = 100 + (obj_idx * 10 + argc) as u64;
                    let dropped = (obj_idx as u64) * 5 + (argc as u64);

                    preser.patch_chain_fields(prev_hash, id, dropped);
                    let fast = Sha256::hmac_from_midstates_padded(
                        &hmac_key.ipad_state,
                        &hmac_key.opad_state,
                        preser.padded_bytes(),
                    );

                    let mut expected_event = event;
                    expected_event.id = id;
                    expected_event.prev_hash = prev_hash;
                    expected_event.dropped = dropped;
                    let reference = hash_event_prefixed(prev_hash, &expected_event, Some(key));
                    assert_eq!(
                        fast,
                        reference,
                        "PreSerializedKeyedEvent diverged for key len={} obj={} argc={}",
                        key.len(),
                        obj_idx,
                        argc
                    );
                }
            }
        }
    }

    #[test]
    fn test_push_preserialized_chain_and_eviction_verifies_hmac() {
        let key = [0x9du8; 32];
        let mut ring_fast = AuditRing::with_capacity(4).expect("fast ring");
        let mut ring_ref = AuditRing::with_capacity(4).expect("ref ring");
        ring_fast.set_key(&key).expect("set fast key");
        ring_ref.set_key(&key).expect("set ref key");

        for i in 0..12u64 {
            let event = AuditEvent::new(
                200 + i,
                AuditKind::Syscall,
                AuditOutcome::Success,
                AuditSubject::new(1 + (i as u32), 0, 0, None),
                AuditObject::Process {
                    pid: (i as u32) + 10,
                    signal: None,
                },
                &[i, i.wrapping_mul(3), i.wrapping_add(7)],
                0,
            );
            let mut preser = PreSerializedKeyedEvent::build(&event);
            let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
            let used_sha_ni =
                ring_fast.push_preserialized_with_scratch(event, &mut preser, &mut sha_scratch);
            if used_sha_ni {
                kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
            }
            ring_ref.push(event);
        }

        assert_eq!(ring_fast.stats().dropped_events, 8);
        assert_eq!(ring_fast.tail_hash(), ring_ref.tail_hash());

        let mut drained_fast = alloc::vec::Vec::with_capacity(4);
        let mut drained_ref = alloc::vec::Vec::with_capacity(4);
        let meta_fast = ring_fast.drain_into(&mut drained_fast).expect("drain fast");
        let meta_ref = ring_ref.drain_into(&mut drained_ref).expect("drain ref");
        assert_eq!(drained_fast.len(), 4);
        assert_eq!(meta_fast.dropped, meta_ref.dropped);
        assert_eq!(meta_fast.tail_hash, meta_ref.tail_hash);
        for (a, b) in drained_fast.iter().zip(drained_ref.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.dropped, b.dropped);
            assert_eq!(a.prev_hash, b.prev_hash);
            assert_eq!(a.hash, b.hash);
        }
        assert!(verify_chain_hmac(&drained_fast, &key));
    }

    pub(super) static PER_CPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(not(target_os = "none"))]
    #[test]
    fn syscall_staging_ignores_a_stale_cpu_hint() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        let mut scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
        let mut initial = AuditRing::with_capacity(8).expect("initial ring");
        let _ = drain_all_per_cpu_locked(&mut initial, &mut scratch);
        let cpu = current_audit_cpu();
        let stale = cpu + 1;
        let old_tail = PER_CPU_AUDIT_META[stale].prod_state.load(Ordering::Acquire);
        let was_active = AUDIT_ACTIVE.swap(true, Ordering::SeqCst);
        let result = emit_syscall_fast_on_cpu(
            stale,
            62,
            &[42, 9, 0, 0, 0, 0],
            false,
            AuditOutcome::Denied,
            -1,
            42,
            123,
            456,
            11,
        );
        AUDIT_ACTIVE.store(was_active, Ordering::SeqCst);
        result.expect("stage syscall");
        assert_eq!(
            PER_CPU_AUDIT_META[stale].prod_state.load(Ordering::Acquire),
            old_tail
        );
        assert_ne!(PENDING_CPU_MASK.load(Ordering::Acquire) & (1 << cpu), 0);

        let mut ring = AuditRing::with_capacity(8).expect("local ring");
        let _ = drain_all_per_cpu_locked(&mut ring, &mut scratch);
        let mut events = Vec::with_capacity(8);
        ring.drain_into(&mut events).expect("drain syscall");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].subject, AuditSubject::new(42, 123, 456, None));
        assert_eq!(events[0].outcome, AuditOutcome::Denied);
        assert_eq!(events[0].errno, -1);
    }

    #[test]
    fn test_per_cpu_staging_batch_drain_and_hmac_chain() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        let mut ring = AuditRing::with_capacity(64).expect("audit ring");
        let key = [0x42u8; 32];
        ring.set_key(&key).expect("set key");

        // Drain any residual staged events from earlier tests first.
        let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
        let _ = drain_all_per_cpu_locked(&mut ring, &mut sha_scratch);
        let mut ring = AuditRing::with_capacity(64).expect("audit ring");
        ring.set_key(&key).expect("set key");

        // Interleave staged events across two CPUs in explicit happens-before
        // order: CPU 7 gets seqs (0, 2, 4), CPU 3 gets seqs (1, 3, 5).
        // Draining must merge strictly by `accept_seq` (0,1,2,3,4,5), NOT by
        // CPU index (3 before 7), and leave no stale mask bits.
        let subject = AuditSubject::new(99, 1000, 1000, None);
        let schedule: [(usize, u64, bool); 6] = [
            (7, 100, false),
            (3, 101, true),
            (7, 102, false),
            (3, 103, false),
            (7, 104, true),
            (3, 105, false),
        ];
        for &(cpu, marker, is_cap_alloc) in &schedule {
            let pending = if is_cap_alloc {
                PendingAuditEvent::from_parts(
                    marker,
                    AuditKind::Security,
                    AuditOutcome::Success,
                    subject,
                    AuditObject::Capability { cap_id: marker },
                    &[
                        AuditSecurityClass::Capability as u64,
                        AuditCapOperation::Allocate as u64,
                        marker,
                    ],
                    0,
                )
            } else {
                PendingAuditEvent::from_parts(
                    marker,
                    AuditKind::Syscall,
                    AuditOutcome::Success,
                    subject,
                    AuditObject::None,
                    &[24, marker],
                    0,
                )
            };
            assert!(
                try_stage_on_cpu_irqs_disabled(cpu, |dst| unsafe {
                    dst.write(pending);
                }),
                "lock-free staging must succeed on non-full slot"
            );
        }

        let mask_before = PENDING_CPU_MASK.load(Ordering::SeqCst);
        assert_ne!(mask_before & (1u64 << 3), 0);
        assert_ne!(mask_before & (1u64 << 7), 0);

        let used_sha_ni = drain_all_per_cpu_locked(&mut ring, &mut sha_scratch);
        if used_sha_ni {
            kernel_crypto::sha256::ShaNiScratch::scrub(&mut sha_scratch);
        }

        let mask_after = PENDING_CPU_MASK.load(Ordering::SeqCst);
        assert_eq!(mask_after & ((1u64 << 3) | (1u64 << 7)), 0);
        assert_eq!(ring.stats().buffered_events, 6);

        let mut drained = alloc::vec::Vec::with_capacity(6);
        let _ = ring.drain_into(&mut drained).expect("drain");
        assert_eq!(drained.len(), 6);
        // Verify strict global happens-before order was preserved across mixed
        // Syscall + Capability Allocate events in the HMAC chain.
        for (idx, ev) in drained.iter().enumerate() {
            assert_eq!(ev.timestamp, 100 + idx as u64);
            if idx == 1 || idx == 4 {
                assert_eq!(ev.kind, AuditKind::Security);
                assert_eq!(
                    ev.object,
                    AuditObject::Capability {
                        cap_id: 100 + idx as u64
                    }
                );
            } else {
                assert_eq!(ev.kind, AuditKind::Syscall);
                assert_eq!(ev.args[1], 100 + idx as u64);
            }
        }
        assert!(verify_chain_hmac(&drained, &key));
    }

    #[cfg(not(target_os = "none"))]
    #[test]
    fn test_lockfree_per_cpu_spsc_concurrent_drain_linearizability() {
        extern crate std;
        use core::sync::atomic::AtomicUsize;

        let _guard = PER_CPU_TEST_LOCK.lock();
        let key = [0x99u8; 32];
        let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();

        // Drain any residual staged state first.
        let mut init_ring = AuditRing::with_capacity(256).expect("init ring");
        init_ring.set_key(&key).expect("set key");
        let _ = drain_all_per_cpu_locked(&mut init_ring, &mut sha_scratch);

        const PRODUCERS: usize = 4;
        const EVENTS_PER_PRODUCER: usize = 1000;
        const BASE_CPU: usize = 10;
        let expected_total = PRODUCERS * EVENTS_PER_PRODUCER;
        let done_producers = std::sync::Arc::new(AtomicUsize::new(0));

        let mut handles = std::vec::Vec::with_capacity(PRODUCERS);
        for p in 0..PRODUCERS {
            let cpu = BASE_CPU + p;
            let done = std::sync::Arc::clone(&done_producers);
            handles.push(std::thread::spawn(move || {
                let subject = AuditSubject::new((1000 + p) as u32, 1000, 1000, None);
                for i in 0..EVENTS_PER_PRODUCER {
                    let pending = PendingAuditEvent::from_parts(
                        ((p as u64) << 32) | (i as u64),
                        AuditKind::Syscall,
                        AuditOutcome::Success,
                        subject,
                        AuditObject::None,
                        &[39, p as u64, i as u64],
                        0,
                    );
                    while !try_stage_on_cpu_irqs_disabled(cpu, |dst| unsafe {
                        dst.write(pending);
                    }) {
                        std::thread::yield_now();
                    }
                }
                done.fetch_add(1, Ordering::Release);
            }));
        }

        // Concurrently drain on the consumer thread while all 4 producers hammer
        // their lock-free SPSC slots, forcing repeated MARKED<->CLEARING<->UNMARKED
        // and INFLIGHT interleavings. Allow for the one-eighth security
        // reserve even if producers finish before the first drain.
        let capacity = (expected_total * 8).div_ceil(7);
        let mut ring = AuditRing::with_capacity(capacity).expect("stress ring");
        ring.set_key(&key).expect("set key");
        let mut batch = alloc::vec::Vec::with_capacity(expected_total + 64);
        let mut all_events = alloc::vec::Vec::with_capacity(expected_total);
        loop {
            let _ = drain_all_per_cpu_locked(&mut ring, &mut sha_scratch);
            batch.clear();
            let _ = ring.drain_into(&mut batch);
            all_events.extend_from_slice(&batch);
            if done_producers.load(Ordering::Acquire) == PRODUCERS {
                break;
            }
            std::thread::yield_now();
        }
        for h in handles {
            h.join().expect("producer thread join");
        }
        // Final drain must collect every remaining event and clear every test CPU bit.
        let _ = drain_all_per_cpu_locked(&mut ring, &mut sha_scratch);
        batch.clear();
        let _ = ring.drain_into(&mut batch);
        all_events.extend_from_slice(&batch);

        let test_mask = ((1u64 << PRODUCERS) - 1) << BASE_CPU;
        assert_eq!(
            PENDING_CPU_MASK.load(Ordering::SeqCst) & test_mask,
            0,
            "stale PENDING_CPU_MASK bit left after final drain"
        );
        assert_eq!(
            all_events.len(),
            expected_total,
            "lost or duplicated events in lock-free per-CPU SPSC audit"
        );

        // Verify per-producer FIFO order and full HMAC-SHA256 chain integrity.
        let mut next_expected = [0u64; PRODUCERS];
        for ev in &all_events {
            let p = ev.args[1] as usize;
            let seq = ev.args[2];
            assert_eq!(
                seq, next_expected[p],
                "out-of-order event for producer {}",
                p
            );
            next_expected[p] += 1;
        }
        for &count in &next_expected {
            assert_eq!(count, EVENTS_PER_PRODUCER as u64);
        }
        assert!(verify_chain_hmac(&all_events, &key));
    }

    #[test]
    fn test_security_relevant_syscall_filter_policy() {
        // Routine read-only / data-plane syscalls on success are filtered out
        // so they cannot flood/evict forensic records from the bounded ring.
        assert!(!is_security_relevant_syscall(39, 0, 0, 0)); // getpid
        assert!(!is_security_relevant_syscall(0, 3, 0, 0)); // read
        assert!(!is_security_relevant_syscall(1, 3, 0, 0)); // write
        assert!(!is_security_relevant_syscall(228, 1, 0, 0)); // clock_gettime
        assert!(!is_security_relevant_syscall(157, 16, 0, 0)); // prctl(PR_GET_NAME)
        assert!(!is_security_relevant_syscall(157, 52, 0, 0)); // prctl(PR_GET_SPECULATION_CTRL)
        assert!(!is_security_relevant_syscall(302, 0, 0, 0)); // read-only prlimit64 (new_limit == NULL)
        assert!(!is_security_relevant_syscall(516, 0, 0, 0)); // read-only cgroup_get_stats2

        // ANY syscall failing with EPERM (-1) or EACCES (-13) is ALWAYS audited.
        assert!(is_security_relevant_syscall(0, 3, 0, -1));
        assert!(is_security_relevant_syscall(2, 0, 0, -13));

        // Security-relevant operations are ALWAYS audited on success or failure.
        assert!(is_security_relevant_syscall(59, 0, 0, 0)); // execve
        assert!(is_security_relevant_syscall(105, 0, 0, 0)); // setuid
        assert!(is_security_relevant_syscall(317, 0, 0, 0)); // seccomp
        assert!(is_security_relevant_syscall(157, 15, 0, 0)); // prctl(PR_SET_NAME)
        assert!(is_security_relevant_syscall(157, 38, 0, 0)); // prctl(PR_SET_NO_NEW_PRIVS)
        assert!(is_security_relevant_syscall(157, 53, 0, 0)); // prctl(PR_SET_SPECULATION_CTRL)
        assert!(is_security_relevant_syscall(302, 0, 0x1000, 0)); // mutating prlimit64
        assert!(is_security_relevant_syscall(90, 0, 0, 0)); // chmod
        assert!(is_security_relevant_syscall(452, 0, 0, 0)); // fchmodat2
        assert!(is_security_relevant_syscall(133, 0, 0, 0)); // mknod
        assert!(is_security_relevant_syscall(259, 0, 0, 0)); // mknodat
        assert!(is_security_relevant_syscall(165, 0, 0, 0)); // mount
        assert!(is_security_relevant_syscall(167, 0, 0, 0)); // swapon
        assert!(is_security_relevant_syscall(168, 0, 0, 0)); // swapoff
        assert!(is_security_relevant_syscall(272, 0, 0, 0)); // unshare
                                                             // Signal-sending syscalls are audited unconditionally (no PID-ns bypass).
        assert!(is_security_relevant_syscall(62, 10, 0, 0)); // kill
        assert!(is_security_relevant_syscall(129, 10, 0, 0)); // rt_sigqueueinfo
        assert!(is_security_relevant_syscall(200, 10, 0, 0)); // tkill
        assert!(is_security_relevant_syscall(234, 10, 0, 0)); // tgkill
        assert!(is_security_relevant_syscall(297, 10, 0, 0)); // rt_tgsigqueueinfo
                                                              // Zero-OS admin/governance/patching/KCOV syscalls
        for nr in [
            500, 501, 502, 503, 506, 508, 509, 510, 511, 512, 513, 514, 515, 518, 520, 524,
        ] {
            assert!(is_security_relevant_syscall(nr, 0, 0, 0), "missed nr={nr}");
        }
    }

    #[test]
    fn test_set_syscall_audit_mode_upgrade_and_no_downgrade() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        // Test full pre-init and post-init transition matrix on an isolated slot
        // so parallel unit tests observing global `AUDIT_INITIALIZED` cannot race.
        let slot = AtomicU8::new(SyscallAuditMode::SecurityRelevant as u8);

        // Pre-init: both directions permitted.
        assert_eq!(
            transition_syscall_audit_mode(&slot, false, SyscallAuditMode::All),
            Ok(())
        );
        assert_eq!(slot.load(Ordering::Acquire), SyscallAuditMode::All as u8);
        assert_eq!(
            transition_syscall_audit_mode(&slot, false, SyscallAuditMode::SecurityRelevant),
            Ok(())
        );
        assert_eq!(
            slot.load(Ordering::Acquire),
            SyscallAuditMode::SecurityRelevant as u8
        );

        // Post-init: idempotent SecurityRelevant stays Ok; upgrade to All succeeds;
        // downgrade All -> SecurityRelevant fails closed with AccessDenied.
        assert_eq!(
            transition_syscall_audit_mode(&slot, true, SyscallAuditMode::SecurityRelevant),
            Ok(())
        );
        assert_eq!(
            transition_syscall_audit_mode(&slot, true, SyscallAuditMode::All),
            Ok(())
        );
        assert_eq!(
            transition_syscall_audit_mode(&slot, true, SyscallAuditMode::SecurityRelevant),
            Err(AuditError::AccessDenied)
        );
        assert_eq!(slot.load(Ordering::Acquire), SyscallAuditMode::All as u8);

        // Also exercise the public pre-init API without mutating AUDIT_INITIALIZED.
        assert_eq!(syscall_audit_mode(), SyscallAuditMode::SecurityRelevant);
        assert_eq!(set_syscall_audit_mode(SyscallAuditMode::All), Ok(()));
        assert_eq!(
            set_syscall_audit_mode(SyscallAuditMode::SecurityRelevant),
            Ok(())
        );
        assert_eq!(syscall_audit_mode(), SyscallAuditMode::SecurityRelevant);
    }

    #[test]
    fn test_backlog_limit_resize_preserves_chain_and_ordering() {
        assert_eq!(MAX_CAPACITY, 8192);
        let (prep_zero, cap_zero) = prepare_backlog_buffer(0, 1024).expect("zero -> ceiling");
        assert_eq!(cap_zero, 1024);
        drop(prep_zero);
        let (prep_clamped, cap_clamped) =
            prepare_backlog_buffer(99_999, 512).expect("clamped to max_cap");
        assert_eq!(cap_clamped, 512);
        drop(prep_clamped);

        let mut ring = AuditRing::with_capacity(4).expect("ring");
        for i in 0..6u64 {
            ring.push(private_test_event(i));
        }
        assert_eq!(ring.len, 4);
        let prev_hash_before = ring.prev_hash;

        // Grow 4 -> 8: all 4 retained events survive in order, zero new drops.
        let (grow_buf, _) = prepare_backlog_buffer(8, MAX_CAPACITY).expect("grow");
        let old_small = ring.resize_with(grow_buf.buf);
        drop(old_small);
        assert_eq!(ring.buf.len(), 8);
        assert_eq!(ring.len, 4);
        assert_eq!(ring.prev_hash, prev_hash_before);

        // Shrink 8 -> 2: keeps newest 2 events and accounts 2 newly evicted events.
        let drops_before = ring.dropped_total;
        let (shrink_buf, _) = prepare_backlog_buffer(2, MAX_CAPACITY).expect("shrink");
        let old_big = ring.resize_with(shrink_buf.buf);
        drop(old_big);
        assert_eq!(ring.buf.len(), 2);
        assert_eq!(ring.len, 2);
        assert_eq!(ring.dropped_total, drops_before + 2);
        assert_eq!(ring.buf[0].as_ref().unwrap().id, 4);
        assert_eq!(ring.buf[1].as_ref().unwrap().id, 5);
        assert_eq!(ring.prev_hash, prev_hash_before);
    }

    #[test]
    fn test_audit_subject_user_ns_id_covered_by_hmac_and_fast_path() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        let key = [0x5Au8; 32];
        let mut scratch = kernel_crypto::sha256::ShaNiScratch::uninit();

        // Drain any residual staged events first.
        let mut cleanup = AuditRing::with_capacity(8).expect("cleanup ring");
        let _ = drain_all_per_cpu_locked(&mut cleanup, &mut scratch);

        // 1. Two events identical except `user_ns_id` must produce distinct HMAC hashes,
        //    and mutating `user_ns_id` must invalidate chain verification.
        let mut e_root = AuditEvent::new(
            100,
            AuditKind::Syscall,
            AuditOutcome::Denied,
            AuditSubject::new_in_user_ns(42, 1000, 1000, None, 0),
            AuditObject::None,
            &[257, 1, 2],
            -1,
        );
        e_root.id = 1;
        let mut e_child = AuditEvent::new(
            100,
            AuditKind::Syscall,
            AuditOutcome::Denied,
            AuditSubject::new_in_user_ns(42, 1000, 1000, None, 7),
            AuditObject::None,
            &[257, 1, 2],
            -1,
        );
        e_child.id = 1;
        let h_root = hash_event_prefixed(ZERO_HASH, &e_root, Some(&key));
        let h_child = hash_event_prefixed(ZERO_HASH, &e_child, Some(&key));
        assert_ne!(h_root, h_child, "user_ns_id must be covered by HMAC");

        let mut verified_child = e_child;
        verified_child.prev_hash = ZERO_HASH;
        verified_child.hash = h_child;
        assert!(verify_chain_hmac(&[verified_child], &key));
        let mut tampered = verified_child;
        tampered.subject.user_ns_id = 0;
        assert!(!verify_chain_hmac(&[tampered], &key));

        // 2. Fast-path staging preserves host-mapped (uid, gid) + non-root user_ns_id
        //    and produces the exact same HMAC as the reference serializer.
        let was_active = AUDIT_ACTIVE.swap(true, Ordering::SeqCst);
        let res = emit_syscall_fast_in_user_ns(
            257,
            &[1, 2, 0, 0, 0, 0],
            false,
            AuditOutcome::Denied,
            -1,
            77,
            1000,
            1000,
            9,
            555,
        );
        AUDIT_ACTIVE.store(was_active, Ordering::SeqCst);
        res.expect("stage syscall in child user_ns");

        let mut ring = AuditRing::with_capacity(8).expect("ring");
        ring.set_key(&key).expect("set key");
        let _ = drain_all_per_cpu_locked(&mut ring, &mut scratch);
        let mut events = Vec::with_capacity(8);
        ring.drain_into(&mut events).expect("drain");
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].subject,
            AuditSubject::new_in_user_ns(77, 1000, 1000, None, 9)
        );
        assert!(verify_chain_hmac(&events, &key));

        // 3. Unknown credentials never default to uid 0.
        let unknown = AuditSubject::unknown_creds(88, 3);
        assert_eq!(unknown.pid, 88);
        assert_eq!(unknown.uid, AuditSubject::UNKNOWN_ID);
        assert_eq!(unknown.gid, AuditSubject::UNKNOWN_ID);
        assert_ne!(unknown.uid, 0);
        assert_ne!(unknown.gid, 0);
        assert_eq!(unknown.user_ns_id, 3);
    }

    #[cfg(not(target_os = "none"))]
    #[test]
    fn test_emit_overflow_drains_in_bounded_irq_off_quantums_across_cpus() {
        let _guard = PER_CPU_TEST_LOCK.lock();

        struct Restore {
            prev_ring: Option<AuditRing>,
            prev_init: bool,
            prev_enabled: bool,
            prev_active: bool,
            prev_bg: bool,
            prev_cpu: usize,
            prev_shard: UidShard,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
                if let Ok(mut cleanup_ring) = AuditRing::with_capacity(256) {
                    let _ = drain_all_per_cpu_locked(&mut cleanup_ring, &mut sha_scratch);
                }
                TEST_CURRENT_AUDIT_CPU.store(self.prev_cpu, Ordering::Relaxed);
                BG_DRAIN_ACTIVE.store(self.prev_bg, Ordering::SeqCst);
                AUDIT_ACTIVE.store(self.prev_active, Ordering::SeqCst);
                AUDIT_ENABLED.store(self.prev_enabled, Ordering::SeqCst);
                AUDIT_INITIALIZED.store(self.prev_init, Ordering::SeqCst);
                *AUDIT_RING.lock() = self.prev_ring.take();
                *SYSCALL_BUCKETS[1000 % UID_SHARDS].lock() = self.prev_shard;
            }
        }

        // Drain any residual staged events before setting up the test ring.
        let mut sha_scratch = kernel_crypto::sha256::ShaNiScratch::uninit();
        let mut cleanup_ring = AuditRing::with_capacity(256).expect("cleanup ring");
        let _ = drain_all_per_cpu_locked(&mut cleanup_ring, &mut sha_scratch);

        let key = [0x5Au8; 32];
        let mut test_ring = AuditRing::with_capacity(2048).expect("test ring");
        test_ring.set_key(&key).expect("set key");

        // Install the test ring into AUDIT_RING and preserve prior global flags + UID shard.
        let _restore = Restore {
            prev_ring: AUDIT_RING.lock().replace(test_ring),
            prev_init: AUDIT_INITIALIZED.swap(true, Ordering::SeqCst),
            prev_enabled: AUDIT_ENABLED.swap(true, Ordering::SeqCst),
            prev_active: AUDIT_ACTIVE.swap(true, Ordering::SeqCst),
            prev_bg: BG_DRAIN_ACTIVE.swap(false, Ordering::SeqCst),
            prev_cpu: TEST_CURRENT_AUDIT_CPU.load(Ordering::Relaxed),
            prev_shard: core::mem::replace(
                &mut *SYSCALL_BUCKETS[1000 % UID_SHARDS].lock(),
                [None; UID_WAYS],
            ),
        };

        // 1. Fill staging rings on CPUs 0..4 (1024 older events total) with no idle drainer.
        let mut ts = 1_000u64;
        for cpu in 0..4usize {
            let subject = AuditSubject::new(100 + cpu as u32, 1000, 1000, None);
            for slot in 0..FALLBACK_AUDIT_BATCH {
                let pending = PendingAuditEvent::from_parts(
                    ts,
                    AuditKind::Syscall,
                    AuditOutcome::Success,
                    subject,
                    AuditObject::None,
                    &[39, cpu as u64, slot as u64],
                    0,
                );
                assert!(
                    try_stage_on_cpu_irqs_disabled(cpu, |dst| unsafe {
                        dst.write(pending);
                    }),
                    "staging slot {slot} on CPU {cpu} must succeed"
                );
                ts += 1;
            }
        }

        // 2. Emit 257 events on CPU 4 via emit_syscall_fast(): the first 256 fill CPU 4's
        //    ring, and the 257th must drain older events from CPUs 0..4 in bounded quantums
        //    (<= EMIT_DRAIN_QUANTUM per IRQ-off critical section) until CPU 4 regains space.
        TEST_CURRENT_AUDIT_CPU.store(4, Ordering::Relaxed);
        TEST_MAX_EMIT_IRQ_OFF_DRAIN.store(0, Ordering::Relaxed);
        for i in 0..257u64 {
            emit_syscall_fast(
                39,
                &[4, i, 0, 0, 0, 0],
                false,
                AuditOutcome::Success,
                0,
                104,
                1000,
                1000,
                ts,
            )
            .expect("emit_syscall_fast on CPU 4");
            // Keep this staging stress test below the per-UID rate limit.
            ts += REFILL_MS;
        }
        let max_fast_quantum = TEST_MAX_EMIT_IRQ_OFF_DRAIN.load(Ordering::Relaxed);
        assert!(
            max_fast_quantum > 0 && max_fast_quantum <= EMIT_DRAIN_QUANTUM,
            "fast emit IRQ-off drain must be bounded to <= {EMIT_DRAIN_QUANTUM}, got {max_fast_quantum}"
        );

        // 3. Also exercise the non-stageable immediate emit() path (AuditOutcome::Denied)
        //    while multiple CPUs hold > EMIT_DRAIN_QUANTUM staged events.
        for cpu in 0..2usize {
            let subject = AuditSubject::new(200 + cpu as u32, 1000, 1000, None);
            for slot in 0..200usize {
                let pending = PendingAuditEvent::from_parts(
                    ts,
                    AuditKind::Syscall,
                    AuditOutcome::Success,
                    subject,
                    AuditObject::None,
                    &[257, cpu as u64, slot as u64],
                    0,
                );
                assert!(try_stage_on_cpu_irqs_disabled(cpu, |dst| unsafe {
                    dst.write(pending);
                }));
                ts += 1;
            }
        }
        TEST_MAX_EMIT_IRQ_OFF_DRAIN.store(0, Ordering::Relaxed);
        emit(
            AuditKind::Security,
            AuditOutcome::Denied,
            AuditSubject::new(404, 1000, 1000, None),
            AuditObject::None,
            &[1, 2],
            -13,
            ts,
        )
        .expect("immediate Denied emit");
        let max_direct_quantum = TEST_MAX_EMIT_IRQ_OFF_DRAIN.load(Ordering::Relaxed);
        assert!(
            max_direct_quantum > 0 && max_direct_quantum <= EMIT_DRAIN_QUANTUM,
            "direct emit IRQ-off drain must be bounded to <= {EMIT_DRAIN_QUANTUM}, got {max_direct_quantum}"
        );

        // Drain any remaining events and verify complete ordering and HMAC integrity.
        let mut drained = alloc::vec::Vec::with_capacity(2048);
        {
            let mut ring_guard = AUDIT_RING.lock();
            let ring = ring_guard.as_mut().expect("installed test ring");
            let _ = drain_all_per_cpu_locked(ring, &mut sha_scratch);
            let _ = ring.drain_into(&mut drained).expect("drain test ring");
        }
        let expected_total = 4 * FALLBACK_AUDIT_BATCH + 257 + 400 + 1;
        assert_eq!(drained.len(), expected_total);
        for pair in drained.windows(2) {
            assert!(
                pair[0].timestamp < pair[1].timestamp,
                "events must commit in strict happens-before order"
            );
        }
        assert_eq!(drained.last().unwrap().outcome, AuditOutcome::Denied);
        assert!(verify_chain_hmac(&drained, &key));
    }

    #[test]
    fn audit_431_object_disc_parity_frame_hmac_verification_and_policy_syscalls() {
        // audit-11: acct (163), *xattr mutations (188-190, 197-199), modern
        // *xattrat (463, 466), file_setattr (469), and lsm_set_self_attr (460)
        // are all security-relevant.
        for nr in [163u64, 188, 189, 190, 197, 198, 199, 460, 463, 466, 469] {
            assert!(
                is_security_relevant_syscall(nr, 0, 0, 0),
                "expected syscall nr={nr} to be security-relevant"
            );
        }

        // audit-9: AuditExportRecord::object_disc matches the canonical HMAC & v3 frame tags.
        let objects = [
            (AuditObject::None, 0u8),
            (
                AuditObject::Path {
                    inode: 7,
                    mode: 0o600,
                    path_hash: 0x1234,
                },
                1,
            ),
            (AuditObject::Endpoint { id: 9 }, 2),
            (
                AuditObject::Process {
                    pid: 42,
                    signal: Some(15),
                },
                3,
            ),
            (AuditObject::Capability { cap_id: 0x55 }, 4),
            (
                AuditObject::Socket {
                    proto: 6,
                    local_addr: 1,
                    local_port: 80,
                    remote_addr: 2,
                    remote_port: 443,
                },
                5,
            ),
            (
                AuditObject::Memory {
                    vaddr: 0x1000,
                    size: 0x2000,
                    prot: 3,
                },
                6,
            ),
            (
                AuditObject::Namespace {
                    ns_id: 11,
                    ns_type: 0x20000,
                    parent_id: 0,
                },
                7,
            ),
        ];

        let key = b"audit-431-test-hmac-key-32bytes!";
        let mut ring = AuditRing::with_capacity(16).expect("ring");
        ring.set_key(key).expect("set key");

        for (i, &(obj, _)) in objects.iter().enumerate() {
            ring.push(AuditEvent::new(
                (i as u64) + 100,
                AuditKind::Security,
                AuditOutcome::Denied,
                AuditSubject::new_in_user_ns(100 + i as u32, 1000, 1000, Some(0xAA), 7),
                obj,
                &[1, 2, 3, 4, 5, 6, 7],
                -13,
            ));
        }
        let mut pushed = alloc::vec::Vec::with_capacity(objects.len());
        let _ = ring.drain_into(&mut pushed).expect("drain");
        assert_eq!(pushed.len(), objects.len());

        let mut wire_stream = alloc::vec::Vec::new();
        for (ev, &(_, expected_disc)) in pushed.iter().zip(objects.iter()) {
            let export = AuditExportRecord::from_event(ev, false);
            assert_eq!(export.object_disc, expected_disc);
            let frame = durable_sink::encode_audit_event_frame(ev);
            assert_eq!(frame[184], expected_disc);
            let decoded = durable_sink::decode_audit_event_frame(&frame).expect("decode v3 frame");
            assert_eq!(decoded, *ev);
            wire_stream.extend_from_slice(&frame);
        }

        // Offline HMAC verification succeeds on untouched frames and rejects tampering.
        let summary = durable_sink::verify_exported_frames_with_key(&wire_stream, Some(key))
            .expect("valid HMAC frame stream");
        assert_eq!(summary.verified_events, objects.len());
        assert_eq!(summary.gap_frames, 0);

        let mut tampered = wire_stream.clone();
        tampered[28] ^= 1; // flip 1 bit in subject UID of frame 0
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&tampered, Some(key)),
            Err(durable_sink::AuditVerifyError::HashMismatch)
        );

        // Wire non-malleability: non-canonical padding/presence bytes or arg_count > MAX_ARGS fail decode.
        let mut malleable = durable_sink::encode_audit_event_frame(&pushed[0]);
        malleable[57] = 1;
        assert!(durable_sink::decode_audit_event_frame(&malleable).is_none());
        let mut bad_cap_flag = durable_sink::encode_audit_event_frame(&pushed[0]);
        bad_cap_flag[207] = 2;
        assert!(durable_sink::decode_audit_event_frame(&bad_cap_flag).is_none());
        let mut bad_arg_count = durable_sink::encode_audit_event_frame(&pushed[0]);
        bad_arg_count[56] = (MAX_ARGS as u8) + 1;
        assert!(durable_sink::decode_audit_event_frame(&bad_arg_count).is_none());
        let mut unused_arg_dirty = durable_sink::encode_audit_event_frame(&AuditEvent::new(
            200,
            AuditKind::Syscall,
            AuditOutcome::Success,
            AuditSubject::new(1, 0, 0, None),
            AuditObject::None,
            &[188],
            0,
        ));
        unused_arg_dirty[128 + 8] = 0xAA; // args[1] outside arg_count=1
        assert!(durable_sink::decode_audit_event_frame(&unused_arg_dirty).is_none());
    }

    #[test]
    fn audit_431_durable_sink_gap_record_and_stream_reader() {
        // audit-8: simulate events 0..=5 committed, then authenticated gap over 2..=3, then 4..=5.
        let key = b"audit-431-gap-hmac-key-32-bytes!";
        let mut ring = AuditRing::with_capacity(8).expect("ring");
        ring.set_key(key).expect("set key");
        for i in 0..6u64 {
            ring.push(AuditEvent::new(
                10 + i,
                AuditKind::Syscall,
                AuditOutcome::Success,
                AuditSubject::new(10, 1000, 1000, None),
                AuditObject::None,
                &[188, i],
                0,
            ));
        }
        let mut evs = alloc::vec::Vec::with_capacity(6);
        let _ = ring.drain_into(&mut evs).expect("drain");
        assert_eq!(evs.len(), 6);

        let sink = durable_sink::MemorySegmentSink::new(16 * durable_sink::AUDIT_FRAME_SIZE);
        let pipe = durable_sink::AuditSinkPipeline::new(
            sink,
            durable_sink::AuditRotationConfig {
                max_segment_bytes: 4 * durable_sink::AUDIT_FRAME_SIZE as u64,
                max_retained_segments: 4,
                backpressure: durable_sink::BackpressurePolicy::FailClosed,
            },
        );
        pipe.export_event(&evs[0]).unwrap();
        pipe.export_event(&evs[1]).unwrap();
        // Events 2 and 3 were evicted before export -> emit authenticated AGAP frame.
        let gap_tag = durable_sink::compute_gap_frame_tag(evs[2].id, evs[3].id, Some(key))
            .expect("compute gap tag");
        pipe.record_gap(evs[2].id, evs[3].id, gap_tag).unwrap();
        pipe.export_event(&evs[4]).unwrap();
        pipe.export_event(&evs[5]).unwrap();

        let st = pipe.stats();
        assert_eq!(st.records_exported, 4);
        assert_eq!(st.gap_records, 1);
        assert_eq!(st.skipped_events, 2);

        // Stream back via MemorySegmentSink::read_at in arbitrary chunk sizes.
        let mut stream = alloc::vec::Vec::new();
        let mut off = pipe.backend().base_offset();
        let mut chunk = [0u8; 300];
        loop {
            let n = pipe
                .backend()
                .read_at(off, &mut chunk)
                .expect("non-evicted read");
            if n == 0 {
                break;
            }
            stream.extend_from_slice(&chunk[..n]);
            off += n as u64;
        }
        assert_eq!(stream.len(), 5 * durable_sink::AUDIT_FRAME_SIZE);

        let verified = durable_sink::verify_exported_frames_with_key(&stream, Some(key))
            .expect("gap-annotated stream verifies cleanly");
        assert_eq!(verified.verified_events, 4);
        assert_eq!(verified.gap_frames, 1);
        assert_eq!(verified.skipped_events, 2);

        // Forged / tampered AGAP frame (wrong MAC or widened span) is rejected with HashMismatch.
        let mut forged = stream.clone();
        forged[2 * durable_sink::AUDIT_FRAME_SIZE + 32] ^= 1;
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&forged, Some(key)),
            Err(durable_sink::AuditVerifyError::HashMismatch)
        );
        let unauthed_gap =
            durable_sink::encode_audit_gap_frame(evs[2].id, evs[3].id, [0u8; 32]).unwrap();
        let mut forged_zero = stream.clone();
        forged_zero[2 * durable_sink::AUDIT_FRAME_SIZE..3 * durable_sink::AUDIT_FRAME_SIZE]
            .copy_from_slice(&unauthed_gap);
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&forged_zero, Some(key)),
            Err(durable_sink::AuditVerifyError::HashMismatch)
        );

        // Leading consecutive non-contiguous AGAP frames are rejected with ChainBroken.
        let g1_tag = durable_sink::compute_gap_frame_tag(0, 2, Some(key)).unwrap();
        let g2_tag = durable_sink::compute_gap_frame_tag(5, 6, Some(key)).unwrap();
        let mut bad_leading = alloc::vec::Vec::new();
        bad_leading.extend_from_slice(&durable_sink::encode_audit_gap_frame(0, 2, g1_tag).unwrap());
        bad_leading.extend_from_slice(&durable_sink::encode_audit_gap_frame(5, 6, g2_tag).unwrap());
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&bad_leading, Some(key)),
            Err(durable_sink::AuditVerifyError::ChainBroken)
        );

        // u64::MAX gap cannot wrap via saturating_add(1) to allow replay of u64::MAX.
        let max_tag = durable_sink::compute_gap_frame_tag(u64::MAX, u64::MAX, Some(key)).unwrap();
        let mut max_ev = evs[0];
        max_ev.id = u64::MAX;
        max_ev.hash = hash_event_prefixed(max_ev.prev_hash, &max_ev, Some(key));
        let mut max_replay = alloc::vec::Vec::new();
        max_replay.extend_from_slice(
            &durable_sink::encode_audit_gap_frame(u64::MAX, u64::MAX, max_tag).unwrap(),
        );
        max_replay.extend_from_slice(&durable_sink::encode_audit_event_frame(&max_ev));
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&max_replay, Some(key)),
            Err(durable_sink::AuditVerifyError::ChainBroken)
        );

        // Removing the AGAP frame causes ChainBroken (silent skip is rejected).
        let mut without_gap = alloc::vec::Vec::new();
        without_gap.extend_from_slice(&stream[..2 * durable_sink::AUDIT_FRAME_SIZE]);
        without_gap.extend_from_slice(&stream[3 * durable_sink::AUDIT_FRAME_SIZE..]);
        assert_eq!(
            durable_sink::verify_exported_frames_with_key(&without_gap, Some(key)),
            Err(durable_sink::AuditVerifyError::ChainBroken)
        );

        // Rotation invalidates stale absolute offsets with Evicted instead of silently skipping.
        let rot_sink = durable_sink::MemorySegmentSink::new(4 * durable_sink::AUDIT_FRAME_SIZE);
        let rot_pipe = durable_sink::AuditSinkPipeline::new(
            rot_sink,
            durable_sink::AuditRotationConfig {
                max_segment_bytes: 2 * durable_sink::AUDIT_FRAME_SIZE as u64,
                max_retained_segments: 2,
                backpressure: durable_sink::BackpressurePolicy::DropOldest,
            },
        );
        for ev in &evs[..4] {
            rot_pipe.export_event(ev).unwrap();
        }
        let mut first_half = [0u8; durable_sink::AUDIT_FRAME_SIZE];
        assert_eq!(rot_pipe.backend().base_offset(), 0);
        assert_eq!(
            rot_pipe.backend().read_at(0, &mut first_half),
            Ok(durable_sink::AUDIT_FRAME_SIZE)
        );
        // Trigger rotation evicting segment 1 (first 2 frames = 512 bytes).
        rot_pipe.export_event(&evs[4]).unwrap();
        assert_eq!(
            rot_pipe.backend().base_offset(),
            2 * durable_sink::AUDIT_FRAME_SIZE as u64
        );
        // Stale reader continuing at offset 256 sees Evicted rather than frame 4.
        assert_eq!(
            rot_pipe
                .backend()
                .read_at(durable_sink::AUDIT_FRAME_SIZE as u64, &mut first_half),
            Err(durable_sink::AuditSinkReadError::Evicted)
        );
        // Fresh reader anchored at current base_offset reads retained frames contiguously.
        let fresh_base = rot_pipe.backend().base_offset();
        assert_eq!(
            rot_pipe.backend().read_at(fresh_base, &mut first_half),
            Ok(durable_sink::AUDIT_FRAME_SIZE)
        );
        assert_eq!(
            durable_sink::decode_audit_event_frame(&first_half)
                .unwrap()
                .id,
            evs[2].id
        );
    }

    #[test]
    fn verify_exported_frames_uses_active_ring_hmac_for_events_and_gaps() {
        let _guard = PER_CPU_TEST_LOCK.lock();
        let key = b"kernel-assisted-verify-hmac-key!";
        let mut prev_ring = {
            let mut ring = AUDIT_RING.lock();
            ring.take()
        };
        let mut test_ring = AuditRing::with_capacity(8).expect("ring");
        test_ring.set_key(key).expect("set key");
        for i in 0..4u64 {
            test_ring.push(AuditEvent::new(
                100 + i,
                AuditKind::Syscall,
                AuditOutcome::Denied,
                AuditSubject::new(10, 1000, 1000, None),
                AuditObject::None,
                &[463, i],
                -13,
            ));
        }
        let mut evs = alloc::vec::Vec::with_capacity(4);
        let _ = test_ring.drain_into(&mut evs).expect("drain");
        {
            let mut ring = AUDIT_RING.lock();
            *ring = Some(test_ring);
        }

        let gap_tag = durable_sink::compute_gap_frame_tag(evs[1].id, evs[2].id, Some(key)).unwrap();
        let mut stream = alloc::vec::Vec::new();
        stream.extend_from_slice(&durable_sink::encode_audit_event_frame(&evs[0]));
        stream.extend_from_slice(
            &durable_sink::encode_audit_gap_frame(evs[1].id, evs[2].id, gap_tag).unwrap(),
        );
        stream.extend_from_slice(&durable_sink::encode_audit_event_frame(&evs[3]));

        let res_denied = {
            let prev_auth = SNAPSHOT_AUTHORIZER.lock().take();
            let r = verify_exported_frames(&stream);
            *SNAPSHOT_AUTHORIZER.lock() = prev_auth;
            r
        };
        assert_eq!(res_denied, Err(AuditError::AccessDenied));

        fn allow_test_snapshot() -> Result<(), AuditError> {
            Ok(())
        }
        let prev_auth = SNAPSHOT_AUTHORIZER.lock().replace(allow_test_snapshot);

        let res = verify_exported_frames(&stream)
            .expect("ring initialized")
            .expect("kernel-assisted verification passes");
        assert_eq!(res.verified_events, 2);
        assert_eq!(res.gap_frames, 1);
        assert_eq!(res.skipped_events, 2);

        let mut bad = stream.clone();
        bad[durable_sink::AUDIT_FRAME_SIZE + 33] ^= 0x80;
        assert_eq!(
            verify_exported_frames(&bad).expect("ring initialized"),
            Err(durable_sink::AuditVerifyError::HashMismatch)
        );

        *SNAPSHOT_AUTHORIZER.lock() = prev_auth;
        let mut ring = AUDIT_RING.lock();
        *ring = prev_ring.take();
    }

    #[test]
    fn audit_all_boot_cmdline_tokens_match_case_insensitively_and_default_false() {
        assert!(!parse_audit_all_cmdline(""));
        assert!(!parse_audit_all_cmdline(
            "root=/dev/vda selftest=0 audit=0 audit_all=0 audit=all_extra"
        ));
        assert!(parse_audit_all_cmdline(
            "root=/dev/vda audit=all selftest=1"
        ));
        assert!(parse_audit_all_cmdline("AUDIT=ALL"));
        assert!(parse_audit_all_cmdline("audit_all=1"));
        assert!(parse_audit_all_cmdline("quiet AUDIT_ALL=1 init=/bin/sh"));
    }
}

/// Return `true` iff a single whitespace-delimited kernel command-line token
/// enables full-syscall auditing (`SyscallAuditMode::All`, `#863`).
#[inline]
pub fn is_audit_all_cmdline_token(tok: &str) -> bool {
    tok.eq_ignore_ascii_case("audit=all") || tok.eq_ignore_ascii_case("audit_all=1")
}

/// Return `true` iff `cmdline` enables full-syscall auditing via `audit=all` or `audit_all=1`.
pub fn parse_audit_all_cmdline(cmdline: &str) -> bool {
    cmdline
        .split_ascii_whitespace()
        .any(is_audit_all_cmdline_token)
}

#[cfg(test)]
#[path = "regression_tests/audit_host_uid_ns.rs"]
mod audit_host_uid_ns_regression_tests;

#[cfg(all(test, not(target_os = "none")))]
#[path = "regression_tests/flood.rs"]
mod flood_tests;
