//! Whole-kernel heap admission and lifetime accounting.
//!
//! Earlier audits exposed the difference between a collection-specific cap
//! and a proof over all concurrently live heap consumers.  This module is the
//! common transaction layer for user-reachable retained objects and transient
//! buffers:
//!
//! * reservations are acquired before allocation or externally visible work;
//! * reservations convert to committed charges without changing aggregate use;
//! * both states are released by RAII on every error and lifetime end;
//! * limits use checked CAS loops, with a per-owner gate for UID transfers;
//! * no bookkeeping path allocates from the heap it protects.
//!
//! The ledger is deliberately conservative.  It accounts requested allocator
//! layouts plus alignment/bookkeeping slack.  Physical exhaustion or
//! fragmentation can still make a fallible allocation fail after admission;
//! callers must propagate that failure and let the reservation roll back.

use alloc::sync::Arc;
use core::fmt;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::memory::{
    EMERGENCY_HEAP_SIZE_BYTES, HEAP_SIZE_BYTES, MAX_HEAP_SCALE, NORMAL_HEAP_SIZE_BYTES,
};

#[path = "heap_uid.rs"]
mod uid;
pub use uid::{
    FileLockCharge, FutexBucketSlot, UID_BLOCKING_IO_BYTES, UID_HEAP_BYTES, UID_NON_EXEC_BYTES,
};

/// Space left to boot-only and not-yet-migrated kernel internals in the normal
/// arena.  It is separate from the physically isolated emergency arena.
pub const NORMAL_UNADMITTED_RESERVE_BYTES: usize = 64 * 1024;

/// Existing registered subsystems whose own fixed-capacity accounting is
/// conservatively withheld from the shared runtime ledger.
///
/// This must equal `heap_budget::HARD_FLOORS_SUM_BYTES`; the latter asserts the
/// equality at compile time so the two registries cannot silently diverge.
pub const REGISTERED_FIXED_RESERVE_BYTES: usize = 512 * 1024;

/// Runtime-admitted capacity shared by all classes below.
pub const ADMITTED_HEAP_BYTES: usize =
    NORMAL_HEAP_SIZE_BYTES - NORMAL_UNADMITTED_RESERVE_BYTES - REGISTERED_FIXED_RESERVE_BYTES;

const COUNTER_BITS: u32 = 32;
const COUNTER_MASK: u64 = u32::MAX as u64;
const _: () = assert!(ADMITTED_HEAP_BYTES > 0);
const _: () = assert!(ADMITTED_HEAP_BYTES <= u32::MAX as usize);
const _: () = assert!(HEAP_SIZE_BYTES * MAX_HEAP_SCALE <= u32::MAX as usize);

/// Runtime heap scale factor derived from managed
/// physical RAM (`1` at <=256 MiB, up to `MAX_HEAP_SCALE` at >=16 GiB).
static ADMISSION_SCALE: AtomicUsize = AtomicUsize::new(1);

/// Current runtime heap admission scale factor (`1..=MAX_HEAP_SCALE`).
#[inline]
pub fn admission_scale() -> usize {
    ADMISSION_SCALE.load(Ordering::Acquire)
}

/// Runtime-admitted normal-heap byte pool for the discovered physical RAM size.
/// Equals [`ADMITTED_HEAP_BYTES`] when `admission_scale() == 1`.
/// Accounts for RAM-scaled `PageCacheMeta` and `AuditRing` reserves.
#[inline]
pub fn runtime_admitted_heap_bytes() -> usize {
    let scale = admission_scale();
    let normal = HEAP_SIZE_BYTES * scale - EMERGENCY_HEAP_SIZE_BYTES;
    let extra_page_cache_meta = crate::heap_budget::page_cache_meta_bytes_for_scale(scale)
        - crate::heap_budget::PAGE_CACHE_META_HARD_BYTES;
    let extra_audit_ring = crate::heap_budget::audit_ring_bytes_for_scale(scale)
        - crate::heap_budget::AUDIT_RING_HARD_BYTES;
    normal
        - NORMAL_UNADMITTED_RESERVE_BYTES
        - REGISTERED_FIXED_RESERVE_BYTES
        - extra_page_cache_meta
        - extra_audit_ring
}

/// Configure runtime global and class admission ceilings from the
/// boot-discovered RAM scale. Per-owner and per-UID anti-DoS quotas remain
/// pinned to their audited per-principal bounds so adding RAM increases
/// multi-tenant concurrency without enlarging a single principal's blast radius.
/// Called once during early single-threaded MM init before [`publish`].
pub(crate) fn configure_for_scale(scale: usize) {
    let clamped = scale.clamp(1, MAX_HEAP_SCALE);
    ADMISSION_SCALE.store(clamped, Ordering::Release);
}

#[cfg(feature = "host_harness")]
pub fn set_scale_for_host_test(scale: usize) {
    configure_for_scale(scale);
    publish();
}

/// Ownership classes for runtime heap reservations.
///
/// Per-class ceilings prevent one object family from consuming the complete
/// shared budget.  The global ledger remains authoritative, so ceilings may
/// intentionally overlap without weakening the coexistence proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum HeapClass {
    CoreProcess = 0,
    Capability = 1,
    Scheduler = 2,
    Cgroup = 3,
    Procfs = 4,
    BlockingIo = 5,
    Exec = 6,
    SocketObject = 7,
    SocketPayload = 8,
    RamFs = 9,
    Pipe = 10,
    Vfs = 11,
    Device = 12,
    /// Transient filesystem mutation/preflight state.  Kept separate from
    /// retained VFS handles so a hostile sparse write cannot consume the
    /// complete descriptor/object budget while it is holding user I/O memory.
    FilesystemIo = 13,
    /// Futex buckets, PI metadata, wait queues, and their sole production
    /// timed-wait registry.  This class mirrors the named 128 KiB futex floor
    /// so hostile futex churn cannot consume Scheduler admission.
    Futex = 14,
    /// Per-namespace network configuration state.
    /// Includes per-ns ARP cache, routing tables, and dataplane metadata.
    /// 512 KiB ceiling allows ~256 ARP entries + routing state per namespace.
    /// NOTE (Codex round-2): the ceiling is CLASS-GLOBAL — all namespaces
    /// share it, bounded per-ns only by each structure's own cap (e.g. the
    /// 256-entry ARP cache). Per-namespace sub-accounting is a Phase I.3
    /// leg; until then heavy population of many namespaces can cause
    /// cross-ns admission failures inside this class (fail-closed, no
    /// spillover into other classes).
    NetnsConfig = 15,
    /// Retained per-task KCOV bitmaps and transient dump snapshots. Keeping
    /// fuzzing memory isolated prevents hostile coverage churn from starving
    /// process construction or ordinary blocking I/O.
    Coverage = 16,
}

pub const HEAP_CLASS_COUNT: usize = 17;

/// Maximum RAM-scaling multiplier for `HeapClass::Futex` (1x = 128 KiB hard floor,
/// up to 24x = 3 MiB on RAM-scaled desktop/server guests so high-concurrency
/// workloads like Firefox, JVM, Go, and `stress-ng` never hit spurious `ENOMEM`).
/// Also sizes the static `FUTEX_ARC_CHARGES` and `FUTEX_PREPARE_GATES` tables in `ipc`.
pub const FUTEX_MAX_RUNTIME_SCALE: usize = 24;

impl HeapClass {
    /// Authoritative class table for exhaustive boundary tests and
    /// snapshot iteration. Order matches the discriminants; the const assert
    /// below keeps the table in lock-step with `HEAP_CLASS_COUNT`.
    pub const ALL: [HeapClass; HEAP_CLASS_COUNT] = [
        Self::CoreProcess,
        Self::Capability,
        Self::Scheduler,
        Self::Cgroup,
        Self::Procfs,
        Self::BlockingIo,
        Self::Exec,
        Self::SocketObject,
        Self::SocketPayload,
        Self::RamFs,
        Self::Pipe,
        Self::Vfs,
        Self::Device,
        Self::FilesystemIo,
        Self::Futex,
        Self::NetnsConfig,
        Self::Coverage,
    ];

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }

    /// Maximum bytes this class may retain or reserve concurrently.
    pub const fn limit_bytes(self) -> usize {
        match self {
            Self::CoreProcess => 512 * 1024,
            Self::Capability => 256 * 1024,
            Self::Scheduler => 256 * 1024,
            Self::Cgroup => 256 * 1024,
            Self::Procfs => 512 * 1024,
            // Preserve the historical 1 MiB payload contract plus the complete
            // allocator charge for a 1024-entry iovec staging vector. The
            // class ceiling is a kernel-wide bound; each thread group's
            // independent BlockingIo sub-budget limits concurrent callers.
            Self::BlockingIo => 1024 * 1024 + 32 * 1024,
            // One exec transaction includes the image, pathname, argv/envp,
            // pointer arrays, loader scratch, and initial-stack staging.
            Self::Exec => 1024 * 1024,
            Self::SocketObject => 256 * 1024,
            Self::SocketPayload => 1024 * 1024,
            Self::RamFs => 512 * 1024,
            // The public pipe contract permits a full 1 MiB ring. Include
            // allocator/control-object slack so that valid maximum is not
            // rejected by a fairness ceiling before the global ledger runs.
            Self::Pipe => 1024 * 1024 + 16 * 1024,
            Self::Vfs => 512 * 1024,
            Self::Device => 256 * 1024,
            // The exact worst collection phase is 352,320 bytes:
            // one 64 KiB block scratch, 65,536 compact target IDs, 4,096
            // mapping-node IDs, and 4,096 packed u16 branch indices, including
            // allocator slack.  The 352 KiB ceiling leaves 8,128 bytes for
            // allocator capacity rounding; validation is smaller and disjoint.
            Self::FilesystemIo => 352 * 1024,
            Self::Futex => 128 * 1024,
            // Per-namespace dataplane state.
            // 512 KiB supports ~256 ARP entries (28 bytes each) + routing tables
            // + per-ns firewall metadata + allocator slack.
            Self::NetnsConfig => 512 * 1024,
            Self::Coverage => 256 * 1024,
        }
    }

    /// Runtime RAM-scaled ceiling for this class.
    ///
    /// `HeapClass::Futex` scales with `admission_scale()` up to
    /// [`FUTEX_MAX_RUNTIME_SCALE`] (1 MiB max, matching the static
    /// `FUTEX_ARC_CHARGES` and `FUTEX_PREPARE_GATES` tables in `ipc`).
    /// All other classes scale proportionally with `admission_scale()` while
    /// never exceeding `runtime_admitted_heap_bytes()`.
    #[inline]
    pub fn runtime_limit_bytes(self) -> usize {
        let scale = if self == Self::Futex {
            admission_scale().min(FUTEX_MAX_RUNTIME_SCALE)
        } else {
            admission_scale()
        };
        self.limit_bytes()
            .saturating_mul(scale)
            .min(runtime_admitted_heap_bytes())
    }
}

const _: () = assert!(
    HeapClass::BlockingIo.limit_bytes() + HeapClass::FilesystemIo.limit_bytes()
        <= ADMITTED_HEAP_BYTES
);
// The class table must enumerate every discriminant exactly once.
// Index-match proves bijection (ALL[i].index()==i ∧ |ALL|==HEAP_CLASS_COUNT
// ⇒ all indices [0,HEAP_CLASS_COUNT) appear once, no duplicates).
const _: () = {
    let mut i = 0;
    while i < HEAP_CLASS_COUNT {
        assert!(HeapClass::ALL[i].index() == i);
        i += 1;
    }
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeapAdmissionError {
    NotPublished,
    ArithmeticOverflow,
    GlobalLimit,
    ClassLimit,
    OwnerLimit,
    OwnerClassLimit,
    BlockingIoOwnerLimit,
    UidLimit,
    UidClassLimit,
    BlockingIoUidLimit,
    UidDomainLimit,
    AllocationFailed,
    CorruptState,
}

/// Packed `(committed, reserved)` counters.  A single CAS makes the global
/// coexistence check atomic instead of racing two independent atomics.
#[inline]
const fn pack(committed: u32, reserved: u32) -> u64 {
    ((committed as u64) << COUNTER_BITS) | reserved as u64
}

#[inline]
const fn unpack(state: u64) -> (u32, u32) {
    (
        (state >> COUNTER_BITS) as u32,
        (state & COUNTER_MASK) as u32,
    )
}

/// Cache-line-isolated packed `(committed, reserved)` ledger counter so
/// concurrent admissions across independent `HeapClass` buckets never
/// false-share a 64-byte cache line (#455 `mm-alloc-cache-11`).
#[repr(align(64))]
struct CachePaddedState(AtomicU64);

impl CachePaddedState {
    const fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }

    #[inline]
    const fn as_atomic(&self) -> &AtomicU64 {
        &self.0
    }
}

const _: () = {
    assert!(core::mem::align_of::<CachePaddedState>() == 64);
    assert!(core::mem::size_of::<CachePaddedState>() == 64);
};

static PUBLISHED: AtomicBool = AtomicBool::new(false);
static GLOBAL_STATE: CachePaddedState = CachePaddedState::new(0);
/// Host tests share the process-global ledger and run in parallel by default.
/// Serialize exact snapshot assertions without weakening their invariants.
#[cfg(test)]
pub(crate) static TEST_LEDGER_LOCK: spin::Mutex<()> = spin::Mutex::new(());
static CLASS_STATES: [CachePaddedState; HEAP_CLASS_COUNT] = [
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
    CachePaddedState::new(0),
];

#[inline]
fn add_reserved(cell: &AtomicU64, bytes: usize, limit: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_reserved = reserved
            .checked_add(bytes)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        let total = (committed as usize)
            .checked_add(next_reserved as usize)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if total > limit {
            return Err(HeapAdmissionError::GlobalLimit);
        }
        if cell
            .compare_exchange_weak(
                old,
                pack(committed, next_reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

#[inline]
fn subtract_reserved(cell: &AtomicU64, bytes: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_reserved = reserved
            .checked_sub(bytes)
            .ok_or(HeapAdmissionError::CorruptState)?;
        if cell
            .compare_exchange_weak(
                old,
                pack(committed, next_reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

#[inline]
fn commit_reserved(cell: &AtomicU64, bytes: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_reserved = reserved
            .checked_sub(bytes)
            .ok_or(HeapAdmissionError::CorruptState)?;
        let next_committed = committed
            .checked_add(bytes)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if cell
            .compare_exchange_weak(
                old,
                pack(next_committed, next_reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

/// Undo a committed transition by moving the bytes back to the reserved
/// state.  This is used only while completing the two-cell commit transaction;
/// it ensures a failure in the second cell cannot leave global and per-class
/// ledgers disagreeing.
#[inline]
fn rollback_commit(cell: &AtomicU64, bytes: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_committed = committed
            .checked_sub(bytes)
            .ok_or(HeapAdmissionError::CorruptState)?;
        let next_reserved = reserved
            .checked_add(bytes)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if cell
            .compare_exchange_weak(
                old,
                pack(next_committed, next_reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

#[inline]
fn subtract_committed(cell: &AtomicU64, bytes: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_committed = committed
            .checked_sub(bytes)
            .ok_or(HeapAdmissionError::CorruptState)?;
        if cell
            .compare_exchange_weak(
                old,
                pack(next_committed, reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

#[inline]
fn add_committed(cell: &AtomicU64, bytes: usize, limit: usize) -> Result<(), HeapAdmissionError> {
    let bytes = u32::try_from(bytes).map_err(|_| HeapAdmissionError::ArithmeticOverflow)?;
    loop {
        let old = cell.load(Ordering::Acquire);
        let (committed, reserved) = unpack(old);
        let next_committed = committed
            .checked_add(bytes)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        let total = (next_committed as usize)
            .checked_add(reserved as usize)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if total > limit {
            return Err(HeapAdmissionError::GlobalLimit);
        }
        if cell
            .compare_exchange_weak(
                old,
                pack(next_committed, reserved),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(());
        }
        core::hint::spin_loop();
    }
}

fn commit_direct_pair(class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
    if bytes == 0 {
        return Ok(());
    }
    add_committed(
        GLOBAL_STATE.as_atomic(),
        bytes,
        runtime_admitted_heap_bytes(),
    )?;
    match add_committed(
        CLASS_STATES[class.index()].as_atomic(),
        bytes,
        class.runtime_limit_bytes(),
    ) {
        Ok(()) => Ok(()),
        Err(HeapAdmissionError::GlobalLimit) => {
            subtract_committed(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|error| {
                panic!("heap admission global commit rollback failed after class limit: {error:?}")
            });
            Err(HeapAdmissionError::ClassLimit)
        }
        Err(error) => {
            subtract_committed(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|rollback_error| {
                panic!(
                    "heap admission global commit rollback failed after class error {error:?}: \
                     {rollback_error:?}"
                )
            });
            Err(error)
        }
    }
}

fn reserve_pair(class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
    if bytes == 0 {
        return Ok(());
    }
    add_reserved(
        GLOBAL_STATE.as_atomic(),
        bytes,
        runtime_admitted_heap_bytes(),
    )?;
    match add_reserved(
        CLASS_STATES[class.index()].as_atomic(),
        bytes,
        class.runtime_limit_bytes(),
    ) {
        Ok(()) => Ok(()),
        Err(HeapAdmissionError::GlobalLimit) => {
            // The second gate is the class gate; retain a precise public error.
            subtract_reserved(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|error| {
                panic!("heap admission global rollback failed after class limit: {error:?}")
            });
            Err(HeapAdmissionError::ClassLimit)
        }
        Err(error) => {
            subtract_reserved(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|rollback_error| {
                panic!(
                    "heap admission global rollback failed after class error {error:?}: \
                     {rollback_error:?}"
                )
            });
            Err(error)
        }
    }
}

fn release_reserved_pair(class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
    if bytes == 0 {
        return Ok(());
    }
    // Class first is conservative: the global gate still withholds the bytes
    // until both counters have been updated. A CorruptState result here means
    // a prior owner/ledger invariant was already broken; fail-stop rather than
    // silently under-counting retained memory.
    subtract_reserved(CLASS_STATES[class.index()].as_atomic(), bytes).unwrap_or_else(|error| {
        panic!("heap admission class reservation release corrupt: {error:?}")
    });
    subtract_reserved(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|error| {
        panic!("heap admission global reservation release corrupt: {error:?}")
    });
    Ok(())
}

fn commit_pair(class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
    if bytes == 0 {
        return Ok(());
    }
    // Neither transition changes total admitted bytes.  Global first ensures a
    // concurrent global snapshot never observes the bytes as absent.
    commit_reserved(GLOBAL_STATE.as_atomic(), bytes)?;
    if let Err(error) = commit_reserved(CLASS_STATES[class.index()].as_atomic(), bytes) {
        // Restore the first transition before returning.  If the rollback
        // itself detects corruption, surface that stronger error; do not
        // silently leave a split ledger or abort from an allocation path.
        rollback_commit(GLOBAL_STATE.as_atomic(), bytes)?;
        return Err(error);
    }
    Ok(())
}

fn release_committed_pair(class: HeapClass, bytes: usize) -> Result<(), HeapAdmissionError> {
    if bytes == 0 {
        return Ok(());
    }
    // A committed release is only valid for the exact charge owner. Counter
    // underflow therefore indicates prior ledger corruption, and the Drop
    // owner deliberately fail-stops instead of hiding an accounting breach.
    subtract_committed(CLASS_STATES[class.index()].as_atomic(), bytes).unwrap_or_else(|error| {
        panic!("heap admission class committed release corrupt: {error:?}")
    });
    subtract_committed(GLOBAL_STATE.as_atomic(), bytes).unwrap_or_else(|error| {
        panic!("heap admission global committed release corrupt: {error:?}")
    });
    Ok(())
}

/// Publish the runtime ledger after the normal and emergency arenas exist.
pub(crate) fn publish() {
    let normal = crate::memory::runtime_normal_heap_size_bytes();
    let fixed_reserve = crate::heap_budget::runtime_hard_floors_sum_bytes();
    assert!(
        fixed_reserve + NORMAL_UNADMITTED_RESERVE_BYTES + runtime_admitted_heap_bytes() <= normal,
        "R180 heap admission partition exceeds normal arena"
    );
    PUBLISHED.store(true, Ordering::Release);
}

#[inline]
pub fn is_published() -> bool {
    PUBLISHED.load(Ordering::Acquire)
}

/// Ordinary allocations from one thread group share 512 KiB, including an
/// independent 128 KiB blocking-I/O ceiling. Exec needs its existing 1 MiB
/// conservative transaction reservation before copying any user data. Allow
/// that reservation, but bound ALL classes together to 1 MiB + 128 KiB: one
/// owner still leaves at least 256 KiB of global admission for other groups.
/// These are ceilings, not entitlements; class/global gates still apply.
pub const OWNER_NON_EXEC_BYTES: usize = 512 * 1024;
pub const OWNER_HEAP_BYTES: usize = crate::heap_budget::EXEC_TRANSACTION_PEAK_BYTES + 128 * 1024;
pub const OWNER_BLOCKING_IO_BYTES: usize = 128 * 1024;
const _: () = assert!(OWNER_HEAP_BYTES + 256 * 1024 <= ADMITTED_HEAP_BYTES);
const _: () = assert!(OWNER_NON_EXEC_BYTES < ADMITTED_HEAP_BYTES / 2);

/// Runtime RAM-scaled per-owner non-exec heap ceiling.
///
/// Preserves [`OWNER_NON_EXEC_BYTES`] (512 KiB) at `admission_scale() == 1`
/// and scales up to 32 MiB (bounded by 1/3 of the runtime admitted heap) on
/// multi-GiB guests so heavy processes (browsers, compilers, JVMs) do not hit
/// premature per-process `ENOMEM`.
#[inline]
pub fn runtime_owner_non_exec_bytes() -> usize {
    let scale = admission_scale();
    if scale >= 2 {
        OWNER_NON_EXEC_BYTES
            .saturating_mul(scale.min(64))
            .min(runtime_admitted_heap_bytes() / 3)
    } else {
        OWNER_NON_EXEC_BYTES
    }
}

/// Runtime RAM-scaled per-owner blocking-I/O ceiling.
///
/// Preserves [`OWNER_BLOCKING_IO_BYTES`] (128 KiB) at `admission_scale() == 1`
/// and scales up to 4 MiB (bounded by 1/8 of the runtime admitted heap) on
/// multi-GiB guests so full `MAX_RW_SIZE` (1 MiB) `read`/`write`/`readv`/`writev`
/// calls succeed without spurious `ENOMEM`.
#[inline]
pub fn runtime_owner_blocking_io_bytes() -> usize {
    let scale = admission_scale();
    if scale >= 2 {
        OWNER_BLOCKING_IO_BYTES
            .saturating_mul(scale.min(32))
            .min(runtime_admitted_heap_bytes() / 8)
    } else {
        OWNER_BLOCKING_IO_BYTES
    }
}

/// Transient charge contention is distinct from admission failure.
#[derive(Debug, PartialEq, Eq)]
pub enum UidTransferError {
    Busy,
    Admission(HeapAdmissionError),
}

impl From<HeapAdmissionError> for UidTransferError {
    fn from(error: HeapAdmissionError) -> Self {
        Self::Admission(error)
    }
}

/// Stable allocation identity, independent of reusable PIDs and CPU migration.
/// Reservations retain this Arc until the actual allocation is released.
pub struct HeapOwner {
    uid: spin::RwLock<Option<uid::UidLease>>,
    // A prepared local transfer temporarily counts the same capacity in
    // two owners but only once in their shared UID. Pin both memberships.
    local_transfers: AtomicUsize,
    total: NsByteBudget,
    non_exec: NsByteBudget,
    classes: [AtomicU64; HEAP_CLASS_COUNT],
    blocking_io: NsByteBudget,
    _allocation_charge: HeapCharge,
}

impl fmt::Debug for HeapOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeapOwner")
            .field("total", &self.total.snapshot())
            .field("non_exec", &self.non_exec.snapshot())
            .field("blocking_io", &self.blocking_io.snapshot())
            .finish()
    }
}

impl HeapOwner {
    /// Isolated owners are only for hosted accounting tests. Every production
    /// thread group must join its host-UID aggregate.
    #[cfg(any(test, feature = "host_harness"))]
    pub fn try_new() -> Result<Arc<Self>, HeapAdmissionError> {
        Self::try_new_with_uid(None)
    }

    pub fn try_new_for_uid(host_uid: u32) -> Result<Arc<Self>, HeapAdmissionError> {
        Self::try_new_with_uid(Some(uid::UidLease::acquire(host_uid)?))
    }

    pub fn host_uid(&self) -> Option<u32> {
        uid::without_interrupts(|| self.uid.read().as_ref().map(uid::UidLease::uid))
    }

    #[inline]
    pub fn try_host_uid(&self) -> Option<u32> {
        self.uid
            .try_read()
            .and_then(|guard| guard.as_ref().map(uid::UidLease::uid))
    }

    pub fn uid_snapshot(&self) -> Option<NsBudgetSnapshot> {
        uid::without_interrupts(|| self.uid.read().as_ref().map(uid::UidLease::snapshot))
    }

    fn try_new_with_uid(uid: Option<uid::UidLease>) -> Result<Arc<Self>, HeapAdmissionError> {
        // The accounting control block must not retain the creator's owner:
        // a long fork/exit lineage would otherwise retain every ancestor and
        // recursively destroy them on one kernel stack. Process construction
        // is already charged to its caller; this small control block remains
        // bounded by the global CoreProcess ledger without a parent reference.
        let charge = try_reserve_owned(HeapClass::CoreProcess, arc_charge_bytes::<Self>()?, None)?
            .commit()?;
        Arc::try_new(Self {
            uid: spin::RwLock::new(uid),
            local_transfers: AtomicUsize::new(0),
            total: NsByteBudget::new(OWNER_HEAP_BYTES),
            non_exec: NsByteBudget::new(OWNER_NON_EXEC_BYTES),
            classes: [const { AtomicU64::new(0) }; HEAP_CLASS_COUNT],
            blocking_io: NsByteBudget::new(OWNER_BLOCKING_IO_BYTES),
            _allocation_charge: charge,
        })
        .map_err(|_| HeapAdmissionError::AllocationFailed)
    }

    pub fn snapshot(&self) -> NsBudgetSnapshot {
        self.total.snapshot()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total.snapshot().used_bytes == 0
    }

    #[inline]
    pub fn class_used_bytes(&self, class: HeapClass) -> usize {
        let (committed, reserved) = unpack(self.classes[class.index()].load(Ordering::Acquire));
        committed as usize + reserved as usize
    }

    /// Move this same owner, including all pending and committed capacity,
    /// into the real host UID's aggregate. No allocation, owner replacement,
    /// class reset, or registry acquisition while holding the write guard.
    /// The caller serializes credential mutation and publishes only on success.
    pub fn try_rebind_host_uid(&self, host_uid: u32) -> Result<(), UidTransferError> {
        if self.host_uid() == Some(host_uid) {
            return Ok(());
        }
        let mut target = uid::UidLease::acquire(host_uid)?;
        let result = uid::without_interrupts(|| {
            // Exclude new readers, then bound the IRQ-off wait for existing
            // reservations. A plain write() can starve under continuous load.
            let mut guard = self
                .uid
                .try_upgradeable_read()
                .ok_or(UidTransferError::Busy)?;
            let mut retries = 64;
            let mut domain = loop {
                match guard.try_upgrade() {
                    Ok(write) => break write,
                    Err(read) if retries > 0 => {
                        guard = read;
                        retries -= 1;
                        core::hint::spin_loop();
                    }
                    Err(_) => return Err(UidTransferError::Busy),
                }
            };
            let source = domain.as_mut().ok_or(HeapAdmissionError::CorruptState)?;
            if source.uid() == host_uid {
                return Ok(());
            }
            if self.local_transfers.load(Ordering::Acquire) != 0 {
                return Err(UidTransferError::Busy);
            }
            // Local class counters represent reservations and committed
            // allocations alike. Commit only changes the global counters.
            let usage = |class: HeapClass| {
                let (committed, reserved) =
                    unpack(self.classes[class.index()].load(Ordering::Acquire));
                committed as usize + reserved as usize
            };
            for (index, class) in HeapClass::ALL.into_iter().enumerate() {
                let bytes = usage(class);
                if bytes == 0 {
                    continue;
                }
                if let Err(error) = target.reserve(class, bytes) {
                    for &prev in &HeapClass::ALL[..index] {
                        let bytes = usage(prev);
                        if bytes != 0 {
                            target.release(prev, bytes);
                        }
                    }
                    return Err(error.into());
                }
            }
            for class in HeapClass::ALL {
                let bytes = usage(class);
                if bytes != 0 {
                    source.release(class, bytes);
                }
            }
            core::mem::swap(source, &mut target);
            Ok(())
        });
        drop(target);
        result
    }

    /// Returns true when the existing UID charge covers the transfer.
    fn reserve_transfer(
        &self,
        previous: Option<&Self>,
        class: HeapClass,
        bytes: usize,
    ) -> Result<bool, HeapAdmissionError> {
        uid::without_interrupts(|| {
            let target = self.uid.read();
            if let (Some(previous), Some(to)) = (previous, target.as_ref()) {
                let source = previous.uid.read();
                if source.as_ref().is_some_and(|from| from.uid() == to.uid()) {
                    self.reserve_in_domain(class, bytes, None)?;
                    // Publish both pins before either read guard drops. Each
                    // transfer retains an Arc to each owner, bounding the count.
                    previous.local_transfers.fetch_add(1, Ordering::Relaxed);
                    self.local_transfers.fetch_add(1, Ordering::Relaxed);
                    return Ok(true);
                }
            }
            self.reserve_in_domain(class, bytes, target.as_ref())?;
            Ok(false)
        })
    }

    #[inline]
    fn reserve_with_uid(
        &self,
        class: HeapClass,
        bytes: usize,
    ) -> Result<(), (HeapAdmissionError, Option<u32>)> {
        uid::without_interrupts(|| {
            let domain = self.uid.read();
            let host_uid = domain.as_ref().map(uid::UidLease::uid);
            self.reserve_in_domain(class, bytes, domain.as_ref())
                .map_err(|err| (err, host_uid))
        })
    }

    fn reserve_in_domain(
        &self,
        class: HeapClass,
        bytes: usize,
        domain: Option<&uid::UidLease>,
    ) -> Result<(), HeapAdmissionError> {
        let scale = admission_scale();
        let (total_limit, non_exec_limit, blocking_io_limit, class_limit) = if scale >= 2 {
            let admitted = runtime_admitted_heap_bytes();
            let non_exec = runtime_owner_non_exec_bytes();
            let exec_cls = (HeapClass::Exec.runtime_limit_bytes() / 4 * 3)
                .max(crate::heap_budget::EXEC_TRANSACTION_PEAK_BYTES);
            let total = non_exec
                .saturating_add(exec_cls)
                .min(admitted.saturating_sub((admitted / 4).max(256 * 1024)));
            let blocking_io = runtime_owner_blocking_io_bytes();
            let cls = if class == HeapClass::Exec {
                exec_cls
            } else {
                class.runtime_limit_bytes() / 4 * 3
            };
            (total, non_exec, blocking_io, cls)
        } else {
            let cls = if class == HeapClass::Exec {
                class.limit_bytes()
            } else {
                class.limit_bytes() / 4 * 3
            };
            (
                OWNER_HEAP_BYTES,
                OWNER_NON_EXEC_BYTES,
                OWNER_BLOCKING_IO_BYTES,
                cls,
            )
        };
        self.total
            .try_charge_with_limit(bytes, total_limit)
            .map_err(|_| HeapAdmissionError::OwnerLimit)?;
        if class != HeapClass::Exec
            && self
                .non_exec
                .try_charge_with_limit(bytes, non_exec_limit)
                .is_err()
        {
            self.total.release(bytes);
            return Err(HeapAdmissionError::OwnerLimit);
        }
        // Leave room in each ordinary class too: spending the entire ordinary
        // budget on CoreProcess must not deny unrelated forks. Exec is already
        // serialized by its full-transaction class reservation; it remains
        // covered by the combined owner ceiling above.
        if add_reserved(&self.classes[class.index()], bytes, class_limit).is_err() {
            self.release_total(class, bytes);
            return Err(HeapAdmissionError::OwnerClassLimit);
        }
        if class == HeapClass::BlockingIo
            && self
                .blocking_io
                .try_charge_with_limit(bytes, blocking_io_limit)
                .is_err()
        {
            subtract_reserved(&self.classes[class.index()], bytes).expect("owner class rollback");
            self.release_total(class, bytes);
            return Err(HeapAdmissionError::BlockingIoOwnerLimit);
        }
        if let Some(uid) = domain {
            if let Err(error) = uid.reserve(class, bytes) {
                self.release_local(class, bytes);
                return Err(error);
            }
        }
        Ok(())
    }

    fn release_total(&self, class: HeapClass, bytes: usize) {
        if class != HeapClass::Exec {
            self.non_exec.release(bytes);
        }
        self.total.release(bytes);
    }

    fn release(&self, class: HeapClass, bytes: usize) {
        uid::without_interrupts(|| {
            let domain = self.uid.read();
            self.release_local(class, bytes);
            if let Some(uid) = domain.as_ref() {
                uid.release(class, bytes);
            }
        });
    }

    fn release_local(&self, class: HeapClass, bytes: usize) {
        if class == HeapClass::BlockingIo {
            self.blocking_io.release(bytes);
        }
        subtract_reserved(&self.classes[class.index()], bytes).expect("owner class release");
        self.release_total(class, bytes);
    }
}

// Static storage: the admission fast path must never lazily allocate. Only the
// local CPU accesses its slot, with interrupts disabled to exclude scheduling
// and IRQ reentry. No PCB/table lock is acquired from an allocation path.
#[cfg(not(feature = "host_harness"))]
#[repr(align(64))]
struct CachePaddedOwnerKey(AtomicUsize);

#[cfg(not(feature = "host_harness"))]
impl CachePaddedOwnerKey {
    const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }
}

#[cfg(not(feature = "host_harness"))]
#[repr(align(64))]
struct CachePaddedOwnerSlot(spin::Mutex<Option<Arc<HeapOwner>>>);

#[cfg(not(feature = "host_harness"))]
impl CachePaddedOwnerSlot {
    const fn new() -> Self {
        Self(spin::Mutex::new(None))
    }
}

#[cfg(not(feature = "host_harness"))]
static CURRENT_OWNERS: [CachePaddedOwnerSlot; cpu_local::MAX_CPUS] =
    [const { CachePaddedOwnerSlot::new() }; cpu_local::MAX_CPUS];

#[cfg(not(feature = "host_harness"))]
static CURRENT_OWNER_KEYS: [CachePaddedOwnerKey; cpu_local::MAX_CPUS] =
    [const { CachePaddedOwnerKey::new() }; cpu_local::MAX_CPUS];

fn with_owner_slot<R>(f: impl FnOnce(&spin::Mutex<Option<Arc<HeapOwner>>>) -> R) -> R {
    #[cfg(feature = "host_harness")]
    {
        std::thread_local! {
            static OWNER: spin::Mutex<Option<Arc<HeapOwner>>> = const { spin::Mutex::new(None) };
        }
        OWNER.with(f)
    }
    #[cfg(not(feature = "host_harness"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            f(&CURRENT_OWNERS[cpu_local::current_cpu_id()].0)
        })
    }
}

/// Scheduler publication, including clearing the owner on an idle handoff.
/// The supplied Arc is the selected task's thread-group budget.
pub fn set_current_owner(owner: Option<Arc<HeapOwner>>) {
    // Drop the old reference outside the slot lock: its last release may itself
    // release an admitted owner allocation.
    let key = owner.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize);
    let old = with_owner_slot(|slot| {
        let mut guard = slot.lock();
        #[cfg(not(feature = "host_harness"))]
        CURRENT_OWNER_KEYS[cpu_local::current_cpu_id()]
            .0
            .store(key, Ordering::Relaxed);
        #[cfg(feature = "host_harness")]
        let _ = key;
        core::mem::replace(&mut *guard, owner)
    });
    drop(old);
}

/// Current real host principal for process construction. Namespace UID mappings do
/// not change it, and fork/clone must not derive it from a namespace-local UID.
pub fn current_host_uid() -> Option<u32> {
    current_owner().and_then(|owner| owner.host_uid())
}

/// Remaining unreserved bytes in the current task's runtime-scaled
/// `runtime_owner_non_exec_bytes()` budget (`None` when running without a
/// per-process owner context).
pub fn current_owner_non_exec_remaining() -> Option<usize> {
    let owner = current_owner()?;
    let snap = owner.non_exec.snapshot();
    Some(runtime_owner_non_exec_bytes().saturating_sub(snap.used_bytes))
}

/// Stable pointer identity of the current task's `HeapOwner` (`0` for boot/IRQ
/// context), avoiding an `Arc::clone` + `Arc::drop` on fast-path cache checks.
#[inline]
pub fn current_owner_key() -> usize {
    #[cfg(not(feature = "host_harness"))]
    {
        uid::without_interrupts(|| {
            let cpu = cpu_local::current_cpu();
            if cpu.in_irq() || cpu.in_soft_progress() {
                return 0;
            }
            let cpu_id = cpu.cpu_id.load(Ordering::Relaxed);
            CURRENT_OWNER_KEYS[cpu_id].0.load(Ordering::Relaxed)
        })
    }
    #[cfg(feature = "host_harness")]
    {
        with_owner_slot(|slot| {
            let guard = slot.lock();
            let Some(owner) = guard.as_ref() else {
                return 0;
            };
            let cpu = cpu_local::current_cpu();
            if cpu.in_irq() || cpu.in_soft_progress() {
                return 0;
            }
            Arc::as_ptr(owner) as usize
        })
    }
}

/// Fixed lock-free registry of callbacks invoked when heap admission hits a
/// global, class, owner, or UID limit so bounded kernel caches (e.g. recycled
/// PCB pools and recycled pipe buffer pools) can release retained charges before
/// an allocation fails with `ENOMEM`.
const MAX_HEAP_CACHE_RECLAIM_CBS: usize = 16;
static HEAP_CACHE_RECLAIM_CBS: [AtomicUsize; MAX_HEAP_CACHE_RECLAIM_CBS] =
    [const { AtomicUsize::new(0) }; MAX_HEAP_CACHE_RECLAIM_CBS];
static HEAP_SCOPED_CACHE_RECLAIM_CBS: [AtomicUsize; MAX_HEAP_CACHE_RECLAIM_CBS] =
    [const { AtomicUsize::new(0) }; MAX_HEAP_CACHE_RECLAIM_CBS];
static HEAP_OWNER_CACHE_DRAIN_CBS: [AtomicUsize; MAX_HEAP_CACHE_RECLAIM_CBS] =
    [const { AtomicUsize::new(0) }; MAX_HEAP_CACHE_RECLAIM_CBS];

/// Signature for a non-blocking heap-cache reclaim callback that receives the
/// refusal reason, requested class, owner key, and optional host UID so caches
/// can avoid evicting unrelated tenants on owner/UID/non-matching-class limits.
pub type ScopedCacheReclaimFn = fn(HeapAdmissionError, HeapClass, usize, Option<u32>) -> usize;

/// Register a non-blocking scoped heap-cache reclaim callback (idempotent by pointer).
///
/// The callback MUST use `try_lock()` on its internal pools and MUST NOT acquire
/// subsystem locks that could already be held across `try_reserve_heap`.
pub fn register_scoped_cache_reclaim_callback(reclaim: ScopedCacheReclaimFn) {
    let addr = reclaim as usize;
    if addr == 0 {
        return;
    }
    for slot in &HEAP_SCOPED_CACHE_RECLAIM_CBS {
        let cur = slot.load(Ordering::Acquire);
        if cur == addr {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
        if slot.load(Ordering::Acquire) == addr {
            return;
        }
    }
    debug_assert!(false, "scoped heap cache reclaim callback table full");
}

/// Register a non-blocking heap-cache reclaim callback (idempotent by pointer).
///
/// The callback MUST use `try_lock()` on its internal pools and MUST NOT acquire
/// subsystem locks that could already be held across `try_reserve_heap`.
pub fn register_cache_reclaim_callback(reclaim: fn() -> usize) {
    let addr = reclaim as usize;
    if addr == 0 {
        return;
    }
    for slot in &HEAP_CACHE_RECLAIM_CBS {
        let cur = slot.load(Ordering::Acquire);
        if cur == addr {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
        if slot.load(Ordering::Acquire) == addr {
            return;
        }
    }
    debug_assert!(false, "heap cache reclaim callback table full");
}

/// Register a per-owner heap-cache drain callback invoked on process reap so
/// bounded caches holding `HeapCharge`s for an exiting `HeapOwner` release
/// their retained charges and owner references immediately.
pub fn register_owner_cache_drain_callback(drain: fn(usize) -> usize) {
    let addr = drain as usize;
    if addr == 0 {
        return;
    }
    for slot in &HEAP_OWNER_CACHE_DRAIN_CBS {
        let cur = slot.load(Ordering::Acquire);
        if cur == addr {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
        if slot.load(Ordering::Acquire) == addr {
            return;
        }
    }
    debug_assert!(false, "heap owner cache drain callback table full");
}

/// Drain all registered per-owner kernel caches matching `owner_key`.
#[inline]
pub fn drain_owner_caches(owner_key: usize) -> usize {
    if owner_key == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &HEAP_OWNER_CACHE_DRAIN_CBS {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            continue;
        }
        // SAFETY: `addr` was stored from a valid `fn(usize) -> usize` in
        // `register_owner_cache_drain_callback`.
        let drain: fn(usize) -> usize = unsafe { core::mem::transmute(addr) };
        reclaimed = reclaimed.saturating_add(drain(owner_key));
    }
    reclaimed
}

#[inline]
fn try_reclaim_heap_caches(
    err: HeapAdmissionError,
    class: HeapClass,
    owner_key: usize,
    host_uid: Option<u32>,
) -> usize {
    #[cfg(not(feature = "host_harness"))]
    {
        if !x86_64::instructions::interrupts::are_enabled() {
            return 0;
        }
        let cpu = cpu_local::current_cpu();
        if cpu.in_irq() || cpu.in_soft_progress() {
            return 0;
        }
    }
    let mut reclaimed = 0usize;
    for slot in &HEAP_CACHE_RECLAIM_CBS {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            continue;
        }
        // SAFETY: `addr` was stored from a valid `fn() -> usize` in
        // `register_cache_reclaim_callback`.
        let reclaim: fn() -> usize = unsafe { core::mem::transmute(addr) };
        reclaimed = reclaimed.saturating_add(reclaim());
    }
    for slot in &HEAP_SCOPED_CACHE_RECLAIM_CBS {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            continue;
        }
        // SAFETY: `addr` was stored from a valid `ScopedCacheReclaimFn` in
        // `register_scoped_cache_reclaim_callback`.
        let reclaim: ScopedCacheReclaimFn = unsafe { core::mem::transmute(addr) };
        reclaimed = reclaimed.saturating_add(reclaim(err, class, owner_key, host_uid));
    }
    reclaimed
}

fn current_owner() -> Option<Arc<HeapOwner>> {
    with_owner_slot(|slot| {
        let owner = slot.lock().clone();
        // An interrupt or deferred network/RCU drain is not work requested by
        // the interrupted task. Keep subsystem accounting there rather than
        // charging an unrelated thread group's quota. No CPU-local allocation
        // is reachable at boot: a task owner exists only after scheduler init.
        if owner.is_some() {
            let cpu = cpu_local::current_cpu();
            if cpu.in_irq() || cpu.in_soft_progress() {
                return None;
            }
        }
        owner
    })
}

fn reserve_owned_pair_with_uid(
    class: HeapClass,
    bytes: usize,
    owner: &Option<Arc<HeapOwner>>,
) -> Result<(), (HeapAdmissionError, Option<u32>)> {
    if let Some(owner) = owner {
        owner.reserve_with_uid(class, bytes)?;
    }
    if let Err(error) = reserve_pair(class, bytes) {
        if let Some(owner) = owner {
            owner.release(class, bytes);
        }
        return Err((error, None));
    }
    Ok(())
}

/// Refusal scope captured atomically during heap admission so fallback cache
/// reclaim targets the exact owner or host UID that was refused without
/// re-reading task/CPU state after a potential migration or credential change.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HeapRefusalScope {
    pub owner_key: usize,
    pub host_uid: Option<u32>,
}

fn commit_owned_direct_with_uid(
    class: HeapClass,
    bytes: usize,
    owner: &Option<Arc<HeapOwner>>,
) -> Result<(), (HeapAdmissionError, Option<u32>)> {
    if let Some(owner) = owner {
        owner.reserve_with_uid(class, bytes)?;
    }
    if let Err(error) = commit_direct_pair(class, bytes) {
        if let Some(owner) = owner {
            owner.release(class, bytes);
        }
        return Err((error, None));
    }
    Ok(())
}

/// Reserve and commit `bytes` in a single global+class CAS pair for fixed-size
/// objects whose exact footprint is already known (#455 `mm-alloc-cache-11`).
pub fn try_commit(class: HeapClass, bytes: usize) -> Result<HeapCharge, HeapAdmissionError> {
    try_commit_owned(class, bytes, current_owner())
}

/// Reserve and commit `bytes` directly against an explicit owner in one CAS pair.
pub fn try_commit_owned(
    class: HeapClass,
    bytes: usize,
    owner: Option<Arc<HeapOwner>>,
) -> Result<HeapCharge, HeapAdmissionError> {
    #[cfg(feature = "host_harness")]
    if !is_published() {
        publish();
    }
    if !is_published() {
        return Err(HeapAdmissionError::NotPublished);
    }
    if bytes == 0 {
        return Ok(HeapCharge {
            class,
            bytes: 0,
            owner,
            armed: true,
        });
    }
    if commit_owned_direct_with_uid(class, bytes, &owner).is_ok() {
        return Ok(HeapCharge {
            class,
            bytes,
            owner,
            armed: true,
        });
    }
    // Fall back to the full reclaim-aware reservation path on limit pressure.
    try_reserve_owned(class, bytes, owner)?.commit()
}

/// Reserve bytes before a fallible allocation or side effect.
pub fn try_reserve(class: HeapClass, bytes: usize) -> Result<HeapReservation, HeapAdmissionError> {
    try_reserve_owned(class, bytes, current_owner())
}

/// Reserve bytes and propagate the exact owner key and host UID captured
/// during admission if a scoped refusal occurred.
pub fn try_reserve_with_scope(
    class: HeapClass,
    bytes: usize,
) -> Result<HeapReservation, (HeapAdmissionError, HeapRefusalScope)> {
    try_reserve_owned_with_scope(class, bytes, current_owner())
}

/// Preserve the allocation's owner when growing a retained aggregate. Passing
/// None is reserved for objects originally constructed by kernel/boot work.
pub fn try_reserve_owned(
    class: HeapClass,
    bytes: usize,
    owner: Option<Arc<HeapOwner>>,
) -> Result<HeapReservation, HeapAdmissionError> {
    try_reserve_owned_with_scope(class, bytes, owner).map_err(|(err, _)| err)
}

pub fn try_reserve_owned_with_scope(
    class: HeapClass,
    bytes: usize,
    owner: Option<Arc<HeapOwner>>,
) -> Result<HeapReservation, (HeapAdmissionError, HeapRefusalScope)> {
    // Hosted sub-crate tests link `mm` as a dependency, so the
    // kernel's normal boot publication hook is not executed before an admitted
    // container is exercised. Keep the production contract strict (the feature
    // is only enabled by the host harness) while making those tests model a
    // published runtime ledger instead of turning every first fallible
    // allocation into a misleading `NoMemory` result.
    #[cfg(feature = "host_harness")]
    if !is_published() {
        publish();
    }
    let owner_key = owner.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize);
    if !is_published() {
        return Err((
            HeapAdmissionError::NotPublished,
            HeapRefusalScope {
                owner_key,
                host_uid: None,
            },
        ));
    }
    const MAX_RECLAIM_ROUNDS: usize = 8;
    let mut tried_non_uid = 0u8;
    let mut tried_uid_scopes: [Option<(u8, Option<u32>)>; MAX_RECLAIM_ROUNDS] =
        [None; MAX_RECLAIM_ROUNDS];
    let mut tried_uid_len = 0usize;
    let mut rounds = 0usize;
    loop {
        match reserve_owned_pair_with_uid(class, bytes, &owner) {
            Ok(()) => break,
            Err((err, host_uid)) => {
                let scope = HeapRefusalScope {
                    owner_key,
                    host_uid,
                };
                if rounds >= MAX_RECLAIM_ROUNDS {
                    return Err((err, scope));
                }
                match err {
                    HeapAdmissionError::GlobalLimit
                    | HeapAdmissionError::ClassLimit
                    | HeapAdmissionError::OwnerLimit
                    | HeapAdmissionError::OwnerClassLimit => {
                        let bit = match err {
                            HeapAdmissionError::GlobalLimit => 1u8 << 0,
                            HeapAdmissionError::ClassLimit => 1u8 << 1,
                            HeapAdmissionError::OwnerLimit => 1u8 << 2,
                            HeapAdmissionError::OwnerClassLimit => 1u8 << 3,
                            _ => unreachable!(),
                        };
                        if (tried_non_uid & bit) != 0 {
                            return Err((err, scope));
                        }
                        tried_non_uid |= bit;
                    }
                    HeapAdmissionError::UidLimit | HeapAdmissionError::UidClassLimit => {
                        let tag = if err == HeapAdmissionError::UidLimit {
                            0u8
                        } else {
                            1u8
                        };
                        let key = (tag, host_uid);
                        if tried_uid_scopes[..tried_uid_len].contains(&Some(key))
                            || tried_uid_len >= MAX_RECLAIM_ROUNDS
                        {
                            return Err((err, scope));
                        }
                        tried_uid_scopes[tried_uid_len] = Some(key);
                        tried_uid_len += 1;
                    }
                    _ => return Err((err, scope)),
                }
                rounds += 1;
                if try_reclaim_heap_caches(err, class, owner_key, host_uid) == 0 {
                    return Err((err, scope));
                }
            }
        }
    }
    Ok(HeapReservation {
        owner,
        class,
        bytes,
        armed: true,
    })
}

#[must_use = "dropping a reservation rolls admission back"]
pub struct HeapReservation {
    owner: Option<Arc<HeapOwner>>,
    class: HeapClass,
    bytes: usize,
    armed: bool,
}

impl HeapReservation {
    #[inline]
    pub fn class(&self) -> HeapClass {
        self.class
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Reconcile an estimate with the allocator's actual resulting capacity.
    /// Increasing remains fallible; decreasing releases the excess immediately.
    pub fn resize(&mut self, new_bytes: usize) -> Result<(), HeapAdmissionError> {
        self.resize_with_scope(new_bytes).map_err(|(err, _)| err)
    }

    pub fn resize_with_scope(
        &mut self,
        new_bytes: usize,
    ) -> Result<(), (HeapAdmissionError, HeapRefusalScope)> {
        let owner_key = self.owner.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize);
        let empty_scope = HeapRefusalScope {
            owner_key,
            host_uid: None,
        };
        if !self.armed {
            return Err((HeapAdmissionError::CorruptState, empty_scope));
        }
        match new_bytes.cmp(&self.bytes) {
            core::cmp::Ordering::Equal => Ok(()),
            core::cmp::Ordering::Greater => {
                let additional = new_bytes
                    .checked_sub(self.bytes)
                    .ok_or((HeapAdmissionError::ArithmeticOverflow, empty_scope))?;
                reserve_owned_pair_with_uid(self.class, additional, &self.owner).map_err(
                    |(err, host_uid)| {
                        (
                            err,
                            HeapRefusalScope {
                                owner_key,
                                host_uid,
                            },
                        )
                    },
                )?;
                self.bytes = new_bytes;
                Ok(())
            }
            core::cmp::Ordering::Less => {
                let excess = self
                    .bytes
                    .checked_sub(new_bytes)
                    .ok_or((HeapAdmissionError::ArithmeticOverflow, empty_scope))?;
                release_reserved_pair(self.class, excess).map_err(|err| (err, empty_scope))?;
                if let Some(owner) = &self.owner {
                    owner.release(self.class, excess);
                }
                self.bytes = new_bytes;
                Ok(())
            }
        }
    }

    /// Convert the reservation into a lifetime charge after successful private
    /// construction and immediately before publication.
    pub fn commit(mut self) -> Result<HeapCharge, HeapAdmissionError> {
        commit_pair(self.class, self.bytes)?;
        self.armed = false;
        Ok(HeapCharge {
            owner: self.owner.take(),
            class: self.class,
            bytes: self.bytes,
            armed: true,
        })
    }
}

impl Drop for HeapReservation {
    fn drop(&mut self) {
        if self.armed {
            release_reserved_pair(self.class, self.bytes)
                .unwrap_or_else(|error| panic!("heap reservation accounting corrupt: {error:?}"));
            if let Some(owner) = &self.owner {
                owner.release(self.class, self.bytes);
            }
            self.armed = false;
        }
    }
}

impl fmt::Debug for HeapReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeapReservation")
            .field("class", &self.class)
            .field("bytes", &self.bytes)
            .field("armed", &self.armed)
            .finish()
    }
}

/// A committed charge embedded in, or owned alongside, the retained object.
#[must_use = "a HeapCharge must live exactly as long as the charged allocation"]
pub struct HeapCharge {
    owner: Option<Arc<HeapOwner>>,
    class: HeapClass,
    bytes: usize,
    armed: bool,
}

impl HeapCharge {
    #[inline]
    pub fn class(&self) -> HeapClass {
        self.class
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn try_reserve_more(&self, bytes: usize) -> Result<HeapReservation, HeapAdmissionError> {
        try_reserve_owned(self.class, bytes, self.owner.clone())
    }

    /// Shared mutable aggregates are paid for by the initiating task. Kernel
    /// work without a task keeps the existing owner instead of escaping to None.
    pub fn growth_owner(&self) -> Option<Arc<HeapOwner>> {
        current_owner().or_else(|| self.owner.clone())
    }

    pub fn owner(&self) -> Option<Arc<HeapOwner>> {
        self.owner.clone()
    }

    #[inline]
    pub fn owner_key(&self) -> usize {
        self.owner
            .as_ref()
            .map_or(0, |owner| Arc::as_ptr(owner) as usize)
    }

    #[inline]
    pub fn try_host_uid(&self) -> Option<u32> {
        self.owner.as_deref().and_then(HeapOwner::try_host_uid)
    }

    /// Prepare transfer of ALL live capacity, including boot-created capacity.
    /// Reserve the destination owner, reusing a shared host UID's charge.
    /// The global ledger is unchanged. Drop rolls back before publication.
    pub fn prepare_owner_transfer(
        &self,
        owner: Option<Arc<HeapOwner>>,
    ) -> Result<HeapOwnerTransfer, HeapAdmissionError> {
        if !self.armed || (self.owner.is_some() && owner.is_none()) {
            return Err(HeapAdmissionError::CorruptState);
        }
        let changed = !same_owner(&self.owner, &owner);
        let local_only = if changed {
            owner
                .as_ref()
                .ok_or(HeapAdmissionError::CorruptState)?
                .reserve_transfer(self.owner.as_deref(), self.class, self.bytes)?
        } else {
            false
        };
        Ok(HeapOwnerTransfer {
            previous: self.owner.clone(),
            local_only,
            owner,
            class: self.class,
            bytes: self.bytes,
            armed: changed,
        })
    }

    /// Merge admitted growth after an optional owner-transfer commit. Mixing
    /// owners without an explicit transfer is always an accounting error.
    pub fn absorb(&mut self, reservation: HeapReservation) -> Result<(), HeapAdmissionError> {
        if !self.armed
            || reservation.class != self.class
            || !same_owner(&self.owner, &reservation.owner)
        {
            return Err(HeapAdmissionError::CorruptState);
        }
        let new_total = self
            .bytes
            .checked_add(reservation.bytes)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        let mut additional = reservation.commit()?;
        additional.armed = false;
        self.bytes = new_total;
        Ok(())
    }

    /// Release only after the corresponding allocation has been deallocated.
    pub fn release_after_deallocation(&mut self, bytes: usize) -> Result<(), HeapAdmissionError> {
        if !self.armed || bytes > self.bytes {
            return Err(HeapAdmissionError::CorruptState);
        }
        release_committed_pair(self.class, bytes)?;
        if let Some(owner) = &self.owner {
            owner.release(self.class, bytes);
        }
        self.bytes -= bytes;
        Ok(())
    }
}

fn same_owner(left: &Option<Arc<HeapOwner>>, right: &Option<Arc<HeapOwner>>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        _ => false,
    }
}

/// A private owner-only reservation. The source charge stays unchanged until
/// commit, so allocation failure or abandoned VFS preparation is reversible.
#[must_use = "dropping a transfer rolls destination accounting back"]
pub struct HeapOwnerTransfer {
    previous: Option<Arc<HeapOwner>>,
    local_only: bool,
    owner: Option<Arc<HeapOwner>>,
    class: HeapClass,
    bytes: usize,
    armed: bool,
}

impl HeapOwnerTransfer {
    // Commit releases the source, rollback releases the destination. For
    // local transfers the single UID charge stays live on either exit.
    fn release(&self, releasing: &Option<Arc<HeapOwner>>) {
        let Some(owner) = releasing else { return };
        if self.local_only {
            uid::without_interrupts(|| {
                owner.release_local(self.class, self.bytes);
                for endpoint in [&self.previous, &self.owner] {
                    endpoint
                        .as_ref()
                        .expect("local transfer endpoint")
                        .local_transfers
                        .fetch_sub(1, Ordering::Release);
                }
            });
        } else {
            owner.release(self.class, self.bytes);
        }
    }

    pub fn commit(mut self, charge: &mut HeapCharge) -> Result<(), HeapAdmissionError> {
        if !charge.armed
            || self.class != charge.class
            || self.bytes != charge.bytes
            || !same_owner(&self.previous, &charge.owner)
        {
            return Err(HeapAdmissionError::CorruptState);
        }
        if self.armed {
            self.release(&self.previous);
            charge.owner = self.owner.take();
            self.armed = false;
        }
        Ok(())
    }
}

impl Drop for HeapOwnerTransfer {
    fn drop(&mut self) {
        if self.armed {
            self.release(&self.owner);
        }
    }
}

impl Drop for HeapCharge {
    fn drop(&mut self) {
        if self.armed {
            release_committed_pair(self.class, self.bytes)
                .unwrap_or_else(|error| panic!("heap charge accounting corrupt: {error:?}"));
            if let Some(owner) = &self.owner {
                owner.release(self.class, self.bytes);
            }
            self.armed = false;
        }
    }
}

impl fmt::Debug for HeapCharge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeapCharge")
            .field("class", &self.class)
            .field("bytes", &self.bytes)
            .field("armed", &self.armed)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeapAdmissionSnapshot {
    pub committed_bytes: usize,
    pub reserved_bytes: usize,
    pub capacity_bytes: usize,
}

#[inline]
fn snapshot_cell(cell: &AtomicU64, capacity_bytes: usize) -> HeapAdmissionSnapshot {
    let (committed, reserved) = unpack(cell.load(Ordering::Acquire));
    HeapAdmissionSnapshot {
        committed_bytes: committed as usize,
        reserved_bytes: reserved as usize,
        capacity_bytes,
    }
}

pub fn snapshot() -> HeapAdmissionSnapshot {
    snapshot_cell(GLOBAL_STATE.as_atomic(), runtime_admitted_heap_bytes())
}

pub fn class_snapshot(class: HeapClass) -> HeapAdmissionSnapshot {
    snapshot_cell(
        CLASS_STATES[class.index()].as_atomic(),
        class.runtime_limit_bytes(),
    )
}

const ALLOCATOR_LINK_SLACK: usize = 2 * size_of::<usize>();

#[inline]
fn checked_align_up(value: usize, align: usize) -> Result<usize, HeapAdmissionError> {
    if !align.is_power_of_two() {
        return Err(HeapAdmissionError::ArithmeticOverflow);
    }
    value
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(HeapAdmissionError::ArithmeticOverflow)
}

/// Conservative charge for one allocator request.
pub fn allocation_charge_bytes(
    payload_bytes: usize,
    alignment: usize,
) -> Result<usize, HeapAdmissionError> {
    if payload_bytes == 0 {
        return Ok(0);
    }
    let alignment = alignment.max(align_of::<usize>());
    let with_links = payload_bytes
        .checked_add(ALLOCATOR_LINK_SLACK)
        .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
    checked_align_up(with_links, alignment)
}

pub fn arc_charge_bytes<T>() -> Result<usize, HeapAdmissionError> {
    // ArcInner carries strong and weak counters before T.
    let payload = size_of::<T>()
        .checked_add(2 * size_of::<usize>())
        .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
    allocation_charge_bytes(payload, align_of::<T>().max(align_of::<usize>()))
}

pub fn vec_charge_bytes<T>(capacity: usize) -> Result<usize, HeapAdmissionError> {
    if size_of::<T>() == 0 || capacity == 0 {
        return Ok(0);
    }
    let payload = size_of::<T>()
        .checked_mul(capacity)
        .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
    allocation_charge_bytes(payload, align_of::<T>())
}

pub fn vec_growth_charge_bytes<T>(
    old_capacity: usize,
    new_capacity: usize,
) -> Result<usize, HeapAdmissionError> {
    if new_capacity < old_capacity {
        return Err(HeapAdmissionError::ArithmeticOverflow);
    }
    let old = vec_charge_bytes::<T>(old_capacity)?;
    let new = vec_charge_bytes::<T>(new_capacity)?;
    new.checked_sub(old)
        .ok_or(HeapAdmissionError::ArithmeticOverflow)
}

/// Allocation-free boot/runtime invariant test.
pub fn run_heap_admission_self_test() {
    assert!(is_published());
    let before = snapshot();
    assert!(before.committed_bytes + before.reserved_bytes <= before.capacity_bytes);

    let mut reservation = try_reserve(HeapClass::Device, 4096).expect("admission reserve");
    assert_eq!(snapshot().reserved_bytes, before.reserved_bytes + 4096);
    reservation.resize(6144).expect("admission grow");
    reservation.resize(2048).expect("admission shrink");
    let charge = reservation.commit().expect("admission commit");
    assert_eq!(charge.bytes(), 2048);
    assert_eq!(snapshot().committed_bytes, before.committed_bytes + 2048);
    drop(charge);
    assert_eq!(snapshot(), before);

    // Published single-operation maxima must fit their class gates after the
    // conservative allocator charge is included. Per-class fairness may
    // overlap, but it must not silently narrow a public API contract.
    let max_blocking_io = vec_charge_bytes::<u8>(1024 * 1024)
        .and_then(|payload| {
            vec_charge_bytes::<[usize; 2]>(1024).and_then(|iovecs| {
                payload
                    .checked_add(iovecs)
                    .ok_or(HeapAdmissionError::ArithmeticOverflow)
            })
        })
        .expect("blocking-I/O maximum charge overflow");
    assert!(max_blocking_io <= HeapClass::BlockingIo.limit_bytes());
    assert!(
        HeapClass::BlockingIo.limit_bytes() + HeapClass::FilesystemIo.limit_bytes()
            <= ADMITTED_HEAP_BYTES,
        "maximum user I/O and filesystem-internal transaction must coexist"
    );
    let max_pipe_payload =
        vec_charge_bytes::<u8>(1024 * 1024).expect("pipe maximum payload charge overflow");
    assert!(
        max_pipe_payload + 4096 <= HeapClass::Pipe.limit_bytes(),
        "Pipe class must preserve the public 1 MiB capacity plus object slack"
    );

    assert_eq!(
        try_reserve(
            HeapClass::Device,
            HeapClass::Device.runtime_limit_bytes() + 1
        )
        .expect_err("class over-limit must fail"),
        HeapAdmissionError::ClassLimit
    );
    assert_eq!(snapshot(), before);
}

// ============================================================================
// whole-heap coexistence oracle (PO-RES-02)
// ============================================================================

/// Budget ceiling for the boot-time unledgered allocation footprint
/// (boot statics, subsystem initialization structures, allocator
/// normalization slack). Measured 156,920 B at the integration-test
/// checkpoint on 2026-07-20; the 192 KiB ceiling is 25% above that
/// measurement. The coexistence oracle fails the boot when the measured
/// baseline exceeds this ceiling, so unledgered boot-allocation growth is
/// caught absolutely — the drift leg alone would otherwise accept an
/// arbitrarily large self-derived baseline. Together the two legs bound
/// total unattributed use by
/// `BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES + NORMAL_UNADMITTED_RESERVE_BYTES`.
///
/// Physical coexistence (asserted in `heap_budget.rs`): this ceiling is
/// carved from the conntrack/futex share of `REGISTERED_FIXED_RESERVE_BYTES`
/// — those two subsystems charge their real allocations through the runtime
/// ledger (inside `ADMITTED_HEAP_BYTES`), so their 384 KiB withholding is
/// double-protection slack the boot footprint may physically occupy.
/// The boot footprint was measured at 156,920 B (default kernel, Balanced
/// profile, single-core QEMU) and 211,792 B (musl_test feature). Set to
/// 224 KiB (~8% headroom above the musl_test measurement, rounded) to
/// accommodate both profiles under one global ceiling.
///
/// PHASE 2 KCOV+FUZZ_RUNNER: The fuzz_runner feature adds ~30 KB of boot footprint
/// (coverage infrastructure + larger userspace binary embedded + executor runtime).
///
/// RE-PINNED (syz-fuzz crash triage, 2026-08-16): the prior 256 KiB ceiling was
/// calibrated for a single-core Balanced boot and did not bound the KASLR-varied
/// fuzz boot, which panicked at the `:576` assert on every run. Measured
/// baseline_unledgered across fuzz boots (KASLR on, fresh syz ext3 disk):
/// 279,816 / 284,392 / 284,928 / 288,864 B — max 288,864 B (≈282 KiB). Applying
/// the same provenance protocol (measured max + ~25%, rounded to the next
/// 32 KiB step): 288,864 × 1.27 ≈ 367 KiB → 384 KiB. This bounds the observed
/// variance while maintaining the fail-closed discipline for production builds
/// (the non-fuzz_runner 224 KiB value below is untouched). Re-measure and
/// re-pin if the fuzz boot allocation profile changes again. The syz_executor
/// feature shares this raised budget — it is a KCOV Ring-3 boot program with
/// equivalent instrumentation footprint.
#[cfg(any(feature = "fuzz_runner", feature = "syz_executor"))]
pub const BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES: usize = 384 * 1024;

/// Phase D (2026-09-02): debug-assertions builds carry additional boot
/// footprint (assert machinery + un-elided debug paths), and the
/// release-calibrated 224 KiB ceiling rejected them at the
/// integration_test.rs D1-RES oracle — measured 244,376 B on the
/// debug-assertions stress boot, which had silently made EVERY
/// `#[cfg(debug_assertions)]` kernel path unbootable (and therefore
/// untestable) under the QEMU harnesses. Same provenance protocol as the
/// arms above (measured max + ~25%, rounded to the next 32 KiB step):
/// 244,376 × 1.27 ≈ 303 KiB → 320 KiB. Release and fuzz budgets are
/// untouched; the oracle stays live for debug boots with a
/// debug-calibrated ceiling instead of rejecting the build flavor
/// outright. Re-measure and re-pin if the debug boot profile changes.
#[cfg(all(
    debug_assertions,
    not(any(feature = "fuzz_runner", feature = "syz_executor"))
))]
pub const BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES: usize = 320 * 1024;

#[cfg(all(
    not(debug_assertions),
    not(any(feature = "fuzz_runner", feature = "syz_executor"))
))]
// 2026-09-10 SMP recalibration: the identical release kernel on three fresh
// four-CPU/KASLR boots measured 209512 / 237712 / 187840 unledgered bytes.
// The single-core 224 KiB calibration rejected the middle boot. Apply the
// existing measured-max + 25%, next-32-KiB-step rule: 237712 * 1.25 = 297140,
// rounded to 320 KiB. This remains inside the existing fixed-reserve carve-out
// (heap_budget.rs const proof). Class limits, 64 KiB drift reserve, 1536 KiB
// peak cap, and physical heap size are unchanged. See the KSA-006 gate design
// for kernel/log identities and independent calibration review.
pub const BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES: usize = 320 * 1024;

/// R4: fail-closed ceiling on `mm::heap_peak_used_bytes()` at the boot
/// integration checkpoint — the first PEAK (not endpoint) bound for the boot
/// residual. CALIBRATED (measured + ~25%, rounded to 32 KiB, same provenance
/// protocol as BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES): the default runtime-suite
/// boot measured a peak of 1,239,112 B (≈1210 KiB, incl. the transient 1 MiB
/// contiguity probe); 1210 KiB × 1.27 ≈ 1536 KiB. fuzz_runner carries larger
/// boot instrumentation → 1792 KiB. Must exceed the endpoint carve-out and stay
/// under the arena. Re-measure and re-pin if the boot allocation profile changes.
/// The syz_executor feature shares this raised ceiling (same instrumentation class).
#[cfg(any(feature = "fuzz_runner", feature = "syz_executor"))]
pub const BOOT_PEAK_USED_MAX_BYTES: usize = 1792 * 1024;

#[cfg(not(any(feature = "fuzz_runner", feature = "syz_executor")))]
pub const BOOT_PEAK_USED_MAX_BYTES: usize = 1536 * 1024;

const _: () = assert!(BOOT_PEAK_USED_MAX_BYTES >= BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES);
const _: () = assert!(BOOT_PEAK_USED_MAX_BYTES < NORMAL_HEAP_SIZE_BYTES);

/// The largest single contiguous object any consumer may request — the
/// stdin/pipe/socket-payload 1 MiB contract. Used by the combined-load contiguity
/// probe. Must fit a single admitted `BlockingIo` charge and the admitted arena.
pub const LARGEST_SINGLE_ALLOCATION_BYTES: usize = 1024 * 1024;

const _: () = assert!(LARGEST_SINGLE_ALLOCATION_BYTES <= ADMITTED_HEAP_BYTES);

/// coexistence-oracle outcome.
///
/// The oracle proves the admission ledger and the live allocator cannot
/// silently diverge past the declared partition: every allocator-consumed
/// byte is attributable to (a) the runtime admission ledger, (b) a registered
/// fixed-floor subsystem's own bounded storage, or (c) the 64 KiB unadmitted
/// reserve. Fragmentation/normalization slack is part of (c) by definition —
/// it is NOT granted its own tolerance, so the check cannot be weakened by an
/// unproven fudge factor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoexistenceVerdict {
    /// Every invariant held; `unattributed_bytes` fit the unadmitted reserve.
    Sound { unattributed_bytes: usize },
    /// Reservations were in flight; the authoritative check requires a
    /// quiescent ledger (reserved == 0). Callers at a boot checkpoint must
    /// treat this as a sequencing bug; diagnostic callers may retry.
    NotQuiescent { reserved_bytes: usize },
    /// Allocator-used bytes exceed ledger + fixed floors + unadmitted reserve:
    /// an unadmitted consumer (or accounting bug) escaped the partition.
    UnattributedOverrun {
        allocator_used_bytes: usize,
        ledger_bytes: usize,
        unattributed_bytes: usize,
    },
    /// The admission ledger claims more committed+floor bytes than the
    /// allocator has handed out — a ledger accounting inconsistency (charges
    /// released from memory that was never deallocated, or double-charging).
    LedgerExceedsAllocator {
        allocator_used_bytes: usize,
        attributed_bytes: usize,
    },
}

/// Authoritative coexistence check (PO-RES-02).
///
/// `allocator_used_bytes` is the caller-supplied live normal-arena usage
/// (`NORMAL_HEAP_SIZE_BYTES - heap_free_bytes()`), passed in rather than read
/// here so this module keeps zero dependency on the allocator lock and the
/// caller controls the snapshot window. `fixed_floor_live_bytes` is the live
/// retained usage of floor subsystems NOT charged through this ledger
/// (page-cache metadata + audit ring; conntrack/futex charge through the
/// ledger and must NOT be re-attributed here — double subtraction would mask
/// real unadmitted growth).
///
/// The oracle captures a boot-time baseline of the unledgered allocation
/// footprint (boot statics, subsystem initialization structures, allocator
/// metadata). The `baseline_unledgered_bytes` parameter records this
/// one-time snapshot; the oracle verifies that unledgered growth since the
/// baseline stays within the declared 64 KiB unadmitted reserve. This
/// separates "boot cost" (known, constant, measured) from "runtime drift"
/// (the actual design defect D1-RES is meant to detect).
///
/// Quiescence contract: the verdict is authoritative only with no concurrent
/// heap mutation. Call from single-threaded boot checkpoints or diagnostics
/// that tolerate `NotQuiescent`. Never call from IRQ context (the caller's
/// allocator snapshot takes the allocator lock).
pub fn check_coexistence(
    allocator_used_bytes: usize,
    fixed_floor_live_bytes: usize,
    baseline_unledgered_bytes: Option<usize>,
) -> CoexistenceVerdict {
    let ledger = snapshot();
    if ledger.reserved_bytes != 0 {
        return CoexistenceVerdict::NotQuiescent {
            reserved_bytes: ledger.reserved_bytes,
        };
    }
    let attributed = ledger
        .committed_bytes
        .saturating_add(fixed_floor_live_bytes);
    let Some(unattributed) = allocator_used_bytes.checked_sub(attributed) else {
        return CoexistenceVerdict::LedgerExceedsAllocator {
            allocator_used_bytes,
            attributed_bytes: attributed,
        };
    };
    // When a baseline is provided, the oracle checks that runtime drift
    // (growth since the baseline) stays within the declared unadmitted
    // reserve. Without a baseline, use the full unattributed total — this
    // is conservative and will naturally be larger than the reserve during
    // boot, so callers without a baseline should treat the result as
    // diagnostic, not fail-closed.
    let drift = match baseline_unledgered_bytes {
        Some(base) => unattributed.saturating_sub(base),
        None => unattributed,
    };
    if drift > NORMAL_UNADMITTED_RESERVE_BYTES {
        return CoexistenceVerdict::UnattributedOverrun {
            allocator_used_bytes,
            ledger_bytes: ledger.committed_bytes,
            unattributed_bytes: unattributed,
        };
    }
    CoexistenceVerdict::Sound {
        unattributed_bytes: unattributed,
    }
}

/// boundary self-test (PO-RES-02): drive EVERY class gate and the
/// global gate to rejection and prove clean, allocation-free, panic-free
/// error paths with exact ledger restoration.
///
/// Runs against the production ledger; tolerates ambient boot charges by
/// working with each class's *remaining* headroom instead of assuming an
/// empty ledger. Allocation-free by construction (reservations only — no
/// heap memory is allocated or freed).
pub fn run_heap_admission_boundary_self_test() {
    assert!(is_published());

    let global_before = snapshot();

    // 1) Per-class gate: for every class, fill the remaining class
    //    headroom exactly, prove the next byte is rejected with ClassLimit
    //    (not a panic), then release and prove exact restoration.
    for class in HeapClass::ALL {
        let class_before = class_snapshot(class);
        let used = class_before.committed_bytes + class_before.reserved_bytes;
        let headroom = class_before.capacity_bytes - used;
        // Global headroom can be smaller than class headroom; reserve only
        // what the global gate can grant. The class-limit probe below is
        // valid as long as the class is exactly full.
        let g = snapshot();
        let global_headroom = g.capacity_bytes - g.committed_bytes - g.reserved_bytes;
        if headroom > global_headroom {
            // Cannot fill this class without tripping the global gate first;
            // prove the GLOBAL gate instead for this class's request shape.
            let verdict = try_reserve(class, headroom)
                .expect_err("class fill above global headroom must fail");
            assert_eq!(
                verdict,
                HeapAdmissionError::GlobalLimit,
                "global gate must reject before class capacity for {class:?}"
            );
            assert_eq!(class_snapshot(class), class_before);
            continue;
        }
        let fill = try_reserve(class, headroom)
            .unwrap_or_else(|e| panic!("exact class fill must admit for {class:?}: {e:?}"));
        // reserve_pair gates global FIRST: if the fill consumed the last
        // global byte too (headroom == global_headroom), the probe is
        // rejected by the global gate; otherwise by the class gate.
        let expected = if headroom == global_headroom {
            HeapAdmissionError::GlobalLimit
        } else {
            HeapAdmissionError::ClassLimit
        };
        assert_eq!(
            try_reserve(class, 1).expect_err("full class must reject one byte"),
            expected,
            "one byte past the {class:?} ceiling must be rejected by the correct gate"
        );
        // Failed probe must not have changed any counter.
        let during = class_snapshot(class);
        assert_eq!(during.committed_bytes, class_before.committed_bytes);
        assert_eq!(
            during.reserved_bytes,
            class_before.reserved_bytes + headroom
        );
        drop(fill);
        assert_eq!(
            class_snapshot(class),
            class_before,
            "{class:?} not restored"
        );
    }

    // 2) Global gate: fill the remaining global headroom across classes
    //    (largest class headroom first), then prove the next byte fails with
    //    GlobalLimit even though at least one class still has headroom.
    {
        let g = snapshot();
        let mut remaining = g.capacity_bytes - g.committed_bytes - g.reserved_bytes;
        assert!(remaining > 0, "boot must leave admitted headroom");
        let mut holds: [Option<HeapReservation>; HEAP_CLASS_COUNT] =
            [const { None }; HEAP_CLASS_COUNT];
        for (i, class) in HeapClass::ALL.into_iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let cs = class_snapshot(class);
            let class_headroom = cs.capacity_bytes - cs.committed_bytes - cs.reserved_bytes;
            // Leave one byte of class headroom so the final probe is decided
            // by the GLOBAL gate, not this class's gate.
            let take = class_headroom.saturating_sub(1).min(remaining);
            if take == 0 {
                continue;
            }
            holds[i] = Some(
                try_reserve(class, take)
                    .unwrap_or_else(|e| panic!("global fill via {class:?} failed: {e:?}")),
            );
            remaining -= take;
        }
        assert_eq!(
            remaining, 0,
            "class ceilings must be able to cover the global pool"
        );
        let probe = HeapClass::ALL
            .into_iter()
            .find(|&c| {
                let cs = class_snapshot(c);
                cs.capacity_bytes > cs.committed_bytes + cs.reserved_bytes
            })
            .expect("at least one class must retain headroom for the global probe");
        assert_eq!(
            try_reserve(probe, 1).expect_err("exhausted global pool must reject"),
            HeapAdmissionError::GlobalLimit,
            "probe must be rejected by the GLOBAL gate"
        );
        for hold in &mut holds {
            drop(hold.take());
        }
    }

    // 3) Zero-byte and overflow edges are gate-free / fail-closed.
    let zero = try_reserve(HeapClass::Device, 0).expect("zero-byte reserve is a no-op");
    drop(zero);
    assert_eq!(
        try_reserve(HeapClass::Device, usize::MAX).expect_err("usize::MAX must be rejected"),
        HeapAdmissionError::ArithmeticOverflow
    );

    // 4) Full lifecycle leg: reserved -> committed -> released must restore
    //    the exact baseline (the class legs above only exercise
    //    reserve/rollback; commit is the state production objects live in).
    //    Both the class cell AND the global cell are asserted at every stage.
    {
        let dev_before = class_snapshot(HeapClass::Device);
        let g_before = snapshot();
        let reservation =
            try_reserve(HeapClass::Device, 4096).expect("lifecycle reserve must admit");
        let g_reserved = snapshot();
        assert_eq!(g_reserved.reserved_bytes, g_before.reserved_bytes + 4096);
        assert_eq!(g_reserved.committed_bytes, g_before.committed_bytes);
        let charge = reservation.commit().expect("lifecycle commit must succeed");
        let committed = class_snapshot(HeapClass::Device);
        assert_eq!(committed.committed_bytes, dev_before.committed_bytes + 4096);
        assert_eq!(committed.reserved_bytes, dev_before.reserved_bytes);
        let g_committed = snapshot();
        assert_eq!(g_committed.committed_bytes, g_before.committed_bytes + 4096);
        assert_eq!(g_committed.reserved_bytes, g_before.reserved_bytes);
        drop(charge);
        assert_eq!(class_snapshot(HeapClass::Device), dev_before);
        assert_eq!(snapshot(), g_before);
    }

    // 5) Exact whole-ledger restoration.
    assert_eq!(
        snapshot(),
        global_before,
        "boundary test must not drift the ledger"
    );
}

// ============================================================================
// D3 NETNS-SUBBUDGET-1: per-owner byte sub-budget within a heap class
// ============================================================================

/// Error surface of [`NsByteBudget::try_lease`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NsBudgetError {
    /// The owning object (e.g. a network namespace) was destroyed; the
    /// budget accepts no NEW reservations. Existing leases stay charged
    /// until their allocations actually drop.
    Closed,
    /// The lease would exceed the budget's limit (fail-closed).
    QuotaExceeded,
    /// Arithmetic overflow computing the new usage (fail-closed).
    ArithmeticOverflow,
}

/// Observability snapshot of one [`NsByteBudget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NsBudgetSnapshot {
    pub limit_bytes: usize,
    pub used_bytes: usize,
    /// Count of lease attempts rejected for `QuotaExceeded`/`Closed` —
    /// distinguishes per-owner quota rejection from class/global rejection
    /// even when the caller's public error collapses both to "no memory".
    pub rejected: u64,
    pub closed: bool,
}

/// D3 NETNS-SUBBUDGET-1: a shared per-owner byte budget layered UNDER a
/// [`HeapClass`] ceiling.
///
/// One owner (today: a network namespace) allocates a budget and hands
/// `Arc` clones to every allocation-owning object charged against it
/// (today: its per-ns `ArpCache`; later: routing tables, firewall stores).
/// Consumers take [`NsBudgetLease`]s that mirror their class charge 1:1 and
/// attach the lease to the allocation itself, so the final free releases
/// budget and class accounting exactly once and in the same place.
///
/// SEMANTICS (aligned 2026-07-25, Codex round-5):
/// - The limit is a CEILING, not an entitlement: budgets over-commit the
///   shared class, so hitting the class ceiling can still reject a lease-
///   holder's growth. Availability guarantees are explicitly out of scope.
/// - `close()` (owner teardown) only blocks NEW leases. It never zeroes
///   usage: orphaned allocations release on their real drop.
/// - Lock-free CAS; callable from any context; no ordering interaction with
///   the class ledger (the class keeps its own atomics).
pub struct NsByteBudget {
    limit_bytes: usize,
    used_bytes: AtomicU64,
    rejected: AtomicU64,
    closed: AtomicBool,
    /// `true` iff `_arc_heap_charge` is initialized. Packed alongside `closed`
    /// so `NsByteBudget` stays 56 bytes (zero size growth vs `Option<HeapCharge>`)
    /// while remaining all-zero when empty so `uid::BUDGETS` resides in `.bss`.
    has_arc_charge: bool,
    /// Optional charge for the retained `Arc<NsByteBudget>` allocation.
    _arc_heap_charge: core::mem::MaybeUninit<HeapCharge>,
}

// SAFETY: `HeapCharge` is `Send + Sync`-compatible via ownership; `_arc_heap_charge`
// is written once before sharing (`retain_arc_heap_charge(mut self, ...)`) and
// read only in `Drop::drop(&mut self)`.
unsafe impl Send for NsByteBudget {}
unsafe impl Sync for NsByteBudget {}

impl Drop for NsByteBudget {
    fn drop(&mut self) {
        if self.has_arc_charge {
            self.has_arc_charge = false;
            // SAFETY: `_arc_heap_charge` is initialized iff `has_arc_charge` was `true`.
            unsafe {
                self._arc_heap_charge.assume_init_drop();
            }
        }
    }
}

impl NsByteBudget {
    pub const fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes,
            used_bytes: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            has_arc_charge: false,
            _arc_heap_charge: core::mem::MaybeUninit::zeroed(),
        }
    }

    /// Attach the already-committed charge for the Arc allocation that will
    /// own this value. Intended for fallible retained-object constructors.
    pub fn retain_arc_heap_charge(mut self, charge: HeapCharge) -> Self {
        debug_assert!(!self.has_arc_charge);
        self._arc_heap_charge.write(charge);
        self.has_arc_charge = true;
        self
    }

    /// Reserve `bytes` against this budget, returning an RAII lease that
    /// releases them on drop. A zero-byte lease succeeds on an OPEN budget
    /// and is a pure no-op (its drop releases nothing); a closed budget
    /// rejects even zero-byte leases, so "no lease after close" holds
    /// unconditionally (round-6 review fix).
    pub fn try_lease(
        self: &alloc::sync::Arc<Self>,
        bytes: usize,
    ) -> Result<NsBudgetLease, NsBudgetError> {
        self.try_charge(bytes)?;
        Ok(NsBudgetLease {
            budget: Arc::clone(self),
            bytes,
        })
    }

    fn try_charge(&self, bytes: usize) -> Result<(), NsBudgetError> {
        self.try_charge_with_limit(bytes, self.limit_bytes)
    }

    pub(super) fn try_charge_with_limit(
        &self,
        bytes: usize,
        limit_bytes: usize,
    ) -> Result<(), NsBudgetError> {
        // Closed check FIRST — before the zero-byte fast path — so teardown
        // observability can rely on a closed budget admitting NOTHING new.
        if self.closed.load(Ordering::Acquire) {
            self.rejected.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (saturation-free telemetry counter)
            return Err(NsBudgetError::Closed);
        }
        if bytes == 0 {
            return Ok(());
        }
        let bytes_u64 = bytes as u64;
        let limit = limit_bytes as u64;
        let mut current = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = match current.checked_add(bytes_u64) {
                Some(next) => next,
                None => {
                    self.rejected.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (telemetry)
                    return Err(NsBudgetError::ArithmeticOverflow);
                }
            };
            if next > limit {
                self.rejected.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (telemetry)
                return Err(NsBudgetError::QuotaExceeded);
            }
            match self.used_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(());
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Owner teardown: refuse all NEW leases from now on. Usage is NOT
    /// zeroed — outstanding leases release when their allocations drop.
    ///
    /// AUTHORITY: by contract only the budget's OWNER (the object whose
    /// teardown this represents, e.g. `NetNamespace::drop`) may call this.
    /// Any `Arc` holder CAN reach it — misuse denies config growth for the
    /// owner's domain (accounting DoS) but can never corrupt either ledger.
    ///
    /// NOT a linearizable seal: a `try_lease` that passed its closed check
    /// concurrently with this store may still succeed. close() blocks
    /// leases that BEGIN admission after it; it does not guarantee usage
    /// never rises after close() returns. The eventual bound is unchanged
    /// (every lease still releases on its allocation's real drop).
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    pub fn snapshot(&self) -> NsBudgetSnapshot {
        NsBudgetSnapshot {
            limit_bytes: self.limit_bytes,
            used_bytes: self.used_bytes.load(Ordering::Acquire) as usize,
            rejected: self.rejected.load(Ordering::Relaxed),
            closed: self.closed.load(Ordering::Acquire),
        }
    }

    fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let prev = self.used_bytes.fetch_sub(bytes as u64, Ordering::AcqRel);
        assert!(
            prev >= bytes as u64,
            "ns byte-budget accounting corrupt: release {bytes} exceeds usage {prev}"
        );
    }
}

/// RAII lease on an [`NsByteBudget`]. Attach it to the allocation whose
/// bytes it mirrors (next to the allocation's `HeapCharge`) so both ledgers
/// release exactly once, when the allocation truly drops.
#[must_use = "an NsBudgetLease must live exactly as long as the allocation it charges"]
pub struct NsBudgetLease {
    budget: alloc::sync::Arc<NsByteBudget>,
    bytes: usize,
}

impl NsBudgetLease {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for NsBudgetLease {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

/// All-zero `.bss`-backed slot holding an optional `(generation, allocated, HeapCharge)`.
///
/// `generation == 0` marks an empty slot (all allocator generation counters start at `1`),
/// so `[BssChargeSlot::empty(); N]` is all-zero and resides in ELF `.bss` (`SHT_NOBITS`)
/// rather than `.data`, avoiding Rust's non-zero niche discriminant for `Option<...>`.
pub struct BssChargeSlot {
    generation: u64,
    allocated: bool,
    charge: core::mem::MaybeUninit<HeapCharge>,
}

// SAFETY: `HeapCharge` is `Send`, and access to `BssChargeSlot` is always synchronized
// by the owning table's mutex (`Mutex<...>`).
unsafe impl Send for BssChargeSlot {}

impl BssChargeSlot {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            generation: 0,
            allocated: false,
            charge: core::mem::MaybeUninit::zeroed(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.generation == 0
    }

    #[inline]
    pub fn generation(&self) -> Option<u64> {
        (self.generation != 0).then_some(self.generation)
    }

    #[inline]
    pub fn is_allocated(&self) -> bool {
        self.generation != 0 && self.allocated
    }

    #[inline]
    pub fn set_allocated(&mut self, allocated: bool) {
        debug_assert!(self.generation != 0);
        self.allocated = allocated;
    }

    #[inline]
    pub fn install(&mut self, generation: u64, charge: HeapCharge) {
        assert!(generation != 0, "BssChargeSlot generation must be non-zero");
        assert!(self.generation == 0, "BssChargeSlot overwrite of live slot");
        self.charge.write(charge);
        self.allocated = false;
        self.generation = generation;
    }

    #[inline]
    pub fn charge_ref(&self) -> Option<&HeapCharge> {
        if self.generation != 0 {
            // SAFETY: `charge` is initialized iff `self.generation != 0`.
            Some(unsafe { self.charge.assume_init_ref() })
        } else {
            None
        }
    }

    #[inline]
    pub fn take(&mut self) -> Option<HeapCharge> {
        if self.generation == 0 {
            return None;
        }
        self.generation = 0;
        self.allocated = false;
        // SAFETY: `charge` was initialized when `generation` was set non-zero;
        // clearing `generation` first guarantees it is read at most once.
        Some(unsafe { self.charge.assume_init_read() })
    }
}

impl Drop for BssChargeSlot {
    fn drop(&mut self) {
        let _ = self.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_owner_cannot_exhaust_the_shared_pool_across_classes() {
        let _guard = TEST_LEDGER_LOCK.lock();
        publish();
        let before = snapshot();
        {
            let holder = HeapOwner::try_new().unwrap();
            let victim = HeapOwner::try_new().unwrap();
            // Original audit's first 1 MiB read is refused before allocation.
            assert!(matches!(
                try_reserve_owned(HeapClass::BlockingIo, 1024 * 1024, Some(holder.clone())),
                Err(HeapAdmissionError::OwnerLimit)
            ));
            let read = try_reserve_owned(
                HeapClass::BlockingIo,
                OWNER_BLOCKING_IO_BYTES,
                Some(holder.clone()),
            )
            .unwrap();
            let pipes = try_reserve_owned(
                HeapClass::Pipe,
                OWNER_NON_EXEC_BYTES - OWNER_BLOCKING_IO_BYTES,
                Some(holder.clone()),
            )
            .unwrap()
            .commit()
            .unwrap();
            assert_eq!(holder.snapshot().used_bytes, OWNER_NON_EXEC_BYTES);
            let exhausted = snapshot();
            for class in HeapClass::ALL {
                let bytes = if class == HeapClass::Exec {
                    crate::heap_budget::EXEC_TRANSACTION_PEAK_BYTES
                } else {
                    128
                };
                assert!(matches!(
                    try_reserve_owned(class, bytes, Some(holder.clone())),
                    Err(HeapAdmissionError::OwnerLimit)
                ));
            }
            assert_eq!(
                snapshot(),
                exhausted,
                "owner rejection must not charge the global pool"
            );
            let process =
                try_reserve_owned(HeapClass::CoreProcess, 128, Some(victim.clone())).unwrap();
            let open = try_reserve_owned(HeapClass::Vfs, 4096, Some(victim.clone())).unwrap();
            let pipe = try_reserve_owned(HeapClass::Pipe, 8192, Some(victim.clone())).unwrap();
            drop((read, pipes, process, open, pipe));
            assert_eq!(holder.snapshot().used_bytes, 0);
            assert_eq!(victim.snapshot().used_bytes, 0);
        }
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn complete_exec_transaction_fits_without_consuming_other_owners_headroom() {
        let _guard = TEST_LEDGER_LOCK.lock();
        publish();
        let before = snapshot();
        {
            let holder = HeapOwner::try_new().unwrap();
            let victim = HeapOwner::try_new().unwrap();
            let retained =
                try_reserve_owned(HeapClass::Pipe, 128 * 1024, Some(holder.clone())).unwrap();
            let exec = try_reserve_owned(
                HeapClass::Exec,
                crate::heap_budget::EXEC_TRANSACTION_PEAK_BYTES,
                Some(holder.clone()),
            )
            .unwrap();
            assert_eq!(holder.snapshot().used_bytes, OWNER_HEAP_BYTES);
            assert!(matches!(
                try_reserve_owned(HeapClass::BlockingIo, 1, Some(holder.clone())),
                Err(HeapAdmissionError::OwnerLimit)
            ));
            let process =
                try_reserve_owned(HeapClass::CoreProcess, 128, Some(victim.clone())).unwrap();
            let open = try_reserve_owned(HeapClass::Vfs, 4096, Some(victim.clone())).unwrap();
            drop((retained, exec, process, open));
            assert_eq!(holder.snapshot().used_bytes, 0);
            assert_eq!(holder.non_exec.snapshot().used_bytes, 0);
            assert_eq!(victim.snapshot().used_bytes, 0);
        }
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn an_owner_cannot_monopolize_the_process_class() {
        let _guard = TEST_LEDGER_LOCK.lock();
        publish();
        let before = snapshot();
        {
            let holder = HeapOwner::try_new().unwrap();
            let victim = HeapOwner::try_new().unwrap();
            let limit = HeapClass::CoreProcess.limit_bytes() / 4 * 3;
            let held =
                try_reserve_owned(HeapClass::CoreProcess, limit, Some(holder.clone())).unwrap();
            assert!(matches!(
                try_reserve_owned(HeapClass::CoreProcess, 1, Some(holder.clone())),
                Err(HeapAdmissionError::OwnerClassLimit)
            ));
            let other =
                try_reserve_owned(HeapClass::CoreProcess, 128, Some(victim.clone())).unwrap();
            drop((held, other));
            assert_eq!(holder.snapshot().used_bytes, 0);
        }
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn owner_resize_growth_failure_and_final_drop_balance() {
        let _guard = TEST_LEDGER_LOCK.lock();
        publish();
        let before = snapshot();
        {
            let owner = HeapOwner::try_new().unwrap();
            let mut reservation = try_reserve_owned(
                HeapClass::BlockingIo,
                OWNER_BLOCKING_IO_BYTES,
                Some(owner.clone()),
            )
            .unwrap();
            let live = snapshot();
            assert_eq!(
                reservation.resize(OWNER_BLOCKING_IO_BYTES + 1),
                Err(HeapAdmissionError::BlockingIoOwnerLimit)
            );
            assert_eq!(owner.snapshot().used_bytes, OWNER_BLOCKING_IO_BYTES);
            assert_eq!(snapshot(), live);
            reservation.resize(4096).unwrap();
            let mut charge = reservation.commit().unwrap();
            let growth = charge.try_reserve_more(2048).unwrap();
            charge.absorb(growth).unwrap();
            assert_eq!(owner.snapshot().used_bytes, 6144);
            charge.release_after_deallocation(1024).unwrap();
            assert_eq!(owner.snapshot().used_bytes, 5120);
            let weak = Arc::downgrade(&owner);
            drop(owner);
            assert!(
                weak.upgrade().is_some(),
                "a retained object pins its exited owner"
            );
            drop(charge);
            assert!(weak.upgrade().is_none());
        }
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn class_failure_rolls_back_owner_and_cross_owner_absorb_is_rejected() {
        let _guard = TEST_LEDGER_LOCK.lock();
        publish();
        let before = snapshot();
        {
            let a = HeapOwner::try_new().unwrap();
            let b = HeapOwner::try_new().unwrap();
            let full_class =
                try_reserve_owned(HeapClass::Futex, HeapClass::Futex.limit_bytes(), None).unwrap();
            assert!(matches!(
                try_reserve_owned(HeapClass::Futex, 1, Some(a.clone())),
                Err(HeapAdmissionError::ClassLimit)
            ));
            drop(full_class);
            assert_eq!(a.snapshot().used_bytes, 0);
            let mut charge = try_reserve_owned(HeapClass::Pipe, 256, Some(a.clone()))
                .unwrap()
                .commit()
                .unwrap();
            let other = try_reserve_owned(HeapClass::Pipe, 128, Some(b.clone())).unwrap();
            assert_eq!(charge.absorb(other), Err(HeapAdmissionError::CorruptState));
            assert_eq!(b.snapshot().used_bytes, 0);
            assert_eq!(a.snapshot().used_bytes, 256);
        }
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn admitted_reservations_round_trip_without_drift() {
        let _guard = super::TEST_LEDGER_LOCK.lock();
        super::publish();
        super::run_heap_admission_self_test();
    }

    #[test]
    fn heap_scale_formula_and_runtime_budget_invariants() {
        use crate::memory::{compute_heap_scale_for_ram, MAX_HEAP_SCALE};

        // Verify RAM -> scale mapping from 64 MiB through 64 GiB.
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(compute_heap_scale_for_ram(64 * MIB), 1);
        assert_eq!(compute_heap_scale_for_ram(195 * MIB), 1);
        assert_eq!(compute_heap_scale_for_ram(445 * MIB), 3);
        assert_eq!(compute_heap_scale_for_ram(950 * MIB), 7);
        assert_eq!(compute_heap_scale_for_ram(1983 * MIB), 15);
        assert_eq!(compute_heap_scale_for_ram(4031 * MIB), 31);
        assert_eq!(compute_heap_scale_for_ram(16 * GIB), MAX_HEAP_SCALE);
        assert_eq!(compute_heap_scale_for_ram(64 * GIB), MAX_HEAP_SCALE);

        // Verify runtime admission scaling under serialized ledger lock, then
        // restore 1x baseline so sibling host tests observe unchanged defaults.
        let _guard = super::TEST_LEDGER_LOCK.lock();
        let restore_scale = super::admission_scale();
        super::configure_for_scale(16);
        super::publish();

        let admitted_16x = super::runtime_admitted_heap_bytes();
        assert_eq!(
            admitted_16x,
            16 * HEAP_SIZE_BYTES
                - EMERGENCY_HEAP_SIZE_BYTES
                - NORMAL_UNADMITTED_RESERVE_BYTES
                - REGISTERED_FIXED_RESERVE_BYTES
                - (crate::heap_budget::page_cache_meta_bytes_for_scale(16)
                    - crate::heap_budget::PAGE_CACHE_META_HARD_BYTES)
                - (crate::heap_budget::audit_ring_bytes_for_scale(16)
                    - crate::heap_budget::AUDIT_RING_HARD_BYTES)
        );
        // Futex scales up to FUTEX_MAX_RUNTIME_SCALE (24x = 3 MiB); at 16x it is 16x.
        assert_eq!(
            HeapClass::Futex.runtime_limit_bytes(),
            HeapClass::Futex.limit_bytes() * 16usize.min(super::FUTEX_MAX_RUNTIME_SCALE)
        );
        assert_eq!(
            HeapClass::CoreProcess.runtime_limit_bytes(),
            HeapClass::CoreProcess.limit_bytes() * 16
        );
        // Per-principal snapshot reports the 1x baseline while runtime
        // `HeapOwner::reserve` scales `non_exec`, `blocking_io`, & ordinary class
        // ceilings with RAM (mirroring `heap_uid.rs`).
        let owner = HeapOwner::try_new_for_uid(49999).expect("scaled owner");
        assert_eq!(owner.snapshot().limit_bytes, OWNER_HEAP_BYTES);
        assert_eq!(owner.uid_snapshot().unwrap().limit_bytes, UID_HEAP_BYTES);
        let scaled_owner_bio = super::runtime_owner_blocking_io_bytes();
        assert!(scaled_owner_bio >= 1024 * 1024);
        let bio_ok = try_reserve_owned(HeapClass::BlockingIo, 1024 * 1024, Some(owner.clone()))
            .expect("1 MiB BlockingIo must succeed at 16x scale");
        drop(bio_ok);
        assert!(matches!(
            try_reserve_owned(
                HeapClass::BlockingIo,
                scaled_owner_bio + 1,
                Some(owner.clone()),
            ),
            Err(HeapAdmissionError::BlockingIoOwnerLimit)
        ));
        let scaled_owner_non_exec = super::runtime_owner_non_exec_bytes();
        assert!(matches!(
            try_reserve_owned(
                HeapClass::CoreProcess,
                scaled_owner_non_exec + 1,
                Some(owner.clone()),
            ),
            Err(HeapAdmissionError::OwnerLimit)
        ));
        // `current_owner_non_exec_remaining()` must reflect the runtime-scaled
        // ceiling rather than the stale 1x 512 KiB baseline.
        set_current_owner(Some(owner.clone()));
        assert_eq!(
            current_owner_non_exec_remaining(),
            Some(scaled_owner_non_exec)
        );
        set_current_owner(None);
        drop(owner);

        // Unowned/aggregate class reservations scale cleanly past the 1x class limit.
        let big = try_reserve_owned(HeapClass::Vfs, 2 * 1024 * 1024, None)
            .expect("2 MiB VFS reservation must fit under 16x scale");
        drop(big);

        // Run exhaustive boundary self-test at 16x scale!
        super::run_heap_admission_boundary_self_test();

        super::configure_for_scale(restore_scale);
    }

    #[test]
    fn scaled_owner_allows_multithreaded_core_process_above_1x_cap() {
        let _guard = super::TEST_LEDGER_LOCK.lock();
        let restore_scale = super::admission_scale();
        super::configure_for_scale(8);
        super::publish();

        let owner = HeapOwner::try_new_for_uid(49998).expect("scaled owner");
        // Multi-threaded workloads (e.g. Firefox Stylo/Rayon pools) exceed the
        // 1x 512 KiB per-owner non-exec cap on multi-GiB systems.
        let above_1x = OWNER_NON_EXEC_BYTES + 256 * 1024;
        let reservation = try_reserve_owned(HeapClass::CoreProcess, above_1x, Some(owner.clone()))
            .expect("CoreProcess reservation above 1x cap must succeed at 8x scale");
        assert_eq!(owner.snapshot().used_bytes, above_1x);
        drop(reservation);
        assert_eq!(owner.snapshot().used_bytes, 0);

        // BlockingIo scales with RAM at 8x (1 MiB) and still enforces its runtime ceiling.
        let bio_limit = super::runtime_owner_blocking_io_bytes();
        assert_eq!(bio_limit, OWNER_BLOCKING_IO_BYTES * 8);
        let full_io = try_reserve_owned(HeapClass::BlockingIo, bio_limit, Some(owner.clone()))
            .expect("1 MiB BlockingIo fits at 8x scale");
        drop(full_io);
        assert!(matches!(
            try_reserve_owned(HeapClass::BlockingIo, bio_limit + 1, Some(owner.clone())),
            Err(HeapAdmissionError::BlockingIoOwnerLimit)
        ));

        drop(owner);
        super::configure_for_scale(restore_scale);
    }

    /// Regression test for #455 (`mm-alloc-cache-11`): `GLOBAL_STATE` and every
    /// `CLASS_STATES` slot occupy disjoint 64-byte cache lines, and `try_commit`
    /// commits fixed-size charges in a single CAS pair with exact rollback/drop.
    #[test]
    fn ledger_state_cells_are_cache_line_isolated_and_try_commit_round_trips() {
        let global_addr = (&super::GLOBAL_STATE as *const super::CachePaddedState) as usize;
        assert_eq!(global_addr % 64, 0);
        for i in 0..super::HEAP_CLASS_COUNT {
            let addr_i = (&super::CLASS_STATES[i] as *const super::CachePaddedState) as usize;
            assert_eq!(addr_i % 64, 0);
            assert_ne!(addr_i / 64, global_addr / 64);
            for j in (i + 1)..super::HEAP_CLASS_COUNT {
                let addr_j = (&super::CLASS_STATES[j] as *const super::CachePaddedState) as usize;
                assert_ne!(addr_i / 64, addr_j / 64);
            }
        }

        let _guard = super::TEST_LEDGER_LOCK.lock();
        super::publish();
        let before_global = super::snapshot();
        let before_class = super::class_snapshot(HeapClass::SocketObject);

        let charge =
            super::try_commit_owned(HeapClass::SocketObject, 256, None).expect("try_commit_owned");
        let mid_global = super::snapshot();
        let mid_class = super::class_snapshot(HeapClass::SocketObject);
        assert_eq!(mid_global.reserved_bytes, before_global.reserved_bytes);
        assert_eq!(mid_class.reserved_bytes, before_class.reserved_bytes);
        assert_eq!(
            mid_global.committed_bytes,
            before_global.committed_bytes + 256
        );
        assert_eq!(
            mid_class.committed_bytes,
            before_class.committed_bytes + 256
        );

        drop(charge);
        assert_eq!(
            super::snapshot().committed_bytes,
            before_global.committed_bytes
        );
        assert_eq!(
            super::class_snapshot(HeapClass::SocketObject).committed_bytes,
            before_class.committed_bytes
        );
    }
}

#[cfg(test)]
#[path = "heap_owner_tests.rs"]
mod owner_tests;
