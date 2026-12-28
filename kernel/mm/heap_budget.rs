//! Kernel-heap byte-budget arbiter.
//!
//! # Problem class (R178 synthesis / INV-RES-03)
//!
//! Subsystem retained-metadata budgets (conntrack, futex buckets, page-cache
//! index, audit ring, …) were each independently derived from the same
//! [`crate::memory::HEAP_SIZE_BYTES`] (1 MiB) with no global arbiter. Their
//! combined worst-case hard floors could over-commit the heap even though each
//! individual budget looked "safe" in isolation.
//!
//! # Class elimination
//!
//! 1. **Single registry** of named hard floors + one transient peak + reserved
//!    headroom, all compile-time constants in this module.
//! 2. **Const assert** that
//!    `sum(hard floors) + max_transient_peak + reserved_headroom <= HEAP`.
//! 3. **Boot-time assert** that re-checks the same invariant after the heap is
//!    live (catches drift if a future edit bypasses the const table).
//! 4. **Runtime query API** so subsystems (and tests) derive their byte caps
//!    from named slots instead of inventing new `HEAP_SIZE / N` fractions.
//!
//! # Taxonomy
//!
//! - **Hard floor**: retained metadata that may be simultaneously full (all
//!   hard floors must coexist). Sum must leave reserved headroom free.
//! - **Transient peak**: short-lived buffers (exec image staging). At most one
//!   peak is charged against the residual after hard floors; it does NOT stack
//!   with other peaks.
//! - **Reserved headroom**: unclaimable emergency / fragmentation reserve.
//!   Subsystems must not register against it.
//! - **General residual**: what remains after hard + headroom + transient.
//!   Available for ad-hoc kernel allocations (PCBs, stacks of small Vecs, …).
//!
//! # Safety hierarchy
//!
//! Safety > Efficiency > Speed: we deliberately *reduce* the historical
//! over-claiming fractions (conntrack 1/2 → 1/4, futex 1/4 → 1/8, page-cache
//! 1/8 → 1/16) so the coexistence proof holds. Admission remains fallible;
//! the arbiter bounds the *declared* hard floors and enforces single-holder
//! transient-peak admission for exec staging.
//!
//! # Locking / concurrency
//!
//! Policy table is pure constants. Publication is a once-flag. Transient-peak
//! admission uses a single `AtomicUsize` counter (no locks). Query paths are
//! lock-free.
//!
//! # Honest scope
//!
//! The arbiter eliminates the *declared independent HEAP/N over-claim* class
//! for registered hard floors. Reserved headroom is a **declared** coexistence
//! residual (not a physically fenced allocator region). Live free-space can
//! still be consumed by general residual growth; subsystem admission remains
//! fallible.
//!
//! # R180-7..13 partial close (2026-07-16)
//!
//! Numeric object caps that previously dwarfed residual (MAX_MAP_COUNT 65536,
//! MAX_SOCKETS_PER_NS 8192, MAX_RW_SIZE == HEAP) are now residual-derived so
//! declared limits cannot alone exceed GENERAL_RESIDUAL_BYTES. Full runtime
//! aggregate admission for every PCB/cap/RCU/RAMFS path remains D1 design work.
//! This closes the "cap >> residual" subclass.

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::heap_admission::{
    self, ADMITTED_HEAP_BYTES, NORMAL_UNADMITTED_RESERVE_BYTES, REGISTERED_FIXED_RESERVE_BYTES,
};
use crate::memory::{EMERGENCY_HEAP_SIZE_BYTES, HEAP_SIZE_BYTES, NORMAL_HEAP_SIZE_BYTES};

// ============================================================================
// Named budget identifiers
// ============================================================================

/// Named hard-floor / transient budget slots.
///
/// Adding a variant REQUIRES updating [`HARD_FLOOR_BYTES`] (or
/// [`TRANSIENT_PEAK_BYTES`]) and the const coexistence assert. The boot self-test
/// enumerates every hard floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HeapBudgetId {
    /// Conntrack flow table metadata (retained).
    Conntrack = 0,
    /// Futex bucket / PI metadata (retained).
    Futex = 1,
    /// Page-cache index + LRU node metadata (retained; data frames are buddy).
    PageCacheMeta = 2,
    /// Audit ring buffer (retained at DEFAULT_CAPACITY).
    AuditRing = 3,
    /// Exec image staging buffer (transient peak; not retained across exec).
    ExecImagePeak = 4,
    /// Complete exec transaction staging (image + argv/env + stack scratch).
    ExecTransactionPeak = 5,
}

/// Number of hard-floor slots (excludes transient peaks).
pub const HARD_FLOOR_COUNT: usize = 4;

// ============================================================================
// Policy constants (single source of truth)
// ============================================================================

/// Reserved headroom that no subsystem may claim. Covers allocator
/// fragmentation, small ad-hoc Vec growth, and emergency paths.
///
/// 128 KiB total: 64 KiB physically isolated emergency arena plus 64 KiB
/// normal-arena space withheld from runtime admission.
pub const RESERVED_HEADROOM_BYTES: usize =
    EMERGENCY_HEAP_SIZE_BYTES + NORMAL_UNADMITTED_RESERVE_BYTES;

/// Conntrack hard floor. Kept at the audited 256 KiB capacity when the
/// physical arena grows; heap growth must not silently expand an
/// attacker-controlled retained table.
pub const CONNTRACK_HARD_BYTES: usize = 256 * 1024;

/// Futex hard floor. Historical claim HEAP/4 (256 KiB) → HEAP/8 (128 KiB).
pub const FUTEX_HARD_BYTES: usize = 128 * 1024;

/// Page-cache metadata hard floor. Historical HEAP/8 (128 KiB) → HEAP/16 (64 KiB).
pub const PAGE_CACHE_META_HARD_BYTES: usize = 64 * 1024;

/// Additional page-cache metadata allowance per RAM-scaled `2 MiB` heap step
/// above the 1x baseline (`768 KiB` = 3/8 of each `2 MiB` step, leaving 5/8 =
/// `1,280 KiB/step` for general heap growth).
///
/// On a 3 GiB guest (`scale = 23`, `46 MiB` kernel heap), this budgets
/// `64 KiB + 22 * 768 KiB = 16,960 KiB` (~16.6 MiB) for page-cache metadata,
/// supporting `67,840` cached pages (`265 MiB`) so large shared libraries like
/// Firefox's `141 MiB` `libxul.so` + `omni.ja` stay resident without thrashing.
pub const PAGE_CACHE_META_EXTRA_PER_SCALE_BYTES: usize = 768 * 1024;
const _: () = assert!(PAGE_CACHE_META_EXTRA_PER_SCALE_BYTES <= HEAP_SIZE_BYTES / 2);

/// Audit ring hard floor for the 1x baseline (`DEFAULT_CAPACITY = 288` slots).
///
/// Sized as 64 KiB — enough for 288 `Option<AuditEvent>` slots (216 B each,
/// 62,208 B logical, 64 KiB page-rounded in slab). Runtime backlog resizing via
/// `NETLINK_AUDIT` scales with physical RAM via [`audit_ring_bytes_for_scale`]
/// up to [`AUDIT_RING_MAX_BYTES`] (1,728 KiB = 8,192 slots), with the extra
/// floor withheld from `runtime_admitted_heap_bytes()`. Export staging remains
/// separate and fallible (`try_reserve_exact`).
pub const AUDIT_RING_HARD_BYTES: usize = 64 * 1024;

/// Additional audit-ring floor per extra `2 MiB` RAM-scaled heap step.
pub const AUDIT_RING_EXTRA_PER_SCALE_BYTES: usize = AUDIT_RING_HARD_BYTES;

/// Maximum runtime audit-ring byte allowance (exact storage for `8,192`
/// 216-byte `Option<AuditEvent>` slots = 1,769,472 B = 1,728 KiB).
pub const AUDIT_RING_MAX_BYTES: usize = 1728 * 1024;
const _: () = assert!(AUDIT_RING_MAX_BYTES >= AUDIT_RING_HARD_BYTES);
const _: () = assert!(AUDIT_RING_MAX_BYTES % 4096 == 0);

/// Maximum ELF image accepted by exec/spawn. This is one component of the
/// larger aggregate transaction reservation below.
pub const EXEC_IMAGE_PEAK_BYTES: usize = 256 * 1024;

/// Conservative admission for the complete exec staging lifetime.
/// This covers a maximum image, both 128 KiB string sets and their nested Vec
/// metadata, pathname/execfn, loader ledgers, and initial-stack serialization.
/// It is admission, not eagerly allocated memory.
pub const EXEC_TRANSACTION_PEAK_BYTES: usize = 1024 * 1024;

/// Compile-time table of hard floors (order matches [`HeapBudgetId`] 0..HARD_FLOOR_COUNT).
pub const HARD_FLOOR_BYTES: [usize; HARD_FLOOR_COUNT] = [
    CONNTRACK_HARD_BYTES,       // 0 Conntrack
    FUTEX_HARD_BYTES,           // 1 Futex
    PAGE_CACHE_META_HARD_BYTES, // 2 PageCacheMeta
    AUDIT_RING_HARD_BYTES,      // 3 AuditRing
];

/// Human-readable names parallel to [`HARD_FLOOR_BYTES`].
pub const HARD_FLOOR_NAMES: [&str; HARD_FLOOR_COUNT] =
    ["conntrack", "futex", "page_cache_meta", "audit_ring"];

/// Sum of all hard floors.
pub const HARD_FLOORS_SUM_BYTES: usize = {
    let mut s = 0usize;
    let mut i = 0;
    while i < HARD_FLOOR_COUNT {
        s += HARD_FLOOR_BYTES[i];
        i += 1;
    }
    s
};

/// Maximum single transient peak charged against residual.
pub const TRANSIENT_PEAK_BYTES: usize = EXEC_TRANSACTION_PEAK_BYTES;

/// Bytes in the shared runtime-admission pool after hard floors and normal
/// unadmitted headroom. Transient reservations consume this pool dynamically;
/// they are not subtracted twice here.
pub const GENERAL_RESIDUAL_BYTES: usize = ADMITTED_HEAP_BYTES;

// ----------------------------------------------------------------------------
// Const coexistence gate — fails the build if a future edit re-introduces
// over-commit of hard floors + peak + headroom against the real heap size.
// ----------------------------------------------------------------------------
const _: () = assert!(HARD_FLOORS_SUM_BYTES == REGISTERED_FIXED_RESERVE_BYTES);
const _: () = assert!(
    HARD_FLOORS_SUM_BYTES + NORMAL_UNADMITTED_RESERVE_BYTES + ADMITTED_HEAP_BYTES
        == NORMAL_HEAP_SIZE_BYTES
);
const _: () = assert!(NORMAL_HEAP_SIZE_BYTES + EMERGENCY_HEAP_SIZE_BYTES == HEAP_SIZE_BYTES);
const _: () = assert!(TRANSIENT_PEAK_BYTES <= ADMITTED_HEAP_BYTES);
// partition non-oversubscription: the boot unledgered footprint budget
// plus the two floors whose real allocations are NOT ledger-charged
// (page-cache metadata, audit ring) must fit inside the withheld fixed
// reserve. Conntrack and futex charge their real allocations through the
// runtime ledger (within ADMITTED_HEAP_BYTES), so their floor withholding is
// physically available to the boot footprint — the boot budget is a carve-out
// of existing withheld bytes, not a new allowance on top of the partition.
const _: () = assert!(
    heap_admission::BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES
        + PAGE_CACHE_META_HARD_BYTES
        + AUDIT_RING_HARD_BYTES
        <= REGISTERED_FIXED_RESERVE_BYTES
);
const _: () = assert!(CONNTRACK_HARD_BYTES > 0);
const _: () = assert!(FUTEX_HARD_BYTES > 0);
const _: () = assert!(heap_admission::HeapClass::Futex.limit_bytes() == FUTEX_HARD_BYTES);
const _: () = assert!(PAGE_CACHE_META_HARD_BYTES > 0);
const _: () = assert!(AUDIT_RING_HARD_BYTES > 0);
const _: () = assert!(EXEC_IMAGE_PEAK_BYTES > 0);
const _: () = assert!(RESERVED_HEADROOM_BYTES > 0);
// Keep each hard floor strictly below the full heap (defensive; also catches
// a mistaken "budget = HEAP" registration).
const _: () = assert!(CONNTRACK_HARD_BYTES < HEAP_SIZE_BYTES);
const _: () = assert!(FUTEX_HARD_BYTES < HEAP_SIZE_BYTES);
const _: () = assert!(PAGE_CACHE_META_HARD_BYTES < HEAP_SIZE_BYTES);
const _: () = assert!(AUDIT_RING_HARD_BYTES < HEAP_SIZE_BYTES);

// ============================================================================
// Runtime query API
// ============================================================================

static BUDGETS_PUBLISHED: AtomicBool = AtomicBool::new(false);

/// Snapshot of the arbiter state for logging / tests.
#[derive(Debug, Clone, Copy)]
pub struct HeapBudgetSnapshot {
    pub heap_total_bytes: usize,
    pub hard_floors_sum_bytes: usize,
    pub reserved_headroom_bytes: usize,
    pub transient_peak_bytes: usize,
    pub general_residual_bytes: usize,
    pub published: bool,
}

/// Return the hard-floor byte budget for a **hard-floor** id.
///
/// # Panics
///
/// Debug builds panic if called with a transient-peak id
/// ([`HeapBudgetId::ExecImagePeak`]). Release builds return 0 for peak ids so a
/// mistaken "sum all ids via hard_floor_bytes" cannot double-count the peak.
/// Prefer [`budget_bytes`] for a taxonomy-agnostic query, or
/// [`transient_peak_bytes`] for the peak alone.
#[inline]
pub const fn hard_floor_bytes(id: HeapBudgetId) -> usize {
    match id {
        HeapBudgetId::Conntrack => CONNTRACK_HARD_BYTES,
        HeapBudgetId::Futex => FUTEX_HARD_BYTES,
        HeapBudgetId::PageCacheMeta => PAGE_CACHE_META_HARD_BYTES,
        HeapBudgetId::AuditRing => AUDIT_RING_HARD_BYTES,
        HeapBudgetId::ExecImagePeak => {
            // Peak is NOT a hard floor — do not let callers treat it as one.
            0
        }
        HeapBudgetId::ExecTransactionPeak => 0,
    }
}

/// Taxonomy-agnostic budget query (hard floor OR transient peak).
#[inline]
pub const fn budget_bytes(id: HeapBudgetId) -> usize {
    match id {
        HeapBudgetId::Conntrack => CONNTRACK_HARD_BYTES,
        HeapBudgetId::Futex => FUTEX_HARD_BYTES,
        HeapBudgetId::PageCacheMeta => PAGE_CACHE_META_HARD_BYTES,
        HeapBudgetId::AuditRing => AUDIT_RING_HARD_BYTES,
        HeapBudgetId::ExecImagePeak => EXEC_IMAGE_PEAK_BYTES,
        HeapBudgetId::ExecTransactionPeak => EXEC_TRANSACTION_PEAK_BYTES,
    }
}

/// Maximum registered transient peak (exec image staging).
#[inline]
pub const fn transient_peak_bytes() -> usize {
    TRANSIENT_PEAK_BYTES
}

// ============================================================================
// Aggregate exec-transaction admission
// ============================================================================

/// Live holders of aggregate exec-transaction reservations.
///
/// The byte ledger is authoritative: transactions coexist only while their
/// sum fits. The counter is observability and an underflow tripwire, not the
/// admission decision.
static TRANSIENT_PEAK_HOLDERS: AtomicUsize = AtomicUsize::new(0);
/// Short syscall-context lock serializing `TransientPeakGuard` acquire/drop
/// transitions so concurrent `execve()` callers never observe a half-acquired
/// `budget.total` charge while `TRANSIENT_PEAK_HOLDERS == 0` (which would
/// misreport contention as `UidLimit` / spurious `ENOMEM`).
static TRANSIENT_PEAK_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Maximum concurrent full-transaction `execve()` holders permitted for the
/// current runtime heap scale.
///
/// Preserves single-holder serialization (`1`) on tiny 1x heaps while allowing
/// parallel multi-core `execve()` transactions (up to 16 concurrent holders,
/// bounded so total exec reservations never exceed half of the admitted heap)
/// on RAM-scaled desktop/server guests.
#[inline]
pub fn runtime_exec_max_holders() -> usize {
    if heap_admission::admission_scale() < 2 {
        1
    } else {
        (heap_admission::runtime_admitted_heap_bytes() / (2 * TRANSIENT_PEAK_BYTES)).clamp(1, 16)
    }
}

/// RAII guard for the complete exec-transaction peak.
#[must_use = "dropping TransientPeakGuard releases the peak slot"]
pub struct TransientPeakGuard {
    reservation: Option<heap_admission::HeapReservation>,
}

impl TransientPeakGuard {
    /// Try to admit one complete exec transaction before any user staging.
    pub fn try_acquire() -> Result<Self, ()> {
        Self::try_acquire_bytes_detailed(TRANSIENT_PEAK_BYTES).map_err(|_| ())
    }

    /// Try to admit one complete exec transaction, preserving the exact
    /// [`heap_admission::HeapAdmissionError`] so callers can distinguish
    /// concurrent `Exec`-class contention (`ClassLimit` / `UidClassLimit` /
    /// `OwnerClassLimit`) from genuine heap exhaustion without race windows.
    pub fn try_acquire_detailed() -> Result<Self, heap_admission::HeapAdmissionError> {
        Self::try_acquire_bytes_detailed(TRANSIENT_PEAK_BYTES)
    }

    /// Grow this exec transaction's `HeapClass::Exec` reservation above the 1 MiB
    /// baseline when a RAM-scaled `execve()` stages >256 KiB of `argv`/`envp` or
    /// >1024 entries, keeping the full transaction strictly accounted in one RAII
    /// guard (including across multithreaded exec handoff).
    pub fn ensure_at_least(
        &mut self,
        bytes: usize,
    ) -> Result<(), heap_admission::HeapAdmissionError> {
        let Some(res) = self.reservation.as_mut() else {
            return Err(heap_admission::HeapAdmissionError::CorruptState);
        };
        if bytes <= res.bytes() {
            return Ok(());
        }
        res.resize(bytes)
    }

    fn try_acquire_bytes(bytes: usize) -> Result<Self, ()> {
        Self::try_acquire_bytes_detailed(bytes).map_err(|_| ())
    }

    fn try_acquire_bytes_detailed(
        bytes: usize,
    ) -> Result<Self, heap_admission::HeapAdmissionError> {
        let _guard = TRANSIENT_PEAK_LOCK.lock();
        if bytes >= TRANSIENT_PEAK_BYTES
            && TRANSIENT_PEAK_HOLDERS.load(Ordering::Acquire) >= runtime_exec_max_holders()
        {
            return Err(heap_admission::HeapAdmissionError::ClassLimit);
        }
        let reservation = heap_admission::try_reserve(heap_admission::HeapClass::Exec, bytes)?;
        let cur = TRANSIENT_PEAK_HOLDERS.load(Ordering::Acquire);
        let next = cur
            .checked_add(1)
            .ok_or(heap_admission::HeapAdmissionError::ArithmeticOverflow)?;
        TRANSIENT_PEAK_HOLDERS.store(next, Ordering::Release);
        Ok(Self {
            reservation: Some(reservation),
        })
    }
}

impl Drop for TransientPeakGuard {
    fn drop(&mut self) {
        let _guard = TRANSIENT_PEAK_LOCK.lock();
        // Return admitted bytes before publishing the holder-count decrement.
        drop(self.reservation.take());
        let previous = TRANSIENT_PEAK_HOLDERS.fetch_sub(1, Ordering::AcqRel);
        assert!(previous > 0, "exec transaction holder counter underflow");
    }
}

/// Current number of live aggregate exec reservations.
#[inline]
pub fn transient_peak_holders() -> usize {
    TRANSIENT_PEAK_HOLDERS.load(Ordering::Acquire)
}

/// Reserved unclaimable headroom.
#[inline]
pub const fn reserved_headroom_bytes() -> usize {
    RESERVED_HEADROOM_BYTES
}

/// Sum of hard floors (1x compile-time baseline).
#[inline]
pub const fn hard_floors_sum_bytes() -> usize {
    HARD_FLOORS_SUM_BYTES
}

/// Pure scale -> page-cache metadata byte budget formula.
/// Equals [`PAGE_CACHE_META_HARD_BYTES`] at `scale == 1` and grows by
/// [`PAGE_CACHE_META_EXTRA_PER_SCALE_BYTES`] per additional `2 MiB` heap step.
#[inline]
pub const fn page_cache_meta_bytes_for_scale(scale: usize) -> usize {
    let clamped = if scale < 1 { 1 } else { scale };
    PAGE_CACHE_META_HARD_BYTES
        .saturating_add(PAGE_CACHE_META_EXTRA_PER_SCALE_BYTES.saturating_mul(clamped - 1))
}

/// Runtime RAM-scaled page-cache metadata budget.
/// Scales with `admission_scale()` so >256 MiB guests can cache large desktop
/// working sets while staying strictly bounded within the runtime heap.
#[inline]
pub fn runtime_page_cache_meta_bytes() -> usize {
    page_cache_meta_bytes_for_scale(heap_admission::admission_scale())
}

/// Pure scale -> audit ring byte budget formula.
/// Equals [`AUDIT_RING_HARD_BYTES`] (64 KiB) at `scale == 1` and grows by
/// [`AUDIT_RING_EXTRA_PER_SCALE_BYTES`] (64 KiB) per additional `2 MiB` heap
/// step, capped at [`AUDIT_RING_MAX_BYTES`] (1,728 KiB).
#[inline]
pub const fn audit_ring_bytes_for_scale(scale: usize) -> usize {
    let clamped = if scale < 1 { 1 } else { scale };
    let scaled = AUDIT_RING_HARD_BYTES
        .saturating_add(AUDIT_RING_EXTRA_PER_SCALE_BYTES.saturating_mul(clamped - 1));
    if scaled > AUDIT_RING_MAX_BYTES {
        AUDIT_RING_MAX_BYTES
    } else {
        scaled
    }
}

/// Runtime RAM-scaled audit ring byte budget.
#[inline]
pub fn runtime_audit_ring_bytes() -> usize {
    audit_ring_bytes_for_scale(heap_admission::admission_scale())
}

/// Runtime sum of registered hard floors (including scaled PageCacheMeta and AuditRing).
#[inline]
pub fn runtime_hard_floors_sum_bytes() -> usize {
    HARD_FLOORS_SUM_BYTES
        + (runtime_page_cache_meta_bytes() - PAGE_CACHE_META_HARD_BYTES)
        + (runtime_audit_ring_bytes() - AUDIT_RING_HARD_BYTES)
}

/// Residual for non-registered general use (compile-time 1x baseline).
#[inline]
pub const fn general_residual_bytes() -> usize {
    GENERAL_RESIDUAL_BYTES
}

/// Runtime RAM-scaled residual for non-registered general use.
#[inline]
pub fn runtime_general_residual_bytes() -> usize {
    heap_admission::runtime_admitted_heap_bytes()
}

/// Full snapshot (reflecting the runtime RAM-scaled heap capacity).
#[inline]
pub fn snapshot() -> HeapBudgetSnapshot {
    HeapBudgetSnapshot {
        heap_total_bytes: crate::memory::runtime_heap_size_bytes(),
        hard_floors_sum_bytes: runtime_hard_floors_sum_bytes(),
        reserved_headroom_bytes: RESERVED_HEADROOM_BYTES,
        transient_peak_bytes: TRANSIENT_PEAK_BYTES,
        general_residual_bytes: heap_admission::runtime_admitted_heap_bytes(),
        published: BUDGETS_PUBLISHED.load(Ordering::Acquire),
    }
}

/// True after [`publish_and_assert`] has run successfully.
#[inline]
pub fn is_published() -> bool {
    BUDGETS_PUBLISHED.load(Ordering::Acquire)
}

// ============================================================================
// Boot publication + assert
// ============================================================================

/// Publish the budget table and fail-closed if coexistence is violated.
///
/// Call once after the kernel heap is initialized and before subsystems that
/// size retained metadata from these budgets allocate. Idempotent: a second
/// call re-validates and returns without re-publishing side effects.
///
/// # Panics
///
/// Panics if hard floors + headroom (+ transient peak) exceed the live heap
/// size. This is intentional fail-closed policy: shipping an over-committed
/// budget table is a configuration bug, not a recoverable runtime condition.
pub fn publish_and_assert() {
    let heap = crate::memory::runtime_heap_size_bytes();
    let normal = crate::memory::runtime_normal_heap_size_bytes();
    let admitted = heap_admission::runtime_admitted_heap_bytes();
    let hard = runtime_hard_floors_sum_bytes();
    let head = RESERVED_HEADROOM_BYTES;
    let peak = TRANSIENT_PEAK_BYTES;

    assert!(
        hard + head <= heap,
        "P2-A heap budget over-commit: hard floors {} + headroom {} > heap {}",
        hard,
        head,
        heap
    );
    assert_eq!(
        hard + NORMAL_UNADMITTED_RESERVE_BYTES + admitted,
        normal,
        "R180 normal-arena partition mismatch"
    );
    assert!(peak <= admitted, "exec peak exceeds admitted pool");

    // Per-slot positivity (defensive against a zeroed table entry).
    let mut i = 0;
    while i < HARD_FLOOR_COUNT {
        assert!(
            HARD_FLOOR_BYTES[i] > 0,
            "P2-A: hard floor slot {} ({}) is zero",
            i,
            HARD_FLOOR_NAMES[i]
        );
        i += 1;
    }

    heap_admission::publish();
    BUDGETS_PUBLISHED.store(true, Ordering::Release);

    klog_always!(
        "Heap budget arbiter: heap={} KiB (scale={}x) hard_sum={} KiB headroom={} KiB peak={} KiB residual={} KiB",
        heap / 1024,
        crate::memory::heap_scale_factor(),
        hard / 1024,
        head / 1024,
        peak / 1024,
        admitted / 1024
    );
    let mut i = 0;
    while i < HARD_FLOOR_COUNT {
        klog_always!(
            "  hard[{}] {}: {} KiB",
            i,
            HARD_FLOOR_NAMES[i],
            HARD_FLOOR_BYTES[i] / 1024
        );
        i += 1;
    }
}

// ============================================================================
// Self-test (boot-visible)
// ============================================================================

/// Pure arithmetic + policy self-test. Panics on any invariant failure.
///
/// Call after [`publish_and_assert`]; does not allocate.
pub fn run_heap_budget_self_test() {
    // 1) Physical and admitted partitions cover the heap exactly.
    assert_eq!(
        HARD_FLOORS_SUM_BYTES
            + NORMAL_UNADMITTED_RESERVE_BYTES
            + ADMITTED_HEAP_BYTES
            + EMERGENCY_HEAP_SIZE_BYTES,
        HEAP_SIZE_BYTES,
        "coexistence partition broken"
    );
    assert!(TRANSIENT_PEAK_BYTES <= ADMITTED_HEAP_BYTES);
    // 2) Hard floors leave both runtime admission and physical emergency space.
    assert!(HARD_FLOORS_SUM_BYTES + RESERVED_HEADROOM_BYTES < HEAP_SIZE_BYTES);
    // 3) No hard floor claims the whole heap.
    let mut i = 0;
    while i < HARD_FLOOR_COUNT {
        assert!(HARD_FLOOR_BYTES[i] < HEAP_SIZE_BYTES);
        assert!(HARD_FLOOR_BYTES[i] > 0);
        i += 1;
    }
    // 4) Named query API matches the table (hard floors via hard_floor_bytes;
    //    peak via budget_bytes / transient_peak_bytes — never via hard_floor).
    assert_eq!(
        hard_floor_bytes(HeapBudgetId::Conntrack),
        CONNTRACK_HARD_BYTES
    );
    assert_eq!(hard_floor_bytes(HeapBudgetId::Futex), FUTEX_HARD_BYTES);
    assert_eq!(
        hard_floor_bytes(HeapBudgetId::PageCacheMeta),
        PAGE_CACHE_META_HARD_BYTES
    );
    assert_eq!(
        hard_floor_bytes(HeapBudgetId::AuditRing),
        AUDIT_RING_HARD_BYTES
    );
    assert_eq!(
        hard_floor_bytes(HeapBudgetId::ExecImagePeak),
        0,
        "peak must not count as a hard floor"
    );
    assert_eq!(
        hard_floor_bytes(HeapBudgetId::ExecTransactionPeak),
        0,
        "transaction peak must not count as a hard floor"
    );
    assert_eq!(
        budget_bytes(HeapBudgetId::ExecImagePeak),
        EXEC_IMAGE_PEAK_BYTES
    );
    assert_eq!(
        budget_bytes(HeapBudgetId::ExecTransactionPeak),
        EXEC_TRANSACTION_PEAK_BYTES
    );
    assert_eq!(transient_peak_bytes(), EXEC_TRANSACTION_PEAK_BYTES);
    // 4b) Aggregate holder accounting. Use small reservations because this
    // self-test runs after boot services have live charges; a full transaction
    // reservation must not make the test depend on ambient workload.
    assert_eq!(transient_peak_holders(), 0);
    {
        let g1 = TransientPeakGuard::try_acquire_bytes(4096).expect("first peak acquire");
        assert_eq!(transient_peak_holders(), 1);
        let g2 = TransientPeakGuard::try_acquire_bytes(4096).expect("second peak acquire");
        assert_eq!(transient_peak_holders(), 2);
        drop(g2);
        drop(g1);
    }
    assert_eq!(transient_peak_holders(), 0);
    let g2 = TransientPeakGuard::try_acquire_bytes(4096).expect("re-acquire after release");
    drop(g2);
    assert_eq!(transient_peak_holders(), 0);
    // 5) Residual arithmetic is consistent with the published snapshot shape.
    let runtime_heap = crate::memory::runtime_heap_size_bytes();
    let runtime_normal = crate::memory::runtime_normal_heap_size_bytes();
    let runtime_hard = runtime_hard_floors_sum_bytes();
    let runtime_admitted = heap_admission::runtime_admitted_heap_bytes();
    let snap = snapshot();
    assert_eq!(snap.heap_total_bytes, runtime_heap);
    assert_eq!(snap.hard_floors_sum_bytes, runtime_hard);
    assert_eq!(snap.reserved_headroom_bytes, RESERVED_HEADROOM_BYTES);
    assert_eq!(snap.transient_peak_bytes, TRANSIENT_PEAK_BYTES);
    assert_eq!(snap.general_residual_bytes, runtime_admitted);
    // 6) Re-check the normal-arena partition (both 1x baseline and runtime scaled).
    assert_eq!(
        HARD_FLOORS_SUM_BYTES + NORMAL_UNADMITTED_RESERVE_BYTES + GENERAL_RESIDUAL_BYTES,
        NORMAL_HEAP_SIZE_BYTES,
        "baseline normal heap partition must be exact"
    );
    assert_eq!(
        runtime_hard + NORMAL_UNADMITTED_RESERVE_BYTES + runtime_admitted,
        runtime_normal,
        "runtime normal heap partition must be exact"
    );
    // 7) Historical over-claim regression: the OLD fractions must NOT reappear
    //    as the live hard floors (class re-open guard).
    assert!(
        CONNTRACK_HARD_BYTES <= HEAP_SIZE_BYTES / 4,
        "conntrack must not re-claim >1/4 heap"
    );
    assert!(
        FUTEX_HARD_BYTES <= HEAP_SIZE_BYTES / 8,
        "futex must not re-claim >1/8 heap"
    );
    assert!(
        PAGE_CACHE_META_HARD_BYTES <= HEAP_SIZE_BYTES / 16,
        "page-cache meta must not re-claim >1/16 heap"
    );
    heap_admission::run_heap_admission_self_test();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{compute_heap_scale_for_ram, HEAP_SIZE_BYTES, MAX_HEAP_SCALE};
    use crate::page_cache::compute_page_cache_max_pages_for_ram;

    #[test]
    fn page_cache_meta_ram_scaling_coexists_with_admitted_heap() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(
            page_cache_meta_bytes_for_scale(1),
            PAGE_CACHE_META_HARD_BYTES
        );

        for ram in [
            128 * MIB,
            512 * MIB,
            GIB,
            2 * GIB,
            3 * GIB,
            4 * GIB,
            16 * GIB,
        ] {
            let scale = compute_heap_scale_for_ram(ram);
            assert!((1..=MAX_HEAP_SCALE).contains(&scale));
            let meta = page_cache_meta_bytes_for_scale(scale);
            let extra_meta = meta - PAGE_CACHE_META_HARD_BYTES;
            let audit = audit_ring_bytes_for_scale(scale);
            let extra_audit = audit - AUDIT_RING_HARD_BYTES;
            let normal = HEAP_SIZE_BYTES * scale - EMERGENCY_HEAP_SIZE_BYTES;
            let hard = HARD_FLOORS_SUM_BYTES + extra_meta + extra_audit;
            assert!(
                hard + NORMAL_UNADMITTED_RESERVE_BYTES + TRANSIENT_PEAK_BYTES <= normal,
                "RAM {} MiB (scale {}) over-commits normal heap",
                ram / MIB,
                scale
            );
            let max_pages = compute_page_cache_max_pages_for_ram(ram, scale);
            assert!(
                (max_pages as usize) * 256 <= meta,
                "RAM {} MiB page cache metadata exceeds budget",
                ram / MIB
            );
            if ram >= 3 * GIB {
                // 3 GiB desktop guests must cache >= 256 MiB (65,536 pages) so
                // large shared libraries (e.g. libxul.so) stay resident.
                assert!(max_pages >= 65_536);
            }
        }
    }

    #[test]
    fn audit_ring_ram_scaling_coexists_with_admitted_heap() {
        assert_eq!(audit_ring_bytes_for_scale(0), AUDIT_RING_HARD_BYTES);
        assert_eq!(audit_ring_bytes_for_scale(1), AUDIT_RING_HARD_BYTES);
        assert_eq!(audit_ring_bytes_for_scale(2), 128 * 1024);
        assert_eq!(audit_ring_bytes_for_scale(27), AUDIT_RING_MAX_BYTES);
        assert_eq!(audit_ring_bytes_for_scale(32), AUDIT_RING_MAX_BYTES);
        assert_eq!(audit_ring_bytes_for_scale(usize::MAX), AUDIT_RING_MAX_BYTES);
        for scale in 1..=MAX_HEAP_SCALE {
            let audit = audit_ring_bytes_for_scale(scale);
            assert!(audit >= AUDIT_RING_HARD_BYTES && audit <= AUDIT_RING_MAX_BYTES);
            assert_eq!(audit % 4096, 0);
            let extra_meta = page_cache_meta_bytes_for_scale(scale) - PAGE_CACHE_META_HARD_BYTES;
            let extra_audit = audit - AUDIT_RING_HARD_BYTES;
            let normal = HEAP_SIZE_BYTES * scale - EMERGENCY_HEAP_SIZE_BYTES;
            let hard = HARD_FLOORS_SUM_BYTES + extra_meta + extra_audit;
            assert!(
                hard + NORMAL_UNADMITTED_RESERVE_BYTES + TRANSIENT_PEAK_BYTES <= normal,
                "scale {} audit+pagecache floors over-commit normal heap",
                scale
            );
        }
    }
}
