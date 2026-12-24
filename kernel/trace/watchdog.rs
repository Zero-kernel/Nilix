//! Hung-Task Watchdog with Per-Task Heartbeats
//!
//! Monitors task activity and fires tracepoints when tasks become unresponsive.
//! Designed for detecting deadlocks, infinite loops, and stuck tasks.
//!
//! # Design
//!
//! - **Registration**: Tasks register a watchdog slot with a timeout. The slot
//!   stores the task ID, timeout, and last-seen timestamp.
//!
//! - **Heartbeats**: Tasks refresh their timestamp via [`heartbeat`] during
//!   context switches or periodic activity. This is a single atomic store.
//!
//! - **Polling**: The [`poll_watchdogs`] function is called from the timer tick
//!   handler. It iterates all active slots, checking if any have exceeded their
//!   timeout. Overdue tasks trigger the `watchdog.hung_task` tracepoint.
//!
//! # IRQ Safety
//!
//! - Registration/unregistration uses a mutex for slot allocation but is
//!   expected to be rare (task creation/exit).
//! - Heartbeats are lock-free (single atomic store).
//! - Polling is lock-free and safe from IRQ context.
//!
//! # One-Shot Firing
//!
//! To avoid flooding logs, each slot has a `tripped` flag that is set when the
//! task exceeds its timeout. The tracepoint only fires on the transition from
//! OK to overdue. When a heartbeat arrives after a trip, the `tripped` flag is
//! cleared and a recovery is counted.

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use spin::Mutex;

use crate::counters::{increment_counter, TraceCounter};
use crate::{ensure_metrics_read_allowed, TraceCategory, TraceError, TraceId, Tracepoint};

// ============================================================================
// Constants
// ============================================================================

/// Maximum number of watchdog slots.
///
/// Limits memory usage and ensures bounded polling time. Increase if more
/// concurrent monitored tasks are expected.
pub const MAX_WATCHDOG_SLOTS: usize = 512;

/// Minimum timeout in milliseconds to prevent misconfiguration.
const MIN_TIMEOUT_MS: u64 = 10;

/// Minimum interval between full watchdog table scans (1 second).
///
/// Hung-task timeouts are multi-second (default 10 s), so scanning all
/// [`MAX_WATCHDOG_SLOTS`] slots on every 1 ms BSP timer tick wastes hard-IRQ
/// time and pulls every task's cache line onto the BSP.
pub const WATCHDOG_POLL_INTERVAL_MS: u64 = 1_000;

/// Maximum ring-only klog warnings emitted per single `poll_watchdogs` scan
/// so a mass hang cannot flood the dmesg ring in one timer IRQ.
const MAX_HANG_LOGS_PER_POLL: usize = 8;

// ============================================================================
// Built-in Tracepoint
// ============================================================================

/// Built-in tracepoint fired when a task exceeds its watchdog timeout.
///
/// Fields:
/// - `task_id`: Process/thread ID of the hung task
/// - `overdue_ms`: How long past the deadline (milliseconds)
/// - `timeout_ms`: Configured timeout
/// - `cpu`: CPU where the task was last seen
pub static TRACE_WATCHDOG_HANG: Tracepoint = Tracepoint::new(
    TraceId::new(0x1000),
    "watchdog.hung_task",
    TraceCategory::Watchdog,
    &["task_id", "overdue_ms", "timeout_ms", "cpu"],
);

// ============================================================================
// Types
// ============================================================================

/// Configuration for registering a watchdog slot.
#[derive(Clone, Copy, Debug)]
pub struct WatchdogConfig {
    /// Task identifier (typically PID or thread ID).
    pub task_id: u64,
    /// Timeout in milliseconds. If no heartbeat arrives within this window,
    /// the task is considered hung.
    pub timeout_ms: u64,
}

/// Opaque handle returned by [`register_watchdog`].
///
/// Used for [`heartbeat`] and [`unregister_watchdog`] calls. The generation
/// field detects stale handles after slot reuse.
#[derive(Clone, Copy, Debug)]
pub struct WatchdogHandle {
    /// Slot index in the watchdog table.
    pub slot: usize,
    /// Generation at registration time (for ABA detection, 64-bit R89-2).
    pub generation: u64,
}

/// Snapshot of a single watchdog slot for diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct WatchdogEvent {
    /// Task identifier.
    pub task_id: u64,
    /// Last heartbeat timestamp (ms since boot).
    pub last_seen_ms: u64,
    /// Configured timeout in milliseconds.
    pub timeout_ms: u64,
    /// How long past deadline (0 if not overdue).
    pub overdue_ms: u64,
    /// CPU where the task was last seen.
    pub cpu: u32,
    /// Slot index.
    pub slot: usize,
    /// Whether currently tripped (waiting for heartbeat).
    pub tripped: bool,
}

/// Errors from watchdog operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogError {
    /// All watchdog slots are in use.
    TableFull,
    /// Timeout is below minimum allowed ([`MIN_TIMEOUT_MS`]).
    InvalidTimeout,
    /// Handle refers to a slot that has been reused or freed.
    StaleHandle,
}

// ============================================================================
// Watchdog Slot
// ============================================================================

/// Single watchdog slot storing task heartbeat and uninterruptible-wait state.
///
/// Cache-line aligned (`#[repr(align(64))]`) so neighbouring tasks updating
/// heartbeats on different CPUs never false-share a cache line.
/// All fields are atomic to allow lock-free heartbeats and polling.
#[repr(align(64))]
#[derive(Debug)]
struct WatchdogSlot {
    /// Task identifier (0 when inactive).
    task_id: AtomicU64,
    /// Timeout in milliseconds.
    timeout_ms: AtomicU64,
    /// Last heartbeat timestamp (ms since boot).
    last_seen_ms: AtomicU64,
    /// Encoded entry timestamp for uninterruptible (`D`) sleep:
    /// `0` = task is runnable or in interruptible sleep (never false-trips),
    /// `ts + 1` = task entered uninterruptible wait at monotonic `ts` ms.
    uninterruptible_since_ms: AtomicU64,
    /// Generation counter for ABA detection (64-bit to prevent wrap attacks).
    generation: AtomicU64,
    /// Generation that has tripped (one-shot, ABA-safe: a slot is tripped iff
    /// `tripped_gen == generation`, so a concurrent unregister + reuse can
    /// never cause a fresh task to inherit a stale trip).
    tripped_gen: AtomicU64,
    /// CPU where last heartbeat or state transition occurred.
    last_cpu: AtomicU32,
    /// Whether slot is actively monitoring a task.
    active: AtomicBool,
}

const _: () = assert!(core::mem::align_of::<WatchdogSlot>() == 64);
const _: () = assert!(core::mem::size_of::<WatchdogSlot>() % 64 == 0);

impl WatchdogSlot {
    /// Create an empty slot.
    const fn new() -> Self {
        Self {
            task_id: AtomicU64::new(0),
            timeout_ms: AtomicU64::new(0),
            last_seen_ms: AtomicU64::new(0),
            uninterruptible_since_ms: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            tripped_gen: AtomicU64::new(0),
            last_cpu: AtomicU32::new(0),
            active: AtomicBool::new(false),
        }
    }

    /// Clear slot for reuse.
    /// Mark inactive FIRST so concurrent `poll_watchdogs` never observes
    /// `active == true` paired with zeroed `last_seen_ms` / `task_id`.
    /// Caller must hold alloc_guard to serialize with registration.
    fn clear(&self) {
        self.active.store(false, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        self.task_id.store(0, Ordering::Relaxed);
        self.timeout_ms.store(0, Ordering::Relaxed);
        self.last_seen_ms.store(0, Ordering::Relaxed);
        self.uninterruptible_since_ms.store(0, Ordering::Relaxed);
        self.last_cpu.store(0, Ordering::Relaxed);
        self.tripped_gen.store(0, Ordering::Relaxed);
        // Note: generation is NOT cleared - it monotonically increases
    }
}

/// Cache-line-aligned per-CPU heartbeat slot for soft/hard lockup detection.
///
/// Each CPU updates only its own slot on timer ticks / scheduler activity, and
/// checks its neighbour `(cpu + 1) % online_cpus` so a wedged BSP with IRQs
/// masked is still detected by an AP.
#[repr(align(64))]
struct CpuWatchdogSlot {
    /// `0` = never recorded yet; `ts + 1` = last heartbeat at `ts` ms.
    last_heartbeat_ms: AtomicU64,
    /// One-shot trip guard cleared when a fresh heartbeat arrives.
    tripped: AtomicBool,
}

const _: () = assert!(core::mem::align_of::<CpuWatchdogSlot>() == 64);
const _: () = assert!(core::mem::size_of::<CpuWatchdogSlot>() % 64 == 0);

impl CpuWatchdogSlot {
    const fn new() -> Self {
        Self {
            last_heartbeat_ms: AtomicU64::new(0),
            tripped: AtomicBool::new(false),
        }
    }
}

// Safety: WatchdogSlot only contains atomics
unsafe impl Send for WatchdogSlot {}
unsafe impl Sync for WatchdogSlot {}

// ============================================================================
// Watchdog State
// ============================================================================

/// Global watchdog state containing all slots and allocation metadata.
struct WatchdogState {
    /// Fixed-size slot array.
    slots: [WatchdogSlot; MAX_WATCHDOG_SLOTS],
    /// Per-CPU heartbeat slots for neighbour lockup detection.
    cpu_slots: [CpuWatchdogSlot; cpu_local::MAX_CPUS],
    /// Mutex for slot allocation (registration/unregistration serialization).
    alloc_guard: Mutex<()>,
    /// Global generation counter for unique handle generation (64-bit, R89-2).
    next_generation: AtomicU64,
    /// O(1) slot search hint (updated under `alloc_guard`).
    next_slot_hint: core::sync::atomic::AtomicUsize,
    /// Active watchdog count for O(1) skip in `poll_watchdogs` and `register_watchdog`.
    active_count: core::sync::atomic::AtomicUsize,
    /// Earliest monotonic timestamp (`ms`) at which the next full table scan may run.
    next_poll_ms: AtomicU64,
}

impl WatchdogState {
    /// Create initialized state at compile time (zero runtime stack usage, safe
    /// for first-tick polling on the dedicated hardware IRQ stack).
    const fn new() -> Self {
        const EMPTY_SLOT: WatchdogSlot = WatchdogSlot::new();
        const EMPTY_CPU_SLOT: CpuWatchdogSlot = CpuWatchdogSlot::new();
        Self {
            slots: [EMPTY_SLOT; MAX_WATCHDOG_SLOTS],
            cpu_slots: [EMPTY_CPU_SLOT; cpu_local::MAX_CPUS],
            alloc_guard: Mutex::new(()),
            next_generation: AtomicU64::new(1), // Start at 1 so 0 is never valid
            next_slot_hint: core::sync::atomic::AtomicUsize::new(0),
            active_count: core::sync::atomic::AtomicUsize::new(0),
            next_poll_ms: AtomicU64::new(0),
        }
    }
}

#[cfg(test)]
static TEST_POLL_SLOT_VISITS: AtomicU64 = AtomicU64::new(0);

// Statically initialized global state (lives directly in .data/.bss; avoids a
// 20 KiB stack frame on first timer-IRQ poll_watchdogs() call).
static WATCHDOG_STATE: WatchdogState = WatchdogState::new();

/// Get global watchdog state.
#[inline]
fn state() -> &'static WatchdogState {
    &WATCHDOG_STATE
}

// ============================================================================
// Public API
// ============================================================================

/// Register a watchdog heartbeat for a task.
///
/// Allocates a slot and initializes it with the provided configuration.
/// The returned handle must be used for [`heartbeat`] calls and must be
/// passed to [`unregister_watchdog`] when the task exits.
///
/// # Arguments
///
/// * `cfg` - Configuration including task ID and timeout
/// * `now_ms` - Current monotonic timestamp (ms since boot)
///
/// # Errors
///
/// - [`WatchdogError::InvalidTimeout`] if `timeout_ms < MIN_TIMEOUT_MS`
/// - [`WatchdogError::TableFull`] if all slots are in use
///
/// # Example
///
/// ```rust,ignore
/// let handle = register_watchdog(WatchdogConfig {
///     task_id: current_pid() as u64,
///     timeout_ms: 5000, // 5 second timeout
/// }, current_timestamp_ms())?;
/// ```
pub fn register_watchdog(
    cfg: WatchdogConfig,
    now_ms: u64,
) -> Result<WatchdogHandle, WatchdogError> {
    if cfg.timeout_ms < MIN_TIMEOUT_MS {
        return Err(WatchdogError::InvalidTimeout);
    }

    let st = state();
    let slot_count = st.slots.len();
    // O(1) fast reject when table is full, avoiding contended lock + 512-slot
    // scan on every fork once 512 tasks are active.
    if st.active_count.load(Ordering::Acquire) >= slot_count {
        return Err(WatchdogError::TableFull);
    }

    let _guard = st.alloc_guard.lock();
    if st.active_count.load(Ordering::Acquire) >= slot_count {
        return Err(WatchdogError::TableFull);
    }

    // Find first inactive slot starting at hint for O(1) steady-state allocation
    let start = st.next_slot_hint.load(Ordering::Relaxed) % slot_count;
    for offset in 0..slot_count {
        let idx = (start + offset) % slot_count;
        let slot = &st.slots[idx];
        if !slot.active.load(Ordering::Acquire) {
            // Allocate generation atomically, preventing wrap to zero
            let gen = st
                .next_generation
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |g| {
                    let next = g.wrapping_add(1);
                    // Skip zero on wrap to ensure 0 is never a valid generation
                    Some(if next == 0 { 1 } else { next })
                })
                .unwrap_or(1); // fetch_update only fails if closure returns None

            // Initialize slot atomically
            slot.task_id.store(cfg.task_id, Ordering::Relaxed);
            slot.timeout_ms.store(cfg.timeout_ms, Ordering::Relaxed);
            slot.last_seen_ms.store(now_ms, Ordering::Release);
            slot.uninterruptible_since_ms.store(0, Ordering::Relaxed);
            slot.last_cpu
                .store(cpu_local::current_cpu_id() as u32, Ordering::Relaxed);
            slot.tripped_gen.store(0, Ordering::Relaxed);
            slot.generation.store(gen, Ordering::Release);

            // Publish slot as active (must be last)
            slot.active.store(true, Ordering::Release);
            st.active_count.fetch_add(1, Ordering::Release);
            st.next_slot_hint
                .store((idx + 1) % slot_count, Ordering::Relaxed);

            return Ok(WatchdogHandle {
                slot: idx,
                generation: gen,
            });
        }
    }

    Err(WatchdogError::TableFull)
}

/// Unregister a watchdog heartbeat.
///
/// Frees the slot for reuse. Should be called when the monitored task exits.
///
/// # Arguments
///
/// * `handle` - Handle returned by [`register_watchdog`]
///
/// # Errors
///
/// Returns [`WatchdogError::StaleHandle`] if the handle is invalid (slot
/// reused or generation mismatch).
pub fn unregister_watchdog(handle: &WatchdogHandle) -> Result<(), WatchdogError> {
    let st = state();

    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }

    // Hold alloc_guard to serialize clear() with registration
    let _guard = st.alloc_guard.lock();

    let slot = &st.slots[handle.slot];

    // Verify both generation AND active flag to detect ABA
    if slot.generation.load(Ordering::Acquire) != handle.generation
        || !slot.active.load(Ordering::Acquire)
    {
        return Err(WatchdogError::StaleHandle);
    }

    // Now safe to clear (we hold alloc_guard, serializing with registration)
    slot.clear();
    st.active_count.fetch_sub(1, Ordering::Release);
    st.next_slot_hint.store(handle.slot, Ordering::Relaxed);
    Ok(())
}

/// Refresh the heartbeat timestamp for a monitored task.
///
/// This is the hot-path operation, called on context switches or periodic
/// task activity. It's a single atomic store with no locks.
///
/// If the task was previously tripped (overdue), this clears the trip flag
/// and counts a recovery.
///
/// # Arguments
///
/// * `handle` - Handle returned by [`register_watchdog`]
/// * `now_ms` - Current monotonic timestamp (ms since boot)
///
/// # Errors
///
/// Returns [`WatchdogError::StaleHandle`] if the handle is invalid.
///
/// # Example
///
/// ```rust,ignore
/// // In context switch path:
/// if let Some(ref handle) = task.watchdog_handle {
///     let _ = heartbeat(handle, current_timestamp_ms());
/// }
/// ```
/// Record that a monitored task has entered an uninterruptible (`D`) wait.
///
/// Only tasks with an active uninterruptible-wait timestamp trip the hung-task
/// watchdog; tasks sleeping normally in interruptible waits (`poll`, `nanosleep`,
/// `wait4`, `read`) do not set this timestamp and never produce false trips.
#[inline]
pub fn mark_uninterruptible(handle: &WatchdogHandle, now_ms: u64) -> Result<(), WatchdogError> {
    let st = state();
    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }
    let slot = &st.slots[handle.slot];
    if slot.generation.load(Ordering::Acquire) != handle.generation
        || !slot.active.load(Ordering::Acquire)
    {
        return Err(WatchdogError::StaleHandle);
    }

    // Preserve the first entry timestamp if already marked uninterruptible.
    let encoded = now_ms.saturating_add(1);
    let _ = slot.uninterruptible_since_ms.compare_exchange(
        0,
        encoded,
        Ordering::Release,
        Ordering::Relaxed,
    );
    slot.last_cpu
        .store(cpu_local::current_cpu_id() as u32, Ordering::Relaxed);

    if slot.generation.load(Ordering::Acquire) != handle.generation
        || !slot.active.load(Ordering::Acquire)
    {
        return Err(WatchdogError::StaleHandle);
    }
    Ok(())
}

/// Record that a monitored task has woken from uninterruptible wait and is
/// runnable again.
#[inline]
pub fn mark_runnable(handle: &WatchdogHandle, now_ms: u64) -> Result<(), WatchdogError> {
    heartbeat(handle, now_ms)
}

/// Record a per-CPU scheduler/tick heartbeat for soft/hard lockup detection.
#[inline]
pub fn cpu_heartbeat(cpu_id: usize, now_ms: u64) {
    let st = state();
    let Some(slot) = st.cpu_slots.get(cpu_id) else {
        return;
    };
    slot.last_heartbeat_ms
        .store(now_ms.saturating_add(1), Ordering::Release);
    if slot.tripped.load(Ordering::Relaxed) {
        slot.tripped.store(false, Ordering::Release);
    }
}

/// Check the neighbour CPU `(my_cpu + 1) % online_cpus` for a soft/hard lockup.
///
/// Because each CPU watches its neighbour rather than only BSP polling itself,
/// a BSP wedged with interrupts disabled is detected by an AP and recorded via
/// IRQ-safe `klog::ring_only_print`.
pub fn check_neighbor_cpu_lockup(
    my_cpu: usize,
    online_cpus: usize,
    now_ms: u64,
    threshold_ms: u64,
) -> Option<(usize, u64)> {
    if online_cpus < 2 || threshold_ms < MIN_TIMEOUT_MS {
        return None;
    }
    let st = state();
    let target_cpu = (my_cpu + 1) % online_cpus.min(st.cpu_slots.len());
    if target_cpu == my_cpu {
        return None;
    }
    let slot = st.cpu_slots.get(target_cpu)?;
    let raw = slot.last_heartbeat_ms.load(Ordering::Acquire);
    if raw == 0 {
        return None;
    }
    let last_ms = raw - 1;
    let overdue = now_ms.saturating_sub(last_ms);
    if overdue < threshold_ms {
        return None;
    }
    if slot.tripped.swap(true, Ordering::AcqRel) {
        return None;
    }
    klog::ring_only_print(format_args!(
        "[watchdog] soft/hard lockup suspected: cpu={} silent={}ms threshold={}ms observer_cpu={}\n",
        target_cpu, overdue, threshold_ms, my_cpu
    ));
    Some((target_cpu, overdue))
}

#[inline]
pub fn heartbeat(handle: &WatchdogHandle, now_ms: u64) -> Result<(), WatchdogError> {
    let st = state();

    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }

    let slot = &st.slots[handle.slot];

    // Verify slot is still valid for this handle
    if slot.generation.load(Ordering::Acquire) != handle.generation
        || !slot.active.load(Ordering::Acquire)
    {
        return Err(WatchdogError::StaleHandle);
    }

    // Update timestamp and CPU, clear any uninterruptible-wait mark, then
    // re-verify handle generation to guard against concurrent unregister + reuse.
    slot.last_seen_ms.store(now_ms, Ordering::Release);
    if slot.uninterruptible_since_ms.load(Ordering::Relaxed) != 0 {
        slot.uninterruptible_since_ms.store(0, Ordering::Release);
    }
    slot.last_cpu
        .store(cpu_local::current_cpu_id() as u32, Ordering::Relaxed);
    if slot.generation.load(Ordering::Acquire) != handle.generation
        || !slot.active.load(Ordering::Acquire)
    {
        return Err(WatchdogError::StaleHandle);
    }

    // Load `tripped_gen` first and execute the atomic CAS only when tripped
    // for this generation (avoids an unnecessary RMW on every context switch).
    if slot.tripped_gen.load(Ordering::Relaxed) == handle.generation
        && slot
            .tripped_gen
            .compare_exchange(handle.generation, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }

    Ok(())
}

/// Poll active watchdogs (at most once per [`WATCHDOG_POLL_INTERVAL_MS`]) and
/// report tasks stuck in uninterruptible sleep past their configured timeout.
#[inline]
pub fn poll_watchdogs(now_ms: u64) -> usize {
    let st = state();
    // O(1) fast-path when no watchdogs are registered.
    if st.active_count.load(Ordering::Acquire) == 0 {
        return 0;
    }
    // Rate-limit full table scans to at most once per WATCHDOG_POLL_INTERVAL_MS (1 s).
    let next_due = st.next_poll_ms.load(Ordering::Acquire);
    if now_ms < next_due {
        return 0;
    }
    let next_target = now_ms.saturating_add(WATCHDOG_POLL_INTERVAL_MS);
    if st
        .next_poll_ms
        .compare_exchange(next_due, next_target, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return 0;
    }

    let mut tripped_count = 0;
    let mut logged_count = 0;

    for slot in st.slots.iter() {
        #[cfg(test)]
        TEST_POLL_SLOT_VISITS.fetch_add(1, Ordering::Relaxed);

        // Skip inactive slots (lock-free check)
        if !slot.active.load(Ordering::Acquire) {
            continue;
        }
        let gen_before = slot.generation.load(Ordering::Acquire);
        let unint_raw = slot.uninterruptible_since_ms.load(Ordering::Acquire);
        // Normal runnable tasks and tasks sleeping interruptibly never trip.
        if unint_raw == 0 {
            continue;
        }
        let since_ms = unint_raw - 1;
        let timeout = slot.timeout_ms.load(Ordering::Relaxed);
        let task_id = slot.task_id.load(Ordering::Relaxed);
        let last_cpu = slot.last_cpu.load(Ordering::Relaxed) as u64;

        // Re-verify active + generation so a concurrent `clear()` or slot reuse
        // cannot produce a spurious `hung_task` trip for `task_id = 0`.
        core::sync::atomic::fence(Ordering::Acquire);
        if !slot.active.load(Ordering::Acquire)
            || slot.generation.load(Ordering::Acquire) != gen_before
        {
            continue;
        }

        // Skip slots with zero timeout (defensive)
        if timeout == 0 {
            continue;
        }

        let overdue = now_ms.saturating_sub(since_ms);

        if overdue >= timeout {
            // One-shot ABA-safe trip claim tied to `gen_before`: even if the
            // slot is concurrently recycled to `gen_new`, `gen_before != gen_new`
            // so the new task never starts tripped.
            let prev_tripped = slot.tripped_gen.load(Ordering::Acquire);
            if prev_tripped == gen_before {
                continue;
            }
            if !slot.active.load(Ordering::Acquire)
                || slot.generation.load(Ordering::Acquire) != gen_before
                || slot.uninterruptible_since_ms.load(Ordering::Acquire) != unint_raw
            {
                continue;
            }
            if slot
                .tripped_gen
                .compare_exchange(
                    prev_tripped,
                    gen_before,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            if !slot.active.load(Ordering::Acquire)
                || slot.generation.load(Ordering::Acquire) != gen_before
            {
                let _ = slot.tripped_gen.compare_exchange(
                    gen_before,
                    0,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                continue;
            }

            tripped_count += 1;
            increment_counter(TraceCounter::WatchdogTrips, 1);

            // Always record a bounded, IRQ-safe diagnostic in the klog ring
            // (never blocking on serial console backpressure in timer hard IRQ)
            // regardless of whether `watchdog.hung_task` tracepoint is enabled.
            if logged_count < MAX_HANG_LOGS_PER_POLL {
                logged_count += 1;
                klog::ring_only_print(format_args!(
                    "[watchdog] hung task pid={} state=D overdue={}ms timeout={}ms cpu={}\n",
                    task_id, overdue, timeout, last_cpu
                ));
            }

            // Fire the hung_task tracepoint (timestamp normalized to nanoseconds)
            let _ = TRACE_WATCHDOG_HANG.emit(
                now_ms.saturating_mul(1_000_000),
                &[task_id, overdue, timeout, last_cpu],
            );
        }
    }

    tripped_count
}

/// Take a guarded snapshot of all active watchdog slots.
///
/// This function is guarded by the read guard installed via
/// [`install_read_guard`](crate::install_read_guard).
///
/// # Arguments
///
/// * `now_ms` - Current timestamp for calculating overdue_ms
///
/// # Returns
///
/// Vector of [`WatchdogEvent`] for all active slots.
///
/// # Errors
///
/// Returns [`TraceError::AccessDenied`] if the read guard denies access.
pub fn snapshot_watchdogs(now_ms: u64) -> Result<Vec<WatchdogEvent>, TraceError> {
    ensure_metrics_read_allowed()?;

    let st = state();
    let mut out = Vec::new();

    for (slot_id, slot) in st.slots.iter().enumerate() {
        if !slot.active.load(Ordering::Acquire) {
            continue;
        }

        let gen = slot.generation.load(Ordering::Acquire);
        let last = slot.last_seen_ms.load(Ordering::Acquire);
        let unint_raw = slot.uninterruptible_since_ms.load(Ordering::Acquire);
        let timeout = slot.timeout_ms.load(Ordering::Relaxed);
        let task_id = slot.task_id.load(Ordering::Relaxed);
        let cpu = slot.last_cpu.load(Ordering::Relaxed);
        let tripped = slot.tripped_gen.load(Ordering::Acquire) == gen && gen != 0;

        let overdue = if unint_raw != 0 {
            let diff = now_ms.saturating_sub(unint_raw - 1);
            if diff >= timeout {
                diff
            } else {
                0
            }
        } else {
            0
        };

        out.push(WatchdogEvent {
            task_id,
            last_seen_ms: last,
            timeout_ms: timeout,
            overdue_ms: overdue,
            cpu,
            slot: slot_id,
            tripped,
        });
    }

    Ok(out)
}

/// Get the number of currently active watchdog slots.
///
/// This is a quick check that doesn't require the read guard.
pub fn active_count() -> usize {
    state().active_count.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin::Mutex;

    static WATCHDOG_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset_watchdog_state_for_test() {
        let st = state();
        let _guard = st.alloc_guard.lock();
        for slot in st.slots.iter() {
            slot.clear();
        }
        for cpu in st.cpu_slots.iter() {
            cpu.last_heartbeat_ms.store(0, Ordering::Release);
            cpu.tripped.store(false, Ordering::Release);
        }
        st.active_count.store(0, Ordering::Release);
        st.next_slot_hint.store(0, Ordering::Release);
        st.next_poll_ms.store(0, Ordering::Release);
        TEST_POLL_SLOT_VISITS.store(0, Ordering::Release);
    }

    #[test]
    fn watchdog_slots_are_cache_line_aligned() {
        assert_eq!(core::mem::align_of::<WatchdogSlot>(), 64);
        assert_eq!(core::mem::size_of::<WatchdogSlot>() % 64, 0);
        assert_eq!(core::mem::align_of::<CpuWatchdogSlot>(), 64);
        assert_eq!(core::mem::size_of::<CpuWatchdogSlot>() % 64, 0);
    }

    #[test]
    fn interruptible_sleep_never_trips_and_uninterruptible_hang_trips_once_with_klog() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();

        let h = register_watchdog(
            WatchdogConfig {
                task_id: 4242,
                timeout_ms: 10_000,
            },
            1_000,
        )
        .expect("register watchdog");

        // Task sleeps interruptibly for 20 seconds (> 10 s timeout): must NOT trip.
        for t in (2_000..=21_000).step_by(1_000) {
            assert_eq!(
                poll_watchdogs(t),
                0,
                "interruptible sleep must not trip at t={t}"
            );
        }

        // Task enters uninterruptible (D) state at t = 25_000.
        mark_uninterruptible(&h, 25_000).expect("mark_uninterruptible");
        // Not yet overdue at t = 34_000 (9 s elapsed).
        assert_eq!(poll_watchdogs(34_000), 0);

        // Overdue at t = 35_000 (10 s elapsed): trips exactly once and logs to klog ring.
        assert_eq!(poll_watchdogs(35_000), 1);
        let mut ring_buf = alloc::vec![0u8; 4096];
        let n = klog::syslog_read_all(&mut ring_buf, false);
        let text = core::str::from_utf8(&ring_buf[..n]).unwrap_or("");
        assert!(
            text.contains("hung task pid=4242 state=D"),
            "expected hung-task record in klog ring, got: {text:?}"
        );

        // One-shot: further polls while still blocked do not re-trip.
        assert_eq!(poll_watchdogs(50_000), 0);

        // Waking up clears uninterruptible mark and trip state.
        mark_runnable(&h, 51_000).expect("mark_runnable");
        assert_eq!(poll_watchdogs(70_000), 0);

        unregister_watchdog(&h).expect("unregister");
        reset_watchdog_state_for_test();
    }

    #[test]
    fn poll_watchdogs_scans_at_most_once_per_second_and_rejects_full_table_in_o1() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();

        let h = register_watchdog(
            WatchdogConfig {
                task_id: 77,
                timeout_ms: 10_000,
            },
            1_000,
        )
        .expect("register");

        // Prime initial poll at t = 1_000.
        assert_eq!(poll_watchdogs(1_000), 0);
        TEST_POLL_SLOT_VISITS.store(0, Ordering::Release);

        // Advance time by a full second in 1 ms ticks (1000 ticks):
        // must perform at most ONE full table scan (<= MAX_WATCHDOG_SLOTS visits).
        for t in 1_001..=2_000 {
            assert_eq!(poll_watchdogs(t), 0);
        }
        let visits = TEST_POLL_SLOT_VISITS.load(Ordering::Acquire);
        assert_eq!(
            visits, MAX_WATCHDOG_SLOTS as u64,
            "1000 ticks (1 s) must scan table at most once, saw {visits} visits"
        );

        // Fill remaining slots and verify TableFull returns cleanly.
        let mut handles = alloc::vec![h];
        for id in 1..MAX_WATCHDOG_SLOTS {
            handles.push(
                register_watchdog(
                    WatchdogConfig {
                        task_id: 100 + id as u64,
                        timeout_ms: 10_000,
                    },
                    2_000,
                )
                .expect("fill slot"),
            );
        }
        assert_eq!(active_count(), MAX_WATCHDOG_SLOTS);
        assert_eq!(
            register_watchdog(
                WatchdogConfig {
                    task_id: 9999,
                    timeout_ms: 10_000,
                },
                2_000,
            )
            .unwrap_err(),
            WatchdogError::TableFull
        );

        for handle in handles {
            unregister_watchdog(&handle).expect("unregister");
        }
        reset_watchdog_state_for_test();
    }

    #[test]
    fn reused_slot_never_inherits_stale_trip_and_neighbor_detects_wedged_bsp() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();

        let h1 = register_watchdog(
            WatchdogConfig {
                task_id: 111,
                timeout_ms: 1_000,
            },
            1_000,
        )
        .expect("register h1");
        mark_uninterruptible(&h1, 1_000).expect("mark_uninterruptible");
        assert_eq!(poll_watchdogs(2_500), 1);

        // Unregister and immediately reuse the same slot; new generation must not be tripped.
        unregister_watchdog(&h1).expect("unregister h1");
        let h2 = register_watchdog(
            WatchdogConfig {
                task_id: 222,
                timeout_ms: 1_000,
            },
            3_000,
        )
        .expect("register h2");
        assert_eq!(h2.slot, h1.slot);
        assert_ne!(h2.generation, h1.generation);
        // Even if a stale `tripped_gen = h1.generation` were written by a racing poll,
        // `h2` must still trip normally once its own uninterruptible wait exceeds timeout.
        state().slots[h2.slot]
            .tripped_gen
            .store(h1.generation, Ordering::Release);
        mark_uninterruptible(&h2, 3_000).expect("mark_uninterruptible h2");
        assert_eq!(poll_watchdogs(4_500), 1);

        // Per-CPU neighbour lockup detection: CPU 1 detects BSP (CPU 0) wedged.
        cpu_heartbeat(0, 1_000);
        cpu_heartbeat(1, 12_000);
        assert_eq!(
            check_neighbor_cpu_lockup(1, 2, 12_000, 10_000),
            Some((0, 11_000))
        );
        // One-shot until BSP heartbeats again.
        assert_eq!(check_neighbor_cpu_lockup(1, 2, 13_000, 10_000), None);
        cpu_heartbeat(0, 13_500);
        assert_eq!(check_neighbor_cpu_lockup(1, 2, 14_000, 10_000), None);

        unregister_watchdog(&h2).expect("unregister h2");
        reset_watchdog_state_for_test();
    }
}
