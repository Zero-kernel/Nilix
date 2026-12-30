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
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// Default per-CPU soft/hard lockup threshold (10 seconds).
pub const DEFAULT_CPU_LOCKUP_TIMEOUT_MS: u64 = 10_000;

/// Maximum ring-only klog warnings emitted per single `poll_watchdogs` scan
/// so a mass hang cannot flood the dmesg ring in one timer IRQ.
const MAX_HANG_LOGS_PER_POLL: usize = 8;

/// Packing constants for `WatchdogSlot::pending_hb_packed`:
/// `[63:48] gen_tag (16 bits) | [47:8] encoded_ts (40 bits, ~34.8 years in ms) | [7:0] cpu (8 bits)`.
/// Initialized to `gen_tag << 48` on register and `0` on unregister; lock-free
/// heartbeats update `(encoded_ts, cpu)` strictly via CAS matching `gen_tag`,
/// making stale writes across slot reuse impossible in a single atomic instruction.
const PENDING_HB_GEN_SHIFT: u32 = 48;
const PENDING_HB_GEN_MASK: u64 = 0xFFFFu64 << PENDING_HB_GEN_SHIFT;
const PENDING_HB_TS_SHIFT: u32 = 8;
const PENDING_HB_TS_MASK: u64 = (1u64 << 40) - 1;
const PENDING_HB_TS_MAX: u64 = PENDING_HB_TS_MASK - 1;
const PENDING_HB_CPU_MASK: u64 = 0xFF;
const MAX_SCOPED_WAIT_STACK: usize = 8;

#[inline]
const fn pending_hb_gen_tag(gen: u64) -> u64 {
    // Ensure non-zero 16-bit tag (1..=0xFFFF) so `0` unambiguously means inactive.
    let low = (gen % 0xFFFF) + 1;
    low << PENDING_HB_GEN_SHIFT
}

/// Bit 63 of `CpuWatchdogSlot::state`: set atomically via CAS when the CPU is
/// currently in the tripped (lockup-reported) state, cleared atomically by the
/// target CPU's next `cpu_heartbeat` or `cpu_enter_idle` store.
const CPU_TRIPPED_BIT: u64 = 1u64 << 63;
/// Bit 62 of `CpuWatchdogSlot::state`: set while the CPU is intentionally
/// parked in `sti; hlt` (idle or blocked-wait halt) so tickless idle never
/// false-trips, and cleared on wakeup or the first kernel timer tick after
/// `hlt` so a wedged IRQ handler is still caught.
const CPU_IDLE_BIT: u64 = 1u64 << 62;
const CPU_TS_MASK: u64 = !(CPU_TRIPPED_BIT | CPU_IDLE_BIT);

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

/// Protected per-slot watchdog state. Every generation check and field
/// transition happens atomically under the slot's leaf spinlock so a stale
/// handle, concurrent recovery, or concurrent slot reuse can never corrupt
/// another task's sleep state or tear a snapshot.
#[derive(Clone, Copy, Debug)]
struct WatchdogSlotInner {
    /// Task identifier (0 when inactive).
    task_id: u64,
    /// Timeout in milliseconds.
    timeout_ms: u64,
    /// Last heartbeat timestamp (ms since boot).
    last_seen_ms: u64,
    /// Encoded entry timestamp for uninterruptible (`D`) sleep:
    /// `0` = task is runnable or in interruptible sleep (never false-trips),
    /// `ts + 1` = task entered uninterruptible wait at monotonic `ts` ms.
    uninterruptible_since_ms: u64,
    /// Optional bounded-sleep expiration timestamp (`0` = unbounded `D` wait,
    /// `ts + 1` = bounded fallback sleep expires at monotonic `ts` ms and the
    /// task becomes runnable thereafter, so `poll_watchdogs` stops treating it
    /// as `state=D` once `now_ms >= ts`).
    uninterruptible_until_ms: u64,
    /// Generation counter for ABA detection (64-bit to prevent wrap attacks).
    generation: u64,
    /// Generation that has tripped (one-shot, ABA-safe: a slot is tripped iff
    /// `tripped_gen == generation`).
    tripped_gen: u64,
    /// Monotonic slot-local uninterruptible-wait epoch (never reset on slot
    /// reuse) paired with `WatchdogSlot::cleared_epoch` for lock-free
    /// non-blocking clears when `try_lock()` is contended.
    unint_epoch: u64,
    /// Active nesting depth of RAII scoped uninterruptible waits (`socket.rs`).
    /// While `> 0`, temporary wakeups/spurious wakes clear
    /// `uninterruptible_since_ms` (so a runnable task never false-trips in the
    /// runqueue) without clearing `tripped_gen` or counting a false recovery;
    /// recovery is counted once when the outermost scoped wait exits.
    scoped_wait_depth: u32,
    /// Original `since_ms + 1` of the outermost active scoped wait.
    scoped_since_ms: u64,
    /// Per-level `uninterruptible_until_ms` stack for nested scoped waits so
    /// exiting any inner scope restores the enclosing scope's exact deadline.
    scoped_until_stack: [u64; MAX_SCOPED_WAIT_STACK],
    /// CPU where last heartbeat or state transition occurred.
    last_cpu: u32,
    /// Whether slot is actively monitoring a task.
    active: bool,
}

impl WatchdogSlotInner {
    const fn new() -> Self {
        Self {
            task_id: 0,
            timeout_ms: 0,
            last_seen_ms: 0,
            uninterruptible_since_ms: 0,
            uninterruptible_until_ms: 0,
            generation: 0,
            tripped_gen: 0,
            unint_epoch: 0,
            scoped_wait_depth: 0,
            scoped_since_ms: 0,
            scoped_until_stack: [0; MAX_SCOPED_WAIT_STACK],
            last_cpu: 0,
            active: false,
        }
    }
}

/// Single watchdog slot storing task heartbeat and uninterruptible-wait state.
///
/// Cache-line aligned (`#[repr(align(64))]`) so neighbouring tasks updating
/// heartbeats on different CPUs never false-share a cache line.
/// Hard-IRQ [`poll_watchdogs`], IRQ-disabled context switches
/// ([`try_heartbeat`]), and wakeup paths ([`try_pause_uninterruptible`]) use
/// `inner.try_lock()` with a monotonic `unint_epoch`/`cleared_epoch` lock-free
/// fallback so they never block or deadlock against a remote or interrupted
/// lock holder.
#[repr(align(64))]
#[derive(Debug)]
struct WatchdogSlot {
    /// Lock-free pre-filter so inactive slots are skipped without locking.
    active_hint: AtomicBool,
    /// Lock-free fast-path flag indicating an active `uninterruptible_since_ms`.
    unint_active: AtomicBool,
    /// Active handle generation (0 when inactive) for lock-free fallback checks.
    active_gen: AtomicU64,
    /// Latest slot-local uninterruptible-wait epoch published under `inner`.
    unint_epoch: AtomicU64,
    /// Highest `unint_epoch` cleared via lock-free fallback while `inner` was contended.
    cleared_epoch: AtomicU64,
    /// Single-atomic packed lock-free heartbeat `( (now_ms + 1) << 10 ) | (cpu & 0x3FF)`
    /// updated monotonically via `fetch_max` when `try_heartbeat` hits `inner`
    /// contention. Never cleared during reconciliation (only reset on slot
    /// lifecycle transitions), so a concurrent newer heartbeat is never lost and
    /// strict `ts > inner.last_seen_ms` prevents a stalled stale heartbeat from
    /// overwriting a newly registered task's metadata across slot reuse.
    pending_hb_packed: AtomicU64,
    /// Strict leaf lock guarding all fields of this slot.
    inner: Mutex<WatchdogSlotInner>,
}

const _: () = assert!(core::mem::align_of::<WatchdogSlot>() == 64);
const _: () = assert!(core::mem::size_of::<WatchdogSlot>() % 64 == 0);

impl WatchdogSlot {
    /// Create an empty slot.
    const fn new() -> Self {
        Self {
            active_hint: AtomicBool::new(false),
            unint_active: AtomicBool::new(false),
            active_gen: AtomicU64::new(0),
            unint_epoch: AtomicU64::new(0),
            cleared_epoch: AtomicU64::new(0),
            pending_hb_packed: AtomicU64::new(0),
            inner: Mutex::new(WatchdogSlotInner::new()),
        }
    }

    /// Clear slot for reuse.
    /// Caller must hold `alloc_guard` to serialize with registration.
    fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.active = false;
        inner.task_id = 0;
        inner.timeout_ms = 0;
        inner.last_seen_ms = 0;
        inner.uninterruptible_since_ms = 0;
        inner.uninterruptible_until_ms = 0;
        inner.last_cpu = 0;
        inner.tripped_gen = 0;
        inner.scoped_wait_depth = 0;
        inner.scoped_since_ms = 0;
        inner.scoped_until_stack = [0; MAX_SCOPED_WAIT_STACK];
        // Note: `inner.generation` and `inner.unint_epoch` monotonically increase.
        self.pending_hb_packed.store(0, Ordering::Release);
        self.unint_active.store(false, Ordering::Release);
        self.active_gen.store(0, Ordering::Release);
        self.active_hint.store(false, Ordering::Release);
    }

    /// Apply any lock-free `cleared_epoch` or `pending_hb_packed` fallback
    /// recorded while `inner` was contended. Returns `true` if a non-scoped
    /// tripped wait recovered.
    #[inline]
    fn reconcile_lockfree_clear(&self, inner: &mut WatchdogSlotInner) -> bool {
        if inner.generation != 0 {
            let expected_tag = pending_hb_gen_tag(inner.generation);
            let packed = self.pending_hb_packed.load(Ordering::Acquire);
            if (packed & PENDING_HB_GEN_MASK) == expected_tag {
                let encoded_ts = (packed >> PENDING_HB_TS_SHIFT) & PENDING_HB_TS_MASK;
                if encoded_ts != 0 {
                    let ts = encoded_ts - 1;
                    let cpu = (packed & PENDING_HB_CPU_MASK) as u32;
                    if ts > inner.last_seen_ms {
                        inner.last_seen_ms = ts;
                        inner.last_cpu = cpu;
                    }
                }
            }
        }
        if inner.uninterruptible_since_ms != 0
            && self.cleared_epoch.load(Ordering::Acquire) >= inner.unint_epoch
        {
            inner.uninterruptible_since_ms = 0;
            inner.uninterruptible_until_ms = 0;
            self.unint_active.store(false, Ordering::Release);
            if inner.scoped_wait_depth == 0
                && inner.tripped_gen == inner.generation
                && inner.generation != 0
            {
                inner.tripped_gen = 0;
                return true;
            }
        }
        false
    }

    /// Lock-free fallback used by non-blocking callers when `inner.try_lock()`
    /// is contended: publishes `cleared_epoch >= unint_epoch` for `handle.generation`,
    /// and optionally updates `(now_ms, cpu)` via a single generation-tagged CAS.
    #[inline]
    fn clear_uninterruptible_lockfree(
        &self,
        expected_gen: u64,
        heartbeat_meta: Option<(u64, u32)>,
    ) -> Result<(), WatchdogError> {
        if self.active_gen.load(Ordering::Acquire) != expected_gen {
            return Err(WatchdogError::StaleHandle);
        }
        let ep = self.unint_epoch.load(Ordering::Acquire);
        if self.active_gen.load(Ordering::Acquire) != expected_gen {
            return Err(WatchdogError::StaleHandle);
        }
        if ep != 0 {
            self.cleared_epoch.fetch_max(ep, Ordering::AcqRel);
        }
        if let Some((now_ms, cpu)) = heartbeat_meta {
            let expected_tag = pending_hb_gen_tag(expected_gen);
            let encoded_ts = now_ms.min(PENDING_HB_TS_MAX).saturating_add(1);
            let desired = expected_tag
                | (encoded_ts << PENDING_HB_TS_SHIFT)
                | (u64::from(cpu) & PENDING_HB_CPU_MASK);
            let mut cur = self.pending_hb_packed.load(Ordering::Acquire);
            loop {
                // Single-instruction generation check + monotonic update: if the
                // slot was unregistered or reused, `cur`'s tag no longer matches
                // and we abort without touching the replacement task's metadata.
                if (cur & PENDING_HB_GEN_MASK) != expected_tag {
                    break;
                }
                let cur_ts = (cur >> PENDING_HB_TS_SHIFT) & PENDING_HB_TS_MASK;
                if encoded_ts <= cur_ts {
                    break;
                }
                match self.pending_hb_packed.compare_exchange_weak(
                    cur,
                    desired,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }
        Ok(())
    }
}

/// Cache-line-aligned per-CPU heartbeat slot for soft/hard lockup detection.
///
/// Each CPU updates only its own slot on user-mode ticks, switches, cooperative
/// preemption points, and idle transitions, and watches the next online CPU in
/// `cpu_local::online_cpu_mask()` ring order so a wedged BSP with IRQs masked
/// is still detected by an AP even with sparse CPU IDs.
#[repr(align(64))]
struct CpuWatchdogSlot {
    /// Packed `(tripped << 63) | (idle << 62) | encoded_ts`:
    /// - `encoded_ts == 0`: never recorded yet
    /// - `encoded_ts == ts + 1`: last heartbeat/idle timestamp at `ts` ms
    state: AtomicU64,
    /// Earliest monotonic timestamp (`ms`) at which this CPU should next poll
    /// its online neighbour (1 Hz rate limit, keeping 999/1000 ticks local).
    next_neighbor_check_ms: AtomicU64,
    /// Strictly monotonic idle/heartbeat transition sequence (never repeats,
    /// eliminating same-millisecond ABA when an observer checks an idle CPU
    /// currently inside a hard-IRQ handler).
    idle_seq: AtomicU64,
    /// `idle_seq` observed when this idle CPU was first seen inside a hard IRQ.
    irq_stuck_seq: AtomicU64,
    /// Encoded monotonic timestamp (`ts + 1`) when `irq_stuck_seq` was first
    /// observed in hard IRQ.
    irq_stuck_since_ms: AtomicU64,
    /// `idle_seq` for which an IRQ-while-idle lockup was already reported
    /// (one-shot without mutating `state` or clearing `CPU_IDLE_BIT`).
    irq_tripped_seq: AtomicU64,
}

const _: () = assert!(core::mem::align_of::<CpuWatchdogSlot>() == 64);
const _: () = assert!(core::mem::size_of::<CpuWatchdogSlot>() % 64 == 0);

impl CpuWatchdogSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            next_neighbor_check_ms: AtomicU64::new(0),
            idle_seq: AtomicU64::new(1),
            irq_stuck_seq: AtomicU64::new(0),
            irq_stuck_since_ms: AtomicU64::new(0),
            irq_tripped_seq: AtomicU64::new(0),
        }
    }
}

// Safety: WatchdogSlot only contains atomics and a spin::Mutex over Copy POD.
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
    /// Round-robin start index for `poll_watchdogs` so recurring hangs in
    /// low-index slots never starve higher-index hung tasks when the per-tick
    /// `MAX_HANG_LOGS_PER_POLL` cap is reached.
    poll_cursor: core::sync::atomic::AtomicUsize,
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
            poll_cursor: core::sync::atomic::AtomicUsize::new(0),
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
        if !slot.active_hint.load(Ordering::Acquire) {
            // Allocate generation atomically, preventing wrap to zero
            let gen = st
                .next_generation
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |g| {
                    let next = g.wrapping_add(1);
                    // Skip zero on wrap to ensure 0 is never a valid generation
                    Some(if next == 0 { 1 } else { next })
                })
                .unwrap_or(1); // fetch_update only fails if closure returns None

            // Initialize slot atomically under its leaf lock so stale handles
            // or concurrent snapshots/polls never observe torn state.
            {
                let mut inner = slot.inner.lock();
                if inner.active {
                    continue;
                }
                inner.task_id = cfg.task_id;
                inner.timeout_ms = cfg.timeout_ms;
                inner.last_seen_ms = now_ms;
                inner.uninterruptible_since_ms = 0;
                inner.uninterruptible_until_ms = 0;
                inner.last_cpu = cpu_local::current_cpu_id() as u32;
                inner.tripped_gen = 0;
                inner.scoped_wait_depth = 0;
                inner.scoped_since_ms = 0;
                inner.scoped_until_stack = [0; MAX_SCOPED_WAIT_STACK];
                inner.generation = gen;
                inner.active = true;
                slot.pending_hb_packed
                    .store(pending_hb_gen_tag(gen), Ordering::Release);
                slot.unint_active.store(false, Ordering::Release);
                slot.active_gen.store(gen, Ordering::Release);
                slot.active_hint.store(true, Ordering::Release);
            }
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
    {
        let mut inner = slot.inner.lock();
        if !inner.active || inner.generation != handle.generation {
            return Err(WatchdogError::StaleHandle);
        }
        inner.active = false;
        inner.task_id = 0;
        inner.timeout_ms = 0;
        inner.last_seen_ms = 0;
        inner.uninterruptible_since_ms = 0;
        inner.uninterruptible_until_ms = 0;
        inner.last_cpu = 0;
        inner.tripped_gen = 0;
        inner.scoped_wait_depth = 0;
        inner.scoped_since_ms = 0;
        inner.scoped_until_stack = [0; MAX_SCOPED_WAIT_STACK];
        slot.pending_hb_packed.store(0, Ordering::Release);
        slot.unint_active.store(false, Ordering::Release);
        slot.active_gen.store(0, Ordering::Release);
        slot.active_hint.store(false, Ordering::Release);
    }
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
    let recovered = {
        let mut inner = slot.inner.lock();
        if !inner.active || inner.generation != handle.generation {
            return Err(WatchdogError::StaleHandle);
        }
        let rec = slot.reconcile_lockfree_clear(&mut inner);
        // Preserve the first entry timestamp if already marked uninterruptible.
        if inner.uninterruptible_since_ms == 0 {
            let next_ep = inner.unint_epoch.saturating_add(1);
            inner.unint_epoch = next_ep;
            slot.unint_epoch.store(next_ep, Ordering::Release);
            inner.uninterruptible_since_ms = now_ms.saturating_add(1);
            inner.uninterruptible_until_ms = 0;
            slot.unint_active.store(true, Ordering::Release);
        }
        inner.last_cpu = cpu_local::current_cpu_id() as u32;
        rec
    };
    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }
    Ok(())
}

/// Begin an RAII-scoped uninterruptible (`D`) wait (used by blocking wait loops
/// that may experience wakeup delays or spurious wake + reblock cycles).
///
/// While at least one scoped wait is active (`scoped_wait_depth > 0`):
/// - Wakeups and context switches clear `uninterruptible_since_ms` so a runnable
///   task waiting in the runqueue never false-trips as `state=D`.
/// - Spurious wake + [`resume_uninterruptible_wait`] restores the original
///   `since_ms` without clearing `tripped_gen` or recording a false recovery.
/// - [`exit_uninterruptible_wait`] clears `tripped_gen` and counts a single
///   recovery when the outermost wait actually resolves.
#[inline]
pub fn enter_uninterruptible_wait(
    handle: &WatchdogHandle,
    since_ms: u64,
) -> Result<(), WatchdogError> {
    enter_uninterruptible_wait_inner(handle, since_ms, None)
}

/// Begin an RAII-scoped bounded uninterruptible wait that automatically becomes
/// runnable once `until_ms` elapses (e.g. a 2-tick fallback sleep), preventing
/// false `state=D` reports if the scheduler delays dispatching the task after
/// its short timer expires.
#[inline]
pub fn enter_uninterruptible_wait_bounded(
    handle: &WatchdogHandle,
    since_ms: u64,
    until_ms: u64,
) -> Result<(), WatchdogError> {
    enter_uninterruptible_wait_inner(handle, since_ms, Some(until_ms))
}

#[inline]
fn enter_uninterruptible_wait_inner(
    handle: &WatchdogHandle,
    since_ms: u64,
    until_ms: Option<u64>,
) -> Result<(), WatchdogError> {
    let st = state();
    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }
    let slot = &st.slots[handle.slot];
    let recovered = {
        let mut inner = slot.inner.lock();
        if !inner.active || inner.generation != handle.generation {
            return Err(WatchdogError::StaleHandle);
        }
        let rec = slot.reconcile_lockfree_clear(&mut inner);
        let encoded_until = until_ms.map_or(0, |u| u.saturating_add(1));
        let depth = inner.scoped_wait_depth as usize;
        if depth == 0 {
            inner.scoped_since_ms = if inner.uninterruptible_since_ms != 0 {
                inner.uninterruptible_since_ms
            } else {
                since_ms.saturating_add(1)
            };
        }
        if depth < MAX_SCOPED_WAIT_STACK {
            inner.scoped_until_stack[depth] = encoded_until;
        }
        inner.scoped_wait_depth = inner.scoped_wait_depth.saturating_add(1);
        if inner.uninterruptible_since_ms == 0 {
            let next_ep = inner.unint_epoch.saturating_add(1);
            inner.unint_epoch = next_ep;
            slot.unint_epoch.store(next_ep, Ordering::Release);
            inner.uninterruptible_since_ms = inner.scoped_since_ms;
            slot.unint_active.store(true, Ordering::Release);
        }
        inner.uninterruptible_until_ms = encoded_until;
        inner.last_cpu = cpu_local::current_cpu_id() as u32;
        rec
    };
    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }
    Ok(())
}

/// Re-arm uninterruptible (`D`) tracking after a spurious wake inside an active
/// scoped wait, preserving the original `since_ms` and any prior one-shot trip.
#[inline]
pub fn resume_uninterruptible_wait(
    handle: &WatchdogHandle,
    since_ms: u64,
) -> Result<(), WatchdogError> {
    resume_uninterruptible_wait_inner(handle, since_ms, None)
}

/// Re-arm a bounded scoped uninterruptible wait with an explicit timer expiry
/// `until_ms`.
#[inline]
pub fn resume_uninterruptible_wait_bounded(
    handle: &WatchdogHandle,
    since_ms: u64,
    until_ms: u64,
) -> Result<(), WatchdogError> {
    resume_uninterruptible_wait_inner(handle, since_ms, Some(until_ms))
}

#[inline]
fn resume_uninterruptible_wait_inner(
    handle: &WatchdogHandle,
    since_ms: u64,
    until_ms: Option<u64>,
) -> Result<(), WatchdogError> {
    let st = state();
    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }
    let slot = &st.slots[handle.slot];
    let recovered = {
        let mut inner = slot.inner.lock();
        if !inner.active || inner.generation != handle.generation {
            return Err(WatchdogError::StaleHandle);
        }
        let rec = slot.reconcile_lockfree_clear(&mut inner);
        let target_since = if inner.scoped_since_ms != 0 {
            inner.scoped_since_ms
        } else {
            since_ms.saturating_add(1)
        };
        if inner.uninterruptible_since_ms == 0 {
            let next_ep = inner.unint_epoch.saturating_add(1);
            inner.unint_epoch = next_ep;
            slot.unint_epoch.store(next_ep, Ordering::Release);
            inner.uninterruptible_since_ms = target_since;
            slot.unint_active.store(true, Ordering::Release);
        }
        let encoded_until = until_ms.map_or(0, |u| u.saturating_add(1));
        if inner.scoped_wait_depth > 0 {
            let top = (inner.scoped_wait_depth - 1) as usize;
            if top < MAX_SCOPED_WAIT_STACK {
                inner.scoped_until_stack[top] = encoded_until;
            }
        }
        inner.uninterruptible_until_ms = encoded_until;
        inner.last_cpu = cpu_local::current_cpu_id() as u32;
        rec
    };
    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }
    Ok(())
}

/// Complete an RAII-scoped uninterruptible (`D`) wait, clearing `tripped_gen`
/// and counting a recovery once when the outermost scope exits.
#[inline]
pub fn exit_uninterruptible_wait(
    handle: &WatchdogHandle,
    now_ms: u64,
) -> Result<(), WatchdogError> {
    let st = state();
    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }
    let slot = &st.slots[handle.slot];
    let recovered = {
        let mut inner = slot.inner.lock();
        if !inner.active || inner.generation != handle.generation {
            return Err(WatchdogError::StaleHandle);
        }
        let mut rec = slot.reconcile_lockfree_clear(&mut inner);
        inner.last_seen_ms = now_ms;
        inner.last_cpu = cpu_local::current_cpu_id() as u32;
        inner.scoped_wait_depth = inner.scoped_wait_depth.saturating_sub(1);
        if inner.scoped_wait_depth == 0 {
            inner.scoped_since_ms = 0;
            inner.uninterruptible_since_ms = 0;
            inner.uninterruptible_until_ms = 0;
            inner.scoped_until_stack = [0; MAX_SCOPED_WAIT_STACK];
            slot.unint_active.store(false, Ordering::Release);
            if inner.tripped_gen == handle.generation {
                inner.tripped_gen = 0;
                rec = true;
            }
        } else {
            let top = (inner.scoped_wait_depth - 1) as usize;
            // Restore the enclosing scope's deadline (conservatively unbounded
            // `0` if nesting ever exceeds `MAX_SCOPED_WAIT_STACK`).
            inner.uninterruptible_until_ms = if top < MAX_SCOPED_WAIT_STACK {
                inner.scoped_until_stack[top]
            } else {
                0
            };
        }
        rec
    };
    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }
    Ok(())
}

/// Non-blocking wakeup hook called when a blocked task is made `Ready` (while
/// holding PCB/waitqueue locks or in hrtimer/IRQ context).
///
/// Clears `uninterruptible_since_ms` without blocking (using `try_lock()` with
/// the lock-free `cleared_epoch` fallback) so a runnable task delayed by
/// scheduler contention never false-trips as `state=D`, while preserving
/// `tripped_gen` for scoped waits until the wait loop genuinely exits.
#[inline]
pub fn try_pause_uninterruptible(handle: &WatchdogHandle) -> Result<(), WatchdogError> {
    let st = state();
    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }
    let slot = &st.slots[handle.slot];
    // Lock-free fast-path: skip lock acquisition completely for the 99.9%+ of
    // wakeups where the task is not in an uninterruptible wait.
    if !slot.unint_active.load(Ordering::Acquire) {
        return if slot.active_gen.load(Ordering::Acquire) == handle.generation {
            Ok(())
        } else {
            Err(WatchdogError::StaleHandle)
        };
    }
    let recovered = match slot.inner.try_lock() {
        Some(mut inner) => {
            if !inner.active || inner.generation != handle.generation {
                return Err(WatchdogError::StaleHandle);
            }
            let mut rec = slot.reconcile_lockfree_clear(&mut inner);
            inner.uninterruptible_since_ms = 0;
            inner.uninterruptible_until_ms = 0;
            slot.unint_active.store(false, Ordering::Release);
            if inner.scoped_wait_depth == 0 && inner.tripped_gen == handle.generation {
                inner.tripped_gen = 0;
                rec = true;
            }
            rec
        }
        None => {
            slot.clear_uninterruptible_lockfree(handle.generation, None)?;
            false
        }
    };
    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }
    Ok(())
}

/// Record that a monitored task has woken from uninterruptible wait and is
/// runnable again.
#[inline]
pub fn mark_runnable(handle: &WatchdogHandle, now_ms: u64) -> Result<(), WatchdogError> {
    heartbeat(handle, now_ms)
}

/// Record a per-CPU scheduler/user-mode/wakeup progress heartbeat for soft and
/// hard lockup detection.
///
/// Stores the timestamp with `CPU_TRIPPED_BIT` and `CPU_IDLE_BIT` cleared in a
/// single atomic release store so an observer's stale CAS cannot overwrite a
/// fresh heartbeat.
#[inline]
pub fn cpu_heartbeat(cpu_id: usize, now_ms: u64) {
    let st = state();
    let Some(slot) = st.cpu_slots.get(cpu_id) else {
        return;
    };
    // lint-fetch-add: allow (64-bit monotonic per-CPU transition sequence)
    slot.idle_seq.fetch_add(1, Ordering::AcqRel);
    let encoded = now_ms.min(CPU_TS_MASK - 1).saturating_add(1);
    slot.state.store(encoded, Ordering::Release);
}

/// Mark `cpu_id` as intentionally parked in `sti; hlt` (idle or blocked-wait
/// halt) so tickless idle does not false-trip the neighbour lockup detector.
#[inline]
pub fn cpu_enter_idle(cpu_id: usize, now_ms: u64) {
    let st = state();
    let Some(slot) = st.cpu_slots.get(cpu_id) else {
        return;
    };
    // lint-fetch-add: allow (64-bit monotonic per-CPU transition sequence)
    slot.idle_seq.fetch_add(1, Ordering::AcqRel);
    let encoded = now_ms.min(CPU_TS_MASK - 1).saturating_add(1);
    slot.state.store(CPU_IDLE_BIT | encoded, Ordering::Release);
}

/// Observe the last pre-HLT idle announcement for a runtime probe. An IRQ
/// can already be running while the idle bit is still set. As in the
/// neighbour check, reject an IRQ or a change of idle episode during the read.
/// This is an observation only, never a reason to skip a wakeup.
#[inline]
pub fn observed_idle_sequence(cpu_id: usize) -> Option<u64> {
    let slot = state().cpu_slots.get(cpu_id)?;
    let seq = slot.idle_seq.load(Ordering::Acquire);
    if slot.state.load(Ordering::Acquire) & CPU_IDLE_BIT == 0
        || cpu_local::is_cpu_in_irq(cpu_id)
        || slot.idle_seq.load(Ordering::Acquire) != seq
    {
        return None;
    }
    Some(seq)
}

/// Clear `CPU_IDLE_BIT` once if a kernel-mode timer tick interrupts a CPU that
/// was previously marked halted in `sti; hlt`.
///
/// Called strictly on `cpu_id` itself from `timer_hardirq_body` (with local
/// IRQs masked), so no concurrent local writer can race on `slot.state`.
#[inline]
pub fn cpu_exit_idle_on_tick(cpu_id: usize, now_ms: u64) {
    cpu_exit_idle_on_irq(cpu_id, || now_ms);
}

/// Retire the interrupted idle episode once, on its own CPU with IRQs
/// masked. Publish before irq_exit so a drained probe cannot reuse a
/// completed halt. This also covers timer IRQs shorter than a tick.
/// Read the clock only on an idle exit, never refresh a busy loop.
#[inline]
pub fn cpu_exit_idle_on_irq(cpu_id: usize, now_ms: impl FnOnce() -> u64) {
    let st = state();
    let Some(slot) = st.cpu_slots.get(cpu_id) else {
        return;
    };
    let raw = slot.state.load(Ordering::Acquire);
    if (raw & CPU_IDLE_BIT) != 0 {
        // lint-fetch-add: allow (64-bit monotonic per-CPU transition sequence)
        slot.idle_seq.fetch_add(1, Ordering::AcqRel);
        let encoded = now_ms().min(CPU_TS_MASK - 1).saturating_add(1);
        let _ = slot
            .state
            .compare_exchange(raw, encoded, Ordering::AcqRel, Ordering::Relaxed);
    }
}

/// Select the next online CPU strictly after `my_cpu` in `online_mask` ring
/// order (wrapping around to the lowest online CPU bit). Handles sparse CPU
/// IDs (e.g. `{0, 2}`) cleanly without probing offline slots.
#[inline]
fn next_online_neighbor(my_cpu: usize, online_mask: u64, max_cpus: usize) -> Option<usize> {
    let valid_mask = if max_cpus >= 64 {
        online_mask
    } else {
        online_mask & ((1u64 << max_cpus) - 1)
    };
    if my_cpu >= max_cpus || (valid_mask & (1u64 << my_cpu)) == 0 {
        return None;
    }
    let others = valid_mask & !(1u64 << my_cpu);
    if others == 0 {
        return None;
    }
    let higher = if my_cpu + 1 < 64 {
        others & (!0u64 << (my_cpu + 1))
    } else {
        0
    };
    Some(if higher != 0 {
        higher.trailing_zeros() as usize
    } else {
        others.trailing_zeros() as usize
    })
}

/// Check the next online neighbour CPU in `online_mask` ring order for a
/// soft/hard lockup.
///
/// Because each CPU watches its online neighbour using a hardware-backed
/// monotonic clock, a BSP wedged with interrupts disabled is detected by an AP
/// and recorded via IRQ-safe `klog::ring_only_print`.
pub fn check_neighbor_cpu_lockup_with_mask(
    my_cpu: usize,
    online_mask: u64,
    now_ms: u64,
    threshold_ms: u64,
) -> Option<(usize, u64)> {
    if threshold_ms < MIN_TIMEOUT_MS {
        return None;
    }
    let st = state();
    let target_cpu = next_online_neighbor(my_cpu, online_mask, st.cpu_slots.len())?;
    let slot = st.cpu_slots.get(target_cpu)?;
    let seq1 = slot.idle_seq.load(Ordering::Acquire);
    let raw = slot.state.load(Ordering::Acquire);
    if (raw & CPU_TRIPPED_BIT) != 0 {
        return None;
    }
    if (raw & CPU_IDLE_BIT) != 0 {
        if !cpu_local::is_cpu_in_irq(target_cpu) {
            return None;
        }
        // Target CPU woke from `hlt` into a hard-IRQ handler (e.g. a non-timer
        // device IRQ). Track how long it stays inside that exact `idle_seq`
        // episode without mutating `slot.state` (avoiding same-millisecond ABA
        // clearing a newly entered tickless idle state).
        if slot.idle_seq.load(Ordering::Acquire) != seq1 {
            return None;
        }
        if slot.irq_tripped_seq.load(Ordering::Acquire) == seq1 {
            return None;
        }
        if slot.irq_stuck_seq.load(Ordering::Acquire) != seq1 {
            slot.irq_stuck_since_ms
                .store(now_ms.saturating_add(1), Ordering::Release);
            slot.irq_stuck_seq.store(seq1, Ordering::Release);
            return None;
        }
        let encoded_since = slot.irq_stuck_since_ms.load(Ordering::Acquire);
        if encoded_since == 0 {
            return None;
        }
        let overdue = now_ms.saturating_sub(encoded_since - 1);
        if overdue < threshold_ms {
            return None;
        }
        if !cpu_local::is_cpu_in_irq(target_cpu) || slot.idle_seq.load(Ordering::Acquire) != seq1 {
            return None;
        }
        if slot.irq_tripped_seq.swap(seq1, Ordering::AcqRel) == seq1 {
            return None;
        }
        klog::ring_only_print(format_args!(
            "[watchdog] soft/hard lockup suspected: cpu={} silent={}ms threshold={}ms observer_cpu={}\n",
            target_cpu, overdue, threshold_ms, my_cpu
        ));
        return Some((target_cpu, overdue));
    }
    let encoded = raw & CPU_TS_MASK;
    if encoded == 0 {
        // Target CPU is online in `online_mask` but has never recorded a
        // heartbeat yet. Seed its baseline timestamp once via CAS so an online
        // CPU that wedges before its first heartbeat is still caught after
        // `threshold_ms` instead of being skipped forever.
        let seed = now_ms.min(CPU_TS_MASK - 1).saturating_add(1);
        let _ = slot
            .state
            .compare_exchange(raw, seed, Ordering::AcqRel, Ordering::Relaxed);
        return None;
    }
    let last_ms = encoded - 1;
    let overdue = now_ms.saturating_sub(last_ms);
    if overdue < threshold_ms {
        return None;
    }
    // Atomically mark tripped ONLY if `target_cpu` has not recorded a newer
    // heartbeat since `raw` was loaded; a racing `cpu_heartbeat` changes `raw`
    // and aborts this CAS cleanly.
    if slot
        .state
        .compare_exchange(
            raw,
            raw | CPU_TRIPPED_BIT,
            Ordering::AcqRel,
            Ordering::Relaxed,
        )
        .is_err()
    {
        return None;
    }
    klog::ring_only_print(format_args!(
        "[watchdog] soft/hard lockup suspected: cpu={} silent={}ms threshold={}ms observer_cpu={}\n",
        target_cpu, overdue, threshold_ms, my_cpu
    ));
    Some((target_cpu, overdue))
}

/// 1 Hz rate-limited wrapper around [`check_neighbor_cpu_lockup_with_mask`]
/// intended for per-CPU timer IRQ handlers so 999/1000 ticks touch only `my_cpu`'s
/// own cache line.
#[inline]
pub fn poll_neighbor_cpu_lockup(
    my_cpu: usize,
    online_mask: u64,
    now_ms: u64,
    threshold_ms: u64,
) -> Option<(usize, u64)> {
    let st = state();
    let my_slot = st.cpu_slots.get(my_cpu)?;
    let next_due = my_slot.next_neighbor_check_ms.load(Ordering::Acquire);
    if now_ms < next_due {
        return None;
    }
    let next_target = now_ms.saturating_add(WATCHDOG_POLL_INTERVAL_MS);
    if my_slot
        .next_neighbor_check_ms
        .compare_exchange(next_due, next_target, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return None;
    }
    check_neighbor_cpu_lockup_with_mask(my_cpu, online_mask, now_ms, threshold_ms)
}

/// Check the neighbour CPU for a soft/hard lockup.
///
/// Uses `cpu_local::online_cpu_mask()` when consistent with `online_cpus` and
/// `my_cpu` (supporting sparse online CPU IDs), falling back to a dense
/// `0..online_cpus` mask for standalone hosted tests.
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
    let max_cpus = st.cpu_slots.len();
    let live_mask = cpu_local::online_cpu_mask();
    let mask = if my_cpu < max_cpus
        && (live_mask & (1u64 << my_cpu)) != 0
        && live_mask.count_ones() as usize == online_cpus
    {
        live_mask
    } else {
        let n = online_cpus.min(max_cpus);
        if n >= 64 {
            u64::MAX
        } else {
            (1u64 << n) - 1
        }
    };
    check_neighbor_cpu_lockup_with_mask(my_cpu, mask, now_ms, threshold_ms)
}

/// Non-blocking heartbeat for IRQ-disabled scheduler context-switch paths.
///
/// Uses `inner.try_lock()` so a stalled remote lock holder can never freeze
/// another CPU mid-switch. On contention, falls back to the lock-free
/// `cleared_epoch` marker so any active uninterruptible-wait timestamp is still
/// cleared without blocking.
#[inline]
pub fn try_heartbeat(handle: &WatchdogHandle, now_ms: u64) -> Result<bool, WatchdogError> {
    let st = state();

    if handle.slot >= st.slots.len() {
        return Err(WatchdogError::StaleHandle);
    }

    let slot = &st.slots[handle.slot];
    let (locked, recovered) = match slot.inner.try_lock() {
        Some(mut inner) => {
            if !inner.active || inner.generation != handle.generation {
                return Err(WatchdogError::StaleHandle);
            }
            let mut rec = slot.reconcile_lockfree_clear(&mut inner);
            if now_ms >= inner.last_seen_ms {
                inner.last_seen_ms = now_ms;
                inner.last_cpu = cpu_local::current_cpu_id() as u32;
            }
            inner.uninterruptible_since_ms = 0;
            inner.uninterruptible_until_ms = 0;
            slot.unint_active.store(false, Ordering::Release);
            if inner.scoped_wait_depth == 0 && inner.tripped_gen == handle.generation {
                inner.tripped_gen = 0;
                rec = true;
            }
            (true, rec)
        }
        None => {
            let cpu = cpu_local::current_cpu_id() as u32;
            slot.clear_uninterruptible_lockfree(handle.generation, Some((now_ms, cpu)))?;
            (false, false)
        }
    };

    if recovered {
        increment_counter(TraceCounter::WatchdogRecoveries, 1);
    }

    Ok(locked)
}

/// Non-blocking, IRQ-safe heartbeat delegating to [`try_heartbeat`].
///
/// Never acquires a blocking spinlock so callers in hard-IRQ, NMI-adjacent, or
/// IRQ-disabled context can invoke it safely without risk of self-deadlock.
#[inline]
pub fn heartbeat(handle: &WatchdogHandle, now_ms: u64) -> Result<(), WatchdogError> {
    try_heartbeat(handle, now_ms).map(|_| ())
}

// At the deadline the task trips, with zero excess time.
fn overdue_ms(now: u64, last: u64, timeout: u64) -> Option<u64> {
    now.saturating_sub(last).checked_sub(timeout)
}

#[cfg(test)]
#[test]
fn overdue_is_measured_from_deadline() {
    assert_eq!(overdue_ms(9_000, 10_000, 1_000), None);
    assert_eq!(overdue_ms(10_999, 10_000, 1_000), None);
    assert_eq!(overdue_ms(11_000, 10_000, 1_000), Some(0));
    assert_eq!(overdue_ms(11_250, 10_000, 1_000), Some(250));
    assert_eq!(overdue_ms(u64::MAX, u64::MAX - 1, 2), None);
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

    let slot_count = st.slots.len();
    let start = st.poll_cursor.load(Ordering::Relaxed) % slot_count;
    let mut next_cursor = start;
    let mut tripped_count = 0;

    for offset in 0..slot_count {
        // Bound trips per 1 Hz poll to `MAX_HANG_LOGS_PER_POLL` BEFORE marking
        // additional slots tripped so every hung task receives its klog
        // diagnostic (remaining overdue tasks are resumed round-robin on the
        // next 1 Hz tick, preventing starvation of higher-index slots).
        if tripped_count >= MAX_HANG_LOGS_PER_POLL {
            break;
        }

        let idx = (start + offset) % slot_count;
        next_cursor = (idx + 1) % slot_count;
        let slot = &st.slots[idx];

        #[cfg(test)]
        TEST_POLL_SLOT_VISITS.fetch_add(1, Ordering::Relaxed);

        // Lock-free pre-filter: skip inactive slots without acquiring the leaf lock.
        if !slot.active_hint.load(Ordering::Acquire) {
            continue;
        }

        // IRQ-safe non-blocking acquisition: if a process-context caller on this
        // or another CPU is mid-transition on this slot, skip it for this 1 Hz
        // tick rather than spinning in hard IRQ.
        let (recovered, trip_info) = {
            let Some(mut inner) = slot.inner.try_lock() else {
                continue;
            };
            if !inner.active {
                continue;
            }
            let rec = slot.reconcile_lockfree_clear(&mut inner);
            if inner.uninterruptible_since_ms == 0 || inner.timeout_ms == 0 {
                (rec, None)
            } else if inner.uninterruptible_until_ms != 0
                && now_ms >= inner.uninterruptible_until_ms - 1
            {
                // Bounded fallback sleep timer has already expired; the task
                // is runnable waiting for CPU dispatch, not stuck in `state=D`.
                (rec, None)
            } else if inner.tripped_gen == inner.generation {
                (rec, None)
            } else {
                let since_ms = inner.uninterruptible_since_ms - 1;
                if let Some(overdue) = overdue_ms(now_ms, since_ms, inner.timeout_ms) {
                    inner.tripped_gen = inner.generation;
                    (
                        rec,
                        Some((
                            inner.task_id,
                            overdue,
                            inner.timeout_ms,
                            inner.last_cpu as u64,
                        )),
                    )
                } else {
                    (rec, None)
                }
            }
        };

        if recovered {
            increment_counter(TraceCounter::WatchdogRecoveries, 1);
        }

        let Some((task_id, overdue, timeout, last_cpu)) = trip_info else {
            continue;
        };

        tripped_count += 1;
        increment_counter(TraceCounter::WatchdogTrips, 1);

        // Always record a bounded, IRQ-safe diagnostic in the klog ring
        // (never blocking on serial console backpressure in timer hard IRQ)
        // regardless of whether `watchdog.hung_task` tracepoint is enabled.
        klog::ring_only_print(format_args!(
            "[watchdog] hung task pid={} state=D overdue={}ms timeout={}ms cpu={}\n",
            task_id, overdue, timeout, last_cpu
        ));

        // Fire the hung_task tracepoint (timestamp normalized to nanoseconds)
        let _ = TRACE_WATCHDOG_HANG.emit(
            now_ms.saturating_mul(1_000_000),
            &[task_id, overdue, timeout, last_cpu],
        );
    }

    st.poll_cursor.store(next_cursor, Ordering::Relaxed);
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
        if !slot.active_hint.load(Ordering::Acquire) {
            continue;
        }

        let (recovered, snap) = {
            let mut inner = slot.inner.lock();
            if !inner.active {
                continue;
            }
            let rec = slot.reconcile_lockfree_clear(&mut inner);
            (rec, *inner)
        };
        if recovered {
            increment_counter(TraceCounter::WatchdogRecoveries, 1);
        }

        let tripped = snap.tripped_gen == snap.generation && snap.generation != 0;
        let overdue = if snap.uninterruptible_since_ms != 0
            && snap.timeout_ms != 0
            && (snap.uninterruptible_until_ms == 0 || now_ms < snap.uninterruptible_until_ms - 1)
        {
            overdue_ms(now_ms, snap.uninterruptible_since_ms - 1, snap.timeout_ms).unwrap_or(0)
        } else {
            0
        };

        out.push(WatchdogEvent {
            task_id: snap.task_id,
            last_seen_ms: snap.last_seen_ms,
            timeout_ms: snap.timeout_ms,
            overdue_ms: overdue,
            cpu: snap.last_cpu,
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

    pub(super) static WATCHDOG_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(super) fn reset_watchdog_state_for_test() {
        let st = state();
        let _guard = st.alloc_guard.lock();
        for slot in st.slots.iter() {
            slot.clear();
        }
        for cpu in st.cpu_slots.iter() {
            cpu.state.store(0, Ordering::Release);
            cpu.next_neighbor_check_ms.store(0, Ordering::Release);
            cpu.idle_seq.store(1, Ordering::Release);
            cpu.irq_stuck_seq.store(0, Ordering::Release);
            cpu.irq_stuck_since_ms.store(0, Ordering::Release);
            cpu.irq_tripped_seq.store(0, Ordering::Release);
        }
        st.active_count.store(0, Ordering::Release);
        st.next_slot_hint.store(0, Ordering::Release);
        st.poll_cursor.store(0, Ordering::Release);
        st.next_poll_ms.store(0, Ordering::Release);
        TEST_POLL_SLOT_VISITS.store(0, Ordering::Release);
    }

    #[test]
    fn observed_idle_sequence_tracks_arm_irq_tick_and_heartbeat() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();
        let cpu = cpu_local::current_cpu_id();
        assert_eq!(observed_idle_sequence(cpu_local::MAX_CPUS), None);
        assert_eq!(observed_idle_sequence(cpu), None);
        cpu_enter_idle(cpu, 42);
        let first = observed_idle_sequence(cpu).unwrap();
        cpu_local::current_cpu().irq_enter();
        let in_irq = observed_idle_sequence(cpu);
        cpu_local::current_cpu().irq_exit();
        assert_eq!(in_irq, None);
        cpu_exit_idle_on_tick(cpu, 42);
        assert_eq!(observed_idle_sequence(cpu), None);
        cpu_enter_idle(cpu, 42);
        assert_ne!(observed_idle_sequence(cpu).unwrap(), first);
        cpu_heartbeat(cpu, 42);
        assert_eq!(observed_idle_sequence(cpu), None);
        reset_watchdog_state_for_test();
    }

    #[test]
    fn sub_tick_timer_retires_idle_before_irq_exit_without_refreshing_busy_cpus() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();
        let cpu = cpu_local::current_cpu_id();
        cpu_enter_idle(cpu, 42);
        assert!(observed_idle_sequence(cpu).is_some());
        cpu_local::current_cpu().irq_enter();
        cpu_exit_idle_on_irq(cpu, || 42);
        cpu_local::current_cpu().irq_exit();
        // Still the same millisecond and HLT has not published its exit.
        assert_eq!(observed_idle_sequence(cpu), None);
        let slot = &state().cpu_slots[cpu];
        let seq = slot.idle_seq.load(Ordering::Acquire);
        cpu_exit_idle_on_irq(cpu, || panic!("busy CPU must not refresh"));
        assert_eq!(slot.idle_seq.load(Ordering::Acquire), seq);
        reset_watchdog_state_for_test();
    }

    #[test]
    fn probe_reschedule_cannot_rearm_a_consumed_halt_before_its_heartbeat() {
        let _lock = WATCHDOG_TEST_LOCK.lock();
        reset_watchdog_state_for_test();
        let cpu = cpu_local::current_cpu_id();
        // A timer won the original halt. Its late reschedule IPI interrupts
        // a new halt before the BSP has finished draining that attempt.
        cpu_enter_idle(cpu, 42);
        cpu_exit_idle_on_tick(cpu, 42);
        cpu_heartbeat(cpu, 42);
        cpu_enter_idle(cpu, 42);
        let interrupted = observed_idle_sequence(cpu).unwrap();
        cpu_local::current_cpu().irq_enter();
        cpu_exit_idle_on_irq(cpu, || 42);
        cpu_local::current_cpu().irq_exit();
        // The CPU has left the IRQ but has not yet run its HLT cleanup.
        assert_eq!(observed_idle_sequence(cpu), None);
        cpu_exit_idle_on_irq(cpu, || panic!("busy CPU must not refresh"));
        cpu_heartbeat(cpu, 42);
        assert_eq!(observed_idle_sequence(cpu), None);
        cpu_enter_idle(cpu, 42);
        assert_ne!(observed_idle_sequence(cpu).unwrap(), interrupted);
        reset_watchdog_state_for_test();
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
        // Even if a stale `tripped_gen = h1.generation` were present in the
        // slot, `h2` must still trip normally once its own uninterruptible wait
        // exceeds timeout.
        state().slots[h2.slot].inner.lock().tripped_gen = h1.generation;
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

#[cfg(test)]
#[path = "regression_tests/watchdog_races.rs"]
mod watchdog_race_regression_tests;
