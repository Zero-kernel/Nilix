//! Per-CPU Kernel Counters
//!
//! Provides low-overhead atomic counters for kernel hot paths. Counters are
//! maintained per-CPU to avoid cache line contention on multi-core systems.
//!
//! # Design
//!
//! - **Lock-free increments**: Each CPU has its own counter array accessed via
//!   `CpuLocal`. Increments are single atomic fetch-add operations with
//!   `Relaxed` ordering (no inter-CPU synchronization needed for incrementing).
//!
//! - **Aggregated snapshots**: The [`snapshot_counters`] function iterates all
//!   CPU slots and sums the values. This is slower but provides a consistent
//!   global view. Snapshots are guarded by the read guard from the parent module.
//!
//! # IRQ Safety
//!
//! All operations are safe to call from IRQ context. The per-CPU design means
//! there's no lock contention with other CPUs, and atomics don't require
//! disabling interrupts.

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::{ensure_metrics_read_allowed, TraceError};

// ============================================================================
// Constants
// ============================================================================

/// Number of defined trace counters. Matches [`TraceCounter`] variants.
pub const TRACE_COUNTER_COUNT: usize = 15;

// ============================================================================
// Counter Enumeration
// ============================================================================

/// Predefined kernel counters for hot paths.
///
/// Each counter is tracked per-CPU and aggregated on demand via
/// [`snapshot_counters`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TraceCounter {
    /// Total system call entries.
    SyscallEntry = 0,
    /// System call exits (after audit/LSM).
    SyscallExit = 1,
    /// System calls denied by seccomp/LSM.
    SyscallDenied = 2,
    /// Page fault exceptions handled.
    PageFaults = 3,
    /// IPC messages sent/received.
    IpcMessages = 4,
    /// Context switches performed.
    ContextSwitches = 5,
    /// Timer ticks processed by scheduler.
    SchedulerTicks = 6,
    /// Total hardware interrupts handled.
    Interrupts = 7,
    /// Tracepoints successfully emitted.
    TracepointsEmitted = 8,
    /// Tracepoints dropped (too many args, etc.).
    TracepointsDropped = 9,
    /// Watchdog timeout trips detected.
    WatchdogTrips = 10,
    /// Watchdog recoveries (heartbeat after trip).
    WatchdogRecoveries = 11,
    /// Copy-on-write page faults.
    CowFaults = 12,
    /// Memory allocation failures.
    AllocFailures = 13,
    /// Custom counter for module use.
    Custom0 = 14,
}

/// Human-readable counter names for diagnostics/procfs export.
const COUNTER_NAMES: [&str; TRACE_COUNTER_COUNT] = [
    "syscall.entry",
    "syscall.exit",
    "syscall.denied",
    "mm.page_faults",
    "ipc.messages",
    "sched.context_switches",
    "sched.ticks",
    "interrupts",
    "tracepoints.emitted",
    "tracepoints.dropped",
    "watchdog.trips",
    "watchdog.recoveries",
    "mm.cow_faults",
    "mm.alloc_failures",
    "custom0",
];

/// Get the human-readable name for a counter.
#[inline]
pub fn counter_name(counter: TraceCounter) -> &'static str {
    COUNTER_NAMES[counter as usize]
}

// ============================================================================
// Per-CPU Counter Storage
// ============================================================================

/// Per-CPU counter array. Each CPU has its own cache-line-aligned static `.bss`
/// slot so hot-path increments avoid `Once` / heap indirection and false sharing.
#[repr(align(64))]
struct PerCpuCounters {
    counts: [AtomicU64; TRACE_COUNTER_COUNT],
}

impl PerCpuCounters {
    /// Create a zeroed counter array at compile time.
    const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; TRACE_COUNTER_COUNT],
        }
    }

    /// Increment a counter by delta (lock-free, IRQ-safe).
    ///
    /// R89-4 NOTE: Uses wrapping add for performance. 64-bit counters would
    /// require 2^64 increments to wrap (~18 quintillion events), which is
    /// impractical at any realistic event rate. If saturating semantics
    /// are ever needed, use fetch_update with saturating_add at cost of CAS loop.
    #[inline]
    fn add(&self, counter: TraceCounter, delta: u64) {
        #[cfg(all(target_os = "none", target_arch = "x86_64"))]
        {
            // SAFETY: Each CPU increments strictly its own `PER_CPU_COUNTERS[cpu]`
            // slot. On bare-metal x86-64, a single non-LOCK `add qword ptr [ptr], delta`
            // is architecturally atomic with respect to local interrupts on the
            // same CPU and visible to remote `Acquire` snapshots under x86 TSO,
            // avoiding the ~25 ns `LOCK XADD` barrier twice per syscall.
            // Note: `add` modifies EFLAGS, so `preserves_flags` MUST NOT be set.
            let ptr = self.counts[counter as usize].as_ptr();
            unsafe {
                core::arch::asm!(
                    "add qword ptr [{ptr}], {delta}",
                    ptr = in(reg) ptr,
                    delta = in(reg) delta,
                    options(nostack),
                );
            }
        }
        #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
        {
            self.counts[counter as usize].fetch_add(delta, Ordering::Relaxed);
        }
    }

    /// Reset a single counter to zero.
    fn reset_single(&self, counter: TraceCounter) {
        self.counts[counter as usize].store(0, Ordering::Relaxed);
    }

    /// Reset all counters to zero.
    fn reset_all(&self) {
        for c in &self.counts {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// Snapshot all counters with Acquire ordering for cross-CPU visibility.
    fn snapshot(&self) -> [u64; TRACE_COUNTER_COUNT] {
        let mut out = [0u64; TRACE_COUNTER_COUNT];
        for (idx, c) in self.counts.iter().enumerate() {
            out[idx] = c.load(Ordering::Acquire);
        }
        out
    }
}

// Safety: PerCpuCounters only contains atomics, which are Send+Sync
unsafe impl Send for PerCpuCounters {}
unsafe impl Sync for PerCpuCounters {}

/// Global per-CPU counter storage in static `.bss` (zero `Once`/heap indirection).
static PER_CPU_COUNTERS: [PerCpuCounters; cpu_local::MAX_CPUS] =
    [const { PerCpuCounters::new() }; cpu_local::MAX_CPUS];

/// M4-1 (force-init): retained as a no-op hook for BSP init compatibility.
/// `PER_CPU_COUNTERS` now lives in static `.bss`, so IRQ-context counter
/// increments can never trigger lazy heap allocation.
#[inline]
pub fn force_init_per_cpu_counters() {}

// ============================================================================
// Public API
// ============================================================================

/// Increment a kernel counter on the current CPU.
///
/// This is the hot-path entry point: direct per-CPU `.bss` slot lookup with
/// zero lock contention and safe to call from any context including IRQ handlers.
///
/// # Arguments
///
/// * `counter` - Which counter to increment
/// * `delta` - Amount to add (typically 1)
///
/// # Example
///
/// ```rust,ignore
/// // In syscall entry handler:
/// increment_counter(TraceCounter::SyscallEntry, 1);
/// ```
#[inline]
pub fn increment_counter(counter: TraceCounter, delta: u64) {
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    PER_CPU_COUNTERS[cpu].add(counter, delta);
}

/// Reset a specific counter across all CPUs, or reset all counters.
///
/// This is NOT lock-free (iterates CPUs) and should only be used for
/// administrative purposes, not in hot paths.
///
/// # Arguments
///
/// * `counter` - Specific counter to reset, or `None` to reset all
pub fn reset_counter(counter: Option<TraceCounter>) {
    let max = cpu_local::max_cpus().min(cpu_local::MAX_CPUS);
    match counter {
        Some(c) => {
            for slot in &PER_CPU_COUNTERS[..max] {
                slot.reset_single(c);
            }
        }
        None => {
            for slot in &PER_CPU_COUNTERS[..max] {
                slot.reset_all();
            }
        }
    }
}

// ============================================================================
// Snapshot Types
// ============================================================================

/// Counter values for a single CPU.
#[derive(Clone, Debug)]
pub struct CpuCounterSnapshot {
    /// CPU index (0-based).
    pub cpu: usize,
    /// Counter values indexed by [`TraceCounter`].
    pub counts: [u64; TRACE_COUNTER_COUNT],
}

/// Aggregated counter snapshot across all CPUs.
#[derive(Clone, Debug)]
pub struct TraceCounterSnapshot {
    /// Sum of each counter across all CPUs.
    pub total: [u64; TRACE_COUNTER_COUNT],
    /// Per-CPU breakdown for debugging/monitoring.
    pub per_cpu: Vec<CpuCounterSnapshot>,
}

impl TraceCounterSnapshot {
    /// Get total count for a specific counter.
    #[inline]
    pub fn get(&self, counter: TraceCounter) -> u64 {
        self.total[counter as usize]
    }

    /// Iterate over all counters with names.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        COUNTER_NAMES
            .iter()
            .copied()
            .zip(self.total.iter().copied())
    }
}

/// Aggregate counters across all CPUs.
///
/// This function is guarded by the read guard installed via
/// [`install_read_guard`](crate::install_read_guard).
///
/// # Returns
///
/// A snapshot containing both the aggregate totals and per-CPU breakdown.
///
/// # Errors
///
/// Returns [`TraceError::AccessDenied`] if the read guard denies access.
///
/// # Example
///
/// ```rust,ignore
/// if let Ok(snapshot) = trace::snapshot_counters() {
///     kprintln!("Total syscalls: {}", snapshot.get(TraceCounter::SyscallEntry));
///     for (name, value) in snapshot.iter() {
///         kprintln!("  {}: {}", name, value);
///     }
/// }
/// ```
pub fn snapshot_counters() -> Result<TraceCounterSnapshot, TraceError> {
    ensure_metrics_read_allowed()?;

    let mut total = [0u64; TRACE_COUNTER_COUNT];
    let mut per_cpu = Vec::new();

    let max = cpu_local::max_cpus().min(cpu_local::MAX_CPUS);
    for (cpu, slot) in PER_CPU_COUNTERS[..max].iter().enumerate() {
        let counts = slot.snapshot();
        for (idx, val) in counts.iter().enumerate() {
            total[idx] = total[idx].saturating_add(*val);
        }
        per_cpu.push(CpuCounterSnapshot { cpu, counts });
    }

    Ok(TraceCounterSnapshot { total, per_cpu })
}
