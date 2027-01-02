//! Timer-driven PC (Program Counter) Sampling Profiler
//!
//! Provides hardware-assisted profiling by sampling the instruction pointer (RIP)
//! at regular timer intervals. Samples are stored in per-CPU ring buffers to avoid
//! cache line contention.
//!
//! # Design
//!
//! - **Lock-free write path**: Each CPU has a cache-line-aligned ring in static
//!   storage. Only that CPU's timer ISR writes it, using seqlock publishing for
//!   safe concurrent reads.
//!
//! - **Drop-oldest semantics**: When a ring is full, the oldest sample is
//!   overwritten. This ensures bounded memory usage regardless of sampling rate.
//!
//! - **Guarded export**: Snapshot/control APIs are protected by the read guard
//!   from the parent module, requiring `CAP_TRACE_READ` or equivalent.
//!
//! # IRQ Safety
//!
//! The [`record_pc_sample`] function is safe to call from IRQ context. It performs
//! no locking, lazy initialization or allocation.
//!
//! # Usage
//!
//! ```rust,ignore
//! // Start profiling (clears buffers)
//! trace::start_profiler()?;
//!
//! // ... workload runs, timer samples are collected ...
//!
//! // Retrieve samples (drains buffers)
//! let snapshot = trace::snapshot_profiler()?;
//! for sample in &snapshot.samples {
//!     kprintln!("CPU{}: pid={} rip=0x{:x}", sample.cpu, sample.pid, sample.rip);
//! }
//!
//! // Stop profiling
//! trace::stop_profiler()?;
//! ```

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::{ensure_metrics_read_allowed, TraceError};

// ============================================================================
// Constants
// ============================================================================

/// Number of samples per CPU ring buffer before overwriting oldest.
///
/// 1024 samples at 1ms tick rate = ~1 second of history per CPU.
/// Adjust based on memory constraints and desired capture window.
pub const PROFILER_RING_CAPACITY: usize = 1024;

// ============================================================================
// Sample Types
// ============================================================================

/// Single PC sample captured from the timer tick.
///
/// Kept small (32 bytes) to minimize cache impact during high-frequency sampling.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct ProfilerSample {
    /// Monotonic time in nanoseconds (derived from ms * 1_000_000).
    pub timestamp_ns: u64,
    /// Current PID (0 if idle or no current process).
    pub pid: u64,
    /// Instruction pointer at sample time.
    pub rip: u64,
    /// CPU that captured the sample.
    pub cpu: u32,
    /// Reserved for future use (alignment padding).
    _reserved: u32,
}

/// Aggregated snapshot of samples across all CPUs.
///
/// Samples are ordered per-CPU (oldest to newest within each CPU),
/// but interleaving between CPUs is not guaranteed.
#[derive(Clone, Debug)]
pub struct ProfilerSnapshot {
    /// All collected samples across all CPUs.
    pub samples: Vec<ProfilerSample>,
}

impl ProfilerSnapshot {
    /// Total number of samples in this snapshot.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Check if snapshot is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Iterate over samples.
    pub fn iter(&self) -> impl Iterator<Item = &ProfilerSample> {
        self.samples.iter()
    }
}

// ============================================================================
// Ring Buffer Implementation
// ============================================================================

/// Single ring slot with lock-free atomic seqlock publishing.
///
/// All payload fields are stored as atomics so concurrent timer-ISR writes and
/// snapshot reads never form a Rust data race (`UnsafeCell` non-atomic UB).
struct SampleSlot {
    /// Sequence number: even = stable, odd = write in progress.
    seq: AtomicU64,
    timestamp_ns: AtomicU64,
    pid: AtomicU64,
    rip: AtomicU64,
    cpu: AtomicU32,
}

impl SampleSlot {
    /// Create a new empty slot.
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            timestamp_ns: AtomicU64::new(0),
            pid: AtomicU64::new(0),
            rip: AtomicU64::new(0),
            cpu: AtomicU32::new(0),
        }
    }

    /// Tie each even sequence to its logical position. A stable slot can
    /// already belong to the next lap when an in-flight IRQ overwrites it.
    #[inline]
    fn committed_seq(position: usize) -> u64 {
        (position as u64).wrapping_add(1).wrapping_mul(2)
    }

    /// Only this CPU's timer ISR publishes to the ring.
    #[inline]
    fn store(&self, position: usize, sample: ProfilerSample) {
        let seq = Self::committed_seq(position);
        self.seq.store(seq | 1, Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        self.timestamp_ns
            .store(sample.timestamp_ns, Ordering::Relaxed);
        self.pid.store(sample.pid, Ordering::Relaxed);
        self.rip.store(sample.rip, Ordering::Relaxed);
        self.cpu.store(sample.cpu, Ordering::Relaxed);
        self.seq.store(seq, Ordering::Release);
    }

    /// The reader acquired the published head, so an odd or mismatched
    /// sequence means this position has been lost. Retrying cannot recover it.
    #[inline]
    fn load_stable(&self, position: usize) -> Option<ProfilerSample> {
        let expected = Self::committed_seq(position);
        if self.seq.load(Ordering::Acquire) != expected {
            return None;
        }
        let sample = ProfilerSample {
            timestamp_ns: self.timestamp_ns.load(Ordering::Relaxed),
            pid: self.pid.load(Ordering::Relaxed),
            rip: self.rip.load(Ordering::Relaxed),
            cpu: self.cpu.load(Ordering::Relaxed),
            _reserved: 0,
        };
        // Order payload reads before the closing sequence check.
        core::sync::atomic::fence(Ordering::Acquire);
        (self.seq.load(Ordering::Acquire) == expected).then_some(sample)
    }
}

/// Per-CPU ring buffer for PC samples.
///
/// Uses monotonic head/tail counters that wrap via modulo indexing.
/// This avoids complex wrap-around logic in the hot path.
#[repr(align(64))]
struct SampleRing {
    /// Next write position (monotonically increasing).
    head: AtomicUsize,
    /// First undrained position. Only the serialized control path updates it.
    tail: AtomicUsize,
    /// Fixed-size array of sample slots.
    slots: [SampleSlot; PROFILER_RING_CAPACITY],
}

impl SampleRing {
    /// Create a new empty ring buffer.
    const fn new() -> Self {
        Self {
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            slots: [const { SampleSlot::new() }; PROFILER_RING_CAPACITY],
        }
    }

    /// Push a sample, overwriting oldest on overflow.
    ///
    /// # IRQ Safety
    ///
    /// Lock-free, single-producer safe. Only the timer ISR on this CPU calls push.
    #[inline]
    fn push(&self, sample: ProfilerSample) {
        let head = self.head.load(Ordering::Relaxed);
        self.slots[head % PROFILER_RING_CAPACITY].store(head, sample);
        self.head.store(head.wrapping_add(1), Ordering::Release);
    }

    /// Drain the newest ringful in order. Clamping at read time lets the
    /// producer overwrite old slots without touching the consumer's tail.
    fn drain_into(&self, out: &mut Vec<ProfilerSample>) {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let available = head.wrapping_sub(tail).min(PROFILER_RING_CAPACITY);
        if available == 0 {
            return;
        }

        // Reserve at most one ring's worth of additional space before consuming
        // anything. On failure keep this CPU's samples for a later snapshot.
        if out.try_reserve_exact(available).is_err() {
            return;
        }

        let first = head.wrapping_sub(available);
        for offset in 0..available {
            let position = first.wrapping_add(offset);
            let slot = &self.slots[position % PROFILER_RING_CAPACITY];
            if let Some(sample) = slot.load_stable(position) {
                out.push(sample);
            }
        }
        self.tail.store(head, Ordering::Relaxed);
    }

    /// Discard published samples without rewinding the producer's head.
    /// An IRQ that already observed the enable flag can still be finishing.
    fn reset(&self) {
        self.tail
            .store(self.head.load(Ordering::Acquire), Ordering::Relaxed);
    }
}

// ============================================================================
// Global State
// ============================================================================

/// Global profiler enable flag.
///
/// When false, [`record_pc_sample`] returns immediately without recording.
static PROFILER_ENABLED: AtomicBool = AtomicBool::new(false);

/// Mutex serializing profiler control-plane operations.
///
/// Prevents races between concurrent `start_profiler`, `stop_profiler`, and
/// `snapshot_profiler` calls. Without this, `snapshot_profiler`'s
/// `swap(false)` / restore-if-was-enabled pattern can clobber a concurrent
/// `stop_profiler`: stop stores `false`, snapshot restores `true`.
///
/// The timer ISR only checks the enable flag and never takes this lock.
static PROFILER_CONTROL_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Zero-initialized in .bss. One ring exceeds a task stack, and allocating
/// all rings lazily would exceed the 1x normal heap, possibly on an IRQ.
static PROFILER_RINGS: [SampleRing; cpu_local::MAX_CPUS] =
    [const { SampleRing::new() }; cpu_local::MAX_CPUS];

// ============================================================================
// Public API
// ============================================================================

/// Record a PC sample from the timer interrupt.
///
/// This is the hot-path entry point called from the timer ISR. When profiling
/// is disabled, this function performs a single atomic load and returns.
///
/// # Arguments
///
/// * `timestamp_ns` - Monotonic timestamp in nanoseconds
/// * `pid` - Current process ID (0 if idle/unknown)
/// * `rip` - Instruction pointer at sample time
///
/// # IRQ Safety
///
/// This function is lock-free and safe to call from any context including IRQ.
#[inline]
pub fn record_pc_sample(timestamp_ns: u64, pid: u64, rip: u64) {
    // Fast path: single atomic load when disabled
    if !PROFILER_ENABLED.load(Ordering::Acquire) {
        return;
    }

    // Never alias an unregistered AP to the BSP's single-producer ring.
    let Some(cpu_idx) = cpu_local::try_current_registered_online_cpu_id() else {
        return;
    };
    PROFILER_RINGS[cpu_idx].push(ProfilerSample {
        timestamp_ns,
        pid,
        rip,
        cpu: cpu_idx as u32,
        _reserved: 0,
    });
}

/// Check if the profiler is currently enabled.
#[inline]
pub fn profiler_enabled() -> bool {
    PROFILER_ENABLED.load(Ordering::Acquire)
}

/// Start the profiler and clear all per-CPU buffers.
///
/// Samples will be recorded at each timer tick until [`stop_profiler`] is called.
///
/// # Errors
///
/// Returns [`TraceError::AccessDenied`] if the read guard denies access.
pub fn start_profiler() -> Result<(), TraceError> {
    ensure_metrics_read_allowed()?;

    // Serialize control-plane operations
    let _guard = PROFILER_CONTROL_LOCK.lock();

    // Reset every ring, including CPUs that may come online later.
    PROFILER_ENABLED.store(false, Ordering::Release);
    for ring in &PROFILER_RINGS {
        ring.reset();
    }

    // Enable sampling
    PROFILER_ENABLED.store(true, Ordering::Release);

    Ok(())
}

/// Stop the profiler.
///
/// Buffered samples and any in-flight timer write remain available for
/// [`snapshot_profiler`] until the profiler is restarted.
///
/// # Errors
///
/// Returns [`TraceError::AccessDenied`] if the read guard denies access.
pub fn stop_profiler() -> Result<(), TraceError> {
    ensure_metrics_read_allowed()?;

    // Serialize control-plane operations
    let _guard = PROFILER_CONTROL_LOCK.lock();

    PROFILER_ENABLED.store(false, Ordering::Release);
    Ok(())
}

/// Drain online CPUs' ring buffers into a single snapshot.
///
/// Temporarily pauses sampling during the drain to ensure consistency,
/// then restores the previous enable state.
///
/// # Returns
///
/// Samples are grouped by CPU (oldest to newest within each CPU). If the
/// output cannot grow, the affected ring is left undrained for a later call.
///
/// # Errors
///
/// Returns [`TraceError::AccessDenied`] if the read guard denies access.
///
/// # R91-3 FIX
///
/// The control lock prevents a concurrent `stop_profiler` from being
/// clobbered by the restore-if-was-enabled logic.
pub fn snapshot_profiler() -> Result<ProfilerSnapshot, TraceError> {
    ensure_metrics_read_allowed()?;

    // Serialize control-plane operations.
    // Lock held for the entire swap-drain-restore sequence to prevent
    // concurrent start/stop from interfering.
    let _guard = PROFILER_CONTROL_LOCK.lock();

    // Pause new samples. Slot sequences detect any in-flight overwrite.
    let was_enabled = PROFILER_ENABLED.swap(false, Ordering::AcqRel);

    let samples = drain_online_rings(cpu_local::online_cpu_mask());

    // Restore previous enable state
    if was_enabled {
        PROFILER_ENABLED.store(true, Ordering::Release);
    }

    Ok(ProfilerSnapshot { samples })
}

/// Use one topology snapshot. Online logical IDs need not be contiguous.
fn drain_online_rings(online: u64) -> Vec<ProfilerSample> {
    let mut samples = Vec::new();
    for (cpu, ring) in PROFILER_RINGS.iter().enumerate() {
        if online & (1u64 << cpu) != 0 {
            ring.drain_into(&mut samples);
        }
    }
    samples
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use core::mem::{align_of, size_of};
    use std::sync::{Barrier, Mutex};
    use std::thread;

    // The profiler is global. Keep unrelated hosted tests free to run in parallel.
    static PROFILER_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn static_rings_support_the_profiler_lifecycle_on_a_small_stack() {
        // Require the storage itself to be a static array, with no lazy accessor.
        let rings: &'static [SampleRing; cpu_local::MAX_CPUS] = &PROFILER_RINGS;
        assert_eq!(align_of::<SampleRing>(), 64);
        assert_eq!(
            size_of::<SampleRing>(),
            (2 * size_of::<usize>() + PROFILER_RING_CAPACITY * size_of::<SampleSlot>())
                .next_multiple_of(64)
        );
        assert!(size_of_val(rings) <= 2_625_536);

        let _serial = PROFILER_TEST_LOCK.lock().unwrap();
        let _ = crate::install_read_guard(|| true);
        thread::Builder::new()
            .stack_size(16 * 1024)
            .spawn(|| {
                start_profiler().unwrap();
                assert_eq!(snapshot_profiler().unwrap().samples.capacity(), 0);
                assert!(profiler_enabled());
                record_pc_sample(1, 2, 3);
                start_profiler().unwrap();
                record_pc_sample(4, 5, 6);
                stop_profiler().unwrap();
                record_pc_sample(7, 8, 9);

                let snapshot = snapshot_profiler().unwrap();
                assert_eq!(snapshot.len(), 1);
                let sample = snapshot.samples[0];
                assert_eq!(
                    (sample.cpu, sample.timestamp_ns, sample.pid, sample.rip),
                    (0, 4, 5, 6)
                );
                assert!(!profiler_enabled());
                assert!(snapshot_profiler().unwrap().is_empty());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn sparse_online_rings_keep_the_newest_samples_per_cpu() {
        let _serial = PROFILER_TEST_LOCK.lock().unwrap();
        let _ = crate::install_read_guard(|| true);
        start_profiler().unwrap();

        // Hosted CPU identity is always 0. Model a second timer directly on
        // the highest ring without changing the process-wide online mask.
        let ap = cpu_local::MAX_CPUS - 1;
        let ready = Barrier::new(2);
        let count = PROFILER_RING_CAPACITY + 7;
        thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                for i in 0..count {
                    PROFILER_RINGS[ap].push(ProfilerSample {
                        cpu: ap as u32,
                        timestamp_ns: i as u64,
                        ..ProfilerSample::default()
                    });
                }
            });
            ready.wait();
            for i in 0..count {
                record_pc_sample(i as u64, 1, 2);
            }
        });
        PROFILER_RINGS[1].push(ProfilerSample {
            cpu: 1,
            ..ProfilerSample::default()
        });
        stop_profiler().unwrap();

        let samples = drain_online_rings(1 | (1 << ap));
        assert_eq!(samples.len(), 2 * PROFILER_RING_CAPACITY);
        for (cpu, ring) in [0, ap]
            .into_iter()
            .zip(samples.chunks_exact(PROFILER_RING_CAPACITY))
        {
            for (i, sample) in ring.iter().enumerate() {
                assert_eq!(sample.cpu, cpu as u32);
                assert_eq!(sample.timestamp_ns, (i + 7) as u64);
            }
        }
        // CPU 1 is offline in both masks. Skipping it must not consume its slot.
        assert!(snapshot_profiler().unwrap().is_empty());
        assert_eq!(drain_online_rings(1 << 1).len(), 1);
    }

    #[test]
    fn in_flight_overwrite_is_only_returned_after_head_publication() {
        let _serial = PROFILER_TEST_LOCK.lock().unwrap();
        let _ = crate::install_read_guard(|| true);
        start_profiler().unwrap();
        for i in 0..PROFILER_RING_CAPACITY {
            record_pc_sample(i as u64, 1, 2);
        }

        // Pause a timer push after it overwrites the oldest slot, before the
        // new head is visible. That slot must not appear first in this drain.
        let ring = &PROFILER_RINGS[0];
        let head = ring.head.load(Ordering::Acquire);
        ring.slots[head % PROFILER_RING_CAPACITY].store(
            head,
            ProfilerSample {
                timestamp_ns: PROFILER_RING_CAPACITY as u64,
                ..ProfilerSample::default()
            },
        );
        let snapshot = snapshot_profiler().unwrap();
        assert!(snapshot
            .iter()
            .map(|s| s.timestamp_ns)
            .eq(1..PROFILER_RING_CAPACITY as u64));

        ring.head.store(head.wrapping_add(1), Ordering::Release);
        stop_profiler().unwrap();
        let next = snapshot_profiler().unwrap();
        assert_eq!(next.len(), 1);
        assert_eq!(next.samples[0].timestamp_ns, PROFILER_RING_CAPACITY as u64);
    }

    #[test]
    fn snapshot_cannot_undo_a_concurrent_stop() {
        let _serial = PROFILER_TEST_LOCK.lock().unwrap();
        let _ = crate::install_read_guard(|| true);
        start_profiler().unwrap();
        record_pc_sample(1, 2, 3);
        let ready = Barrier::new(2);
        thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                stop_profiler().unwrap();
            });
            ready.wait();
            assert_eq!(snapshot_profiler().unwrap().len(), 1);
        });
        assert!(!profiler_enabled());
    }
}
