//! Shared deadline for synchronous block I/O. A device which is still
//! awaiting a host flush can outlive millions of PAUSE iterations.
//! Prefer the kernel's monotonic clock, retaining bounded polling before
//! clock registration and a backstop for a stalled clock.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub(crate) const REQUEST_WAIT_MAX_SPINS: u32 = 50_000_000;

/// Wall-clock timeout for a synchronous block request (30 seconds),
/// matching Linux's default `virtio_blk` request timeout.
pub(crate) const REQUEST_WAIT_TIMEOUT_NS: u64 = 30_000_000_000;

/// Poll iterations between monotonic clock reads so hot I/O paths do not pay a
/// clock read on every spin iteration (must be a power of two).
pub(crate) const REQUEST_WAIT_CLOCK_CHECK_STRIDE: u64 = 4096;

/// Hard upper bound on consecutive spins without time progress if the clock were to
/// stall completely, preventing an unbounded wait.
pub(crate) const REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS: u64 = 10_000_000_000;

/// Sleep quantum (2 ms) for interrupt-driven block waits, bounding latency even
/// if an interrupt route is absent or coalesced.
pub(crate) const IO_SLEEP_QUANTUM_NS: u64 = 2_000_000;

/// Wait channel reserved for VirtIO-blk PCI/MMIO devices.
pub(crate) const VIRTIO_BLK_WAIT_CHANNEL: u64 = 0;

/// First wait channel reserved for NVMe I/O queues (`4..12`).
pub(crate) const NVME_WAIT_CHANNEL_BASE: u64 = 4;

/// Controls whether a synchronous block driver wait may park the calling task
/// (when IRQs are enabled and no spinlocks are held) or must strictly poll.
///
/// Callers that hold any spinlock (such as `ext2` holding `meta_lock`/`journal`
/// or `dm` holding `rmw_lock`) MUST use [`IoWaitMode::PollOnly`] (the default
/// of `read_sync`/`write_sync`/`flush`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoWaitMode {
    /// Busy-poll with `spin_loop()` only; NEVER sleeps or calls `cond_resched()`.
    PollOnly,
    /// May sleep on the device's interrupt-driven wait channel ONLY if the
    /// kernel confirms IRQs are enabled, preemption is enabled, and the caller
    /// is in sleepable task context.
    SleepIfPreemptible,
}

/// Outcome of one sleepable wait step on a block device wait channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockWaitStep {
    /// Woken by an interrupt or concurrent completer (or wake epoch advanced).
    Woken,
    /// Sleep quantum elapsed; caller should re-poll the hardware ring.
    TimedOut,
    /// Current context cannot sleep (spinlock held, IF=0, IRQ/softirq, or
    /// early boot); caller must continue polling.
    NotSleepable,
}

/// Kernel-supplied scheduler/waitqueue hooks for interrupt-driven block I/O waits.
#[derive(Clone, Copy)]
pub struct BlockIoWaitHooks {
    /// Returns `true` iff the calling context is strictly safe to park
    /// (`interrupts::are_enabled()`, `current_cpu().preemptible()`, not in IRQ
    /// or softirq, and scheduler ready with a live task).
    pub can_sleep: fn() -> bool,
    /// Read the monotonic wake generation for `channel`.
    pub wake_epoch: fn(channel: u64) -> u64,
    /// Park the current task until `channel`'s generation advances past
    /// `expected_epoch` or `timeout_ns` elapses. Must never sleep when
    /// `!can_sleep()`.
    pub wait_since: fn(channel: u64, expected_epoch: u64, timeout_ns: u64) -> BlockWaitStep,
    /// Wake all tasks parked on `channel` (called strictly in process or
    /// softirq context, never from hard IRQ).
    pub wake_all: fn(channel: u64),
}

static BLOCK_IO_WAIT_HOOKS: spin::Once<BlockIoWaitHooks> = spin::Once::new();
#[cfg(test)]
static TEST_BLOCK_IO_WAIT_HOOKS: spin::Mutex<Option<BlockIoWaitHooks>> = spin::Mutex::new(None);

/// Pending channel wake bitmap latched lock-free from hard-IRQ handlers and
/// drained in `SoftirqVec::Block`.
static PENDING_IRQ_IO_WAKES: AtomicU64 = AtomicU64::new(0);

/// Hard-IRQ safe callback raising `SoftirqVec::Block` and requesting a
/// reschedule without taking any locks.
static BLOCK_IRQ_SOFTIRQ_RAISER: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
struct CpuTopologyHooks {
    online_cpus: fn() -> usize,
    current_cpu: fn() -> usize,
}

static CPU_TOPOLOGY_HOOKS: spin::Once<CpuTopologyHooks> = spin::Once::new();

/// Register kernel waitqueue hooks for sleepable block I/O waits.
pub fn register_block_io_wait_hooks(hooks: BlockIoWaitHooks) {
    BLOCK_IO_WAIT_HOOKS.call_once(|| hooks);
}

/// Register the hard-IRQ safe `SoftirqVec::Block` raiser used by block MSI-X
/// handlers to defer waitqueue wakes out of hard-IRQ context.
pub fn register_block_irq_softirq_raiser(raiser: fn()) {
    BLOCK_IRQ_SOFTIRQ_RAISER.store(raiser as usize, Ordering::Release);
}

/// Register SMP CPU-count and current-CPU hooks used by multi-queue drivers
/// (such as NVMe per-CPU queue pairs).
pub fn register_cpu_topology_hooks(online_cpus: fn() -> usize, current_cpu: fn() -> usize) {
    CPU_TOPOLOGY_HOOKS.call_once(|| CpuTopologyHooks {
        online_cpus,
        current_cpu,
    });
}

#[inline]
pub(crate) fn online_cpu_count() -> usize {
    CPU_TOPOLOGY_HOOKS
        .get()
        .map_or(1, |h| (h.online_cpus)().max(1))
}

#[inline]
pub(crate) fn current_cpu_id() -> usize {
    CPU_TOPOLOGY_HOOKS.get().map_or(0, |h| (h.current_cpu)())
}

#[inline]
fn active_wait_hooks() -> Option<BlockIoWaitHooks> {
    #[cfg(test)]
    if let Some(hooks) = *TEST_BLOCK_IO_WAIT_HOOKS.lock() {
        return Some(hooks);
    }
    BLOCK_IO_WAIT_HOOKS.get().copied()
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
static TEST_WAIT_HOOK_SERIALIZE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) struct TestWaitHooksGuard {
    prev: Option<BlockIoWaitHooks>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Drop for TestWaitHooksGuard {
    fn drop(&mut self) {
        *TEST_BLOCK_IO_WAIT_HOOKS.lock() = self.prev.take();
    }
}

#[cfg(test)]
pub(crate) fn install_test_wait_hooks(hooks: BlockIoWaitHooks) -> TestWaitHooksGuard {
    let lock = TEST_WAIT_HOOK_SERIALIZE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev = {
        let mut slot = TEST_BLOCK_IO_WAIT_HOOKS.lock();
        core::mem::replace(&mut *slot, Some(hooks))
    };
    TestWaitHooksGuard { prev, _lock: lock }
}

/// True iff a sleepable wait is safe right now (IRQs enabled, preemptible,
/// scheduler hooks registered and ready).
#[inline]
pub(crate) fn can_sleep_for_io() -> bool {
    active_wait_hooks().is_some_and(|h| (h.can_sleep)())
}

#[inline]
pub(crate) fn io_wake_epoch(channel: u64) -> u64 {
    active_wait_hooks().map_or(0, |h| (h.wake_epoch)(channel))
}

#[inline]
pub(crate) fn wait_io_since(channel: u64, expected_epoch: u64, timeout_ns: u64) -> BlockWaitStep {
    match active_wait_hooks() {
        Some(h) if (h.can_sleep)() => (h.wait_since)(channel, expected_epoch, timeout_ns),
        _ => BlockWaitStep::NotSleepable,
    }
}

/// Wake sleeping waiters on `channel` from process/softirq context (caller must
/// hold zero device spinlocks).
#[inline]
pub(crate) fn wake_io_waiters(channel: u64) {
    if let Some(h) = active_wait_hooks() {
        (h.wake_all)(channel);
    }
}

/// Hard-IRQ safe completion signal: latches `channel` lock-free and raises
/// `SoftirqVec::Block` so sleeping waiters wake without acquiring any lock in
/// hard-IRQ context.
#[inline]
pub(crate) fn signal_io_wake_from_irq(channel: u64) {
    let bit = 1u64 << (channel & 63);
    PENDING_IRQ_IO_WAKES.fetch_or(bit, Ordering::Release);
    let raw = BLOCK_IRQ_SOFTIRQ_RAISER.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Registered exclusively via `register_block_irq_softirq_raiser(fn())`.
        let raiser: fn() = unsafe { core::mem::transmute(raw) };
        raiser();
    }
}

/// Signal a range of channels `[base, base + count)` from a shared MSI/MSI-X
/// interrupt vector (e.g., NVMe vector 0 shared across per-CPU I/O queues).
#[inline]
pub(crate) fn signal_io_wake_range_from_irq(base: u64, count: usize) {
    let clamped = count.min(16);
    if clamped == 0 {
        return;
    }
    let mut mask = 0u64;
    for i in 0..clamped {
        mask |= 1u64 << ((base + i as u64) & 63);
    }
    PENDING_IRQ_IO_WAKES.fetch_or(mask, Ordering::Release);
    let raw = BLOCK_IRQ_SOFTIRQ_RAISER.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Registered exclusively via `register_block_irq_softirq_raiser(fn())`.
        let raiser: fn() = unsafe { core::mem::transmute(raw) };
        raiser();
    }
}

/// Drain all IRQ-latched block wait-channel wakeups in `SoftirqVec::Block`.
pub(crate) fn drain_pending_irq_io_wakes() {
    let mut pending = PENDING_IRQ_IO_WAKES.swap(0, Ordering::AcqRel);
    if pending == 0 {
        return;
    }
    if let Some(h) = active_wait_hooks() {
        while pending != 0 {
            let bit = pending.trailing_zeros() as u64;
            pending &= pending - 1;
            (h.wake_all)(bit);
        }
    }
}

/// Hardware-backed monotonic nanosecond clock callback registered by the kernel
/// prior to `block::init()`.
pub type MonotonicNsClock = fn() -> u64;

static MONOTONIC_NS_CLOCK: spin::Once<MonotonicNsClock> = spin::Once::new();

#[cfg(test)]
std::thread_local! {
    static TEST_THREAD_CLOCK: core::cell::Cell<Option<MonotonicNsClock>> =
        const { core::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestThreadClockGuard {
    prev: Option<MonotonicNsClock>,
}

#[cfg(test)]
impl Drop for TestThreadClockGuard {
    fn drop(&mut self) {
        TEST_THREAD_CLOCK.with(|slot| slot.set(self.prev));
    }
}

/// Install a deterministic per-thread monotonic clock override for hosted
/// timeout tests without affecting sibling test threads.
#[cfg(test)]
pub(crate) fn install_test_thread_clock(clock: MonotonicNsClock) -> TestThreadClockGuard {
    let prev = TEST_THREAD_CLOCK.with(|slot| slot.replace(Some(clock)));
    TestThreadClockGuard { prev }
}

#[inline]
fn active_monotonic_clock() -> Option<MonotonicNsClock> {
    #[cfg(test)]
    if let Some(clock) = TEST_THREAD_CLOCK.with(|slot| slot.get()) {
        return Some(clock);
    }
    MONOTONIC_NS_CLOCK.get().copied()
}

/// Register the kernel's monotonic nanosecond clocksource (HPET / calibrated
/// invariant TSC) so synchronous block waits enforce a real wall-clock
/// timeout independent of host CPU speed.
pub fn register_monotonic_ns_clock(clock: MonotonicNsClock) {
    MONOTONIC_NS_CLOCK.call_once(|| clock);
}

/// Monotonic no-progress budget for one synchronous request wait.
#[derive(Clone, Copy)]
pub(crate) struct RequestWait {
    timeout_ns: u64,
    fallback_spins: u32,
    spins_spent: u64,
    sleep_steps_without_clock_progress: u32,
    clock: Option<MonotonicNsClock>,
    start_ns: u64,
    last_ns: u64,
    progress_at: u64,
    expired: bool,
}

impl RequestWait {
    pub(crate) fn start() -> Self {
        Self::with_deadline(REQUEST_WAIT_TIMEOUT_NS, REQUEST_WAIT_MAX_SPINS)
    }

    pub(crate) fn with_deadline(timeout_ns: u64, fallback_spins: u32) -> Self {
        Self::new(active_monotonic_clock(), timeout_ns, fallback_spins)
    }

    #[cfg(test)]
    pub(crate) fn start_with_clock(clock: MonotonicNsClock) -> Self {
        Self::new(Some(clock), REQUEST_WAIT_TIMEOUT_NS, REQUEST_WAIT_MAX_SPINS)
    }

    pub(crate) fn new(
        clock: Option<MonotonicNsClock>,
        timeout_ns: u64,
        fallback_spins: u32,
    ) -> Self {
        let start_ns = clock.map_or(0, |now| now());
        Self {
            spins_spent: 0,
            sleep_steps_without_clock_progress: 0,
            clock,
            start_ns,
            last_ns: start_ns,
            progress_at: 0,
            expired: false,
            timeout_ns,
            fallback_spins,
        }
    }

    /// Account one poll iteration; `false` once the budget is spent.
    #[inline]
    pub(crate) fn spend(&mut self) -> bool {
        if self.expired {
            return false;
        }
        self.spins_spent = self.spins_spent.saturating_add(1);
        if self.clock.is_some() {
            let check_clock = (self.spins_spent & (REQUEST_WAIT_CLOCK_CHECK_STRIDE - 1)) == 0
                || (self.progress_at == 0 && self.spins_spent >= self.fallback_spins as u64);
            if check_clock && !self.check_clock_now() {
                return false;
            }
            // If the registered clock has never advanced (e.g., early boot before
            // STI without HPET), fall back to the bounded spin budget instead of
            // burning the full stalled-clock backstop.
            let no_progress_limit = if self.progress_at == 0 {
                self.fallback_spins as u64
            } else {
                REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS
            };
            if self.spins_spent - self.progress_at >= no_progress_limit {
                self.expired = true;
                return false;
            }
            true
        } else {
            if self.spins_spent >= self.fallback_spins as u64 {
                self.expired = true;
                return false;
            }
            true
        }
    }

    /// Reserve one sleep step before parking. A stalled clock must never
    /// stretch a poll-iteration budget into millions of millisecond sleeps.
    #[inline]
    pub(crate) fn spend_sleep_quantum(&mut self, quantum_ns: u64) -> bool {
        let limit = (self.timeout_ns / quantum_ns.max(1)).max(16);
        if self.expired
            || u64::from(self.sleep_steps_without_clock_progress) >= limit
            || self.sleep_steps_without_clock_progress == u32::MAX
        {
            self.expired = true;
            return false;
        }
        self.sleep_steps_without_clock_progress += 1;
        true
    }

    /// Sample the monotonic clock immediately after a sleep quantum so
    /// sleepable wait loops enforce wall-clock deadlines without waiting for
    /// `REQUEST_WAIT_CLOCK_CHECK_STRIDE` iterations.
    #[inline]
    pub(crate) fn check_clock_now(&mut self) -> bool {
        if self.expired {
            return false;
        }
        if let Some(clock) = self.clock {
            let now = clock();
            if now > self.last_ns {
                self.progress_at = self.spins_spent;
                self.last_ns = now;
                self.sleep_steps_without_clock_progress = 0;
            }
            if now.saturating_sub(self.start_ns) >= self.timeout_ns {
                self.expired = true;
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn expired(&self) -> bool {
        self.expired
    }

    /// Poll iterations spent so far, for the expiration diagnostic.
    #[inline]
    pub(crate) fn spins_spent(&self) -> u32 {
        self.spins_spent.min(u32::MAX as u64) as u32
    }
}

/// Simulate a frozen clock and count actual scheduler calls. Fail on the
/// first excess sleep instead of running a broken driver to its spin limit.
#[cfg(test)]
pub(crate) fn check_frozen_sleep_budget<R>(steps: u64, run: impl FnOnce() -> R) -> R {
    std::thread_local! {
        static REMAINING: core::cell::Cell<Option<u64>> = const { core::cell::Cell::new(None) };
    }
    let _clock = install_test_thread_clock(|| 123);
    let _hooks = install_test_wait_hooks(BlockIoWaitHooks {
        can_sleep: || REMAINING.get().is_some(),
        wake_epoch: |_| 0,
        wait_since: |_, _, quantum| {
            assert_eq!(quantum, IO_SLEEP_QUANTUM_NS);
            let left = REMAINING.get().unwrap();
            REMAINING.set(Some(
                left.checked_sub(1).expect("exceeded frozen-clock budget"),
            ));
            BlockWaitStep::TimedOut
        },
        wake_all: |_| {},
    });
    REMAINING.set(Some(steps));
    let result = run();
    assert_eq!(REMAINING.take(), Some(0));
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn sleep_quanta_bound_a_stalled_clock_before_and_after_progress() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        let mut wait = RequestWait::new(Some(|| NOW.load(Ordering::Relaxed)), 100, 1_000_000);
        for tick in [0, 1] {
            NOW.store(tick, Ordering::Relaxed);
            assert!(wait.check_clock_now());
            for _ in 0..20 {
                assert!(wait.spend());
                assert!(wait.spend_sleep_quantum(5));
                assert!(wait.check_clock_now());
            }
        }
        assert!(wait.progress_at > 0);
        assert!(!wait.spend_sleep_quantum(5));
        assert!(wait.expired());
        assert!(!wait.check_clock_now());

        for clock in [None, Some((|| 42) as MonotonicNsClock)] {
            let mut frozen = RequestWait::new(clock, 10, 1_000_000);
            for _ in 0..16 {
                assert!(frozen.spend_sleep_quantum(0));
                assert!(frozen.check_clock_now());
            }
            assert!(!frozen.spend_sleep_quantum(0));
        }
    }

    #[test]
    fn a_clock_tick_renews_only_the_stalled_clock_backstop() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        NOW.store(0, Ordering::Relaxed);
        let mut wait = RequestWait::start_with_clock(|| NOW.load(Ordering::Relaxed));
        let edge =
            REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS.next_multiple_of(REQUEST_WAIT_CLOCK_CHECK_STRIDE);
        wait.spins_spent = edge - 1;
        wait.progress_at = edge - REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS;
        NOW.store(1, Ordering::Relaxed);
        assert!(wait.spend());
        assert_eq!(wait.start_ns, 0);
        assert_eq!(wait.progress_at, edge);
        wait.spins_spent = edge + REQUEST_WAIT_CLOCK_SAFETY_MAX_SPINS - 1;
        assert!(!wait.spend());
        assert!(wait.expired());

        // A registered clock that never advances (pre-STI without HPET) must
        // expire at `fallback_spins` instead of waiting for 10B spins.
        fn frozen_clock() -> u64 {
            1234
        }
        let mut frozen = RequestWait::new(Some(frozen_clock), REQUEST_WAIT_TIMEOUT_NS, 7);
        let mut spins = 0u32;
        while frozen.spend() {
            spins += 1;
        }
        assert!(frozen.expired());
        assert_eq!(spins, 6);
        assert_eq!(frozen.spins_spent(), 7);
    }
}
