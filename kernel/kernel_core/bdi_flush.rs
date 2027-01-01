//! Dedicated Background Dirty Writeback Thread (`bdi-flush`) & Writer Throttling
//!
//! Pure Ring-0 kernel thread built on [`crate::kthread`] that asynchronously
//! flushes dirty page-cache and filesystem pages according to Linux-compatible
//! `/proc/sys/vm/dirty_*` policy:
//! - Wakes when dirty pages reach `dirty_background_ratio`, when urgent reclaim
//!   requests writeback, or periodically every `dirty_writeback_centisecs` to
//!   flush pages older than `dirty_expire_centisecs`.
//! - Provides [`balance_dirty_pages`] for buffered write syscalls (strictly
//!   outside VFS/inode/page-table locks) so writers throttle cleanly once dirty
//!   pages reach `dirty_ratio`, waking `bdi-flush` and performing bounded
//!   writeback batches until below the ceiling or interrupted by a fatal signal.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::{Mutex, Once};

use crate::kthread::{kthread_run, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle};
use crate::process::ProcessId;

/// Maximum pages requested per single writeback batch in `bdi-flush`.
const BDI_FLUSH_BATCH_PAGES: usize = 64;
/// Maximum batches executed per single `bdi-flush` wakeup before re-evaluating sleep.
const BDI_FLUSH_MAX_BATCHES_PER_WAKE: usize = 8;
/// Floor on periodic sleep interval (ns) to prevent busy-spinning on tiny centisecs values.
const BDI_FLUSH_MIN_SLEEP_NS: u64 = 50_000_000; // 50 ms
/// Idle poll timeout (ns) when `dirty_writeback_centisecs == 0` (periodic flush disabled).
const BDI_FLUSH_DISABLED_SLEEP_NS: u64 = 10_000_000_000; // 10 s
/// Backoff interval (ns) when `bdi-flush` finds dirty pages above threshold but
/// makes zero flush progress (e.g. all dirty pages are pinned), preventing busy-spin.
const BDI_FLUSH_NO_PROGRESS_BACKOFF_NS: u64 = 100_000_000; // 100 ms
/// Minimum interval (ms) between periodic `poll_or_wake_bdi_flush` background checks.
const BDI_FLUSH_POLL_INTERVAL_MS: u64 = 250;
/// Maximum cooperative throttle iterations in `balance_dirty_pages` per syscall.
const BALANCE_DIRTY_MAX_ITERS: usize = 16;

static BDI_FLUSH_WAITQ: Once<net::WaitQueue> = Once::new();
static BDI_FLUSH_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static BDI_FLUSH_PID: AtomicUsize = AtomicUsize::new(0);
static BDI_FLUSH_RUNNING: AtomicBool = AtomicBool::new(false);
static BDI_FLUSH_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static PENDING_FS_SHUTDOWN_HINT: AtomicBool = AtomicBool::new(false);
static VFS_PENDING_SHUTDOWN_DRAIN_CALLBACK: Mutex<Option<fn()>> = Mutex::new(None);
static BDI_FLUSH_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static BDI_FLUSH_GEN: AtomicUsize = AtomicUsize::new(0);
static BDI_FLUSH_LAST_POLL_WAKE_MS: AtomicU64 = AtomicU64::new(0);
static BDI_FLUSH_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static BDI_FLUSH_PASSES: AtomicU64 = AtomicU64::new(0);
static BDI_FLUSH_PAGES_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Snapshot of `bdi-flush` runtime counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BdiFlushStats {
    pub running: bool,
    pub wakeups: u64,
    pub passes: u64,
    pub pages_written: u64,
    pub throttle_events: u64,
}

#[inline]
fn bdi_flush_waitq() -> &'static net::WaitQueue {
    BDI_FLUSH_WAITQ.call_once(|| net::WaitQueue::new(mm::HeapClass::Scheduler))
}

/// Compute sleep interval (ns) for `bdi-flush` from `dirty_writeback_centisecs`.
///
/// - `0` disables periodic timer flushes (returns `BDI_FLUSH_DISABLED_SLEEP_NS`
///   so `bdi-flush` stays parked on its waitqueue until explicitly woken).
/// - Nonzero values convert `centisecs * 10 ms`, floored at `BDI_FLUSH_MIN_SLEEP_NS`.
#[inline]
pub const fn bdi_flush_sleep_interval_ns(writeback_centisecs: u64) -> u64 {
    if writeback_centisecs == 0 {
        BDI_FLUSH_DISABLED_SLEEP_NS
    } else {
        let ns = writeback_centisecs.saturating_mul(10_000_000);
        if ns < BDI_FLUSH_MIN_SLEEP_NS {
            BDI_FLUSH_MIN_SLEEP_NS
        } else {
            ns
        }
    }
}

/// Return whether the dedicated `bdi-flush` kernel thread is currently active.
#[inline]
pub fn is_bdi_flush_running() -> bool {
    BDI_FLUSH_RUNNING.load(Ordering::Acquire)
}

/// Return `true` iff `pid` is the active `bdi-flush` background writeback thread.
#[inline]
pub fn is_bdi_flush_pid(pid: ProcessId) -> bool {
    let flush_pid = BDI_FLUSH_PID.load(Ordering::Acquire);
    flush_pid != 0 && flush_pid == pid
}

/// Snapshot `bdi-flush` and dirty-throttling statistics.
pub fn bdi_flush_stats() -> BdiFlushStats {
    BdiFlushStats {
        running: is_bdi_flush_running(),
        wakeups: BDI_FLUSH_WAKEUPS.load(Ordering::Relaxed),
        passes: BDI_FLUSH_PASSES.load(Ordering::Relaxed),
        pages_written: BDI_FLUSH_PAGES_WRITTEN.load(Ordering::Relaxed),
        throttle_events: mm::page_cache::dirty_throttle_events(),
    }
}

/// Register the VFS deferred filesystem-shutdown drain callback executed by
/// `bdi-flush` (and top-level safe housekeeping) independently of dirty-page
/// writeback thresholds.
pub fn register_vfs_pending_shutdown_drain_callback(cb: fn()) {
    *VFS_PENDING_SHUTDOWN_DRAIN_CALLBACK.lock() = Some(cb);
}

/// Hosted test helper: replace the pending-shutdown drain callback and return
/// the previous registration so tests can isolate and restore shared state.
#[cfg(any(test, feature = "host_harness"))]
pub fn swap_vfs_pending_shutdown_drain_callback_for_test(cb: Option<fn()>) -> Option<fn()> {
    core::mem::replace(&mut *VFS_PENDING_SHUTDOWN_DRAIN_CALLBACK.lock(), cb)
}

/// Hosted test helper: atomically take and clear `PENDING_FS_SHUTDOWN_HINT`.
#[cfg(any(test, feature = "host_harness"))]
pub fn take_pending_fs_shutdown_hint_for_test() -> bool {
    PENDING_FS_SHUTDOWN_HINT.swap(false, Ordering::AcqRel)
}

/// Lock-free, allocation-free signal safe from arbitrary `Drop` contexts
/// indicating that at least one filesystem entered `PENDING(0)` and requires
/// process-context `shutdown_sync()`.
#[inline]
pub fn note_pending_fs_shutdown() {
    PENDING_FS_SHUTDOWN_HINT.store(true, Ordering::Release);
    BDI_FLUSH_WAKE_PENDING.store(true, Ordering::Release);
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_FS_SHUTDOWN);
}

/// Service pending VFS deferred filesystem shutdowns from a full sleepable
/// process-context boundary (`IF=1`, no locks held).
///
/// When `bdi-flush` is active, wakes it asynchronously so blocking filesystems
/// do not stall an arbitrary caller. When `bdi-flush` is unavailable (never
/// started, failed to spawn, or stopped), drains directly in sleepable task
/// context so pending filesystems are never stranded indefinitely.
pub(crate) fn service_pending_fs_shutdowns_process_context() {
    if !PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire) {
        return;
    }
    if is_bdi_flush_running() {
        wakeup_bdi_flush();
        return;
    }
    // Only claim and execute potentially sleepable `shutdown_sync()` directly
    // on a verified runnable task (`Running` / `Ready`, `pid != 0`). When
    // reached from idle, `Stopped`, `Blocked`, or terminal contexts, preserve
    // `PENDING_FS_SHUTDOWN_HINT` and re-arm `DEFERRED_BIT_FS_SHUTDOWN` so a
    // runnable task (or `bdi-flush` once started) performs the drain.
    let runnable_ok = {
        #[cfg(target_os = "none")]
        {
            crate::process::current_task_is_runnable_for_sleepable_drain()
        }
        #[cfg(not(target_os = "none"))]
        {
            crate::process::current_pid().is_none()
                || crate::process::current_task_is_runnable_for_sleepable_drain()
        }
    };
    if !runnable_ok {
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_FS_SHUTDOWN,
        );
        return;
    }
    maybe_drain_pending_fs_shutdowns();
}

/// Drain any pending VFS deferred filesystem shutdowns in sleepable process
/// context (called by `bdi-flush` and top-level safe housekeeping).
fn maybe_drain_pending_fs_shutdowns() {
    if !PENDING_FS_SHUTDOWN_HINT.swap(false, Ordering::AcqRel) {
        return;
    }
    let cb = *VFS_PENDING_SHUTDOWN_DRAIN_CALLBACK.lock();
    if let Some(drain) = cb {
        drain();
    }
}

/// Wake the `bdi-flush` background writeback thread asynchronously.
/// Safe from any process context with no locks held.
pub fn wakeup_bdi_flush() {
    BDI_FLUSH_WAKE_PENDING.store(true, Ordering::Release);
    if let Some(wq) = BDI_FLUSH_WAITQ.get() {
        BDI_FLUSH_WAKEUPS.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
        wq.wake_all();
    }
}

/// Periodic housekeeping entry called from `scheduler_hook` deferred work in
/// safe top-level process context (`IF=1`, no locks held).
///
/// When `bdi-flush` is active, wakes it asynchronously whenever dirty
/// thresholds or expiry are reached without performing synchronous writeback on
/// the interrupted task's stack. Before `bdi-flush` is started (or if stopped),
/// falls back to the nonblocking `maybe_run_background_writeback` hook.
pub fn poll_or_wake_bdi_flush(now_ms: u64) -> usize {
    mm::page_cache::update_writeback_clock(now_ms);
    if is_bdi_flush_running() {
        let hint = mm::page_cache::take_bg_wake_hint();
        if hint
            || BDI_FLUSH_WAKE_PENDING.load(Ordering::Acquire)
            || PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire)
        {
            BDI_FLUSH_LAST_POLL_WAKE_MS.store(now_ms, Ordering::Release);
            wakeup_bdi_flush();
            return 0;
        }
        let last_wake = BDI_FLUSH_LAST_POLL_WAKE_MS.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last_wake) >= BDI_FLUSH_POLL_INTERVAL_MS
            && BDI_FLUSH_LAST_POLL_WAKE_MS
                .compare_exchange(last_wake, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            && mm::page_cache::needs_background_writeback(now_ms)
        {
            wakeup_bdi_flush();
        }
        return 0;
    }
    // `poll_or_wake_bdi_flush()` may be invoked from softirq context where
    // sleeping is forbidden. Preserve `PENDING_FS_SHUTDOWN_HINT` intact so
    // `bdi-flush` (once started) or sleepable `run_bdi_flush_pass` / reboot
    // drains it safely in process context.
    mm::page_cache::maybe_run_background_writeback(now_ms)
}

/// Linux-style `balance_dirty_pages()` throttling hook invoked at the end of
/// buffered write syscalls strictly OUTSIDE all VFS, inode, fd-table, and
/// page-table locks (`IF=1`).
///
/// Fast path when dirty pages are below `dirty_ratio` is a single lock-free
/// check. Once dirty pages reach `dirty_ratio`, wakes `bdi-flush` and runs a
/// bounded cooperative yield/writeback loop until dirty pages drop below the
/// ceiling, no further writeback progress can be made, or a fatal signal arrives.
#[inline]
pub fn balance_dirty_pages() {
    if !mm::page_cache::needs_dirty_throttle() {
        return;
    }
    balance_dirty_pages_slow();
}

#[inline(never)]
fn balance_dirty_pages_slow() {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || mm::page_table::pt_lock_held_by_current_cpu()
        {
            return;
        }
    }

    mm::page_cache::record_dirty_throttle();
    wakeup_bdi_flush();

    let caller_pid = crate::process::current_pid();
    for _ in 0..BALANCE_DIRTY_MAX_ITERS {
        if !mm::page_cache::needs_dirty_throttle() {
            break;
        }
        if let Some(pid) = caller_pid {
            if crate::signal::pending_fatal_signal(pid).is_some() {
                break;
            }
        }
        if is_bdi_flush_running() {
            // Give the dedicated `bdi-flush` kthread a scheduling quantum first.
            crate::scheduler_hook::force_reschedule();
            if !mm::page_cache::needs_dirty_throttle() {
                break;
            }
        }
        let now_ms = crate::time::current_timestamp_ms();
        match mm::page_cache::run_writeback_batch(BDI_FLUSH_BATCH_PAGES, false, now_ms) {
            Some(0) => {
                // No flushable pages made progress (e.g. pinned/read-only); avoid stalling.
                break;
            }
            Some(_) => {}
            None => {
                // Another writeback pass (e.g. `bdi-flush`) owns the active guard; yield.
                crate::scheduler_hook::force_reschedule();
            }
        }
    }
}

/// Perform a bounded synchronous dirty-page writeback pass when `PAGE_CACHE`
/// admission fails because slots are occupied by dirty pages.
///
/// MUST be invoked strictly outside all VFS, inode, and page-table locks with
/// interrupts enabled (`IF=1`).
pub fn flush_dirty_for_reclaim() -> usize {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || mm::page_table::pt_lock_held_by_current_cpu()
        {
            return 0;
        }
    }

    wakeup_bdi_flush();
    for _ in 0..4 {
        let now_ms = crate::time::current_timestamp_ms();
        match mm::page_cache::run_writeback_batch(BDI_FLUSH_BATCH_PAGES, false, now_ms) {
            Some(n) if n > 0 => return n,
            Some(_) => return 0,
            None => {
                // Another writeback pass (e.g. `bdi-flush`) holds the active
                // guard; yield once so it can complete and free clean slots.
                crate::scheduler_hook::force_reschedule();
            }
        }
    }
    0
}

/// Execute one bounded `bdi-flush` writeback pass (up to
/// `BDI_FLUSH_MAX_BATCHES_PER_WAKE` batches of `BDI_FLUSH_BATCH_PAGES` pages),
/// yielding between batches so normal tasks are never starved.
pub fn run_bdi_flush_pass(now_ms: u64) -> usize {
    maybe_drain_pending_fs_shutdowns();
    mm::page_cache::update_writeback_clock(now_ms);
    if !mm::page_cache::needs_background_writeback(now_ms) {
        return 0;
    }

    let periodic_due = mm::page_cache::is_periodic_writeback_due(now_ms);
    BDI_FLUSH_PASSES.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (statistics counter)
    let mut total_flushed = 0usize;
    let mut ran_batch = false;
    let mut last_step_ms = now_ms;
    for batch_idx in 0..BDI_FLUSH_MAX_BATCHES_PER_WAKE {
        if kthread_should_stop() || BDI_FLUSH_STOP_REQUESTED.load(Ordering::Acquire) {
            break;
        }
        let step_ms = crate::time::current_timestamp_ms().max(now_ms);
        last_step_ms = step_ms;
        if batch_idx > 0 && !mm::page_cache::needs_background_writeback(step_ms) {
            break;
        }
        match mm::page_cache::run_writeback_batch(BDI_FLUSH_BATCH_PAGES, false, step_ms) {
            Some(0) => {
                ran_batch = true;
                break;
            }
            Some(n) => {
                ran_batch = true;
                total_flushed = total_flushed.saturating_add(n);
                BDI_FLUSH_PAGES_WRITTEN.fetch_add(n as u64, Ordering::Relaxed);
            }
            None => break,
        }
        if batch_idx + 1 < BDI_FLUSH_MAX_BATCHES_PER_WAKE {
            crate::scheduler_hook::force_reschedule();
        }
    }
    if periodic_due && ran_batch {
        mm::page_cache::mark_periodic_writeback_done(last_step_ms);
    }
    total_flushed
}

fn bdi_flush_thread_fn(gen: usize) -> i32 {
    let waitq = bdi_flush_waitq();
    struct RunningGuard;
    impl Drop for RunningGuard {
        fn drop(&mut self) {
            BDI_FLUSH_RUNNING.store(false, Ordering::Release);
        }
    }
    BDI_FLUSH_RUNNING.store(true, Ordering::Release);
    let _running = RunningGuard;
    mm::page_cache::seed_periodic_writeback_clock(crate::time::current_timestamp_ms());

    let mut no_progress_backoff = false;
    while BDI_FLUSH_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !BDI_FLUSH_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let wake_requested = BDI_FLUSH_WAKE_PENDING.swap(false, Ordering::AcqRel);
        let pending_fs = PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire);
        let now_ms = crate::time::current_timestamp_ms();
        let due_now = wake_requested
            || pending_fs
            || (!no_progress_backoff && mm::page_cache::needs_background_writeback(now_ms));

        if !due_now {
            let base_sleep_ns =
                bdi_flush_sleep_interval_ns(mm::page_cache::dirty_writeback_centisecs());
            let sleep_ns = if no_progress_backoff {
                base_sleep_ns.min(BDI_FLUSH_NO_PROGRESS_BACKOFF_NS)
            } else {
                base_sleep_ns
            };
            if BDI_FLUSH_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || BDI_FLUSH_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            match crate::syscall::wait_queue_uninterruptible_since(waitq, epoch, Some(sleep_ns)) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
            if BDI_FLUSH_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || BDI_FLUSH_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            BDI_FLUSH_WAKE_PENDING.store(false, Ordering::Release);
        }

        let pass_ms = crate::time::current_timestamp_ms();
        let flushed = run_bdi_flush_pass(pass_ms);
        if flushed == 0 {
            no_progress_backoff = mm::page_cache::needs_background_writeback(pass_ms);
        } else {
            no_progress_backoff = false;
            if mm::page_cache::needs_background_writeback(pass_ms) {
                // More dirty pages remain above threshold; yield before next bounded pass.
                crate::scheduler_hook::force_reschedule();
            }
        }
    }

    maybe_drain_pending_fs_shutdowns();
    0
}

/// Start the dedicated `bdi-flush` background writeback kernel thread (idempotent).
pub fn init_bdi_flush() -> Result<ProcessId, KthreadError> {
    let _ = bdi_flush_waitq();
    let mut slot = BDI_FLUSH_HANDLE.lock();
    if let Some(ref handle) = *slot {
        return Ok(handle.pid());
    }
    BDI_FLUSH_STOP_REQUESTED.store(false, Ordering::Release);
    let gen = BDI_FLUSH_GEN
        .fetch_add(1, Ordering::AcqRel) // lint-fetch-add: allow
        .wrapping_add(1);
    let handle = kthread_run("bdi-flush", bdi_flush_thread_fn, gen)?;
    let pid = handle.pid();
    BDI_FLUSH_PID.store(pid, Ordering::Release);
    *slot = Some(handle);
    Ok(pid)
}

/// Gracefully stop the dedicated `bdi-flush` kernel thread.
pub fn stop_bdi_flush() -> Result<i32, KthreadError> {
    let handle = BDI_FLUSH_HANDLE.lock().take();
    let Some(handle) = handle else {
        return Err(KthreadError::NotFound);
    };
    let pid = handle.pid();
    BDI_FLUSH_STOP_REQUESTED.store(true, Ordering::Release);
    wakeup_bdi_flush();
    let res = kthread_stop(handle);
    let _ = BDI_FLUSH_PID.compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire);
    maybe_drain_pending_fs_shutdowns();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bdi_flush_sleep_interval_and_throttle_noop_when_clean() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // 0 centisecs disables periodic flush -> parks on 10s idle interval.
        assert_eq!(bdi_flush_sleep_interval_ns(0), BDI_FLUSH_DISABLED_SLEEP_NS);
        // Tiny positive centisecs floors at 50 ms.
        assert_eq!(bdi_flush_sleep_interval_ns(1), BDI_FLUSH_MIN_SLEEP_NS);
        // Linux default 500 centisecs -> 5_000_000_000 ns (5 s).
        assert_eq!(bdi_flush_sleep_interval_ns(500), 5_000_000_000);

        // When no dirty pages exceed `dirty_ratio`, `balance_dirty_pages` is a fast-path no-op.
        let before = bdi_flush_stats();
        balance_dirty_pages();
        let after = bdi_flush_stats();
        assert_eq!(after.throttle_events, before.throttle_events);
    }

    #[test]
    fn pending_fs_shutdown_drains_via_process_context_fallback_when_bdi_stopped() {
        use core::sync::atomic::AtomicUsize;
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        fn test_drain() {
            // lint-fetch-add: allow
            CALLS.fetch_add(1, Ordering::AcqRel);
        }
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        CALLS.store(0, Ordering::Release);
        let prev = swap_vfs_pending_shutdown_drain_callback_for_test(Some(test_drain));
        struct Restore(Option<fn()>);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = swap_vfs_pending_shutdown_drain_callback_for_test(self.0);
            }
        }
        let _restore = Restore(prev);

        assert!(!is_bdi_flush_running());
        note_pending_fs_shutdown();
        assert_eq!(CALLS.load(Ordering::Acquire), 0);
        service_pending_fs_shutdowns_process_context();
        assert_eq!(CALLS.load(Ordering::Acquire), 1);
        // Second call without new hint is a no-op.
        service_pending_fs_shutdowns_process_context();
        assert_eq!(CALLS.load(Ordering::Acquire), 1);

        // Stopped or Blocked tasks must NOT claim the sleepable fallback drain;
        // the hint stays pending until a Running/Ready task services it.
        use alloc::sync::Arc;
        mm::publish_heap_budgets();
        let [pid] = crate::process::reserve_test_pids();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("bdi-fallback-test", ""),
            0,
        )
        .expect("allocate test pcb");
        let prev_pid = crate::process::current_pid();
        struct RestoreProc {
            pid: ProcessId,
            pcb: crate::process::ProcessArc,
            prev_pid: Option<ProcessId>,
        }
        impl Drop for RestoreProc {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev_pid);
                crate::process::remove_process_for_test(self.pid, &self.pcb);
            }
        }
        crate::process::insert_process_for_test(pid, Arc::clone(&pcb));
        crate::process::set_current_pid(Some(pid));
        let _restore_proc = RestoreProc {
            pid,
            pcb: Arc::clone(&pcb),
            prev_pid,
        };

        pcb.lock().state = crate::process::ProcessState::Stopped;
        note_pending_fs_shutdown();
        service_pending_fs_shutdowns_process_context();
        assert_eq!(
            CALLS.load(Ordering::Acquire),
            1,
            "Stopped task must not claim sleepable deferred shutdown drain"
        );
        assert!(PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire));

        pcb.lock().state = crate::process::ProcessState::Blocked;
        service_pending_fs_shutdowns_process_context();
        assert_eq!(
            CALLS.load(Ordering::Acquire),
            1,
            "Blocked task must not claim sleepable deferred shutdown drain"
        );
        assert!(PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire));

        pcb.lock().state = crate::process::ProcessState::Running;
        // Concurrent hosted tests (e.g. epoll) may transiently hold the PCB
        // lock, causing `current_task_is_runnable_for_sleepable_drain()`'s
        // `try_lock()` to defer legitimately once. Retry with a bounded deadline.
        {
            extern crate std;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire) {
                service_pending_fs_shutdowns_process_context();
                if !PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for runnable task to drain deferred shutdown"
                );
                std::thread::yield_now();
            }
        }
        assert_eq!(
            CALLS.load(Ordering::Acquire),
            2,
            "Running task must drain deferred shutdown once runnable"
        );
        assert!(!PENDING_FS_SHUTDOWN_HINT.load(Ordering::Acquire));
    }
}
