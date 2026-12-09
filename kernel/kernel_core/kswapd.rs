//! Background Page Reclaim Kernel Thread (`kswapd0`)
//!
//! Pure Ring-0 kernel thread built on [`crate::kthread`] that asynchronously
//! rebalances free physical memory back to [`mm::reclaim::ZoneWatermarks::high_pages`]
//! whenever free frames dip below `low_pages`:
//! - Sleeps uninterruptibly on a dedicated [`net::WaitQueue`] when idle (zero
//!   CPU burn when memory is above `low_pages`).
//! - Woken lock-free via [`wakeup_kswapd`] (registered with `mm::reclaim`),
//!   deferring the actual `WaitQueue::wake_all()` to safe process context if
//!   triggered while interrupts are disabled, `PT_LOCK` is held, or inside an IRQ.
//! - Each reclaim cycle ages the O(1) Active/Inactive `GLOBAL_LRU`, evicts clean
//!   page-cache pages, flushes empty per-CPU/cached slabs, kicks dirty page-cache
//!   background writeback, and updates `/proc/vmstat` (`pgscan_kswapd`, `pgsteal_kswapd`).

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::{Mutex, Once};

use crate::kthread::{kthread_run, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle};
use crate::process::ProcessId;

/// Periodic idle wake interval so dirty writeback / deferred pending wakes
/// never miss a transition (500 ms).
const KSWAPD_IDLE_TIMEOUT_NS: u64 = 500_000_000;

/// Maximum bounded reclaim rounds per wakeup before yielding back to wait.
const KSWAPD_MAX_ROUNDS_PER_WAKE: usize = 4;

/// Maximum pages scanned per single reclaim round.
const KSWAPD_MAX_SCAN_PER_ROUND: usize = 64;

/// Telemetry snapshot of the background `kswapd0` kernel thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KswapdStats {
    pub running: bool,
    pub pid: ProcessId,
    pub wakeups: u64,
    pub reclaim_runs: u64,
    pub pages_reclaimed: u64,
}

static KSWAPD_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static KSWAPD_WAITQ: Once<net::WaitQueue> = Once::new();
static KSWAPD_TRANSITIONING: AtomicBool = AtomicBool::new(false);
static KSWAPD_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static KSWAPD_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static KSWAPD_GEN: AtomicUsize = AtomicUsize::new(0);
static KSWAPD_PID: AtomicUsize = AtomicUsize::new(0);
static KSWAPD_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_RECLAIM_RUNS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_PAGES_RECLAIMED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn can_wake_waitq_now() -> bool {
    #[cfg(feature = "host_harness")]
    {
        true
    }
    #[cfg(not(feature = "host_harness"))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || mm::page_table::pt_lock_held_by_current_cpu()
        {
            return false;
        }
        let cpu = cpu_local::current_cpu();
        !cpu.in_irq() && !cpu.in_soft_progress()
    }
}

#[inline]
fn kswapd_waitq() -> &'static net::WaitQueue {
    KSWAPD_WAITQ.call_once(|| net::WaitQueue::new(mm::HeapClass::Scheduler))
}

#[inline]
fn try_wake_kswapd_waitq() {
    if let Some(wq) = KSWAPD_WAITQ.get() {
        wq.wake_all();
    }
}

/// Request a `kswapd0` wakeup. Lock-free and safe to call from ANY context
/// (allocator cold refills, IRQ, `PT_LOCK`, or process context): sets the
/// coalesced pending flag unconditionally and wakes the wait queue immediately
/// only when in a safe non-IRQ, lock-free process context.
pub fn wakeup_kswapd() {
    let was_pending = KSWAPD_WAKE_PENDING.swap(true, Ordering::AcqRel);
    if !was_pending {
        // lint-fetch-add: allow
        KSWAPD_WAKEUPS.fetch_add(1, Ordering::Relaxed);
    }
    if can_wake_waitq_now() {
        try_wake_kswapd_waitq();
    }
}

/// Process-context helper invoked from periodic housekeeping ticks to deliver
/// any deferred `KSWAPD_WAKE_PENDING` signal recorded while `IF=0` / in IRQ,
/// or wake `kswapd0` when `free_pages < wm.low_pages`.
pub fn poll_or_wake_kswapd(now_ms: u64, free_pages: usize, total_pages: usize) -> usize {
    if KSWAPD_PID.load(Ordering::Acquire) != 0 {
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(total_pages);
        if wm.needs_kswapd(free_pages) {
            wakeup_kswapd();
        } else if KSWAPD_WAKE_PENDING.load(Ordering::Acquire) && can_wake_waitq_now() {
            try_wake_kswapd_waitq();
        }
        return 0;
    }
    // Fallback before `init_kswapd()` completes (or if kthread creation failed).
    mm::reclaim::maybe_run_kswapd(now_ms, free_pages, total_pages)
}

/// Start the background `kswapd0` kernel thread and register its wakeup hook
/// with `mm::reclaim`. Idempotent if already running.
pub fn init_kswapd() -> Result<(), KthreadError> {
    if KSWAPD_PID.load(Ordering::Acquire) != 0 {
        return Ok(());
    }
    if KSWAPD_TRANSITIONING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Ok(());
    }
    if KSWAPD_PID.load(Ordering::Acquire) != 0 {
        KSWAPD_TRANSITIONING.store(false, Ordering::Release);
        return Ok(());
    }

    // Monotonic non-zero generation so an exiting older kswapd cannot clobber a newer instance.
    let gen = {
        let mut cur = KSWAPD_GEN.load(Ordering::Acquire);
        loop {
            let next = cur.wrapping_add(1);
            let next = if next == 0 { 1 } else { next };
            match KSWAPD_GEN.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break next,
                Err(obs) => cur = obs,
            }
        }
    };

    let _ = kswapd_waitq();
    KSWAPD_STOP_REQUESTED.store(false, Ordering::Release);
    let spawn_res = kthread_run("kswapd0", kswapd_thread_fn, gen);
    match spawn_res {
        Ok(handle) => {
            let pid = handle.pid();
            {
                let mut slot = KSWAPD_HANDLE.lock();
                *slot = Some(handle);
            }
            KSWAPD_PID.store(pid, Ordering::Release);
            mm::reclaim::register_kswapd_wakeup_hook(wakeup_kswapd);
            KSWAPD_TRANSITIONING.store(false, Ordering::Release);
            Ok(())
        }
        Err(err) => {
            KSWAPD_TRANSITIONING.store(false, Ordering::Release);
            Err(err)
        }
    }
}

/// Stop and reap the background `kswapd0` kernel thread (for orderly shutdown
/// or tests).
pub fn stop_kswapd() -> Result<i32, KthreadError> {
    while KSWAPD_TRANSITIONING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        core::hint::spin_loop();
    }

    mm::reclaim::clear_kswapd_wakeup_hook();
    KSWAPD_PID.store(0, Ordering::Release);
    KSWAPD_STOP_REQUESTED.store(true, Ordering::Release);
    KSWAPD_WAKE_PENDING.store(true, Ordering::Release);
    try_wake_kswapd_waitq();

    let handle = KSWAPD_HANDLE.lock().take();
    let res = match handle {
        Some(h) => kthread_stop(h),
        None => Err(KthreadError::NotFound),
    };
    KSWAPD_TRANSITIONING.store(false, Ordering::Release);
    res
}

/// Return a point-in-time telemetry snapshot for `kswapd0`.
pub fn kswapd_stats() -> KswapdStats {
    let pid = KSWAPD_PID.load(Ordering::Acquire);
    KswapdStats {
        running: pid != 0,
        pid,
        wakeups: KSWAPD_WAKEUPS.load(Ordering::Relaxed),
        reclaim_runs: KSWAPD_RECLAIM_RUNS.load(Ordering::Relaxed),
        pages_reclaimed: KSWAPD_PAGES_RECLAIMED.load(Ordering::Relaxed),
    }
}

/// Pure bounded reclaim-cycle driver parameterized over memory-stat and reclaim
/// hooks so host unit tests can exercise watermark balancing deterministically.
fn run_kswapd_reclaim_cycle<FStats, FReclaim, FYield>(
    mut read_free_total: FStats,
    mut reclaim_batch: FReclaim,
    mut yield_between_rounds: FYield,
) -> (u64, u64)
where
    FStats: FnMut() -> (usize, usize),
    FReclaim: FnMut(usize) -> (usize, bool),
    FYield: FnMut(),
{
    let mut total_scanned = 0u64;
    let mut total_reclaimed = 0u64;

    for round in 0..KSWAPD_MAX_ROUNDS_PER_WAKE {
        let (free_pages, total_pages) = read_free_total();
        if total_pages == 0 {
            break;
        }
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(total_pages);
        if free_pages >= wm.high_pages {
            break;
        }
        let target = wm
            .kswapd_target(free_pages)
            .clamp(1, KSWAPD_MAX_SCAN_PER_ROUND);
        total_scanned = total_scanned.saturating_add(target as u64);

        let (reclaimed, contended) = reclaim_batch(target);
        total_reclaimed = total_reclaimed.saturating_add(reclaimed as u64);

        if reclaimed == 0 && !contended {
            break;
        }
        if round + 1 < KSWAPD_MAX_ROUNDS_PER_WAKE {
            yield_between_rounds();
        }
    }

    (total_scanned, total_reclaimed)
}

fn kswapd_thread_fn(gen: usize) -> i32 {
    let waitq = kswapd_waitq();
    while KSWAPD_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let wake_requested = KSWAPD_WAKE_PENDING.swap(false, Ordering::AcqRel);
        let mem_stats = mm::FrameAllocator::new().stats();
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(mem_stats.total_physical_pages);

        if !wake_requested && !wm.needs_kswapd(mem_stats.free_physical_pages) {
            if KSWAPD_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            if KSWAPD_WAKE_PENDING.load(Ordering::Acquire) {
                continue;
            }
            match crate::syscall::wait_queue_uninterruptible_since(
                waitq,
                epoch,
                Some(KSWAPD_IDLE_TIMEOUT_NS),
            ) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
            continue;
        }

        // lint-fetch-add: allow
        KSWAPD_RECLAIM_RUNS.fetch_add(1, Ordering::Relaxed);
        let (scanned, stolen) = run_kswapd_reclaim_cycle(
            || {
                let s = mm::FrameAllocator::new().stats();
                (s.free_physical_pages, s.total_physical_pages)
            },
            |target| {
                let _ = mm::reclaim::lru_age_active(target);
                let (mut freed, contended) = mm::page_cache::reclaim_pages_with_status(target);
                if freed < target {
                    freed = freed.saturating_add(mm::reclaim_slab_caches());
                }
                let now_ms = crate::time::current_timestamp_ms();
                let _ = mm::page_cache::maybe_run_background_writeback(now_ms);
                (freed, contended)
            },
            || {
                if !kthread_should_stop() && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire) {
                    crate::force_reschedule();
                }
            },
        );
        mm::reclaim::record_kswapd_scan(scanned, stolen);
        if stolen > 0 {
            KSWAPD_PAGES_RECLAIMED.fetch_add(stolen, Ordering::Relaxed);
        }
    }

    if KSWAPD_GEN.load(Ordering::Acquire) == gen {
        mm::reclaim::clear_kswapd_wakeup_hook();
        KSWAPD_PID.store(0, Ordering::Release);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kswapd_reclaim_cycle_balances_to_high_watermark_and_stops_early() {
        use core::cell::Cell;
        // Total = 6400 pages -> min = 100, low = 125, high = 150.
        let free = Cell::new(90usize);
        let total = 6400usize;
        let mut yields = 0usize;

        let (scanned, reclaimed) = run_kswapd_reclaim_cycle(
            || (free.get(), total),
            |target| {
                let step = target.min(30);
                free.set(free.get() + step);
                (step, false)
            },
            || yields += 1,
        );
        // Round 1: target = 60, reclaims 30 -> free = 120.
        // Round 2: target = 30, reclaims 30 -> free = 150 == high -> stops!
        assert_eq!(free.get(), 150);
        assert_eq!(reclaimed, 60);
        assert_eq!(scanned, 90);
        assert_eq!(yields, 2);
    }

    #[test]
    fn kswapd_reclaim_cycle_breaks_when_no_progress_and_retries_on_contention() {
        use core::cell::Cell;
        let free = Cell::new(50usize);
        let total = 6400usize;
        let mut calls = 0usize;

        let (_scanned, reclaimed) = run_kswapd_reclaim_cycle(
            || (free.get(), total),
            |_target| {
                calls += 1;
                if calls == 1 {
                    // Transient lock contention -> must retry rather than stopping early.
                    (0, true)
                } else if calls == 2 {
                    free.set(free.get() + 10);
                    (10, false)
                } else {
                    // Clean exhaustion -> must stop immediately on round 3.
                    (0, false)
                }
            },
            || {},
        );
        assert_eq!(calls, 3);
        assert_eq!(reclaimed, 10);
        assert_eq!(free.get(), 60);
    }

    #[test]
    fn kswapd_wakeup_coalesces_pending_flag() {
        KSWAPD_WAKE_PENDING.store(false, Ordering::SeqCst);
        let before = KSWAPD_WAKEUPS.load(Ordering::Relaxed);
        wakeup_kswapd();
        wakeup_kswapd();
        assert!(KSWAPD_WAKE_PENDING.load(Ordering::Acquire));
        assert_eq!(KSWAPD_WAKEUPS.load(Ordering::Relaxed), before + 1);
        KSWAPD_WAKE_PENDING.store(false, Ordering::SeqCst);
    }
}
