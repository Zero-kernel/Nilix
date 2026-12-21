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

/// Bounded retry backoff after a zero-progress reclaim pass while memory stays
/// below `low_pages` (100 ms), preventing `kswapd0` from spinning 100% CPU when
/// all remaining pages are pinned or in use.
const KSWAPD_BACKOFF_MS: u64 = 100;
const KSWAPD_BACKOFF_TIMEOUT_NS: u64 = KSWAPD_BACKOFF_MS * 1_000_000;

/// Maximum bounded reclaim rounds per wakeup before yielding back to wait.
const KSWAPD_MAX_ROUNDS_PER_WAKE: usize = 4;

/// Maximum resident page-cache entries scanned per single reclaim round.
const KSWAPD_MAX_SCAN_PER_ROUND: usize = 64;

/// Maximum cold inactive anonymous frame candidates collected per reclaim round.
const KSWAPD_ANON_SWAP_BATCH_CAP: usize = 32;

/// Telemetry snapshot of the background `kswapd0` kernel thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KswapdStats {
    pub running: bool,
    pub pid: ProcessId,
    pub wakeups: u64,
    pub reclaim_runs: u64,
    pub pages_reclaimed: u64,
    pub anon_swapped_out: u64,
}

static KSWAPD_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static KSWAPD_WAITQ: Once<net::WaitQueue> = Once::new();
static KSWAPD_TRANSITIONING: AtomicBool = AtomicBool::new(false);
static KSWAPD_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static KSWAPD_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static KSWAPD_CACHE_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static KSWAPD_BACKOFF_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_GEN: AtomicUsize = AtomicUsize::new(0);
static KSWAPD_PID: AtomicUsize = AtomicUsize::new(0);
static KSWAPD_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_RECLAIM_RUNS: AtomicU64 = AtomicU64::new(0);
static KSWAPD_PAGES_RECLAIMED: AtomicU64 = AtomicU64::new(0);
static KSWAPD_ANON_SWAPPED_OUT: AtomicU64 = AtomicU64::new(0);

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

/// Request a `kswapd0` wakeup. Strictly lock-free and waitqueue-free so it is
/// safe to invoke from ANY context — including buddy allocator cold refills
/// reached while the caller holds `PROCESS_TABLE`, `PT_LOCK`, or `IF=0`.
///
/// Only arms `KSWAPD_WAKE_PENDING`; actual `WaitQueue::wake_all()` delivery
/// runs exclusively from [`poll_or_wake_kswapd`] in lock-free scheduler
/// housekeeping context.
pub fn wakeup_kswapd() {
    let was_pending = KSWAPD_WAKE_PENDING.swap(true, Ordering::AcqRel);
    if !was_pending {
        // lint-fetch-add: allow
        KSWAPD_WAKEUPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Request a `kswapd0` wakeup solely for proactive page-cache trimming.
/// Strictly lock-free and waitqueue-free; wakes `kswapd0` without arming
/// `KSWAPD_WAKE_PENDING` so free memory in `[low, high)` does not latch
/// physical-pressure reclaim or anonymous swap.
pub fn wakeup_kswapd_for_cache_trim() {
    let was_pending = KSWAPD_CACHE_WAKE_PENDING.swap(true, Ordering::AcqRel);
    if !was_pending {
        // lint-fetch-add: allow
        KSWAPD_WAKEUPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Immediately arm and wake `kswapd0` from safe process context (`IF=1`, no
/// `PT_LOCK`, outside IRQ/soft-progress). Clears any active zero-progress
/// backoff so acute `#PF` memory pressure wakes background reclaim promptly.
pub fn kick_kswapd_now() {
    KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    wakeup_kswapd();
    if can_wake_waitq_now() {
        try_wake_kswapd_waitq();
    }
}

/// Process-context helper invoked from periodic scheduler housekeeping ticks
/// (with no `PROCESS_TABLE` or `PT_LOCK` held) to deliver deferred
/// `KSWAPD_WAKE_PENDING` signals or wake `kswapd0` when `free_pages < wm.low_pages`.
pub fn poll_or_wake_kswapd(now_ms: u64, free_pages: usize, total_pages: usize) -> usize {
    if KSWAPD_PID.load(Ordering::Acquire) != 0 {
        let backoff_until = KSWAPD_BACKOFF_UNTIL_MS.load(Ordering::Acquire);
        if backoff_until != 0 && now_ms < backoff_until {
            // Honor bounded zero-progress backoff so periodic ticks do not
            // defeat `kswapd0`'s retry sleep while memory stays pinned.
            return 0;
        }
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(total_pages);
        if wm.needs_kswapd(free_pages) {
            wakeup_kswapd();
            if can_wake_waitq_now() {
                try_wake_kswapd_waitq();
            }
        } else if (KSWAPD_WAKE_PENDING.load(Ordering::Acquire)
            || KSWAPD_CACHE_WAKE_PENDING.load(Ordering::Acquire))
            && can_wake_waitq_now()
        {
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
            crate::cgroup::register_page_cache_protection_hooks();
            mm::reclaim::register_kswapd_wakeup_hook(wakeup_kswapd);
            mm::reclaim::register_kswapd_cache_wakeup_hook(wakeup_kswapd_for_cache_trim);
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
    mm::reclaim::clear_kswapd_cache_wakeup_hook();
    KSWAPD_PID.store(0, Ordering::Release);
    KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    KSWAPD_CACHE_WAKE_PENDING.store(false, Ordering::Release);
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
        anon_swapped_out: KSWAPD_ANON_SWAPPED_OUT.load(Ordering::Relaxed),
    }
}

/// Pure reclaim-latch update helper for `kswapd0` (unit-tested on host).
///
/// Once woken (either by an explicit `wakeup_kswapd()` or by crossing below
/// `low_pages`), `kswapd0` keeps `reclaim_active = true` across bounded
/// reclaim batches until free memory reaches `high_pages` (or a batch makes
/// zero progress, which clears the latch and enters bounded backoff).
#[inline]
fn kswapd_update_reclaim_active(
    reclaim_active: bool,
    wake_requested: bool,
    below_low: bool,
    below_high: bool,
) -> bool {
    if !below_high {
        false
    } else if wake_requested || below_low {
        true
    } else {
        reclaim_active
    }
}

/// Pure sleep/backoff decision helper for `kswapd0` (unit-tested on host).
#[inline]
fn kswapd_wait_timeout_ns(reclaim_active: bool, backoff_required: bool) -> Option<u64> {
    if backoff_required {
        Some(KSWAPD_BACKOFF_TIMEOUT_NS)
    } else if !reclaim_active {
        Some(KSWAPD_IDLE_TIMEOUT_NS)
    } else {
        None
    }
}

/// Per-round outcome from one bounded `kswapd` reclaim batch.
#[derive(Clone, Copy, Default)]
struct KswapdBatchOutcome {
    /// Combined anonymous + file LRU entries examined (fed into `pgscan_kswapd`).
    total_scanned: usize,
    /// File-cache LRU entries examined (used to debit `remaining_sweep_budget`
    /// so anonymous aging never truncates a full file-cache sweep).
    file_scanned: usize,
    /// Subset of `file_scanned` spent examining quarantined `Unevictable`
    /// entries (capped to one pass over `Unevictable` when debiting
    /// `remaining_sweep_budget`, while still counted in `total_scanned`).
    unevictable_scanned: usize,
    /// Quarantined entries rescued back onto `Inactive` during this round
    /// (credited to `remaining_non_unev_budget` so immediate repeat scans of
    /// newly rescued pages do not consume original `Inactive` sweep progress).
    unevictable_rescued: usize,
    /// Referenced `Inactive` file entries promoted to `Active` during this
    /// round (bounded-credited to `remaining_non_unev_budget` for their extra
    /// aging pass).
    file_promoted: usize,
    /// Page-cache LRU pages actually evicted (fed into `pgsteal_kswapd`).
    lru_stolen: usize,
    /// Total pages freed across LRU evictions + slab cache releases.
    total_freed: usize,
    /// `true` when more reclaimable/ageable file work remains in this wake.
    more_work: bool,
}

/// Aggregated outcome of one multi-round `run_kswapd_reclaim_cycle`.
#[derive(Clone, Copy, Default)]
struct KswapdCycleOutcome {
    total_scanned: u64,
    file_scanned: u64,
    unevictable_scanned: u64,
    unevictable_rescued: u64,
    file_promoted: u64,
    lru_stolen: u64,
    total_freed: u64,
    sweep_exhausted: bool,
}

/// Compute the initial full-sweep budget split into two symmetric buckets plus
/// a bounded promotion credit cap from a pre-cycle snapshot of per-list counts:
/// - `non_unev_budget`: 2 passes over pages genuinely on `Active` (clear
///   reference bits + demote) plus 1 pass over `Inactive` (and tracked anon
///   lists when swap is active).
/// - `unev_budget`: 1 pass over pages ALREADY quarantined on `Unevictable` at
///   sweep start (never doubled even if originally quarantined from `Active`).
/// - `promo_credit`: capped at `actual_inactive_file` (at most 1 extra aging
///   pass per original `Inactive` page promoted to `Active` during the sweep).
#[inline]
fn kswapd_initial_sweep_budget(
    actual_active_file: usize,
    actual_inactive_file: usize,
    unevictable_file: usize,
    active_anon: usize,
    inactive_anon: usize,
) -> (usize, usize, usize) {
    let non_unev_budget = actual_active_file
        .saturating_mul(2)
        .saturating_add(actual_inactive_file)
        .saturating_add(active_anon.saturating_mul(2))
        .saturating_add(inactive_anon);
    (non_unev_budget, unevictable_file, actual_inactive_file)
}

/// Choose the per-round `Unevictable` quarantine probe budget from the
/// remaining file scan budget after Active aging:
/// - For budgets `>= 4`, allocate `min(4, after_age_budget / 4)`.
/// - For tiny budgets `1..=3` (e.g. `swappiness = 199` with cold unswappable
///   2 MiB huge anon pages leaving only 1 file scan per round), alternate
///   between ordinary `Inactive` scans and a 1-entry quarantine probe so
///   unpinned quarantined pages still make forward progress and get evicted on
///   the following ordinary scan.
#[inline]
fn kswapd_unev_probe_budget(
    after_age_budget: usize,
    has_unevictable: bool,
    small_budget_turn: &mut bool,
) -> usize {
    if after_age_budget == 0 || !has_unevictable {
        return 0;
    }
    if after_age_budget >= 4 {
        return (after_age_budget / 4).min(4);
    }
    let probe_now = *small_budget_turn;
    *small_budget_turn = !probe_now;
    usize::from(probe_now)
}

/// Debit one zero-progress cycle's file scans symmetrically across the
/// non-quarantine and quarantine sweep buckets, capping each bucket's debit at
/// its own remaining share. Pages rescued from `Unevictable` back to `Inactive`
/// (`unevictable_rescued`) and referenced `Inactive` pages promoted to `Active`
/// (`file_promoted`, bounded by `remaining_promo_credit`) add matching credit
/// to `remaining_non_unev_budget` so repeat/aging scans never cut original
/// `Inactive` sweep progress short. Returns the actual forward sweep debit
/// applied (so callers detect 0-progress contention).
#[inline]
fn kswapd_debit_sweep_budget(
    remaining_non_unev_budget: &mut usize,
    remaining_unev_budget: &mut usize,
    remaining_promo_credit: &mut usize,
    file_scanned: usize,
    unevictable_scanned: usize,
    unevictable_rescued: usize,
    file_promoted: usize,
) -> usize {
    let promo_credit = file_promoted.min(*remaining_promo_credit);
    *remaining_promo_credit = remaining_promo_credit.saturating_sub(promo_credit);
    *remaining_non_unev_budget = remaining_non_unev_budget
        .saturating_add(unevictable_rescued)
        .saturating_add(promo_credit.saturating_mul(2));
    let unev = unevictable_scanned.min(file_scanned);
    let non_unev = file_scanned.saturating_sub(unev);
    let non_unev_debit = non_unev.min(*remaining_non_unev_budget);
    let unev_debit = unev.min(*remaining_unev_budget);
    *remaining_non_unev_budget = remaining_non_unev_budget.saturating_sub(non_unev_debit);
    *remaining_unev_budget = remaining_unev_budget.saturating_sub(unev_debit);
    non_unev_debit.saturating_add(unev_debit)
}

/// Pure bounded reclaim-cycle driver parameterized over memory-stat and reclaim
/// hooks so host unit tests can exercise watermark balancing and exact scan
/// accounting deterministically.
fn run_kswapd_reclaim_cycle<FStats, FReclaim, FYield>(
    mut read_free_total: FStats,
    mut reclaim_batch: FReclaim,
    mut yield_between_rounds: FYield,
) -> KswapdCycleOutcome
where
    FStats: FnMut() -> (usize, usize),
    FReclaim: FnMut(usize) -> KswapdBatchOutcome,
    FYield: FnMut(),
{
    let mut out = KswapdCycleOutcome::default();

    for round in 0..KSWAPD_MAX_ROUNDS_PER_WAKE {
        let (free_pages, total_pages) = read_free_total();
        if total_pages == 0 {
            out.sweep_exhausted = true;
            break;
        }
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(total_pages);
        if free_pages >= wm.high_pages {
            break;
        }
        let target = wm
            .kswapd_target(free_pages)
            .clamp(1, KSWAPD_MAX_SCAN_PER_ROUND);

        let batch = reclaim_batch(target);
        out.total_scanned = out.total_scanned.saturating_add(batch.total_scanned as u64);
        out.file_scanned = out.file_scanned.saturating_add(batch.file_scanned as u64);
        out.unevictable_scanned = out
            .unevictable_scanned
            .saturating_add(batch.unevictable_scanned as u64);
        out.unevictable_rescued = out
            .unevictable_rescued
            .saturating_add(batch.unevictable_rescued as u64);
        out.file_promoted = out.file_promoted.saturating_add(batch.file_promoted as u64);
        out.lru_stolen = out.lru_stolen.saturating_add(batch.lru_stolen as u64);
        out.total_freed = out.total_freed.saturating_add(batch.total_freed as u64);

        if batch.total_freed == 0 && !batch.more_work {
            out.sweep_exhausted = true;
            break;
        }
        if round + 1 < KSWAPD_MAX_ROUNDS_PER_WAKE {
            yield_between_rounds();
        }
    }

    out
}

const KSWAPD_PROACTIVE_TRIM_MAX_ROUNDS: usize = 8;
const KSWAPD_PROACTIVE_TRIM_BATCH_MAX: usize = 64;
/// Maximum consecutive zero-progress proactive-trim wakes (each with bounded
/// scan rounds returning `!exhausted`) before exiting an active below-high
/// trim cycle so sustained stalls (e.g. huge dirty/protected caches) back off
/// instead of retrying forever.
const KSWAPD_PROACTIVE_TRIM_MAX_ZERO_WAKES: u8 = 4;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct KswapdProactiveTrimBatch {
    reclaimed: usize,
    contended: bool,
    exhausted: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct KswapdProactiveTrimOutcome {
    reclaimed: usize,
    rounds_run: usize,
    still_active: bool,
    backoff_needed: bool,
    zero_wakes: u8,
}

/// Pure bounded proactive page-cache trim driver with watermark hysteresis:
/// - A cycle starts when `needs_trim()` reports the 93.75% high watermark (or
///   continues when `was_active` is already true).
/// - Once active, each round computes remaining work against the 87.5% low
///   target (`remaining_to_low()`), so reclaiming the first 64-page batch below
///   93.75% does not prematurely exit before reaching 87.5%.
/// - An incomplete scan (`reclaimed == 0 && !contended && !exhausted`, e.g.
///   spending a 256-scan batch quarantining pinned pages ahead of clean pages)
///   retains the active cycle instead of aborting early, while sustained
///   zero-progress wakes are bounded by `KSWAPD_PROACTIVE_TRIM_MAX_ZERO_WAKES`
///   and backed off via proactive trim's own retry deadline (`backoff_needed`).
fn run_kswapd_proactive_trim_cycle<FNeeds, FRem, FStop, FTrim, FYield>(
    was_active: bool,
    prior_zero_wakes: u8,
    mut needs_trim: FNeeds,
    mut remaining_to_low: FRem,
    mut should_stop: FStop,
    mut trim_batch: FTrim,
    mut yield_between_rounds: FYield,
) -> KswapdProactiveTrimOutcome
where
    FNeeds: FnMut() -> bool,
    FRem: FnMut() -> usize,
    FStop: FnMut() -> bool,
    FTrim: FnMut(usize) -> KswapdProactiveTrimBatch,
    FYield: FnMut(),
{
    let mut out = KswapdProactiveTrimOutcome {
        zero_wakes: prior_zero_wakes,
        ..KswapdProactiveTrimOutcome::default()
    };
    if !was_active && !needs_trim() {
        out.zero_wakes = 0;
        return out;
    }

    let mut active = true;
    for _ in 0..KSWAPD_PROACTIVE_TRIM_MAX_ROUNDS {
        if should_stop() {
            active = false;
            break;
        }
        let rem = remaining_to_low();
        if rem == 0 {
            active = false;
            break;
        }
        let trim_target = rem.clamp(1, KSWAPD_PROACTIVE_TRIM_BATCH_MAX);
        out.rounds_run += 1;
        let batch = trim_batch(trim_target);
        if batch.reclaimed > 0 {
            out.reclaimed = out.reclaimed.saturating_add(batch.reclaimed);
            out.zero_wakes = 0;
            yield_between_rounds();
        } else if batch.contended {
            out.backoff_needed = true;
            active = remaining_to_low() > 0;
            break;
        } else if !batch.exhausted {
            // Scan budget expired (e.g. quarantining pinned pages) before
            // exhausting the cache: yield and continue scanning in subsequent
            // rounds rather than abandoning remaining clean pages.
            yield_between_rounds();
        } else {
            // Truly exhausted all lists with zero reclaimable pages.
            active = false;
            if needs_trim() {
                out.backoff_needed = true;
            }
            break;
        }
    }
    if active && remaining_to_low() == 0 {
        active = false;
    }
    if active && out.reclaimed == 0 && !out.backoff_needed {
        // Every round in this wake returned incomplete (`!exhausted`) with zero
        // reclaimed pages: back off proactive trim and bound total retries so
        // sustained dirty/protected stalls cannot spin.
        let next_zero = out.zero_wakes.saturating_add(1);
        out.zero_wakes = next_zero;
        out.backoff_needed = true;
        if next_zero >= KSWAPD_PROACTIVE_TRIM_MAX_ZERO_WAKES {
            active = false;
            out.zero_wakes = 0;
        }
    } else if !active {
        out.zero_wakes = 0;
    }
    out.still_active = active;
    out
}

fn kswapd_thread_fn(gen: usize) -> i32 {
    let waitq = kswapd_waitq();
    let mut backoff_required = false;
    let mut reclaim_active = false;
    let mut proactive_trim_active = false;
    let mut proactive_trim_zero_wakes: u8 = 0;
    let mut proactive_trim_backoff_until_ms: u64 = 0;
    let mut remaining_non_unev_budget: usize = 0;
    let mut remaining_unev_budget: usize = 0;
    let mut remaining_promo_credit: usize = 0;
    let mut anon_stalled_file_fallback = false;
    let mut unev_small_budget_turn = false;

    while KSWAPD_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let wake_requested = KSWAPD_WAKE_PENDING.swap(false, Ordering::AcqRel);
        let _cache_wake_requested = KSWAPD_CACHE_WAKE_PENDING.swap(false, Ordering::AcqRel);
        if crate::cgroup::has_pending_high_reclaim() {
            let high_freed = crate::cgroup::drain_pending_high_reclaim_cgroups();
            if high_freed > 0 {
                KSWAPD_PAGES_RECLAIMED.fetch_add(high_freed as u64, Ordering::Relaxed);
            }
        }
        let mem_stats = mm::FrameAllocator::new().stats();
        let wm = mm::reclaim::ZoneWatermarks::from_total_pages(mem_stats.total_physical_pages);
        let below_low = wm.needs_kswapd(mem_stats.free_physical_pages);
        let below_high =
            mem_stats.total_physical_pages > 0 && mem_stats.free_physical_pages < wm.high_pages;
        reclaim_active =
            kswapd_update_reclaim_active(reclaim_active, wake_requested, below_low, below_high);
        if reclaim_active {
            // Normal physical-watermark pressure reclaim (including anonymous
            // swap and slab shrinking) has strict priority over proactive
            // page-cache trim.
            proactive_trim_active = false;
            proactive_trim_zero_wakes = 0;
        } else {
            remaining_non_unev_budget = 0;
            remaining_unev_budget = 0;
            remaining_promo_credit = 0;
            anon_stalled_file_fallback = false;
            if !backoff_required {
                let now_ms = crate::time::current_timestamp_ms();
                let trim_due = proactive_trim_backoff_until_ms == 0
                    || now_ms >= proactive_trim_backoff_until_ms;
                if trim_due && (proactive_trim_active || mm::page_cache::needs_proactive_trim()) {
                    proactive_trim_backoff_until_ms = 0;
                    let trim_out = run_kswapd_proactive_trim_cycle(
                        proactive_trim_active,
                        proactive_trim_zero_wakes,
                        mm::page_cache::needs_proactive_trim,
                        mm::page_cache::proactive_trim_remaining,
                        || {
                            KSWAPD_GEN.load(Ordering::Acquire) != gen
                                || kthread_should_stop()
                                || KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
                        },
                        |trim_target| {
                            let (aged_scanned, _) = mm::page_cache::age_active_pages(trim_target);
                            let total_reclaim_budget = trim_target.saturating_mul(4).clamp(64, 256);
                            let (probe_scanned, _) = mm::page_cache::probe_unevictable_budgeted(
                                trim_target.min(16),
                                true,
                            );
                            let reclaim_budget =
                                total_reclaim_budget.saturating_sub(probe_scanned).max(1);
                            let out = mm::page_cache::reclaim_pages_for_proactive_trim(
                                trim_target,
                                reclaim_budget,
                            );
                            mm::reclaim::record_kswapd_scan(
                                aged_scanned
                                    .saturating_add(probe_scanned)
                                    .saturating_add(out.scanned)
                                    as u64,
                                out.reclaimed as u64,
                            );
                            KswapdProactiveTrimBatch {
                                reclaimed: out.reclaimed,
                                contended: out.contended,
                                exhausted: out.exhausted,
                            }
                        },
                        crate::force_reschedule,
                    );
                    if trim_out.reclaimed > 0 {
                        KSWAPD_PAGES_RECLAIMED
                            .fetch_add(trim_out.reclaimed as u64, Ordering::Relaxed);
                    }
                    proactive_trim_active = trim_out.still_active;
                    proactive_trim_zero_wakes = trim_out.zero_wakes;
                    if trim_out.backoff_needed {
                        proactive_trim_backoff_until_ms =
                            crate::time::current_timestamp_ms().saturating_add(KSWAPD_BACKOFF_MS);
                    }
                    if proactive_trim_active && !trim_out.backoff_needed {
                        continue;
                    }
                }
            }
        }

        if let Some(mut timeout_ns) = kswapd_wait_timeout_ns(reclaim_active, backoff_required) {
            if KSWAPD_GEN.load(Ordering::Acquire) != gen
                || kthread_should_stop()
                || KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
            {
                break;
            }
            if !backoff_required
                && (KSWAPD_WAKE_PENDING.load(Ordering::Acquire)
                    || (KSWAPD_CACHE_WAKE_PENDING.load(Ordering::Acquire)
                        && (proactive_trim_backoff_until_ms == 0
                            || crate::time::current_timestamp_ms()
                                >= proactive_trim_backoff_until_ms)))
            {
                continue;
            }
            let backoff_deadline_ms = if backoff_required {
                let until_ms = KSWAPD_BACKOFF_UNTIL_MS.load(Ordering::Acquire);
                let now_ms = crate::time::current_timestamp_ms();
                if until_ms == 0 || now_ms >= until_ms {
                    backoff_required = false;
                    KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
                    continue;
                }
                timeout_ns = until_ms
                    .saturating_sub(now_ms)
                    .saturating_mul(1_000_000)
                    .clamp(1_000_000, KSWAPD_BACKOFF_TIMEOUT_NS);
                until_ms
            } else {
                0
            };
            match crate::syscall::wait_queue_uninterruptible_since(waitq, epoch, Some(timeout_ns)) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
            if backoff_required {
                // Only clear backoff once the monotonic deadline has actually
                // elapsed so short fallback sleeps (e.g. full waiter registry)
                // loop back and sleep the remaining interval while rechecking
                // stop flags.
                let post_now_ms = crate::time::current_timestamp_ms();
                if post_now_ms >= backoff_deadline_ms {
                    backoff_required = false;
                    KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
                }
            }
            continue;
        }

        // Snapshot per-list counts BEFORE starting a new full-sweep cycle so:
        // 1. Quarantine credit covers only pages ALREADY quarantined when the
        //    sweep began (revisits to pages newly quarantined during the cycle
        //    cannot prematurely exhaust `remaining_sweep_budget`).
        // 2. Only pages genuinely on `Active` are doubled (quarantined Active
        //    pages are counted once so an all-quarantined cache finishes in 1
        //    pass instead of looping on 10 ms contention backoff).
        let pre_cycle_sweep_snapshot =
            if remaining_non_unev_budget == 0 && remaining_unev_budget == 0 {
                let (actual_act, actual_inact, pre_unev) = mm::page_cache::lru_list_counts();
                let (anon_act, anon_inact) =
                    if crate::swap::has_active_swap() && mm::reclaim::swappiness() > 0 {
                        mm::reclaim::active_inactive_tracked_node_counts()
                    } else {
                        (0, 0)
                    };
                Some(kswapd_initial_sweep_budget(
                    actual_act,
                    actual_inact,
                    pre_unev,
                    anon_act,
                    anon_inact,
                ))
            } else {
                None
            };

        // lint-fetch-add: allow
        KSWAPD_RECLAIM_RUNS.fetch_add(1, Ordering::Relaxed);
        let cycle = run_kswapd_reclaim_cycle(
            || {
                let s = mm::FrameAllocator::new().stats();
                (s.free_physical_pages, s.total_physical_pages)
            },
            |target| {
                // Share one bounded KSWAPD_MAX_SCAN_PER_ROUND budget across
                // anonymous active aging, swappiness-weighted inactive anon
                // swap-out, file active aging, and file inactive eviction, and
                // flush dirty pages without an unbounded synchronous shrink.
                let anon_age_budget = target.min(KSWAPD_MAX_SCAN_PER_ROUND / 4).max(1);
                let (anon_aged_scanned, _anon_aged_demoted) =
                    mm::reclaim::lru_age_active_counted(anon_age_budget);
                let rem_after_anon_age =
                    KSWAPD_MAX_SCAN_PER_ROUND.saturating_sub(anon_aged_scanned);

                let swappiness = mm::reclaim::swappiness();
                let has_swap = crate::swap::has_active_swap();
                let (_active_anon, inactive_anon) = mm::reclaim::active_inactive_anon_counts();
                let (active_file, inactive_file) = mm::page_cache::active_inactive_file_counts();
                let total_file = active_file.saturating_add(inactive_file);
                let (mut anon_evict_budget, mut base_file_budget) =
                    mm::reclaim::split_reclaim_scan_budget(
                        rem_after_anon_age,
                        swappiness,
                        has_swap,
                        inactive_anon,
                        total_file,
                    );
                // If the previous round spent its full budget on anonymous
                // scanning (e.g. swappiness == 200 over cold unswappable 2 MiB
                // huge pages) and made zero reclaim progress while file pages
                // remain, deduct a fallback file slice UP FRONT so total
                // scanning stays strictly within KSWAPD_MAX_SCAN_PER_ROUND.
                if anon_stalled_file_fallback
                    && base_file_budget == 0
                    && total_file > 0
                    && anon_evict_budget > 0
                {
                    let fallback = (rem_after_anon_age / 4)
                        .max(1)
                        .min(total_file)
                        .min(anon_evict_budget);
                    anon_evict_budget -= fallback;
                    base_file_budget += fallback;
                }

                let mut lru_stolen = 0usize;
                let mut freed = 0usize;
                let mut anon_evict_scanned = 0usize;
                let mut anon_more_work = false;
                let mut anon_low_skipped = 0usize;
                let mut anon_cands = [0u64; KSWAPD_ANON_SWAP_BATCH_CAP];
                let mut anon_cand_len = 0usize;
                if has_swap && swappiness > 0 && anon_evict_budget > 0 {
                    let scan = mm::reclaim::lru_scan_inactive_anon_candidates(
                        anon_evict_budget,
                        &mut anon_cands,
                    );
                    anon_evict_scanned = scan.scanned;
                    anon_cand_len = scan.candidates;
                    anon_more_work = !scan.exhausted || scan.promoted > 0;
                    if anon_cand_len > 0 {
                        let (_attempted, swapped, low_sk) =
                            crate::swap::swap_out_inactive_anon_candidates_with_low(
                                &anon_cands[..anon_cand_len],
                                target,
                                false,
                            );
                        anon_low_skipped = low_sk;
                        if swapped > 0 {
                            lru_stolen = lru_stolen.saturating_add(swapped);
                            freed = freed.saturating_add(swapped);
                            KSWAPD_ANON_SWAPPED_OUT.fetch_add(swapped as u64, Ordering::Relaxed);
                        }
                    }
                }

                // Transfer any unused anonymous scan capacity (e.g. when InactiveAnon
                // held fewer nodes than budgeted) back to file aging and eviction.
                let unused_anon_budget = anon_evict_budget.saturating_sub(anon_evict_scanned);
                let file_budget = base_file_budget.saturating_add(unused_anon_budget);
                anon_stalled_file_fallback =
                    file_budget == 0 && total_file > 0 && freed == 0 && anon_evict_budget > 0;
                let age_budget = target.min((file_budget / 2).max(usize::from(file_budget > 0)));
                let (aged_scanned, _aged_demoted) = mm::page_cache::age_active_pages(age_budget);
                let after_age_budget = file_budget.saturating_sub(aged_scanned);
                // Periodically probe a bounded slice of `Unevictable` even on
                // successful physical-pressure rounds, deducting the probe from
                // `evict_budget` and charging it to `file_scanned` so unpinned
                // cold pages return to `Inactive` tail instead of stranding
                // behind a replenished working set.
                let unev_probe_budget = kswapd_unev_probe_budget(
                    after_age_budget,
                    mm::page_cache::unevictable_file_count() > 0,
                    &mut unev_small_budget_turn,
                );
                let (unev_probed, unev_rescued) =
                    mm::page_cache::probe_unevictable_budgeted(unev_probe_budget, true);
                let evict_budget = after_age_budget.saturating_sub(unev_probed);
                let file_target = target.saturating_sub(freed);
                let out = mm::page_cache::reclaim_pages_budgeted_with_low(
                    file_target,
                    evict_budget,
                    false,
                    false,
                );
                lru_stolen = lru_stolen.saturating_add(out.reclaimed);
                freed = freed.saturating_add(out.reclaimed);

                // Pass 1 tmpfs/shmem swap-out (honoring memory.min / memory.low)
                // when file + anon reclaim did not satisfy `target`.
                let mut shmem_low_skipped = 0usize;
                if freed < target && has_swap && swappiness > 0 {
                    let (shmem_swapped, s_low) =
                        crate::swap::reclaim_shmem_pages(None, target - freed, false);
                    shmem_low_skipped = s_low;
                    if shmem_swapped > 0 {
                        lru_stolen = lru_stolen.saturating_add(shmem_swapped);
                        freed = freed.saturating_add(shmem_swapped);
                    }
                }

                // Pass 2 (`memory.low` best-effort breach fallback while STILL
                // strictly sparing `memory.min`-protected cgroups): only entered
                // when unprotected reclaim could not meet `target`.
                let mut extra_file_scanned = 0usize;
                let mut extra_unev_scanned = 0usize;
                let mut extra_file_promoted = 0usize;
                if freed < target
                    && (out.low_protected_skipped > 0
                        || anon_low_skipped > 0
                        || shmem_low_skipped > 0)
                {
                    if out.low_protected_skipped > 0 && evict_budget > 0 {
                        let out2 = mm::page_cache::reclaim_pages_budgeted_with_low(
                            target - freed,
                            evict_budget,
                            false,
                            true,
                        );
                        extra_file_scanned = extra_file_scanned.saturating_add(out2.scanned);
                        extra_unev_scanned =
                            extra_unev_scanned.saturating_add(out2.unevictable_scanned);
                        extra_file_promoted = extra_file_promoted.saturating_add(out2.promoted);
                        lru_stolen = lru_stolen.saturating_add(out2.reclaimed);
                        freed = freed.saturating_add(out2.reclaimed);
                    }
                    if freed < target && anon_low_skipped > 0 && anon_cand_len > 0 {
                        let (_att2, swapped2, _) =
                            crate::swap::swap_out_inactive_anon_candidates_with_low(
                                &anon_cands[..anon_cand_len],
                                target - freed,
                                true,
                            );
                        if swapped2 > 0 {
                            lru_stolen = lru_stolen.saturating_add(swapped2);
                            freed = freed.saturating_add(swapped2);
                            KSWAPD_ANON_SWAPPED_OUT.fetch_add(swapped2 as u64, Ordering::Relaxed);
                        }
                    }
                    if freed < target && shmem_low_skipped > 0 && has_swap && swappiness > 0 {
                        let (shmem_swapped2, _) =
                            crate::swap::reclaim_shmem_pages(None, target - freed, true);
                        if shmem_swapped2 > 0 {
                            lru_stolen = lru_stolen.saturating_add(shmem_swapped2);
                            freed = freed.saturating_add(shmem_swapped2);
                        }
                    }
                }

                if freed < target {
                    freed = freed.saturating_add(mm::reclaim_slab_caches_budgeted(target - freed));
                }
                let now_ms = crate::time::current_timestamp_ms();
                let flushed = mm::page_cache::maybe_run_background_writeback_no_evict(now_ms);
                let more_work = out.contended
                    || !out.exhausted
                    || aged_scanned > 0
                    || unev_rescued > 0
                    || out.promoted > 0
                    || anon_more_work
                    || flushed > 0;
                let file_scanned = aged_scanned
                    .saturating_add(unev_probed)
                    .saturating_add(out.scanned)
                    .saturating_add(extra_file_scanned)
                    .saturating_add(anon_evict_scanned);
                let unevictable_scanned = unev_probed
                    .saturating_add(out.unevictable_scanned)
                    .saturating_add(extra_unev_scanned);
                KswapdBatchOutcome {
                    total_scanned: anon_aged_scanned.saturating_add(file_scanned),
                    file_scanned,
                    unevictable_scanned,
                    unevictable_rescued: unev_rescued,
                    file_promoted: out.promoted.saturating_add(extra_file_promoted),
                    lru_stolen,
                    total_freed: freed,
                    more_work,
                }
            },
            || {
                if !kthread_should_stop() && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire) {
                    crate::force_reschedule();
                }
            },
        );
        mm::reclaim::record_kswapd_scan(cycle.total_scanned, cycle.lru_stolen);
        if cycle.total_freed > 0 {
            KSWAPD_PAGES_RECLAIMED.fetch_add(cycle.total_freed, Ordering::Relaxed);
            backoff_required = false;
            remaining_non_unev_budget = 0;
            remaining_unev_budget = 0;
            remaining_promo_credit = 0;
            KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
            let post_stats = mm::FrameAllocator::new().stats();
            let post_wm =
                mm::reclaim::ZoneWatermarks::from_total_pages(post_stats.total_physical_pages);
            if post_stats.total_physical_pages == 0
                || post_stats.free_physical_pages >= post_wm.high_pages
            {
                reclaim_active = false;
            } else if !kthread_should_stop() && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire) {
                // Keep `reclaim_active = true` across bounded cycles until
                // `high_pages` is reached, yielding cooperatively between
                // batches so other threads are never starved.
                crate::force_reschedule();
            }
        } else if !cycle.sweep_exhausted && cycle.file_scanned == 0 {
            // Sustained lock contention prevented the cycle from examining any
            // file LRU entries: preserve `remaining_sweep_budget` for actual
            // file scans and wait a bounded contention retry window.
            const KSWAPD_CONTENTION_BACKOFF_MS: u64 = 10;
            let now_ms = crate::time::current_timestamp_ms();
            KSWAPD_BACKOFF_UNTIL_MS.store(
                now_ms.saturating_add(KSWAPD_CONTENTION_BACKOFF_MS),
                Ordering::Release,
            );
            backoff_required = true;
        } else if !cycle.sweep_exhausted {
            // Bounded scan hit its per-round budget with unexamined file LRU
            // entries still ahead (e.g. a long pinned tail ahead of clean
            // evictable pages). Carry a full file-LRU sweep budget across
            // cooperative yields, debiting ONLY file pages examined so
            // anonymous aging never truncates the file sweep prematurely.
            if remaining_non_unev_budget == 0 && remaining_unev_budget == 0 {
                let (non_unev_budget, unev_budget, promo_credit) = pre_cycle_sweep_snapshot
                    .unwrap_or_else(|| {
                        let (actual_act, actual_inact, pre_unev) =
                            mm::page_cache::lru_list_counts();
                        let (anon_act, anon_inact) =
                            if crate::swap::has_active_swap() && mm::reclaim::swappiness() > 0 {
                                mm::reclaim::active_inactive_tracked_node_counts()
                            } else {
                                (0, 0)
                            };
                        kswapd_initial_sweep_budget(
                            actual_act,
                            actual_inact,
                            pre_unev,
                            anon_act,
                            anon_inact,
                        )
                    });
                remaining_non_unev_budget = non_unev_budget;
                remaining_unev_budget = unev_budget;
                remaining_promo_credit = promo_credit;
            }
            let sweep_debit = kswapd_debit_sweep_budget(
                &mut remaining_non_unev_budget,
                &mut remaining_unev_budget,
                &mut remaining_promo_credit,
                cycle.file_scanned as usize,
                cycle.unevictable_scanned as usize,
                cycle.unevictable_rescued as usize,
                cycle.file_promoted as usize,
            );
            let remaining_total = remaining_non_unev_budget.saturating_add(remaining_unev_budget);
            if sweep_debit == 0 && remaining_total > 0 {
                // Only already-credited scans ran while the remaining bucket
                // hit lock contention: back off briefly like contention.
                const KSWAPD_CONTENTION_BACKOFF_MS: u64 = 10;
                let now_ms = crate::time::current_timestamp_ms();
                KSWAPD_BACKOFF_UNTIL_MS.store(
                    now_ms.saturating_add(KSWAPD_CONTENTION_BACKOFF_MS),
                    Ordering::Release,
                );
                backoff_required = true;
            } else if remaining_total > 0 {
                if !kthread_should_stop() && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire) {
                    crate::force_reschedule();
                }
            } else {
                remaining_promo_credit = 0;
                let now_ms = crate::time::current_timestamp_ms();
                KSWAPD_BACKOFF_UNTIL_MS
                    .store(now_ms.saturating_add(KSWAPD_BACKOFF_MS), Ordering::Release);
                backoff_required = true;
            }
        } else {
            // Completed unsuccessful sweep while below high watermark (e.g. only
            // dirty/pinned pages remained): preserve `reclaim_active` across the
            // bounded timed backoff so newly cleaned or unpinned pages are
            // retried once the backoff expires.
            remaining_non_unev_budget = 0;
            remaining_unev_budget = 0;
            remaining_promo_credit = 0;
            let now_ms = crate::time::current_timestamp_ms();
            KSWAPD_BACKOFF_UNTIL_MS
                .store(now_ms.saturating_add(KSWAPD_BACKOFF_MS), Ordering::Release);
            backoff_required = true;
        }
    }

    KSWAPD_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    if KSWAPD_GEN.load(Ordering::Acquire) == gen {
        mm::reclaim::clear_kswapd_wakeup_hook();
        mm::reclaim::clear_kswapd_cache_wakeup_hook();
        KSWAPD_PID.store(0, Ordering::Release);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    static KSWAPD_WAKE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn kswapd_reclaim_cycle_balances_to_high_watermark_and_stops_early() {
        use core::cell::Cell;
        // Total = 6400 pages -> min = 100, low = 125, high = 150.
        let free = Cell::new(90usize);
        let total = 6400usize;
        let mut yields = 0usize;

        let cycle = run_kswapd_reclaim_cycle(
            || (free.get(), total),
            |target| {
                let lru = target.min(20);
                let slab = target.min(30) - lru;
                let step = lru + slab;
                free.set(free.get() + step);
                KswapdBatchOutcome {
                    total_scanned: lru + 9,
                    file_scanned: lru + 5,
                    unevictable_scanned: 0,
                    unevictable_rescued: 0,
                    file_promoted: 0,
                    lru_stolen: lru,
                    total_freed: step,
                    more_work: false,
                }
            },
            || yields += 1,
        );
        // Round 1: target = 60, lru=20 + slab=10 = 30 freed (file=25, anon=4, total=29) -> free = 120.
        // Round 2: target = 30, lru=20 + slab=10 = 30 freed (file=25, anon=4, total=29) -> free = 150 == high -> stops!
        assert_eq!(free.get(), 150);
        assert_eq!(cycle.lru_stolen, 40);
        assert_eq!(cycle.total_freed, 60);
        assert_eq!(cycle.file_scanned, 50);
        assert_eq!(cycle.total_scanned, 58);
        assert!(cycle.lru_stolen <= cycle.file_scanned);
        assert_eq!(yields, 2);
        assert!(!cycle.sweep_exhausted);
    }

    #[test]
    fn kswapd_reclaim_cycle_breaks_when_no_progress_and_retries_on_contention() {
        use core::cell::Cell;
        let free = Cell::new(50usize);
        let total = 6400usize;
        let mut calls = 0usize;

        let cycle = run_kswapd_reclaim_cycle(
            || (free.get(), total),
            |_target| {
                calls += 1;
                if calls == 1 {
                    // Transient lock contention or unfinished scan -> must continue.
                    KswapdBatchOutcome {
                        more_work: true,
                        ..KswapdBatchOutcome::default()
                    }
                } else if calls == 2 {
                    free.set(free.get() + 10);
                    KswapdBatchOutcome {
                        total_scanned: 12,
                        file_scanned: 12,
                        unevictable_scanned: 0,
                        unevictable_rescued: 0,
                        file_promoted: 0,
                        lru_stolen: 10,
                        total_freed: 10,
                        more_work: false,
                    }
                } else {
                    // Clean exhaustion -> must stop immediately on round 3.
                    KswapdBatchOutcome {
                        total_scanned: 8,
                        file_scanned: 8,
                        unevictable_scanned: 0,
                        unevictable_rescued: 0,
                        file_promoted: 0,
                        lru_stolen: 0,
                        total_freed: 0,
                        more_work: false,
                    }
                }
            },
            || {},
        );
        assert_eq!(calls, 3);
        assert_eq!(cycle.lru_stolen, 10);
        assert_eq!(cycle.total_freed, 10);
        assert_eq!(cycle.total_scanned, 20);
        assert_eq!(cycle.file_scanned, 20);
        assert_eq!(free.get(), 60);
        assert!(cycle.sweep_exhausted);

        // Unfinished bounded scans across a long pinned tail (`more_work = true`)
        // with concurrent anon aging must keep `file_scanned` separate from
        // `total_scanned` so the file sweep budget is not truncated early.
        let mut unfinished_calls = 0usize;
        let unfin = run_kswapd_reclaim_cycle(
            || (50, total),
            |_target| {
                unfinished_calls += 1;
                KswapdBatchOutcome {
                    total_scanned: KSWAPD_MAX_SCAN_PER_ROUND,
                    file_scanned: KSWAPD_MAX_SCAN_PER_ROUND - 16,
                    unevictable_scanned: 0,
                    unevictable_rescued: 0,
                    file_promoted: 0,
                    lru_stolen: 0,
                    total_freed: 0,
                    more_work: true,
                }
            },
            || {},
        );
        assert_eq!(unfinished_calls, KSWAPD_MAX_ROUNDS_PER_WAKE);
        assert_eq!(unfin.lru_stolen, 0);
        assert_eq!(unfin.total_freed, 0);
        assert_eq!(
            unfin.total_scanned,
            (KSWAPD_MAX_SCAN_PER_ROUND * KSWAPD_MAX_ROUNDS_PER_WAKE) as u64
        );
        assert_eq!(
            unfin.file_scanned,
            ((KSWAPD_MAX_SCAN_PER_ROUND - 16) * KSWAPD_MAX_ROUNDS_PER_WAKE) as u64
        );
        assert!(!unfin.sweep_exhausted);
    }

    #[test]
    fn kswapd_backs_off_after_zero_progress_even_when_below_low_watermark() {
        // Crossing below low_pages latches reclaim_active and runs without sleeping.
        let active = kswapd_update_reclaim_active(false, false, true, true);
        assert!(active);
        assert_eq!(kswapd_wait_timeout_ns(active, false), None);

        // After a productive batch raises free pages above low_pages (e.g. 5375
        // with low=5120, high=6144) with wake already consumed, reclaim_active
        // MUST stay latched until high_pages is reached.
        let still_active = kswapd_update_reclaim_active(active, false, false, true);
        assert!(still_active);
        assert_eq!(kswapd_wait_timeout_ns(still_active, false), None);

        // Once free pages reach high_pages (`below_high == false`), the latch
        // clears and kswapd enters normal idle sleep even if a stale wake arrived.
        let done = kswapd_update_reclaim_active(still_active, true, false, false);
        assert!(!done);
        assert_eq!(
            kswapd_wait_timeout_ns(done, false),
            Some(KSWAPD_IDLE_TIMEOUT_NS)
        );

        // Hysteresis: between low and high with no active reclaim or wake stays idle.
        let idle = kswapd_update_reclaim_active(false, false, false, true);
        assert!(!idle);
        assert_eq!(
            kswapd_wait_timeout_ns(idle, false),
            Some(KSWAPD_IDLE_TIMEOUT_NS)
        );

        // After a zero-progress pass (e.g. writeback cleaned dirty pages without
        // stealing any in the current batch), kswapd MUST sleep for the bounded
        // backoff timeout AND keep `reclaim_active = true` so that once backoff
        // expires it retries eviction while free memory remains below high_pages.
        assert_eq!(
            kswapd_wait_timeout_ns(still_active, true),
            Some(KSWAPD_BACKOFF_TIMEOUT_NS)
        );
        // Backoff expires with free still between low and high: stays active!
        let after_backoff_below_high =
            kswapd_update_reclaim_active(still_active, false, false, true);
        assert!(after_backoff_below_high);
        assert_eq!(
            kswapd_wait_timeout_ns(after_backoff_below_high, false),
            None
        );
        // Backoff expires after memory recovered to high_pages: clears to idle!
        let after_backoff_at_high = kswapd_update_reclaim_active(still_active, false, false, false);
        assert!(!after_backoff_at_high);
        assert_eq!(
            kswapd_wait_timeout_ns(after_backoff_at_high, false),
            Some(KSWAPD_IDLE_TIMEOUT_NS)
        );
        assert_eq!(
            kswapd_wait_timeout_ns(false, true),
            Some(KSWAPD_BACKOFF_TIMEOUT_NS)
        );
    }

    #[test]
    fn kswapd_wakeup_coalesces_pending_flag() {
        let _guard = KSWAPD_WAKE_TEST_LOCK.lock();
        KSWAPD_WAKE_PENDING.store(false, Ordering::SeqCst);
        let before = KSWAPD_WAKEUPS.load(Ordering::Relaxed);
        wakeup_kswapd();
        wakeup_kswapd();
        assert!(KSWAPD_WAKE_PENDING.load(Ordering::Acquire));
        assert_eq!(KSWAPD_WAKEUPS.load(Ordering::Relaxed), before + 1);
        KSWAPD_WAKE_PENDING.store(false, Ordering::SeqCst);
    }

    #[test]
    fn kswapd_stats_exposes_anon_swapped_out_counter() {
        let before = kswapd_stats().anon_swapped_out;
        KSWAPD_ANON_SWAPPED_OUT.fetch_add(3, Ordering::Relaxed);
        assert_eq!(kswapd_stats().anon_swapped_out, before + 3);
        KSWAPD_ANON_SWAPPED_OUT.fetch_sub(3, Ordering::Relaxed);
    }

    #[test]
    fn kswapd_proactive_trim_cycle_trims_from_high_to_low_across_rounds_and_respects_round_cap() {
        use core::cell::Cell;

        // 2048-slot cache: high = 1920 (93.75%), low = 1792 (87.5%).
        // Starting right at 1920, round 1 reclaims 64 (leaving 1856 < 1920);
        // the active trim cycle MUST continue round 2 to reach 1792 instead of
        // stopping after the first batch.
        let used = Cell::new(1920usize);
        let high_wm = 1920usize;
        let low_target = 1792usize;
        let mut yields = 0usize;

        let out = run_kswapd_proactive_trim_cycle(
            false,
            0,
            || used.get() >= high_wm,
            || used.get().saturating_sub(low_target),
            || false,
            |target| {
                let take = target.min(used.get());
                used.set(used.get() - take);
                KswapdProactiveTrimBatch {
                    reclaimed: take,
                    contended: false,
                    exhausted: false,
                }
            },
            || yields += 1,
        );
        assert_eq!(used.get(), 1792);
        assert_eq!(out.reclaimed, 128);
        assert_eq!(out.rounds_run, 2);
        assert_eq!(yields, 2);
        assert!(!out.still_active);
        assert!(!out.backoff_needed);

        // Large cache needing > 8 rounds (e.g. 640 pages above low target):
        // first call trims 8 * 64 = 512 pages and leaves `still_active = true`
        // so kswapd rechecks physical watermarks and finishes the remaining 128
        // on the next call even though occupancy is now below high_wm.
        let big_used = Cell::new(15_360usize);
        let big_high = 15_360usize;
        let big_low = 14_720usize; // 640 pages delta
        let pass1 = run_kswapd_proactive_trim_cycle(
            false,
            0,
            || big_used.get() >= big_high,
            || big_used.get().saturating_sub(big_low),
            || false,
            |target| {
                big_used.set(big_used.get() - target);
                KswapdProactiveTrimBatch {
                    reclaimed: target,
                    contended: false,
                    exhausted: false,
                }
            },
            || {},
        );
        assert_eq!(pass1.rounds_run, KSWAPD_PROACTIVE_TRIM_MAX_ROUNDS);
        assert_eq!(pass1.reclaimed, 512);
        assert!(pass1.still_active);
        assert!(!pass1.backoff_needed);
        assert!(big_used.get() < big_high);

        let pass2 = run_kswapd_proactive_trim_cycle(
            pass1.still_active,
            pass1.zero_wakes,
            || big_used.get() >= big_high,
            || big_used.get().saturating_sub(big_low),
            || false,
            |target| {
                big_used.set(big_used.get() - target);
                KswapdProactiveTrimBatch {
                    reclaimed: target,
                    contended: false,
                    exhausted: false,
                }
            },
            || {},
        );
        assert_eq!(pass2.rounds_run, 2);
        assert_eq!(pass2.reclaimed, 128);
        assert_eq!(big_used.get(), big_low);
        assert!(!pass2.still_active);
        assert!(!pass2.backoff_needed);
    }

    #[test]
    fn kswapd_proactive_trim_stall_uses_independent_backoff_without_starving_pressure_reclaim() {
        // High cache full of pinned pages: proactive trim reclaims 0 without
        // contention (`exhausted = true`) and requests ONLY its own retry backoff
        // (`backoff_needed`), never setting the global physical-reclaim
        // `backoff_required` flag.
        let global_backoff_before = KSWAPD_BACKOFF_UNTIL_MS.load(Ordering::Acquire);
        let out = run_kswapd_proactive_trim_cycle(
            false,
            0,
            || true,
            || 128,
            || false,
            |_target| KswapdProactiveTrimBatch {
                reclaimed: 0,
                contended: false,
                exhausted: true,
            },
            || {},
        );
        assert_eq!(out.reclaimed, 0);
        assert_eq!(out.rounds_run, 1);
        assert!(!out.still_active);
        assert!(out.backoff_needed);
        assert_eq!(
            KSWAPD_BACKOFF_UNTIL_MS.load(Ordering::Acquire),
            global_backoff_before
        );

        // Even while proactive trim is backed off, physical memory crossing
        // below `low` immediately activates normal pressure reclaim without
        // sleeping on proactive trim's backoff.
        let reclaim_active = kswapd_update_reclaim_active(false, false, true, true);
        assert!(reclaim_active);
        assert_eq!(kswapd_wait_timeout_ns(reclaim_active, false), None);
    }

    #[test]
    fn kswapd_proactive_trim_continues_past_incomplete_scan_and_bounds_sustained_stalls() {
        use core::cell::Cell;

        // 1920/2048 cache (low target 1792): round 1 reclaims 64 (used=1856),
        // round 2 spends its 256-scan budget quarantining pins (`reclaimed=0,
        // exhausted=false`), and round 3 reaches the remaining 64 clean pages
        // behind the pins to finish at 1792.
        let used = Cell::new(1920usize);
        let mut call = 0usize;
        let out = run_kswapd_proactive_trim_cycle(
            false,
            0,
            || used.get() >= 1920,
            || used.get().saturating_sub(1792),
            || false,
            |target| {
                call += 1;
                if call == 2 {
                    KswapdProactiveTrimBatch {
                        reclaimed: 0,
                        contended: false,
                        exhausted: false,
                    }
                } else {
                    used.set(used.get() - target);
                    KswapdProactiveTrimBatch {
                        reclaimed: target,
                        contended: false,
                        exhausted: false,
                    }
                }
            },
            || {},
        );
        assert_eq!(call, 3);
        assert_eq!(used.get(), 1792);
        assert_eq!(out.reclaimed, 128);
        assert!(!out.still_active);
        assert!(!out.backoff_needed);

        // Sustained incomplete zero-progress wakes (e.g. thousands of dirty
        // pages while occupancy sits below high_wm at 1856) must request
        // backoff on every stalled wake and terminate after the retry bound.
        let mut active = true;
        let mut zero_wakes = 0u8;
        for wake in 1..=KSWAPD_PROACTIVE_TRIM_MAX_ZERO_WAKES {
            let res = run_kswapd_proactive_trim_cycle(
                active,
                zero_wakes,
                || false,
                || 64,
                || false,
                |_target| KswapdProactiveTrimBatch {
                    reclaimed: 0,
                    contended: false,
                    exhausted: false,
                },
                || {},
            );
            assert_eq!(res.rounds_run, KSWAPD_PROACTIVE_TRIM_MAX_ROUNDS);
            assert_eq!(res.reclaimed, 0);
            assert!(res.backoff_needed);
            active = res.still_active;
            zero_wakes = res.zero_wakes;
            if wake < KSWAPD_PROACTIVE_TRIM_MAX_ZERO_WAKES {
                assert!(active);
                assert_eq!(zero_wakes, wake);
            } else {
                assert!(!active);
                assert_eq!(zero_wakes, 0);
            }
        }
    }

    #[test]
    fn kswapd_cache_trim_wakeup_does_not_latch_physical_reclaim_between_low_and_high() {
        let _guard = KSWAPD_WAKE_TEST_LOCK.lock();
        KSWAPD_WAKE_PENDING.store(false, Ordering::SeqCst);
        KSWAPD_CACHE_WAKE_PENDING.store(false, Ordering::SeqCst);
        wakeup_kswapd_for_cache_trim();
        assert!(KSWAPD_CACHE_WAKE_PENDING.load(Ordering::Acquire));
        let physical_wake = KSWAPD_WAKE_PENDING.load(Ordering::Acquire);
        assert!(!physical_wake);
        // Free frames between low and high with reclaim idle: a cache-only wake
        // must NOT latch physical-pressure reclaim (or trigger anonymous swap).
        assert!(!kswapd_update_reclaim_active(
            false,
            physical_wake,
            false,
            true
        ));
        KSWAPD_CACHE_WAKE_PENDING.store(false, Ordering::SeqCst);
    }

    #[test]
    fn kswapd_sweep_budget_caps_repeated_quarantine_probe_credit_at_one_pass() {
        // Case 1: 4 already-quarantined Unevictable pages + 252 Inactive pages
        // (251 memory.min + 1 clean page at pos 252). Split buckets: (252, 4, 252).
        // Across 4 rounds of 64 scans (56 Inactive + 8 repeated Unevictable
        // probes), debit is 224 + 4 = 228, leaving (28, 0) so kswapd reaches
        // page 252 without sleeping 100 ms.
        let (mut rem_non_unev, mut rem_unev, mut rem_promo) =
            kswapd_initial_sweep_budget(0, 252, 4, 0, 0);
        assert_eq!((rem_non_unev, rem_unev, rem_promo), (252, 4, 252));

        let debit1 = kswapd_debit_sweep_budget(
            &mut rem_non_unev,
            &mut rem_unev,
            &mut rem_promo,
            256,
            32,
            0,
            0,
        );
        assert_eq!(debit1, 228);
        assert_eq!((rem_non_unev, rem_unev), (28, 0));

        let debit2 = kswapd_debit_sweep_budget(
            &mut rem_non_unev,
            &mut rem_unev,
            &mut rem_promo,
            64,
            8,
            0,
            0,
        );
        assert_eq!(debit2, 28);
        assert_eq!((rem_non_unev, rem_unev), (0, 0));

        // Case 2: Pre-cycle snapshot with empty quarantine (0) and 256 Inactive
        // (255 pinned + 1 clean victim). Revisits to newly quarantined pins get
        // 0 credit and 24 budget remains so kswapd reaches the victim cleanly.
        let (mut non2, mut unev2, mut promo2) = kswapd_initial_sweep_budget(0, 256, 0, 0, 0);
        assert_eq!((non2, unev2, promo2), (256, 0, 256));
        let d2 = kswapd_debit_sweep_budget(&mut non2, &mut unev2, &mut promo2, 256, 24, 0, 0);
        assert_eq!(d2, 232);
        assert_eq!((non2, unev2), (24, 0));

        // Case 3: 256 pinned Active pages already quarantined onto Unevictable
        // (`actual_active = 0, actual_inactive = 0, unevictable = 256`).
        // Counted ONCE in `unev_budget` (256, not 512) so one 256-scan pass
        // finishes the sweep and enters 100 ms backoff cleanly.
        let (mut non3, mut unev3, mut promo3) = kswapd_initial_sweep_budget(0, 0, 256, 0, 0);
        assert_eq!((non3, unev3, promo3), (0, 256, 0));
        let d3 = kswapd_debit_sweep_budget(&mut non3, &mut unev3, &mut promo3, 256, 256, 0, 0);
        assert_eq!(d3, 256);
        assert_eq!((non3, unev3), (0, 0));

        // Case 4: 64 memory.min-protected Inactive pages + 192 quarantined
        // pages (clean unpinned page at pos 33). Repeated Inactive scans (224
        // over 4 rounds) cap at their own 64-unit bucket and CANNOT consume
        // the 192-unit quarantine bucket, leaving 160 quarantine units so the
        // sweep reaches pos 33 without waiting through 100 ms backoff.
        let (mut non4, mut unev4, mut promo4) = kswapd_initial_sweep_budget(0, 64, 192, 0, 0);
        assert_eq!((non4, unev4, promo4), (64, 192, 64));
        let d4 = kswapd_debit_sweep_budget(&mut non4, &mut unev4, &mut promo4, 256, 32, 0, 0);
        assert_eq!(d4, 96);
        assert_eq!((non4, unev4), (0, 160));

        // Case 5: 4 newly unpinned memory.min-protected quarantine pages + 252
        // Inactive pages (251 protected + 1 clean victim). The probe rescues
        // all 4 onto Inactive tail, then eviction immediately scans them plus
        // 248 original Inactive entries across 4 rounds (`file_scanned = 256,
        // unev_scanned = 4, unev_rescued = 4`). Adding `unev_rescued = 4` to
        // `non_unev` leaves 4 remaining so kswapd reaches the victim without
        // sleeping 100 ms.
        let (mut non5, mut unev5, mut promo5) = kswapd_initial_sweep_budget(0, 252, 4, 0, 0);
        assert_eq!((non5, unev5, promo5), (252, 4, 252));
        let d5 = kswapd_debit_sweep_budget(&mut non5, &mut unev5, &mut promo5, 256, 4, 4, 0);
        assert_eq!(d5, 256);
        assert_eq!((non5, unev5), (4, 0));

        // Case 6: Tiny 1..=3 file budgets (e.g. swappiness = 199 with 63 huge
        // anon scans leaving 1 file scan) alternate between ordinary Inactive
        // scans and 1-entry quarantine probes when Unevictable is non-empty.
        let mut small_turn = false;
        assert_eq!(kswapd_unev_probe_budget(1, false, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(3, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(4, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(64, true, &mut small_turn), 4);

        // Case 7: 256 clean Inactive pages where all 256 promote to Active
        // (with the sole unprotected victim at the Active MRU head). Each
        // promoted page needs 2 additional scans (1 Active->Inactive demotion
        // + 1 Inactive eviction attempt), capped at `actual_inactive = 256`
        // credited promotions. After 512 scans (256 promotions + 224 demotions
        // + 32 protected eviction attempts), 256 budget remains so kswapd
        // demotes and evicts the victim without 100 ms backoff, yet the sweep
        // still terminates cleanly once all 256 promotions are credited.
        let (mut non7, mut unev7, mut promo7) = kswapd_initial_sweep_budget(0, 256, 0, 0, 0);
        let d7 = kswapd_debit_sweep_budget(&mut non7, &mut unev7, &mut promo7, 256, 0, 0, 160);
        assert_eq!(d7, 256);
        assert_eq!((non7, unev7, promo7), (320, 0, 96));
        let d7b = kswapd_debit_sweep_budget(&mut non7, &mut unev7, &mut promo7, 256, 0, 0, 96);
        assert_eq!(d7b, 256);
        assert_eq!((non7, unev7, promo7), (256, 0, 0));
        // Further concurrent promotions receive 0 extra credit so the sweep ends.
        let d7c = kswapd_debit_sweep_budget(&mut non7, &mut unev7, &mut promo7, 256, 0, 0, 128);
        assert_eq!(d7c, 256);
        assert_eq!((non7, unev7, promo7), (0, 0, 0));
    }
}
