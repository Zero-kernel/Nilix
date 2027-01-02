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

/// Return `true` iff `pid` is the active `kswapd0` background reclaim thread.
#[inline]
pub fn is_kswapd_pid(pid: ProcessId) -> bool {
    let kswapd_pid = KSWAPD_PID.load(Ordering::Acquire);
    kswapd_pid != 0 && kswapd_pid == pid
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
    /// Subset of `file_scanned` spent aging `Active` file pages (debited
    /// strictly against `KswapdSweepBudget::file_active` so repeated scans of
    /// protected `Inactive` pages cannot exhaust pending file aging work).
    file_aged_scanned: usize,
    /// `Active` file pages demoted to `Inactive` head during this round
    /// (refreshes one full `live_inactive_file` pass in `reconcile_live` so
    /// newly demoted clean pages behind a protected tail are always reached).
    file_demoted: usize,
    /// Subset of `file_scanned` spent examining quarantined `Unevictable`
    /// entries (debited strictly against `KswapdSweepBudget::unev`).
    unevictable_scanned: usize,
    /// Subset of `file_scanned` spent scanning inactive anonymous swap
    /// candidates (debited strictly against `KswapdSweepBudget::anon` so
    /// repeated huge-anon scans cannot exhaust remaining file sweep work).
    anon_scanned: usize,
    /// Referenced `InactiveAnon` entries promoted to `ActiveAnon` during this
    /// round (bounded-credited to `KswapdSweepBudget::anon_active` for demotion).
    anon_promoted: usize,
    /// `ActiveAnon` entries demoted to `InactiveAnon` during this round
    /// (credited to `KswapdSweepBudget::anon_inactive` so newly demoted base
    /// pages receive their swap-out scan pass).
    anon_demoted: usize,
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
    file_aged_scanned: u64,
    file_demoted: u64,
    unevictable_scanned: u64,
    anon_scanned: u64,
    anon_promoted: u64,
    anon_demoted: u64,
    unevictable_rescued: u64,
    file_promoted: u64,
    lru_stolen: u64,
    total_freed: u64,
    sweep_exhausted: bool,
}

/// Maximum consecutive zero-debit cycles on a live non-empty sweep domain
/// before clearing the stale sweep snapshot and falling back to the normal
/// 100 ms `KSWAPD_BACKOFF_MS` window.
const KSWAPD_MAX_ZERO_DEBIT_RETRIES: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KswapdSweepStep {
    ContinueYield,
    ContentionBackoff,
    FullBackoff,
}

/// Symmetric multi-domain full-sweep budget for `kswapd` zero-progress tracking:
/// - `file_active`: 2 aging passes over genuine `Active` file pages (debited
///   strictly by `file_aged_scanned` so repeated scans of protected `Inactive`
///   pages can never exhaust pending file aging work)
/// - `file_inactive`: 1 pass over `Inactive` file pages (refreshed to one full
///   `live_inactive_file` pass after `Active -> Inactive` file demotions so
///   demoted clean pages behind a protected tail are always reached)
/// - `unev`: 1 pass over pages ALREADY quarantined on `Unevictable` at start
/// - `anon_active`: 2 aging passes over `ActiveAnon` (debited strictly by
///   `anon_aged_scanned` so repeated `InactiveAnon` scans of unswappable huge
///   pages can never exhaust pending `ActiveAnon` aging work)
/// - `anon_inactive`: 1 pass over `InactiveAnon` (refreshed to one full
///   `live_inactive_anon` pass after `ActiveAnon -> InactiveAnon` demotions)
/// - `file_promo_credit` / `anon_promo_credit`: capped at pre-sweep Inactive
///   counts (each promoted page grants 1 demotion scan in its `*_active` bucket;
///   once demoted, `*_demote_refresh` grants its subsequent Inactive traversal)
///
/// Each domain is debited strictly against its own remaining share so repeated
/// scans in one domain (pinned quarantine, protected Inactive, or unswappable
/// 2 MiB huge anon pages) can never exhaust another domain's sweep progress.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct KswapdSweepBudget {
    file_active: usize,
    file_inactive: usize,
    unev: usize,
    anon_active: usize,
    anon_inactive: usize,
    file_promo_credit: usize,
    anon_promo_credit: usize,
    file_demote_refresh: bool,
    anon_demote_refresh: bool,
}

impl KswapdSweepBudget {
    #[inline]
    const fn from_snapshot(
        actual_active_file: usize,
        actual_inactive_file: usize,
        unevictable_file: usize,
        active_anon: usize,
        inactive_anon: usize,
    ) -> Self {
        Self {
            file_active: actual_active_file.saturating_mul(2),
            file_inactive: actual_inactive_file,
            unev: unevictable_file,
            anon_active: active_anon.saturating_mul(2),
            anon_inactive: inactive_anon,
            file_promo_credit: actual_inactive_file,
            anon_promo_credit: inactive_anon,
            file_demote_refresh: false,
            anon_demote_refresh: false,
        }
    }

    #[inline]
    const fn file_pending(&self) -> bool {
        self.file_active > 0 || self.file_inactive > 0 || self.file_demote_refresh
    }

    #[inline]
    const fn anon_pending(&self) -> bool {
        self.anon_active > 0 || self.anon_inactive > 0 || self.anon_demote_refresh
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        !self.file_pending() && self.unev == 0 && !self.anon_pending()
    }

    #[inline]
    fn clear(&mut self) {
        *self = Self::default();
    }

    /// Debit one zero-progress cycle across the independent sweep domains.
    /// Returns the total forward sweep debit applied (so callers detect
    /// zero-progress contention).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn debit(
        &mut self,
        file_scanned: usize,
        file_aged_scanned: usize,
        file_demoted: usize,
        unevictable_scanned: usize,
        anon_scanned: usize,
        anon_aged_scanned: usize,
        anon_demoted: usize,
        unevictable_rescued: usize,
        file_promoted: usize,
        anon_promoted: usize,
    ) -> usize {
        let file_promo = file_promoted.min(self.file_promo_credit);
        self.file_promo_credit = self.file_promo_credit.saturating_sub(file_promo);
        self.file_active = self.file_active.saturating_add(file_promo);
        self.file_inactive = self.file_inactive.saturating_add(unevictable_rescued);

        let anon_promo = anon_promoted.min(self.anon_promo_credit);
        self.anon_promo_credit = self.anon_promo_credit.saturating_sub(anon_promo);
        self.anon_active = self.anon_active.saturating_add(anon_promo);

        let unev = unevictable_scanned.min(file_scanned);
        let anon_evict = anon_scanned.min(file_scanned.saturating_sub(unev));
        let ordinary_file = file_scanned.saturating_sub(unev).saturating_sub(anon_evict);
        let file_age = file_aged_scanned.min(ordinary_file);
        let file_evict = ordinary_file.saturating_sub(file_age);

        let file_age_debit = file_age.min(self.file_active);
        let file_demote_credit = file_demoted.min(file_age_debit);
        if file_demote_credit > 0 {
            // Newly demoted file pages land on the `Inactive` HEAD behind any
            // `memory.min`-protected tail; refresh one full `live_inactive_file`
            // pass in `reconcile_live` so routing keeps file scans enabled until
            // those demoted clean pages are reached.
            self.file_demote_refresh = true;
        }
        let file_evict_debit = file_evict.min(self.file_inactive);
        let unev_debit = unev.min(self.unev);

        let anon_age_debit = anon_aged_scanned.min(self.anon_active);
        let anon_demote_credit = anon_demoted.min(anon_age_debit);
        if anon_demote_credit > 0 {
            // Newly demoted anon pages are pushed onto the `InactiveAnon` HEAD
            // behind any unswappable huge nodes at the tail; refresh one full
            // `live_inactive_anon` pass in `reconcile_live` so routing does
            // not disable anon swap before those demoted pages are reached.
            self.anon_demote_refresh = true;
        }
        let anon_evict_debit = anon_evict.min(self.anon_inactive);

        self.file_active = self.file_active.saturating_sub(file_age_debit);
        self.file_inactive = self.file_inactive.saturating_sub(file_evict_debit);
        self.unev = self.unev.saturating_sub(unev_debit);
        self.anon_active = self.anon_active.saturating_sub(anon_age_debit);
        self.anon_inactive = self.anon_inactive.saturating_sub(anon_evict_debit);

        file_age_debit
            .saturating_add(file_evict_debit)
            .saturating_add(unev_debit)
            .saturating_add(anon_age_debit)
            .saturating_add(anon_evict_debit)
    }

    /// Retire stale sweep credit for domains that shrank, emptied, or were
    /// disabled mid-sweep (e.g. `POSIX_FADV_DONTNEED` invalidating quarantined
    /// pages, or swapoff / `swappiness = 0`). Never inflates any domain above
    /// its remaining snapshotted budget, except refreshing one full Inactive
    /// traversal when active demotions occurred in that domain.
    #[inline]
    fn reconcile_live(
        &mut self,
        live_active_file: usize,
        live_inactive_file: usize,
        live_unevictable_file: usize,
        live_active_anon: usize,
        live_inactive_anon: usize,
    ) {
        if live_active_file == 0 && live_inactive_file == 0 {
            self.file_active = 0;
            self.file_inactive = 0;
            self.file_promo_credit = 0;
            self.file_demote_refresh = false;
        } else {
            self.file_promo_credit = self.file_promo_credit.min(live_inactive_file);
            self.file_active = self.file_active.min(live_active_file.saturating_mul(2));
            if self.file_demote_refresh {
                self.file_demote_refresh = false;
                self.file_inactive = live_inactive_file;
            } else {
                self.file_inactive = self.file_inactive.min(live_inactive_file);
            }
        }
        self.unev = self.unev.min(live_unevictable_file);
        if live_active_anon == 0 && live_inactive_anon == 0 {
            self.anon_active = 0;
            self.anon_inactive = 0;
            self.anon_promo_credit = 0;
            self.anon_demote_refresh = false;
        } else {
            self.anon_promo_credit = self.anon_promo_credit.min(live_inactive_anon);
            self.anon_active = self.anon_active.min(live_active_anon.saturating_mul(2));
            if self.anon_demote_refresh {
                self.anon_demote_refresh = false;
                self.anon_inactive = live_inactive_anon;
            } else {
                self.anon_inactive = self.anon_inactive.min(live_inactive_anon);
            }
        }
    }

    /// Classify the post-debit action for a non-exhausted zero-freed cycle.
    /// Retries on zero debit against a live non-empty domain are bounded so
    /// persistent contention or extreme budget starvation cannot loop at 10 ms
    /// indefinitely instead of refreshing the snapshot after normal backoff.
    #[inline]
    fn classify_post_debit(
        &mut self,
        sweep_debit: usize,
        zero_debit_retries: &mut u8,
    ) -> KswapdSweepStep {
        if self.is_empty() {
            *zero_debit_retries = 0;
            self.clear();
            KswapdSweepStep::FullBackoff
        } else if sweep_debit == 0 {
            let next = zero_debit_retries.saturating_add(1);
            if next >= KSWAPD_MAX_ZERO_DEBIT_RETRIES {
                *zero_debit_retries = 0;
                self.clear();
                KswapdSweepStep::FullBackoff
            } else {
                *zero_debit_retries = next;
                KswapdSweepStep::ContentionBackoff
            }
        } else {
            *zero_debit_retries = 0;
            KswapdSweepStep::ContinueYield
        }
    }
}

/// Clamp `kswapd`'s idle wait timeout to a pending proactive-trim retry
/// deadline (`trim_backoff_until_ms`) when proactive trim is active or still
/// above high watermark. Returns `None` if the deadline has already elapsed
/// (caller should retry immediately without sleeping).
#[inline]
fn kswapd_clamp_proactive_wait_ns(
    timeout_ns: u64,
    now_ms: u64,
    trim_backoff_until_ms: u64,
    trim_pending: bool,
) -> Option<u64> {
    if trim_backoff_until_ms == 0 || !trim_pending {
        return Some(timeout_ns);
    }
    if now_ms >= trim_backoff_until_ms {
        return None;
    }
    let rem_ns = trim_backoff_until_ms
        .saturating_sub(now_ms)
        .saturating_mul(1_000_000)
        .clamp(1_000_000, KSWAPD_BACKOFF_TIMEOUT_NS);
    Some(timeout_ns.min(rem_ns))
}

/// Redirect scan budget away from domains whose sweep share is already spent
/// with zero reclaim progress in the current `kswapd` sweep cycle until the
/// sweep resets.
/// Returns `(allow_anon, effective_has_swap, effective_total_file, focus_unev)`.
#[inline]
fn kswapd_sweep_domain_routing(
    sweep_budget: &KswapdSweepBudget,
    has_swap: bool,
    total_file: usize,
) -> (bool, bool, usize, bool) {
    if sweep_budget.is_empty() {
        return (true, has_swap, total_file, false);
    }
    let file_pending = sweep_budget.file_pending();
    let unev_pending = sweep_budget.unev > 0;
    let anon_pending = sweep_budget.anon_pending();

    let allow_anon = anon_pending || (!file_pending && !unev_pending);
    let effective_has_swap =
        has_swap && (sweep_budget.anon_inactive > 0 || (!file_pending && !unev_pending));
    let effective_total_file = if file_pending || unev_pending {
        total_file
    } else {
        0
    };
    let focus_unev = !file_pending && unev_pending;
    (
        allow_anon,
        effective_has_swap,
        effective_total_file,
        focus_unev,
    )
}

/// Bounded two-phase `memory.low` breach state for `kswapd` file reclaim:
/// 1. Phase 1 (`skipped_in_sweep && unprotected_remaining > 0`): finish
///    scanning all fresh unexamined `Inactive` pages with `memory.low`
///    protection intact so unprotected clean pages later in the list are
///    reclaimed before breaching any `memory.low`-protected cgroup.
/// 2. Phase 2 (`breach_remaining > 0`): once the full unprotected pass yields
///    zero reclaimable pages and at least one `memory.low` page was skipped,
///    allow up to one full `Inactive` traversal in breach mode (`ignore_low = true`)
///    so skipped `memory.low` pages are always reached even if Pass 1 + Pass 2
///    step sizes divide the list length (e.g. 56 + 56 = 112).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct KswapdFileLowState {
    skipped_in_sweep: bool,
    unprotected_remaining: Option<usize>,
    unprotected_unev_remaining: Option<usize>,
    breach_remaining: usize,
}

impl KswapdFileLowState {
    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    const fn pass1_ignore_low(&self) -> bool {
        self.breach_remaining > 0
    }

    /// Returns `(pending_inactive_scans, pending_unevictable_scans)` required
    /// before this two-phase `memory.low` state can settle.
    #[inline]
    const fn pending_scans(&self) -> (usize, usize) {
        if self.breach_remaining > 0 {
            (self.breach_remaining, 0)
        } else if self.skipped_in_sweep {
            let inact = match self.unprotected_remaining {
                Some(rem) => rem,
                None => 0,
            };
            let unev = match self.unprotected_unev_remaining {
                Some(rem) => rem,
                None => 0,
            };
            (inact, unev)
        } else {
            (0, 0)
        }
    }

    #[inline]
    const fn has_pending_work(&self) -> bool {
        let (inact, unev) = self.pending_scans();
        inact > 0 || unev > 0
    }

    /// Update state after Pass 1 (`reclaim_pages_budgeted_with_low`), returning
    /// `true` if Pass 2 (`ignore_low = true`) should run immediately in this
    /// round (i.e. both the unprotected `Inactive` pass AND the initial
    /// `Unevictable` quarantine pass completed with zero reclaimed pages and
    /// at least one `memory.low` page was skipped).
    ///
    /// Snapshots `pre_pass1_inactive_file` and `pre_probe_unevictable_file`
    /// once before the first unprotected scan and debits each examined page
    /// once so quarantined pages are never double-counted and unpinned
    /// unprotected quarantine pages are reached before breaching `memory.low`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn on_pass1(
        &mut self,
        was_breach: bool,
        reclaimed: usize,
        ordinary_scanned: usize,
        unev_scanned_total: usize,
        exhausted: bool,
        low_skipped: usize,
        pre_pass1_inactive_file: usize,
        post_pass1_inactive_file: usize,
        pre_probe_unevictable_file: usize,
        post_pass1_unevictable_file: usize,
        unev_rescued_tail: usize,
        aged_demoted_head: usize,
    ) -> bool {
        if reclaimed > 0 {
            self.reset();
            return false;
        }
        if was_breach {
            self.breach_remaining = if exhausted || post_pass1_inactive_file == 0 {
                0
            } else {
                self.breach_remaining.saturating_sub(ordinary_scanned)
            };
            if self.breach_remaining == 0 {
                self.reset();
            }
            return false;
        }
        // Tail rescues (`unev_rescued_tail`) land at `Inactive` tail (+1 scan
        // each), whereas Active demotions (`aged_demoted_head`) land at
        // `Inactive` head behind all existing entries so they require a full
        // `pre_pass1_inactive_file` traversal to be reached before breaching
        // `memory.low`.
        let inact_rem = match self.unprotected_remaining {
            Some(prev) if aged_demoted_head > 0 => prev.max(pre_pass1_inactive_file),
            Some(prev) => prev.saturating_add(unev_rescued_tail),
            None => pre_pass1_inactive_file,
        };
        let next_inact_rem = if exhausted || post_pass1_inactive_file == 0 {
            0
        } else {
            inact_rem.saturating_sub(ordinary_scanned)
        };
        self.unprotected_remaining = Some(next_inact_rem);

        let unev_rem = match self.unprotected_unev_remaining {
            Some(prev) => prev,
            None => pre_probe_unevictable_file,
        };
        let next_unev_rem = if exhausted || post_pass1_unevictable_file == 0 {
            0
        } else {
            unev_rem
                .saturating_sub(unev_scanned_total)
                .min(post_pass1_unevictable_file)
        };
        self.unprotected_unev_remaining = Some(next_unev_rem);

        if low_skipped > 0 {
            self.skipped_in_sweep = true;
        }
        self.skipped_in_sweep && next_inact_rem == 0 && next_unev_rem == 0
    }

    /// Update state after an immediate Pass 2 breach attempt.
    #[inline]
    fn on_pass2(
        &mut self,
        reclaimed: usize,
        ordinary_scanned: usize,
        exhausted: bool,
        live_inactive_file: usize,
    ) {
        if reclaimed > 0 || exhausted || live_inactive_file == 0 {
            self.reset();
        } else {
            self.skipped_in_sweep = false;
            self.unprotected_remaining = None;
            self.unprotected_unev_remaining = None;
            self.breach_remaining = live_inactive_file.saturating_sub(ordinary_scanned);
        }
    }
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
        out.file_aged_scanned = out
            .file_aged_scanned
            .saturating_add(batch.file_aged_scanned as u64);
        out.file_demoted = out.file_demoted.saturating_add(batch.file_demoted as u64);
        out.unevictable_scanned = out
            .unevictable_scanned
            .saturating_add(batch.unevictable_scanned as u64);
        out.anon_scanned = out.anon_scanned.saturating_add(batch.anon_scanned as u64);
        out.anon_promoted = out.anon_promoted.saturating_add(batch.anon_promoted as u64);
        out.anon_demoted = out.anon_demoted.saturating_add(batch.anon_demoted as u64);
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
    let mut sweep_budget = KswapdSweepBudget::default();
    let mut high_retries = crate::cgroup::HighReclaimRetries::default();
    let mut sweep_zero_debit_retries: u8 = 0;
    let mut anon_stalled_file_fallback = false;
    let mut file_low_state = KswapdFileLowState::default();
    let mut unev_small_budget_turn = false;

    while KSWAPD_GEN.load(Ordering::Acquire) == gen
        && !kthread_should_stop()
        && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire)
    {
        let epoch = waitq.wake_epoch();
        let wake_requested = KSWAPD_WAKE_PENDING.swap(false, Ordering::AcqRel);
        let _cache_wake_requested = KSWAPD_CACHE_WAKE_PENDING.swap(false, Ordering::AcqRel);
        if !high_retries.is_empty() || crate::cgroup::has_pending_high_reclaim() {
            let high_freed =
                crate::cgroup::drain_pending_high_reclaim_cgroups_with(&mut high_retries);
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
            sweep_budget.clear();
            sweep_zero_debit_retries = 0;
            anon_stalled_file_fallback = false;
            file_low_state.reset();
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
                // A busy charging task can still hold its PCB across a
                // local yield. Allow one normal backoff interval before
                // retrying its shortfall, or resume on an earlier wake.
                if !high_retries.is_empty() {
                    timeout_ns = timeout_ns.min(KSWAPD_BACKOFF_TIMEOUT_NS);
                }
                // Clamp idle sleep to a pending proactive-trim retry deadline
                // so an active trim cycle retries at 100 ms instead of waiting
                // a full 500 ms idle timeout (while physical-pressure wakes
                // still interrupt `wait_queue_uninterruptible_since` immediately).
                let trim_pending = proactive_trim_backoff_until_ms != 0
                    && (proactive_trim_active || mm::page_cache::needs_proactive_trim());
                if trim_pending {
                    let now_ms = crate::time::current_timestamp_ms();
                    match kswapd_clamp_proactive_wait_ns(
                        timeout_ns,
                        now_ms,
                        proactive_trim_backoff_until_ms,
                        true,
                    ) {
                        Some(clamped) => timeout_ns = clamped,
                        None => {
                            proactive_trim_backoff_until_ms = 0;
                            continue;
                        }
                    }
                }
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
        let pre_cycle_sweep_snapshot = if sweep_budget.is_empty() {
            let (actual_act, actual_inact, pre_unev) = mm::page_cache::lru_list_counts();
            let (anon_act, anon_inact) =
                if crate::swap::has_active_swap() && mm::reclaim::swappiness() > 0 {
                    mm::reclaim::anon_sweep_counts()
                } else {
                    (0, 0)
                };
            Some(KswapdSweepBudget::from_snapshot(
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
        let sweep_budget_snapshot = sweep_budget;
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
                // Once a domain's sweep credit is spent with zero progress,
                // redirect its share to remaining domains until the sweep resets.
                let swappiness = mm::reclaim::swappiness();
                let has_swap = crate::swap::has_active_swap();
                let (_active_anon, inactive_anon) = mm::reclaim::active_inactive_anon_counts();
                let (active_file, inactive_file) = mm::page_cache::active_inactive_file_counts();
                let total_file = active_file.saturating_add(inactive_file);
                let (allow_anon, effective_has_swap, effective_total_file, focus_unev) =
                    kswapd_sweep_domain_routing(&sweep_budget_snapshot, has_swap, total_file);

                let (anon_aged_scanned, anon_aged_demoted) = if allow_anon {
                    let anon_age_budget = target.min(KSWAPD_MAX_SCAN_PER_ROUND / 4).max(1);
                    mm::reclaim::lru_age_active_counted(anon_age_budget)
                } else {
                    (0, 0)
                };
                let effective_has_swap = effective_has_swap || (has_swap && anon_aged_demoted > 0);
                let rem_after_anon_age =
                    KSWAPD_MAX_SCAN_PER_ROUND.saturating_sub(anon_aged_scanned);

                let (mut anon_evict_budget, mut base_file_budget) =
                    mm::reclaim::split_reclaim_scan_budget(
                        rem_after_anon_age,
                        swappiness,
                        effective_has_swap,
                        inactive_anon,
                        effective_total_file,
                    );
                // If the previous round spent its full budget on anonymous
                // scanning (e.g. swappiness == 200 over cold unswappable 2 MiB
                // huge pages) and made zero reclaim progress while file pages
                // remain, deduct a fallback file slice UP FRONT so total
                // scanning stays strictly within KSWAPD_MAX_SCAN_PER_ROUND.
                if anon_stalled_file_fallback
                    && base_file_budget == 0
                    && effective_total_file > 0
                    && anon_evict_budget > 0
                {
                    let fallback = (rem_after_anon_age / 4)
                        .max(1)
                        .min(effective_total_file)
                        .min(anon_evict_budget);
                    anon_evict_budget -= fallback;
                    base_file_budget += fallback;
                }

                let mut lru_stolen = 0usize;
                let mut freed = 0usize;
                let mut anon_evict_scanned = 0usize;
                let mut anon_promoted = 0usize;
                let mut anon_more_work = false;
                let mut anon_low_skipped = 0usize;
                let mut anon_cands = [0u64; KSWAPD_ANON_SWAP_BATCH_CAP];
                let mut anon_cand_len = 0usize;
                if effective_has_swap && swappiness > 0 && anon_evict_budget > 0 {
                    let scan =
                        crate::swap::scan_swap_candidates(anon_evict_budget, &mut anon_cands, None);
                    anon_evict_scanned = scan.scanned;
                    anon_promoted = scan.promoted;
                    anon_cand_len = scan.candidates;
                    anon_more_work = !scan.exhausted || scan.promoted > 0;
                    if anon_cand_len > 0 {
                        let (_attempted, swapped, low_sk) = crate::swap::swap_out_kswapd_anon(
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
                // held fewer nodes than budgeted) back to file aging and eviction,
                // unless the file+unevictable sweep is already exhausted and only
                // anonymous sweep work remains.
                let file_sweep_exhausted = !sweep_budget_snapshot.is_empty()
                    && !sweep_budget_snapshot.file_pending()
                    && sweep_budget_snapshot.unev == 0
                    && !file_low_state.has_pending_work();
                let unused_anon_budget = anon_evict_budget.saturating_sub(anon_evict_scanned);
                let file_budget = if file_sweep_exhausted {
                    0
                } else {
                    base_file_budget.saturating_add(unused_anon_budget)
                };
                anon_stalled_file_fallback = file_budget == 0
                    && effective_total_file > 0
                    && freed == 0
                    && anon_evict_budget > 0;
                let pass1_was_breach = file_budget > 0 && file_low_state.pass1_ignore_low();
                let (
                    aged_scanned,
                    aged_demoted,
                    unev_probed,
                    unev_rescued,
                    evict_budget,
                    pre_probe_unev,
                    pre_pass1_inact,
                    out,
                ) = if file_budget > 0 {
                    let skip_file_aging = focus_unev
                        || (!sweep_budget_snapshot.is_empty()
                            && sweep_budget_snapshot.file_active == 0);
                    let age_budget = if skip_file_aging {
                        0
                    } else {
                        target.min((file_budget / 2).max(1))
                    };
                    let (aged_scanned, aged_demoted) = mm::page_cache::age_active_pages(age_budget);
                    let after_age_budget = file_budget.saturating_sub(aged_scanned);
                    let pre_probe_unev = mm::page_cache::unevictable_file_count();
                    let has_unev = pre_probe_unev > 0;
                    let unev_probe_budget = if focus_unev {
                        if has_unev && after_age_budget > 0 {
                            (after_age_budget / 2).max(1)
                        } else {
                            0
                        }
                    } else {
                        kswapd_unev_probe_budget(
                            after_age_budget,
                            has_unev,
                            &mut unev_small_budget_turn,
                        )
                    };
                    let (unev_probed, unev_rescued) =
                        mm::page_cache::probe_unevictable_budgeted(unev_probe_budget, true);
                    let evict_budget = after_age_budget.saturating_sub(unev_probed);
                    let file_target = target.saturating_sub(freed);
                    let (_, pre_pass1_inact, _) = mm::page_cache::lru_list_counts();
                    let out = mm::page_cache::reclaim_pages_budgeted_with_low(
                        file_target,
                        evict_budget,
                        false,
                        pass1_was_breach,
                    );
                    (
                        aged_scanned,
                        aged_demoted,
                        unev_probed,
                        unev_rescued,
                        evict_budget,
                        pre_probe_unev,
                        pre_pass1_inact,
                        out,
                    )
                } else {
                    let mut out = mm::page_cache::ShrinkOutcome::default();
                    out.exhausted = true;
                    (0, 0, 0, 0, 0, 0, 0, out)
                };
                lru_stolen = lru_stolen.saturating_add(out.reclaimed);
                freed = freed.saturating_add(out.reclaimed);
                let run_file_pass2 = if file_budget > 0 {
                    let (_, post_pass1_inact, post_pass1_unev) = mm::page_cache::lru_list_counts();
                    file_low_state.on_pass1(
                        pass1_was_breach,
                        out.reclaimed,
                        out.scanned.saturating_sub(out.unevictable_scanned),
                        unev_probed.saturating_add(out.unevictable_scanned),
                        out.exhausted,
                        out.low_protected_skipped,
                        pre_pass1_inact,
                        post_pass1_inact,
                        pre_probe_unev,
                        post_pass1_unev,
                        unev_rescued,
                        aged_demoted,
                    )
                } else {
                    false
                };

                // Pass 1 tmpfs/shmem swap-out (honoring memory.min / memory.low)
                // when file + anon reclaim did not satisfy `target`. Gated on
                // actual `has_swap` rather than `effective_has_swap` so tmpfs
                // inodes that become unlocked remain reclaimable even after
                // anonymous LRU scanning completes its pass.
                let mut shmem_low_skipped = 0usize;
                if freed < target && has_swap && swappiness > 0 {
                    let (shmem_swapped, s_low) =
                        crate::swap::reclaim_kswapd_shmem(target - freed, false);
                    shmem_low_skipped = s_low;
                    if shmem_swapped > 0 {
                        lru_stolen = lru_stolen.saturating_add(shmem_swapped);
                        freed = freed.saturating_add(shmem_swapped);
                    }
                }

                // Pass 2 (`memory.low` best-effort breach fallback while STILL
                // strictly sparing `memory.min`-protected cgroups): only entered
                // when unprotected reclaim could not meet `target` (and for
                // page-cache file pages, strictly after the full unprotected
                // Inactive traversal finishes so fresh unprotected pages later
                // in the list are never preempted by a `memory.low` breach).
                let mut extra_file_scanned = 0usize;
                let mut extra_unev_scanned = 0usize;
                let mut extra_file_promoted = 0usize;
                if freed < target
                    && (run_file_pass2 || anon_low_skipped > 0 || shmem_low_skipped > 0)
                {
                    if run_file_pass2 && evict_budget > 0 {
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
                        let (_, live_inact_file, _) = mm::page_cache::lru_list_counts();
                        file_low_state.on_pass2(
                            out2.reclaimed,
                            out2.scanned.saturating_sub(out2.unevictable_scanned),
                            out2.exhausted,
                            live_inact_file,
                        );
                    }
                    if freed < target && anon_low_skipped > 0 && anon_cand_len > 0 {
                        let (_att2, swapped2, _) = crate::swap::swap_out_kswapd_anon(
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
                            crate::swap::reclaim_kswapd_shmem(target - freed, true);
                        if shmem_swapped2 > 0 {
                            lru_stolen = lru_stolen.saturating_add(shmem_swapped2);
                            freed = freed.saturating_add(shmem_swapped2);
                        }
                    }
                }
                if freed > 0 {
                    file_low_state.reset();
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
                    || anon_stalled_file_fallback
                    || file_low_state.has_pending_work()
                    || (anon_aged_scanned > 0 && allow_anon && has_swap && swappiness > 0)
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
                    file_aged_scanned: aged_scanned,
                    file_demoted: aged_demoted,
                    unevictable_scanned,
                    anon_scanned: anon_evict_scanned,
                    anon_promoted,
                    anon_demoted: anon_aged_demoted,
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
            sweep_budget.clear();
            sweep_zero_debit_retries = 0;
            file_low_state.reset();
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
        } else if !cycle.sweep_exhausted {
            // Bounded scan hit its per-round budget (or lock contention yielded
            // zero scans with `more_work = true`). Route BOTH partial-scan and
            // zero-scan contention cycles through `reconcile_live` +
            // `classify_post_debit` so stale budgets expire after
            // `KSWAPD_MAX_ZERO_DEBIT_RETRIES` instead of holding stale routing
            // across indefinite 10 ms retries.
            if sweep_budget.is_empty() {
                sweep_budget = pre_cycle_sweep_snapshot.unwrap_or_else(|| {
                    let (actual_act, actual_inact, pre_unev) = mm::page_cache::lru_list_counts();
                    let (anon_act, anon_inact) =
                        if crate::swap::has_active_swap() && mm::reclaim::swappiness() > 0 {
                            mm::reclaim::anon_sweep_counts()
                        } else {
                            (0, 0)
                        };
                    KswapdSweepBudget::from_snapshot(
                        actual_act,
                        actual_inact,
                        pre_unev,
                        anon_act,
                        anon_inact,
                    )
                });
            }
            let anon_aged_scanned = cycle.total_scanned.saturating_sub(cycle.file_scanned);
            let sweep_debit = sweep_budget.debit(
                cycle.file_scanned as usize,
                cycle.file_aged_scanned as usize,
                cycle.file_demoted as usize,
                cycle.unevictable_scanned as usize,
                cycle.anon_scanned as usize,
                anon_aged_scanned as usize,
                cycle.anon_demoted as usize,
                cycle.unevictable_rescued as usize,
                cycle.file_promoted as usize,
                cycle.anon_promoted as usize,
            );
            // Reconcile against live domain counts before checking for zero
            // debit so domains emptied or disabled mid-sweep (e.g.
            // `POSIX_FADV_DONTNEED` clearing `Unevictable`, or swapoff /
            // `swappiness = 0`) immediately retire stale credit instead of
            // spinning on the 10 ms contention backoff.
            let (live_act, live_inact, live_unev) = mm::page_cache::lru_list_counts();
            let (live_anon_act, live_anon_inact) =
                if crate::swap::has_active_swap() && mm::reclaim::swappiness() > 0 {
                    mm::reclaim::anon_sweep_counts()
                } else {
                    (0, 0)
                };
            let (pending_low_inact, pending_low_unev) = file_low_state.pending_scans();
            if pending_low_inact > 0 {
                // Ensure both the remaining unprotected pass (after a mid-sweep
                // low skip) and the bounded 1-pass breach traversal finish
                // before the sweep declares file exhaustion and backs off.
                sweep_budget.file_inactive = sweep_budget.file_inactive.max(pending_low_inact);
            }
            if pending_low_unev > 0 {
                sweep_budget.unev = sweep_budget.unev.max(pending_low_unev);
            }
            sweep_budget.reconcile_live(
                live_act,
                live_inact,
                live_unev,
                live_anon_act,
                live_anon_inact,
            );
            match sweep_budget.classify_post_debit(sweep_debit, &mut sweep_zero_debit_retries) {
                KswapdSweepStep::ContentionBackoff => {
                    // Only already-credited scans ran while a live remaining
                    // domain made zero progress: wait a bounded contention
                    // retry window.
                    const KSWAPD_CONTENTION_BACKOFF_MS: u64 = 10;
                    let now_ms = crate::time::current_timestamp_ms();
                    KSWAPD_BACKOFF_UNTIL_MS.store(
                        now_ms.saturating_add(KSWAPD_CONTENTION_BACKOFF_MS),
                        Ordering::Release,
                    );
                    backoff_required = true;
                }
                KswapdSweepStep::ContinueYield => {
                    if !kthread_should_stop() && !KSWAPD_STOP_REQUESTED.load(Ordering::Acquire) {
                        crate::force_reschedule();
                    }
                }
                KswapdSweepStep::FullBackoff => {
                    file_low_state.reset();
                    let now_ms = crate::time::current_timestamp_ms();
                    KSWAPD_BACKOFF_UNTIL_MS
                        .store(now_ms.saturating_add(KSWAPD_BACKOFF_MS), Ordering::Release);
                    backoff_required = true;
                }
            }
        } else {
            // Completed unsuccessful sweep while below high watermark (e.g. only
            // dirty/pinned pages remained): preserve `reclaim_active` across the
            // bounded timed backoff so newly cleaned or unpinned pages are
            // retried once the backoff expires.
            sweep_budget.clear();
            sweep_zero_debit_retries = 0;
            file_low_state.reset();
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
        // Total = 3200 pages -> min = 50, low = 100, high = 150.
        let free = Cell::new(90usize);
        let total = 3200usize;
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
                    file_aged_scanned: 0,
                    file_demoted: 0,
                    unevictable_scanned: 0,
                    anon_scanned: 0,
                    anon_promoted: 0,
                    anon_demoted: 0,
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
                        file_aged_scanned: 0,
                        file_demoted: 0,
                        unevictable_scanned: 0,
                        anon_scanned: 0,
                        anon_promoted: 0,
                        anon_demoted: 0,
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
                        file_aged_scanned: 0,
                        file_demoted: 0,
                        unevictable_scanned: 0,
                        anon_scanned: 0,
                        anon_promoted: 0,
                        anon_demoted: 0,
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
                    file_aged_scanned: 0,
                    file_demoted: 0,
                    unevictable_scanned: 0,
                    anon_scanned: 0,
                    anon_promoted: 0,
                    anon_demoted: 0,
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
        // Case 1: 4 already-quarantined Unevictable pages + 252 Inactive pages.
        let mut b1 = KswapdSweepBudget::from_snapshot(0, 252, 4, 0, 0);
        assert_eq!(
            (
                b1.file_active,
                b1.file_inactive,
                b1.unev,
                b1.anon_active,
                b1.anon_inactive,
                b1.file_promo_credit
            ),
            (0, 252, 4, 0, 0, 252)
        );
        assert_eq!(b1.debit(256, 0, 0, 32, 0, 0, 0, 0, 0, 0), 228);
        assert_eq!((b1.file_inactive, b1.unev), (28, 0));
        assert_eq!(b1.debit(64, 0, 0, 8, 0, 0, 0, 0, 0, 0), 28);
        assert!(b1.is_empty());

        // Case 2: Empty quarantine + 256 Inactive (revisits to newly quarantined
        // pins get 0 credit, leaving 24 file budget).
        let mut b2 = KswapdSweepBudget::from_snapshot(0, 256, 0, 0, 0);
        assert_eq!(b2.debit(256, 0, 0, 24, 0, 0, 0, 0, 0, 0), 232);
        assert_eq!((b2.file_inactive, b2.unev), (24, 0));

        // Case 3: 256 already-quarantined Active pages counted once (256, not 512).
        let mut b3 = KswapdSweepBudget::from_snapshot(0, 0, 256, 0, 0);
        assert_eq!((b3.file_inactive, b3.unev), (0, 256));
        assert_eq!(b3.debit(256, 0, 0, 256, 0, 0, 0, 0, 0, 0), 256);
        assert!(b3.is_empty());

        // Case 4: 64 protected Inactive + 192 Unevictable (repeated Inactive
        // scans cannot consume Unevictable share).
        let mut b4 = KswapdSweepBudget::from_snapshot(0, 64, 192, 0, 0);
        assert_eq!(b4.debit(256, 0, 0, 32, 0, 0, 0, 0, 0, 0), 96);
        assert_eq!((b4.file_inactive, b4.unev), (0, 160));

        // Case 5: 4 newly unpinned protected quarantine pages rescued to
        // Inactive tail + 252 Inactive pages.
        let mut b5 = KswapdSweepBudget::from_snapshot(0, 252, 4, 0, 0);
        assert_eq!(b5.debit(256, 0, 0, 4, 0, 0, 0, 4, 0, 0), 256);
        assert_eq!((b5.file_inactive, b5.unev), (4, 0));

        // Case 6: Tiny 1..=3 file budgets alternate with 1-entry quarantine probes.
        let mut small_turn = false;
        assert_eq!(kswapd_unev_probe_budget(1, false, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(1, true, &mut small_turn), 0);
        assert_eq!(kswapd_unev_probe_budget(3, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(4, true, &mut small_turn), 1);
        assert_eq!(kswapd_unev_probe_budget(64, true, &mut small_turn), 4);

        // Case 7: 256 clean Inactive file pages where all 256 promote to Active:
        // `file_promo_credit` grants demotion scans in `file_active`, and
        // demotions refresh one full `live_inactive_file` traversal.
        let mut b7 = KswapdSweepBudget::from_snapshot(0, 256, 0, 0, 0);
        assert_eq!(b7.debit(160, 0, 0, 0, 0, 0, 0, 0, 160, 0), 160);
        b7.reconcile_live(160, 96, 0, 0, 0);
        assert_eq!(
            (b7.file_active, b7.file_inactive, b7.file_promo_credit),
            (160, 96, 96)
        );
        assert_eq!(b7.debit(256, 160, 160, 0, 0, 0, 0, 0, 96, 0), 256);
        b7.reconcile_live(96, 160, 0, 0, 0);
        assert_eq!(
            (b7.file_active, b7.file_inactive, b7.file_promo_credit),
            (96, 160, 0)
        );
        assert_eq!(b7.debit(256, 96, 96, 0, 0, 0, 0, 0, 128, 0), 256);
        b7.reconcile_live(0, 256, 0, 0, 0);
        assert_eq!((b7.file_active, b7.file_inactive), (0, 256));
        assert_eq!(b7.debit(256, 0, 0, 0, 0, 0, 0, 0, 0, 0), 256);
        b7.reconcile_live(0, 256, 0, 0, 0);
        assert!(b7.is_empty());

        // Case 8: 64 cold huge anon nodes + 1 pinned quarantine + 3 Inactive
        // (2 memory.min + 1 clean victim) with swappiness 199: 4 rounds spend
        // 252 anon + 2 quarantine + 2 ordinary file scans. Separate anon debit
        // caps anon at 64 and preserves the 1 remaining file scan for the victim.
        let mut b8 = KswapdSweepBudget::from_snapshot(0, 3, 1, 0, 64);
        assert_eq!((b8.file_inactive, b8.unev, b8.anon_inactive), (3, 1, 64));
        assert_eq!(b8.debit(256, 0, 0, 2, 252, 0, 0, 0, 0, 0), 67);
        assert_eq!((b8.file_inactive, b8.unev, b8.anon_inactive), (1, 0, 0));
        assert!(!b8.is_empty());

        // Case 9: Proactive trim retry deadline clamps idle wait from 500 ms
        // down to the remaining backoff interval (and returns None once due).
        assert_eq!(
            kswapd_clamp_proactive_wait_ns(KSWAPD_IDLE_TIMEOUT_NS, 1000, 1080, true),
            Some(80_000_000)
        );
        assert_eq!(
            kswapd_clamp_proactive_wait_ns(KSWAPD_IDLE_TIMEOUT_NS, 1080, 1080, true),
            None
        );
        assert_eq!(
            kswapd_clamp_proactive_wait_ns(KSWAPD_IDLE_TIMEOUT_NS, 1000, 1080, false),
            Some(KSWAPD_IDLE_TIMEOUT_NS)
        );

        // Case 10: Disappearing domain mid-sweep (256 memory.min Inactive +
        // 64 pinned Unevictable invalidated via POSIX_FADV_DONTNEED after
        // round 1): reconcile_live immediately retires stale `unev` credit so
        // kswapd enters normal 100 ms FullBackoff instead of spinning at 10 ms.
        let mut b10 = KswapdSweepBudget::from_snapshot(0, 256, 64, 0, 0);
        let mut retries = 0u8;
        let d1 = b10.debit(256, 0, 0, 16, 0, 0, 0, 0, 0, 0);
        assert_eq!(d1, 256);
        b10.reconcile_live(0, 256, 64, 0, 0);
        assert_eq!((b10.file_inactive, b10.unev), (16, 48));
        assert_eq!(
            b10.classify_post_debit(d1, &mut retries),
            KswapdSweepStep::ContinueYield
        );
        // External thread invalidates all 64 quarantined pages (`live_unev = 0`).
        let d2 = b10.debit(256, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(d2, 16);
        b10.reconcile_live(0, 256, 0, 0, 0);
        assert!(b10.is_empty());
        assert_eq!(
            b10.classify_post_debit(d2, &mut retries),
            KswapdSweepStep::FullBackoff
        );
        assert_eq!(retries, 0);

        // Swap disabled mid-sweep also retires stale anon credit immediately.
        let mut b10_swap = KswapdSweepBudget::from_snapshot(0, 64, 0, 0, 128);
        let ds = b10_swap.debit(64, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(ds, 64);
        b10_swap.reconcile_live(0, 64, 0, 0, 0);
        assert!(b10_swap.is_empty());
        assert_eq!(
            b10_swap.classify_post_debit(ds, &mut retries),
            KswapdSweepStep::FullBackoff
        );

        // Case 11: Consecutive zero-debit retries against a live non-empty
        // domain are bounded and refresh the snapshot on FullBackoff.
        let mut b11 = KswapdSweepBudget::from_snapshot(0, 0, 16, 0, 0);
        let mut z_retries = 0u8;
        for expected_retry in 1..KSWAPD_MAX_ZERO_DEBIT_RETRIES {
            let d = b11.debit(64, 0, 0, 0, 0, 0, 0, 0, 0, 0);
            assert_eq!(d, 0);
            b11.reconcile_live(0, 256, 16, 0, 0);
            assert_eq!(
                b11.classify_post_debit(d, &mut z_retries),
                KswapdSweepStep::ContentionBackoff
            );
            assert_eq!(z_retries, expected_retry);
            assert!(!b11.is_empty());
        }
        let d_final = b11.debit(64, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(d_final, 0);
        b11.reconcile_live(0, 256, 16, 0, 0);
        assert_eq!(
            b11.classify_post_debit(d_final, &mut z_retries),
            KswapdSweepStep::FullBackoff
        );
        assert_eq!(z_retries, 0);
        assert!(b11.is_empty());

        // Case 12: 256 referenced InactiveAnon pages with swap enabled: 4 rounds
        // promote 64 + 48 + 48 + 48 = 208 pages and age/demote 48 of them.
        // Bounded `anon_promo_credit` + `anon_demote_refresh` preserve credit
        // for the 48 remaining original pages plus full traversal to demoted pages.
        let mut b12 = KswapdSweepBudget::from_snapshot(0, 0, 0, 0, 256);
        assert_eq!(
            (b12.anon_active, b12.anon_inactive, b12.anon_promo_credit),
            (0, 256, 256)
        );
        let mut r12 = 0u8;
        let d12_1 = b12.debit(208, 0, 0, 0, 208, 48, 48, 0, 0, 208);
        assert_eq!(d12_1, 256);
        b12.reconcile_live(0, 0, 0, 160, 96);
        assert_eq!(
            (b12.anon_active, b12.anon_inactive, b12.anon_promo_credit),
            (160, 96, 48)
        );
        assert_eq!(
            b12.classify_post_debit(d12_1, &mut r12),
            KswapdSweepStep::ContinueYield
        );
        // Next cycle promotes the final 48 original pages, demotes 64, scans 160.
        let d12_2 = b12.debit(160, 0, 0, 0, 160, 64, 64, 0, 0, 48);
        assert_eq!(d12_2, 160);
        b12.reconcile_live(0, 0, 0, 144, 112);
        assert_eq!(
            (b12.anon_active, b12.anon_inactive, b12.anon_promo_credit),
            (144, 112, 0)
        );
        assert_eq!(
            b12.classify_post_debit(d12_2, &mut r12),
            KswapdSweepStep::ContinueYield
        );
        // Final demotions refresh one full `live_inactive_anon` pass (256),
        // then one clean pass finishes with FullBackoff.
        let d12_3 = b12.debit(144, 0, 0, 0, 144, 144, 144, 0, 0, 128);
        assert_eq!(d12_3, 256);
        b12.reconcile_live(0, 0, 0, 0, 256);
        assert_eq!((b12.anon_active, b12.anon_inactive), (0, 256));
        let d12_4 = b12.debit(256, 0, 0, 0, 256, 0, 0, 0, 0, 0);
        assert_eq!(d12_4, 256);
        b12.reconcile_live(0, 0, 0, 0, 256);
        assert!(b12.is_empty());
        assert_eq!(
            b12.classify_post_debit(d12_4, &mut r12),
            KswapdSweepStep::FullBackoff
        );

        // Case 13: Once anon sweep credit is spent with zero progress
        // (swappiness 199, 64 cold huge anon nodes + 4,096 memory.min Inactive
        // file pages), redirect the anon share to remaining file work so
        // subsequent cycles scan 64 file pages/round instead of repeating
        // 63 unswappable anon scans/round for 4,096 rounds.
        let mut b13 = KswapdSweepBudget::from_snapshot(0, 4096, 0, 0, 64);
        assert_eq!(
            kswapd_sweep_domain_routing(&KswapdSweepBudget::default(), true, 4096),
            (true, true, 4096, false)
        );
        assert_eq!(b13.debit(256, 0, 0, 0, 252, 0, 0, 0, 0, 0), 68);
        assert_eq!(
            (b13.file_inactive, b13.unev, b13.anon_inactive),
            (4092, 0, 0)
        );
        let (allow_anon, eff_swap, eff_file, focus_unev) =
            kswapd_sweep_domain_routing(&b13, true, 4096);
        assert_eq!(
            (allow_anon, eff_swap, eff_file, focus_unev),
            (false, false, 4096, false)
        );
        assert_eq!(
            mm::reclaim::split_reclaim_scan_budget(64, 199, eff_swap, 64, eff_file),
            (0, 64)
        );
        // Symmetric: file+unev spent with anon pending redirects budget to anon.
        let b13_anon = KswapdSweepBudget {
            anon_inactive: 128,
            anon_promo_credit: 128,
            ..KswapdSweepBudget::default()
        };
        assert_eq!(
            kswapd_sweep_domain_routing(&b13_anon, true, 64),
            (true, true, 0, false)
        );
        // File spent with unev pending focuses budget on Unevictable probes.
        let b13_unev = KswapdSweepBudget {
            unev: 256,
            ..KswapdSweepBudget::default()
        };
        assert_eq!(
            kswapd_sweep_domain_routing(&b13_unev, true, 256),
            (false, false, 256, true)
        );

        // Case 14: 80 referenced Active 4 KiB anon pages + 48 cold Inactive
        // huge anon nodes with no file pages: 4 rounds clear 64 active refs
        // and repeatedly scan the 48 unswappable huge nodes (192 inactive scans).
        // Separate `anon_active` / `anon_inactive` buckets cap inactive debit at
        // 48 and preserve the remaining 96 active aging scans so demotion proceeds.
        let mut b14 = KswapdSweepBudget::from_snapshot(0, 0, 0, 80, 48);
        assert_eq!((b14.anon_active, b14.anon_inactive), (160, 48));
        let mut r14 = 0u8;
        let d14_1 = b14.debit(192, 0, 0, 0, 192, 64, 0, 0, 0, 0);
        assert_eq!(d14_1, 112);
        b14.reconcile_live(0, 0, 0, 80, 48);
        assert_eq!((b14.anon_active, b14.anon_inactive), (96, 0));
        assert_eq!(
            b14.classify_post_debit(d14_1, &mut r14),
            KswapdSweepStep::ContinueYield
        );
        // Next cycle clears the last 16 refs and demotes 48 base pages,
        // refreshing one full `live_inactive_anon` pass (96) to traverse past
        // the 48 huge nodes and reach all 48 newly demoted base pages.
        let d14_2 = b14.debit(0, 0, 0, 0, 0, 64, 48, 0, 0, 0);
        assert_eq!(d14_2, 64);
        b14.reconcile_live(0, 0, 0, 32, 96);
        assert_eq!((b14.anon_active, b14.anon_inactive), (32, 96));
        assert_eq!(
            b14.classify_post_debit(d14_2, &mut r14),
            KswapdSweepStep::ContinueYield
        );

        // Case 15: 64 referenced active base pages + 192 cold inactive huge
        // nodes + 4,096 memory.min file pages (swappiness 199): Cycle 1 clears
        // 64 refs and scans 188 huge nodes (4 inactive credit left); Cycle 2
        // demotes all 64 to InactiveAnon head while scanning another 188 huge
        // nodes. Demotion refresh budgets a full 256-node InactiveAnon pass so
        // routing keeps anon swap enabled until the 64 demoted pages are scanned.
        let mut b15 = KswapdSweepBudget::from_snapshot(0, 4096, 0, 64, 192);
        let mut r15 = 0u8;
        let d15_1 = b15.debit(192, 0, 0, 0, 188, 64, 0, 0, 0, 0);
        assert_eq!(d15_1, 256);
        b15.reconcile_live(0, 4096, 0, 64, 192);
        assert_eq!((b15.anon_active, b15.anon_inactive), (64, 4));
        let d15_2 = b15.debit(192, 0, 0, 0, 188, 64, 64, 0, 0, 0);
        assert_eq!(d15_2, 72);
        b15.reconcile_live(0, 4096, 0, 0, 256);
        assert_eq!((b15.anon_active, b15.anon_inactive), (0, 256));
        assert_eq!(
            kswapd_sweep_domain_routing(&b15, true, 4096),
            (true, true, 4096, false)
        );
        assert_eq!(
            b15.classify_post_debit(d15_2, &mut r15),
            KswapdSweepStep::ContinueYield
        );
        // Zero-scan contention cycles (file_scanned == 0, total_scanned == 0)
        // go through the same bounded retry policy and clear stale budgets at
        // KSWAPD_MAX_ZERO_DEBIT_RETRIES so routing refreshes newly available anon.
        let mut b15_zero = KswapdSweepBudget::from_snapshot(0, 256, 0, 0, 0);
        let mut r15_zero = 0u8;
        for expected in 1..KSWAPD_MAX_ZERO_DEBIT_RETRIES {
            let dz = b15_zero.debit(0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
            b15_zero.reconcile_live(0, 256, 0, 0, 64);
            assert_eq!(
                b15_zero.classify_post_debit(dz, &mut r15_zero),
                KswapdSweepStep::ContentionBackoff
            );
            assert_eq!(r15_zero, expected);
        }
        let dz_last = b15_zero.debit(0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        b15_zero.reconcile_live(0, 256, 0, 0, 64);
        assert_eq!(
            b15_zero.classify_post_debit(dz_last, &mut r15_zero),
            KswapdSweepStep::FullBackoff
        );
        assert!(b15_zero.is_empty());
        assert_eq!(r15_zero, 0);

        // Case 16: Symmetric file demotion preservation (swappiness 100, target
        // 64, 512 cold huge anon nodes + 64 referenced clean Active file pages
        // + 64 memory.min-protected Inactive file pages): Cycle 1 clears 64
        // Active refs and scans 64 protected Inactive + 128 huge anon; Cycle 2
        // demotes all 64 Active file pages to Inactive head while scanning 64
        // protected Inactive + 128 huge anon. File demotion refresh budgets a
        // full 128-page Inactive file pass so routing keeps file scans enabled
        // until the 64 newly demoted clean pages behind the protected tail are
        // reached.
        let mut b16 = KswapdSweepBudget::from_snapshot(64, 64, 0, 0, 512);
        let mut r16 = 0u8;
        let d16_1 = b16.debit(256, 64, 0, 0, 128, 0, 0, 0, 0, 0);
        assert_eq!(d16_1, 256);
        b16.reconcile_live(64, 64, 0, 0, 512);
        assert_eq!(
            (b16.file_active, b16.file_inactive, b16.anon_inactive),
            (64, 0, 384)
        );
        let d16_2 = b16.debit(256, 64, 64, 0, 128, 0, 0, 0, 0, 0);
        assert_eq!(d16_2, 192);
        b16.reconcile_live(0, 128, 0, 0, 512);
        assert_eq!(
            (b16.file_active, b16.file_inactive, b16.anon_inactive),
            (0, 128, 256)
        );
        assert_eq!(
            kswapd_sweep_domain_routing(&b16, true, 128),
            (true, true, 128, false)
        );
        assert_eq!(
            b16.classify_post_debit(d16_2, &mut r16),
            KswapdSweepStep::ContinueYield
        );

        // Case 17: Two-phase `KswapdFileLowState`:
        // (a) 192 Inactive pages ordered as 1 low, 127 min, 32 low, 32
        //     unprotected clean (64-scan steps): Rounds 1 and 2 MUST keep
        //     `pass1_ignore_low() == false` and defer Pass 2 breach so Round 3
        //     reclaims the 32 unprotected clean pages without breaching any
        //     `memory.low` pages.
        let mut ls_defer = KswapdFileLowState::default();
        assert!(!ls_defer.pass1_ignore_low());
        assert!(!ls_defer.on_pass1(false, 0, 64, 0, false, 1, 192, 192, 0, 0, 0, 0));
        assert!(!ls_defer.pass1_ignore_low());
        assert_eq!(ls_defer.unprotected_remaining, Some(128));
        assert!(!ls_defer.on_pass1(false, 0, 64, 0, false, 0, 192, 192, 0, 0, 0, 0));
        assert!(!ls_defer.pass1_ignore_low());
        assert_eq!(ls_defer.unprotected_remaining, Some(64));
        assert!(!ls_defer.on_pass1(false, 32, 64, 0, false, 32, 192, 160, 0, 0, 0, 0));
        assert!(!ls_defer.has_pending_work());

        // (b) 112 Inactive pages (1 clean memory.low at tail + 111 memory.min)
        //     with 4 pinned quarantine entries (56-scan step): Round 1 skips
        //     the low page without breaching yet; Round 2 finishes the full
        //     unprotected pass (56 + 56 = 112) and triggers Pass 2 breach
        //     immediately with the skipped low page back at the tail!
        let mut ls_res = KswapdFileLowState::default();
        assert!(!ls_res.on_pass1(false, 0, 56, 8, false, 1, 112, 112, 4, 4, 0, 0));
        assert_eq!(ls_res.unprotected_remaining, Some(56));
        assert_eq!(ls_res.unprotected_unev_remaining, Some(0));
        assert!(ls_res.on_pass1(false, 0, 56, 8, false, 0, 112, 112, 4, 4, 0, 0));
        // If Pass 2 immediately reclaims the low page, state resets cleanly.
        ls_res.on_pass2(1, 1, false, 111);
        assert!(!ls_res.has_pending_work());

        // (c) If Pass 2 scans 56 min pages on a 157-page list without reaching
        //     the skipped low page yet, breach mode continues for 101 remaining
        //     scans and drains cleanly to 0 if nothing is reclaimable.
        let mut ls_cont = KswapdFileLowState::default();
        assert!(!ls_cont.on_pass1(false, 0, 56, 0, false, 1, 157, 157, 0, 0, 0, 0));
        assert!(!ls_cont.on_pass1(false, 0, 56, 0, false, 0, 157, 157, 0, 0, 0, 0));
        assert!(ls_cont.on_pass1(false, 0, 45, 0, false, 0, 157, 157, 0, 0, 0, 0));
        ls_cont.on_pass2(0, 56, false, 157);
        assert!(ls_cont.pass1_ignore_low());
        assert_eq!(ls_cont.breach_remaining, 101);
        assert!(!ls_cont.on_pass1(true, 0, 56, 0, false, 0, 157, 157, 0, 0, 0, 0));
        assert_eq!(ls_cont.breach_remaining, 45);
        assert!(!ls_cont.on_pass1(true, 0, 45, 0, false, 0, 157, 157, 0, 0, 0, 0));
        assert!(!ls_cont.has_pending_work());

        // (d) 256 Inactive pages ordered tail-first as 128 memory.min then
        //     128 memory.low (64-scan rounds): scans preceding the first low
        //     skip in rounds 1-2 count toward the full 256-page unprotected
        //     traversal, so round 4 finishes the unprotected pass and triggers
        //     Pass 2 breach instead of resetting at FullBackoff indefinitely.
        let mut ls_late = KswapdFileLowState::default();
        assert!(!ls_late.on_pass1(false, 0, 64, 0, false, 0, 256, 256, 0, 0, 0, 0));
        assert!(!ls_late.on_pass1(false, 0, 64, 0, false, 0, 256, 256, 0, 0, 0, 0));
        assert!(!ls_late.on_pass1(false, 0, 64, 0, false, 64, 256, 256, 0, 0, 0, 0));
        assert_eq!(ls_late.unprotected_remaining, Some(64));
        assert!(ls_late.on_pass1(false, 0, 64, 0, false, 64, 256, 256, 0, 0, 0, 0));
        ls_late.on_pass2(0, 64, false, 256);
        assert!(ls_late.pass1_ignore_low());
        assert_eq!(ls_late.pending_scans(), (192, 0));

        // (e) 128 Inactive pages ordered as 64 pinned, 57 clean memory.low,
        //     then 7 clean unprotected pages: Round 1 quarantines all 64 pinned
        //     pages (`pre=128 -> post=64`); Round 2 scans 56 memory.low pages
        //     (`pre=64 -> post=64`). Snapshotting starting size (128) keeps
        //     8 unprotected scans remaining so Round 3 reaches the 7
        //     unprotected pages without breaching the 57th memory.low page.
        let mut ls_quar = KswapdFileLowState::default();
        assert!(!ls_quar.on_pass1(false, 0, 64, 0, false, 0, 128, 64, 0, 64, 0, 0));
        assert_eq!(ls_quar.unprotected_remaining, Some(64));
        assert!(!ls_quar.on_pass1(false, 0, 56, 8, false, 56, 64, 64, 64, 64, 0, 0));
        assert!(!ls_quar.pass1_ignore_low());
        assert_eq!(ls_quar.unprotected_remaining, Some(8));
        assert!(!ls_quar.on_pass1(false, 7, 8, 4, false, 1, 64, 57, 64, 64, 0, 0));
        assert!(!ls_quar.has_pending_work());

        // (f) 1 clean memory.low Inactive page + 129 quarantined pages (128
        //     pinned followed by 1 unpinned clean page): Round 1 probes 4 +
        //     reclaim scans 1 Inactive (low) + 59 quarantine (63 total unev
        //     scans out of 129). `unprotected_unev_remaining` stays 66 > 0,
        //     deferring `memory.low` breach until quarantine finishes (where
        //     the unpinned clean page is reclaimed without breaching low).
        let mut ls_qlow = KswapdFileLowState::default();
        assert!(!ls_qlow.on_pass1(false, 0, 1, 63, false, 1, 1, 1, 129, 129, 0, 0));
        assert!(!ls_qlow.pass1_ignore_low());
        assert_eq!(ls_qlow.pending_scans(), (0, 66));
        assert!(!ls_qlow.on_pass1(false, 0, 1, 63, false, 1, 1, 1, 129, 129, 0, 0));
        assert_eq!(ls_qlow.pending_scans(), (0, 3));
        // Round 3 reaches the 129th unpinned clean quarantine page -> resets!
        assert!(!ls_qlow.on_pass1(false, 1, 1, 3, false, 1, 1, 1, 129, 128, 0, 0));
        assert!(!ls_qlow.has_pending_work());

        // (g) 100 Inactive pages (position 27 under memory.low, rest memory.min)
        //     + 1 referenced clean unprotected Active page: Round 1 clears ref
        //     and scans 63 Inactive (37 left); Round 2 demotes the Active page
        //     to Inactive HEAD (pre=101) and scans 63 Inactive. Refreshing
        //     remaining distance to `pre=101` before subtracting 63 leaves 38
        //     unprotected scans so Round 3 reaches and evicts the demoted page
        //     instead of breaching position 27 in Round 2 Pass 2.
        let mut ls_dem = KswapdFileLowState::default();
        assert!(!ls_dem.on_pass1(false, 0, 63, 0, false, 1, 100, 100, 0, 0, 0, 0));
        assert_eq!(ls_dem.unprotected_remaining, Some(37));
        assert!(!ls_dem.on_pass1(false, 0, 63, 0, false, 0, 101, 101, 0, 0, 0, 1));
        assert!(!ls_dem.pass1_ignore_low());
        assert_eq!(ls_dem.unprotected_remaining, Some(38));
        assert!(!ls_dem.on_pass1(false, 1, 38, 0, false, 1, 101, 100, 0, 0, 0, 0));
        assert!(!ls_dem.has_pending_work());
    }
}
