//! EEVDF virtual-time fair scheduling and strict POSIX real-time policy model.
//!
//! This module holds the hardware-independent scheduling math shared between
//! `kernel_core` (process state and syscalls) and `sched` (per-CPU runqueue
//! selection, clock ticks, and context switching):
//!
//! - **Real-time class (`SCHED_FIFO` / `SCHED_RR`, or PI-boosted `< 100`)**:
//!   strictly preempts all fair and idle tasks, ordered by
//!   `(effective_priority ASC, rt_enqueue_seq ASC, pid ASC)`. `SCHED_FIFO` never
//!   expires a quantum or degrades priority; `SCHED_RR` rotates at a fixed
//!   100 ms quantum (`RR_TIMESLICE_TICKS`).
//! - **Fair class (`SCHED_OTHER` / `SCHED_BATCH`)**: Earliest Eligible Virtual
//!   Deadline First (EEVDF) using Linux nice-to-weight proportional scaling
//!   combined with hierarchical cgroup v2 `cpu.weight`, signed lag eligibility
//!   (`avg_vruntime - vruntime >= 0`), earliest virtual deadline selection, and
//!   bounded wake-up/migration lag clamping.
//! - **Idle class (`SCHED_IDLE`)**: strictly subordinated to both real-time and
//!   fair tasks, ordered by EEVDF among idle peers.

use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering as AtomicOrdering};

/// Linux `SCHED_NORMAL` / `SCHED_OTHER`.
pub const SCHED_OTHER: u32 = 0;
/// Linux `SCHED_FIFO` (strict real-time FIFO).
pub const SCHED_FIFO: u32 = 1;
/// Linux `SCHED_RR` (strict real-time round-robin).
pub const SCHED_RR: u32 = 2;
/// Linux `SCHED_BATCH` (fair CPU-bound batch policy).
pub const SCHED_BATCH: u32 = 3;
/// Linux `SCHED_IDLE` (very low priority background policy).
pub const SCHED_IDLE: u32 = 5;
/// Linux `SCHED_DEADLINE`.
pub const SCHED_DEADLINE: u32 = 6;

/// Reference EEVDF load weight for `nice = 0` (`NICE_0_LOAD` in Linux).
pub const NICE_0_LOAD: u64 = 1024;
/// Weight assigned to `SCHED_IDLE` tasks (`WEIGHT_IDLEPRIO` in Linux).
pub const SCHED_IDLE_WEIGHT: u64 = 3;
/// Default EEVDF request slice duration (4 ms in nanoseconds).
pub const DEFAULT_SLICE_NS: u64 = 4_000_000;
/// Minimum EEVDF slice duration (1 ms in nanoseconds).
pub const MIN_SLICE_NS: u64 = 1_000_000;
/// Maximum EEVDF slice duration (100 ms in nanoseconds).
pub const MAX_SLICE_NS: u64 = 100_000_000;
/// Fixed `SCHED_RR` round-robin quantum in 1 ms ticks (100 ms, matching `sched_rr_get_interval`).
pub const RR_TIMESLICE_TICKS: u32 = 100;
/// Default cgroup v2 `cpu.weight` neutral baseline (`100` == 1.0x).
pub const CGROUP_WEIGHT_BASELINE: u64 = 100;
/// Maximum clamped hierarchical cgroup weight scale (100x baseline).
pub const CGROUP_WEIGHT_SCALE_MAX: u64 = 10_000;
/// Minimum clamped hierarchical cgroup weight scale (0.01x baseline).
pub const CGROUP_WEIGHT_SCALE_MIN: u64 = 1;
/// Upper bound on effective task weight to keep `calc_delta_fair` high-precision.
pub const MAX_EFFECTIVE_WEIGHT: u64 = 100_000_000;

/// Exact Linux `sched_prio_to_weight[40]` mapping `nice` in `-20..=19` to load weight.
///
/// Adjacent nice levels differ by approximately 1.25x (~10% CPU share shift).
pub const SCHED_PRIO_TO_WEIGHT: [u64; 40] = [
    /* -20 */ 88761, 71755, 56483, 46273, 36291, /* -15 */ 29154, 23254, 18705, 14949,
    11916, /* -10 */ 9548, 7620, 6100, 4904, 3906, /*  -5 */ 3121, 2501, 1991, 1586,
    1277, /*   0 */ 1024, 820, 655, 526, 423, /*   5 */ 335, 272, 215, 172, 137,
    /*  10 */ 110, 87, 70, 56, 45, /*  15 */ 36, 29, 23, 18, 15,
];

/// Fixed-point scale for `SCHED_DEADLINE` CBS admission control (`2^20`).
pub const DL_BW_SCALE: u64 = 1 << 20;
/// Maximum fraction of total online CPU capacity assignable to `SCHED_DEADLINE`
/// tasks (95%, matching Linux `sched_rt_runtime_us = 950_000 / 1_000_000`).
pub const DL_MAX_BW_NUM: u64 = 950_000;
pub const DL_MAX_BW_DEN: u64 = 1_000_000;

/// Global sum of admitted `SCHED_DEADLINE` task bandwidths in `DL_BW_SCALE` units.
static DL_TOTAL_BW_UNITS: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Global Utilization Clamping (`util_clamp`: sched_util_clamp_{min,max})
// ============================================================================

/// Upper bound of Linux `util_clamp` scale (`SCHED_CAPACITY_SCALE = 1024`).
pub const UCLAMP_SCALE: u32 = 1024;

static SYSCTL_UCLAMP_MIN: AtomicU32 = AtomicU32::new(0);
static SYSCTL_UCLAMP_MAX: AtomicU32 = AtomicU32::new(UCLAMP_SCALE);

#[inline]
pub fn get_sysctl_uclamp_min() -> u32 {
    SYSCTL_UCLAMP_MIN.load(AtomicOrdering::Acquire)
}

#[inline]
pub fn get_sysctl_uclamp_max() -> u32 {
    SYSCTL_UCLAMP_MAX.load(AtomicOrdering::Acquire)
}

pub fn set_sysctl_uclamp_min(val: u32) -> Result<(), ()> {
    if val > UCLAMP_SCALE || val > get_sysctl_uclamp_max() {
        return Err(());
    }
    SYSCTL_UCLAMP_MIN.store(val, AtomicOrdering::Release);
    Ok(())
}

pub fn set_sysctl_uclamp_max(val: u32) -> Result<(), ()> {
    if val > UCLAMP_SCALE || val < get_sysctl_uclamp_min() {
        return Err(());
    }
    SYSCTL_UCLAMP_MAX.store(val, AtomicOrdering::Release);
    Ok(())
}

#[cfg(test)]
pub fn reset_uclamp_sysctl_for_test() {
    SYSCTL_UCLAMP_MIN.store(0, AtomicOrdering::Release);
    SYSCTL_UCLAMP_MAX.store(UCLAMP_SCALE, AtomicOrdering::Release);
}

/// Compute effective `(uclamp_min, uclamp_max)` for a task bounded by global
/// `/proc/sys/kernel/sched_util_clamp_{min,max}` limits.
#[inline]
pub fn effective_uclamp(task_min: u32, task_max: u32) -> (u32, u32) {
    let sys_min = get_sysctl_uclamp_min().min(UCLAMP_SCALE);
    let sys_max = get_sysctl_uclamp_max().min(UCLAMP_SCALE).max(sys_min);
    let raw_max = if task_max == 0 {
        UCLAMP_SCALE
    } else {
        task_max.min(UCLAMP_SCALE)
    };
    let eff_min = task_min.min(UCLAMP_SCALE).max(sys_min).min(sys_max);
    let eff_max = raw_max.min(sys_max).max(eff_min);
    (eff_min, eff_max)
}

/// Adjust an EEVDF fair request slice according to effective `util_clamp`:
/// high `uclamp_min` (>= 512) tightens slice down toward `MIN_SLICE_NS` for
/// latency-sensitive responsiveness; low `uclamp_max` (<= 256) relaxes slice
/// for batch efficiency.
#[inline]
pub fn uclamp_adjusted_slice_ns(base_slice_ns: u64, task_min: u32, task_max: u32) -> u64 {
    let (eff_min, eff_max) = effective_uclamp(task_min, task_max);
    let base = base_slice_ns.clamp(MIN_SLICE_NS, MAX_SLICE_NS);
    if eff_min >= 512 {
        // Scale down linearly from 100% at 512 to 50% at 1024 (clamped >= MIN_SLICE_NS).
        let boost = (eff_min - 512) as u64; // 0..=512
        let scaled = base.saturating_mul(1024 - boost) / 1024;
        scaled.clamp(MIN_SLICE_NS, MAX_SLICE_NS)
    } else if eff_max <= 256 {
        // Batch/background tasks receive up to 2x longer fair slices.
        base.saturating_mul(2).clamp(MIN_SLICE_NS, MAX_SLICE_NS)
    } else {
        base
    }
}

// ============================================================================
// Real-Time Bandwidth Throttling (`sched_rt_period_us` / `sched_rt_runtime_us`)
// ============================================================================

/// Default Linux `sched_rt_period_us` (1 second = 1,000,000 us).
pub const DEFAULT_RT_PERIOD_US: u64 = 1_000_000;
/// Default Linux `sched_rt_runtime_us` (950 ms = 950,000 us, reserving 5% for Fair).
pub const DEFAULT_RT_RUNTIME_US: i64 = 950_000;
/// Maximum configurable RT period (10 seconds).
pub const MAX_RT_PERIOD_US: u64 = 10_000_000;

static SYSCTL_RT_PERIOD_US: AtomicU64 = AtomicU64::new(DEFAULT_RT_PERIOD_US);
static SYSCTL_RT_RUNTIME_US: AtomicI64 = AtomicI64::new(DEFAULT_RT_RUNTIME_US);
/// One writer per window: the owning CPU, with IRQs masked, on a tick or
/// while draining tick debt. Selection (including steal) only reads the
/// target CPU's published deadline. Sysctl writers request a lazy reset
/// without ever taking a lock that a local timer interrupt could need.
#[repr(align(64))]
struct RtBandwidthWindow {
    period_end_ns: AtomicU64,
    consumed_ns: AtomicU64,
    throttled_until_ns: AtomicU64,
    reset_pending: AtomicBool,
}

impl RtBandwidthWindow {
    const fn new() -> Self {
        Self {
            period_end_ns: AtomicU64::new(0),
            consumed_ns: AtomicU64::new(0),
            throttled_until_ns: AtomicU64::new(0),
            reset_pending: AtomicBool::new(false),
        }
    }

    fn start_period(&self, now_ns: u64) {
        let period_ns = get_rt_period_us().saturating_mul(1_000);
        self.period_end_ns
            .store(now_ns.saturating_add(period_ns), AtomicOrdering::Relaxed);
        self.consumed_ns.store(0, AtomicOrdering::Relaxed);
        self.throttled_until_ns.store(0, AtomicOrdering::Release);
    }
}

static RT_BW_WINDOWS: [RtBandwidthWindow; cpu_local::MAX_CPUS] =
    [const { RtBandwidthWindow::new() }; cpu_local::MAX_CPUS];

#[inline]
pub fn get_rt_period_us() -> u64 {
    SYSCTL_RT_PERIOD_US.load(AtomicOrdering::Acquire)
}

#[inline]
pub fn get_rt_runtime_us() -> i64 {
    SYSCTL_RT_RUNTIME_US.load(AtomicOrdering::Acquire)
}

pub fn set_rt_period_us(period_us: u64) -> Result<(), ()> {
    if period_us == 0 || period_us > MAX_RT_PERIOD_US {
        return Err(());
    }
    let runtime = get_rt_runtime_us();
    if runtime >= 0 && (runtime as u64) > period_us {
        return Err(());
    }
    SYSCTL_RT_PERIOD_US.store(period_us, AtomicOrdering::Release);
    Ok(())
}

pub fn set_rt_runtime_us(runtime_us: i64) -> Result<(), ()> {
    let period_us = get_rt_period_us();
    if runtime_us < -1 || (runtime_us >= 0 && (runtime_us as u64) > period_us) {
        return Err(());
    }
    SYSCTL_RT_RUNTIME_US.store(runtime_us, AtomicOrdering::Release);
    if runtime_us < 0 {
        for window in &RT_BW_WINDOWS {
            window.reset_pending.store(true, AtomicOrdering::Release);
        }
    }
    Ok(())
}

#[cfg(test)]
pub fn reset_rt_bandwidth_for_test() {
    SYSCTL_RT_PERIOD_US.store(DEFAULT_RT_PERIOD_US, AtomicOrdering::Release);
    SYSCTL_RT_RUNTIME_US.store(DEFAULT_RT_RUNTIME_US, AtomicOrdering::Release);
    for window in &RT_BW_WINDOWS {
        window.reset_pending.store(true, AtomicOrdering::Release);
    }
}

/// Read the target CPU's RT throttle without consuming its wakeup.
#[inline]
pub fn rt_bandwidth_is_throttled(cpu: usize, now_ns: u64) -> bool {
    let window = &RT_BW_WINDOWS[cpu];
    window.throttled_until_ns.load(AtomicOrdering::Acquire) > now_ns
        && !window.reset_pending.load(AtomicOrdering::Acquire)
        && get_rt_runtime_us() >= 0
}

/// A throttled RT policy waits for replenishment. A PI owner retains its
/// ordinary scheduling class so it can still make progress and unlock.
#[inline]
pub fn dispatch_class(
    policy: u32,
    effective: SchedClass,
    cpu: usize,
    now_ns: u64,
) -> Option<SchedClass> {
    if effective != SchedClass::RealTime || !rt_bandwidth_is_throttled(cpu, now_ns) {
        return Some(effective);
    }
    let base = classify_task(policy, false);
    (base != SchedClass::RealTime).then_some(base)
}

/// Charge the class that ran, including inherited RT service. Called only
/// with IRQs masked on `cpu`. No cross-CPU pool or contended try-lock.
#[inline]
pub fn rt_bandwidth_account(cpu: usize, now_ns: u64, class: SchedClass, delta_ns: u64) -> bool {
    if class != SchedClass::RealTime {
        return false;
    }
    let runtime_us = get_rt_runtime_us();
    if runtime_us < 0 {
        return false;
    }
    let window = &RT_BW_WINDOWS[cpu];
    if window.reset_pending.swap(false, AtomicOrdering::AcqRel)
        || now_ns >= window.period_end_ns.load(AtomicOrdering::Relaxed)
    {
        window.start_period(now_ns);
    }
    let consumed_ns = window
        .consumed_ns
        .load(AtomicOrdering::Relaxed)
        .saturating_add(delta_ns);
    window
        .consumed_ns
        .store(consumed_ns, AtomicOrdering::Relaxed);
    if consumed_ns >= (runtime_us as u64).saturating_mul(1_000) {
        window.throttled_until_ns.store(
            window.period_end_ns.load(AtomicOrdering::Relaxed),
            AtomicOrdering::Release,
        );
        return true;
    }
    false
}

/// The owning CPU's tick consumes the transition and rearms local selection.
#[inline]
pub fn rt_bandwidth_poll_replenish(cpu: usize, now_ns: u64) -> bool {
    let window = &RT_BW_WINDOWS[cpu];
    let until = window.throttled_until_ns.load(AtomicOrdering::Acquire);
    if window.reset_pending.load(AtomicOrdering::Acquire) {
        window.reset_pending.swap(false, AtomicOrdering::AcqRel);
        window.start_period(now_ns);
        return until != 0;
    }
    if until == 0 || now_ns < until {
        return false;
    }
    window.start_period(now_ns);
    true
}

/// Compute the ceiling fixed-point CBS bandwidth units (`runtime / period * DL_BW_SCALE`)
/// for a `SCHED_DEADLINE` task (`runtime > 0`, `period >= runtime`).
#[inline]
pub const fn dl_task_bw_units(runtime_ns: u64, period_ns: u64) -> u64 {
    if runtime_ns == 0 || period_ns == 0 {
        return 0;
    }
    let num = (runtime_ns as u128)
        .saturating_mul(DL_BW_SCALE as u128)
        .saturating_add((period_ns as u128) - 1);
    let units = num / (period_ns as u128);
    if units == 0 {
        1
    } else if units > u64::MAX as u128 {
        u64::MAX
    } else {
        units as u64
    }
}

/// Compute the global CBS admission ceiling for `online_cpus` CPUs.
#[inline]
pub const fn dl_max_bw_units(online_cpus: usize) -> u64 {
    let cpus = if online_cpus == 0 {
        1u128
    } else {
        online_cpus as u128
    };
    let max = (cpus
        .saturating_mul(DL_MAX_BW_NUM as u128)
        .saturating_mul(DL_BW_SCALE as u128))
        / (DL_MAX_BW_DEN as u128);
    if max > u64::MAX as u128 {
        u64::MAX
    } else {
        max as u64
    }
}

/// Atomically adjust the global `SCHED_DEADLINE` admission ledger from `old_bw`
/// to `new_bw`, failing with `Err(())` (`EBUSY`) if a single task exceeds
/// `dl_max_bw_units(1)` (95% of 1 CPU) or total bandwidth would exceed
/// `dl_max_bw_units(online_cpus)`.
pub fn dl_admission_update(old_bw: u64, new_bw: u64, online_cpus: usize) -> Result<(), ()> {
    if new_bw > dl_max_bw_units(1) {
        return Err(());
    }
    let cap = dl_max_bw_units(online_cpus);
    let mut cur = DL_TOTAL_BW_UNITS.load(AtomicOrdering::Acquire);
    loop {
        let base = cur.saturating_sub(old_bw);
        let next = base.checked_add(new_bw).ok_or(())?;
        if new_bw > old_bw && next > cap {
            return Err(());
        }
        match DL_TOTAL_BW_UNITS.compare_exchange_weak(
            cur,
            next,
            AtomicOrdering::AcqRel,
            AtomicOrdering::Acquire,
        ) {
            Ok(_) => return Ok(()),
            Err(observed) => cur = observed,
        }
    }
}

/// Release previously admitted `SCHED_DEADLINE` bandwidth units back to the global ledger.
pub fn dl_admission_release(bw: u64) {
    if bw == 0 {
        return;
    }
    let mut cur = DL_TOTAL_BW_UNITS.load(AtomicOrdering::Acquire);
    loop {
        let next = cur.saturating_sub(bw);
        match DL_TOTAL_BW_UNITS.compare_exchange_weak(
            cur,
            next,
            AtomicOrdering::AcqRel,
            AtomicOrdering::Acquire,
        ) {
            Ok(_) => return,
            Err(observed) => cur = observed,
        }
    }
}

/// Snapshot of total currently admitted `SCHED_DEADLINE` bandwidth units.
#[inline]
pub fn dl_total_bw_units() -> u64 {
    DL_TOTAL_BW_UNITS.load(AtomicOrdering::Acquire)
}

/// Per-task `SCHED_DEADLINE` Constant Bandwidth Server (CBS) runtime state.
///
/// Automatically releases any reserved global CBS admission bandwidth on `Drop`
/// so killed, exited, or dropped processes can never leak system DL capacity.
#[derive(Debug, Default)]
pub struct DeadlineEntity {
    /// Current CBS absolute deadline (in monotonic scheduler tick-ns).
    pub abs_deadline_ns: u64,
    /// Remaining execution budget in the current CBS period (ns).
    pub remaining_runtime_ns: i64,
    /// Earliest timestamp (ns) at which a throttled task may be replenished.
    pub replenish_ns: u64,
    /// `true` while CBS runtime budget is exhausted until `replenish_ns`.
    pub throttled: bool,
    /// `true` only after a genuine non-runnable (`Blocked`/`Sleeping`/`Stopped`)
    /// transition so `check_cbs_wakeup` runs once on wakeup and never resets
    /// deadlines of already-runnable preempted tasks on ready-queue scans.
    pub needs_cbs_wakeup: bool,
    /// Admitted bandwidth units currently reserved in `DL_TOTAL_BW_UNITS`.
    pub reserved_bw_units: u64,
    /// Monotonic count of CBS budget exhaustion / overrun events.
    pub overrun_count: u64,
}

impl Drop for DeadlineEntity {
    fn drop(&mut self) {
        self.release_bandwidth();
    }
}

impl DeadlineEntity {
    /// Release any reserved CBS bandwidth back to the global admission ledger (idempotent).
    #[inline]
    pub fn release_bandwidth(&mut self) {
        let bw = core::mem::take(&mut self.reserved_bw_units);
        if bw > 0 {
            dl_admission_release(bw);
        }
        self.throttled = false;
        self.needs_cbs_wakeup = false;
        self.replenish_ns = 0;
        self.remaining_runtime_ns = 0;
        self.abs_deadline_ns = 0;
        self.overrun_count = 0;
    }

    /// Initialize a fresh CBS period starting at `now_ns`.
    #[inline]
    pub fn init_cbs(&mut self, now_ns: u64, runtime_ns: u64, deadline_ns: u64) {
        self.remaining_runtime_ns = runtime_ns.min(i64::MAX as u64) as i64;
        self.abs_deadline_ns = now_ns.saturating_add(deadline_ns);
        self.replenish_ns = 0;
        self.throttled = false;
        self.needs_cbs_wakeup = false;
    }

    /// Return `true` if this task is currently CBS-throttled at `now_ns`.
    #[inline]
    pub const fn is_throttled_at(&self, now_ns: u64) -> bool {
        self.throttled && now_ns < self.replenish_ns
    }

    /// Replenish a throttled CBS server whose `replenish_ns` has elapsed.
    ///
    /// Preserves carried-over overrun budget & deadline computed by `account_exec`
    /// when `remaining_runtime_ns > 0 && abs_deadline_ns > now_ns`; otherwise
    /// starts a fresh CBS window at `now_ns`.
    #[inline]
    pub fn replenish(&mut self, now_ns: u64, runtime_ns: u64, deadline_ns: u64) {
        let rt_i64 = runtime_ns.min(i64::MAX as u64) as i64;
        if self.remaining_runtime_ns > 0 && self.abs_deadline_ns > now_ns {
            self.remaining_runtime_ns = self.remaining_runtime_ns.min(rt_i64);
        } else {
            self.remaining_runtime_ns = rt_i64;
            self.abs_deadline_ns = now_ns.saturating_add(deadline_ns);
        }
        self.replenish_ns = 0;
        self.throttled = false;
        self.needs_cbs_wakeup = false;
    }

    /// Apply the CBS wakeup rule (Abeni & Buttazzo / Linux `dl_entity_overflow`):
    /// if `abs_deadline <= now_ns` or `remaining / (abs_deadline - now_ns) > runtime / deadline`,
    /// start a fresh CBS window at `now_ns`.
    ///
    /// Must ONLY be called once per genuine wakeup (`needs_cbs_wakeup == true`),
    /// never on already-runnable preempted tasks sitting in the ready queue.
    #[inline]
    pub fn check_cbs_wakeup(
        &mut self,
        now_ns: u64,
        runtime_ns: u64,
        deadline_ns: u64,
        _period_ns: u64,
    ) {
        self.needs_cbs_wakeup = false;
        if self.throttled {
            if now_ns >= self.replenish_ns {
                self.replenish(now_ns, runtime_ns, deadline_ns);
            }
            return;
        }
        if self.abs_deadline_ns <= now_ns || self.remaining_runtime_ns <= 0 {
            self.init_cbs(now_ns, runtime_ns, deadline_ns);
            return;
        }
        let time_left = self.abs_deadline_ns - now_ns;
        let lhs = (self.remaining_runtime_ns as u128).saturating_mul(deadline_ns as u128);
        let rhs = (runtime_ns as u128).saturating_mul(time_left as u128);
        if lhs > rhs {
            self.init_cbs(now_ns, runtime_ns, deadline_ns);
        }
    }

    /// Account `delta_ns` of CPU execution on a `SCHED_DEADLINE` task using
    /// standard CBS multi-period overrun carry-over (Linux `replenish_dl_entity`).
    ///
    /// Returns `true` if the task exhausted its CBS budget and needs rescheduling
    /// (throttled until `replenish_ns` to pay back any negative overrun debt).
    #[inline]
    pub fn account_exec(
        &mut self,
        delta_ns: u64,
        now_ns: u64,
        runtime_ns: u64,
        deadline_ns: u64,
        period_ns: u64,
    ) -> bool {
        if self.abs_deadline_ns == 0 {
            self.init_cbs(now_ns, runtime_ns, deadline_ns);
        }
        let dec = delta_ns.min(i64::MAX as u64) as i64;
        self.remaining_runtime_ns = self.remaining_runtime_ns.saturating_sub(dec);
        if self.remaining_runtime_ns > 0 {
            return false;
        }
        self.overrun_count = self.overrun_count.saturating_add(1);
        let rt = runtime_ns.max(1) as u128;
        let per = period_ns.max(1) as u128;
        let dl = deadline_ns.min(period_ns) as u128;
        let deficit = (-(self.remaining_runtime_ns as i128)) as u128;
        let periods = (deficit / rt).saturating_add(1);
        let added_rt = periods.saturating_mul(rt).min(i64::MAX as u128) as i128;
        let new_remaining = (self.remaining_runtime_ns as i128)
            .saturating_add(added_rt)
            .clamp(1, runtime_ns.min(i64::MAX as u64) as i128) as i64;
        let new_deadline = (self.abs_deadline_ns as u128)
            .saturating_add(periods.saturating_mul(per))
            .min(u64::MAX as u128) as u64;
        let next_replenish = new_deadline.saturating_sub(dl as u64);

        self.abs_deadline_ns = new_deadline;
        self.remaining_runtime_ns = new_remaining;
        if next_replenish > now_ns {
            self.throttled = true;
            self.replenish_ns = next_replenish;
        } else {
            self.throttled = false;
            self.replenish_ns = 0;
            self.abs_deadline_ns = now_ns.saturating_add(deadline_ns);
            self.remaining_runtime_ns = runtime_ns.min(i64::MAX as u64) as i64;
        }
        true
    }

    /// Linux `yield_task_dl()` semantics: surrender remaining runtime in the
    /// current CBS period and throttle until the next replenishment instant.
    #[inline]
    pub fn yield_period(&mut self, now_ns: u64, runtime_ns: u64, deadline_ns: u64, period_ns: u64) {
        let next_replenish = self
            .abs_deadline_ns
            .saturating_add(period_ns.saturating_sub(deadline_ns));
        self.remaining_runtime_ns = 0;
        if next_replenish > now_ns {
            self.throttled = true;
            self.replenish_ns = next_replenish;
        } else {
            self.replenish(now_ns, runtime_ns, deadline_ns);
        }
    }
}

/// Strict scheduling class precedence (lower variant discriminant = higher precedence).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SchedClass {
    /// `SCHED_DEADLINE`: Earliest Deadline First (EDF) with CBS bandwidth cap.
    Deadline = 0,
    /// `SCHED_FIFO`, `SCHED_RR`, or a PI-boosted task (`effective_priority < 100`).
    RealTime = 1,
    /// `SCHED_OTHER` / `SCHED_BATCH` scheduled via EEVDF.
    Fair = 2,
    /// `SCHED_IDLE` strictly subordinated to `Deadline`, `RealTime`, and `Fair`.
    Idle = 3,
}

/// One atomic PCB snapshot for PI ordering and propagation. Only an effective
/// RT or deadline donor may confer RT service. Legacy Fair tasks can still
/// carry raw priorities below 100, so never infer donor class from a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PiPriority {
    class: SchedClass,
    priority: u8,
}

impl PiPriority {
    #[inline]
    pub fn new(class: SchedClass, priority: u8) -> Self {
        let priority = match class {
            SchedClass::Deadline => 0,
            SchedClass::RealTime => priority.min(98),
            SchedClass::Fair => priority.clamp(100, 139),
            SchedClass::Idle => 139,
        };
        Self { class, priority }
    }

    #[inline]
    pub fn donates_rt(self) -> bool {
        matches!(self.class, SchedClass::Deadline | SchedClass::RealTime)
    }

    #[inline]
    pub fn priority(self) -> u8 {
        self.priority
    }
}

/// Classify a task by its scheduling policy and whether it carries an active
/// real-time Priority Inheritance boost.
///
/// Legacy `SCHED_OTHER` tasks created with static priority `< 100` (without a
/// real-time policy or active RT PI boost) remain strictly in `SchedClass::Fair`.
#[inline]
pub const fn classify_task(policy: u32, has_rt_pi_boost: bool) -> SchedClass {
    if policy == SCHED_DEADLINE {
        SchedClass::Deadline
    } else if has_rt_pi_boost || matches!(policy, SCHED_FIFO | SCHED_RR) {
        SchedClass::RealTime
    } else if policy == SCHED_IDLE {
        SchedClass::Idle
    } else {
        SchedClass::Fair
    }
}

/// Map `(class, effective_priority)` to a canonical ready-queue bucket so that:
/// - `Deadline` tasks exclusively occupy bucket `0`
/// - `RealTime` tasks exclusively occupy `1..=99` (bijective for RT prios `0..=98`)
/// - `Fair` tasks always live in `100..=139`
/// - `Idle` tasks always live in `139`
#[inline]
pub const fn sched_queue_bucket(class: SchedClass, effective_priority: u8) -> u8 {
    match class {
        SchedClass::Deadline => 0,
        SchedClass::RealTime => {
            if effective_priority < 99 {
                effective_priority + 1
            } else {
                99
            }
        }
        SchedClass::Fair => {
            if effective_priority >= 100 {
                effective_priority
            } else {
                120
            }
        }
        SchedClass::Idle => 139,
    }
}

/// Returns `true` if `policy` is a strict POSIX real-time policy (`SCHED_FIFO` or `SCHED_RR`).
#[inline]
pub const fn is_realtime_policy(policy: u32) -> bool {
    matches!(policy, SCHED_FIFO | SCHED_RR)
}

/// Returns `true` if `policy` belongs to the real-time scheduling class
/// (`SCHED_FIFO`, `SCHED_RR`, or `SCHED_DEADLINE`).
#[inline]
pub const fn is_rt_class_policy(policy: u32) -> bool {
    matches!(policy, SCHED_FIFO | SCHED_RR | SCHED_DEADLINE)
}

/// Returns the Linux base weight for a task's policy and nice value.
#[inline]
pub fn base_fair_weight(policy: u32, nice: i8) -> u64 {
    if policy == SCHED_IDLE {
        return SCHED_IDLE_WEIGHT;
    }
    let idx = (nice.clamp(-20, 19) as i32 + 20) as usize;
    SCHED_PRIO_TO_WEIGHT[idx]
}

/// Combine task nice weight with a hierarchical cgroup v2 `cpu.weight` scale
/// (`cgroup_weight_scale == 100` is neutral 1.0x).
#[inline]
pub fn effective_fair_weight(policy: u32, nice: i8, cgroup_weight_scale: u64) -> u64 {
    let base = base_fair_weight(policy, nice);
    if policy == SCHED_IDLE {
        return SCHED_IDLE_WEIGHT;
    }
    let scale = cgroup_weight_scale.clamp(CGROUP_WEIGHT_SCALE_MIN, CGROUP_WEIGHT_SCALE_MAX);
    let scaled = ((base as u128).saturating_mul(scale as u128)) / (CGROUP_WEIGHT_BASELINE as u128);
    (scaled as u64).clamp(1, MAX_EFFECTIVE_WEIGHT)
}

/// Convert wall-clock execution `delta_ns` into virtual runtime delta for `weight`.
///
/// Guarantees a minimum progress of 1 virtual ns whenever `delta_ns > 0` so
/// high-weight tasks cannot freeze virtual time due to integer truncation.
#[inline]
pub fn calc_delta_fair(delta_ns: u64, weight: u64) -> u64 {
    if delta_ns == 0 {
        return 0;
    }
    let w = weight.max(1) as u128;
    let scaled = ((delta_ns as u128).saturating_mul(NICE_0_LOAD as u128)) / w;
    (scaled.min(u64::MAX as u128) as u64).max(1)
}

/// Modular signed comparison: returns `true` if virtual timestamp `a` precedes `b`.
#[inline]
pub const fn vruntime_before(a: i64, b: i64) -> bool {
    a.wrapping_sub(b) < 0
}

/// Modular signed comparison: returns `true` if virtual timestamp `a <= b`.
#[inline]
pub const fn vruntime_before_or_eq(a: i64, b: i64) -> bool {
    a.wrapping_sub(b) <= 0
}

/// EEVDF eligibility predicate: lag `avg_vruntime - vruntime >= 0`.
#[inline]
pub const fn is_eligible(vruntime: i64, avg_vruntime: i64) -> bool {
    avg_vruntime.wrapping_sub(vruntime) >= 0
}

/// Compute virtual deadline `vruntime + calc_delta_fair(slice_ns, weight)`.
#[inline]
pub fn calc_vdeadline(vruntime: i64, slice_ns: u64, weight: u64) -> i64 {
    let slice = slice_ns.clamp(MIN_SLICE_NS, MAX_SLICE_NS);
    let vslice = calc_delta_fair(slice, weight).min((i64::MAX / 4) as u64) as i64;
    vruntime.wrapping_add(vslice)
}

/// Clamp saved virtual lag on sleep/wakeup/migration to `[-limit, +limit]`
/// where `limit = calc_delta_fair(max(slice_ns, DEFAULT_SLICE_NS), weight)`.
#[inline]
pub fn clamp_wakeup_lag(vlag: i64, slice_ns: u64, weight: u64) -> i64 {
    let base_slice = slice_ns.max(DEFAULT_SLICE_NS).min(MAX_SLICE_NS);
    let limit = calc_delta_fair(base_slice, weight).min((i64::MAX / 4) as u64) as i64;
    vlag.clamp(-limit, limit)
}

/// Per-task EEVDF and real-time scheduling entity stored in `Process`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EevdfEntity {
    /// Accumulated weighted virtual runtime (signed modular nanoseconds).
    pub vruntime: i64,
    /// Current virtual deadline `vruntime + vslice`.
    pub vdeadline: i64,
    /// Saved virtual lag (`avg_vruntime - vruntime`) preserved across sleep/migration.
    pub vlag: i64,
    /// Requested scheduling slice duration in nanoseconds.
    pub slice_ns: u64,
    /// Remaining wall-clock nanoseconds in the current EEVDF slice.
    pub slice_remaining_ns: u64,
    /// Cached effective EEVDF load weight (nice * hierarchical cgroup weight).
    pub weight: u64,
    /// Monotonic enqueue sequence for FIFO/RR tie-breaking within an RT priority level.
    pub rt_enqueue_seq: u64,
    /// Set on spawn, block, or CPU migration so the next runqueue placement
    /// re-anchors `vruntime = avg_vruntime - clamped_vlag` in the target CPU domain.
    pub needs_vruntime_place: bool,
    /// Monotonic clock timestamp (ns) when this task last began or accounted
    /// uninterrupted on-CPU execution across all scheduling classes (`0` while
    /// off-CPU, parked in sleep/block, or uninitialized).
    pub exec_start_ns: u64,
    /// Sub-tick execution nanosecond remainder carried into whole `Process::cpu_time` ticks.
    pub exec_rem_ns: u32,
    /// True for newly spawned tasks and interactive tasks that voluntarily block
    /// before exhausting half their slice; grants an EEVDF minimum-slice request
    /// (`MIN_SLICE_NS`) without altering fair `vruntime` share, and clears as
    /// soon as any slice expires without blocking.
    pub short_burst: bool,
}

impl EevdfEntity {
    /// Construct a fresh scheduling entity for a newly created task.
    pub const fn new_initial(weight: u64) -> Self {
        let w = if weight == 0 { NICE_0_LOAD } else { weight };
        Self {
            vruntime: 0,
            vdeadline: DEFAULT_SLICE_NS as i64,
            vlag: 0,
            slice_ns: DEFAULT_SLICE_NS,
            slice_remaining_ns: DEFAULT_SLICE_NS,
            weight: w,
            rt_enqueue_seq: 0,
            needs_vruntime_place: true,
            exec_start_ns: 0,
            exec_rem_ns: 0,
            short_burst: true,
        }
    }

    /// Return the EEVDF requested slice duration given the policy/uclamp base
    /// slice: short-burst interactive and newly forked tasks request a minimum
    /// EEVDF slice (`MIN_SLICE_NS`) for earlier virtual deadlines while retaining
    /// identical weighted `vruntime` fairness.
    #[inline]
    pub fn adaptive_slice_ns(&self, base_slice_ns: u64) -> u64 {
        if self.short_burst {
            base_slice_ns.min(MIN_SLICE_NS)
        } else {
            base_slice_ns
        }
    }

    /// Refresh cached effective weight and clamp slice remaining if needed.
    #[inline]
    pub fn update_weight(&mut self, new_weight: u64) {
        self.weight = new_weight.max(1);
    }

    /// Place a newly spawned, waking, or migrated entity onto a CPU whose
    /// weighted average virtual time is `avg_vruntime`.
    #[inline]
    pub fn place(&mut self, avg_vruntime: i64, is_new_task: bool) {
        if is_new_task {
            self.vlag = 0;
            self.vruntime = avg_vruntime;
        } else {
            let clamped = clamp_wakeup_lag(self.vlag, self.slice_ns, self.weight);
            self.vlag = clamped;
            self.vruntime = avg_vruntime.wrapping_sub(clamped);
        }
        self.vdeadline = calc_vdeadline(self.vruntime, self.slice_ns, self.weight);
        self.slice_remaining_ns = self.slice_ns;
        self.needs_vruntime_place = false;
        self.exec_start_ns = 0;
    }

    /// Snapshot and clamp the entity's virtual lag before leaving a CPU (sleep
    /// or cross-CPU migration) so the target CPU can re-anchor `vruntime`.
    #[inline]
    pub fn save_lag(&mut self, avg_vruntime: i64) {
        if !self.needs_vruntime_place {
            let raw_lag = avg_vruntime.wrapping_sub(self.vruntime);
            self.vlag = clamp_wakeup_lag(raw_lag, self.slice_ns, self.weight);
            // Tasks that yield/block before consuming half of their slice are
            // short-burst interactive waiters and keep/re-arm `short_burst`.
            if self.slice_remaining_ns >= self.slice_ns / 2 {
                self.short_burst = true;
            }
        }
        self.needs_vruntime_place = true;
        self.exec_start_ns = 0;
    }

    /// Consume elapsed monotonic nanoseconds since `exec_start_ns` without
    /// modifying fair `vruntime` (shared across Fair/Idle/RT/DEADLINE).
    #[inline]
    pub fn take_elapsed_ns(&mut self, now_mono_ns: u64) -> u64 {
        if now_mono_ns == 0 {
            return 0;
        }
        if self.exec_start_ns != 0 && now_mono_ns > self.exec_start_ns {
            let delta = (now_mono_ns - self.exec_start_ns).min(MAX_SLICE_NS);
            self.exec_start_ns = now_mono_ns;
            delta
        } else {
            self.exec_start_ns = now_mono_ns;
            0
        }
    }

    /// Consume elapsed monotonic nanoseconds since `exec_start_ns`, falling back
    /// to `fallback_delta_ns` on early boot or host harnesses where `now_mono_ns == 0`
    /// or `exec_start_ns` was not armed yet.
    #[inline]
    pub fn take_elapsed_or_fallback(&mut self, now_mono_ns: u64, fallback_delta_ns: u64) -> u64 {
        if now_mono_ns != 0 && self.exec_start_ns != 0 && now_mono_ns > self.exec_start_ns {
            let delta = (now_mono_ns - self.exec_start_ns).min(MAX_SLICE_NS);
            self.exec_start_ns = now_mono_ns;
            delta
        } else {
            if now_mono_ns != 0 {
                self.exec_start_ns = now_mono_ns;
            }
            fallback_delta_ns
        }
    }

    /// Accumulate sub-tick execution nanoseconds and return whole `tick_ns`
    /// ticks to add to `Process::cpu_time`.
    #[inline]
    pub fn credit_cpu_time_ticks(&mut self, delta_ns: u64, tick_ns: u64) -> u64 {
        if delta_ns == 0 || tick_ns == 0 {
            return 0;
        }
        let total = (self.exec_rem_ns as u64).saturating_add(delta_ns);
        let whole = total / tick_ns;
        self.exec_rem_ns = (total % tick_ns) as u32;
        whole
    }

    /// Account sub-millisecond on-CPU execution elapsed since `exec_start_ns`
    /// using the lock-free monotonic clock (`now_mono_ns`), returning
    /// `(charged_ns, slice_expired)`.
    ///
    /// Mirrors Linux EEVDF `update_curr()`: advancing the running task's
    /// `vruntime` on reschedule/wakeup allows freshly woken interactive tasks
    /// and newly forked children to immediately become strictly eligible ahead
    /// of a running CPU-bound task without waiting for a 1 ms timer tick.
    #[inline]
    pub fn account_elapsed_ns(&mut self, now_mono_ns: u64) -> (u64, bool) {
        let delta = self.take_elapsed_ns(now_mono_ns);
        if delta > 0 {
            let expired = self.account_fair_exec(delta);
            (delta, expired)
        } else {
            (0, false)
        }
    }

    /// Account tick-boundary execution via `now_mono_ns` when available (preventing
    /// double-billing after sub-ms `prepare_switch` updates), falling back to
    /// `fallback_delta_ns` on early boot or host harnesses where `now_mono_ns == 0`.
    #[inline]
    pub fn account_elapsed_or_fallback(
        &mut self,
        now_mono_ns: u64,
        fallback_delta_ns: u64,
    ) -> bool {
        let delta = self.take_elapsed_or_fallback(now_mono_ns, fallback_delta_ns);
        self.account_fair_exec(delta)
    }

    /// Account `delta_ns` of fair execution and return `true` if the current
    /// EEVDF slice expired (triggering deadline renewal and a reschedule check).
    #[inline]
    pub fn account_fair_exec(&mut self, delta_ns: u64) -> bool {
        if delta_ns == 0 {
            return false;
        }
        let delta_v = calc_delta_fair(delta_ns, self.weight).min((i64::MAX / 4) as u64) as i64;
        self.vruntime = self.vruntime.wrapping_add(delta_v);
        self.slice_remaining_ns = self.slice_remaining_ns.saturating_sub(delta_ns);
        if self.slice_remaining_ns == 0 || vruntime_before_or_eq(self.vdeadline, self.vruntime) {
            self.short_burst = false;
            self.slice_remaining_ns = self.slice_ns;
            self.vdeadline = calc_vdeadline(self.vruntime, self.slice_ns, self.weight);
            true
        } else {
            false
        }
    }

    /// Refresh virtual deadline on voluntary `sched_yield()` for a fair task so
    /// eligible peers with earlier deadlines get to run next.
    #[inline]
    pub fn on_fair_yield(&mut self, avg_vruntime: i64) {
        if vruntime_before(self.vruntime, avg_vruntime) {
            self.vruntime = avg_vruntime;
        }
        self.slice_remaining_ns = self.slice_ns;
        self.vdeadline = calc_vdeadline(self.vruntime, self.slice_ns, self.weight);
    }
}

/// Per-CPU EEVDF runqueue clock and RT sequence state.
///
/// Embedded directly inside each CPU's `ReadyQueues` under the existing L3
/// `READY_QUEUE` mutex (adds zero new locks and preserves lock ordering).
#[derive(Debug, Clone, Copy)]
pub struct EevdfRunqueueState {
    /// Weighted average virtual time (`V`) for runnable fair tasks on this CPU.
    pub avg_vruntime: i64,
    /// Weighted average virtual time (`V_idle`) for runnable `SCHED_IDLE` tasks on this CPU.
    pub idle_avg_vruntime: i64,
    /// Monotonic sequence generator for RT FIFO/RR tail ordering on this CPU.
    pub next_rt_seq: u64,
}

impl EevdfRunqueueState {
    pub const fn new() -> Self {
        Self {
            avg_vruntime: 0,
            idle_avg_vruntime: 0,
            next_rt_seq: 1,
        }
    }

    /// Allocate the next monotonic RT enqueue sequence number on this CPU.
    #[inline]
    pub fn alloc_rt_seq(&mut self) -> u64 {
        let seq = self.next_rt_seq;
        self.next_rt_seq = self.next_rt_seq.wrapping_add(1);
        if self.next_rt_seq == 0 {
            self.next_rt_seq = 1;
        }
        seq
    }

    /// Advance `avg_vruntime` when a single running fair task progresses on tick.
    #[inline]
    pub fn advance_clock_for_running(&mut self, running_vruntime: i64) {
        if vruntime_before(self.avg_vruntime, running_vruntime) {
            self.avg_vruntime = running_vruntime;
        }
    }

    /// Advance `idle_avg_vruntime` when a running `SCHED_IDLE` task progresses on tick.
    #[inline]
    pub fn advance_idle_clock_for_running(&mut self, running_vruntime: i64) {
        if vruntime_before(self.idle_avg_vruntime, running_vruntime) {
            self.idle_avg_vruntime = running_vruntime;
        }
    }
}

/// Lock-free, IRQ-safe per-CPU multi-deadline tracker for timed sleeps and
/// cgroup CPU-quota replenishment wakeups.
///
/// Tracks up to 4 distinct active deadlines per CPU without losing later
/// deadlines when an earlier one fires. If more than 4 distinct deadlines are
/// concurrently active on one CPU, `overflow` latches true so `poll()` keeps
/// waking on each tick until a full queue scan confirms all remaining deadlines
/// fit in the slots (via `begin_full_scan()` / `finish_full_scan()`).
#[repr(align(64))]
pub struct PerCpuDeadlineTracker {
    slots: [AtomicU64; 4],
    overflow: AtomicBool,
    overflow_epoch: AtomicU64,
}

impl PerCpuDeadlineTracker {
    pub const fn new() -> Self {
        Self {
            slots: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            overflow: AtomicBool::new(false),
            overflow_epoch: AtomicU64::new(0),
        }
    }

    /// Record a non-zero wakeup deadline on this CPU (lock-free, IRQ-safe).
    #[inline]
    pub fn note(&self, deadline: u64) {
        if deadline == 0 {
            return;
        }
        let mut max_idx = 0usize;
        let mut max_val = 0u64;
        for (idx, slot) in self.slots.iter().enumerate() {
            let cur = slot.load(AtomicOrdering::Acquire);
            if cur == deadline {
                return;
            }
            if cur == 0 {
                if slot
                    .compare_exchange(0, deadline, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
                    .is_ok()
                {
                    return;
                }
                let updated = slot.load(AtomicOrdering::Acquire);
                if updated == deadline {
                    return;
                }
                if updated > max_val {
                    max_val = updated;
                    max_idx = idx;
                }
            } else if cur > max_val {
                max_val = cur;
                max_idx = idx;
            }
        }
        // All 4 slots were occupied by distinct deadlines: latch overflow so a
        // later deadline can never be lost, and try to keep the smaller value.
        // SeqCst pairs with `finish_full_scan` (Dekker Store-Load ordering).
        self.overflow_epoch.fetch_add(1, AtomicOrdering::SeqCst); // lint-fetch-add: allow (monotonic overflow epoch)
        self.overflow.store(true, AtomicOrdering::SeqCst);
        if deadline < max_val {
            let _ = self.slots[max_idx].compare_exchange(
                max_val,
                deadline,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            );
        }
    }

    /// Snapshot the overflow epoch before starting a full ready-queue cycle.
    #[inline]
    pub fn begin_full_scan(&self) -> u64 {
        self.overflow_epoch.load(AtomicOrdering::SeqCst)
    }

    /// Clear the overflow latch after a complete ready-queue cycle if no new
    /// overflow occurred during the scan (SeqCst Dekker ordering with `note`).
    #[inline]
    pub fn finish_full_scan(&self, start_epoch: u64) {
        if self.overflow.load(AtomicOrdering::Acquire)
            && self.overflow_epoch.load(AtomicOrdering::SeqCst) == start_epoch
        {
            self.overflow.store(false, AtomicOrdering::SeqCst);
            // Re-arm if an overflow raced with the clear.
            if self.overflow_epoch.load(AtomicOrdering::SeqCst) != start_epoch {
                self.overflow.store(true, AtomicOrdering::SeqCst);
            }
        }
    }

    /// Poll whether any tracked deadline has elapsed at `now` (or overflow
    /// fallback requires a rescan). Clears all elapsed slots.
    #[inline]
    pub fn poll(&self, now: u64) -> bool {
        let mut fired = false;
        for slot in &self.slots {
            let v = slot.load(AtomicOrdering::Acquire);
            if v != 0 && now >= v {
                if slot
                    .compare_exchange(v, 0, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
                    .is_ok()
                {
                    fired = true;
                }
            }
        }
        fired || self.overflow.load(AtomicOrdering::Acquire)
    }

    /// Return the earliest pending non-zero deadline on this CPU, `Some(0)` if
    /// overflow fallback is active (caller must wake on next 1 ms tick), or
    /// `None` if no sleep deadlines are tracked.
    #[inline]
    pub fn earliest(&self) -> Option<u64> {
        if self.overflow.load(AtomicOrdering::Acquire) {
            return Some(0);
        }
        let mut min_deadline: Option<u64> = None;
        for slot in &self.slots {
            let v = slot.load(AtomicOrdering::Acquire);
            if v != 0 {
                min_deadline = Some(match min_deadline {
                    Some(cur) => cur.min(v),
                    None => v,
                });
            }
        }
        min_deadline
    }
}

impl Default for PerCpuDeadlineTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for EevdfRunqueueState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the exact weighted average virtual time `V` over a slice of
/// `(vruntime, weight)` observations, falling back to `fallback_avg` if empty.
///
/// Uses `i128` accumulation anchored at the first observation to avoid overflow
/// and remain invariant under modular offsets.
pub fn compute_weighted_avg_vruntime(entries: &[(i64, u64)], fallback_avg: i64) -> i64 {
    let Some(&(v_base, _)) = entries.first() else {
        return fallback_avg;
    };
    let mut sum_wv: i128 = 0;
    let mut sum_w: i128 = 0;
    for &(v, w) in entries {
        let weight = w.max(1) as i128;
        let diff = v.wrapping_sub(v_base) as i128;
        sum_wv = sum_wv.saturating_add(diff.saturating_mul(weight));
        sum_w = sum_w.saturating_add(weight);
    }
    if sum_w <= 0 {
        return fallback_avg;
    }
    let avg_offset = (sum_wv / sum_w).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    v_base.wrapping_add(avg_offset)
}

/// Lightweight scheduling candidate descriptor compared during selection and
/// preemption checks without holding PCB locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedCandidate {
    pub pid: usize,
    pub class: SchedClass,
    pub effective_priority: u8,
    pub rt_enqueue_seq: u64,
    pub dl_abs_deadline_ns: u64,
    pub vruntime: i64,
    pub vdeadline: i64,
    pub weight: u64,
}

/// Compare two fair (or two idle) candidates under EEVDF at `avg_vruntime`.
///
/// Ordering:
/// 1. Eligible (`vruntime <= avg_vruntime`) strictly precedes ineligible.
/// 2. Among eligible candidates, earliest `vdeadline` wins.
/// 3. Among ineligible candidates, earliest `vruntime` wins (closest to eligible).
/// 4. Tie-break deterministically by `pid ASC`.
pub fn compare_fair_candidates(
    a: &SchedCandidate,
    b: &SchedCandidate,
    avg_vruntime: i64,
) -> Ordering {
    let a_elig = is_eligible(a.vruntime, avg_vruntime);
    let b_elig = is_eligible(b.vruntime, avg_vruntime);
    match (a_elig, b_elig) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => {
            if a.vdeadline != b.vdeadline {
                if vruntime_before(a.vdeadline, b.vdeadline) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else if a.vruntime != b.vruntime {
                if vruntime_before(a.vruntime, b.vruntime) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else {
                a.pid.cmp(&b.pid)
            }
        }
        (false, false) => {
            if a.vruntime != b.vruntime {
                if vruntime_before(a.vruntime, b.vruntime) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else {
                a.pid.cmp(&b.pid)
            }
        }
    }
}

/// Compare two scheduling candidates across all classes (`Deadline < RealTime < Fair < Idle`).
pub fn compare_candidates(a: &SchedCandidate, b: &SchedCandidate, avg_vruntime: i64) -> Ordering {
    match a.class.cmp(&b.class) {
        Ordering::Equal => match a.class {
            SchedClass::Deadline => a
                .dl_abs_deadline_ns
                .cmp(&b.dl_abs_deadline_ns)
                .then_with(|| a.pid.cmp(&b.pid)),
            SchedClass::RealTime => a
                .effective_priority
                .cmp(&b.effective_priority)
                .then_with(|| a.rt_enqueue_seq.cmp(&b.rt_enqueue_seq))
                .then_with(|| a.pid.cmp(&b.pid)),
            SchedClass::Fair | SchedClass::Idle => compare_fair_candidates(a, b, avg_vruntime),
        },
        other => other,
    }
}

/// Decide whether `challenger` should preempt a still-runnable `current` task.
///
/// Enforces strict `Deadline < RealTime < Fair < Idle` precedence:
/// - `SCHED_DEADLINE` strictly preempts `RealTime`/`Fair`/`Idle`, and EDF
///   preempts any `SCHED_DEADLINE` task with a strictly later `dl_abs_deadline_ns`.
/// - A real-time task is NEVER preempted by a fair/idle task or a lower-priority
///   real-time task, even on `voluntary_yield == true`.
/// - An equal-priority real-time peer preempts `current` only on
///   `voluntary_yield` or when `challenger.rt_enqueue_seq < current.rt_enqueue_seq`
///   (e.g., after `SCHED_RR` quantum rotation bumped `current.rt_enqueue_seq`).
/// - Fair/idle tasks follow EEVDF ordering (and yield to any same-class peer on
///   `voluntary_yield`).
pub fn should_preempt_current(
    current: &SchedCandidate,
    challenger: &SchedCandidate,
    avg_vruntime: i64,
    voluntary_yield: bool,
) -> bool {
    if challenger.pid == current.pid {
        return false;
    }
    match challenger.class.cmp(&current.class) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match current.class {
            SchedClass::Deadline => {
                challenger.dl_abs_deadline_ns < current.dl_abs_deadline_ns
                    || (voluntary_yield
                        && challenger.dl_abs_deadline_ns <= current.dl_abs_deadline_ns)
            }
            SchedClass::RealTime => {
                if challenger.effective_priority < current.effective_priority {
                    true
                } else if challenger.effective_priority > current.effective_priority {
                    false
                } else {
                    voluntary_yield || challenger.rt_enqueue_seq < current.rt_enqueue_seq
                }
            }
            SchedClass::Fair | SchedClass::Idle => {
                voluntary_yield
                    || compare_fair_candidates(challenger, current, avg_vruntime) == Ordering::Less
            }
        },
    }
}

/// Outcome of charging exact on-CPU execution `delta_ns` against cgroup
/// `cpuacct`/`cpu.max`, local RT bandwidth, and `SCHED_DEADLINE` CBS runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecBudgetResult {
    pub running_class: SchedClass,
    pub preempted_by_quota: bool,
    pub rt_throttled: bool,
    pub dl_throttled: bool,
    pub dl_replenish_ns: u64,
}

/// Charge exact on-CPU execution (`delta_ns`) for `proc` on `cpu_id`.
///
/// Called from both `on_clock_tick` and `prepare_switch` (switch-out, idle
/// handoff, and sleep-in-place) while holding the local IRQ mask and `proc`'s
/// PCB lock. Tick sampling remains responsible only for the user/system split.
pub fn charge_task_exec_budgets(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_ns: u64,
    delta_ns: u64,
    tick_ns: u64,
) -> ExecBudgetResult {
    let whole_ticks = proc.eevdf.credit_cpu_time_ticks(delta_ns, tick_ns);
    if whole_ticks > 0 {
        proc.cpu_time = proc.cpu_time.saturating_add(whole_ticks);
    }
    crate::cgroup::account_cpu_time(proc.cgroup_id, delta_ns);

    let debt_ns = if proc.cpu_quota_debt_cgid == proc.cgroup_id {
        proc.cpu_quota_debt_ns
    } else {
        proc.cpu_quota_debt_ns = 0;
        0
    };
    let mut preempted_by_quota = false;
    let total_charge_ns = delta_ns.saturating_add(debt_ns);
    if !proc.needs_exit_progress() && total_charge_ns > 0 {
        match crate::cgroup::charge_cpu_quota(proc.cgroup_id, total_charge_ns, now_ns) {
            crate::cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                proc.cpu_quota_debt_ns = total_charge_ns;
                proc.cpu_quota_debt_cgid = proc.cgroup_id;
                preempted_by_quota = true;
            }
            crate::cgroup::CpuQuotaStatus::Throttled(_) => {
                proc.cpu_quota_debt_ns = 0;
                preempted_by_quota = true;
            }
            crate::cgroup::CpuQuotaStatus::Allowed | crate::cgroup::CpuQuotaStatus::Unlimited => {
                proc.cpu_quota_debt_ns = 0;
            }
        }
    }

    let class = dispatch_class(proc.sched_policy, proc.sched_class(), cpu_id, now_ns)
        .unwrap_or(SchedClass::RealTime);
    let rt_throttled = if delta_ns > 0 {
        rt_bandwidth_account(cpu_id, now_ns, class, delta_ns)
    } else {
        false
    };
    let running_class = if rt_throttled {
        classify_task(proc.sched_policy, false)
    } else {
        class
    };

    let mut dl_throttled = false;
    let mut dl_replenish_ns = 0u64;
    if delta_ns > 0 && proc.sched_policy == SCHED_DEADLINE {
        let (dl_rt, dl_dl, dl_per) = (proc.sched_runtime, proc.sched_deadline, proc.sched_period);
        if proc.dl.account_exec(delta_ns, now_ns, dl_rt, dl_dl, dl_per) {
            dl_throttled = true;
            if proc.dl.throttled && proc.dl.replenish_ns > 0 {
                dl_replenish_ns = proc.dl.replenish_ns;
            }
        }
    }

    ExecBudgetResult {
        running_class,
        preempted_by_quota,
        rt_throttled,
        dl_throttled,
        dl_replenish_ns,
    }
}

#[cfg(test)]
static RT_BW_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_to_weight_table_matches_linux_monotonic_ratios() {
        assert_eq!(base_fair_weight(SCHED_OTHER, 0), NICE_0_LOAD);
        assert_eq!(base_fair_weight(SCHED_OTHER, -20), 88761);
        assert_eq!(base_fair_weight(SCHED_OTHER, 19), 15);
        assert_eq!(base_fair_weight(SCHED_IDLE, -20), SCHED_IDLE_WEIGHT);
        for nice in -20..19 {
            assert!(
                base_fair_weight(SCHED_OTHER, nice) > base_fair_weight(SCHED_OTHER, nice + 1),
                "weight must strictly decrease with nice"
            );
        }
    }

    #[test]
    fn effective_weight_scales_proportionally_with_cgroup_weight() {
        let w_base = effective_fair_weight(SCHED_OTHER, 0, 100);
        let w_double = effective_fair_weight(SCHED_OTHER, 0, 200);
        let w_half = effective_fair_weight(SCHED_OTHER, 0, 50);
        assert_eq!(w_base, 1024);
        assert_eq!(w_double, 2048);
        assert_eq!(w_half, 512);
        // SCHED_IDLE stays pinned to minimal weight regardless of cgroup boost.
        assert_eq!(
            effective_fair_weight(SCHED_IDLE, 0, 1000),
            SCHED_IDLE_WEIGHT
        );
    }

    #[test]
    fn eevdf_proportional_cpu_share_tracks_weight_ratios() {
        // Simulate 2 fair tasks: A has 4x the weight of B (e.g. cgroup weight 400 vs 100).
        let mut a = EevdfEntity::new_initial(effective_fair_weight(SCHED_OTHER, 0, 400));
        let mut b = EevdfEntity::new_initial(effective_fair_weight(SCHED_OTHER, 0, 100));
        a.place(0, true);
        b.place(0, true);

        let mut a_ns = 0u64;
        let mut b_ns = 0u64;
        let tick_ns = 1_000_000u64; // 1 ms ticks

        for _ in 0..500 {
            let avg =
                compute_weighted_avg_vruntime(&[(a.vruntime, a.weight), (b.vruntime, b.weight)], 0);
            let ca = SchedCandidate {
                pid: 1,
                class: SchedClass::Fair,
                effective_priority: 120,
                rt_enqueue_seq: 0,
                dl_abs_deadline_ns: 0,
                vruntime: a.vruntime,
                vdeadline: a.vdeadline,
                weight: a.weight,
            };
            let cb = SchedCandidate {
                pid: 2,
                class: SchedClass::Fair,
                effective_priority: 120,
                rt_enqueue_seq: 0,
                dl_abs_deadline_ns: 0,
                vruntime: b.vruntime,
                vdeadline: b.vdeadline,
                weight: b.weight,
            };
            if compare_candidates(&ca, &cb, avg) == Ordering::Less {
                a.account_fair_exec(tick_ns);
                a_ns += tick_ns;
            } else {
                b.account_fair_exec(tick_ns);
                b_ns += tick_ns;
            }
        }
        // Expected ratio is 4:1 => A ~ 400ms, B ~ 100ms (within 5% tolerance).
        assert!(
            a_ns >= 380_000_000 && a_ns <= 420_000_000,
            "expected ~400ms for 4x weight task, got {}ms",
            a_ns / 1_000_000
        );
        assert!(
            b_ns >= 80_000_000 && b_ns <= 120_000_000,
            "expected ~100ms for 1x weight task, got {}ms",
            b_ns / 1_000_000
        );
    }

    #[test]
    fn eevdf_eligibility_blocks_ineligible_short_deadline_task() {
        let avg = 10_000_000i64;
        // Task A is eligible (vruntime <= avg) with a later deadline.
        let eligible = SchedCandidate {
            pid: 10,
            class: SchedClass::Fair,
            effective_priority: 120,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: 9_000_000,
            vdeadline: 15_000_000,
            weight: NICE_0_LOAD,
        };
        // Task B is ineligible (vruntime > avg) even though its deadline is earlier.
        let ineligible = SchedCandidate {
            pid: 11,
            class: SchedClass::Fair,
            effective_priority: 120,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: 11_000_000,
            vdeadline: 12_000_000,
            weight: NICE_0_LOAD,
        };
        assert_eq!(
            compare_candidates(&eligible, &ineligible, avg),
            Ordering::Less
        );
        assert!(should_preempt_current(&ineligible, &eligible, avg, false));
        assert!(!should_preempt_current(&eligible, &ineligible, avg, false));
    }

    #[test]
    fn wakeup_lag_clamping_prevents_sleeper_starvation_bomb() {
        let mut sleeper = EevdfEntity::new_initial(NICE_0_LOAD);
        sleeper.place(0, true);
        // Simulate enormous virtual clock advance while sleeper was blocked.
        sleeper.save_lag(1_000_000_000_000);
        let limit = calc_delta_fair(DEFAULT_SLICE_NS, NICE_0_LOAD) as i64;
        assert_eq!(sleeper.vlag, limit);

        let target_avg = 50_000_000i64;
        sleeper.place(target_avg, false);
        assert_eq!(sleeper.vruntime, target_avg - limit);
        assert!(is_eligible(sleeper.vruntime, target_avg));
        assert_eq!(
            sleeper.vdeadline,
            calc_vdeadline(sleeper.vruntime, sleeper.slice_ns, sleeper.weight)
        );
    }

    #[test]
    fn strict_rt_preemption_and_fifo_rr_semantics() {
        let rt_high = SchedCandidate {
            pid: 1,
            class: SchedClass::RealTime,
            effective_priority: 10,
            rt_enqueue_seq: 5,
            dl_abs_deadline_ns: 0,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let rt_low_first = SchedCandidate {
            pid: 2,
            class: SchedClass::RealTime,
            effective_priority: 50,
            rt_enqueue_seq: 1,
            dl_abs_deadline_ns: 0,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let rt_low_second = SchedCandidate {
            pid: 3,
            class: SchedClass::RealTime,
            effective_priority: 50,
            rt_enqueue_seq: 2,
            dl_abs_deadline_ns: 0,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let fair = SchedCandidate {
            pid: 4,
            class: SchedClass::Fair,
            effective_priority: 100,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: -1_000_000,
            vdeadline: 0,
            weight: 88761,
        };
        let idle = SchedCandidate {
            pid: 5,
            class: SchedClass::Idle,
            effective_priority: 139,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: -1_000_000,
            vdeadline: 0,
            weight: SCHED_IDLE_WEIGHT,
        };

        // RT strictly beats Fair and Idle regardless of fair vruntime or yield.
        assert!(should_preempt_current(&fair, &rt_low_first, 0, false));
        assert!(!should_preempt_current(&rt_low_first, &fair, 0, true));
        assert!(!should_preempt_current(&rt_low_first, &idle, 0, true));

        // Higher RT prio (lower number) strictly preempts lower RT prio.
        assert!(should_preempt_current(&rt_low_first, &rt_high, 0, false));
        assert!(!should_preempt_current(&rt_high, &rt_low_first, 0, true));

        // Equal RT prio: FIFO does not preempt on tick, but yields or rotates on RR expiry.
        assert!(!should_preempt_current(
            &rt_low_first,
            &rt_low_second,
            0,
            false
        ));
        assert!(should_preempt_current(
            &rt_low_first,
            &rt_low_second,
            0,
            true
        ));

        // After RR quantum expiry bumps current's rt_enqueue_seq past peer's seq, peer wins.
        let mut rt_rotated = rt_low_first;
        rt_rotated.rt_enqueue_seq = 10;
        assert!(should_preempt_current(
            &rt_rotated,
            &rt_low_second,
            0,
            false
        ));

        // Fair strictly beats Idle even on voluntary yield.
        assert!(should_preempt_current(&idle, &fair, 0, false));
        assert!(!should_preempt_current(&fair, &idle, 0, true));
    }

    #[test]
    fn legacy_low_numeric_priority_fair_task_never_classifies_as_realtime() {
        assert_eq!(classify_task(SCHED_OTHER, false), SchedClass::Fair);
        assert_eq!(sched_queue_bucket(SchedClass::Fair, 50), 120);
        assert_eq!(classify_task(SCHED_OTHER, true), SchedClass::RealTime);
        assert_eq!(sched_queue_bucket(SchedClass::RealTime, 49), 50);
        assert_eq!(sched_queue_bucket(SchedClass::RealTime, 0), 1);
        assert_eq!(classify_task(SCHED_FIFO, false), SchedClass::RealTime);
        assert_eq!(classify_task(SCHED_RR, false), SchedClass::RealTime);
        assert_eq!(classify_task(SCHED_IDLE, false), SchedClass::Idle);
        assert_eq!(sched_queue_bucket(SchedClass::Idle, 50), 139);
        assert_eq!(classify_task(SCHED_DEADLINE, false), SchedClass::Deadline);
        assert_eq!(sched_queue_bucket(SchedClass::Deadline, 99), 0);
        assert!(is_rt_class_policy(SCHED_DEADLINE));
        assert!(!is_rt_class_policy(SCHED_OTHER));

        // EDF precedence and CBS admission / throttling / replenishment checks.
        let dl_early = SchedCandidate {
            pid: 20,
            class: SchedClass::Deadline,
            effective_priority: 0,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 20_000_000,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let dl_late = SchedCandidate {
            pid: 21,
            class: SchedClass::Deadline,
            effective_priority: 0,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 50_000_000,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let rt_top = SchedCandidate {
            pid: 22,
            class: SchedClass::RealTime,
            effective_priority: 0,
            rt_enqueue_seq: 1,
            dl_abs_deadline_ns: 0,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        assert_eq!(compare_candidates(&dl_early, &dl_late, 0), Ordering::Less);
        assert!(should_preempt_current(&dl_late, &dl_early, 0, false));
        assert!(!should_preempt_current(&dl_early, &dl_late, 0, false));
        assert!(should_preempt_current(&rt_top, &dl_late, 0, false));
        assert!(!should_preempt_current(&dl_late, &rt_top, 0, true));

        let mut dl = DeadlineEntity::default();
        dl.init_cbs(0, 10_000_000, 20_000_000);
        assert!(!dl.account_exec(5_000_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000));
        assert!(dl.account_exec(5_000_000, 10_000_000, 10_000_000, 20_000_000, 50_000_000));
        assert!(dl.is_throttled_at(10_000_000));
        assert_eq!(dl.replenish_ns, 50_000_000);
        assert!(!dl.is_throttled_at(50_000_000));
        dl.replenish(50_000_000, 10_000_000, 20_000_000);
        assert_eq!(dl.abs_deadline_ns, 70_000_000);
        assert_eq!(dl.remaining_runtime_ns, 10_000_000);

        // Multi-period CBS overrun carry-over: a 1024ns/1ms task running a full
        // 1ms tick must be throttled across ~975 periods instead of getting a
        // free immediate refill.
        let mut overrun = DeadlineEntity::default();
        overrun.init_cbs(0, 1024, 1024);
        assert!(overrun.account_exec(1_000_000, 1_000_000, 1024, 1024, 1_000_000));
        assert!(overrun.is_throttled_at(1_000_000));
        assert!(overrun.replenish_ns > 900_000_000);

        // Constrained-deadline CBS wakeup rule uses deadline_ns (not period_ns):
        // at t=0 with full runtime and deadline < period, deadline must NOT shift.
        let mut constrained = DeadlineEntity::default();
        constrained.init_cbs(0, 10_000_000, 20_000_000);
        constrained.check_cbs_wakeup(0, 10_000_000, 20_000_000, 50_000_000);
        assert_eq!(constrained.abs_deadline_ns, 20_000_000);

        // CBS bandwidth admission: single-task >95% fails even on SMP, and
        // 60% + 40% > 95% on 1 CPU must fail; releasing restores capacity.
        let bw96 = dl_task_bw_units(96_000_000, 100_000_000);
        assert!(dl_admission_update(0, bw96, 4).is_err());
        let bw60 = dl_task_bw_units(60_000_000, 100_000_000);
        let bw40 = dl_task_bw_units(40_000_000, 100_000_000);
        assert!(dl_admission_update(0, bw60, 1).is_ok());
        assert!(dl_admission_update(0, bw40, 1).is_err());
        dl_admission_release(bw60);
        assert_eq!(dl_total_bw_units(), 0);
    }

    #[test]
    fn per_cpu_deadline_tracker_preserves_later_deadlines_and_overflow_clears() {
        let tracker = PerCpuDeadlineTracker::new();
        tracker.note(110);
        tracker.note(150);
        tracker.note(150); // duplicate ignored
        assert!(!tracker.poll(100));
        // Firing 110 must NOT drop 150.
        assert!(tracker.poll(110));
        assert!(!tracker.poll(120));
        assert!(tracker.poll(150));
        assert!(!tracker.poll(160));

        // 5 distinct deadlines set overflow fallback until a full scan clears it.
        for d in [200, 210, 220, 230, 240] {
            tracker.note(d);
        }
        assert!(tracker.poll(199)); // overflow forces scan
        let epoch = tracker.begin_full_scan();
        tracker.finish_full_scan(epoch);
        assert!(!tracker.poll(199));
        assert!(tracker.poll(200));
    }

    #[test]
    fn uclamp_and_rt_bandwidth_throttling_lifecycle() {
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_uclamp_sysctl_for_test();
        reset_rt_bandwidth_for_test();

        // Global uclamp bounds clamp task requests cleanly.
        assert_eq!(effective_uclamp(0, 1024), (0, 1024));
        assert!(set_sysctl_uclamp_min(200).is_ok());
        assert!(set_sysctl_uclamp_max(800).is_ok());
        assert!(set_sysctl_uclamp_min(900).is_err()); // min > max rejected
        assert_eq!(effective_uclamp(100, 1024), (200, 800));
        assert_eq!(effective_uclamp(900, 1024), (800, 800));

        // Slice adjustment boosts high uclamp_min and relaxes low uclamp_max.
        reset_uclamp_sysctl_for_test();
        let boosted = uclamp_adjusted_slice_ns(DEFAULT_SLICE_NS, 1024, 1024);
        assert!(boosted < DEFAULT_SLICE_NS);
        let batch = uclamp_adjusted_slice_ns(DEFAULT_SLICE_NS, 0, 128);
        assert!(batch > DEFAULT_SLICE_NS);

        // One CPU exhausts the default 950 ms even on an SMP machine.
        // Include both a live tick and a deferred batch of PI service.
        let boosted = classify_task(SCHED_OTHER, true);
        for tick in 1..=949 {
            let now = tick * 1_000_000;
            let class = dispatch_class(SCHED_OTHER, boosted, 0, now).unwrap();
            assert!(!rt_bandwidth_account(0, now, class, 1_000_000));
        }
        assert!(rt_bandwidth_account(0, 950_000_000, boosted, 1_000_000));
        assert!(rt_bandwidth_is_throttled(0, 960_000_000));
        for cpu in 1..4 {
            assert!(!rt_bandwidth_is_throttled(cpu, 960_000_000));
            assert_eq!(
                dispatch_class(SCHED_FIFO, boosted, cpu, 960_000_000),
                Some(SchedClass::RealTime)
            );
        }
        for policy in [SCHED_FIFO, SCHED_RR] {
            assert_eq!(dispatch_class(policy, boosted, 0, 960_000_000), None);
        }
        let fallback = dispatch_class(SCHED_OTHER, boosted, 0, 960_000_000).unwrap();
        assert_eq!(fallback, SchedClass::Fair);
        assert_eq!(
            dispatch_class(SCHED_IDLE, boosted, 0, 960_000_000),
            Some(SchedClass::Idle)
        );
        assert_eq!(
            dispatch_class(SCHED_BATCH, boosted, 0, 960_000_000),
            Some(SchedClass::Fair)
        );
        assert!(!rt_bandwidth_account(0, 960_000_000, fallback, 10_000_000));
        assert_eq!(
            RT_BW_WINDOWS[0].consumed_ns.load(AtomicOrdering::Relaxed),
            950_000_000
        );
        assert!(!rt_bandwidth_poll_replenish(0, 999_000_000));
        // The first charge started the period at 1 ms.
        assert!(rt_bandwidth_poll_replenish(0, 1_001_000_000));
        assert!(!rt_bandwidth_poll_replenish(0, 1_001_000_000));
        assert_eq!(
            dispatch_class(SCHED_OTHER, boosted, 0, 1_001_000_000),
            Some(boosted)
        );
        assert!(rt_bandwidth_account(1, 1_002_000_000, boosted, 950_000_000));
        // Disabling throttling takes immediate effect on every CPU. A later
        // enable must not revive a stale deadline or consumed budget.
        assert!(set_rt_runtime_us(-1).is_ok());
        assert!(!rt_bandwidth_account(
            1,
            1_003_000_000,
            boosted,
            2_000_000_000
        ));
        assert!(!rt_bandwidth_is_throttled(1, 1_003_000_000));
        assert!(set_rt_runtime_us(DEFAULT_RT_RUNTIME_US).is_ok());
        assert!(!rt_bandwidth_is_throttled(1, 1_004_000_000));
        assert!(!rt_bandwidth_account(1, 1_004_000_000, boosted, 1_000_000));

        reset_uclamp_sysctl_for_test();
        reset_rt_bandwidth_for_test();
    }

    #[test]
    fn sub_ms_account_elapsed_enables_immediate_wakeup_preemption_and_no_double_bill() {
        let mut spinner = EevdfEntity::new_initial(NICE_0_LOAD);
        spinner.place(10_000_000, true);
        spinner.exec_start_ns = 1_000_000;

        // Spinner runs 50 us before a peer wakes on the same CPU.
        let (charged, expired) = spinner.account_elapsed_ns(1_050_000);
        assert_eq!(charged, 50_000);
        assert!(!expired);
        assert_eq!(spinner.vruntime, 10_050_000);
        assert_eq!(spinner.exec_start_ns, 1_050_000);

        // Freshly woken peer placed at rq avg (10_000_000) is eligible while
        // spinner (10_050_000) is strictly ineligible relative to combined avg.
        let mut waiter = EevdfEntity::new_initial(NICE_0_LOAD);
        waiter.place(10_000_000, false);
        let combined_avg = compute_weighted_avg_vruntime(
            &[
                (waiter.vruntime, waiter.weight),
                (spinner.vruntime, spinner.weight),
            ],
            10_000_000,
        );
        let cur_cand = SchedCandidate {
            pid: 1,
            class: SchedClass::Fair,
            effective_priority: 120,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: spinner.vruntime,
            vdeadline: spinner.vdeadline,
            weight: spinner.weight,
        };
        let wake_cand = SchedCandidate {
            pid: 2,
            class: SchedClass::Fair,
            effective_priority: 120,
            rt_enqueue_seq: 0,
            dl_abs_deadline_ns: 0,
            vruntime: waiter.vruntime,
            vdeadline: waiter.vdeadline,
            weight: waiter.weight,
        };
        assert!(should_preempt_current(
            &cur_cand,
            &wake_cand,
            combined_avg,
            false
        ));

        // On the subsequent 1 ms tick (at 2_000_000 ns), only the remaining
        // 950 us is billed rather than double-charging a full 1 ms tick.
        let _ = spinner.account_elapsed_or_fallback(2_000_000, 1_000_000);
        assert_eq!(spinner.vruntime, 11_000_000);
    }

    #[test]
    fn short_burst_adaptive_slice_graduates_on_expiry_and_rearms_on_early_block() {
        let mut task = EevdfEntity::new_initial(NICE_0_LOAD);
        assert!(task.short_burst);
        assert_eq!(task.adaptive_slice_ns(DEFAULT_SLICE_NS), MIN_SLICE_NS);

        task.slice_ns = task.adaptive_slice_ns(DEFAULT_SLICE_NS);
        task.place(0, true);
        assert_eq!(task.slice_remaining_ns, MIN_SLICE_NS);

        // Exhausting a slice clears short_burst so CPU-bound tasks graduate to base slice.
        assert!(task.account_fair_exec(MIN_SLICE_NS));
        assert!(!task.short_burst);
        assert_eq!(task.adaptive_slice_ns(DEFAULT_SLICE_NS), DEFAULT_SLICE_NS);

        // Voluntarily blocking before consuming half of a base slice re-arms short_burst.
        task.slice_ns = task.adaptive_slice_ns(DEFAULT_SLICE_NS);
        task.place(10_000_000, false);
        assert!(!task.account_fair_exec(50_000));
        task.save_lag(10_025_000);
        assert!(task.short_burst);
        assert_eq!(task.adaptive_slice_ns(DEFAULT_SLICE_NS), MIN_SLICE_NS);
    }

    #[test]
    fn switch_out_exact_exec_charges_cgroup_quota_cpuacct_dl_and_rt_without_ticks() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits, CpuQuotaStatus};
        use crate::process::{Process, ProcessNameSnapshot};

        const TICK_NS: u64 = 1_000_000;
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_rt_bandwidth_for_test();

        // 1. Sub-ms switch-out after 700 us charges exact 700 us to cgroup cpuacct,
        //    cpu.max quota, SCHED_DEADLINE CBS runtime, and SCHED_FIFO RT bandwidth.
        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU)
            .expect("create cgroup for sched-2 test");
        cg.set_limit(CgroupLimits {
            cpu_max: Some((10_000, 100_000)), // 10 ms per 100 ms period (10%)
            ..Default::default()
        })
        .expect("set cpu.max limit");
        let cgid = cg.id();

        let pcb = Process::try_new_pcb(
            910_001,
            0,
            ProcessNameSnapshot::from_parts("sched2_fair", ""),
            120,
        )
        .expect("allocate fair test pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cgid;
            proc.eevdf.exec_start_ns = 1_000_000;

            // Switch-out at +700 us without any 1 ms tick firing.
            let delta = proc.eevdf.take_elapsed_ns(1_700_000);
            assert_eq!(delta, 700_000);
            let mut res = charge_task_exec_budgets(&mut proc, 2, 1_000_000, delta, TICK_NS);
            while proc.cpu_quota_debt_ns != 0 {
                res = charge_task_exec_budgets(&mut proc, 2, 1_000_000, 0, TICK_NS);
            }
            assert!(!res.preempted_by_quota);
            assert_eq!(
                cg.get_stats().cpu_time_ns,
                700_000,
                "switch-out after 700 us must charge exact 700 us to cgroup cpuacct"
            );

            // Subsequent 1 ms tick at 2_000_000 ns charges only the remaining 300 us (no double-bill).
            let tick_delta = proc.eevdf.take_elapsed_or_fallback(2_000_000, TICK_NS);
            assert_eq!(tick_delta, 300_000);
            let _ = charge_task_exec_budgets(&mut proc, 2, 2_000_000, tick_delta, TICK_NS);
            while proc.cpu_quota_debt_ns != 0 {
                let _ = charge_task_exec_budgets(&mut proc, 2, 2_000_000, 0, TICK_NS);
            }
            assert_eq!(
                cg.get_stats().cpu_time_ns,
                1_000_000,
                "700 us switch-out + 300 us tick remainder must sum to 1_000_000 ns"
            );
            assert_eq!(proc.cpu_time, 1);

            // Tick-evasion loop: compute 800 us and sleep across every 1 ms tick
            // (zero ticks ever hit while running). After 12 iterations (9.6 ms + 1 ms = 10.6 ms > 10 ms)
            // cpu.max must throttle the cgroup and increment nr_throttled.
            let mut throttled = false;
            let mut clock_mono = 3_100_000u64;
            for step in 0..13u64 {
                proc.eevdf.exec_start_ns = clock_mono;
                clock_mono += 800_000; // 800 us compute
                let d = proc.eevdf.take_elapsed_ns(clock_mono);
                assert_eq!(d, 800_000);
                proc.eevdf.exec_start_ns = 0; // parked across tick
                let period_now = (3 + step).saturating_mul(TICK_NS);
                let mut out = charge_task_exec_budgets(&mut proc, 2, period_now, d, TICK_NS);
                while proc.cpu_quota_debt_ns != 0 {
                    out = charge_task_exec_budgets(&mut proc, 2, period_now, 0, TICK_NS);
                }
                if out.preempted_by_quota {
                    throttled = true;
                    break;
                }
                clock_mono += 200_000; // 200 us sleep across tick boundary
            }
            assert!(
                throttled,
                "tick-evading 800 us compute + 200 us sleep loop must hit cpu.max throttle"
            );
            assert!(
                cg.get_stats().cpu_nr_throttled >= 1,
                "nr_throttled must increment on sub-ms switch-out quota exhaustion"
            );
            loop {
                match cgroup::charge_cpu_quota(cgid, 1, 20_000_000) {
                    CpuQuotaStatus::ContentionDeferred(_) => core::hint::spin_loop(),
                    CpuQuotaStatus::Throttled(_) => break,
                    other => panic!("expected Throttled until period replenishment, got {other:?}"),
                }
            }
            assert!(
                proc.cpu_time >= 10,
                "process cpu_time must reflect sub-ms accumulated execution"
            );
        }

        // 2. SCHED_DEADLINE switch-out after 700 us charges exact 700 us CBS runtime.
        let dl_pcb = Process::try_new_pcb(
            910_002,
            0,
            ProcessNameSnapshot::from_parts("sched2_dl", ""),
            0,
        )
        .expect("allocate dl test pcb");
        {
            let mut proc = dl_pcb.lock();
            proc.sched_policy = SCHED_DEADLINE;
            proc.sched_runtime = 1_000_000;
            proc.sched_deadline = 10_000_000;
            proc.sched_period = 10_000_000;
            proc.dl.init_cbs(5_000_000, 1_000_000, 10_000_000);
            proc.eevdf.exec_start_ns = 5_000_000;

            let d1 = proc.eevdf.take_elapsed_ns(5_700_000);
            let out1 = charge_task_exec_budgets(&mut proc, 2, 5_000_000, d1, TICK_NS);
            assert!(!out1.dl_throttled);
            assert_eq!(proc.dl.remaining_runtime_ns, 300_000);

            // Another 400 us sub-ms burst exhausts CBS runtime and throttles the task.
            let d2 = proc.eevdf.take_elapsed_ns(6_100_000);
            let out2 = charge_task_exec_budgets(&mut proc, 2, 6_000_000, d2, TICK_NS);
            assert!(out2.dl_throttled);
            assert!(proc.dl.throttled);
            assert!(out2.dl_replenish_ns > 6_000_000);
        }

        // 3. SCHED_FIFO switch-out after 700 us charges exact 700 us to local RT bandwidth.
        let rt_pcb = Process::try_new_pcb(
            910_003,
            0,
            ProcessNameSnapshot::from_parts("sched2_rt", ""),
            10,
        )
        .expect("allocate rt test pcb");
        {
            let mut proc = rt_pcb.lock();
            proc.sched_policy = SCHED_FIFO;
            proc.priority = 50;
            proc.eevdf.exec_start_ns = 10_000_000;

            let d1 = proc.eevdf.take_elapsed_ns(10_700_000);
            assert_eq!(d1, 700_000);
            let out1 = charge_task_exec_budgets(&mut proc, 2, 10_000_000, d1, TICK_NS);
            assert!(!out1.rt_throttled);
            assert_eq!(
                RT_BW_WINDOWS[2].consumed_ns.load(AtomicOrdering::Relaxed),
                700_000
            );
        }

        let _ = cgroup::delete_cgroup(cgid);
        reset_rt_bandwidth_for_test();
    }
}
