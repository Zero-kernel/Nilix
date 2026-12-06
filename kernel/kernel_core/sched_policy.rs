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
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};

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

/// Strict scheduling class precedence (lower variant discriminant = higher precedence).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SchedClass {
    /// `SCHED_FIFO`, `SCHED_RR`, `SCHED_DEADLINE`, or a PI-boosted task (`effective_priority < 100`).
    RealTime = 0,
    /// `SCHED_OTHER` / `SCHED_BATCH` scheduled via EEVDF.
    Fair = 1,
    /// `SCHED_IDLE` strictly subordinated to `RealTime` and `Fair`.
    Idle = 2,
}

/// Classify a task by its scheduling policy and whether it carries an active
/// real-time Priority Inheritance boost (`pi_boost < 100`).
///
/// Legacy `SCHED_OTHER` tasks created with static priority `< 100` (without a
/// real-time policy or active RT PI boost) remain strictly in `SchedClass::Fair`.
#[inline]
pub const fn classify_task(policy: u32, has_rt_pi_boost: bool) -> SchedClass {
    if has_rt_pi_boost || matches!(policy, SCHED_FIFO | SCHED_RR | SCHED_DEADLINE) {
        SchedClass::RealTime
    } else if policy == SCHED_IDLE {
        SchedClass::Idle
    } else {
        SchedClass::Fair
    }
}

/// Map `(class, effective_priority)` to a canonical ready-queue bucket so that:
/// - `RealTime` tasks always live in `0..=99`
/// - `Fair` tasks always live in `100..=139`
/// - `Idle` tasks always live in `139`
#[inline]
pub const fn sched_queue_bucket(class: SchedClass, effective_priority: u8) -> u8 {
    match class {
        SchedClass::RealTime => {
            if effective_priority < 100 {
                effective_priority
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
    }

    /// Snapshot and clamp the entity's virtual lag before leaving a CPU (sleep
    /// or cross-CPU migration) so the target CPU can re-anchor `vruntime`.
    #[inline]
    pub fn save_lag(&mut self, avg_vruntime: i64) {
        if !self.needs_vruntime_place {
            let raw_lag = avg_vruntime.wrapping_sub(self.vruntime);
            self.vlag = clamp_wakeup_lag(raw_lag, self.slice_ns, self.weight);
        }
        self.needs_vruntime_place = true;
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

/// Compare two scheduling candidates across all classes (`RealTime < Fair < Idle`).
pub fn compare_candidates(a: &SchedCandidate, b: &SchedCandidate, avg_vruntime: i64) -> Ordering {
    match a.class.cmp(&b.class) {
        Ordering::Equal => match a.class {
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
/// Enforces strict POSIX real-time guarantees:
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
                vruntime: a.vruntime,
                vdeadline: a.vdeadline,
                weight: a.weight,
            };
            let cb = SchedCandidate {
                pid: 2,
                class: SchedClass::Fair,
                effective_priority: 120,
                rt_enqueue_seq: 0,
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
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let rt_low_first = SchedCandidate {
            pid: 2,
            class: SchedClass::RealTime,
            effective_priority: 50,
            rt_enqueue_seq: 1,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let rt_low_second = SchedCandidate {
            pid: 3,
            class: SchedClass::RealTime,
            effective_priority: 50,
            rt_enqueue_seq: 2,
            vruntime: 0,
            vdeadline: 0,
            weight: NICE_0_LOAD,
        };
        let fair = SchedCandidate {
            pid: 4,
            class: SchedClass::Fair,
            effective_priority: 100,
            rt_enqueue_seq: 0,
            vruntime: -1_000_000,
            vdeadline: 0,
            weight: 88761,
        };
        let idle = SchedCandidate {
            pid: 5,
            class: SchedClass::Idle,
            effective_priority: 139,
            rt_enqueue_seq: 0,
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
        assert_eq!(sched_queue_bucket(SchedClass::RealTime, 49), 49);
        assert_eq!(classify_task(SCHED_FIFO, false), SchedClass::RealTime);
        assert_eq!(classify_task(SCHED_RR, false), SchedClass::RealTime);
        assert_eq!(classify_task(SCHED_IDLE, false), SchedClass::Idle);
        assert_eq!(sched_queue_bucket(SchedClass::Idle, 50), 139);
        assert!(is_rt_class_policy(SCHED_DEADLINE));
        assert!(!is_rt_class_policy(SCHED_OTHER));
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
}
