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
use core::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering as AtomicOrdering,
};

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
/// Exact `SCHED_RR` round-robin quantum in nanoseconds (100 ms).
pub const RR_QUANTUM_NS: u64 = (RR_TIMESLICE_TICKS as u64) * 1_000_000;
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

/// Bit layout for `ExecAcctExt::exec_pi_fallback_rt_epoch` (64-bit pinned
/// episode handle, zero struct-size growth to `Process` or `ExecAcctExt`):
/// - Bit 63: `1` = global `ZERO_RT_HIST` episode, `0` = per-CPU `RT_BW_WINDOWS[cpu]` episode
/// - Bits 56..62 (7 bits): slot index (`0..71` global, `0..15` per-CPU)
/// - Bits 48..55 (8 bits): originating `cpu_id` (`0..63` per-CPU, `0` global)
/// - Bits 0..47 (48 bits): non-zero monotonic episode ID (`1..=PI_FB_ID_MASK`)
const PI_FB_ZERO_RT_BIT: u64 = 1u64 << 63;
const PI_FB_SLOT_SHIFT: u32 = 56;
const PI_FB_SLOT_MASK: u64 = 0x7F;
const PI_FB_CPU_SHIFT: u32 = 48;
const PI_FB_CPU_MASK: u64 = 0xFF;
const PI_FB_ID_MASK: u64 = (1u64 << 48) - 1;

#[inline]
const fn encode_cpu_throttle_handle(cpu: usize, slot_idx: usize, id: u64) -> u64 {
    (((slot_idx as u64) & PI_FB_SLOT_MASK) << PI_FB_SLOT_SHIFT)
        | (((cpu as u64) & PI_FB_CPU_MASK) << PI_FB_CPU_SHIFT)
        | (id & PI_FB_ID_MASK)
}

#[inline]
const fn encode_zero_rt_handle(slot_idx: usize, id: u64) -> u64 {
    PI_FB_ZERO_RT_BIT
        | (((slot_idx as u64) & PI_FB_SLOT_MASK) << PI_FB_SLOT_SHIFT)
        | (id & PI_FB_ID_MASK)
}

/// Seqlock-protected RT bandwidth configuration `(period_us, runtime_us,
/// cfg_epoch, cfg_epoch_since_ns, zero_rt_handle, pending_raise_since_ns)` so
/// `rt_bandwidth_account`, `rt_bandwidth_poll_replenish`, and PI-fallback
/// accounting ALWAYS observe a coherent configuration, window-reset boundary,
/// global zero-runtime episode handle, and in-flight positive runtime raise
/// boundary (A11-4 / A11-5 / B11-03 / A13-2 / A13-3 / A15-2..A15-5 /
/// A16-1..A16-5).
struct RtBandwidthConfig {
    seq: AtomicU64,
    period_us: AtomicU64,
    runtime_us: AtomicI64,
    cfg_epoch: AtomicU64,
    cfg_epoch_since_ns: AtomicU64,
    /// Non-zero pinned-history handle in `ZERO_RT_HIST` while `runtime_us == 0`
    /// (published BEFORE `on_after_cfg_publish_before_windows` so pre-window
    /// zero-runtime arming receives a stable episode identity — A16-5 / B16-04).
    zero_rt_handle: AtomicU64,
    /// Non-zero publication timestamp (ns) strictly during an in-flight positive
    /// runtime increase sweep (`old_runtime_us > 0 && runtime_us > old_runtime_us`),
    /// cleared to `0` under `SYSCTL_RT_CFG_LOCK` once all per-CPU windows have
    /// been swept (A16-1 / B16-01 / C16-M1).
    pending_raise_since_ns: AtomicU64,
}

impl RtBandwidthConfig {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            period_us: AtomicU64::new(DEFAULT_RT_PERIOD_US),
            runtime_us: AtomicI64::new(DEFAULT_RT_RUNTIME_US),
            cfg_epoch: AtomicU64::new(0),
            cfg_epoch_since_ns: AtomicU64::new(0),
            zero_rt_handle: AtomicU64::new(0),
            pending_raise_since_ns: AtomicU64::new(0),
        }
    }
}

static RT_BW_CFG: RtBandwidthConfig = RtBandwidthConfig::new();

#[derive(Clone, Copy)]
struct RtCfgSnapshot {
    period_us: u64,
    runtime_us: i64,
    cfg_epoch: u64,
    cfg_epoch_since_ns: u64,
    zero_rt_handle: u64,
    pending_raise_since_ns: u64,
}

#[inline]
fn read_rt_cfg_snapshot() -> RtCfgSnapshot {
    loop {
        let s1 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let period_us = RT_BW_CFG.period_us.load(AtomicOrdering::Relaxed);
        let runtime_us = RT_BW_CFG.runtime_us.load(AtomicOrdering::Relaxed);
        let cfg_epoch = RT_BW_CFG.cfg_epoch.load(AtomicOrdering::Relaxed);
        let cfg_epoch_since_ns = RT_BW_CFG.cfg_epoch_since_ns.load(AtomicOrdering::Relaxed);
        let zero_rt_handle = RT_BW_CFG.zero_rt_handle.load(AtomicOrdering::Relaxed);
        let pending_raise_since_ns = RT_BW_CFG
            .pending_raise_since_ns
            .load(AtomicOrdering::Relaxed);
        core::sync::atomic::fence(AtomicOrdering::Acquire);
        let s2 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if s1 == s2 {
            return RtCfgSnapshot {
                period_us,
                runtime_us,
                cfg_epoch,
                cfg_epoch_since_ns,
                zero_rt_handle,
                pending_raise_since_ns,
            };
        }
        core::hint::spin_loop();
    }
}

#[inline]
const fn rt_cfg_epoch_is_older(window_epoch: u64, target_epoch: u64) -> bool {
    window_epoch != target_epoch && (target_epoch.wrapping_sub(window_epoch) as i64) > 0
}

#[inline]
fn write_rt_cfg_locked(snap: RtCfgSnapshot) {
    // Mask local IRQs across the entire odd-to-even seqlock publication so a
    // same-CPU timer IRQ calling `rt_bandwidth_replenish_due()` ->
    // `read_rt_cfg_snapshot()` can never deadlock waiting on the interrupted
    // writer (A12-1 / B12-01 / C12-B1).
    without_irqs(|| {
        let s = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::Release);
        RT_BW_CFG
            .period_us
            .store(snap.period_us, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .runtime_us
            .store(snap.runtime_us, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch
            .store(snap.cfg_epoch, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch_since_ns
            .store(snap.cfg_epoch_since_ns, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .zero_rt_handle
            .store(snap.zero_rt_handle, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .pending_raise_since_ns
            .store(snap.pending_raise_since_ns, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    });
}

/// Capacity of the global refcount-pinned zero-runtime episode history table.
/// Strictly larger than `MAX_CPUS` (`64 + 8 = 72`) so even if every online CPU
/// simultaneously holds a distinct unsettled zero-runtime episode, unreferenced
/// slots remain available and NO pinned episode can ever be evicted
/// (A16-2 / B16-02 / C16-M3 / A16-5 / B16-04).
const ZERO_RT_HIST_CAP: usize = cpu_local::MAX_CPUS + 8;

struct ZeroRtHistSlot {
    id: AtomicU64,
    start_ns: AtomicU64,
    ended: AtomicBool,
    ended_ns: AtomicU64,
    refs: AtomicU32,
}

impl ZeroRtHistSlot {
    const fn new() -> Self {
        Self {
            id: AtomicU64::new(0),
            start_ns: AtomicU64::new(0),
            ended: AtomicBool::new(false),
            ended_ns: AtomicU64::new(0),
            refs: AtomicU32::new(0),
        }
    }
}

static NEXT_ZERO_RT_ID: AtomicU64 = AtomicU64::new(1);
static ZERO_RT_HIST_NONEMPTY: AtomicBool = AtomicBool::new(false);
/// Watermark (ns) up to which all live `PROCESS_TABLE` PI-boosted Fair/Idle
/// tasks have already been synchronously reconciled before recycling any
/// occupied `ZERO_RT_HIST` slot (`A18-2 / B18-03`). Protected by
/// `SYSCTL_RT_CFG_LOCK`.
static ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS: AtomicU64 = AtomicU64::new(0);
static ZERO_RT_HIST: [ZeroRtHistSlot; ZERO_RT_HIST_CAP] =
    [const { ZeroRtHistSlot::new() }; ZERO_RT_HIST_CAP];

/// Returns `true` when allocating a new `ZERO_RT_HIST` entry would recycle an
/// occupied (`id != 0`), unpinned (`refs == 0`) slot whose `ended_ns` exceeds
/// `ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS` — meaning active on-CPU PI-boosted
/// Fair/Idle tasks in `PROCESS_TABLE` must be settled first so no intervening
/// zero-runtime episode is ever evicted before settlement (`A18-2 / B18-03`).
/// Caller holds `SYSCTL_RT_CFG_LOCK`.
fn zero_rt_hist_needs_reconcile_before_recycle() -> bool {
    let mut oldest_id = u64::MAX;
    let mut oldest_ended_ns = 0u64;
    let mut found_unpinned = false;
    for slot in &ZERO_RT_HIST {
        if slot.refs.load(AtomicOrdering::Acquire) != 0 {
            continue;
        }
        let sid = slot.id.load(AtomicOrdering::Relaxed);
        if sid == 0 {
            return false;
        }
        if sid < oldest_id {
            oldest_id = sid;
            oldest_ended_ns = if slot.ended.load(AtomicOrdering::Relaxed) {
                slot.ended_ns.load(AtomicOrdering::Relaxed)
            } else {
                u64::MAX
            };
            found_unpinned = true;
        }
    }
    if !found_unpinned {
        return false;
    }
    let safe_before = ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS.load(AtomicOrdering::Acquire);
    oldest_ended_ns > safe_before
}

/// Synchronously settle every currently `on_cpu` PI-boosted Fair/Idle task in
/// `PROCESS_TABLE` in bounded stack batches before recycling an occupied
/// `ZERO_RT_HIST` slot (`A18-2 / B18-03 / A19-3 / B19-02`).
///
/// For remotely executing `ExecClockState::ActiveUnclocked` tasks, does NOT
/// call `take_elapsed_ns()` (which would establish a baseline while discarding
/// deferred remote tick samples before `take_elapsed_or_fallback()` runs);
/// instead kicks the owning CPU and reports `all_reconciled = false` so
/// `ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS` does NOT advance past unreconciled
/// unclocked execution (`A19-3 / B19-02`).
///
/// Lock order: caller holds `SYSCTL_RT_CFG_LOCK` with IRQs enabled -> clones
/// `PROCESS_TABLE` PID batch (drops `PROCESS_TABLE`) -> locks individual PCBs
/// -> `settle_exec_for_sched_param_locked_at_with_outcome`. Returns
/// `(kick_mask, all_reconciled)`.
fn reconcile_active_pi_tasks_before_zero_rt_recycle(
    settle_mono_ns: u64,
    settle_budget_ns: u64,
) -> (u64, bool) {
    const PID_BATCH: usize = 64;
    let mut cursor = 0usize;
    let mut kick_mask = 0u64;
    let mut all_reconciled = settle_mono_ns != 0;
    loop {
        let mut batch: [Option<crate::process::ProcessArc>; PID_BATCH] =
            [const { None }; PID_BATCH];
        let mut count = 0usize;
        let done = {
            let table = crate::process::PROCESS_TABLE.lock();
            let len = table.len();
            while cursor < len && count < PID_BATCH {
                if let Some(ref arc) = table[cursor] {
                    batch[count] = Some(arc.clone());
                    count += 1;
                }
                cursor += 1;
            }
            cursor >= len
        };
        for slot in &mut batch[..count] {
            let Some(pcb) = slot.take() else {
                continue;
            };
            let mut proc = pcb.lock();
            if proc.on_cpu.load(AtomicOrdering::Acquire)
                && proc.eevdf.is_exec_active()
                && proc.sched_class() == SchedClass::RealTime
                && classify_task(proc.sched_policy, false) != SchedClass::RealTime
            {
                let is_unclocked = proc.eevdf.exec_clock_state == ExecClockState::ActiveUnclocked;
                let is_local = crate::process::current_pid() == Some(proc.pid);
                if is_unclocked && !is_local {
                    // Never advance a remote `ActiveUnclocked` task's baseline
                    // via `take_elapsed_ns()` (would discard deferred tick
                    // debt before `take_elapsed_or_fallback()` runs — A19-3 /
                    // B19-02). Kick its owner CPU and hold the watermark.
                    let owner_cpu = (proc.last_cpu as usize).min(cpu_local::MAX_CPUS - 1);
                    if owner_cpu < 64 {
                        kick_mask |= 1u64 << owner_cpu;
                    }
                    all_reconciled = false;
                    continue;
                }
                if settle_mono_ns == 0 && !is_unclocked {
                    all_reconciled = false;
                    continue;
                }
                if let Some(outcome) =
                    crate::process::settle_exec_for_sched_param_locked_at_with_outcome(
                        &mut proc,
                        settle_mono_ns,
                        settle_budget_ns,
                    )
                {
                    if outcome.need_kick && outcome.owner_cpu < 64 {
                        kick_mask |= 1u64 << outcome.owner_cpu;
                    }
                }
            }
        }
        if done {
            break;
        }
    }
    (kick_mask, all_reconciled)
}

/// Atomically sample the transition timestamp, update `ZERO_RT_HIST`
/// (optionally closing `close_handle` and/or allocating a new zero-runtime
/// slot), AND publish `RT_BW_CFG` inside ONE single `RT_BW_CFG.seq`
/// odd-to-even seqlock transaction under `without_irqs` (`A18-4 / A19-1 /
/// B19-01 / A20-1 / B20-01`).
///
/// Sampling `sample_cfg_clock()` strictly AFTER making `RT_BW_CFG.seq` odd
/// under `without_irqs` guarantees that no IRQ or remote CPU can complete
/// settlement against the old configuration past the sampled transition
/// boundary (`A19-1 / B19-01`). When allocating a new `ZERO_RT_HIST` slot,
/// refuses to overwrite any pinned (`refs > 0`) slot OR any un-reconciled
/// occupied slot whose `ended_ns > ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS`,
/// returning `Err(())` WITHOUT publishing `runtime_us = 0` or mutating
/// `RT_BW_CFG`/`ZERO_RT_HIST` so a zero-runtime episode can NEVER exist
/// without a tracked history entry (`A19-3 / B19-02 / A20-1 / B20-01`).
/// Caller holds `SYSCTL_RT_CFG_LOCK`.
fn publish_rt_cfg_and_zero_rt_locked(
    close_handle: u64,
    alloc_new_zero_rt: bool,
    mut sample_cfg_clock: impl FnMut() -> (u64, u64),
    make_snap: impl FnOnce(u64, u64) -> RtCfgSnapshot,
) -> Result<(u64, u64), ()> {
    without_irqs(|| {
        let s = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        // Dekker barrier: pairs with `try_pin_pi_fallback_handle`'s `SeqCst`
        // increment on `slot.refs` before checking `RT_BW_CFG.seq`, and
        // orders clock sampling strictly after `seq` becomes odd (A19-1 / B19-01).
        core::sync::atomic::fence(AtomicOrdering::SeqCst);

        let chosen_slot = if alloc_new_zero_rt {
            let safe_before = ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS.load(AtomicOrdering::Acquire);
            let mut chosen: Option<usize> = None;
            let mut oldest_id = u64::MAX;
            for (idx, slot) in ZERO_RT_HIST.iter().enumerate() {
                if slot.refs.load(AtomicOrdering::Acquire) != 0 {
                    continue;
                }
                let sid = slot.id.load(AtomicOrdering::Relaxed);
                if sid == 0 {
                    chosen = Some(idx);
                    break;
                }
                // Only recycle an occupied slot once its ended timestamp is
                // at or below the confirmed reconciliation watermark
                // (A19-3 / B19-02).
                let ended = slot.ended.load(AtomicOrdering::Relaxed);
                let ended_ns = slot.ended_ns.load(AtomicOrdering::Relaxed);
                if ended && ended_ns <= safe_before && sid < oldest_id {
                    oldest_id = sid;
                    chosen = Some(idx);
                }
            }
            if chosen.is_none() {
                // Every slot is pinned (`refs > 0`) or awaits reconciliation of
                // an unclocked remote task: refuse to publish `runtime_us = 0`
                // without a `ZERO_RT_HIST` entry so no zero-runtime episode can
                // vanish on later `0 -> positive` restoration (A20-1 / B20-01).
                RT_BW_CFG
                    .seq
                    .store(s.wrapping_add(2), AtomicOrdering::Release);
                return Err(());
            }
            chosen
        } else {
            None
        };

        let (mono, budget) = sample_cfg_clock();
        let now_cfg_ns = rt_clock_now_ns(mono, budget);

        if close_handle != 0 && (close_handle & PI_FB_ZERO_RT_BIT) != 0 {
            let slot_idx = ((close_handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            let expected_id = close_handle & PI_FB_ID_MASK;
            if slot_idx < ZERO_RT_HIST_CAP && expected_id != 0 {
                let slot = &ZERO_RT_HIST[slot_idx];
                if slot.id.load(AtomicOrdering::Relaxed) == expected_id
                    && !slot.ended.load(AtomicOrdering::Relaxed)
                {
                    slot.ended_ns.store(now_cfg_ns, AtomicOrdering::Relaxed);
                    slot.ended.store(true, AtomicOrdering::Relaxed);
                }
            }
        }

        let new_handle = if let Some(slot_idx) = chosen_slot {
            let cur = NEXT_ZERO_RT_ID.load(AtomicOrdering::Relaxed);
            let next = cur.wrapping_add(1) & PI_FB_ID_MASK;
            NEXT_ZERO_RT_ID.store(if next == 0 { 1 } else { next }, AtomicOrdering::Relaxed);
            let id = if cur == 0 { 1 } else { cur & PI_FB_ID_MASK };
            let slot = &ZERO_RT_HIST[slot_idx];
            slot.id.store(id, AtomicOrdering::Relaxed);
            slot.start_ns.store(now_cfg_ns, AtomicOrdering::Relaxed);
            slot.ended.store(false, AtomicOrdering::Relaxed);
            slot.ended_ns.store(0, AtomicOrdering::Relaxed);
            ZERO_RT_HIST_NONEMPTY.store(true, AtomicOrdering::Release);
            encode_zero_rt_handle(slot_idx, id)
        } else {
            0
        };

        let snap = make_snap(now_cfg_ns, new_handle);
        RT_BW_CFG
            .period_us
            .store(snap.period_us, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .runtime_us
            .store(snap.runtime_us, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch
            .store(snap.cfg_epoch, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch_since_ns
            .store(snap.cfg_epoch_since_ns, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .zero_rt_handle
            .store(snap.zero_rt_handle, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .pending_raise_since_ns
            .store(snap.pending_raise_since_ns, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
        Ok((now_cfg_ns, new_handle))
    })
}

#[cfg(any(test, feature = "host_harness"))]
fn reset_rt_cfg_and_zero_rt_history_locked(new_epoch: u64) {
    without_irqs(|| {
        let s = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::SeqCst);
        for slot in &ZERO_RT_HIST {
            slot.id.store(0, AtomicOrdering::Relaxed);
            slot.start_ns.store(0, AtomicOrdering::Relaxed);
            slot.ended.store(false, AtomicOrdering::Relaxed);
            slot.ended_ns.store(0, AtomicOrdering::Relaxed);
            slot.refs.store(0, AtomicOrdering::Relaxed);
        }
        ZERO_RT_HIST_NONEMPTY.store(false, AtomicOrdering::Release);
        ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS.store(0, AtomicOrdering::Release);
        RT_BW_CFG
            .period_us
            .store(DEFAULT_RT_PERIOD_US, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .runtime_us
            .store(DEFAULT_RT_RUNTIME_US, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch
            .store(new_epoch, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .cfg_epoch_since_ns
            .store(0, AtomicOrdering::Relaxed);
        RT_BW_CFG.zero_rt_handle.store(0, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .pending_raise_since_ns
            .store(0, AtomicOrdering::Relaxed);
        RT_BW_CFG
            .seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    });
}

/// Capacity of each CPU's refcount-pinned RT throttle episode history table.
/// Unreferenced (`refs == 0`) slots are recycled FIFO while any slot pinned by
/// an unsettled task (`refs > 0`) is never evicted (A16-2 / B16-02 / C16-M3).
const RT_THROTTLE_HIST_CAP: usize = 16;

/// Per-CPU RT throttle episode record protected by `RtBandwidthWindow::hist_seq`.
///
/// Tracks each finite throttle episode (and any continuous extension into zero
/// runtime via `orig_until_ns = u64::MAX`) by unique monotonic `id` so:
/// - Natural period expiry preserves `ended_early == false` (`orig_until_ns`).
/// - Continuous `finite -> zero` transitions extend `orig_until_ns` to `u64::MAX`
///   in place so deferred settlement across `5 -> 0 -> 5` never truncates at the
///   obsolete finite deadline (A16-4 / B16-03 / C16-M2).
/// - Config-driven early unthrottling stamps `ended_early = true, ended_early_ns`
///   write-once without being clobbered by subsequent runtime increases or
///   unrelated CPUs (A15-2..A15-5 / B15-01..B15-03 / C15-M1..M2).
/// - `refs > 0` pins the slot against eviction until all unsettled tasks drop
///   or settle the handle (A16-2 / B16-02 / C16-M3).
struct RtThrottleHistSlot {
    id: AtomicU64,
    cfg_epoch: AtomicU64,
    orig_until_ns: AtomicU64,
    ended_early: AtomicBool,
    ended_early_ns: AtomicU64,
    refs: AtomicU32,
}

impl RtThrottleHistSlot {
    const fn new() -> Self {
        Self {
            id: AtomicU64::new(0),
            cfg_epoch: AtomicU64::new(0),
            orig_until_ns: AtomicU64::new(0),
            ended_early: AtomicBool::new(false),
            ended_early_ns: AtomicU64::new(0),
            refs: AtomicU32::new(0),
        }
    }
}

/// Per-CPU RT bandwidth window state protected by a strict leaf IRQ-masked
/// spinlock (`inner`), with lock-free atomic mirrors (`published_throttled_until_ns`,
/// `published_throttle_handle`, `published_consumed_ns`, `throttle_hist`,
/// `reset_pending`) so selection, steal, replenishment-due probes, PI-fallback
/// resolution, and NO_HZ idle planning read a single consistent source of truth
/// without locking.
struct RtBandwidthInner {
    period_start_ns: u64,
    period_end_ns: u64,
    consumed_ns: u64,
    throttled_until_ns: u64,
    /// Last `RT_BW_CFG.cfg_epoch` applied to this CPU window so each
    /// configuration reset happens strictly once before accepting new-epoch
    /// charges and a delayed configuration loop never erases charges/throttles
    /// already established under the new epoch (A11-4 / B11-03).
    cfg_epoch: u64,
    /// Encoded handle of the currently active finite throttle episode on this
    /// CPU (`0` when RT is eligible).
    active_throttle_handle: u64,
    /// Next non-zero 48-bit throttle episode ID to allocate on this CPU.
    next_throttle_id: u64,
}

impl RtBandwidthInner {
    const fn new() -> Self {
        Self {
            period_start_ns: 0,
            period_end_ns: 0,
            consumed_ns: 0,
            throttled_until_ns: 0,
            cfg_epoch: 0,
            active_throttle_handle: 0,
            next_throttle_id: 1,
        }
    }

    fn alloc_throttle_id(&mut self) -> u64 {
        let id = self.next_throttle_id & PI_FB_ID_MASK;
        let next = id.wrapping_add(1) & PI_FB_ID_MASK;
        self.next_throttle_id = if next == 0 { 1 } else { next };
        if id == 0 {
            1
        } else {
            id
        }
    }

    fn clear_for_epoch(&mut self, epoch: u64) {
        self.period_start_ns = 0;
        self.period_end_ns = 0;
        self.consumed_ns = 0;
        self.throttled_until_ns = 0;
        self.cfg_epoch = epoch;
        self.active_throttle_handle = 0;
    }

    fn start_period(&mut self, start_ns: u64, end_ns: u64) {
        self.period_start_ns = start_ns;
        self.period_end_ns = end_ns;
        self.consumed_ns = 0;
        self.throttled_until_ns = 0;
        self.active_throttle_handle = 0;
    }

    /// Advance an established period boundary preserving period alignment.
    /// Returns the start timestamp (`new_end - period_ns`) of the window
    /// containing `now_ns`.
    fn advance_aligned_period(&mut self, now_ns: u64, period_ns: u64) -> u64 {
        let elapsed_past = now_ns.saturating_sub(self.period_end_ns);
        let periods_advanced = (elapsed_past / period_ns).saturating_add(1);
        let new_end = self
            .period_end_ns
            .saturating_add(periods_advanced.saturating_mul(period_ns));
        let new_start = new_end.saturating_sub(period_ns);
        self.period_start_ns = new_start;
        self.period_end_ns = new_end;
        self.consumed_ns = 0;
        self.throttled_until_ns = 0;
        self.active_throttle_handle = 0;
        new_start
    }
}

/// Process-context lock serializing `sched_rt_period_us` and
/// `sched_rt_runtime_us` configuration updates and per-CPU window invalidation
/// (strict lock order: `SYSCTL_RT_CFG_LOCK` -> `RT_BW_WINDOWS[cpu].inner`;
/// never acquired from IRQ context — A10-MAJOR-04 / A10-MAJOR-05 / B10-07 / C10-M4).
static SYSCTL_RT_CFG_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[repr(align(64))]
struct RtBandwidthWindow {
    inner: spin::Mutex<RtBandwidthInner>,
    /// Seqlock guarding `(published_throttled_until_ns, published_throttle_handle,
    /// published_consumed_ns, throttle_hist)`. Always written strictly under
    /// `without_irqs` + `inner.lock()` so same-CPU IRQ readers can never deadlock.
    hist_seq: AtomicU64,
    published_throttled_until_ns: AtomicU64,
    published_throttle_handle: AtomicU64,
    published_consumed_ns: AtomicU64,
    throttle_hist: [RtThrottleHistSlot; RT_THROTTLE_HIST_CAP],
    reset_pending: AtomicBool,
    /// Explicit eligibility-restored flag set when RT runtime transitions from
    /// throttled or zero-runtime to eligible (`< 0` or positive), so
    /// `rt_bandwidth_replenish_due` / `rt_bandwidth_poll_replenish` still fire
    /// `RtReplenishOnExit` even though the finite deadline was cleared
    /// (A10-MAJOR-05).
    unthrottle_notify_pending: AtomicBool,
}

impl RtBandwidthWindow {
    const fn new() -> Self {
        Self {
            inner: spin::Mutex::new(RtBandwidthInner::new()),
            hist_seq: AtomicU64::new(0),
            published_throttled_until_ns: AtomicU64::new(0),
            published_throttle_handle: AtomicU64::new(0),
            published_consumed_ns: AtomicU64::new(0),
            throttle_hist: [const { RtThrottleHistSlot::new() }; RT_THROTTLE_HIST_CAP],
            reset_pending: AtomicBool::new(false),
            unthrottle_notify_pending: AtomicBool::new(false),
        }
    }

    /// Publish `(until_ns, handle, consumed_ns)` without marking any prior
    /// episode ended early (used for natural period expiry and continuing an
    /// existing episode). Caller holds `inner.lock()` under `without_irqs`.
    #[inline]
    fn publish_live_throttle_locked(&self, until_ns: u64, handle: u64, consumed_ns: u64) {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::Release);
        self.published_throttled_until_ns
            .store(until_ns, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(handle, AtomicOrdering::Relaxed);
        self.published_consumed_ns
            .store(consumed_ns, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    }

    /// Allocate an unreferenced (`refs == 0`) slot, record a brand-new finite
    /// throttle episode `(id, cfg_epoch, orig_until_ns)`, and publish
    /// `(published_until_ns, handle, consumed_ns)`. Returns the encoded handle.
    /// Caller holds `inner.lock()` under `without_irqs`.
    #[inline]
    fn record_new_throttle_locked(
        &self,
        cpu: usize,
        id: u64,
        cfg_epoch: u64,
        orig_until_ns: u64,
        published_until_ns: u64,
        consumed_ns: u64,
    ) -> u64 {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        // Dekker barrier: pairs with `try_pin_pi_fallback_handle`'s `SeqCst`
        // increment on `slot.refs` before checking `hist_seq`.
        core::sync::atomic::fence(AtomicOrdering::SeqCst);

        let mut chosen: Option<usize> = None;
        let mut oldest_id = u64::MAX;
        for (idx, slot) in self.throttle_hist.iter().enumerate() {
            if slot.refs.load(AtomicOrdering::Acquire) != 0 {
                continue;
            }
            let sid = slot.id.load(AtomicOrdering::Relaxed);
            if sid == 0 {
                chosen = Some(idx);
                break;
            }
            if sid < oldest_id {
                oldest_id = sid;
                chosen = Some(idx);
            }
        }
        let Some(slot_idx) = chosen else {
            // Every slot is actively pinned (`refs > 0`): never overwrite a
            // live pinned episode; still publish the live throttle mirror with
            // handle `0` so selection/NO_HZ stays accurate (B17-06).
            self.published_throttled_until_ns
                .store(published_until_ns, AtomicOrdering::Release);
            self.published_throttle_handle
                .store(0, AtomicOrdering::Relaxed);
            self.published_consumed_ns
                .store(consumed_ns, AtomicOrdering::Relaxed);
            self.hist_seq
                .store(s.wrapping_add(2), AtomicOrdering::Release);
            return 0;
        };
        let handle = encode_cpu_throttle_handle(cpu, slot_idx, id);
        let slot = &self.throttle_hist[slot_idx];
        slot.id.store(id, AtomicOrdering::Relaxed);
        slot.cfg_epoch.store(cfg_epoch, AtomicOrdering::Relaxed);
        slot.orig_until_ns
            .store(orig_until_ns, AtomicOrdering::Relaxed);
        slot.ended_early.store(false, AtomicOrdering::Relaxed);
        slot.ended_early_ns.store(0, AtomicOrdering::Relaxed);
        self.published_throttled_until_ns
            .store(published_until_ns, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(handle, AtomicOrdering::Relaxed);
        self.published_consumed_ns
            .store(consumed_ns, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
        handle
    }

    /// Extend an active finite throttle episode continuously into zero runtime
    /// (`orig_until_ns = u64::MAX`, `cfg_epoch = new_epoch`) without clearing
    /// `ended_early`, while clearing the live finite mirror (no bogus NO_HZ
    /// timer — A8-MAJOR-07 / A16-4 / B16-03 / C16-M2). Caller holds
    /// `inner.lock()` under `without_irqs`.
    #[inline]
    fn extend_throttle_to_zero_rt_locked(&self, handle: u64, new_epoch: u64) {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::Release);
        if handle != 0 && (handle & PI_FB_ZERO_RT_BIT) == 0 {
            let slot_idx = ((handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            let expected_id = handle & PI_FB_ID_MASK;
            if slot_idx < RT_THROTTLE_HIST_CAP {
                let slot = &self.throttle_hist[slot_idx];
                if slot.id.load(AtomicOrdering::Relaxed) == expected_id
                    && !slot.ended_early.load(AtomicOrdering::Relaxed)
                {
                    slot.orig_until_ns.store(u64::MAX, AtomicOrdering::Relaxed);
                    slot.cfg_epoch.store(new_epoch, AtomicOrdering::Relaxed);
                }
            }
        }
        self.published_throttled_until_ns
            .store(0, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(0, AtomicOrdering::Relaxed);
        self.published_consumed_ns.store(0, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    }

    /// Mark a single active episode `handle` as ended early at `ended_early_ns`
    /// (write-once so later runtime increases never overwrite an earlier
    /// unthrottle timestamp) and clear the live throttle mirror. Caller holds
    /// `inner.lock()` under `without_irqs`.
    #[inline]
    fn mark_throttle_ended_early_and_clear_live_locked(
        &self,
        handle: u64,
        ended_early_ns: u64,
        consumed_ns: u64,
    ) {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::Release);
        if handle != 0 && (handle & PI_FB_ZERO_RT_BIT) == 0 {
            let slot_idx = ((handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            let expected_id = handle & PI_FB_ID_MASK;
            if slot_idx < RT_THROTTLE_HIST_CAP {
                let slot = &self.throttle_hist[slot_idx];
                if slot.id.load(AtomicOrdering::Relaxed) == expected_id
                    && !slot.ended_early.load(AtomicOrdering::Relaxed)
                {
                    slot.ended_early_ns
                        .store(ended_early_ns, AtomicOrdering::Relaxed);
                    slot.ended_early.store(true, AtomicOrdering::Relaxed);
                }
            }
        }
        self.published_throttled_until_ns
            .store(0, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(0, AtomicOrdering::Relaxed);
        self.published_consumed_ns
            .store(consumed_ns, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    }

    /// Mark every not-yet-ended episode from an older `cfg_epoch` as ended
    /// early at `ended_early_ns` (write-once) and clear the live mirror.
    /// Ensures chained transitions like `5 ms -> 0 -> 5 ms` or `5 ms -> -1`
    /// cap every still-open older episode at the exact eligibility-restoration
    /// instant while keeping naturally expired episodes (`orig_until <= ended_early_ns`)
    /// exact via `min(orig_until, ended_early_ns)`. Caller holds `inner.lock()`
    /// under `without_irqs`.
    #[inline]
    fn mark_epoch_throttles_ended_early_and_clear_live_locked(
        &self,
        new_epoch: u64,
        ended_early_ns: u64,
    ) {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::Release);
        for slot in &self.throttle_hist {
            if slot.id.load(AtomicOrdering::Relaxed) != 0
                && !slot.ended_early.load(AtomicOrdering::Relaxed)
                && rt_cfg_epoch_is_older(slot.cfg_epoch.load(AtomicOrdering::Relaxed), new_epoch)
            {
                slot.ended_early_ns
                    .store(ended_early_ns, AtomicOrdering::Relaxed);
                slot.ended_early.store(true, AtomicOrdering::Relaxed);
            }
        }
        self.published_throttled_until_ns
            .store(0, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(0, AtomicOrdering::Relaxed);
        self.published_consumed_ns.store(0, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    }

    #[cfg(any(test, feature = "host_harness"))]
    fn clear_history_locked(&self) {
        let s = self.hist_seq.load(AtomicOrdering::Acquire);
        self.hist_seq
            .store(s.wrapping_add(1), AtomicOrdering::Release);
        core::sync::atomic::fence(AtomicOrdering::SeqCst);
        for slot in &self.throttle_hist {
            slot.id.store(0, AtomicOrdering::Relaxed);
            slot.cfg_epoch.store(0, AtomicOrdering::Relaxed);
            slot.orig_until_ns.store(0, AtomicOrdering::Relaxed);
            slot.ended_early.store(false, AtomicOrdering::Relaxed);
            slot.ended_early_ns.store(0, AtomicOrdering::Relaxed);
            slot.refs.store(0, AtomicOrdering::Relaxed);
        }
        self.published_throttled_until_ns
            .store(0, AtomicOrdering::Release);
        self.published_throttle_handle
            .store(0, AtomicOrdering::Relaxed);
        self.published_consumed_ns.store(0, AtomicOrdering::Relaxed);
        self.hist_seq
            .store(s.wrapping_add(2), AtomicOrdering::Release);
    }
}

/// Lock-free Dekker-synchronized pin of a PI-fallback episode handle (`refs += 1`).
/// Returns `true` iff the slot still holds `handle`'s exact episode ID after
/// `refs` is incremented (so no writer can recycle the slot until
/// [`release_pi_fallback_handle`] is called — A16-2 / B16-02 / C16-M3).
#[inline]
fn try_pin_pi_fallback_handle(handle: u64) -> bool {
    if handle == 0 {
        return true;
    }
    let expected_id = handle & PI_FB_ID_MASK;
    if expected_id == 0 {
        return false;
    }
    let slot_idx = ((handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
    if (handle & PI_FB_ZERO_RT_BIT) != 0 {
        if slot_idx >= ZERO_RT_HIST_CAP {
            return false;
        }
        let slot = &ZERO_RT_HIST[slot_idx];
        let _ = slot
            .refs
            .fetch_update(AtomicOrdering::SeqCst, AtomicOrdering::SeqCst, |v| {
                Some(v.saturating_add(1))
            });
        let seen_id = loop {
            let s1 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let id = slot.id.load(AtomicOrdering::Relaxed);
            core::sync::atomic::fence(AtomicOrdering::Acquire);
            let s2 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
            if s1 == s2 {
                break id;
            }
            core::hint::spin_loop();
        };
        if seen_id == expected_id {
            return true;
        }
        let _ = slot
            .refs
            .fetch_update(AtomicOrdering::Release, AtomicOrdering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
        false
    } else {
        let cpu = ((handle >> PI_FB_CPU_SHIFT) & PI_FB_CPU_MASK) as usize;
        if cpu >= cpu_local::MAX_CPUS || slot_idx >= RT_THROTTLE_HIST_CAP {
            return false;
        }
        let window = &RT_BW_WINDOWS[cpu];
        let slot = &window.throttle_hist[slot_idx];
        let _ = slot
            .refs
            .fetch_update(AtomicOrdering::SeqCst, AtomicOrdering::SeqCst, |v| {
                Some(v.saturating_add(1))
            });
        let seen_id = loop {
            let s1 = window.hist_seq.load(AtomicOrdering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let id = slot.id.load(AtomicOrdering::Relaxed);
            core::sync::atomic::fence(AtomicOrdering::Acquire);
            let s2 = window.hist_seq.load(AtomicOrdering::Acquire);
            if s1 == s2 {
                break id;
            }
            core::hint::spin_loop();
        };
        if seen_id == expected_id {
            return true;
        }
        let _ = slot
            .refs
            .fetch_update(AtomicOrdering::Release, AtomicOrdering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
        false
    }
}

/// Release a previously pinned PI-fallback episode handle (`refs -= 1`).
/// Called on fallback clear, `disarm_task_exec_on_switch_out`, `ExecAcctExt::reset`,
/// and `ExecAcctSlot::drop` so pinned slots never leak.
#[inline]
pub(crate) fn release_pi_fallback_handle(handle: u64) {
    if handle == 0 {
        return;
    }
    let expected_id = handle & PI_FB_ID_MASK;
    if expected_id == 0 {
        return;
    }
    let slot_idx = ((handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
    if (handle & PI_FB_ZERO_RT_BIT) != 0 {
        if slot_idx < ZERO_RT_HIST_CAP {
            let slot = &ZERO_RT_HIST[slot_idx];
            if slot.id.load(AtomicOrdering::Acquire) == expected_id {
                let _ =
                    slot.refs
                        .fetch_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |v| {
                            Some(v.saturating_sub(1))
                        });
            }
        }
    } else {
        let cpu = ((handle >> PI_FB_CPU_SHIFT) & PI_FB_CPU_MASK) as usize;
        if cpu < cpu_local::MAX_CPUS && slot_idx < RT_THROTTLE_HIST_CAP {
            let slot = &RT_BW_WINDOWS[cpu].throttle_hist[slot_idx];
            if slot.id.load(AtomicOrdering::Acquire) == expected_id {
                let _ =
                    slot.refs
                        .fetch_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |v| {
                            Some(v.saturating_sub(1))
                        });
            }
        }
    }
}

/// Clear `proc`'s PI-fallback state and release any pinned episode handle.
#[inline]
pub(crate) fn clear_pi_fallback_exec_state(proc: &mut crate::process::Process) {
    let old_handle = {
        let ext = proc.exec_ext_mut();
        ext.exec_pi_fallback_until_ns = 0;
        core::mem::take(&mut ext.exec_pi_fallback_rt_epoch)
    };
    release_pi_fallback_handle(old_handle);
}

/// Lock-free coherent read of `(published_throttled_until_ns,
/// published_throttle_handle, published_consumed_ns)` for `cpu`.
#[inline]
fn rt_bandwidth_live_throttle(cpu: usize) -> (u64, u64, u64) {
    if cpu >= cpu_local::MAX_CPUS {
        return (0, 0, 0);
    }
    let window = &RT_BW_WINDOWS[cpu];
    loop {
        let s1 = window.hist_seq.load(AtomicOrdering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let until = window
            .published_throttled_until_ns
            .load(AtomicOrdering::Relaxed);
        let handle = window
            .published_throttle_handle
            .load(AtomicOrdering::Relaxed);
        let consumed = window.published_consumed_ns.load(AtomicOrdering::Relaxed);
        core::sync::atomic::fence(AtomicOrdering::Acquire);
        let s2 = window.hist_seq.load(AtomicOrdering::Acquire);
        if s1 == s2 {
            return (until, handle, consumed);
        }
        core::hint::spin_loop();
    }
}

/// Lock-free resolution of the effective PI-fallback boundary (`until_ns`) for
/// a previously latched `(prev_until, prev_handle)` on `cpu_id` under `cfg`
/// (A15-2..A15-5 / B15-01..B15-03 / C15-M1..M2 / A16-1..A16-5 / B16-01..B16-04 /
/// A17-3 / A17-4).
///
/// Crucially, an episode that ALREADY ended early (or ended at its natural
/// finite deadline before a later zero-runtime epoch began) resolves to its
/// own true end timestamp even when `cfg.runtime_us == 0` right now — letting
/// the interval union combine that prefix with any later disjoint zero-runtime
/// episode from `ZERO_RT_HIST` without erasing the intervening RT window (A17-4).
#[inline]
fn resolve_pi_fallback_until(
    cpu_id: usize,
    prev_until: u64,
    prev_handle: u64,
    cfg: &RtCfgSnapshot,
) -> u64 {
    resolve_pi_fallback_until_with_zero_slot(cpu_id, prev_until, prev_handle, cfg, None)
}

#[inline]
fn resolve_pi_fallback_until_with_zero_slot(
    cpu_id: usize,
    prev_until: u64,
    prev_handle: u64,
    cfg: &RtCfgSnapshot,
    coherent_zero_slot: Option<(u64, bool, u64)>,
) -> u64 {
    if prev_until == 0 {
        return 0;
    }
    if prev_handle != 0 {
        let expected_id = prev_handle & PI_FB_ID_MASK;
        let slot_idx = ((prev_handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
        if (prev_handle & PI_FB_ZERO_RT_BIT) != 0 {
            if slot_idx >= ZERO_RT_HIST_CAP || expected_id == 0 {
                return 0;
            }
            let (slot_id, ended, ended_ns) = if let Some(snap) = coherent_zero_slot {
                snap
            } else {
                let slot = &ZERO_RT_HIST[slot_idx];
                loop {
                    let s1 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                    if (s1 & 1) != 0 {
                        core::hint::spin_loop();
                        continue;
                    }
                    let id = slot.id.load(AtomicOrdering::Relaxed);
                    let e = slot.ended.load(AtomicOrdering::Relaxed);
                    let e_ns = slot.ended_ns.load(AtomicOrdering::Relaxed);
                    core::sync::atomic::fence(AtomicOrdering::Acquire);
                    let s2 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                    if s1 == s2 {
                        break (id, e, e_ns);
                    }
                    core::hint::spin_loop();
                }
            };
            if slot_id != expected_id {
                return 0;
            }
            if ended {
                return if ended_ns != 0 {
                    prev_until.min(ended_ns)
                } else {
                    0
                };
            }
            if cfg.runtime_us == 0 {
                return u64::MAX;
            }
            return cfg.cfg_epoch_since_ns;
        }
        let handle_cpu = ((prev_handle >> PI_FB_CPU_SHIFT) & PI_FB_CPU_MASK) as usize;
        let target_cpu = if handle_cpu < cpu_local::MAX_CPUS {
            handle_cpu
        } else {
            cpu_id
        };
        if target_cpu >= cpu_local::MAX_CPUS || slot_idx >= RT_THROTTLE_HIST_CAP || expected_id == 0
        {
            return 0;
        }
        let window = &RT_BW_WINDOWS[target_cpu];
        let slot = &window.throttle_hist[slot_idx];
        let (
            slot_id,
            slot_epoch,
            slot_orig_until,
            ended_early,
            ended_early_ns,
            live_handle,
            live_consumed,
        ) = loop {
            let s1 = window.hist_seq.load(AtomicOrdering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let id = slot.id.load(AtomicOrdering::Relaxed);
            let ep = slot.cfg_epoch.load(AtomicOrdering::Relaxed);
            let orig = slot.orig_until_ns.load(AtomicOrdering::Relaxed);
            let ee = slot.ended_early.load(AtomicOrdering::Relaxed);
            let ee_ns = slot.ended_early_ns.load(AtomicOrdering::Relaxed);
            let lh = window
                .published_throttle_handle
                .load(AtomicOrdering::Relaxed);
            let lc = window.published_consumed_ns.load(AtomicOrdering::Relaxed);
            core::sync::atomic::fence(AtomicOrdering::Acquire);
            let s2 = window.hist_seq.load(AtomicOrdering::Acquire);
            if s1 == s2 {
                break (id, ep, orig, ee, ee_ns, lh, lc);
            }
            core::hint::spin_loop();
        };
        if slot_id != expected_id {
            return 0;
        }
        // `base_until` incorporates any continuous `finite -> zero` extension
        // (`slot_orig_until == u64::MAX` — A16-4 / B16-03 / C16-M2).
        let base_until = slot_orig_until.max(prev_until);
        // Check `ended_early` BEFORE `cfg.runtime_us == 0` so a previously
        // early-terminated episode followed by a later zero-runtime activation
        // preserves the intervening eligible RT window (A17-4).
        if ended_early {
            return if ended_early_ns != 0 {
                base_until.min(ended_early_ns)
            } else {
                0
            };
        }
        if cfg.runtime_us == 0 {
            // Continuous extension when zero-runtime began at or before
            // `base_until` (or unclocked / already extended to `u64::MAX`);
            // if zero-runtime began strictly AFTER `base_until`, keep
            // `base_until` here so `ZERO_RT_HIST` adds the disjoint later
            // zero-runtime interval without erasing `(base_until, zero_rt_start)`!
            if base_until == u64::MAX
                || cfg.cfg_epoch_since_ns == 0
                || cfg.cfg_epoch_since_ns <= base_until
            {
                return u64::MAX;
            }
            return prev_until;
        }
        if rt_cfg_epoch_is_older(slot_epoch, cfg.cfg_epoch) {
            return if cfg.cfg_epoch_since_ns != 0 {
                base_until.min(cfg.cfg_epoch_since_ns)
            } else {
                0
            };
        }
        // In-flight positive runtime increase (`old_runtime_us > 0 && runtime_us >
        // old_runtime_us`) BEFORE the per-CPU window loop reaches `target_cpu`:
        // if this episode is live and `live_consumed < new_runtime_ns`, this CPU
        // IS being unthrottled at `cfg.pending_raise_since_ns` (A16-1 / B16-01 / C16-M1).
        if cfg.pending_raise_since_ns != 0
            && live_handle == prev_handle
            && cfg.runtime_us > 0
            && live_consumed < (cfg.runtime_us as u64).saturating_mul(1_000)
        {
            return base_until.min(cfg.pending_raise_since_ns);
        }
        return prev_until;
    }
    if cfg.runtime_us == 0 {
        return u64::MAX;
    }
    if prev_until == u64::MAX {
        return cfg.cfg_epoch_since_ns;
    }
    if cfg.runtime_us < 0 {
        if cfg.cfg_epoch_since_ns != 0 {
            prev_until.min(cfg.cfg_epoch_since_ns)
        } else {
            0
        }
    } else {
        prev_until
    }
}

static RT_BW_WINDOWS: [RtBandwidthWindow; cpu_local::MAX_CPUS] =
    [const { RtBandwidthWindow::new() }; cpu_local::MAX_CPUS];

/// Select the high-resolution monotonic timestamp for RT bandwidth accounting
/// and replenishment when available, falling back to `fallback_budget_ns` only
/// on early boot or synthetic harnesses where `now_mono_ns == 0`.
#[inline]
pub const fn rt_clock_now_ns(now_mono_ns: u64, fallback_budget_ns: u64) -> u64 {
    if now_mono_ns != 0 {
        now_mono_ns
    } else {
        fallback_budget_ns
    }
}

#[inline]
pub fn get_rt_period_us() -> u64 {
    read_rt_cfg_snapshot().period_us
}

#[inline]
pub fn get_rt_runtime_us() -> i64 {
    read_rt_cfg_snapshot().runtime_us
}

pub fn set_rt_period_us(period_us: u64) -> Result<(), ()> {
    if period_us == 0 || period_us > MAX_RT_PERIOD_US {
        return Err(());
    }
    let _cfg_guard = SYSCTL_RT_CFG_LOCK.lock();
    let mut snap = read_rt_cfg_snapshot();
    if snap.runtime_us >= 0 && (snap.runtime_us as u64) > period_us {
        return Err(());
    }
    snap.period_us = period_us;
    write_rt_cfg_locked(snap);
    Ok(())
}

#[inline]
fn sample_rt_cfg_clock() -> (u64, u64) {
    (
        crate::time::monotonic_ns(),
        crate::time::get_ticks().saturating_mul(1_000_000),
    )
}

#[cfg(test)]
#[inline]
fn sample_rt_cfg_now_ns() -> u64 {
    let (mono, budget) = sample_rt_cfg_clock();
    rt_clock_now_ns(mono, budget)
}

pub fn set_rt_runtime_us(runtime_us: i64) -> Result<(), ()> {
    set_rt_runtime_us_inner(runtime_us, sample_rt_cfg_clock, || {})
}

#[cfg(test)]
pub fn set_rt_runtime_us_with_hook(
    runtime_us: i64,
    on_after_cfg_publish_before_windows: impl FnOnce(),
) -> Result<(), ()> {
    set_rt_runtime_us_inner(
        runtime_us,
        sample_rt_cfg_clock,
        on_after_cfg_publish_before_windows,
    )
}

#[cfg(test)]
pub fn set_rt_runtime_us_at_with_hook(
    runtime_us: i64,
    cfg_now_ns: u64,
    on_after_cfg_publish_before_windows: impl FnOnce(),
) -> Result<(), ()> {
    set_rt_runtime_us_inner(
        runtime_us,
        || (cfg_now_ns, cfg_now_ns),
        on_after_cfg_publish_before_windows,
    )
}

fn set_rt_runtime_us_inner(
    runtime_us: i64,
    mut sample_cfg_clock: impl FnMut() -> (u64, u64),
    on_after_cfg_publish_before_windows: impl FnOnce(),
) -> Result<(), ()> {
    let (kick_mask, publish_failed) = {
        let _cfg_guard = SYSCTL_RT_CFG_LOCK.lock();
        let old = read_rt_cfg_snapshot();
        let period_us = old.period_us;
        let old_runtime_us = old.runtime_us;
        if runtime_us < -1 || (runtime_us >= 0 && (runtime_us as u64) > period_us) {
            return Err(());
        }
        // Idempotent write (e.g. repeated `0 -> 0` or `-1 -> -1`): preserve
        // existing episode identity, epoch, and pending notifications without
        // allocating redundant history entries (A11-7 / A16-2 / B16-02 / C16-M3).
        if runtime_us == old_runtime_us {
            return Ok(());
        }
        let mut mask = 0u64;
        // Before recycling any occupied `ZERO_RT_HIST` slot whose `ended_ns`
        // exceeds our reconciled watermark, synchronously settle every live
        // `on_cpu` PI-boosted Fair/Idle task in `PROCESS_TABLE` so no
        // intervening zero-runtime episode can be evicted before settlement
        // (A18-2 / B18-03).
        if runtime_us == 0 && zero_rt_hist_needs_reconcile_before_recycle() {
            let (pre_mono, pre_budget) = sample_cfg_clock();
            let pre_rt_ns = rt_clock_now_ns(pre_mono, pre_budget);
            let (r_mask, all_reconciled) =
                reconcile_active_pi_tasks_before_zero_rt_recycle(pre_mono, pre_budget);
            mask |= r_mask;
            if all_reconciled && pre_rt_ns != 0 {
                let _ = ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS.fetch_update(
                    AtomicOrdering::AcqRel,
                    AtomicOrdering::Acquire,
                    |cur| Some(cur.max(pre_rt_ns)),
                );
            }
        }
        let resets_windows = runtime_us <= 0 || old_runtime_us <= 0;
        let is_pos_raise = old_runtime_us > 0 && runtime_us > old_runtime_us;
        let restores_eligibility =
            runtime_us < 0 || (old_runtime_us == 0 && runtime_us > 0) || is_pos_raise;
        let new_epoch = if resets_windows {
            old.cfg_epoch.wrapping_add(1)
        } else {
            old.cfg_epoch
        };
        let mut failed = false;
        let (since_ns, new_zero_rt_handle) = if resets_windows || restores_eligibility {
            let close_h = if old_runtime_us == 0 {
                old.zero_rt_handle
            } else {
                0
            };
            // Sample clock, update `ZERO_RT_HIST`, and publish `RT_BW_CFG`
            // atomically inside ONE `RT_BW_CFG.seq` odd-to-even transaction
            // under `without_irqs` so no CPU can settle against the old config
            // past `now_cfg_ns` or see a torn history/config state
            // (A18-4 / A19-1 / B19-01 / A20-1 / B20-01).
            match publish_rt_cfg_and_zero_rt_locked(
                close_h,
                runtime_us == 0,
                sample_cfg_clock,
                |now_cfg_ns, zh| RtCfgSnapshot {
                    period_us,
                    runtime_us,
                    cfg_epoch: new_epoch,
                    cfg_epoch_since_ns: if resets_windows {
                        now_cfg_ns
                    } else {
                        old.cfg_epoch_since_ns
                    },
                    zero_rt_handle: zh,
                    pending_raise_since_ns: if is_pos_raise { now_cfg_ns } else { 0 },
                },
            ) {
                Ok(pair) => pair,
                Err(()) => {
                    failed = true;
                    (0, 0)
                }
            }
        } else {
            write_rt_cfg_locked(RtCfgSnapshot {
                period_us,
                runtime_us,
                cfg_epoch: new_epoch,
                cfg_epoch_since_ns: old.cfg_epoch_since_ns,
                zero_rt_handle: 0,
                pending_raise_since_ns: 0,
            });
            (0, 0)
        };
        if !failed {
            on_after_cfg_publish_before_windows();
        }
        if !failed && (resets_windows || restores_eligibility) {
            for (cpu, window) in RT_BW_WINDOWS.iter().enumerate() {
                let notify = without_irqs(|| {
                    let mut inner = window.inner.lock();
                    let was_throttled = inner.throttled_until_ns != 0 || old_runtime_us == 0;
                    if runtime_us < 0 {
                        if rt_cfg_epoch_is_older(inner.cfg_epoch, new_epoch) {
                            inner.clear_for_epoch(new_epoch);
                            window.mark_epoch_throttles_ended_early_and_clear_live_locked(
                                new_epoch, since_ns,
                            );
                            window.reset_pending.store(true, AtomicOrdering::Release);
                        }
                        if was_throttled {
                            window
                                .unthrottle_notify_pending
                                .store(true, AtomicOrdering::Release);
                            true
                        } else {
                            false
                        }
                    } else if runtime_us == 0 {
                        if rt_cfg_epoch_is_older(inner.cfg_epoch, new_epoch) {
                            let active_h = inner.active_throttle_handle;
                            let active_until = inner.throttled_until_ns;
                            inner.clear_for_epoch(new_epoch);
                            // If a finite throttle was still active on this CPU
                            // (`since_ns <= active_until`, including exact deadline
                            // equality — A17-5), extend that exact episode
                            // continuously to `u64::MAX` so deferred `5 -> 0 -> 5`
                            // settlement never truncates at the obsolete finite
                            // deadline (A16-4 / B16-03 / C16-M2 / A17-5).
                            if active_until != 0
                                && active_h != 0
                                && (since_ns == 0 || since_ns <= active_until)
                            {
                                window.extend_throttle_to_zero_rt_locked(active_h, new_epoch);
                            } else {
                                window.publish_live_throttle_locked(0, 0, 0);
                            }
                            window.reset_pending.store(true, AtomicOrdering::Release);
                        }
                        window
                            .unthrottle_notify_pending
                            .store(false, AtomicOrdering::Release);
                        false
                    } else if old_runtime_us == 0 {
                        // Transitioning `0 -> positive`: reset window ONLY if a
                        // concurrent `rt_bandwidth_account` has NOT already
                        // initialized `new_epoch` and charged execution (A11-4 / B11-03).
                        if rt_cfg_epoch_is_older(inner.cfg_epoch, new_epoch) {
                            inner.clear_for_epoch(new_epoch);
                            window.mark_epoch_throttles_ended_early_and_clear_live_locked(
                                new_epoch, since_ns,
                            );
                            window.reset_pending.store(true, AtomicOrdering::Release);
                        }
                        window
                            .unthrottle_notify_pending
                            .store(true, AtomicOrdering::Release);
                        true
                    } else if old_runtime_us < 0 {
                        // Transitioning `-1 -> positive`: invalidate any obsolete
                        // pre-unlimited window unless a concurrent accounter has
                        // already initialized `new_epoch` (A12-4).
                        if rt_cfg_epoch_is_older(inner.cfg_epoch, new_epoch) {
                            inner.clear_for_epoch(new_epoch);
                            window.mark_epoch_throttles_ended_early_and_clear_live_locked(
                                new_epoch, since_ns,
                            );
                            window.reset_pending.store(true, AtomicOrdering::Release);
                        }
                        false
                    } else {
                        let new_runtime_ns = (runtime_us as u64).saturating_mul(1_000);
                        if inner.throttled_until_ns != 0 && inner.consumed_ns < new_runtime_ns {
                            let old_h = inner.active_throttle_handle;
                            inner.throttled_until_ns = 0;
                            inner.active_throttle_handle = 0;
                            window.mark_throttle_ended_early_and_clear_live_locked(
                                old_h,
                                since_ns,
                                inner.consumed_ns,
                            );
                            window
                                .unthrottle_notify_pending
                                .store(true, AtomicOrdering::Release);
                            true
                        } else {
                            // If a concurrent crossing settlement during the
                            // publication window already lifted this CPU, keep
                            // its kick bit set (A16-1 / B16-01 / C16-M1).
                            window
                                .unthrottle_notify_pending
                                .load(AtomicOrdering::Acquire)
                        }
                    }
                });
                if notify && cpu < 64 {
                    mask |= 1u64 << cpu;
                }
            }
            if is_pos_raise {
                write_rt_cfg_locked(RtCfgSnapshot {
                    period_us,
                    runtime_us,
                    cfg_epoch: new_epoch,
                    cfg_epoch_since_ns: old.cfg_epoch_since_ns,
                    zero_rt_handle: new_zero_rt_handle,
                    pending_raise_since_ns: 0,
                });
            }
        }
        (mask, failed)
    };
    if kick_mask != 0 {
        crate::process::notify_cpuset_kick_cpus(kick_mask);
        let _ = crate::signal::kernel_kick_reschedule();
    }
    if publish_failed {
        return Err(());
    }
    Ok(())
}

#[inline(always)]
fn without_irqs<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        f()
    }
}

#[cfg(any(test, feature = "host_harness"))]
pub fn reset_rt_bandwidth_for_test() {
    let _cfg_guard = SYSCTL_RT_CFG_LOCK.lock();
    let old = read_rt_cfg_snapshot();
    let new_epoch = old.cfg_epoch.wrapping_add(1);
    reset_rt_cfg_and_zero_rt_history_locked(new_epoch);
    for window in &RT_BW_WINDOWS {
        without_irqs(|| {
            let mut inner = window.inner.lock();
            inner.clear_for_epoch(new_epoch);
            window.clear_history_locked();
            window.reset_pending.store(true, AtomicOrdering::Release);
            window
                .unthrottle_notify_pending
                .store(false, AtomicOrdering::Release);
        });
    }
}

/// Shared lock-free computation of `cpu`'s effective live RT throttle deadline,
/// capping `published_throttled_until_ns` at `cfg.pending_raise_since_ns` when
/// an in-flight positive runtime raise already puts `consumed < new_runtime_ns`
/// (`A17-2 / B17-02 / A18-6 / B18-05`).
#[inline]
fn rt_bandwidth_effective_live_until(cpu: usize, cfg: &RtCfgSnapshot) -> u64 {
    let (until, _handle, consumed) = rt_bandwidth_live_throttle(cpu);
    if until == 0 {
        return 0;
    }
    if cfg.runtime_us > 0
        && cfg.pending_raise_since_ns != 0
        && consumed < (cfg.runtime_us as u64).saturating_mul(1_000)
    {
        until.min(cfg.pending_raise_since_ns)
    } else {
        until
    }
}

/// Read-only accessor for the target CPU's active RT bandwidth replenishment
/// deadline (`Some(until_ns)` when throttled, `None` otherwise) for tickless
/// `NO_HZ_IDLE` deadline planning. Accounts for in-flight positive runtime
/// increases (`pending_raise_since_ns`) consistently with fallback resolution
/// (A17-2 / B17-02).
#[inline]
pub fn rt_bandwidth_throttled_until_ns(cpu: usize) -> Option<u64> {
    if cpu >= cpu_local::MAX_CPUS {
        return None;
    }
    let cfg = read_rt_cfg_snapshot();
    if cfg.runtime_us <= 0 {
        return None;
    }
    let window = &RT_BW_WINDOWS[cpu];
    if window.reset_pending.load(AtomicOrdering::Acquire) {
        return None;
    }
    let eff_until = rt_bandwidth_effective_live_until(cpu, &cfg);
    (eff_until != 0).then_some(eff_until)
}

/// Read-only check for whether `cpu` has a due RT replenishment transition
/// (including runtime re-enablement / unlimited transition / in-flight
/// positive runtime increase) that must publish a wakeup once the interrupted
/// task's crossing execution interval has been settled (A10-MAJOR-05 / A17-1).
#[inline]
pub fn rt_bandwidth_replenish_due(cpu: usize, now_ns: u64) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    let cfg = read_rt_cfg_snapshot();
    if cfg.runtime_us == 0 {
        return false;
    }
    let window = &RT_BW_WINDOWS[cpu];
    if window
        .unthrottle_notify_pending
        .load(AtomicOrdering::Acquire)
    {
        return true;
    }
    let eff_until = rt_bandwidth_effective_live_until(cpu, &cfg);
    if window.reset_pending.load(AtomicOrdering::Acquire) {
        return eff_until != 0;
    }
    eff_until != 0 && now_ns >= eff_until
}

/// Attribute RT execution from a remote CPU settling a task running on `cpu`
/// (e.g. remote `sched_setscheduler` / PI unboost / cgroup migration).
///
/// Uses the exact same period-aligned window accounting and immediate
/// `published_throttled_until_ns` publication as local charging under a strict
/// leaf IRQ-masked lock, so remote consumption preserves its exact period
/// identity and immediately exposes any resulting throttle deadline to
/// `rt_bandwidth_is_throttled`, `rt_bandwidth_throttled_until_ns`,
/// `rt_bandwidth_replenish_due`, and NO_HZ idle planning.
///
/// Returns `true` when this charge leaves `cpu` throttled.
#[inline]
pub fn rt_bandwidth_account_remote(cpu: usize, now_ns: u64, delta_ns: u64) -> bool {
    if delta_ns == 0 {
        return false;
    }
    rt_bandwidth_account(cpu, now_ns, SchedClass::RealTime, delta_ns)
}

/// Read the target CPU's RT throttle status strictly lock-free and read-only
/// without mutating window state or consuming replenishment wakeups
/// (A8-MAJOR-07 / A10-MAJOR-04 / B10-07 / C10-M4 / A17-2 / B17-02).
#[inline]
pub fn rt_bandwidth_is_throttled(cpu: usize, now_ns: u64) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    let cfg = read_rt_cfg_snapshot();
    if cfg.runtime_us < 0 {
        return false;
    }
    if cfg.runtime_us == 0 {
        return true;
    }
    let window = &RT_BW_WINDOWS[cpu];
    if window.reset_pending.load(AtomicOrdering::Acquire) {
        return false;
    }
    let eff_until = rt_bandwidth_effective_live_until(cpu, &cfg);
    eff_until > now_ns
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

/// Charge the class that ran, including inherited RT service.
///
/// Acquires only the per-CPU strict leaf lock under `without_interrupts`
/// (zero nested locks, zero allocations) and revalidates `SYSCTL_RT_RUNTIME_US`
/// / `SYSCTL_RT_PERIOD_US` INSIDE the window lock so a stale zero-runtime
/// observation can never erase a newly established throttle after RT runtime
/// is re-enabled (A10-MAJOR-04 / B10-07 / C10-M4).
#[inline]
pub fn rt_bandwidth_account(cpu: usize, now_ns: u64, class: SchedClass, delta_ns: u64) -> bool {
    rt_bandwidth_account_inner(cpu, now_ns, class, delta_ns, || {})
}

#[cfg(test)]
pub fn rt_bandwidth_account_with_hook(
    cpu: usize,
    now_ns: u64,
    class: SchedClass,
    delta_ns: u64,
    on_before_lock: impl FnOnce(),
) -> bool {
    rt_bandwidth_account_inner(cpu, now_ns, class, delta_ns, on_before_lock)
}

#[inline]
fn rt_bandwidth_account_inner(
    cpu: usize,
    now_ns: u64,
    class: SchedClass,
    delta_ns: u64,
    on_before_lock: impl FnOnce(),
) -> bool {
    if class != SchedClass::RealTime || cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    // Fast-path exit when RT throttling is disabled; capture `entry_epoch` so
    // an accounter that already completed its execution interval before an RT
    // reconfiguration epoch transition never charges stale pre-epoch execution
    // into the newly enabled epoch's budget (A13-2).
    let entry_snap = read_rt_cfg_snapshot();
    if entry_snap.runtime_us < 0 {
        return false;
    }
    let entry_epoch = entry_snap.cfg_epoch;
    on_before_lock();
    let window = &RT_BW_WINDOWS[cpu];
    without_irqs(|| {
        let mut inner = window.inner.lock();
        let cfg = read_rt_cfg_snapshot();
        let (period_us, runtime_us, cfg_epoch, cfg_epoch_since_ns) = (
            cfg.period_us,
            cfg.runtime_us,
            cfg.cfg_epoch,
            cfg.cfg_epoch_since_ns,
        );
        // Return BEFORE clearing the epoch when RT throttling is disabled so a
        // finite->unlimited transition never loses its prior `throttled_until_ns`
        // witness before the setter records `unthrottle_notify_pending` and
        // kicks this CPU (A12-3 / B12-02 / C12-M1).
        if runtime_us < 0 {
            return false;
        }
        if rt_cfg_epoch_is_older(inner.cfg_epoch, cfg_epoch) {
            let active_h = inner.active_throttle_handle;
            let active_until = inner.throttled_until_ns;
            inner.clear_for_epoch(cfg_epoch);
            if runtime_us == 0 {
                if active_until != 0
                    && active_h != 0
                    && (cfg_epoch_since_ns == 0 || cfg_epoch_since_ns <= active_until)
                {
                    window.extend_throttle_to_zero_rt_locked(active_h, cfg_epoch);
                } else {
                    window.publish_live_throttle_locked(0, 0, 0);
                }
            } else {
                window.mark_epoch_throttles_ended_early_and_clear_live_locked(
                    cfg_epoch,
                    cfg_epoch_since_ns,
                );
            }
            window.reset_pending.store(false, AtomicOrdering::Release);
        }
        if runtime_us == 0 {
            inner.throttled_until_ns = 0;
            return true;
        }
        // Exclude historical execution that ended before the active RT
        // configuration epoch existed (`entry_epoch < cfg_epoch` or
        // `now_ns <= cfg_epoch_since_ns`), and clip intervals that straddle
        // `cfg_epoch_since_ns` to `[cfg_epoch_since_ns, now_ns]` (A13-2).
        if rt_cfg_epoch_is_older(entry_epoch, cfg_epoch) {
            return inner.throttled_until_ns != 0 && now_ns < inner.throttled_until_ns;
        }
        let effective_delta_ns = if cfg_epoch_since_ns != 0 {
            if now_ns <= cfg_epoch_since_ns {
                return inner.throttled_until_ns != 0 && now_ns < inner.throttled_until_ns;
            }
            delta_ns.min(now_ns.saturating_sub(cfg_epoch_since_ns))
        } else {
            delta_ns
        };
        if effective_delta_ns == 0 {
            return inner.throttled_until_ns != 0 && now_ns < inner.throttled_until_ns;
        }
        let period_ns = period_us.saturating_mul(1_000).max(1_000);
        let runtime_ns = (runtime_us as u64).saturating_mul(1_000);
        let reset = window.reset_pending.swap(false, AtomicOrdering::AcqRel);
        // If a positive runtime increase (`5 -> 8 ms`) is currently mid-sweep
        // and this CPU's pre-charge consumption is already below `runtime_ns`,
        // complete lifting the obsolete throttle episode BEFORE adding
        // `charge_ns` OR advancing across `period_end_ns` so neither crossing
        // settlements nor period-advancing charges erase the early-unthrottle
        // boundary (A16-1 / B16-01 / C16-M1 / A17-1 / B17-01 / C17-M2).
        if !reset
            && inner.throttled_until_ns != 0
            && cfg.pending_raise_since_ns != 0
            && inner.consumed_ns < runtime_ns
            && cfg.pending_raise_since_ns < inner.throttled_until_ns
        {
            let old_h = inner.active_throttle_handle;
            inner.throttled_until_ns = 0;
            inner.active_throttle_handle = 0;
            window.mark_throttle_ended_early_and_clear_live_locked(
                old_h,
                cfg.pending_raise_since_ns,
                inner.consumed_ns,
            );
            window
                .unthrottle_notify_pending
                .store(true, AtomicOrdering::Release);
        }
        let charge_ns = if reset || inner.period_end_ns == 0 {
            let start = now_ns.saturating_sub(effective_delta_ns);
            inner.start_period(start, start.saturating_add(period_ns));
            if now_ns >= inner.period_end_ns {
                let new_start = inner.advance_aligned_period(now_ns, period_ns);
                now_ns.saturating_sub(new_start).min(effective_delta_ns)
            } else {
                effective_delta_ns.min(period_ns)
            }
        } else if now_ns >= inner.period_end_ns {
            let new_start = inner.advance_aligned_period(now_ns, period_ns);
            now_ns.saturating_sub(new_start).min(effective_delta_ns)
        } else {
            // Window is already active (including after an earlier
            // `rt_bandwidth_poll_replenish` advanced the boundary while a
            // crossing interval was deferred by PCB contention): clip
            // `[now_ns - effective_delta_ns, now_ns]` to `[period_start_ns, now_ns]`
            // so pre-boundary execution from the previous period is never charged
            // into the new period (C-M3).
            now_ns
                .saturating_sub(inner.period_start_ns)
                .min(effective_delta_ns)
        };
        inner.consumed_ns = inner.consumed_ns.saturating_add(charge_ns);
        if inner.consumed_ns >= runtime_ns {
            if inner.throttled_until_ns == 0 || inner.active_throttle_handle == 0 {
                let id = inner.alloc_throttle_id();
                inner.throttled_until_ns = inner.period_end_ns;
                let handle = window.record_new_throttle_locked(
                    cpu,
                    id,
                    cfg_epoch,
                    inner.period_end_ns,
                    inner.period_end_ns,
                    inner.consumed_ns,
                );
                inner.active_throttle_handle = handle;
            } else {
                inner.throttled_until_ns = inner.period_end_ns;
                window.publish_live_throttle_locked(
                    inner.throttled_until_ns,
                    inner.active_throttle_handle,
                    inner.consumed_ns,
                );
            }
            true
        } else {
            if inner.throttled_until_ns == 0 {
                window.publish_live_throttle_locked(0, 0, inner.consumed_ns);
            }
            false
        }
    })
}

/// The owning CPU's tick consumes the transition and rearms local selection.
#[inline]
pub fn rt_bandwidth_poll_replenish(cpu: usize, now_ns: u64) -> bool {
    rt_bandwidth_poll_replenish_inner(cpu, now_ns, || {})
}

#[cfg(test)]
pub fn rt_bandwidth_poll_replenish_with_hook(
    cpu: usize,
    now_ns: u64,
    on_before_lock: impl FnOnce(),
) -> bool {
    rt_bandwidth_poll_replenish_inner(cpu, now_ns, on_before_lock)
}

#[inline]
fn rt_bandwidth_poll_replenish_inner(
    cpu: usize,
    now_ns: u64,
    on_before_lock: impl FnOnce(),
) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    let cfg_fast = read_rt_cfg_snapshot();
    if cfg_fast.runtime_us == 0 {
        return false;
    }
    let window = &RT_BW_WINDOWS[cpu];
    let eff_fast_until = rt_bandwidth_effective_live_until(cpu, &cfg_fast);
    if !window
        .unthrottle_notify_pending
        .load(AtomicOrdering::Acquire)
        && !window.reset_pending.load(AtomicOrdering::Acquire)
        && (eff_fast_until == 0 || now_ns < eff_fast_until)
    {
        return false;
    }
    on_before_lock();
    without_irqs(|| {
        let mut inner = window.inner.lock();
        let cfg = read_rt_cfg_snapshot();
        let (period_us, runtime_us, cfg_epoch) = (cfg.period_us, cfg.runtime_us, cfg.cfg_epoch);
        if runtime_us == 0 {
            return false;
        }
        // Snapshot prior throttle witness BEFORE epoch clear so a poller racing
        // ahead of a finite->unlimited setter still delivers the eligibility
        // transition exactly once (A12-3 / B12-02 / C12-M1).
        let was_throttled = inner.throttled_until_ns != 0;
        if rt_cfg_epoch_is_older(inner.cfg_epoch, cfg_epoch) {
            inner.clear_for_epoch(cfg_epoch);
            window.mark_epoch_throttles_ended_early_and_clear_live_locked(
                cfg_epoch,
                cfg.cfg_epoch_since_ns,
            );
            window.reset_pending.store(false, AtomicOrdering::Release);
        }
        let notify_unthrottle = window
            .unthrottle_notify_pending
            .swap(false, AtomicOrdering::AcqRel);
        // Never establish a finite accounting period while runtime is unlimited
        // so a later period change + `-1 -> positive` re-enablement cannot
        // inherit an obsolete period deadline (A12-4).
        if runtime_us < 0 {
            window.reset_pending.store(false, AtomicOrdering::Release);
            return was_throttled || notify_unthrottle;
        }
        let period_ns = period_us.saturating_mul(1_000).max(1_000);
        let until = inner.throttled_until_ns;
        if window.reset_pending.swap(false, AtomicOrdering::AcqRel) {
            // Leave the reset window uninitialized (`period_start_ns = 0`,
            // `period_end_ns = 0`) until the first post-epoch RT charge arrives
            // so a contended-tick replenishment poll never anchors `period_start_ns`
            // ahead of deferred post-epoch execution (A14-2 / B14-02).
            let old_h = inner.active_throttle_handle;
            inner.clear_for_epoch(cfg_epoch);
            if old_h != 0 {
                window.mark_throttle_ended_early_and_clear_live_locked(
                    old_h,
                    cfg.cfg_epoch_since_ns,
                    0,
                );
            } else {
                window.publish_live_throttle_locked(0, 0, 0);
            }
            return until != 0 || notify_unthrottle;
        }
        let runtime_ns = (runtime_us as u64).saturating_mul(1_000);
        // Preserve a qualifying in-flight positive-runtime early-unthrottle
        // boundary BEFORE natural period advancement clears `active_throttle_handle`
        // so deferred settlement retains the exact `pending_raise_since_ns`
        // timestamp rather than the obsolete `period_end_ns` (A17-1 / B17-01 / C17-M2).
        if until != 0
            && cfg.pending_raise_since_ns != 0
            && inner.consumed_ns < runtime_ns
            && cfg.pending_raise_since_ns < until
            && now_ns >= cfg.pending_raise_since_ns
        {
            let old_h = inner.active_throttle_handle;
            inner.throttled_until_ns = 0;
            inner.active_throttle_handle = 0;
            window.mark_throttle_ended_early_and_clear_live_locked(
                old_h,
                cfg.pending_raise_since_ns,
                inner.consumed_ns,
            );
            if inner.period_end_ns != 0 && now_ns >= inner.period_end_ns {
                let _ = inner.advance_aligned_period(now_ns, period_ns);
                window.publish_live_throttle_locked(0, 0, 0);
            }
            return true;
        }
        if until == 0 || now_ns < until {
            // Finite, non-expired window: only return `notify_unthrottle` so a
            // racing remote charge that already established a new future
            // throttle never causes a spurious replenishment notification
            // (A13-4 / B13-01).
            return notify_unthrottle;
        }
        if inner.period_end_ns != 0 && now_ns >= inner.period_end_ns {
            let _ = inner.advance_aligned_period(now_ns, period_ns);
        } else {
            inner.start_period(now_ns, now_ns.saturating_add(period_ns));
        }
        window.publish_live_throttle_locked(0, 0, 0);
        true
    })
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
            // Immediate overrun replenishment: apply standard `replenish()`
            // semantics (preserving positive carried runtime & advanced
            // deadline whenever `abs_deadline_ns > now_ns`, without applying
            // the wakeup-only CBS density reinitialization rule).
            self.replenish(now_ns, runtime_ns, deadline_ns);
        }
        true
    }

    /// Update CBS parameters on an already-`SCHED_DEADLINE` task during a live
    /// `sched_setattr(2)` tweak without unthrottling or refilling budget early,
    /// while rebasing `abs_deadline_ns` against the existing period start anchor
    /// (`period_start = abs_deadline_ns - old_deadline_ns`) so lengthening the
    /// relative deadline never causes premature immediate replenishment
    /// (A7-MAJOR-05).
    #[inline]
    pub fn update_cbs_params(
        &mut self,
        now_ns: u64,
        old_deadline_ns: u64,
        new_runtime_ns: u64,
        new_deadline_ns: u64,
    ) {
        if self.abs_deadline_ns == 0 {
            self.init_cbs(now_ns, new_runtime_ns, new_deadline_ns);
            return;
        }
        let period_start_ns = self.abs_deadline_ns.saturating_sub(old_deadline_ns);
        self.abs_deadline_ns = period_start_ns.saturating_add(new_deadline_ns);
        self.remaining_runtime_ns = self
            .remaining_runtime_ns
            .min(new_runtime_ns.min(i64::MAX as u64) as i64);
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
    let base_slice = slice_ns.clamp(DEFAULT_SLICE_NS, MAX_SLICE_NS);
    let limit = calc_delta_fair(base_slice, weight).min((i64::MAX / 4) as u64) as i64;
    vlag.clamp(-limit, limit)
}

/// Explicit ownership state for the shared per-task execution clock.
///
/// Separates genuinely active on-CPU execution from parked (in-place HLT/sleep)
/// and inactive (off-CPU / terminal) intervals so a zero timestamp never
/// fabricates a fallback tick for a parked or waking task.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecClockState {
    /// Off-CPU, newly created, or terminal.
    Inactive = 0,
    /// Parked in-place on-CPU (sleeping/blocking/halted); ticks must bill zero.
    Parked = 1,
    /// Actively executing on-CPU, dispatched while monotonic clock was unavailable (`0`).
    ActiveUnclocked = 2,
    /// Actively executing on-CPU with a valid monotonic `exec_start_ns` anchor.
    Active = 3,
}

/// Reason a task is being dequeued from active execution for EEVDF lag/burst classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DequeueReason {
    /// Voluntary sleep or blocking wait (may re-arm `short_burst` if < half slice used).
    VoluntaryBlock,
    /// Throttled by cgroup `cpu.max`, RT bandwidth, or CBS (never grants `short_burst`).
    Throttle,
    /// Stopped by signal/ptrace (never grants `short_burst`).
    Stop,
    /// Cross-CPU migration while off-CPU (never grants `short_burst`).
    Migration,
    /// Process termination (never grants `short_burst`).
    Exit,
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
    /// Remaining wall-clock nanoseconds in the current EEVDF slice (or exact
    /// remaining `SCHED_RR` quantum in nanoseconds when `sched_policy == SCHED_RR`).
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
    /// off-CPU, parked in sleep/block, or unclocked).
    pub exec_start_ns: u64,
    /// Sub-tick execution nanosecond remainder carried into whole `Process::cpu_time` ticks.
    pub exec_rem_ns: u32,
    /// True for newly spawned tasks and interactive tasks that voluntarily block
    /// before exhausting half their slice; grants an EEVDF minimum-slice request
    /// (`MIN_SLICE_NS`) without altering fair `vruntime` share, and clears as
    /// soon as any slice expires without blocking.
    pub short_burst: bool,
    /// Explicit execution-clock ownership state (fits in existing trailing padding).
    pub exec_clock_state: ExecClockState,
    /// Latched `true` when any fair slice expires during the current wakeup burst
    /// so an immediately following block cannot regain `short_burst` after slice renewal.
    pub burst_slice_expired: bool,
}

const _: () = assert!(core::mem::size_of::<EevdfEntity>() == 72);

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
            exec_clock_state: ExecClockState::Inactive,
            burst_slice_expired: false,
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

    /// Recompute `vdeadline` from the entity's actual residual
    /// `slice_remaining_ns` after a weight or Fair-class parameter update
    /// without inflating a nearly-spent slice up to `MIN_SLICE_NS`.
    #[inline]
    pub fn recompute_vdeadline_for_remaining(&mut self) {
        let rem = self.slice_remaining_ns.min(MAX_SLICE_NS);
        let vslice = calc_delta_fair(rem, self.weight).min((i64::MAX / 4) as u64) as i64;
        self.vdeadline = self.vruntime.wrapping_add(vslice);
    }

    /// Place a newly spawned, waking, or migrated entity onto a CPU whose
    /// weighted average virtual time is `avg_vruntime`.
    ///
    /// Deliberately does NOT touch execution-clock ownership (`exec_start_ns` /
    /// `exec_clock_state`) so re-placing a running task after a policy/nice
    /// update preserves its live execution anchor.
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
        self.burst_slice_expired = false;
    }

    /// Snapshot and clamp the entity's virtual lag before leaving a CPU (sleep,
    /// throttle, stop, or cross-CPU migration) so the target CPU can re-anchor
    /// `vruntime`. Only `DequeueReason::VoluntaryBlock` before half a slice has
    /// elapsed (with no prior slice expiry in this burst) may re-arm `short_burst`.
    ///
    /// Deliberately does NOT mutate execution-clock ownership; the scheduler
    /// explicitly calls `park_exec()` or `disarm_exec()`.
    #[inline]
    pub fn save_lag_for_reason(&mut self, avg_vruntime: i64, reason: DequeueReason) {
        if !self.needs_vruntime_place {
            let raw_lag = avg_vruntime.wrapping_sub(self.vruntime);
            self.vlag = clamp_wakeup_lag(raw_lag, self.slice_ns, self.weight);
            // Tasks that voluntarily block before consuming half of their slice
            // (and without exhausting a full slice in this wakeup burst) are
            // short-burst interactive waiters and keep/re-arm `short_burst`.
            if reason == DequeueReason::VoluntaryBlock
                && !self.burst_slice_expired
                && self.slice_remaining_ns >= self.slice_ns / 2
            {
                self.short_burst = true;
            }
        }
        self.needs_vruntime_place = true;
    }

    /// Convenience wrapper preserving voluntary-block lag semantics.
    #[inline]
    pub fn save_lag(&mut self, avg_vruntime: i64) {
        self.save_lag_for_reason(avg_vruntime, DequeueReason::VoluntaryBlock);
    }

    /// Arm the shared execution clock as actively executing on-CPU.
    #[inline]
    pub fn arm_exec(&mut self, now_mono_ns: u64) {
        if now_mono_ns != 0 {
            self.exec_start_ns = now_mono_ns;
            self.exec_clock_state = ExecClockState::Active;
        } else {
            self.exec_start_ns = 0;
            self.exec_clock_state = ExecClockState::ActiveUnclocked;
        }
    }

    /// Mark the execution clock parked in-place (sleeping/halted while still `on_cpu`).
    #[inline]
    pub fn park_exec(&mut self) {
        self.exec_start_ns = 0;
        self.exec_clock_state = ExecClockState::Parked;
    }

    /// Mark the execution clock inactive (off-CPU or terminal).
    #[inline]
    pub fn disarm_exec(&mut self) {
        self.exec_start_ns = 0;
        self.exec_clock_state = ExecClockState::Inactive;
    }

    /// Returns `true` when the execution clock represents active on-CPU execution.
    #[inline]
    pub const fn is_exec_active(&self) -> bool {
        matches!(
            self.exec_clock_state,
            ExecClockState::Active | ExecClockState::ActiveUnclocked
        )
    }

    /// Returns `true` when the task is explicitly parked in-place (sleep/halt).
    #[inline]
    pub const fn is_exec_parked(&self) -> bool {
        matches!(self.exec_clock_state, ExecClockState::Parked)
    }

    /// Consume exact elapsed monotonic nanoseconds since `exec_start_ns` without
    /// modifying fair `vruntime` (shared across Fair/Idle/RT/DEADLINE).
    ///
    /// Never clamps to `MAX_SLICE_NS`, never implicitly arms an inactive or parked
    /// clock, and never moves `exec_start_ns` backwards on equal/regressed readings.
    #[inline]
    pub fn take_elapsed_ns(&mut self, now_mono_ns: u64) -> u64 {
        if now_mono_ns == 0 {
            return 0;
        }
        match self.exec_clock_state {
            ExecClockState::Inactive | ExecClockState::Parked => 0,
            ExecClockState::ActiveUnclocked => {
                self.exec_start_ns = now_mono_ns;
                self.exec_clock_state = ExecClockState::Active;
                0
            }
            ExecClockState::Active => {
                let start = self.exec_start_ns;
                if start != 0 && now_mono_ns > start {
                    self.exec_start_ns = now_mono_ns;
                    now_mono_ns - start
                } else {
                    0
                }
            }
        }
    }

    /// Consume elapsed monotonic nanoseconds since `exec_start_ns`, falling back
    /// to `fallback_delta_ns` ONLY when actively executing without a monotonic
    /// clock (`ExecClockState::ActiveUnclocked`).
    ///
    /// `Inactive` and `Parked` tasks always return `0`. Valid equal or regressed
    /// monotonic readings return `0` without fabricating a whole tick or moving
    /// the anchor backwards.
    #[inline]
    pub fn take_elapsed_or_fallback(&mut self, now_mono_ns: u64, fallback_delta_ns: u64) -> u64 {
        match self.exec_clock_state {
            ExecClockState::Inactive | ExecClockState::Parked => 0,
            ExecClockState::ActiveUnclocked => {
                if now_mono_ns != 0 {
                    // Establish the first monotonic baseline after early-boot ticks.
                    self.exec_start_ns = now_mono_ns;
                    self.exec_clock_state = ExecClockState::Active;
                }
                fallback_delta_ns
            }
            ExecClockState::Active => {
                if now_mono_ns == 0 {
                    return 0;
                }
                let start = self.exec_start_ns;
                if start != 0 && now_mono_ns > start {
                    self.exec_start_ns = now_mono_ns;
                    now_mono_ns - start
                } else {
                    0
                }
            }
        }
    }

    /// Account exact `delta_ns` of `SCHED_RR` service against `slice_remaining_ns`
    /// with overshoot carry-over. Returns `true` if the 100 ms RR quantum expired.
    #[inline]
    pub fn account_rr_exec(&mut self, delta_ns: u64) -> bool {
        if self.slice_remaining_ns == 0 || self.slice_remaining_ns > RR_QUANTUM_NS {
            self.slice_remaining_ns = RR_QUANTUM_NS;
        }
        if delta_ns == 0 {
            return false;
        }
        if delta_ns >= self.slice_remaining_ns {
            let overshoot = delta_ns - self.slice_remaining_ns;
            self.slice_remaining_ns = RR_QUANTUM_NS - (overshoot % RR_QUANTUM_NS);
            true
        } else {
            self.slice_remaining_ns -= delta_ns;
            false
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

    /// Consume `delta_ns` of physical Fair/Idle execution against
    /// `slice_remaining_ns`, carrying any overshoot past slice expiry into the
    /// renewed `renewed_slice_ns` so split and unsplit execution intervals
    /// always yield the exact same residual slice (A10-MINOR-01 / B10-M04).
    #[inline]
    pub fn consume_physical_slice_carrying_overshoot(
        &mut self,
        delta_ns: u64,
        renewed_slice_ns: u64,
    ) -> bool {
        if delta_ns == 0 {
            return false;
        }
        if delta_ns < self.slice_remaining_ns {
            self.slice_remaining_ns -= delta_ns;
            return false;
        }
        let base_slice = renewed_slice_ns.max(MIN_SLICE_NS);
        let overshoot = delta_ns - self.slice_remaining_ns;
        self.short_burst = false;
        self.burst_slice_expired = true;
        self.slice_ns = base_slice;
        self.slice_remaining_ns = base_slice - (overshoot % base_slice);
        true
    }

    /// Account `delta_ns` of fair execution and return `true` if the current
    /// EEVDF slice expired (strictly physical exhaustion with associative
    /// overshoot carry — A10-MINOR-01 / A11-6 / B10-M04 / B11-06).
    #[inline]
    pub fn account_fair_exec(&mut self, delta_ns: u64) -> bool {
        if delta_ns == 0 {
            return false;
        }
        let delta_v = calc_delta_fair(delta_ns, self.weight).min((i64::MAX / 4) as u64) as i64;
        self.vruntime = self.vruntime.wrapping_add(delta_v);
        let phys_expired = self.consume_physical_slice_carrying_overshoot(delta_ns, self.slice_ns);
        self.recompute_vdeadline_for_remaining();
        phys_expired
    }

    /// Apply previously settled unplaced Fair execution whose virtual-runtime
    /// increment (`vdelta_ns`) was already computed using the execution-time
    /// weight, while determining physical slice exhaustion strictly from
    /// `phys_ns` vs `self.slice_remaining_ns` (never comparing historical
    /// old-weight `vdelta_ns` against a freshly priced new-weight `vdeadline` —
    /// B4-05 / A4-MAJOR-02) and carrying any physical overshoot into the
    /// renewed slice (A10-MINOR-01 / B10-M04).
    #[inline]
    pub fn apply_preweighted_fair_exec(&mut self, phys_ns: u64, vdelta_ns: u64) -> bool {
        if phys_ns == 0 && vdelta_ns == 0 {
            return false;
        }
        let delta_v = vdelta_ns.min((i64::MAX / 4) as u64) as i64;
        self.vruntime = self.vruntime.wrapping_add(delta_v);
        let expired = self.consume_physical_slice_carrying_overshoot(phys_ns, self.slice_ns);
        self.recompute_vdeadline_for_remaining();
        expired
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

    #[cfg(any(test, feature = "host_harness"))]
    pub fn reset_for_test(&self) {
        for slot in &self.slots {
            slot.store(0, AtomicOrdering::Release);
        }
        self.overflow.store(false, AtomicOrdering::Release);
        self.overflow_epoch.store(0, AtomicOrdering::Release);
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

/// Execution-clock disposition after settling a running interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecDisarmMode {
    /// Keep the execution clock armed at the new timestamp (continuing execution).
    KeepArmed,
    /// Park the execution clock in-place (sleeping/blocking/halted while `on_cpu`).
    Park,
    /// Disarm the execution clock completely (off-CPU or terminal).
    Disarm,
}

/// Outcome of charging exact on-CPU execution `delta_ns` against cgroup
/// `cpuacct`/`cpu.max`, local RT bandwidth, `SCHED_DEADLINE` CBS runtime,
/// exact `SCHED_RR` quantum, and EEVDF fair virtual runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecBudgetResult {
    /// Scheduling class that actually executed during the charged interval.
    pub charged_class: SchedClass,
    /// Effective scheduling class AFTER any RT bandwidth throttling from this charge.
    pub running_class: SchedClass,
    /// Cgroup ID against which cgroup usage/quota was charged.
    pub charged_cgid: crate::cgroup::CgroupId,
    /// True if cgroup quota enforcement requires preempting/excluding this task
    /// (always `false` when `proc.needs_exit_progress()` is true, even though
    /// execution is still charged to the cgroup ledger).
    pub preempted_by_quota: bool,
    /// True if cgroup usage+quota charging hit lock contention and was deferred
    /// into `proc.cpu_quota_debt_ns`.
    pub quota_contention_deferred: bool,
    /// True if this charge exhausted the local CPU's RT bandwidth window.
    pub rt_throttled: bool,
    /// True if this charge exhausted `SCHED_DEADLINE` CBS runtime.
    pub dl_throttled: bool,
    /// Non-zero CBS replenishment timestamp (ns) when throttled.
    pub dl_replenish_ns: u64,
    /// True if exact `SCHED_RR` quantum expired and rotated `rt_enqueue_seq = 0`.
    pub rr_expired: bool,
    /// True if EEVDF fair/idle slice expired and graduated/renewed `vdeadline`.
    pub fair_slice_expired: bool,
}

/// Number of live PCBs currently holding unresolved commit-stage weight work
/// (`unresolved_weight_len > 0 || pending_commit_gen != 0`). Maintained strictly
/// on `false -> true` / `true -> false` transitions and `ExecAcctSlot::drop` so
/// `reconcile_subtree_after_weight_change_locked` only sweeps `PROCESS_TABLE`
/// when migrated/off-CPU tasks still hold pending commit-stage work.
static UNRESOLVED_WEIGHT_PENDING_TASKS: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn unresolved_weight_pending_count() -> usize {
    UNRESOLVED_WEIGHT_PENDING_TASKS.load(AtomicOrdering::Acquire)
}

#[inline]
pub(crate) fn inc_unresolved_weight_pending() {
    let _ = UNRESOLVED_WEIGHT_PENDING_TASKS.fetch_update(
        AtomicOrdering::AcqRel,
        AtomicOrdering::Relaxed,
        |v| Some(v.saturating_add(1)),
    );
}

#[inline]
pub(crate) fn dec_unresolved_weight_pending() {
    let _ = UNRESOLVED_WEIGHT_PENDING_TASKS.fetch_update(
        AtomicOrdering::AcqRel,
        AtomicOrdering::Relaxed,
        |v| Some(v.saturating_sub(1)),
    );
}

/// Compute the graduated (post-expiry) Fair/Idle base slice duration for `proc`
/// given its current uclamp bounds (A7-MINOR-03 / A10-MINOR-01 / B10-M04).
#[inline]
fn graduated_fair_slice_ns(proc: &crate::process::Process) -> u64 {
    uclamp_adjusted_slice_ns(DEFAULT_SLICE_NS, proc.sched_util_min, proc.sched_util_max)
        .max(MIN_SLICE_NS)
}

/// Centralized Fair/Idle slice expiry renewal: clears `short_burst`, marks
/// `burst_slice_expired`, recomputes the adaptive slice duration (`slice_ns`)
/// for the task's current uclamp bounds BEFORE renewing `slice_remaining_ns`
/// and `vdeadline` so split-transition and preweighted-placement expiries
/// graduate from the 1 ms short-burst slice to the full base slice identically
/// to the regular unsplit path (A7-MINOR-03).
#[inline]
pub fn renew_expired_fair_slice(proc: &mut crate::process::Process) {
    proc.eevdf.short_burst = false;
    proc.eevdf.burst_slice_expired = true;
    let base_slice = graduated_fair_slice_ns(proc);
    proc.eevdf.slice_ns = proc.eevdf.adaptive_slice_ns(base_slice);
    proc.eevdf.slice_remaining_ns = proc.eevdf.slice_ns;
    proc.eevdf.vdeadline =
        calc_vdeadline(proc.eevdf.vruntime, proc.eevdf.slice_ns, proc.eevdf.weight);
}

/// Shared associative physical-slice consumption helper for placed Fair/Idle
/// execution (A10-MINOR-01 / B10-M04): carries any physical execution past
/// slice expiry into the graduated post-expiry slice so immediate transition-
/// split and buffered commit-stage paths produce the exact same residual slice.
#[inline]
fn consume_fair_physical_slice_with_overshoot(
    proc: &mut crate::process::Process,
    delta_ns: u64,
) -> bool {
    let renewed_slice = graduated_fair_slice_ns(proc);
    let expired = proc
        .eevdf
        .consume_physical_slice_carrying_overshoot(delta_ns, renewed_slice);
    if expired {
        proc.eevdf.recompute_vdeadline_for_remaining();
    }
    expired
}

/// Charge `delta_ns` of placed Fair/Idle execution with strict physical
/// associative overshoot carry, uclamp slice graduation, and a shared
/// virtual-runtime saturation budget across multi-segment settlements
/// (A10-MINOR-01 / A11-6 / B10-M04 / B11-06 / B22-04).
#[inline]
fn account_fair_exec_with_graduation_bounded(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    vdelta_budget: &mut u64,
) -> bool {
    if delta_ns == 0 {
        return false;
    }
    let raw_v = calc_delta_fair(delta_ns, proc.eevdf.weight.max(1));
    let capped_v = raw_v.min(*vdelta_budget);
    *vdelta_budget -= capped_v;
    proc.eevdf.vruntime = proc.eevdf.vruntime.wrapping_add(capped_v as i64);
    let phys_expired = consume_fair_physical_slice_with_overshoot(proc, delta_ns);
    if !phys_expired {
        proc.eevdf.recompute_vdeadline_for_remaining();
    }
    phys_expired
}

#[inline]
fn account_fair_exec_with_graduation(proc: &mut crate::process::Process, delta_ns: u64) -> bool {
    let mut budget = (i64::MAX / 4) as u64;
    account_fair_exec_with_graduation_bounded(proc, delta_ns, &mut budget)
}

/// Apply replayed Fair/Idle virtual runtime (either already physically charged
/// when `placed_slice_applied == true`, or unplaced with physical duration
/// `phys_ns`).
///
/// - Clamps `vdelta` to `i64::MAX / 4` to prevent signed wraparound (B10-M01).
/// - When `placed_slice_applied && proc.eevdf.needs_vruntime_place` (the task
///   saved lag via `save_lag_for_reason()` before replay), subtracts the
///   clamped `vdelta` from `eevdf.vlag` (re-clamped via `clamp_wakeup_lag`) so
///   subsequent `place()` preserves the exact replayed virtual service without
///   re-charging physical slice (A10-MAJOR-01 / B10-03).
#[inline]
fn apply_replayed_fair_vdelta(
    proc: &mut crate::process::Process,
    placed_slice_applied: bool,
    phys_ns: u64,
    vdelta: u64,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> bool {
    if phys_ns == 0 && vdelta == 0 {
        return false;
    }
    if placed_slice_applied {
        let vdelta_clamped = vdelta.min(*vdelta_budget);
        *vdelta_budget -= vdelta_clamped;
        let vdelta_i64 = vdelta_clamped as i64;
        proc.eevdf.vruntime = proc.eevdf.vruntime.wrapping_add(vdelta_i64);
        if proc.eevdf.needs_vruntime_place {
            let adjusted_lag = proc.eevdf.vlag.wrapping_sub(vdelta_i64);
            proc.eevdf.vlag =
                clamp_wakeup_lag(adjusted_lag, proc.eevdf.slice_ns, proc.eevdf.weight);
        } else if matches!(
            classify_task(proc.sched_policy, false),
            SchedClass::Fair | SchedClass::Idle
        ) {
            proc.eevdf.recompute_vdeadline_for_remaining();
        }
        false
    } else if proc.eevdf.needs_vruntime_place {
        let vdelta_clamped = vdelta.min((i64::MAX / 4) as u64);
        let ext = proc.exec_ext_mut();
        ext.unplaced_fair_exec_ns = ext.unplaced_fair_exec_ns.saturating_add(phys_ns);
        ext.unplaced_fair_vruntime_ns =
            ext.unplaced_fair_vruntime_ns.saturating_add(vdelta_clamped);
        false
    } else if matches!(
        classify_task(proc.sched_policy, false),
        SchedClass::Fair | SchedClass::Idle
    ) {
        let vdelta_clamped = vdelta.min(*vdelta_budget);
        *vdelta_budget -= vdelta_clamped;
        let renewed = graduated_fair_slice_ns(proc);
        proc.eevdf.vruntime = proc.eevdf.vruntime.wrapping_add(vdelta_clamped as i64);
        let exp = proc
            .eevdf
            .consume_physical_slice_carrying_overshoot(phys_ns, renewed);
        proc.eevdf.recompute_vdeadline_for_remaining();
        let ticks_div = tick_ns.max(1);
        proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
        exp
    } else {
        // Task has since transitioned to RT/DL while unplaced Fair exec was
        // pending; never touch RT/DL slice/quantum.
        false
    }
}

/// Exact staged commit/abort virtual-runtime calculation result (`A20-2 /
/// B20-02 / A20-3 / B20-03`).
#[derive(Clone, Copy, Default)]
struct StagedVdeltaCalc {
    v_commit: u64,
    v_abort: u64,
    /// Latest earlier committed transition `(new_scale, gen)` in
    /// `(old_weight_gen..=com_gen]` with `pub_mono_ns <= end_ns` so aborted or
    /// pre-boundary replay installs the reached committed weight BEFORE
    /// saved-lag clamping (`A20-3 / B20-03`).
    prior_committed: Option<(u64, u64)>,
}

/// Compute exact `(v_commit, v_abort, prior_committed)` virtual-runtime totals
/// for `[start_ns, end_ns]` plus any excess `pre_zero_ns` prefix (`delta_ns >
/// end_ns`) across any already-committed transitions in
/// `(old_weight_gen..=com_gen]` PLUS the staged `commit_stage` transition at
/// `pub_mono_ns` (`post_weight`).
///
/// - Returns `Err(())` on transient `WEIGHT_HIST` / `WEIGHT_GEN_PUB_MONO`
///   seqlock contention so callers retain unresolved work intact for exact
///   retry instead of mispricing (`A20-2 / B20-02`).
/// - Merges `pre_zero_ns` and equal-weight adjacent segments (including
///   equal-weight transitions at `t == 0`, e.g. `SCHED_IDLE` weight 3) before
///   calling `calc_delta_fair()` so no artificial split alters integer
///   truncation (`A19-4 / B20-04`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_staged_commit_and_abort_vdeltas(
    cgroup_id: u64,
    old_weight_gen: u64,
    com_gen: u64,
    start_ns: u64,
    end_ns: u64,
    pre_zero_ns: u64,
    pub_mono_ns: u64,
    pre_weight: u64,
    post_weight: u64,
    policy: u32,
    nice: i8,
) -> Result<StagedVdeltaCalc, ()> {
    let repr_ns = end_ns.saturating_sub(start_ns);
    let total_phys_ns = repr_ns.saturating_add(pre_zero_ns);
    if total_phys_ns == 0 {
        return Ok(StagedVdeltaCalc::default());
    }
    let base_w = pre_weight.max(1);
    let next_w = post_weight.max(1);
    if cgroup_id != 0 && old_weight_gen != 0 && old_weight_gen < com_gen {
        let mut transitions = [crate::cgroup::WeightTransition::default(); 16];
        let (n, _) = crate::cgroup::try_collect_weight_transitions_after(
            cgroup_id,
            old_weight_gen,
            com_gen,
            &mut transitions,
        )?;
        if n > 0 {
            let split_end = pub_mono_ns.clamp(start_ns, end_ns);
            let mut cur_w = base_w;
            let mut cursor = start_ns;
            let mut extra_pre_c = pre_zero_ns;
            let mut v_commit = 0u64;
            for tr in &transitions[..n] {
                let next_tr_w = effective_fair_weight(policy, nice, tr.new_scale).max(1);
                if tr.pub_mono_ns <= cursor {
                    if extra_pre_c > 0 && next_tr_w != cur_w {
                        v_commit = v_commit.saturating_add(calc_delta_fair(
                            core::mem::take(&mut extra_pre_c),
                            cur_w,
                        ));
                    }
                    cur_w = next_tr_w;
                } else if tr.pub_mono_ns < split_end {
                    if next_tr_w != cur_w {
                        let seg = tr
                            .pub_mono_ns
                            .saturating_sub(cursor)
                            .saturating_add(core::mem::take(&mut extra_pre_c));
                        if seg > 0 {
                            v_commit = v_commit.saturating_add(calc_delta_fair(seg, cur_w));
                        }
                        cur_w = next_tr_w;
                        cursor = tr.pub_mono_ns;
                    }
                } else {
                    break;
                }
            }
            let pre_rem = split_end
                .saturating_sub(cursor)
                .saturating_add(core::mem::take(&mut extra_pre_c));
            let post_rem = end_ns.saturating_sub(split_end);
            if cur_w == next_w {
                let merged = pre_rem.saturating_add(post_rem);
                if merged > 0 {
                    v_commit = v_commit.saturating_add(calc_delta_fair(merged, cur_w));
                }
            } else {
                if pre_rem > 0 {
                    v_commit = v_commit.saturating_add(calc_delta_fair(pre_rem, cur_w));
                }
                if post_rem > 0 {
                    v_commit = v_commit.saturating_add(calc_delta_fair(post_rem, next_w));
                }
            }

            let mut cur_w_a = base_w;
            let mut cursor_a = start_ns;
            let mut extra_pre_a = pre_zero_ns;
            let mut v_abort = 0u64;
            let mut prior_committed: Option<(u64, u64)> = None;
            for tr in &transitions[..n] {
                let next_tr_w = effective_fair_weight(policy, nice, tr.new_scale).max(1);
                if tr.pub_mono_ns <= cursor_a {
                    if extra_pre_a > 0 && next_tr_w != cur_w_a {
                        v_abort = v_abort.saturating_add(calc_delta_fair(
                            core::mem::take(&mut extra_pre_a),
                            cur_w_a,
                        ));
                    }
                    cur_w_a = next_tr_w;
                    prior_committed = Some((tr.new_scale, tr.gen));
                } else if tr.pub_mono_ns < end_ns {
                    if next_tr_w != cur_w_a {
                        let seg = tr
                            .pub_mono_ns
                            .saturating_sub(cursor_a)
                            .saturating_add(core::mem::take(&mut extra_pre_a));
                        if seg > 0 {
                            v_abort = v_abort.saturating_add(calc_delta_fair(seg, cur_w_a));
                        }
                        cur_w_a = next_tr_w;
                        cursor_a = tr.pub_mono_ns;
                    }
                    prior_committed = Some((tr.new_scale, tr.gen));
                } else if tr.pub_mono_ns == end_ns {
                    // Continue scanning all coincident transitions at `end_ns`
                    // without charging extra physical service so the latest
                    // reached generation is recorded (`A21-2 / B21-01`).
                    prior_committed = Some((tr.new_scale, tr.gen));
                } else {
                    break;
                }
            }
            let rem_a = end_ns
                .saturating_sub(cursor_a)
                .saturating_add(core::mem::take(&mut extra_pre_a));
            if rem_a > 0 {
                v_abort = v_abort.saturating_add(calc_delta_fair(rem_a, cur_w_a));
            }
            return Ok(StagedVdeltaCalc {
                v_commit,
                v_abort,
                prior_committed,
            });
        }
    }
    let v_abort = calc_delta_fair(total_phys_ns, base_w);
    let v_commit = if base_w == next_w || pub_mono_ns >= end_ns {
        v_abort
    } else if pub_mono_ns <= start_ns {
        if pre_zero_ns > 0 {
            calc_delta_fair(pre_zero_ns, base_w).saturating_add(calc_delta_fair(repr_ns, next_w))
        } else {
            calc_delta_fair(total_phys_ns, next_w)
        }
    } else {
        let pre_ns = (pub_mono_ns - start_ns).saturating_add(pre_zero_ns);
        let post_ns = end_ns - pub_mono_ns;
        calc_delta_fair(pre_ns, base_w).saturating_add(calc_delta_fair(post_ns, next_w))
    };
    Ok(StagedVdeltaCalc {
        v_commit,
        v_abort,
        prior_committed: None,
    })
}

/// Returns `true` iff `proc`'s scalar `pending_commit_*` accumulator is either
/// empty or a normal post-sample accumulator for the exact same
/// `(target_gen, pub_seq)` publication attempt (`B21-04 / A24-1`).
#[inline]
fn can_fold_into_pending_commit(
    proc: &crate::process::Process,
    target_gen: u64,
    pub_seq: u64,
) -> bool {
    let ext = proc.exec_ext();
    ext.pending_commit_gen == 0
        || (ext.pending_commit_gen == target_gen
            && ext.pending_commit_seq == pub_seq
            && pub_seq != 0
            && ext.pending_commit_pub_mono_ns != u64::MAX)
}

/// Resolve a pre-sample deferred scalar obligation (`pending_commit_pub_mono_ns
/// == u64::MAX`, created only under simultaneous 516-slot pool exhaustion during
/// the pre-sample `sample_clock()` window — `A24-1`) against the publication's
/// actual `pub_mono_ns`.
///
/// Returns `(resolved_placed_commit_v, resolved_unplaced_commit_v, reached_boundary)`.
#[inline]
fn resolve_presample_pending_commit_vdeltas(
    ext: &crate::process::ExecAcctExt,
    actual_pub_mono_ns: u64,
) -> (u64, u64, bool) {
    let min_start = ext.pending_prior_cgid;
    let max_end = ext.pending_commit_max_end_ns;
    let has_pre_zero = (ext.pending_prior_scale & 1) != 0;
    if !has_pre_zero && actual_pub_mono_ns <= min_start {
        (
            ext.pending_placed_commit_vdelta_ns,
            ext.pending_unplaced_commit_vdelta_ns,
            true,
        )
    } else if actual_pub_mono_ns >= max_end {
        (
            ext.pending_placed_abort_vdelta_ns,
            ext.pending_unplaced_abort_vdelta_ns,
            actual_pub_mono_ns == max_end,
        )
    } else {
        let total_span = max_end.saturating_sub(min_start).max(1) as u128;
        let pre_span = actual_pub_mono_ns.saturating_sub(min_start) as u128;
        let post_span = max_end.saturating_sub(actual_pub_mono_ns) as u128;
        let interp = |v_pre: u64, v_post: u64| -> u64 {
            let num = (v_pre as u128)
                .saturating_mul(pre_span)
                .saturating_add((v_post as u128).saturating_mul(post_span));
            let v = (num / total_span) as u64;
            if v == 0 && (v_pre > 0 || v_post > 0) {
                1
            } else {
                v
            }
        };
        (
            interp(
                ext.pending_placed_abort_vdelta_ns,
                ext.pending_placed_commit_vdelta_ns,
            ),
            interp(
                ext.pending_unplaced_abort_vdelta_ns,
                ext.pending_unplaced_commit_vdelta_ns,
            ),
            true,
        )
    }
}

/// Promote a pre-sample deferred scalar obligation (`u64::MAX`) to a normal
/// post-sample scalar accumulator once the publication's `pub_mono_ns` is visible
/// (`A24-1`).
#[inline]
fn promote_presample_pending_commit(proc: &mut crate::process::Process, actual_pub_mono_ns: u64) {
    let ext = proc.exec_ext_mut();
    if ext.pending_commit_gen == 0 || ext.pending_commit_pub_mono_ns != u64::MAX {
        return;
    }
    let (p_com, u_com, _) = resolve_presample_pending_commit_vdeltas(ext, actual_pub_mono_ns);
    ext.pending_placed_commit_vdelta_ns = p_com;
    ext.pending_unplaced_commit_vdelta_ns = u_com;
    ext.pending_commit_pub_mono_ns = actual_pub_mono_ns.min(u64::MAX - 1);
    ext.pending_prior_cgid = 0;
    ext.pending_prior_gen = 0;
    ext.pending_prior_scale = 0;
}

/// Store a pre-sample deferred obligation in `pending_commit_*` (using sentinel
/// `pending_commit_pub_mono_ns = u64::MAX`) when all 4 inline + 512 shared
/// overflow slots are simultaneously occupied before staged `pub_mono_ns` is
/// published, preventing silent stale-weight fallback (`A24-1`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn fold_presample_deferred_pending_commit(
    proc: &mut crate::process::Process,
    target_gen: u64,
    pub_seq: u64,
    cgroup_id: u64,
    post_scale: u64,
    start_ns: u64,
    end_ns: u64,
    pre_zero_ns: u64,
    placed: bool,
    phys_ns: u64,
    v_post: u64,
    v_pre: u64,
) -> bool {
    let ext = proc.exec_ext_mut();
    let can_use = ext.pending_commit_gen == 0
        || (ext.pending_commit_gen == target_gen
            && ext.pending_commit_seq == pub_seq
            && pub_seq != 0
            && ext.pending_commit_pub_mono_ns == u64::MAX);
    if !can_use {
        return false;
    }
    let was_pending = ext.has_unresolved_weight_work();
    if ext.pending_commit_gen == 0 {
        ext.pending_commit_gen = target_gen;
        ext.pending_commit_seq = pub_seq;
        ext.pending_commit_cgid = cgroup_id;
        ext.pending_commit_post_scale = post_scale;
        ext.pending_commit_pub_mono_ns = u64::MAX;
        ext.pending_commit_max_end_ns = end_ns;
        ext.pending_prior_cgid = start_ns;
        ext.pending_prior_gen = 0;
        ext.pending_prior_scale = u64::from(pre_zero_ns > 0);
    } else {
        if end_ns >= ext.pending_commit_max_end_ns {
            ext.pending_commit_max_end_ns = end_ns;
            if post_scale != 0 {
                ext.pending_commit_cgid = cgroup_id;
                ext.pending_commit_post_scale = post_scale;
            }
        }
        if start_ns < ext.pending_prior_cgid {
            ext.pending_prior_cgid = start_ns;
        }
        if pre_zero_ns > 0 {
            ext.pending_prior_scale |= 1;
        }
    }
    if placed {
        ext.pending_placed_commit_vdelta_ns =
            ext.pending_placed_commit_vdelta_ns.saturating_add(v_post);
        ext.pending_placed_abort_vdelta_ns =
            ext.pending_placed_abort_vdelta_ns.saturating_add(v_pre);
    } else {
        ext.pending_unplaced_phys_ns = ext.pending_unplaced_phys_ns.saturating_add(phys_ns);
        ext.pending_unplaced_commit_vdelta_ns =
            ext.pending_unplaced_commit_vdelta_ns.saturating_add(v_post);
        ext.pending_unplaced_abort_vdelta_ns =
            ext.pending_unplaced_abort_vdelta_ns.saturating_add(v_pre);
    }
    if !was_pending && ext.has_unresolved_weight_work() {
        inc_unresolved_weight_pending();
    }
    true
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fold_into_pending_commit_totals(
    proc: &mut crate::process::Process,
    target_gen: u64,
    pub_seq: u64,
    cgroup_id: u64,
    post_scale: u64,
    pub_mono_ns: u64,
    end_ns: u64,
    placed: bool,
    phys_ns: u64,
    v_commit: u64,
    v_abort: u64,
    prior_committed: Option<(u64, u64)>,
) {
    let ext = proc.exec_ext_mut();
    let pub_mono_clamped = pub_mono_ns.min(u64::MAX - 1);
    debug_assert!(
        ext.pending_commit_gen == 0
            || (ext.pending_commit_gen == target_gen
                && ext.pending_commit_seq == pub_seq
                && pub_seq != 0
                && ext.pending_commit_pub_mono_ns != u64::MAX),
        "scalar pending_commit_* must never mix distinct publication attempts (B21-04 / A24-1)"
    );
    let was_pending = ext.has_unresolved_weight_work();
    let prev_max_end_ns = ext.pending_commit_max_end_ns;
    if ext.pending_commit_gen == 0 {
        ext.pending_commit_gen = target_gen;
        ext.pending_commit_seq = pub_seq;
        ext.pending_commit_cgid = cgroup_id;
        ext.pending_commit_post_scale = post_scale;
        ext.pending_commit_pub_mono_ns = pub_mono_clamped;
        ext.pending_commit_max_end_ns = end_ns;
        if let Some((p_scale, p_gen)) = prior_committed {
            ext.pending_prior_cgid = cgroup_id;
            ext.pending_prior_gen = p_gen;
            ext.pending_prior_scale = p_scale;
        } else {
            ext.pending_prior_cgid = 0;
            ext.pending_prior_gen = 0;
            ext.pending_prior_scale = 0;
        }
    } else {
        if post_scale != 0 {
            if end_ns >= prev_max_end_ns {
                ext.pending_commit_cgid = cgroup_id;
                ext.pending_commit_post_scale = post_scale;
            }
            if end_ns > ext.pending_commit_max_end_ns {
                ext.pending_commit_max_end_ns = end_ns;
            }
        }
        if let Some((p_scale, p_gen)) = prior_committed {
            if ext.pending_prior_gen == 0
                || (ext.pending_prior_cgid == cgroup_id && p_gen > ext.pending_prior_gen)
                || (ext.pending_prior_cgid != cgroup_id
                    && post_scale != 0
                    && end_ns >= prev_max_end_ns)
            {
                ext.pending_prior_cgid = cgroup_id;
                ext.pending_prior_gen = p_gen;
                ext.pending_prior_scale = p_scale;
            }
        }
        if ext.pending_commit_pub_mono_ns == 0 {
            ext.pending_commit_pub_mono_ns = pub_mono_clamped;
        }
    }
    if placed {
        ext.pending_placed_commit_vdelta_ns =
            ext.pending_placed_commit_vdelta_ns.saturating_add(v_commit);
        ext.pending_placed_abort_vdelta_ns =
            ext.pending_placed_abort_vdelta_ns.saturating_add(v_abort);
    } else {
        ext.pending_unplaced_phys_ns = ext.pending_unplaced_phys_ns.saturating_add(phys_ns);
        ext.pending_unplaced_commit_vdelta_ns = ext
            .pending_unplaced_commit_vdelta_ns
            .saturating_add(v_commit);
        ext.pending_unplaced_abort_vdelta_ns =
            ext.pending_unplaced_abort_vdelta_ns.saturating_add(v_abort);
    }
    if !was_pending && ext.has_unresolved_weight_work() {
        inc_unresolved_weight_pending();
    }
}

/// Normalize a buffered segment's `pub_seq` against the publication's resolved
/// sequence so wildcard `0` segments group with the committed/active attempt
/// while distinct non-zero aborted sequences stay isolated (A15-1 / B15-04 / B16-05).
#[inline]
const fn effective_seg_pub_seq(seg_seq: u64, resolved_seq: u64) -> u64 {
    if seg_seq != 0 {
        seg_seq
    } else {
        resolved_seq
    }
}

/// Shared static `.bss` FIFO overflow pool for `UnresolvedWeightSeg` entries
/// beyond the 4 inline slots in `ExecAcctExt` (`A22-1 / B22-01 / B22-02 /
/// C22-M2`).
///
/// Strict leaf lock acquired only under `without_irqs` while holding a PCB
/// lock; zero heap allocation, zero per-process `.bss` growth, and handles up
/// to 512 simultaneous overflow segments (well beyond `MAX_PI_RAW_SEGS = 74`)
/// without stale-weight fallback or premature active-stage finalization.
const UNRESOLVED_WEIGHT_OVERFLOW_CAP: usize = 512;

struct UnresolvedWeightOverflowPool {
    initialized: bool,
    free_head: u16,
    next: [u16; UNRESOLVED_WEIGHT_OVERFLOW_CAP],
    segs: [crate::process::UnresolvedWeightSeg; UNRESOLVED_WEIGHT_OVERFLOW_CAP],
}

impl UnresolvedWeightOverflowPool {
    const fn new() -> Self {
        Self {
            initialized: false,
            free_head: 0,
            next: [0u16; UNRESOLVED_WEIGHT_OVERFLOW_CAP],
            segs: [crate::process::UnresolvedWeightSeg::zeroed(); UNRESOLVED_WEIGHT_OVERFLOW_CAP],
        }
    }

    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        for i in 0..UNRESOLVED_WEIGHT_OVERFLOW_CAP {
            self.next[i] = if i + 1 < UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                (i + 2) as u16
            } else {
                0
            };
        }
        self.free_head = 1;
        self.initialized = true;
    }
}

/// Sentinel `UnresolvedWeightSeg::target_gen` encoding a lock-free pre-priced
/// segment whose exact per-interval virtual service (`start_ns`) and physical
/// duration (`end_ns`) have already been computed via `calc_delta_fair()`, with
/// optional committed `(post_scale, old_weight_gen)` retained for replay without
/// touching `WEIGHT_HIST` (`A24-2 / B24-02 / B24-03 / C24-m4`).
const PREPRICED_TARGET_GEN: u64 = u64::MAX;

static UNRESOLVED_WEIGHT_OVERFLOW: spin::Mutex<UnresolvedWeightOverflowPool> =
    spin::Mutex::new(UnresolvedWeightOverflowPool::new());

/// Lossless coalescing of `PREPRICED_TARGET_GEN` segments ONLY: sums already
/// individually rounded `calc_delta_fair()` virtual service (`start_ns`) and
/// physical duration (`end_ns`) while retaining the latest committed
/// `(post_scale, old_weight_gen)`. Raw unpriced segments are NEVER merged across
/// physical durations so per-interval integer division and min-1-ns rounding stay
/// 100% bit-identical to uncontended execution (`A24-2 / B24-02 / C24-m4`).
#[inline]
fn try_coalesce_prepriced_seg(
    existing: &mut crate::process::UnresolvedWeightSeg,
    new_seg: &crate::process::UnresolvedWeightSeg,
) -> bool {
    if existing.target_gen != PREPRICED_TARGET_GEN
        || new_seg.target_gen != PREPRICED_TARGET_GEN
        || existing.cgroup_id != new_seg.cgroup_id
        || existing.placed != new_seg.placed
        || existing.slice_applied != new_seg.slice_applied
    {
        return false;
    }
    existing.start_ns = existing.start_ns.saturating_add(new_seg.start_ns);
    existing.end_ns = existing.end_ns.saturating_add(new_seg.end_ns);
    if new_seg.post_scale != 0 && new_seg.old_weight_gen >= existing.old_weight_gen {
        existing.old_weight_gen = new_seg.old_weight_gen;
        existing.post_scale = new_seg.post_scale;
    }
    true
}

/// Try coalescing a `PREPRICED_TARGET_GEN` segment into the trailing run of
/// `PREPRICED_TARGET_GEN` slots in `ext.unresolved_segs[..len]` (when overflow
/// is empty), allowing interleaved placed/unplaced pre-priced streams to occupy
/// O(1) inline slots without reordering across any raw unpriced segment
/// (`A24-2 / B24-02 / B24-03 / C24-m4`).
#[inline]
fn try_coalesce_into_inline_unresolved(
    ext: &mut crate::process::ExecAcctExt,
    len: usize,
    new_seg: &crate::process::UnresolvedWeightSeg,
) -> bool {
    if len == 0 || new_seg.target_gen != PREPRICED_TARGET_GEN {
        return false;
    }
    let mut i = len;
    while i > 0 {
        i -= 1;
        if ext.unresolved_segs[i].target_gen != PREPRICED_TARGET_GEN {
            break;
        }
        if try_coalesce_prepriced_seg(&mut ext.unresolved_segs[i], new_seg) {
            return true;
        }
    }
    false
}

#[inline]
fn push_unresolved_overflow_back(
    ext: &mut crate::process::ExecAcctExt,
    seg: crate::process::UnresolvedWeightSeg,
) -> bool {
    without_irqs(|| {
        let mut pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        pool.ensure_init();
        if ext.unresolved_overflow_tail != 0 {
            let tail_idx = (ext.unresolved_overflow_tail - 1) as usize;
            if tail_idx < UNRESOLVED_WEIGHT_OVERFLOW_CAP
                && try_coalesce_prepriced_seg(&mut pool.segs[tail_idx], &seg)
            {
                return true;
            }
        }
        let slot_1 = pool.free_head;
        if slot_1 == 0 {
            return false;
        }
        let idx = (slot_1 - 1) as usize;
        pool.free_head = pool.next[idx];
        pool.next[idx] = 0;
        pool.segs[idx] = seg;
        if ext.unresolved_overflow_tail != 0 {
            let old_tail = (ext.unresolved_overflow_tail - 1) as usize;
            pool.next[old_tail] = slot_1;
            ext.unresolved_overflow_tail = slot_1;
        } else {
            ext.unresolved_overflow_head = slot_1;
            ext.unresolved_overflow_tail = slot_1;
        }
        true
    })
}

#[cfg(test)]
pub(crate) fn unresolved_weight_overflow_free_count() -> usize {
    without_irqs(|| {
        let mut pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        pool.ensure_init();
        let mut count = 0usize;
        let mut cur = pool.free_head;
        while cur != 0 && count < UNRESOLVED_WEIGHT_OVERFLOW_CAP {
            let idx = (cur - 1) as usize;
            if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                break;
            }
            count += 1;
            cur = pool.next[idx];
        }
        count
    })
}

#[inline]
fn peek_unresolved_overflow_node(
    node_1: u16,
) -> Option<(crate::process::UnresolvedWeightSeg, u16)> {
    if node_1 == 0 {
        return None;
    }
    let idx = (node_1 - 1) as usize;
    if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
        return None;
    }
    without_irqs(|| {
        let pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        Some((pool.segs[idx], pool.next[idx]))
    })
}

#[inline]
fn consume_unresolved_overflow_prefix(ext: &mut crate::process::ExecAcctExt, count: usize) {
    if count == 0 || ext.unresolved_overflow_head == 0 {
        return;
    }
    without_irqs(|| {
        let mut pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        pool.ensure_init();
        let mut rem = count;
        while rem > 0 && ext.unresolved_overflow_head != 0 {
            let node_1 = ext.unresolved_overflow_head;
            let idx = (node_1 - 1) as usize;
            if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                ext.unresolved_overflow_head = 0;
                ext.unresolved_overflow_tail = 0;
                break;
            }
            let next_1 = pool.next[idx];
            ext.unresolved_overflow_head = next_1;
            if next_1 == 0 {
                ext.unresolved_overflow_tail = 0;
            }
            pool.segs[idx] = crate::process::UnresolvedWeightSeg::zeroed();
            pool.next[idx] = pool.free_head;
            pool.free_head = node_1;
            rem -= 1;
        }
    });
}

#[inline]
fn refill_inline_unresolved_segs(ext: &mut crate::process::ExecAcctExt) {
    if ext.unresolved_overflow_head == 0
        || (ext.unresolved_weight_len as usize) >= crate::process::MAX_UNRESOLVED_WEIGHT_SEGS
    {
        return;
    }
    without_irqs(|| {
        let mut pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        pool.ensure_init();
        while (ext.unresolved_weight_len as usize) < crate::process::MAX_UNRESOLVED_WEIGHT_SEGS
            && ext.unresolved_overflow_head != 0
        {
            let node_1 = ext.unresolved_overflow_head;
            let idx = (node_1 - 1) as usize;
            if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                ext.unresolved_overflow_head = 0;
                ext.unresolved_overflow_tail = 0;
                break;
            }
            let seg = pool.segs[idx];
            let next_1 = pool.next[idx];
            ext.unresolved_overflow_head = next_1;
            if next_1 == 0 {
                ext.unresolved_overflow_tail = 0;
            }
            pool.segs[idx] = crate::process::UnresolvedWeightSeg::zeroed();
            pool.next[idx] = pool.free_head;
            pool.free_head = node_1;
            let pos = ext.unresolved_weight_len as usize;
            ext.unresolved_segs[pos] = seg;
            ext.unresolved_weight_len = (pos + 1) as u8;
        }
    });
}

/// Release an intrusive overflow chain owned by a resetting/dropping PCB back
/// to `UNRESOLVED_WEIGHT_OVERFLOW` (`A22-1 / B22-01`).
#[inline]
pub(crate) fn release_unresolved_weight_overflow(head: u16) {
    if head == 0 {
        return;
    }
    without_irqs(|| {
        let mut pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        pool.ensure_init();
        let mut cur = head;
        let mut steps = 0usize;
        while cur != 0 && steps < UNRESOLVED_WEIGHT_OVERFLOW_CAP {
            let idx = (cur - 1) as usize;
            if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                break;
            }
            let next = pool.next[idx];
            pool.segs[idx] = crate::process::UnresolvedWeightSeg::zeroed();
            pool.next[idx] = pool.free_head;
            pool.free_head = cur;
            cur = next;
            steps += 1;
        }
    });
}

/// Returns `true` iff any node in the overflow chain belongs to `cgroup_id`.
#[inline]
pub(crate) fn unresolved_weight_overflow_has_cgroup(head: u16, cgroup_id: u64) -> bool {
    if head == 0 {
        return false;
    }
    without_irqs(|| {
        let pool = UNRESOLVED_WEIGHT_OVERFLOW.lock();
        let mut cur = head;
        let mut steps = 0usize;
        while cur != 0 && steps < UNRESOLVED_WEIGHT_OVERFLOW_CAP {
            let idx = (cur - 1) as usize;
            if idx >= UNRESOLVED_WEIGHT_OVERFLOW_CAP {
                break;
            }
            if pool.segs[idx].cgroup_id == cgroup_id {
                return true;
            }
            cur = pool.next[idx];
            steps += 1;
        }
        false
    })
}

/// Outcome of attempting to buffer/fold execution during an active
/// `CGROUP_WEIGHT_COMMIT_STAGE` (`A21-1 / B21-02 / B22-03`).
enum BufferStageOutcome {
    Handled(bool),
    Unaffected,
    Contended,
    RetrySnapshot,
}

/// Result of lock-free pre-pricing a single Fair/Idle execution interval under
/// `commit_stage == 0` without touching `WEIGHT_HIST` (`A24-1 / A24-2 /
/// B24-01 / B24-02 / B24-03 / C24-M1 / C24-m4`).
#[derive(Clone, Copy)]
struct PrepricedFairInterval {
    vdelta: u64,
    phys_ns: u64,
    reached_scale: u64,
    reached_gen: u64,
}

/// Lock-free exact per-interval pre-pricing when `commit_stage == 0`, without
/// touching `WEIGHT_HIST`:
/// - **Theorem 1 (All-pre-boundary)**: 0 weight transitions in
///   `(old_weight_gen..=cg_gen]`, OR `now_mono_ns < min_mono`, OR
///   `now_mono_ns == min_mono == max_mono` -> exact `calc_delta_fair(delta_ns, pre_weight)`.
/// - **Theorem 2 (All-post-boundary)**: `pre_zero_ns == 0 && start_ns >= max_mono`
///   (from `WEIGHT_GEN_PUB_MONO` bounds or per-cgroup `last_weight_pub_mono_ns`
///   when `span > 256`) -> exact `calc_delta_fair(delta_ns, exact_w)` with
///   retained `(exact_scale, cg_gen)` (`B24-03`).
/// - **Theorem 3 (Single-boundary crossing)**: `min_mono == max_mono` and
///   `(start_ns < min_mono || pre_zero_ns > 0) && now_mono_ns > min_mono` ->
///   exact split across `min_mono` at `pre_weight` and `exact_w` with retained
///   `(exact_scale, cg_gen)` (`B24-01 / C24-M1`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn try_preprice_committed_interval(
    cgid: u64,
    old_weight_gen: u64,
    start_ns: u64,
    now_mono_ns: u64,
    pre_zero_ns: u64,
    delta_ns: u64,
    pre_weight: u64,
    policy: u32,
    nice: i8,
) -> Option<PrepricedFairInterval> {
    if old_weight_gen == 0 || delta_ns == 0 {
        return None;
    }
    let (cg_gen_1, stage_1, _) = crate::cgroup::weight_pub_snapshot_with_seq();
    if stage_1 != 0 {
        return None;
    }
    let bounds_opt =
        crate::cgroup::try_committed_weight_pub_mono_bounds_after(old_weight_gen, cg_gen_1);
    let result = match bounds_opt {
        Some(None) => PrepricedFairInterval {
            vdelta: calc_delta_fair(delta_ns, pre_weight),
            phys_ns: delta_ns,
            reached_scale: 0,
            reached_gen: 0,
        },
        Some(Some((min_mono, max_mono))) => {
            if now_mono_ns < min_mono {
                PrepricedFairInterval {
                    vdelta: calc_delta_fair(delta_ns, pre_weight),
                    phys_ns: delta_ns,
                    reached_scale: 0,
                    reached_gen: 0,
                }
            } else if now_mono_ns == min_mono {
                if min_mono != max_mono {
                    return None;
                }
                let (exact_scale, com_g) =
                    crate::cgroup::try_effective_committed_cpu_weight_scale(cgid)?;
                if com_g != cg_gen_1 {
                    return None;
                }
                PrepricedFairInterval {
                    vdelta: calc_delta_fair(delta_ns, pre_weight),
                    phys_ns: delta_ns,
                    reached_scale: exact_scale,
                    reached_gen: cg_gen_1,
                }
            } else if pre_zero_ns == 0 && start_ns >= max_mono {
                let (exact_scale, com_g) =
                    crate::cgroup::try_effective_committed_cpu_weight_scale(cgid)?;
                if com_g != cg_gen_1 {
                    return None;
                }
                let exact_w = effective_fair_weight(policy, nice, exact_scale).max(1);
                PrepricedFairInterval {
                    vdelta: calc_delta_fair(delta_ns, exact_w),
                    phys_ns: delta_ns,
                    reached_scale: exact_scale,
                    reached_gen: cg_gen_1,
                }
            } else if min_mono == max_mono && now_mono_ns > min_mono {
                let (exact_scale, com_g) =
                    crate::cgroup::try_effective_committed_cpu_weight_scale(cgid)?;
                if com_g != cg_gen_1 {
                    return None;
                }
                let exact_w = effective_fair_weight(policy, nice, exact_scale).max(1);
                let vdelta = if exact_w == pre_weight {
                    calc_delta_fair(delta_ns, pre_weight)
                } else {
                    let pre_phys = min_mono
                        .saturating_sub(start_ns)
                        .saturating_add(pre_zero_ns);
                    let post_phys = now_mono_ns.saturating_sub(min_mono.max(start_ns));
                    let v_pre = if pre_phys > 0 {
                        calc_delta_fair(pre_phys, pre_weight)
                    } else {
                        0
                    };
                    let v_post = if post_phys > 0 {
                        calc_delta_fair(post_phys, exact_w)
                    } else {
                        0
                    };
                    v_pre.saturating_add(v_post)
                };
                PrepricedFairInterval {
                    vdelta,
                    phys_ns: delta_ns,
                    reached_scale: exact_scale,
                    reached_gen: cg_gen_1,
                }
            } else {
                return None;
            }
        }
        None => {
            if pre_zero_ns != 0 {
                return None;
            }
            let (exact_scale, com_g, cg_mono) =
                crate::cgroup::try_effective_committed_cpu_weight_scale_and_mono(cgid)?;
            if com_g != cg_gen_1 || start_ns < cg_mono {
                return None;
            }
            let exact_w = effective_fair_weight(policy, nice, exact_scale).max(1);
            PrepricedFairInterval {
                vdelta: calc_delta_fair(delta_ns, exact_w),
                phys_ns: delta_ns,
                reached_scale: exact_scale,
                reached_gen: cg_gen_1,
            }
        }
    };
    let (cg_gen_2, stage_2, _) = crate::cgroup::weight_pub_snapshot_with_seq();
    if stage_2 == 0 && cg_gen_2 == cg_gen_1 {
        Some(result)
    } else {
        None
    }
}

/// Compact any pre-priceable inline `target_gen == 0` segments into adjacent
/// `PREPRICED_TARGET_GEN` slots while preserving strict FIFO ordering
/// (`B24-01 / C24-M1`). Returns `true` iff at least one inline slot was freed.
#[inline]
fn compact_inline_prepriceable_segs(ext: &mut crate::process::ExecAcctExt) -> bool {
    if ext.unresolved_overflow_head != 0 {
        return false;
    }
    let len = (ext.unresolved_weight_len as usize).min(crate::process::MAX_UNRESOLVED_WEIGHT_SEGS);
    if len < 2 {
        return false;
    }
    for i in 0..len {
        let seg = ext.unresolved_segs[i];
        if seg.target_gen == 0 {
            let phys = seg
                .end_ns
                .saturating_sub(seg.start_ns)
                .saturating_add(seg.pre_zero_ns);
            if let Some(pp) = try_preprice_committed_interval(
                seg.cgroup_id,
                seg.old_weight_gen,
                seg.start_ns,
                seg.end_ns,
                seg.pre_zero_ns,
                phys,
                seg.pre_weight,
                seg.policy,
                seg.nice,
            ) {
                ext.unresolved_segs[i] = crate::process::UnresolvedWeightSeg {
                    start_ns: pp.vdelta,
                    end_ns: pp.phys_ns,
                    pre_zero_ns: 0,
                    cgroup_id: seg.cgroup_id,
                    target_gen: PREPRICED_TARGET_GEN,
                    pub_seq: 0,
                    old_weight_gen: pp.reached_gen,
                    pre_weight: 0,
                    post_weight: 0,
                    post_scale: pp.reached_scale,
                    policy: 0,
                    nice: 0,
                    placed: seg.placed,
                    slice_applied: seg.slice_applied,
                };
            }
        }
    }
    let mut write = 0usize;
    for read in 0..len {
        let seg = ext.unresolved_segs[read];
        if write > 0 && try_coalesce_prepriced_seg(&mut ext.unresolved_segs[write - 1], &seg) {
            continue;
        }
        ext.unresolved_segs[write] = seg;
        write += 1;
    }
    if write < len {
        ext.unresolved_segs[write..len].fill(crate::process::UnresolvedWeightSeg::zeroed());
        ext.unresolved_weight_len = write as u8;
        true
    } else {
        false
    }
}

/// Preserve newly arriving Fair/Idle execution in `unresolved_segs` (or the
/// static `.bss` overflow pool beyond 4 inline slots) when either earlier
/// unresolved work is retained under contention OR direct committed-history
/// lookup suffered transient seqlock contention (`A21-1 / B21-02 / A22-1 /
/// B22-01 / B23-03 / C22-M2 / C23-M2 / A24-1 / A24-2 / B24-01..03 / C24-M1 /
/// C24-m4`).
///
/// Pre-prices each interval individually via `try_preprice_committed_interval`
/// whenever quiescent (`commit_stage == 0`), storing exact individually rounded
/// `PREPRICED_TARGET_GEN` totals (coalescing losslessly in O(1) space without
/// merging physical durations and retaining `(exact_scale, com_gen)` across
/// >512 unrelated commits). Consumes physical Fair slice AT MOST ONCE (only
/// when returning `Ok`).
#[inline]
fn buffer_contended_committed_fair_exec(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    now_mono_ns: u64,
    placed: bool,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> Result<bool, ()> {
    let start_ns = now_mono_ns.saturating_sub(delta_ns);
    let pre_zero_ns = delta_ns.saturating_sub(now_mono_ns);
    let old_weight_gen = proc.exec_ext().weight_gen;
    let pre_weight = proc.eevdf.weight.max(1);
    let policy = proc.sched_policy;
    let nice = proc.nice.clamp(-20, 19) as i8;
    let cgid = proc.cgroup_id;

    let prepriced = try_preprice_committed_interval(
        cgid,
        old_weight_gen,
        start_ns,
        now_mono_ns,
        pre_zero_ns,
        delta_ns,
        pre_weight,
        policy,
        nice,
    );
    let new_seg = if let Some(pp) = prepriced {
        crate::process::UnresolvedWeightSeg {
            start_ns: pp.vdelta,
            end_ns: pp.phys_ns,
            pre_zero_ns: 0,
            cgroup_id: cgid,
            target_gen: PREPRICED_TARGET_GEN,
            pub_seq: 0,
            old_weight_gen: pp.reached_gen,
            pre_weight: 0,
            post_weight: 0,
            post_scale: pp.reached_scale,
            policy: 0,
            nice: 0,
            placed,
            slice_applied: placed,
        }
    } else {
        crate::process::UnresolvedWeightSeg {
            start_ns,
            end_ns: now_mono_ns,
            pre_zero_ns,
            cgroup_id: cgid,
            target_gen: 0,
            pub_seq: 0,
            old_weight_gen,
            pre_weight,
            post_weight: pre_weight,
            post_scale: 0,
            policy,
            nice,
            placed,
            slice_applied: placed,
        }
    };

    // Reserve/store in inline `unresolved_segs` or `.bss` overflow BEFORE
    // consuming physical slice so overflow exhaustion never double-charges.
    let was_pending = proc.exec_ext().has_unresolved_weight_work();
    let store_once = |ext: &mut crate::process::ExecAcctExt| -> bool {
        let len =
            (ext.unresolved_weight_len as usize).min(crate::process::MAX_UNRESOLVED_WEIGHT_SEGS);
        if ext.unresolved_overflow_head == 0 {
            if try_coalesce_into_inline_unresolved(ext, len, &new_seg) {
                true
            } else if len < crate::process::MAX_UNRESOLVED_WEIGHT_SEGS {
                ext.unresolved_segs[len] = new_seg;
                ext.unresolved_weight_len = (len + 1) as u8;
                true
            } else {
                push_unresolved_overflow_back(ext, new_seg)
            }
        } else {
            push_unresolved_overflow_back(ext, new_seg)
        }
    };
    let mut stored = store_once(proc.exec_ext_mut());
    if !stored && compact_inline_prepriceable_segs(proc.exec_ext_mut()) {
        stored = store_once(proc.exec_ext_mut());
    }
    if !stored {
        // Shared overflow pool exhausted by other/distinct non-coalescible work:
        // if this interval was lock-free pre-priced (all-pre, all-post, OR
        // single-boundary crossing), charge its exact `vdelta` directly instead
        // of falling back to stale `proc.eevdf.weight` (`B23-03 / C23-M2 /
        // B24-01 / C24-M1`).
        if let Some(pp) = prepriced {
            if placed {
                let capped_v = pp.vdelta.min(*vdelta_budget);
                *vdelta_budget -= capped_v;
                proc.eevdf.vruntime = proc.eevdf.vruntime.wrapping_add(capped_v as i64);
                let slice_expired = consume_fair_physical_slice_with_overshoot(proc, delta_ns);
                if !slice_expired {
                    proc.eevdf.recompute_vdeadline_for_remaining();
                }
                let ticks_div = tick_ns.max(1);
                proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
                return Ok(slice_expired);
            } else {
                let ext = proc.exec_ext_mut();
                ext.unplaced_fair_exec_ns = ext.unplaced_fair_exec_ns.saturating_add(delta_ns);
                ext.unplaced_fair_vruntime_ns =
                    ext.unplaced_fair_vruntime_ns.saturating_add(pp.vdelta);
                return Ok(false);
            }
        }
        return Err(());
    }
    if !was_pending {
        inc_unresolved_weight_pending();
    }

    let mut slice_expired = false;
    if placed {
        slice_expired = consume_fair_physical_slice_with_overshoot(proc, delta_ns);
        let ticks_div = tick_ns.max(1);
        proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
    }
    Ok(slice_expired)
}

/// Buffer or fold a Fair/Idle execution segment `[start_ns, now_mono_ns]`
/// encountered during `CGROUP_WEIGHT_COMMIT_STAGE == commit_stage`
/// (A8-MAJOR-01 / A9-MAJOR-02..04 / A10-MAJOR-02..03 / B10-04..05 / C10-M2..M3 /
/// B22-02 / B22-03 / B23-01).
#[inline]
#[allow(clippy::too_many_arguments)]
fn buffer_unresolved_fair_weight_exec(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    now_mono_ns: u64,
    com_gen: u64,
    commit_stage: u64,
    commit_seq: u64,
    placed: bool,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> BufferStageOutcome {
    // Capture `post_scale` from Phase-1 history (already published before
    // `CGROUP_WEIGHT_COMMIT_STAGE` became non-zero). Distinguish genuine
    // unaffected (`Ok(None)`) from transient `WEIGHT_HIST` contention
    // (`Err(())` — `A21-1 / B21-02`).
    let mut post_scale_opt: Option<u64> = None;
    for _ in 0..4 {
        match crate::cgroup::weight_transition_scale_at_gen(proc.cgroup_id, commit_stage) {
            Ok(Some(scale)) => {
                post_scale_opt = Some(scale);
                break;
            }
            Ok(None) => return BufferStageOutcome::Unaffected,
            Err(()) => core::hint::spin_loop(),
        }
    }
    let Some(post_scale) = post_scale_opt else {
        return BufferStageOutcome::Contended;
    };
    // Verify the exact `(commit_stage, commit_seq)` publication attempt is
    // still active after reading `post_scale` so an abort + retry of `G` with
    // a new sequence `S2` can never attach `S1`'s scale to `S2` (`B22-03`).
    core::sync::atomic::fence(AtomicOrdering::Acquire);
    if crate::cgroup::cpu_weight_commit_stage() != commit_stage
        || (commit_seq != 0 && crate::cgroup::weight_active_pub_seq() != commit_seq)
    {
        return BufferStageOutcome::RetrySnapshot;
    }

    let start_ns = now_mono_ns.saturating_sub(delta_ns);
    let pre_zero_ns = delta_ns.saturating_sub(now_mono_ns);
    let old_weight_gen = proc.exec_ext().weight_gen;
    let pre_weight = proc.eevdf.weight.max(1);
    let policy = proc.sched_policy;
    let nice = proc.nice.clamp(-20, 19) as i8;
    let post_weight = effective_fair_weight(policy, nice, post_scale).max(1);
    let cgid = proc.cgroup_id;

    let consume_placed_once = |proc: &mut crate::process::Process| -> bool {
        if placed {
            let exp = consume_fair_physical_slice_with_overshoot(proc, delta_ns);
            let ticks_div = tick_ns.max(1);
            proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
            exp
        } else {
            false
        }
    };

    // Fast & primary path: staged `pub_mono_ns` for THIS EXACT attempt
    // (`!committed && (commit_seq == 0 || pub_seq == commit_seq)`) is already
    // published! Fold exact `(v_commit, v_abort)` into O(1) scalar accumulators
    // ONLY when no queued `unresolved_segs`/overflow sit ahead AND
    // `pending_commit_*` is empty or matches exact `(commit_stage, pub_seq)`
    // (`B21-04 / B22-03 / A24-1`).
    let mut staged_pub_info: Option<(u64, u64)> = None;
    if let Ok(Some((pub_mono_ns, pub_seq, false))) =
        crate::cgroup::try_weight_gen_staged_pub_info(commit_stage)
    {
        if commit_seq == 0 || pub_seq == commit_seq {
            staged_pub_info = Some((pub_mono_ns, pub_seq));
            if proc.exec_ext().pending_commit_gen == commit_stage
                && proc.exec_ext().pending_commit_seq == pub_seq
                && proc.exec_ext().pending_commit_pub_mono_ns == u64::MAX
            {
                promote_presample_pending_commit(proc, pub_mono_ns);
            }
            if proc.exec_ext().unresolved_weight_len == 0
                && proc.exec_ext().unresolved_overflow_head == 0
                && can_fold_into_pending_commit(proc, commit_stage, pub_seq)
            {
                if let Ok(calc) = compute_staged_commit_and_abort_vdeltas(
                    cgid,
                    old_weight_gen,
                    com_gen,
                    start_ns,
                    now_mono_ns,
                    pre_zero_ns,
                    pub_mono_ns,
                    pre_weight,
                    post_weight,
                    policy,
                    nice,
                ) {
                    fold_into_pending_commit_totals(
                        proc,
                        commit_stage,
                        pub_seq,
                        cgid,
                        post_scale,
                        pub_mono_ns,
                        now_mono_ns,
                        placed,
                        delta_ns,
                        calc.v_commit,
                        calc.v_abort,
                        calc.prior_committed,
                    );
                    let slice_expired = consume_placed_once(proc);
                    return BufferStageOutcome::Handled(slice_expired);
                }
            }
        }
    }

    // Rare 5-instruction IRQ-disabled `sample_clock()` window before staged
    // `pub_mono_ns` is published (or transient `WEIGHT_HIST` contention /
    // older publication still pending): retain `pre_zero_ns` directly on the
    // buffered `UnresolvedWeightSeg` (inline or `.bss` overflow) with exact
    // attempt `pub_seq` (`B21-04 / B22-03`).
    let pub_seq = if commit_seq != 0 {
        commit_seq
    } else if let Some((_, s)) = staged_pub_info {
        s
    } else {
        crate::cgroup::weight_active_pub_seq()
    };
    let new_seg = crate::process::UnresolvedWeightSeg {
        start_ns,
        end_ns: now_mono_ns,
        pre_zero_ns,
        cgroup_id: cgid,
        target_gen: commit_stage,
        pub_seq,
        old_weight_gen,
        pre_weight,
        post_weight,
        post_scale,
        policy,
        nice,
        placed,
        slice_applied: placed,
    };

    let try_store_seg = |proc: &mut crate::process::Process| -> bool {
        let ext = proc.exec_ext_mut();
        let was_pending = ext.has_unresolved_weight_work();
        let len =
            (ext.unresolved_weight_len as usize).min(crate::process::MAX_UNRESOLVED_WEIGHT_SEGS);
        let ok = if ext.unresolved_overflow_head == 0 {
            if len < crate::process::MAX_UNRESOLVED_WEIGHT_SEGS {
                ext.unresolved_segs[len] = new_seg;
                ext.unresolved_weight_len = (len + 1) as u8;
                true
            } else {
                push_unresolved_overflow_back(ext, new_seg)
            }
        } else {
            push_unresolved_overflow_back(ext, new_seg)
        };
        if ok && !was_pending {
            inc_unresolved_weight_pending();
        }
        ok
    };

    if try_store_seg(proc) {
        let slice_expired = consume_placed_once(proc);
        return BufferStageOutcome::Handled(slice_expired);
    }

    // Bounded, deadlock-free recovery when all 4 inline + 512 global overflow
    // slots are simultaneously occupied (`B22-02 / B23-01 / A24-1`):
    // 1. Short bounded spin (at most 32 iterations) ONLY for the 5-instruction
    //    IRQ-disabled `sample_clock()` window (never spins waiting for
    //    publication completion, so an IRQ interrupting the publisher on its
    //    own CPU can NEVER deadlock).
    let mut slice_expired = false;
    for _ in 0..32 {
        if !matches!(
            crate::cgroup::try_weight_gen_staged_pub_info(commit_stage),
            Ok(None) | Err(())
        ) || crate::cgroup::cpu_weight_commit_stage() != commit_stage
        {
            break;
        }
        core::hint::spin_loop();
    }
    // 2. Drain/fold anything resolvable via the canonical FIFO flush (which now
    //    folds/replays `target_gen == 0` segments against staged `pub_mono_ns`
    //    without waiting for `commit_stage == 0`, and NEVER finalizes an active
    //    scalar as aborted).
    slice_expired |= flush_unresolved_fair_weight_exec_bounded(proc, tick_ns, vdelta_budget);

    // 3. Under extreme overflow pressure, if an active scalar `(commit_stage,
    //    pub_seq)` sits ahead of unaffected `target_gen == 0` or
    //    `PREPRICED_TARGET_GEN` inline segments, fold the head into the active
    //    scalar with `post_scale = 0` (preserving exact
    //    `pending_commit_cgid/post_scale/max_end_ns`) to reclaim an inline slot
    //    immediately without waiting for commit (`B23-01`).
    if proc.exec_ext().unresolved_weight_len as usize >= crate::process::MAX_UNRESOLVED_WEIGHT_SEGS
        && proc.exec_ext().unresolved_overflow_head == 0
    {
        if let Ok(Some((pub_mono_ns, staged_seq, false))) =
            crate::cgroup::try_weight_gen_staged_pub_info(commit_stage)
        {
            if (commit_seq == 0 || staged_seq == commit_seq)
                && proc.exec_ext().pending_commit_gen == commit_stage
                && proc.exec_ext().pending_commit_seq == staged_seq
            {
                if proc.exec_ext().pending_commit_pub_mono_ns == u64::MAX {
                    promote_presample_pending_commit(proc, pub_mono_ns);
                }
                let head = proc.exec_ext().unresolved_segs[0];
                let folded_head = if head.target_gen == PREPRICED_TARGET_GEN {
                    let prior = (head.post_scale != 0 && head.old_weight_gen != 0)
                        .then_some((head.post_scale, head.old_weight_gen));
                    fold_into_pending_commit_totals(
                        proc,
                        commit_stage,
                        staged_seq,
                        head.cgroup_id,
                        0,
                        pub_mono_ns,
                        0,
                        head.placed,
                        head.end_ns,
                        head.start_ns,
                        head.start_ns,
                        prior,
                    );
                    true
                } else if head.target_gen == 0
                    && matches!(
                        crate::cgroup::weight_transition_scale_at_gen(head.cgroup_id, commit_stage),
                        Ok(None)
                    )
                {
                    let head_phys = head
                        .end_ns
                        .saturating_sub(head.start_ns)
                        .saturating_add(head.pre_zero_ns);
                    if let Ok(calc) = compute_staged_commit_and_abort_vdeltas(
                        head.cgroup_id,
                        head.old_weight_gen,
                        com_gen,
                        head.start_ns,
                        head.end_ns,
                        head.pre_zero_ns,
                        head.end_ns,
                        head.pre_weight,
                        head.pre_weight,
                        head.policy,
                        head.nice,
                    ) {
                        if calc.prior_committed.is_none() {
                            fold_into_pending_commit_totals(
                                proc,
                                commit_stage,
                                staged_seq,
                                head.cgroup_id,
                                0,
                                pub_mono_ns,
                                head.end_ns,
                                head.placed,
                                head_phys,
                                calc.v_abort,
                                calc.v_abort,
                                None,
                            );
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if folded_head {
                    let ext = proc.exec_ext_mut();
                    let len = (ext.unresolved_weight_len as usize)
                        .min(crate::process::MAX_UNRESOLVED_WEIGHT_SEGS);
                    if len > 0 {
                        ext.unresolved_segs.copy_within(1..len, 0);
                        ext.unresolved_segs[len - 1] =
                            crate::process::UnresolvedWeightSeg::zeroed();
                        ext.unresolved_weight_len = (len - 1) as u8;
                    }
                }
            }
        }
    }

    // 4. Retry folding directly into scalar (if inline/overflow drained) or
    //    storing into the freed slot.
    if let Ok(Some((pub_mono_ns, staged_seq, false))) =
        crate::cgroup::try_weight_gen_staged_pub_info(commit_stage)
    {
        if commit_seq == 0 || staged_seq == commit_seq {
            if proc.exec_ext().pending_commit_gen == commit_stage
                && proc.exec_ext().pending_commit_seq == staged_seq
                && proc.exec_ext().pending_commit_pub_mono_ns == u64::MAX
            {
                promote_presample_pending_commit(proc, pub_mono_ns);
            }
            if proc.exec_ext().unresolved_weight_len == 0
                && proc.exec_ext().unresolved_overflow_head == 0
                && can_fold_into_pending_commit(proc, commit_stage, staged_seq)
            {
                if let Ok(calc) = compute_staged_commit_and_abort_vdeltas(
                    cgid,
                    old_weight_gen,
                    com_gen,
                    start_ns,
                    now_mono_ns,
                    pre_zero_ns,
                    pub_mono_ns,
                    pre_weight,
                    post_weight,
                    policy,
                    nice,
                ) {
                    fold_into_pending_commit_totals(
                        proc,
                        commit_stage,
                        staged_seq,
                        cgid,
                        post_scale,
                        pub_mono_ns,
                        now_mono_ns,
                        placed,
                        delta_ns,
                        calc.v_commit,
                        calc.v_abort,
                        calc.prior_committed,
                    );
                    slice_expired |= consume_placed_once(proc);
                    return BufferStageOutcome::Handled(slice_expired);
                }
            }
        }
    }
    if try_store_seg(proc) {
        slice_expired |= consume_placed_once(proc);
        return BufferStageOutcome::Handled(slice_expired);
    }

    // 5. Pre-sample pool-exhaustion deferred obligation (`A24-1`): if all 4
    //    inline + 512 overflow slots remain occupied while `commit_stage` has
    //    NOT yet published staged `pub_mono_ns`, preserve exact per-interval
    //    `(v_post, v_pre)` and `(start_ns, now_mono_ns)` in `pending_commit_*`
    //    with sentinel `pending_commit_pub_mono_ns = u64::MAX` so we NEVER
    //    fall back to stale cached weight on commit!
    if pub_seq != 0
        && matches!(
            crate::cgroup::try_weight_gen_staged_pub_info(commit_stage),
            Ok(None)
        )
    {
        let v_post = calc_delta_fair(delta_ns, post_weight);
        let v_pre = if old_weight_gen != 0 && old_weight_gen < com_gen {
            compute_staged_commit_and_abort_vdeltas(
                cgid,
                old_weight_gen,
                com_gen,
                start_ns,
                now_mono_ns,
                pre_zero_ns,
                now_mono_ns,
                pre_weight,
                pre_weight,
                policy,
                nice,
            )
            .map(|c| c.v_abort)
            .unwrap_or_else(|()| calc_delta_fair(delta_ns, pre_weight))
        } else {
            calc_delta_fair(delta_ns, pre_weight)
        };
        if fold_presample_deferred_pending_commit(
            proc,
            commit_stage,
            pub_seq,
            cgid,
            post_scale,
            start_ns,
            now_mono_ns,
            pre_zero_ns,
            placed,
            delta_ns,
            v_post,
            v_pre,
        ) {
            slice_expired |= consume_placed_once(proc);
            return BufferStageOutcome::Handled(slice_expired);
        }
    }

    // Bounded non-blocking exit if storage remains completely exhausted under
    // simultaneous `WEIGHT_HIST` contention (physical slice not yet consumed).
    BufferStageOutcome::Contended
}

#[inline]
fn lookup_weight_transition_scale_retry(
    cgroup_id: u64,
    target_gen: u64,
) -> Result<Option<u64>, ()> {
    for _ in 0..8 {
        match crate::cgroup::weight_transition_scale_at_gen(cgroup_id, target_gen) {
            Ok(scale) => return Ok(scale),
            Err(()) => core::hint::spin_loop(),
        }
    }
    Err(())
}

/// Replay a contiguous batch of buffered `UnresolvedWeightSeg`s belonging to the
/// same `(target_gen, pub_seq)` publication (including any contiguous matching
/// overflow prefix in `UNRESOLVED_WEIGHT_OVERFLOW`) — AND optionally any
/// matching scalar `pending_commit_*` totals (or an immediately preceding
/// `pending_commit_*` merged atomically with trailing `target_gen == 0`
/// segments — `A22-3`) — as a single atomic unit:
/// - Aggregates placed & unplaced virtual service across BOTH representations
///   and installs the destination cgroup's committed weight BEFORE performing
///   the saved-lag clamp so earlier pre-boundary segments never truncate `vlag`
///   at the old weight (A11-3 / A12-2 / A13-1 / A14-1 / B14-01 / C14-M1 / A22-3).
/// - Returns `Err(())` without clearing `pending_commit_*`, popping overflow
///   nodes, or mutating EEVDF state if history lookup suffers transient seqlock
///   contention so the caller retains the entire publication intact (C13-M2).
#[inline]
#[allow(clippy::too_many_arguments)]
fn replay_unresolved_weight_batch(
    proc: &mut crate::process::Process,
    batch: &[crate::process::UnresolvedWeightSeg],
    overflow_head_1: u16,
    batch_pub_gen: u64,
    overflow_resolved_seq: u64,
    overflow_group_eff_seq: u64,
    overflow_allow_zero: bool,
    overflow_zero_max_end_ns: Option<u64>,
    hold_on_blocked_zero: bool,
    staged_info: Option<(u64, u64, bool)>,
    merge_pending: bool,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> Result<(bool, usize), ()> {
    if batch.is_empty() && overflow_head_1 == 0 && !merge_pending {
        return Ok((false, 0));
    }
    let target_gen = if batch_pub_gen != 0 {
        batch_pub_gen
    } else if merge_pending {
        proc.exec_ext().pending_commit_gen
    } else {
        0
    };
    let com_gen_snap = crate::cgroup::weight_pub_snapshot().0;
    let mut placed_v: u64 = 0;
    let mut unplaced_phys: u64 = 0;
    let mut unplaced_v: u64 = 0;
    let mut any_reached_boundary = false;
    let mut direct_post_scale: Option<u64> = None;
    let mut best_prior: Option<(u64, u64)> = None;

    let proc_cgid = proc.cgroup_id;
    let mut fold_one_seg = |seg: crate::process::UnresolvedWeightSeg| -> Result<(), ()> {
        // Lock-free pre-priced segment (`PREPRICED_TARGET_GEN`): replay exact
        // individually rounded `vdelta` (`start_ns`) and `phys_ns` (`end_ns`)
        // with ZERO `WEIGHT_HIST` lookup while retaining `(post_scale,
        // old_weight_gen)` (`A24-2 / B24-02 / B24-03 / C24-m4`).
        if seg.target_gen == PREPRICED_TARGET_GEN {
            let vdelta = seg.start_ns;
            let phys_ns = seg.end_ns;
            if seg.cgroup_id == proc_cgid && seg.post_scale != 0 && seg.old_weight_gen != 0 {
                if best_prior.is_none_or(|(_, cur_g)| seg.old_weight_gen > cur_g) {
                    best_prior = Some((seg.post_scale, seg.old_weight_gen));
                }
            }
            if seg.slice_applied {
                placed_v = placed_v.saturating_add(vdelta);
            } else {
                unplaced_phys = unplaced_phys.saturating_add(phys_ns);
                unplaced_v = unplaced_v.saturating_add(vdelta);
            }
            return Ok(());
        }
        let phys_ns = seg
            .end_ns
            .saturating_sub(seg.start_ns)
            .saturating_add(seg.pre_zero_ns);
        if phys_ns == 0 {
            return Ok(());
        }
        let committed_match = seg.target_gen != 0
            && matches!(
                staged_info,
                Some((_, seq, true)) if seg.pub_seq == 0 || seq == seg.pub_seq
            );
        let pub_mono_ns = if committed_match {
            staged_info.unwrap().0
        } else {
            seg.end_ns
        };
        let up_to_com_gen = if seg.target_gen == 0 {
            com_gen_snap
        } else {
            com_gen_snap.min(seg.target_gen.saturating_sub(1))
        };
        let calc = compute_staged_commit_and_abort_vdeltas(
            seg.cgroup_id,
            seg.old_weight_gen,
            up_to_com_gen,
            seg.start_ns,
            seg.end_ns,
            seg.pre_zero_ns,
            pub_mono_ns,
            seg.pre_weight,
            seg.post_weight,
            seg.policy,
            seg.nice,
        )?;
        let (vdelta, reached_boundary) = if committed_match {
            (calc.v_commit, seg.end_ns >= pub_mono_ns)
        } else {
            (calc.v_abort, false)
        };
        if reached_boundary {
            any_reached_boundary = true;
            if seg.cgroup_id == proc_cgid && seg.post_scale != 0 {
                direct_post_scale = Some(seg.post_scale);
            }
        }
        if seg.cgroup_id == proc_cgid {
            if let Some((p_scale, p_gen)) = calc.prior_committed {
                if best_prior.is_none_or(|(_, cur_g)| p_gen > cur_g) {
                    best_prior = Some((p_scale, p_gen));
                }
            }
        }
        if seg.slice_applied {
            placed_v = placed_v.saturating_add(vdelta);
        } else {
            unplaced_phys = unplaced_phys.saturating_add(phys_ns);
            unplaced_v = unplaced_v.saturating_add(vdelta);
        }
        Ok(())
    };

    for &seg in batch {
        fold_one_seg(seg)?;
    }
    let mut overflow_consumed = 0usize;
    let mut cur_node = overflow_head_1;
    while let Some((seg, next_node)) = peek_unresolved_overflow_node(cur_node) {
        let matches = if seg.target_gen == PREPRICED_TARGET_GEN {
            true
        } else if seg.target_gen == 0 {
            overflow_allow_zero && overflow_zero_max_end_ns.is_none_or(|limit| seg.end_ns <= limit)
        } else {
            batch_pub_gen != 0
                && seg.target_gen == batch_pub_gen
                && effective_seg_pub_seq(seg.pub_seq, overflow_resolved_seq)
                    == overflow_group_eff_seq
        };
        if !matches {
            // If `commit_stage != 0` blocks a `target_gen == 0` segment behind
            // ANY depth of the matching overflow prefix, abort the batch BEFORE
            // mutating any state so the whole prefix stays intact and merges
            // atomically once `commit_stage` clears (`B24-05`).
            if hold_on_blocked_zero && batch_pub_gen != 0 && seg.target_gen == 0 {
                return Err(());
            }
            break;
        }
        fold_one_seg(seg)?;
        overflow_consumed += 1;
        cur_node = next_node;
    }

    if merge_pending {
        let ext = proc.exec_ext();
        let pending_committed = matches!(
            staged_info,
            Some((_, seq, true)) if seq == ext.pending_commit_seq
        );
        if ext.pending_commit_pub_mono_ns == u64::MAX {
            // Pre-sample deferred scalar obligation (`A24-1`).
            let (p_placed, p_unplaced_v, reached) = if pending_committed {
                let actual_pub_mono = staged_info.unwrap().0;
                resolve_presample_pending_commit_vdeltas(ext, actual_pub_mono)
            } else {
                (
                    ext.pending_placed_abort_vdelta_ns,
                    ext.pending_unplaced_abort_vdelta_ns,
                    false,
                )
            };
            placed_v = placed_v.saturating_add(p_placed);
            unplaced_phys = unplaced_phys.saturating_add(ext.pending_unplaced_phys_ns);
            unplaced_v = unplaced_v.saturating_add(p_unplaced_v);
            if reached {
                any_reached_boundary = true;
                if ext.pending_commit_cgid == proc.cgroup_id && ext.pending_commit_post_scale != 0 {
                    direct_post_scale = Some(ext.pending_commit_post_scale);
                }
            }
        } else {
            let p_placed = if pending_committed {
                ext.pending_placed_commit_vdelta_ns
            } else {
                ext.pending_placed_abort_vdelta_ns
            };
            let p_unplaced_v = if pending_committed {
                ext.pending_unplaced_commit_vdelta_ns
            } else {
                ext.pending_unplaced_abort_vdelta_ns
            };
            placed_v = placed_v.saturating_add(p_placed);
            unplaced_phys = unplaced_phys.saturating_add(ext.pending_unplaced_phys_ns);
            unplaced_v = unplaced_v.saturating_add(p_unplaced_v);
            if pending_committed && ext.pending_commit_max_end_ns >= ext.pending_commit_pub_mono_ns
            {
                any_reached_boundary = true;
                if ext.pending_commit_cgid == proc.cgroup_id && ext.pending_commit_post_scale != 0 {
                    direct_post_scale = Some(ext.pending_commit_post_scale);
                }
            }
            if ext.pending_prior_gen != 0 && ext.pending_prior_cgid == proc.cgroup_id {
                if best_prior.is_none_or(|(_, cur_g)| ext.pending_prior_gen > cur_g) {
                    best_prior = Some((ext.pending_prior_scale, ext.pending_prior_gen));
                }
            }
        }
    }

    let target_scale = if any_reached_boundary && target_gen != 0 {
        if let Some(scale) = direct_post_scale {
            Some(scale)
        } else {
            lookup_weight_transition_scale_retry(proc.cgroup_id, target_gen)?
        }
    } else {
        None
    };

    if merge_pending {
        let ext = proc.exec_ext_mut();
        let was_pending = ext.has_unresolved_weight_work();
        ext.pending_commit_gen = 0;
        ext.pending_commit_seq = 0;
        ext.pending_commit_cgid = 0;
        ext.pending_commit_post_scale = 0;
        ext.pending_commit_pub_mono_ns = 0;
        ext.pending_commit_max_end_ns = 0;
        ext.pending_placed_commit_vdelta_ns = 0;
        ext.pending_placed_abort_vdelta_ns = 0;
        ext.pending_unplaced_phys_ns = 0;
        ext.pending_unplaced_commit_vdelta_ns = 0;
        ext.pending_unplaced_abort_vdelta_ns = 0;
        ext.pending_prior_cgid = 0;
        ext.pending_prior_gen = 0;
        ext.pending_prior_scale = 0;
        if was_pending && !ext.has_unresolved_weight_work() {
            dec_unresolved_weight_pending();
        }
    }

    if let Some(scale) = target_scale {
        if let Some((p_scale, p_gen)) = best_prior {
            if p_gen > target_gen {
                proc.apply_eevdf_weight_scale_if_newer(p_scale, p_gen);
            } else {
                proc.apply_eevdf_weight_scale_if_newer(scale, target_gen);
            }
        } else {
            proc.apply_eevdf_weight_scale_if_newer(scale, target_gen);
        }
    } else if let Some((p_scale, p_gen)) = best_prior {
        // Install any reached committed transition strictly BEFORE saved-lag
        // clamping without ever acknowledging an aborted or unreached
        // `target_gen` (`A20-3 / B20-03 / A22-3 / B23-05`).
        proc.apply_eevdf_weight_scale_if_newer(p_scale, p_gen);
    }

    let mut expired = false;
    if placed_v > 0 {
        let _ = apply_replayed_fair_vdelta(proc, true, 0, placed_v, tick_ns, vdelta_budget);
    }
    if unplaced_phys > 0 || unplaced_v > 0 {
        expired |= apply_replayed_fair_vdelta(
            proc,
            false,
            unplaced_phys,
            unplaced_v,
            tick_ns,
            vdelta_budget,
        );
    }
    Ok((expired, overflow_consumed))
}

/// Replay any Fair/Idle execution buffered or accumulated during a
/// `CGROUP_WEIGHT_COMMIT_STAGE` window (or committed-history contention) once
/// resolvable, in strict FIFO order across inline `unresolved_segs`, `.bss`
/// `UNRESOLVED_WEIGHT_OVERFLOW`, and scalar `pending_commit_*` accumulators
/// (`A14-1 / B14-01 / C14-M1 / A21-1 / B21-02 / B21-04 / A22-1 / A22-3 /
/// B22-01..B22-03 / B23-01 / B23-04 / B23-05 / B23-07`).
///
/// Returns `true` iff replaying an unapplied unplaced segment expired the Fair slice.
#[inline]
pub fn flush_unresolved_fair_weight_exec(proc: &mut crate::process::Process, tick_ns: u64) -> bool {
    let mut budget = (i64::MAX / 4) as u64;
    flush_unresolved_fair_weight_exec_bounded(proc, tick_ns, &mut budget)
}

#[inline]
fn flush_unresolved_fair_weight_exec_bounded(
    proc: &mut crate::process::Process,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> bool {
    if !proc.exec_ext().has_unresolved_weight_work() {
        return false;
    }
    let (com_gen, commit_stage, active_seq) = crate::cgroup::weight_pub_snapshot_with_seq();
    let mut slice_expired = false;

    // 0. Strict FIFO ordering between older scalar `pending_commit_*` and any
    //    newer distinct publication queued in `unresolved_segs`/overflow
    //    (`B21-04 / A21-1 / B21-02 / A22-3 / B23-05`):
    //    - If `unresolved_segs[0]` belongs to the SAME publication OR is a
    //      trailing `target_gen == 0` committed-retry segment (`A22-3`), keep
    //      `pending_commit_*` to merge atomically with Step 1 so a single
    //      publication's saved-lag clamp is never split!
    //    - Otherwise finalize `pending_commit_*` FIRST (holding newer
    //      `unresolved_segs` intact if still in flight or contended).
    refill_inline_unresolved_segs(proc.exec_ext_mut());
    let pending_gen_0 = proc.exec_ext().pending_commit_gen;
    if pending_gen_0 != 0 {
        let pending_seq_0 = proc.exec_ext().pending_commit_seq;
        let head_matches_or_merges = {
            let ext = proc.exec_ext();
            ext.unresolved_weight_len > 0 && {
                let first = ext.unresolved_segs[0];
                first.target_gen == 0
                    || first.target_gen == PREPRICED_TARGET_GEN
                    || (first.target_gen == pending_gen_0
                        && (first.pub_seq == 0 || first.pub_seq == pending_seq_0))
            }
        };
        if !head_matches_or_merges {
            let still_in_flight = commit_stage == pending_gen_0 && active_seq == pending_seq_0;
            if still_in_flight {
                return slice_expired;
            }
            match crate::cgroup::try_weight_gen_staged_pub_info(pending_gen_0) {
                Ok(resolved_info) => {
                    match replay_unresolved_weight_batch(
                        proc,
                        &[],
                        0,
                        pending_gen_0,
                        0,
                        0,
                        false,
                        None,
                        false,
                        resolved_info,
                        true,
                        tick_ns,
                        vdelta_budget,
                    ) {
                        Ok((exp, _)) => {
                            slice_expired |= exp;
                        }
                        Err(()) => return slice_expired,
                    }
                }
                Err(()) => return slice_expired,
            }
        }
    }

    // 1. Drain contiguous publication groups across inline `unresolved_segs` +
    //    `.bss` `UNRESOLVED_WEIGHT_OVERFLOW` in strict FIFO order, allowing
    //    alternating `(batch_pub_gen, batch_eff_seq)` + `target_gen == 0` +
    //    `PREPRICED_TARGET_GEN` segments to merge atomically (`A24-3`) and
    //    holding intact if ANY blocked `target_gen == 0` sits behind the prefix
    //    at any overflow depth (`B24-05`).
    loop {
        refill_inline_unresolved_segs(proc.exec_ext_mut());
        let seg_len = (proc.exec_ext().unresolved_weight_len as usize)
            .min(crate::process::MAX_UNRESOLVED_WEIGHT_SEGS);
        if seg_len == 0 {
            break;
        }
        let first = proc.exec_ext().unresolved_segs[0];
        let pending_g = proc.exec_ext().pending_commit_gen;
        let pending_s = proc.exec_ext().pending_commit_seq;

        // If a pre-priced head sits behind a STILL-ACTIVE scalar publication,
        // hold it in strict FIFO order until the active publication finishes.
        if first.target_gen == PREPRICED_TARGET_GEN
            && pending_g != 0
            && commit_stage == pending_g
            && active_seq == pending_s
        {
            return slice_expired;
        }

        // When `first.target_gen == 0` while `commit_stage != 0`:
        // - If an older finished scalar (`pending_g != commit_stage`) sits
        //   ahead: verify `first.end_ns <= staged_pub_mono` (else hold) and
        //   fall through to the unified batch path below (`A24-3 / B24-05`).
        // - If `pending_commit_*` is empty or matches `(commit_stage, staged_seq)`:
        //   fold affected `first` into `pending_commit_*` or replay unaffected
        //   `first` immediately when `pending_g == 0` (`B23-01`).
        if first.target_gen == 0 && commit_stage != 0 {
            let Ok(Some((staged_pub_mono, staged_seq, false))) =
                crate::cgroup::try_weight_gen_staged_pub_info(commit_stage)
            else {
                return slice_expired;
            };
            if staged_seq != active_seq {
                return slice_expired;
            }
            if pending_g != 0 && !(pending_g == commit_stage && pending_s == staged_seq) {
                if first.end_ns > staged_pub_mono {
                    return slice_expired;
                }
                // Fall through to the unified finished-batch path with
                // `batch_pub_gen = pending_g`!
            } else {
                if pending_g == commit_stage
                    && pending_s == staged_seq
                    && proc.exec_ext().pending_commit_pub_mono_ns == u64::MAX
                {
                    promote_presample_pending_commit(proc, staged_pub_mono);
                }
                match crate::cgroup::weight_transition_scale_at_gen(first.cgroup_id, commit_stage) {
                    Ok(Some(post_scale)) => {
                        let first_post_weight =
                            effective_fair_weight(first.policy, first.nice, post_scale).max(1);
                        let phys = first
                            .end_ns
                            .saturating_sub(first.start_ns)
                            .saturating_add(first.pre_zero_ns);
                        let Ok(calc) = compute_staged_commit_and_abort_vdeltas(
                            first.cgroup_id,
                            first.old_weight_gen,
                            com_gen,
                            first.start_ns,
                            first.end_ns,
                            first.pre_zero_ns,
                            staged_pub_mono,
                            first.pre_weight,
                            first_post_weight,
                            first.policy,
                            first.nice,
                        ) else {
                            return slice_expired;
                        };
                        // Fold BEFORE removing `unresolved_segs[0]` so
                        // `has_unresolved_weight_work()` stays `true` continuously
                        // (`B23-04 / C23-m2`).
                        fold_into_pending_commit_totals(
                            proc,
                            commit_stage,
                            staged_seq,
                            first.cgroup_id,
                            post_scale,
                            staged_pub_mono,
                            first.end_ns,
                            first.placed,
                            phys,
                            calc.v_commit,
                            calc.v_abort,
                            calc.prior_committed,
                        );
                        let ext = proc.exec_ext_mut();
                        let remain_inline = seg_len - 1;
                        ext.unresolved_segs.copy_within(1..seg_len, 0);
                        ext.unresolved_segs[remain_inline..]
                            .fill(crate::process::UnresolvedWeightSeg::zeroed());
                        ext.unresolved_weight_len = remain_inline as u8;
                        continue;
                    }
                    Ok(None) => {
                        if pending_g != 0 {
                            return slice_expired;
                        }
                        match replay_unresolved_weight_batch(
                            proc,
                            &[first],
                            0,
                            0,
                            0,
                            0,
                            false,
                            None,
                            false,
                            None,
                            false,
                            tick_ns,
                            vdelta_budget,
                        ) {
                            Ok((exp, _)) => {
                                slice_expired |= exp;
                                let ext = proc.exec_ext_mut();
                                let was_pending = ext.has_unresolved_weight_work();
                                let remain_inline = seg_len - 1;
                                ext.unresolved_segs.copy_within(1..seg_len, 0);
                                ext.unresolved_segs[remain_inline..]
                                    .fill(crate::process::UnresolvedWeightSeg::zeroed());
                                ext.unresolved_weight_len = remain_inline as u8;
                                if was_pending && !ext.has_unresolved_weight_work() {
                                    dec_unresolved_weight_pending();
                                }
                                continue;
                            }
                            Err(()) => return slice_expired,
                        }
                    }
                    Err(()) => return slice_expired,
                }
            }
        }

        let first_is_pub = first.target_gen != 0 && first.target_gen != PREPRICED_TARGET_GEN;
        let batch_pub_gen = if first_is_pub {
            first.target_gen
        } else {
            pending_g
        };

        let info_res = if batch_pub_gen != 0 {
            crate::cgroup::try_weight_gen_staged_pub_info(batch_pub_gen)
        } else {
            Ok(None)
        };
        if info_res.is_err() {
            return slice_expired;
        }
        let resolved_info = info_res.ok().flatten();
        let resolved_seq = if batch_pub_gen == 0 {
            0
        } else {
            match resolved_info {
                Some((_, rseq, _)) => rseq,
                None if commit_stage == batch_pub_gen => active_seq,
                None => 0,
            }
        };
        let batch_eff_seq = if first_is_pub {
            effective_seg_pub_seq(first.pub_seq, resolved_seq)
        } else if batch_pub_gen != 0 {
            pending_s
        } else {
            0
        };

        let still_in_sample_window = batch_pub_gen != 0
            && commit_stage == batch_pub_gen
            && (batch_eff_seq == 0 || active_seq == batch_eff_seq)
            && resolved_info.is_none();
        if still_in_sample_window {
            return slice_expired;
        }

        // Active staged-to-scalar folding: require exact attempt identity
        // (`staged_seq == active_seq` AND `first.pub_seq` matches `staged_seq`)
        // so an aborted `S1` segment is NEVER relabeled as a newer `S2` retry
        // (`B22-03`), and never fold into a mismatched scalar accumulator
        // (`B21-04`).
        let staged_active_match = if first_is_pub {
            match resolved_info {
                Some((pub_mono_ns, staged_seq, false))
                    if commit_stage == first.target_gen
                        && staged_seq == active_seq
                        && (first.pub_seq == 0 || first.pub_seq == staged_seq) =>
                {
                    Some((pub_mono_ns, staged_seq))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some((pub_mono_ns, staged_seq)) = staged_active_match {
            if proc.exec_ext().pending_commit_gen == first.target_gen
                && proc.exec_ext().pending_commit_seq == staged_seq
                && proc.exec_ext().pending_commit_pub_mono_ns == u64::MAX
            {
                promote_presample_pending_commit(proc, pub_mono_ns);
            }
            if !can_fold_into_pending_commit(proc, first.target_gen, staged_seq) {
                return slice_expired;
            }
            let inline_g_end = {
                let ext = proc.exec_ext();
                let mut g_end = 1usize;
                while g_end < seg_len
                    && ext.unresolved_segs[g_end].target_gen == first.target_gen
                    && effective_seg_pub_seq(ext.unresolved_segs[g_end].pub_seq, resolved_seq)
                        == batch_eff_seq
                {
                    g_end += 1;
                }
                g_end
            };
            let mut batch_copy = [crate::process::UnresolvedWeightSeg::zeroed();
                crate::process::MAX_UNRESOLVED_WEIGHT_SEGS];
            batch_copy[..inline_g_end]
                .copy_from_slice(&proc.exec_ext().unresolved_segs[..inline_g_end]);
            let mut calcs =
                [(0u64, StagedVdeltaCalc::default()); crate::process::MAX_UNRESOLVED_WEIGHT_SEGS];
            for k in 0..inline_g_end {
                let seg = batch_copy[k];
                let phys = seg
                    .end_ns
                    .saturating_sub(seg.start_ns)
                    .saturating_add(seg.pre_zero_ns);
                match compute_staged_commit_and_abort_vdeltas(
                    seg.cgroup_id,
                    seg.old_weight_gen,
                    com_gen,
                    seg.start_ns,
                    seg.end_ns,
                    seg.pre_zero_ns,
                    pub_mono_ns,
                    seg.pre_weight,
                    seg.post_weight,
                    seg.policy,
                    seg.nice,
                ) {
                    Ok(calc) => calcs[k] = (phys, calc),
                    Err(()) => return slice_expired,
                }
            }
            // Fold into scalar BEFORE removing inline segments so
            // `ext.has_unresolved_weight_work()` stays continuously `true`
            // across the representation transfer and NEVER double-increments
            // `UNRESOLVED_WEIGHT_PENDING_TASKS` (`B23-04 / C23-m2`).
            for k in 0..inline_g_end {
                let seg = batch_copy[k];
                let (phys, calc) = calcs[k];
                fold_into_pending_commit_totals(
                    proc,
                    seg.target_gen,
                    staged_seq,
                    seg.cgroup_id,
                    seg.post_scale,
                    pub_mono_ns,
                    seg.end_ns,
                    seg.placed,
                    phys,
                    calc.v_commit,
                    calc.v_abort,
                    calc.prior_committed,
                );
            }
            {
                let ext = proc.exec_ext_mut();
                let remain_inline = seg_len - inline_g_end;
                ext.unresolved_segs.copy_within(inline_g_end..seg_len, 0);
                ext.unresolved_segs[remain_inline..]
                    .fill(crate::process::UnresolvedWeightSeg::zeroed());
                ext.unresolved_weight_len = remain_inline as u8;
            }
            continue;
        }

        // Unified finished-batch scan: span ANY alternating sequence of
        // `(batch_pub_gen, batch_eff_seq)`, allowed `target_gen == 0`, AND
        // `PREPRICED_TARGET_GEN` across both inline and overflow so intervening
        // unaffected `target_gen == 0` segments never split a publication's
        // saved-lag clamping (`A24-3`).
        let (allow_zero, zero_max_end_ns) = if commit_stage == 0 {
            (true, None)
        } else if let Ok(Some((staged_pub_mono, staged_seq, false))) =
            crate::cgroup::try_weight_gen_staged_pub_info(commit_stage)
        {
            if staged_seq == active_seq {
                (true, Some(staged_pub_mono))
            } else {
                (false, None)
            }
        } else {
            (false, None)
        };
        let inline_g_end = {
            let ext = proc.exec_ext();
            let mut g_end = 1usize;
            while g_end < seg_len {
                let seg = ext.unresolved_segs[g_end];
                let matches = if seg.target_gen == PREPRICED_TARGET_GEN {
                    true
                } else if seg.target_gen == 0 {
                    allow_zero && zero_max_end_ns.is_none_or(|limit| seg.end_ns <= limit)
                } else {
                    batch_pub_gen != 0
                        && seg.target_gen == batch_pub_gen
                        && effective_seg_pub_seq(seg.pub_seq, resolved_seq) == batch_eff_seq
                };
                if !matches {
                    break;
                }
                g_end += 1;
            }
            g_end
        };
        // If `commit_stage != 0` blocks a `target_gen == 0` segment behind a
        // finished publication prefix (either in inline here OR at any overflow
        // depth inside `replay_unresolved_weight_batch`), hold the entire
        // prefix intact so they still merge atomically once `commit_stage`
        // clears (`B23-05 / B24-05`).
        let hold_on_blocked_zero = batch_pub_gen != 0 && commit_stage != 0;
        if hold_on_blocked_zero
            && inline_g_end < seg_len
            && proc.exec_ext().unresolved_segs[inline_g_end].target_gen == 0
        {
            return slice_expired;
        }

        let mut batch_copy = [crate::process::UnresolvedWeightSeg::zeroed();
            crate::process::MAX_UNRESOLVED_WEIGHT_SEGS];
        batch_copy[..inline_g_end]
            .copy_from_slice(&proc.exec_ext().unresolved_segs[..inline_g_end]);
        let overflow_head_1 = if inline_g_end == seg_len {
            proc.exec_ext().unresolved_overflow_head
        } else {
            0
        };
        let merge_pending = batch_pub_gen != 0
            && pending_g == batch_pub_gen
            && (batch_eff_seq == 0 || pending_s == batch_eff_seq);
        match replay_unresolved_weight_batch(
            proc,
            &batch_copy[..inline_g_end],
            overflow_head_1,
            batch_pub_gen,
            resolved_seq,
            batch_eff_seq,
            allow_zero,
            zero_max_end_ns,
            hold_on_blocked_zero,
            resolved_info,
            merge_pending,
            tick_ns,
            vdelta_budget,
        ) {
            Ok((exp, overflow_consumed)) => {
                slice_expired |= exp;
                let ext = proc.exec_ext_mut();
                let was_pending = ext.has_unresolved_weight_work();
                let remain_inline = seg_len - inline_g_end;
                ext.unresolved_segs.copy_within(inline_g_end..seg_len, 0);
                ext.unresolved_segs[remain_inline..]
                    .fill(crate::process::UnresolvedWeightSeg::zeroed());
                ext.unresolved_weight_len = remain_inline as u8;
                consume_unresolved_overflow_prefix(ext, overflow_consumed);
                if was_pending && !ext.has_unresolved_weight_work() {
                    dec_unresolved_weight_pending();
                }
            }
            Err(()) => return slice_expired,
        }
    }

    // 2. Finalize any remaining scalar staged commit-stage totals once the
    //    publication has either committed or aborted.
    let pending_gen = proc.exec_ext().pending_commit_gen;
    if pending_gen != 0 {
        let pending_seq = proc.exec_ext().pending_commit_seq;
        let still_in_flight = commit_stage == pending_gen && active_seq == pending_seq;
        if !still_in_flight {
            if let Ok(resolved_info) = crate::cgroup::try_weight_gen_staged_pub_info(pending_gen) {
                if let Ok((exp, _)) = replay_unresolved_weight_batch(
                    proc,
                    &[],
                    0,
                    pending_gen,
                    0,
                    0,
                    false,
                    None,
                    false,
                    resolved_info,
                    true,
                    tick_ns,
                    vdelta_budget,
                ) {
                    slice_expired |= exp;
                }
            }
        }
    }

    slice_expired
}

/// Update EEVDF virtual runtime & remaining slice for `delta_ns` ending at
/// `now_mono_ns` (or `0` when unclocked), splitting across all committed
/// per-cgroup hierarchical `cpu.weight` transitions strictly newer than
/// `proc.exec_ext().weight_gen` with ZERO `CGROUP_REGISTRY` locks
/// (A4-MAJOR-03 / A5-MAJOR-02 / A6-MAJOR-01 / A6-MAJOR-02 / A7-MAJOR-01 /
/// A7-MAJOR-02 / A7-MINOR-03 / A8-MAJOR-01 / A9-MAJOR-01..05 / A10-MAJOR-01..03 /
/// B6-03 / B6-04 / B7-01 / B7-02 / B8-01 / B8-02 / B9-03..05 / B10-03..05 /
/// C6-M1 / C6-M3 / C7-M1 / C7-M2 / C8-M3 / C9-M1..M3 / C10-M2..M3 / B23-07).
#[inline]
pub fn account_fair_slice_update_at(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    now_mono_ns: u64,
    tick_ns: u64,
) -> bool {
    let mut vdelta_budget = (i64::MAX / 4) as u64;
    account_fair_slice_update_at_bounded(proc, delta_ns, now_mono_ns, tick_ns, &mut vdelta_budget)
}

#[inline]
fn account_fair_slice_update_at_bounded(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    now_mono_ns: u64,
    tick_ns: u64,
    vdelta_budget: &mut u64,
) -> bool {
    let mut slice_expired = flush_unresolved_fair_weight_exec_bounded(proc, tick_ns, vdelta_budget);
    if delta_ns == 0 {
        return slice_expired;
    }
    slice_expired |=
        account_fair_slice_update_inner(proc, delta_ns, now_mono_ns, tick_ns, 0, vdelta_budget);
    slice_expired
}

#[inline]
fn account_fair_slice_update_inner(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    now_mono_ns: u64,
    tick_ns: u64,
    min_up_to_gen: u64,
    vdelta_budget: &mut u64,
) -> bool {
    if delta_ns == 0 {
        return false;
    }
    let mut cg_gen;
    let mut commit_stage;
    let mut commit_seq;
    let old_weight_gen = proc.exec_ext().weight_gen;
    // Bounded retry loop when a concurrent publication attempt changes between
    // snapshotting `(commit_stage, commit_seq)` and reading Phase-1 `post_scale`
    // (`B22-03`).
    let mut stage_retries = 0usize;
    loop {
        (cg_gen, commit_stage, commit_seq) = crate::cgroup::weight_pub_snapshot_with_seq();
        if min_up_to_gen != 0 && crate::cgroup::weight_gen_pub_mono_ns(min_up_to_gen).is_some() {
            cg_gen = cg_gen.max(min_up_to_gen);
        }
        if now_mono_ns > 0
            && proc.cgroup_id != 0
            && commit_stage != 0
            && old_weight_gen != 0
            && old_weight_gen < commit_stage
        {
            if crate::cgroup::weight_gen_pub_mono_ns(commit_stage).is_some() {
                cg_gen = cg_gen.max(commit_stage);
                break;
            }
            match buffer_unresolved_fair_weight_exec(
                proc,
                delta_ns,
                now_mono_ns,
                cg_gen,
                commit_stage,
                commit_seq,
                true,
                tick_ns,
                vdelta_budget,
            ) {
                BufferStageOutcome::Handled(exp) => return exp,
                BufferStageOutcome::Contended => {
                    if let Ok(exp) = buffer_contended_committed_fair_exec(
                        proc,
                        delta_ns,
                        now_mono_ns,
                        true,
                        tick_ns,
                        vdelta_budget,
                    ) {
                        return exp;
                    }
                    break;
                }
                BufferStageOutcome::RetrySnapshot if stage_retries < 4 => {
                    stage_retries += 1;
                    core::hint::spin_loop();
                    continue;
                }
                BufferStageOutcome::RetrySnapshot => {
                    if let Ok(exp) = buffer_contended_committed_fair_exec(
                        proc,
                        delta_ns,
                        now_mono_ns,
                        true,
                        tick_ns,
                        vdelta_budget,
                    ) {
                        return exp;
                    }
                    break;
                }
                BufferStageOutcome::Unaffected => break,
            }
        }
        break;
    }

    // If earlier unresolved work is still queued (e.g. retained under transient
    // `WEIGHT_HIST` contention), preserve newly arriving execution in FIFO
    // order rather than charging at the stale cached weight (`A21-1 / B21-02`).
    if now_mono_ns > 0 && proc.cgroup_id != 0 && proc.exec_ext().has_unresolved_weight_work() {
        if let Ok(exp) = buffer_contended_committed_fair_exec(
            proc,
            delta_ns,
            now_mono_ns,
            true,
            tick_ns,
            vdelta_budget,
        ) {
            return exp;
        }
    }

    let mut slice_expired = false;

    if now_mono_ns > 0 && old_weight_gen != 0 && old_weight_gen < cg_gen && proc.cgroup_id != 0 {
        let mut transitions = [crate::cgroup::WeightTransition::default(); 16];
        let (n, complete) = match crate::cgroup::try_collect_weight_transitions_after(
            proc.cgroup_id,
            old_weight_gen,
            cg_gen,
            &mut transitions,
        ) {
            Ok(res) => res,
            Err(()) => {
                if let Ok(exp) = buffer_contended_committed_fair_exec(
                    proc,
                    delta_ns,
                    now_mono_ns,
                    true,
                    tick_ns,
                    vdelta_budget,
                ) {
                    return exp;
                }
                (0, false)
            }
        };
        if n > 0 {
            let start_ns = now_mono_ns.saturating_sub(delta_ns);
            let mut extra_pre_zero = delta_ns.saturating_sub(now_mono_ns);
            let mut cursor_ns = start_ns;
            let mut saw_future_transition = false;
            let policy = proc.sched_policy;
            let nice = proc.nice.clamp(-20, 19) as i8;
            for tr in &transitions[..n] {
                let cur_w = proc.eevdf.weight.max(1);
                let next_tr_w = effective_fair_weight(policy, nice, tr.new_scale).max(1);
                if tr.pub_mono_ns <= cursor_ns {
                    if extra_pre_zero > 0 && next_tr_w != cur_w {
                        slice_expired |= account_fair_exec_with_graduation_bounded(
                            proc,
                            core::mem::take(&mut extra_pre_zero),
                            vdelta_budget,
                        );
                    }
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else if tr.pub_mono_ns < now_mono_ns {
                    if next_tr_w != cur_w {
                        let seg = tr
                            .pub_mono_ns
                            .saturating_sub(cursor_ns)
                            .saturating_add(core::mem::take(&mut extra_pre_zero));
                        if seg > 0 {
                            slice_expired |=
                                account_fair_exec_with_graduation_bounded(proc, seg, vdelta_budget);
                        }
                        cursor_ns = tr.pub_mono_ns;
                    }
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else if tr.pub_mono_ns == now_mono_ns {
                    // Charge up to `now_mono_ns`, install this transition, and
                    // CONTINUE scanning remaining entries so coincident
                    // `now_mono_ns` transitions are installed and future
                    // transitions still set `saw_future_transition` (`A21-3 /
                    // B21-01`).
                    let seg = now_mono_ns
                        .saturating_sub(cursor_ns)
                        .saturating_add(core::mem::take(&mut extra_pre_zero));
                    if seg > 0 {
                        slice_expired |=
                            account_fair_exec_with_graduation_bounded(proc, seg, vdelta_budget);
                    }
                    cursor_ns = now_mono_ns;
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else {
                    let seg = now_mono_ns
                        .saturating_sub(cursor_ns)
                        .saturating_add(core::mem::take(&mut extra_pre_zero));
                    if seg > 0 {
                        slice_expired |=
                            account_fair_exec_with_graduation_bounded(proc, seg, vdelta_budget);
                    }
                    // Future transition strictly after `now_mono_ns`: keep
                    // `weight_gen < tr.gen` so the subsequent post-boundary
                    // interval still observes and splits on `tr`!
                    saw_future_transition = true;
                    cursor_ns = now_mono_ns;
                    break;
                }
            }
            let rem = now_mono_ns
                .saturating_sub(cursor_ns)
                .saturating_add(core::mem::take(&mut extra_pre_zero));
            if rem > 0 {
                slice_expired |=
                    account_fair_exec_with_graduation_bounded(proc, rem, vdelta_budget);
            }
            if !saw_future_transition {
                if complete {
                    proc.exec_ext_mut().weight_gen = cg_gen;
                } else if let Some((cg_scale, com_gen)) =
                    crate::cgroup::try_effective_committed_cpu_weight_scale(proc.cgroup_id)
                {
                    // Bounded refresh (B8-02): never acknowledge a generation
                    // newer than `cg_gen` whose transition was not inspected!
                    if com_gen <= cg_gen {
                        proc.apply_eevdf_weight_scale_if_newer(cg_scale, com_gen);
                    }
                }
            }
            let ticks_div = tick_ns.max(1);
            proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
            return slice_expired;
        } else if complete {
            // `CGROUP_WEIGHT_COMMITTED_GEN` advanced only for UNRELATED cgroups:
            // every affected cgroup's dedicated history slot is populated before
            // commit, so `(0, true)` guarantees no committed transition affected
            // `proc.cgroup_id`.
            proc.exec_ext_mut().weight_gen = cg_gen;
        }
    }

    slice_expired = account_fair_exec_with_graduation_bounded(proc, delta_ns, vdelta_budget);
    // Bounded refresh (B8-02): only initialize uninitialized `weight_gen == 0`
    // or unclocked compatibility calls (`now_mono_ns == 0`). Clocked calls with
    // `old_weight_gen != 0` MUST NEVER perform an unbounded post-accounting
    // `refresh_eevdf_weight()` that could jump over a concurrently committed
    // `G+1` without splitting on its `pub_mono_ns`.
    if old_weight_gen == 0 || now_mono_ns == 0 {
        proc.refresh_eevdf_weight();
    }
    let ticks_div = tick_ns.max(1);
    proc.time_slice = (proc.eevdf.slice_remaining_ns / ticks_div).max(1) as u32;
    slice_expired
}

/// Update EEVDF virtual runtime & remaining slice for `delta_ns` without a
/// monotonic endpoint (compatibility wrapper for unit tests).
#[inline]
pub fn account_fair_slice_update(
    proc: &mut crate::process::Process,
    delta_ns: u64,
    tick_ns: u64,
) -> bool {
    account_fair_slice_update_at(proc, delta_ns, 0, tick_ns)
}

/// Record unplaced Fair execution (`needs_vruntime_place == true`), splitting
/// across all committed per-cgroup hierarchical `cpu.weight` transitions with
/// ZERO `CGROUP_REGISTRY` locks so pre-change and post-change service keep
/// exact execution-time weights (A3-MAJOR-02 / B3-05 / A6-MAJOR-01 /
/// A6-MAJOR-02 / A7-MAJOR-01 / A7-MAJOR-02 / A8-MAJOR-01 / A9-MAJOR-01..05 /
/// B6-03 / B6-04 / B7-01 / B7-02 / B8-01 / B9-03..05 / C6-M1 / C6-M3 / C7-M1 /
/// C7-M2 / C8-M3 / C9-M1..M3).
#[inline]
fn record_unplaced_fair_exec_at(
    proc: &mut crate::process::Process,
    fair_delta_ns: u64,
    now_mono_ns: u64,
) {
    let _ = flush_unresolved_fair_weight_exec(proc, 1_000_000);
    if fair_delta_ns == 0 {
        return;
    }
    record_unplaced_fair_exec_inner(proc, fair_delta_ns, now_mono_ns, 0);
}

#[inline]
fn record_unplaced_fair_exec_inner(
    proc: &mut crate::process::Process,
    fair_delta_ns: u64,
    now_mono_ns: u64,
    min_up_to_gen: u64,
) {
    if fair_delta_ns == 0 {
        return;
    }
    let mut cg_gen;
    let mut commit_stage;
    let mut commit_seq;
    let old_weight_gen = proc.exec_ext().weight_gen;
    let mut unplaced_vbudget = (i64::MAX / 4) as u64;
    let mut stage_retries = 0usize;
    loop {
        (cg_gen, commit_stage, commit_seq) = crate::cgroup::weight_pub_snapshot_with_seq();
        if min_up_to_gen != 0 && crate::cgroup::weight_gen_pub_mono_ns(min_up_to_gen).is_some() {
            cg_gen = cg_gen.max(min_up_to_gen);
        }
        if now_mono_ns > 0
            && proc.cgroup_id != 0
            && commit_stage != 0
            && old_weight_gen != 0
            && old_weight_gen < commit_stage
        {
            if crate::cgroup::weight_gen_pub_mono_ns(commit_stage).is_some() {
                cg_gen = cg_gen.max(commit_stage);
                break;
            }
            match buffer_unresolved_fair_weight_exec(
                proc,
                fair_delta_ns,
                now_mono_ns,
                cg_gen,
                commit_stage,
                commit_seq,
                false,
                1_000_000,
                &mut unplaced_vbudget,
            ) {
                BufferStageOutcome::Handled(_) => return,
                BufferStageOutcome::Contended => {
                    if buffer_contended_committed_fair_exec(
                        proc,
                        fair_delta_ns,
                        now_mono_ns,
                        false,
                        1_000_000,
                        &mut unplaced_vbudget,
                    )
                    .is_ok()
                    {
                        return;
                    }
                    break;
                }
                BufferStageOutcome::RetrySnapshot if stage_retries < 4 => {
                    stage_retries += 1;
                    core::hint::spin_loop();
                    continue;
                }
                BufferStageOutcome::RetrySnapshot => {
                    if buffer_contended_committed_fair_exec(
                        proc,
                        fair_delta_ns,
                        now_mono_ns,
                        false,
                        1_000_000,
                        &mut unplaced_vbudget,
                    )
                    .is_ok()
                    {
                        return;
                    }
                    break;
                }
                BufferStageOutcome::Unaffected => break,
            }
        }
        break;
    }
    if now_mono_ns > 0 && proc.cgroup_id != 0 && proc.exec_ext().has_unresolved_weight_work() {
        if buffer_contended_committed_fair_exec(
            proc,
            fair_delta_ns,
            now_mono_ns,
            false,
            1_000_000,
            &mut unplaced_vbudget,
        )
        .is_ok()
        {
            return;
        }
    }
    if now_mono_ns > 0 && old_weight_gen != 0 && old_weight_gen < cg_gen && proc.cgroup_id != 0 {
        let mut transitions = [crate::cgroup::WeightTransition::default(); 16];
        let (n, complete) = match crate::cgroup::try_collect_weight_transitions_after(
            proc.cgroup_id,
            old_weight_gen,
            cg_gen,
            &mut transitions,
        ) {
            Ok(res) => res,
            Err(()) => {
                if buffer_contended_committed_fair_exec(
                    proc,
                    fair_delta_ns,
                    now_mono_ns,
                    false,
                    1_000_000,
                    &mut unplaced_vbudget,
                )
                .is_ok()
                {
                    return;
                }
                (0, false)
            }
        };
        if n > 0 {
            let start_ns = now_mono_ns.saturating_sub(fair_delta_ns);
            let mut extra_pre_zero = fair_delta_ns.saturating_sub(now_mono_ns);
            let mut cursor_ns = start_ns;
            let mut vdelta_total = 0u64;
            let mut saw_future_transition = false;
            let policy = proc.sched_policy;
            let nice = proc.nice.clamp(-20, 19) as i8;
            for tr in &transitions[..n] {
                let cur_w = proc.eevdf.weight.max(1);
                let next_tr_w = effective_fair_weight(policy, nice, tr.new_scale).max(1);
                if tr.pub_mono_ns <= cursor_ns {
                    if extra_pre_zero > 0 && next_tr_w != cur_w {
                        vdelta_total = vdelta_total.saturating_add(calc_delta_fair(
                            core::mem::take(&mut extra_pre_zero),
                            cur_w,
                        ));
                    }
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else if tr.pub_mono_ns < now_mono_ns {
                    if next_tr_w != cur_w {
                        let seg = tr
                            .pub_mono_ns
                            .saturating_sub(cursor_ns)
                            .saturating_add(core::mem::take(&mut extra_pre_zero));
                        if seg > 0 {
                            vdelta_total = vdelta_total.saturating_add(calc_delta_fair(seg, cur_w));
                        }
                        cursor_ns = tr.pub_mono_ns;
                    }
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else if tr.pub_mono_ns == now_mono_ns {
                    let seg = now_mono_ns
                        .saturating_sub(cursor_ns)
                        .saturating_add(core::mem::take(&mut extra_pre_zero));
                    if seg > 0 {
                        vdelta_total = vdelta_total.saturating_add(calc_delta_fair(seg, cur_w));
                    }
                    cursor_ns = now_mono_ns;
                    proc.apply_eevdf_weight_scale_if_newer(tr.new_scale, tr.gen);
                } else {
                    let seg = now_mono_ns
                        .saturating_sub(cursor_ns)
                        .saturating_add(core::mem::take(&mut extra_pre_zero));
                    if seg > 0 {
                        vdelta_total = vdelta_total.saturating_add(calc_delta_fair(seg, cur_w));
                    }
                    saw_future_transition = true;
                    cursor_ns = now_mono_ns;
                    break;
                }
            }
            let rem = now_mono_ns
                .saturating_sub(cursor_ns)
                .saturating_add(core::mem::take(&mut extra_pre_zero));
            if rem > 0 {
                let w = proc.eevdf.weight.max(1);
                vdelta_total = vdelta_total.saturating_add(calc_delta_fair(rem, w));
            }
            if !saw_future_transition && complete {
                proc.exec_ext_mut().weight_gen = cg_gen;
            }
            let ext = proc.exec_ext_mut();
            ext.unplaced_fair_exec_ns = ext.unplaced_fair_exec_ns.saturating_add(fair_delta_ns);
            ext.unplaced_fair_vruntime_ns =
                ext.unplaced_fair_vruntime_ns.saturating_add(vdelta_total);
            return;
        } else if complete {
            proc.exec_ext_mut().weight_gen = cg_gen;
        }
    }
    let exec_weight = proc.eevdf.weight.max(1);
    let vdelta = calc_delta_fair(fair_delta_ns, exec_weight);
    let ext = proc.exec_ext_mut();
    ext.unplaced_fair_exec_ns = ext.unplaced_fair_exec_ns.saturating_add(fair_delta_ns);
    ext.unplaced_fair_vruntime_ns = ext.unplaced_fair_vruntime_ns.saturating_add(vdelta);
}

/// Returns `true` when `proc` holds any deferred cgroup debt (quota-bearing,
/// usage-only, or mode-only attribution) awaiting non-blocking retry.
#[inline]
pub fn has_pending_cgroup_debt(proc: &crate::process::Process) -> bool {
    let ext = proc.exec_ext();
    (proc.cpu_quota_debt_cgid == proc.cgroup_id
        && (proc.cpu_quota_debt_ns > 0 || ext.cpu_usage_debt_ns > 0))
        || ext.mode_debt_user_ns > 0
        || ext.mode_debt_sys_ns > 0
}

/// Record whether an actively armed PI-boosted Fair/Idle task is currently
/// executing in its Fair/Idle fallback class due to RT bandwidth throttling
/// (`exec_pi_fallback_until_ns = until_ns`), or `0` otherwise (A3-MAJOR-03).
/// Also revalidates placed Fair/Idle residual virtual deadlines when entering
/// Fair fallback (A4-MAJOR-04).
#[inline]
pub fn refresh_pi_fallback_exec_state(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    rt_now_ns: u64,
) {
    // Saturated timestamp (`u64::MAX`) cannot satisfy `until > rt_now_ns`;
    // release any existing handle immediately without pinning a fresh slot
    // (B17-06).
    if rt_now_ns == u64::MAX {
        clear_pi_fallback_exec_state(proc);
        return;
    }
    let effective = proc.sched_class();
    let base = classify_task(proc.sched_policy, false);
    if effective == SchedClass::RealTime && base != SchedClass::RealTime {
        let prev_until = proc.exec_ext().exec_pi_fallback_until_ns;
        let prev_handle = proc.exec_ext().exec_pi_fallback_rt_epoch;
        let mut chosen: (u64, u64, bool) = (0, 0, false); // (until, handle, newly_pinned)
        for _ in 0..4 {
            let (cfg, coherent_zero_slot) = read_rt_cfg_and_zero_rt_slot(prev_handle);
            let prev_eff = if prev_until != 0 {
                resolve_pi_fallback_until_with_zero_slot(
                    cpu_id,
                    prev_until,
                    prev_handle,
                    &cfg,
                    coherent_zero_slot,
                )
            } else {
                0
            };
            // Preserve an unsettled historical fallback prefix `prev_eff > rt_now_ns`
            // — including an existing finite per-CPU throttle continuously
            // extended to `u64::MAX` when refreshing at `rt_now_ns < zero_rt_start`
            // so pre-zero-runtime historical settlement never discards `[5.5, 6)`
            // while previously eligible tasks still respect `rt_now_ns < zero_rt_start`
            // (A15-5 / B15-03 / A17-4 / A18-3 / B18-02 / C18-M2).
            if prev_eff > rt_now_ns
                && (prev_eff != u64::MAX
                    || (prev_until != u64::MAX
                        && (prev_handle == 0 || (prev_handle & PI_FB_ZERO_RT_BIT) == 0)
                        && cfg.cfg_epoch_since_ns != 0
                        && rt_now_ns < cfg.cfg_epoch_since_ns))
            {
                let kept_until = if prev_eff == u64::MAX {
                    prev_until
                } else {
                    prev_eff
                };
                chosen = (kept_until, prev_handle, false);
                break;
            }
            if cfg.runtime_us == 0 {
                // Enforce the pre-zero-runtime boundary consistently across ALL
                // refresh paths (settlement, PI boost, sched_setscheduler, arm)
                // when no fallback episode is active at `rt_now_ns` so historical
                // timestamps strictly before `cfg.cfg_epoch_since_ns` never
                // backdate Fair fallback (A16-3 / A17-6 / B17-04).
                if cfg.cfg_epoch_since_ns != 0 && rt_now_ns < cfg.cfg_epoch_since_ns {
                    chosen = (0, 0, false);
                    break;
                }
                let zh = cfg.zero_rt_handle;
                if zh == prev_handle && zh != 0 {
                    chosen = (u64::MAX, zh, false);
                    break;
                }
                if zh != 0 && try_pin_pi_fallback_handle(zh) {
                    chosen = (u64::MAX, zh, true);
                    break;
                }
                if zh == 0 {
                    chosen = (u64::MAX, 0, false);
                    break;
                }
                core::hint::spin_loop();
                continue;
            }
            if cfg.runtime_us > 0
                && cpu_id < cpu_local::MAX_CPUS
                && !RT_BW_WINDOWS[cpu_id]
                    .reset_pending
                    .load(AtomicOrdering::Acquire)
            {
                let (live_until, live_handle, live_consumed) = rt_bandwidth_live_throttle(cpu_id);
                if live_until > rt_now_ns && live_handle != 0 {
                    let effective_live_until = if cfg.pending_raise_since_ns != 0
                        && live_consumed < (cfg.runtime_us as u64).saturating_mul(1_000)
                    {
                        live_until.min(cfg.pending_raise_since_ns)
                    } else {
                        live_until
                    };
                    if effective_live_until <= rt_now_ns {
                        chosen = (0, 0, false);
                        break;
                    }
                    if live_handle == prev_handle {
                        chosen = (effective_live_until, live_handle, false);
                        break;
                    }
                    if try_pin_pi_fallback_handle(live_handle) {
                        chosen = (effective_live_until, live_handle, true);
                        break;
                    }
                    core::hint::spin_loop();
                    continue;
                }
            }
            chosen = (0, 0, false);
            break;
        }
        let (until, new_handle, newly_pinned) = chosen;
        if until > rt_now_ns {
            let was_zero = prev_until == 0;
            {
                let ext = proc.exec_ext_mut();
                ext.exec_pi_fallback_until_ns = until;
                ext.exec_pi_fallback_rt_epoch = new_handle;
            }
            if new_handle != prev_handle {
                release_pi_fallback_handle(prev_handle);
            }
            if was_zero
                && matches!(base, SchedClass::Fair | SchedClass::Idle)
                && !proc.eevdf.needs_vruntime_place
            {
                proc.refresh_eevdf_weight();
                proc.eevdf.slice_remaining_ns =
                    proc.eevdf.slice_remaining_ns.min(proc.eevdf.slice_ns);
                proc.eevdf.recompute_vdeadline_for_remaining();
            }
            return;
        }
        if newly_pinned {
            release_pi_fallback_handle(new_handle);
        }
    }
    clear_pi_fallback_exec_state(proc);
}

/// Finalize any remaining remotely credited unclassified ticks and remote
/// cgroup mode nanoseconds after owner tick samples have already been drained
/// during process exit, WITHOUT disarming `proc.eevdf`'s active execution clock
/// so `last_live` cleanup remains metered while EVERY exiting member's
/// `ThreadGroup::record_acct_member_ticks` snapshot includes resolved remote
/// ticks (A7-MINOR-01 / B7-04).
#[inline]
pub fn finalize_remote_unclassified_for_exit_locked(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    tick_ns: u64,
) {
    reconcile_ticks_for_credited_with_samples(proc, 0, 0, 0, true);
    reconcile_remote_unclassified_cgroup_mode(proc, cpu_id, tick_ns, 0, 0, true);
    let ext = proc.exec_ext_mut();
    ext.cpu_quota_unclassified_debt_ns = 0;
    ext.cpu_usage_unclassified_debt_ns = 0;
    ext.mode_peeked_user_samples = 0;
    ext.mode_peeked_sys_samples = 0;
}

/// Disarm `proc`'s execution clock on switch-out from `cpu_id`, finalizing any
/// remaining remotely settled unclassified ticks/cgroup duration cleanly once
/// all local deferred `TICK_DEBT` has been drained (B4-03 / B4-04).
#[inline]
pub fn disarm_task_exec_on_switch_out(proc: &mut crate::process::Process, cpu_id: usize) {
    let _ = flush_unresolved_fair_weight_exec(proc, 1_000_000);
    reconcile_ticks_for_credited_with_samples(proc, 0, 0, 0, true);
    reconcile_remote_unclassified_cgroup_mode(proc, cpu_id, 1_000_000, 0, 0, true);
    proc.eevdf.disarm_exec();
    clear_pi_fallback_exec_state(proc);
    {
        let ext = proc.exec_ext_mut();
        // Finalize any remaining unclassified quota/usage debt from this
        // completed dispatch so later retries repay exact total/sys split
        // without re-creating `remote_unclassified_ns` for a future dispatch
        // (A6-MINOR-02 / B6-02).
        ext.cpu_quota_unclassified_debt_ns = 0;
        ext.cpu_usage_unclassified_debt_ns = 0;
        ext.mode_peeked_user_samples = 0;
        ext.mode_peeked_sys_samples = 0;
    }
    proc.remote_unclassified_ticks = 0;
}

/// Arm `proc`'s execution clock on `cpu_id` and record its PI-fallback
/// execution state at dispatch time (A3-MAJOR-03).
#[inline]
pub fn arm_task_exec(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_mono_ns: u64,
    rt_now_ns: u64,
) {
    proc.eevdf.arm_exec(now_mono_ns);
    refresh_pi_fallback_exec_state(proc, cpu_id, rt_now_ns);
}

/// Coherently read `RT_BW_CFG` and, if `prev_handle` addresses a global
/// `ZERO_RT_HIST` slot, that slot's `(id, ended, ended_ns)` under ONE single
/// `RT_BW_CFG.seq` seqlock snapshot (`A18-4`).
#[inline]
fn read_rt_cfg_and_zero_rt_slot(prev_handle: u64) -> (RtCfgSnapshot, Option<(u64, bool, u64)>) {
    let want_zero_slot = if prev_handle != 0 && (prev_handle & PI_FB_ZERO_RT_BIT) != 0 {
        let slot_idx = ((prev_handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
        (slot_idx < ZERO_RT_HIST_CAP).then_some(slot_idx)
    } else {
        None
    };
    loop {
        let s1 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let cfg = RtCfgSnapshot {
            period_us: RT_BW_CFG.period_us.load(AtomicOrdering::Relaxed),
            runtime_us: RT_BW_CFG.runtime_us.load(AtomicOrdering::Relaxed),
            cfg_epoch: RT_BW_CFG.cfg_epoch.load(AtomicOrdering::Relaxed),
            cfg_epoch_since_ns: RT_BW_CFG.cfg_epoch_since_ns.load(AtomicOrdering::Relaxed),
            zero_rt_handle: RT_BW_CFG.zero_rt_handle.load(AtomicOrdering::Relaxed),
            pending_raise_since_ns: RT_BW_CFG
                .pending_raise_since_ns
                .load(AtomicOrdering::Relaxed),
        };
        let zslot = want_zero_slot.map(|idx| {
            let slot = &ZERO_RT_HIST[idx];
            (
                slot.id.load(AtomicOrdering::Relaxed),
                slot.ended.load(AtomicOrdering::Relaxed),
                slot.ended_ns.load(AtomicOrdering::Relaxed),
            )
        });
        core::sync::atomic::fence(AtomicOrdering::Acquire);
        let s2 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if s1 == s2 {
            return (cfg, zslot);
        }
        core::hint::spin_loop();
    }
}

/// Capacity for raw overlapping Fair/Idle fallback intervals on the PI-boosted
/// slow path: every `ZERO_RT_HIST` slot (`ZERO_RT_HIST_CAP = 72`) plus up to 1
/// latched fallback interval and 1 unallocated active zero-runtime fallback, so
/// disjoint intervals NEVER overflow or merge across intervening RT gaps
/// (`A18-1 / B18-01 / C18-M1`).
const MAX_PI_RAW_SEGS: usize = ZERO_RT_HIST_CAP + 2;

/// Cold PI-boosted Fair/Idle timeline partitioner (`#[inline(never)]` so the
/// common non-PI fast path allocates ZERO stack array).
///
/// Captures `RT_BW_CFG`, any latched `ZERO_RT_HIST` handle, and ALL overlapping
/// `ZERO_RT_HIST` intervals inside ONE single `RT_BW_CFG.seq` seqlock snapshot
/// (`A18-4`), unions them with any per-CPU latched fallback, sorts and merges
/// touching/overlapping intervals in place without EVER bridging an RT gap
/// (`A18-1 / B18-01 / C18-M1`), and streams every disjoint `(end_ns, seg_ns)`
/// RT complement and Fair/Idle segment in strict chronological order while
/// preserving `sum(rt) + sum(fair) == delta_ns` even when `delta_ns > now_rt_ns`
/// or `now_rt_ns == 0`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_pi_fallback_segments_slow<FRt, FFair>(
    cpu_id: usize,
    now_rt_ns: u64,
    delta_ns: u64,
    base: SchedClass,
    fallback_until: u64,
    fallback_handle: u64,
    mut on_rt: FRt,
    mut on_fair: FFair,
) -> SchedClass
where
    FRt: FnMut(u64, u64),
    FFair: FnMut(u64, u64),
{
    if now_rt_ns == 0 {
        let (cfg, zslot) = read_rt_cfg_and_zero_rt_slot(fallback_handle);
        let in_fair = if fallback_until != 0 {
            resolve_pi_fallback_until_with_zero_slot(
                cpu_id,
                fallback_until,
                fallback_handle,
                &cfg,
                zslot,
            ) > 0
        } else {
            cfg.runtime_us == 0 || (cfg.runtime_us > 0 && rt_bandwidth_is_throttled(cpu_id, 0))
        };
        if in_fair {
            on_fair(0, delta_ns);
            return base;
        } else {
            on_rt(0, delta_ns);
            return SchedClass::RealTime;
        }
    }

    let start_ns = now_rt_ns.saturating_sub(delta_ns);
    let pre_zero_ns = delta_ns.saturating_sub(now_rt_ns);
    let mut raw_fair = [(0u64, 0u64); MAX_PI_RAW_SEGS];

    let want_zero_slot = if fallback_handle != 0 && (fallback_handle & PI_FB_ZERO_RT_BIT) != 0 {
        let slot_idx = ((fallback_handle >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
        (slot_idx < ZERO_RT_HIST_CAP).then_some(slot_idx)
    } else {
        None
    };

    // Single coherent `RT_BW_CFG.seq` snapshot of configuration, latched zero-rt
    // slot (if any), and ALL overlapping `ZERO_RT_HIST` intervals (A18-4).
    let (cfg, coherent_zero_slot, mut raw_len) = loop {
        let s1 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let cfg = RtCfgSnapshot {
            period_us: RT_BW_CFG.period_us.load(AtomicOrdering::Relaxed),
            runtime_us: RT_BW_CFG.runtime_us.load(AtomicOrdering::Relaxed),
            cfg_epoch: RT_BW_CFG.cfg_epoch.load(AtomicOrdering::Relaxed),
            cfg_epoch_since_ns: RT_BW_CFG.cfg_epoch_since_ns.load(AtomicOrdering::Relaxed),
            zero_rt_handle: RT_BW_CFG.zero_rt_handle.load(AtomicOrdering::Relaxed),
            pending_raise_since_ns: RT_BW_CFG
                .pending_raise_since_ns
                .load(AtomicOrdering::Relaxed),
        };
        let zslot = want_zero_slot.map(|idx| {
            let slot = &ZERO_RT_HIST[idx];
            (
                slot.id.load(AtomicOrdering::Relaxed),
                slot.ended.load(AtomicOrdering::Relaxed),
                slot.ended_ns.load(AtomicOrdering::Relaxed),
            )
        });
        let mut n = 0usize;
        if ZERO_RT_HIST_NONEMPTY.load(AtomicOrdering::Relaxed) {
            for slot in &ZERO_RT_HIST {
                if slot.id.load(AtomicOrdering::Relaxed) == 0 {
                    continue;
                }
                let z_start = slot.start_ns.load(AtomicOrdering::Relaxed);
                let z_end = if slot.ended.load(AtomicOrdering::Relaxed) {
                    slot.ended_ns.load(AtomicOrdering::Relaxed)
                } else {
                    u64::MAX
                };
                if z_end <= z_start {
                    continue;
                }
                if z_start < now_rt_ns && z_end > start_ns {
                    let cs = z_start.max(start_ns);
                    let ce = z_end.min(now_rt_ns);
                    if cs < ce {
                        raw_fair[n] = (cs, ce);
                        n += 1;
                    }
                }
            }
        }
        core::sync::atomic::fence(AtomicOrdering::Acquire);
        let s2 = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
        if s1 == s2 {
            break (cfg, zslot, n);
        }
        core::hint::spin_loop();
    };

    if fallback_until != 0 {
        let eff_until = resolve_pi_fallback_until_with_zero_slot(
            cpu_id,
            fallback_until,
            fallback_handle,
            &cfg,
            coherent_zero_slot,
        );
        if eff_until > start_ns {
            raw_fair[raw_len] = (start_ns, eff_until.min(now_rt_ns));
            raw_len += 1;
        }
    } else if cfg.runtime_us > 0
        && cpu_id < cpu_local::MAX_CPUS
        && !RT_BW_WINDOWS[cpu_id]
            .reset_pending
            .load(AtomicOrdering::Acquire)
        && rt_bandwidth_effective_live_until(cpu_id, &cfg) > now_rt_ns
    {
        raw_fair[raw_len] = (start_ns, now_rt_ns);
        raw_len += 1;
    }

    if cfg.runtime_us == 0 && cfg.zero_rt_handle == 0 {
        let zs = cfg.cfg_epoch_since_ns.max(start_ns);
        if zs < now_rt_ns {
            raw_fair[raw_len] = (zs, now_rt_ns);
            raw_len += 1;
        }
    }

    if raw_len == 0 {
        on_rt(now_rt_ns, delta_ns);
        return SchedClass::RealTime;
    }

    // Insertion sort by segment start in place.
    for i in 1..raw_len {
        let key = raw_fair[i];
        let mut j = i;
        while j > 0 && raw_fair[j - 1].0 > key.0 {
            raw_fair[j] = raw_fair[j - 1];
            j -= 1;
        }
        raw_fair[j] = key;
    }

    // Merge overlapping or touching Fair/Idle intervals in place (NEVER bridges
    // any gap `s > prev_e`).
    let mut merged_len = 0usize;
    for i in 0..raw_len {
        let (s, e) = raw_fair[i];
        if s >= e {
            continue;
        }
        if merged_len > 0 && s <= raw_fair[merged_len - 1].1 {
            raw_fair[merged_len - 1].1 = raw_fair[merged_len - 1].1.max(e);
        } else {
            raw_fair[merged_len] = (s, e);
            merged_len += 1;
        }
    }

    if merged_len == 0 {
        on_rt(now_rt_ns, delta_ns);
        return SchedClass::RealTime;
    }

    let mut cursor = start_ns;
    let mut rem_pre_zero = pre_zero_ns;
    for &(fs, fe) in &raw_fair[..merged_len] {
        if fs > cursor {
            let mut seg_ns = fs - cursor;
            if rem_pre_zero > 0 {
                seg_ns = seg_ns.saturating_add(rem_pre_zero);
                rem_pre_zero = 0;
            }
            on_rt(fs, seg_ns);
        }
        let mut seg_ns = fe - fs;
        if rem_pre_zero > 0 {
            seg_ns = seg_ns.saturating_add(rem_pre_zero);
            rem_pre_zero = 0;
        }
        on_fair(fe, seg_ns);
        cursor = fe;
    }
    if cursor < now_rt_ns {
        let mut seg_ns = now_rt_ns - cursor;
        if rem_pre_zero > 0 {
            seg_ns = seg_ns.saturating_add(rem_pre_zero);
        }
        on_rt(now_rt_ns, seg_ns);
    }

    if raw_fair[merged_len - 1].1 == now_rt_ns {
        base
    } else {
        SchedClass::RealTime
    }
}

/// Partition an execution interval `[now_rt_ns - delta_ns, now_rt_ns)` into
/// exact chronological RT and Fair/Idle `(end_ns, seg_ns)` segments, taking a
/// zero-stack fast path for all non-PI-boosted tasks and delegating PI-boosted
/// Fair/Idle tasks to [`dispatch_pi_fallback_segments_slow`].
#[inline]
#[allow(clippy::too_many_arguments)]
fn for_each_pi_fallback_segment<FRt, FFair>(
    policy: u32,
    effective: SchedClass,
    fallback_until: u64,
    fallback_handle: u64,
    cpu_id: usize,
    now_rt_ns: u64,
    delta_ns: u64,
    mut on_rt: FRt,
    mut on_fair: FFair,
) -> SchedClass
where
    FRt: FnMut(u64, u64),
    FFair: FnMut(u64, u64),
{
    let base = classify_task(policy, false);
    if delta_ns == 0 {
        return dispatch_class(policy, effective, cpu_id, now_rt_ns)
            .unwrap_or(SchedClass::RealTime);
    }
    if effective == SchedClass::RealTime && base != SchedClass::RealTime {
        return dispatch_pi_fallback_segments_slow(
            cpu_id,
            now_rt_ns,
            delta_ns,
            base,
            fallback_until,
            fallback_handle,
            on_rt,
            on_fair,
        );
    }
    let charged_class =
        dispatch_class(policy, effective, cpu_id, now_rt_ns).unwrap_or(SchedClass::RealTime);
    match charged_class {
        SchedClass::RealTime => on_rt(now_rt_ns, delta_ns),
        SchedClass::Fair | SchedClass::Idle => on_fair(now_rt_ns, delta_ns),
        SchedClass::Deadline => {}
    }
    charged_class
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct PiExecTimeline {
    primary_class: SchedClass,
    fair_segs: [(u64, u64); MAX_PI_RAW_SEGS],
    fair_len: usize,
    rt_segs: [(u64, u64); MAX_PI_RAW_SEGS + 1],
    rt_len: usize,
}

#[cfg(test)]
impl PiExecTimeline {
    #[inline]
    const fn empty(primary_class: SchedClass) -> Self {
        Self {
            primary_class,
            fair_segs: [(0, 0); MAX_PI_RAW_SEGS],
            fair_len: 0,
            rt_segs: [(0, 0); MAX_PI_RAW_SEGS + 1],
            rt_len: 0,
        }
    }

    #[inline]
    fn total_fair_ns(&self) -> u64 {
        let mut sum = 0u64;
        for &(_, seg_ns) in &self.fair_segs[..self.fair_len] {
            sum = sum.saturating_add(seg_ns);
        }
        sum
    }

    #[inline]
    fn total_rt_ns(&self) -> u64 {
        let mut sum = 0u64;
        for &(_, seg_ns) in &self.rt_segs[..self.rt_len] {
            sum = sum.saturating_add(seg_ns);
        }
        sum
    }
}

#[cfg(test)]
#[inline]
fn split_exec_class_for_pi_fallback_timeline(
    proc: &crate::process::Process,
    cpu_id: usize,
    now_rt_ns: u64,
    delta_ns: u64,
) -> PiExecTimeline {
    let mut tl = PiExecTimeline::empty(SchedClass::RealTime);
    let ext = proc.exec_ext();
    tl.primary_class = for_each_pi_fallback_segment(
        proc.sched_policy,
        proc.sched_class(),
        ext.exec_pi_fallback_until_ns,
        ext.exec_pi_fallback_rt_epoch,
        cpu_id,
        now_rt_ns,
        delta_ns,
        |re, seg_ns| {
            tl.rt_segs[tl.rt_len] = (re, seg_ns);
            tl.rt_len += 1;
        },
        |fe, seg_ns| {
            tl.fair_segs[tl.fair_len] = (fe, seg_ns);
            tl.fair_len += 1;
        },
    );
    tl
}

#[cfg(test)]
#[inline]
fn split_exec_class_for_pi_fallback(
    proc: &crate::process::Process,
    cpu_id: usize,
    now_rt_ns: u64,
    delta_ns: u64,
) -> (SchedClass, u64, u64) {
    let tl = split_exec_class_for_pi_fallback_timeline(proc, cpu_id, now_rt_ns, delta_ns);
    (tl.primary_class, tl.total_fair_ns(), tl.total_rt_ns())
}

/// Compute the kernel-mode (`system_usec`) portion (`<= delta_ns`) of a settled
/// execution interval for hierarchical cgroup v2 `cpu.stat` parity (B-M3-02).
#[inline]
pub const fn compute_exec_sys_ns(
    delta_ns: u64,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
) -> u64 {
    if delta_ns == 0 || sys_samples == 0 {
        0
    } else if user_samples == 0 {
        delta_ns
    } else {
        let s = sys_samples.saturating_mul(tick_ns);
        if s < delta_ns {
            s
        } else {
            delta_ns
        }
    }
}

/// Allocate kernel-mode nanoseconds across three execution buckets `(a_ns, b_ns, c_ns)`
/// from a SINGLE `(user_samples, sys_samples)` sample budget so mixed user+sys
/// samples are never double-counted across intervals (A5-MINOR-01 / B5-02 / C5-M3).
#[inline]
pub const fn allocate_mode_sys_ns_across_three(
    a_ns: u64,
    b_ns: u64,
    c_ns: u64,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
) -> (u64, u64, u64) {
    let total_ns = a_ns.saturating_add(b_ns).saturating_add(c_ns);
    let total_sys = compute_exec_sys_ns(total_ns, tick_ns, user_samples, sys_samples);
    let sys_a = if total_sys < a_ns { total_sys } else { a_ns };
    let rem1 = total_sys.saturating_sub(sys_a);
    let sys_b = if rem1 < b_ns { rem1 } else { b_ns };
    let rem2 = rem1.saturating_sub(sys_b);
    let sys_c = if rem2 < c_ns { rem2 } else { c_ns };
    (sys_a, sys_b, sys_c)
}

/// Four-bucket sibling of [`allocate_mode_sys_ns_across_three`] covering
/// `(remote_unclassified_ns, unclass_usage_debt_ns, unclass_quota_debt_ns, delta_ns)`
/// from one shared sample budget (A5-MINOR-01 / B5-02 / C5-M3).
#[inline]
pub const fn allocate_mode_sys_ns_across_four(
    a_ns: u64,
    b_ns: u64,
    c_ns: u64,
    d_ns: u64,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
) -> (u64, u64, u64, u64) {
    let total_ns = a_ns
        .saturating_add(b_ns)
        .saturating_add(c_ns)
        .saturating_add(d_ns);
    let total_sys = compute_exec_sys_ns(total_ns, tick_ns, user_samples, sys_samples);
    let sys_a = if total_sys < a_ns { total_sys } else { a_ns };
    let rem1 = total_sys.saturating_sub(sys_a);
    let sys_b = if rem1 < b_ns { rem1 } else { b_ns };
    let rem2 = rem1.saturating_sub(sys_b);
    let sys_c = if rem2 < c_ns { rem2 } else { c_ns };
    let rem3 = rem2.saturating_sub(sys_c);
    let sys_d = if rem3 < d_ns { rem3 } else { d_ns };
    (sys_a, sys_b, sys_c, sys_d)
}

/// Place a Fair/Idle entity at `avg_vruntime` and immediately reconcile any
/// unplaced Fair execution accumulated while `needs_vruntime_place` was set,
/// using the exact pre-weighted `unplaced_fair_vruntime_ns` computed under the
/// task's execution-time weight (A3-MAJOR-02 / B3-05).
#[inline]
pub fn place_eevdf_and_apply_unplaced(
    proc: &mut crate::process::Process,
    avg_vruntime: i64,
    is_new_task: bool,
    tick_ns: u64,
) -> bool {
    let _ = flush_unresolved_fair_weight_exec(proc, tick_ns);
    proc.eevdf.place(avg_vruntime, is_new_task);
    let (pending_phys, pending_vruntime) = {
        let ext = proc.exec_ext_mut();
        (
            core::mem::take(&mut ext.unplaced_fair_exec_ns),
            core::mem::take(&mut ext.unplaced_fair_vruntime_ns),
        )
    };
    if pending_phys > 0 || pending_vruntime > 0 {
        let vdelta_clamped = pending_vruntime.min((i64::MAX / 4) as u64);
        let renewed = graduated_fair_slice_ns(proc);
        proc.eevdf.vruntime = proc.eevdf.vruntime.wrapping_add(vdelta_clamped as i64);
        let expired = proc
            .eevdf
            .consume_physical_slice_carrying_overshoot(pending_phys, renewed);
        proc.eevdf.recompute_vdeadline_for_remaining();
        let ticks_div = tick_ns.max(1);
        proc.time_slice = proc.eevdf.slice_remaining_ns.div_ceil(ticks_div).max(1) as u32;
        expired
    } else {
        false
    }
}

/// Retry any contention-deferred mode-only attribution debt (`mode_debt_*`)
/// using an injectable `try_mode_split` closure (zero global cgroup mutation
/// in unit tests — C6-m1). Returns `true` when zero mode-only debt remains.
#[inline]
fn try_repay_mode_debt_with_op<M>(proc: &mut crate::process::Process, mut try_mode_split: M) -> bool
where
    M: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
{
    let (mcgid, mu, ms) = {
        let ext = proc.exec_ext();
        (
            ext.mode_debt_cgid,
            ext.mode_debt_user_ns,
            ext.mode_debt_sys_ns,
        )
    };
    if mu == 0 && ms == 0 {
        return true;
    }
    if try_mode_split(mcgid, mu, ms) {
        let ext = proc.exec_ext_mut();
        ext.mode_debt_cgid = 0;
        ext.mode_debt_user_ns = 0;
        ext.mode_debt_sys_ns = 0;
        true
    } else {
        false
    }
}

/// Retry any contention-deferred mode-only attribution debt (`mode_debt_*`)
/// non-blockingly. Returns `true` when zero mode-only debt remains.
#[inline]
fn try_repay_mode_debt_locked(proc: &mut crate::process::Process) -> bool {
    try_repay_mode_debt_with_op(proc, crate::cgroup::try_add_cpu_mode_split)
}

/// Record or accumulate mode-only attribution `(user_ns, sys_ns)` for `cgid`
/// either immediately (non-blocking) or into `mode_debt_*` on contention.
#[inline]
fn land_or_defer_mode_split_locked(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    cgid: crate::cgroup::CgroupId,
    user_ns: u64,
    sys_ns: u64,
) {
    if user_ns == 0 && sys_ns == 0 {
        return;
    }
    if crate::cgroup::try_add_cpu_mode_split(cgid, user_ns, sys_ns) {
        return;
    }
    let ext = proc.exec_ext_mut();
    if ext.mode_debt_user_ns == 0 && ext.mode_debt_sys_ns == 0 {
        ext.mode_debt_cgid = cgid;
        ext.mode_debt_user_ns = user_ns;
        ext.mode_debt_sys_ns = sys_ns;
    } else if ext.mode_debt_cgid == cgid {
        ext.mode_debt_user_ns = ext.mode_debt_user_ns.saturating_add(user_ns);
        ext.mode_debt_sys_ns = ext.mode_debt_sys_ns.saturating_add(sys_ns);
    } else {
        // Rare double-contention across two different originating cgroups:
        // preserve total attributed ns under the newer cgroup rather than dropping.
        ext.mode_debt_cgid = cgid;
        ext.mode_debt_user_ns = ext.mode_debt_user_ns.saturating_add(user_ns);
        ext.mode_debt_sys_ns = ext.mode_debt_sys_ns.saturating_add(sys_ns);
    }
    record_deferred_cgroup_debt(cpu_id, proc.pid);
}

/// Append newly charged unclassified remote execution (`unclass_ns`) onto
/// `proc`'s `(remote_unclassified_cgid, remote_unclassified_ns)` accumulator,
/// flushing any prior mismatched cgroup's unclassified remainder cleanly into
/// mode attribution first.
#[inline]
fn append_remote_unclassified_locked(
    proc: &mut crate::process::Process,
    owner_cpu: usize,
    cgid: crate::cgroup::CgroupId,
    unclass_ns: u64,
) {
    if unclass_ns == 0 {
        return;
    }
    let old_pair = {
        let ext = proc.exec_ext_mut();
        if ext.remote_unclassified_ns > 0 && ext.remote_unclassified_cgid != cgid {
            let prev = (ext.remote_unclassified_cgid, ext.remote_unclassified_ns);
            ext.remote_unclassified_cgid = cgid;
            ext.remote_unclassified_ns = unclass_ns;
            Some(prev)
        } else {
            ext.remote_unclassified_cgid = cgid;
            ext.remote_unclassified_ns = ext.remote_unclassified_ns.saturating_add(unclass_ns);
            None
        }
    };
    if let Some((old_cgid, old_ns)) = old_pair {
        land_or_defer_mode_split_locked(proc, owner_cpu, old_cgid, old_ns, 0);
    }
}

/// Reconcile any remotely settled unclassified cgroup execution
/// (`remote_unclassified_cgid`, `remote_unclassified_ns`) using a pre-allocated
/// kernel-mode share `sys_ns <= remote_unclassified_ns` (or finalizing as user
/// on disarm/exit) WITHOUT re-charging `cpu_time_ns` or `cpu.max` quota
/// (B4-04 / A4-MINOR-02 / C4-M4 / A5-MINOR-01 / B5-02 / C5-M3).
#[inline]
fn reconcile_remote_unclassified_cgroup_mode_with_sys(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    allocated_sys_ns: u64,
    resolve: bool,
) {
    if !try_repay_mode_debt_locked(proc) {
        record_deferred_cgroup_debt(cpu_id, proc.pid);
    }
    let (rcgid, rns) = {
        let ext = proc.exec_ext();
        (ext.remote_unclassified_cgid, ext.remote_unclassified_ns)
    };
    if rns == 0 || !resolve {
        return;
    }
    let sys_ns = allocated_sys_ns.min(rns);
    let user_ns = rns.saturating_sub(sys_ns);
    {
        let ext = proc.exec_ext_mut();
        ext.remote_unclassified_cgid = 0;
        ext.remote_unclassified_ns = 0;
    }
    land_or_defer_mode_split_locked(proc, cpu_id, rcgid, user_ns, sys_ns);
}

#[inline]
fn reconcile_remote_unclassified_cgroup_mode(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
    finalize_as_user: bool,
) {
    let rns = proc.exec_ext().remote_unclassified_ns;
    let resolve = user_samples > 0 || sys_samples > 0 || finalize_as_user;
    let sys_ns = if resolve && sys_samples > 0 {
        compute_exec_sys_ns(rns, tick_ns, user_samples, sys_samples)
    } else {
        0
    };
    reconcile_remote_unclassified_cgroup_mode_with_sys(proc, cpu_id, sys_ns, resolve);
}

/// Full mixed-debt repayment helper preserving `cpu_quota_unclassified_debt_ns`
/// and `cpu_usage_unclassified_debt_ns` across BOTH `ContentionDeferred` and
/// `UsageContentionDeferred` recovery so remotely settled execution is never
/// prematurely turned into `cpu_user_ns` before owner-side samples arrive
/// (A3-MINOR-03 / B3-04 / C-M1 / A5-MINOR-02 / B5-01 / C5-M2).
fn retry_cgroup_exec_debt_with_ops_and_mode<U, UU, Q, QU, M>(
    proc: &mut crate::process::Process,
    now_ns: u64,
    mut try_usage_only: U,
    mut try_usage_only_unclassified: UU,
    mut try_quota_exec: Q,
    mut try_quota_unclassified: QU,
    try_mode_split: M,
) -> crate::cgroup::CpuQuotaStatus
where
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    UU: FnMut(crate::cgroup::CgroupId, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
    QU: FnMut(crate::cgroup::CgroupId, u64, u64) -> crate::cgroup::CpuQuotaStatus,
    M: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
{
    let owner_cpu = (proc.last_cpu as usize).min(cpu_local::MAX_CPUS - 1);
    let mode_repaid = try_repay_mode_debt_with_op(proc, try_mode_split);
    if proc.cpu_quota_debt_ns == 0 && proc.exec_ext().cpu_usage_debt_ns == 0 {
        return if mode_repaid {
            crate::cgroup::CpuQuotaStatus::Allowed
        } else {
            crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
        };
    }
    if proc.cpu_quota_debt_cgid != proc.cgroup_id {
        proc.cpu_quota_debt_ns = 0;
        let ext = proc.exec_ext_mut();
        ext.cpu_quota_sys_debt_ns = 0;
        ext.cpu_quota_unclassified_debt_ns = 0;
        ext.cpu_usage_debt_ns = 0;
        ext.cpu_usage_sys_debt_ns = 0;
        ext.cpu_usage_unclassified_debt_ns = 0;
        return if mode_repaid {
            crate::cgroup::CpuQuotaStatus::Allowed
        } else {
            crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
        };
    }
    let charged_cgid = proc.cgroup_id;
    let (u_debt, u_sys, u_unclass) = {
        let ext = proc.exec_ext();
        let u = ext.cpu_usage_debt_ns;
        let us = ext.cpu_usage_sys_debt_ns.min(u);
        let uu = ext.cpu_usage_unclassified_debt_ns.min(u.saturating_sub(us));
        (u, us, uu)
    };
    if u_debt > 0 {
        if u_unclass == 0 {
            if try_usage_only(charged_cgid, u_debt, u_sys) {
                let ext = proc.exec_ext_mut();
                ext.cpu_usage_debt_ns = 0;
                ext.cpu_usage_sys_debt_ns = 0;
                ext.cpu_usage_unclassified_debt_ns = 0;
            }
        } else if try_usage_only_unclassified(charged_cgid, u_debt) {
            let ext = proc.exec_ext_mut();
            ext.cpu_usage_debt_ns = 0;
            ext.cpu_usage_sys_debt_ns = 0;
            ext.cpu_usage_unclassified_debt_ns = 0;
            let u_known_user = u_debt.saturating_sub(u_sys).saturating_sub(u_unclass);
            land_or_defer_mode_split_locked(proc, owner_cpu, charged_cgid, u_known_user, u_sys);
            append_remote_unclassified_locked(proc, owner_cpu, charged_cgid, u_unclass);
        }
    }
    let debt_ns = proc.cpu_quota_debt_ns;
    if debt_ns == 0 {
        return if has_pending_cgroup_debt(proc) {
            crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
        } else {
            crate::cgroup::CpuQuotaStatus::Allowed
        };
    }
    let (debt_sys_ns, debt_unclass_ns) = {
        let ext = proc.exec_ext();
        let ds = ext.cpu_quota_sys_debt_ns.min(debt_ns);
        let du = ext
            .cpu_quota_unclassified_debt_ns
            .min(debt_ns.saturating_sub(ds));
        (ds, du)
    };
    let status = if debt_unclass_ns == 0 {
        try_quota_exec(charged_cgid, debt_ns, debt_sys_ns, now_ns)
    } else {
        try_quota_unclassified(charged_cgid, debt_ns, now_ns)
    };
    match status {
        status @ crate::cgroup::CpuQuotaStatus::ContentionDeferred(_) => status,
        crate::cgroup::CpuQuotaStatus::UsageContentionDeferred => {
            // Host is currently unlimited (`ACTIVE_CPU_QUOTA_COUNT == 0 && ANY_CGROUP_FROZEN == 0`):
            // fold into usage-only debt while preserving `debt_unclass_ns` so future
            // quota installation cannot bill it AND owner samples can still classify it!
            let ext = proc.exec_ext_mut();
            ext.cpu_usage_debt_ns = ext.cpu_usage_debt_ns.saturating_add(debt_ns);
            ext.cpu_usage_sys_debt_ns = ext
                .cpu_usage_sys_debt_ns
                .saturating_add(debt_sys_ns)
                .min(ext.cpu_usage_debt_ns);
            ext.cpu_usage_unclassified_debt_ns = ext
                .cpu_usage_unclassified_debt_ns
                .saturating_add(debt_unclass_ns)
                .min(
                    ext.cpu_usage_debt_ns
                        .saturating_sub(ext.cpu_usage_sys_debt_ns),
                );
            ext.cpu_quota_sys_debt_ns = 0;
            ext.cpu_quota_unclassified_debt_ns = 0;
            proc.cpu_quota_debt_ns = 0;
            crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
        }
        status @ crate::cgroup::CpuQuotaStatus::Throttled(_) => {
            proc.cpu_quota_debt_ns = 0;
            {
                let ext = proc.exec_ext_mut();
                ext.cpu_quota_sys_debt_ns = 0;
                ext.cpu_quota_unclassified_debt_ns = 0;
            }
            if debt_unclass_ns > 0 {
                let q_known_user = debt_ns
                    .saturating_sub(debt_sys_ns)
                    .saturating_sub(debt_unclass_ns);
                land_or_defer_mode_split_locked(
                    proc,
                    owner_cpu,
                    charged_cgid,
                    q_known_user,
                    debt_sys_ns,
                );
                append_remote_unclassified_locked(proc, owner_cpu, charged_cgid, debt_unclass_ns);
            }
            status
        }
        status @ (crate::cgroup::CpuQuotaStatus::Allowed
        | crate::cgroup::CpuQuotaStatus::Unlimited) => {
            proc.cpu_quota_debt_ns = 0;
            {
                let ext = proc.exec_ext_mut();
                ext.cpu_quota_sys_debt_ns = 0;
                ext.cpu_quota_unclassified_debt_ns = 0;
            }
            if debt_unclass_ns > 0 {
                let q_known_user = debt_ns
                    .saturating_sub(debt_sys_ns)
                    .saturating_sub(debt_unclass_ns);
                land_or_defer_mode_split_locked(
                    proc,
                    owner_cpu,
                    charged_cgid,
                    q_known_user,
                    debt_sys_ns,
                );
                append_remote_unclassified_locked(proc, owner_cpu, charged_cgid, debt_unclass_ns);
            }
            if has_pending_cgroup_debt(proc) {
                crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
            } else {
                status
            }
        }
    }
}

fn retry_cgroup_exec_debt_with_ops_full<U, UU, Q, QU>(
    proc: &mut crate::process::Process,
    now_ns: u64,
    try_usage_only: U,
    try_usage_only_unclassified: UU,
    try_quota_exec: Q,
    try_quota_unclassified: QU,
) -> crate::cgroup::CpuQuotaStatus
where
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    UU: FnMut(crate::cgroup::CgroupId, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
    QU: FnMut(crate::cgroup::CgroupId, u64, u64) -> crate::cgroup::CpuQuotaStatus,
{
    retry_cgroup_exec_debt_with_ops_and_mode(
        proc,
        now_ns,
        try_usage_only,
        try_usage_only_unclassified,
        try_quota_exec,
        try_quota_unclassified,
        crate::cgroup::try_add_cpu_mode_split,
    )
}

fn retry_cgroup_exec_debt_with_ops<U, Q>(
    proc: &mut crate::process::Process,
    now_ns: u64,
    try_usage_only: U,
    try_quota_exec: Q,
) -> crate::cgroup::CpuQuotaStatus
where
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
{
    retry_cgroup_exec_debt_with_ops_full(
        proc,
        now_ns,
        try_usage_only,
        crate::cgroup::try_charge_cgroup_usage_only_unclassified,
        try_quota_exec,
        crate::cgroup::charge_cgroup_exec_unclassified,
    )
}

/// admission (`probe_only == false`).
pub fn retry_cgroup_exec_debt_locked(
    proc: &mut crate::process::Process,
    now_ns: u64,
) -> crate::cgroup::CpuQuotaStatus {
    retry_cgroup_exec_debt_with_ops(
        proc,
        now_ns,
        crate::cgroup::try_charge_cgroup_usage_only_split,
        crate::cgroup::charge_cgroup_exec_split,
    )
}

/// Reconcile `proc.sys_ticks`, `proc.pending_sys_samples`, and
/// `proc.remote_unclassified_ticks` against `whole_ticks` newly credited to
/// `proc.cpu_time` and `(user_samples, sys_samples)` from this local owner
/// settlement.
///
/// Strictly maintains the invariants:
/// - `sys_ticks as u64 + remote_unclassified_ticks as u64 <= cpu_time` (B4-02 / A4-MINOR-01 / C4-M3)
/// - `proc.user_ticks()` (`cpu_time - sys_ticks - remote_unclassified_ticks`) is
///   monotonically non-decreasing across every remote credit, retroactive
///   system-time reclassification, user confirmation, and finalization (B4-03).
#[inline]
pub fn reconcile_ticks_for_credited_with_samples(
    proc: &mut crate::process::Process,
    whole_ticks: u64,
    user_samples: u64,
    sys_samples: u64,
    finalize_remote: bool,
) {
    if whole_ticks == 0 && user_samples == 0 && sys_samples == 0 && !finalize_remote {
        return;
    }
    let avail_sys = (proc.pending_sys_samples as u64).saturating_add(sys_samples);
    let direct_sys = avail_sys.min(whole_ticks);
    let mut leftover_sys = avail_sys.saturating_sub(direct_sys);

    // Clamp `remote_unclassified_ticks` defensively so `sys_ticks_u64 + remote_unclassified_ticks <= cpu_time`.
    let head_room_after_direct = proc
        .cpu_time
        .saturating_sub(proc.sys_ticks_u64())
        .saturating_sub(direct_sys);
    let max_retro = (proc.remote_unclassified_ticks as u64).min(head_room_after_direct);
    let mut retro_sys = 0u64;
    if leftover_sys > 0 && max_retro > 0 {
        retro_sys = leftover_sys.min(max_retro);
        proc.remote_unclassified_ticks = proc
            .remote_unclassified_ticks
            .saturating_sub(retro_sys as u16);
        leftover_sys = leftover_sys.saturating_sub(retro_sys);
    }

    let sys_add = direct_sys.saturating_add(retro_sys);
    if sys_add > 0 {
        let cap = proc.cpu_time.saturating_sub(proc.sys_ticks_u64());
        proc.add_sys_ticks(sys_add.min(cap));
    }

    // Any user samples beyond the non-sys portion of `whole_ticks` confirm
    // previously unclassified remote ticks as user time (monotonically raising `user_ticks()`).
    let direct_user = whole_ticks.saturating_sub(direct_sys);
    let leftover_user = user_samples.saturating_sub(direct_user);
    if leftover_user > 0 && proc.remote_unclassified_ticks > 0 {
        proc.remote_unclassified_ticks = proc
            .remote_unclassified_ticks
            .saturating_sub(leftover_user.min(u16::MAX as u64) as u16);
    }
    if finalize_remote {
        proc.remote_unclassified_ticks = 0;
    }
    // Enforce hard invariant `sys_ticks_u64 + remote_unclassified_ticks <= cpu_time`.
    let max_unclassified = proc
        .cpu_time
        .saturating_sub(proc.sys_ticks_u64())
        .min(u16::MAX as u64) as u16;
    if proc.remote_unclassified_ticks > max_unclassified {
        proc.remote_unclassified_ticks = max_unclassified;
    }

    if whole_ticks > 0 || sys_samples > 0 {
        proc.pending_sys_samples =
            if leftover_sys > 0 && (whole_ticks == 0 || proc.eevdf.exec_rem_ns > 0) {
                1
            } else {
                0
            };
    }
}

/// Reconcile `proc.sys_ticks` and `proc.pending_sys_samples` against
/// `whole_ticks` newly credited to `proc.cpu_time` and `sys_samples` kernel-mode
/// tick observations from this settlement.
#[inline]
pub fn reconcile_sys_ticks_for_credited(
    proc: &mut crate::process::Process,
    whole_ticks: u64,
    sys_samples: u64,
) {
    reconcile_ticks_for_credited_with_samples(proc, whole_ticks, 0, sys_samples, false);
}

/// Reconcile `whole_ticks` credited by `settle_remote_exec_locked` (where the
/// owning CPU has not yet supplied fresh tick samples): consumes any existing
/// `pending_sys_samples` FIRST, and adds ONLY the genuinely unclassified
/// remainder to `remote_unclassified_ticks` so `sys_ticks + remote_unclassified_ticks <= cpu_time`
/// holds unconditionally (B4-02 / A4-MINOR-01 / C4-M3).
///
/// Returns `direct_sys` (number of whole ticks immediately attributed to
/// `sys_ticks` from pre-existing `pending_sys_samples`).
#[inline]
fn reconcile_remote_credited_ticks(proc: &mut crate::process::Process, whole_ticks: u64) -> u64 {
    if whole_ticks == 0 {
        return 0;
    }
    let direct_sys = (proc.pending_sys_samples as u64).min(whole_ticks);
    if direct_sys > 0 {
        let cap = proc.cpu_time.saturating_sub(proc.sys_ticks_u64());
        proc.add_sys_ticks(direct_sys.min(cap));
        proc.pending_sys_samples = 0;
    }
    let unclassified = whole_ticks.saturating_sub(direct_sys);
    if unclassified > 0 {
        let max_add = proc
            .cpu_time
            .saturating_sub(proc.sys_ticks_u64())
            .saturating_sub(proc.remote_unclassified_ticks as u64);
        let add = unclassified.min(max_add).min(u16::MAX as u64) as u16;
        proc.remote_unclassified_ticks = proc.remote_unclassified_ticks.saturating_add(add);
    }
    direct_sys
}

/// Deduct deferred `TICK_DEBT` samples that were already consumed for
/// source-cgroup mode attribution by a prior remote migration peek
/// (`take_cgroup_debts_locked`), while keeping the caller's full raw samples
/// intact for task ticks, CPU statistics, and CPU itimers
/// (A6-MINOR-01 / B6-01 / C6-M5).
#[inline]
fn consume_cg_mode_samples_deducting_peeked(
    proc: &mut crate::process::Process,
    user_samples: u64,
    sys_samples: u64,
) -> (u64, u64) {
    let ext = proc.exec_ext_mut();
    let pu = ext.mode_peeked_user_samples as u64;
    let ps = ext.mode_peeked_sys_samples as u64;
    let cg_user = user_samples.saturating_sub(pu);
    let cg_sys = sys_samples.saturating_sub(ps);
    if user_samples > 0 && pu > 0 {
        ext.mode_peeked_user_samples = ext
            .mode_peeked_user_samples
            .saturating_sub(user_samples.min(u32::MAX as u64) as u32);
    }
    if sys_samples > 0 && ps > 0 {
        ext.mode_peeked_sys_samples = ext
            .mode_peeked_sys_samples
            .saturating_sub(sys_samples.min(u32::MAX as u64) as u32);
    }
    (cg_user, cg_sys)
}

/// Reconcile deferred active tick samples (`debt_user`, `debt_sys`) drained
/// after a task parked or settled remotely with zero newly credited physical
/// execution: updates BOTH task ticks (`sys_ticks_u64` / `remote_unclassified_ticks`)
/// AND any outstanding remote cgroup mode attribution (`remote_unclassified_ns`,
/// `cpu_usage_unclassified_debt_ns`, `cpu_quota_unclassified_debt_ns`) without
/// charging additional physical execution (A6-MINOR-03 / A6-MINOR-01).
#[inline]
pub fn reconcile_parked_deferred_samples(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    tick_ns: u64,
    debt_user: u64,
    debt_sys: u64,
) {
    if debt_user == 0 && debt_sys == 0 {
        return;
    }
    reconcile_ticks_for_credited_with_samples(proc, 0, debt_user, debt_sys, false);
    let (cg_user, cg_sys) = consume_cg_mode_samples_deducting_peeked(proc, debt_user, debt_sys);
    if cg_user == 0 && cg_sys == 0 {
        return;
    }
    let (remote_ns, unclass_usage, unclass_quota) = {
        let ext = proc.exec_ext();
        let u = ext.cpu_usage_debt_ns;
        let us = ext.cpu_usage_sys_debt_ns.min(u);
        let q = proc.cpu_quota_debt_ns;
        let qs = ext.cpu_quota_sys_debt_ns.min(q);
        (
            ext.remote_unclassified_ns,
            ext.cpu_usage_unclassified_debt_ns.min(u.saturating_sub(us)),
            ext.cpu_quota_unclassified_debt_ns.min(q.saturating_sub(qs)),
        )
    };
    let (remote_sys_ns, extra_usage_sys_ns, extra_quota_sys_ns) = allocate_mode_sys_ns_across_three(
        remote_ns,
        unclass_usage,
        unclass_quota,
        tick_ns,
        cg_user,
        cg_sys,
    );
    reconcile_remote_unclassified_cgroup_mode_with_sys(proc, cpu_id, remote_sys_ns, true);
    if unclass_usage > 0 || unclass_quota > 0 {
        let q_limit = proc.cpu_quota_debt_ns;
        let ext = proc.exec_ext_mut();
        if unclass_usage > 0 {
            ext.cpu_usage_sys_debt_ns = ext
                .cpu_usage_sys_debt_ns
                .saturating_add(extra_usage_sys_ns)
                .min(ext.cpu_usage_debt_ns);
            ext.cpu_usage_unclassified_debt_ns = 0;
        }
        if unclass_quota > 0 {
            ext.cpu_quota_sys_debt_ns = ext
                .cpu_quota_sys_debt_ns
                .saturating_add(extra_quota_sys_ns)
                .min(q_limit);
            ext.cpu_quota_unclassified_debt_ns = 0;
        }
    }
}

/// Reconcile previously deferred active Ring-0 tick samples (`debt_sys > 0`)
/// drained after the task parked or settled remotely with zero newly credited
/// whole ticks. Retroactively reclassifies any `remote_unclassified_ticks`
/// first (B3-03) and retains a pending sample even if `exec_rem_ns == 0` so
/// subsequent credited execution preserves kernel-mode attribution without ever
/// decreasing derived user time (`cpu_time - sys_ticks`).
#[inline]
pub fn reconcile_deferred_sys_samples(proc: &mut crate::process::Process, debt_sys: u64) {
    if debt_sys == 0 {
        return;
    }
    reconcile_sys_ticks_for_credited(proc, 0, debt_sys);
}

/// Charge exact on-CPU execution (`delta_ns`) for `proc` on `cpu_id` (hosted
/// test convenience wrapper; production callers MUST use
/// [`charge_task_exec_budgets_with_sys_and_rt`] or
/// [`charge_task_exec_budgets_with_samples_and_rt`] with a monotonic RT clock).
#[cfg(test)]
pub fn charge_task_exec_budgets(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_ns: u64,
    delta_ns: u64,
    tick_ns: u64,
) -> ExecBudgetResult {
    charge_task_exec_budgets_with_samples_and_rt(
        proc, cpu_id, now_ns, now_ns, delta_ns, tick_ns, 0, 0,
    )
}

/// Variant of [`charge_task_exec_budgets`] that also reconciles `sys_samples`
/// (hosted test convenience wrapper).
#[cfg(test)]
pub fn charge_task_exec_budgets_with_sys(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_ns: u64,
    delta_ns: u64,
    tick_ns: u64,
    sys_samples: u64,
) -> ExecBudgetResult {
    charge_task_exec_budgets_with_samples_and_rt(
        proc,
        cpu_id,
        now_ns,
        now_ns,
        delta_ns,
        tick_ns,
        0,
        sys_samples,
    )
}

/// Full-precision settlement entry point taking separate coarse budget time
/// (`now_budget_ns`, used for cgroup quota & CBS windows) and high-resolution
/// monotonic endpoint (`now_rt_ns`, matching `delta_ns` for RT period-boundary
/// splitting).
pub fn charge_task_exec_budgets_with_sys_and_rt(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_budget_ns: u64,
    now_rt_ns: u64,
    delta_ns: u64,
    tick_ns: u64,
    sys_samples: u64,
) -> ExecBudgetResult {
    charge_task_exec_budgets_with_samples_and_rt(
        proc,
        cpu_id,
        now_budget_ns,
        now_rt_ns,
        delta_ns,
        tick_ns,
        0,
        sys_samples,
    )
}

/// Full-precision settlement entry point carrying both `user_samples` and
/// `sys_samples` for exact hierarchical cgroup v2 `cpu.stat` (`user_usec` /
/// `system_usec`) attribution (B-M3-02) and remote unclassified-tick
/// reconciliation (B3-03).
#[allow(clippy::too_many_arguments)]
pub fn charge_task_exec_budgets_with_samples_and_rt(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_budget_ns: u64,
    now_rt_ns: u64,
    delta_ns: u64,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
) -> ExecBudgetResult {
    let whole_ticks = proc.eevdf.credit_cpu_time_ticks(delta_ns, tick_ns);
    if whole_ticks > 0 {
        proc.cpu_time = proc.cpu_time.saturating_add(whole_ticks);
    }
    reconcile_ticks_for_credited_with_samples(proc, whole_ticks, user_samples, sys_samples, false);

    // Deduct deferred samples already attributed to a prior source cgroup by
    // remote migration peek (`take_cgroup_debts_locked`) so destination cgroup
    // mode attribution never double-counts them (A6-MINOR-01 / B6-01 / C6-M5).
    let (cg_user_samples, cg_sys_samples) =
        consume_cg_mode_samples_deducting_peeked(proc, user_samples, sys_samples);

    let charged_cgid = proc.cgroup_id;
    let have_samples = cg_user_samples > 0 || cg_sys_samples > 0;
    let (
        debt_ns,
        base_debt_sys_ns,
        unclass_quota_debt,
        usage_debt_ns,
        base_usage_sys_debt_ns,
        unclass_usage_debt,
    ) = if proc.cpu_quota_debt_cgid == charged_cgid {
        let ext = proc.exec_ext();
        let q = proc.cpu_quota_debt_ns;
        let qs = ext.cpu_quota_sys_debt_ns.min(q);
        let qu = ext.cpu_quota_unclassified_debt_ns.min(q.saturating_sub(qs));
        let u = ext.cpu_usage_debt_ns;
        let us = ext.cpu_usage_sys_debt_ns.min(u);
        let uu = ext.cpu_usage_unclassified_debt_ns.min(u.saturating_sub(us));
        (q, qs, qu, u, us, uu)
    } else {
        proc.cpu_quota_debt_ns = 0;
        let ext = proc.exec_ext_mut();
        ext.cpu_quota_sys_debt_ns = 0;
        ext.cpu_quota_unclassified_debt_ns = 0;
        ext.cpu_usage_debt_ns = 0;
        ext.cpu_usage_sys_debt_ns = 0;
        ext.cpu_usage_unclassified_debt_ns = 0;
        (0, 0, 0, 0, 0, 0)
    };

    // Allocate `(cg_user_samples, cg_sys_samples)` ONCE across all unclassified
    // buckets plus `delta_ns` so mixed samples are NEVER double-counted across
    // remote/debt/local intervals (A5-MINOR-01 / B5-02 / C5-M3 / A6-MINOR-01).
    let remote_ns = if have_samples {
        proc.exec_ext().remote_unclassified_ns
    } else {
        0
    };
    let resolve_unclass_usage = if have_samples { unclass_usage_debt } else { 0 };
    let resolve_unclass_quota = if have_samples { unclass_quota_debt } else { 0 };
    let (remote_sys_ns, extra_usage_sys_ns, extra_quota_sys_ns, delta_sys_ns) =
        allocate_mode_sys_ns_across_four(
            remote_ns,
            resolve_unclass_usage,
            resolve_unclass_quota,
            delta_ns,
            tick_ns,
            cg_user_samples,
            cg_sys_samples,
        );

    // Reconcile any remotely settled unclassified cgroup execution (and retry
    // any deferred mode-only debt) WITHOUT re-charging `cpu_time_ns` or quota
    // (B4-04 / A4-MINOR-02 / C4-M4 / A5-MINOR-01).
    reconcile_remote_unclassified_cgroup_mode_with_sys(proc, cpu_id, remote_sys_ns, have_samples);

    let usage_sys_debt_ns = base_usage_sys_debt_ns
        .saturating_add(extra_usage_sys_ns)
        .min(usage_debt_ns);
    let remaining_unclass_usage = if have_samples { 0 } else { unclass_usage_debt };
    if usage_debt_ns > 0 {
        if remaining_unclass_usage == 0 {
            if crate::cgroup::try_charge_cgroup_usage_only_split(
                charged_cgid,
                usage_debt_ns,
                usage_sys_debt_ns,
            ) {
                let ext = proc.exec_ext_mut();
                ext.cpu_usage_debt_ns = 0;
                ext.cpu_usage_sys_debt_ns = 0;
                ext.cpu_usage_unclassified_debt_ns = 0;
            } else {
                // Persist resolved classification even if registry contended!
                let ext = proc.exec_ext_mut();
                ext.cpu_usage_sys_debt_ns = usage_sys_debt_ns;
                ext.cpu_usage_unclassified_debt_ns = 0;
                record_deferred_cgroup_debt(cpu_id, proc.pid);
            }
        } else if crate::cgroup::try_charge_cgroup_usage_only_unclassified(
            charged_cgid,
            usage_debt_ns,
        ) {
            let ext = proc.exec_ext_mut();
            ext.cpu_usage_debt_ns = 0;
            ext.cpu_usage_sys_debt_ns = 0;
            ext.cpu_usage_unclassified_debt_ns = 0;
            let u_known_user = usage_debt_ns
                .saturating_sub(usage_sys_debt_ns)
                .saturating_sub(remaining_unclass_usage);
            land_or_defer_mode_split_locked(
                proc,
                cpu_id,
                charged_cgid,
                u_known_user,
                usage_sys_debt_ns,
            );
            append_remote_unclassified_locked(proc, cpu_id, charged_cgid, remaining_unclass_usage);
        } else {
            record_deferred_cgroup_debt(cpu_id, proc.pid);
        }
    }
    let enforce_quota = !proc.needs_exit_progress();
    let mut preempted_by_quota = false;
    let mut quota_contention_deferred = false;
    let debt_sys_ns = base_debt_sys_ns
        .saturating_add(extra_quota_sys_ns)
        .min(debt_ns);
    let remaining_unclass_quota = if have_samples { 0 } else { unclass_quota_debt };
    let total_charge_ns = delta_ns.saturating_add(debt_ns);
    let total_charge_sys_ns = delta_sys_ns
        .saturating_add(debt_sys_ns)
        .min(total_charge_ns);
    if total_charge_ns > 0 {
        let quota_res = if remaining_unclass_quota == 0 {
            crate::cgroup::charge_cgroup_exec_split(
                charged_cgid,
                total_charge_ns,
                total_charge_sys_ns,
                now_budget_ns,
            )
        } else {
            crate::cgroup::charge_cgroup_exec_unclassified(
                charged_cgid,
                total_charge_ns,
                now_budget_ns,
            )
        };
        match quota_res {
            crate::cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                proc.cpu_quota_debt_ns = total_charge_ns;
                let ext = proc.exec_ext_mut();
                ext.cpu_quota_sys_debt_ns = total_charge_sys_ns;
                ext.cpu_quota_unclassified_debt_ns = remaining_unclass_quota
                    .min(total_charge_ns.saturating_sub(total_charge_sys_ns));
                proc.cpu_quota_debt_cgid = charged_cgid;
                quota_contention_deferred = true;
                preempted_by_quota = enforce_quota;
                record_deferred_cgroup_debt(cpu_id, proc.pid);
            }
            crate::cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                // Unlimited host (`ACTIVE_CPU_QUOTA_COUNT == 0 && ANY_CGROUP_FROZEN == 0`):
                // preserve exact cpuacct repayment in `cpu_usage_debt_ns` (never
                // `cpu_quota_debt_ns`) AND preserve any unclassified remainder!
                let ext = proc.exec_ext_mut();
                ext.cpu_usage_debt_ns = ext.cpu_usage_debt_ns.saturating_add(total_charge_ns);
                ext.cpu_usage_sys_debt_ns = ext
                    .cpu_usage_sys_debt_ns
                    .saturating_add(total_charge_sys_ns)
                    .min(ext.cpu_usage_debt_ns);
                ext.cpu_usage_unclassified_debt_ns = ext
                    .cpu_usage_unclassified_debt_ns
                    .saturating_add(remaining_unclass_quota)
                    .min(
                        ext.cpu_usage_debt_ns
                            .saturating_sub(ext.cpu_usage_sys_debt_ns),
                    );
                ext.cpu_quota_sys_debt_ns = 0;
                ext.cpu_quota_unclassified_debt_ns = 0;
                proc.cpu_quota_debt_ns = 0;
                proc.cpu_quota_debt_cgid = charged_cgid;
                record_deferred_cgroup_debt(cpu_id, proc.pid);
            }
            crate::cgroup::CpuQuotaStatus::Throttled(_) => {
                proc.cpu_quota_debt_ns = 0;
                {
                    let ext = proc.exec_ext_mut();
                    ext.cpu_quota_sys_debt_ns = 0;
                    ext.cpu_quota_unclassified_debt_ns = 0;
                }
                if remaining_unclass_quota > 0 {
                    let known_user = total_charge_ns
                        .saturating_sub(total_charge_sys_ns)
                        .saturating_sub(remaining_unclass_quota);
                    land_or_defer_mode_split_locked(
                        proc,
                        cpu_id,
                        charged_cgid,
                        known_user,
                        total_charge_sys_ns,
                    );
                    append_remote_unclassified_locked(
                        proc,
                        cpu_id,
                        charged_cgid,
                        remaining_unclass_quota,
                    );
                }
                preempted_by_quota = enforce_quota;
            }
            crate::cgroup::CpuQuotaStatus::Allowed | crate::cgroup::CpuQuotaStatus::Unlimited => {
                proc.cpu_quota_debt_ns = 0;
                {
                    let ext = proc.exec_ext_mut();
                    ext.cpu_quota_sys_debt_ns = 0;
                    ext.cpu_quota_unclassified_debt_ns = 0;
                }
                if remaining_unclass_quota > 0 {
                    let known_user = total_charge_ns
                        .saturating_sub(total_charge_sys_ns)
                        .saturating_sub(remaining_unclass_quota);
                    land_or_defer_mode_split_locked(
                        proc,
                        cpu_id,
                        charged_cgid,
                        known_user,
                        total_charge_sys_ns,
                    );
                    append_remote_unclassified_locked(
                        proc,
                        cpu_id,
                        charged_cgid,
                        remaining_unclass_quota,
                    );
                }
            }
        }
    }

    let terminal = matches!(
        proc.state,
        crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
    );
    let policy = proc.sched_policy;
    let effective = proc.sched_class();
    let (fb_until, fb_handle) = {
        let ext = proc.exec_ext();
        (ext.exec_pi_fallback_until_ns, ext.exec_pi_fallback_rt_epoch)
    };
    let mut rt_throttled = false;
    let mut fair_slice_expired = false;
    // Share ONE `i64::MAX / 4` virtual-service saturation budget across all
    // Fair fallback callbacks dispatched during this settlement (`B23-07`).
    let mut fair_vdelta_budget = (i64::MAX / 4) as u64;
    let charged_class = for_each_pi_fallback_segment(
        policy,
        effective,
        fb_until,
        fb_handle,
        cpu_id,
        now_rt_ns,
        delta_ns,
        |re, seg_ns| {
            if seg_ns > 0 {
                rt_throttled = rt_bandwidth_account(cpu_id, re, SchedClass::RealTime, seg_ns);
            }
        },
        |fe, seg_ns| {
            if seg_ns == 0 || terminal || policy == SCHED_RR {
                return;
            }
            if proc.eevdf.needs_vruntime_place {
                record_unplaced_fair_exec_at(proc, seg_ns, fe);
            } else {
                fair_slice_expired |= account_fair_slice_update_at_bounded(
                    proc,
                    seg_ns,
                    fe,
                    tick_ns,
                    &mut fair_vdelta_budget,
                );
            }
        },
    );
    let running_class = if rt_throttled {
        classify_task(policy, false)
    } else {
        charged_class
    };

    let mut dl_throttled = false;
    let mut dl_replenish_ns = 0u64;
    if delta_ns > 0
        && !terminal
        && policy == SCHED_DEADLINE
        && proc.sched_runtime > 0
        && proc.sched_deadline > 0
        && proc.sched_period > 0
        && (proc.dl.reserved_bw_units != 0 || proc.dl.abs_deadline_ns != 0)
    {
        let (dl_rt, dl_dl, dl_per) = (proc.sched_runtime, proc.sched_deadline, proc.sched_period);
        if proc
            .dl
            .account_exec(delta_ns, now_budget_ns, dl_rt, dl_dl, dl_per)
        {
            dl_throttled = true;
            if proc.dl.throttled && proc.dl.replenish_ns > 0 {
                dl_replenish_ns = proc.dl.replenish_ns;
            }
        }
    }

    let mut rr_expired = false;
    if delta_ns > 0 && !terminal && policy == SCHED_RR {
        rr_expired = proc.eevdf.account_rr_exec(delta_ns);
        let ticks_div = tick_ns.max(1);
        proc.time_slice = proc.eevdf.slice_remaining_ns.div_ceil(ticks_div).max(1) as u32;
        if rr_expired {
            proc.eevdf.rt_enqueue_seq = 0;
        }
    }

    refresh_pi_fallback_exec_state(proc, cpu_id, now_rt_ns);

    ExecBudgetResult {
        charged_class,
        running_class,
        charged_cgid,
        preempted_by_quota,
        quota_contention_deferred,
        rt_throttled,
        dl_throttled,
        dl_replenish_ns,
        rr_expired,
        fair_slice_expired,
    }
}

/// Returns `true` when an execution-budget settlement requires a local
/// scheduling pass (quota preemption, RT throttling, CBS exhaustion, RR
/// quantum rotation, or EEVDF slice expiry).
#[inline]
pub const fn should_resched_after_budget_settlement(out: &ExecBudgetResult) -> bool {
    out.preempted_by_quota
        || out.quota_contention_deferred
        || out.rt_throttled
        || out.dl_throttled
        || out.rr_expired
        || out.fair_slice_expired
}

/// Scheduler follow-up actions derived from settling an execution interval on
/// the currently executing task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecSettlementActions {
    /// Whether the current CPU must assert `need_resched`.
    pub set_need_resched: bool,
    /// Whether this settlement committed a hard enforcement throttle/exhaustion
    /// (cgroup quota, quota contention deferral, RT bandwidth, or CBS) that
    /// requires persistent mandatory descheduling across lock contention.
    pub mandatory_desched: bool,
    /// Optional throttle-retry expiry timestamp (ns) to arm when cgroup quota
    /// charging was transiently deferred by lock contention.
    pub throttle_retry_ns: Option<u64>,
}

/// Compute scheduler follow-up actions after settling execution on `current`.
///
/// Applies to BOTH resumable modes (`KeepArmed` and `Park`) so budget
/// exhaustion or contention deferral committed right before an aborted halt
/// or early wait-loop exit is never silently discarded before returning to
/// userspace.
#[inline]
pub const fn exec_settlement_actions(
    out: &ExecBudgetResult,
    disarm_mode: ExecDisarmMode,
    needs_exit_progress: bool,
    now_budget_ns: u64,
    tick_ns: u64,
) -> ExecSettlementActions {
    if matches!(disarm_mode, ExecDisarmMode::Disarm) || !should_resched_after_budget_settlement(out)
    {
        return ExecSettlementActions {
            set_need_resched: false,
            mandatory_desched: false,
            throttle_retry_ns: None,
        };
    }
    let mandatory_desched = out.preempted_by_quota
        || out.rt_throttled
        || out.dl_throttled
        || (out.quota_contention_deferred && !needs_exit_progress);
    let throttle_retry_ns = if out.quota_contention_deferred && !needs_exit_progress {
        Some(now_budget_ns.saturating_add(tick_ns))
    } else {
        None
    };
    ExecSettlementActions {
        set_need_resched: true,
        mandatory_desched,
        throttle_retry_ns,
    }
}

/// Apply computed settlement follow-up actions on `cpu_id` without invoking
/// the scheduler (safe under a held PCB lock and `IF=0`).
#[inline]
pub fn apply_exec_settlement_actions(actions: ExecSettlementActions, cpu_id: usize) {
    if actions.mandatory_desched {
        crate::scheduler_hook::mark_mandatory_desched_retry();
    } else if actions.set_need_resched {
        cpu_local::current_cpu().set_need_resched();
    }
    if let Some(retry_ns) = actions.throttle_retry_ns {
        crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, retry_ns);
    }
}

/// Fixed slot count per CPU for lock-free tracking of tasks carrying deferred
/// cgroup execution debt (`cpu_quota_debt_ns > 0`).
pub const DEFERRED_DEBT_SLOTS: usize = 8;

/// Lock-free per-CPU tracker for PIDs whose cgroup execution charge was
/// transiently deferred due to cgroup lock contention.
///
/// Uses an epoch-guarded overflow latch (`overflow_epoch` vs
/// `overflow_cleared_epoch`) so an independent bounded recovery scan running
/// BEFORE `SCHED_DEADLINE` early-return selection can make bounded progress
/// across blocked/overflowed debtors and cleanly clear overflow once an entire
/// uncontended pass finishes without masking concurrent new overflows.
pub struct DeferredCgroupDebtTracker {
    slots: [core::sync::atomic::AtomicUsize; DEFERRED_DEBT_SLOTS],
    overflow_epoch: AtomicU64,
    overflow_cleared_epoch: AtomicU64,
}

impl DeferredCgroupDebtTracker {
    pub const fn new() -> Self {
        Self {
            slots: [const { core::sync::atomic::AtomicUsize::new(0) }; DEFERRED_DEBT_SLOTS],
            overflow_epoch: AtomicU64::new(0),
            overflow_cleared_epoch: AtomicU64::new(0),
        }
    }

    pub fn record_pid(&self, pid: usize) {
        if pid == 0 {
            return;
        }
        for slot in &self.slots {
            if slot.load(AtomicOrdering::Acquire) == pid {
                return;
            }
        }
        for slot in &self.slots {
            if slot
                .compare_exchange(0, pid, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
                .is_ok()
            {
                return;
            }
        }
        let _ = self.overflow_epoch.fetch_update(
            AtomicOrdering::AcqRel,
            AtomicOrdering::Acquire,
            |v| Some(v.wrapping_add(1).max(1)),
        );
    }

    pub fn overflow_epoch(&self) -> u64 {
        self.overflow_epoch.load(AtomicOrdering::Acquire)
    }

    pub fn is_overflow_active(&self) -> bool {
        self.overflow_epoch.load(AtomicOrdering::Acquire)
            != self.overflow_cleared_epoch.load(AtomicOrdering::Acquire)
    }

    pub fn has_pending(&self) -> bool {
        self.is_overflow_active()
            || self
                .slots
                .iter()
                .any(|s| s.load(AtomicOrdering::Acquire) != 0)
    }

    pub fn take_batch(&self, out: &mut [usize; DEFERRED_DEBT_SLOTS]) -> (usize, bool, u64) {
        let mut count = 0usize;
        for slot in &self.slots {
            let pid = slot.swap(0, AtomicOrdering::AcqRel);
            if pid != 0 && count < DEFERRED_DEBT_SLOTS {
                out[count] = pid;
                count += 1;
            }
        }
        let epoch = self.overflow_epoch.load(AtomicOrdering::Acquire);
        let overflow_active = epoch != self.overflow_cleared_epoch.load(AtomicOrdering::Acquire);
        (count, overflow_active, epoch)
    }

    /// Clear overflow ONLY if no newer overflow occurred since `started_epoch`
    /// was captured at the beginning of the recovery pass.
    pub fn finish_overflow_recovery(&self, started_epoch: u64) -> bool {
        if started_epoch == 0 {
            return false;
        }
        if self.overflow_epoch.load(AtomicOrdering::Acquire) == started_epoch {
            self.overflow_cleared_epoch
                .store(started_epoch, AtomicOrdering::Release);
            // Re-check after store so a concurrent `record_pid` overflow is
            // never masked.
            self.overflow_epoch.load(AtomicOrdering::Acquire) == started_epoch
        } else {
            false
        }
    }

    #[cfg(any(test, feature = "host_harness"))]
    pub fn reset(&self) {
        for slot in &self.slots {
            slot.store(0, AtomicOrdering::Release);
        }
        self.overflow_epoch.store(0, AtomicOrdering::Release);
        self.overflow_cleared_epoch
            .store(0, AtomicOrdering::Release);
    }
}

static DEFERRED_CGROUP_DEBT: [DeferredCgroupDebtTracker; cpu_local::MAX_CPUS] =
    [const { DeferredCgroupDebtTracker::new() }; cpu_local::MAX_CPUS];

/// Outcome of draining per-CPU deferred cgroup execution debt slots before selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredDebtDrainOutcome {
    pub drained_pids: usize,
    /// True only when an actual slot repayment encountered contention during this pass.
    pub any_deferred_or_contended: bool,
    /// True when pre-existing overflow requires bounded recovery progression.
    pub overflow_active: bool,
    /// Snapshot of `overflow_epoch` at drain time for epoch-safe recovery clearing.
    pub overflow_epoch: u64,
}

/// Record `pid` for bounded non-blocking cgroup debt repayment on `cpu_id`.
#[inline]
pub fn record_deferred_cgroup_debt(cpu_id: usize, pid: usize) {
    if cpu_id < cpu_local::MAX_CPUS && pid != 0 {
        DEFERRED_CGROUP_DEBT[cpu_id].record_pid(pid);
    }
}

/// Drain pending deferred cgroup debt slots on `cpu_id` using non-blocking
/// Drain pending deferred cgroup debt entries for `cpu_id` without blocking.
///
/// Safe with IRQs disabled under scheduler selection (`IF=0`): borrows
/// `&ProcessArc` via `try_with_process_ref` (ZERO `ProcessArc::clone`/`drop`,
/// preventing final PCB destruction and allocator locks under `IF=0`) and
/// uses non-blocking `try_lock`.
///
/// Arms a one-tick throttle retry expiry when slot repayment encounters
/// contention; overflow retry publication is managed by the caller's bounded
/// recovery cursor so an uncontended recovery pass that clears overflow stops
/// publishing retries immediately.
pub fn drain_deferred_cgroup_debt_for_cpu(
    cpu_id: usize,
    now_ns: u64,
    tick_ns: u64,
) -> DeferredDebtDrainOutcome {
    drain_deferred_cgroup_debt_with_borrow(cpu_id, now_ns, tick_ns, |pid, f| {
        crate::process::try_with_process_ref(pid, |pcb| f(pcb))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DebtSlotOutcome {
    Done,
    HardContended,
    UsageContended,
    Throttled(u64),
    ThrottledWithUsageDebt(u64),
}

fn drain_deferred_cgroup_debt_with_borrow<Borrow>(
    cpu_id: usize,
    now_ns: u64,
    tick_ns: u64,
    try_borrow: Borrow,
) -> DeferredDebtDrainOutcome
where
    Borrow: FnMut(
        crate::process::ProcessId,
        &mut dyn FnMut(&crate::process::ProcessArc) -> DebtSlotOutcome,
    ) -> Option<Option<DebtSlotOutcome>>,
{
    drain_deferred_cgroup_debt_with_borrow_and_ops(
        cpu_id,
        now_ns,
        tick_ns,
        try_borrow,
        crate::cgroup::try_charge_cgroup_usage_only_split,
        crate::cgroup::charge_cgroup_exec_split,
    )
}

fn drain_deferred_cgroup_debt_with_borrow_and_ops<Borrow, U, Q>(
    cpu_id: usize,
    now_ns: u64,
    tick_ns: u64,
    mut try_borrow: Borrow,
    mut try_usage_only: U,
    mut try_quota_exec: Q,
) -> DeferredDebtDrainOutcome
where
    Borrow: FnMut(
        crate::process::ProcessId,
        &mut dyn FnMut(&crate::process::ProcessArc) -> DebtSlotOutcome,
    ) -> Option<Option<DebtSlotOutcome>>,
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
{
    if cpu_id >= cpu_local::MAX_CPUS {
        return DeferredDebtDrainOutcome {
            drained_pids: 0,
            any_deferred_or_contended: false,
            overflow_active: false,
            overflow_epoch: 0,
        };
    }
    let tracker = &DEFERRED_CGROUP_DEBT[cpu_id];
    if !tracker.has_pending() {
        return DeferredDebtDrainOutcome {
            drained_pids: 0,
            any_deferred_or_contended: false,
            overflow_active: false,
            overflow_epoch: 0,
        };
    }
    let mut batch = [0usize; DEFERRED_DEBT_SLOTS];
    let (count, overflow_active, overflow_epoch) = tracker.take_batch(&mut batch);
    let mut any_deferred_or_contended = false;
    for &pid in &batch[..count] {
        let mut handle_pcb = |pcb: &crate::process::ProcessArc| match pcb.try_lock() {
            None => DebtSlotOutcome::HardContended,
            Some(mut proc) => {
                if has_pending_cgroup_debt(&proc) {
                    match retry_cgroup_exec_debt_with_ops(
                        &mut proc,
                        now_ns,
                        &mut try_usage_only,
                        &mut try_quota_exec,
                    ) {
                        crate::cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                            DebtSlotOutcome::HardContended
                        }
                        crate::cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                            DebtSlotOutcome::UsageContended
                        }
                        crate::cgroup::CpuQuotaStatus::Throttled(until) => {
                            if has_pending_cgroup_debt(&proc) {
                                DebtSlotOutcome::ThrottledWithUsageDebt(until)
                            } else {
                                DebtSlotOutcome::Throttled(until)
                            }
                        }
                        crate::cgroup::CpuQuotaStatus::Allowed
                        | crate::cgroup::CpuQuotaStatus::Unlimited => {
                            if has_pending_cgroup_debt(&proc) {
                                DebtSlotOutcome::UsageContended
                            } else {
                                DebtSlotOutcome::Done
                            }
                        }
                    }
                } else {
                    DebtSlotOutcome::Done
                }
            }
        };
        match try_borrow(pid, &mut handle_pcb) {
            None | Some(Some(DebtSlotOutcome::HardContended)) => {
                tracker.record_pid(pid);
                any_deferred_or_contended = true;
            }
            Some(Some(DebtSlotOutcome::UsageContended)) => {
                tracker.record_pid(pid);
            }
            Some(Some(DebtSlotOutcome::Throttled(until))) => {
                crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, until);
            }
            Some(Some(DebtSlotOutcome::ThrottledWithUsageDebt(until))) => {
                crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, until);
                tracker.record_pid(pid);
            }
            Some(None) | Some(Some(DebtSlotOutcome::Done)) => {}
        }
    }
    if any_deferred_or_contended {
        crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(tick_ns));
    }
    DeferredDebtDrainOutcome {
        drained_pids: count,
        any_deferred_or_contended,
        overflow_active,
        overflow_epoch,
    }
}

#[cfg(test)]
fn drain_deferred_cgroup_debt_with_lookup<Lookup>(
    cpu_id: usize,
    now_ns: u64,
    tick_ns: u64,
    mut try_lookup: Lookup,
) -> DeferredDebtDrainOutcome
where
    Lookup: FnMut(crate::process::ProcessId) -> Option<Option<crate::process::ProcessArc>>,
{
    drain_deferred_cgroup_debt_with_borrow(cpu_id, now_ns, tick_ns, |pid, f| {
        try_lookup(pid).map(|opt| opt.as_ref().map(f))
    })
}

#[cfg(test)]
pub fn deferred_cgroup_debt_has_pending_for_test(cpu_id: usize) -> bool {
    cpu_id < cpu_local::MAX_CPUS && DEFERRED_CGROUP_DEBT[cpu_id].has_pending()
}

/// Settle outstanding active execution on a task currently running on a REMOTE
/// CPU (`proc.on_cpu == true && current_pid() != Some(proc.pid)`) while holding
/// `proc`'s PCB lock, strictly BEFORE mutating its cgroup membership, policy,
/// nice, uclamp, or PI boost state.
///
/// Advances `proc.eevdf.exec_start_ns` to `now_mono_ns` while keeping
/// `ExecClockState::Active`, and bills the elapsed delta under the task's
/// pre-transition cgroup, class, policy, and weight:
/// - When `defer_cgroup_for_blocking_flush` is `true` (cgroup migration), folds
///   the delta into `proc.cpu_quota_debt_ns` so the caller synchronously flushes
///   all source cgroup debt before `migrate_task`.
/// - Otherwise (remote sched param / PI change), charges `proc.cgroup_id` via
///   non-blocking `charge_cgroup_exec` and defers on contention to `owner_cpu`.
/// - RT bandwidth is recorded lock-free via `rt_bandwidth_account_remote(owner_cpu)`
///   and folded on `owner_cpu`; CBS, RR, and EEVDF state are updated directly
///   under the held PCB lock.
///
/// Returns `Some(owner_cpu)` when an active remote interval was settled so the
/// caller can notify `owner_cpu` after releasing `proc`'s lock.
/// Outcome returned by [`settle_remote_exec_locked_with_outcome`] so remote
/// callers (e.g. live `cpu.weight` subtree updates) propagate owner-CPU
/// reschedule kicks after dropping PCB locks (A5-MAJOR-03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteSettleOutcome {
    pub owner_cpu: usize,
    pub need_kick: bool,
}

/// Settle outstanding active execution on a task currently running on a REMOTE
/// CPU and report whether `owner_cpu` requires a reschedule kick (RT throttle,
/// CBS exhaustion, RR quantum expiry, Fair slice expiry, or cgroup quota
/// throttling/contention deferral — A5-MAJOR-03).
pub fn settle_remote_exec_locked_with_outcome(
    proc: &mut crate::process::Process,
    now_mono_ns: u64,
    now_budget_ns: u64,
    tick_ns: u64,
    defer_cgroup_for_blocking_flush: bool,
) -> Option<RemoteSettleOutcome> {
    if !proc.on_cpu.load(AtomicOrdering::Acquire) || !proc.eevdf.is_exec_active() {
        return None;
    }
    let owner_cpu = (proc.last_cpu as usize).min(cpu_local::MAX_CPUS - 1);
    let delta_ns = proc.eevdf.take_elapsed_ns(now_mono_ns);
    if delta_ns == 0 {
        return Some(RemoteSettleOutcome {
            owner_cpu,
            need_kick: false,
        });
    }

    let whole_ticks = proc.eevdf.credit_cpu_time_ticks(delta_ns, tick_ns);
    if whole_ticks > 0 {
        proc.cpu_time = proc.cpu_time.saturating_add(whole_ticks);
    }
    // Consume any pre-existing `pending_sys_samples` FIRST for task-level
    // `sys_ticks_u64` / `remote_unclassified_ticks` reconciliation so
    // `sys_ticks_u64 + remote_unclassified_ticks <= cpu_time` holds
    // unconditionally (B4-02 / A4-MINOR-01 / C4-M3).
    //
    // Keep cgroup nanosecond attribution separate from fractional task-tick
    // `pending_sys_samples` (whose originating fractional local nanoseconds were
    // ALREADY attributed to cgroup `cpu_system_ns`), so remote settlement leaves
    // the newly settled `delta_ns` unclassified until real owner samples arrive
    // and matches local mode attribution identically (A7-MINOR-02).
    let _ = reconcile_remote_credited_ticks(proc, whole_ticks);
    let direct_sys_ns = 0u64;
    let delta_unclassified_ns = delta_ns;

    let charged_cgid = proc.cgroup_id;
    let (
        existing_debt,
        existing_debt_sys,
        existing_unclassified_debt,
        existing_usage_debt,
        existing_usage_sys,
        existing_usage_unclass,
    ) = if proc.cpu_quota_debt_cgid == charged_cgid {
        let ext = proc.exec_ext();
        let q = proc.cpu_quota_debt_ns;
        let qs = ext.cpu_quota_sys_debt_ns.min(q);
        let qu = ext.cpu_quota_unclassified_debt_ns.min(q.saturating_sub(qs));
        let u = ext.cpu_usage_debt_ns;
        let us = ext.cpu_usage_sys_debt_ns.min(u);
        let uu = ext.cpu_usage_unclassified_debt_ns.min(u.saturating_sub(us));
        (q, qs, qu, u, us, uu)
    } else {
        proc.cpu_quota_debt_ns = 0;
        let ext = proc.exec_ext_mut();
        ext.cpu_quota_sys_debt_ns = 0;
        ext.cpu_quota_unclassified_debt_ns = 0;
        ext.cpu_usage_debt_ns = 0;
        ext.cpu_usage_sys_debt_ns = 0;
        ext.cpu_usage_unclassified_debt_ns = 0;
        (0, 0, 0, 0, 0, 0)
    };
    let total_charge_ns = delta_ns.saturating_add(existing_debt);
    let known_sys_ns = direct_sys_ns
        .saturating_add(existing_debt_sys)
        .min(total_charge_ns);
    let total_unclassified_ns = delta_unclassified_ns
        .saturating_add(existing_unclassified_debt)
        .min(total_charge_ns.saturating_sub(known_sys_ns));
    let known_user_ns = total_charge_ns
        .saturating_sub(known_sys_ns)
        .saturating_sub(total_unclassified_ns);
    let mut need_kick = false;
    let enforce_quota = !proc.needs_exit_progress();
    if defer_cgroup_for_blocking_flush {
        proc.cpu_quota_debt_cgid = charged_cgid;
        proc.cpu_quota_debt_ns = total_charge_ns;
        let ext = proc.exec_ext_mut();
        ext.cpu_quota_sys_debt_ns = known_sys_ns;
        ext.cpu_quota_unclassified_debt_ns = total_unclassified_ns;
    } else {
        if !try_repay_mode_debt_locked(proc) {
            record_deferred_cgroup_debt(owner_cpu, proc.pid);
        }
        if existing_usage_debt > 0 {
            if existing_usage_unclass == 0 {
                if crate::cgroup::try_charge_cgroup_usage_only_split(
                    charged_cgid,
                    existing_usage_debt,
                    existing_usage_sys,
                ) {
                    let ext = proc.exec_ext_mut();
                    ext.cpu_usage_debt_ns = 0;
                    ext.cpu_usage_sys_debt_ns = 0;
                    ext.cpu_usage_unclassified_debt_ns = 0;
                } else {
                    record_deferred_cgroup_debt(owner_cpu, proc.pid);
                }
            } else if crate::cgroup::try_charge_cgroup_usage_only_unclassified(
                charged_cgid,
                existing_usage_debt,
            ) {
                let ext = proc.exec_ext_mut();
                ext.cpu_usage_debt_ns = 0;
                ext.cpu_usage_sys_debt_ns = 0;
                ext.cpu_usage_unclassified_debt_ns = 0;
                let u_known_user = existing_usage_debt
                    .saturating_sub(existing_usage_sys)
                    .saturating_sub(existing_usage_unclass);
                land_or_defer_mode_split_locked(
                    proc,
                    owner_cpu,
                    charged_cgid,
                    u_known_user,
                    existing_usage_sys,
                );
                append_remote_unclassified_locked(
                    proc,
                    owner_cpu,
                    charged_cgid,
                    existing_usage_unclass,
                );
            } else {
                record_deferred_cgroup_debt(owner_cpu, proc.pid);
            }
        }
        if total_charge_ns > 0 {
            // Charge `cpu_time_ns` and `cpu.max` quota ONCE without
            // provisionally attributing unclassified remote execution to
            // `cpu_user_ns` (B4-04 / A4-MINOR-02 / C4-M4).
            match crate::cgroup::charge_cgroup_exec_unclassified(
                charged_cgid,
                total_charge_ns,
                now_budget_ns,
            ) {
                crate::cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                    proc.cpu_quota_debt_ns = total_charge_ns;
                    let ext = proc.exec_ext_mut();
                    ext.cpu_quota_sys_debt_ns = known_sys_ns;
                    ext.cpu_quota_unclassified_debt_ns = total_unclassified_ns;
                    proc.cpu_quota_debt_cgid = charged_cgid;
                    record_deferred_cgroup_debt(owner_cpu, proc.pid);
                    if enforce_quota {
                        need_kick = true;
                        crate::cgroup::note_throttle_expiry_on_cpu(
                            owner_cpu,
                            now_budget_ns.saturating_add(tick_ns),
                        );
                    }
                }
                crate::cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                    // Preserve `total_unclassified_ns` across `UsageContentionDeferred`
                    // so subsequent repayment before owner samples never turns it into
                    // `cpu_user_ns` (A5-MINOR-02 / B5-01 / C5-M2).
                    let ext = proc.exec_ext_mut();
                    ext.cpu_usage_debt_ns = ext.cpu_usage_debt_ns.saturating_add(total_charge_ns);
                    ext.cpu_usage_sys_debt_ns = ext
                        .cpu_usage_sys_debt_ns
                        .saturating_add(known_sys_ns)
                        .min(ext.cpu_usage_debt_ns);
                    ext.cpu_usage_unclassified_debt_ns = ext
                        .cpu_usage_unclassified_debt_ns
                        .saturating_add(total_unclassified_ns)
                        .min(
                            ext.cpu_usage_debt_ns
                                .saturating_sub(ext.cpu_usage_sys_debt_ns),
                        );
                    ext.cpu_quota_sys_debt_ns = 0;
                    ext.cpu_quota_unclassified_debt_ns = 0;
                    proc.cpu_quota_debt_ns = 0;
                    proc.cpu_quota_debt_cgid = charged_cgid;
                    record_deferred_cgroup_debt(owner_cpu, proc.pid);
                }
                status @ (crate::cgroup::CpuQuotaStatus::Throttled(_)
                | crate::cgroup::CpuQuotaStatus::Allowed
                | crate::cgroup::CpuQuotaStatus::Unlimited) => {
                    proc.cpu_quota_debt_ns = 0;
                    {
                        let ext = proc.exec_ext_mut();
                        ext.cpu_quota_sys_debt_ns = 0;
                        ext.cpu_quota_unclassified_debt_ns = 0;
                    }
                    if let crate::cgroup::CpuQuotaStatus::Throttled(until) = status {
                        crate::cgroup::note_throttle_expiry_on_cpu(owner_cpu, until);
                        if enforce_quota {
                            need_kick = true;
                        }
                    }
                    // Immediately land any already-classified portion (e.g.
                    // `pending_sys_samples` or previously classified debt).
                    land_or_defer_mode_split_locked(
                        proc,
                        owner_cpu,
                        charged_cgid,
                        known_user_ns,
                        known_sys_ns,
                    );
                    // Retain the unclassified remote execution tagged with its
                    // originating cgroup ID for exact owner-side mode
                    // reconciliation without double-charging usage or quota.
                    append_remote_unclassified_locked(
                        proc,
                        owner_cpu,
                        charged_cgid,
                        total_unclassified_ns,
                    );
                }
            }
        }
    }

    let terminal = matches!(
        proc.state,
        crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
    );
    let now_rt_ns = rt_clock_now_ns(now_mono_ns, now_budget_ns);
    let policy = proc.sched_policy;
    let effective = proc.sched_class();
    let (fb_until, fb_handle) = {
        let ext = proc.exec_ext();
        (ext.exec_pi_fallback_until_ns, ext.exec_pi_fallback_rt_epoch)
    };
    let mut rt_need_kick = false;
    let mut fair_need_kick = false;
    // Share ONE `i64::MAX / 4` virtual-service saturation budget across all
    // Fair fallback callbacks dispatched during this remote settlement (`B23-07`).
    let mut fair_vdelta_budget = (i64::MAX / 4) as u64;
    let _ = for_each_pi_fallback_segment(
        policy,
        effective,
        fb_until,
        fb_handle,
        owner_cpu,
        now_rt_ns,
        delta_ns,
        |re, seg_ns| {
            if seg_ns > 0 && rt_bandwidth_account_remote(owner_cpu, re, seg_ns) {
                rt_need_kick = true;
                if owner_cpu < 64 {
                    crate::process::notify_cpuset_kick_cpus(1u64 << owner_cpu);
                }
            }
        },
        |fe, seg_ns| {
            if seg_ns == 0 || terminal || policy == SCHED_RR {
                return;
            }
            let fair_end_ns = if now_mono_ns != 0 { fe } else { 0 };
            if proc.eevdf.needs_vruntime_place {
                record_unplaced_fair_exec_at(proc, seg_ns, fair_end_ns);
            } else if account_fair_slice_update_at_bounded(
                proc,
                seg_ns,
                fair_end_ns,
                tick_ns,
                &mut fair_vdelta_budget,
            ) {
                fair_need_kick = true;
            }
        },
    );
    need_kick |= rt_need_kick || fair_need_kick;

    if !terminal
        && policy == SCHED_DEADLINE
        && proc.sched_runtime > 0
        && proc.sched_deadline > 0
        && proc.sched_period > 0
        && (proc.dl.reserved_bw_units != 0 || proc.dl.abs_deadline_ns != 0)
    {
        let (dl_rt, dl_dl, dl_per) = (proc.sched_runtime, proc.sched_deadline, proc.sched_period);
        if proc
            .dl
            .account_exec(delta_ns, now_budget_ns, dl_rt, dl_dl, dl_per)
        {
            need_kick = true;
            if proc.dl.throttled && proc.dl.replenish_ns > 0 {
                crate::process::note_dl_replenish_ns(owner_cpu, proc.dl.replenish_ns);
            }
        }
    }

    if !terminal && policy == SCHED_RR {
        let rr_expired = proc.eevdf.account_rr_exec(delta_ns);
        let ticks_div = tick_ns.max(1);
        proc.time_slice = proc.eevdf.slice_remaining_ns.div_ceil(ticks_div).max(1) as u32;
        if rr_expired {
            proc.eevdf.rt_enqueue_seq = 0;
            need_kick = true;
        }
    }

    refresh_pi_fallback_exec_state(proc, owner_cpu, now_rt_ns);

    Some(RemoteSettleOutcome {
        owner_cpu,
        need_kick,
    })
}

pub fn settle_remote_exec_locked(
    proc: &mut crate::process::Process,
    now_mono_ns: u64,
    now_budget_ns: u64,
    tick_ns: u64,
    defer_cgroup_for_blocking_flush: bool,
) -> Option<usize> {
    settle_remote_exec_locked_with_outcome(
        proc,
        now_mono_ns,
        now_budget_ns,
        tick_ns,
        defer_cgroup_for_blocking_flush,
    )
    .map(|o| o.owner_cpu)
}

/// Outcome of inspecting/retrying a task's deferred cgroup execution debt
/// (`cpu_quota_debt_ns`) while holding its PCB lock during ready-queue migration
/// (R7-01 / R7-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MigrationDebtState {
    /// `true` iff `proc.cpu_quota_debt_ns > 0` still remains after retrying
    /// (transient cgroup lock contention) and MUST be published to the
    /// destination (or rollback source) CPU's deferred-debt tracker.
    pub has_deferred_debt: bool,
    /// Throttle expiry returned if retrying the debt just throttled the cgroup.
    pub throttle_until: Option<u64>,
}

/// Retry any pending `cpu_quota_debt_ns` on an off-CPU task about to migrate
/// between ready queues, without double-charging CBS, RT, RR, or `cpuacct`.
///
/// Called under the task's PCB lock (`READY_QUEUE -> PCB -> CGROUP_REGISTRY`
/// non-blocking order). If the cgroup lock is transiently contended, returns
/// `has_deferred_debt = true` so the migration explicitly transfers recovery
/// responsibility to the destination CPU (or back to the source CPU on rollback).
pub fn settle_or_capture_migration_debt_locked(
    proc: &mut crate::process::Process,
    now_ns: u64,
) -> MigrationDebtState {
    settle_or_capture_migration_debt_with_ops(
        proc,
        now_ns,
        crate::cgroup::try_charge_cgroup_usage_only_split,
        crate::cgroup::charge_cgroup_exec_split,
    )
}

fn settle_or_capture_migration_debt_with_ops_and_mode<U, Q, M>(
    proc: &mut crate::process::Process,
    now_ns: u64,
    try_usage_only: U,
    try_quota_exec: Q,
    try_mode_split: M,
) -> MigrationDebtState
where
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
    M: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
{
    if !has_pending_cgroup_debt(proc) {
        return MigrationDebtState::default();
    }
    let throttle_until = match retry_cgroup_exec_debt_with_ops_and_mode(
        proc,
        now_ns,
        try_usage_only,
        crate::cgroup::try_charge_cgroup_usage_only_unclassified,
        try_quota_exec,
        crate::cgroup::charge_cgroup_exec_unclassified,
        try_mode_split,
    ) {
        crate::cgroup::CpuQuotaStatus::Throttled(until) => Some(until),
        crate::cgroup::CpuQuotaStatus::ContentionDeferred(_)
        | crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
        | crate::cgroup::CpuQuotaStatus::Allowed
        | crate::cgroup::CpuQuotaStatus::Unlimited => None,
    };
    MigrationDebtState {
        has_deferred_debt: has_pending_cgroup_debt(proc),
        throttle_until,
    }
}

fn settle_or_capture_migration_debt_with_ops<U, Q>(
    proc: &mut crate::process::Process,
    now_ns: u64,
    try_usage_only: U,
    try_quota_exec: Q,
) -> MigrationDebtState
where
    U: FnMut(crate::cgroup::CgroupId, u64, u64) -> bool,
    Q: FnMut(crate::cgroup::CgroupId, u64, u64, u64) -> crate::cgroup::CpuQuotaStatus,
{
    settle_or_capture_migration_debt_with_ops_and_mode(
        proc,
        now_ns,
        try_usage_only,
        try_quota_exec,
        crate::cgroup::try_add_cpu_mode_split,
    )
}

/// Publish transferred deferred-debt and/or throttle-expiry tracking onto
/// `cpu_id` after a ready-queue migration commit, rejection, or rollback
/// (R7-01 / R7-2).
#[inline]
pub fn publish_migrated_debt_tracking(
    cpu_id: usize,
    pid: crate::process::ProcessId,
    debt: MigrationDebtState,
    now_ns: u64,
    tick_ns: u64,
) {
    if debt.has_deferred_debt {
        record_deferred_cgroup_debt(cpu_id, pid);
        crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(tick_ns));
    }
    if let Some(until_ns) = debt.throttle_until {
        if until_ns != u64::MAX {
            crate::cgroup::note_throttle_expiry_on_cpu(cpu_id, until_ns);
        }
    }
}

/// Publish transferred deferred-debt and/or throttle-expiry tracking onto
/// `cpu_id` **while still holding the destination (or rollback source) ready
/// queue lock** (R8-1 / R8-01).
///
/// Lock-free (atomics only): calling this before releasing the queue guard
/// guarantees that any subsequent `select_next_with_cursor_in_queue` on
/// `cpu_id` sees the transferred debtor in `DEFERRED_CGROUP_DEBT[cpu_id]`
/// before scanning `SCHED_DEADLINE` siblings, even if the migrating CPU stalls
/// on source-queue cleanup.
#[inline]
pub fn publish_migrated_debt_under_queue_lock(
    cpu_id: usize,
    pid: crate::process::ProcessId,
    debt: Option<(MigrationDebtState, u64)>,
    tick_ns: u64,
) {
    if let Some((debt_state, debt_now_ns)) = debt {
        publish_migrated_debt_tracking(cpu_id, pid, debt_state, debt_now_ns, tick_ns);
    }
}

/// Bounded non-wrapping overflow-recovery cursor state separating forward
/// traversal progress from sweep certification (R6-01 / R6-02 / R7-04).
///
/// - `after`: non-wrapping position strictly advancing toward the highest key;
///   NEVER reset mid-sweep on queue mutations or overflow-epoch increments so
///   high-key blocked debtors cannot starve under continuous queue churn.
///   On a static queue of `N` entries, a full pass completes in `ceil(N / budget)`
///   steps (`budget = 16`); under live churn, each step strictly advances across
///   up to `budget` distinct keys `> after` (visiting any keys inserted strictly
///   between `after` and a target key monotonically without restarting at 0).
/// - `certifiable`: remains `true` only when the entire pass from `None` to
///   end-of-queue ran without skips, queue mutations, or newer overflow epochs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredDebtRecoveryState<K: Copy> {
    pub after: Option<K>,
    pub sweep_overflow_epoch: u64,
    pub sweep_queue_epoch: u64,
    pub certifiable: bool,
}

impl<K: Copy> DeferredDebtRecoveryState<K> {
    pub const fn new() -> Self {
        Self {
            after: None,
            sweep_overflow_epoch: 0,
            sweep_queue_epoch: 0,
            certifiable: false,
        }
    }

    pub fn reset(&mut self) {
        self.after = None;
        self.sweep_overflow_epoch = 0;
        self.sweep_queue_epoch = 0;
        self.certifiable = false;
    }
}

/// Outcome of one bounded non-wrapping overflow-recovery step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferredDebtRecoveryStep {
    /// More entries remain strictly after `state.after`; schedule next step.
    InProgress,
    /// Reached end-of-queue cleanly with zero skips/mutations/newer overflows;
    /// caller may clear overflow via `finish_deferred_cgroup_debt_overflow(cpu, epoch)`.
    SweepCertified(u64),
    /// Reached end-of-queue, but skips, queue churn, or newer overflows
    /// invalidated certification; `state.after` has wrapped cleanly to `None`
    /// for a fresh certification sweep.
    SweepCompletedNeedsRecert,
}

/// Advance one bounded, strictly non-wrapping overflow-recovery step of up to
/// `budget` entries using `next_gt(after)` (which MUST return the smallest
/// entry strictly greater than `after`, or `None` at end-of-queue — never
/// wrapping back to the beginning).
pub fn advance_non_wrapping_recovery<K, V, Next, Visit>(
    state: &mut DeferredDebtRecoveryState<K>,
    live_overflow_epoch: u64,
    live_queue_epoch: u64,
    budget: usize,
    mut next_gt: Next,
    mut visit: Visit,
) -> DeferredDebtRecoveryStep
where
    K: Copy,
    Next: FnMut(Option<K>) -> Option<(K, V)>,
    Visit: FnMut(K, V) -> bool,
{
    if state.after.is_none() {
        state.sweep_overflow_epoch = live_overflow_epoch;
        state.sweep_queue_epoch = live_queue_epoch;
        state.certifiable = true;
    } else if state.sweep_overflow_epoch != live_overflow_epoch
        || state.sweep_queue_epoch != live_queue_epoch
    {
        // Queue churn or newer overflow invalidates certification of THIS pass
        // without resetting `state.after`, guaranteeing forward progress to
        // high-key debtors before restarting certification at `None`.
        state.certifiable = false;
    }

    let mut visited = 0usize;
    let mut reached_end = false;
    while visited < budget {
        let Some((key, val)) = next_gt(state.after) else {
            reached_end = true;
            break;
        };
        state.after = Some(key);
        visited += 1;
        if !visit(key, val) {
            state.certifiable = false;
        }
    }
    if !reached_end && next_gt(state.after).is_none() {
        reached_end = true;
    }

    if reached_end {
        let started_epoch = state.sweep_overflow_epoch;
        let can_certify = state.certifiable
            && started_epoch == live_overflow_epoch
            && state.sweep_queue_epoch == live_queue_epoch;
        state.reset();
        if can_certify {
            DeferredDebtRecoveryStep::SweepCertified(started_epoch)
        } else {
            DeferredDebtRecoveryStep::SweepCompletedNeedsRecert
        }
    } else {
        DeferredDebtRecoveryStep::InProgress
    }
}

/// Complete an uncontended bounded overflow recovery pass on `cpu_id`, clearing
/// overflow if and only if no newer overflow occurred after `started_epoch`.
#[inline]
pub fn finish_deferred_cgroup_debt_overflow(cpu_id: usize, started_epoch: u64) -> bool {
    if cpu_id < cpu_local::MAX_CPUS {
        DEFERRED_CGROUP_DEBT[cpu_id].finish_overflow_recovery(started_epoch)
    } else {
        false
    }
}

/// Reset per-CPU deferred cgroup debt trackers between hosted tests.
#[cfg(any(test, feature = "host_harness"))]
pub fn reset_deferred_cgroup_debt_for_test() {
    for tracker in &DEFERRED_CGROUP_DEBT {
        tracker.reset();
    }
}

/// Settle any outstanding execution interval on the currently executing task
/// while holding its PCB lock with local IRQs masked.
///
/// Consumes `take_elapsed_ns(now_mono_ns)` once, charges all budgets (including
/// any existing cgroup debt), publishes CBS replenishment deadlines, and applies
/// `disarm_mode` (`KeepArmed`, `Park`, or `Disarm`).
pub fn settle_current_exec_locked(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_mono_ns: u64,
    now_budget_ns: u64,
    tick_ns: u64,
    disarm_mode: ExecDisarmMode,
) -> Option<ExecBudgetResult> {
    settle_current_exec_locked_with_sys(
        proc,
        cpu_id,
        now_mono_ns,
        now_budget_ns,
        tick_ns,
        0,
        disarm_mode,
    )
}

/// Variant of [`settle_current_exec_locked`] that also reconciles `sys_samples`
/// drained from matching per-CPU `TICK_DEBT` before parking/disarming, and
/// passes the high-resolution monotonic settlement endpoint to RT bandwidth
/// period splitting.
pub fn settle_current_exec_locked_with_sys(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_mono_ns: u64,
    now_budget_ns: u64,
    tick_ns: u64,
    sys_samples: u64,
    disarm_mode: ExecDisarmMode,
) -> Option<ExecBudgetResult> {
    settle_current_exec_locked_with_samples(
        proc,
        cpu_id,
        now_mono_ns,
        now_budget_ns,
        tick_ns,
        0,
        sys_samples,
        disarm_mode,
    )
}

/// Full-precision local execution settlement carrying both `user_samples` and
/// `sys_samples` drained from matching per-CPU `TICK_DEBT`.
///
/// Uses `take_elapsed_or_fallback(now_mono_ns, fallback_ns)` where
/// `fallback_ns = (user_samples + sys_samples) * tick_ns` applies EXCLUSIVELY
/// when `exec_clock_state == ActiveUnclocked` (preserving zero delta for
/// `Inactive`, `Parked`, equal-clock, and regressed-clock cases — A3-MINOR-02 /
/// C-M2). Also reconciles remote unclassified ticks (B3-03) and clears
/// `exec_pi_fallback_until_ns` / `remote_unclassified_ticks` on disarm.
#[allow(clippy::too_many_arguments)]
pub fn settle_current_exec_locked_with_samples(
    proc: &mut crate::process::Process,
    cpu_id: usize,
    now_mono_ns: u64,
    now_budget_ns: u64,
    tick_ns: u64,
    user_samples: u64,
    sys_samples: u64,
    disarm_mode: ExecDisarmMode,
) -> Option<ExecBudgetResult> {
    let fallback_ns = user_samples
        .saturating_add(sys_samples)
        .saturating_mul(tick_ns);
    let delta_ns = proc
        .eevdf
        .take_elapsed_or_fallback(now_mono_ns, fallback_ns);
    let now_rt_ns = rt_clock_now_ns(now_mono_ns, now_budget_ns);
    let has_debt = has_pending_cgroup_debt(proc);
    let result = if delta_ns > 0 || has_debt {
        let out = charge_task_exec_budgets_with_samples_and_rt(
            proc,
            cpu_id,
            now_budget_ns,
            now_rt_ns,
            delta_ns,
            tick_ns,
            user_samples,
            sys_samples,
        );
        if out.dl_replenish_ns > 0 {
            crate::process::note_dl_replenish_ns(cpu_id, out.dl_replenish_ns);
        }
        Some(out)
    } else {
        // Route zero-duration sample drains through the common peek-aware
        // reconciliation helper so previously peeked migration samples are
        // deducted before resolving remote unclassified cgroup mode (B7-05).
        reconcile_parked_deferred_samples(proc, cpu_id, tick_ns, user_samples, sys_samples);
        None
    };
    match disarm_mode {
        ExecDisarmMode::KeepArmed => {}
        ExecDisarmMode::Park => {
            proc.eevdf.park_exec();
            clear_pi_fallback_exec_state(proc);
            crate::process::set_current_cpu_exec_parked(cpu_id, true);
        }
        ExecDisarmMode::Disarm => {
            disarm_task_exec_on_switch_out(proc, cpu_id);
            crate::process::set_current_cpu_exec_parked(cpu_id, false);
        }
    }
    result
}

#[cfg(test)]
pub(crate) static RT_BW_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod tests {
    extern crate std;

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
        assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 950_000_000);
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
        spinner.arm_exec(1_000_000);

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

    fn retry_hosted_sched_contention<T>(mut op: impl FnMut() -> Option<T>) -> T {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if let Some(val) = op() {
                return val;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "persistent hosted cgroup lock contention"
            );
            crate::cgroup::wait_for_registry_quiesce_for_test();
            std::thread::yield_now();
        }
    }

    fn drain_cgroup_debt_bounded(
        proc: &mut crate::process::Process,
        now_ns: u64,
    ) -> crate::cgroup::CpuQuotaStatus {
        retry_hosted_sched_contention(|| {
            if !has_pending_cgroup_debt(proc) {
                return Some(crate::cgroup::CpuQuotaStatus::Allowed);
            }
            let status = retry_cgroup_exec_debt_locked(proc, now_ns);
            (!matches!(
                status,
                crate::cgroup::CpuQuotaStatus::ContentionDeferred(_)
                    | crate::cgroup::CpuQuotaStatus::UsageContentionDeferred
            ) && !has_pending_cgroup_debt(proc))
            .then_some(status)
        })
    }

    #[test]
    fn switch_out_exact_exec_charges_cgroup_quota_cpuacct_dl_and_rt_without_ticks() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits, CpuQuotaStatus};
        use crate::process::{Process, ProcessNameSnapshot};

        struct DeferredDebtCleanupGuard;
        impl Drop for DeferredDebtCleanupGuard {
            fn drop(&mut self) {
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();
        let _cleanup = DeferredDebtCleanupGuard;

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
            proc.eevdf.arm_exec(1_000_000);

            // Switch-out at +700 us without any 1 ms tick firing.
            let delta = proc.eevdf.take_elapsed_ns(1_700_000);
            assert_eq!(delta, 700_000);
            let res = charge_task_exec_budgets(&mut proc, 2, 1_000_000, delta, TICK_NS);
            let mut throttled_now = res.preempted_by_quota && !res.quota_contention_deferred;
            if has_pending_cgroup_debt(&proc) {
                throttled_now |= matches!(
                    drain_cgroup_debt_bounded(&mut proc, 1_000_000),
                    CpuQuotaStatus::Throttled(_)
                );
            }
            assert!(!throttled_now);
            assert_eq!(
                cg.get_stats().cpu_time_ns,
                700_000,
                "switch-out after 700 us must charge exact 700 us to cgroup cpuacct"
            );

            // Subsequent 1 ms tick at 2_000_000 ns charges only the remaining 300 us (no double-bill).
            let tick_delta = proc.eevdf.take_elapsed_or_fallback(2_000_000, TICK_NS);
            assert_eq!(tick_delta, 300_000);
            let _ = charge_task_exec_budgets(&mut proc, 2, 2_000_000, tick_delta, TICK_NS);
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 2_000_000);
            }
            assert_eq!(
                cg.get_stats().cpu_time_ns,
                1_000_000,
                "700 us switch-out + 300 us tick remainder must sum to 1_000_000 ns"
            );
            assert_eq!(proc.cpu_time, 1);

            // Sub-microsecond bursts (1000 x 500 ns) accumulate with zero truncation loss.
            let mut sub_clock = 2_000_000u64;
            for _ in 0..1_000u64 {
                sub_clock += 500;
                let d = proc.eevdf.take_elapsed_ns(sub_clock);
                assert_eq!(d, 500);
                let _ = charge_task_exec_budgets(&mut proc, 2, 2_000_000, d, TICK_NS);
                if has_pending_cgroup_debt(&proc) {
                    let _ = drain_cgroup_debt_bounded(&mut proc, 2_000_000);
                }
            }
            assert_eq!(cg.get_stats().cpu_time_ns, 1_500_000);

            // Tick-evasion loop: compute 800 us and sleep across every 1 ms tick
            // (zero ticks ever hit while running). After 11 iterations (8.8 ms + 1.5 ms = 10.3 ms > 10 ms)
            // cpu.max must throttle the cgroup and increment nr_throttled.
            let mut throttled = false;
            let mut clock_mono = 3_100_000u64;
            for step in 0..13u64 {
                proc.eevdf.arm_exec(clock_mono);
                clock_mono += 800_000; // 800 us compute
                let d = proc.eevdf.take_elapsed_ns(clock_mono);
                assert_eq!(d, 800_000);
                proc.eevdf.park_exec(); // parked across tick
                let period_now = (3 + step).saturating_mul(TICK_NS);
                let out = charge_task_exec_budgets(&mut proc, 2, period_now, d, TICK_NS);
                let mut hit = out.preempted_by_quota && !out.quota_contention_deferred;
                if has_pending_cgroup_debt(&proc) {
                    hit |= matches!(
                        drain_cgroup_debt_bounded(&mut proc, period_now),
                        CpuQuotaStatus::Throttled(_)
                    );
                }
                if hit {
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
            let status = retry_hosted_sched_contention(|| {
                match cgroup::charge_cpu_quota(cgid, 1, 20_000_000) {
                    CpuQuotaStatus::ContentionDeferred(_) => None,
                    other => Some(other),
                }
            });
            assert!(
                matches!(status, CpuQuotaStatus::Throttled(_)),
                "expected Throttled until period replenishment, got {status:?}"
            );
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
            proc.eevdf.arm_exec(5_000_000);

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
            proc.eevdf.arm_exec(10_000_000);

            let d1 = proc.eevdf.take_elapsed_ns(10_700_000);
            assert_eq!(d1, 700_000);
            let out1 = charge_task_exec_budgets(&mut proc, 2, 10_000_000, d1, TICK_NS);
            assert!(!out1.rt_throttled);
            assert_eq!(RT_BW_WINDOWS[2].inner.lock().consumed_ns, 700_000);
        }

        // Drain any CPU-2 deferred debt tracker slot recorded under transient
        // registry contention and verify the tracker ends clean (C-m2).
        let _ = drain_deferred_cgroup_debt_with_lookup(2, 20_000_000, TICK_NS, |pid| {
            if pid == 910_001 {
                Some(Some(alloc::sync::Arc::clone(&pcb)))
            } else {
                Some(None)
            }
        });
        assert!(!deferred_cgroup_debt_has_pending_for_test(2));

        let _ = cgroup::delete_cgroup(cgid);
    }

    #[test]
    fn exec_clock_states_preserve_long_deltas_reject_parked_and_equal_fabrication() {
        let mut entity = EevdfEntity::new_initial(NICE_0_LOAD);
        // Inactive with valid clock must not implicitly arm or fabricate a tick.
        assert_eq!(entity.take_elapsed_ns(5_000_000), 0);
        assert_eq!(entity.exec_start_ns, 0);
        assert_eq!(entity.take_elapsed_or_fallback(5_000_000, 1_000_000), 0);

        // Parked in-place task must always return 0 even on fallback tick (remote signal wake race).
        entity.arm_exec(5_000_000);
        entity.park_exec();
        assert!(entity.is_exec_parked());
        assert_eq!(entity.take_elapsed_ns(8_000_000), 0);
        assert_eq!(entity.take_elapsed_or_fallback(8_000_000, 1_000_000), 0);
        assert_eq!(entity.take_elapsed_or_fallback(0, 1_000_000), 0);

        // ActiveUnclocked (early boot) uses fallback until monotonic clock becomes nonzero.
        entity.arm_exec(0);
        assert_eq!(entity.exec_clock_state, ExecClockState::ActiveUnclocked);
        assert_eq!(entity.take_elapsed_or_fallback(0, 1_000_000), 1_000_000);
        assert_eq!(
            entity.take_elapsed_or_fallback(10_000_000, 1_000_000),
            1_000_000
        );
        assert_eq!(entity.exec_clock_state, ExecClockState::Active);
        assert_eq!(entity.exec_start_ns, 10_000_000);

        // Equal and regressed monotonic timestamps must return 0 and NEVER move anchor backwards.
        assert_eq!(entity.take_elapsed_ns(10_000_000), 0);
        assert_eq!(entity.take_elapsed_or_fallback(10_000_000, 1_000_000), 0);
        assert_eq!(entity.take_elapsed_ns(9_500_000), 0);
        assert_eq!(entity.take_elapsed_or_fallback(9_500_000, 1_000_000), 0);
        assert_eq!(entity.exec_start_ns, 10_000_000);

        // Long interval (> MAX_SLICE_NS = 100 ms) must NOT be clamped/discarded.
        assert_eq!(entity.take_elapsed_ns(260_000_000), 250_000_000);
        assert_eq!(entity.exec_start_ns, 260_000_000);

        // EEVDF place() and save_lag_for_reason() must NOT clear an active execution clock.
        entity.place(50_000_000, false);
        assert_eq!(entity.exec_start_ns, 260_000_000);
        assert_eq!(entity.exec_clock_state, ExecClockState::Active);
        entity.save_lag_for_reason(50_000_000, DequeueReason::Throttle);
        assert_eq!(entity.exec_start_ns, 260_000_000);
        assert_eq!(entity.exec_clock_state, ExecClockState::Active);
    }

    #[test]
    fn shared_cgroup_and_rt_exhaustion_blocks_siblings_and_tracks_overrun_usage() {
        use crate::cgroup::{
            self, CgroupControllers, CgroupLimits, CpuQuotaEligibility, CpuQuotaStatus,
        };
        use crate::process::{Process, ProcessNameSnapshot};

        struct SharedCleanupGuard;
        impl Drop for SharedCleanupGuard {
            fn drop(&mut self) {
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();
        let _cleanup = SharedCleanupGuard;

        // Shared parent (2 ms quota / 100 ms) with unlimited child containing tasks A and B.
        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create parent");
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((2_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent quota");
        let child =
            cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("create child");

        let pcb_a = Process::try_new_pcb(
            910_011,
            0,
            ProcessNameSnapshot::from_parts("sib_a", ""),
            120,
        )
        .expect("pcb a");
        {
            let mut a = pcb_a.lock();
            a.cgroup_id = child.id();
            a.eevdf.arm_exec(10_000_000);
            // Exhaust parent's 2 ms quota in one 2.5 ms burst.
            let d = a.eevdf.take_elapsed_ns(12_500_000);
            let out = charge_task_exec_budgets(&mut a, 3, 10_000_000, d, TICK_NS);
            let mut hit = out.preempted_by_quota && !out.quota_contention_deferred;
            if has_pending_cgroup_debt(&a) {
                hit |= matches!(
                    drain_cgroup_debt_bounded(&mut a, 10_000_000),
                    CpuQuotaStatus::Throttled(_)
                );
            }
            assert!(hit);
            // Sibling in the same unlimited child immediately sees parent throttling.
            let elig = retry_hosted_sched_contention(|| {
                let e =
                    cgroup::check_cpu_quota_eligibility_for_cpu(child.id(), 11_000_000, Some(3));
                (e != CpuQuotaEligibility::Contended).then_some(e)
            });
            assert!(matches!(elig, CpuQuotaEligibility::ThrottledUntil(_)));
            // Additional execution while already throttled still records cpuacct without inflating nr_throttled.
            let throttled_before = parent.get_stats().cpu_nr_throttled;
            let _ = charge_task_exec_budgets(&mut a, 3, 12_000_000, 500_000, TICK_NS);
            if has_pending_cgroup_debt(&a) {
                let _ = drain_cgroup_debt_bounded(&mut a, 12_000_000);
            }
            assert_eq!(child.get_stats().cpu_time_ns, 3_000_000);
            assert_eq!(parent.get_stats().cpu_time_ns, 3_000_000);
            assert_eq!(parent.get_stats().cpu_nr_throttled, throttled_before);
        }

        // RT bandwidth exhaustion by FIFO A rejects native RT peer B and falls back PI-boosted Fair to Fair.
        let pcb_rt = Process::try_new_pcb(
            910_012,
            0,
            ProcessNameSnapshot::from_parts("fifo_a", ""),
            10,
        )
        .expect("pcb rt");
        {
            let mut rt = pcb_rt.lock();
            rt.sched_policy = SCHED_FIFO;
            rt.priority = 10;
            rt.eevdf.arm_exec(20_000_000);
            let d = rt.eevdf.take_elapsed_ns(970_000_000);
            assert_eq!(d, 950_000_000); // > 100 ms, must not be clamped!
            let out = charge_task_exec_budgets(&mut rt, 3, 20_000_000, d, TICK_NS);
            assert!(out.rt_throttled);
            // Native RT peer is ineligible; PI-boosted Fair owner falls back to Fair.
            assert_eq!(
                dispatch_class(SCHED_FIFO, SchedClass::RealTime, 3, 20_000_000),
                None
            );
            assert_eq!(
                dispatch_class(SCHED_OTHER, SchedClass::RealTime, 3, 20_000_000),
                Some(SchedClass::Fair)
            );
        }

        // Drain any CPU-3 deferred debt tracker slot recorded under transient
        // registry contention and verify the tracker ends clean (C-m2).
        let _ = drain_deferred_cgroup_debt_with_lookup(3, 20_000_000, TICK_NS, |pid| {
            if pid == 910_011 {
                Some(Some(alloc::sync::Arc::clone(&pcb_a)))
            } else {
                Some(None)
            }
        });
        assert!(!deferred_cgroup_debt_has_pending_for_test(3));

        let _ = cgroup::delete_cgroup(child.id());
        let _ = cgroup::delete_cgroup(parent.id());
    }

    #[test]
    fn exit_charges_cgroup_quota_and_never_resurrects_released_cbs_entity() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits, CpuQuotaStatus};
        use crate::process::{Process, ProcessNameSnapshot, ProcessState};

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create exit cg");
        cg.set_limit(CgroupLimits {
            cpu_max: Some((1_000, 100_000)),
            ..Default::default()
        })
        .expect("set quota");

        let pcb = Process::try_new_pcb(
            910_021,
            0,
            ProcessNameSnapshot::from_parts("short_exit", ""),
            120,
        )
        .expect("exit pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            // Simulate teardown_claimed already set before terminal settlement.
            proc.teardown_claimed.store(true, AtomicOrdering::Release);
            assert!(proc.needs_exit_progress());

            let out = charge_task_exec_budgets(&mut proc, 4, 5_000_000, 1_500_000, TICK_NS);
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 5_000_000);
            }
            // Exit progress is NOT preempted, yet the cgroup IS charged and throttled!
            assert!(!out.preempted_by_quota);
            assert_eq!(cg.get_stats().cpu_time_ns, 1_500_000);
            assert!(cg.get_stats().cpu_nr_throttled >= 1);
            let status = retry_hosted_sched_contention(|| {
                match cgroup::charge_cpu_quota(cg.id(), 1, 6_000_000) {
                    CpuQuotaStatus::ContentionDeferred(_) => None,
                    other => Some(other),
                }
            });
            assert!(
                matches!(status, CpuQuotaStatus::Throttled(_)),
                "expected Throttled after exit charge, got {status:?}"
            );
        }

        // Released CBS entity on a Zombie must never be re-initialized by charge_task_exec_budgets.
        let dl_pcb = Process::try_new_pcb(
            910_022,
            0,
            ProcessNameSnapshot::from_parts("zombie_dl", ""),
            0,
        )
        .expect("zombie dl pcb");
        {
            let mut proc = dl_pcb.lock();
            proc.sched_policy = SCHED_DEADLINE;
            proc.sched_runtime = 1_000_000;
            proc.sched_deadline = 10_000_000;
            proc.sched_period = 10_000_000;
            proc.dl.init_cbs(5_000_000, 1_000_000, 10_000_000);
            proc.state = ProcessState::Zombie;
            proc.dl.release_bandwidth();
            assert_eq!(proc.dl.abs_deadline_ns, 0);

            let out = charge_task_exec_budgets(&mut proc, 4, 6_000_000, 500_000, TICK_NS);
            assert!(!out.dl_throttled);
            assert_eq!(out.dl_replenish_ns, 0);
            assert_eq!(proc.dl.abs_deadline_ns, 0);
            assert_eq!(proc.dl.remaining_runtime_ns, 0);
        }

        let _ = cgroup::delete_cgroup(cg.id());
        reset_deferred_cgroup_debt_for_test();
        assert!(!deferred_cgroup_debt_has_pending_for_test(4));
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn exact_rr_quantum_overshoot_quota_preempt_fair_progress_and_short_burst_reasons() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();

        // 1. Exact RR quantum with overshoot carry-over and preservation across reset_time_slice().
        let rr_pcb = Process::try_new_pcb(
            910_031,
            0,
            ProcessNameSnapshot::from_parts("rr_exact", ""),
            20,
        )
        .expect("rr pcb");
        {
            let mut rr = rr_pcb.lock();
            rr.sched_policy = SCHED_RR;
            rr.priority = 20;
            rr.init_rr_quantum();
            rr.eevdf.rt_enqueue_seq = 42;

            let out1 = charge_task_exec_budgets(&mut rr, 5, 10_000_000, 60_000_000, TICK_NS);
            assert!(!out1.rr_expired);
            assert_eq!(rr.eevdf.slice_remaining_ns, 40_000_000);
            assert_eq!(rr.time_slice, 40);
            assert_eq!(rr.eevdf.rt_enqueue_seq, 42);

            // reset_time_slice() (e.g., no-op setparam or PI recompute) preserves remaining RR quantum.
            rr.reset_time_slice();
            assert_eq!(rr.eevdf.slice_remaining_ns, 40_000_000);
            assert_eq!(rr.time_slice, 40);

            // Second burst of 40.5 ms expires RR quantum, clears rt_enqueue_seq, and carries 0.5 ms overshoot.
            let out2 = charge_task_exec_budgets(&mut rr, 5, 50_000_000, 40_500_000, TICK_NS);
            assert!(out2.rr_expired);
            assert_eq!(rr.eevdf.rt_enqueue_seq, 0);
            assert_eq!(rr.eevdf.slice_remaining_ns, 99_500_000);
            assert_eq!(rr.time_slice, 100);
        }

        // 2. Fair task hitting cgroup quota preemption STILL advances vruntime/slice, and
        //    throttling or post-expiry blocking does NOT re-arm short_burst.
        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("fair quota cg");
        cg.set_limit(CgroupLimits {
            cpu_max: Some((500, 100_000)),
            ..Default::default()
        })
        .expect("set tight quota");
        let fair_pcb = Process::try_new_pcb(
            910_032,
            0,
            ProcessNameSnapshot::from_parts("fair_q", ""),
            120,
        )
        .expect("fair pcb");
        {
            let mut fair = fair_pcb.lock();
            fair.cgroup_id = cg.id();
            fair.refresh_eevdf_weight();
            fair.eevdf.place(10_000_000, true);
            let vr_before = fair.eevdf.vruntime;

            // 1 ms burst exhausts both 500 us quota AND 1 ms short-burst slice.
            let out = charge_task_exec_budgets(&mut fair, 5, 10_000_000, 1_000_000, TICK_NS);
            if has_pending_cgroup_debt(&fair) {
                let _ = drain_cgroup_debt_bounded(&mut fair, 10_000_000);
            }
            assert!(out.preempted_by_quota);
            assert!(out.fair_slice_expired);
            assert!(
                fair.eevdf.vruntime > vr_before,
                "quota-preempted fair task must still advance vruntime"
            );
            assert!(!fair.eevdf.short_burst);
            assert!(fair.eevdf.burst_slice_expired);

            // Blocking right after slice expiry (even with renewed full slice_remaining_ns)
            // must NOT immediately re-arm short_burst.
            let vr = fair.eevdf.vruntime;
            fair.eevdf
                .save_lag_for_reason(vr, DequeueReason::VoluntaryBlock);
            assert!(!fair.eevdf.short_burst);

            // Re-placing starts a fresh burst, but Throttle dequeue must never grant short_burst.
            fair.eevdf.place(vr, false);
            assert!(!fair.eevdf.burst_slice_expired);
            let vr2 = fair.eevdf.vruntime;
            fair.eevdf.save_lag_for_reason(vr2, DequeueReason::Throttle);
            assert!(!fair.eevdf.short_burst);
        }

        let _ = cgroup::delete_cgroup(cg.id());
        reset_deferred_cgroup_debt_for_test();
        assert!(!deferred_cgroup_debt_has_pending_for_test(5));
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn inactive_clock_strictness_unclocked_fallback_and_park_resume_transitions() {
        let mut entity = EevdfEntity::new_initial(NICE_0_LOAD);
        // Even if a stale non-zero `exec_start_ns` were left behind while
        // `Inactive`, `Inactive` is authoritative and must never bill or fabricate.
        entity.exec_start_ns = 1_000_000;
        entity.exec_clock_state = ExecClockState::Inactive;
        assert_eq!(entity.take_elapsed_ns(5_000_000), 0);
        assert_eq!(entity.take_elapsed_or_fallback(5_000_000, 1_000_000), 0);
        assert_eq!(entity.exec_clock_state, ExecClockState::Inactive);

        // `ActiveUnclocked` preserves deferred fallback execution when the
        // monotonic clock transitions from 0 -> non-zero (e.g., blocked-tick
        // drain or first live tick), then charges exact deltas thereafter.
        entity.arm_exec(0);
        assert_eq!(entity.exec_clock_state, ExecClockState::ActiveUnclocked);
        assert_eq!(
            entity.take_elapsed_or_fallback(20_000_000, 2_000_000),
            2_000_000
        );
        assert_eq!(entity.exec_clock_state, ExecClockState::Active);
        assert_eq!(entity.exec_start_ns, 20_000_000);
        assert_eq!(
            entity.take_elapsed_or_fallback(20_600_000, 1_000_000),
            600_000
        );

        // Physical park (`Parked`) bills zero across halt/aborted-halt ticks,
        // and explicit resume (`arm_exec`) immediately restores exact accounting.
        entity.park_exec();
        assert!(entity.is_exec_parked());
        assert_eq!(entity.take_elapsed_or_fallback(25_000_000, 1_000_000), 0);
        entity.arm_exec(25_000_000);
        assert!(entity.is_exec_active());
        assert_eq!(entity.take_elapsed_ns(25_400_000), 400_000);
    }

    #[test]
    fn settlement_resched_decision_and_pre_delete_debt_flush_preserve_hierarchy() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};

        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();

        // 1. Verify `should_resched_after_budget_settlement` covers every budget trigger.
        let base = ExecBudgetResult {
            running_class: SchedClass::Fair,
            charged_class: SchedClass::Fair,
            charged_cgid: 0,
            preempted_by_quota: false,
            quota_contention_deferred: false,
            rt_throttled: false,
            dl_throttled: false,
            dl_replenish_ns: 0,
            rr_expired: false,
            fair_slice_expired: false,
        };
        assert!(!should_resched_after_budget_settlement(&base));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            preempted_by_quota: true,
            ..base
        }));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            quota_contention_deferred: true,
            ..base
        }));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            rt_throttled: true,
            ..base
        }));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            dl_throttled: true,
            ..base
        }));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            rr_expired: true,
            ..base
        }));
        assert!(should_resched_after_budget_settlement(&ExecBudgetResult {
            fair_slice_expired: true,
            ..base
        }));

        // 2. Flushing deferred cgroup debt BEFORE migration + leaf deletion
        //    guarantees surviving parent and root receive exact cpuacct + quota once.
        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create parent");
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((5_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent quota");
        let leaf = cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("create leaf");
        let root_before = cgroup::root_cgroup().get_stats().cpu_time_ns;

        let pcb = Process::try_new_pcb(
            910_041,
            0,
            ProcessNameSnapshot::from_parts("mig_flush", ""),
            120,
        )
        .expect("mig pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = leaf.id();
            proc.cpu_quota_debt_cgid = leaf.id();
            proc.cpu_quota_debt_ns = 3_000_000;

            // Flush before removing membership / deleting `leaf`.
            let cgid = proc.cpu_quota_debt_cgid;
            let debt = core::mem::take(&mut proc.cpu_quota_debt_ns);
            proc.cpu_quota_debt_cgid = 0;
            assert_eq!(cgid, leaf.id());
            assert_eq!(debt, 3_000_000);
            cgroup::flush_cpu_quota_debt(cgid, debt, 10_000_000);
            proc.cgroup_id = parent.id();
        }
        // Leaf can now be deleted cleanly while parent & root retain exact usage.
        let _ = cgroup::delete_cgroup(leaf.id());
        assert_eq!(parent.get_stats().cpu_time_ns, 3_000_000);
        assert!(cgroup::root_cgroup().get_stats().cpu_time_ns >= root_before + 3_000_000);

        // 3. Fair-to-Fair nice/cgroup reweight updates cached weight cleanly without
        //    discarding accumulated vruntime or remaining slice.
        let rw_pcb = Process::try_new_pcb(
            910_042,
            0,
            ProcessNameSnapshot::from_parts("reweight_f", ""),
            120,
        )
        .expect("reweight pcb");
        {
            let mut proc = rw_pcb.lock();
            proc.cgroup_id = parent.id();
            proc.eevdf.short_burst = false;
            proc.refresh_eevdf_weight();
            proc.eevdf.place(50_000_000, false);
            assert!(!proc.eevdf.account_fair_exec(1_500_000));
            let vr_before = proc.eevdf.vruntime;
            let rem_before = proc.eevdf.slice_remaining_ns;
            proc.nice = 5;
            proc.refresh_eevdf_weight();
            assert_eq!(proc.eevdf.vruntime, vr_before);
            assert_eq!(proc.eevdf.slice_remaining_ns, rem_before);
            assert!(!proc.eevdf.needs_vruntime_place);
        }

        assert!(cgroup::delete_cgroup(parent.id()).is_ok());
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn park_settlement_propagates_resched_and_reweight_preserves_sub_ms_vdeadline() {
        use crate::cgroup;
        use crate::process::{
            is_current_cpu_exec_parked, set_current_cpu_exec_parked, Process, ProcessNameSnapshot,
        };

        const TICK_NS: u64 = 1_000_000;
        const TEST_CPU: usize = 6;
        let _cpu_ctx_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();
        reset_rt_bandwidth_for_test();
        crate::scheduler_hook::clear_mandatory_desched_retry();
        set_current_cpu_exec_parked(TEST_CPU, false);

        // 1. Park settlement exhausting CBS runtime before an aborted halt
        //    must still emit `set_need_resched == true` (R4-1 / R4-03), while
        //    setting the physical-park mirror and clearing it on resume.
        let dl_pcb = Process::try_new_pcb(
            910_051,
            0,
            ProcessNameSnapshot::from_parts("park_dl", ""),
            0,
        )
        .expect("dl pcb");
        {
            let mut proc = dl_pcb.lock();
            proc.sched_policy = SCHED_DEADLINE;
            proc.sched_runtime = 500_000;
            proc.sched_deadline = 10_000_000;
            proc.sched_period = 10_000_000;
            proc.dl.init_cbs(5_000_000, 500_000, 10_000_000);
            proc.eevdf.arm_exec(5_000_000);

            let out = settle_current_exec_locked(
                &mut proc,
                TEST_CPU,
                5_600_000,
                5_000_000,
                TICK_NS,
                ExecDisarmMode::Park,
            )
            .expect("park settlement produced budget result");
            assert!(out.dl_throttled);
            assert!(proc.eevdf.is_exec_parked());
            assert!(is_current_cpu_exec_parked(TEST_CPU));

            let park_actions = exec_settlement_actions(
                &out,
                ExecDisarmMode::Park,
                proc.needs_exit_progress(),
                5_000_000,
                TICK_NS,
            );
            assert!(
                park_actions.set_need_resched,
                "Park settlement must propagate CBS exhaustion to need_resched"
            );
            assert_eq!(park_actions.throttle_retry_ns, None);

            // Disarm (terminal exit) suppresses resched propagation.
            let disarm_actions = exec_settlement_actions(
                &out,
                ExecDisarmMode::Disarm,
                proc.needs_exit_progress(),
                5_000_000,
                TICK_NS,
            );
            assert!(!disarm_actions.set_need_resched);
            assert_eq!(disarm_actions.throttle_retry_ns, None);

            // Simulate aborted halt resuming without intervening IRQ: applying
            // park actions leaves BOTH `need_resched` and `mandatory_desched` armed.
            let _ = cpu_local::current_cpu().clear_need_resched();
            crate::scheduler_hook::clear_mandatory_desched_retry();
            assert!(park_actions.mandatory_desched);
            apply_exec_settlement_actions(park_actions, TEST_CPU);
            proc.eevdf.arm_exec(5_600_000);
            set_current_cpu_exec_parked(TEST_CPU, false);
            assert!(cpu_local::current_cpu().clear_need_resched());
            assert!(crate::scheduler_hook::is_mandatory_desched_pending());
            crate::scheduler_hook::clear_mandatory_desched_retry();
            assert!(!is_current_cpu_exec_parked(TEST_CPU));
        }

        // 2. Park settlement with RR quantum expiry and deferred quota contention
        //    both propagate `set_need_resched` and retry expiry (for non-exiting).
        let rr_pcb = Process::try_new_pcb(
            910_052,
            0,
            ProcessNameSnapshot::from_parts("park_rr", ""),
            20,
        )
        .expect("rr pcb");
        {
            let mut rr = rr_pcb.lock();
            rr.sched_policy = SCHED_RR;
            rr.priority = 20;
            rr.init_rr_quantum();
            rr.eevdf.slice_remaining_ns = 300_000;
            rr.eevdf.rt_enqueue_seq = 77;
            rr.eevdf.arm_exec(10_000_000);

            let out = settle_current_exec_locked(
                &mut rr,
                TEST_CPU,
                10_400_000,
                10_000_000,
                TICK_NS,
                ExecDisarmMode::Park,
            )
            .expect("rr park settlement");
            assert!(out.rr_expired);
            assert_eq!(rr.eevdf.rt_enqueue_seq, 0);
            let actions =
                exec_settlement_actions(&out, ExecDisarmMode::Park, false, 10_000_000, TICK_NS);
            assert!(actions.set_need_resched);
        }

        let deferred_out = ExecBudgetResult {
            charged_class: SchedClass::Fair,
            running_class: SchedClass::Fair,
            charged_cgid: 1,
            preempted_by_quota: true,
            quota_contention_deferred: true,
            rt_throttled: false,
            dl_throttled: false,
            dl_replenish_ns: 0,
            rr_expired: false,
            fair_slice_expired: false,
        };
        let deferred_actions = exec_settlement_actions(
            &deferred_out,
            ExecDisarmMode::Park,
            false,
            20_000_000,
            TICK_NS,
        );
        assert!(deferred_actions.set_need_resched);
        assert_eq!(deferred_actions.throttle_retry_ns, Some(21_000_000));
        // Exiting tasks still do not arm a throttle-retry deadline on contention.
        let exit_deferred_actions = exec_settlement_actions(
            &deferred_out,
            ExecDisarmMode::Park,
            true,
            20_000_000,
            TICK_NS,
        );
        assert_eq!(exit_deferred_actions.throttle_retry_ns, None);

        // 3. Fair-to-Fair reweight with sub-ms residual slice (100 us < MIN_SLICE_NS)
        //    must compute vdeadline from exact 100 us, never inflating to 1 ms (R4-07).
        let mut fair = EevdfEntity::new_initial(NICE_0_LOAD);
        fair.short_burst = false;
        fair.slice_ns = DEFAULT_SLICE_NS;
        fair.place(50_000_000, false);
        assert!(!fair.account_fair_exec(DEFAULT_SLICE_NS - 100_000));
        assert_eq!(fair.slice_remaining_ns, 100_000);
        let vr = fair.vruntime;
        let heavier = base_fair_weight(SCHED_OTHER, -5);
        fair.update_weight(heavier);
        fair.recompute_vdeadline_for_remaining();
        let expected_vslice = calc_delta_fair(100_000, heavier) as i64;
        let inflated_vslice = calc_delta_fair(MIN_SLICE_NS, heavier) as i64;
        assert_eq!(fair.vdeadline, vr.wrapping_add(expected_vslice));
        assert!(
            fair.vdeadline < vr.wrapping_add(inflated_vslice),
            "residual 100 us slice must not be inflated to MIN_SLICE_NS on reweight"
        );

        set_current_cpu_exec_parked(TEST_CPU, false);
        crate::process::reset_dl_replenish_tracker_for_test(TEST_CPU);
        assert!(
            crate::process::earliest_dl_replenish_ns(TEST_CPU).is_none(),
            "park regression must not leak DL replenishment deadlines"
        );
        reset_deferred_cgroup_debt_for_test();
        assert!(!deferred_cgroup_debt_has_pending_for_test(TEST_CPU));
        crate::scheduler_hook::clear_mandatory_desched_retry();
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn deferred_cgroup_debt_tracker_dedups_retains_overflow_and_mandatory_desched_retry() {
        use crate::scheduler_hook::{
            clear_mandatory_desched_retry, is_mandatory_desched_pending,
            mandatory_desched_next_action, mark_mandatory_desched_retry, MandatoryDeschedNext,
            ReschedAttemptResult,
        };

        let _cpu_ctx_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        // 1. DeferredCgroupDebtTracker deduplicates PIDs, drains in bounded batches,
        //    preserves overflow across drains, clears cleanly via matching epoch,
        //    and refuses to clear if a concurrent overflow advances the epoch (R5-2 / R5-02).
        let tracker = DeferredCgroupDebtTracker::new();
        assert!(!tracker.has_pending());

        tracker.record_pid(101);
        tracker.record_pid(101); // dedup
        tracker.record_pid(102);
        assert!(tracker.has_pending());

        let mut batch = [0usize; DEFERRED_DEBT_SLOTS];
        let (count, overflow, epoch) = tracker.take_batch(&mut batch);
        assert_eq!(count, 2);
        assert!(!overflow);
        assert_eq!(epoch, 0);
        assert_eq!(&batch[..2], &[101, 102]);
        assert!(!tracker.has_pending());

        // Fill all 8 slots plus 2 overflow PIDs (9th & 10th) -> overflow_epoch == 2.
        for pid in 200..(200 + DEFERRED_DEBT_SLOTS + 2) {
            tracker.record_pid(pid);
        }
        let (count2, overflow2, epoch2) = tracker.take_batch(&mut batch);
        assert_eq!(count2, DEFERRED_DEBT_SLOTS);
        assert!(overflow2);
        assert_eq!(epoch2, 2);
        assert!(tracker.is_overflow_active());

        // Concurrent new overflow while recovery pass is in flight prevents stale clear!
        for pid in 300..(300 + DEFERRED_DEBT_SLOTS + 1) {
            tracker.record_pid(pid);
        }
        assert!(
            !tracker.finish_overflow_recovery(epoch2),
            "stale recovery epoch must not clear a newer concurrent overflow"
        );
        assert!(tracker.is_overflow_active());

        // Drain the newer batch and finish an uncontended recovery pass at the live epoch:
        // overflow clears cleanly and `has_pending()` drops to false!
        let (count3, overflow3, epoch3) = tracker.take_batch(&mut batch);
        assert_eq!(count3, DEFERRED_DEBT_SLOTS);
        assert!(overflow3);
        assert!(epoch3 > epoch2);
        assert!(tracker.finish_overflow_recovery(epoch3));
        assert!(!tracker.is_overflow_active());
        assert!(!tracker.has_pending());

        // 2. Persistent mandatory descheduling obligation survives ANY number of
        //    consecutive Phase-2 -> Phase-1 -> Phase-1 contention failures across
        //    both process context and IRQ-return boundaries (R5-1 / R5-01).
        clear_mandatory_desched_retry();
        let _ = cpu_local::current_cpu().clear_need_resched();
        assert!(!is_mandatory_desched_pending());

        mark_mandatory_desched_retry();
        assert!(cpu_local::current_cpu().clear_need_resched());
        assert!(is_mandatory_desched_pending());

        // Consecutive contended attempts in process context keep retrying.
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                true,
            ),
            MandatoryDeschedNext::RetryInProcessCtx
        );
        assert!(is_mandatory_desched_pending());
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                true,
            ),
            MandatoryDeschedNext::RetryInProcessCtx
        );
        assert!(is_mandatory_desched_pending());

        // Consecutive contended attempts under IF=0 IRQ return preserve obligation
        // across multiple `iretq` boundary retries until switched or verified eligible.
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                false,
            ),
            MandatoryDeschedNext::ReturnForIrqBoundaryRetry
        );
        assert!(is_mandatory_desched_pending());
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                false,
            ),
            MandatoryDeschedNext::ReturnForIrqBoundaryRetry
        );
        assert!(is_mandatory_desched_pending());

        // Non-preemptible caller defers safely without spinning, keeping flag armed.
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                false,
                true,
            ),
            MandatoryDeschedNext::Done
        );
        assert!(is_mandatory_desched_pending());

        // Verified switch or verified continuation clears and terminates the loop.
        clear_mandatory_desched_retry();
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Switched,
                true,
                false,
            ),
            MandatoryDeschedNext::Done
        );
        assert!(!is_mandatory_desched_pending());

        // 3. Newly published mandatory obligation arriving after `VerifiedContinue`
        //    or `Switched` (e.g. timer IRQ right after IRQ unmask) takes precedence (R6-3 / R6-04).
        mark_mandatory_desched_retry();
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::VerifiedContinue,
                true,
                true,
            ),
            MandatoryDeschedNext::RetryInProcessCtx
        );
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Switched,
                true,
                false,
            ),
            MandatoryDeschedNext::ReturnForIrqBoundaryRetry
        );
        clear_mandatory_desched_retry();
        let _ = cpu_local::current_cpu().clear_need_resched();

        // 4. Exercise the ACTUAL production non-wrapping recovery traversal across
        //    nonempty queues of sizes 0, 1, 9, 10, 16, 17, 33, plus queue churn
        //    with a high-key blocked debtor (R6-01 / R6-02).
        use alloc::collections::BTreeMap;
        use core::cell::Cell;
        use core::ops::Bound;

        let run_uncontended_sweep = |n: usize, budget: usize| -> (usize, usize) {
            let map: BTreeMap<usize, Cell<bool>> = (1..=n).map(|k| (k, Cell::new(true))).collect();
            let tracker = DeferredCgroupDebtTracker::new();
            for pid in 1..=(DEFERRED_DEBT_SLOTS + 1) {
                tracker.record_pid(pid);
            }
            let mut batch = [0usize; DEFERRED_DEBT_SLOTS];
            let (_, ov, epoch) = tracker.take_batch(&mut batch);
            assert!(ov);
            let mut rec = DeferredDebtRecoveryState::new();
            let mut steps = 0usize;
            let mut visited = 0usize;
            loop {
                steps += 1;
                assert!(steps <= n + 2, "non-wrapping recovery must terminate");
                let step = advance_non_wrapping_recovery(
                    &mut rec,
                    tracker.overflow_epoch(),
                    10,
                    budget,
                    |after| match after {
                        Some(k) => map
                            .range((Bound::Excluded(k), Bound::Unbounded))
                            .next()
                            .map(|(&k, v)| (k, v)),
                        None => map.range(..).next().map(|(&k, v)| (k, v)),
                    },
                    |_k, v| {
                        visited += 1;
                        v.set(false);
                        true
                    },
                );
                match step {
                    DeferredDebtRecoveryStep::InProgress => {}
                    DeferredDebtRecoveryStep::SweepCertified(ep) => {
                        assert_eq!(ep, epoch);
                        assert!(tracker.finish_overflow_recovery(ep));
                        assert!(!tracker.is_overflow_active());
                        assert!(!tracker.has_pending());
                        break;
                    }
                    DeferredDebtRecoveryStep::SweepCompletedNeedsRecert => {
                        panic!("uncontended static queue sweep must certify immediately");
                    }
                }
            }
            assert!(map.values().all(|debt_remaining| !debt_remaining.get()));
            (steps, visited)
        };

        assert_eq!(run_uncontended_sweep(0, 16), (1, 0));
        assert_eq!(run_uncontended_sweep(1, 16), (1, 1));
        assert_eq!(run_uncontended_sweep(9, 16), (1, 9));
        assert_eq!(run_uncontended_sweep(10, 16), (1, 10));
        assert_eq!(run_uncontended_sweep(16, 16), (1, 16));
        assert_eq!(run_uncontended_sweep(17, 16), (2, 17));
        assert_eq!(run_uncontended_sweep(33, 16), (3, 33));

        // High-key blocked debtor (key 25 of 30) MUST still be visited even when
        // `queue_epoch` mutates between bounded steps, and certification succeeds
        // on the subsequent clean sweep (R6-02).
        let churn_map: BTreeMap<usize, Cell<bool>> =
            (1..=30).map(|k| (k, Cell::new(k == 25))).collect();
        let churn_tracker = DeferredCgroupDebtTracker::new();
        for pid in 1..=(DEFERRED_DEBT_SLOTS + 1) {
            churn_tracker.record_pid(pid);
        }
        let mut tmp = [0usize; DEFERRED_DEBT_SLOTS];
        let _ = churn_tracker.take_batch(&mut tmp);
        let mut rec = DeferredDebtRecoveryState::new();

        // Step 1 visits 1..=16 at queue_epoch=1.
        let s1 = advance_non_wrapping_recovery(
            &mut rec,
            churn_tracker.overflow_epoch(),
            1,
            16,
            |after| match after {
                Some(k) => churn_map
                    .range((Bound::Excluded(k), Bound::Unbounded))
                    .next()
                    .map(|(&k, v)| (k, v)),
                None => churn_map.range(..).next().map(|(&k, v)| (k, v)),
            },
            |_k, v| {
                v.set(false);
                true
            },
        );
        assert_eq!(s1, DeferredDebtRecoveryStep::InProgress);
        assert_eq!(rec.after, Some(16));
        assert!(churn_map[&25].get(), "debtor 25 not visited yet");

        // Queue mutates (`queue_epoch = 2`) before Step 2: cursor MUST NOT reset to 0!
        // Step 2 continues from 17..=30 and repays debtor 25, then requests clean recert.
        let s2 = advance_non_wrapping_recovery(
            &mut rec,
            churn_tracker.overflow_epoch(),
            2,
            16,
            |after| match after {
                Some(k) => churn_map
                    .range((Bound::Excluded(k), Bound::Unbounded))
                    .next()
                    .map(|(&k, v)| (k, v)),
                None => churn_map.range(..).next().map(|(&k, v)| (k, v)),
            },
            |_k, v| {
                v.set(false);
                true
            },
        );
        assert_eq!(s2, DeferredDebtRecoveryStep::SweepCompletedNeedsRecert);
        assert!(
            !churn_map[&25].get(),
            "high-key debtor 25 MUST be repaid despite queue mutation"
        );
        assert!(churn_tracker.is_overflow_active());

        // Subsequent unmutated clean sweep (Steps 3 & 4 at queue_epoch=2) certifies and clears overflow.
        let mut certified = false;
        for _ in 0..2 {
            let step = advance_non_wrapping_recovery(
                &mut rec,
                churn_tracker.overflow_epoch(),
                2,
                16,
                |after| match after {
                    Some(k) => churn_map
                        .range((Bound::Excluded(k), Bound::Unbounded))
                        .next()
                        .map(|(&k, v)| (k, v)),
                    None => churn_map.range(..).next().map(|(&k, v)| (k, v)),
                },
                |_, _| true,
            );
            if let DeferredDebtRecoveryStep::SweepCertified(ep) = step {
                assert!(churn_tracker.finish_overflow_recovery(ep));
                certified = true;
            }
        }
        assert!(certified);
        assert!(!churn_tracker.is_overflow_active());
    }

    #[test]
    fn migrated_overflowed_debtor_transfers_and_recovers_before_dl_and_on_rollback() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits, CpuQuotaEligibility};
        use crate::process::{Process, ProcessNameSnapshot};

        const TICK_NS: u64 = 1_000_000;
        const SRC_CPU: usize = 4;
        const DST_CPU: usize = 5;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();

        // Reset test CPU trackers cleanly before starting.
        let mut flush_buf = [0usize; DEFERRED_DEBT_SLOTS];
        for cpu in [SRC_CPU, DST_CPU] {
            let (_, ov, ep) = DEFERRED_CGROUP_DEBT[cpu].take_batch(&mut flush_buf);
            if ov {
                let _ = finish_deferred_cgroup_debt_overflow(cpu, ep);
            }
        }

        // Shared ancestor cgroup (2 ms / 100 ms quota) with child shared by a
        // Fair debtor (migrated to DST_CPU) and a SCHED_DEADLINE peer on DST_CPU.
        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create parent");
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((2_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent quota");
        let child =
            cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("create child");

        // 1. Overflow SRC_CPU's 8-slot tracker so the 9th debtor (`pid9`) has no
        //    individual slot on SRC_CPU.
        let pid9 = 920_009usize;
        for pid in 920_001..=pid9 {
            record_deferred_cgroup_debt(SRC_CPU, pid);
        }
        assert!(DEFERRED_CGROUP_DEBT[SRC_CPU].is_overflow_active());

        let pcb9 = Process::try_new_pcb(
            pid9,
            0,
            ProcessNameSnapshot::from_parts("mig_debtor", ""),
            120,
        )
        .expect("pcb9");
        {
            let mut proc = pcb9.lock();
            proc.cgroup_id = child.id();
            proc.cpu_quota_debt_cgid = child.id();
            proc.cpu_quota_debt_ns = 3_000_000; // 3 ms pending debt (> 2 ms ancestor quota)
        }

        // 2. Migrate `pid9` off SRC_CPU to DST_CPU while cgroup contention prevents
        //    immediate settlement: `publish_migrated_debt_tracking` transfers the
        //    debt obligation to DST_CPU.
        let migrated_debt = MigrationDebtState {
            has_deferred_debt: true,
            throttle_until: None,
        };
        publish_migrated_debt_tracking(DST_CPU, pid9, migrated_debt, 10_000_000, TICK_NS);

        // SRC_CPU completes a clean sweep of its remaining residents and clears overflow.
        let (_, src_ov, src_ep) = DEFERRED_CGROUP_DEBT[SRC_CPU].take_batch(&mut flush_buf);
        assert!(src_ov);
        assert!(finish_deferred_cgroup_debt_overflow(SRC_CPU, src_ep));
        assert!(!DEFERRED_CGROUP_DEBT[SRC_CPU].has_pending());

        // 3. On DST_CPU (even under continuous DL competition), pre-DL recovery
        //    (`drain_deferred_cgroup_debt_with_lookup`) drains `pid9`, charges
        //    shared `cpu.max` + hierarchical `cpuacct` ONCE without executing `pid9`,
        //    and immediately throttles the shared ancestor for DST_CPU's DL peer.
        let mut drained = false;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !drained {
            let outcome =
                drain_deferred_cgroup_debt_with_lookup(DST_CPU, 10_000_000, TICK_NS, |pid| {
                    if pid == pid9 {
                        Some(Some(alloc::sync::Arc::clone(&pcb9)))
                    } else {
                        Some(None)
                    }
                });
            if !outcome.any_deferred_or_contended && !has_pending_cgroup_debt(&pcb9.lock()) {
                drained = true;
            } else {
                assert!(
                    std::time::Instant::now() < deadline,
                    "DST_CPU drain stalled"
                );
                cgroup::wait_for_registry_quiesce_for_test();
                std::thread::yield_now();
            }
        }
        assert_eq!(pcb9.lock().cpu_quota_debt_ns, 0);
        assert_eq!(child.get_stats().cpu_time_ns, 3_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 3_000_000);
        assert!(parent.get_stats().cpu_nr_throttled >= 1);
        let dl_elig = retry_hosted_sched_contention(|| {
            let e =
                cgroup::check_cpu_quota_eligibility_for_cpu(child.id(), 11_000_000, Some(DST_CPU));
            (e != CpuQuotaEligibility::Contended).then_some(e)
        });
        assert!(
            matches!(dl_elig, CpuQuotaEligibility::ThrottledUntil(_)),
            "DL sibling on DST_CPU must observe shared ancestor throttle from migrated debtor"
        );

        // 4. Subsequent uncontended migration settle charges 0 (exact-once guarantee).
        {
            let mut proc = pcb9.lock();
            let settled = settle_or_capture_migration_debt_locked(&mut proc, 12_000_000);
            assert!(!settled.has_deferred_debt);
            assert_eq!(settled.throttle_until, None);
        }
        assert_eq!(child.get_stats().cpu_time_ns, 3_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 3_000_000);

        // 5. Rollback path: debtor incurs 1 ms new debt, is detached from SRC_CPU
        //    (SRC_CPU clears overflow while detached), and migration rollback
        //    re-publishes to SRC_CPU -> charged exactly once on SRC_CPU drain!
        {
            let mut proc = pcb9.lock();
            proc.cpu_quota_debt_cgid = child.id();
            proc.cpu_quota_debt_ns = 1_000_000;
        }
        publish_migrated_debt_tracking(
            SRC_CPU,
            pid9,
            MigrationDebtState {
                has_deferred_debt: true,
                throttle_until: None,
            },
            15_000_000,
            TICK_NS,
        );
        let mut rolled_back_drained = false;
        let rb_deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !rolled_back_drained {
            let out = drain_deferred_cgroup_debt_with_lookup(SRC_CPU, 15_000_000, TICK_NS, |pid| {
                if pid == pid9 {
                    Some(Some(alloc::sync::Arc::clone(&pcb9)))
                } else {
                    Some(None)
                }
            });
            if !out.any_deferred_or_contended && !has_pending_cgroup_debt(&pcb9.lock()) {
                rolled_back_drained = true;
            } else {
                assert!(
                    std::time::Instant::now() < rb_deadline,
                    "SRC_CPU rollback drain stalled"
                );
                cgroup::wait_for_registry_quiesce_for_test();
                std::thread::yield_now();
            }
        }
        assert_eq!(child.get_stats().cpu_time_ns, 4_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 4_000_000);

        // 6. Uncontended `settle_or_capture_migration_debt_locked` settles debt
        //    in-place and surfaces `throttle_until` without leaving deferred debt.
        {
            let mut proc = pcb9.lock();
            proc.cpu_quota_debt_cgid = child.id();
            proc.cpu_quota_debt_ns = 2_500_000;
        }
        let settled_in_place = retry_hosted_sched_contention(|| {
            let mut proc = pcb9.lock();
            let st = settle_or_capture_migration_debt_locked(&mut proc, 200_000_000);
            (!st.has_deferred_debt).then_some(st)
        });
        assert!(!settled_in_place.has_deferred_debt);
        assert!(settled_in_place.throttle_until.is_some());
        assert_eq!(pcb9.lock().cpu_quota_debt_ns, 0);
        assert_eq!(child.get_stats().cpu_time_ns, 6_500_000);

        // Clean up trackers and cgroups.
        for cpu in [SRC_CPU, DST_CPU] {
            let (_, ov, ep) = DEFERRED_CGROUP_DEBT[cpu].take_batch(&mut flush_buf);
            if ov {
                let _ = finish_deferred_cgroup_debt_overflow(cpu, ep);
            }
        }
        let _ = cgroup::delete_cgroup(child.id());
        let _ = cgroup::delete_cgroup(parent.id());
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn advance_non_wrapping_recovery_handles_structural_insert_and_remove_churn() {
        use alloc::collections::BTreeMap;
        use core::cell::Cell;
        use core::ops::Bound;

        // Build a sparse 24-entry queue with a high-key debtor at key 240.
        let mut map: BTreeMap<usize, Cell<bool>> =
            (1..=24).map(|i| (i * 10, Cell::new(i == 24))).collect();
        let tracker = DeferredCgroupDebtTracker::new();
        for pid in 1..=(DEFERRED_DEBT_SLOTS + 1) {
            tracker.record_pid(pid);
        }
        let mut tmp = [0usize; DEFERRED_DEBT_SLOTS];
        let _ = tracker.take_batch(&mut tmp);
        let mut rec = DeferredDebtRecoveryState::new();

        // Step 1 (queue_epoch = 1): visits keys 10..=160 (16 entries).
        let s1 = advance_non_wrapping_recovery(
            &mut rec,
            tracker.overflow_epoch(),
            1,
            16,
            |after| match after {
                Some(k) => map
                    .range((Bound::Excluded(k), Bound::Unbounded))
                    .next()
                    .map(|(&k, v)| (k, v)),
                None => map.range(..).next().map(|(&k, v)| (k, v)),
            },
            |_k, v| {
                v.set(false);
                true
            },
        );
        assert_eq!(s1, DeferredDebtRecoveryStep::InProgress);
        assert_eq!(rec.after, Some(160));
        assert!(map[&240].get());

        // Real structural churn between windows:
        // - Remove previously visited keys AND the saved `after` key (160) itself.
        // - Insert new keys both below `after` (5, 155) and between `after` and 240 (165, 175).
        map.remove(&10);
        map.remove(&160);
        map.insert(5, Cell::new(false));
        map.insert(155, Cell::new(false));
        map.insert(165, Cell::new(false));
        map.insert(175, Cell::new(false));

        // Step 2 (queue_epoch = 2): MUST continue strictly > 160 without resetting
        // to key 5, visiting 165, 170, 175, 180..=240 (10 entries), repaying debtor 240,
        // and requesting a fresh clean certification pass.
        let mut visited_step2 = alloc::vec::Vec::new();
        let s2 = advance_non_wrapping_recovery(
            &mut rec,
            tracker.overflow_epoch(),
            2,
            16,
            |after| match after {
                Some(k) => map
                    .range((Bound::Excluded(k), Bound::Unbounded))
                    .next()
                    .map(|(&k, v)| (k, v)),
                None => map.range(..).next().map(|(&k, v)| (k, v)),
            },
            |k, v| {
                visited_step2.push(k);
                v.set(false);
                true
            },
        );
        assert_eq!(s2, DeferredDebtRecoveryStep::SweepCompletedNeedsRecert);
        assert_eq!(
            visited_step2,
            alloc::vec![165, 170, 175, 180, 190, 200, 210, 220, 230, 240]
        );
        assert!(!map[&240].get());
        assert!(tracker.is_overflow_active());

        // Subsequent static pass at queue_epoch = 2 certifies cleanly and clears overflow.
        let mut certified = false;
        for _ in 0..3 {
            let step = advance_non_wrapping_recovery(
                &mut rec,
                tracker.overflow_epoch(),
                2,
                16,
                |after| match after {
                    Some(k) => map
                        .range((Bound::Excluded(k), Bound::Unbounded))
                        .next()
                        .map(|(&k, v)| (k, v)),
                    None => map.range(..).next().map(|(&k, v)| (k, v)),
                },
                |_, _| true,
            );
            if let DeferredDebtRecoveryStep::SweepCertified(ep) = step {
                assert!(tracker.finish_overflow_recovery(ep));
                certified = true;
                break;
            }
        }
        assert!(certified);
        assert!(!tracker.is_overflow_active());
    }

    #[test]
    fn self_affinity_exclusion_arms_mandatory_desched_surviving_contention() {
        use crate::scheduler_hook::{
            clear_mandatory_desched_retry, is_mandatory_desched_pending,
            mandatory_desched_next_action, mark_mandatory_desched_retry, syscall_return_is_idle,
            MandatoryDeschedNext, ReschedAttemptResult,
        };

        let _cpu_ctx_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        clear_mandatory_desched_retry();
        let _ = cpu_local::current_cpu().clear_need_resched();

        // Simulate `sys_sched_setaffinity` excluding the current CPU: it publishes
        // a persistent mandatory descheduling obligation before syscall return.
        mark_mandatory_desched_retry();
        assert!(is_mandatory_desched_pending());
        assert!(
            !syscall_return_is_idle(),
            "mandatory affinity obligation must prevent fast-idle syscall return skip"
        );

        // Even if ordinary `need_resched` is consumed and both Phase-1 PCB lock
        // and Phase-2 cpuset lock contend before affinity inspection completes,
        // the mandatory obligation survives and forces process-context retries.
        assert!(cpu_local::current_cpu().clear_need_resched());
        assert!(!syscall_return_is_idle());
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                true,
            ),
            MandatoryDeschedNext::RetryInProcessCtx
        );
        assert_eq!(
            mandatory_desched_next_action(
                is_mandatory_desched_pending(),
                ReschedAttemptResult::Contended,
                true,
                true,
            ),
            MandatoryDeschedNext::RetryInProcessCtx
        );

        // Clean teardown so subsequent hosted tests see a clean CPU-0 state.
        clear_mandatory_desched_retry();
        let _ = cpu_local::current_cpu().clear_need_resched();
        assert!(!is_mandatory_desched_pending());
    }

    #[test]
    fn migrated_debt_visible_before_destination_queue_unlock_and_rollback() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits, CpuQuotaEligibility};
        use crate::process::{Process, ProcessNameSnapshot};
        use alloc::collections::BTreeMap;

        const TICK_NS: u64 = 1_000_000;
        const SRC_CPU: usize = 6;
        const DST_CPU: usize = 7;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        cgroup::reset_throttle_trackers_for_test();

        let mut flush_buf = [0usize; DEFERRED_DEBT_SLOTS];
        for cpu in [SRC_CPU, DST_CPU] {
            let (_, ov, ep) = DEFERRED_CGROUP_DEBT[cpu].take_batch(&mut flush_buf);
            if ov {
                let _ = finish_deferred_cgroup_debt_overflow(cpu, ep);
            }
        }

        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create parent");
        parent
            .set_limit(CgroupLimits {
                cpu_max: Some((2_000, 100_000)),
                ..Default::default()
            })
            .expect("set parent quota");
        let child =
            cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("create child");

        let pid9 = 930_009usize;
        let pcb9 = Process::try_new_pcb(
            pid9,
            0,
            ProcessNameSnapshot::from_parts("mig_order", ""),
            120,
        )
        .expect("pcb9");
        {
            let mut proc = pcb9.lock();
            proc.cgroup_id = child.id();
            proc.cpu_quota_debt_cgid = child.id();
            proc.cpu_quota_debt_ns = 3_000_000;
        }

        let dst_queue: spin::Mutex<BTreeMap<usize, crate::process::ProcessArc>> =
            spin::Mutex::new(BTreeMap::new());
        let debt = MigrationDebtState {
            has_deferred_debt: true,
            throttle_until: None,
        };

        // 1. Destination insertion commits queue entry AND publishes deferred debt
        //    BEFORE releasing `dst_queue`'s lock (matching `insert_ready_detached_with_debt`).
        let mut source_cleanup_completed = false;
        {
            let mut q = dst_queue.lock();
            q.insert(pid9, alloc::sync::Arc::clone(&pcb9));
            publish_migrated_debt_under_queue_lock(
                DST_CPU,
                pid9,
                Some((debt, 10_000_000)),
                TICK_NS,
            );
        }
        // Immediately after `dst_queue` unlock — BEFORE source cleanup runs —
        // `DST_CPU` acquires `dst_queue` and runs pre-DL debt drain.
        assert!(!source_cleanup_completed);
        {
            let q = dst_queue.lock();
            assert!(q.contains_key(&pid9));
            assert!(
                DEFERRED_CGROUP_DEBT[DST_CPU].has_pending(),
                "transferred debt MUST already be visible on DST_CPU immediately upon queue unlock"
            );
            let mut drained = false;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !drained {
                let out =
                    drain_deferred_cgroup_debt_with_lookup(DST_CPU, 10_000_000, TICK_NS, |pid| {
                        Some(q.get(&pid).cloned())
                    });
                if !out.any_deferred_or_contended && !has_pending_cgroup_debt(&pcb9.lock()) {
                    drained = true;
                } else {
                    assert!(std::time::Instant::now() < deadline);
                    cgroup::wait_for_registry_quiesce_for_test();
                    std::thread::yield_now();
                }
            }
        }
        assert!(!source_cleanup_completed);
        let dl_elig = retry_hosted_sched_contention(|| {
            let e =
                cgroup::check_cpu_quota_eligibility_for_cpu(child.id(), 11_000_000, Some(DST_CPU));
            (e != CpuQuotaEligibility::Contended).then_some(e)
        });
        assert!(
            matches!(dl_elig, CpuQuotaEligibility::ThrottledUntil(_)),
            "DL sibling on DST_CPU must see ancestor throttle before source cleanup completes"
        );
        source_cleanup_completed = true;
        assert!(source_cleanup_completed);
        assert_eq!(child.get_stats().cpu_time_ns, 3_000_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 3_000_000);

        // 1b. Destination with an ALREADY-FULL 8-slot tracker: under-lock
        //     publication MUST set overflow on `DST_CPU` so bounded overflow
        //     recovery visits the migrated debtor immediately upon unlock (R9-04).
        for filler in 931_001..=(931_000 + DEFERRED_DEBT_SLOTS) {
            record_deferred_cgroup_debt(DST_CPU, filler);
        }
        assert!(!DEFERRED_CGROUP_DEBT[DST_CPU].is_overflow_active());
        {
            let mut q = dst_queue.lock();
            q.insert(pid9, alloc::sync::Arc::clone(&pcb9));
            publish_migrated_debt_under_queue_lock(
                DST_CPU,
                pid9,
                Some((debt, 12_000_000)),
                TICK_NS,
            );
        }
        assert!(
            DEFERRED_CGROUP_DEBT[DST_CPU].is_overflow_active(),
            "migrating a debtor onto a full destination tracker must immediately arm overflow"
        );

        // 2. Rollback to `SRC_CPU` publishes debt BEFORE releasing `src_queue` lock.
        let src_queue: spin::Mutex<BTreeMap<usize, crate::process::ProcessArc>> =
            spin::Mutex::new(BTreeMap::new());
        {
            let mut proc = pcb9.lock();
            proc.cpu_quota_debt_cgid = child.id();
            proc.cpu_quota_debt_ns = 1_500_000;
        }
        {
            let mut sq = src_queue.lock();
            sq.insert(pid9, alloc::sync::Arc::clone(&pcb9));
            publish_migrated_debt_under_queue_lock(
                SRC_CPU,
                pid9,
                Some((debt, 15_000_000)),
                TICK_NS,
            );
        }
        {
            let sq = src_queue.lock();
            assert!(DEFERRED_CGROUP_DEBT[SRC_CPU].has_pending());
            let mut drained = false;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !drained {
                let out =
                    drain_deferred_cgroup_debt_with_lookup(SRC_CPU, 15_000_000, TICK_NS, |pid| {
                        Some(sq.get(&pid).cloned())
                    });
                if !out.any_deferred_or_contended && !has_pending_cgroup_debt(&pcb9.lock()) {
                    drained = true;
                } else {
                    assert!(std::time::Instant::now() < deadline);
                    cgroup::wait_for_registry_quiesce_for_test();
                    std::thread::yield_now();
                }
            }
        }
        assert_eq!(child.get_stats().cpu_time_ns, 4_500_000);
        assert_eq!(parent.get_stats().cpu_time_ns, 4_500_000);

        for cpu in [SRC_CPU, DST_CPU] {
            let (_, ov, ep) = DEFERRED_CGROUP_DEBT[cpu].take_batch(&mut flush_buf);
            if ov {
                let _ = finish_deferred_cgroup_debt_overflow(cpu, ep);
            }
            assert!(!deferred_cgroup_debt_has_pending_for_test(cpu));
        }
        let _ = cgroup::delete_cgroup(child.id());
        let _ = cgroup::delete_cgroup(parent.id());
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn deferred_debt_drain_uses_borrowed_ref_without_cloning_pcb() {
        use crate::cgroup::{self, CgroupControllers};
        use crate::process::{Process, ProcessNameSnapshot};

        const CPU: usize = 3;
        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        cgroup::reset_throttle_trackers_for_test();

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("create borrow cg");
        let pcb = Process::try_new_pcb(
            910_101,
            0,
            ProcessNameSnapshot::from_parts("borrow_debt", ""),
            120,
        )
        .expect("borrow pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            proc.cpu_quota_debt_cgid = cg.id();
            proc.cpu_quota_debt_ns = 750_000;
        }
        record_deferred_cgroup_debt(CPU, 910_101);
        record_deferred_cgroup_debt(CPU, 910_102); // Already reaped PID

        let mut strong_counts_observed = 0usize;
        let mut drained = false;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !drained {
            let out = drain_deferred_cgroup_debt_with_borrow(CPU, 10_000_000, TICK_NS, |pid, f| {
                if pid == 910_101 {
                    assert_eq!(
                        alloc::sync::Arc::strong_count(&pcb),
                        1,
                        "borrowed debt recovery must never clone an owning ProcessArc under IF=0"
                    );
                    strong_counts_observed += 1;
                    Some(Some(f(&pcb)))
                } else {
                    Some(None)
                }
            });
            if !out.any_deferred_or_contended && !has_pending_cgroup_debt(&pcb.lock()) {
                drained = true;
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            cgroup::wait_for_registry_quiesce_for_test();
            std::thread::yield_now();
        }
        assert!(drained);
        assert!(strong_counts_observed >= 1);
        assert_eq!(cg.get_stats().cpu_time_ns, 750_000);
        assert!(!deferred_cgroup_debt_has_pending_for_test(CPU));

        let _ = cgroup::delete_cgroup(cg.id());
        reset_deferred_cgroup_debt_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn cbs_overrun_carry_over_preserved_when_replenish_at_or_before_now() {
        // Case 1 (Angle A): 2 ms runtime / 10 ms deadline & period, delayed
        // settlement of 3 ms at t=11 ms, 15 ms, and 16 ms (both before and
        // after the wakeup-only density threshold) => MUST preserve carried
        // 1 ms runtime and abs_deadline 20 ms via `replenish()` semantics!
        for settle_now in [11_000_000u64, 15_000_000, 16_000_000] {
            let mut dl1 = DeadlineEntity::default();
            dl1.init_cbs(0, 2_000_000, 10_000_000);
            assert!(dl1.account_exec(3_000_000, settle_now, 2_000_000, 10_000_000, 10_000_000));
            assert!(!dl1.throttled);
            assert_eq!(dl1.replenish_ns, 0);
            assert_eq!(
                dl1.remaining_runtime_ns, 1_000_000,
                "carried runtime must survive at t={settle_now}"
            );
            assert_eq!(
                dl1.abs_deadline_ns, 20_000_000,
                "carried deadline must survive at t={settle_now}"
            );
        }

        // Case 2 (Angle B): 9 ms runtime / 10 ms deadline & period, settlement
        // of 9.5 ms at t=10 ms and t=11 ms (where 8.5*10=85 > 9*(20-11)=81)
        // => MUST preserve 8.5 ms runtime and abs_deadline 20 ms!
        for settle_now in [10_000_000u64, 11_000_000] {
            let mut dl2 = DeadlineEntity::default();
            dl2.init_cbs(0, 9_000_000, 10_000_000);
            assert!(dl2.account_exec(9_500_000, settle_now, 9_000_000, 10_000_000, 10_000_000));
            assert!(!dl2.throttled);
            assert_eq!(dl2.replenish_ns, 0);
            assert_eq!(dl2.remaining_runtime_ns, 8_500_000);
            assert_eq!(dl2.abs_deadline_ns, 20_000_000);
        }

        // Case 3: settlement 1 ns BEFORE replenish (t=9_999_999) stays throttled until 10 ms.
        let mut dl3 = DeadlineEntity::default();
        dl3.init_cbs(0, 9_000_000, 10_000_000);
        assert!(dl3.account_exec(9_500_000, 9_999_999, 9_000_000, 10_000_000, 10_000_000));
        assert!(dl3.throttled);
        assert_eq!(dl3.replenish_ns, 10_000_000);
        assert_eq!(dl3.remaining_runtime_ns, 8_500_000);
        assert_eq!(dl3.abs_deadline_ns, 20_000_000);

        // Case 4: settlement at or past new_deadline (t=20 ms) starts fresh CBS window.
        let mut dl4 = DeadlineEntity::default();
        dl4.init_cbs(0, 2_000_000, 10_000_000);
        assert!(dl4.account_exec(3_000_000, 20_000_000, 2_000_000, 10_000_000, 10_000_000));
        assert!(!dl4.throttled);
        assert_eq!(dl4.remaining_runtime_ns, 2_000_000);
        assert_eq!(dl4.abs_deadline_ns, 30_000_000);
    }

    #[test]
    fn rt_bandwidth_crossing_period_split_and_idle_wake_deadline() {
        use crate::process::{Process, ProcessNameSnapshot};

        const CPU: usize = 2;
        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_rt_bandwidth_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");

        // Establish period [0, 100 ms) at t=0.
        assert!(!rt_bandwidth_account(
            CPU,
            0,
            SchedClass::RealTime,
            1_000_000
        ));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 100_000_000);
        // Before boundary: full delta charged to [0, 100 ms).
        assert!(!rt_bandwidth_account(
            CPU,
            99_500_000,
            SchedClass::RealTime,
            1_000_000
        ));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().consumed_ns, 2_000_000);

        // Genuine partial crossing interval [99.5 ms, 100.5 ms] (1 ms delta):
        // MUST split at 100.0 ms so ONLY 500 us is charged to [100 ms, 200 ms) (C-m3).
        assert!(!rt_bandwidth_account(
            CPU,
            100_500_000,
            SchedClass::RealTime,
            1_000_000
        ));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 200_000_000);
        assert_eq!(
            RT_BW_WINDOWS[CPU].inner.lock().consumed_ns,
            500_000,
            "partial crossing interval [99.5 ms, 100.5 ms] must bill exactly 500 us to new period"
        );

        // Remote partial crossing interval [199.5 ms, 200.5 ms] (1 ms delta):
        // MUST likewise split at 200.0 ms so ONLY 500 us is charged to [200 ms, 300 ms) (C-m3).
        assert!(!rt_bandwidth_account_remote(CPU, 200_500_000, 1_000_000));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 300_000_000);
        assert_eq!(
            RT_BW_WINDOWS[CPU].inner.lock().consumed_ns,
            500_000,
            "remote partial crossing interval must bill exactly 500 us to new period"
        );

        // Production settlement path (`settle_current_exec_locked`) with coarse
        // `now_budget_ns = 300_000_000` and precise `now_mono_ns = 300_400_000`
        // (task executed [300.1 ms, 300.4 ms] = 300 us): MUST use high-res
        // monotonic endpoint so the new period [300 ms, 400 ms) receives 300 us,
        // NOT 0 ns (A-MAJOR-01 / B2-04)!
        let rt_pcb = Process::try_new_pcb(
            910_115,
            0,
            ProcessNameSnapshot::from_parts("rt_precise", ""),
            10,
        )
        .expect("rt precise pcb");
        {
            let mut proc = rt_pcb.lock();
            proc.sched_policy = SCHED_FIFO;
            proc.priority = 10;
            proc.eevdf.arm_exec(300_100_000);
            let _ = settle_current_exec_locked(
                &mut proc,
                CPU,
                300_400_000,
                300_000_000,
                TICK_NS,
                ExecDisarmMode::KeepArmed,
            );
        }
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 400_000_000);
        assert_eq!(
            RT_BW_WINDOWS[CPU].inner.lock().consumed_ns,
            300_000,
            "new RT period must receive exact 300 us despite coarse 300 ms tick timestamp"
        );

        // Exact boundary [399 ms, 400 ms]: 0 ns in new period [400 ms, 500 ms).
        assert!(!rt_bandwidth_account(
            CPU,
            400_000_000,
            SchedClass::RealTime,
            1_000_000
        ));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 500_000_000);
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().consumed_ns, 0);

        // Exhaust runtime -> throttled until 500 ms -> visible to idle wake planner!
        assert!(rt_bandwidth_account(
            CPU,
            450_000_000,
            SchedClass::RealTime,
            50_000_000
        ));
        assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(500_000_000));
        let now_mono = crate::time::monotonic_ns();
        {
            let mut inner = RT_BW_WINDOWS[CPU].inner.lock();
            inner.throttled_until_ns = now_mono.saturating_add(5_000_000);
            RT_BW_WINDOWS[CPU]
                .published_throttled_until_ns
                .store(inner.throttled_until_ns, AtomicOrdering::Release);
        }
        let wake_delta = crate::time::next_idle_wake_delta_ns(CPU);
        assert!(
            wake_delta <= 5_000_000,
            "tickless idle wake delta ({wake_delta}) must not overshoot 5 ms RT replenishment"
        );

        reset_rt_bandwidth_for_test();
    }

    #[test]
    fn fractional_sys_ticks_preserved_across_settlements_and_blocked_fallback() {
        use crate::process::{Process, ProcessNameSnapshot};

        struct ParkedFlagRestore {
            cpu: usize,
            saved: bool,
        }
        impl Drop for ParkedFlagRestore {
            fn drop(&mut self) {
                crate::process::set_current_cpu_exec_parked(self.cpu, self.saved);
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        let _parked_guard = ParkedFlagRestore {
            cpu: 1,
            saved: crate::process::is_current_cpu_exec_parked(1),
        };
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();

        let pcb = Process::try_new_pcb(
            910_111,
            0,
            ProcessNameSnapshot::from_parts("sys_frac", ""),
            120,
        )
        .expect("sys frac pcb");
        let mut proc = pcb.lock();

        // Kernel-mode tick observes 600 us (0 whole ticks) -> carries pending sys sample.
        let _ = charge_task_exec_budgets_with_sys(&mut proc, 1, 10_000_000, 600_000, TICK_NS, 1);
        assert_eq!(proc.cpu_time, 0);
        assert_eq!(proc.sys_ticks, 0);
        assert_eq!(proc.pending_sys_samples, 1);

        // Subsequent non-tick switch-out adds 400 us -> completes 1 whole tick and credits sys_ticks = 1!
        let _ = charge_task_exec_budgets(&mut proc, 1, 10_000_000, 400_000, TICK_NS);
        assert_eq!(proc.cpu_time, 1);
        assert_eq!(proc.sys_ticks, 1);
        assert_eq!(proc.pending_sys_samples, 0);
        assert_eq!(proc.cpu_time - proc.sys_ticks as u64, 0);

        // Three tiny 200 us kernel ticks cap pending_sys_samples at 1 so future
        // user execution is never over-attributed as system time.
        for _ in 0..3 {
            let _ =
                charge_task_exec_budgets_with_sys(&mut proc, 1, 11_000_000, 200_000, TICK_NS, 1);
        }
        assert_eq!(proc.pending_sys_samples, 1);
        // 3.4 ms of subsequent user execution credits 4 whole ticks (0.6 + 3.4 = 4.0 ms):
        // 1 sys tick + 3 user ticks.
        let _ = charge_task_exec_budgets_with_sys(&mut proc, 1, 15_000_000, 3_400_000, TICK_NS, 0);
        assert_eq!(proc.cpu_time, 5);
        assert_eq!(proc.sys_ticks, 2);
        assert_eq!(proc.cpu_time - proc.sys_ticks as u64, 3);

        // ActiveUnclocked blocked task fallback includes system ticks, while Parked excludes them.
        proc.eevdf.exec_clock_state = ExecClockState::ActiveUnclocked;
        assert_eq!(proc.eevdf.take_elapsed_or_fallback(0, TICK_NS), TICK_NS);
        proc.eevdf.park_exec();
        assert_eq!(proc.eevdf.take_elapsed_or_fallback(0, TICK_NS), 0);

        // Deferred Ring-0 tick drained before/after parking preserves fractional
        // system-time attribution across park -> drain -> resume -> completion
        // (A-MINOR-01 / B2-05 / C-M5).
        let cpu_before = proc.cpu_time;
        let sys_before = proc.sys_ticks;
        proc.eevdf.exec_rem_ns = 0;
        proc.pending_sys_samples = 0;
        proc.eevdf.arm_exec(20_000_000);
        // 600 us active execution settled into Park with 0 sys_samples yet;
        // deferred Ring-0 tick sample arrives during parked drain afterward.
        let _ = settle_current_exec_locked_with_sys(
            &mut proc,
            1,
            20_600_000,
            20_000_000,
            TICK_NS,
            0,
            ExecDisarmMode::Park,
        );
        assert!(proc.eevdf.is_exec_parked());
        assert_eq!(proc.cpu_time, cpu_before);
        reconcile_deferred_sys_samples(&mut proc, 1);
        assert_eq!(proc.pending_sys_samples, 1);
        // Resume and run remaining 400 us -> completes 1 whole tick credited as sys_ticks!
        proc.eevdf.arm_exec(25_000_000);
        crate::process::set_current_cpu_exec_parked(1, false);
        assert!(!crate::process::is_current_cpu_exec_parked(1));
        let _ = settle_current_exec_locked_with_sys(
            &mut proc,
            1,
            25_400_000,
            25_000_000,
            TICK_NS,
            0,
            ExecDisarmMode::KeepArmed,
        );
        assert_eq!(proc.cpu_time, cpu_before + 1);
        assert_eq!(proc.sys_ticks, sys_before + 1);
        assert_eq!(proc.pending_sys_samples, 0);
    }

    #[test]
    fn remote_exec_settlement_attributes_old_weight_class_and_cgroup() {
        use crate::cgroup::{self, CgroupControllers};
        use crate::process::{Process, ProcessNameSnapshot};

        const REMOTE_CPU: usize = 5;
        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();

        let src_cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("remote src cg");
        let dst_cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("remote dst cg");

        // 1. Remote Fair nice change settles 600 us under OLD weight (1024) before reweighting.
        let pcb = Process::try_new_pcb(
            910_121,
            0,
            ProcessNameSnapshot::from_parts("rem_fair", ""),
            120,
        )
        .expect("remote fair pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = src_cg.id();
            proc.last_cpu = REMOTE_CPU as u8;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            proc.eevdf.short_burst = false;
            proc.eevdf.place(10_000_000, false);
            proc.eevdf.arm_exec(10_000_000);
            let vr_before = proc.eevdf.vruntime;

            assert_eq!(
                settle_remote_exec_locked(&mut proc, 10_600_000, 10_000_000, TICK_NS, true),
                Some(REMOTE_CPU)
            );
            // 600 us at nice 0 (weight 1024) => exact +600_000 vruntime!
            assert_eq!(proc.eevdf.vruntime, vr_before + 600_000);
            // Pre-migration delta folded into source cgroup debt for synchronous flush before migrate_task.
            assert_eq!(proc.cpu_quota_debt_cgid, src_cg.id());
            assert_eq!(proc.cpu_quota_debt_ns, 600_000);
            let debt = core::mem::take(&mut proc.cpu_quota_debt_ns);
            cgroup::flush_cpu_quota_debt(proc.cpu_quota_debt_cgid, debt, 10_000_000);
            proc.cgroup_id = dst_cg.id();
            assert_eq!(src_cg.get_stats().cpu_time_ns, 600_000);
            assert_eq!(dst_cg.get_stats().cpu_time_ns, 0);

            // 2. Remote RT task preserves exact period identity across rollover
            //    (A-MAJOR-02 / B2-03 / C-M3) and immediately publishes throttle
            //    deadline to NO_HZ planning when remote consumption exhausts budget!
            set_rt_runtime_us(50_000).expect("50 ms runtime");
            set_rt_period_us(100_000).expect("100 ms period");
            // Establish period [0, 100 ms) with 49.6 ms local RT consumption.
            assert!(!rt_bandwidth_account(
                REMOTE_CPU,
                0,
                SchedClass::RealTime,
                49_600_000
            ));
            // Remote RT settlement records 400 us at 99.8 ms -> reaches 50.0 ms!
            proc.sched_policy = SCHED_RR;
            proc.init_rr_quantum();
            proc.eevdf.arm_exec(99_400_000);
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 99_800_000, 99_000_000, TICK_NS, false),
                Some(REMOTE_CPU)
            );
            assert_eq!(proc.eevdf.slice_remaining_ns, RR_QUANTUM_NS - 400_000);
            // Remote-only exhaustion (with NO intervening local RT charge and
            // even after transitioning the task to Fair!) MUST immediately
            // expose throttling and the exact period-end deadline to selection,
            // replenishment polling, and NO_HZ idle planning!
            proc.sched_policy = SCHED_OTHER;
            proc.eevdf.needs_vruntime_place = true;
            assert!(rt_bandwidth_is_throttled(REMOTE_CPU, 99_800_000));
            assert_eq!(
                rt_bandwidth_throttled_until_ns(REMOTE_CPU),
                Some(100_000_000)
            );
            assert!(!rt_bandwidth_replenish_due(REMOTE_CPU, 99_999_999));
            assert!(rt_bandwidth_replenish_due(REMOTE_CPU, 100_000_000));
            assert!(rt_bandwidth_poll_replenish(REMOTE_CPU, 100_000_000));
            assert!(!rt_bandwidth_is_throttled(REMOTE_CPU, 100_000_000));
            assert_eq!(rt_bandwidth_throttled_until_ns(REMOTE_CPU), None);

            // Next period [100 ms, 200 ms): remote 400 us at 199.8 ms MUST NOT
            // bleed into [200 ms, 300 ms) when local RT settles 100 us at 201 ms!
            assert!(!rt_bandwidth_account_remote(
                REMOTE_CPU,
                199_800_000,
                400_000
            ));
            assert!(!rt_bandwidth_account(
                REMOTE_CPU,
                201_000_000,
                SchedClass::RealTime,
                100_000
            ));
            assert_eq!(
                RT_BW_WINDOWS[REMOTE_CPU].inner.lock().period_end_ns,
                300_000_000
            );
            assert_eq!(
                RT_BW_WINDOWS[REMOTE_CPU].inner.lock().consumed_ns,
                100_000,
                "prior-period remote RT charge must never bleed into the next period"
            );

            // 3. Unplaced Fair execution (A-MAJOR-05): task just transitioned
            //    from RT to SCHED_OTHER (`needs_vruntime_place == true`), runs
            //    300 us before placement -> `unplaced_fair_exec_ns` captures it
            //    and `place_eevdf_and_apply_unplaced` bills vruntime & slice!
            proc.eevdf.short_burst = false;
            proc.eevdf.arm_exec(201_000_000);
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 201_300_000, 201_000_000, TICK_NS, false),
                Some(REMOTE_CPU)
            );
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 300_000);
            let expired = place_eevdf_and_apply_unplaced(&mut proc, 50_000_000, false, TICK_NS);
            assert!(!expired);
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
            assert_eq!(proc.eevdf.vruntime, 50_000_000 + 300_000);
            assert_eq!(proc.eevdf.slice_remaining_ns, proc.eevdf.slice_ns - 300_000);
        }

        let _ = cgroup::delete_cgroup(src_cg.id());
        let _ = cgroup::delete_cgroup(dst_cg.id());
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn refresh_eevdf_weight_recomputes_vdeadline_on_cgroup_reweight_and_uclamp() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};

        struct UclampCleanupGuard;
        impl Drop for UclampCleanupGuard {
            fn drop(&mut self) {
                reset_uclamp_sysctl_for_test();
            }
        }

        // Follow canonical `THROTTLE_TEST_LOCK -> RT_BW_TEST_LOCK` ordering so
        // concurrent uclamp sysctl tests never race global uclamp bounds (C-m1).
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_uclamp_sysctl_for_test();
        let _uclamp_guard = UclampCleanupGuard;
        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("reweight vd cg");
        let pcb = Process::try_new_pcb(
            910_131,
            0,
            ProcessNameSnapshot::from_parts("reweight_vd", ""),
            120,
        )
        .expect("reweight vd pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            proc.eevdf.short_burst = false;
            proc.refresh_eevdf_weight();
            proc.eevdf.place(50_000_000, false);
            assert!(!proc.eevdf.account_fair_exec(2_000_000));
            assert_eq!(proc.eevdf.slice_remaining_ns, 2_000_000);
            let vr = proc.eevdf.vruntime;
            assert_eq!(proc.eevdf.vdeadline, vr + 2_000_000);

            // Double cgroup weight (100 -> 200) -> weight doubles, virtual deadline increment halves!
            cg.set_limit(CgroupLimits {
                cpu_weight: Some(200),
                ..Default::default()
            })
            .expect("set weight 200");
            for _ in 0..128 {
                cgroup::wait_for_registry_quiesce_for_test();
                proc.refresh_eevdf_weight();
                if proc.eevdf.weight == effective_fair_weight(0, 0, 200) {
                    break;
                }
                std::thread::yield_now();
            }
            let expected_w = effective_fair_weight(0, 0, 200);
            assert_eq!(proc.eevdf.weight, expected_w);
            let expected_vd = vr.wrapping_add(calc_delta_fair(2_000_000, expected_w) as i64);
            assert_eq!(
                proc.eevdf.vdeadline, expected_vd,
                "refresh_eevdf_weight must recompute vdeadline when weight changes"
            );

            // Raising uclamp_min to 1024 shortens slice_ns from 4 ms to 2 ms;
            // if residual was 3 ms, refresh_eevdf_weight clamps residual to 2 ms and updates vdeadline.
            proc.eevdf.slice_remaining_ns = 3_000_000;
            proc.sched_util_min = 1024;
            proc.refresh_eevdf_weight();
            assert_eq!(proc.eevdf.slice_ns, 2_000_000);
            assert_eq!(proc.eevdf.slice_remaining_ns, 2_000_000);
            assert_eq!(
                proc.eevdf.vdeadline,
                vr.wrapping_add(calc_delta_fair(2_000_000, expected_w) as i64)
            );
        }
        let _ = cgroup::delete_cgroup(cg.id());
    }

    #[test]
    fn rt_replenish_poll_before_deferred_crossing_settlement_clips_previous_period() {
        const CPU: usize = 4;
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_rt_bandwidth_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");

        // Establish window [0, 100 ms) and exhaust RT budget so CPU is throttled until 100 ms.
        assert!(rt_bandwidth_account(
            CPU,
            0,
            SchedClass::RealTime,
            50_000_000
        ));
        assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(100_000_000));

        // Timer tick encounters PCB contention and defers [99.5 ms, 100.5 ms], while
        // `RtReplenishOnExit` advances the expired throttled window to [100 ms, 200 ms).
        assert!(rt_bandwidth_poll_replenish(CPU, 100_100_000));
        assert_eq!(rt_bandwidth_throttled_until_ns(CPU), None);
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_start_ns, 100_000_000);
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 200_000_000);

        // Late settlement of [99.5 ms, 100.5 ms] (delta = 1.0 ms at 100.5 ms) MUST
        // clip pre-boundary execution so ONLY 500 us lands in [100 ms, 200 ms) (C-M3)!
        assert!(!rt_bandwidth_account(
            CPU,
            100_500_000,
            SchedClass::RealTime,
            1_000_000
        ));
        assert_eq!(
            RT_BW_WINDOWS[CPU].inner.lock().consumed_ns,
            500_000,
            "deferred crossing interval settled after poll_replenish must bill only post-100ms 500 us"
        );

        // Stale interval completely inside the previous period [99.2 ms, 99.8 ms]
        // settled after window advancement MUST charge 0 ns into [100 ms, 200 ms).
        assert!(!rt_bandwidth_account(
            CPU,
            99_800_000,
            SchedClass::RealTime,
            600_000
        ));
        assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().consumed_ns, 500_000);

        // B4-07: Initial RT charge with nonzero endpoint MUST anchor exact 100 ms
        // window `[now - delta, now - delta + period]` (NEVER oversized `period + delta`)
        // and advance through elapsed periods when initial delta > period!
        reset_rt_bandwidth_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");
        assert!(!rt_bandwidth_account(
            CPU,
            15_000_000,
            SchedClass::RealTime,
            5_000_000
        ));
        {
            let inner = RT_BW_WINDOWS[CPU].inner.lock();
            assert_eq!(inner.period_start_ns, 10_000_000);
            assert_eq!(inner.period_end_ns, 110_000_000);
            assert_eq!(inner.consumed_ns, 5_000_000);
        }
        // Multi-period initial delta (220 ms ending at 250 ms -> start=30 ms, advances to [230 ms, 330 ms), charges 20 ms!).
        reset_rt_bandwidth_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");
        assert!(!rt_bandwidth_account(
            CPU,
            250_000_000,
            SchedClass::RealTime,
            220_000_000
        ));
        {
            let inner = RT_BW_WINDOWS[CPU].inner.lock();
            assert_eq!(inner.period_start_ns, 230_000_000);
            assert_eq!(inner.period_end_ns, 330_000_000);
            assert_eq!(inner.consumed_ns, 20_000_000);
        }

        reset_rt_bandwidth_for_test();
    }

    #[test]
    fn unplaced_fair_exec_preserves_execution_time_weight_across_nice_and_cgroup_reweight() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};

        struct UnplacedCleanup {
            cg_a: Option<u64>,
            cg_b: Option<u64>,
        }
        impl Drop for UnplacedCleanup {
            fn drop(&mut self) {
                if let Some(id) = self.cg_b {
                    let _ = cgroup::delete_cgroup(id);
                }
                if let Some(id) = self.cg_a {
                    let _ = cgroup::delete_cgroup(id);
                }
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        let mut cleanup = UnplacedCleanup {
            cg_a: None,
            cg_b: None,
        };

        let cg_a = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("unplaced cg a");
        cleanup.cg_a = Some(cg_a.id());
        let cg_b = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("unplaced cg b");
        cleanup.cg_b = Some(cg_b.id());
        cg_b.set_limit(CgroupLimits {
            cpu_weight: Some(200),
            ..Default::default()
        })
        .expect("set cg_b weight 200");

        // Resolve hierarchical cgroup scales OUTSIDE any PCB lock so parallel
        // registry writers never cause spurious try_read() misses or violate
        // lock ordering (C6-M2).
        let scale_a = cgroup::effective_cpu_weight_scale_blocking(cg_a.id()).expect("cg_a scale");
        let scale_b = cgroup::effective_cpu_weight_scale_blocking(cg_b.id()).expect("cg_b scale");
        let cg_gen = cgroup::cpu_weight_generation();

        let pcb = Process::try_new_pcb(
            910_141,
            0,
            ProcessNameSnapshot::from_parts("unplaced_w", ""),
            120,
        )
        .expect("unplaced weight pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg_a.id();
            proc.last_cpu = 2;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            proc.eevdf.short_burst = false;
            proc.nice = 0;
            proc.apply_eevdf_weight_scale(scale_a, cg_gen);
            assert_eq!(proc.eevdf.weight, NICE_0_LOAD);

            // Transition RT -> Fair leaves `needs_vruntime_place == true`.
            proc.eevdf.needs_vruntime_place = true;
            proc.eevdf.arm_exec(10_000_000);

            // Interval 1: 300 us at nice 0 (weight 1024) -> vdelta = 300_000.
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 10_300_000, 10_000_000, TICK_NS, false),
                Some(2)
            );
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 300_000);
            assert_eq!(proc.exec_ext().unplaced_fair_vruntime_ns, 300_000);

            // Change nice to +5 (weight 335) BEFORE placement completes.
            proc.nice = 5;
            proc.apply_eevdf_weight_scale(scale_a, cg_gen);
            let w_nice5 = effective_fair_weight(SCHED_OTHER, 5, 100);
            assert_eq!(proc.eevdf.weight, w_nice5);

            // Interval 2: 200 us at nice +5 (weight 335) -> vdelta = calc_delta_fair(200_000, 335).
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 10_500_000, 10_000_000, TICK_NS, false),
                Some(2)
            );
            let expected_vdelta = 300_000u64 + calc_delta_fair(200_000, w_nice5);
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 500_000);
            assert_eq!(proc.exec_ext().unplaced_fair_vruntime_ns, expected_vdelta);

            // Migrate to cg_b (weight scale 200) and refresh weight BEFORE placement.
            proc.cgroup_id = cg_b.id();
            proc.apply_eevdf_weight_scale(scale_b, cg_gen);
            let final_w = effective_fair_weight(SCHED_OTHER, 5, 200);
            assert_eq!(proc.eevdf.weight, final_w);

            // Placement applies exact pre-weighted vruntime and physical 500 us slice!
            let base_v = 50_000_000i64;
            assert!(!place_eevdf_and_apply_unplaced(
                &mut proc, base_v, false, TICK_NS
            ));
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
            assert_eq!(proc.exec_ext().unplaced_fair_vruntime_ns, 0);
            assert_eq!(
                proc.eevdf.vruntime,
                base_v + expected_vdelta as i64,
                "historical unplaced execution must retain exact execution-time weights (A3-MAJOR-02 / B3-05)"
            );
            assert_eq!(proc.eevdf.slice_remaining_ns, proc.eevdf.slice_ns - 500_000);
            assert_eq!(
                proc.eevdf.vdeadline,
                proc.eevdf
                    .vruntime
                    .wrapping_add(calc_delta_fair(proc.eevdf.slice_remaining_ns, final_w) as i64)
            );

            // B4-05 / A4-MAJOR-02: Reweighting to a MUCH higher weight (`nice -20` / 88761
            // and `nice -10` / 9548) before placement MUST NOT falsely expire a 4 ms slice
            // after only 300 us or 500 us of physical service!
            for (phys_us, new_nice) in [(300_000u64, -20i32), (500_000u64, -10i32)] {
                proc.cgroup_id = cg_a.id();
                proc.nice = 0;
                proc.eevdf.short_burst = false;
                proc.eevdf.slice_ns = DEFAULT_SLICE_NS;
                proc.apply_eevdf_weight_scale(scale_a, cg_gen);
                proc.eevdf.needs_vruntime_place = true;
                proc.exec_ext_mut().unplaced_fair_exec_ns = phys_us;
                proc.exec_ext_mut().unplaced_fair_vruntime_ns = phys_us; // weight 1024 => 1:1
                proc.nice = new_nice;
                proc.apply_eevdf_weight_scale(scale_a, cg_gen);
                let hi_w = proc.eevdf.weight;
                let expired =
                    place_eevdf_and_apply_unplaced(&mut proc, 100_000_000, false, TICK_NS);
                assert!(
                    !expired,
                    "phys {phys_us} ns < 4 ms slice must NOT falsely expire after reweight to nice {new_nice}"
                );
                assert!(!proc.eevdf.burst_slice_expired);
                assert_eq!(proc.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS - phys_us);
                assert_eq!(proc.eevdf.vruntime, 100_000_000 + phys_us as i64);
                assert_eq!(
                    proc.eevdf.vdeadline,
                    proc.eevdf
                        .vruntime
                        .wrapping_add(calc_delta_fair(DEFAULT_SLICE_NS - phys_us, hi_w) as i64)
                );
            }
            // Genuine physical exhaustion (>= 4 ms) DOES expire and renew slice.
            proc.eevdf.needs_vruntime_place = true;
            proc.exec_ext_mut().unplaced_fair_exec_ns = DEFAULT_SLICE_NS;
            proc.exec_ext_mut().unplaced_fair_vruntime_ns = DEFAULT_SLICE_NS;
            assert!(place_eevdf_and_apply_unplaced(
                &mut proc,
                200_000_000,
                false,
                TICK_NS
            ));
            assert!(proc.eevdf.burst_slice_expired);
            assert_eq!(proc.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS);
        }
    }

    #[test]
    fn pi_fallback_exec_splits_exact_fair_and_rt_across_replenishment_local_and_remote() {
        use crate::process::{Process, ProcessNameSnapshot};

        const CPU: usize = 3;
        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        reset_rt_bandwidth_for_test();
        reset_deferred_cgroup_debt_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");

        let pcb = Process::try_new_pcb(
            910_142,
            0,
            ProcessNameSnapshot::from_parts("pi_fallback", ""),
            120,
        )
        .expect("pi fallback pcb");

        for is_remote in [false, true] {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(50_000).expect("50 ms runtime");
            set_rt_period_us(100_000).expect("100 ms period");
            // Exhaust RT window [0, 100 ms) so CPU is throttled until 100 ms.
            assert!(rt_bandwidth_account(
                CPU,
                0,
                SchedClass::RealTime,
                50_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(100_000_000));

            let mut proc = pcb.lock();
            proc.sched_policy = SCHED_OTHER;
            proc.nice = 0;
            proc.last_cpu = CPU as u8;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            // PI-boost into RT class via a real RT PI boost entry while base policy is Fair.
            let _ = proc
                .pi_boosts
                .try_insert((1, 0x1000), PiPriority::new(SchedClass::RealTime, 20));
            proc.recompute_effective_priority();
            assert_eq!(proc.sched_class(), SchedClass::RealTime);
            proc.eevdf.short_burst = false;
            proc.refresh_eevdf_weight();
            proc.eevdf.place(10_000_000, false);

            // Case A: Armed in PI-fallback at 99.2 ms, settled BEFORE replenishment at 99.7 ms (500 us).
            arm_task_exec(&mut proc, CPU, 99_200_000, 99_200_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 100_000_000);
            let vr0 = proc.eevdf.vruntime;
            if is_remote {
                let _ =
                    settle_remote_exec_locked(&mut proc, 99_700_000, 99_000_000, TICK_NS, false);
            } else {
                let _ = settle_current_exec_locked(
                    &mut proc,
                    CPU,
                    99_700_000,
                    99_000_000,
                    TICK_NS,
                    ExecDisarmMode::KeepArmed,
                );
            }
            assert_eq!(proc.eevdf.vruntime, vr0 + 500_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 100_000_000);

            // Case B: Continued [99.7 ms, 100.0 ms] settled EXACTLY AT replenishment (300 us):
            // MUST bill all 300 us to Fair vruntime and 0 ns to new RT window (A3-MAJOR-03)!
            if is_remote {
                let _ =
                    settle_remote_exec_locked(&mut proc, 100_000_000, 100_000_000, TICK_NS, false);
            } else {
                let _ = settle_current_exec_locked(
                    &mut proc,
                    CPU,
                    100_000_000,
                    100_000_000,
                    TICK_NS,
                    ExecDisarmMode::KeepArmed,
                );
            }
            assert_eq!(proc.eevdf.vruntime, vr0 + 800_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 0);

            // Case C: Re-exhaust [100 ms, 200 ms), arm PI-fallback at 199.2 ms, settle
            // ACROSS replenishment at 200.3 ms (1.1 ms) -> 800 us Fair + 300 us RT!
            assert!(rt_bandwidth_account(
                CPU,
                150_000_000,
                SchedClass::RealTime,
                50_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(200_000_000));
            arm_task_exec(&mut proc, CPU, 199_200_000, 199_200_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 200_000_000);
            let vr1 = proc.eevdf.vruntime;
            if is_remote {
                let _ =
                    settle_remote_exec_locked(&mut proc, 200_300_000, 200_000_000, TICK_NS, false);
            } else {
                let _ = settle_current_exec_locked(
                    &mut proc,
                    CPU,
                    200_300_000,
                    200_000_000,
                    TICK_NS,
                    ExecDisarmMode::KeepArmed,
                );
            }
            assert_eq!(proc.eevdf.vruntime, vr1 + 800_000);
            assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().period_end_ns, 300_000_000);
            assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().consumed_ns, 300_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 0);
        }

        // B4-06 / A4-MAJOR-01: Exercise real `try_update_pi_boost_at` AND
        // `arm_exec_clock_at` (post-halt rearm) while RT bandwidth is throttled!
        reset_rt_bandwidth_for_test();
        set_rt_runtime_us(50_000).expect("50 ms runtime");
        set_rt_period_us(100_000).expect("100 ms period");
        assert!(rt_bandwidth_account(
            CPU,
            0,
            SchedClass::RealTime,
            50_000_000
        ));
        {
            let mut proc = pcb.lock();
            proc.pi_boosts.clear();
            proc.sched_policy = SCHED_OTHER;
            proc.nice = 0;
            proc.last_cpu = CPU as u8;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            proc.eevdf.short_burst = false;
            proc.refresh_eevdf_weight();
            proc.eevdf.place(50_000_000, false);
            proc.arm_exec_clock_at(CPU, 99_000_000, 99_000_000);

            // Already-running Fair task acquires RT PI donation at 99.6 ms while RT
            // throttled until 100 ms -> `try_update_pi_boost_at` settles [99.0, 99.6]
            // as Fair AND snapshots `exec_pi_fallback_until_ns = 100 ms`!
            assert!(proc
                .try_update_pi_boost_at(
                    (2, 0x2000),
                    Some(PiPriority::new(SchedClass::RealTime, 20)),
                    99_600_000,
                    99_000_000,
                )
                .expect("install PI boost"));
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 100_000_000);
            let vr_mid = proc.eevdf.vruntime;
            // Next settlement at 100.4 ms splits exact 400 us Fair + 400 us RT!
            let _ = settle_remote_exec_locked(&mut proc, 100_400_000, 100_000_000, TICK_NS, false);
            assert_eq!(proc.eevdf.vruntime, vr_mid + 400_000);
            assert_eq!(RT_BW_WINDOWS[CPU].inner.lock().consumed_ns, 400_000);

            // A4-MAJOR-04: Reweighting a placed Fair task while RT PI-boosted MUST
            // immediately recompute its residual `vdeadline` (not leave stale deadline)!
            proc.eevdf.place(60_000_000, false);
            assert!(!proc.eevdf.account_fair_exec(2_000_000));
            assert_eq!(proc.eevdf.slice_remaining_ns, 2_000_000);
            let vr_rem = proc.eevdf.vruntime;
            proc.nice = 5;
            proc.refresh_eevdf_weight();
            let w_nice5 = effective_fair_weight(SCHED_OTHER, 5, 100);
            assert_eq!(proc.eevdf.weight, w_nice5);
            let expected_vd = vr_rem.wrapping_add(calc_delta_fair(2_000_000, w_nice5) as i64);
            assert_eq!(
                proc.eevdf.vdeadline, expected_vd,
                "PI-boosted Fair entity must recompute residual vdeadline on reweight (A4-MAJOR-04)"
            );
            // Donation removal preserves the exact recomputed deadline.
            assert!(proc
                .try_update_pi_boost_at((2, 0x2000), None, 100_400_000, 100_000_000)
                .expect("remove PI boost"));
            assert_eq!(proc.eevdf.vdeadline, expected_vd);

            // A5-MAJOR-01 / B5-05: Inserting a SECOND RT donation key while
            // ALREADY PI-boosted and executing in Fair fallback across RT
            // replenishment MUST settle `[299.2 ms, 300.0 ms)` as Fair and
            // `[300.0 ms, 300.3 ms]` as RT BEFORE refreshing `exec_pi_fallback_until_ns`!
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(50_000).expect("50 ms runtime");
            set_rt_period_us(100_000).expect("100 ms period");
            assert!(rt_bandwidth_account(
                CPU,
                250_000_000,
                SchedClass::RealTime,
                50_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(300_000_000));
            proc.nice = 0;
            proc.refresh_eevdf_weight();
            assert_eq!(proc.eevdf.weight, NICE_0_LOAD);
            proc.eevdf.place(80_000_000, false);
            assert!(proc
                .try_update_pi_boost_at(
                    (3, 0x3000),
                    Some(PiPriority::new(SchedClass::RealTime, 25)),
                    299_200_000,
                    299_000_000,
                )
                .expect("insert key 1"));
            assert_eq!(proc.sched_class(), SchedClass::RealTime);
            arm_task_exec(&mut proc, CPU, 299_200_000, 299_200_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 300_000_000);
            let vr_two_key = proc.eevdf.vruntime;
            // Insert second RT donation key at 300.3 ms (300 us past replenishment).
            let _ = proc
                .try_update_pi_boost_at(
                    (4, 0x4000),
                    Some(PiPriority::new(SchedClass::RealTime, 15)),
                    300_300_000,
                    300_000_000,
                )
                .expect("insert second RT key");
            assert_eq!(
                proc.eevdf.vruntime,
                vr_two_key + 800_000,
                "pre-replenishment 800 us must be billed to Fair before clearing fallback state (A5-MAJOR-01 / B5-05)"
            );
            assert_eq!(proc.eevdf.exec_start_ns, 300_300_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 0);
            // Post-replenishment 300 us MUST have hit the [300 ms, 400 ms) RT window!
            // Charge remaining 49.7 ms strictly inside [300.3 ms, 350.0 ms] -> throttles!
            assert!(
                rt_bandwidth_account(CPU, 350_000_000, SchedClass::RealTime, 49_700_000),
                "post-replenishment 300 us must have been charged to the new RT window (A5-MAJOR-01 / B5-05)"
            );
            let _ = proc.try_update_pi_boost_at((3, 0x3000), None, 300_300_000, 300_000_000);
            let _ = proc.try_update_pi_boost_at((4, 0x4000), None, 300_300_000, 300_000_000);

            // A6-MAJOR-06: Weaker second RT donation keeping effective priority
            // UNCHANGED while Fair fallback slice expires MUST still report
            // `kick_cpu == Some(CPU)` from `try_update_pi_boost_with_kick_at`!
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(50_000).expect("50 ms runtime");
            set_rt_period_us(100_000).expect("100 ms period");
            assert!(rt_bandwidth_account(
                CPU,
                450_000_000,
                SchedClass::RealTime,
                50_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(CPU), Some(500_000_000));
            proc.eevdf.place(90_000_000, false);
            let (ch1, _) = proc
                .try_update_pi_boost_with_kick_at(
                    (5, 0x5000),
                    Some(PiPriority::new(SchedClass::RealTime, 10)),
                    499_000_000,
                    499_000_000,
                )
                .expect("stronger key");
            assert!(ch1);
            arm_task_exec(&mut proc, CPU, 499_000_000, 499_000_000);
            assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 500_000_000);
            proc.eevdf.slice_remaining_ns = 300_000;
            // Weaker key (prio 30 > 10) leaves effective prio unchanged (`changed == false`)
            // while 500 us of Fair fallback expires the 300 us slice -> `kick_cpu == Some(CPU)`!
            let (ch2, kick2) = proc
                .try_update_pi_boost_with_kick_at(
                    (6, 0x6000),
                    Some(PiPriority::new(SchedClass::RealTime, 30)),
                    499_500_000,
                    499_000_000,
                )
                .expect("weaker key");
            assert!(
                !ch2,
                "weaker donation must keep effective priority unchanged"
            );
            assert_eq!(
                kick2,
                Some(CPU),
                "slice expiry during unchanged-priority PI mutation must propagate kick_cpu (A6-MAJOR-06)"
            );
            let _ = proc.try_update_pi_boost_at((5, 0x5000), None, 499_500_000, 499_000_000);
            let _ = proc.try_update_pi_boost_at((6, 0x6000), None, 499_500_000, 499_000_000);
        }

        reset_rt_bandwidth_for_test();
        reset_deferred_cgroup_debt_for_test();
    }

    #[test]
    fn live_cgroup_cpu_weight_update_settles_ancestor_and_leaf_members_under_old_weight() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

        struct WeightBoundaryCleanup {
            pid: usize,
            leaf_id: u64,
            parent_id: u64,
        }
        impl Drop for WeightBoundaryCleanup {
            fn drop(&mut self) {
                let removed = {
                    let mut table = PROCESS_TABLE.lock();
                    if self.pid < table.len() {
                        table[self.pid].take()
                    } else {
                        None
                    }
                };
                if let Some(leaf) = cgroup::lookup_cgroup(self.leaf_id) {
                    let _ = leaf.detach_task(self.pid as u64);
                }
                drop(removed);
                let _ = cgroup::delete_cgroup(self.leaf_id);
                let _ = cgroup::delete_cgroup(self.parent_id);
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        cgroup::init();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();

        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("weight parent");
        let leaf = cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("weight leaf");
        let [pid] = crate::process::reserve_test_pids::<1>();
        let _cleanup = WeightBoundaryCleanup {
            pid,
            leaf_id: leaf.id(),
            parent_id: parent.id(),
        };

        let pcb = Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("live_w", ""), 120)
            .expect("live weight pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = leaf.id();
            proc.last_cpu = 2;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            proc.eevdf.short_burst = false;
            proc.nice = 0;
            proc.refresh_eevdf_weight();
            assert_eq!(proc.eevdf.weight, NICE_0_LOAD);
            proc.eevdf.place(10_000_000, false);
            proc.eevdf.arm_exec(10_000_000);
        }
        leaf.attach_task(pid as u64).expect("attach to leaf");
        {
            let mut table = PROCESS_TABLE.lock();
            let prev = table[pid].replace(pcb.clone());
            drop(table);
            drop(prev);
        }

        // A4-MAJOR-03: Nice-0 member of `leaf` runs 900 us under parent weight 100
        // (weight 1024), then live `parent.set_limit_with_clock(cpu_weight = 200)`
        // runs at +900 us, then task runs 100 us under weight 200 (weight 2048):
        // total vruntime increment MUST be exact 900_000 + 50_000 = 950_000 ns (NOT 500_000)!
        let vr_start = pcb.lock().eevdf.vruntime;
        parent
            .set_limit_with_clock(
                CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (10_900_000, 10_000_000),
            )
            .expect("live ancestor weight update");
        {
            let mut proc = pcb.lock();
            assert_eq!(proc.eevdf.vruntime, vr_start + 900_000);
            assert_eq!(
                proc.eevdf.weight,
                effective_fair_weight(SCHED_OTHER, 0, 200)
            );
            let _ = settle_remote_exec_locked(&mut proc, 11_000_000, 11_000_000, TICK_NS, false);
            assert_eq!(
                proc.eevdf.vruntime,
                vr_start + 950_000,
                "900 us at weight 100 + 100 us at weight 200 must charge exact 950_000 ns vruntime (A4-MAJOR-03)"
            );

            // A5-MAJOR-02 / B5-04: Simulate an owner CPU ticking ACROSS a live
            // publication boundary BEFORE the subtree sweep reaches its PCB!
            // Keep weight_gen at the old generation (weight 200), publish
            // parent weight = 400 at pub_mono = 11_400_000 while PCB is detached
            // from leaf temporarily, then re-attach & settle [11.0 ms, 11.8 ms]:
            // [11.0, 11.4) (400 us @ w=200 => +200_000) + [11.4, 11.8] (400 us @ w=400 => +100_000) = +300_000!
            let vr_split0 = proc.eevdf.vruntime;
            drop(proc);
            let _ = leaf.detach_task(pid as u64);
            parent
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(400),
                        ..Default::default()
                    },
                    || (11_400_000, 11_000_000),
                )
                .expect("publish weight 400 at 11.4 ms");
            leaf.attach_task(pid as u64).expect("reattach to leaf");
            let mut proc = pcb.lock();
            assert_eq!(
                proc.eevdf.weight,
                effective_fair_weight(SCHED_OTHER, 0, 200)
            );
            let _ = settle_remote_exec_locked(&mut proc, 11_800_000, 11_000_000, TICK_NS, false);
            assert_eq!(
                proc.eevdf.weight,
                effective_fair_weight(SCHED_OTHER, 0, 400)
            );
            assert_eq!(
                proc.eevdf.vruntime,
                vr_split0 + 300_000,
                "owner tick straddling weight publication boundary must split exact 400 us @ w=200 + 400 us @ w=400 (A5-MAJOR-02 / B5-04)"
            );

            // A6-MAJOR-01 / B6-03 / C6-M3 + A6-MAJOR-02 / B6-04 / C6-M1:
            // 1. Overlapping UNRELATED sibling cgroup publication MUST NOT overwrite
            //    `leaf`'s publication timestamp, AND
            // 2. Successive updates to `parent` (400 -> 200 @ 12.2 ms, 200 -> 100 @ 12.6 ms)
            //    followed by an unrelated sibling update @ 12.8 ms MUST still split
            //    `[12.0, 13.0]` at exact 12.2 ms & 12.6 ms EVEN while `CGROUP_REGISTRY.write()`
            //    is held concurrently!
            let sibling =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("unrelated sibling");
            struct SiblingCleanup(u64);
            impl Drop for SiblingCleanup {
                fn drop(&mut self) {
                    let _ = cgroup::delete_cgroup(self.0);
                }
            }
            let _sib_clean = SiblingCleanup(sibling.id());
            proc.eevdf.arm_exec(12_000_000);
            let vr_multi0 = proc.eevdf.vruntime;
            drop(proc);
            let _ = leaf.detach_task(pid as u64);
            parent
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (12_200_000, 12_000_000),
                )
                .expect("parent 400->200 at 12.2 ms");
            parent
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(100),
                        ..Default::default()
                    },
                    || (12_600_000, 12_000_000),
                )
                .expect("parent 200->100 at 12.6 ms");
            sibling
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (12_800_000, 12_000_000),
                )
                .expect("unrelated sibling update at 12.8 ms");
            leaf.attach_task(pid as u64).expect("reattach leaf");
            {
                // Hold `CGROUP_REGISTRY.write()` across settlement to prove
                // owner-side weight splitting NEVER depends on `CGROUP_REGISTRY`!
                let _reg_write = cgroup::CGROUP_REGISTRY.write();
                let mut proc = pcb.lock();
                let _ =
                    settle_remote_exec_locked(&mut proc, 13_000_000, 13_000_000, TICK_NS, false);
                // 200 us @ w=400 (50_000) + 400 us @ w=200 (200_000) + 400 us @ w=100 (400_000) = 650_000 ns!
                assert_eq!(
                    proc.eevdf.vruntime,
                    vr_multi0 + 650_000,
                    "multi-transition + unrelated sibling + registry write contention must yield exact 650_000 ns (A6-MAJOR-01/02 / B6-03/04 / C6-M1/M3)"
                );
                assert_eq!(proc.eevdf.weight, NICE_0_LOAD);
            }

            // A6-MAJOR-04 / B6-06 / C6-M4: PI fallback crossing RT replenishment
            // with a weight publication inside the RT suffix MUST use `fair_end_ns = now - rt_delta_ns`
            // so the entire Fair prefix is priced at the OLD weight!
            {
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(50_000).expect("50 ms runtime");
                set_rt_period_us(100_000).expect("100 ms period");
                assert!(rt_bandwidth_account(
                    2,
                    50_000_000,
                    SchedClass::RealTime,
                    50_000_000
                ));
                assert_eq!(rt_bandwidth_throttled_until_ns(2), Some(100_000_000));
                let _ = leaf.detach_task(pid as u64);
                {
                    let mut proc = pcb.lock();
                    proc.sched_policy = SCHED_OTHER;
                    proc.nice = 0;
                    proc.eevdf.place(50_000_000, false);
                    let _ = proc
                        .pi_boosts
                        .try_insert((9, 0x9000), PiPriority::new(SchedClass::RealTime, 20));
                    proc.recompute_effective_priority();
                    arm_task_exec(&mut proc, 2, 99_500_000, 99_500_000);
                    assert_eq!(proc.exec_ext().exec_pi_fallback_until_ns, 100_000_000);
                }
                // Publish weight 100 -> 200 at 100.25 ms (strictly AFTER RT replenishment at 100.0 ms!).
                parent
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(200),
                            ..Default::default()
                        },
                        || (100_250_000, 100_000_000),
                    )
                    .expect("weight 200 at 100.25 ms");
                leaf.attach_task(pid as u64).expect("reattach leaf");
                let mut proc = pcb.lock();
                let vr_pi0 = proc.eevdf.vruntime;
                let _ =
                    settle_remote_exec_locked(&mut proc, 100_500_000, 100_000_000, TICK_NS, false);
                // Fair prefix [99.5, 100.0) is 500 us strictly BEFORE 100.25 ms -> full 500_000 ns at w=100!
                assert_eq!(
                    proc.eevdf.vruntime,
                    vr_pi0 + 500_000,
                    "PI fallback Fair prefix must use fair_end_ns=100.0 ms, not 100.5 ms (A6-MAJOR-04 / B6-06 / C6-M4)"
                );
                let _ = proc.pi_boosts.remove(&(9, 0x9000));
                proc.recompute_effective_priority();
            }

            let mut proc = pcb.lock();

            // A5-MAJOR-03: Remote settlement exhausting SCHED_RR quantum MUST
            // report `need_kick == true` so callers propagate owner-CPU kicks!
            proc.sched_policy = SCHED_RR;
            proc.sched_rt_priority = 20;
            proc.eevdf.slice_remaining_ns = 500_000;
            proc.eevdf.rt_enqueue_seq = 77;
            proc.eevdf.arm_exec(20_000_000);
            let rr_out = settle_remote_exec_locked_with_outcome(
                &mut proc, 20_600_000, 20_000_000, TICK_NS, false,
            )
            .expect("remote RR outcome");
            assert_eq!(rr_out.owner_cpu, 2);
            assert!(
                rr_out.need_kick,
                "remote RR quantum expiry must report need_kick == true (A5-MAJOR-03)"
            );
            assert_eq!(proc.eevdf.rt_enqueue_seq, 0);
        }
    }

    #[test]
    fn zero_duration_preserves_pending_sys_sample_and_remote_settlement_retroactively_reclassifies()
    {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{
            flush_cgroup_debt_snapshot, take_cgroup_debts_locked, Process, ProcessNameSnapshot,
        };

        struct RetroCleanup {
            child: Option<u64>,
            child2: Option<u64>,
            parent: Option<u64>,
        }
        impl Drop for RetroCleanup {
            fn drop(&mut self) {
                if let Some(id) = self.child {
                    let _ = cgroup::delete_cgroup(id);
                }
                if let Some(id) = self.child2 {
                    let _ = cgroup::delete_cgroup(id);
                }
                if let Some(id) = self.parent {
                    let _ = cgroup::delete_cgroup(id);
                }
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        cgroup::init();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        let mut cleanup = RetroCleanup {
            child: None,
            child2: None,
            parent: None,
        };

        let parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("retro parent cg");
        cleanup.parent = Some(parent.id());
        let child =
            cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("retro child cg");
        cleanup.child = Some(child.id());
        let child2 =
            cgroup::create_cgroup(parent.id(), CgroupControllers::CPU).expect("retro child2 cg");
        cleanup.child2 = Some(child2.id());
        child
            .set_limit(CgroupLimits {
                cpu_max: Some((5_000, 100_000)),
                ..Default::default()
            })
            .expect("set 5 ms child quota");

        let pcb = Process::try_new_pcb(
            910_143,
            0,
            ProcessNameSnapshot::from_parts("sys_retro", ""),
            120,
        )
        .expect("sys retro pcb");
        {
            let mut proc = pcb.lock();

            // A3-MINOR-01: Deferred sample with exec_rem_ns == 0 MUST survive a
            // zero-duration, zero-sample debt-only settlement!
            proc.eevdf.exec_rem_ns = 0;
            reconcile_deferred_sys_samples(&mut proc, 1);
            assert_eq!(proc.pending_sys_samples, 1);
            reconcile_sys_ticks_for_credited(&mut proc, 0, 0);
            assert_eq!(
                proc.pending_sys_samples, 1,
                "zero-duration debt-only reconciliation must not erase pending_sys_samples"
            );
            let _ = charge_task_exec_budgets(&mut proc, 1, 10_000_000, TICK_NS, TICK_NS);
            assert_eq!(proc.cpu_time, 1);
            assert_eq!(proc.sys_ticks, 1);
            assert_eq!(proc.pending_sys_samples, 0);

            // B4-02 / A4-MINOR-01 / C4-M3 exact counterexample:
            // 600 us local kernel (`pending_sys_samples = 1`) -> 400 us remote
            // settlement completes 1 whole tick (`cpu_time = 1, sys_ticks = 1,
            // remote_unclassified_ticks = 0`) -> subsequent owner sys sample
            // with 0 whole ticks MUST NEVER inflate `sys_ticks` to 2 > `cpu_time`!
            proc.cpu_time = 0;
            proc.reset_sys_ticks();
            proc.pending_sys_samples = 0;
            proc.remote_unclassified_ticks = 0;
            proc.eevdf.exec_rem_ns = 0;
            proc.last_cpu = 1;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            let _ =
                charge_task_exec_budgets_with_sys(&mut proc, 1, 15_000_000, 600_000, TICK_NS, 1);
            assert_eq!(proc.cpu_time, 0);
            assert_eq!(proc.sys_ticks, 0);
            assert_eq!(proc.pending_sys_samples, 1);
            proc.eevdf.arm_exec(15_600_000);
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 16_000_000, 16_000_000, TICK_NS, false),
                Some(1)
            );
            assert_eq!(proc.cpu_time, 1);
            assert_eq!(proc.sys_ticks, 1);
            assert_eq!(proc.remote_unclassified_ticks, 0);
            assert!(proc.sys_ticks as u64 + proc.remote_unclassified_ticks as u64 <= proc.cpu_time);
            // Subsequent owner sys sample with zero whole ticks MUST preserve `sys_ticks <= cpu_time`!
            reconcile_sys_ticks_for_credited(&mut proc, 0, 1);
            assert_eq!(
                proc.sys_ticks, 1,
                "sys_ticks must never exceed cpu_time (B4-02 / C4-M3)"
            );
            assert_eq!(proc.pending_sys_samples, 1);

            // B3-03 + B4-03 + B4-04 / C4-M4:
            // Dedicated `parent -> child` cgroup hierarchy:
            // 1. Remote settlement credits 2.1 ms without owner samples ->
            //    `cpu_time == 2, sys_ticks == 0, remote_unclassified_ticks == 2,
            //    user_ticks() == 0` (monotonic — NEVER provisionally exposed as 2!),
            //    hierarchical `cpu_time_ns == 2_100_000` (charged ONCE!),
            //    `cpu_user_ns == 0`, `cpu_system_ns == 0`.
            // 2. Owner drains 2 deferred kernel ticks + 100 us ->
            //    `sys_ticks == 2, user_ticks() == 0` (no decrease!),
            //    BOTH `child` and `parent` reach exact `cpu_time_ns == 2_200_000`,
            //    `cpu_system_ns == 2_200_000`, `cpu_user_ns == 0` (charged ONCE!).
            // 3. Subsequent migration to `child2` + deletion of `child` preserves
            //    exact hierarchical totals on `parent`!
            proc.cgroup_id = child.id();
            proc.cpu_time = 0;
            proc.reset_sys_ticks();
            proc.pending_sys_samples = 0;
            proc.remote_unclassified_ticks = 0;
            proc.eevdf.exec_rem_ns = 0;
            proc.exec_ext_mut().reset();
            proc.eevdf.arm_exec(20_000_000);

            assert_eq!(
                settle_remote_exec_locked(&mut proc, 22_100_000, 22_000_000, TICK_NS, false),
                Some(1)
            );
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 22_000_000);
            }
            assert_eq!(proc.cpu_time, 2);
            assert_eq!(proc.sys_ticks, 0);
            assert_eq!(proc.remote_unclassified_ticks, 2);
            assert_eq!(
                proc.user_ticks(),
                0,
                "unclassified remote ticks must not be prematurely exposed as user_ticks (B4-03)"
            );
            assert_eq!(child.get_stats().cpu_time_ns, 2_100_000);
            assert_eq!(child.get_stats().cpu_user_ns, 0);
            assert_eq!(child.get_stats().cpu_system_ns, 0);
            assert_eq!(parent.get_stats().cpu_time_ns, 2_100_000);
            assert_eq!(parent.get_stats().cpu_user_ns, 0);
            assert_eq!(parent.get_stats().cpu_system_ns, 0);

            // Owner drains 2 deferred kernel ticks after 100 us of additional execution.
            let _ = settle_current_exec_locked_with_samples(
                &mut proc,
                1,
                22_200_000,
                22_000_000,
                TICK_NS,
                0,
                2,
                ExecDisarmMode::KeepArmed,
            );
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 22_000_000);
            }
            assert_eq!(proc.cpu_time, 2);
            assert_eq!(proc.sys_ticks, 2);
            assert_eq!(proc.user_ticks(), 0);
            assert_eq!(proc.remote_unclassified_ticks, 0);
            assert_eq!(proc.pending_sys_samples, 0);
            for (label, cg_ref) in [("child", &child), ("parent", &parent)] {
                let st = cg_ref.get_stats();
                assert_eq!(
                    st.cpu_time_ns, 2_200_000,
                    "{label} total usage charged once"
                );
                assert_eq!(
                    st.cpu_system_ns, 2_200_000,
                    "{label} full hierarchical system_ns"
                );
                assert_eq!(st.cpu_user_ns, 0, "{label} zero bogus user_ns");
            }
            assert_eq!(child.get_stats().cpu_nr_throttled, 0);

            // Migrate to child2 after flushing debts; delete child -> parent retains exact mode split.
            let debts = take_cgroup_debts_locked(&mut proc);
            flush_cgroup_debt_snapshot(debts, 22_000_000);
            proc.cgroup_id = child2.id();
        }
        assert!(cgroup::delete_cgroup(child.id()).is_ok());
        cleanup.child = None;
        assert_eq!(parent.get_stats().cpu_time_ns, 2_200_000);
        assert_eq!(parent.get_stats().cpu_system_ns, 2_200_000);
        assert_eq!(parent.get_stats().cpu_user_ns, 0);
        assert_eq!(child2.get_stats().cpu_time_ns, 0);

        // A5-MINOR-01 / B5-02 / C5-M3 exact counterexample:
        // 1 ms remote unclassified execution + 1 ms local execution settled with
        // mixed `(user_samples = 1, sys_samples = 1)` MUST charge EXACTLY
        // 1 ms system + 1 ms user (NEVER double-counting the 1 sys sample into 2 ms sys!).
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = child2.id();
            proc.cpu_time = 0;
            proc.reset_sys_ticks();
            proc.pending_sys_samples = 0;
            proc.remote_unclassified_ticks = 0;
            proc.eevdf.exec_rem_ns = 0;
            proc.exec_ext_mut().reset();
            proc.eevdf.arm_exec(30_000_000);
            assert_eq!(
                settle_remote_exec_locked(&mut proc, 31_000_000, 31_000_000, TICK_NS, false),
                Some(1)
            );
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 31_000_000);
            }
            let _ = settle_current_exec_locked_with_samples(
                &mut proc,
                1,
                32_000_000,
                32_000_000,
                TICK_NS,
                1,
                1,
                ExecDisarmMode::Disarm,
            );
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 32_000_000);
            }
            let c2 = child2.get_stats();
            assert_eq!(c2.cpu_time_ns, 2_000_000);
            assert_eq!(
                c2.cpu_system_ns, 1_000_000,
                "mixed (1 user, 1 sys) across 1 ms remote + 1 ms local must charge exactly 1 ms sys (A5-MINOR-01 / B5-02 / C5-M3)"
            );
            assert_eq!(
                c2.cpu_user_ns, 1_000_000,
                "mixed (1 user, 1 sys) across 1 ms remote + 1 ms local must charge exactly 1 ms user (A5-MINOR-01 / B5-02 / C5-M3)"
            );

            // B5-M04 + C6-M6: `sys_ticks_u64` and `ThreadGroup` exited/children
            // accumulators MUST NOT saturate at `u32::MAX` (49.71 days)!
            proc.cpu_time = (u32::MAX as u64) + 10;
            proc.reset_sys_ticks();
            proc.add_sys_ticks(u32::MAX as u64);
            reconcile_ticks_for_credited_with_samples(&mut proc, 5, 0, 5, false);
            assert_eq!(proc.sys_ticks_u64(), (u32::MAX as u64) + 5);
            assert_eq!(proc.sys_ticks, u32::MAX);
            assert_eq!(
                proc.user_ticks(),
                5,
                "64-bit sys_ticks_u64 must keep user_ticks exact past u32::MAX (B5-M04)"
            );
            proc.thread_group
                .record_exited_member_ticks((u32::MAX as u64) + 3, (u32::MAX as u64) + 5);
            assert_eq!(
                proc.thread_group.exited_member_ticks(),
                ((u32::MAX as u64) + 3, (u32::MAX as u64) + 5),
                "ThreadGroup exited_member_ticks must preserve 64-bit precision past u32::MAX (C6-M6)"
            );
            proc.thread_group.accumulate_reaped_child_rusage(
                (u32::MAX as u64) + 7,
                (u32::MAX as u64) + 9,
                0,
            );
            let (cu64, cs64, _) = proc.thread_group.children_rusage();
            assert_eq!(
                (cu64, cs64),
                ((u32::MAX as u64) + 7, (u32::MAX as u64) + 9),
                "ThreadGroup children_rusage must preserve 64-bit precision past u32::MAX (C6-M6)"
            );

            // A6-MINOR-02 / B6-02: `disarm_task_exec_on_switch_out` MUST finalize
            // remaining `cpu_quota_unclassified_debt_ns` and `cpu_usage_unclassified_debt_ns`
            // so a subsequent retry never re-creates `remote_unclassified_ns` for a future dispatch!
            proc.exec_ext_mut().reset();
            proc.cpu_quota_debt_cgid = child2.id();
            proc.cpu_quota_debt_ns = 800_000;
            proc.exec_ext_mut().cpu_quota_unclassified_debt_ns = 800_000;
            proc.exec_ext_mut().cpu_usage_debt_ns = 600_000;
            proc.exec_ext_mut().cpu_usage_unclassified_debt_ns = 600_000;
            disarm_task_exec_on_switch_out(&mut proc, 1);
            assert_eq!(proc.exec_ext().cpu_quota_unclassified_debt_ns, 0);
            assert_eq!(proc.exec_ext().cpu_usage_unclassified_debt_ns, 0);
            assert_eq!(proc.cpu_quota_debt_ns, 800_000);
            assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 600_000);

            // A6-MINOR-01 / B6-01 / C6-M5: Cross-migration peeked-sample deduplication:
            // Source had 1 ms classified via 1 peeked sys sample (`mode_peeked_sys_samples = 1`).
            // Subsequent owner drain in destination with `(1 user, 1 sys)` and 1 ms delta
            // MUST give PCB (1 user, 1 sys) and destination cgroup (1 ms user, 0 ms sys)!
            proc.exec_ext_mut().reset();
            proc.cpu_quota_debt_ns = 0;
            proc.cpu_time = 1;
            proc.reset_sys_ticks();
            proc.remote_unclassified_ticks = 1;
            proc.pending_sys_samples = 0;
            proc.cgroup_id = child2.id();
            proc.exec_ext_mut().mode_peeked_sys_samples = 1;
            let c2_before = child2.get_stats();
            let _ = charge_task_exec_budgets_with_samples_and_rt(
                &mut proc, 1, 40_000_000, 40_000_000, 1_000_000, TICK_NS, 1, 1,
            );
            if has_pending_cgroup_debt(&proc) {
                let _ = drain_cgroup_debt_bounded(&mut proc, 40_000_000);
            }
            let c2_after = child2.get_stats();
            assert_eq!(proc.sys_ticks_u64(), 1);
            assert_eq!(proc.user_ticks(), 1);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 0);
            assert_eq!(
                c2_after.cpu_system_ns - c2_before.cpu_system_ns,
                0,
                "already-peeked sys sample must not be reused in destination cgroup (A6-MINOR-01 / B6-01 / C6-M5)"
            );
            assert_eq!(
                c2_after.cpu_user_ns - c2_before.cpu_user_ns,
                1_000_000,
                "destination must receive 1 ms user time (A6-MINOR-01 / B6-01 / C6-M5)"
            );

            // A6-MINOR-03: Parked deferred-sample drain reconciles BOTH task ticks
            // AND `remote_unclassified_ns` without charging extra physical execution!
            // Seed the matching unclassified `cpu_time_ns` already landed by the
            // prior remote settlement so `user + sys <= total` holds (B8-M03).
            cgroup::wait_for_registry_quiesce_for_test();
            assert!(cgroup::try_charge_cgroup_usage_only_unclassified(
                child2.id(),
                1_000_000
            ));
            proc.exec_ext_mut().reset();
            proc.cpu_time = 1;
            proc.reset_sys_ticks();
            proc.remote_unclassified_ticks = 1;
            proc.exec_ext_mut().remote_unclassified_cgid = child2.id();
            proc.exec_ext_mut().remote_unclassified_ns = 1_000_000;
            let c2_park_before = child2.get_stats();
            reconcile_parked_deferred_samples(&mut proc, 1, TICK_NS, 0, 1);
            if has_pending_cgroup_debt(&proc) {
                cgroup::wait_for_registry_quiesce_for_test();
                let _ = drain_cgroup_debt_bounded(&mut proc, 41_000_000);
            }
            if has_pending_cgroup_debt(&proc) {
                let debts = crate::process::take_cgroup_debts_locked(&mut proc);
                crate::process::flush_cgroup_debt_snapshot(debts, 41_000_000);
            }
            let c2_park_after = child2.get_stats();
            assert_eq!(proc.sys_ticks_u64(), 1);
            assert_eq!(proc.exec_ext().remote_unclassified_ns, 0);
            assert_eq!(c2_park_after.cpu_time_ns, c2_park_before.cpu_time_ns);
            assert_eq!(
                c2_park_after.cpu_system_ns - c2_park_before.cpu_system_ns,
                1_000_000,
                "parked deferred-sample drain must reconcile remote cgroup mode split (A6-MINOR-03)"
            );
            assert!(
                (c2_park_after.cpu_user_ns as u128) + (c2_park_after.cpu_system_ns as u128)
                    <= (c2_park_after.cpu_time_ns as u128)
            );
        }
    }

    #[test]
    fn mixed_usage_and_quota_debt_preserves_recovery_tracking_under_fault_injection() {
        use crate::cgroup::CpuQuotaStatus;
        use crate::process::{Process, ProcessNameSnapshot};

        let pcb = Process::try_new_pcb(
            910_144,
            0,
            ProcessNameSnapshot::from_parts("mixed_debt", ""),
            120,
        )
        .expect("mixed debt pcb");
        let mut proc = pcb.lock();
        proc.cgroup_id = 7;
        proc.cpu_quota_debt_cgid = 7;
        proc.cpu_quota_debt_ns = 100_000;
        {
            let ext = proc.exec_ext_mut();
            ext.cpu_usage_debt_ns = 400_000;
            ext.cpu_usage_sys_debt_ns = 150_000;
            ext.cpu_quota_sys_debt_ns = 30_000;
        }

        // Case 1: usage-only fails (contended), quota succeeds (Allowed) ->
        // MUST report UsageContentionDeferred and MigrationDebtState::has_deferred_debt == true!
        let mig = settle_or_capture_migration_debt_with_ops(
            &mut proc,
            10_000_000,
            |_cg, _u, _us| false,
            |_cg, d, ds, _now| {
                assert_eq!(d, 100_000);
                assert_eq!(ds, 30_000);
                CpuQuotaStatus::Allowed
            },
        );
        assert_eq!(proc.cpu_quota_debt_ns, 0);
        assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 400_000);
        assert!(has_pending_cgroup_debt(&proc));
        assert!(
            mig.has_deferred_debt,
            "outstanding usage-only debt must preserve migration recovery tracking (A3-MINOR-03 / B3-04 / C-M1)"
        );
        assert_eq!(mig.throttle_until, None);

        // Case 2: usage-only fails (contended), quota throttles (Throttled(50 ms)) ->
        // MUST preserve BOTH throttle_until == Some(50 ms) AND has_deferred_debt == true!
        proc.cpu_quota_debt_ns = 200_000;
        let mig2 = settle_or_capture_migration_debt_with_ops(
            &mut proc,
            10_000_000,
            |_cg, _u, _us| false,
            |_cg, _d, _ds, _now| CpuQuotaStatus::Throttled(50_000_000),
        );
        assert_eq!(proc.cpu_quota_debt_ns, 0);
        assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 400_000);
        assert!(has_pending_cgroup_debt(&proc));
        assert!(mig2.has_deferred_debt);
        assert_eq!(mig2.throttle_until, Some(50_000_000));

        // Case 3: subsequent usage-only retry succeeds -> clears debt cleanly with exact mode split.
        let mut saw_usage = (0u64, 0u64);
        let mig3 = settle_or_capture_migration_debt_with_ops(
            &mut proc,
            10_000_000,
            |_cg, u, us| {
                saw_usage = (u, us);
                true
            },
            |_cg, _d, _ds, _now| panic!("quota must not be called when quota_debt == 0"),
        );
        assert_eq!(saw_usage, (400_000, 150_000));
        assert!(!has_pending_cgroup_debt(&proc));
        assert!(!mig3.has_deferred_debt);
        drop(proc);

        // Case 4 (C4-m3): Directly exercise `DebtSlotOutcome::ThrottledWithUsageDebt`
        // inside `drain_deferred_cgroup_debt_with_borrow_and_ops`!
        const TRACKER_CPU: usize = 6;
        let _throttle_guard = crate::cgroup::THROTTLE_TEST_LOCK.lock();
        reset_deferred_cgroup_debt_for_test();
        crate::cgroup::reset_throttle_trackers_for_test();
        {
            let mut p = pcb.lock();
            p.cgroup_id = 7;
            p.cpu_quota_debt_cgid = 7;
            p.cpu_quota_debt_ns = 250_000;
            p.exec_ext_mut().cpu_quota_sys_debt_ns = 50_000;
            p.exec_ext_mut().cpu_usage_debt_ns = 350_000;
            p.exec_ext_mut().cpu_usage_sys_debt_ns = 100_000;
        }
        record_deferred_cgroup_debt(TRACKER_CPU, 910_144);
        assert!(deferred_cgroup_debt_has_pending_for_test(TRACKER_CPU));

        let mut quota_calls = 0usize;
        let out1 = drain_deferred_cgroup_debt_with_borrow_and_ops(
            TRACKER_CPU,
            10_000_000,
            1_000_000,
            |pid, f| Some((pid == 910_144).then(|| f(&pcb))),
            |_cg, _u, _us| false, // usage-only contends!
            |_cg, d, ds, _now| {
                quota_calls += 1;
                assert_eq!((d, ds), (250_000, 50_000));
                CpuQuotaStatus::Throttled(75_000_000)
            },
        );
        assert_eq!(out1.drained_pids, 1);
        assert_eq!(quota_calls, 1);
        // First drain MUST note throttle expiry AND re-record PID in tracker (`ThrottledWithUsageDebt`)!
        assert_eq!(
            crate::cgroup::earliest_throttle_expiry_ns(TRACKER_CPU),
            Some(75_000_000)
        );
        assert!(
            deferred_cgroup_debt_has_pending_for_test(TRACKER_CPU),
            "ThrottledWithUsageDebt must keep PID recorded in DEFERRED_CGROUP_DEBT tracker (C4-m3)"
        );
        assert_eq!(pcb.lock().cpu_quota_debt_ns, 0);
        assert_eq!(pcb.lock().exec_ext().cpu_usage_debt_ns, 350_000);

        // Second drain: usage-only succeeds -> clears tracker WITHOUT calling quota again!
        let mut usage_calls = 0usize;
        let out2 = drain_deferred_cgroup_debt_with_borrow_and_ops(
            TRACKER_CPU,
            11_000_000,
            1_000_000,
            |pid, f| Some((pid == 910_144).then(|| f(&pcb))),
            |_cg, u, us| {
                usage_calls += 1;
                assert_eq!((u, us), (350_000, 100_000));
                true
            },
            |_cg, _d, _ds, _now| panic!("quota must never be re-charged on second drain"),
        );
        assert_eq!(out2.drained_pids, 1);
        assert_eq!(usage_calls, 1);
        assert_eq!(quota_calls, 1);
        assert!(!deferred_cgroup_debt_has_pending_for_test(TRACKER_CPU));
        assert!(!has_pending_cgroup_debt(&pcb.lock()));

        // Case 5 (A5-MINOR-02 / B5-01 / C5-M2): Unclassified remote quota debt
        // transitioning through `UsageContentionDeferred` and subsequent
        // `retry_cgroup_exec_debt_with_ops_full` BEFORE owner samples arrive
        // MUST preserve unclassified status in `remote_unclassified_ns` (never
        // prematurely attributing it to `cpu_user_ns`)!
        {
            let mut p = pcb.lock();
            p.cgroup_id = 7;
            p.cpu_quota_debt_cgid = 7;
            p.cpu_quota_debt_ns = 2_000_000;
            p.exec_ext_mut().reset();
            p.exec_ext_mut().cpu_quota_unclassified_debt_ns = 2_000_000;
            // First retry hits UsageContentionDeferred -> moves into cpu_usage_unclassified_debt_ns!
            let st1 = retry_cgroup_exec_debt_with_ops_full(
                &mut p,
                12_000_000,
                |_cg, _u, _us| panic!("must not call classified usage-only"),
                |_cg, _u| true,
                |_cg, _d, _ds, _now| panic!("must not call classified quota"),
                |_cg, d, _now| {
                    assert_eq!(d, 2_000_000);
                    CpuQuotaStatus::UsageContentionDeferred
                },
            );
            assert!(matches!(st1, CpuQuotaStatus::UsageContentionDeferred));
            assert_eq!(p.exec_ext().cpu_usage_debt_ns, 2_000_000);
            assert_eq!(p.exec_ext().cpu_usage_unclassified_debt_ns, 2_000_000);
            assert_eq!(p.exec_ext().cpu_usage_sys_debt_ns, 0);
            // Second retry repays usage-only unclassified -> transfers to remote_unclassified_ns!
            let mut saw_unclass_usage = 0u64;
            let st2 = retry_cgroup_exec_debt_with_ops_full(
                &mut p,
                13_000_000,
                |_cg, _u, _us| panic!("must not call classified usage-only for unclassified debt"),
                |_cg, u| {
                    saw_unclass_usage = u;
                    true
                },
                |_cg, _d, _ds, _now| panic!("no quota debt remains"),
                |_cg, _d, _now| panic!("no quota debt remains"),
            );
            assert!(matches!(st2, CpuQuotaStatus::Allowed));
            assert_eq!(saw_unclass_usage, 2_000_000);
            assert_eq!(p.exec_ext().cpu_usage_debt_ns, 0);
            assert_eq!(p.exec_ext().cpu_usage_unclassified_debt_ns, 0);
            assert_eq!(p.exec_ext().remote_unclassified_cgid, 7);
            assert_eq!(p.exec_ext().remote_unclassified_ns, 2_000_000);

            // Case 6 (C5-m1 / C6-m1): Mode-only debt with zero quota/usage debt
            // tested via injected `try_mode_split` (ZERO mutation of shared root
            // cgroup stats!): exercises failed mode retry -> `has_deferred_debt == true`
            // + destination tracker publication -> successful subsequent retry!
            p.exec_ext_mut().reset();
            p.cpu_quota_debt_ns = 0;
            p.exec_ext_mut().mode_debt_cgid = 7;
            p.exec_ext_mut().mode_debt_user_ns = 123_000;
            p.exec_ext_mut().mode_debt_sys_ns = 45_000;
            assert!(has_pending_cgroup_debt(&p));
            let mig_mode_fail = settle_or_capture_migration_debt_with_ops_and_mode(
                &mut p,
                14_000_000,
                |_cg, _u, _us| panic!("no usage debt"),
                |_cg, _d, _ds, _now| panic!("no quota debt"),
                |_cg, _u, _s| false,
            );
            assert!(
                mig_mode_fail.has_deferred_debt,
                "contended mode-only migration retry must report has_deferred_debt == true (C6-m1)"
            );
            assert_eq!(p.exec_ext().mode_debt_user_ns, 123_000);
            assert_eq!(p.exec_ext().mode_debt_sys_ns, 45_000);
            publish_migrated_debt_tracking(
                TRACKER_CPU,
                p.pid,
                mig_mode_fail,
                14_000_000,
                1_000_000,
            );
            assert!(deferred_cgroup_debt_has_pending_for_test(TRACKER_CPU));

            let mut saw_mode = (0u64, 0u64, 0u64);
            let mig_mode_ok = settle_or_capture_migration_debt_with_ops_and_mode(
                &mut p,
                15_000_000,
                |_cg, _u, _us| panic!("no usage debt"),
                |_cg, _d, _ds, _now| panic!("no quota debt"),
                |cg, u, s| {
                    saw_mode = (cg, u, s);
                    true
                },
            );
            assert_eq!(saw_mode, (7, 123_000, 45_000));
            assert!(!mig_mode_ok.has_deferred_debt);
            assert!(!has_pending_cgroup_debt(&p));
            assert_eq!(p.exec_ext().mode_debt_user_ns, 0);
            assert_eq!(p.exec_ext().mode_debt_sys_ns, 0);
        }

        reset_deferred_cgroup_debt_for_test();
        crate::cgroup::reset_throttle_trackers_for_test();
    }

    #[test]
    fn production_exit_accounting_settles_active_delta_and_flushes_both_debt_types_once() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{
            current_pid, finalize_process_exit_exec_locked_at, flush_cgroup_debt_snapshot,
            force_init_current_pid, set_current_pid, Process, ProcessNameSnapshot,
        };

        struct CurrentPidRestore(Option<usize>);
        impl Drop for CurrentPidRestore {
            fn drop(&mut self) {
                set_current_pid(self.0);
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        force_init_current_pid();
        let _pid_guard = CurrentPidRestore(current_pid());
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("exit acct cg");
        cg.set_limit(CgroupLimits {
            cpu_max: Some((5_000, 100_000)),
            ..Default::default()
        })
        .expect("set exit quota");

        let pcb = Process::try_new_pcb(
            910_145,
            0,
            ProcessNameSnapshot::from_parts("exit_acct", ""),
            120,
        )
        .expect("exit acct pcb");
        set_current_pid(Some(910_145));

        let debts = {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            proc.state = crate::process::ProcessState::Running;
            proc.on_cpu.store(true, AtomicOrdering::Release);
            proc.cpu_quota_debt_cgid = cg.id();
            proc.cpu_quota_debt_ns = 1_000_000;
            {
                let ext = proc.exec_ext_mut();
                ext.cpu_quota_sys_debt_ns = 400_000;
                ext.cpu_usage_debt_ns = 2_000_000;
                ext.cpu_usage_sys_debt_ns = 1_500_000;
            }
            proc.eevdf.arm_exec(10_000_000);
            proc.teardown_claimed.store(true, AtomicOrdering::Release);
            // Real production exit accounting sequence (C-M5): settles 500 us
            // active execution, transitions to Zombie (disarming exec clock),
            // and atomically extracts remaining debts!
            let d = finalize_process_exit_exec_locked_at(&mut proc, 0, 0, 10_500_000, 10_000_000);
            assert_eq!(proc.state, crate::process::ProcessState::Zombie);
            assert!(!proc.eevdf.is_exec_active());
            assert_eq!(proc.cpu_quota_debt_ns, 0);
            assert_eq!(proc.exec_ext().cpu_usage_debt_ns, 0);
            // A subsequent settlement attempt on the disarmed Zombie MUST add 0 ns!
            assert!(settle_current_exec_locked(
                &mut proc,
                0,
                12_000_000,
                12_000_000,
                TICK_NS,
                ExecDisarmMode::Disarm,
            )
            .is_none());
            d
        };
        flush_cgroup_debt_snapshot(debts, 10_000_000);

        let stats = cg.get_stats();
        assert_eq!(
            stats.cpu_time_ns, 3_500_000,
            "exit must account 2 ms usage debt + 1 ms quota debt + 0.5 ms active delta exactly once"
        );
        assert_eq!(stats.cpu_system_ns, 1_900_000);
        assert_eq!(stats.cpu_user_ns, 1_600_000);

        // Verify direct mode-attributed accounting on 5 ms kernel + 2 ms user (B-M3-02).
        let cg_mode = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("mode split cg");
        let pcb2 = Process::try_new_pcb(
            910_146,
            0,
            ProcessNameSnapshot::from_parts("mode_split", ""),
            120,
        )
        .expect("mode split pcb");
        {
            let mut proc2 = pcb2.lock();
            proc2.cgroup_id = cg_mode.id();
            let _ = charge_task_exec_budgets_with_samples_and_rt(
                &mut proc2, 0, 20_000_000, 20_000_000, 5_000_000, TICK_NS, 0, 5,
            );
            let _ = charge_task_exec_budgets_with_samples_and_rt(
                &mut proc2, 0, 22_000_000, 22_000_000, 2_000_000, TICK_NS, 2, 0,
            );
            if has_pending_cgroup_debt(&proc2) {
                let _ = drain_cgroup_debt_bounded(&mut proc2, 22_000_000);
            }
        }
        let mstats = cg_mode.get_stats();
        assert_eq!(mstats.cpu_time_ns, 7_000_000);
        assert_eq!(mstats.cpu_system_ns, 5_000_000);
        assert_eq!(mstats.cpu_user_ns, 2_000_000);

        let _ = cgroup::delete_cgroup(cg_mode.id());
        let _ = cgroup::delete_cgroup(cg.id());
    }

    #[test]
    fn weight_publication_pause_large_subtree_cbs_rebase_exit_ticks_and_slice_graduation() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};
        use alloc::vec::Vec;

        struct MultiCgCleanup {
            pids: Vec<usize>,
            cgs: Vec<u64>,
        }
        impl Drop for MultiCgCleanup {
            fn drop(&mut self) {
                for &pid in &self.pids {
                    let removed = {
                        let mut table = PROCESS_TABLE.lock();
                        if pid < table.len() {
                            table[pid].take()
                        } else {
                            None
                        }
                    };
                    if let Some(pcb) = &removed {
                        let cid = pcb.lock().cgroup_id;
                        if let Some(cg) = cgroup::lookup_cgroup(cid) {
                            let _ = cg.detach_task(pid as u64);
                        }
                    }
                    drop(removed);
                }
                for &cid in self.cgs.iter().rev() {
                    let _ = cgroup::delete_cgroup(cid);
                }
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        cgroup::init();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        let mut cleanup = MultiCgCleanup {
            pids: Vec::new(),
            cgs: Vec::new(),
        };

        // 1. A7-MAJOR-01 / B7-01 / C7-M1: Writer pauses after reserving
        // `CGROUP_WEIGHT_PUBLISHING_GEN` and updating `cpu_weight_atomic`,
        // BEFORE Phase 1 records transitions and advances `CGROUP_WEIGHT_COMMITTED_GEN`.
        // Both placed and unplaced owner accounting + `refresh_eevdf_weight()`
        // during the pause MUST preserve old weight and MUST NOT advance `weight_gen`!
        let cg_pause_parent =
            cgroup::create_cgroup(0, CgroupControllers::CPU).expect("pause parent");
        cleanup.cgs.push(cg_pause_parent.id());
        let cg_pause_leaf = cgroup::create_cgroup(cg_pause_parent.id(), CgroupControllers::CPU)
            .expect("pause leaf");
        cleanup.cgs.push(cg_pause_leaf.id());

        let scale_init =
            cgroup::effective_cpu_weight_scale_blocking(cg_pause_leaf.id()).expect("init scale");
        let gen_init = cgroup::cpu_weight_generation();
        let pcb_placed = Process::try_new_pcb(
            910_401,
            0,
            ProcessNameSnapshot::from_parts("pause_pl", ""),
            120,
        )
        .expect("placed pcb");
        let pcb_unplaced = Process::try_new_pcb(
            910_402,
            0,
            ProcessNameSnapshot::from_parts("pause_unpl", ""),
            120,
        )
        .expect("unplaced pcb");
        {
            let mut p = pcb_placed.lock();
            p.cgroup_id = cg_pause_leaf.id();
            p.nice = 0;
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(scale_init, gen_init);
            p.eevdf.place(10_000_000, false);
        }
        {
            let mut p = pcb_unplaced.lock();
            p.cgroup_id = cg_pause_leaf.id();
            p.nice = 0;
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(scale_init, gen_init);
            p.eevdf.needs_vruntime_place = true;
        }

        let reserved_pub_gen = core::cell::Cell::new(0u64);
        cg_pause_parent
            .set_limit_with_clock_and_hook(
                CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (10_400_000, 10_000_000),
                || {
                    // Capture exact pre-commit & reserved publishing generations
                    // under `CPU_WEIGHT_PUBLISH_LOCK` so unrelated parallel
                    // cgroup deletions before `set_limit` cannot race our
                    // generation assertion (C8-M1).
                    let pre_commit_gen = cgroup::cpu_weight_generation();
                    let pub_gen = cgroup::cpu_weight_publishing_generation();
                    reserved_pub_gen.set(pub_gen);
                    assert_eq!(pub_gen, pre_commit_gen + 1);
                    // Placed owner accounting during the pause MUST stay at old
                    // weight (1024) and MUST NOT advance `weight_gen` to `pub_gen`!
                    {
                        let mut p = pcb_placed.lock();
                        let vr0 = p.eevdf.vruntime;
                        p.refresh_eevdf_weight();
                        assert_eq!(p.eevdf.weight, NICE_0_LOAD);
                        assert!(p.exec_ext().weight_gen <= pre_commit_gen);
                        assert!(p.exec_ext().weight_gen < pub_gen);
                        let _ = account_fair_slice_update_at(&mut p, 200_000, 10_200_000, TICK_NS);
                        assert_eq!(p.eevdf.vruntime, vr0 + 200_000);
                        assert_eq!(p.eevdf.weight, NICE_0_LOAD);
                        assert!(p.exec_ext().weight_gen <= pre_commit_gen);
                        assert!(p.exec_ext().weight_gen < pub_gen);
                    }
                    // Unplaced owner accounting during the pause MUST stay at old
                    // weight (1024) and MUST NOT advance `weight_gen` to `pub_gen`!
                    {
                        let mut p = pcb_unplaced.lock();
                        p.refresh_eevdf_weight();
                        assert_eq!(p.eevdf.weight, NICE_0_LOAD);
                        assert!(p.exec_ext().weight_gen <= pre_commit_gen);
                        assert!(p.exec_ext().weight_gen < pub_gen);
                        record_unplaced_fair_exec_at(&mut p, 200_000, 10_200_000);
                        assert_eq!(p.exec_ext().unplaced_fair_vruntime_ns, 200_000);
                        assert_eq!(p.eevdf.weight, NICE_0_LOAD);
                        assert!(p.exec_ext().weight_gen <= pre_commit_gen);
                        assert!(p.exec_ext().weight_gen < pub_gen);
                    }
                },
            )
            .expect("publish paused weight 200");

        // After commit, both PCBs split [10.2, 10.8] cleanly at 10.4 ms:
        // 200 us @ w=1024 (200_000) + 400 us @ w=2048 (200_000) = 400_000 ns!
        let pub_gen = reserved_pub_gen.get();
        assert!(pub_gen > gen_init);
        {
            let mut p = pcb_placed.lock();
            let vr_mid = p.eevdf.vruntime;
            let _ = account_fair_slice_update_at(&mut p, 600_000, 10_800_000, TICK_NS);
            assert_eq!(p.eevdf.vruntime, vr_mid + 400_000);
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 200));
            assert!(p.exec_ext().weight_gen >= pub_gen);
        }
        {
            let mut p = pcb_unplaced.lock();
            let v0 = p.exec_ext().unplaced_fair_vruntime_ns;
            record_unplaced_fair_exec_at(&mut p, 600_000, 10_800_000);
            assert_eq!(p.exec_ext().unplaced_fair_vruntime_ns, v0 + 400_000);
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 200));
            assert!(p.exec_ext().weight_gen >= pub_gen);
        }

        // 2. A7-MAJOR-02 / B7-02 / C7-M2: Hierarchical parent weight update
        // spanning 70 (> 64) descendant cgroups MUST retain the FIRST leaf's
        // transition with ZERO same-generation eviction!
        let cg_big_parent = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("big parent");
        cleanup.cgs.push(cg_big_parent.id());
        let mut leaves = Vec::with_capacity(70);
        for _ in 0..70 {
            let leaf = cgroup::create_cgroup(cg_big_parent.id(), CgroupControllers::CPU)
                .expect("descendant leaf");
            cleanup.cgs.push(leaf.id());
            leaves.push(leaf);
        }
        let first_leaf_id = leaves[0].id();
        let gen_before_big = cgroup::cpu_weight_generation();
        let scale_before_big =
            cgroup::effective_cpu_weight_scale_blocking(first_leaf_id).expect("first leaf scale");
        let pcb_first = Process::try_new_pcb(
            910_403,
            0,
            ProcessNameSnapshot::from_parts("big_leaf0", ""),
            120,
        )
        .expect("first leaf pcb");
        {
            let mut p = pcb_first.lock();
            p.cgroup_id = first_leaf_id;
            p.nice = 0;
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(scale_before_big, gen_before_big);
            p.eevdf.place(20_000_000, false);
        }
        cg_big_parent
            .set_limit_with_clock(
                CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (30_400_000, 30_000_000),
            )
            .expect("publish 70-leaf parent weight 200");
        let gen_after_big = cgroup::cpu_weight_generation();
        let mut tr_buf = [cgroup::WeightTransition::default(); 8];
        let (tr_n, tr_complete) = cgroup::collect_weight_transitions_after(
            first_leaf_id,
            gen_before_big,
            gen_after_big,
            &mut tr_buf,
        );
        assert_eq!(
            (tr_n, tr_complete),
            (1, true),
            "first of 70 affected descendants must not be evicted from transition history (A7-MAJOR-02 / B7-02 / C7-M2)"
        );
        assert_eq!(tr_buf[0].pub_mono_ns, 30_400_000);
        assert_eq!(tr_buf[0].new_scale, 200);
        {
            let mut p = pcb_first.lock();
            let _ = account_fair_slice_update_at(&mut p, 800_000, 30_800_000, TICK_NS);
            assert_eq!(
                p.eevdf.vruntime,
                20_000_000 + 600_000,
                "first leaf of 70-cgroup subtree must split exact 400us@1024 + 400us@2048 = 600_000 ns"
            );
        }

        // 3. A7-MAJOR-05: Live CBS deadline parameter change rebases
        // `abs_deadline_ns` against `period_start_ns = abs_deadline_ns - old_deadline_ns`
        // so lengthening `deadline` from 2 ms to 10 ms inside a 10 ms period does
        // NOT cause immediate replenishment when remaining 1 ms expires at t=2 ms!
        {
            let mut dl = DeadlineEntity::default();
            dl.init_cbs(0, 2_000_000, 2_000_000);
            assert!(!dl.account_exec(1_000_000, 1_000_000, 2_000_000, 2_000_000, 10_000_000));
            assert_eq!(dl.remaining_runtime_ns, 1_000_000);
            assert_eq!(dl.abs_deadline_ns, 2_000_000);
            // Parameter change at t=1 ms: (2ms, 2ms, 10ms) -> (2ms, 10ms, 10ms).
            dl.update_cbs_params(1_000_000, 2_000_000, 2_000_000, 10_000_000);
            assert_eq!(dl.abs_deadline_ns, 10_000_000);
            assert_eq!(dl.remaining_runtime_ns, 1_000_000);
            // Consume remaining 1 ms at t=2 ms -> MUST throttle until 10 ms!
            assert!(dl.account_exec(1_000_000, 2_000_000, 2_000_000, 10_000_000, 10_000_000));
            assert!(
                dl.throttled,
                "CBS deadline lengthening must throttle until end of existing 10 ms period (A7-MAJOR-05)"
            );
            assert_eq!(dl.replenish_ns, 10_000_000);
            assert_eq!(dl.abs_deadline_ns, 20_000_000);
        }

        // 4. B7-04 / A7-MINOR-01: Non-last thread exit with 1 remotely credited
        // unclassified whole tick resolves it via `finalize_remote_unclassified_for_exit_locked`
        // BEFORE `record_acct_member_ticks`, preserving `user_ticks == 1` in `ThreadGroup`!
        {
            let cg_exit = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("exit cg");
            cleanup.cgs.push(cg_exit.id());
            let pcb_exit = Process::try_new_pcb(
                910_404,
                0,
                ProcessNameSnapshot::from_parts("nonlast_exit", ""),
                120,
            )
            .expect("exit pcb");
            let mut p = pcb_exit.lock();
            p.cgroup_id = cg_exit.id();
            p.last_cpu = 1;
            p.on_cpu.store(true, AtomicOrdering::Release);
            p.eevdf.arm_exec(40_000_000);
            assert_eq!(
                settle_remote_exec_locked(&mut p, 41_000_000, 41_000_000, TICK_NS, false),
                Some(1)
            );
            assert_eq!(p.cpu_time, 1);
            assert_eq!(p.remote_unclassified_ticks, 1);
            assert_eq!(p.user_ticks(), 0);
            // Exit pre-leave sequence: settle KeepArmed -> finalize_remote_unclassified_for_exit_locked -> record_acct_member_ticks!
            let _ = settle_current_exec_locked_with_samples(
                &mut p,
                1,
                41_000_000,
                41_000_000,
                TICK_NS,
                0,
                0,
                ExecDisarmMode::KeepArmed,
            );
            finalize_remote_unclassified_for_exit_locked(&mut p, 1, TICK_NS);
            assert_eq!(p.remote_unclassified_ticks, 0);
            assert_eq!(p.user_ticks(), 1);
            assert!(
                p.eevdf.is_exec_active(),
                "finalize_remote_unclassified_for_exit_locked must keep exec clock armed for last-live cleanup"
            );
            p.thread_group
                .record_acct_member_ticks(p.user_ticks(), p.sys_ticks_u64());
            assert_eq!(p.thread_group.acct_ticks(), (1, 0));
            disarm_task_exec_on_switch_out(&mut p, 1);
        }

        // 5. A7-MINOR-02: Fractional 600 us local sys (`pending_sys_samples = 1`)
        // followed by 400 us remote unsampled MUST match local cgroup mode
        // attribution (`600 us` sys + `400 us` user, NOT `1000 us` sys + `0` user)
        // while still crediting `proc.sys_ticks == 1`!
        {
            let cg_frac = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("frac cg");
            cleanup.cgs.push(cg_frac.id());
            let pcb_frac = Process::try_new_pcb(
                910_405,
                0,
                ProcessNameSnapshot::from_parts("frac_remote", ""),
                120,
            )
            .expect("frac pcb");
            {
                let mut p = pcb_frac.lock();
                p.cgroup_id = cg_frac.id();
                p.last_cpu = 1;
                p.on_cpu.store(true, AtomicOrdering::Release);
                p.eevdf.arm_exec(50_000_000);
                let _ = charge_task_exec_budgets_with_samples_and_rt(
                    &mut p, 1, 50_000_000, 50_600_000, 600_000, TICK_NS, 0, 1,
                );
                assert_eq!(p.pending_sys_samples, 1);
                p.eevdf.arm_exec(50_600_000);
                assert_eq!(
                    settle_remote_exec_locked(&mut p, 51_000_000, 51_000_000, TICK_NS, false),
                    Some(1)
                );
                assert_eq!(p.cpu_time, 1);
                assert_eq!(p.sys_ticks_u64(), 1);
                assert_eq!(p.pending_sys_samples, 0);
                // Owner switch-out with 0 fresh sys samples resolves the 400 us remote delta as user!
                disarm_task_exec_on_switch_out(&mut p, 1);
                // Drain any transient parallel registry-contention debt before
                // asserting final `cg_frac` stats (C8-m1).
                let debts = crate::process::take_cgroup_debts_locked(&mut p);
                drop(p);
                cgroup::wait_for_registry_quiesce_for_test();
                crate::process::flush_cgroup_debt_snapshot(debts, 51_000_000);
                assert!(
                    !has_pending_cgroup_debt(&pcb_frac.lock()),
                    "all deferred cgroup debt must be flushed before reading cg_frac stats (C8-m1)"
                );
            }
            let st = cg_frac.get_stats();
            assert_eq!(st.cpu_time_ns, 1_000_000);
            assert_eq!(
                st.cpu_system_ns, 600_000,
                "remote settlement must not reuse already-accounted fractional pending_sys_samples for cgroup mode (A7-MINOR-02)"
            );
            assert_eq!(st.cpu_user_ns, 400_000);
        }

        // 6. A7-MINOR-03: Short-burst (1 ms) slice expiring during BOTH a split
        // weight transition AND preweighted placement MUST graduate `slice_ns`
        // and `slice_remaining_ns` to full `DEFAULT_SLICE_NS` (4 ms)!
        {
            let cg_burst = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("burst cg");
            cleanup.cgs.push(cg_burst.id());
            let scale0 = cgroup::effective_cpu_weight_scale_blocking(cg_burst.id()).expect("s0");
            let gen0 = cgroup::cpu_weight_generation();
            let pcb_burst = Process::try_new_pcb(
                910_406,
                0,
                ProcessNameSnapshot::from_parts("burst_grad", ""),
                120,
            )
            .expect("burst pcb");
            {
                let mut p = pcb_burst.lock();
                p.cgroup_id = cg_burst.id();
                p.nice = 0;
                p.eevdf.short_burst = true;
                p.apply_eevdf_weight_scale(scale0, gen0);
                assert_eq!(p.eevdf.slice_ns, MIN_SLICE_NS);
                p.eevdf.place(60_000_000, false);
                assert_eq!(p.eevdf.slice_remaining_ns, MIN_SLICE_NS);
            }
            cg_burst
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (61_000_000, 61_000_000),
                )
                .expect("burst weight 200");
            {
                let mut p = pcb_burst.lock();
                assert!(account_fair_slice_update_at(
                    &mut p, 1_200_000, 61_200_000, TICK_NS
                ));
                assert!(!p.eevdf.short_burst);
                assert_eq!(
                    p.eevdf.slice_ns, DEFAULT_SLICE_NS,
                    "split-transition expiry must graduate slice_ns from 1 ms to 4 ms (A7-MINOR-03)"
                );
                assert_eq!(
                    p.eevdf.slice_remaining_ns,
                    DEFAULT_SLICE_NS - 200_000,
                    "post-expiry 200 us segment must deduct from graduated 4 ms slice"
                );
            }
            // Preweighted placement expiry graduation:
            {
                let mut p = pcb_burst.lock();
                p.eevdf.short_burst = true;
                p.refresh_eevdf_weight();
                assert_eq!(p.eevdf.slice_ns, MIN_SLICE_NS);
                p.eevdf.needs_vruntime_place = true;
                p.exec_ext_mut().unplaced_fair_exec_ns = MIN_SLICE_NS;
                p.exec_ext_mut().unplaced_fair_vruntime_ns = MIN_SLICE_NS;
                assert!(place_eevdf_and_apply_unplaced(
                    &mut p, 70_000_000, false, TICK_NS
                ));
                assert!(!p.eevdf.short_burst);
                assert_eq!(
                    p.eevdf.slice_ns, DEFAULT_SLICE_NS,
                    "preweighted placement expiry must graduate slice_ns to 4 ms (A7-MINOR-03)"
                );
                assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS);
            }
        }
    }

    #[test]
    fn commit_stage_buffering_unrelated_live_updates_pi_fallback_zero_rt_and_hierarchy_quota() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};
        use alloc::vec::Vec;

        struct CgCleanup(Vec<u64>);
        impl Drop for CgCleanup {
            fn drop(&mut self) {
                for &cid in self.0.iter().rev() {
                    let _ = cgroup::delete_cgroup(cid);
                }
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        cgroup::init();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        let mut cleanup = CgCleanup(Vec::new());

        // 1. A8-MAJOR-01 / B8-01 / C8-M3: Commit-stage hook AFTER `sample_clock()`
        // returns `pub_mono_ns = 10.4 ms` and BEFORE `WEIGHT_GEN_PUB_MONO` and
        // `CGROUP_WEIGHT_COMMITTED_GEN` publish.
        // Affected placed & unplaced tasks ticking [10.0, 10.6] MUST buffer
        // without mispricing at old weight and replay exact 400us@1024 + 200us@2048
        // = 500_000 ns once commit completes, while an UNRELATED cgroup accounts
        // immediately without buffering!
        let cg_a = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_a");
        cleanup.0.push(cg_a.id());
        let cg_b = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_b");
        cleanup.0.push(cg_b.id());
        let cg_c = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_c");
        cleanup.0.push(cg_c.id());
        cg_b.set_limit_with_clock(
            CgroupLimits {
                cpu_weight: Some(200),
                ..Default::default()
            },
            || (1_000_000, 1_000_000),
        )
        .expect("cg_b weight 200");
        cg_c.set_limit_with_clock(
            CgroupLimits {
                cpu_weight: Some(300),
                ..Default::default()
            },
            || (2_000_000, 2_000_000),
        )
        .expect("cg_c weight 300");

        let gen0 = cgroup::cpu_weight_generation();
        let pcb_a_placed = Process::try_new_pcb(
            910_501,
            0,
            ProcessNameSnapshot::from_parts("cs_pl", ""),
            120,
        )
        .expect("cs_pl");
        let pcb_a_unplaced = Process::try_new_pcb(
            910_502,
            0,
            ProcessNameSnapshot::from_parts("cs_unpl", ""),
            120,
        )
        .expect("cs_unpl");
        let pcb_b_unrel = Process::try_new_pcb(
            910_503,
            0,
            ProcessNameSnapshot::from_parts("cs_unrel", ""),
            120,
        )
        .expect("cs_unrel");
        let pcb_b_mig = Process::try_new_pcb(
            910_504,
            0,
            ProcessNameSnapshot::from_parts("cs_mig", ""),
            120,
        )
        .expect("cs_mig");
        let pcb_a_nice = Process::try_new_pcb(
            910_505,
            0,
            ProcessNameSnapshot::from_parts("cs_anice", ""),
            120,
        )
        .expect("cs_anice");

        {
            let mut p = pcb_a_placed.lock();
            p.cgroup_id = cg_a.id();
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(100, gen0);
            p.eevdf.place(10_000_000, false);
        }
        {
            let mut p = pcb_a_unplaced.lock();
            p.cgroup_id = cg_a.id();
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(100, gen0);
            p.eevdf.needs_vruntime_place = true;
        }
        {
            let mut p = pcb_b_unrel.lock();
            p.cgroup_id = cg_b.id();
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(200, gen0);
            p.eevdf.place(10_000_000, false);
        }
        {
            let mut p = pcb_b_mig.lock();
            p.cgroup_id = cg_b.id();
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(200, gen0);
            p.eevdf.place(10_000_000, false);
        }
        {
            let mut p = pcb_a_nice.lock();
            p.cgroup_id = cg_a.id();
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(100, gen0);
            p.eevdf.place(10_000_000, false);
        }

        cg_a.set_limit_with_clock_and_hooks(
            CgroupLimits {
                cpu_weight: Some(200),
                ..Default::default()
            },
            || (10_400_000, 10_000_000),
            || {
                // 2. A8-MAJOR-02 / B8-03 / C8-M2: During `cg_a`'s paused publication:
                // - Unrelated `cg_b` task changing nice to -5 MUST apply new nice
                //   with `cg_b`'s committed scale (200) immediately!
                {
                    let mut p = pcb_b_unrel.lock();
                    p.nice = -5;
                    p.refresh_eevdf_weight();
                    assert_eq!(
                        p.eevdf.weight,
                        effective_fair_weight(SCHED_OTHER, -5, 200),
                        "unrelated cgroup nice change must not stall behind paused publication (A8-MAJOR-02 / B8-03 / C8-M2)"
                    );
                }
                // - Unrelated task migrating `cg_b` -> `cg_c` via `set_cgroup_id`
                //   MUST install `cg_c`'s committed scale (300) immediately!
                {
                    let mut p = pcb_b_mig.lock();
                    p.set_cgroup_id(cg_c.id());
                    assert_eq!(
                        p.eevdf.weight,
                        effective_fair_weight(SCHED_OTHER, 0, 300),
                        "unrelated migration must install destination committed scale during paused publication (A8-MAJOR-02 / B8-03 / C8-M2)"
                    );
                }
                // - Task in publishing `cg_a` changing nice to -5 MUST apply new nice
                //   with `cg_a`'s PRE-publication committed scale (100), NOT uncommitted 200!
                {
                    let mut p = pcb_a_nice.lock();
                    p.nice = -5;
                    p.refresh_eevdf_weight();
                    assert_eq!(
                        p.eevdf.weight,
                        effective_fair_weight(SCHED_OTHER, -5, 100),
                        "publishing cgroup nice change must use pre-publication committed scale, never uncommitted weight"
                    );
                }
            },
            || {
                // Commit-stage window (AFTER `sample_clock()` returned 10.4 ms,
                // BEFORE `WEIGHT_GEN_PUB_MONO` and `CGROUP_WEIGHT_COMMITTED_GEN` publish):
                assert_ne!(cgroup::cpu_weight_commit_stage(), 0);
                // Placed & unplaced `cg_a` tasks crossing [10.0, 10.6] buffer!
                {
                    let mut p = pcb_a_placed.lock();
                    let vr0 = p.eevdf.vruntime;
                    assert!(!account_fair_slice_update_at(
                        &mut p, 600_000, 10_600_000, TICK_NS
                    ));
                    assert_eq!(
                        p.eevdf.vruntime, vr0,
                        "commit-stage affected placed task must buffer instead of mispricing at old weight (A8-MAJOR-01 / B8-01 / C8-M3)"
                    );
                    assert!(p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.exec_ext().pending_placed_commit_vdelta_ns, 500_000);
                    assert_eq!(p.exec_ext().pending_placed_abort_vdelta_ns, 600_000);
                }
                {
                    let mut p = pcb_a_unplaced.lock();
                    record_unplaced_fair_exec_at(&mut p, 600_000, 10_600_000);
                    assert_eq!(
                        p.exec_ext().unplaced_fair_vruntime_ns, 0,
                        "commit-stage affected unplaced task must buffer instead of mispricing at old weight (A8-MAJOR-01 / B8-01 / C8-M3)"
                    );
                    assert!(p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.exec_ext().pending_unplaced_phys_ns, 600_000);
                    assert_eq!(p.exec_ext().pending_unplaced_commit_vdelta_ns, 500_000);
                }
                // Unrelated `cg_b` task accounts IMMEDIATELY during `cg_a`'s commit stage!
                {
                    let mut p = pcb_b_unrel.lock();
                    let vr0 = p.eevdf.vruntime;
                    let w_b = p.eevdf.weight;
                    let _ = account_fair_slice_update_at(&mut p, 600_000, 10_600_000, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.eevdf.vruntime, vr0 + calc_delta_fair(600_000, w_b) as i64);
                }
            },
        )
        .expect("publish cg_a with commit-stage hooks");

        assert_eq!(cgroup::cpu_weight_commit_stage(), 0);
        // Replay buffered [10.0, 10.6] + next [10.6, 10.8] for both placed & unplaced:
        // 400us@1024 (400_000) + 400us@2048 (200_000) = 600_000 ns total!
        {
            let mut p = pcb_a_placed.lock();
            let _ = account_fair_slice_update_at(&mut p, 200_000, 10_800_000, TICK_NS);
            assert_eq!(p.exec_ext().unresolved_weight_len, 0);
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 600_000,
                "commit-stage buffered placed span must replay exact 400us@1024 + 400us@2048 (A8-MAJOR-01 / B8-01 / C8-M3)"
            );
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 200));
        }
        {
            let mut p = pcb_a_unplaced.lock();
            record_unplaced_fair_exec_at(&mut p, 200_000, 10_800_000);
            assert_eq!(p.exec_ext().unresolved_weight_len, 0);
            assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 800_000);
            assert_eq!(
                p.exec_ext().unplaced_fair_vruntime_ns,
                600_000,
                "commit-stage buffered unplaced span must replay exact 400us@1024 + 400us@2048 (A8-MAJOR-01 / B8-01 / C8-M3)"
            );
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 200));
        }

        // 3. A8-MAJOR-03 / B8-02: Running task with an unsettled committed weight
        // transition MUST NOT have `refresh_eevdf_weight()` overwrite its
        // `committed_cg_scale` / `weight_gen`, and pre-boundary accounting MUST
        // NOT prematurely acknowledge a future `G+1`!
        let cg_unsettled = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_unsettled");
        cleanup.0.push(cg_unsettled.id());
        let gen_u0 = cgroup::cpu_weight_generation();
        let pcb_u = Process::try_new_pcb(
            910_506,
            0,
            ProcessNameSnapshot::from_parts("unsettled", ""),
            120,
        )
        .expect("unsettled pcb");
        {
            let mut p = pcb_u.lock();
            p.cgroup_id = cg_unsettled.id();
            p.on_cpu.store(true, AtomicOrdering::Release);
            p.eevdf.short_burst = false;
            p.apply_eevdf_weight_scale(100, gen_u0);
            p.eevdf.place(20_000_000, false);
            p.eevdf.arm_exec(20_000_000);
        }
        cg_unsettled
            .set_limit_with_clock(
                CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (20_400_000, 20_000_000),
            )
            .expect("unsettled weight 200");
        {
            let mut p = pcb_u.lock();
            // Calling `refresh_eevdf_weight()` while running with unsettled transition
            // MUST preserve pre-transition committed scale (100) and `weight_gen`!
            p.refresh_eevdf_weight();
            assert_eq!(p.eevdf.weight, NICE_0_LOAD);
            assert_eq!(p.exec_ext().weight_gen, gen_u0);
            // Accounting [20.0, 20.2] strictly BEFORE `pub_mono_ns = 20.4` MUST
            // stay at old weight and MUST NOT acknowledge `G+1`!
            let _ = account_fair_slice_update_at(&mut p, 200_000, 20_200_000, TICK_NS);
            assert_eq!(p.eevdf.vruntime, 20_200_000);
            assert_eq!(p.eevdf.weight, NICE_0_LOAD);
            assert_eq!(p.exec_ext().weight_gen, gen_u0);
            // Accounting [20.2, 20.8] splits cleanly at 20.4: 200us@1024 + 400us@2048 = 400_000 ns!
            let _ = account_fair_slice_update_at(&mut p, 600_000, 20_800_000, TICK_NS);
            assert_eq!(p.eevdf.vruntime, 20_600_000);
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 200));
            assert!(p.exec_ext().weight_gen > gen_u0);
        }

        // 4. A8-MAJOR-04: Preserving active `exec_pi_fallback_until_ns` across
        // transient live throttle-mirror clear (e.g. reset_pending / sysctl) on
        // a PI-boosted Fair/Idle task!
        {
            let pcb_pi = Process::try_new_pcb(
                910_507,
                0,
                ProcessNameSnapshot::from_parts("pi_pres", ""),
                120,
            )
            .expect("pi_pres");
            let mut p = pcb_pi.lock();
            p.sched_policy = SCHED_OTHER;
            let _ = p
                .try_update_pi_boost_at(
                    (1, 0x1000),
                    Some(PiPriority::new(SchedClass::RealTime, 10)),
                    40_000_000,
                    40_000_000,
                )
                .expect("pi boost");
            p.on_cpu.store(true, AtomicOrdering::Release);
            p.eevdf.arm_exec(40_000_000);
            // Live CPU throttle mirror is cleared (`None`) within the SAME RT
            // configuration epoch (e.g. replenishment clear):
            reset_rt_bandwidth_for_test();
            assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
            {
                let ext = p.exec_ext_mut();
                ext.exec_pi_fallback_until_ns = 50_000_000;
                ext.exec_pi_fallback_rt_epoch = 0;
            }
            // `refresh_pi_fallback_exec_state` at 40 ms MUST preserve 50 ms!
            refresh_pi_fallback_exec_state(&mut p, 0, 40_000_000);
            assert_eq!(
                p.exec_ext().exec_pi_fallback_until_ns, 50_000_000,
                "active finite PI fallback deadline must survive live throttle-mirror clear (A8-MAJOR-04)"
            );
            // Even after base class changes SCHED_OTHER -> SCHED_IDLE with RT PI donation intact:
            p.sched_policy = SCHED_IDLE;
            refresh_pi_fallback_exec_state(&mut p, 0, 45_000_000);
            assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 50_000_000);
            let (cls, fair_ns, rt_ns) =
                split_exec_class_for_pi_fallback(&p, 0, 60_000_000, 20_000_000);
            assert_eq!(cls, SchedClass::RealTime);
            assert_eq!(fair_ns, 10_000_000);
            assert_eq!(rt_ns, 10_000_000);
        }

        // 5. A8-MAJOR-07: `set_rt_runtime_us(0)` immediately blocks native RT
        // dispatch BEFORE any RT charge, routes PI owners to Fair fallback with
        // `exec_pi_fallback_until_ns == u64::MAX`, and leaves
        // `rt_bandwidth_throttled_until_ns == None` (no bogus NO_HZ timer)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(0).expect("set rt_runtime_us = 0");
            let t0 = sample_rt_cfg_now_ns().max(10_000_000);
            assert!(
                rt_bandwidth_is_throttled(0, t0),
                "rt_runtime_us == 0 must immediately report RT throttled (A8-MAJOR-07)"
            );
            assert_eq!(
                dispatch_class(SCHED_FIFO, SchedClass::RealTime, 0, t0),
                None,
                "native RT task must not be dispatched when rt_runtime_us == 0"
            );
            assert_eq!(
                dispatch_class(SCHED_OTHER, SchedClass::RealTime, 0, t0),
                Some(SchedClass::Fair),
                "PI owner must fall back to Fair when rt_runtime_us == 0"
            );
            assert_eq!(
                rt_bandwidth_throttled_until_ns(0),
                None,
                "rt_runtime_us == 0 must not expose bogus u64::MAX NO_HZ deadline"
            );
            assert!(!rt_bandwidth_poll_replenish(
                0,
                t0.saturating_add(2_000_000_000)
            ));

            let pcb_pi0 = Process::try_new_pcb(
                910_508,
                0,
                ProcessNameSnapshot::from_parts("pi_zero", ""),
                120,
            )
            .expect("pi_zero");
            let mut p = pcb_pi0.lock();
            p.sched_policy = SCHED_OTHER;
            let _ = p
                .try_update_pi_boost_at(
                    (2, 0x2000),
                    Some(PiPriority::new(SchedClass::RealTime, 10)),
                    t0,
                    t0,
                )
                .expect("pi boost");
            p.on_cpu.store(true, AtomicOrdering::Release);
            arm_task_exec(&mut p, 0, t0, t0);
            assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, u64::MAX);
            let (cls, fair_ns, rt_ns) =
                split_exec_class_for_pi_fallback(&p, 0, t0.saturating_add(5_000_000), 5_000_000);
            assert_eq!(cls, SchedClass::Fair);
            assert_eq!(fair_ns, 5_000_000);
            assert_eq!(rt_ns, 0);
            // Raising rt_runtime_us back above 0 restores normal RT behavior:
            reset_rt_bandwidth_for_test();
            assert!(!rt_bandwidth_is_throttled(0, t0.saturating_add(5_000_000)));
            refresh_pi_fallback_exec_state(&mut p, 0, t0.saturating_add(5_000_000));
            assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
        }

        // 6. B8-04: Per-hierarchy `quota_active` isolation when unrelated sibling
        // `cg_qa` has a finite `cpu.max` while `cg_qb_parent -> cg_qb_leaf` is
        // strictly unlimited; installing `cpu.max` on `cg_qb_parent` propagates
        // `quota_active = true` to `cg_qb_leaf`, new children inherit it, and
        // clearing `cpu.max` restores `false`!
        {
            let cg_qa = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_qa");
            cleanup.0.push(cg_qa.id());
            let cg_qb_parent =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_qb_parent");
            cleanup.0.push(cg_qb_parent.id());
            let cg_qb_leaf = cgroup::create_cgroup(cg_qb_parent.id(), CgroupControllers::CPU)
                .expect("cg_qb_leaf");
            cleanup.0.push(cg_qb_leaf.id());

            cg_qa
                .set_limit(CgroupLimits {
                    cpu_max: Some((500, 100_000)),
                    ..Default::default()
                })
                .expect("cg_qa finite quota");
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_qa.id()),
                Ok(true)
            );
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_qb_leaf.id()),
                Ok(false),
                "unrelated unlimited hierarchy must remain quota_active == false even when sibling has finite cpu.max (B8-04)"
            );
            // Child created under `cg_qa` inherits `quota_active == true` immediately!
            let cg_qa_child =
                cgroup::create_cgroup(cg_qa.id(), CgroupControllers::CPU).expect("cg_qa_child");
            cleanup.0.push(cg_qa_child.id());
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_qa_child.id()),
                Ok(true),
                "newly created child under finite-quota parent must inherit quota_active == true (B8-04)"
            );
            // Installing finite 300 us quota on `cg_qb_parent` marks `cg_qb_leaf` active!
            cg_qb_parent
                .set_limit(CgroupLimits {
                    cpu_max: Some((300, 100_000)),
                    ..Default::default()
                })
                .expect("cg_qb_parent 300us quota");
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_qb_leaf.id()),
                Ok(true)
            );
            // Clearing `cpu.max` on `cg_qb_parent` restores `cg_qb_leaf` to `Ok(false)`!
            cg_qb_parent
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("cg_qb_parent unlimited");
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_qb_leaf.id()),
                Ok(false)
            );
        }

        // 7. B8-M01: Wrap-free `CgroupWeightHistorySlot` (`len: AtomicU8`,
        // `write_idx: AtomicU8`) retains the exact latest 8 transitions in
        // ascending publication order after 12 consecutive updates!
        {
            let cg_ring = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg_ring");
            cleanup.0.push(cg_ring.id());
            let mut gens = Vec::new();
            let gen_start = cgroup::cpu_weight_generation();
            for i in 1..=12u32 {
                let w = 100 + i * 10;
                let t = 80_000_000 + (i as u64) * 100_000;
                cg_ring
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(w),
                            ..Default::default()
                        },
                        || (t, t),
                    )
                    .expect("ring weight update");
                gens.push(cgroup::cpu_weight_generation());
            }
            let mut buf = [cgroup::WeightTransition::default(); 8];
            let (n_after4, complete_after4) =
                cgroup::collect_weight_transitions_after(cg_ring.id(), gens[3], gens[11], &mut buf);
            assert_eq!((n_after4, complete_after4), (8, true));
            for idx in 0..8usize {
                assert_eq!(buf[idx].new_scale, 100 + (idx as u64 + 5) * 10);
                assert_eq!(
                    buf[idx].pub_mono_ns,
                    80_000_000 + (idx as u64 + 5) * 100_000
                );
            }
            // Querying before the evicted 4th transition must report `complete == false`!
            let (n_from_start, complete_from_start) = cgroup::collect_weight_transitions_after(
                cg_ring.id(),
                gen_start,
                gens[11],
                &mut buf,
            );
            assert_eq!(n_from_start, 8);
            assert!(!complete_from_start);
        }
    }

    #[test]
    fn round10_commit_stage_migration_param_change_noncontiguous_offcpu_zero_rt_root_quota_and_unwind(
    ) {
        extern crate std;
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        use crate::process::{Process, ProcessNameSnapshot};
        use alloc::vec::Vec;

        struct R10Cleanup {
            cgs: Vec<u64>,
            pids: Vec<usize>,
            restore_root_quota: bool,
            saved_cpu0_parked: bool,
        }
        impl Drop for R10Cleanup {
            fn drop(&mut self) {
                for &pid in self.pids.iter().rev() {
                    let removed = {
                        let mut table = crate::process::PROCESS_TABLE.lock();
                        if pid < table.len() {
                            table[pid].take()
                        } else {
                            None
                        }
                    };
                    drop(removed);
                }
                crate::process::set_current_cpu_exec_parked(0, self.saved_cpu0_parked);
                if self.restore_root_quota {
                    let _ = cgroup::root_cgroup().set_limit(CgroupLimits {
                        cpu_max: Some((u64::MAX, 100_000)),
                        ..Default::default()
                    });
                }
                for &cid in self.cgs.iter().rev() {
                    let _ = cgroup::delete_cgroup(cid);
                }
                reset_deferred_cgroup_debt_for_test();
                reset_rt_bandwidth_for_test();
                crate::cgroup::reset_throttle_trackers_for_test();
            }
        }

        const TICK_NS: u64 = 1_000_000;
        let _throttle_guard = cgroup::THROTTLE_TEST_LOCK.lock();
        let _rt_guard = RT_BW_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        cgroup::init();
        reset_deferred_cgroup_debt_for_test();
        reset_rt_bandwidth_for_test();
        let mut cleanup = R10Cleanup {
            cgs: Vec::new(),
            pids: Vec::new(),
            restore_root_quota: false,
            saved_cpu0_parked: crate::process::is_current_cpu_exec_parked(0),
        };

        let cg_src = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("r10 src");
        cleanup.cgs.push(cg_src.id());
        let cg_dst = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("r10 dst");
        cleanup.cgs.push(cg_dst.id());
        cg_dst
            .set_limit_with_clock(
                CgroupLimits {
                    cpu_weight: Some(300),
                    ..Default::default()
                },
                || (1_000_000, 1_000_000),
            )
            .expect("dst weight 300");

        let gen0 = cgroup::cpu_weight_generation();
        // PCBs for: (1) placed migration, (2) unplaced migration, (3) nice +5 change,
        // (4) Fair -> SCHED_RR transition, (5) noncontiguous parked gap, (6) off-CPU switch-out.
        let make_pcb = |pid: usize, name: &str, placed: bool| {
            let pcb = Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts(name, ""), 120)
                .expect("r10 pcb");
            {
                let mut p = pcb.lock();
                p.cgroup_id = cg_src.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, gen0);
                if placed {
                    p.eevdf.place(10_000_000, false);
                } else {
                    p.eevdf.needs_vruntime_place = true;
                }
            }
            pcb
        };

        let pcb_mig_pl = make_pcb(910_601, "r10_mpl", true);
        let pcb_mig_unpl = make_pcb(910_602, "r10_munpl", false);
        let pcb_nice = make_pcb(910_603, "r10_nice", true);
        let pcb_rr = make_pcb(910_604, "r10_rr", true);
        let pcb_gap = make_pcb(910_605, "r10_gap", true);
        let pcb_offcpu = make_pcb(910_606, "r10_off", true);
        let pcb_sleep_pl = make_pcb(910_607, "r10_slp", true);
        let pcb_5seg_pl = make_pcb(910_608, "r10_5pl", true);
        let pcb_5seg_unpl = make_pcb(910_609, "r10_5un", false);
        let pcb_slice_buf = make_pcb(910_610, "r10_slb", true);
        pcb_slice_buf.lock().eevdf.slice_remaining_ns = 400_000;

        cg_src
            .set_limit_with_clock_and_hooks(
                CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (10_400_000, 10_000_000),
                || {},
                || {
                    // A9-MAJOR-02 / A10-MAJOR-02 / B10-04 / C10-M2: Placed & unplaced tasks buffer
                    // [10.0, 10.6], then migrate `cg_src -> cg_dst` BEFORE commit!
                    {
                        let mut p = pcb_mig_pl.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        assert!(p.exec_ext().has_unresolved_weight_work());
                        p.set_cgroup_id(cg_dst.id());
                        assert!(
                            p.exec_ext().has_unresolved_weight_work(),
                            "set_cgroup_id must preserve pending source commit-stage work (A9-MAJOR-02 / A10-MAJOR-02 / B10-04 / C10-M2)"
                        );
                        assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 300));
                    }
                    {
                        let mut p = pcb_mig_unpl.lock();
                        record_unplaced_fair_exec_at(&mut p, 600_000, 10_600_000);
                        assert!(p.exec_ext().has_unresolved_weight_work());
                        p.set_cgroup_id(cg_dst.id());
                        assert!(p.exec_ext().has_unresolved_weight_work());
                        assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 300));
                    }
                    // A9-MAJOR-03 / B9-05 / C9-M3: Nice-0 task buffers [10.0, 10.6],
                    // then changes nice -> +5 BEFORE commit!
                    {
                        let mut p = pcb_nice.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        p.nice = 5;
                        p.refresh_eevdf_weight();
                        assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 5, 100));
                    }
                    // A9-MAJOR-03: Fair task buffers [10.0, 10.6], then transitions to
                    // SCHED_RR (`init_rr_quantum`) BEFORE commit!
                    {
                        let mut p = pcb_rr.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        p.sched_policy = SCHED_RR;
                        p.sched_rt_priority = 50;
                        p.init_rr_quantum();
                        assert_eq!(p.eevdf.slice_remaining_ns, RR_QUANTUM_NS);
                    }
                    // A9-MAJOR-04 / B9-05: Noncontiguous [10.0, 10.2] + parked [10.2, 10.6]
                    // + [10.6, 10.8] across boundary 10.4!
                    {
                        let mut p = pcb_gap.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 200_000, 10_200_000, TICK_NS
                        ));
                        assert!(!account_fair_slice_update_at(
                            &mut p, 200_000, 10_800_000, TICK_NS
                        ));
                        assert!(p.exec_ext().has_unresolved_weight_work());
                    }
                    // A9-MAJOR-05: Task buffers [10.0, 10.6] and switches OUT while unresolved!
                    {
                        let mut p = pcb_offcpu.lock();
                        p.on_cpu.store(true, AtomicOrdering::Release);
                        p.eevdf.arm_exec(10_600_000);
                        assert!(!account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        disarm_task_exec_on_switch_out(&mut p, 0);
                        p.on_cpu.store(false, AtomicOrdering::Release);
                        assert!(p.exec_ext().has_unresolved_weight_work());
                    }
                    // A10-MAJOR-01 / B10-03: Placed task buffers [10.0, 10.6], then blocks
                    // via `save_lag_for_reason()` BEFORE commit!
                    {
                        let mut p = pcb_sleep_pl.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        p.eevdf
                            .save_lag_for_reason(10_000_000, DequeueReason::VoluntaryBlock);
                        assert!(p.eevdf.needs_vruntime_place);
                    }
                    // A10-MAJOR-03 / B10-05 / C10-M3: FIVE separate noncontiguous 100 us
                    // post-boundary intervals for BOTH placed AND unplaced tasks!
                    {
                        let mut pp = pcb_5seg_pl.lock();
                        let mut pu = pcb_5seg_unpl.lock();
                        for k in 0..5u64 {
                            let end = 10_600_000 + k * 200_000;
                            assert!(!account_fair_slice_update_at(&mut pp, 100_000, end, TICK_NS));
                            record_unplaced_fair_exec_at(&mut pu, 100_000, end);
                        }
                    }
                    // A10-MINOR-01 / B10-M04: 600 us crossing interval with 400 us remaining
                    // in a 4 ms slice MUST carry the 200 us overshoot into the renewed slice
                    // (`slice_remaining_ns == 3_800_000`), matching immediate transition split!
                    {
                        let mut p = pcb_slice_buf.lock();
                        assert!(account_fair_slice_update_at(
                            &mut p, 600_000, 10_600_000, TICK_NS
                        ));
                        assert_eq!(
                            p.eevdf.slice_remaining_ns, 3_800_000,
                            "buffered slice expiry must carry overshoot into renewed slice (A10-MINOR-01 / B10-M04)"
                        );
                    }
                },
            )
            .expect("publish r10 src 200");

        // A10-MAJOR-02 / B10-04 / C10-M2: DELETE `cg_src` BEFORE replaying the
        // migrated placed & unplaced tasks so `cg_src`'s history slot is retired!
        let cg_src_id = cg_src.id();
        cgroup::delete_cgroup(cg_src_id).expect("delete emptied cg_src before replay");
        cleanup.cgs.retain(|&id| id != cg_src_id);

        // Verify ALL 10 replays after commit (and after `cg_src` deletion)!
        {
            // (1) Migrated placed task after `cg_src` deletion: exact 500_000 ns (NOT 600_000)!
            let mut p = pcb_mig_pl.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 500_000,
                "migrated placed task must retain exact 500_000 ns even after source cgroup deletion (A10-MAJOR-02 / B10-04 / C10-M2)"
            );
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 300));
        }
        {
            // (2) Migrated unplaced task after `cg_src` deletion: exact 500_000 ns!
            let mut p = pcb_mig_unpl.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 600_000);
            assert_eq!(
                p.exec_ext().unplaced_fair_vruntime_ns,
                500_000,
                "migrated unplaced task must retain exact 500_000 ns even after source cgroup deletion (A10-MAJOR-02 / B10-04 / C10-M2)"
            );
            assert_eq!(p.eevdf.weight, effective_fair_weight(SCHED_OTHER, 0, 300));
        }
        {
            // (3) Nice-0 -> Nice +5 task: historical [10.0, 10.6] uses nice-0 weights (500_000 ns).
            let mut p = pcb_nice.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 500_000,
                "buffered nice-0 span must replay at nice-0 weights even after nice=+5 (A9-MAJOR-03 / B9-05 / C9-M3)"
            );
            let w_after = effective_fair_weight(SCHED_OTHER, 5, 200);
            assert_eq!(p.eevdf.weight, w_after);
            let _ = account_fair_slice_update_at(&mut p, 200_000, 10_800_000, TICK_NS);
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 500_000 + calc_delta_fair(200_000, w_after) as i64
            );
        }
        {
            // (4) Fair -> SCHED_RR task: replay MUST NOT deduct from 100 ms RR quantum!
            let mut p = pcb_rr.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                p.eevdf.slice_remaining_ns, RR_QUANTUM_NS,
                "old Fair replay must never consume newly initialized SCHED_RR quantum (A9-MAJOR-03)"
            );
        }
        {
            // (5) Noncontiguous parked gap: [10.0, 10.2]@1024 (200_000) + [10.6, 10.8]@2048 (100_000) = 300_000 ns!
            let mut p = pcb_gap.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 300_000,
                "noncontiguous parked gap must replay exact 200us@1024 + 200us@2048 = 300_000 ns (A9-MAJOR-04 / B9-05)"
            );
        }
        {
            // (6) Off-CPU switch-out: off-CPU `refresh_eevdf_weight()` flushes 500_000 ns!
            let mut p = pcb_offcpu.lock();
            p.refresh_eevdf_weight();
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                p.eevdf.vruntime,
                10_000_000 + 500_000,
                "off-CPU refresh_eevdf_weight must flush buffered span before advancing weight_gen (A9-MAJOR-05)"
            );
        }
        {
            // (7) A10-MAJOR-01 / B10-03: Placed task that saved lag BEFORE commit MUST preserve
            // the 500_000 ns replayed vruntime across wakeup `place_eevdf_and_apply_unplaced`!
            let mut p = pcb_sleep_pl.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert!(!p.exec_ext().has_unresolved_weight_work());
            assert_eq!(p.eevdf.vlag, -500_000);
            assert!(!place_eevdf_and_apply_unplaced(
                &mut p, 20_000_000, false, TICK_NS
            ));
            assert_eq!(
                p.eevdf.vruntime, 20_500_000,
                "wakeup placement must preserve replayed virtual execution across save_lag + place (A10-MAJOR-01 / B10-03)"
            );
            assert_eq!(
                p.eevdf.slice_remaining_ns, p.eevdf.slice_ns,
                "wakeup placement must not double-deduct physical execution from the newly placed slice"
            );
        }
        {
            // (8) A10-MAJOR-03 / B10-05 / C10-M3: Five noncontiguous 100 us post-boundary
            // intervals MUST produce exact 5 * 50_000 = 250_000 ns (NOT 300_000 ns) for BOTH
            // placed and unplaced tasks!
            let mut pp = pcb_5seg_pl.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut pp, TICK_NS);
            assert!(!pp.exec_ext().has_unresolved_weight_work());
            assert_eq!(
                pp.eevdf.vruntime,
                10_000_000 + 250_000,
                "five noncontiguous post-boundary placed segments must produce exact 250_000 ns (A10-MAJOR-03 / B10-05 / C10-M3)"
            );
            let mut pu = pcb_5seg_unpl.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut pu, TICK_NS);
            assert!(!pu.exec_ext().has_unresolved_weight_work());
            assert_eq!(pu.exec_ext().unplaced_fair_exec_ns, 500_000);
            assert_eq!(
                pu.exec_ext().unplaced_fair_vruntime_ns,
                250_000,
                "five noncontiguous post-boundary unplaced segments must produce exact 250_000 ns (A10-MAJOR-03 / B10-05 / C10-M3)"
            );
        }
        {
            // (9) A10-MINOR-01 / B10-M04: Verify immediate committed-transition split matches
            // buffered path (`slice_remaining_ns == 3_800_000`), plus B10-M01 overflow clamp!
            let mut p = pcb_slice_buf.lock();
            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
            assert_eq!(p.eevdf.slice_remaining_ns, 3_800_000);
            let mut e_imm = EevdfEntity::new_initial(1024);
            e_imm.short_burst = false;
            e_imm.slice_ns = DEFAULT_SLICE_NS;
            e_imm.place(10_000_000, false);
            e_imm.slice_remaining_ns = 400_000;
            assert!(e_imm.account_fair_exec(400_000));
            e_imm.update_weight(2048);
            e_imm.recompute_vdeadline_for_remaining();
            assert!(!e_imm.account_fair_exec(200_000));
            assert_eq!(
                e_imm.slice_remaining_ns, p.eevdf.slice_remaining_ns,
                "buffered and immediate transition-split slice expiry must leave identical residual slice (A10-MINOR-01 / B10-M04)"
            );
            // B10-M01: Huge vdelta clamp never wraps negative!
            let vr_before = p.eevdf.vruntime;
            let mut vbudget = (i64::MAX / 4) as u64;
            let _ = apply_replayed_fair_vdelta(&mut p, true, 0, u64::MAX, TICK_NS, &mut vbudget);
            assert_eq!(
                p.eevdf.vruntime,
                vr_before.wrapping_add(i64::MAX / 4),
                "placed replay must clamp vdelta to i64::MAX / 4 (B10-M01)"
            );
        }

        // A9-MINOR-01 / A10-MAJOR-04 / A10-MAJOR-05 / B10-07 / C10-M4:
        // (a) Zero RT runtime suppresses finite NO_HZ deadline & keeps status read-only;
        // (b) Re-enabling RT runtime from 0 -> positive AND finite-throttled -> -1
        //     BOTH arm `rt_bandwidth_replenish_due` and `rt_bandwidth_poll_replenish`
        //     so idle owner CPUs never lose RT eligibility wakeup (A10-MAJOR-05);
        // (c) Deterministic two-thread race pausing a zero-runtime `rt_bandwidth_account_with_hook`
        //     BEFORE `window.inner.lock()` while another thread re-enables RT runtime and
        //     establishes a new finite throttle deadline MUST NOT erase the new deadline!
        {
            reset_rt_bandwidth_for_test();
            assert!(rt_bandwidth_account(
                0,
                100_000_000,
                SchedClass::RealTime,
                960_000_000
            ));
            assert!(rt_bandwidth_throttled_until_ns(0).is_some());
            // Finite-throttled -> unlimited (-1) MUST preserve replenishment notification (A10-MAJOR-05)!
            set_rt_runtime_us(-1).expect("unlimited RT runtime");
            assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
            assert!(
                rt_bandwidth_replenish_due(0, 150_000_000),
                "finite->unlimited transition must signal rt_bandwidth_replenish_due (A10-MAJOR-05)"
            );
            assert!(
                rt_bandwidth_poll_replenish(0, 150_000_000),
                "finite->unlimited transition must return true from rt_bandwidth_poll_replenish (A10-MAJOR-05)"
            );

            // Re-establish finite throttle, set runtime=0, then re-enable positive runtime!
            reset_rt_bandwidth_for_test();
            assert!(rt_bandwidth_account(
                0,
                100_000_000,
                SchedClass::RealTime,
                960_000_000
            ));
            set_rt_runtime_us(0).expect("set rt_runtime_us=0 from throttled state");
            assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
            assert!(rt_bandwidth_is_throttled(0, 2_000_000_000));
            set_rt_runtime_us(50_000).expect("re-enable positive RT runtime");
            assert!(
                rt_bandwidth_replenish_due(0, 2_000_000_000),
                "0->positive transition must signal rt_bandwidth_replenish_due (A10-MAJOR-05)"
            );
            assert!(
                rt_bandwidth_poll_replenish(0, 2_000_000_000),
                "0->positive transition must return true from rt_bandwidth_poll_replenish (A10-MAJOR-05)"
            );

            // Deterministic two-thread stale zero-runtime accounter race (A10-MAJOR-04 / B10-07 / C10-M4):
            set_rt_runtime_us(0).expect("set rt_runtime_us=0 for race");
            let b_enter = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b_resume = std::sync::Arc::new(std::sync::Barrier::new(2));
            let be = std::sync::Arc::clone(&b_enter);
            let br = std::sync::Arc::clone(&b_resume);
            let t_stale = std::thread::spawn(move || {
                rt_bandwidth_account_with_hook(
                    0,
                    3_000_000_000,
                    SchedClass::RealTime,
                    1_000,
                    || {
                        be.wait();
                        br.wait();
                    },
                )
            });
            b_enter.wait();
            // Thread 1 observed `runtime_us == 0` and is paused BEFORE `window.inner.lock()`.
            // Now re-enable 50 ms RT runtime and exhaust it to establish a finite throttle deadline!
            set_rt_runtime_us(50_000).expect("re-enable 50ms RT runtime");
            assert!(rt_bandwidth_account(
                0,
                3_050_000_000,
                SchedClass::RealTime,
                60_000_000
            ));
            let expected_until =
                rt_bandwidth_throttled_until_ns(0).expect("fresh finite throttle deadline");
            // Resume Thread 1: it MUST revalidate `runtime_us == 50_000` under lock and NEVER erase `expected_until`!
            b_resume.wait();
            assert!(t_stale.join().expect("join stale zero-rt thread"));
            assert_eq!(
                rt_bandwidth_throttled_until_ns(0),
                Some(expected_until),
                "stale zero-runtime accounter must NEVER erase a newly re-enabled finite RT throttle (A10-MAJOR-04 / B10-07 / C10-M4)"
            );
            assert!(rt_bandwidth_is_throttled(0, 3_050_000_000));
        }

        // B9-M01 / C9-m1: Root quota inheritance & removal leaves zero stale
        // `quota_active` bits on descendants even when an unrelated sibling has
        // a finite `cpu.max`!
        {
            let cg_sib = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("root sib");
            cleanup.cgs.push(cg_sib.id());
            cg_sib
                .set_limit(CgroupLimits {
                    cpu_max: Some((500, 100_000)),
                    ..Default::default()
                })
                .expect("sib finite quota");
            cleanup.restore_root_quota = true;
            cgroup::root_cgroup()
                .set_limit(CgroupLimits {
                    cpu_max: Some((800, 100_000)),
                    ..Default::default()
                })
                .expect("root finite quota");
            let cg_root_child =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("root child");
            cleanup.cgs.push(cg_root_child.id());
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_root_child.id()),
                Ok(true)
            );
            cgroup::root_cgroup()
                .set_limit(CgroupLimits {
                    cpu_max: Some((u64::MAX, 100_000)),
                    ..Default::default()
                })
                .expect("clear root quota");
            cleanup.restore_root_quota = false;
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_root_child.id()),
                Ok(false),
                "clearing root quota must leave descendant mirror false even with finite sibling (B9-M01 / C9-m1)"
            );
            assert_eq!(
                cgroup::cgroup_has_active_quota_or_frozen_lockfree(cg_sib.id()),
                Ok(true)
            );
        }

        // C9-m3 / B10-M02 / C10-m1 / C10-m2 / C11-m1 / C11-m2:
        // (a) Panic inside `on_before_commit` on a fresh cgroup (initial `limits.cpu_weight == None`)
        //     restores `limits().cpu_weight == None` and quiescent state cleanly (C11-m1);
        // (b) Full-ring (8+ prior transitions) unwind rollback inside `on_after_sample_before_commit`
        //     restores overwritten history bit-for-bit, restores `limits().cpu_weight == Some(190)`,
        //     AND replays staged work as ABORTED (`v_abort`) even after deterministic same-generation
        //     reuse (`gen_reused == aborted_gen && committed_seq != aborted_seq`, C11-m2)!
        {
            let cg_unwind = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg unwind");
            cleanup.cgs.push(cg_unwind.id());
            assert_eq!(cg_unwind.limits().cpu_weight, None);
            let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_unwind.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(250),
                        ..Default::default()
                    },
                    || (79_000_000, 79_000_000),
                    || panic!("simulated before_commit failure"),
                    || {},
                );
            }));
            assert!(r1.is_err());
            let (q1_com, q1_pub, q1_stage, q1_root) = cgroup::weight_pub_quiescent_state_for_test();
            assert_eq!(q1_stage, 0);
            assert_eq!(q1_root, 0);
            assert_eq!(q1_pub, q1_com);
            assert_eq!(
                cg_unwind.limits().cpu_weight,
                None,
                "on_before_commit unwind must restore original Option<u32> None limit (C11-m1)"
            );
            assert_eq!(
                cgroup::effective_cpu_weight_scale_blocking(cg_unwind.id()),
                Some(100)
            );

            let mut gen_before_ring = cgroup::cpu_weight_generation();
            for i in 1..=9u32 {
                let w = 100 + i * 10;
                let t = 80_000_000 + (i as u64) * 100_000;
                cg_unwind
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(w),
                            ..Default::default()
                        },
                        || (t, t),
                    )
                    .expect("fill 8-entry ring");
                if i == 1 {
                    gen_before_ring = cgroup::cpu_weight_generation();
                }
            }
            let com_before_abort = cgroup::cpu_weight_generation();
            let mut hist_before = [cgroup::WeightTransition::default(); 16];
            let (n_before, comp_before) = cgroup::collect_weight_transitions_after(
                cg_unwind.id(),
                gen_before_ring,
                com_before_abort,
                &mut hist_before,
            );
            assert_eq!(n_before, 8);
            assert!(comp_before);

            let pcb_abort = Process::try_new_pcb(
                910_611,
                0,
                ProcessNameSnapshot::from_parts("r10_abrt", ""),
                120,
            )
            .expect("abort pcb");
            {
                let mut p = pcb_abort.lock();
                p.cgroup_id = cg_unwind.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(190, com_before_abort);
                p.eevdf.place(90_000_000, false);
            }
            let pre_w_abort = pcb_abort.lock().eevdf.weight;

            // Deterministically verify same-generation reuse after abort (C11-m2):
            // retry if an unrelated parallel `delete_cgroup` happened to advance
            // the global generation between rollback and the follow-up commit.
            let mut reused_same_gen = false;
            for attempt in 0..8u64 {
                let cur_com = cgroup::cpu_weight_generation();
                {
                    let mut p = pcb_abort.lock();
                    p.apply_eevdf_weight_scale(190, cur_com);
                    p.eevdf.place(90_000_000, false);
                }
                let captured_aborted = core::cell::Cell::new((0u64, 0u64));
                let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cg_unwind.set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(400),
                            ..Default::default()
                        },
                        || (90_400_000, 90_000_000),
                        || {},
                        || {
                            let mut p = pcb_abort.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 600_000, 90_600_000, TICK_NS);
                            captured_aborted.set((
                                p.exec_ext().pending_commit_gen,
                                p.exec_ext().pending_commit_seq,
                            ));
                            panic!("simulated full-ring after_sample failure");
                        },
                    );
                }));
                assert!(r2.is_err());
                let (aborted_gen, aborted_seq) = captured_aborted.get();
                assert_ne!(aborted_gen, 0);
                assert_ne!(aborted_seq, 0);
                // C10-m1: Atomic quiescent-state snapshot under `CPU_WEIGHT_PUBLISH_LOCK`!
                let (q_com, q_pub, q_stage, q_root) = cgroup::weight_pub_quiescent_state_for_test();
                assert_eq!(q_stage, 0);
                assert_eq!(q_root, 0);
                assert_eq!(q_pub, q_com);
                assert_eq!(
                    cg_unwind.limits().cpu_weight,
                    Some(190),
                    "full-ring unwind must restore limits().cpu_weight == Some(190) (C11-m1)"
                );
                assert_eq!(
                    cgroup::effective_cpu_weight_scale_blocking(cg_unwind.id()),
                    Some(190)
                );
                if attempt == 0 {
                    // B10-M02 / C10-m2: Full 8-entry ring history must be IDENTICAL bit-for-bit!
                    let mut hist_after = [cgroup::WeightTransition::default(); 16];
                    let (n_after, comp_after) = cgroup::collect_weight_transitions_after(
                        cg_unwind.id(),
                        gen_before_ring,
                        com_before_abort,
                        &mut hist_after,
                    );
                    assert_eq!(n_after, n_before);
                    assert_eq!(comp_after, comp_before);
                    assert_eq!(
                        &hist_after[..n_after],
                        &hist_before[..n_before],
                        "full-ring unwind rollback must restore overwritten history bit-for-bit (B10-M02 / C10-m2)"
                    );
                }

                // Commit weight 500 reusing `aborted_gen` BEFORE flushing `pcb_abort`!
                cg_unwind
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(500),
                            ..Default::default()
                        },
                        || (92_000_000 + attempt * 100_000, 92_000_000),
                    )
                    .expect("post-unwind weight 500");
                let committed_seq_at_aborted = cgroup::weight_gen_committed_seq(aborted_gen);
                {
                    let mut p = pcb_abort.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(
                        p.eevdf.vruntime,
                        90_000_000 + calc_delta_fair(600_000, pre_w_abort) as i64,
                        "aborted publication staged exec must replay at v_abort even after gen reuse (A10-MAJOR-02 / C10-m2 / C11-m2)"
                    );
                }
                if let Some(new_seq) = committed_seq_at_aborted {
                    assert_ne!(
                        new_seq, aborted_seq,
                        "reused generation must carry a distinct committed pub_seq (C11-m2)"
                    );
                    reused_same_gen = true;
                    break;
                }
                cg_unwind
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(190),
                            ..Default::default()
                        },
                        || (92_050_000 + attempt * 100_000, 92_000_000),
                    )
                    .expect("restore 190 for reuse retry");
            }
            assert!(
                reused_same_gen,
                "must deterministically exercise same-generation reuse with distinct pub_seq (C11-m2)"
            );
        }

        // Round 12 regressions covering A11-1..A11-7 & B11-02..B11-06:
        {
            // (a) A11-1 / B11-02: Pre-boundary staged sample [10.0, 10.2] with pub at 10.4
            // MUST NOT advance weight_gen on replay, so [10.2, 10.6] splits at 10.4 ->
            // total 200us@1024 + 200us@1024 + 200us@2048 = 500_000 ns (NOT 400_000)!
            let cg_pre = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg pre");
            cleanup.cgs.push(cg_pre.id());
            let g0 = cgroup::cpu_weight_generation();
            let pcb_pre = Process::try_new_pcb(
                910_612,
                0,
                ProcessNameSnapshot::from_parts("r12_pre", ""),
                120,
            )
            .expect("pre pcb");
            {
                let mut p = pcb_pre.lock();
                p.cgroup_id = cg_pre.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0);
                p.eevdf.place(10_000_000, false);
            }
            cg_pre
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (10_400_000, 10_000_000),
                    || {},
                    || {
                        let mut p = pcb_pre.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 200_000, 10_200_000, TICK_NS
                        ));
                    },
                )
                .expect("publish cg_pre 200");
            {
                let mut p = pcb_pre.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert_eq!(p.eevdf.vruntime, 10_200_000);
                assert_eq!(
                    p.eevdf.weight, 1024,
                    "pre-boundary replay must NOT prematurely upgrade live weight before 10.4 ms (A11-1 / B11-02)"
                );
                let _ = account_fair_slice_update_at(&mut p, 400_000, 10_600_000, TICK_NS);
                assert_eq!(
                    p.eevdf.vruntime, 10_500_000,
                    "residual [10.2, 10.6] must split at 10.4 ms yielding exact 500_000 ns total (A11-1 / B11-02)"
                );
                assert_eq!(p.eevdf.weight, 2048);
            }

            // (b) A11-2 / B11-04: Prior committed transition + staged interval [10.5, 10.6]
            // strictly after pub_mono_ns = 10.4 MUST charge 100 us (NOT 200 us)!
            let calc = compute_staged_commit_and_abort_vdeltas(
                cg_pre.id(),
                g0,
                cgroup::cpu_weight_generation(),
                10_500_000,
                10_600_000,
                0,
                10_400_000,
                1024,
                4096,
                SCHED_OTHER,
                0,
            )
            .expect("staged vdeltas");
            assert_eq!(
                calc.v_commit,
                calc_delta_fair(100_000, 4096),
                "post-pub interval with prior committed transition must clamp split_end to [start, end] (A11-2 / B11-04)"
            );
            assert_eq!(calc.v_abort, calc_delta_fair(100_000, 2048));

            // (c) A11-3: Reweight 1024 -> 512 with 4 ms slice, 0 saved lag, and 3 ms
            // post-boundary exec -> must preserve full -6_000_000 vlag (NOT truncate to -4_000_000)!
            let cg_down = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg down");
            cleanup.cgs.push(cg_down.id());
            let gd0 = cgroup::cpu_weight_generation();
            let pcb_down = Process::try_new_pcb(
                910_613,
                0,
                ProcessNameSnapshot::from_parts("r12_dwn", ""),
                120,
            )
            .expect("down pcb");
            {
                let mut p = pcb_down.lock();
                p.cgroup_id = cg_down.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, gd0);
                p.eevdf.place(10_000_000, false);
            }
            cg_down
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (10_000_000, 10_000_000),
                    || {},
                    || {
                        let mut p = pcb_down.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 3_000_000, 13_000_000, TICK_NS
                        ));
                        p.eevdf
                            .save_lag_for_reason(10_000_000, DequeueReason::Migration);
                    },
                )
                .expect("publish cg_down 50");
            {
                let mut p = pcb_down.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_000_000,
                    "replay must install committed lower weight BEFORE clamping adjusted vlag (A11-3)"
                );
                assert!(!place_eevdf_and_apply_unplaced(
                    &mut p, 20_000_000, false, TICK_NS
                ));
                assert_eq!(p.eevdf.vruntime, 26_000_000);
            }

            // (d) A11-6 / B11-06: Strict physical-slice associativity at virtual rounding
            // boundaries (weight 3072: 3_999_999 + 2 vs 4_000_001; weight 2048: 400_000 on 400_001)!
            {
                let mut e1 = EevdfEntity::new_initial(3072);
                e1.short_burst = false;
                e1.slice_ns = DEFAULT_SLICE_NS;
                e1.place(0, false);
                assert!(!e1.account_fair_exec(3_999_999));
                assert!(e1.account_fair_exec(2));
                let mut e2 = EevdfEntity::new_initial(3072);
                e2.short_burst = false;
                e2.slice_ns = DEFAULT_SLICE_NS;
                e2.place(0, false);
                assert!(e2.account_fair_exec(4_000_001));
                assert_eq!(
                    e1.slice_remaining_ns, e2.slice_remaining_ns,
                    "split vs unsplit physical-slice carry must match at weight 3072 rounding boundary (A11-6)"
                );
                assert_eq!(e1.slice_remaining_ns, 3_999_999);

                let mut e3 = EevdfEntity::new_initial(2048);
                e3.short_burst = false;
                e3.slice_ns = DEFAULT_SLICE_NS;
                e3.place(0, false);
                e3.slice_remaining_ns = 400_001;
                e3.recompute_vdeadline_for_remaining();
                assert!(
                    !e3.account_fair_exec(400_000),
                    "1 ns physical residual must not expire early due to integer vruntime rounding (B11-06)"
                );
                assert_eq!(e3.slice_remaining_ns, 1);
            }

            // (e) A11-4 / B11-03 & A11-7: Reverse 0->positive race (accounter throttles BEFORE
            // setter locks CPU 0 -> setter MUST NOT clear the fresh throttle!) AND repeated `-1`
            // writes MUST preserve `unthrottle_notify_pending`!
            {
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(0).expect("set rt_runtime=0 for reverse race");
                let b_enter = std::sync::Arc::new(std::sync::Barrier::new(2));
                let b_release = std::sync::Arc::new(std::sync::Barrier::new(2));
                let be = std::sync::Arc::clone(&b_enter);
                let br = std::sync::Arc::clone(&b_release);
                let t_set = std::thread::spawn(move || {
                    set_rt_runtime_us_with_hook(50_000, || {
                        be.wait();
                        br.wait();
                    })
                    .expect("hooked 0->50000");
                });
                b_enter.wait();
                // Config published `50_000` with new epoch BEFORE setter locked CPU 0!
                // Charge 60 ms on CPU 0 now to establish a fresh finite throttle!
                assert!(rt_bandwidth_account(
                    0,
                    4_050_000_000,
                    SchedClass::RealTime,
                    60_000_000
                ));
                let fresh_until =
                    rt_bandwidth_throttled_until_ns(0).expect("fresh throttle under new epoch");
                b_release.wait();
                t_set.join().expect("join setter");
                assert_eq!(
                    rt_bandwidth_throttled_until_ns(0),
                    Some(fresh_until),
                    "0->positive config loop must NEVER erase charges/throttle already recorded under the new epoch (A11-4 / B11-03)"
                );

                // A11-7: Repeated `-1` writes MUST preserve pending unthrottle notification!
                set_rt_runtime_us(-1).expect("first -1");
                set_rt_runtime_us(-1).expect("second -1");
                assert!(
                    rt_bandwidth_replenish_due(0, 4_060_000_000),
                    "repeated -1 write must preserve unthrottle_notify_pending (A11-7)"
                );
                assert!(rt_bandwidth_poll_replenish(0, 4_060_000_000));
                assert!(!rt_bandwidth_poll_replenish(0, 4_061_000_000));
            }

            // (f) A12-3 / B12-02 / C12-M1: Finite->unlimited eligibility notification
            // MUST NOT be lost when a concurrent accounter acquires the window lock
            // after `-1` is published and before the setter visits CPU 0!
            {
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(50_000).expect("50ms runtime");
                set_rt_period_us(100_000).expect("100ms period");
                assert!(rt_bandwidth_account(
                    0,
                    5_050_000_000,
                    SchedClass::RealTime,
                    55_000_000
                ));
                assert!(rt_bandwidth_throttled_until_ns(0).is_some());
                assert!(!rt_bandwidth_replenish_due(0, 5_055_000_000));

                let b_acct_in = std::sync::Arc::new(std::sync::Barrier::new(2));
                let b_cfg_pub = std::sync::Arc::new(std::sync::Barrier::new(2));
                let b_acct_done = std::sync::Arc::new(std::sync::Barrier::new(2));
                let ba_in = std::sync::Arc::clone(&b_acct_in);
                let ba_pub = std::sync::Arc::clone(&b_cfg_pub);
                let ba_done = std::sync::Arc::clone(&b_acct_done);
                let t_acct = std::thread::spawn(move || {
                    let throttled = rt_bandwidth_account_with_hook(
                        0,
                        5_055_000_000,
                        SchedClass::RealTime,
                        1_000_000,
                        || {
                            ba_in.wait();
                            ba_pub.wait();
                        },
                    );
                    ba_done.wait();
                    throttled
                });
                // Wait until accounter passed the finite fast path and paused before locking.
                b_acct_in.wait();
                set_rt_runtime_us_with_hook(-1, || {
                    // Config now has runtime=-1 & new epoch; let accounter lock inner FIRST!
                    b_cfg_pub.wait();
                    b_acct_done.wait();
                })
                .expect("hooked finite->unlimited");
                let acct_throttled = t_acct.join().expect("join accounter");
                assert!(
                    !acct_throttled,
                    "accounter observing runtime_us == -1 inside lock must return false (B13-03 / C13-m1)"
                );
                assert!(
                    rt_bandwidth_replenish_due(0, 5_056_000_000),
                    "concurrent accounter must NOT swallow finite->unlimited wakeup (A12-3 / B12-02 / C12-M1)"
                );
                assert!(
                    rt_bandwidth_poll_replenish(0, 5_056_000_000),
                    "finite->unlimited wakeup must fire once"
                );
                assert!(
                    !rt_bandwidth_poll_replenish(0, 5_057_000_000),
                    "finite->unlimited wakeup must not fire twice"
                );

                // Poller racing ahead of setter on finite->unlimited delivers wakeup ONCE too!
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(50_000).expect("50ms runtime");
                set_rt_period_us(100_000).expect("100ms period");
                assert!(rt_bandwidth_account(
                    0,
                    6_050_000_000,
                    SchedClass::RealTime,
                    55_000_000
                ));
                let until = rt_bandwidth_throttled_until_ns(0).expect("throttled");
                let mut polled_in_hook = false;
                set_rt_runtime_us_with_hook(-1, || {
                    polled_in_hook = rt_bandwidth_poll_replenish(0, until);
                })
                .expect("hooked poller race");
                assert!(
                    polled_in_hook,
                    "poller clearing old throttle on finite->unlimited must return true"
                );
                assert!(
                    !rt_bandwidth_replenish_due(0, until),
                    "setter must not emit a duplicate wakeup after poller already delivered it"
                );
                assert!(!rt_bandwidth_poll_replenish(0, until));
            }

            // (g) A12-4, B12-03, A13-2, A13-3, A13-4 / B13-01:
            // Unlimited->finite re-enablement after period shrink MUST NOT retain an
            // obsolete 1-second period deadline, `rt_cfg_epoch_is_older` MUST be
            // wrap-safe, finite non-expired poll MUST NOT spuriously return true after
            // a remote charge, stale pre-epoch accounters MUST NOT consume the new
            // epoch's budget, and active PI-fallback tasks MUST drop obsolete deadlines
            // across RT reconfiguration!
            {
                reset_rt_bandwidth_for_test(); // 1s period
                set_rt_runtime_us(-1).expect("disable RT throttling");
                let _ = rt_bandwidth_poll_replenish(0, 10_100_000_000);
                set_rt_period_us(10_000).expect("shrink period to 10ms while unlimited");
                set_rt_runtime_us_at_with_hook(5_000, 10_100_000_000, || {})
                    .expect("re-enable 5ms finite runtime");
                // A13-4 / B13-01: Poller passes fast path on `reset_pending == true`,
                // then a remote charge consumes `reset_pending` and establishes future
                // throttle `10_110_000_000` BEFORE poller acquires `window.inner.lock()`!
                // Poller MUST return `false` (no spurious replenishment) AND deadline
                // MUST be `10_110_000_000` (A12-4, never obsolete 1s period)!
                let spurious_replenish = rt_bandwidth_poll_replenish_with_hook(
                    0,
                    10_106_000_000,
                    || {
                        assert!(rt_bandwidth_account(
                            0,
                            10_105_000_000,
                            SchedClass::RealTime,
                            5_000_000
                        ));
                        assert_eq!(
                            rt_bandwidth_throttled_until_ns(0),
                            Some(10_110_000_000),
                            "unlimited->finite transition must use the new 10ms period, never a stale 1s period (A12-4)"
                        );
                    },
                );
                assert!(
                    !spurious_replenish,
                    "racing remote charge establishing future finite throttle before poller lock must not report spurious replenishment (A13-4 / B13-01)"
                );
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(10_110_000_000));
                assert!(rt_cfg_epoch_is_older(u64::MAX, 0));
                assert!(rt_cfg_epoch_is_older(u64::MAX, 1));
                assert!(!rt_cfg_epoch_is_older(0, u64::MAX));
                assert!(!rt_cfg_epoch_is_older(5, 5));

                // A13-2: Stale accounter that captured 6 ms under an old finite epoch
                // and pauses before locking across `finite -> -1 -> finite (5ms/10ms)`
                // MUST NOT consume the newly enabled epoch's budget!
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(50_000).expect("initial 50ms runtime");
                set_rt_period_us(100_000).expect("initial 100ms period");
                let b_old_in = std::sync::Arc::new(std::sync::Barrier::new(2));
                let b_old_rel = std::sync::Arc::new(std::sync::Barrier::new(2));
                let boi = std::sync::Arc::clone(&b_old_in);
                let bor = std::sync::Arc::clone(&b_old_rel);
                let t_old_acct = std::thread::spawn(move || {
                    rt_bandwidth_account_with_hook(
                        0,
                        11_006_000_000,
                        SchedClass::RealTime,
                        6_000_000,
                        || {
                            boi.wait();
                            bor.wait();
                        },
                    )
                });
                b_old_in.wait();
                set_rt_runtime_us_at_with_hook(-1, 11_006_500_000, || {})
                    .expect("disable RT while old accounter paused");
                set_rt_period_us(10_000).expect("10ms period");
                set_rt_runtime_us_at_with_hook(5_000, 11_007_000_000, || {})
                    .expect("re-enable 5ms/10ms at 11_007_000_000");
                b_old_rel.wait();
                let old_throttled = t_old_acct.join().expect("join stale pre-epoch accounter");
                assert!(
                    !old_throttled,
                    "pre-epoch accounter must NOT throttle newly enabled epoch (A13-2)"
                );
                assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
                assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 0);
                // Crossing interval `[11_005_000_000, 11_009_000_000]` straddling
                // `cfg_epoch_since_ns = 11_007_000_000` charges ONLY the 2 ms post-boundary!
                assert!(!rt_bandwidth_account(
                    0,
                    11_009_000_000,
                    SchedClass::RealTime,
                    4_000_000
                ));
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    2_000_000,
                    "straddling RT charge must exclude pre-epoch prefix (A13-2)"
                );
                assert!(rt_bandwidth_account(
                    0,
                    11_012_000_000,
                    SchedClass::RealTime,
                    3_000_000
                ));
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(11_017_000_000));

                // A13-3: Active PI-boosted Fair task with latched finite
                // `exec_pi_fallback_until_ns` MUST NOT keep bypassing RT accounting
                // after `finite -> -1 -> finite (5ms/10ms)` reconfiguration!
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(50_000).expect("50ms");
                set_rt_period_us(100_000).expect("100ms");
                assert!(rt_bandwidth_account(
                    0,
                    12_050_000_000,
                    SchedClass::RealTime,
                    50_000_000
                ));
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(12_100_000_000));
                let pcb_pi = Process::try_new_pcb(
                    910_618,
                    0,
                    ProcessNameSnapshot::from_parts("r14_pi", ""),
                    120,
                )
                .expect("A13-3 pi pcb");
                {
                    let mut p = pcb_pi.lock();
                    p.pi_boosts.clear();
                    p.sched_policy = SCHED_OTHER;
                    p.last_cpu = 0;
                    p.on_cpu.store(true, AtomicOrdering::Release);
                    p.eevdf.place(0, false);
                    arm_task_exec(&mut p, 0, 12_050_000_000, 12_050_000_000);
                    assert!(p
                        .try_update_pi_boost_at(
                            (9, 0x9000),
                            Some(PiPriority::new(SchedClass::RealTime, 20)),
                            12_050_000_000,
                            12_050_000_000,
                        )
                        .expect("install A13-3 PI boost"));
                    assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 12_100_000_000);
                }
                // Reconfigure: disable RT, shrink to 10ms, re-enable 5ms at 12_060_000_000.
                set_rt_runtime_us_at_with_hook(-1, 12_058_000_000, || {}).expect("disable");
                set_rt_period_us(10_000).expect("10ms");
                set_rt_runtime_us_at_with_hook(5_000, 12_060_000_000, || {})
                    .expect("re-enable 5ms at 12_060_000_000");
                // A13-3 & C14-m1: Exercise actual production settlement
                // (`charge_task_exec_budgets`) at `12_063_000_000`, verify 3 ms RT
                // consumed AND obsolete deadline cleared, then settle 2 ms more and
                // verify throttling until `12_070_000_000`!
                {
                    let mut p = pcb_pi.lock();
                    let vr_before = p.eevdf.vruntime;
                    let out1 =
                        charge_task_exec_budgets(&mut p, 0, 12_063_000_000, 13_000_000, TICK_NS);
                    assert_eq!(out1.charged_class, SchedClass::RealTime);
                    assert!(!out1.rt_throttled);
                    assert_eq!(
                        p.eevdf.vruntime - vr_before,
                        8_000_000,
                        "pre-unlimited 8 ms prefix [12_050, 12_058) must charge Fair fallback (NOT overwritten to 10 ms by subsequent 12_060 re-enable — A13-3 / A15-3 / C14-m1)"
                    );
                    assert_eq!(
                        RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                        3_000_000,
                        "post-epoch 3 ms suffix must charge the new RT budget during settlement (C14-m1)"
                    );
                    assert_eq!(
                        p.exec_ext().exec_pi_fallback_until_ns,
                        0,
                        "settlement after epoch change must clear obsolete fallback deadline (A13-3 / C14-m1)"
                    );
                    // Settling another 2 ms reaches 5 ms budget and throttles until 12_070_000_000!
                    let out2 =
                        charge_task_exec_budgets(&mut p, 0, 12_065_000_000, 2_000_000, TICK_NS);
                    assert!(out2.rt_throttled);
                    assert_eq!(
                        rt_bandwidth_throttled_until_ns(0),
                        Some(12_070_000_000),
                        "subsequent 2 ms must exhaust 5 ms budget and throttle until 12_070_000_000 (C14-m1)"
                    );
                }

                // A14-4 / B14-03 / C14-M2: Positive-to-positive RT runtime increase
                // (`5 ms -> 8 ms` at 6 ms in a 10 ms period) MUST preserve consumed 5 ms,
                // truncate obsolete 10 ms PI fallback deadline at 6 ms, charge `[6, 8)` ms
                // against the remaining 3 ms RT budget (`consumed = 7 ms`), and throttle
                // after 1 ms more (`consumed = 8 ms`, deadline `13_010_000_000`)!
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(5_000).expect("5ms");
                set_rt_period_us(10_000).expect("10ms");
                assert!(rt_bandwidth_account(
                    0,
                    13_005_000_000,
                    SchedClass::RealTime,
                    5_000_000
                ));
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(13_010_000_000));
                {
                    let mut p = pcb_pi.lock();
                    p.eevdf.place(0, false);
                    arm_task_exec(&mut p, 0, 13_005_000_000, 13_005_000_000);
                    assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 13_010_000_000);
                }
                set_rt_runtime_us_at_with_hook(8_000, 13_006_000_000, || {})
                    .expect("raise runtime 5ms -> 8ms at 13_006_000_000");
                assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 5_000_000);
                assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
                {
                    let mut p = pcb_pi.lock();
                    let vr0 = p.eevdf.vruntime;
                    let out1 =
                        charge_task_exec_budgets(&mut p, 0, 13_008_000_000, 3_000_000, TICK_NS);
                    assert_eq!(out1.charged_class, SchedClass::RealTime);
                    assert!(!out1.rt_throttled);
                    assert_eq!(
                        p.eevdf.vruntime - vr0,
                        1_000_000,
                        "only [5ms, 6ms) before runtime increase stays Fair fallback (A14-4 / B14-03 / C14-M2)"
                    );
                    assert_eq!(
                        RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                        7_000_000,
                        "[6ms, 8ms) must add 2 ms to preserved 5 ms consumed RT budget (A14-4 / B14-03 / C14-M2)"
                    );
                    assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
                    let out2 =
                        charge_task_exec_budgets(&mut p, 0, 13_009_000_000, 1_000_000, TICK_NS);
                    assert!(out2.rt_throttled);
                    assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 8_000_000);
                    assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(13_010_000_000));
                }

                // A14-2 / B14-02: Replenishment poll consuming `reset_pending` at 102 ms
                // after unlimited->finite re-enablement at 100 ms MUST NOT anchor
                // `period_start_ns = 102 ms` and clip deferred `[100, 105]` ms RT exec!
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us(-1).expect("disable RT for A14-2");
                set_rt_period_us(10_000).expect("10ms period for A14-2");
                set_rt_runtime_us_at_with_hook(5_000, 14_100_000_000, || {})
                    .expect("re-enable 5ms/10ms at 14_100_000_000");
                // Contended tick at 102 ms polls replenishment before deferred settlement:
                assert!(!rt_bandwidth_poll_replenish(0, 14_102_000_000));
                // Deferred 5 ms settlement at 105 ms MUST charge ALL 5 ms and throttle!
                assert!(
                    rt_bandwidth_account(0, 14_105_000_000, SchedClass::RealTime, 5_000_000),
                    "reset poll at 102 ms must not discard [100, 102) ms post-epoch RT execution (A14-2 / B14-02)"
                );
                assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 5_000_000);
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(14_110_000_000));
            }

            // (h) A12-2, A13-1, B13-02 / C13-M1, C13-M2: Cross-cgroup staged replay
            // between sibling cgroups affected by a common ancestor weight reduction
            // (100 -> 50) MUST install the destination sibling's new weight BEFORE
            // clamping `vlag`, MUST retain unresolved work under `WEIGHT_HIST_INDEX_SEQ`
            // contention for BOTH scalar and buffered representations (C13-M2), MUST
            // batch multi-segment buffered replays across a publication so earlier
            // pre-boundary segments never prematurely clamp `vlag` (A13-1), and MUST
            // cleanly delete children before parent with zero fixture leak (B13-02 / C13-M1)!
            {
                let cg_anc = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A12-2 anc");
                let cg_sib_a =
                    cgroup::create_cgroup(cg_anc.id(), CgroupControllers::CPU).expect("A12-2 sibA");
                let cg_sib_b =
                    cgroup::create_cgroup(cg_anc.id(), CgroupControllers::CPU).expect("A12-2 sibB");
                let anc_id = cg_anc.id();
                let sib_a_id = cg_sib_a.id();
                let sib_b_id = cg_sib_b.id();
                // Push parent FIRST, then children, so reverse drop deletes children
                // before parent (B13-02 / C13-M1).
                cleanup.cgs.push(anc_id);
                cleanup.cgs.push(sib_a_id);
                cleanup.cgs.push(sib_b_id);
                let g_sib0 = cgroup::cpu_weight_generation();

                let pcb_sib = Process::try_new_pcb(
                    910_614,
                    0,
                    ProcessNameSnapshot::from_parts("r13_sib", ""),
                    120,
                )
                .expect("sib pcb");
                let pcb_sib_nomove_exec = Process::try_new_pcb(
                    910_615,
                    0,
                    ProcessNameSnapshot::from_parts("r13_sb2", ""),
                    120,
                )
                .expect("sib2 pcb");
                let pcb_sib_seg_contend = Process::try_new_pcb(
                    910_619,
                    0,
                    ProcessNameSnapshot::from_parts("r14_sgc", ""),
                    120,
                )
                .expect("sib seg contention pcb");
                let pcb_multi_seg = Process::try_new_pcb(
                    910_620,
                    0,
                    ProcessNameSnapshot::from_parts("r14_mul", ""),
                    120,
                )
                .expect("multi-seg batch pcb");
                for pcb in [
                    &pcb_sib,
                    &pcb_sib_nomove_exec,
                    &pcb_sib_seg_contend,
                    &pcb_multi_seg,
                ] {
                    let mut p = pcb.lock();
                    p.cgroup_id = sib_a_id;
                    p.eevdf.short_burst = false;
                    p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                    p.apply_eevdf_weight_scale(100, g_sib0);
                    p.eevdf.place(10_000_000, false);
                }

                let mut sib_target_gen = 0u64;
                let mut sib_target_seq = 0u64;
                cg_anc
                    .set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || (10_000_000, 10_000_000),
                        || {},
                        || {
                            sib_target_gen = cgroup::cpu_weight_commit_stage();
                            sib_target_seq = cgroup::weight_active_pub_seq();
                            // Task 1: 1 ms in A -> migrate to B -> 2 ms in B -> save lag.
                            {
                                let mut p = pcb_sib.lock();
                                assert!(!account_fair_slice_update_at(
                                    &mut p, 1_000_000, 11_000_000, TICK_NS
                                ));
                                p.cgroup_id = sib_b_id;
                                assert!(!account_fair_slice_update_at(
                                    &mut p, 2_000_000, 13_000_000, TICK_NS
                                ));
                                p.eevdf
                                    .save_lag_for_reason(10_000_000, DequeueReason::Migration);
                            }
                            // Task 2: 3 ms in A -> migrate to B (no exec in B) -> save lag.
                            {
                                let mut p = pcb_sib_nomove_exec.lock();
                                assert!(!account_fair_slice_update_at(
                                    &mut p, 3_000_000, 13_000_000, TICK_NS
                                ));
                                p.cgroup_id = sib_b_id;
                                p.eevdf
                                    .save_lag_for_reason(10_000_000, DequeueReason::Migration);
                            }
                        },
                    )
                    .expect("publish ancestor weight 50");

                // C13-M2 buffered-segment sibling-migration fixture (3 ms post-boundary in A,
                // migrated to B, saved lag = 0).
                {
                    let mut p = pcb_sib_seg_contend.lock();
                    p.cgroup_id = sib_b_id;
                    p.eevdf
                        .save_lag_for_reason(10_000_000, DequeueReason::Migration);
                    let ext = p.exec_ext_mut();
                    ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                        start_ns: 10_000_000,
                        end_ns: 13_000_000,
                        pre_zero_ns: 0,
                        cgroup_id: sib_a_id,
                        target_gen: sib_target_gen,
                        pub_seq: sib_target_seq,
                        old_weight_gen: g_sib0,
                        pre_weight: 1024,
                        post_weight: 512,
                        post_scale: 50,
                        policy: 0,
                        nice: 0,
                        placed: true,
                        slice_applied: true,
                    };
                    ext.unresolved_weight_len = 1;
                    inc_unresolved_weight_pending();
                }

                // C13-M2: Force `WEIGHT_HIST_INDEX_SEQ` odd while flushing BOTH
                // scalar (`pcb_sib_nomove_exec`) AND buffered (`pcb_sib_seg_contend`):
                // both MUST retain their unresolved work untouched (never clamp at 1024)!
                cgroup::with_weight_hist_index_odd_seq(|| {
                    for pcb in [&pcb_sib_nomove_exec, &pcb_sib_seg_contend] {
                        let mut p = pcb.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(
                            p.exec_ext().has_unresolved_weight_work(),
                            "destination-history contention must retain unresolved work (C13-M2)"
                        );
                        assert_eq!(p.eevdf.weight, 1024);
                        assert_eq!(p.eevdf.vlag, 0);
                    }
                });

                for (label, pcb) in [
                    ("exec-in-A-and-B", &pcb_sib),
                    ("exec-in-A-migrate-to-B-scalar", &pcb_sib_nomove_exec),
                    ("exec-in-A-migrate-to-B-buffered", &pcb_sib_seg_contend),
                ] {
                    let mut p = pcb.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(
                        p.eevdf.weight, 512,
                        "A12-2/C13-M2 {label}: weight must be 512"
                    );
                    assert_eq!(
                        p.eevdf.vlag, -6_000_000,
                        "A12-2/C13-M2 {label}: cross-cgroup staged replay must preserve full -6_000_000 vlag"
                    );
                    assert!(!place_eevdf_and_apply_unplaced(
                        &mut p, 20_000_000, false, TICK_NS
                    ));
                    assert_eq!(p.eevdf.vruntime, 26_000_000);
                }

                // A13-1: Two buffered `unresolved_segs` for the SAME committed publication
                // (`sib_target_gen`): Seg 0 = 1 ms pre-boundary `[8.9ms, 9.9ms]`,
                // Seg 1 = 0.1 ms pre + 0.9 ms post `[9.9ms, 10.9ms]` (1.9 ms virtual service),
                // initial saved lag = -3.5 ms (4 ms slice, weight 1024 -> 512):
                // combined batch MUST install weight 512 BEFORE clamping -> exact -6_400_000
                // (NEVER -5_900_000 from clamping Seg 0 at old weight 1024)!
                {
                    let mut p = pcb_multi_seg.lock();
                    p.eevdf
                        .save_lag_for_reason(6_500_000, DequeueReason::Migration);
                    assert_eq!(p.eevdf.vlag, -3_500_000);
                    let ext = p.exec_ext_mut();
                    ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                        start_ns: 8_900_000,
                        end_ns: 9_900_000,
                        pre_zero_ns: 0,
                        cgroup_id: sib_a_id,
                        target_gen: sib_target_gen,
                        pub_seq: sib_target_seq,
                        old_weight_gen: g_sib0,
                        pre_weight: 1024,
                        post_weight: 512,
                        post_scale: 50,
                        policy: 0,
                        nice: 0,
                        placed: true,
                        slice_applied: true,
                    };
                    ext.unresolved_segs[1] = crate::process::UnresolvedWeightSeg {
                        start_ns: 9_900_000,
                        end_ns: 10_900_000,
                        pre_zero_ns: 0,
                        cgroup_id: sib_a_id,
                        target_gen: sib_target_gen,
                        pub_seq: sib_target_seq,
                        old_weight_gen: g_sib0,
                        pre_weight: 1024,
                        post_weight: 512,
                        post_scale: 50,
                        policy: 0,
                        nice: 0,
                        placed: true,
                        slice_applied: true,
                    };
                    ext.unresolved_weight_len = 2;
                    inc_unresolved_weight_pending();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.eevdf.weight, 512);
                    assert_eq!(
                        p.eevdf.vlag, -6_400_000,
                        "batched buffered-segment replay must aggregate publication service and install weight 512 before clamping vlag (A13-1)"
                    );
                }

                // A14-1 / B14-01 / C14-M1: Mixed buffered `unresolved_segs` (1 ms
                // pre-boundary `[8.9, 9.9]` ms in `sib_a`) + scalar `pending_commit_*`
                // (crossing `[9.9, 10.9]` ms = 1.9 ms virtual service in `sib_a`, migrated
                // to `sib_b`) for the SAME committed publication `(sib_target_gen, sib_target_seq)`:
                // 1. Under `WEIGHT_HIST_INDEX_SEQ` contention, NEITHER representation may
                //    be cleared or partially applied (`vlag == -3_500_000`, `weight == 1024`).
                // 2. Once contention clears, BOTH merge atomically -> `weight == 512` and
                //    exact `-6_400_000` vlag (NEVER `-5_900_000`)!
                {
                    let pcb_mixed = Process::try_new_pcb(
                        910_621,
                        0,
                        ProcessNameSnapshot::from_parts("r15_mix", ""),
                        120,
                    )
                    .expect("A14-1 mixed pcb");
                    {
                        let mut p = pcb_mixed.lock();
                        p.cgroup_id = sib_b_id;
                        p.eevdf.short_burst = false;
                        p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                        p.apply_eevdf_weight_scale(100, g_sib0);
                        p.eevdf.place(10_000_000, false);
                        p.eevdf
                            .save_lag_for_reason(6_500_000, DequeueReason::Migration);
                        assert_eq!(p.eevdf.vlag, -3_500_000);
                        let ext = p.exec_ext_mut();
                        ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                            start_ns: 8_900_000,
                            end_ns: 9_900_000,
                            pre_zero_ns: 0,
                            cgroup_id: sib_a_id,
                            target_gen: sib_target_gen,
                            pub_seq: sib_target_seq,
                            old_weight_gen: g_sib0,
                            pre_weight: 1024,
                            post_weight: 512,
                            post_scale: 50,
                            policy: 0,
                            nice: 0,
                            placed: true,
                            slice_applied: true,
                        };
                        ext.unresolved_weight_len = 1;
                        ext.pending_commit_gen = sib_target_gen;
                        ext.pending_commit_seq = sib_target_seq;
                        ext.pending_commit_cgid = sib_a_id;
                        ext.pending_commit_post_scale = 50;
                        ext.pending_commit_pub_mono_ns = 10_000_000;
                        ext.pending_commit_max_end_ns = 10_900_000;
                        ext.pending_placed_commit_vdelta_ns = 1_900_000;
                        ext.pending_placed_abort_vdelta_ns = 1_000_000;
                        inc_unresolved_weight_pending();
                    }
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        let mut p = pcb_mixed.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert_eq!(
                            p.exec_ext().unresolved_weight_len,
                            1,
                            "destination-history contention must retain buffered part of mixed publication (A14-1 / C13-M2)"
                        );
                        assert_eq!(
                            p.exec_ext().pending_commit_gen,
                            sib_target_gen,
                            "destination-history contention must retain scalar part of mixed publication (A14-1 / C13-M2)"
                        );
                        assert_eq!(p.eevdf.weight, 1024);
                        assert_eq!(p.eevdf.vlag, -3_500_000);
                    });
                    {
                        let mut p = pcb_mixed.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(!p.exec_ext().has_unresolved_weight_work());
                        assert_eq!(p.eevdf.weight, 512);
                        assert_eq!(
                            p.eevdf.vlag, -6_400_000,
                            "mixed buffered+scalar replay must merge atomically before clamping vlag -> -6_400_000 (A14-1 / B14-01 / C14-M1)"
                        );
                    }
                }

                // B13-02 / C13-M1: Verify explicit child-before-parent teardown succeeds
                // with zero leaked parent cgroup!
                assert_eq!(cgroup::delete_cgroup(sib_b_id), Ok(()));
                assert_eq!(cgroup::delete_cgroup(sib_a_id), Ok(()));
                assert_eq!(cgroup::delete_cgroup(anc_id), Ok(()));
                assert!(cgroup::lookup_cgroup(anc_id).is_none());
            }

            // (i) A12-5: Transient `WEIGHT_GEN_PUB_MONO` seqlock contention (odd seq)
            // MUST retain BOTH scalar `pending_commit_*` AND buffered `unresolved_segs`
            // without mistaking contention for an abort, and charge exact `post_weight`
            // once the seqlock settles!
            {
                let cg_c = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A12-5 cg");
                cleanup.cgs.push(cg_c.id());
                let gc0 = cgroup::cpu_weight_generation();
                let pcb_c_scalar = Process::try_new_pcb(
                    910_616,
                    0,
                    ProcessNameSnapshot::from_parts("r13_sc", ""),
                    120,
                )
                .expect("scalar contention pcb");
                let pcb_c_seg = Process::try_new_pcb(
                    910_617,
                    0,
                    ProcessNameSnapshot::from_parts("r13_sg", ""),
                    120,
                )
                .expect("seg contention pcb");
                for pcb in [&pcb_c_scalar, &pcb_c_seg] {
                    let mut p = pcb.lock();
                    p.cgroup_id = cg_c.id();
                    p.eevdf.short_burst = false;
                    p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                    p.apply_eevdf_weight_scale(100, gc0);
                    p.eevdf.place(10_000_000, false);
                }

                let mut target_gen = 0u64;
                let mut target_seq = 0u64;
                cg_c.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (10_000_000, 10_000_000),
                    || {},
                    || {
                        target_gen = cgroup::cpu_weight_commit_stage();
                        target_seq = cgroup::weight_active_pub_seq();
                        // Buffer 2 ms post-boundary into scalar `pending_commit_*`.
                        let mut p = pcb_c_scalar.lock();
                        assert!(!account_fair_slice_update_at(
                            &mut p, 2_000_000, 12_000_000, TICK_NS
                        ));
                    },
                )
                .expect("publish A12-5 weight 50");

                // Also inject a pre-sample `unresolved_segs` entry for the committed `target_gen`.
                {
                    let mut p = pcb_c_seg.lock();
                    let ext = p.exec_ext_mut();
                    ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                        start_ns: 10_000_000,
                        end_ns: 12_000_000,
                        pre_zero_ns: 0,
                        cgroup_id: cg_c.id(),
                        target_gen,
                        pub_seq: target_seq,
                        old_weight_gen: gc0,
                        pre_weight: 1024,
                        post_weight: 512,
                        post_scale: 50,
                        policy: 0,
                        nice: 0,
                        placed: true,
                        slice_applied: true,
                    };
                    ext.unresolved_weight_len = 1;
                    inc_unresolved_weight_pending();
                }

                // Force odd `slot.seq` on `WEIGHT_GEN_PUB_MONO[target_gen]`: flush MUST
                // retain BOTH tasks' unresolved work (never falsely charge pre_weight!).
                cgroup::with_weight_gen_pub_mono_odd_seq(target_gen, || {
                    for pcb in [&pcb_c_scalar, &pcb_c_seg] {
                        let mut p = pcb.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(
                            p.exec_ext().has_unresolved_weight_work(),
                            "transient seqlock contention must retain unresolved work (A12-5)"
                        );
                        assert_eq!(p.eevdf.vruntime, 10_000_000);
                        assert_eq!(p.eevdf.weight, 1024);
                    }
                });

                // Once seqlock returns even (`committed = true`), flush charges exact `post_weight`!
                for pcb in [&pcb_c_scalar, &pcb_c_seg] {
                    let mut p = pcb.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.eevdf.weight, 512);
                    assert_eq!(
                        p.eevdf.vruntime, 14_000_000,
                        "settled flush after seqlock contention must charge post_weight=512 (4ms vruntime, not 2ms pre_weight) (A12-5)"
                    );
                }
            }
        }

        // C10-M5: Deterministic `weight_pub_snapshot_with_hook` test forcing a complete
        // publication between the first `com1` load and `stage` load — proving retry
        // occurs and returns `(new_gen, 0)` (NEVER the torn `(old_gen, 0)`)!
        {
            let cg_snap = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("cg snap");
            cleanup.cgs.push(cg_snap.id());
            let gen_before = cgroup::cpu_weight_generation();
            let mut hook_calls = 0usize;
            let (snap_com, snap_stage) = cgroup::weight_pub_snapshot_with_hook(|| {
                hook_calls += 1;
                if hook_calls == 1 {
                    cg_snap
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(220),
                                ..Default::default()
                            },
                            || (95_000_000, 95_000_000),
                        )
                        .expect("interleaved snapshot pub");
                }
            });
            let gen_after = cgroup::cpu_weight_generation();
            assert!(
                hook_calls >= 2,
                "weight_pub_snapshot must retry when a publication commits between com1 and stage (C10-M5)"
            );
            assert!(snap_com > gen_before && snap_com <= gen_after);
            assert_eq!(snap_stage, 0);
        }

        // Round 16 regressions (`A15-1..A15-5 / B15-01..B15-04 / C15-M1..M2`):
        //
        // (1) A15-1 / B15-04: Wildcard `pub_seq == 0` segment alongside `(gen, S)`
        //     from the same committed publication MUST normalize into ONE atomic
        //     group (yielding `vlag == -6_400_000`, never splitting to `-5_900_000`),
        //     while distinct non-zero aborted `S1 != S2` sequences stay isolated!
        {
            let anc = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A15-1 anc");
            let sib_a = cgroup::create_cgroup(anc.id(), CgroupControllers::CPU).expect("A15-1 a");
            let sib_b = cgroup::create_cgroup(anc.id(), CgroupControllers::CPU).expect("A15-1 b");
            // C16-m1: Register parent before children in unwind-safe cleanup guard.
            cleanup.cgs.push(anc.id());
            cleanup.cgs.push(sib_a.id());
            cleanup.cgs.push(sib_b.id());
            let g0 = cgroup::cpu_weight_generation();
            let mut t_gen = 0u64;
            let mut t_seq = 0u64;
            anc.set_limit_with_clock_and_hooks(
                CgroupLimits {
                    cpu_weight: Some(50),
                    ..Default::default()
                },
                || (10_000_000, 10_000_000),
                || {},
                || {
                    let (_, stg, seq) = cgroup::weight_pub_snapshot_with_seq();
                    t_gen = stg;
                    t_seq = seq;
                    assert!(t_gen > g0 && t_seq != 0);
                },
            )
            .expect("A15-1 publish");

            let pcb_wc = Process::try_new_pcb(
                910_620,
                0,
                ProcessNameSnapshot::from_parts("a15_wc", ""),
                120,
            )
            .expect("a15_wc pcb");
            {
                let mut p = pcb_wc.lock();
                p.cgroup_id = sib_b.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0);
                p.eevdf.place(10_000_000, false);
                p.eevdf
                    .save_lag_for_reason(6_500_000, DequeueReason::Migration);
                assert_eq!(p.eevdf.vlag, -3_500_000);
                let ext = p.exec_ext_mut();
                // Seg 0 has non-zero `pub_seq = t_seq` (1 ms), Seg 1 has wildcard `pub_seq = 0`!
                ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                    start_ns: 8_900_000,
                    end_ns: 9_900_000,
                    pre_zero_ns: 0,
                    cgroup_id: sib_a.id(),
                    target_gen: t_gen,
                    pub_seq: t_seq,
                    old_weight_gen: g0,
                    pre_weight: 1024,
                    post_weight: 512,
                    post_scale: 50,
                    policy: 0,
                    nice: 0,
                    placed: true,
                    slice_applied: true,
                };
                ext.unresolved_segs[1] = crate::process::UnresolvedWeightSeg {
                    start_ns: 9_900_000,
                    end_ns: 10_900_000,
                    pre_zero_ns: 0,
                    cgroup_id: sib_a.id(),
                    target_gen: t_gen,
                    pub_seq: 0,
                    old_weight_gen: g0,
                    pre_weight: 1024,
                    post_weight: 512,
                    post_scale: 50,
                    policy: 0,
                    nice: 0,
                    placed: true,
                    slice_applied: true,
                };
                ext.unresolved_weight_len = 2;
                inc_unresolved_weight_pending();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_400_000,
                    "wildcard pub_seq=0 must group atomically with (target_gen, t_seq) -> -6_400_000 (A15-1 / B15-04)"
                );
            }

            // Distinct non-zero aborted `S1 != t_seq` MUST remain isolated from `(t_gen, t_seq)`!
            let pcb_iso = Process::try_new_pcb(
                910_621,
                0,
                ProcessNameSnapshot::from_parts("a15_is", ""),
                120,
            )
            .expect("a15_is pcb");
            {
                let mut p = pcb_iso.lock();
                p.cgroup_id = sib_b.id();
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0);
                p.eevdf.place(10_000_000, false);
                // C16-m2: Saved lag distinguishes two isolated replay groups
                // (Group 1 clamps at old weight 1024 -> -4_000_000, Group 2 adds
                // -2_000_000 at new weight 512 -> -6_000_000) from an incorrectly
                // merged single group (-3_500_000 - 3_000_000 = -6_500_000)!
                p.eevdf
                    .save_lag_for_reason(6_500_000, DequeueReason::Migration);
                assert_eq!(p.eevdf.vlag, -3_500_000);
                let aborted_seq = t_seq.saturating_sub(1).max(1);
                let aborted_seq = if aborted_seq == t_seq {
                    t_seq.wrapping_add(99)
                } else {
                    aborted_seq
                };
                let ext = p.exec_ext_mut();
                ext.unresolved_segs[0] = crate::process::UnresolvedWeightSeg {
                    start_ns: 9_000_000,
                    end_ns: 10_000_000,
                    pre_zero_ns: 0,
                    cgroup_id: sib_a.id(),
                    target_gen: t_gen,
                    pub_seq: aborted_seq,
                    old_weight_gen: g0,
                    pre_weight: 1024,
                    post_weight: 512,
                    post_scale: 50,
                    policy: 0,
                    nice: 0,
                    placed: true,
                    slice_applied: true,
                };
                ext.unresolved_segs[1] = crate::process::UnresolvedWeightSeg {
                    start_ns: 10_000_000,
                    end_ns: 11_000_000,
                    pre_zero_ns: 0,
                    cgroup_id: sib_a.id(),
                    target_gen: t_gen,
                    pub_seq: 0,
                    old_weight_gen: g0,
                    pre_weight: 1024,
                    post_weight: 512,
                    post_scale: 50,
                    policy: 0,
                    nice: 0,
                    placed: true,
                    slice_applied: true,
                };
                ext.unresolved_weight_len = 2;
                inc_unresolved_weight_pending();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.weight, 512);
                // Seg 0 (aborted_seq): 1 ms at pre_weight=1024 (+1 ms);
                // Seg 1 (wildcard -> t_seq committed): 1 ms at post_weight=512 (+2 ms) => 13_000_000!
                assert_eq!(
                    p.eevdf.vruntime, 13_000_000,
                    "aborted S1 must stay isolated from committed wildcard/t_seq segment (A15-1 / B15-04)"
                );
                assert_eq!(
                    p.eevdf.vlag, -6_000_000,
                    "aborted S1 must replay in a separate group (clamping at weight=1024 -> -4ms then -2ms = -6ms, NOT merged -6.5ms) (C16-m2)"
                );
            }

            assert_eq!(cgroup::delete_cgroup(sib_b.id()), Ok(()));
            assert_eq!(cgroup::delete_cgroup(sib_a.id()), Ok(()));
            assert_eq!(cgroup::delete_cgroup(anc.id()), Ok(()));
        }

        // (2) A15-2 / B15-01 / C15-M1: Settlement racing inside
        //     `set_rt_runtime_us_at_with_hook(8_000, 6ms, ...)` BEFORE CPU 0's
        //     window is cleared MUST keep the original episode ID so completing
        //     the setter caps the fallback at `6 ms` (NOT re-arming obsolete `10 ms`)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(10_000_000));

            let pcb_a15_2 = Process::try_new_pcb(
                910_622,
                0,
                ProcessNameSnapshot::from_parts("a15_2", ""),
                120,
            )
            .expect("a15_2 pcb");
            {
                let mut p = pcb_a15_2.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1502),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 10_000_000);
            }

            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {
                // Races BEFORE CPU 0's window is updated: settles [5.0, 5.5) ms.
                let mut p = pcb_a15_2.lock();
                let out = charge_task_exec_budgets(&mut p, 0, 5_500_000, 500_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::Fair);
                refresh_pi_fallback_exec_state(&mut p, 0, 5_500_000);
            })
            .expect("5ms -> 8ms at 6ms with hook");

            assert_eq!(rt_bandwidth_throttled_until_ns(0), None);
            {
                let mut p = pcb_a15_2.lock();
                let vr_before = p.eevdf.vruntime;
                // Settle [5.5, 8.0) ms: [5.5, 6.0) = 0.5 ms Fair, [6.0, 8.0) = 2.0 ms RT!
                let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 2_500_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr_before,
                    500_000,
                    "hook settlement must NOT rearm obsolete 10ms deadline; only [5.5, 6.0) is Fair (A15-2 / B15-01 / C15-M1)"
                );
                // RT consumed is now 5 ms + 2 ms = 7 ms < 8 ms; 1 ms more throttles at 8 ms!
                assert!(!out.rt_throttled);
                assert!(rt_bandwidth_account(
                    0,
                    9_000_000,
                    SchedClass::RealTime,
                    1_000_000
                ));
            }
            reset_rt_bandwidth_for_test();
        }

        // (3) A15-3 / B15-02 / C15-M2: Consecutive runtime increases `5 ms -> 7 ms`
        //     (at `6 ms`) -> `8 ms` (at `7 ms`) without intervening settlement MUST
        //     preserve the FIRST unthrottle boundary (`6 ms`, write-once), charging
        //     `1 ms` Fair (`[5, 6)`) + `2 ms` RT (`[6, 8)`) -> `consumed_ns == 7 ms`!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));

            let pcb_a15_3 = Process::try_new_pcb(
                910_623,
                0,
                ProcessNameSnapshot::from_parts("a15_3", ""),
                120,
            )
            .expect("a15_3 pcb");
            {
                let mut p = pcb_a15_3.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1503),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }

            set_rt_runtime_us_at_with_hook(7_000, 6_000_000, || {}).expect("5ms -> 7ms at 6ms");
            set_rt_runtime_us_at_with_hook(8_000, 7_000_000, || {}).expect("7ms -> 8ms at 7ms");

            {
                let mut p = pcb_a15_3.lock();
                let vr_before = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 3_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr_before,
                    1_000_000,
                    "consecutive 5->7->8ms must preserve first unthrottle at 6ms: 1ms Fair (A15-3 / B15-02 / C15-M2)"
                );
                assert!(!out.rt_throttled);
                // 5 ms + 2 ms = 7 ms consumed; 1 ms more reaches 8 ms and throttles!
                assert!(rt_bandwidth_account(
                    0,
                    9_000_000,
                    SchedClass::RealTime,
                    1_000_000
                ));
            }
            reset_rt_bandwidth_for_test();
        }

        // (4) A15-4: Still-throttled CPU (`consumed = 8 ms`, `5 ms -> 7 ms` at `9 ms`)
        //     followed by natural replenishment at `10 ms` clearing live mirror:
        //     deferred `[8, 11]` ms settlement MUST still charge `[8, 10)` (`2 ms`)
        //     Fair and `[10, 11)` (`1 ms`) RT (NEVER truncating at `9 ms`)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                8_000_000,
                SchedClass::RealTime,
                8_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(10_000_000));

            let pcb_a15_4 = Process::try_new_pcb(
                910_624,
                0,
                ProcessNameSnapshot::from_parts("a15_4", ""),
                120,
            )
            .expect("a15_4 pcb");
            {
                let mut p = pcb_a15_4.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1504),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        8_000_000,
                        8_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 8_000_000, 8_000_000);
            }

            // Raise 5ms -> 7ms at 9ms: CPU 0 has consumed 8ms >= 7ms, stays throttled!
            set_rt_runtime_us_at_with_hook(7_000, 9_000_000, || {}).expect("5ms -> 7ms at 9ms");
            assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(10_000_000));
            // Natural replenishment at 10ms clears the live mirror:
            assert!(rt_bandwidth_poll_replenish(0, 10_000_000));
            assert_eq!(rt_bandwidth_throttled_until_ns(0), None);

            // Deferred [8, 11] ms settlement MUST keep original 10ms boundary!
            {
                let mut p = pcb_a15_4.lock();
                let vr_before = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 11_000_000, 3_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr_before,
                    2_000_000,
                    "natural replenishment after non-lifting 5->7ms must preserve [8,10) = 2ms Fair (A15-4)"
                );
                assert!(!out.rt_throttled);
                // New period [10, 20) ms has 1 ms consumed; 6 ms more reaches 7 ms and throttles!
                assert!(!rt_bandwidth_account(
                    0,
                    16_000_000,
                    SchedClass::RealTime,
                    5_000_000
                ));
                assert!(rt_bandwidth_account(
                    0,
                    17_000_000,
                    SchedClass::RealTime,
                    1_000_000
                ));
            }
            reset_rt_bandwidth_for_test();
        }

        // (5) A15-5 / B15-03: Pre-boundary settlement at `5.5 ms` AFTER setter
        //     already lifted throttle at `6.0 ms` (both `5 -> 8 ms` AND `5 -> -1`)
        //     MUST preserve `exec_pi_fallback_until_ns == 6.0 ms` so the subsequent
        //     settlement at `8.0 ms` charges `[5.5, 6.0)` Fair and `[6.0, 8.0)` RT!
        for &target_rt_us in &[8_000i64, -1i64] {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));

            let pcb_a15_5 = Process::try_new_pcb(
                910_625,
                0,
                ProcessNameSnapshot::from_parts("a15_5", ""),
                120,
            )
            .expect("a15_5 pcb");
            {
                let mut p = pcb_a15_5.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1505),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }

            set_rt_runtime_us_at_with_hook(target_rt_us, 6_000_000, || {})
                .expect("lift throttle at 6ms");

            {
                let mut p = pcb_a15_5.lock();
                let vr0 = p.eevdf.vruntime;
                // First settlement at 5.5 ms (strictly before 6.0 ms unthrottle):
                let out1 = charge_task_exec_budgets(&mut p, 0, 5_500_000, 500_000, TICK_NS);
                assert_eq!(out1.charged_class, SchedClass::Fair);
                assert_eq!(p.eevdf.vruntime - vr0, 500_000);
                refresh_pi_fallback_exec_state(&mut p, 0, 5_500_000);
                assert_eq!(
                    p.exec_ext().exec_pi_fallback_until_ns,
                    6_000_000,
                    "pre-boundary settlement at 5.5ms must retain 6.0ms fallback boundary (target_rt_us={}, A15-5 / B15-03)",
                    target_rt_us
                );

                // Second settlement at 8.0 ms: [5.5, 6.0) = 0.5 ms Fair, [6.0, 8.0) = 2.0 ms RT!
                let vr1 = p.eevdf.vruntime;
                let out2 = charge_task_exec_budgets(&mut p, 0, 8_000_000, 2_500_000, TICK_NS);
                assert_eq!(out2.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr1,
                    500_000,
                    "next settlement at 8.0ms must charge [5.5, 6.0) as 0.5ms Fair (target_rt_us={}, A15-5 / B15-03)",
                    target_rt_us
                );
                refresh_pi_fallback_exec_state(&mut p, 0, 8_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
            }
            reset_rt_bandwidth_for_test();
        }

        // Round 17 regressions (`A16-1..A16-5 / B16-01..B16-04 / C16-M1..M3`):
        //
        // (6) A16-1 / B16-01 / C16-M1: Crossing settlement ending at `6.5 ms`
        //     (strictly AFTER `6.0 ms` publication timestamp) INSIDE
        //     `set_rt_runtime_us_at_with_hook(8_000, 6_000_000, ...)` BEFORE
        //     CPU 0's window loop runs MUST split `[5.0, 6.0)` = 1.0 ms Fair +
        //     `[6.0, 6.5)` = 0.5 ms RT (`consumed = 5.5 ms`), then `[6.5, 8.0)`
        //     brings RT consumption to `7.0 ms` and `1.0 ms` more throttles at 8 ms!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a16_1 = Process::try_new_pcb(
                910_626,
                0,
                ProcessNameSnapshot::from_parts("a16_1", ""),
                120,
            )
            .expect("a16_1 pcb");
            {
                let mut p = pcb_a16_1.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1601),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {
                // Crossing settlement `[5.0, 6.5)` ms inside publication hook!
                let mut p = pcb_a16_1.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 6_500_000, 1_500_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert!(!out.rt_throttled);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    1_000_000,
                    "crossing hook settlement [5,6.5) must charge 1ms Fair [5,6) (A16-1 / B16-01 / C16-M1)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    5_500_000,
                    "crossing hook settlement [5,6.5) must charge 0.5ms RT [6,6.5) -> 5.5ms consumed (A16-1 / B16-01 / C16-M1)"
                );
            })
            .expect("5ms -> 8ms at 6ms crossing hook");
            {
                let mut p = pcb_a16_1.lock();
                let vr1 = p.eevdf.vruntime;
                let out2 = charge_task_exec_budgets(&mut p, 0, 8_000_000, 1_500_000, TICK_NS);
                assert_eq!(out2.charged_class, SchedClass::RealTime);
                assert_eq!(p.eevdf.vruntime - vr1, 0);
                assert!(!out2.rt_throttled);
                assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 7_000_000);
                assert!(rt_bandwidth_account(
                    0,
                    9_000_000,
                    SchedClass::RealTime,
                    1_000_000
                ));
            }
            reset_rt_bandwidth_for_test();
        }

        // (7) A16-2 / B16-02 / C16-M3: Lossless episode pinning across repeated
        //     `set_rt_runtime_us(0)` writes AND capacity boundaries (7, 8, 9, and
        //     20 subsequent distinct episodes — both global `ZERO_RT_HIST` AND
        //     per-CPU `RT_BW_WINDOWS[0].throttle_hist`)!
        {
            // (7a) Repeated `0 -> 0` writes (10x) + 7/8/9/`ZERO_RT_HIST_CAP + 1` (73)
            //      distinct `0 -> 5 -> 0` cycles positioned strictly AFTER `[5, 8)`
            //      so they exercise real global table eviction without overlapping
            //      the historical interval, AND verify pin release makes the slot
            //      reusable (A16-2 / B16-02 / C16-M3 / C17-m2)!
            for &extra_cycles in &[7usize, 8usize, 9usize, ZERO_RT_HIST_CAP + 1] {
                reset_rt_bandwidth_for_test();
                set_rt_runtime_us_at_with_hook(0, 5_000_000, || {}).expect("rt=0 at 5ms");
                let pcb_zr = Process::try_new_pcb(
                    910_627,
                    0,
                    ProcessNameSnapshot::from_parts("a16_2z", ""),
                    120,
                )
                .expect("a16_2z pcb");
                let pinned_slot_idx: usize;
                {
                    let mut p = pcb_zr.lock();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                    p.eevdf.place(10_000_000, false);
                    let _ = p
                        .try_update_pi_boost_at(
                            (70, 0x1602),
                            Some(PiPriority::new(SchedClass::RealTime, 10)),
                            5_000_000,
                            5_000_000,
                        )
                        .expect("pi boost");
                    p.on_cpu.store(true, AtomicOrdering::Release);
                    arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                    assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, u64::MAX);
                    let h = p.exec_ext().exec_pi_fallback_rt_epoch;
                    assert_ne!(h, 0);
                    pinned_slot_idx = ((h >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
                    assert_eq!(
                        ZERO_RT_HIST[pinned_slot_idx]
                            .refs
                            .load(AtomicOrdering::Acquire),
                        1
                    );
                }
                // Issue 10 idempotent `set_rt_runtime_us(0)` writes:
                for _ in 0..10 {
                    set_rt_runtime_us_at_with_hook(0, 5_500_000, || {}).expect("idempotent 0");
                }
                // First eligibility restoration at `6.0 ms`:
                set_rt_runtime_us_at_with_hook(5_000, 6_000_000, || {})
                    .expect("first restore at 6ms");
                // Issue `extra_cycles` distinct `0 -> 5ms` cycles strictly AFTER `8ms`
                // (`20ms+`) so eviction is genuinely exercised past `ZERO_RT_HIST_CAP`
                // without overlapping `[5ms, 8ms)` (C17-m2)!
                for k in 0..extra_cycles {
                    let t_zero = 20_000_000 + (k as u64) * 200_000;
                    let t_pos = t_zero + 100_000;
                    set_rt_runtime_us_at_with_hook(0, t_zero, || {}).expect("cycle 0");
                    set_rt_runtime_us_at_with_hook(5_000, t_pos, || {}).expect("cycle pos");
                }
                // Original pinned episode MUST still resolve to its exact `6.0 ms` boundary!
                {
                    let mut p = pcb_zr.lock();
                    let vr0 = p.eevdf.vruntime;
                    let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 3_000_000, TICK_NS);
                    assert_eq!(out.charged_class, SchedClass::RealTime);
                    assert_eq!(
                        p.eevdf.vruntime - vr0,
                        1_000_000,
                        "pinned zero-runtime episode must survive {} subsequent episodes and preserve 1ms Fair [5,6) (A16-2 / B16-02 / C16-M3 / C17-m2)",
                        extra_cycles
                    );
                    assert_eq!(p.exec_ext().exec_pi_fallback_rt_epoch, 0);
                    assert_eq!(
                        ZERO_RT_HIST[pinned_slot_idx]
                            .refs
                            .load(AtomicOrdering::Acquire),
                        0,
                        "settled episode must release pin so slot becomes reusable (C17-m2)"
                    );
                }
            }

            // (7b) Per-CPU finite throttle history pinning across 20 distinct subsequent
            //      finite throttle episodes (> RT_THROTTLE_HIST_CAP = 16)!
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_fin = Process::try_new_pcb(
                910_628,
                0,
                ProcessNameSnapshot::from_parts("a16_2f", ""),
                120,
            )
            .expect("a16_2f pcb");
            {
                let mut p = pcb_fin.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x162F),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            // Early-unthrottle episode 1 at `6.0 ms`:
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {}).expect("5->8ms at 6ms");
            // Create 20 subsequent distinct finite throttle episodes on CPU 0
            // (ending at 18 ms, 38 ms, ... inside each 10 ms aligned period):
            for k in 0..20u64 {
                let t = 18_000_000 + k * 20_000_000;
                assert!(rt_bandwidth_account(0, t, SchedClass::RealTime, 8_000_000));
                assert!(rt_bandwidth_poll_replenish(0, t + 2_000_000));
            }
            // Episode 1 MUST still be pinned and resolve to exact `6.0 ms`!
            {
                let mut p = pcb_fin.lock();
                let (cls, fair_ns, rt_ns) =
                    split_exec_class_for_pi_fallback(&p, 0, 8_000_000, 3_000_000);
                assert_eq!(cls, SchedClass::RealTime);
                assert_eq!(
                    fair_ns, 1_000_000,
                    "pinned per-CPU episode must survive 20 subsequent episodes (> CAP=16) (A16-2 / B16-02 / C16-M3)"
                );
                assert_eq!(rt_ns, 2_000_000);
                disarm_task_exec_on_switch_out(&mut p, 0);
            }
            reset_rt_bandwidth_for_test();
        }

        // (8) A16-3: Eligible PI-boosted Fair task running as RT from `5 ms`,
        //     `set_rt_runtime_us(0)` at `6 ms`, cgroup `cpu.weight` transition
        //     (`100 -> 50`) at `7 ms`, settled at `8 ms`:
        //     MUST split `[5, 6)` = 1 ms RT + `[6, 8)` = 2 ms Fair with exact
        //     `fair_end_ns == 8 ms` (`[6, 7)` @ weight 1024 = 1 ms + `[7, 8)` @
        //     weight 512 = 2 ms => total vruntime delta == 3 ms)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            let cg_a16_3 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A16-3 cg");
            cleanup.cgs.push(cg_a16_3.id());
            let g_a16_3 = cgroup::cpu_weight_generation();

            let pcb_a16_3 = Process::try_new_pcb(
                910_629,
                0,
                ProcessNameSnapshot::from_parts("a16_3", ""),
                120,
            )
            .expect("a16_3 pcb");
            {
                let mut p = pcb_a16_3.lock();
                p.cgroup_id = cg_a16_3.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g_a16_3);
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1603),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                // Armed while RT is eligible (`exec_pi_fallback_until_ns == 0`)!
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
            }

            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("rt=0 at 6ms");
            cg_a16_3
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (7_000_000, 7_000_000),
                )
                .expect("weight 50 at 7ms");

            {
                let mut p = pcb_a16_3.lock();
                let tl = split_exec_class_for_pi_fallback_timeline(&p, 0, 8_000_000, 3_000_000);
                assert_eq!(tl.primary_class, SchedClass::Fair);
                assert_eq!(tl.total_rt_ns(), 1_000_000);
                assert_eq!(tl.total_fair_ns(), 2_000_000);
                assert_eq!(tl.fair_len, 1);
                assert_eq!(tl.fair_segs[0], (8_000_000, 2_000_000));

                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 3_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::Fair);
                assert!(out.rt_throttled);
                // `[6, 7)` (1ms @ 1024 = 1ms) + `[7, 8)` (1ms @ 512 = 2ms) = 3_000_000!
                // (If `[5, 8)` were all Fair: 2ms @ 1024 + 1ms @ 512 = 4ms;
                //  if `fair_end_ns` were erroneously `7ms`: `[5, 7)` @ 1024 = 2ms!)
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    3_000_000,
                    "eligible->zero transition must split 1ms RT [5,6) + 2ms Fair [6,8) positioned at fair_end_ns=8ms (A16-3)"
                );
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, u64::MAX);
            }
            reset_rt_bandwidth_for_test();
        }

        // (9) A16-4 / B16-03 / C16-M2: Continuous `5 -> 0 -> 5 ms` spanning the
        //     original `10 ms` period deadline (`5 ms` finite throttle -> `0` at
        //     `6 ms` -> `5 ms` at `12 ms`, deferred settlement at `13 ms` with
        //     zero intermediate settlement): MUST charge `7 ms` Fair (`[5, 12)`)
        //     and `1 ms` RT (`[12, 13)`) with ZERO lost nanoseconds!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(10_000_000));

            let pcb_a16_4 = Process::try_new_pcb(
                910_630,
                0,
                ProcessNameSnapshot::from_parts("a16_4", ""),
                120,
            )
            .expect("a16_4 pcb");
            {
                let mut p = pcb_a16_4.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1604),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 10_000_000);
            }

            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("5->0 at 6ms");
            set_rt_runtime_us_at_with_hook(5_000, 12_000_000, || {}).expect("0->5 at 12ms");

            {
                let mut p = pcb_a16_4.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 13_000_000, 8_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert!(!out.rt_throttled);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    7_000_000,
                    "continuous 5->0->5 spanning original 10ms deadline must charge full 7ms [5,12) Fair (A16-4 / B16-03 / C16-M2)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    1_000_000,
                    "post-12ms suffix [12,13) must charge 1ms RT (A16-4 / B16-03 / C16-M2)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (10) A16-5 / B16-04: Zero-runtime fallback armed INSIDE `set_rt_runtime_us(0)`'s
        //      publication hook (before per-CPU window loop) followed by `0 -> -1`
        //      at `6 ms` and `-1 -> 5 ms` at `8 ms`: MUST preserve the FIRST
        //      restoration boundary (`6 ms`), charging `1 ms` Fair (`[5, 6)`),
        //      NOT `3 ms` (`[5, 8)`)!
        {
            reset_rt_bandwidth_for_test();
            let pcb_a16_5 = Process::try_new_pcb(
                910_631,
                0,
                ProcessNameSnapshot::from_parts("a16_5", ""),
                120,
            )
            .expect("a16_5 pcb");
            {
                let mut p = pcb_a16_5.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1605),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
            }
            set_rt_runtime_us_at_with_hook(0, 5_000_000, || {
                let mut p = pcb_a16_5.lock();
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, u64::MAX);
                assert_ne!(
                    p.exec_ext().exec_pi_fallback_rt_epoch,
                    0,
                    "pre-window zero-runtime arming must latch a real global ZERO_RT_HIST handle immediately (A16-5 / B16-04)"
                );
            })
            .expect("rt=0 at 5ms with pre-window arm");

            set_rt_runtime_us_at_with_hook(-1, 6_000_000, || {}).expect("0 -> -1 at 6ms");
            set_rt_runtime_us_at_with_hook(5_000, 8_000_000, || {}).expect("-1 -> 5ms at 8ms");

            {
                let mut p = pcb_a16_5.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 9_000_000, 4_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert!(!out.rt_throttled);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    1_000_000,
                    "pre-window zero-runtime fallback across 0->-1(6ms)->5ms(8ms) must charge 1ms Fair [5,6), NOT 3ms [5,8) (A16-5 / B16-04)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    1_000_000,
                    "post-8ms suffix [8,9) must charge 1ms RT (A16-5 / B16-04)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // Round 18 regressions (`A17-1..A17-7 / B17-01..B17-06 / C17-M1..M2 / C17-m1..m2`):
        //
        // (11) A17-1 / B17-01 / C17-M2: Replenishment poll AND period-crossing
        //      accounter racing inside `set_rt_runtime_us_at_with_hook(8_000, 6ms, ...)`
        //      at `10 ms` (natural period expiry) MUST preserve the `6 ms` early
        //      unthrottle boundary (NOT losing it to `10 ms`)!
        for &use_accounter in &[false, true] {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a17_1 = Process::try_new_pcb(
                910_632,
                0,
                ProcessNameSnapshot::from_parts("a17_1", ""),
                120,
            )
            .expect("a17_1 pcb");
            {
                let mut p = pcb_a17_1.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1701),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {
                if use_accounter {
                    assert!(!rt_bandwidth_account(
                        0,
                        10_500_000,
                        SchedClass::RealTime,
                        500_000
                    ));
                } else {
                    assert!(rt_bandwidth_poll_replenish(0, 10_000_000));
                }
            })
            .expect("5->8ms at 6ms with period-crossing poll/account");
            {
                let mut p = pcb_a17_1.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 11_000_000, 6_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    1_000_000,
                    "pending-raise 6ms boundary must survive period-crossing poll/account (use_accounter={}, A17-1 / B17-01 / C17-M2)",
                    use_accounter
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (12) A17-2 / B17-02: Splitting a hook settlement into `[5, 6)` (which
        //      clears the fallback marker at `6 ms`) followed by `[6, 6.5)`
        //      INSIDE `set_rt_runtime_us_at_with_hook(8_000, 6_000_000, ...)`
        //      MUST classify `[6, 6.5)` as RT (`consumed == 5.5 ms`, 0 extra Fair)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a17_2 = Process::try_new_pcb(
                910_633,
                0,
                ProcessNameSnapshot::from_parts("a17_2", ""),
                120,
            )
            .expect("a17_2 pcb");
            {
                let mut p = pcb_a17_2.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1702),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {
                // Verify all three lock-free accessors BEFORE settlement mutates
                // the window (A17-2 / B17-02 / C18-m2).
                assert!(!rt_bandwidth_is_throttled(0, 6_000_000));
                assert_eq!(rt_bandwidth_throttled_until_ns(0), Some(6_000_000));
                assert!(!rt_bandwidth_replenish_due(0, 5_999_999));
                assert!(rt_bandwidth_replenish_due(0, 6_000_000));
                let mut p = pcb_a17_2.lock();
                let vr0 = p.eevdf.vruntime;
                let out1 = charge_task_exec_budgets(&mut p, 0, 6_000_000, 1_000_000, TICK_NS);
                assert_eq!(out1.charged_class, SchedClass::Fair);
                assert_eq!(p.eevdf.vruntime - vr0, 1_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);

                let vr1 = p.eevdf.vruntime;
                let out2 = charge_task_exec_budgets(&mut p, 0, 6_500_000, 500_000, TICK_NS);
                assert_eq!(out2.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr1,
                    0,
                    "marker-free settlement [6,6.5) inside positive-raise hook must charge RT, not Fair (A17-2 / B17-02)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    5_500_000,
                    "marker-free settlement [6,6.5) must add 0.5ms RT -> 5.5ms (A17-2 / B17-02)"
                );
            })
            .expect("5->8ms at 6ms split hook");

            // A18-6 / B18-05: `rt_bandwidth_poll_replenish` fast path MUST also
            // honor qualifying `pending_raise_since_ns` (returning `true` at
            // `6.5 ms` against original `10 ms` deadline, matching
            // `rt_bandwidth_replenish_due(0, 6_500_000)`!).
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {
                assert!(rt_bandwidth_replenish_due(0, 6_500_000));
                assert!(
                    rt_bandwidth_poll_replenish(0, 6_500_000),
                    "poll_replenish fast path must honor qualifying pending raise at 6.5ms < 10ms (A18-6 / B18-05)"
                );
                assert!(!rt_bandwidth_is_throttled(0, 6_500_000));
            })
            .expect("5->8ms poll fast-path hook");
            reset_rt_bandwidth_for_test();
        }

        // (13) A17-3 / B17-03 / C17-M1: Eligible PI owner across complete
        //      intervening zero-runtime episode (`5ms` RT -> `0` at `6ms` ->
        //      `5ms` at `7ms` -> settle `[5, 8)`), with cgroup weight transition
        //      (`100 -> 50`) at `6.5 ms` proving `[6, 7)` Fair is positioned at
        //      exact `[6, 7)` (`0.5ms @ 1024 + 0.5ms @ 512 = 1.5ms` vruntime)
        //      AND `[7, 8)` charges `1 ms` RT!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            let cg_a17_3 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A17-3 cg");
            cleanup.cgs.push(cg_a17_3.id());
            let g_a17_3 = cgroup::cpu_weight_generation();
            let pcb_a17_3 = Process::try_new_pcb(
                910_634,
                0,
                ProcessNameSnapshot::from_parts("a17_3", ""),
                120,
            )
            .expect("a17_3 pcb");
            {
                let mut p = pcb_a17_3.lock();
                p.cgroup_id = cg_a17_3.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g_a17_3);
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1703),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
            }
            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("pos->0 at 6ms");
            cg_a17_3
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (6_500_000, 6_500_000),
                )
                .expect("weight 50 at 6.5ms");
            set_rt_runtime_us_at_with_hook(5_000, 7_000_000, || {}).expect("0->pos at 7ms");
            {
                let mut p = pcb_a17_3.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 3_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert!(!out.rt_throttled);
                // `[6.0, 6.5)` @ 1024 = 500_000 + `[6.5, 7.0)` @ 512 = 1_000_000 => 1_500_000!
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    1_500_000,
                    "intervening [6,7) zero-runtime episode must be charged Fair with exact weight split at 6.5ms (A17-3 / B17-03 / C17-M1)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].inner.lock().consumed_ns,
                    1_000_000,
                    "post-7ms RT suffix [7,8) must charge 1ms RT (A17-3 / B17-03 / C17-M1)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (14) A17-4: Multi-transition Fair -> RT -> Fair (`5ms` finite throttle
        //      -> `5->8ms` at `6ms` -> `0` at `7ms` -> settle `[5, 8)`):
        //      MUST charge `[5, 6)` = 1 ms Fair, `[6, 7)` = 1 ms RT, `[7, 8)` = 1 ms Fair
        //      (total 2 ms Fair, NOT 3 ms Fair)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a17_4 = Process::try_new_pcb(
                910_635,
                0,
                ProcessNameSnapshot::from_parts("a17_4", ""),
                120,
            )
            .expect("a17_4 pcb");
            {
                let mut p = pcb_a17_4.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1704),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            set_rt_runtime_us_at_with_hook(8_000, 6_000_000, || {}).expect("5->8ms at 6ms");
            set_rt_runtime_us_at_with_hook(0, 7_000_000, || {}).expect("8->0 at 7ms");
            {
                let mut p = pcb_a17_4.lock();
                let tl = split_exec_class_for_pi_fallback_timeline(&p, 0, 8_000_000, 3_000_000);
                assert_eq!(tl.fair_len, 2);
                assert_eq!(tl.fair_segs[0], (6_000_000, 1_000_000));
                assert_eq!(tl.fair_segs[1], (8_000_000, 1_000_000));
                assert_eq!(tl.rt_len, 1);
                assert_eq!(tl.rt_segs[0], (7_000_000, 1_000_000));
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 8_000_000, 3_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::Fair);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    2_000_000,
                    "Fair->RT->Fair [5,6)+[6,7)+[7,8) must charge exactly 2ms Fair, preserving intervening 1ms RT (A17-4)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (15) A17-5: Exact deadline equality (`5ms` finite throttle until `10ms`
        //      -> `0` at EXACTLY `10ms` -> `5ms` at `12ms` -> deferred `[8, 13)`):
        //      MUST charge full `4 ms` Fair (`[8, 12)`) + `1 ms` RT (`[12, 13)`)!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a17_5 = Process::try_new_pcb(
                910_636,
                0,
                ProcessNameSnapshot::from_parts("a17_5", ""),
                120,
            )
            .expect("a17_5 pcb");
            {
                let mut p = pcb_a17_5.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1705),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        8_000_000,
                        8_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 8_000_000, 8_000_000);
            }
            set_rt_runtime_us_at_with_hook(0, 10_000_000, || {}).expect("5->0 at exact 10ms");
            set_rt_runtime_us_at_with_hook(5_000, 12_000_000, || {}).expect("0->5 at 12ms");
            {
                let mut p = pcb_a17_5.lock();
                let vr0 = p.eevdf.vruntime;
                let out = charge_task_exec_budgets(&mut p, 0, 13_000_000, 5_000_000, TICK_NS);
                assert_eq!(out.charged_class, SchedClass::RealTime);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    4_000_000,
                    "finite->zero at exact 10ms deadline must merge continuously to 12ms -> 4ms Fair [8,12) (A17-5)"
                );
                assert_eq!(RT_BW_WINDOWS[0].inner.lock().consumed_ns, 1_000_000);
            }
            reset_rt_bandwidth_for_test();
        }

        // (16) A17-6 / B17-04 + A17-7 / B17-05 / C17-m1 + B17-06:
        //      - Public `refresh_pi_fallback_exec_state` at `5.5 ms` after `0`
        //        started at `6.0 ms` MUST NOT arm zero-runtime fallback prematurely!
        //      - `ExecDisarmMode::Park` MUST clear BOTH `exec_pi_fallback_until_ns`
        //        AND `exec_pi_fallback_rt_epoch` AND release the slot's `refs`!
        //      - `refresh_pi_fallback_exec_state` at `u64::MAX` MUST NOT leak a pin!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("rt=0 at 6ms");
            let zh = read_rt_cfg_snapshot().zero_rt_handle;
            let z_slot = ((zh >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            let pcb_a17_6 = Process::try_new_pcb(
                910_637,
                0,
                ProcessNameSnapshot::from_parts("a17_6", ""),
                120,
            )
            .expect("a17_6 pcb");
            {
                let mut p = pcb_a17_6.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1706),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_500_000,
                        5_500_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                // Public refresh at `5.5 ms < 6.0 ms`: MUST NOT backdate fallback!
                refresh_pi_fallback_exec_state(&mut p, 0, 5_500_000);
                assert_eq!(
                    p.exec_ext().exec_pi_fallback_until_ns,
                    0,
                    "public refresh at 5.5ms < zero_rt_start 6.0ms must not arm fallback (A17-6 / B17-04)"
                );
                assert_eq!(p.exec_ext().exec_pi_fallback_rt_epoch, 0);

                // Saturated `rt_now_ns == u64::MAX`: MUST NOT leak a pin (B17-06)!
                refresh_pi_fallback_exec_state(&mut p, 0, u64::MAX);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
                assert_eq!(p.exec_ext().exec_pi_fallback_rt_epoch, 0);
                assert_eq!(ZERO_RT_HIST[z_slot].refs.load(AtomicOrdering::Acquire), 0);

                // Arm at `6.5 ms >= 6.0 ms` -> pins `z_slot`, then `Park` MUST
                // clear BOTH fields AND release `z_slot`'s `refs` (A17-7 / B17-05 / C17-m1)!
                arm_task_exec(&mut p, 0, 6_500_000, 6_500_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, u64::MAX);
                assert_eq!(p.exec_ext().exec_pi_fallback_rt_epoch, zh);
                assert_eq!(ZERO_RT_HIST[z_slot].refs.load(AtomicOrdering::Acquire), 1);

                let _ = settle_current_exec_locked_with_samples(
                    &mut p,
                    0,
                    7_000_000,
                    7_000_000,
                    TICK_NS,
                    0,
                    0,
                    ExecDisarmMode::Park,
                );
                assert_eq!(p.exec_ext().exec_pi_fallback_until_ns, 0);
                assert_eq!(
                    p.exec_ext().exec_pi_fallback_rt_epoch,
                    0,
                    "ExecDisarmMode::Park must clear exec_pi_fallback_rt_epoch (A17-7 / B17-05 / C17-m1)"
                );
                assert_eq!(
                    ZERO_RT_HIST[z_slot].refs.load(AtomicOrdering::Acquire),
                    0,
                    "ExecDisarmMode::Park must release pinned episode refcount (A17-7 / B17-05 / C17-m1)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (17) A18-1 / B18-01 / C18-M1: Disjoint overlapping zero-runtime
        //      episodes MUST NEVER overflow or merge across RT gaps (15, 16,
        //      and 17 disjoint 100 us episodes spaced 200 us apart inside
        //      `[5 ms, 8.5 ms)`, PLUS an existing latched finite Fair prefix
        //      consuming a segment).
        for count in [15usize, 16, 17] {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            let pcb_many = Process::try_new_pcb(
                910_640 + count,
                0,
                ProcessNameSnapshot::from_parts("a18_1", ""),
                120,
            )
            .expect("a18_1 pcb");
            {
                let mut p = pcb_many.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1801 + count),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            for k in 0..count {
                let zs = 5_100_000 + (k as u64) * 200_000;
                let ze = zs + 100_000;
                set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("zero on");
                set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("zero off");
            }
            {
                let p = pcb_many.lock();
                let tl = split_exec_class_for_pi_fallback_timeline(&p, 0, 8_500_000, 3_500_000);
                let expected_fair = (count as u64) * 100_000;
                let expected_rt = 3_500_000 - expected_fair;
                assert_eq!(tl.fair_len, count);
                assert_eq!(tl.rt_len, count + 1);
                assert_eq!(
                    tl.total_fair_ns(),
                    expected_fair,
                    "count={count} disjoint zero-rt episodes must not merge across RT gaps (A18-1 / B18-01 / C18-M1)"
                );
                assert_eq!(tl.total_rt_ns(), expected_rt);
                for k in 0..count {
                    let ze = 5_200_000 + (k as u64) * 200_000;
                    assert_eq!(tl.fair_segs[k], (ze, 100_000));
                }
                assert_eq!(tl.rt_segs[0], (5_100_000, 100_000));
                assert_eq!(
                    tl.rt_segs[count],
                    (
                        8_500_000,
                        8_500_000 - (5_200_000 + ((count - 1) as u64) * 200_000)
                    )
                );
            }
            reset_rt_bandwidth_for_test();
        }
        // Also cover latched finite Fair prefix `[5.0, 5.05)` + 16 disjoint zero-rt episodes.
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_latched = Process::try_new_pcb(
                910_660,
                0,
                ProcessNameSnapshot::from_parts("a18_1_lat", ""),
                120,
            )
            .expect("a18_1_lat pcb");
            {
                let mut p = pcb_latched.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1810),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
            }
            // Early-unthrottle latched prefix at `5.05 ms`, then 16 disjoint zero-rt episodes.
            set_rt_runtime_us_at_with_hook(8_000, 5_050_000, || {}).expect("5->8 at 5.05ms");
            for k in 0..16usize {
                let zs = 5_100_000 + (k as u64) * 200_000;
                let ze = zs + 100_000;
                set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("zero on");
                set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("zero off");
            }
            {
                let p = pcb_latched.lock();
                let tl = split_exec_class_for_pi_fallback_timeline(&p, 0, 8_500_000, 3_500_000);
                assert_eq!(tl.fair_len, 17);
                assert_eq!(tl.fair_segs[0], (5_050_000, 50_000));
                assert_eq!(tl.total_fair_ns(), 1_650_000);
                assert_eq!(tl.total_rt_ns(), 1_850_000);
            }
            reset_rt_bandwidth_for_test();
        }

        // (18) A18-3 / B18-02 / C18-M2: Existing finite fallback `[5, 10)`
        //      continuously extended by `runtime_us = 0` at `6 ms`, followed
        //      by a historical intermediate settlement at `5.5 ms` (`< 6 ms`):
        //      MUST preserve the finite fallback handle across the `5.5 ms`
        //      refresh so the subsequent `[5.5, 8)` settlement charges the
        //      full `2.5 ms` Fair (`[5.5, 6)` + `[6, 8)`) and releases the pin!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            assert!(rt_bandwidth_account(
                0,
                5_000_000,
                SchedClass::RealTime,
                5_000_000
            ));
            let pcb_a18_3 = Process::try_new_pcb(
                910_661,
                0,
                ProcessNameSnapshot::from_parts("a18_3", ""),
                120,
            )
            .expect("a18_3 pcb");
            let finite_slot;
            {
                let mut p = pcb_a18_3.lock();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1803),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 0, 5_000_000, 5_000_000);
                let h = p.exec_ext().exec_pi_fallback_rt_epoch;
                assert_ne!(h, 0);
                assert_eq!(h & PI_FB_ZERO_RT_BIT, 0);
                finite_slot = ((h >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
                assert_eq!(
                    RT_BW_WINDOWS[0].throttle_hist[finite_slot]
                        .refs
                        .load(AtomicOrdering::Acquire),
                    1
                );
            }
            // Continuously extend finite throttle to zero-runtime at 6 ms.
            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("5->0 at 6ms");
            let zh_18 = read_rt_cfg_snapshot().zero_rt_handle;
            let z_slot_18 = ((zh_18 >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            {
                let mut p = pcb_a18_3.lock();
                let vr0 = p.eevdf.vruntime;
                // Historical intermediate settlement ending at `5.5 ms < 6.0 ms`.
                let out1 = charge_task_exec_budgets(&mut p, 0, 5_500_000, 500_000, TICK_NS);
                assert_eq!(out1.charged_class, SchedClass::Fair);
                assert_eq!(p.eevdf.vruntime - vr0, 500_000);
                // Existing finite handle MUST still be preserved for `[5.5, 6)`!
                assert_eq!(
                    p.exec_ext().exec_pi_fallback_until_ns,
                    10_000_000,
                    "historical refresh at 5.5ms must preserve continuously-extended finite fallback (A18-3 / B18-02 / C18-M2)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].throttle_hist[finite_slot]
                        .refs
                        .load(AtomicOrdering::Acquire),
                    1
                );

                // Subsequent settlement `[5.5, 8)` MUST charge full `2.5 ms` Fair
                // and transition pin cleanly from `finite_slot` to `z_slot_18`.
                let vr1 = p.eevdf.vruntime;
                let out2 = charge_task_exec_budgets(&mut p, 0, 8_000_000, 2_500_000, TICK_NS);
                assert_eq!(out2.charged_class, SchedClass::Fair);
                assert_eq!(
                    p.eevdf.vruntime - vr1,
                    2_500_000,
                    "subsequent [5.5, 8) settlement must charge full 2.5ms Fair without losing [5.5, 6) (A18-3 / B18-02 / C18-M2)"
                );
                assert_eq!(
                    RT_BW_WINDOWS[0].throttle_hist[finite_slot]
                        .refs
                        .load(AtomicOrdering::Acquire),
                    0
                );
                assert_eq!(
                    ZERO_RT_HIST[z_slot_18].refs.load(AtomicOrdering::Acquire),
                    1
                );

                clear_pi_fallback_exec_state(&mut p);
                assert_eq!(
                    ZERO_RT_HIST[z_slot_18].refs.load(AtomicOrdering::Acquire),
                    0
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (19) A18-2 / B18-03: Eligible PI owner in `PROCESS_TABLE` across an
        //      intervening `[6, 7)` zero-runtime episode (with a `6.5 ms`
        //      cgroup weight change `100 -> 50`) followed by `ZERO_RT_HIST_CAP + 2`
        //      (74) subsequent `0 <-> pos` cycles: `set_rt_runtime_us` MUST
        //      synchronously reconcile active `PROCESS_TABLE` PI-boosted Fair
        //      tasks BEFORE recycling `[6, 7)` so ZERO Fair service or weight
        //      history is lost!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            let cg_a18_2 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A18-2 cg");
            cleanup.cgs.push(cg_a18_2.id());
            let g_a18_2 = cgroup::cpu_weight_generation();
            let [pid_a18_2] = crate::process::reserve_test_pids::<1>();
            cleanup.pids.push(pid_a18_2);
            let pcb_a18_2 = Process::try_new_pcb(
                pid_a18_2,
                0,
                ProcessNameSnapshot::from_parts("a18_2", ""),
                120,
            )
            .expect("a18_2 pcb");
            let vr_start;
            {
                let mut p = pcb_a18_2.lock();
                p.cgroup_id = cg_a18_2.id();
                p.last_cpu = 1;
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g_a18_2);
                p.eevdf.place(10_000_000, false);
                vr_start = p.eevdf.vruntime;
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1802),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        5_000_000,
                        5_000_000,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                arm_task_exec(&mut p, 1, 5_000_000, 5_000_000);
                assert_eq!(p.exec_ext().exec_pi_fallback_rt_epoch, 0);
            }
            {
                let mut table = crate::process::PROCESS_TABLE.lock();
                let prev = table[pid_a18_2].replace(pcb_a18_2.clone());
                drop(table);
                drop(prev);
            }

            // Intervening zero-runtime episode `[6, 7)` with weight 100 -> 50 at `6.5 ms`.
            set_rt_runtime_us_at_with_hook(0, 6_000_000, || {}).expect("ep0 zero");
            cg_a18_2
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (6_500_000, 6_500_000),
                )
                .expect("weight 50 at 6.5ms");
            set_rt_runtime_us_at_with_hook(5_000, 7_000_000, || {}).expect("ep0 pos");

            // Now churn `ZERO_RT_HIST_CAP + 2` (74) subsequent 100 us zero-runtime
            // cycles at `20 ms+`: before slot 0 (`[6, 7)`) is recycled on cycle 72,
            // `reconcile_active_pi_tasks_before_zero_rt_recycle` MUST settle `pcb_a18_2`!
            let total_extra = ZERO_RT_HIST_CAP + 2;
            for k in 0..total_extra {
                let zs = 20_000_000 + (k as u64) * 1_000_000;
                let ze = zs + 100_000;
                set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("churn zero");
                set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("churn pos");
            }
            // Final settlement at end of churn (`20 ms + total_extra * 1 ms`).
            let final_ts = 20_000_000 + (total_extra as u64) * 1_000_000;
            {
                let mut p = pcb_a18_2.lock();
                let _ = settle_remote_exec_locked_with_outcome(
                    &mut p, final_ts, final_ts, TICK_NS, false,
                );
                // Expected Fair vruntime:
                // - `[6.0, 6.5)` @ weight 1024 = 500_000
                // - `[6.5, 7.0)` @ weight 512  = 1_000_000
                // - `total_extra` episodes of 100_000 ns each @ weight 512 = total_extra * 200_000
                let expected_v = 1_500_000 + (total_extra as i64) * 200_000;
                assert_eq!(
                    p.eevdf.vruntime - vr_start,
                    expected_v,
                    "unpinned intervening [6,7) zero-rt episode must be reconciled before slot eviction (A18-2 / B18-03)"
                );
            }
            reset_rt_bandwidth_for_test();
        }

        // (20) A18-5 / B18-04: Preserved `delta_ns > now_mono_ns` prefix across
        //      a hierarchical cgroup `cpu.weight` transition (`100 -> 50` at
        //      `1 ms`, Fair duration `3 ms`, endpoint `2 ms`): placed, unplaced,
        //      AND staged-commit/abort paths MUST ALL preserve the full `3 ms`
        //      physical service (`1 ms` pre-zero @ 1024 + `1 ms` `[0,1)` @ 1024
        //      + `1 ms` `[1,2)` @ 512 = `4 ms` vruntime, or `3 ms` under abort)!
        {
            let cg_a18_5 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A18-5 cg");
            cleanup.cgs.push(cg_a18_5.id());
            let g0_a18_5 = cgroup::cpu_weight_generation();
            cg_a18_5
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("weight 50 at 1ms");

            // 20a: Placed path
            let pcb_placed = Process::try_new_pcb(
                910_662,
                0,
                ProcessNameSnapshot::from_parts("a18_5_p", ""),
                120,
            )
            .expect("a18_5_p pcb");
            {
                let mut p = pcb_placed.lock();
                p.cgroup_id = cg_a18_5.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_a18_5);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                let rem0 = p.eevdf.slice_remaining_ns;
                let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                assert_eq!(
                    rem0 - p.eevdf.slice_remaining_ns,
                    3_000_000,
                    "placed reweight path must charge full 3ms physical service when delta_ns > now_mono_ns (A18-5 / B18-04)"
                );
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    4_000_000,
                    "placed reweight path must charge 1ms@1024 + 1ms@1024 + 1ms@512 = 4ms vruntime (A18-5 / B18-04)"
                );
            }

            // 20b: Unplaced path
            let pcb_unplaced = Process::try_new_pcb(
                910_663,
                0,
                ProcessNameSnapshot::from_parts("a18_5_u", ""),
                120,
            )
            .expect("a18_5_u pcb");
            {
                let mut p = pcb_unplaced.lock();
                p.cgroup_id = cg_a18_5.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_a18_5);
                p.eevdf.needs_vruntime_place = true;
                record_unplaced_fair_exec_at(&mut p, 3_000_000, 2_000_000);
                assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 3_000_000);
                assert_eq!(
                    p.exec_ext().unplaced_fair_vruntime_ns,
                    4_000_000,
                    "unplaced reweight path must charge 4ms vruntime when delta_ns > now_mono_ns (A18-5 / B18-04)"
                );
            }

            // 20c: Staged commit & staged abort paths (`delta_ns = 3 ms > now_mono_ns = 2 ms`)
            let cg_stg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A18-5 stg cg");
            cleanup.cgs.push(cg_stg.id());
            let g0_stg = cgroup::cpu_weight_generation();
            let pcb_stg_c = Process::try_new_pcb(
                910_664,
                0,
                ProcessNameSnapshot::from_parts("a18_5_sc", ""),
                120,
            )
            .expect("a18_5_sc pcb");
            let pcb_stg_a = Process::try_new_pcb(
                910_665,
                0,
                ProcessNameSnapshot::from_parts("a18_5_sa", ""),
                120,
            )
            .expect("a18_5_sa pcb");
            for pcb in [&pcb_stg_c, &pcb_stg_a] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_stg.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_stg);
                p.eevdf.place(10_000_000, false);
            }
            let vr_sc0 = pcb_stg_c.lock().eevdf.vruntime;
            cg_stg
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                    || {},
                    || {
                        let mut p = pcb_stg_c.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert!(p.exec_ext().has_unresolved_weight_work());
                    },
                )
                .expect("staged commit weight 50 at 1ms");
            {
                let mut p = pcb_stg_c.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert_eq!(
                    p.eevdf.vruntime - vr_sc0,
                    4_000_000,
                    "staged commit path must preserve pre-zero prefix -> 4ms vruntime (A18-5 / B18-04)"
                );
            }
            // Aborted staged publication: pre-zero + representable all stay at initial weight 50 (512 -> 3ms * 2 = 6ms)!
            let vr_sa0;
            {
                let mut p = pcb_stg_a.lock();
                p.apply_eevdf_weight_scale(50, cgroup::cpu_weight_generation());
                vr_sa0 = p.eevdf.vruntime;
            }
            let abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_stg.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                    || {},
                    || {
                        let mut p = pcb_stg_a.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert!(p.exec_ext().has_unresolved_weight_work());
                        panic!("abort staged pre-zero test");
                    },
                );
            }));
            match abort_res {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort staged pre-zero test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated staged abort panic (C19-m1)"),
            }
            {
                let mut p = pcb_stg_a.lock();
                assert!(
                    p.exec_ext().has_unresolved_weight_work(),
                    "staged abort must retain unresolved totals until flush (C19-m1)"
                );
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(
                    !p.exec_ext().has_unresolved_weight_work(),
                    "flush must completely drain unresolved totals (C19-m1)"
                );
                assert_eq!(
                    p.eevdf.vruntime - vr_sa0,
                    6_000_000,
                    "staged abort path must preserve pre-zero prefix -> 3ms @ 512 = 6ms vruntime (A18-5 / B18-04)"
                );
            }

            // 20d: Pre-sample buffered `UnresolvedWeightSeg` (inside `sample_clock`)
            //      for BOTH commit & abort (`C19-m2`), atomic saved-lag replay (`A19-2`),
            //      prior committed transition during buffered abort (`B19-03`), exact
            //      same-weight non-splitting rounding at weight 1536 (`A19-4`), and
            //      single aggregate saturation clamp (`B19-04`).
            let cg_pre = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A19 pre cg");
            cleanup.cgs.push(cg_pre.id());
            let g0_pre = cgroup::cpu_weight_generation();

            let pcb_pre_commit = Process::try_new_pcb(
                910_666,
                0,
                ProcessNameSnapshot::from_parts("a19_pc", ""),
                120,
            )
            .expect("a19_pc pcb");
            let pcb_pre_lag = Process::try_new_pcb(
                910_667,
                0,
                ProcessNameSnapshot::from_parts("a19_pl", ""),
                120,
            )
            .expect("a19_pl pcb");
            let pcb_pre_abort_prior = Process::try_new_pcb(
                910_668,
                0,
                ProcessNameSnapshot::from_parts("a19_pap", ""),
                120,
            )
            .expect("a19_pap pcb");
            let pcb_pre_round = Process::try_new_pcb(
                910_669,
                0,
                ProcessNameSnapshot::from_parts("a19_pr", ""),
                120,
            )
            .expect("a19_pr pcb");
            let pcb_pre_sat = Process::try_new_pcb(
                910_670,
                0,
                ProcessNameSnapshot::from_parts("a19_ps", ""),
                120,
            )
            .expect("a19_ps pcb");
            for pcb in [
                &pcb_pre_commit,
                &pcb_pre_lag,
                &pcb_pre_abort_prior,
                &pcb_pre_sat,
            ] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_pre.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_pre);
                p.eevdf.place(10_000_000, false);
            }
            let vr_pc0 = pcb_pre_commit.lock().eevdf.vruntime;
            let rem_pc0 = pcb_pre_commit.lock().eevdf.slice_remaining_ns;
            let vr_sat0 = pcb_pre_sat.lock().eevdf.vruntime;
            // Inside `sample_clock`: commit_stage is active, staged `pub_mono_ns` is NOT yet published!
            cg_pre
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        // (i) Pre-sample buffered commit (`delta_ns = 3ms > now_mono_ns = 2ms`).
                        {
                            let mut p = pcb_pre_commit.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                            assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                            assert_eq!(p.exec_ext().unresolved_segs[0].pre_zero_ns, 1_000_000);
                        }
                        // (ii) A19-2 atomic saved-lag replay: buffer 2ms ending at 1ms (1ms pre-zero),
                        //      then save lag against avg=6.5ms BEFORE commit installs weight 512!
                        {
                            let mut p = pcb_pre_lag.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 2_000_000, 1_000_000, TICK_NS);
                            assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                            assert_eq!(p.eevdf.vruntime, 10_000_000);
                            p.eevdf
                                .save_lag_for_reason(6_500_000, DequeueReason::Throttle);
                            assert_eq!(p.eevdf.vlag, -3_500_000);
                        }
                        // (iii) B19-04 single aggregate saturation clamp: huge `pre_zero_ns` +
                        //       huge `now_mono_ns` both exceeding `i64::MAX / 4`.
                        {
                            let mut p = pcb_pre_sat.lock();
                            let huge_end = (i64::MAX as u64) / 2;
                            let huge_delta = i64::MAX as u64;
                            let _ =
                                account_fair_slice_update_at(&mut p, huge_delta, huge_end, TICK_NS);
                            assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        }
                        (1_000_000, 1_000_000)
                    },
                )
                .expect("pre-sample commit weight 50 at 1ms");
            {
                let mut p = pcb_pre_commit.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(rem_pc0 - p.eevdf.slice_remaining_ns, 3_000_000);
                assert_eq!(
                    p.eevdf.vruntime - vr_pc0,
                    4_000_000,
                    "pre-sample buffered commit must charge 3ms phys & 4ms vruntime (C19-m2)"
                );
            }
            {
                let mut p = pcb_pre_lag.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vlag,
                    -5_500_000,
                    "pre-sample buffered pre-zero service must replay atomically after weight install -> vlag -5.5ms (A19-2)"
                );
            }
            {
                let mut p = pcb_pre_sat.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime.wrapping_sub(vr_sat0),
                    i64::MAX / 4,
                    "pre-sample buffered saturation must apply a single aggregate i64::MAX/4 clamp (B19-04)"
                );
            }

            // (iv) B19-03 + A19-4: Pre-sample buffered ABORT with:
            //      - `pcb_pre_abort_prior` still at `g0_pre` (weight 100 / 1024) behind
            //        the prior committed transition (`50` / 512 at `1 ms`), aborting a
            //        subsequent publication (`200`) inside `sample_clock` -> MUST charge
            //        exact `4 ms` (`2ms @ 1024 + 1ms @ 512`), NOT `3 ms`!
            //      - `pcb_pre_round` at weight `150` (`1536`) in a fresh cgroup aborting
            //        with `delta_ns = 3 ms > now_mono_ns = 2 ms` -> MUST charge exact
            //        `2_000_000` virtual ns (NOT `1_999_999` from artificial t=0 split!).
            let vr_pap0 = pcb_pre_abort_prior.lock().eevdf.vruntime;
            let rem_pap0 = pcb_pre_abort_prior.lock().eevdf.slice_remaining_ns;
            let pre_abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_pre.set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_pre_abort_prior.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        panic!("abort pre-sample prior-committed test");
                    },
                );
            }));
            match pre_abort_res {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort pre-sample prior-committed test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated pre-sample abort panic (B19-03 / C19-m2)"),
            }
            {
                let mut p = pcb_pre_abort_prior.lock();
                assert!(p.exec_ext().has_unresolved_weight_work());
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(rem_pap0 - p.eevdf.slice_remaining_ns, 3_000_000);
                assert_eq!(
                    p.eevdf.vruntime - vr_pap0,
                    4_000_000,
                    "pre-sample buffered abort must replay prior committed 1024->512@1ms transition -> 4ms vruntime (B19-03 / C19-m2)"
                );
            }

            // Exact same-weight non-splitting rounding (`A19-4`) at weight 150 (1536):
            let cg_round = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A19 round cg");
            cleanup.cgs.push(cg_round.id());
            cg_round
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(150),
                        ..Default::default()
                    },
                    || (100_000, 100_000),
                )
                .expect("weight 150");
            let g_round = cgroup::cpu_weight_generation();
            let vr_r0;
            {
                let mut p = pcb_pre_round.lock();
                p.cgroup_id = cg_round.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(150, g_round);
                assert_eq!(p.eevdf.weight, 1536);
                p.eevdf.place(10_000_000, false);
                vr_r0 = p.eevdf.vruntime;
            }
            let round_abort_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_round.set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_pre_round.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        panic!("abort rounding test");
                    },
                );
            }));
            match round_abort_res {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort rounding test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected rounding abort panic (A19-4)"),
            }
            {
                let mut p = pcb_pre_round.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr_r0,
                    2_000_000,
                    "contiguous 3ms at weight 1536 across t=0 must convert unsplit to exact 2_000_000 vns (A19-4)"
                );
            }
        }

        // (21) A19-3 / B19-02: A remote `ActiveUnclocked` PI owner in
        //      `PROCESS_TABLE` MUST NOT have its clock state prematurely
        //      converted to `Active` (discarding deferred unclocked ticks) by
        //      `ZERO_RT_HIST` recycle reconciliation, MUST NOT advance
        //      `ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS`, and MUST preserve
        //      un-reconciled `ZERO_RT_HIST` slots intact until reconciled!
        {
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            let [pid_unclk] = crate::process::reserve_test_pids::<1>();
            cleanup.pids.push(pid_unclk);
            let pcb_unclk = Process::try_new_pcb(
                pid_unclk,
                0,
                ProcessNameSnapshot::from_parts("a19_unclk", ""),
                120,
            )
            .expect("a19_unclk pcb");
            {
                let mut p = pcb_unclk.lock();
                p.last_cpu = 2;
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.eevdf.place(10_000_000, false);
                let _ = p
                    .try_update_pi_boost_at(
                        (70, 0x1903),
                        Some(PiPriority::new(SchedClass::RealTime, 10)),
                        0,
                        0,
                    )
                    .expect("pi boost");
                p.on_cpu.store(true, AtomicOrdering::Release);
                // Arm with `now_mono_ns == 0` -> `ExecClockState::ActiveUnclocked`!
                arm_task_exec(&mut p, 2, 0, 0);
                assert_eq!(p.eevdf.exec_clock_state, ExecClockState::ActiveUnclocked);
            }
            {
                let mut table = crate::process::PROCESS_TABLE.lock();
                let prev = table[pid_unclk].replace(pcb_unclk.clone());
                drop(table);
                drop(prev);
            }
            // Fill all `ZERO_RT_HIST_CAP` slots, then attempt one more cycle.
            for k in 0..ZERO_RT_HIST_CAP {
                let zs = 20_000_000 + (k as u64) * 1_000_000;
                let ze = zs + 100_000;
                set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("fill zero");
                set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("fill pos");
            }
            let first_slot_id_before = ZERO_RT_HIST[0].id.load(AtomicOrdering::Acquire);
            let extra_ts = 20_000_000 + (ZERO_RT_HIST_CAP as u64) * 1_000_000;
            // A20-1 / B20-01: Must REFUSE to publish `runtime_us = 0` without a
            // safe recyclable `ZERO_RT_HIST` slot, leaving prior `5_000` config
            // and all 72 un-reconciled history slots completely intact!
            assert!(
                set_rt_runtime_us_at_with_hook(0, extra_ts, || {}).is_err(),
                "must refuse to publish runtime_us=0 when no safe ZERO_RT_HIST slot can be allocated (A20-1 / B20-01)"
            );
            assert_eq!(
                get_rt_runtime_us(),
                5_000,
                "failed zero-rt publish must preserve previous runtime_us (A20-1 / B20-01)"
            );
            assert_eq!(read_rt_cfg_snapshot().zero_rt_handle, 0);
            // Remote `ActiveUnclocked` task MUST remain `ActiveUnclocked`,
            // watermark MUST stay `0`, and slot 0 MUST NOT be overwritten!
            assert_eq!(
                pcb_unclk.lock().eevdf.exec_clock_state,
                ExecClockState::ActiveUnclocked,
                "remote ActiveUnclocked PI owner must not have baseline advanced via take_elapsed_ns (A19-3 / B19-02)"
            );
            assert_eq!(
                ZERO_RT_HIST_SAFE_RECYCLE_BEFORE_NS.load(AtomicOrdering::Acquire),
                0,
                "watermark must not advance while remote ActiveUnclocked PI owner is unreconciled (A19-3 / B19-02)"
            );
            assert_eq!(
                ZERO_RT_HIST[0].id.load(AtomicOrdering::Acquire),
                first_slot_id_before,
                "un-reconciled ZERO_RT_HIST slot must not be overwritten while watermark is held (A19-3 / B19-02)"
            );
            // Once the remote `ActiveUnclocked` task parks/settles, recycling
            // succeeds, publishes a valid non-zero `zero_rt_handle`, and a
            // subsequent `0 -> 5_000` restoration preserves `[extra_ts, extra_ts + 100_000)`!
            {
                let mut p = pcb_unclk.lock();
                p.on_cpu.store(false, AtomicOrdering::Release);
                p.eevdf.disarm_exec();
                clear_pi_fallback_exec_state(&mut p);
            }
            set_rt_runtime_us_at_with_hook(0, extra_ts, || {})
                .expect("zero-rt publish succeeds after remote unclocked PI task reconciles");
            let zh_recycled = read_rt_cfg_snapshot().zero_rt_handle;
            assert_ne!(zh_recycled, 0, "published zero-rt must own a valid handle");
            let end_extra_ts = extra_ts + 100_000;
            set_rt_runtime_us_at_with_hook(5_000, end_extra_ts, || {})
                .expect("restore 5ms after recycled zero-rt");
            let slot_idx = ((zh_recycled >> PI_FB_SLOT_SHIFT) & PI_FB_SLOT_MASK) as usize;
            let expected_id = zh_recycled & PI_FB_ID_MASK;
            assert_eq!(
                ZERO_RT_HIST[slot_idx].id.load(AtomicOrdering::Acquire),
                expected_id
            );
            assert_eq!(
                ZERO_RT_HIST[slot_idx]
                    .start_ns
                    .load(AtomicOrdering::Acquire),
                extra_ts
            );
            assert!(ZERO_RT_HIST[slot_idx].ended.load(AtomicOrdering::Acquire));
            assert_eq!(
                ZERO_RT_HIST[slot_idx]
                    .ended_ns
                    .load(AtomicOrdering::Acquire),
                end_extra_ts,
                "restored zero-rt episode must remain tracked in ZERO_RT_HIST (A20-1 / B20-01)"
            );
            // Also verify all-slots-pinned (`refs > 0`) refuses `runtime_us = 0`
            // without losing the previous config (`A20-1 / B20-01`).
            struct PinAllZeroRtGuard;
            impl Drop for PinAllZeroRtGuard {
                fn drop(&mut self) {
                    for slot in &ZERO_RT_HIST {
                        slot.refs.fetch_sub(1, AtomicOrdering::AcqRel);
                    }
                }
            }
            for slot in &ZERO_RT_HIST {
                let _ = slot.refs.fetch_update(
                    AtomicOrdering::AcqRel,
                    AtomicOrdering::Acquire,
                    |cur| cur.checked_add(1),
                );
            }
            let pinned_res = {
                let _pin_guard = PinAllZeroRtGuard;
                set_rt_runtime_us_at_with_hook(0, end_extra_ts + 1_000_000, || {})
            };
            assert!(
                pinned_res.is_err(),
                "must refuse runtime_us=0 when every ZERO_RT_HIST slot is pinned (A20-1 / B20-01)"
            );
            assert_eq!(get_rt_runtime_us(), 5_000);
            reset_rt_bandwidth_for_test();
        }

        // (22) Round 21 regressions (`A20-2 / B20-02`, `A20-3 / B20-03`,
        //      `B20-04`, `C20-m1`, `C20-m2`):
        {
            // (22a) A20-2 / B20-02: Transient `WEIGHT_HIST` seqlock contention
            //       (`with_weight_hist_index_odd_seq`) during buffered abort
            //       replay AND during active staged-to-scalar folding MUST
            //       retain unresolved work intact without mispricing, then
            //       replay exact `4 ms` once contention clears!
            let cg_a20_2 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A20-2 cg");
            cleanup.cgs.push(cg_a20_2.id());
            let g0_a20_2 = cgroup::cpu_weight_generation();
            let mut g50_a20_2 = 0u64;
            cg_a20_2
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        // Capture exact committed generation under `CPU_WEIGHT_PUBLISH_LOCK`
                        // so unrelated concurrent `delete_cgroup` calls cannot race (C21-m1).
                        g50_a20_2 = cgroup::cpu_weight_commit_stage();
                        (1_000_000, 1_000_000)
                    },
                )
                .expect("weight 50 at 1ms");
            assert_ne!(g50_a20_2, 0);

            let pcb_cont = Process::try_new_pcb(
                910_671,
                0,
                ProcessNameSnapshot::from_parts("a20_2_c", ""),
                120,
            )
            .expect("a20_2_c pcb");
            let pcb_fold_cont = Process::try_new_pcb(
                910_672,
                0,
                ProcessNameSnapshot::from_parts("a20_2_f", ""),
                120,
            )
            .expect("a20_2_f pcb");
            for pcb in [&pcb_cont, &pcb_fold_cont] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_a20_2.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_a20_2);
                p.eevdf.place(10_000_000, false);
            }
            let vr_c0 = pcb_cont.lock().eevdf.vruntime;
            let vr_f0 = pcb_fold_cont.lock().eevdf.vruntime;
            let cont_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_a20_2.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        {
                            let mut p = pcb_cont.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                            assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        }
                        {
                            let mut p = pcb_fold_cont.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                            assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        }
                        (2_500_000, 2_500_000)
                    },
                    || {},
                    || {
                        // Active staged-to-scalar fold under odd `WEIGHT_HIST_INDEX_SEQ`:
                        // MUST requeue `unresolved_segs` intact without folding mispriced vdeltas!
                        let mut p = pcb_fold_cont.lock();
                        cgroup::with_weight_hist_index_odd_seq_already_locked(|| {
                            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        });
                        assert_eq!(
                            p.exec_ext().unresolved_weight_len,
                            1,
                            "contended staged fold must requeue segment intact (A20-2 / B20-02)"
                        );
                        assert_eq!(p.exec_ext().pending_commit_gen, 0);
                        panic!("abort a20_2 contention test");
                    },
                );
            }));
            match cont_abort {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort a20_2 contention test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated a20_2 abort panic"),
            }
            {
                let mut p = pcb_cont.lock();
                cgroup::with_weight_hist_index_odd_seq(|| {
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                });
                assert!(
                    p.exec_ext().has_unresolved_weight_work(),
                    "buffered abort replay under WEIGHT_HIST contention must retain segment for retry (A20-2 / B20-02)"
                );
                assert_eq!(p.eevdf.vruntime, vr_c0);
                // Once contention clears, exact replay succeeds!
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr_c0,
                    4_000_000,
                    "post-contention replay must charge exact 4ms across 1024->512@1ms (A20-2 / B20-02)"
                );
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(p.exec_ext().weight_gen, g50_a20_2);
            }
            {
                let mut p = pcb_fold_cont.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.vruntime - vr_f0, 4_000_000);
            }

            // (22b) A20-3 / B20-03: Prior committed `1024 -> 512 @ 1 ms`
            //       reached during an aborted publication MUST install weight
            //       `512` (at `g50`, NEVER aborted `g200`) BEFORE saved-lag
            //       clamping on BOTH buffered AND scalar staged abort paths ->
            //       `vlag == -7_500_000` (NOT `-4_000_000` clamped at 1024)!
            let pcb_lag_buf = Process::try_new_pcb(
                910_673,
                0,
                ProcessNameSnapshot::from_parts("a20_3_b", ""),
                120,
            )
            .expect("a20_3_b pcb");
            let pcb_lag_scl = Process::try_new_pcb(
                910_674,
                0,
                ProcessNameSnapshot::from_parts("a20_3_s", ""),
                120,
            )
            .expect("a20_3_s pcb");
            for pcb in [&pcb_lag_buf, &pcb_lag_scl] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_a20_2.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_a20_2);
                p.eevdf.place(10_000_000, false);
            }
            let vr_lb0 = pcb_lag_buf.lock().eevdf.vruntime;
            let vr_ls0 = pcb_lag_scl.lock().eevdf.vruntime;
            let lag_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_a20_2.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_lag_buf.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        p.eevdf
                            .save_lag_for_reason(6_500_000, DequeueReason::Throttle);
                        assert_eq!(p.eevdf.vlag, -3_500_000);
                        (2_500_000, 2_500_000)
                    },
                    || {},
                    || {
                        let mut p = pcb_lag_scl.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        p.eevdf
                            .save_lag_for_reason(6_500_000, DequeueReason::Throttle);
                        assert_eq!(p.eevdf.vlag, -3_500_000);
                        panic!("abort a20_3 prior-lag test");
                    },
                );
            }));
            match lag_abort {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort a20_3 prior-lag test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated a20_3 abort panic"),
            }
            for (label, pcb, vr0) in [
                ("buffered", &pcb_lag_buf, vr_lb0),
                ("scalar", &pcb_lag_scl, vr_ls0),
            ] {
                let mut p = pcb.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.weight, 512,
                    "{label} abort replay must install reached prior committed weight 512 (A20-3 / B20-03)"
                );
                assert_eq!(
                    p.exec_ext().weight_gen,
                    g50_a20_2,
                    "{label} abort replay must advance weight_gen to prior committed g50 only (A20-3 / B20-03)"
                );
                assert_eq!(p.eevdf.vruntime - vr0, 4_000_000);
                assert_eq!(
                    p.eevdf.vlag, -7_500_000,
                    "{label} abort replay must clamp saved lag at prior committed weight 512 (-7.5ms, NOT -4ms at 1024) (A20-3 / B20-03)"
                );
            }

            // (22c) B20-04: Equal-weight transition at timestamp zero (`t == 0`,
            //       `SCHED_IDLE` weight 3) MUST NOT split `pre_zero_ns` and
            //       `[0, end_ns)` -> exact `1_024_000_000` vns across direct
            //       placed, direct unplaced, scalar staged, and pre-sample
            //       buffered paths (split produces `1_023_999_999`)!
            let cg_idle0 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B20-04 cg");
            cleanup.cgs.push(cg_idle0.id());
            let g0_idle0 = cgroup::cpu_weight_generation();
            let pcb_id_p = Process::try_new_pcb(
                910_675,
                0,
                ProcessNameSnapshot::from_parts("b20_4_p", ""),
                120,
            )
            .expect("b20_4_p pcb");
            let pcb_id_u = Process::try_new_pcb(
                910_676,
                0,
                ProcessNameSnapshot::from_parts("b20_4_u", ""),
                120,
            )
            .expect("b20_4_u pcb");
            let pcb_id_s = Process::try_new_pcb(
                910_677,
                0,
                ProcessNameSnapshot::from_parts("b20_4_s", ""),
                120,
            )
            .expect("b20_4_s pcb");
            let pcb_id_b = Process::try_new_pcb(
                910_678,
                0,
                ProcessNameSnapshot::from_parts("b20_4_b", ""),
                120,
            )
            .expect("b20_4_b pcb");
            for (pcb, unplaced) in [
                (&pcb_id_p, false),
                (&pcb_id_u, true),
                (&pcb_id_s, false),
                (&pcb_id_b, false),
            ] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_idle0.id();
                p.sched_policy = SCHED_IDLE;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_idle0);
                assert_eq!(p.eevdf.weight, 3);
                if unplaced {
                    p.eevdf.needs_vruntime_place = true;
                } else {
                    p.eevdf.place(10_000_000, false);
                }
            }
            let vr_ip0 = pcb_id_p.lock().eevdf.vruntime;
            let vr_is0 = pcb_id_s.lock().eevdf.vruntime;
            let vr_ib0 = pcb_id_b.lock().eevdf.vruntime;
            cg_idle0
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_id_b.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        (0, 0)
                    },
                    || {},
                    || {
                        let mut p = pcb_id_s.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                    },
                )
                .expect("weight 50 at t=0");
            {
                let mut p = pcb_id_p.lock();
                let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                assert_eq!(
                    p.eevdf.vruntime - vr_ip0,
                    1_024_000_000,
                    "placed SCHED_IDLE across t=0 transition must not split pre_zero_ns (B20-04)"
                );
            }
            {
                let mut p = pcb_id_u.lock();
                record_unplaced_fair_exec_at(&mut p, 3_000_000, 2_000_000);
                assert_eq!(
                    p.exec_ext().unplaced_fair_vruntime_ns,
                    1_024_000_000,
                    "unplaced SCHED_IDLE across t=0 transition must not split pre_zero_ns (B20-04)"
                );
            }
            for (label, pcb, vr0) in [
                ("scalar", &pcb_id_s, vr_is0),
                ("buffered", &pcb_id_b, vr_ib0),
            ] {
                let mut p = pcb.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    1_024_000_000,
                    "{label} staged SCHED_IDLE across t=0 transition must not split pre_zero_ns (B20-04)"
                );
            }
            // Also verify `n > 0` branch of `compute_staged_commit_and_abort_vdeltas`
            // with prior committed `t == 0` transition for `SCHED_IDLE`:
            let idle_n_gt_0 = compute_staged_commit_and_abort_vdeltas(
                cg_idle0.id(),
                g0_idle0,
                cgroup::cpu_weight_generation(),
                0,
                2_000_000,
                1_000_000,
                1_000_000,
                3,
                3,
                SCHED_IDLE,
                0,
            )
            .expect("n>0 SCHED_IDLE vdeltas");
            assert_eq!(
                idle_n_gt_0.v_commit, 1_024_000_000,
                "n>0 commit SCHED_IDLE across t=0 transition must not split pre_zero_ns (B20-04)"
            );
            assert_eq!(
                idle_n_gt_0.v_abort, 1_024_000_000,
                "n>0 abort SCHED_IDLE across t=0 transition must not split pre_zero_ns (B20-04)"
            );

            // (22d) C20-m1: Deterministic verification that `set_rt_runtime_us_inner`
            //       samples the publication clock strictly INSIDE the odd
            //       `RT_BW_CFG.seq` seqlock transaction (and completes even),
            //       both without and with preliminary full-history reconciliation!
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            {
                let seq_before = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                assert_eq!(seq_before & 1, 0, "seq must start even");
                let mut observed = alloc::vec::Vec::new();
                set_rt_runtime_us_inner(
                    0,
                    || {
                        observed.push(RT_BW_CFG.seq.load(AtomicOrdering::Acquire));
                        (30_000_000, 30_000_000)
                    },
                    || {},
                )
                .expect("non-full 5ms->0");
                let seq_after = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                assert_eq!(
                    observed.as_slice(),
                    &[seq_before.wrapping_add(1)],
                    "non-full zero-rt publication must sample strictly under odd RT_BW_CFG.seq (C20-m1)"
                );
                assert_eq!(seq_after, seq_before.wrapping_add(2));
                set_rt_runtime_us_at_with_hook(5_000, 30_100_000, || {}).expect("restore 5ms");
            }
            // Now fill all `ZERO_RT_HIST_CAP` slots so the next `5ms -> 0`
            // triggers preliminary reconciliation BEFORE publication.
            reset_rt_bandwidth_for_test();
            set_rt_runtime_us(5_000).expect("rt=5ms");
            set_rt_period_us(10_000).expect("period=10ms");
            for k in 0..ZERO_RT_HIST_CAP {
                let zs = 40_000_000 + (k as u64) * 1_000_000;
                let ze = zs + 100_000;
                set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("fill zero c20");
                set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("fill pos c20");
            }
            {
                let seq_before = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                assert_eq!(seq_before & 1, 0);
                let mut observed = alloc::vec::Vec::new();
                let recycle_ts = 40_000_000 + (ZERO_RT_HIST_CAP as u64) * 1_000_000;
                set_rt_runtime_us_inner(
                    0,
                    || {
                        observed.push(RT_BW_CFG.seq.load(AtomicOrdering::Acquire));
                        (recycle_ts, recycle_ts)
                    },
                    || {},
                )
                .expect("full-recycle 5ms->0");
                let seq_after = RT_BW_CFG.seq.load(AtomicOrdering::Acquire);
                assert_eq!(
                    observed.as_slice(),
                    &[seq_before, seq_before.wrapping_add(1)],
                    "full-history recycle must sample even for preliminary reconcile then strictly odd for publication (C20-m1)"
                );
                assert_eq!(seq_after, seq_before.wrapping_add(2));
            }
            reset_rt_bandwidth_for_test();

            // (22e) C20-m2: Discriminating direct placed & direct unplaced
            //       unsplit-rounding checks at weight `1536 -> 512 @ 1 ms`,
            //       charging `3 ms` ending at `2 ms` -> exact `3_000_000` phys
            //       and exact `3_333_333` virtual ns (split yields `3_333_332`)!
            let cg_1536 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("C20-m2 cg");
            cleanup.cgs.push(cg_1536.id());
            cg_1536
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(150),
                        ..Default::default()
                    },
                    || (100_000, 100_000),
                )
                .expect("weight 150");
            let g150_c20 = cgroup::cpu_weight_generation();
            cg_1536
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("weight 50 at 1ms");
            let pcb_1536_p = Process::try_new_pcb(
                910_679,
                0,
                ProcessNameSnapshot::from_parts("c20_m2_p", ""),
                120,
            )
            .expect("c20_m2_p pcb");
            {
                let mut p = pcb_1536_p.lock();
                p.cgroup_id = cg_1536.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(150, g150_c20);
                assert_eq!(p.eevdf.weight, 1536);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                let rem0 = p.eevdf.slice_remaining_ns;
                let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                assert_eq!(rem0 - p.eevdf.slice_remaining_ns, 3_000_000);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    3_333_333,
                    "direct placed 1536->512@1ms across t=0 must charge exact 3_333_333 vns (C20-m2)"
                );
            }
            let pcb_1536_u = Process::try_new_pcb(
                910_680,
                0,
                ProcessNameSnapshot::from_parts("c20_m2_u", ""),
                120,
            )
            .expect("c20_m2_u pcb");
            {
                let mut p = pcb_1536_u.lock();
                p.cgroup_id = cg_1536.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(150, g150_c20);
                assert_eq!(p.eevdf.weight, 1536);
                p.eevdf.needs_vruntime_place = true;
                record_unplaced_fair_exec_at(&mut p, 3_000_000, 2_000_000);
                assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 3_000_000);
                assert_eq!(
                    p.exec_ext().unplaced_fair_vruntime_ns,
                    3_333_333,
                    "direct unplaced 1536->512@1ms across t=0 must charge exact 3_333_333 vns (C20-m2)"
                );
            }
        }

        // (23) Round 22 regressions (`A21-1 / B21-02`, `A21-2 / A21-3 / B21-01`,
        //      `B21-03`, `B21-04`):
        {
            // (23a) A21-1 / B21-02: Newly arriving placed & unplaced execution
            //       while unresolved replay OR direct history collection is
            //       contended (`with_weight_hist_index_odd_seq`) MUST be
            //       retained for exact replay rather than charged at stale
            //       cached weight (6 ms total vs 5 ms mispriced; 2 ms vs 1 ms
            //       for direct placed/unplaced)!
            let cg_a21_1 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A21-1 cg");
            cleanup.cgs.push(cg_a21_1.id());
            let g0_a21_1 = cgroup::cpu_weight_generation();
            let mut g50_a21_1 = 0u64;
            cg_a21_1
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        g50_a21_1 = cgroup::cpu_weight_commit_stage();
                        (1_000_000, 1_000_000)
                    },
                )
                .expect("a21_1 weight 50 @ 1ms");
            let pcb_fresh_after_buf = Process::try_new_pcb(
                910_681,
                0,
                ProcessNameSnapshot::from_parts("a21_1_b", ""),
                120,
            )
            .expect("a21_1_b pcb");
            let pcb_direct_p = Process::try_new_pcb(
                910_682,
                0,
                ProcessNameSnapshot::from_parts("a21_1_p", ""),
                120,
            )
            .expect("a21_1_p pcb");
            let pcb_direct_u = Process::try_new_pcb(
                910_683,
                0,
                ProcessNameSnapshot::from_parts("a21_1_u", ""),
                120,
            )
            .expect("a21_1_u pcb");
            for (pcb, unplaced) in [
                (&pcb_fresh_after_buf, false),
                (&pcb_direct_p, false),
                (&pcb_direct_u, true),
            ] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_a21_1.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_a21_1);
                if unplaced {
                    p.eevdf.needs_vruntime_place = true;
                } else {
                    p.eevdf.place(10_000_000, false);
                }
            }
            let vr_fb0 = pcb_fresh_after_buf.lock().eevdf.vruntime;
            let a21_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_a21_1.set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_fresh_after_buf.lock();
                        let exp0 =
                            account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert!(!exp0);
                        assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS - 3_000_000);
                        panic!("abort a21_1 test");
                    },
                );
            }));
            match a21_abort {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort a21_1 test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated a21_1 abort panic"),
            }
            {
                let mut p = pcb_fresh_after_buf.lock();
                let exp1 = cgroup::with_weight_hist_index_odd_seq(|| {
                    account_fair_slice_update_at(&mut p, 1_000_000, 3_000_000, TICK_NS)
                });
                assert!(exp1, "3ms + 1ms must expire 4ms DEFAULT_SLICE_NS once");
                assert_eq!(p.exec_ext().unresolved_weight_len, 2);
                assert_eq!(p.eevdf.vruntime, vr_fb0);
                assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS);
                let exp_flush = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!exp_flush);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS,
                    "replaying placed segments must not double-charge physical slice (A21-1 / B21-02)"
                );
                assert_eq!(
                    p.eevdf.vruntime - vr_fb0,
                    6_000_000,
                    "fresh 1ms arriving while earlier replay is contended must replay as 2ms -> 6ms total (A21-1 / B21-02)"
                );
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(p.exec_ext().weight_gen, g50_a21_1);
            }
            // Direct placed & unplaced contention (no prior unresolved work):
            {
                let mut p = pcb_direct_p.lock();
                let vr0 = p.eevdf.vruntime;
                let rem0 = p.eevdf.slice_remaining_ns;
                cgroup::with_weight_hist_index_odd_seq(|| {
                    let _ = account_fair_slice_update_at(&mut p, 1_000_000, 3_000_000, TICK_NS);
                });
                assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                assert_eq!(p.eevdf.vruntime, vr0);
                assert_eq!(rem0 - p.eevdf.slice_remaining_ns, 1_000_000);
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(rem0 - p.eevdf.slice_remaining_ns, 1_000_000);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    2_000_000,
                    "direct placed execution under WEIGHT_HIST contention must replay at 512 -> 2ms (A21-1 / B21-02)"
                );
            }
            {
                let mut p = pcb_direct_u.lock();
                cgroup::with_weight_hist_index_odd_seq(|| {
                    record_unplaced_fair_exec_at(&mut p, 1_000_000, 3_000_000);
                });
                assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 0);
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 1_000_000);
                assert_eq!(
                    p.exec_ext().unplaced_fair_vruntime_ns,
                    2_000_000,
                    "direct unplaced execution under WEIGHT_HIST contention must replay at 512 -> 2ms (A21-1 / B21-02)"
                );
            }

            // (23b) A21-2 / A21-3 / B21-01:
            //       (i) Coincident-timestamp prior publications `2048 @ 1 ms`
            //           then `512 @ 1 ms` on aborted staged replay ending at
            //           `1 ms` MUST select `512` (latest) and preserve
            //           `vlag == -4_500_000` (NOT `-2_000_000` at 2048)!
            //       (ii) Exact-boundary + future publications `512 @ 1 ms` then
            //            `2048 @ 2 ms` on direct placed & unplaced settlement
            //            ending at `1 ms` MUST NOT acknowledge `2048 @ 2 ms`!
            let cg_coin = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A21-2 cg");
            cleanup.cgs.push(cg_coin.id());
            let g0_coin = cgroup::cpu_weight_generation();
            let mut g_coin_2 = 0u64;
            cg_coin
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("coin 200 @ 1ms");
            cg_coin
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        g_coin_2 = cgroup::cpu_weight_commit_stage();
                        (1_000_000, 1_000_000)
                    },
                )
                .expect("coin 50 @ 1ms");
            let pcb_coin_b = Process::try_new_pcb(
                910_684,
                0,
                ProcessNameSnapshot::from_parts("a21_2_b", ""),
                120,
            )
            .expect("a21_2_b pcb");
            let pcb_coin_s = Process::try_new_pcb(
                910_685,
                0,
                ProcessNameSnapshot::from_parts("a21_2_s", ""),
                120,
            )
            .expect("a21_2_s pcb");
            for pcb in [&pcb_coin_b, &pcb_coin_s] {
                let mut p = pcb.lock();
                p.cgroup_id = cg_coin.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_coin);
                p.eevdf.place(10_000_000, false);
            }
            let coin_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_coin.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(300),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_coin_b.lock();
                        let _ = account_fair_slice_update_at(&mut p, 1_000_000, 1_000_000, TICK_NS);
                        p.eevdf
                            .save_lag_for_reason(6_500_000, DequeueReason::Throttle);
                        (2_000_000, 2_000_000)
                    },
                    || {},
                    || {
                        let mut p = pcb_coin_s.lock();
                        let _ = account_fair_slice_update_at(&mut p, 1_000_000, 1_000_000, TICK_NS);
                        p.eevdf
                            .save_lag_for_reason(6_500_000, DequeueReason::Throttle);
                        panic!("abort a21_2 coin test");
                    },
                );
            }));
            match coin_abort {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort a21_2 coin test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated a21_2 abort panic"),
            }
            for (label, pcb) in [("buffered", &pcb_coin_b), ("scalar", &pcb_coin_s)] {
                let mut p = pcb.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.weight, 512,
                    "{label} coincident-timestamp abort must select latest weight 512 (A21-2 / B21-01)"
                );
                assert_eq!(p.exec_ext().weight_gen, g_coin_2);
                assert_eq!(
                    p.eevdf.vlag, -4_500_000,
                    "{label} coincident-timestamp abort must preserve -4.5ms lag at 512 (A21-2 / B21-01)"
                );
            }

            // (ii) Exact-boundary + future transition (`512 @ 1ms`, `2048 @ 2ms`):
            let cg_fut = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A21-3 cg");
            cleanup.cgs.push(cg_fut.id());
            let g0_fut = cgroup::cpu_weight_generation();
            let mut g1_fut = 0u64;
            let mut g2_fut = 0u64;
            cg_fut
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        g1_fut = cgroup::cpu_weight_commit_stage();
                        (1_000_000, 1_000_000)
                    },
                )
                .expect("fut 50 @ 1ms");
            cg_fut
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || {
                        g2_fut = cgroup::cpu_weight_commit_stage();
                        (2_000_000, 2_000_000)
                    },
                )
                .expect("fut 200 @ 2ms");
            let pcb_fut_p = Process::try_new_pcb(
                910_686,
                0,
                ProcessNameSnapshot::from_parts("a21_3_p", ""),
                120,
            )
            .expect("a21_3_p pcb");
            {
                let mut p = pcb_fut_p.lock();
                p.cgroup_id = cg_fut.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_fut);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                let _ = account_fair_slice_update_at(&mut p, 1_000_000, 1_000_000, TICK_NS);
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.exec_ext().weight_gen,
                    g1_fut,
                    "direct placed settlement ending at 1ms must NOT acknowledge future G2 @ 2ms (A21-3 / B21-01)"
                );
                assert_eq!(p.eevdf.vruntime - vr0, 1_000_000);
                // Subsequent [1ms, 3ms] MUST split at 2ms (1ms@512 + 1ms@2048 = 2.5ms) and install 2048!
                let _ = account_fair_slice_update_at(&mut p, 2_000_000, 3_000_000, TICK_NS);
                assert_eq!(p.eevdf.weight, 2048);
                assert!(p.exec_ext().weight_gen >= g2_fut);
                assert_eq!(p.eevdf.vruntime - vr0, 3_500_000);
            }
            let pcb_fut_u = Process::try_new_pcb(
                910_687,
                0,
                ProcessNameSnapshot::from_parts("a21_3_u", ""),
                120,
            )
            .expect("a21_3_u pcb");
            {
                let mut p = pcb_fut_u.lock();
                p.cgroup_id = cg_fut.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_fut);
                p.eevdf.needs_vruntime_place = true;
                record_unplaced_fair_exec_at(&mut p, 1_000_000, 1_000_000);
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.exec_ext().weight_gen,
                    g1_fut,
                    "direct unplaced settlement ending at 1ms must NOT acknowledge future G2 @ 2ms (A21-3 / B21-01)"
                );
                record_unplaced_fair_exec_at(&mut p, 2_000_000, 3_000_000);
                assert_eq!(p.eevdf.weight, 2048);
                assert_eq!(p.exec_ext().unplaced_fair_vruntime_ns, 3_500_000);
            }

            // (23c) B21-03: Reversible staged eviction (BOTH 9th-entry
            //       `WEIGHT_HIST_SLOTS` eviction AND `G + 256`
            //       `WEIGHT_GEN_PUB_MONO` wrap) MUST remain lock-free visible
            //       so scalar staged folding never computes a stale 3 ms abort
            //       charge when the 1024->512@1ms transition is temporarily
            //       evicted and rolled back!
            let cg_ev9 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B21-03 ev9 cg");
            cleanup.cgs.push(cg_ev9.id());
            let g0_ev9 = cgroup::cpu_weight_generation();
            cg_ev9
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("ev9 #1 weight 50 @ 1ms");
            for k in 0..7u64 {
                let w = (60 + k * 10) as u32;
                let ts = 10_000_000 + k * 1_000_000;
                cg_ev9
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(w),
                            ..Default::default()
                        },
                        || (ts, ts),
                    )
                    .expect("ev9 fill");
            }
            let pcb_ev9 = Process::try_new_pcb(
                910_688,
                0,
                ProcessNameSnapshot::from_parts("b21_3_9", ""),
                120,
            )
            .expect("b21_3_9 pcb");
            {
                let mut p = pcb_ev9.lock();
                p.cgroup_id = cg_ev9.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                p.apply_eevdf_weight_scale(100, g0_ev9);
                p.eevdf.place(10_000_000, false);
            }
            let vr_ev9_0 = pcb_ev9.lock().eevdf.vruntime;
            let ev9_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = cg_ev9.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(250),
                        ..Default::default()
                    },
                    || (20_000_000, 20_000_000),
                    || {},
                    || {
                        // 9th transition temporarily evicted transition #1 (`50 @ 1ms`)!
                        let mut p = pcb_ev9.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        panic!("abort b21_03 ev9 test");
                    },
                );
            }));
            match ev9_abort {
                Err(payload) => {
                    let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                        payload
                            .downcast_ref::<alloc::string::String>()
                            .map(|s| s.as_str())
                    });
                    if msg != Some("abort b21_03 ev9 test") {
                        std::panic::resume_unwind(payload);
                    }
                }
                Ok(()) => panic!("expected simulated ev9 abort panic"),
            }
            {
                let mut p = pcb_ev9.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr_ev9_0,
                    4_000_000,
                    "9th-transition reversible eviction must keep #1 (50@1ms) visible -> 4ms abort vruntime (B21-03)"
                );
                assert_eq!(p.eevdf.weight, 512);
            }

            // `G + 256` reversible timestamp eviction in `WEIGHT_GEN_PUB_MONO`
            // with deterministic collision verification and bounded retry if
            // concurrent deletion advances global generation (`B21-03 / B22-05 /
            // C22-m1`):
            let mut verified_w256_abort = false;
            for _attempt in 0..8 {
                let cg_w256 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B21-03 256 cg");
                let cg_w256_pad =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B21-03 256 pad cg");
                cleanup.cgs.push(cg_w256.id());
                cleanup.cgs.push(cg_w256_pad.id());
                let g0_w256 = cgroup::cpu_weight_generation();
                let mut g_first_256 = 0u64;
                cg_w256
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || {
                            g_first_256 = cgroup::cpu_weight_commit_stage();
                            (1_000_000, 1_000_000)
                        },
                    )
                    .expect("w256 weight 50 @ 1ms");
                let target_wrap_gen = g_first_256 + 256;
                let mut pad_iter = 0u64;
                while cgroup::cpu_weight_generation() + 1 < target_wrap_gen {
                    pad_iter += 1;
                    let w = if (pad_iter & 1) == 0 { 110 } else { 120 };
                    let ts = 5_000_000 + pad_iter * 1_000;
                    cg_w256_pad
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(w),
                                ..Default::default()
                            },
                            || (ts, ts),
                        )
                        .expect("w256 pad");
                }
                if cgroup::cpu_weight_generation() + 1 != target_wrap_gen {
                    continue;
                }
                let pcb_w256 = Process::try_new_pcb(
                    910_689,
                    0,
                    ProcessNameSnapshot::from_parts("b21_3_256", ""),
                    120,
                )
                .expect("b21_3_256 pcb");
                {
                    let mut p = pcb_w256.lock();
                    p.cgroup_id = cg_w256.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                    p.apply_eevdf_weight_scale(100, g0_w256);
                    p.eevdf.place(10_000_000, false);
                }
                let vr_w256_0 = pcb_w256.lock().eevdf.vruntime;
                let observed_wrap_gen = AtomicU64::new(0);
                let w256_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cg_w256.set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(250),
                            ..Default::default()
                        },
                        || {
                            observed_wrap_gen
                                .store(cgroup::cpu_weight_commit_stage(), AtomicOrdering::Relaxed);
                            (50_000_000, 50_000_000)
                        },
                        || {},
                        || {
                            let mut p = pcb_w256.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                            assert_ne!(p.exec_ext().pending_commit_gen, 0);
                            panic!("abort b21_03 w256 test");
                        },
                    );
                }));
                match w256_abort {
                    Err(payload) => {
                        let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                            payload
                                .downcast_ref::<alloc::string::String>()
                                .map(|s| s.as_str())
                        });
                        if msg != Some("abort b21_03 w256 test") {
                            std::panic::resume_unwind(payload);
                        }
                    }
                    Ok(()) => panic!("expected simulated w256 abort panic"),
                }
                {
                    let mut p = pcb_w256.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(
                        p.eevdf.vruntime - vr_w256_0,
                        4_000_000,
                        "G+256 reversible pub_mono wrap must keep G's committed timestamp visible -> 4ms abort vruntime (B21-03)"
                    );
                    assert_eq!(p.eevdf.weight, 512);
                }
                if observed_wrap_gen.load(AtomicOrdering::Relaxed) == target_wrap_gen {
                    verified_w256_abort = true;
                    break;
                }
            }
            assert!(
                verified_w256_abort,
                "must deterministically observe exact G+256 collision (B22-05 / C22-m1)"
            );

            // (23d) B21-04 / B22-05 / C22-m2: Mismatched same-generation
            //       publication attempts `(G, S1)` aborted (retained in scalar
            //       `pending_commit_*`) vs retry `(G, S2)` committed MUST NEVER
            //       combine into S1's scalar accumulator! Bounded retry ensures
            //       exact `gen_s2 == gen_s1` with `seq_s2 != seq_s1`.
            let mut verified_same_gen_retry = false;
            for _attempt in 0..8 {
                let cg_b21_4 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B21-04 cg");
                cleanup.cgs.push(cg_b21_4.id());
                let g0_b21_4 = cgroup::cpu_weight_generation();
                let pcb_b21_4 = Process::try_new_pcb(
                    910_690,
                    0,
                    ProcessNameSnapshot::from_parts("b21_4", ""),
                    120,
                )
                .expect("b21_4 pcb");
                {
                    let mut p = pcb_b21_4.lock();
                    p.cgroup_id = cg_b21_4.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                    p.apply_eevdf_weight_scale(100, g0_b21_4);
                    p.eevdf.place(10_000_000, false);
                }
                let vr_b21_4_0 = pcb_b21_4.lock().eevdf.vruntime;
                let gen_s1 = AtomicU64::new(0);
                let seq_s1 = AtomicU64::new(0);
                let s1_abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cg_b21_4.set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(200),
                            ..Default::default()
                        },
                        || {
                            gen_s1
                                .store(cgroup::cpu_weight_commit_stage(), AtomicOrdering::Relaxed);
                            (1_000_000, 1_000_000)
                        },
                        || {},
                        || {
                            let mut p = pcb_b21_4.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 2_000_000, 2_000_000, TICK_NS);
                            let s1 = p.exec_ext().pending_commit_seq;
                            seq_s1.store(s1, AtomicOrdering::Relaxed);
                            assert_eq!(
                                p.exec_ext().pending_commit_gen,
                                gen_s1.load(AtomicOrdering::Relaxed)
                            );
                            assert_ne!(s1, 0);
                            panic!("abort b21_04 s1");
                        },
                    );
                }));
                let gen_s1 = gen_s1.load(AtomicOrdering::Relaxed);
                let seq_s1 = seq_s1.load(AtomicOrdering::Relaxed);
                match s1_abort {
                    Err(payload) => {
                        let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                            payload
                                .downcast_ref::<alloc::string::String>()
                                .map(|s| s.as_str())
                        });
                        if msg != Some("abort b21_04 s1") {
                            std::panic::resume_unwind(payload);
                        }
                    }
                    Ok(()) => panic!("expected simulated s1 abort panic"),
                }
                let gen_s2 = AtomicU64::new(0);
                let seq_s2 = AtomicU64::new(0);
                cg_b21_4
                    .set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || {
                            gen_s2.store(cgroup::cpu_weight_commit_stage(), AtomicOrdering::Relaxed);
                            (1_000_000, 1_000_000)
                        },
                        || {},
                        || {
                            let mut p = pcb_b21_4.lock();
                            let mut vbudget = (i64::MAX / 4) as u64;
                            let _ = account_fair_slice_update_inner(
                                &mut p,
                                2_000_000,
                                2_000_000,
                                TICK_NS,
                                0,
                                &mut vbudget,
                            );
                            assert_eq!(p.exec_ext().pending_commit_seq, seq_s1);
                            assert_eq!(
                                p.exec_ext().unresolved_weight_len,
                                1,
                                "mismatched (G, S2) execution must NOT fold into retained (G, S1) scalar accumulator (B21-04)"
                            );
                            let s2 = p.exec_ext().unresolved_segs[0].pub_seq;
                            seq_s2.store(s2, AtomicOrdering::Relaxed);
                            assert_ne!(s2, 0);
                            assert_ne!(s2, seq_s1);
                        },
                    )
                    .expect("s2 commit weight 50 @ 1ms");
                {
                    let mut p = pcb_b21_4.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(
                        p.eevdf.vruntime - vr_b21_4_0,
                        5_000_000,
                        "S1 abort (2ms@1024 = 2ms) + S2 commit (1ms@1024 + 1ms@512 = 3ms) must total exact 5ms (B21-04)"
                    );
                    assert_eq!(p.eevdf.weight, 512);
                }
                let g2 = gen_s2.load(AtomicOrdering::Relaxed);
                let s2 = seq_s2.load(AtomicOrdering::Relaxed);
                if g2 == gen_s1 && s2 != 0 && s2 != seq_s1 {
                    verified_same_gen_retry = true;
                    break;
                }
            }
            assert!(
                verified_same_gen_retry,
                "must deterministically observe exact same-generation retry (G, S1) vs (G, S2) (B22-05 / C22-m2)"
            );
        }

        // (24) Round 23 regressions (`A22-1 / B22-01 / C22-M2`, `A22-2`,
        //      `A22-3`, `B22-02`, `B22-04`):
        {
            // (24a) A22-1 / B22-01 / C22-M2: Five disjoint 1 ms intervals (both
            //       placed AND unplaced) after committed `1024 -> 512 @ 1 ms`
            //       while holding `with_weight_hist_index_odd_seq` MUST overflow
            //       losslessly into `.bss` `UNRESOLVED_WEIGHT_OVERFLOW` and
            //       replay as exact `10_000_000` vns (NOT `9_000_000`),
            //       consuming physical slice once and draining cleanly!
            let cg_ovf = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A22-1 cg");
            cleanup.cgs.push(cg_ovf.id());
            let g0_ovf = cgroup::cpu_weight_generation();
            cg_ovf
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("ovf weight 50 @ 1ms");
            let pcb_ovf_p = Process::try_new_pcb(
                910_691,
                0,
                ProcessNameSnapshot::from_parts("a22_1_p", ""),
                120,
            )
            .expect("a22_1_p pcb");
            let pcb_ovf_u = Process::try_new_pcb(
                910_692,
                0,
                ProcessNameSnapshot::from_parts("a22_1_u", ""),
                120,
            )
            .expect("a22_1_u pcb");
            {
                let mut p = pcb_ovf_p.lock();
                p.cgroup_id = cg_ovf.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_ovf);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                let mut exp_count = 0u32;
                cgroup::with_weight_hist_index_odd_seq(|| {
                    for k in 0..5u64 {
                        let end_ns = 3_000_000 + k * 2_000_000;
                        if account_fair_slice_update_at(&mut p, 1_000_000, end_ns, TICK_NS) {
                            exp_count += 1;
                        }
                    }
                });
                assert_eq!(exp_count, 1, "5x 1ms must expire 4ms slice exactly once");
                assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS - 1_000_000);
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                let exp_flush = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!exp_flush);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS - 1_000_000);
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    10_000_000,
                    "5 disjoint 1ms placed intervals under contention must replay as exact 10ms (A22-1 / B22-01 / C22-M2)"
                );
                assert_eq!(p.eevdf.weight, 512);
            }
            {
                let mut p = pcb_ovf_u.lock();
                p.cgroup_id = cg_ovf.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_ovf);
                p.eevdf.needs_vruntime_place = true;
                cgroup::with_weight_hist_index_odd_seq(|| {
                    for k in 0..5u64 {
                        let end_ns = 3_000_000 + k * 2_000_000;
                        record_unplaced_fair_exec_at(&mut p, 1_000_000, end_ns);
                    }
                });
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 5_000_000);
                assert_eq!(
                    p.exec_ext().unplaced_fair_vruntime_ns,
                    10_000_000,
                    "5 disjoint 1ms unplaced intervals under contention must replay as exact 10ms (A22-1 / B22-01 / C22-M2)"
                );
                assert_eq!(p.eevdf.weight, 512);
            }
            // Also verify 5 non-pre-priceable intervals (strictly between two
            // committed transitions `1 ms` and `20 ms`, placed AND unplaced)
            // genuinely spill into `UNRESOLVED_WEIGHT_OVERFLOW` and drain
            // cleanly (`C24-m1`).
            {
                let cg_ovf2 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("C24-m1 2-tr cg");
                cleanup.cgs.push(cg_ovf2.id());
                let g0_ovf2 = cgroup::cpu_weight_generation();
                cg_ovf2
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(200),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("ovf2 200 @ 1ms");
                cg_ovf2
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || (20_000_000, 20_000_000),
                    )
                    .expect("ovf2 50 @ 20ms");
                let nices: [i8; 5] = [-2, -1, 0, 1, 2];
                {
                    let mut p = pcb_ovf_p.lock();
                    p.cgroup_id = cg_ovf2.id();
                    p.nice = 0;
                    p.apply_eevdf_weight_scale(100, g0_ovf2);
                    p.eevdf.place(10_000_000, false);
                    let vr0 = p.eevdf.vruntime;
                    let mut expected_v = 0u64;
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for (idx, &n) in nices.iter().enumerate() {
                            p.nice = n as i32;
                            let end_ns = 3_000_000 + (idx as u64) * 2_000_000;
                            let _ =
                                account_fair_slice_update_at(&mut p, 1_000_000, end_ns, TICK_NS);
                            let w_mid = effective_fair_weight(SCHED_OTHER, n, 200).max(1);
                            expected_v += calc_delta_fair(1_000_000, w_mid);
                        }
                    });
                    assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                    assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                    assert_eq!(
                        (p.eevdf.vruntime - vr0) as u64,
                        expected_v,
                        "5 non-pre-priceable placed intervals spilling to overflow pool must replay exact 200-scaled weights (C24-m1)"
                    );
                    p.nice = 0;
                }
                {
                    let mut p = pcb_ovf_u.lock();
                    p.cgroup_id = cg_ovf2.id();
                    p.nice = 0;
                    p.apply_eevdf_weight_scale(100, g0_ovf2);
                    p.eevdf.needs_vruntime_place = true;
                    p.exec_ext_mut().unplaced_fair_exec_ns = 0;
                    p.exec_ext_mut().unplaced_fair_vruntime_ns = 0;
                    let mut expected_v = 0u64;
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for (idx, &n) in nices.iter().enumerate() {
                            p.nice = n as i32;
                            let end_ns = 3_000_000 + (idx as u64) * 2_000_000;
                            record_unplaced_fair_exec_at(&mut p, 1_000_000, end_ns);
                            let w_mid = effective_fair_weight(SCHED_OTHER, n, 200).max(1);
                            expected_v += calc_delta_fair(1_000_000, w_mid);
                        }
                    });
                    assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                    assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                    assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 5_000_000);
                    assert_eq!(
                        p.exec_ext().unplaced_fair_vruntime_ns,
                        expected_v,
                        "5 non-pre-priceable unplaced intervals spilling to overflow pool must replay exact 200-scaled weights (C24-m1)"
                    );
                    p.nice = 0;
                }
            }

            // (24b) A22-2: Pre-sample buffered execution during a COMMITTED
            //       9th `WEIGHT_HIST_SLOTS` transition AND a COMMITTED `G + 256`
            //       `WEIGHT_GEN_PUB_MONO` collision MUST still observe the
            //       immediately evicted `1024 -> 512 @ 1 ms` transition after
            //       commit -> exact `4_000_000` vns (NOT `3_000_000`)!
            let cg_c9 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A22-2 c9 cg");
            cleanup.cgs.push(cg_c9.id());
            let g0_c9 = cgroup::cpu_weight_generation();
            cg_c9
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("c9 #1 weight 50 @ 1ms");
            for k in 0..7u64 {
                let w = (60 + k * 10) as u32;
                let ts = 10_000_000 + k * 1_000_000;
                cg_c9
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(w),
                            ..Default::default()
                        },
                        || (ts, ts),
                    )
                    .expect("c9 fill");
            }
            let pcb_c9 = Process::try_new_pcb(
                910_693,
                0,
                ProcessNameSnapshot::from_parts("a22_2_9", ""),
                120,
            )
            .expect("a22_2_9 pcb");
            {
                let mut p = pcb_c9.lock();
                p.cgroup_id = cg_c9.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_c9);
                p.eevdf.place(10_000_000, false);
            }
            let vr_c9_0 = pcb_c9.lock().eevdf.vruntime;
            cg_c9
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(250),
                        ..Default::default()
                    },
                    || {
                        let mut p = pcb_c9.lock();
                        let _ = account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        (20_000_000, 20_000_000)
                    },
                )
                .expect("c9 9th commit");
            {
                let mut p = pcb_c9.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr_c9_0,
                    4_000_000,
                    "committed 9th transition must preserve #1 (50@1ms) shadow for post-commit buffered replay -> 4ms (A22-2)"
                );
            }

            let mut verified_w256_commit = false;
            for _attempt in 0..8 {
                let cg_c256 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A22-2 256 cg");
                let cg_c256_pad =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A22-2 256 pad");
                cleanup.cgs.push(cg_c256.id());
                cleanup.cgs.push(cg_c256_pad.id());
                let g0_c256 = cgroup::cpu_weight_generation();
                let mut g1_c256 = 0u64;
                cg_c256
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || {
                            g1_c256 = cgroup::cpu_weight_commit_stage();
                            (1_000_000, 1_000_000)
                        },
                    )
                    .expect("c256 weight 50 @ 1ms");
                let target_wrap = g1_c256 + 256;
                let mut pad_i = 0u64;
                while cgroup::cpu_weight_generation() + 1 < target_wrap {
                    pad_i += 1;
                    let w = if (pad_i & 1) == 0 { 110 } else { 120 };
                    let ts = 5_000_000 + pad_i * 1_000;
                    cg_c256_pad
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(w),
                                ..Default::default()
                            },
                            || (ts, ts),
                        )
                        .expect("c256 pad");
                }
                if cgroup::cpu_weight_generation() + 1 != target_wrap {
                    continue;
                }
                let pcb_c256 = Process::try_new_pcb(
                    910_694,
                    0,
                    ProcessNameSnapshot::from_parts("a22_2_256", ""),
                    120,
                )
                .expect("a22_2_256 pcb");
                {
                    let mut p = pcb_c256.lock();
                    p.cgroup_id = cg_c256.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_c256);
                    p.eevdf.place(10_000_000, false);
                }
                let vr_c256_0 = pcb_c256.lock().eevdf.vruntime;
                let observed_g = AtomicU64::new(0);
                cg_c256
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(250),
                            ..Default::default()
                        },
                        || {
                            observed_g
                                .store(cgroup::cpu_weight_commit_stage(), AtomicOrdering::Relaxed);
                            let mut p = pcb_c256.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 3_000_000, 2_000_000, TICK_NS);
                            (50_000_000, 50_000_000)
                        },
                    )
                    .expect("c256 commit");
                {
                    let mut p = pcb_c256.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(
                        p.eevdf.vruntime - vr_c256_0,
                        4_000_000,
                        "committed G+256 wrap must preserve G's timestamp shadow for post-commit buffered replay -> 4ms (A22-2)"
                    );
                }
                if observed_g.load(AtomicOrdering::Relaxed) == target_wrap {
                    verified_w256_commit = true;
                    break;
                }
            }
            assert!(
                verified_w256_commit,
                "must deterministically observe exact committed G+256 collision (A22-2)"
            );

            // (24c) A22-3 + B23-05 + B23-08 + C23-m1 + B22-02:
            //       (i) Scalar prefix (`A22-3 / B23-08 / C23-m1`): initial saved
            //           lag `-3.4 ms` + `1 ms` scalar prefix (`-4.4 ms`, which
            //           WOULD clamp to `-4.0 ms` under split replay!) + trailing
            //           `target_gen == 0` crossing `[10, 11.5)` against `10.5 ms`
            //           (`2.5 ms` vns) MUST yield `-6_900_000` (split -> `-6_500_000`).
            let cg_a22_3 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A22-3 cg");
            cleanup.cgs.push(cg_a22_3.id());
            let g0_a22_3 = cgroup::cpu_weight_generation();
            let pcb_a22_3 = Process::try_new_pcb(
                910_695,
                0,
                ProcessNameSnapshot::from_parts("a22_3", ""),
                120,
            )
            .expect("a22_3 pcb");
            {
                let mut p = pcb_a22_3.lock();
                p.cgroup_id = cg_a22_3.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_a22_3);
                p.eevdf.place(10_000_000, false);
            }
            cg_a22_3
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (10_500_000, 10_500_000),
                    || {},
                    || {
                        let mut p = pcb_a22_3.lock();
                        let _ =
                            account_fair_slice_update_at(&mut p, 1_000_000, 10_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        let mut b = (i64::MAX / 4) as u64;
                        let _ = buffer_contended_committed_fair_exec(
                            &mut p, 1_500_000, 11_500_000, true, TICK_NS, &mut b,
                        )
                        .expect("buffer trailing retry seg");
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        assert_eq!(p.exec_ext().unresolved_segs[0].target_gen, 0);
                        p.eevdf
                            .save_lag_for_reason(6_600_000, DequeueReason::Throttle);
                        assert_eq!(p.eevdf.vlag, -3_400_000);
                    },
                )
                .expect("a22_3 commit 50 @ 10.5ms");
            {
                let mut p = pcb_a22_3.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_900_000,
                    "1ms scalar prefix + trailing target_gen==0 crossing segment must merge atomically -> -6.9ms (NOT split -6.5ms; A22-3 / B23-08 / C23-m1)"
                );
            }

            // (i-b) Buffered `(G, S)` prefix crossing inline/overflow boundary +
            //       trailing `target_gen == 0` crossing `[10, 11.5)` (`B23-05`):
            //       5x 200 us pre-boundary buffered `(G, S)` segments (4 inline
            //       + 1 overflow, totaling 1 ms at weight 1024) + trailing
            //       `target_gen == 0` `[10, 11.5)` in overflow MUST merge in ONE
            //       atomic batch -> `-6_900_000` (NOT split `-6_500_000`)!
            let cg_b23_5 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-05 cg");
            cleanup.cgs.push(cg_b23_5.id());
            let g0_b23_5 = cgroup::cpu_weight_generation();
            let pcb_b23_5 = Process::try_new_pcb(
                910_698,
                0,
                ProcessNameSnapshot::from_parts("b23_5", ""),
                120,
            )
            .expect("b23_5 pcb");
            {
                let mut p = pcb_b23_5.lock();
                p.cgroup_id = cg_b23_5.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_b23_5);
                p.eevdf.place(10_000_000, false);
            }
            cg_b23_5
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || {
                        // Before staged `pub_mono_ns` is published: buffer 5
                        // disjoint 200 us pre-boundary `(G, S)` segments
                        // (4 inline + 1 overflow, total 1 ms).
                        let mut p = pcb_b23_5.lock();
                        for k in 0..5u64 {
                            let end_ns = 8_200_000 + k * 400_000;
                            let _ = account_fair_slice_update_at(&mut p, 200_000, end_ns, TICK_NS);
                        }
                        assert_eq!(p.exec_ext().pending_commit_gen, 0);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                        (10_500_000, 10_500_000)
                    },
                    || {},
                    || {
                        // Append trailing `target_gen == 0` crossing `[10, 11.5)`
                        // into overflow behind the 5 `(G, S)` segments, then save
                        // `-3.4 ms` lag.
                        let mut p = pcb_b23_5.lock();
                        let mut b = (i64::MAX / 4) as u64;
                        let _ = buffer_contended_committed_fair_exec(
                            &mut p, 1_500_000, 11_500_000, true, TICK_NS, &mut b,
                        )
                        .expect("buffer trailing retry seg in overflow");
                        p.eevdf
                            .save_lag_for_reason(6_600_000, DequeueReason::Throttle);
                        assert_eq!(p.eevdf.vlag, -3_400_000);
                    },
                )
                .expect("b23_5 commit 50 @ 10.5ms");
            {
                let mut p = pcb_b23_5.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_900_000,
                    "buffered (G,S) prefix crossing inline/overflow + trailing target_gen==0 must merge atomically -> -6.9ms (NOT split -6.5ms; B23-05)"
                );
            }

            // (ii) B22-02: Active scalar `(G, S)` + migrate to unaffected cg +
            //      4 noncontiguous `target_gen == 0` intervals + migrate back +
            //      5th interval during active `(G, S)` MUST NOT finalize active
            //      scalar as aborted!
            let cg_b22_2_aff =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B22-02 aff cg");
            let cg_b22_2_unaff =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B22-02 unaff cg");
            cleanup.cgs.push(cg_b22_2_aff.id());
            cleanup.cgs.push(cg_b22_2_unaff.id());
            let g0_b22_2 = cgroup::cpu_weight_generation();
            let pcb_b22_2 = Process::try_new_pcb(
                910_696,
                0,
                ProcessNameSnapshot::from_parts("b22_2", ""),
                120,
            )
            .expect("b22_2 pcb");
            {
                let mut p = pcb_b22_2.lock();
                p.cgroup_id = cg_b22_2_aff.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_b22_2);
                p.eevdf.place(10_000_000, false);
            }
            let vr_b22_2_0 = pcb_b22_2.lock().eevdf.vruntime;
            cg_b22_2_aff
                .set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                    || {},
                    || {
                        let mut p = pcb_b22_2.lock();
                        let _ = account_fair_slice_update_at(&mut p, 1_000_000, 2_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        p.cgroup_id = cg_b22_2_unaff.id();
                        for k in 0..4u64 {
                            let end_ns = 4_000_000 + k * 2_000_000;
                            let _ =
                                account_fair_slice_update_at(&mut p, 1_000_000, end_ns, TICK_NS);
                        }
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        p.cgroup_id = cg_b22_2_aff.id();
                        let _ =
                            account_fair_slice_update_at(&mut p, 1_000_000, 13_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                    },
                )
                .expect("b22_2 commit 50 @ 1ms");
            {
                let mut p = pcb_b22_2.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                assert_eq!(
                    p.eevdf.vruntime - vr_b22_2_0,
                    8_000_000,
                    "active scalar must NOT be finalized as aborted on 5th-segment overflow -> exact 8ms (B22-02)"
                );
                assert_eq!(p.eevdf.weight, 512);
            }

            // (24d) B22-04: Direct multi-segment placed accounting across 5
            //       extreme `2^61`-ns intervals with alternating weights
            //       1024 <-> 512 MUST share ONE `i64::MAX / 4` virtual-runtime
            //       budget and NEVER wrap `vruntime_before()`!
            let cg_sat = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B22-04 cg");
            cleanup.cgs.push(cg_sat.id());
            let g0_sat = cgroup::cpu_weight_generation();
            let seg_huge: u64 = 1u64 << 61;
            for k in 1..=4u64 {
                let w = if (k & 1) == 1 { 50 } else { 100 };
                let ts = seg_huge.saturating_mul(k);
                cg_sat
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(w),
                            ..Default::default()
                        },
                        || (ts, ts),
                    )
                    .expect("sat transition");
            }
            let pcb_sat_dir = Process::try_new_pcb(
                910_697,
                0,
                ProcessNameSnapshot::from_parts("b22_4", ""),
                120,
            )
            .expect("b22_4 pcb");
            {
                let mut p = pcb_sat_dir.lock();
                p.cgroup_id = cg_sat.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_sat);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                let total_end = seg_huge.saturating_mul(5);
                let _ = account_fair_slice_update_at(&mut p, total_end, total_end, TICK_NS);
                assert_eq!(
                    p.eevdf.vruntime.wrapping_sub(vr0),
                    i64::MAX / 4,
                    "direct multi-segment saturation must share a single i64::MAX/4 budget (B22-04)"
                );
                assert!(
                    vruntime_before(vr0, p.eevdf.vruntime),
                    "direct multi-segment saturation must preserve vruntime_before monotonicity (B22-04)"
                );
                assert_eq!(p.eevdf.weight, 1024);
            }

            // Helper to fill raw non-pre-priceable `target_gen == 0` segments
            // using a dedicated 2-transition cgroup (`1 ms` and `20 ms`).
            let cg_raw_hog =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("raw hog 2-tr cg");
            cleanup.cgs.push(cg_raw_hog.id());
            let g0_raw_hog = cgroup::cpu_weight_generation();
            cg_raw_hog
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("raw hog t1");
            cg_raw_hog
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (20_000_000, 20_000_000),
                )
                .expect("raw hog t2");
            let assert_expected_panic =
                |res: Result<(), alloc::boxed::Box<dyn core::any::Any + Send>>, expected: &str| {
                    match res {
                        Err(payload) => {
                            let msg = payload.downcast_ref::<&str>().copied().or_else(|| {
                                payload
                                    .downcast_ref::<alloc::string::String>()
                                    .map(|s| s.as_str())
                            });
                            if msg != Some(expected) {
                                std::panic::resume_unwind(payload);
                            }
                        }
                        Ok(()) => panic!("expected simulated panic `{expected}`"),
                    }
                };

            // (24e) B23-02 / C23-M1: Dropping a PCB with undrained overflow
            //       nodes MUST release the entire overflow chain and decrement
            //       `UNRESOLVED_WEIGHT_PENDING_TASKS` back to baseline!
            {
                let free0 = unresolved_weight_overflow_free_count();
                let pending0 = unresolved_weight_pending_count();
                {
                    let pcb_drop = Process::try_new_pcb(
                        910_699,
                        0,
                        ProcessNameSnapshot::from_parts("b23_2_drop", ""),
                        120,
                    )
                    .expect("b23_2_drop pcb");
                    let mut p = pcb_drop.lock();
                    p.cgroup_id = cg_raw_hog.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_raw_hog);
                    p.eevdf.place(10_000_000, false);
                    let mut b = (i64::MAX / 4) as u64;
                    for _ in 0..6 {
                        let _ = buffer_contended_committed_fair_exec(
                            &mut p, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                        )
                        .expect("fill 4 inline + 2 overflow");
                    }
                    assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                    assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                    assert_eq!(unresolved_weight_overflow_free_count(), free0 - 2);
                    assert_eq!(unresolved_weight_pending_count(), pending0 + 1);
                }
                assert_eq!(
                    unresolved_weight_overflow_free_count(),
                    free0,
                    "dropping PCB with undrained overflow work must return all overflow nodes (B23-02 / C23-M1)"
                );
                assert_eq!(
                    unresolved_weight_pending_count(),
                    pending0,
                    "dropping PCB with undrained overflow work must restore pending-task count (B23-02 / C23-M1)"
                );
            }

            // (24f) B23-03 / C23-M2:
            //       (i) 517 disjoint 1 ms placed AND unplaced intervals after
            //           `1024 -> 512 @ 1 ms` under `with_weight_hist_index_odd_seq`
            //           MUST replay as exact `1_034_000_000` vns (1,034 ms, NOT 1,033 ms)!
            //       (ii) With ALL 512 shared overflow nodes occupied by another
            //            PCB, a target PCB with 4 non-coalescible `nice`-varied
            //            inline segments + a 5th non-coalescible `nice`-varied
            //            segment (placed AND unplaced) MUST NOT fall back to
            //            stale cached weight, MUST consume physical slice once,
            //            and MUST recover full pool capacity when the holder drops!
            {
                let free0 = unresolved_weight_overflow_free_count();
                let pending0 = unresolved_weight_pending_count();
                // (i) 517 disjoint placed & unplaced intervals
                let pcb_517_p = Process::try_new_pcb(
                    910_700,
                    0,
                    ProcessNameSnapshot::from_parts("b23_3_517p", ""),
                    120,
                )
                .expect("b23_3_517p");
                {
                    let mut p = pcb_517_p.lock();
                    p.cgroup_id = cg_ovf.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_ovf);
                    p.eevdf.place(10_000_000, false);
                    let vr0 = p.eevdf.vruntime;
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for k in 0..517u64 {
                            let end_ns = 3_000_000 + k * 2_000_000;
                            let _ =
                                account_fair_slice_update_at(&mut p, 1_000_000, end_ns, TICK_NS);
                        }
                    });
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert_eq!(
                        p.eevdf.vruntime - vr0,
                        1_034_000_000,
                        "517 disjoint 1ms placed intervals under contention must yield exact 1034ms (B23-03 / C23-M2)"
                    );
                }
                let pcb_517_u = Process::try_new_pcb(
                    910_701,
                    0,
                    ProcessNameSnapshot::from_parts("b23_3_517u", ""),
                    120,
                )
                .expect("b23_3_517u");
                {
                    let mut p = pcb_517_u.lock();
                    p.cgroup_id = cg_ovf.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_ovf);
                    p.eevdf.needs_vruntime_place = true;
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for k in 0..517u64 {
                            let end_ns = 3_000_000 + k * 2_000_000;
                            record_unplaced_fair_exec_at(&mut p, 1_000_000, end_ns);
                        }
                    });
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 517_000_000);
                    assert_eq!(
                        p.exec_ext().unplaced_fair_vruntime_ns,
                        1_034_000_000,
                        "517 disjoint 1ms unplaced intervals under contention must yield exact 1034ms (B23-03 / C23-M2)"
                    );
                }
                // (ii) Global 512-node shared pool completely exhausted by another PCB
                {
                    let pcb_hog = Process::try_new_pcb(
                        910_702,
                        0,
                        ProcessNameSnapshot::from_parts("b23_3_hog", ""),
                        120,
                    )
                    .expect("b23_3_hog");
                    {
                        let mut h = pcb_hog.lock();
                        h.cgroup_id = cg_raw_hog.id();
                        h.sched_policy = SCHED_OTHER;
                        h.apply_eevdf_weight_scale(100, g0_raw_hog);
                        h.eevdf.place(10_000_000, false);
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..(4 + free0) {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut h, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                            )
                            .expect("exhaust shared overflow pool");
                        }
                        assert_eq!(unresolved_weight_overflow_free_count(), 0);
                    }
                    // Target placed PCB: 4 raw non-pre-priceable inline slots
                    // (`cg_raw_hog` `[4..5]` x4 = 2 ms @ 2048) + 5th post-boundary
                    // interval on `cg_ovf` (`1024 -> 512 @ 1 ms`) hits exhausted pool!
                    let pcb_exh_p = Process::try_new_pcb(
                        910_703,
                        0,
                        ProcessNameSnapshot::from_parts("b23_3_exhp", ""),
                        120,
                    )
                    .expect("b23_3_exhp");
                    {
                        let mut p = pcb_exh_p.lock();
                        p.cgroup_id = cg_raw_hog.id();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(100, g0_raw_hog);
                        p.eevdf.place(10_000_000, false);
                        let vr0 = p.eevdf.vruntime;
                        let mut b = (i64::MAX / 4) as u64;
                        let mut exp_count = 0u32;
                        for _ in 0..4 {
                            if buffer_contended_committed_fair_exec(
                                &mut p, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                            )
                            .expect("fill 4 raw inline placed")
                            {
                                exp_count += 1;
                            }
                        }
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        p.cgroup_id = cg_ovf.id();
                        p.nice = 2;
                        p.apply_eevdf_weight_scale(100, g0_ovf);
                        cgroup::with_weight_hist_index_odd_seq(|| {
                            if account_fair_slice_update_at(&mut p, 1_000_000, 3_000_000, TICK_NS) {
                                exp_count += 1;
                            }
                        });
                        assert_eq!(
                            exp_count, 1,
                            "5x 1ms must consume physical slice once even on pool exhaustion"
                        );
                        assert_eq!(p.eevdf.slice_remaining_ns, DEFAULT_SLICE_NS - 1_000_000);
                        let exp_flush = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(!exp_flush);
                        let expected_v = 2_000_000
                            + calc_delta_fair(
                                1_000_000,
                                effective_fair_weight(SCHED_OTHER, 2, 50).max(1),
                            );
                        assert_eq!(
                            (p.eevdf.vruntime - vr0) as u64,
                            expected_v,
                            "placed accounting under exhausted shared overflow pool must not fall back to stale weight (B23-03 / C23-M2)"
                        );
                        p.nice = 0;
                    }
                    // Target unplaced PCB: 4 raw non-pre-priceable inline slots
                    // + 5th post-boundary interval hits exhausted pool!
                    let pcb_exh_u = Process::try_new_pcb(
                        910_704,
                        0,
                        ProcessNameSnapshot::from_parts("b23_3_exhu", ""),
                        120,
                    )
                    .expect("b23_3_exhu");
                    {
                        let mut p = pcb_exh_u.lock();
                        p.cgroup_id = cg_raw_hog.id();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(100, g0_raw_hog);
                        p.eevdf.needs_vruntime_place = true;
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..4 {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut p, 1_000_000, 5_000_000, false, TICK_NS, &mut b,
                            )
                            .expect("fill 4 raw inline unplaced");
                        }
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        p.cgroup_id = cg_ovf.id();
                        p.nice = 2;
                        p.apply_eevdf_weight_scale(100, g0_ovf);
                        cgroup::with_weight_hist_index_odd_seq(|| {
                            record_unplaced_fair_exec_at(&mut p, 1_000_000, 3_000_000);
                        });
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert_eq!(p.exec_ext().unplaced_fair_exec_ns, 5_000_000);
                        let expected_v = 2_000_000
                            + calc_delta_fair(
                                1_000_000,
                                effective_fair_weight(SCHED_OTHER, 2, 50).max(1),
                            );
                        assert_eq!(
                            p.exec_ext().unplaced_fair_vruntime_ns,
                            expected_v,
                            "unplaced accounting under exhausted shared overflow pool must not fall back to stale weight (B23-03 / C23-M2)"
                        );
                        p.nice = 0;
                    }
                }
                assert_eq!(unresolved_weight_overflow_free_count(), free0);
                assert_eq!(unresolved_weight_pending_count(), pending0);
            }

            // (24g) B23-01 (BLOCKER): With all 512 shared overflow slots
            //       occupied by another PCB AND `p` holding 4 raw non-pre-priceable
            //       `target_gen == 0` inline segments, interrupting `p`'s own
            //       weight publication after staged `pub_mono_ns` becomes
            //       visible MUST make immediate bounded progress (ZERO
            //       deadlock!) and preserve exact virtual service!
            {
                let free0 = unresolved_weight_overflow_free_count();
                let pending0 = unresolved_weight_pending_count();
                let cg_b23_1 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-01 cg");
                let cg_b23_1_other =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-01 other");
                cleanup.cgs.push(cg_b23_1.id());
                cleanup.cgs.push(cg_b23_1_other.id());
                let g0_b23_1 = cgroup::cpu_weight_generation();
                // Two unrelated transitions at 1 ms and 20 ms so raw inline
                // segments `[2..8]` cannot be pre-priced before `G` stages!
                cg_b23_1_other
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(150),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("b23_1 other t1");
                cg_b23_1_other
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(80),
                            ..Default::default()
                        },
                        || (20_000_000, 20_000_000),
                    )
                    .expect("b23_1 other t2");
                {
                    let pcb_hog = Process::try_new_pcb(
                        910_705,
                        0,
                        ProcessNameSnapshot::from_parts("b23_1_hog", ""),
                        120,
                    )
                    .expect("b23_1_hog");
                    {
                        let mut h = pcb_hog.lock();
                        h.cgroup_id = cg_raw_hog.id();
                        h.sched_policy = SCHED_OTHER;
                        h.apply_eevdf_weight_scale(100, g0_raw_hog);
                        h.eevdf.place(10_000_000, false);
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..(4 + free0) {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut h, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                            )
                            .expect("exhaust overflow for B23-01");
                        }
                        assert_eq!(unresolved_weight_overflow_free_count(), 0);
                    }
                    let pcb_pub = Process::try_new_pcb(
                        910_706,
                        0,
                        ProcessNameSnapshot::from_parts("b23_1_pub", ""),
                        120,
                    )
                    .expect("b23_1_pub");
                    let vr0 = {
                        let mut p = pcb_pub.lock();
                        p.cgroup_id = cg_b23_1.id();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(100, g0_b23_1);
                        p.eevdf.place(10_000_000, false);
                        let vr = p.eevdf.vruntime;
                        // Pre-populate 4 raw `target_gen == 0` inline segments
                        // at `[1..2], [3..4], [5..6], [7..8]`.
                        let mut b = (i64::MAX / 4) as u64;
                        for k in 0..4u64 {
                            p.nice = (k as i32) - 2;
                            p.apply_eevdf_weight_scale(100, g0_b23_1);
                            let end_ns = 2_000_000 + k * 2_000_000;
                            let _ = buffer_contended_committed_fair_exec(
                                &mut p, 1_000_000, end_ns, true, TICK_NS, &mut b,
                            )
                            .expect("fill 4 inline target_gen==0");
                        }
                        p.nice = 0;
                        p.apply_eevdf_weight_scale(100, g0_b23_1);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        assert_eq!(p.exec_ext().unresolved_segs[0].target_gen, 0);
                        assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                        vr
                    };
                    let mut expected_v = 0u64;
                    for k in 0..4i8 {
                        let w = effective_fair_weight(SCHED_OTHER, k - 2, 100).max(1);
                        expected_v += calc_delta_fair(1_000_000, w);
                    }
                    // 5th segment `[11..12]` after staged `pub_mono_ns = 10 ms` at weight 512 -> 2 ms.
                    expected_v += calc_delta_fair(1_000_000, 512);
                    cg_b23_1
                        .set_limit_with_clock_and_hooks(
                            CgroupLimits {
                                cpu_weight: Some(50),
                                ..Default::default()
                            },
                            || (10_000_000, 10_000_000),
                            || {},
                            || {
                                // Simulate timer IRQ interrupting the publisher
                                // itself after staged `pub_mono_ns` is visible!
                                let mut p = pcb_pub.lock();
                                let _ = account_fair_slice_update_at(
                                    &mut p, 1_000_000, 12_000_000, TICK_NS,
                                );
                            },
                        )
                        .expect("b23_1 commit 50 @ 10ms");
                    {
                        let mut p = pcb_pub.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(!p.exec_ext().has_unresolved_weight_work());
                        assert_eq!(
                            (p.eevdf.vruntime - vr0) as u64,
                            expected_v,
                            "interrupted publisher with full inline+overflow must complete without deadlock and keep exact vruntime (B23-01)"
                        );
                        assert_eq!(p.eevdf.weight, 512);
                    }
                }
                assert_eq!(unresolved_weight_overflow_free_count(), free0);
                assert_eq!(unresolved_weight_pending_count(), pending0);
            }

            // (24h) B23-04 / C23-m2 / A24-8 / B24-08 / C24-m2: Active staged
            //       inline-to-scalar folding MUST keep `UNRESOLVED_WEIGHT_PENDING_TASKS`
            //       balanced across commit, abort, and PCB drop, validating
            //       exact panic payloads and asserting invariants outside `catch_unwind`!
            {
                let pending0 = unresolved_weight_pending_count();
                let cg_b23_4 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-04 cg");
                cleanup.cgs.push(cg_b23_4.id());
                let g0_b23_4 = cgroup::cpu_weight_generation();

                // (1) Active fold -> commit -> flush
                {
                    let pcb = Process::try_new_pcb(
                        910_707,
                        0,
                        ProcessNameSnapshot::from_parts("b23_4_com", ""),
                        120,
                    )
                    .expect("b23_4_com");
                    {
                        let mut p = pcb.lock();
                        p.cgroup_id = cg_b23_4.id();
                        p.sched_policy = SCHED_OTHER;
                        p.apply_eevdf_weight_scale(100, g0_b23_4);
                        p.eevdf.place(10_000_000, false);
                    }
                    cg_b23_4
                        .set_limit_with_clock_and_hooks(
                            CgroupLimits {
                                cpu_weight: Some(50),
                                ..Default::default()
                            },
                            || {
                                let mut p = pcb.lock();
                                let _ = account_fair_slice_update_at(
                                    &mut p, 1_000_000, 2_000_000, TICK_NS,
                                );
                                assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                                assert_eq!(p.exec_ext().pending_commit_gen, 0);
                                assert_eq!(unresolved_weight_pending_count(), pending0 + 1);
                                (1_000_000, 1_000_000)
                            },
                            || {},
                            || {
                                // Trigger active inline-to-scalar fold while staged!
                                let mut p = pcb.lock();
                                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                                assert_eq!(p.exec_ext().unresolved_weight_len, 0);
                                assert_ne!(p.exec_ext().pending_commit_gen, 0);
                                assert_eq!(
                                    unresolved_weight_pending_count(),
                                    pending0 + 1,
                                    "active inline-to-scalar fold must not double-increment pending count (B23-04 / C23-m2)"
                                );
                            },
                        )
                        .expect("b23_4 commit");
                    let mut p = pcb.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(unresolved_weight_pending_count(), pending0);
                }

                // (2) Active fold -> abort -> flush
                {
                    let g_pre = cgroup::cpu_weight_generation();
                    let pcb = Process::try_new_pcb(
                        910_708,
                        0,
                        ProcessNameSnapshot::from_parts("b23_4_ab", ""),
                        120,
                    )
                    .expect("b23_4_ab");
                    {
                        let mut p = pcb.lock();
                        p.cgroup_id = cg_b23_4.id();
                        p.sched_policy = SCHED_OTHER;
                        p.apply_eevdf_weight_scale(50, g_pre);
                        p.eevdf.place(10_000_000, false);
                    }
                    let observed_pending_ab = AtomicUsize::new(usize::MAX);
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = cg_b23_4.set_limit_with_clock_and_hooks(
                            CgroupLimits {
                                cpu_weight: Some(200),
                                ..Default::default()
                            },
                            || {
                                let mut p = pcb.lock();
                                let _ = account_fair_slice_update_at(
                                    &mut p, 1_000_000, 4_000_000, TICK_NS,
                                );
                                (3_000_000, 3_000_000)
                            },
                            || {},
                            || {
                                let mut p = pcb.lock();
                                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                                observed_pending_ab.store(
                                    unresolved_weight_pending_count(),
                                    AtomicOrdering::Relaxed,
                                );
                                panic!("abort after active inline-to-scalar fold");
                            },
                        );
                    }));
                    assert_expected_panic(res, "abort after active inline-to-scalar fold");
                    assert_eq!(
                        observed_pending_ab.load(AtomicOrdering::Relaxed),
                        pending0 + 1
                    );
                    let mut p = pcb.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert!(!p.exec_ext().has_unresolved_weight_work());
                    assert_eq!(unresolved_weight_pending_count(), pending0);
                }

                // (3) Active fold -> abort -> drop PCB without flushing
                {
                    let g_pre = cgroup::cpu_weight_generation();
                    let observed_pending_dr = AtomicUsize::new(usize::MAX);
                    {
                        let pcb = Process::try_new_pcb(
                            910_709,
                            0,
                            ProcessNameSnapshot::from_parts("b23_4_dr", ""),
                            120,
                        )
                        .expect("b23_4_dr");
                        {
                            let mut p = pcb.lock();
                            p.cgroup_id = cg_b23_4.id();
                            p.sched_policy = SCHED_OTHER;
                            p.apply_eevdf_weight_scale(50, g_pre);
                            p.eevdf.place(10_000_000, false);
                        }
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let _ = cg_b23_4.set_limit_with_clock_and_hooks(
                                CgroupLimits {
                                    cpu_weight: Some(200),
                                    ..Default::default()
                                },
                                || {
                                    let mut p = pcb.lock();
                                    let _ = account_fair_slice_update_at(
                                        &mut p, 1_000_000, 6_000_000, TICK_NS,
                                    );
                                    (5_000_000, 5_000_000)
                                },
                                || {},
                                || {
                                    let mut p = pcb.lock();
                                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                                    observed_pending_dr.store(
                                        unresolved_weight_pending_count(),
                                        AtomicOrdering::Relaxed,
                                    );
                                    panic!("abort before PCB drop");
                                },
                            );
                        }));
                        assert_expected_panic(res, "abort before PCB drop");
                    }
                    assert_eq!(
                        observed_pending_dr.load(AtomicOrdering::Relaxed),
                        pending0 + 1
                    );
                    assert_eq!(unresolved_weight_pending_count(), pending0);
                }
            }

            // (24i) B23-06 / B24-07 / C24-m3 / A24-4 / B24-06: Aborting a
            //       subsequent wrap publication MUST keep previously committed
            //       shadows visible BOTH during staging AND after rollback!
            {
                // (i) Per-cgroup ring: commit 9 transitions (T1 = 50 @ 1ms),
                //     then stage & abort T10 -> T1 shadow MUST remain visible
                //     DURING T10 staging (accounting `[0, 2ms)` -> exact `3ms`)
                //     AND after T10 rollback!
                let cg_w10 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-06 w10");
                cleanup.cgs.push(cg_w10.id());
                let g0_w10 = cgroup::cpu_weight_generation();
                cg_w10
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("T1");
                for step in 2..=9u64 {
                    let w = 60 + (step as u32) * 10;
                    let ts = 10_000_000 + step * 1_000_000;
                    cg_w10
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(w),
                                ..Default::default()
                            },
                            || (ts, ts),
                        )
                        .expect("T2..T9");
                }
                let g9 = cgroup::cpu_weight_generation();
                let pcb_t10 = Process::try_new_pcb(
                    910_712,
                    0,
                    ProcessNameSnapshot::from_parts("a24_4_t10", ""),
                    120,
                )
                .expect("a24_4_t10 pcb");
                let vr_t10_0 = {
                    let mut p = pcb_t10.lock();
                    p.cgroup_id = cg_w10.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_w10);
                    p.eevdf.place(10_000_000, false);
                    p.eevdf.vruntime
                };
                let ab_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cg_w10.set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(300),
                            ..Default::default()
                        },
                        || (30_000_000, 30_000_000),
                        || {},
                        || {
                            // Account `[0, 2ms)` DURING T10 staging (A24-4 / B24-06)!
                            let mut p = pcb_t10.lock();
                            let _ =
                                account_fair_slice_update_at(&mut p, 2_000_000, 2_000_000, TICK_NS);
                            panic!("abort T10 after committed T9 wrap");
                        },
                    );
                }));
                assert_expected_panic(ab_res, "abort T10 after committed T9 wrap");
                {
                    let mut p = pcb_t10.lock();
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    assert_eq!(
                        p.eevdf.vruntime - vr_t10_0,
                        3_000_000,
                        "accounting [0, 2ms) DURING T10 staging must still see T1 (50@1ms) -> exact 3ms (A24-4 / B24-06)"
                    );
                }
                let mut trs = [cgroup::WeightTransition::default(); 16];
                let (n, complete) =
                    cgroup::try_collect_weight_transitions_after(cg_w10.id(), g0_w10, g9, &mut trs)
                        .expect("collect after T10 abort");
                assert!(
                    complete,
                    "T10 abort must restore committed T9's completeness shadow (B23-06)"
                );
                assert_eq!(n, 9);
                assert_eq!(trs[0].new_scale, 50);
                assert_eq!(trs[0].pub_mono_ns, 1_000_000);

                // (ii) Timestamp ring: commit G (@ 1ms) -> commit G+256 (@ 20ms)
                //      -> stage & abort G+512 -> BOTH G+256 AND G remain visible
                //      DURING G+512 staging AND after abort (B23-06 / B24-07 /
                //      C24-m3 / A24-4 / B24-06)!
                let cg_w512 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-06 w512");
                let cg_w512_pad =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-06 pad");
                cleanup.cgs.push(cg_w512.id());
                cleanup.cgs.push(cg_w512_pad.id());
                let mut verified_w512_abort = false;
                for attempt in 0..8u32 {
                    let g_first_atom = AtomicU64::new(0);
                    cg_w512
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(50 + attempt * 2),
                                ..Default::default()
                            },
                            || {
                                g_first_atom.store(
                                    cgroup::cpu_weight_commit_stage(),
                                    AtomicOrdering::Relaxed,
                                );
                                (1_000_000, 1_000_000)
                            },
                        )
                        .expect("G commit");
                    let g_first = g_first_atom.load(AtomicOrdering::Relaxed);
                    let g_256 = g_first + 256;
                    let mut pad_i = 0u64;
                    while cgroup::cpu_weight_generation() + 1 < g_256 {
                        pad_i += 1;
                        let w = if (pad_i & 1) == 0 { 110 } else { 120 };
                        let ts = 2_000_000 + pad_i * 1_000;
                        cg_w512_pad
                            .set_limit_with_clock(
                                CgroupLimits {
                                    cpu_weight: Some(w),
                                    ..Default::default()
                                },
                                || (ts, ts),
                            )
                            .expect("pad to G+256");
                    }
                    if cgroup::cpu_weight_generation() + 1 != g_256 {
                        continue;
                    }
                    let g_256_atom = AtomicU64::new(0);
                    cg_w512
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(150 + attempt * 2),
                                ..Default::default()
                            },
                            || {
                                g_256_atom.store(
                                    cgroup::cpu_weight_commit_stage(),
                                    AtomicOrdering::Relaxed,
                                );
                                (20_000_000, 20_000_000)
                            },
                        )
                        .expect("G+256 commit");
                    if g_256_atom.load(AtomicOrdering::Relaxed) != g_256 {
                        continue;
                    }
                    let g_512 = g_first + 512;
                    while cgroup::cpu_weight_generation() + 1 < g_512 {
                        pad_i += 1;
                        let w = if (pad_i & 1) == 0 { 110 } else { 120 };
                        let ts = 21_000_000 + pad_i * 1_000;
                        cg_w512_pad
                            .set_limit_with_clock(
                                CgroupLimits {
                                    cpu_weight: Some(w),
                                    ..Default::default()
                                },
                                || (ts, ts),
                            )
                            .expect("pad to G+512");
                    }
                    if cgroup::cpu_weight_generation() + 1 != g_512 {
                        continue;
                    }
                    let observed_512 = AtomicU64::new(0);
                    let staged_saw_g_first = AtomicU64::new(0);
                    let staged_saw_g_256 = AtomicU64::new(0);
                    let ab_512 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = cg_w512.set_limit_with_clock_and_hooks(
                            CgroupLimits {
                                cpu_weight: Some(250 + attempt * 2),
                                ..Default::default()
                            },
                            || {
                                observed_512.store(
                                    cgroup::cpu_weight_commit_stage(),
                                    AtomicOrdering::Relaxed,
                                );
                                (40_000_000, 40_000_000)
                            },
                            || {},
                            || {
                                staged_saw_g_first.store(
                                    cgroup::weight_gen_pub_mono_ns(g_first).unwrap_or(0),
                                    AtomicOrdering::Relaxed,
                                );
                                staged_saw_g_256.store(
                                    cgroup::weight_gen_pub_mono_ns(g_256).unwrap_or(0),
                                    AtomicOrdering::Relaxed,
                                );
                                panic!("abort G+512 after committed G+256");
                            },
                        );
                    }));
                    assert_expected_panic(ab_512, "abort G+512 after committed G+256");
                    if observed_512.load(AtomicOrdering::Relaxed) != g_512 {
                        continue;
                    }
                    assert_eq!(
                        staged_saw_g_first.load(AtomicOrdering::Relaxed),
                        1_000_000,
                        "G timestamp shadow must remain visible DURING G+512 staging (A24-4 / B24-06)"
                    );
                    assert_eq!(
                        staged_saw_g_256.load(AtomicOrdering::Relaxed),
                        20_000_000,
                        "G+256 timestamp must remain visible DURING G+512 staging (A24-4 / B24-06)"
                    );
                    assert_eq!(
                        cgroup::weight_gen_pub_mono_ns(g_256),
                        Some(20_000_000),
                        "aborting G+512 must preserve committed G+256 timestamp (B23-06)"
                    );
                    assert_eq!(
                        cgroup::weight_gen_pub_mono_ns(g_first),
                        Some(1_000_000),
                        "aborting G+512 must restore committed G+256's G timestamp shadow (B23-06)"
                    );
                    verified_w512_abort = true;
                    break;
                }
                assert!(
                    verified_w512_abort,
                    "must deterministically verify exact G+512 abort restoring G shadow (B23-06 / B24-07 / C24-m3)"
                );
            }

            // (24j) B23-07: Complete local AND remote PI settlement across 5
            //       disjoint Fair fallback intervals separated by nonzero RT
            //       gaps MUST share ONE `i64::MAX / 4` virtual-service budget
            //       and preserve `vruntime_before()` monotonicity! Using
            //       `weight = 1` (`nice = 19`, `cpu_weight = 1`) with 5x `2e15`
            //       ns intervals gives `2.048e18` vns per interval (`5 * 2.048e18
            //       > i64::MAX` wraps negative without a shared budget) while
            //       keeping `ROOT_CGROUP.cpu_time_ns` >900x below `u64::MAX`.
            {
                let cg_b23_7 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B23-07 cg");
                cleanup.cgs.push(cg_b23_7.id());
                cg_b23_7
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(1),
                            ..Default::default()
                        },
                        || (1_000, 1_000),
                    )
                    .expect("b23_7 weight 1");
                let g_b23_7 = cgroup::cpu_weight_generation();
                let t0: u64 = 1_000_000;
                let seg_huge: u64 = 2_000_000_000_000_000;
                let rt_gap: u64 = 1_000_000;
                let step = seg_huge + rt_gap;
                let total_delta = rt_gap + 5 * step;
                let total_end = t0 + total_delta;

                for is_remote in [false, true] {
                    reset_rt_bandwidth_for_test();
                    set_rt_runtime_us(5_000).expect("rt=5ms");
                    set_rt_period_us(10_000).expect("period=10ms");
                    let pcb_pi_sat = Process::try_new_pcb(
                        if is_remote { 910_711 } else { 910_710 },
                        0,
                        ProcessNameSnapshot::from_parts("b23_7_pi", ""),
                        120,
                    )
                    .expect("b23_7_pi pcb");
                    let vr0 = {
                        let mut p = pcb_pi_sat.lock();
                        p.cgroup_id = cg_b23_7.id();
                        p.sched_policy = SCHED_OTHER;
                        p.nice = 19;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(1, g_b23_7);
                        assert_eq!(p.eevdf.weight, 1);
                        p.eevdf.slice_ns = DEFAULT_SLICE_NS;
                        p.eevdf.place(10_000_000, false);
                        let _ = p
                            .try_update_pi_boost_at(
                                (77, if is_remote { 0x2371 } else { 0x2370 }),
                                Some(PiPriority::new(SchedClass::RealTime, 10)),
                                t0,
                                t0,
                            )
                            .expect("pi boost");
                        p.on_cpu.store(true, AtomicOrdering::Release);
                        arm_task_exec(&mut p, 0, t0, t0);
                        p.eevdf.vruntime
                    };
                    for k in 0..5u64 {
                        let zs = t0 + rt_gap + k * step;
                        let ze = zs + seg_huge;
                        set_rt_runtime_us_at_with_hook(0, zs, || {}).expect("zero on");
                        set_rt_runtime_us_at_with_hook(5_000, ze, || {}).expect("zero off");
                    }
                    {
                        let mut p = pcb_pi_sat.lock();
                        if is_remote {
                            let outcome = settle_remote_exec_locked_with_outcome(
                                &mut p, total_end, total_end, TICK_NS, false,
                            );
                            assert!(outcome.is_some());
                        } else {
                            let _ = charge_task_exec_budgets_with_samples_and_rt(
                                &mut p,
                                0,
                                total_end,
                                total_end,
                                total_delta,
                                TICK_NS,
                                0,
                                0,
                            );
                        }
                        assert_eq!(
                            p.eevdf.vruntime.wrapping_sub(vr0),
                            i64::MAX / 4,
                            "PI multi-interval Fair fallback (remote={}) must share ONE i64::MAX/4 budget (B23-07)",
                            is_remote
                        );
                        assert!(
                            vruntime_before(vr0, p.eevdf.vruntime),
                            "PI multi-interval Fair fallback (remote={}) must preserve vruntime_before monotonicity (B23-07)",
                            is_remote
                        );
                    }
                }
                reset_rt_bandwidth_for_test();
            }

            // Fresh 2-transition cgroup (`200 @ 1 ms`, `50 @ 20 ms`) created
            // AFTER `(24i)`'s 512+ wrap commits so its timestamps stay inside
            // `WEIGHT_GEN_PUB_MONO` for `(25a)` and `(25b)`.
            let cg_raw_25 =
                cgroup::create_cgroup(0, CgroupControllers::CPU).expect("raw 25 2-tr cg");
            cleanup.cgs.push(cg_raw_25.id());
            let g0_raw_25 = cgroup::cpu_weight_generation();
            cg_raw_25
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(200),
                        ..Default::default()
                    },
                    || (1_000_000, 1_000_000),
                )
                .expect("raw 25 t1");
            cg_raw_25
                .set_limit_with_clock(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (20_000_000, 20_000_000),
                )
                .expect("raw 25 t2");

            // (25a) A24-2 / B24-02 / C24-m4: Lock-free pre-priced coalescing
            //       MUST preserve exact per-interval integer-division &
            //       min-1-ns rounding (bit-identical to uncontended):
            //       (i) 5x 1 ms at weight 1536 (`cpu_weight = 150`) -> exact
            //           `3_333_330` (NOT `3_333_333`), placed AND unplaced!
            //       (ii) 517x 1 ns at weight 2048 (`cpu_weight = 200`) -> exact
            //            `517` (NOT `258`), using 1 inline slot, placed AND unplaced!
            {
                let cg_r150 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A24-2 150 cg");
                cleanup.cgs.push(cg_r150.id());
                let g0_r150 = cgroup::cpu_weight_generation();
                cg_r150
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(150),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("r150 150 @ 1ms");
                for is_unplaced in [false, true] {
                    let pcb = Process::try_new_pcb(
                        if is_unplaced { 910_714 } else { 910_713 },
                        0,
                        ProcessNameSnapshot::from_parts("a24_2_150", ""),
                        120,
                    )
                    .expect("a24_2_150 pcb");
                    let mut p = pcb.lock();
                    p.cgroup_id = cg_r150.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_r150);
                    if is_unplaced {
                        p.eevdf.needs_vruntime_place = true;
                    } else {
                        p.eevdf.place(10_000_000, false);
                    }
                    let vr0 = p.eevdf.vruntime;
                    // Queue 1 raw non-pre-priceable segment ahead (`cg_raw_25`
                    // `[4, 5)` -> 500 us @ 2048) so all 5 subsequent pre-priced
                    // intervals MUST stay queued behind it and coalesce in O(1)
                    // inline space (`unresolved_weight_len == 2`, 0 overflow)!
                    p.cgroup_id = cg_raw_25.id();
                    p.apply_eevdf_weight_scale(100, g0_raw_25);
                    let mut b = (i64::MAX / 4) as u64;
                    let _ = buffer_contended_committed_fair_exec(
                        &mut p,
                        1_000_000,
                        5_000_000,
                        !is_unplaced,
                        TICK_NS,
                        &mut b,
                    )
                    .expect("queue raw head");
                    p.cgroup_id = cg_r150.id();
                    p.apply_eevdf_weight_scale(100, g0_r150);
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for k in 0..5u64 {
                            let end_ns = 3_000_000 + k * 2_000_000;
                            if is_unplaced {
                                record_unplaced_fair_exec_at(&mut p, 1_000_000, end_ns);
                            } else {
                                let _ = account_fair_slice_update_at(
                                    &mut p, 1_000_000, end_ns, TICK_NS,
                                );
                            }
                        }
                    });
                    assert_eq!(p.exec_ext().unresolved_weight_len, 2);
                    assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    let expected = 500_000 + 5 * calc_delta_fair(1_000_000, 1536);
                    assert_eq!(expected, 3_833_330);
                    if is_unplaced {
                        assert_eq!(
                            p.exec_ext().unplaced_fair_vruntime_ns,
                            expected,
                            "5x 1ms unplaced @ w=1536 coalesced behind raw head must preserve exact per-interval rounding (A24-2 / B24-02 / C24-m4)"
                        );
                    } else {
                        assert_eq!(
                            (p.eevdf.vruntime - vr0) as u64,
                            expected,
                            "5x 1ms placed @ w=1536 coalesced behind raw head must preserve exact per-interval rounding (A24-2 / B24-02 / C24-m4)"
                        );
                    }
                }

                let cg_r200 =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A24-2 200 cg");
                cleanup.cgs.push(cg_r200.id());
                let g0_r200 = cgroup::cpu_weight_generation();
                cg_r200
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(200),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("r200 200 @ 1ms");
                for is_unplaced in [false, true] {
                    let pcb = Process::try_new_pcb(
                        if is_unplaced { 910_716 } else { 910_715 },
                        0,
                        ProcessNameSnapshot::from_parts("a24_2_200", ""),
                        120,
                    )
                    .expect("a24_2_200 pcb");
                    let mut p = pcb.lock();
                    p.cgroup_id = cg_raw_25.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_raw_25);
                    if is_unplaced {
                        p.eevdf.needs_vruntime_place = true;
                    } else {
                        p.eevdf.place(10_000_000, false);
                    }
                    let vr0 = p.eevdf.vruntime;
                    let mut b = (i64::MAX / 4) as u64;
                    let _ = buffer_contended_committed_fair_exec(
                        &mut p,
                        1_000_000,
                        5_000_000,
                        !is_unplaced,
                        TICK_NS,
                        &mut b,
                    )
                    .expect("queue raw head");
                    p.cgroup_id = cg_r200.id();
                    p.apply_eevdf_weight_scale(100, g0_r200);
                    cgroup::with_weight_hist_index_odd_seq(|| {
                        for k in 0..517u64 {
                            let end_ns = 3_000_000 + k * 10;
                            if is_unplaced {
                                record_unplaced_fair_exec_at(&mut p, 1, end_ns);
                            } else {
                                let _ = account_fair_slice_update_at(&mut p, 1, end_ns, TICK_NS);
                            }
                        }
                    });
                    assert_eq!(p.exec_ext().unresolved_weight_len, 2);
                    assert_eq!(p.exec_ext().unresolved_overflow_head, 0);
                    let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                    if is_unplaced {
                        assert_eq!(
                            p.exec_ext().unplaced_fair_vruntime_ns,
                            500_000 + 517,
                            "517x 1ns unplaced @ w=2048 coalesced behind raw head must preserve min-1-ns rounding in O(1) space (A24-2 / B24-02 / C24-m4)"
                        );
                    } else {
                        assert_eq!(
                            (p.eevdf.vruntime - vr0) as u64,
                            500_000 + 517,
                            "517x 1ns placed @ w=2048 coalesced behind raw head must preserve min-1-ns rounding in O(1) space (A24-2 / B24-02 / C24-m4)"
                        );
                    }
                }
            }

            // (25b) B24-01 / C24-M1: With shared 512-node overflow pool
            //       completely exhausted AND 4 raw non-pre-priceable inline
            //       slots occupied, a 5th interval `[10 ms, 11 ms)` straddling
            //       a single boundary `1024 -> 512 @ 10.5 ms` under
            //       `with_weight_hist_index_odd_seq` (placed AND unplaced) MUST
            //       pre-price exact `1_500_000` vns (NOT stale `1_000_000`)!
            {
                let free0 = unresolved_weight_overflow_free_count();
                let cg_cross =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B24-01 cross cg");
                cleanup.cgs.push(cg_cross.id());
                let g0_cross = cgroup::cpu_weight_generation();
                cg_cross
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || (10_500_000, 10_500_000),
                    )
                    .expect("cross 50 @ 10.5ms");
                {
                    let pcb_hog = Process::try_new_pcb(
                        910_717,
                        0,
                        ProcessNameSnapshot::from_parts("b24_1_hog", ""),
                        120,
                    )
                    .expect("b24_1_hog");
                    {
                        let mut h = pcb_hog.lock();
                        h.cgroup_id = cg_raw_hog.id();
                        h.sched_policy = SCHED_OTHER;
                        h.apply_eevdf_weight_scale(100, g0_raw_hog);
                        h.eevdf.place(10_000_000, false);
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..(4 + free0) {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut h, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                            )
                            .expect("hog overflow for B24-01");
                        }
                        assert_eq!(unresolved_weight_overflow_free_count(), 0);
                    }
                    for is_unplaced in [false, true] {
                        let pcb = Process::try_new_pcb(
                            if is_unplaced { 910_719 } else { 910_718 },
                            0,
                            ProcessNameSnapshot::from_parts("b24_1_t", ""),
                            120,
                        )
                        .expect("b24_1_t");
                        let mut p = pcb.lock();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        // Fill 4 non-pre-priceable raw inline slots on `cg_raw_25`
                        // (`[4..5]` x4 = 2 ms vns at weight 2048).
                        p.cgroup_id = cg_raw_25.id();
                        p.apply_eevdf_weight_scale(100, g0_raw_25);
                        if is_unplaced {
                            p.eevdf.needs_vruntime_place = true;
                        } else {
                            p.eevdf.place(10_000_000, false);
                        }
                        let vr0 = p.eevdf.vruntime;
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..4 {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut p,
                                1_000_000,
                                5_000_000,
                                !is_unplaced,
                                TICK_NS,
                                &mut b,
                            )
                            .expect("fill 4 raw inline");
                        }
                        assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                        // Now switch to `cg_cross` (`1024 -> 512 @ 10.5ms`) and
                        // account crossing `[10ms, 11ms)` under odd seq + full pool!
                        p.cgroup_id = cg_cross.id();
                        p.apply_eevdf_weight_scale(100, g0_cross);
                        cgroup::with_weight_hist_index_odd_seq(|| {
                            if is_unplaced {
                                record_unplaced_fair_exec_at(&mut p, 1_000_000, 11_000_000);
                            } else {
                                let _ = account_fair_slice_update_at(
                                    &mut p, 1_000_000, 11_000_000, TICK_NS,
                                );
                            }
                        });
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        // 4x 1ms @ 2048 (2_000_000) + crossing [10, 11) @ 10.5ms (1_500_000) = 3_500_000!
                        if is_unplaced {
                            assert_eq!(
                                p.exec_ext().unplaced_fair_vruntime_ns,
                                3_500_000,
                                "crossing interval under exhausted pool (unplaced) must price exact 1.5ms (B24-01 / C24-M1)"
                            );
                        } else {
                            assert_eq!(
                                p.eevdf.vruntime - vr0,
                                3_500_000,
                                "crossing interval under exhausted pool (placed) must price exact 1.5ms (B24-01 / C24-M1)"
                            );
                        }
                    }
                }
                assert_eq!(unresolved_weight_overflow_free_count(), free0);
            }

            // (25c) A24-1: Active-stage pre-sample pool exhaustion (512 shared
            //       overflow nodes hogged + 4 inline pre-sample `(G, S)` segments
            //       + 5th post-boundary interval arriving BEFORE staged
            //       `pub_mono_ns` is published) MUST NOT fall back to stale
            //       weight -> exact `10_000_000` vns on commit (NOT `9_000_000`)
            //       and exact `5_000_000` vns on abort!
            {
                let free0 = unresolved_weight_overflow_free_count();
                let pending0 = unresolved_weight_pending_count();
                let cg_a24_1 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A24-1 cg");
                cleanup.cgs.push(cg_a24_1.id());
                {
                    let pcb_hog = Process::try_new_pcb(
                        910_720,
                        0,
                        ProcessNameSnapshot::from_parts("a24_1_hog", ""),
                        120,
                    )
                    .expect("a24_1_hog");
                    {
                        let mut h = pcb_hog.lock();
                        h.cgroup_id = cg_raw_hog.id();
                        h.sched_policy = SCHED_OTHER;
                        h.apply_eevdf_weight_scale(100, g0_raw_hog);
                        h.eevdf.place(10_000_000, false);
                        let mut b = (i64::MAX / 4) as u64;
                        for _ in 0..(4 + free0) {
                            let _ = buffer_contended_committed_fair_exec(
                                &mut h, 1_000_000, 5_000_000, true, TICK_NS, &mut b,
                            )
                            .expect("hog overflow for A24-1");
                        }
                        assert_eq!(unresolved_weight_overflow_free_count(), 0);
                    }
                    // (i) Commit path: 5x 1ms post-boundary -> 10_000_000 vns
                    let g0_c = cgroup::cpu_weight_generation();
                    let pcb_c = Process::try_new_pcb(
                        910_721,
                        0,
                        ProcessNameSnapshot::from_parts("a24_1_com", ""),
                        120,
                    )
                    .expect("a24_1_com");
                    let vr0_c = {
                        let mut p = pcb_c.lock();
                        p.cgroup_id = cg_a24_1.id();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(100, g0_c);
                        p.eevdf.place(10_000_000, false);
                        p.eevdf.vruntime
                    };
                    cg_a24_1
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(50),
                                ..Default::default()
                            },
                            || {
                                let mut p = pcb_c.lock();
                                for k in 0..5u64 {
                                    let end_ns = 3_000_000 + k * 2_000_000;
                                    let _ = account_fair_slice_update_at(
                                        &mut p, 1_000_000, end_ns, TICK_NS,
                                    );
                                }
                                assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                                assert_eq!(p.exec_ext().pending_commit_pub_mono_ns, u64::MAX);
                                (1_000_000, 1_000_000)
                            },
                        )
                        .expect("a24_1 commit 50 @ 1ms");
                    {
                        let mut p = pcb_c.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(!p.exec_ext().has_unresolved_weight_work());
                        assert_eq!(
                            p.eevdf.vruntime - vr0_c,
                            10_000_000,
                            "5th pre-sample post-boundary interval under pool exhaustion must commit as 10ms, not 9ms (A24-1)"
                        );
                        assert_eq!(p.eevdf.weight, 512);
                    }
                    // (ii) Abort path: 5x 1ms -> exact 5_000_000 vns @ 512 (10_000_000 vns)
                    let g0_a = cgroup::cpu_weight_generation();
                    let pcb_a = Process::try_new_pcb(
                        910_722,
                        0,
                        ProcessNameSnapshot::from_parts("a24_1_ab", ""),
                        120,
                    )
                    .expect("a24_1_ab");
                    let vr0_a = {
                        let mut p = pcb_a.lock();
                        p.cgroup_id = cg_a24_1.id();
                        p.sched_policy = SCHED_OTHER;
                        p.eevdf.short_burst = false;
                        p.apply_eevdf_weight_scale(50, g0_a);
                        p.eevdf.place(10_000_000, false);
                        p.eevdf.vruntime
                    };
                    let ab_a24_1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = cg_a24_1.set_limit_with_clock_and_hooks(
                            CgroupLimits {
                                cpu_weight: Some(200),
                                ..Default::default()
                            },
                            || {
                                let mut p = pcb_a.lock();
                                for k in 0..5u64 {
                                    let end_ns = 3_000_000 + k * 2_000_000;
                                    let _ = account_fair_slice_update_at(
                                        &mut p, 1_000_000, end_ns, TICK_NS,
                                    );
                                }
                                (1_000_000, 1_000_000)
                            },
                            || {},
                            || panic!("abort a24_1 pre-sample exhaustion"),
                        );
                    }));
                    assert_expected_panic(ab_a24_1, "abort a24_1 pre-sample exhaustion");
                    {
                        let mut p = pcb_a.lock();
                        let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                        assert!(!p.exec_ext().has_unresolved_weight_work());
                        assert_eq!(
                            p.eevdf.vruntime - vr0_a,
                            10_000_000,
                            "aborted 5x 1ms at pre-weight 512 must charge exact 10ms (A24-1)"
                        );
                        assert_eq!(p.eevdf.weight, 512);
                    }
                }
                assert_eq!(unresolved_weight_overflow_free_count(), free0);
                assert_eq!(unresolved_weight_pending_count(), pending0);
            }

            // (25d) B24-03: Commit `1024 -> 512 @ 1 ms`, then 520 unrelated
            //       commits evicting `G` from `WEIGHT_GEN_PUB_MONO`, then
            //       contend-buffer & flush 2 ms `[2 ms, 4 ms)` -> MUST replay
            //       exact `4_000_000` vns AND install `weight == 512`!
            {
                let cg_b24_3 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B24-03 cg");
                let cg_b24_3_pad =
                    cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B24-03 pad");
                cleanup.cgs.push(cg_b24_3.id());
                cleanup.cgs.push(cg_b24_3_pad.id());
                let g0_b24_3 = cgroup::cpu_weight_generation();
                cg_b24_3
                    .set_limit_with_clock(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || (1_000_000, 1_000_000),
                    )
                    .expect("b24_3 50 @ 1ms");
                for step in 0..520u64 {
                    let w = if (step & 1) == 0 { 110 } else { 120 };
                    let ts = 2_000_000 + step * 1_000;
                    cg_b24_3_pad
                        .set_limit_with_clock(
                            CgroupLimits {
                                cpu_weight: Some(w),
                                ..Default::default()
                            },
                            || (ts, ts),
                        )
                        .expect("b24_3 unrelated pad");
                }
                let pcb_b24_3 = Process::try_new_pcb(
                    910_723,
                    0,
                    ProcessNameSnapshot::from_parts("b24_3", ""),
                    120,
                )
                .expect("b24_3 pcb");
                let mut p = pcb_b24_3.lock();
                p.cgroup_id = cg_b24_3.id();
                p.sched_policy = SCHED_OTHER;
                p.eevdf.short_burst = false;
                p.apply_eevdf_weight_scale(100, g0_b24_3);
                p.eevdf.place(10_000_000, false);
                let vr0 = p.eevdf.vruntime;
                cgroup::with_weight_hist_index_odd_seq(|| {
                    let _ = account_fair_slice_update_at(&mut p, 2_000_000, 4_000_000, TICK_NS);
                });
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(
                    p.eevdf.vruntime - vr0,
                    4_000_000,
                    "post-boundary contended replay after 520 unrelated commits must yield exact 4ms (B24-03)"
                );
                assert_eq!(
                    p.eevdf.weight, 512,
                    "post-boundary contended replay after 520 unrelated commits must install weight 512 (B24-03)"
                );
            }

            // (25e) A24-3: Scalar `(G, S)` pre-boundary 1 ms on `cg_A` +
            //       intervening unaffected `target_gen == 0` 0.1 ms on `cg_B` +
            //       post-boundary `(G, S)` 1 ms on `cg_A` (`1024 -> 512 @ 10.5 ms`),
            //       with saved lag `-3.4 ms`, MUST merge in ONE atomic batch ->
            //       exact `-6_500_000` (NOT split `-6_000_000`)!
            {
                let cg_a = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A24-3 cg_A");
                let cg_b = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("A24-3 cg_B");
                cleanup.cgs.push(cg_a.id());
                cleanup.cgs.push(cg_b.id());
                let g0_a24_3 = cgroup::cpu_weight_generation();
                let pcb = Process::try_new_pcb(
                    910_724,
                    0,
                    ProcessNameSnapshot::from_parts("a24_3", ""),
                    120,
                )
                .expect("a24_3 pcb");
                {
                    let mut p = pcb.lock();
                    p.cgroup_id = cg_a.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_a24_3);
                    p.eevdf.place(10_000_000, false);
                }
                cg_a.set_limit_with_clock_and_hooks(
                    CgroupLimits {
                        cpu_weight: Some(50),
                        ..Default::default()
                    },
                    || (10_500_000, 10_500_000),
                    || {},
                    || {
                        let mut p = pcb.lock();
                        // 1. Pre-boundary 1 ms on cg_A -> scalar `(G, S)`
                        let _ =
                            account_fair_slice_update_at(&mut p, 1_000_000, 10_000_000, TICK_NS);
                        assert_ne!(p.exec_ext().pending_commit_gen, 0);
                        // 2. Intervening unaffected 0.1 ms on cg_B -> `target_gen == 0`
                        p.cgroup_id = cg_b.id();
                        let _ = account_fair_slice_update_at(&mut p, 100_000, 10_100_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 1);
                        assert_eq!(p.exec_ext().unresolved_segs[0].target_gen, 0);
                        // 3. Return to cg_A, post-boundary 1 ms `[11, 12)` -> `(G, S)` in slot 1
                        p.cgroup_id = cg_a.id();
                        let _ =
                            account_fair_slice_update_at(&mut p, 1_000_000, 12_000_000, TICK_NS);
                        assert_eq!(p.exec_ext().unresolved_weight_len, 2);
                        p.eevdf
                            .save_lag_for_reason(6_600_000, DequeueReason::Throttle);
                        assert_eq!(p.eevdf.vlag, -3_400_000);
                    },
                )
                .expect("a24_3 commit 50 @ 10.5ms");
                let mut p = pcb.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_500_000,
                    "scalar (G,S) + intervening target_gen==0 + post-boundary (G,S) must merge atomically -> -6.5ms (NOT split -6.0ms; A24-3)"
                );
            }

            // (25f) B24-05: 4 inline `(G1, S1)` + 1 overflow `(G1, S1)` + 1
            //       overflow `target_gen == 0` `[10, 11.5)` crossing `G1 @ 10.5 ms`
            //       while a newer `G2` is staged at `11.0 ms` (`< 11.5 ms`):
            //       flushing during `G2` MUST hold the ENTIRE prefix intact
            //       (zero partial replay!), then after `G2` commits, flush MUST
            //       merge all 6 atomically -> exact `-6_900_000` (NOT `-6_500_000`)!
            {
                let cg_g1 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B24-05 g1");
                let cg_g2 = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("B24-05 g2");
                cleanup.cgs.push(cg_g1.id());
                cleanup.cgs.push(cg_g2.id());
                let g0_b24_5 = cgroup::cpu_weight_generation();
                let pcb = Process::try_new_pcb(
                    910_725,
                    0,
                    ProcessNameSnapshot::from_parts("b24_5", ""),
                    120,
                )
                .expect("b24_5 pcb");
                {
                    let mut p = pcb.lock();
                    p.cgroup_id = cg_g1.id();
                    p.sched_policy = SCHED_OTHER;
                    p.eevdf.short_burst = false;
                    p.apply_eevdf_weight_scale(100, g0_b24_5);
                    p.eevdf.place(10_000_000, false);
                }
                cg_g1
                    .set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(50),
                            ..Default::default()
                        },
                        || {
                            let mut p = pcb.lock();
                            for k in 0..5u64 {
                                let end_ns = 8_200_000 + k * 400_000;
                                let _ =
                                    account_fair_slice_update_at(&mut p, 200_000, end_ns, TICK_NS);
                            }
                            assert_eq!(p.exec_ext().unresolved_weight_len, 4);
                            assert_ne!(p.exec_ext().unresolved_overflow_head, 0);
                            (10_500_000, 10_500_000)
                        },
                        || {},
                        || {
                            let mut p = pcb.lock();
                            let mut b = (i64::MAX / 4) as u64;
                            let _ = buffer_contended_committed_fair_exec(
                                &mut p, 1_500_000, 11_500_000, true, TICK_NS, &mut b,
                            )
                            .expect("append blocked target_gen==0 behind overflow (G1,S1)");
                            p.eevdf
                                .save_lag_for_reason(6_600_000, DequeueReason::Throttle);
                            assert_eq!(p.eevdf.vlag, -3_400_000);
                        },
                    )
                    .expect("b24_5 G1 commit");
                // Now stage unrelated G2 @ 11.0 ms (< 11.5 ms) and attempt flush!
                cg_g2
                    .set_limit_with_clock_and_hooks(
                        CgroupLimits {
                            cpu_weight: Some(150),
                            ..Default::default()
                        },
                        || (11_000_000, 11_000_000),
                        || {},
                        || {
                            let mut p = pcb.lock();
                            let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                            assert_eq!(
                                p.exec_ext().unresolved_weight_len,
                                4,
                                "blocked overflow target_gen==0 behind overflow (G1,S1) must hold entire prefix intact (B24-05)"
                            );
                            assert_eq!(p.eevdf.vlag, -3_400_000);
                        },
                    )
                    .expect("b24_5 G2 commit");
                let mut p = pcb.lock();
                let _ = flush_unresolved_fair_weight_exec(&mut p, TICK_NS);
                assert!(!p.exec_ext().has_unresolved_weight_work());
                assert_eq!(p.eevdf.weight, 512);
                assert_eq!(
                    p.eevdf.vlag, -6_900_000,
                    "after G2 clears, full 4 inline + 2 overflow prefix must replay atomically -> -6.9ms (NOT split -6.5ms; B24-05)"
                );
            }

            // (25g) B24-04: `try_committed_weight_pub_mono_bounds_after` MUST
            //       NOT overflow at `up_to_gen == u64::MAX`!
            {
                let _ = cgroup::try_committed_weight_pub_mono_bounds_after(u64::MAX - 1, u64::MAX);
                assert_eq!(
                    cgroup::try_committed_weight_pub_mono_bounds_after(u64::MAX, u64::MAX),
                    Some(None)
                );
            }
        }
    }
}
