//! Linux-compatible Softirq Infrastructure and Per-CPU `ksoftirqd/N` Workers
//!
//! Decouples deferred interrupt/housekeeping work (soft progress, timers,
//! network TX/RX NAPI, block writeback, IRQ poll wakes, tasklets, RCU) from
//! raw syscall/tick return paths:
//!
//! - Fixed priority-ordered softirq vectors (`HI` .. `RCU`, matching Linux's
//!   `enum { HI_SOFTIRQ, TIMER_SOFTIRQ, NET_TX_SOFTIRQ, NET_RX_SOFTIRQ, ... }`).
//! - Per-CPU cache-line-padded pending bitmasks and per-vector invocation
//!   counters exposed via `/proc/softirqs`.
//! - Per-CPU bottom-half disabling (`local_bh_disable` / `local_bh_enable` /
//!   `BhDisableGuard`) coupled with `preempt_count` so `cond_resched()` never
//!   preempts inside BH-disabled sections.
//! - Bounded inline draining (`MAX_SOFTIRQ_RESTART = 4`, 2 ms time budget, and
//!   immediate yield when `need_resched` / `PREEMPT_LAZY` is set) with
//!   automatic overflow handoff to per-CPU pinned `ksoftirqd/<cpu>` threads.

use alloc::string::String;
use core::fmt::Write as _;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use cpu_local::{current_cpu, current_cpu_id, online_cpu_mask, MAX_CPUS};
use spin::Mutex;

use crate::kthread::{
    kthread_run_on_cpu, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle,
};
use crate::process::ProcessId;
use crate::syscall::SyscallError;

/// Number of softirq vectors (fixed priority order 0..NR_SOFTIRQS).
pub const NR_SOFTIRQS: usize = 8;

/// Maximum inline softirq restart iterations before handing off remaining work
/// to `ksoftirqd/<cpu>` (bounds syscall-return tail latency).
pub const MAX_SOFTIRQ_RESTART: usize = 4;

/// Maximum inline softirq wall-clock budget per invocation (2 ms, matching Linux
/// `MAX_SOFTIRQ_TIME`).
pub const MAX_SOFTIRQ_TIME_NS: u64 = 2_000_000;

/// Maximum softirq passes `ksoftirqd/<cpu>` runs before cooperatively checking
/// `need_resched` / yielding to runnable Ring-3 tasks.
const KSOFTIRQD_BATCH_RESTARTS: usize = 8;

/// Idle fallback timeout for `ksoftirqd/<cpu>` sleep (500 ms). Wakeups via
/// `WaitQueue::wake_all()` are immediate; the timeout is only a safety net.
const KSOFTIRQD_IDLE_SLEEP_NS: u64 = 500_000_000;

/// Bitmask covering all valid softirq vectors.
pub const SOFTIRQ_ALL_MASK: u32 = (1u32 << NR_SOFTIRQS) - 1;

/// Priority-ordered softirq vectors (lower numeric index = higher priority).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftirqVec {
    /// High-priority deferred soft-progress callbacks (e.g., kthread zombie reap, IOMMU).
    Hi = 0,
    /// Deferred TCP timers, process itimers/POSIX timers, and timerfds.
    Timer = 1,
    /// Paced `sch_fq` TX drain and deferred per-cgroup socket port uncharges.
    NetTx = 2,
    /// Bounded NAPI RX ingress polling.
    NetRx = 3,
    /// Background dirty writeback (`bdi-flush`) wakeup checks.
    Block = 4,
    /// Deferred IRQ input wakes (stdin/evdev) and socket waiter cleanup.
    IrqPoll = 5,
    /// Deferred IRQ process terminations, thread autoreap, huge-page frees, MM kthread wakes.
    Tasklet = 6,
    /// RCU grace-period callback reclamation.
    Rcu = 7,
}

impl SoftirqVec {
    /// Convert a raw vector index (`0..NR_SOFTIRQS`) into [`SoftirqVec`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Hi),
            1 => Some(Self::Timer),
            2 => Some(Self::NetTx),
            3 => Some(Self::NetRx),
            4 => Some(Self::Block),
            5 => Some(Self::IrqPoll),
            6 => Some(Self::Tasklet),
            7 => Some(Self::Rcu),
            _ => None,
        }
    }

    /// Bitmask representing this softirq vector.
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    /// Linux `/proc/softirqs` display name.
    #[inline]
    pub const fn name(self) -> &'static str {
        SOFTIRQ_NAMES[self as usize]
    }
}

/// Linux-compatible `/proc/softirqs` row labels indexed by [`SoftirqVec`].
pub const SOFTIRQ_NAMES: [&str; NR_SOFTIRQS] = [
    "HI", "TIMER", "NET_TX", "NET_RX", "BLOCK", "IRQ_POLL", "TASKLET", "RCU",
];

/// Softirq vector handler signature.
///
/// Handlers run with interrupts enabled (`IF=1`), `irq_count == 0`, and
/// `in_softirq() == true` (non-reentrant on the current CPU). Handlers must
/// not sleep or acquire locks below their canonical rank.
pub type SoftirqHandler = fn();

/// Global lock-free handler table indexed by [`SoftirqVec`].
/// Stores `handler as usize` (`0` = unregistered).
static SOFTIRQ_HANDLERS: [AtomicUsize; NR_SOFTIRQS] = [const { AtomicUsize::new(0) }; NR_SOFTIRQS];

/// One-time registration guard for built-in kernel softirq handlers.
static DEFAULT_HANDLERS_REGISTERED: AtomicBool = AtomicBool::new(false);

/// Global stop request for `stop_ksoftirqd()`.
static KSOFTIRQD_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Per-CPU softirq runtime state, isolated on its own cache line to prevent
/// false sharing across SMP cores.
#[repr(align(64))]
struct PerCpuSoftirq {
    /// Bitmask of pending softirq vectors on this CPU.
    pending: AtomicU32,
    /// Per-CPU bottom-half disable nesting counter (`local_bh_disable`).
    bh_disable_count: AtomicU32,
    /// Non-reentrant guard: `true` while this CPU is executing softirq handlers.
    active: AtomicBool,
    /// Per-CPU periodic-tick flag for MM kthread wakeups (prevents concurrent
    /// AP bootstrap drains from consuming each other's MM housekeeping pass).
    mm_tick_poll_pending: AtomicBool,
    /// Per-CPU periodic-tick flag for stranded ephemeral-port-charge sweeps.
    port_sweep_tick_pending: AtomicBool,
    /// PID of `ksoftirqd/<cpu>` (`0` when not spawned).
    ksoftirqd_pid: AtomicUsize,
    /// `true` once `ksoftirqd/<cpu>` has entered its worker loop (and before exit).
    ksoftirqd_ready: AtomicBool,
    /// `true` while `ksoftirqd/<cpu>` owns burst draining after an overflow handoff.
    ksoftirqd_running: AtomicBool,
    /// Deferred remote-CPU wake flag set when an IRQ on another CPU raises a
    /// softirq targeting this CPU.
    remote_wake_pending: AtomicBool,
    /// Per-vector invocation counts exposed in `/proc/softirqs`.
    counts: [AtomicU64; NR_SOFTIRQS],
    /// Number of inline `do_softirq` passes executed on this CPU.
    inline_passes: AtomicU64,
    /// Number of `ksoftirqd` passes executed on this CPU.
    ksoftirqd_passes: AtomicU64,
    /// Number of inline budget/restart/resched overflow handoffs to `ksoftirqd`.
    overflow_handoffs: AtomicU64,
    /// Zero-heap `.bss` wait queue for waking `ksoftirqd/<cpu>`.
    waitq: net::WaitQueue,
}

impl PerCpuSoftirq {
    const fn new() -> Self {
        Self {
            pending: AtomicU32::new(0),
            bh_disable_count: AtomicU32::new(0),
            active: AtomicBool::new(false),
            mm_tick_poll_pending: AtomicBool::new(false),
            port_sweep_tick_pending: AtomicBool::new(false),
            ksoftirqd_pid: AtomicUsize::new(0),
            ksoftirqd_ready: AtomicBool::new(false),
            ksoftirqd_running: AtomicBool::new(false),
            remote_wake_pending: AtomicBool::new(false),
            counts: [const { AtomicU64::new(0) }; NR_SOFTIRQS],
            inline_passes: AtomicU64::new(0),
            ksoftirqd_passes: AtomicU64::new(0),
            overflow_handoffs: AtomicU64::new(0),
            waitq: net::WaitQueue::new_const(),
        }
    }
}

static PER_CPU_SOFTIRQ: [PerCpuSoftirq; MAX_CPUS] = [const { PerCpuSoftirq::new() }; MAX_CPUS];

/// Retained `KthreadHandle`s for per-CPU `ksoftirqd/N` workers.
static KSOFTIRQD_HANDLES: Mutex<[Option<KthreadHandle>; MAX_CPUS]> =
    Mutex::new([const { None }; MAX_CPUS]);

/// Snapshot of aggregate softirq execution statistics across all CPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SoftirqStats {
    pub per_vec_totals: [u64; NR_SOFTIRQS],
    pub inline_passes: u64,
    pub ksoftirqd_passes: u64,
    pub overflow_handoffs: u64,
    pub active_ksoftirqd_threads: usize,
}

/// Pure fail-closed dispatch decision for inline softirq execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoftirqDispatch {
    /// Execute bounded softirq passes inline on the current CPU.
    RunInline,
    /// `ksoftirqd/<cpu>` is already active for burst traffic; defer and wake it.
    DeferToKsoftirqd,
    /// Nothing to run or execution is forbidden in the current context.
    Skip,
}

/// Pure fail-closed predicate deciding how inline softirq entry should proceed.
#[inline]
pub(crate) const fn decide_softirq_dispatch(
    pending_mask: u32,
    bh_disabled: bool,
    active: bool,
    in_irq: bool,
    interrupts_enabled: bool,
    ready: bool,
    ksoftirqd_running: bool,
) -> SoftirqDispatch {
    if (pending_mask & SOFTIRQ_ALL_MASK) == 0
        || bh_disabled
        || active
        || in_irq
        || !interrupts_enabled
        || !ready
    {
        return SoftirqDispatch::Skip;
    }
    if ksoftirqd_running {
        SoftirqDispatch::DeferToKsoftirqd
    } else {
        SoftirqDispatch::RunInline
    }
}

#[inline]
fn interrupts_enabled() -> bool {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::are_enabled()
    }
    #[cfg(not(target_os = "none"))]
    {
        true
    }
}

#[inline]
fn slot_for_cpu(cpu: usize) -> &'static PerCpuSoftirq {
    &PER_CPU_SOFTIRQ[cpu.min(MAX_CPUS - 1)]
}

/// Register a handler for softirq vector `vec` (lock-free atomic publication).
pub fn open_softirq(vec: SoftirqVec, handler: SoftirqHandler) {
    SOFTIRQ_HANDLERS[vec as usize].store(handler as usize, Ordering::Release);
}

#[inline]
fn load_handler(idx: usize) -> Option<SoftirqHandler> {
    let raw = SOFTIRQ_HANDLERS[idx].load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // SAFETY: Only valid `SoftirqHandler` function pointers are stored by `open_softirq`.
        Some(unsafe { core::mem::transmute::<usize, SoftirqHandler>(raw) })
    }
}

/// Register all 8 built-in kernel softirq handlers once (idempotent).
pub fn register_default_softirqs() {
    if DEFAULT_HANDLERS_REGISTERED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    open_softirq(SoftirqVec::Hi, softirq_hi_handler);
    open_softirq(SoftirqVec::Timer, softirq_timer_handler);
    open_softirq(SoftirqVec::NetTx, softirq_net_tx_handler);
    open_softirq(SoftirqVec::NetRx, softirq_net_rx_handler);
    open_softirq(SoftirqVec::Block, softirq_block_handler);
    open_softirq(SoftirqVec::IrqPoll, softirq_irq_poll_handler);
    open_softirq(SoftirqVec::Tasklet, softirq_tasklet_handler);
    open_softirq(SoftirqVec::Rcu, softirq_rcu_handler);
}

fn softirq_hi_handler() {
    // Scope `SoftProgressGuard` strictly to the `HI` soft-progress callback
    // snapshot so KCOV attribution stays fail-closed during `SOFT_PROGRESS_CBS`
    // while process-context MM/writeback handlers (`BLOCK`/`TASKLET`) still see
    // `in_soft_progress() == false`.
    crate::scheduler_hook::drain_requested_soft_progress_from_softirq();
}

fn softirq_timer_handler() {
    crate::time::drain_deferred_tcp_timers();
    crate::time::drain_deferred_process_timers();
    crate::event_fd::drain_deferred_timerfds();
    crate::cgroup::drain_deferred_psi_notifications();
}

/// Decide whether `SoftirqVec::NetTx` should immediately re-raise itself after
/// a bounded paced TX pass. Suppresses tight re-raise loops when the underlying
/// NIC TX ring reported `TxError::QueueFull` backpressure.
#[inline]
pub(crate) fn should_reraise_net_tx_softirq(
    drained: usize,
    fq_due: bool,
    resched_pending: bool,
    backpressured: bool,
) -> bool {
    !backpressured && fq_due && (drained > 0 || resched_pending)
}

fn softirq_net_tx_handler() {
    let drained = crate::time::drain_net_tx_paced();
    let fq_due =
        net::fq_tx_next_wakeup_ns().is_some_and(|wake_ns| wake_ns <= crate::time::monotonic_ns());
    if should_reraise_net_tx_softirq(
        drained,
        fq_due,
        net::fq_tx_resched_pending(),
        net::fq_tx_backpressured(),
    ) {
        raise_softirq(SoftirqVec::NetTx);
    }
    let slot = slot_for_cpu(current_cpu_id());
    if slot.port_sweep_tick_pending.swap(false, Ordering::AcqRel) {
        crate::scheduler_hook::sweep_stranded_port_charges_if_due();
    }
    net::socket_table().drain_deferred_port_uncharges();
}

fn softirq_net_rx_handler() {
    net::drain_net_rx_softirq();
    let drained = crate::time::poll_net_rx_only();
    if (drained > 0 && net::rx_napi_resched_pending()) || net::has_local_net_rx_backlog_pending() {
        raise_softirq(SoftirqVec::NetRx);
    }
}

/// Optional async BIO completion drain callback registered by `kernel` (`block::drain_async_bio_completions`).
static BLOCK_COMPLETION_DRAIN_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the block layer's deferred async BIO completion drainer for `SoftirqVec::Block`.
pub fn register_block_completion_drain(drainer: fn(usize) -> usize) {
    BLOCK_COMPLETION_DRAIN_HOOK.store(drainer as usize, Ordering::Release);
}

fn softirq_block_handler() {
    let raw = BLOCK_COMPLETION_DRAIN_HOOK.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Registered exclusively via `register_block_completion_drain(fn(usize) -> usize)`.
        let drainer: fn(usize) -> usize = unsafe { core::mem::transmute(raw) };
        const BLOCK_COMPLETION_BUDGET: usize = 64;
        let drained = drainer(BLOCK_COMPLETION_BUDGET);
        if drained >= BLOCK_COMPLETION_BUDGET {
            raise_softirq(SoftirqVec::Block);
        }
    }
    let now_ms = crate::time::current_timestamp_ms();
    let _ = crate::bdi_flush::poll_or_wake_bdi_flush(now_ms);
}

fn softirq_irq_poll_handler() {
    crate::syscall::drain_deferred_stdin_wakes();
    crate::evdev::drain_deferred_evdev_wakes();
    crate::syscall::uring_security::drain_deferred_perf_wakes();
    crate::syscall::uring_security::drain_deferred_bpf_ringbuf_wakes();
    crate::syscall::drain_socket_waiter_cleanup();
    crate::cgroup::drain_deferred_psi_notifications();
}

fn softirq_tasklet_handler() {
    crate::process::drain_deferred_irq_terminates();
    crate::process::drain_thread_autoreap();
    let slot = slot_for_cpu(current_cpu_id());
    if slot.mm_tick_poll_pending.swap(false, Ordering::AcqRel) {
        crate::fork::drain_deferred_huge_frees();
        let now_ms = crate::time::current_timestamp_ms();
        let mem_stats = mm::FrameAllocator::new().stats();
        let _ = crate::kswapd::poll_or_wake_kswapd(
            now_ms,
            mem_stats.free_physical_pages,
            mem_stats.total_physical_pages,
        );
        crate::khugepaged::poll_wake_khugepaged();
        crate::kcompactd::poll_wake_kcompactd(now_ms);
    }
}

fn softirq_rcu_handler() {
    crate::rcu::poll();
}

/// Mark that periodic-tick housekeeping (`FrameAllocator::stats()` MM wakes and
/// stranded port-charge sweep) should execute on the current CPU's next
/// `Tasklet`/`NetTx` pass.
#[inline]
pub(crate) fn arm_periodic_tick_softirq_subtasks() {
    let slot = slot_for_cpu(current_cpu_id());
    slot.mm_tick_poll_pending.store(true, Ordering::Release);
    slot.port_sweep_tick_pending.store(true, Ordering::Release);
}

/// Raise a softirq vector on the current CPU (safe from IRQ or process context).
#[inline]
pub fn raise_softirq(vec: SoftirqVec) {
    let cpu = current_cpu_id();
    raise_softirq_on_cpu(cpu, vec);
}

/// IRQ-context alias for [`raise_softirq`] (strictly lock-free and allocation-free).
#[inline]
pub fn raise_softirq_irqoff(vec: SoftirqVec) {
    let cpu = current_cpu_id();
    let slot = slot_for_cpu(cpu);
    slot.pending.fetch_or(vec.bit(), Ordering::Release);
    cpu_local::set_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
}

/// Raise a bitmask of softirq vectors on the current CPU.
#[inline]
pub(crate) fn raise_softirq_mask_local(mask: u32) {
    let masked = mask & SOFTIRQ_ALL_MASK;
    if masked == 0 {
        return;
    }
    let cpu = current_cpu_id();
    let slot = slot_for_cpu(cpu);
    slot.pending.fetch_or(masked, Ordering::Release);
    cpu_local::set_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
}

/// Raise a softirq vector targeting `target_cpu` (local or remote).
pub fn raise_softirq_on_cpu(target_cpu: usize, vec: SoftirqVec) {
    if target_cpu >= MAX_CPUS {
        return;
    }
    let slot = &PER_CPU_SOFTIRQ[target_cpu];
    slot.pending.fetch_or(vec.bit(), Ordering::Release);
    cpu_local::set_cpu_sched_pending_flag(target_cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);

    if target_cpu != current_cpu_id() && slot.ksoftirqd_ready.load(Ordering::Acquire) {
        if !current_cpu().in_irq() && interrupts_enabled() {
            wakeup_softirqd(target_cpu);
        } else {
            slot.remote_wake_pending.store(true, Ordering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_SOFTIRQ,
            );
        }
    }
}

/// Flush any deferred cross-CPU `ksoftirqd` wakes recorded from IRQ context.
pub(crate) fn flush_remote_softirq_wakes() {
    let mask = online_cpu_mask();
    let scan_mask = if mask == 0 { 1u64 } else { mask };
    for cpu in 0..MAX_CPUS {
        if (scan_mask & (1u64 << cpu)) == 0 {
            continue;
        }
        let slot = &PER_CPU_SOFTIRQ[cpu];
        if slot.remote_wake_pending.load(Ordering::Acquire)
            && slot.remote_wake_pending.swap(false, Ordering::AcqRel)
        {
            wakeup_softirqd(cpu);
        }
    }
}

/// Pending softirq bitmask on the current CPU.
#[inline]
pub fn local_softirq_pending() -> u32 {
    slot_for_cpu(current_cpu_id())
        .pending
        .load(Ordering::Acquire)
        & SOFTIRQ_ALL_MASK
}

/// Lock-free check for whether `SoftirqVec::NetTx` is pending on the current CPU.
#[inline]
pub fn has_pending_net_tx_softirq() -> bool {
    (local_softirq_pending() & SoftirqVec::NetTx.bit()) != 0
}

#[cfg(test)]
pub(crate) fn clear_pending_softirq_for_test(vec: SoftirqVec) {
    let cpu = current_cpu_id();
    let prev = slot_for_cpu(cpu)
        .pending
        .fetch_and(!vec.bit(), Ordering::AcqRel);
    if (prev & !vec.bit() & SOFTIRQ_ALL_MASK) == 0 {
        cpu_local::clear_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
    }
}

#[cfg(test)]
pub(crate) fn set_pending_softirq_for_test(vec: SoftirqVec) {
    let cpu = current_cpu_id();
    slot_for_cpu(cpu)
        .pending
        .fetch_or(vec.bit(), Ordering::AcqRel);
    cpu_local::set_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
}

/// Drain or hand off pending `SoftirqVec::NetTx` work when returning from a
/// timer IRQ to Ring-3 user mode (where the interrupted task holds zero kernel
/// locks and is back on its own kernel stack with `!in_irq()`). Prevents
/// CPU-bound userspace loops without syscalls from delaying matured `sch_fq`
/// paced TX packets until `ksoftirqd`'s 500 ms idle fallback timeout.
pub fn drain_or_wake_net_tx_on_user_irq_exit() {
    if !crate::scheduler_hook::process_deferred_work_ready() || !has_pending_net_tx_softirq() {
        return;
    }
    let cpu = current_cpu_id();
    let slot = slot_for_cpu(cpu);
    if slot.ksoftirqd_running.load(Ordering::Acquire) {
        wakeup_softirqd(cpu);
    } else {
        let _ = do_softirq_inline();
    }
}

/// Monotonic counter bumped whenever a softirq handler delivers a self-stop
/// signal (`SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU`) to `current_pid()`.
/// `do_softirq_inline()` parks the stopped task only AFTER `ActiveSoftirqGuard`
/// drops so `PER_CPU_SOFTIRQ[cpu].active` is never held across a stop wait.
static DEFERRED_SOFTIRQ_STOP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Record that a softirq handler marked `current_pid()` job-control stopped
/// and needs `do_softirq_inline()` to park it after dropping `ActiveSoftirqGuard`.
#[inline]
pub(crate) fn note_deferred_self_stop() {
    // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
    DEFERRED_SOFTIRQ_STOP_SEQ.fetch_add(1, Ordering::Release);
    current_cpu().set_need_resched();
}

/// True if the current CPU is currently executing softirq handlers.
#[inline]
pub fn in_serving_softirq() -> bool {
    slot_for_cpu(current_cpu_id())
        .active
        .load(Ordering::Acquire)
}

/// True if softirqs are disabled (`local_bh_disable`) or actively executing on
/// the current CPU.
#[inline]
pub fn in_softirq() -> bool {
    let slot = slot_for_cpu(current_cpu_id());
    slot.active.load(Ordering::Acquire) || slot.bh_disable_count.load(Ordering::Relaxed) > 0
}

/// Disable bottom-half (softirq) execution and kernel preemption on this CPU.
#[inline]
pub fn local_bh_disable() {
    // Disable preemption first so the task cannot migrate to another CPU
    // before incrementing this CPU's `bh_disable_count`.
    current_cpu().preempt_disable();
    let slot = slot_for_cpu(current_cpu_id());
    // lint-fetch-add: allow (bounded nesting counter)
    slot.bh_disable_count.fetch_add(1, Ordering::Relaxed);
}

/// Re-enable bottom-half execution on this CPU without immediately draining
/// pending softirqs (for callers that still hold a spinlock).
#[inline]
pub fn local_bh_enable_no_run() {
    let slot = slot_for_cpu(current_cpu_id());
    let old = slot.bh_disable_count.fetch_sub(1, Ordering::Release);
    assert!(
        old > 0,
        "local_bh_enable_no_run called with bh_disable_count == 0"
    );
    current_cpu().preempt_enable();
}

/// Re-enable bottom-half execution and drain pending softirqs inline if this
/// was the outermost `local_bh_disable()` in safe process context.
#[inline]
pub fn local_bh_enable() {
    let slot = slot_for_cpu(current_cpu_id());
    let old = slot.bh_disable_count.fetch_sub(1, Ordering::Release);
    assert!(old > 0, "local_bh_enable called with bh_disable_count == 0");
    current_cpu().preempt_enable();

    if old == 1
        && current_cpu().preemptible()
        && !current_cpu().in_irq()
        && interrupts_enabled()
        && slot.pending.load(Ordering::Acquire) != 0
    {
        do_softirq_inline();
    }
}

/// RAII guard for [`local_bh_disable`] / [`local_bh_enable`].
///
/// `!Send` and `!Sync` (via `PhantomData<*mut ()>`) so the guard must be
/// dropped or unlocked on the exact CPU/thread that acquired it.
pub struct BhDisableGuard {
    run_on_drop: bool,
    _not_send: PhantomData<*mut ()>,
}

impl BhDisableGuard {
    /// Disable softirq processing and preemption for the lifetime of this guard.
    #[inline]
    pub fn new() -> Self {
        local_bh_disable();
        Self {
            run_on_drop: true,
            _not_send: PhantomData,
        }
    }

    /// Release the guard without running pending softirqs inline (safe while
    /// another spinlock is still held).
    #[inline]
    pub fn unlock_no_run(mut self) {
        self.run_on_drop = false;
        local_bh_enable_no_run();
    }
}

impl Default for BhDisableGuard {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BhDisableGuard {
    #[inline]
    fn drop(&mut self) {
        if self.run_on_drop {
            local_bh_enable();
        }
    }
}

struct ActiveSoftirqGuard {
    slot: &'static PerCpuSoftirq,
}

impl Drop for ActiveSoftirqGuard {
    #[inline]
    fn drop(&mut self) {
        self.slot.active.store(false, Ordering::Release);
    }
}

/// Dispatch all vectors present in `mask` in strict priority order `0..NR_SOFTIRQS`.
fn dispatch_mask(slot: &PerCpuSoftirq, mask: u32) -> usize {
    let mut executed = 0usize;
    let mut bits = mask & SOFTIRQ_ALL_MASK;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        bits &= !(1u32 << idx);
        if idx >= NR_SOFTIRQS {
            break;
        }
        // lint-fetch-add: allow (per-CPU /proc/softirqs telemetry counter)
        slot.counts[idx].fetch_add(1, Ordering::Relaxed);
        if let Some(handler) = load_handler(idx) {
            handler();
        }
        executed += 1;
    }
    executed
}

#[inline]
fn wakeup_softirqd(cpu: usize) {
    if cpu >= MAX_CPUS {
        return;
    }
    let slot = &PER_CPU_SOFTIRQ[cpu];
    if slot.ksoftirqd_ready.load(Ordering::Acquire) {
        slot.waitq.wake_all();
    }
}

/// Run bounded inline softirq passes on the current CPU, handing off overflow
/// bursts (restart limit, 2 ms budget, or pending reschedule) to `ksoftirqd/<cpu>`.
///
/// Returns the number of softirq vector invocations executed inline.
pub fn do_softirq_inline() -> usize {
    register_default_softirqs();

    let cpu = current_cpu_id();
    let slot = slot_for_cpu(cpu);
    let pending = slot.pending.load(Ordering::Acquire);
    let action = decide_softirq_dispatch(
        pending,
        slot.bh_disable_count.load(Ordering::Relaxed) > 0,
        slot.active.load(Ordering::Acquire),
        current_cpu().in_irq(),
        interrupts_enabled(),
        crate::scheduler_hook::process_deferred_work_ready(),
        slot.ksoftirqd_running.load(Ordering::Acquire),
    );

    match action {
        SoftirqDispatch::Skip => return 0,
        SoftirqDispatch::DeferToKsoftirqd => {
            // Let `ksoftirqd/<cpu>` drain the burst without spinning syscall returns.
            cpu_local::clear_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
            wakeup_softirqd(cpu);
            return 0;
        }
        SoftirqDispatch::RunInline => {}
    }

    if slot
        .active
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return 0;
    }
    let _active_guard = ActiveSoftirqGuard { slot };
    let stop_seq_before = DEFERRED_SOFTIRQ_STOP_SEQ.load(Ordering::Acquire);

    let start_ns = crate::time::monotonic_ns();
    let mut total_executed = 0usize;
    let mut handoff_to_ksoftirqd = false;

    for restart in 0..MAX_SOFTIRQ_RESTART {
        // Clear the per-CPU syscall-return hint BEFORE claiming `pending` so any
        // concurrent producer re-arms both flags cleanly.
        cpu_local::clear_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
        let mask = slot.pending.swap(0, Ordering::AcqRel) & SOFTIRQ_ALL_MASK;
        if mask == 0 {
            break;
        }
        // lint-fetch-add: allow (statistics counter)
        slot.inline_passes.fetch_add(1, Ordering::Relaxed);
        total_executed += dispatch_mask(slot, mask);

        let remaining = slot.pending.load(Ordering::Acquire) & SOFTIRQ_ALL_MASK;
        if remaining == 0 {
            break;
        }

        let elapsed_ns = crate::time::monotonic_ns().saturating_sub(start_ns);
        let resched_wanted =
            current_cpu().need_resched.load(Ordering::Relaxed) || current_cpu().need_resched_lazy();

        if restart + 1 >= MAX_SOFTIRQ_RESTART || elapsed_ns >= MAX_SOFTIRQ_TIME_NS || resched_wanted
        {
            if slot.ksoftirqd_ready.load(Ordering::Acquire) {
                slot.ksoftirqd_running.store(true, Ordering::Release);
                // lint-fetch-add: allow (statistics counter)
                slot.overflow_handoffs.fetch_add(1, Ordering::Relaxed);
                handoff_to_ksoftirqd = true;
            } else {
                // `ksoftirqd/<cpu>` is not running yet (early boot / unit test):
                // re-arm the per-CPU flag so the next safe point drains the rest.
                cpu_local::set_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
            }
            break;
        }
    }

    drop(_active_guard);

    if handoff_to_ksoftirqd {
        wakeup_softirqd(cpu);
    }

    if DEFERRED_SOFTIRQ_STOP_SEQ.load(Ordering::Acquire) != stop_seq_before {
        if let Some(pid) = crate::process::current_pid() {
            let stopped_gen = crate::process::get_process(pid).and_then(|arc| {
                let proc = arc.lock();
                (proc.stopped && !proc.pending_kill.load(Ordering::Acquire))
                    .then_some(proc.generation)
            });
            if let Some(gen) = stopped_gen {
                crate::process::wait_for_job_control_resume_opts(pid, gen, true);
            }
        }
    }

    total_executed
}

/// Synchronously run every softirq vector once on the current CPU.
///
/// Used exclusively by the AP bootstrap barrier (`reschedule_if_needed_with_post_drain`)
/// where every deferred-work dependency must be exercised before `post_drain()`.
pub(crate) fn do_softirq_sync_all_for_boot_barrier() -> usize {
    register_default_softirqs();
    arm_periodic_tick_softirq_subtasks();

    let cpu = current_cpu_id();
    let slot = slot_for_cpu(cpu);
    if slot
        .active
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return 0;
    }
    let _active_guard = ActiveSoftirqGuard { slot };

    cpu_local::clear_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
    let _ = slot.pending.swap(0, Ordering::AcqRel);
    // lint-fetch-add: allow (statistics counter)
    slot.inline_passes.fetch_add(1, Ordering::Relaxed);
    dispatch_mask(slot, SOFTIRQ_ALL_MASK)
}

/// Execute one bounded softirq drain batch inside `ksoftirqd/<cpu>`.
fn drain_on_ksoftirqd(cpu: usize, slot: &'static PerCpuSoftirq) -> usize {
    register_default_softirqs();
    if slot.bh_disable_count.load(Ordering::Relaxed) > 0 {
        return 0;
    }
    if slot
        .active
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return 0;
    }
    let _active_guard = ActiveSoftirqGuard { slot };

    let start_ns = crate::time::monotonic_ns();
    let mut total = 0usize;
    for _ in 0..KSOFTIRQD_BATCH_RESTARTS {
        cpu_local::clear_cpu_sched_pending_flag(cpu, cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
        let mask = slot.pending.swap(0, Ordering::AcqRel) & SOFTIRQ_ALL_MASK;
        if mask == 0 {
            break;
        }
        // lint-fetch-add: allow (statistics counter)
        slot.ksoftirqd_passes.fetch_add(1, Ordering::Relaxed);
        total += dispatch_mask(slot, mask);

        if (slot.pending.load(Ordering::Acquire) & SOFTIRQ_ALL_MASK) == 0 {
            break;
        }
        let elapsed_ns = crate::time::monotonic_ns().saturating_sub(start_ns);
        if elapsed_ns >= MAX_SOFTIRQ_TIME_NS
            || current_cpu().need_resched.load(Ordering::Relaxed)
            || current_cpu().need_resched_lazy()
        {
            break;
        }
    }
    total
}

fn ksoftirqd_thread_fn(cpu: usize) -> i32 {
    if cpu >= MAX_CPUS {
        return -1;
    }
    let slot = &PER_CPU_SOFTIRQ[cpu];

    struct KsoftirqdExitGuard {
        cpu: usize,
        slot: &'static PerCpuSoftirq,
    }
    impl Drop for KsoftirqdExitGuard {
        fn drop(&mut self) {
            self.slot.ksoftirqd_ready.store(false, Ordering::Release);
            self.slot.ksoftirqd_running.store(false, Ordering::SeqCst);
            self.slot.ksoftirqd_pid.store(0, Ordering::Release);
            if (self.slot.pending.load(Ordering::SeqCst) & SOFTIRQ_ALL_MASK) != 0 {
                cpu_local::set_cpu_sched_pending_flag(
                    self.cpu,
                    cpu_local::SCHED_FLAG_SOFTIRQ_PENDING,
                );
            }
        }
    }

    slot.ksoftirqd_ready.store(true, Ordering::Release);
    let _exit_guard = KsoftirqdExitGuard { cpu, slot };

    while !kthread_should_stop() && !KSOFTIRQD_STOP_REQUESTED.load(Ordering::Acquire) {
        let epoch = slot.waitq.wake_epoch();

        if (slot.pending.load(Ordering::Acquire) & SOFTIRQ_ALL_MASK) != 0 {
            let _ = drain_on_ksoftirqd(cpu, slot);
            if (slot.pending.load(Ordering::Acquire) & SOFTIRQ_ALL_MASK) != 0 {
                // Yield cooperatively between burst batches so user tasks on
                // this CPU are never starved by softirq storms.
                crate::scheduler_hook::force_reschedule();
                continue;
            }
        }

        // Race-free idle transition: clear `ksoftirqd_running`, then SeqCst
        // re-check `pending` so no concurrent handoff can be lost.
        slot.ksoftirqd_running.store(false, Ordering::SeqCst);
        if (slot.pending.load(Ordering::SeqCst) & SOFTIRQ_ALL_MASK) != 0 {
            slot.ksoftirqd_running.store(true, Ordering::Release);
            continue;
        }

        if kthread_should_stop() || KSOFTIRQD_STOP_REQUESTED.load(Ordering::Acquire) {
            break;
        }

        match crate::syscall::wait_queue_uninterruptible_since(
            &slot.waitq,
            epoch,
            Some(KSOFTIRQD_IDLE_SLEEP_NS),
        ) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
            _ => crate::force_reschedule(),
        }
    }

    0
}

fn format_ksoftirqd_name(cpu: usize, buf: &mut [u8; 20]) -> &str {
    const PREFIX: &[u8] = b"ksoftirqd/";
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    let mut pos = PREFIX.len();
    if cpu >= 10 {
        buf[pos] = b'0' + ((cpu / 10) as u8);
        pos += 1;
    }
    buf[pos] = b'0' + ((cpu % 10) as u8);
    pos += 1;
    core::str::from_utf8(&buf[..pos]).unwrap_or("ksoftirqd/0")
}

/// Spawn one pinned `ksoftirqd/<cpu>` kernel thread per online CPU.
///
/// Must be called after interrupts are enabled (`sti`) and the scheduler is
/// ready. Idempotent for CPUs that already have a live `ksoftirqd/<cpu>`.
/// Returns the number of online `ksoftirqd/N` threads active after the call.
pub fn init_ksoftirqd() -> Result<usize, KthreadError> {
    register_default_softirqs();
    KSOFTIRQD_STOP_REQUESTED.store(false, Ordering::Release);

    let mask = online_cpu_mask();
    let target_mask = if mask == 0 { 1u64 } else { mask };
    let mut started = 0usize;
    let mut last_err: Option<KthreadError> = None;

    for cpu in 0..MAX_CPUS {
        if (target_mask & (1u64 << cpu)) == 0 {
            continue;
        }
        let slot = &PER_CPU_SOFTIRQ[cpu];
        if slot.ksoftirqd_pid.load(Ordering::Acquire) != 0 {
            started += 1;
            continue;
        }
        let mut name_buf = [0u8; 20];
        let name = format_ksoftirqd_name(cpu, &mut name_buf);
        match kthread_run_on_cpu(name, cpu, ksoftirqd_thread_fn, cpu) {
            Ok(handle) => {
                let pid: ProcessId = handle.pid();
                slot.ksoftirqd_pid.store(pid, Ordering::Release);
                let mut handles = KSOFTIRQD_HANDLES.lock();
                handles[cpu] = Some(handle);
                started += 1;
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }

    if started > 0 {
        Ok(started)
    } else {
        Err(last_err.unwrap_or(KthreadError::SchedulerUnavailable))
    }
}

/// Stop and join all spawned `ksoftirqd/N` kernel threads cleanly.
pub fn stop_ksoftirqd() {
    KSOFTIRQD_STOP_REQUESTED.store(true, Ordering::Release);
    for cpu in 0..MAX_CPUS {
        PER_CPU_SOFTIRQ[cpu].waitq.wake_all();
    }
    for cpu in 0..MAX_CPUS {
        let handle = KSOFTIRQD_HANDLES.lock()[cpu].take();
        if let Some(h) = handle {
            let _ = kthread_stop(h);
        }
    }
}

/// Return the PID of `ksoftirqd/<cpu>` if spawned.
#[inline]
pub fn ksoftirqd_pid(cpu: usize) -> Option<ProcessId> {
    if cpu >= MAX_CPUS {
        return None;
    }
    let pid = PER_CPU_SOFTIRQ[cpu].ksoftirqd_pid.load(Ordering::Acquire);
    (pid != 0).then_some(pid)
}

/// Read the invocation count for `(cpu, vec)`.
#[inline]
pub fn softirq_count(cpu: usize, vec: SoftirqVec) -> u64 {
    if cpu >= MAX_CPUS {
        return 0;
    }
    PER_CPU_SOFTIRQ[cpu].counts[vec as usize].load(Ordering::Relaxed)
}

/// Aggregate softirq execution telemetry across all CPUs.
pub fn softirq_stats_snapshot() -> SoftirqStats {
    let mut stats = SoftirqStats::default();
    for slot in &PER_CPU_SOFTIRQ {
        for (i, c) in slot.counts.iter().enumerate() {
            stats.per_vec_totals[i] =
                stats.per_vec_totals[i].saturating_add(c.load(Ordering::Relaxed));
        }
        stats.inline_passes = stats
            .inline_passes
            .saturating_add(slot.inline_passes.load(Ordering::Relaxed));
        stats.ksoftirqd_passes = stats
            .ksoftirqd_passes
            .saturating_add(slot.ksoftirqd_passes.load(Ordering::Relaxed));
        stats.overflow_handoffs = stats
            .overflow_handoffs
            .saturating_add(slot.overflow_handoffs.load(Ordering::Relaxed));
        if slot.ksoftirqd_ready.load(Ordering::Acquire) {
            stats.active_ksoftirqd_threads += 1;
        }
    }
    stats
}

/// Format Linux-compatible `/proc/softirqs` table for all online CPUs.
pub fn format_proc_softirqs() -> Result<String, SyscallError> {
    let mask = online_cpu_mask();
    let active_mask = if mask == 0 { 1u64 } else { mask };

    let mut online_cpus = [0usize; MAX_CPUS];
    let mut cpu_count = 0usize;
    for cpu in 0..MAX_CPUS {
        if (active_mask & (1u64 << cpu)) != 0 {
            online_cpus[cpu_count] = cpu;
            cpu_count += 1;
        }
    }

    let approx_len = 16 + cpu_count * 12 + NR_SOFTIRQS * (14 + cpu_count * 12);
    let mut out = String::new();
    out.try_reserve(approx_len)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Header row matching Linux `fs/proc/softirqs.c`.
    out.push_str("                    ");
    for &cpu in &online_cpus[..cpu_count] {
        let _ = write!(out, "CPU{:<8}", cpu);
    }
    out.push('\n');

    for (vec_idx, &name) in SOFTIRQ_NAMES.iter().enumerate() {
        let _ = write!(out, "{:>10}:", name);
        for &cpu in &online_cpus[..cpu_count] {
            let count = PER_CPU_SOFTIRQ[cpu].counts[vec_idx].load(Ordering::Relaxed);
            let _ = write!(out, " {:>10}", count);
        }
        out.push('\n');
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    static ORDER_LOG: Mutex<[u8; 16]> = Mutex::new([0u8; 16]);
    static ORDER_LEN: AtomicUsize = AtomicUsize::new(0);
    static BURST_REMAINING: AtomicUsize = AtomicUsize::new(0);

    fn record_vec(id: u8) {
        // lint-fetch-add: allow (unit test trace index)
        let idx = ORDER_LEN.fetch_add(1, Ordering::AcqRel);
        if idx < 16 {
            ORDER_LOG.lock()[idx] = id;
        }
    }

    fn probe_hi() {
        record_vec(SoftirqVec::Hi as u8);
    }

    fn probe_timer() {
        assert!(!current_cpu().in_soft_progress());
        record_vec(SoftirqVec::Timer as u8);
    }

    fn probe_net_rx() {
        record_vec(SoftirqVec::NetRx as u8);
        let rem = BURST_REMAINING.load(Ordering::Acquire);
        if rem > 0 {
            BURST_REMAINING.store(rem - 1, Ordering::Release);
            raise_softirq(SoftirqVec::NetRx);
        }
    }

    fn probe_rcu() {
        record_vec(SoftirqVec::Rcu as u8);
    }

    #[test]
    fn softirq_dispatch_policy_fail_closed_matrix() {
        // Normal pending mask runs inline.
        assert_eq!(
            decide_softirq_dispatch(
                SoftirqVec::NetRx.bit(),
                false,
                false,
                false,
                true,
                true,
                false
            ),
            SoftirqDispatch::RunInline
        );
        // Active ksoftirqd defers inline work to avoid stealing burst queue.
        assert_eq!(
            decide_softirq_dispatch(
                SoftirqVec::NetRx.bit(),
                false,
                false,
                false,
                true,
                true,
                true
            ),
            SoftirqDispatch::DeferToKsoftirqd
        );
        // Empty pending, BH disabled, active re-entry, hard IRQ, IF=0, or not ready all skip.
        assert_eq!(
            decide_softirq_dispatch(0, false, false, false, true, true, false),
            SoftirqDispatch::Skip
        );
        assert_eq!(
            decide_softirq_dispatch(SoftirqVec::Hi.bit(), true, false, false, true, true, false),
            SoftirqDispatch::Skip
        );
        assert_eq!(
            decide_softirq_dispatch(SoftirqVec::Hi.bit(), false, true, false, true, true, false),
            SoftirqDispatch::Skip
        );
        assert_eq!(
            decide_softirq_dispatch(SoftirqVec::Hi.bit(), false, false, true, true, true, false),
            SoftirqDispatch::Skip
        );
        assert_eq!(
            decide_softirq_dispatch(
                SoftirqVec::Hi.bit(),
                false,
                false,
                false,
                false,
                true,
                false
            ),
            SoftirqDispatch::Skip
        );
        assert_eq!(
            decide_softirq_dispatch(
                SoftirqVec::Hi.bit(),
                false,
                false,
                false,
                true,
                false,
                false
            ),
            SoftirqDispatch::Skip
        );
    }

    #[test]
    fn softirq_priority_order_bh_disable_and_burst_handoff() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        crate::scheduler_hook::mark_process_deferred_work_ready();
        register_default_softirqs();

        let saved: [usize; NR_SOFTIRQS] =
            core::array::from_fn(|i| SOFTIRQ_HANDLERS[i].load(Ordering::Acquire));

        let cpu = current_cpu_id();
        let slot = slot_for_cpu(cpu);
        slot.pending.store(0, Ordering::Release);
        slot.ksoftirqd_ready.store(false, Ordering::Release);
        slot.ksoftirqd_running.store(false, Ordering::Release);
        ORDER_LEN.store(0, Ordering::Release);
        BURST_REMAINING.store(0, Ordering::Release);

        open_softirq(SoftirqVec::Hi, probe_hi);
        open_softirq(SoftirqVec::Timer, probe_timer);
        open_softirq(SoftirqVec::NetRx, probe_net_rx);
        open_softirq(SoftirqVec::Rcu, probe_rcu);

        // 1. `BhDisableGuard` suppresses inline execution and drains upon outer drop
        //    in strict priority order: HI (0) -> TIMER (1) -> NET_RX (3) -> RCU (7).
        //    Another hosted test may briefly hold a preemption guard on CPU 0 right
        //    across `BhDisableGuard::drop`, causing `local_bh_enable()` to defer
        //    inline dispatch; retry the whole attempt when that happens.
        crate::retry_hosted_contention(|| {
            if !current_cpu().preemptible() {
                return None;
            }
            slot.pending.store(0, Ordering::Release);
            slot.ksoftirqd_running.store(false, Ordering::Release);
            ORDER_LEN.store(0, Ordering::Release);
            BURST_REMAINING.store(0, Ordering::Release);
            {
                let _bh1 = BhDisableGuard::new();
                assert!(in_softirq());
                assert!(!current_cpu().preemptible());
                {
                    let _bh2 = BhDisableGuard::new();
                    raise_softirq(SoftirqVec::Rcu);
                    raise_softirq(SoftirqVec::NetRx);
                    raise_softirq(SoftirqVec::Timer);
                    raise_softirq(SoftirqVec::Hi);
                    assert_eq!(do_softirq_inline(), 0);
                }
                // Still nested once; must not drain yet.
                assert!(in_softirq());
                assert_eq!(ORDER_LEN.load(Ordering::Acquire), 0);
            }
            assert!(!in_softirq());
            if ORDER_LEN.load(Ordering::Acquire) == 0 && local_softirq_pending() != 0 {
                // Deferred because another hosted test held a preemption guard
                // when `_bh1` dropped; wait for preemptibility and retry.
                return None;
            }
            Some(())
        });
        // Another test may hold a preemption guard on this CPU for a moment.
        crate::retry_hosted_contention(|| current_cpu().preemptible().then_some(()));
        assert_eq!(ORDER_LEN.load(Ordering::Acquire), 4);
        assert_eq!(
            &ORDER_LOG.lock()[..4],
            &[
                SoftirqVec::Hi as u8,
                SoftirqVec::Timer as u8,
                SoftirqVec::NetRx as u8,
                SoftirqVec::Rcu as u8
            ]
        );

        // 2. Burst exceeding `MAX_SOFTIRQ_RESTART` stops after 4 inline passes.
        //    When `ksoftirqd_ready == false`, `ksoftirqd_running` stays false so
        //    remaining work is never stranded on a non-existent kthread.
        //    Inline work also stops early after `MAX_SOFTIRQ_TIME_NS`, or when a
        //    wake in another test sets `need_resched`. Repeat a burst cut short so.
        let start_burst = |len: usize| {
            slot.pending.store(0, Ordering::Release);
            slot.ksoftirqd_running.store(false, Ordering::Release);
            current_cpu().clear_need_resched();
            ORDER_LEN.store(0, Ordering::Release);
            BURST_REMAINING.store(len, Ordering::Release);
            raise_softirq(SoftirqVec::NetRx);
            do_softirq_inline()
        };
        crate::retry_hosted_contention(|| {
            let ran = start_burst(MAX_SOFTIRQ_RESTART + 2);
            assert!(ran <= MAX_SOFTIRQ_RESTART);
            assert!(!slot.ksoftirqd_running.load(Ordering::Acquire));
            assert_ne!(local_softirq_pending() & SoftirqVec::NetRx.bit(), 0);
            if ran < MAX_SOFTIRQ_RESTART {
                return None;
            }
            // Second inline call finishes the remaining bursts.
            let ran2 = do_softirq_inline();
            assert!(ran2 <= 3);
            if ran2 < 3 {
                return None;
            }
            assert_eq!(local_softirq_pending(), 0);
            Some(())
        });

        // 3. When `ksoftirqd_ready == true`, overflow sets `ksoftirqd_running = true`
        //    and increments `overflow_handoffs`.
        slot.ksoftirqd_ready.store(true, Ordering::Release);
        crate::retry_hosted_contention(|| {
            let before_handoffs = slot.overflow_handoffs.load(Ordering::Relaxed);
            let ran = start_burst(MAX_SOFTIRQ_RESTART + 1);
            assert!(ran <= MAX_SOFTIRQ_RESTART);
            assert!(slot.ksoftirqd_running.load(Ordering::Acquire));
            assert_eq!(
                slot.overflow_handoffs.load(Ordering::Relaxed),
                before_handoffs + 1
            );
            (ran == MAX_SOFTIRQ_RESTART).then_some(())
        });
        // Subsequent inline call defers while `ksoftirqd_running == true`.
        assert_eq!(do_softirq_inline(), 0);

        // Clean up test state and restore default handlers.
        slot.pending.store(0, Ordering::Release);
        slot.ksoftirqd_ready.store(false, Ordering::Release);
        slot.ksoftirqd_running.store(false, Ordering::Release);
        BURST_REMAINING.store(0, Ordering::Release);
        for (i, h) in saved.into_iter().enumerate() {
            SOFTIRQ_HANDLERS[i].store(h, Ordering::Release);
        }

        // 4. `/proc/softirqs` formatting includes CPU header and all 8 vector rows.
        let text = format_proc_softirqs().expect("format /proc/softirqs");
        assert!(text.contains("CPU0"));
        for name in SOFTIRQ_NAMES {
            assert!(text.contains(name), "missing softirq row {}", name);
        }
    }

    #[test]
    fn net_tx_softirq_reraise_honors_resched_pending_and_backpressure() {
        // Continuation when drained == 0 (another drainer held ownership) and eligible work remains.
        assert!(should_reraise_net_tx_softirq(0, true, true, false));
        // Continuation when packets were drained and eligible work still remains.
        assert!(should_reraise_net_tx_softirq(16, true, false, false));
        // No re-raise when nothing is due yet.
        assert!(!should_reraise_net_tx_softirq(16, false, true, false));
        // No re-raise when neither drained nor resched_pending.
        assert!(!should_reraise_net_tx_softirq(0, true, false, false));
        // Backpressure suppresses immediate spin re-raise even if due work remains.
        assert!(!should_reraise_net_tx_softirq(16, true, true, true));
        assert!(!should_reraise_net_tx_softirq(0, true, true, true));

        // Verify user-IRQ-exit helper detects and drains pending NetTx softirq
        // without requiring a syscall or ksoftirqd timeout.
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        register_default_softirqs();
        let cpu = current_cpu_id();
        let slot = slot_for_cpu(cpu);
        let prev_ready = crate::scheduler_hook::process_deferred_work_ready();
        let prev_ksoftirqd_ready = slot.ksoftirqd_ready.load(Ordering::Acquire);
        let prev_ksoftirqd_running = slot.ksoftirqd_running.load(Ordering::Acquire);
        let prev_pending = slot.pending.load(Ordering::Acquire);
        let prev_sched_softirq = (current_cpu().sched_pending_flags.load(Ordering::Acquire)
            & cpu_local::SCHED_FLAG_SOFTIRQ_PENDING)
            != 0;
        let net_tx_idx = SoftirqVec::NetTx as usize;
        let saved_handler = SOFTIRQ_HANDLERS[net_tx_idx].load(Ordering::Acquire);
        struct RestoreSoftirqTestState {
            cpu: usize,
            slot: &'static PerCpuSoftirq,
            idx: usize,
            saved_handler: usize,
            prev_ready: bool,
            prev_ksoftirqd_ready: bool,
            prev_ksoftirqd_running: bool,
            prev_pending: u32,
            prev_sched_softirq: bool,
        }
        impl Drop for RestoreSoftirqTestState {
            fn drop(&mut self) {
                SOFTIRQ_HANDLERS[self.idx].store(self.saved_handler, Ordering::Release);
                self.slot
                    .ksoftirqd_ready
                    .store(self.prev_ksoftirqd_ready, Ordering::Release);
                self.slot
                    .ksoftirqd_running
                    .store(self.prev_ksoftirqd_running, Ordering::Release);
                self.slot
                    .pending
                    .store(self.prev_pending, Ordering::Release);
                if self.prev_sched_softirq {
                    cpu_local::set_cpu_sched_pending_flag(
                        self.cpu,
                        cpu_local::SCHED_FLAG_SOFTIRQ_PENDING,
                    );
                } else {
                    cpu_local::clear_cpu_sched_pending_flag(
                        self.cpu,
                        cpu_local::SCHED_FLAG_SOFTIRQ_PENDING,
                    );
                }
                crate::scheduler_hook::set_process_deferred_work_ready_for_test(self.prev_ready);
            }
        }
        let _restore = RestoreSoftirqTestState {
            cpu,
            slot,
            idx: net_tx_idx,
            saved_handler,
            prev_ready,
            prev_ksoftirqd_ready,
            prev_ksoftirqd_running,
            prev_pending,
            prev_sched_softirq,
        };
        static USER_EXIT_NET_TX_RUNS: AtomicUsize = AtomicUsize::new(0);
        fn count_net_tx() {
            // lint-fetch-add: allow (test invocation counter)
            USER_EXIT_NET_TX_RUNS.fetch_add(1, Ordering::AcqRel);
        }
        USER_EXIT_NET_TX_RUNS.store(0, Ordering::Release);
        SOFTIRQ_HANDLERS[net_tx_idx].store(count_net_tx as *const () as usize, Ordering::Release);
        crate::scheduler_hook::set_process_deferred_work_ready_for_test(true);
        slot.ksoftirqd_ready.store(false, Ordering::Release);
        slot.ksoftirqd_running.store(false, Ordering::Release);
        slot.pending.store(0, Ordering::Release);

        raise_softirq_irqoff(SoftirqVec::NetTx);
        assert!(has_pending_net_tx_softirq());
        drain_or_wake_net_tx_on_user_irq_exit();
        assert_eq!(USER_EXIT_NET_TX_RUNS.load(Ordering::Acquire), 1);
        assert!(!has_pending_net_tx_softirq());
    }
}
