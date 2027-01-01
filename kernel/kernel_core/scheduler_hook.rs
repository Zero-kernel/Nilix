//! 调度器回调钩子
//!
//! 提供调度器与其他模块之间的解耦接口，避免循环依赖。
//! - arch 模块通过此钩子调用调度器的定时器处理
//! - syscall 模块通过此钩子触发重调度检查

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use cpu_local::{current_cpu, current_cpu_id, CpuLocal, MAX_CPUS};
use spin::{Mutex, Once};

/// 定时器回调类型：在定时器中断时调用
pub type TimerCallback = fn();
/// Bounded callback runnable at an IRQ-return soft progress point after
/// `irq_exit` with IF=1. It must not sleep, schedule, or retain a lock across
/// a context switch. Spin/blocking MMIO work and fallible admitted heap
/// allocations (outside spinlocks) are permitted because the interrupted CPL3
/// context holds no kernel lock and nested CPL0 timers do not recurse into the
/// progress point.
pub type SoftProgressCallback = fn();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackRegistrationError {
    Full,
}

struct CallbackSlots<const N: usize> {
    slots: [Option<fn()>; N],
}

impl<const N: usize> CallbackSlots<N> {
    const fn new() -> Self {
        Self { slots: [None; N] }
    }

    fn register(&mut self, callback: fn()) -> Result<(), CallbackRegistrationError> {
        if self
            .slots
            .iter()
            .flatten()
            .any(|registered| core::ptr::fn_addr_eq(*registered, callback))
        {
            return Ok(());
        }
        let slot = self
            .slots
            .iter_mut()
            .find(|slot| slot.is_none())
            .ok_or(CallbackRegistrationError::Full)?;
        *slot = Some(callback);
        Ok(())
    }

    fn snapshot(&self) -> [Option<fn()>; N] {
        self.slots
    }
}

/// Lock-free append-only callback table for hot hard-IRQ dispatch paths.
///
/// Registrations are rare (boot-time) and serialized by `write_lock`. Each slot
/// address is stored with `Release` before `len` increments with `Release`, so
/// `invoke_all()` reads `len` and each slot lock-free with `Acquire` and zero
/// shared cache-line writes across CPUs.
struct AtomicCallbackSlots<const N: usize> {
    write_lock: Mutex<()>,
    slots: [AtomicUsize; N],
    len: AtomicUsize,
}

impl<const N: usize> AtomicCallbackSlots<N> {
    const fn new() -> Self {
        Self {
            write_lock: Mutex::new(()),
            slots: [const { AtomicUsize::new(0) }; N],
            len: AtomicUsize::new(0),
        }
    }

    fn register(&self, callback: fn()) -> Result<(), CallbackRegistrationError> {
        let _guard = self.write_lock.lock();
        let addr = callback as usize;
        let len = self.len.load(Ordering::Relaxed);
        for slot in &self.slots[..len] {
            if slot.load(Ordering::Relaxed) == addr {
                return Ok(());
            }
        }
        if len >= N {
            return Err(CallbackRegistrationError::Full);
        }
        self.slots[len].store(addr, Ordering::Release);
        self.len.store(len + 1, Ordering::Release);
        Ok(())
    }

    #[inline]
    fn invoke_all(&self) {
        let len = self.len.load(Ordering::Acquire).min(N);
        for slot in &self.slots[..len] {
            let addr = slot.load(Ordering::Acquire);
            if addr != 0 {
                // SAFETY: Every non-zero slot address was written from a valid
                // permanently resident kernel `fn()` before `self.len` was
                // published with `Release`, slots are append-only (never removed
                // or mutated once published), and bare `fn()` pointers share
                // size/representation with `usize` on x86_64.
                let cb: fn() = unsafe { core::mem::transmute::<usize, fn()>(addr) };
                cb();
            }
        }
    }
}

/// Distinguish a normal process-context scheduling point from the
/// timer IRQ-return fast path and voluntary `sched_yield()`. The IRQ-return
/// path remains strictly bounded, while voluntary yields rotate only among
/// locally queued runnable tasks without scanning remote CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReschedOrigin {
    Process,
    IrqReturn,
    VoluntaryYield,
}

/// 重调度回调类型：force=true 强制调度，false 仅在需要时调度
pub type ReschedCallback = fn(force: bool, origin: ReschedOrigin);

/// 全局定时器回调列表（支持多个回调，按注册顺序依次调用）
const MAX_TIMER_CALLBACKS: usize = 8;
const MAX_DEFERRED_CALLBACKS: usize = 8;
static TIMER_CBS: AtomicCallbackSlots<MAX_TIMER_CALLBACKS> = AtomicCallbackSlots::new();
static SOFT_PROGRESS_CBS: Mutex<CallbackSlots<MAX_DEFERRED_CALLBACKS>> =
    Mutex::new(CallbackSlots::new());

/// 全局重调度回调
/// Immutable after early scheduler initialization. IRQ-return
/// scheduling reads this without acquiring a spin lock while IF=0.
static RESCHED_CB: Once<ReschedCallback> = Once::new();

/// P1-A D1-ARC-ENTRY-STATE: optional kernel-GS assertion registered by `arch`
/// after `init_syscall_percpu` (avoids arch ↔ kernel_core crate cycle).
static KERNEL_GS_ASSERT: Once<fn()> = Once::new();

/// Fast lock-free predicate registered by `sched` proving that a voluntary
/// `sched_yield()` on `cpu` is a strict no-op (non-idle CPU, `published_queue_len <= 1`,
/// no pending prev/affinity/balance/wake-kick work).
static FAST_VOLUNTARY_YIELD_NOOP_CB: Once<fn(usize) -> bool> = Once::new();

/// Callback registered by `sched` to re-bucket a task in its owning runqueue
/// and arm preemption after its scheduling policy, RT priority, or nice value
/// changes in process context (must be called with zero PCB/PROCESS_TABLE locks).
static SCHED_PARAM_CHANGED_CB: Once<fn(usize)> = Once::new();

/// Callback registered by `sched` to finish `PENDING_PREV_ON_CPU` on the
/// incoming stack of a freshly entered Ring-0 kthread (mirroring the
/// resumed-task and first-user-task switch tails).
static KTHREAD_ENTRY_TAIL_CB: Once<fn()> = Once::new();

/// IRQ-safe lock-free callback registered by `sched` to take matching per-CPU
/// deferred tick samples `(user_ticks, sys_ticks)` for `(pid, generation)` on
/// the current CPU before pre-park / local execution settlement.
static TAKE_CURRENT_TICK_DEBT_CB: Once<fn(usize, u64) -> (u64, u64)> = Once::new();

/// Lock-free callback registered by `sched` to peek matching per-CPU deferred
/// tick samples `(user_ticks, sys_ticks)` for `(pid, generation)` on a remote
/// owning CPU during pre-migration/remote settlement so hierarchical cgroup
/// `cpu.stat` attributes pending kernel-mode samples to the originating cgroup
/// before membership changes (B4-04 / C4-M4).
static PEEK_REMOTE_TICK_DEBT_CB: Once<fn(usize, usize, u64) -> (u64, u64)> = Once::new();

/// Callback registered by `sched` to query a coherent snapshot of the target
/// task's current runqueue runnable fair/idle load (`Some(0)` ONLY when confirmed
/// empty with zero contended PCBs, `Some(load > 0)` when any Fair/Idle task is
/// runnable, or `None` when contended/unavailable) for Linux-parity
/// `sched_rr_get_interval(2)`.
static RQ_FAIR_LOAD_CB: Once<fn(usize, usize) -> Option<u64>> = Once::new();

/// Register the IRQ-safe per-CPU deferred tick-debt drain callback (call once from sched init).
pub fn register_take_current_tick_debt_callback(cb: fn(usize, u64) -> (u64, u64)) {
    let _ = TAKE_CURRENT_TICK_DEBT_CB.call_once(|| cb);
}

/// Consume any deferred tick samples `(user_ticks, sys_ticks)` recorded for
/// `(pid, generation)` on the current CPU. Caller MUST have local IRQs masked.
#[inline]
pub fn take_current_tick_debt_for_self(pid: usize, generation: u64) -> (u64, u64) {
    TAKE_CURRENT_TICK_DEBT_CB
        .get()
        .copied()
        .map_or((0, 0), |cb| cb(pid, generation))
}

/// Register the lock-free remote per-CPU deferred tick-debt peek callback (call once from sched init).
pub fn register_peek_remote_tick_debt_callback(cb: fn(usize, usize, u64) -> (u64, u64)) {
    let _ = PEEK_REMOTE_TICK_DEBT_CB.call_once(|| cb);
}

/// Lock-free peek of any deferred tick samples `(user_ticks, sys_ticks)` queued
/// on `cpu_id` for `(pid, generation)` without consuming them.
#[inline]
pub fn peek_remote_tick_debt_samples(cpu_id: usize, pid: usize, generation: u64) -> (u64, u64) {
    PEEK_REMOTE_TICK_DEBT_CB
        .get()
        .copied()
        .map_or((0, 0), |cb| cb(cpu_id, pid, generation))
}

/// Register the target-task runqueue fair-load snapshot callback (call once from sched init).
pub fn register_rq_fair_load_callback(cb: fn(usize, usize) -> Option<u64>) {
    let _ = RQ_FAIR_LOAD_CB.call_once(|| cb);
}

/// Query a coherent snapshot of runnable fair/idle load on the runqueue
/// currently owning `pid` (falling back to `fallback_cpu` when off-queue),
/// returning `None` if the scheduler callback is unregistered or sampling
/// encountered transient contention.
#[inline]
pub fn query_task_rq_fair_load(pid: usize, fallback_cpu: usize) -> Option<u64> {
    RQ_FAIR_LOAD_CB
        .get()
        .copied()
        .and_then(|cb| cb(pid, fallback_cpu))
}

/// Register the post-switch tail invoked by `kthread_entry_trampoline`.
pub fn register_kthread_entry_tail_callback(cb: fn()) {
    let _ = KTHREAD_ENTRY_TAIL_CB.call_once(|| cb);
}

/// Complete the scheduler post-switch tail on a newly entered kthread stack.
#[inline]
pub fn finish_kthread_entry_tail() {
    if let Some(cb) = KTHREAD_ENTRY_TAIL_CB.get().copied() {
        cb();
    }
}

/// Register the fast-leaf voluntary-yield no-op check (call once from sched init).
pub fn register_fast_voluntary_yield_noop_callback(cb: fn(usize) -> bool) {
    let _ = FAST_VOLUNTARY_YIELD_NOOP_CB.call_once(|| cb);
}

/// Register the scheduling parameter change hook (call once from sched init).
pub fn register_sched_param_changed_callback(cb: fn(usize)) {
    let _ = SCHED_PARAM_CHANGED_CB.call_once(|| cb);
}

/// Notify the scheduler that `pid`'s scheduling policy, priority, or weight changed.
///
/// Caller MUST be in process context (`IF=1`) and hold NO `PROCESS_TABLE` or PCB locks
/// so the scheduler can acquire `READY_QUEUE` (L3) -> `PCB` (L5) in canonical order.
#[inline]
pub fn notify_sched_param_changed(pid: usize) {
    if let Some(cb) = SCHED_PARAM_CHANGED_CB.get().copied() {
        cb(pid);
    }
}

#[inline]
pub fn can_fast_voluntary_yield_noop(cpu: usize) -> bool {
    FAST_VOLUNTARY_YIELD_NOOP_CB.get().is_some_and(|cb| cb(cpu))
}

/// Lock-free check for whether the syscall-return deferred-work & reschedule
/// path has zero pending work on the current CPU.
#[inline(always)]
pub fn syscall_return_is_idle() -> bool {
    let per_cpu = current_cpu();
    cpu_local::deferred_work_bits_raw() == 0
        && !per_cpu.has_periodic_tick_pending()
        && !per_cpu.need_resched.load(Ordering::Acquire)
        && !is_mandatory_desched_pending()
        && per_cpu.sched_pending_flags.load(Ordering::Acquire) == 0
        && !net::has_pending_port_uncharges_fast()
}

/// Zero-call `GsBase` variant of [`syscall_return_is_idle`] for Tier-0 leaf
/// dispatch (returns `false` before `GsBase` identity is active).
#[inline(always)]
pub fn syscall_return_is_idle_gs_fast() -> bool {
    let Some(per_cpu) = cpu_local::try_current_cpu_gs_fast() else {
        return false;
    };
    cpu_local::deferred_work_bits_raw() == 0
        && !per_cpu.has_periodic_tick_pending()
        && !per_cpu.need_resched.load(Ordering::Acquire)
        && !is_mandatory_desched_pending()
        && per_cpu.sched_pending_flags.load(Ordering::Acquire) == 0
        && !net::has_pending_port_uncharges_fast()
}

/// Register the P1-A kernel-GS entry-state checker (call once from arch init).
pub fn register_kernel_gs_assert(f: fn()) {
    let _ = KERNEL_GS_ASSERT.call_once(|| f);
}

#[inline]
pub fn assert_kernel_entry_state() {
    if let Some(f) = KERNEL_GS_ASSERT.get().copied() {
        f();
    }
}

/// 【关键修复】从中断上下文延迟的抢占请求标志
///
/// 在中断上下文中不能直接调用 switch_context（会导致栈和特权级问题），
/// 只设置此标志，由安全路径（syscall 返回或 `cond_resched()` 自愿抢占点）消费。
///
#[repr(align(64))]
struct CacheAlignedAtomicBool(AtomicBool);

impl CacheAlignedAtomicBool {
    const fn new(val: bool) -> Self {
        Self(AtomicBool::new(val))
    }
}

const _: () = {
    assert!(core::mem::size_of::<CacheAlignedAtomicBool>() >= 64);
    assert!(core::mem::align_of::<CacheAlignedAtomicBool>() == 64);
};

/// Per-CPU static `.bss` array indexed by `current_cpu_id()`,
/// giving `cond_resched()` a single-load fast path with zero `Once`/heap indirection
/// and zero cross-CPU cache-line false sharing.
static IRQ_RESCHED_PENDING: [CacheAlignedAtomicBool; MAX_CPUS] =
    [const { CacheAlignedAtomicBool::new(false) }; MAX_CPUS];

#[inline]
fn irq_resched_pending_slot() -> &'static AtomicBool {
    let cpu = current_cpu_id();
    &IRQ_RESCHED_PENDING[cpu.min(MAX_CPUS - 1)].0
}

/// Total voluntary kernel-loop preemption points that triggered a reschedule.
static COND_RESCHED_SWITCHES: AtomicU64 = AtomicU64::new(0);
/// Total `PREEMPT_LAZY` voluntary switches consumed by `cond_resched()` or syscall return.
static PREEMPT_LAZY_SWITCHES: AtomicU64 = AtomicU64::new(0);

/// RAII guard that disables voluntary kernel preemption (`cond_resched()`)
/// for the guard's lexical scope by incrementing/decrementing `preempt_count`.
pub struct PreemptDisableGuard {
    _private: (),
}

impl PreemptDisableGuard {
    #[inline]
    pub fn new() -> Self {
        current_cpu().preempt_disable();
        Self { _private: () }
    }
}

impl Default for PreemptDisableGuard {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PreemptDisableGuard {
    #[inline]
    fn drop(&mut self) {
        current_cpu().preempt_enable();
    }
}

/// Level-triggered request for process-safe deferred callbacks. IRQ producers
/// set it; a CPL3-return soft progress point or ordinary process scheduling
/// swaps it clear before taking the callback snapshot. Racing producers re-arm
/// the level and are never overwritten after callback execution.
static IRQ_SOFT_PROGRESS_PENDING: AtomicBool = AtomicBool::new(false);

/// one-way publication barrier for process-context deferred work.
///
/// APs become interrupt-capable during SMP bring-up, before the scheduler,
/// IPC callbacks, IOMMU soft-progress callbacks, and network/socket globals are
/// fully initialized. No process-context drain may cross this gate until the
/// BSP has published every dependency. A Release publication paired with the
/// Acquire reads below also makes those initialization writes visible to APs.
static PROCESS_DEFERRED_WORK_READY: AtomicBool = AtomicBool::new(false);

/// Coalesced global bitmask of pending process-context deferred work.
///
/// Bit 31 (`DEFERRED_BIT_NOT_READY`) starts set and is cleared once by
/// `mark_process_deferred_work_ready()`. Periodic 1 kHz timer ticks are tracked
/// per CPU in `PerCpuData::periodic_tick_pending` rather than bouncing this
/// global cache line; when `GLOBAL_SYSCALL_BLOCKERS == 0` AND
/// `!current_cpu().has_periodic_tick_pending()`, `reschedule_if_needed_syscall_return()`
/// proves in local L1 loads that deferred-work readiness is published and no
/// global or local periodic deferred subsystem has pending work.
pub const DEFERRED_BIT_SOFT_PROGRESS: u32 = 1 << 0;
pub const DEFERRED_BIT_TCP_TIMERS: u32 = 1 << 1;
pub const DEFERRED_BIT_PROCESS_TIMERS: u32 = 1 << 2;
pub const DEFERRED_BIT_TIMERFDS: u32 = 1 << 3;
pub const DEFERRED_BIT_STDIN_WAKES: u32 = 1 << 4;
pub const DEFERRED_BIT_SOCKET_WAITER_CLEANUP: u32 = 1 << 5;
pub const DEFERRED_BIT_IRQ_TERMINATES: u32 = 1 << 6;
pub const DEFERRED_BIT_THREAD_AUTOREAP: u32 = 1 << 7;
pub const DEFERRED_BIT_RCU_OR_KSTACK: u32 = 1 << 8;
pub const DEFERRED_BIT_PERIODIC_TICK: u32 = 1 << 9;
pub const DEFERRED_BIT_BALANCE_DUE: u32 = 1 << 10;
pub const DEFERRED_BIT_SOFTIRQ: u32 = 1 << 11;
pub(crate) const DEFERRED_BIT_IPC_RETIREMENT: u32 = 1 << 12;
const DEFERRED_BIT_ORPHAN_DISPATCH: u32 = 1 << 13;
const DEFERRED_BIT_LOOP_AUTOCLEAR: u32 = 1 << 14;
/// Process-context sleepable deferred drain for non-sleeping workqueue worker
/// wakes (`try_queue_work_nosleep`) and cold-start perf/io_uring workqueue
/// handoffs.
pub(crate) const DEFERRED_BIT_PERF_PROCESS_WORK: u32 = 1 << 15;
pub(crate) const DEFERRED_BIT_FS_SHUTDOWN: u32 = 1 << 16;
/// Process-context sleepable deferred drain for cgroup IO PSI reconciliation
/// when all non-blocking softirq workqueue handoffs were rejected (`B15-M2`).
pub(crate) const DEFERRED_BIT_PSI_PROCESS_WORK: u32 = 1 << 17;
pub(crate) const DEFERRED_BIT_NOT_READY: u32 = 1 << 31;
const DEFERRED_WORK_CLEAR_MASK: u32 = !DEFERRED_BIT_NOT_READY;

// A first workqueue submission can start or wait for an executor. Dispatch
// only from a full process-context boundary, never from IRQ/soft progress.
static ORPHAN_DISPATCH: Once<fn()> = Once::new();
static LOOP_AUTOCLEAR_DISPATCH: Once<fn()> = Once::new();

pub fn register_orphan_dispatch(dispatch: fn()) {
    ORPHAN_DISPATCH.call_once(|| dispatch);
}

pub fn request_orphan_dispatch() {
    notify_deferred_work(DEFERRED_BIT_ORPHAN_DISPATCH);
}

/// Register the process-context deferred loop autoclear recovery callback.
/// Runs strictly from full process-context boundaries (never IRQ/softirq/soft-progress)
/// so workqueue re-enqueue and backing-filesystem teardown obey kernel context rules.
pub fn register_loop_autoclear_dispatch(dispatch: fn()) {
    LOOP_AUTOCLEAR_DISPATCH.call_once(|| dispatch);
}

/// Request process-context deferred loop autoclear recovery (lock-free, IRQ-safe).
pub fn request_loop_autoclear_dispatch() {
    notify_deferred_work(DEFERRED_BIT_LOOP_AUTOCLEAR);
}

/// Mark one or more coalesced deferred-work bits pending (`SeqCst`).
/// Must be called AFTER setting the producer's subsystem flag so consumers that
/// clear `DEFERRED_WORK_BITS` before draining cannot miss concurrent publications.
#[inline]
pub fn notify_deferred_work(bits: u32) {
    cpu_local::set_syscall_fast_blocker(bits as u64);
}

/// R169-L9/L10/L11: cadence of the global stranded-port-charge sweep. One
/// `sweep_stranded_port_charges()` pass runs every `PORT_CHARGE_SWEEP_INTERVAL`
/// full process-context deferred-work drains, amortizing its full-map scan. A
/// global counter (a coarse rate gate; exact per-CPU accuracy is unnecessary)
/// drives it. The sweep is enqueue-only and the correctness backstop for dead-
/// `Weak` port-charge reclamation, so the interval only affects RECLAIM LATENCY,
/// never correctness (`delete_cgroup` sweeps synchronously before its gate).
const PORT_CHARGE_SWEEP_INTERVAL: u32 = 2048;
static PORT_CHARGE_SWEEP_TICK: CpuLocal<AtomicU32> = CpuLocal::new(|| AtomicU32::new(0));

/// Initialize the scheduler's per-CPU port charge sweep counters during boot.
/// The IRQ reschedule flags already have static storage.
pub fn force_init_resched_locals() {
    PORT_CHARGE_SWEEP_TICK.force_init();
}

/// 注册定时器回调
///
/// 支持多个回调注册，调度器和超时处理可以同时注册
/// 调度器在初始化时调用此函数注册 on_clock_tick 处理器
///
/// Disable interrupts while serializing `TIMER_CBS` registration; timer-IRQ
/// invocation (`TIMER_CBS.invoke_all()`) is lock-free.
pub fn register_timer_callback(cb: TimerCallback) -> Result<(), CallbackRegistrationError> {
    x86_64::instructions::interrupts::without_interrupts(|| TIMER_CBS.register(cb))
}

/// Register fixed-capacity process-context deferred work. Registration is
/// checked and allocation-free; callbacks are copied out before invocation.
pub fn register_soft_progress_callback(
    cb: SoftProgressCallback,
) -> Result<(), CallbackRegistrationError> {
    x86_64::instructions::interrupts::without_interrupts(|| SOFT_PROGRESS_CBS.lock().register(cb))
}

/// Hosted test helper: register a soft-progress callback without executing
/// privileged `cli`/`sti`, and allow restoring `PROCESS_DEFERRED_WORK_READY`.
#[cfg(test)]
pub(crate) fn register_soft_progress_callback_for_test(
    cb: SoftProgressCallback,
) -> Result<(), CallbackRegistrationError> {
    SOFT_PROGRESS_CBS.lock().register(cb)
}

#[cfg(test)]
pub(crate) fn set_process_deferred_work_ready_for_test(ready: bool) {
    PROCESS_DEFERRED_WORK_READY.store(ready, Ordering::Release);
}

/// Request process-safe deferred work from IRQ context.
#[inline]
pub fn request_soft_progress_from_irq() {
    IRQ_SOFT_PROGRESS_PENDING.store(true, Ordering::Release);
    notify_deferred_work(DEFERRED_BIT_SOFT_PROGRESS);
}

/// Publish that every dependency of the process-context deferred-work drain is
/// initialized. This is a one-way boot transition and must be called only by
/// the BSP after all callback registrations and subsystem globals are complete.
#[inline]
pub fn mark_process_deferred_work_ready() {
    PROCESS_DEFERRED_WORK_READY.store(true, Ordering::Release);
    cpu_local::clear_syscall_fast_blocker(DEFERRED_BIT_NOT_READY as u64);
}

/// Whether process-context deferred work may run on this CPU.
#[inline]
pub fn process_deferred_work_ready() -> bool {
    PROCESS_DEFERRED_WORK_READY.load(Ordering::Acquire)
}

fn drain_level_triggered_deferred(pending: &AtomicBool, mut invoke_snapshot: impl FnMut()) -> bool {
    if !pending.load(Ordering::Acquire) || !pending.swap(false, Ordering::AcqRel) {
        return false;
    }
    invoke_snapshot();
    true
}

/// Run the fixed deferred callback snapshot at a safe process-context progress
/// point. Callers must have completed IRQ accounting and enabled interrupts.
pub fn drain_requested_soft_progress() {
    drain_requested_soft_progress_inner(true);
}

fn drain_requested_soft_progress_inner(check_gs: bool) {
    debug_assert!(
        x86_64::instructions::interrupts::are_enabled(),
        "deferred callbacks require IF=1"
    );
    debug_assert!(
        !current_cpu().in_irq(),
        "deferred callbacks require irq_count=0"
    );

    // Retain the level-triggered pending bit until the BSP has
    // published every callback dependency. This also protects the direct
    // CPL3 IRQ-return progress point, not only reschedule_if_needed().
    if !process_deferred_work_ready() {
        return;
    }
    if check_gs {
        assert_kernel_entry_state();
    }

    // Opportunistic 60 Hz framebuffer flush for coalesced scroll frames.
    // Running here covers both syscall-return / idle loops (`reschedule_if_needed`)
    // and timer-IRQ return to syscall-free Ring-3 code (`returning_to_user`), with
    // IF=1, irq_count=0, and no kernel locks held. On contention `FB_DIRTY` stays
    // set so the next timer tick retries.
    drivers::framebuffer::flush_if_due();

    // Fast path: skip `try_enter_soft_progress()` atomic RMW when nothing is pending.
    if !IRQ_SOFT_PROGRESS_PENDING.load(Ordering::Acquire) {
        return;
    }
    if !check_gs {
        assert_kernel_entry_state();
    }

    // IRQ return enables IF before reaching this shared drain,
    // but the interrupted task is still not an ordinary task-context owner.
    // Mark the whole snapshot/invocation window so KCOV admission remains
    // fail-closed on both the IRQ-return and normal scheduler paths.  The
    // guard is non-reentrant; a callback that tries to drain recursively is
    // rejected instead of inheriting ambiguous task attribution.
    let Some(_soft_progress_guard) = cpu_local::try_enter_soft_progress() else {
        return;
    };

    let _ = drain_level_triggered_deferred(&IRQ_SOFT_PROGRESS_PENDING, || {
        let deferred_callbacks = SOFT_PROGRESS_CBS.lock().snapshot();
        for callback in deferred_callbacks.iter().flatten() {
            callback();
        }
    });
}

/// Run the level-triggered soft-progress callbacks from inside `SoftirqVec::Hi`,
/// scoping `SoftProgressGuard` strictly to the `SOFT_PROGRESS_CBS` snapshot.
pub(crate) fn drain_requested_soft_progress_from_softirq() {
    drain_requested_soft_progress_inner(false);
}

/// Rate-gated stranded ephemeral-port-charge sweep invoked by `SoftirqVec::NetTx`.
pub(crate) fn sweep_stranded_port_charges_if_due() {
    let prev = PORT_CHARGE_SWEEP_TICK.with(|tick| {
        let prev = tick.load(Ordering::Relaxed);
        tick.store(prev.wrapping_add(1), Ordering::Relaxed);
        prev
    });
    if prev % PORT_CHARGE_SWEEP_INTERVAL == 0 {
        net::socket_table().sweep_stranded_port_charges();
    }
}

/// 注册重调度回调
///
/// 调度器在初始化时调用此函数注册 reschedule_now 处理器
pub fn register_resched_callback(cb: ReschedCallback) {
    RESCHED_CB.call_once(|| cb);
}

/// 调用定时器回调
///
/// 遍历所有注册的回调并依次调用
/// 由 arch 模块的定时器中断处理器调用
///
/// # Codex Review Fix
///
/// Use fixed-size stack array instead of Vec::clone() to avoid heap
/// allocation in IRQ context. MAX_TIMER_CALLBACKS limits the number
/// of callbacks (typically just scheduler tick + waitqueue timeout).
///
/// # E.4 RCU Integration
///
/// Marks a quiescent state after processing callbacks. The timer tick
/// is a natural quiescent point since no RCU readers should be active
/// in IRQ context.
#[repr(align(64))]
struct CacheAlignedTickContext {
    user_mode: AtomicBool,
    delta: AtomicU64,
}

impl CacheAlignedTickContext {
    const fn new() -> Self {
        Self {
            user_mode: AtomicBool::new(false),
            delta: AtomicU64::new(1),
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<CacheAlignedTickContext>() >= 64);
    assert!(core::mem::align_of::<CacheAlignedTickContext>() == 64);
};

/// Per-CPU tick context recorded by the arch timer hard-IRQ right before calling
/// `on_scheduler_tick_with_mode_and_delta`, isolated to one 64-byte cache line
/// per CPU to eliminate cross-CPU false sharing at 1 kHz.
static CURRENT_TICK_CONTEXT: [CacheAlignedTickContext; cpu_local::max_cpus()] =
    [const { CacheAlignedTickContext::new() }; cpu_local::max_cpus()];

/// Query whether the timer tick currently executing on this CPU interrupted
/// Ring 3 user mode (`true`) or Ring 0 kernel mode (`false`).
#[inline]
pub fn current_tick_in_user_mode() -> bool {
    let cpu_id = cpu_local::current_cpu_id();
    CURRENT_TICK_CONTEXT
        .get(cpu_id)
        .is_some_and(|slot| slot.user_mode.load(Ordering::Relaxed))
}

/// Query elapsed millisecond ticks represented by the timer tick currently
/// executing on this CPU (normally `1`, or `> 1` when exiting `NO_HZ_IDLE`).
#[inline]
pub fn current_tick_delta() -> u64 {
    let cpu_id = cpu_local::current_cpu_id();
    CURRENT_TICK_CONTEXT
        .get(cpu_id)
        .map_or(1, |slot| slot.delta.load(Ordering::Relaxed).max(1))
}

/// Record whether the interrupted frame was Ring 3 user mode and invoke the
/// scheduler tick callbacks.
#[inline]
pub fn on_scheduler_tick_with_mode(in_user_mode: bool) {
    on_scheduler_tick_with_mode_and_delta(in_user_mode, 1);
}

/// Record interrupted execution mode and elapsed tick count (for `NO_HZ_IDLE`
/// catchup accounting) and invoke the scheduler tick callbacks.
#[inline]
pub fn on_scheduler_tick_with_mode_and_delta(in_user_mode: bool, delta_ticks: u64) {
    let cpu_id = cpu_local::current_cpu_id();
    if let Some(slot) = CURRENT_TICK_CONTEXT.get(cpu_id) {
        slot.user_mode.store(in_user_mode, Ordering::Relaxed);
        slot.delta.store(delta_ticks.max(1), Ordering::Relaxed);
    }
    on_scheduler_tick();
    if let Some(slot) = CURRENT_TICK_CONTEXT.get(cpu_id) {
        slot.user_mode.store(false, Ordering::Relaxed);
        slot.delta.store(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn on_scheduler_tick() {
    // Lock-free invocation of append-only registered timer callbacks (no heap
    // allocation and no global spinlock contention across 1 kHz per-CPU ticks).
    TIMER_CBS.invoke_all();

    // Use rcu_timer_tick() instead of just rcu_quiescent_state().
    // This not only marks quiescent state but also tries to advance
    // COMPLETED_EPOCH, enabling callback progress on idle CPUs.
    crate::rcu::rcu_timer_tick();
    // Arm THIS CPU's local periodic-tick flag rather than bouncing global
    // `GLOBAL_SYSCALL_BLOCKERS` across all CPUs at 1 kHz per core.
    current_cpu().set_periodic_tick_pending();
}

/// Fast syscall-return deferred-work and reschedule check.
///
/// Only valid on a running Ring-3 task's syscall return (where the current CPU
/// is guaranteed non-idle and interrupts are enabled). When zero global
/// deferred-work bits, zero per-CPU reschedule/housekeeping flags, and zero
/// pending port uncharges exist, returns immediately without touching
/// `wait_kick`, `CpuLocal`, or the indirect `RESCHED_CB` scheduler callback.
#[inline(always)]
pub fn reschedule_if_needed_syscall_return() {
    let per_cpu = current_cpu();
    if cpu_local::deferred_work_bits_raw() == 0
        && !per_cpu.has_periodic_tick_pending()
        && !per_cpu.need_resched.load(Ordering::Acquire)
        && !is_mandatory_desched_pending()
        && per_cpu.sched_pending_flags.load(Ordering::Acquire) == 0
        && !net::has_pending_port_uncharges_fast()
    {
        return;
    }
    reschedule_if_needed_inner(None, None);
}

/// Record that an IPC/wait-queue wake readied at least one blocked task so the
/// next lock-free scheduling boundary (syscall return / deferred drain) issues
/// targeted wakeup preemption (`wait_kick::kick_published`) for both local and
/// busy remote target CPUs. Lock-free and IRQ-safe.
#[inline]
pub fn request_wake_preempt() {
    current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
}

/// Flush pending wake kicks on the current CPU (process context, no lock held):
/// delegates to [`crate::wait_kick::flush_wake_kicks`], which atomically checks
/// `SCHED_FLAG_WAKE_PREEMPT` under `without_interrupts` and drains either
/// `published[this]` (for targeted wakeup preemption) or `pending[this]` (for
/// halted-only kicks) without any racing-IRQ window.
#[inline]
pub fn flush_wake_kicks_or_preempt() {
    let flags = current_cpu().sched_pending_flags.load(Ordering::Acquire);
    if (flags & (cpu_local::SCHED_FLAG_WAKE_PREEMPT | cpu_local::SCHED_FLAG_WAKE_KICK)) != 0 {
        crate::wait_kick::flush_wake_kicks();
    }
}

/// 检查并执行重调度（如果需要）
///
/// 由系统调用返回路径调用，仅在 NEED_RESCHED 或 IRQ_RESCHED_PENDING 标志置位时执行调度
///
/// Also drains any deferred TCP timer work that couldn't complete
/// in IRQ context due to lock contention.
///
/// Uses per-CPU IRQ_RESCHED_PENDING flag.
///
/// # E.4 RCU Integration
///
/// Drains RCU callbacks whose grace period has completed. This is the main
/// process-context path where deferred destruction work gets done.
#[inline]
pub fn reschedule_if_needed() {
    reschedule_if_needed_inner(None, None);
}

/// Run the full process-context deferred drain, invoke `post_drain`, and only
/// then enter the scheduler callback.
///
/// The AP bootstrap acknowledgement must be published after every
/// deferred-work dependency has been exercised, but before the reschedule
/// callback can context-switch and delay the AP's return indefinitely. The
/// hook must therefore be allocation-free, nonblocking, and safe with IRQs
/// enabled.
#[inline]
pub fn reschedule_if_needed_with_post_drain(post_drain: fn()) {
    reschedule_if_needed_inner(Some(post_drain), None);
}

/// Run the full process-context deferred drain and then force a reschedule
/// even when `NEED_RESCHED` and `IRQ_RESCHED_PENDING` are clear.
///
/// Used by kernel-internal yield/retry loops that do not pass through the
/// syscall-return safe point on each iteration (`yield_and_halt`, stdin/accept
/// retry loops) so they both make deferred-work progress and actually
/// yield the CPU instead of spinning until quantum expiry.
#[inline]
pub fn drain_and_force_reschedule() {
    reschedule_if_needed_inner(None, Some(ReschedOrigin::Process));
}

/// Run the full process-context deferred drain once and then execute a
/// voluntary local yield (`sched_yield()`).
///
/// Combining the U10-3 deferred-work drain with `ReschedOrigin::VoluntaryYield`
/// guarantees pending deferred work (e.g. IRQ stdin wakes, autoreap, RCU) is
/// drained BEFORE switching away (even if the yielding task is stopped before
/// returning), while eliminating the duplicate drain and reschedule previously
/// performed across `sys_yield()` and `finish_syscall_tail()`.
#[inline]
pub fn drain_and_yield_reschedule() {
    if process_deferred_work_ready() {
        reschedule_if_needed_inner(None, Some(ReschedOrigin::VoluntaryYield));
    } else {
        yield_reschedule();
    }
}

#[inline]
fn resolve_resched_dispatch(
    irq_pending: bool,
    forced_origin: Option<ReschedOrigin>,
) -> (bool, ReschedOrigin) {
    if irq_pending {
        (true, ReschedOrigin::Process)
    } else if let Some(origin) = forced_origin {
        (true, origin)
    } else {
        (false, ReschedOrigin::Process)
    }
}

/// Pure decision helper for raising `SoftirqVec::NetTx` during deferred-work drain.
#[inline]
pub(crate) fn should_raise_net_tx_on_resched(
    periodic: bool,
    port_uncharges: bool,
    fq_resched_pending: bool,
) -> bool {
    periodic || port_uncharges || fq_resched_pending
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DeferredPeriodicPlan {
    run_orphan_dispatch: bool,
    run_loop_autoclear: bool,
    periodic: bool,
}

#[inline]
fn resolve_deferred_periodic_plan(local_periodic: bool, claimed_bits: u32) -> DeferredPeriodicPlan {
    let periodic = local_periodic || (claimed_bits & DEFERRED_BIT_PERIODIC_TICK) != 0;
    DeferredPeriodicPlan {
        run_orphan_dispatch: periodic || (claimed_bits & DEFERRED_BIT_ORPHAN_DISPATCH) != 0,
        run_loop_autoclear: periodic || (claimed_bits & DEFERRED_BIT_LOOP_AUTOCLEAR) != 0,
        periodic,
    }
}

#[cold]
#[inline(never)]
fn reschedule_if_needed_inner(post_drain: Option<fn()>, forced_origin: Option<ReschedOrigin>) {
    // This is the full process-context
    // deferred-work drain — it performs BLOCKING Level-8 (sockets/tcp_conns
    // teardown) and non-IRQ-safe Level-5 (CGROUP_REGISTRY port-uncharge,
    // Process) acquisitions plus a context-switch callback, so it MUST be
    // entered with interrupts ENABLED. An idle loop that needs a race-free arm
    // window must disable IRQs ONLY across the need_resched check + sti;hlt,
    // NEVER across this drain (see arch/smp.rs `ap_idle_loop`). `force_reschedule()`
    // is the deliberately drain-free, IRQ-adjacent-safe variant. This converts
    // the previously comment-only contract into a machine-checked invariant.
    debug_assert!(
        x86_64::instructions::interrupts::are_enabled(),
        "reschedule_if_needed() (full L8 + L5 deferred-work drain) must run with \
         interrupts ENABLED — never from an IRQ-off context (R169-5)"
    );
    // C3 repair 3 (#90) + wakeup preemption: dispatch targeted wakeup preemption
    // (`kick_published`) when `SCHED_FLAG_WAKE_PREEMPT` is armed, otherwise flush
    // halted-only wake kicks. Must run `kick_published` before `flush_wake_kicks`
    // so `take_pending()` never wipes `published[this]`.
    flush_wake_kicks_or_preempt();
    // APs are online and interrupt-capable before the scheduler and
    // every deferred-work dependency are initialized. Fail closed until the
    // BSP's Release publication; otherwise the first AP idle iteration can
    // enter callback, network, cgroup, and scheduler paths against incomplete
    // boot-time registration and publication state.
    if !process_deferred_work_ready() {
        return;
    }

    // Claim coalesced deferred-work bits BEFORE draining so any concurrent
    // producer that publishes after this `fetch_and` re-arms its bit for the
    // next pass. `post_drain.is_some()` (RF180-54 AP boot barrier) always runs
    // every softirq vector synchronously inline before `post_drain()`.
    let local_periodic = current_cpu().take_periodic_tick_pending();
    let claimed_bits = cpu_local::claim_deferred_work_bits(DEFERRED_WORK_CLEAR_MASK);
    let plan = resolve_deferred_periodic_plan(local_periodic, claimed_bits);
    // Service the claimed batch with IRQs enabled before inline softirq:
    // job control may park the claimant there for an arbitrary duration.
    if claimed_bits & DEFERRED_BIT_IPC_RETIREMENT != 0 {
        crate::ipc_namespace::drain_ipc_retirements();
    }
    if claimed_bits & DEFERRED_BIT_PERF_PROCESS_WORK != 0 {
        crate::workqueue::drain_deferred_workqueue_wakes();
        crate::syscall::uring_security::drain_deferred_perf_process_ctx();
    }
    if claimed_bits & DEFERRED_BIT_PSI_PROCESS_WORK != 0 {
        crate::cgroup::drain_deferred_psi_process_ctx();
    }
    if plan.run_orphan_dispatch {
        if let Some(dispatch) = ORPHAN_DISPATCH.get() {
            dispatch();
        }
    }
    if plan.run_loop_autoclear {
        if let Some(dispatch) = LOOP_AUTOCLEAR_DISPATCH.get() {
            dispatch();
        }
    }
    if post_drain.is_none()
        && (claimed_bits & (DEFERRED_BIT_FS_SHUTDOWN | DEFERRED_BIT_PERIODIC_TICK)) != 0
    {
        crate::bdi_flush::service_pending_fs_shutdowns_process_context();
    }
    let run_all = post_drain.is_some();

    if run_all {
        crate::softirq::flush_remote_softirq_wakes();
        let _ = crate::softirq::do_softirq_sync_all_for_boot_barrier();
    } else {
        use crate::softirq::SoftirqVec;
        let periodic = plan.periodic;
        let mut softirq_mask = 0u32;
        if periodic || (claimed_bits & DEFERRED_BIT_SOFT_PROGRESS) != 0 {
            softirq_mask |= SoftirqVec::Hi.bit();
        }
        if periodic
            || (claimed_bits
                & (DEFERRED_BIT_TCP_TIMERS | DEFERRED_BIT_PROCESS_TIMERS | DEFERRED_BIT_TIMERFDS))
                != 0
        {
            softirq_mask |= SoftirqVec::Timer.bit();
        }
        if should_raise_net_tx_on_resched(
            periodic,
            net::has_pending_port_uncharges_fast(),
            net::fq_tx_resched_pending(),
        ) {
            softirq_mask |= SoftirqVec::NetTx.bit();
        }
        if periodic {
            softirq_mask |= SoftirqVec::NetRx.bit() | SoftirqVec::Block.bit();
            crate::softirq::arm_periodic_tick_softirq_subtasks();
        } else if net::rx_napi_resched_pending() {
            softirq_mask |= SoftirqVec::NetRx.bit();
        }
        if periodic
            || (claimed_bits & (DEFERRED_BIT_STDIN_WAKES | DEFERRED_BIT_SOCKET_WAITER_CLEANUP)) != 0
            || crate::cgroup::has_deferred_psi_notifications()
        {
            softirq_mask |= SoftirqVec::IrqPoll.bit();
        }
        if periodic
            || (claimed_bits & (DEFERRED_BIT_IRQ_TERMINATES | DEFERRED_BIT_THREAD_AUTOREAP)) != 0
        {
            softirq_mask |= SoftirqVec::Tasklet.bit();
        }
        if periodic || (claimed_bits & DEFERRED_BIT_RCU_OR_KSTACK) != 0 {
            softirq_mask |= SoftirqVec::Rcu.bit();
        }
        if (claimed_bits & DEFERRED_BIT_SOFTIRQ) != 0 {
            crate::softirq::flush_remote_softirq_wakes();
        }
        if softirq_mask != 0 {
            crate::softirq::raise_softirq_mask_local(softirq_mask);
        }
        let _ = crate::softirq::do_softirq_inline();
    }

    // Clear coalesced IRQ-resched hint BEFORE consuming this CPU's
    // IRQ_RESCHED_PENDING slot so a racing IRQ re-arms both flags.
    current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_IRQ_RESCHED);
    let slot = irq_resched_pending_slot();
    let irq_pending = slot.load(Ordering::Acquire) && slot.swap(false, Ordering::SeqCst);
    let lazy_pending = current_cpu().clear_need_resched_lazy();
    if lazy_pending {
        current_cpu().set_need_resched();
        // lint-fetch-add: allow
        PREEMPT_LAZY_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }

    // This is the exact completion boundary for one full deferred
    // drain. Run the AP acknowledgement before a scheduler callback can switch
    // away and prevent this kernel frame from returning.
    if let Some(post_drain) = post_drain {
        post_drain();
    }

    // C3 repair 3 + wakeup preemption: the deferred drains above can wake tasks
    // too (stdin, IRQ kills, thread reaping, timers); flush targeted preemption
    // or halted kicks before entering the scheduler callback.
    flush_wake_kicks_or_preempt();

    // Copy callback out of lock before invoking. The previous
    // `if let Some(cb) = *RESCHED_CB.lock() { cb(...); }` pattern held the
    // MutexGuard across the callback (Rust 2021 temporary lifetime rules).
    // The callback triggers context switches — holding a global spinlock
    // across switch_context corrupts the lock when the resumed task drops
    // its own stale MutexGuard. Same copy-then-call pattern as on_scheduler_tick().
    if let Some(cb) = RESCHED_CB.get().copied() {
        let (force, origin) = resolve_resched_dispatch(irq_pending, forced_origin);
        cb(force, origin);
    }
}

/// Voluntary local yield (`sched_yield()`).
///
/// Switches to another runnable task already queued on the current CPU without
/// triggering cross-CPU work-stealing or duplicating the syscall-return
/// deferred-work drain (which runs immediately in `finish_syscall_tail()`).
#[inline]
pub fn yield_reschedule() {
    assert_kernel_entry_state();
    if let Some(cb) = RESCHED_CB.get().copied() {
        cb(true, ReschedOrigin::VoluntaryYield);
    }
}

/// 强制执行重调度
///
/// 由 sys_yield 调用，无论 NEED_RESCHED 标志如何都执行调度
#[inline]
pub fn force_reschedule() {
    // P1-A D1-ARC-ENTRY-STATE: must not schedule with user GS (R178-1 class).
    assert_kernel_entry_state();
    // Copy callback out of lock before invoking (same fix as reschedule_if_needed).
    if let Some(cb) = RESCHED_CB.get().copied() {
        cb(true, ReschedOrigin::Process);
    }
}

/// IRQ-return scheduling entry. This deliberately skips every
/// process-context deferred-work drain and tells the scheduler to use only its
/// bounded, nonblocking local selector.
#[inline]
pub fn force_reschedule_from_irq() {
    // P1-A + Issue #109 §2.1: IRQ-return schedule is only legal after the
    // entry trampoline (IDT stub or SYSCALL) established kernel GS.
    assert_kernel_entry_state();
    if let Some(cb) = RESCHED_CB.get().copied() {
        cb(true, ReschedOrigin::IrqReturn);
    }
}

/// 【新增】从中断上下文请求抢占
///
/// 仅设置标志，不执行实际的上下文切换。
/// 实际切换在安全路径（syscall 返回或下一个调度点）执行。
///
/// Sets this CPU's IRQ_RESCHED_PENDING flag.
///
/// # Safety
///
/// 此函数可从中断上下文安全调用
#[inline]
pub fn request_resched_from_irq() {
    irq_resched_pending_slot().store(true, Ordering::SeqCst);
    current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_IRQ_RESCHED);
}

#[cfg(test)]
pub(crate) fn irq_resched_pending_for_test() -> bool {
    irq_resched_pending_slot().load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn set_irq_resched_pending_for_test(pending: bool) {
    irq_resched_pending_slot().store(pending, Ordering::SeqCst);
    if pending {
        current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_IRQ_RESCHED);
    } else {
        current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_IRQ_RESCHED);
    }
}

/// Pure fail-closed decision predicate for [`cond_resched`].
#[inline]
pub(crate) const fn should_cond_resched(
    need_resched: bool,
    irq_pending: bool,
    interrupts_enabled: bool,
    in_irq: bool,
    preemptible: bool,
    ready: bool,
) -> bool {
    (need_resched || irq_pending) && interrupts_enabled && !in_irq && preemptible && ready
}

/// Voluntary kernel preemption safepoint for long-running Ring-0 loops.
///
/// Must be called ONLY when the caller holds **zero spinlocks** and runs in
/// process context with interrupts enabled (`IF=1`).
///
/// - **Fast path** (no reschedule pending): two relaxed per-CPU loads (~1 ns),
///   zero locks and zero deferred-work drains.
/// - **Safety guard** (fail-closed): refuses to yield if `IF=0`, `in_irq()`,
///   `preempt_count != 0`, or early boot (`!process_deferred_work_ready()`),
///   leaving `need_resched` armed for the next safe boundary.
/// - **Slow path** (reschedule pending and safe): drains process-context deferred
///   work and invokes the scheduler via [`reschedule_if_needed`].
/// Per-CPU persistent mandatory descheduling obligation set when an active
/// task commits budget exhaustion (CBS/quota/RT), deferred quota contention,
/// voluntary DL surrender, affinity disallow, job-control stop, or terminal exit.
///
/// Cleared ONLY when `prepare_switch` commits a context switch / idle handoff
/// OR re-locks `old` and verifies it is genuinely eligible to continue (or
/// when idle has no current task). Preserved across ANY number of consecutive
/// lock-contention failures so an exhausted task cannot slip back to Ring 3.
static MANDATORY_DESCHED_RETRY: [AtomicBool; MAX_CPUS] =
    [const { AtomicBool::new(false) }; MAX_CPUS];

/// Result of one non-blocking scheduling attempt under `IF=0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReschedAttemptResult {
    /// Context switch (or idle handoff) completed.
    Switched,
    /// Outgoing task was locked and verified eligible to continue (or CPU idle).
    VerifiedContinue,
    /// Inconclusive transient lock contention (`CURRENT_PROCESS`, `READY_QUEUE`,
    /// `PROCESS_TABLE`, `PCB`, tick debt, or `finish_pending_prev`).
    Contended,
}

/// Follow-up action for `reschedule_now()` / IRQ-return after one attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MandatoryDeschedNext {
    /// Obligation satisfied (or non-preemptible caller must defer to safe exit).
    Done,
    /// Process-context caller (`IF=1` on entry) must drop locks, spin briefly
    /// with IRQs unmasked, and retry immediately (converting `VoluntaryYield`
    /// to `Process`).
    RetryInProcessCtx,
    /// `IF=0` IRQ-return caller must return to the Ring-3 `iretq` boundary with
    /// the persistent obligation still armed so it can briefly unmask IRQs and
    /// retry.
    ReturnForIrqBoundaryRetry,
}

/// Pure decision helper governing persistence of mandatory descheduling across
/// consecutive lock-contention attempts AND newly arriving timer-IRQ
/// obligations.
///
/// Successful switching (`Switched`) and locked eligibility verification
/// (`VerifiedContinue`) already clear the obligation under `IF=0`. Therefore,
/// if `mandatory_pending` is observed `true` after restoring interrupts, a
/// live unsatisfied obligation exists (either preserved across contention or
/// freshly published by an intervening timer IRQ) and takes precedence.
#[inline]
pub const fn mandatory_desched_next_action(
    mandatory_pending: bool,
    _attempt: ReschedAttemptResult,
    preemptible: bool,
    entry_if_enabled: bool,
) -> MandatoryDeschedNext {
    if !mandatory_pending || !preemptible {
        return MandatoryDeschedNext::Done;
    }
    if entry_if_enabled {
        MandatoryDeschedNext::RetryInProcessCtx
    } else {
        MandatoryDeschedNext::ReturnForIrqBoundaryRetry
    }
}

/// Request immediate rescheduling on the current CPU at the next safe point.
#[inline]
pub fn set_need_resched() {
    current_cpu().set_need_resched();
}

/// Query whether `need_resched` is currently armed on this CPU.
#[inline]
pub fn is_need_resched_pending() -> bool {
    current_cpu().need_resched.load(Ordering::Acquire)
}

/// Restore `need_resched` on this CPU (used by hosted test fixtures to avoid
/// leaking scheduling flags across tests).
#[inline]
pub fn restore_need_resched(pending: bool) {
    current_cpu().need_resched.store(pending, Ordering::Release);
}

/// Arm before releasing a stopped task's PCB. The first IPI may find a
/// contended queue or PCB before the owner can observe the stop. Pair this
/// with a reschedule request after releasing the locks.
#[inline]
pub(crate) fn arm_mandatory_desched(cpu: usize) {
    if let Some(pending) = MANDATORY_DESCHED_RETRY.get(cpu) {
        pending.store(true, Ordering::Release);
    }
}

#[cfg(test)]
pub(crate) fn take_mandatory_desched_for_test(cpu: usize) -> bool {
    MANDATORY_DESCHED_RETRY[cpu].swap(false, Ordering::AcqRel)
}

/// Assert the persistent mandatory-descheduling obligation on the current CPU
/// along with `need_resched`.
#[inline]
pub fn mark_mandatory_desched_retry() {
    arm_mandatory_desched(current_cpu_id());
    current_cpu().set_need_resched();
}

/// Return whether the current CPU still has an unsatisfied mandatory
/// descheduling obligation (does NOT consume the obligation).
#[inline]
pub fn is_mandatory_desched_pending() -> bool {
    let cpu = current_cpu_id();
    cpu < MAX_CPUS && MANDATORY_DESCHED_RETRY[cpu].load(Ordering::Acquire)
}

/// Clear the current CPU's mandatory descheduling obligation after either a
/// committed switch/idle-handoff or locked revalidation proving continuation
/// eligibility.
#[inline]
pub fn clear_mandatory_desched_retry() {
    let cpu = current_cpu_id();
    if cpu < MAX_CPUS {
        MANDATORY_DESCHED_RETRY[cpu].store(false, Ordering::Release);
    }
}

/// Arm `PREEMPT_LAZY` on the current CPU (consumed by [`cond_resched`] and
/// syscall returns, matching Linux 6.12 `TIF_NEED_RESCHED_LAZY`).
#[inline]
pub fn set_need_resched_lazy() {
    current_cpu().set_need_resched_lazy();
}

/// Total count of `PREEMPT_LAZY` voluntary switches consumed by [`cond_resched`]
/// or syscall return.
#[inline]
pub fn preempt_lazy_switches() -> u64 {
    PREEMPT_LAZY_SWITCHES.load(Ordering::Relaxed)
}

#[inline]
pub fn cond_resched() -> bool {
    if !process_deferred_work_ready() {
        return false;
    }
    let cpu = current_cpu();
    let interrupts_enabled = {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::are_enabled()
        }
        #[cfg(not(target_os = "none"))]
        {
            true
        }
    };
    if interrupts_enabled && cpu.preemptible() && !cpu.in_irq() && !crate::softirq::in_softirq() {
        trace::watchdog::cpu_heartbeat(
            cpu_local::current_cpu_id(),
            crate::time::monotonic_ns() / 1_000_000,
        );
    }
    let need = cpu.need_resched.load(Ordering::Relaxed);
    let lazy = !need && cpu.need_resched_lazy();
    let irq_pending = !need && !lazy && irq_resched_pending_slot().load(Ordering::Relaxed);
    if !need && !lazy && !irq_pending {
        return false;
    }
    cond_resched_slow()
}

#[cold]
#[inline(never)]
fn cond_resched_slow() -> bool {
    let cpu = current_cpu();
    let need = cpu.need_resched.load(Ordering::Acquire);
    let lazy = cpu.need_resched_lazy();
    let irq_pending = irq_resched_pending_slot().load(Ordering::Acquire);
    let interrupts_enabled = {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::are_enabled()
        }
        #[cfg(not(target_os = "none"))]
        {
            true
        }
    };
    if !should_cond_resched(
        need || lazy,
        irq_pending,
        interrupts_enabled,
        cpu.in_irq() || crate::softirq::in_softirq(),
        cpu.preemptible(),
        process_deferred_work_ready(),
    ) {
        return false;
    }
    // lint-fetch-add: allow
    COND_RESCHED_SWITCHES.fetch_add(1, Ordering::Relaxed);
    reschedule_if_needed();
    true
}

/// Voluntary preemption + pending softirq progress safepoint for long-running
/// Ring-0 loops (must hold zero spinlocks, `IF=1`, `!in_softirq()`).
#[inline]
pub fn cond_resched_softirq() -> bool {
    if crate::softirq::local_softirq_pending() != 0 {
        let _ = crate::softirq::do_softirq_inline();
    }
    cond_resched()
}

/// Fail-closed voluntary reschedule for wait loops (e.g. Device Mapper table
/// drain and live-reload admission) when no spinlocks are held. Returns `true`
/// if process-context deferred work was drained and the scheduler was invoked,
/// or `false` if yielding is unsafe in the current execution context.
#[inline]
pub fn try_yield_if_preemptible() -> bool {
    if !process_deferred_work_ready() {
        return false;
    }
    let interrupts_enabled = {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::are_enabled()
        }
        #[cfg(not(target_os = "none"))]
        {
            true
        }
    };
    let cpu = current_cpu();
    if !interrupts_enabled || !cpu.preemptible() || cpu.in_irq() || crate::softirq::in_softirq() {
        return false;
    }
    drain_and_force_reschedule();
    true
}

/// Total count of voluntary [`cond_resched`] preemption points taken.
#[inline]
pub fn cond_resched_switches() -> u64 {
    COND_RESCHED_SWITCHES.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    static DEFERRED_CALLBACK_CALLS: AtomicU32 = AtomicU32::new(0);
    static DEFERRED_CALLBACK_SAW_SOFT_PROGRESS: AtomicBool = AtomicBool::new(false);
    static DEFERRED_CALLBACK_REENTRY_REJECTED: AtomicBool = AtomicBool::new(false);

    fn callback_probe() {
        DEFERRED_CALLBACK_CALLS
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |calls| {
                calls.checked_add(1)
            })
            .expect("RF187 callback probe count overflow");
        DEFERRED_CALLBACK_SAW_SOFT_PROGRESS.store(
            cpu_local::current_cpu().in_soft_progress(),
            Ordering::Release,
        );
        // Invoke the public production entry point recursively.  The outer
        // SoftProgressGuard must reject this before the nested pending-bit
        // swap, preserving level-triggered work for a later safe point.
        drain_requested_soft_progress();
        DEFERRED_CALLBACK_REENTRY_REJECTED.store(
            cpu_local::current_cpu().in_soft_progress(),
            Ordering::Release,
        );
    }

    #[test]
    fn deferred_level_rearms_when_producer_races_callback() {
        let pending = AtomicBool::new(true);
        let mut callbacks = 0usize;
        assert!(drain_level_triggered_deferred(&pending, || {
            callbacks += 1;
            pending.store(true, Ordering::Release);
        }));
        assert_eq!(callbacks, 1);
        assert!(pending.load(Ordering::Acquire));

        assert!(drain_level_triggered_deferred(&pending, || callbacks += 1));
        assert_eq!(callbacks, 2);
        assert!(!pending.load(Ordering::Acquire));
        assert!(!drain_level_triggered_deferred(&pending, || callbacks += 1));
        assert_eq!(callbacks, 2);
    }

    #[test]
    fn soft_progress_guard_spans_callback_and_rejects_nested_drain() {
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // Drive the public production drain with its real
        // readiness and pending bits, then execute an actual callback from
        // the copied callback snapshot.  Registration is performed directly
        // in the fixed slot table because the public registration API masks
        // interrupts (a privileged operation unavailable to a hosted test).
        DEFERRED_CALLBACK_CALLS.store(0, Ordering::Relaxed);
        DEFERRED_CALLBACK_SAW_SOFT_PROGRESS.store(false, Ordering::Relaxed);
        DEFERRED_CALLBACK_REENTRY_REJECTED.store(false, Ordering::Relaxed);
        SOFT_PROGRESS_CBS
            .lock()
            .register(callback_probe)
            .expect("test callback slot available");
        PROCESS_DEFERRED_WORK_READY.store(true, Ordering::Release);
        IRQ_SOFT_PROGRESS_PENDING.store(true, Ordering::Release);

        drain_requested_soft_progress();

        assert_eq!(DEFERRED_CALLBACK_CALLS.load(Ordering::Acquire), 1);
        assert!(DEFERRED_CALLBACK_SAW_SOFT_PROGRESS.load(Ordering::Acquire));
        assert!(DEFERRED_CALLBACK_REENTRY_REJECTED.load(Ordering::Acquire));
        assert!(!IRQ_SOFT_PROGRESS_PENDING.load(Ordering::Acquire));
        assert!(!cpu_local::current_cpu().in_soft_progress());
        PROCESS_DEFERRED_WORK_READY.store(false, Ordering::Release);
    }

    #[test]
    fn resolve_resched_dispatch_preserves_forced_yield_and_irq_precedence() {
        assert_eq!(
            resolve_resched_dispatch(false, None),
            (false, ReschedOrigin::Process)
        );
        assert_eq!(
            resolve_resched_dispatch(true, None),
            (true, ReschedOrigin::Process)
        );
        assert_eq!(
            resolve_resched_dispatch(false, Some(ReschedOrigin::Process)),
            (true, ReschedOrigin::Process)
        );
        assert_eq!(
            resolve_resched_dispatch(false, Some(ReschedOrigin::VoluntaryYield)),
            (true, ReschedOrigin::VoluntaryYield)
        );
        // Pending IRQ reschedule upgrades voluntary yield to full Process origin.
        assert_eq!(
            resolve_resched_dispatch(true, Some(ReschedOrigin::VoluntaryYield)),
            (true, ReschedOrigin::Process)
        );
    }

    #[test]
    fn cond_resched_policy_and_guard_contract() {
        // Pure decision table: requires (need || irq_pending) AND IF=1 AND !in_irq AND preemptible AND ready.
        assert!(should_cond_resched(true, false, true, false, true, true));
        assert!(should_cond_resched(false, true, true, false, true, true));
        assert!(!should_cond_resched(false, false, true, false, true, true));
        assert!(!should_cond_resched(true, true, false, false, true, true)); // IF=0 blocked
        assert!(!should_cond_resched(true, true, true, true, true, true)); // in_irq blocked
        assert!(!should_cond_resched(true, true, true, false, false, true)); // preempt_count!=0 blocked
        assert!(!should_cond_resched(true, true, true, false, true, false)); // pre-boot blocked

        // Nested PreemptDisableGuard balances preempt_count and blocks cond_resched() fail-closed.
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let cpu = current_cpu();
        assert!(cpu.preemptible());
        PROCESS_DEFERRED_WORK_READY.store(true, Ordering::Release);
        cpu.set_need_resched();
        {
            let _g1 = PreemptDisableGuard::new();
            assert!(!cpu.preemptible());
            {
                let _g2 = PreemptDisableGuard::new();
                assert!(
                    !cond_resched(),
                    "cond_resched must refuse under nested PreemptDisableGuard"
                );
            }
            assert!(!cpu.preemptible());
            assert!(
                !cond_resched(),
                "cond_resched must refuse while outer guard active"
            );
        }
        assert!(cpu.preemptible());
        // Flag must remain armed after fail-closed refusal.
        assert!(cpu.clear_need_resched());

        // PREEMPT_LAZY flag is also refused under PreemptDisableGuard and preserved.
        set_need_resched_lazy();
        assert!(cpu.need_resched_lazy());
        {
            let _g = PreemptDisableGuard::new();
            assert!(!cond_resched());
        }
        assert!(cpu.clear_need_resched_lazy());
        assert!(!cpu.need_resched_lazy());
        PROCESS_DEFERRED_WORK_READY.store(false, Ordering::Release);
    }

    #[test]
    fn net_tx_resched_predicate_triggers_on_fq_resched_pending() {
        assert!(!should_raise_net_tx_on_resched(false, false, false));
        assert!(should_raise_net_tx_on_resched(false, false, true));
        assert!(should_raise_net_tx_on_resched(false, true, false));
        assert!(should_raise_net_tx_on_resched(true, false, false));
    }

    #[test]
    fn local_periodic_tick_triggers_orphan_loop_autoclear_and_softirq_plan() {
        let local_only = resolve_deferred_periodic_plan(true, 0);
        assert!(local_only.periodic);
        assert!(local_only.run_orphan_dispatch);
        assert!(local_only.run_loop_autoclear);

        let global_only = resolve_deferred_periodic_plan(false, DEFERRED_BIT_PERIODIC_TICK);
        assert!(global_only.periodic);
        assert!(global_only.run_orphan_dispatch);
        assert!(global_only.run_loop_autoclear);

        let loop_only = resolve_deferred_periodic_plan(false, DEFERRED_BIT_LOOP_AUTOCLEAR);
        assert!(!loop_only.periodic);
        assert!(!loop_only.run_orphan_dispatch);
        assert!(loop_only.run_loop_autoclear);

        let idle = resolve_deferred_periodic_plan(false, 0);
        assert!(!idle.periodic);
        assert!(!idle.run_orphan_dispatch);
        assert!(!idle.run_loop_autoclear);
    }

    #[test]
    fn atomic_callback_slots_deduplicates_orders_and_enforces_capacity() {
        static TRACE: AtomicU32 = AtomicU32::new(0);
        fn first() {
            let _ = TRACE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.wrapping_mul(10).wrapping_add(1))
            });
        }
        fn second() {
            let _ = TRACE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.wrapping_mul(10).wrapping_add(2))
            });
        }
        fn third() {
            let _ = TRACE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.wrapping_mul(10).wrapping_add(3))
            });
        }

        let slots = AtomicCallbackSlots::<2>::new();
        assert_eq!(slots.register(first), Ok(()));
        assert_eq!(slots.register(first), Ok(()));
        assert_eq!(slots.register(second), Ok(()));
        assert_eq!(slots.register(second), Ok(()));
        assert_eq!(slots.register(third), Err(CallbackRegistrationError::Full));

        TRACE.store(0, Ordering::Relaxed);
        slots.invoke_all();
        assert_eq!(TRACE.load(Ordering::Relaxed), 12);
    }
}
