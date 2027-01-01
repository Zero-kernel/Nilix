//! C3 repair 3 (#90): a blocked waiter halts, and a wake kicks the CPU that
//! holds the task.
//!
//! A task that blocks while its CPU has nothing else to run keeps the CPU.
//! It used to poll: every pass a full reschedule attempt, a steal pass and
//! the deferred drains, many times per tick. Now, once a pass finds the wait
//! still standing, the CPU halts until an interrupt. The periodic tick ends
//! every halt, so a wake is never lost for longer than a tick; a wake of a
//! task whose CPU is halted also sends that CPU one reschedule IPI, so it
//! is not delayed at all.
//!
//! # State, per CPU
//!
//! - `ready_seq`: publications for tasks in this CPU's queue, the current one
//!   included. (Repair 1's wake sequence leaves out a task that is on a CPU,
//!   because nobody can steal it; here that is the main case.)
//! - `halted`: this CPU is between its last check and the end of its halt.
//! - `pending`: CPUs that code on this CPU found halted when it published,
//!   not yet kicked.
//! - `published`: queue CPUs that code on this CPU published for since its
//!   last flush.
//!
//! # Why no wake is lost
//!
//! The halting CPU stores `halted` and then reads `ready_seq`; the waker
//! increments `ready_seq` and then reads `halted`. All four operations are
//! sequentially consistent, so either the halting CPU sees the new sequence
//! and does not halt, or the waker sees `halted` and records a kick. The
//! sequence the halting CPU compares with was read before its last pass, and
//! that pass re-read the task's state: a wake before the pass was seen by it,
//! a wake after it moved the sequence. Interrupts are masked from before the
//! store to the halt, and the halt unmasks them in the same instruction pair
//! (`sti; hlt`), so a kick that arrives in between ends the halt at once.
//!
//! # Where the IPIs are sent
//!
//! Never from the publication itself: it runs under PCB locks and in the
//! timer interrupt, and RF178-35 forbids an IPI there. [`flush_wake_kicks`]
//! sends the recorded kicks at points that hold no lock by construction: the
//! syscall-return hook and the scheduler's process-context entry.
//! [`kick_published`] replaces the broadcast kick of the wakes that notified
//! every CPU before: it notifies only the CPUs whose queues the wake touched.
//!
//! The state is pure over the CPU count, so the hosted tests drive small
//! instances of it, and the halt is [`halt_sequence`] over [`HaltOps`], which
//! the kernel implements with `cli` / `sti; hlt` and the model with a
//! simulated CPU.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// BSP runtime probe and its hosted timing model.
pub mod probe;

/// Minimum non-zero adaptive pre-halt poll window in TSC cycles (~8–10 us).
pub const HALT_POLL_MIN_CYCLES: u64 = 24_000;
/// Maximum adaptive pre-halt poll window in TSC cycles (~250–300 us, matching
/// Linux KVM guest+host combined haltpoll regime while still decaying to 0 on
/// long waits so truly idle CPUs halt promptly).
pub const HALT_POLL_MAX_CYCLES: u64 = 720_000;
/// Hard iteration bound on `pause` spins so non-KVM / slow-TSC environments
/// never over-spin regardless of TSC calibration.
const HALT_POLL_MAX_ITERS: u32 = 8_192;
const HALT_POLL_GROW_FACTOR: u64 = 2;
const HALT_POLL_SHRINK_DIV: u64 = 2;

/// Update a CPU's adaptive pre-halt poll cycle budget (Linux KVM `haltpoll`
/// policy):
/// - On a poll hit, keep the current budget (or grow if the wake landed in the
///   upper half of the window).
/// - On a real halt whose total wait (`polled + halted`) stayed below
///   [`HALT_POLL_MAX_CYCLES`], grow from `0 -> HALT_POLL_MIN_CYCLES` or double
///   up to `HALT_POLL_MAX_CYCLES`.
/// - On a long wait (`>= HALT_POLL_MAX_CYCLES`), halve and snap to `0` once
///   below `HALT_POLL_MIN_CYCLES` so idle CPUs pay zero polling overhead.
#[inline]
pub fn next_halt_poll_budget(current_budget: u64, poll_hit: bool, observed_cycles: u64) -> u64 {
    if poll_hit {
        if current_budget == 0 {
            HALT_POLL_MIN_CYCLES
        } else if observed_cycles.saturating_mul(2) >= current_budget {
            current_budget
                .saturating_mul(HALT_POLL_GROW_FACTOR)
                .min(HALT_POLL_MAX_CYCLES)
        } else {
            current_budget
        }
    } else if observed_cycles < HALT_POLL_MAX_CYCLES {
        if current_budget < HALT_POLL_MIN_CYCLES {
            HALT_POLL_MIN_CYCLES
        } else {
            current_budget
                .saturating_mul(HALT_POLL_GROW_FACTOR)
                .min(HALT_POLL_MAX_CYCLES)
        }
    } else {
        let shrunk = current_budget / HALT_POLL_SHRINK_DIV;
        if shrunk < HALT_POLL_MIN_CYCLES {
            0
        } else {
            shrunk
        }
    }
}

/// One value on its own cache line: every waker of a queue's tasks writes
/// that queue's sequence, and each CPU writes its own masks and counters.
#[repr(align(64))]
struct Line<T>(T);

#[inline]
fn bit(cpu: usize) -> u64 {
    1u64 << cpu
}

/// Set bits of `mask`, lowest first.
fn cpus_of(mut mask: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(cpu)
    })
}

#[derive(Default)]
struct Counters {
    halts: AtomicU64,
    seq_aborts: AtomicU64,
    kicks: AtomicU64,
    targeted: AtomicU64,
    notified: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            halts: AtomicU64::new(0),
            seq_aborts: AtomicU64::new(0),
            kicks: AtomicU64::new(0),
            targeted: AtomicU64::new(0),
            notified: AtomicU64::new(0),
        }
    }
}

/// The `/proc/schedstat` `wait` line, summed over the CPUs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WaitStats {
    /// Halts taken in blocked waits.
    pub halts: u64,
    /// Halts in blocked waits not taken because the sequence had moved.
    pub seq_aborts: u64,
    /// IPIs sent by [`flush_wake_kicks`] to halted CPUs.
    pub kicks: u64,
    /// IPIs sent by [`kick_published`].
    pub targeted: u64,
    /// Calls of [`kick_published`]: wakes that notify, such as a child's exit.
    pub notified: u64,
}

/// Why [`halt_sequence`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HaltOutcome {
    /// The CPU halted, and an interrupt ended the halt.
    Halted,
    /// A publication for this CPU's queue came after the caller's snapshot.
    SeqMoved,
    /// The caller's own check found work.
    WorkPending,
}

/// The wait-and-kick state for `CPUS` CPUs. All of it is lock-free and starts
/// as zeroes.
pub struct WaitKicks<const CPUS: usize> {
    ready_seq: [Line<AtomicU64>; CPUS],
    halted: [Line<AtomicBool>; CPUS],
    /// Nested count of tasks on this CPU currently in bounded pre-halt poll.
    /// Advisory only (`is_halted_hint`); never triggers IPI kicks.
    polling_depth: [Line<AtomicUsize>; CPUS],
    /// Adaptive per-CPU pre-halt poll budget in TSC cycles (`0` at boot).
    poll_budget: [Line<AtomicU64>; CPUS],
    pending: [Line<AtomicU64>; CPUS],
    published: [Line<AtomicU64>; CPUS],
    /// Halts of each CPU that an interrupt ended, at every site.
    exits: [Line<AtomicU64>; CPUS],
    counters: [Line<Counters>; CPUS],
}

impl<const CPUS: usize> WaitKicks<CPUS> {
    pub const fn new() -> Self {
        assert!(CPUS <= 64, "CPU masks are 64 bits wide");
        Self {
            ready_seq: [const { Line(AtomicU64::new(0)) }; CPUS],
            halted: [const { Line(AtomicBool::new(false)) }; CPUS],
            polling_depth: [const { Line(AtomicUsize::new(0)) }; CPUS],
            poll_budget: [const { Line(AtomicU64::new(0)) }; CPUS],
            pending: [const { Line(AtomicU64::new(0)) }; CPUS],
            published: [const { Line(AtomicU64::new(0)) }; CPUS],
            exits: [const { Line(AtomicU64::new(0)) }; CPUS],
            counters: [const { Line(Counters::new()) }; CPUS],
        }
    }

    /// Code on CPU `this` made a task in `queue`'s queue Ready. Sends
    /// nothing and takes no lock: safe under a PCB lock and in the timer
    /// interrupt.
    #[inline]
    pub fn publish(&self, this: usize, queue: usize) {
        let Some(seq) = self.ready_seq.get(queue) else {
            return;
        };
        // A wrap would need 2^64 wakes. lint-fetch-add: allow
        seq.0.fetch_add(1, Ordering::SeqCst);
        let Some(published) = self.published.get(this) else {
            return;
        };
        published.0.fetch_or(bit(queue), Ordering::SeqCst);
        if self.halted[queue].0.load(Ordering::SeqCst) {
            self.pending[this].0.fetch_or(bit(queue), Ordering::SeqCst);
        }
        cpu_local::set_cpu_sched_pending_flag(this, cpu_local::SCHED_FLAG_WAKE_KICK);
    }

    /// Publications for `cpu`'s queue so far.
    #[inline]
    pub fn ready_seq(&self, cpu: usize) -> u64 {
        self.ready_seq
            .get(cpu)
            .map_or(0, |seq| seq.0.load(Ordering::SeqCst))
    }

    /// First step of a halt: from here on, a waker records a kick.
    #[inline]
    pub fn mark_halted(&self, cpu: usize) {
        self.halted[cpu].0.store(true, Ordering::SeqCst);
    }

    /// Second step: nothing was published for `cpu`'s queue since `seq`.
    #[inline]
    pub fn seq_unchanged(&self, cpu: usize, seq: u64) -> bool {
        self.ready_seq[cpu].0.load(Ordering::SeqCst) == seq
    }

    #[inline]
    pub fn clear_halted(&self, cpu: usize) {
        self.halted[cpu].0.store(false, Ordering::SeqCst);
    }

    /// Halts of `cpu` that ended so far, at every site.
    #[inline]
    pub fn halt_exits(&self, cpu: usize) -> u64 {
        self.exits
            .get(cpu)
            .map_or(0, |exits| exits.0.load(Ordering::SeqCst))
    }

    #[inline]
    pub fn is_halted(&self, cpu: usize) -> bool {
        self.halted
            .get(cpu)
            .is_some_and(|halted| halted.0.load(Ordering::SeqCst))
    }

    /// Advisory halt-state read for wake-affine / new-work CPU placement.
    /// Uses `Acquire` rather than `SeqCst`; correctness never depends on it
    /// (the Dekker handshake in `publish` / `halt_sequence` stays `SeqCst`).
    /// Includes CPUs in bounded pre-halt polling so new/woken work still
    /// spreads onto waiting CPUs without waiting for `hlt`.
    #[inline]
    pub fn is_halted_hint(&self, cpu: usize) -> bool {
        self.halted
            .get(cpu)
            .is_some_and(|halted| halted.0.load(Ordering::Acquire))
            || self
                .polling_depth
                .get(cpu)
                .is_some_and(|depth| depth.0.load(Ordering::Acquire) != 0)
    }

    /// Advisory check whether `cpu` is currently in pre-halt polling.
    /// Used by `select_target_cpu_for_new_work_polling_aware` to prefer warm,
    /// zero-IPI polling idle CPUs over cold halted CPUs.
    #[inline]
    pub fn is_polling_hint(&self, cpu: usize) -> bool {
        self.polling_depth
            .get(cpu)
            .is_some_and(|depth| depth.0.load(Ordering::Acquire) != 0)
    }

    /// Exact `SeqCst` check whether `cpu` is currently inside the bounded
    /// pre-halt poll loop (paired with `need_resched.store(true, SeqCst)` +
    /// `!is_halted(cpu)` for Dekker-safe IPI elision).
    #[inline]
    pub fn is_polling(&self, cpu: usize) -> bool {
        self.polling_depth
            .get(cpu)
            .is_some_and(|depth| depth.0.load(Ordering::SeqCst) != 0)
    }

    /// Dekker `SeqCst` check for remote IPI elision after the caller has
    /// published `need_resched = true` (`SeqCst`). Returns `true` iff `cpu`
    /// is actively spinning in `poll_before_halt` and not halted.
    #[inline]
    pub fn should_elide_remote_ipi(&self, cpu: usize) -> bool {
        !self.is_halted(cpu) && self.is_polling(cpu)
    }

    #[inline]
    pub fn enter_polling(&self, cpu: usize) {
        if let Some(depth) = self.polling_depth.get(cpu) {
            // Bounded by live tasks; paired 1:1 with leave_polling. lint-fetch-add: allow
            depth.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[inline]
    pub fn leave_polling(&self, cpu: usize) {
        if let Some(depth) = self.polling_depth.get(cpu) {
            depth.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[inline]
    pub fn poll_budget(&self, cpu: usize) -> u64 {
        self.poll_budget
            .get(cpu)
            .map_or(0, |budget| budget.0.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn record_poll_hit(&self, cpu: usize, elapsed_cycles: u64) {
        if let Some(slot) = self.poll_budget.get(cpu) {
            let cur = slot.0.load(Ordering::Relaxed);
            let next = next_halt_poll_budget(cur, true, elapsed_cycles);
            if next != cur {
                slot.0.store(next, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn record_halt_duration(&self, cpu: usize, total_cycles: u64) {
        if let Some(slot) = self.poll_budget.get(cpu) {
            let cur = slot.0.load(Ordering::Relaxed);
            let next = next_halt_poll_budget(cur, false, total_cycles);
            if next != cur {
                slot.0.store(next, Ordering::Relaxed);
            }
        }
    }

    /// The kicks CPU `this` recorded; its published mask is cleared too.
    pub fn take_pending(&self, this: usize) -> u64 {
        if this >= CPUS {
            return 0;
        }
        cpu_local::clear_cpu_sched_pending_flag(this, cpu_local::SCHED_FLAG_WAKE_KICK);
        if self.published[this].0.load(Ordering::Relaxed) != 0 {
            self.published[this].0.swap(0, Ordering::AcqRel);
        }
        if self.pending[this].0.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        self.pending[this].0.swap(0, Ordering::AcqRel)
    }

    /// The queue CPUs CPU `this` published for; their recorded kicks are
    /// dropped, because the caller notifies them all. Also clears
    /// `SCHED_FLAG_WAKE_PREEMPT` so a subsequent `flush_wake_kicks()` never
    /// observes a stale preempt flag against an empty `published` mask and
    /// falls back to a spurious all-CPU broadcast.
    pub fn take_published(&self, this: usize) -> u64 {
        if this >= CPUS {
            return 0;
        }
        cpu_local::clear_cpu_sched_pending_flag(
            this,
            cpu_local::SCHED_FLAG_WAKE_KICK | cpu_local::SCHED_FLAG_WAKE_PREEMPT,
        );
        let mask = self.published[this].0.swap(0, Ordering::AcqRel);
        let prev_pending = self.pending[this].0.fetch_and(!mask, Ordering::AcqRel);
        if (prev_pending & !mask) != 0 {
            cpu_local::set_cpu_sched_pending_flag(this, cpu_local::SCHED_FLAG_WAKE_KICK);
        }
        mask
    }

    fn count(&self, cpu: usize, pick: impl FnOnce(&Counters) -> &AtomicU64) {
        if let Some(counters) = self.counters.get(cpu) {
            // Statistics only; wrap is harmless. lint-fetch-add: allow
            pick(&counters.0).fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Halted-CPU IPIs sent by this sender's pending flushes. Like `stats`,
    /// this is a wrapping statistic, never a synchronization primitive.
    #[inline]
    pub fn flush_kicks_from(&self, sender: usize) -> u64 {
        self.counters
            .get(sender)
            .map_or(0, |line| line.0.kicks.load(Ordering::Relaxed))
    }

    pub fn stats(&self) -> WaitStats {
        let mut stats = WaitStats::default();
        for counters in &self.counters {
            let c = &counters.0;
            stats.halts = stats.halts.wrapping_add(c.halts.load(Ordering::Relaxed));
            stats.seq_aborts = stats
                .seq_aborts
                .wrapping_add(c.seq_aborts.load(Ordering::Relaxed));
            stats.kicks = stats.kicks.wrapping_add(c.kicks.load(Ordering::Relaxed));
            stats.targeted = stats
                .targeted
                .wrapping_add(c.targeted.load(Ordering::Relaxed));
            stats.notified = stats
                .notified
                .wrapping_add(c.notified.load(Ordering::Relaxed));
        }
        stats
    }
}

/// What a halt needs from the CPU. The kernel's implementation masks and
/// unmasks interrupts; the hosted model simulates a CPU and lets a waker act
/// at every [`HaltOps::step`].
pub trait HaltOps {
    /// Mask interrupts on this CPU.
    fn disable_interrupts(&mut self);
    /// Unmask interrupts without halting.
    fn enable_interrupts(&mut self);
    /// Unmask interrupts and halt in one step: an interrupt pending at the
    /// unmask ends the halt at once.
    ///
    /// Implementations that immediately re-mask interrupts after `hlt`
    /// (`sti; hlt; cli`) perform deferred post-halt cleanup and re-enable
    /// interrupts in [`after_halt_exit`](Self::after_halt_exit), after
    /// `halted` is cleared and `exits` is published.
    fn enable_interrupts_and_halt(&mut self);
    /// Post-halt cleanup run right after `clear_halted` and `exits` publication.
    /// Default is a no-op for hosted mocks whose `enable_interrupts_and_halt`
    /// already leaves interrupts enabled.
    #[inline]
    fn after_halt_exit(&mut self) {}
    /// The caller's own reasons not to halt (a reschedule request, deferred
    /// work), read with interrupts masked.
    fn work_pending(&mut self) -> bool;
    /// A point between two steps. A no-op in the kernel.
    #[inline]
    fn step(&mut self) {}
}

/// Halt `cpu` unless something was published for its queue since `seq` or
/// the caller has work. Interrupts are masked only from the first step to
/// the halt, with no lock and no drain inside (W7); the last check and the
/// halt are atomic (W5).
pub fn halt_sequence<const CPUS: usize, H: HaltOps>(
    kicks: &WaitKicks<CPUS>,
    cpu: usize,
    seq: u64,
    ops: &mut H,
) -> HaltOutcome {
    ops.disable_interrupts();
    ops.step();
    kicks.mark_halted(cpu);
    ops.step();
    if !kicks.seq_unchanged(cpu, seq) {
        kicks.clear_halted(cpu);
        ops.enable_interrupts();
        return HaltOutcome::SeqMoved;
    }
    ops.step();
    if ops.work_pending() {
        kicks.clear_halted(cpu);
        ops.enable_interrupts();
        return HaltOutcome::WorkPending;
    }
    ops.step();
    ops.enable_interrupts_and_halt();
    kicks.clear_halted(cpu);
    ops.step();
    // Statistics only; wrap is harmless. lint-fetch-add: allow
    kicks.exits[cpu].0.fetch_add(1, Ordering::SeqCst);
    ops.after_halt_exit();
    HaltOutcome::Halted
}

// ----------------------------------------------------------------------
// The kernel's instance
// ----------------------------------------------------------------------

pub type KernelWaitKicks = WaitKicks<{ cpu_local::max_cpus() }>;

static KICKS: KernelWaitKicks = WaitKicks::new();

/// Sends one reschedule IPI to a CPU; registered by the scheduler.
static KICK_CPU: spin::Once<fn(usize)> = spin::Once::new();

/// Optional wake-affine placement hook registered by the scheduler.
/// Runs in IF-on process context with no futex/waitqueue/PCB lock held after
/// a task becomes Ready, placing it on an allowed idle CPU when its home CPU
/// is busy or disallowed while preserving cache locality when its home CPU is
/// free and permitted (or the system is saturated). Carries `(pid, generation)`
/// captured at wake time so a recycled PID is rejected.
static WAKE_AFFINE_HOOK: spin::Once<fn(usize, u64)> = spin::Once::new();

/// Synchronous (`WF_SYNC`) wake-affine hook for pipe / AF_UNIX IPC wakes where
/// the waker is expected to block shortly and co-locating the woken peer onto
/// `current_cpu` avoids cross-CPU IPIs and CPU-spinner contention.
static WAKE_AFFINE_SYNC_HOOK: spin::Once<fn(usize, u64)> = spin::Once::new();

/// The kernel's wait-and-kick state.
#[inline]
pub fn kicks() -> &'static KernelWaitKicks {
    &KICKS
}

/// Register the scheduler's reschedule IPI. Kicks are recorded before it is
/// registered and sent only after.
pub fn register_cpu_kick(kick: fn(usize)) {
    KICK_CPU.call_once(|| kick);
}

/// Send a reschedule IPI to a specific target CPU if the scheduler kick hook is registered.
#[inline]
pub(crate) fn kick_target_cpu(cpu: usize) {
    if let Some(kick) = KICK_CPU.get().copied() {
        kick(cpu);
    }
}

/// Register the scheduler's wake-affine placement hook.
pub fn register_wake_affine_hook(hook: fn(usize, u64)) {
    WAKE_AFFINE_HOOK.call_once(|| hook);
}

/// Ask the scheduler to apply wake-affine placement for a freshly readied task
/// identified by `(pid, generation)`. Callers must hold no lock and run in
/// process context with interrupts enabled.
#[inline]
pub fn note_wake_affine(pid: usize, generation: u64) {
    if let Some(hook) = WAKE_AFFINE_HOOK.get() {
        hook(pid, generation);
    }
}

/// Register the scheduler's synchronous (`WF_SYNC`) wake-affine hook.
pub fn register_wake_affine_sync_hook(hook: fn(usize, u64)) {
    WAKE_AFFINE_SYNC_HOOK.call_once(|| hook);
}

/// Ask the scheduler to apply synchronous (`WF_SYNC`) wake-affine placement
/// for a freshly readied IPC peer identified by `(pid, generation)`. Callers
/// must hold no lock and run in process context with interrupts enabled.
#[inline]
pub fn note_wake_affine_sync(pid: usize, generation: u64) {
    if let Some(hook) = WAKE_AFFINE_SYNC_HOOK.get() {
        hook(pid, generation);
    }
}

/// Compute the intersection of online CPUs with `allowed_cpus` (where `0` means
/// unrestricted, matching `Scheduler::cpu_allowed`).
#[inline]
fn eligible_cpu_mask(online_mask: u64, allowed_cpus: u64) -> u64 {
    if allowed_cpus == 0 {
        online_mask
    } else {
        online_mask & allowed_cpus
    }
}

/// Visit every set bit in `mask` in staggered ring order starting immediately
/// after `start_after` (wrapping around modulo 64). Staggering prevents
/// concurrent spawns or wakes from colliding on the lowest-numbered idle CPU.
#[inline]
fn for_each_staggered_cpu(mask: u64, start_after: usize, mut visit: impl FnMut(usize)) {
    if mask == 0 {
        return;
    }
    let shift = ((start_after.wrapping_add(1)) & 63) as u32;
    let mut rotated = mask.rotate_right(shift);
    while rotated != 0 {
        let tz = rotated.trailing_zeros();
        let cpu = ((tz + shift) & 63) as usize;
        visit(cpu);
        rotated &= rotated - 1;
    }
}

/// Gate process-context work-stealing in `reschedule_now`.
///
/// Only CPUs that are idle, explicitly rescheduling (`force`: blocking wait,
/// task exit, `sched_yield`, pending IRQ resched), or already flagged with
/// `need_resched` should scan and steal from remote queues. A running task
/// returning from an ordinary syscall (`futex_wake`, `clone`, `write`, etc.)
/// must not steal remote work and preempt itself.
#[inline]
pub fn should_try_steal_on_process_resched(
    cpu_is_idle: bool,
    force: bool,
    need_resched: bool,
) -> bool {
    should_try_steal_on_process_resched_with_yield(cpu_is_idle, force, need_resched, false)
}

/// Gate process-context work-stealing in `reschedule_now`, distinguishing
/// voluntary `sched_yield()` from blocking/exit/preemption reschedules.
///
/// A voluntary yield only rotates among runnable tasks already queued on the
/// local CPU (matching Linux `do_sched_yield()`) and must not trigger remote
/// queue scans unless the CPU is idle or already armed with `need_resched`.
#[inline]
pub fn should_try_steal_on_process_resched_with_yield(
    cpu_is_idle: bool,
    force: bool,
    need_resched: bool,
    is_voluntary_yield: bool,
) -> bool {
    cpu_is_idle || need_resched || (force && !is_voluntary_yield)
}

/// Fast-path gate for voluntary `sched_yield()` when the running task is the
/// sole resident of its local ready queue and no reschedule or pending drain
/// requires entering `prepare_switch()`.
#[inline]
pub fn can_short_circuit_voluntary_yield(
    cpu_is_idle: bool,
    need_resched: bool,
    published_local_len: usize,
    pending_drain_or_prev: bool,
) -> bool {
    !cpu_is_idle && !need_resched && published_local_len <= 1 && !pending_drain_or_prev
}

/// Decide whether a live running task whose effective CPU affinity excludes
/// `local_cpu` should hand off to the bootstrap/idle context when no local
/// replacement task is runnable, so its `on_cpu` gate clears and it can be
/// pushed immediately to an allowed online CPU.
#[inline]
pub fn should_handoff_disallowed_task_to_idle(
    is_runnable: bool,
    stopped: bool,
    on_cpu: bool,
    local_cpu: usize,
    effective_mask: u64,
    online_mask: u64,
) -> bool {
    if !is_runnable || stopped || !on_cpu {
        return false;
    }
    let local_allowed =
        effective_mask == 0 || (local_cpu < 64 && (effective_mask & bit(local_cpu)) != 0);
    if local_allowed {
        return false;
    }
    (effective_mask & online_mask) != 0
}

/// Decide whether an IRQ-return reschedule must temporarily hand off the
/// current live task to the bootstrap/idle context so process context can
/// drain pending disallowed-task push migrations (preventing starvation when
/// the local CPU runs a syscall-free user loop).
#[inline]
pub fn should_handoff_for_disallowed_drain(
    is_irq_return: bool,
    disallowed_push_pending: bool,
    has_current_task: bool,
) -> bool {
    is_irq_return && disallowed_push_pending && has_current_task
}

/// Idle-aware, staggered CPU selection for newly spawned work (`fork`/`clone`).
///
/// Priority:
/// 1. `preferred_cpu` if allowed and currently idle (e.g. BSP boot).
/// 2. An allowed idle CPU with an empty queue (`is_idle && queue_len == 0`),
///    scanned in staggered ring order after `preferred_cpu`.
/// 3. An allowed idle or halted CPU with minimum `queue_len` (breaking ties
///    in favor of truly idle CPUs over halted-waiter CPUs, then staggered).
/// 4. Saturated fallback: least-loaded allowed CPU when `least_len + threshold
///    < preferred_len` (or when `preferred_cpu` is disallowed), otherwise
///    `preferred_cpu`.
pub fn select_target_cpu_for_new_work(
    online_mask: u64,
    preferred_cpu: usize,
    allowed_cpus: u64,
    load_imbalance_threshold: usize,
    is_idle: impl Fn(usize) -> bool,
    is_halted: impl Fn(usize) -> bool,
    queue_len: impl Fn(usize) -> usize,
) -> Option<usize> {
    select_target_cpu_for_new_work_polling_aware(
        online_mask,
        preferred_cpu,
        allowed_cpus,
        load_imbalance_threshold,
        is_idle,
        is_halted,
        |_| false,
        queue_len,
    )
}

/// Polling-aware variant of [`select_target_cpu_for_new_work`].
///
/// Prefers warm actively-polling empty idle CPUs (`is_idle && len == 0 &&
/// is_polling`) over cold halted empty idle CPUs so bursts of newly forked
/// tasks pack onto zero-IPI polling cores instead of firing APIC ICR VMEXITs
/// across cold halted cores.
#[allow(clippy::too_many_arguments)]
pub fn select_target_cpu_for_new_work_polling_aware(
    online_mask: u64,
    preferred_cpu: usize,
    allowed_cpus: u64,
    load_imbalance_threshold: usize,
    is_idle: impl Fn(usize) -> bool,
    is_halted: impl Fn(usize) -> bool,
    is_polling: impl Fn(usize) -> bool,
    queue_len: impl Fn(usize) -> usize,
) -> Option<usize> {
    let eligible = eligible_cpu_mask(online_mask, allowed_cpus);
    if eligible == 0 {
        return None;
    }

    let preferred_allowed = preferred_cpu < 64 && (eligible & bit(preferred_cpu)) != 0;
    if preferred_allowed && is_idle(preferred_cpu) {
        return Some(preferred_cpu);
    }

    let mut first_polling_empty_idle: Option<usize> = None;
    let mut first_empty_idle: Option<usize> = None;
    let mut best_idle_or_halted: Option<(usize, usize, bool, bool)> = None;
    let mut least: Option<(usize, usize)> = None;

    for_each_staggered_cpu(eligible, preferred_cpu, |cpu| {
        let len = queue_len(cpu);
        if least.is_none_or(|(_, best_len)| len < best_len) {
            least = Some((cpu, len));
        }
        if cpu == preferred_cpu {
            return;
        }
        let idle = is_idle(cpu);
        let polling = is_polling(cpu);
        let halted = !idle && is_halted(cpu);
        if idle && len == 0 {
            if polling && first_polling_empty_idle.is_none() {
                first_polling_empty_idle = Some(cpu);
            }
            if first_empty_idle.is_none() {
                first_empty_idle = Some(cpu);
            }
        }
        if idle || halted {
            let better = match best_idle_or_halted {
                None => true,
                Some((_, best_len, best_idle, best_polling)) => {
                    len < best_len
                        || (len == best_len && idle && !best_idle)
                        || (len == best_len && idle == best_idle && polling && !best_polling)
                }
            };
            if better {
                best_idle_or_halted = Some((cpu, len, idle, polling));
            }
        }
    });

    if let Some(cpu) = first_polling_empty_idle {
        return Some(cpu);
    }
    if let Some(cpu) = first_empty_idle {
        return Some(cpu);
    }
    if let Some((cpu, _, _, _)) = best_idle_or_halted {
        return Some(cpu);
    }

    let (least_cpu, least_len) = least?;
    if !preferred_allowed {
        return Some(least_cpu);
    }
    let preferred_len = queue_len(preferred_cpu);
    if least_cpu != preferred_cpu
        && least_len.saturating_add(load_imbalance_threshold) < preferred_len
    {
        Some(least_cpu)
    } else {
        Some(preferred_cpu)
    }
}

/// Wake-affine CPU selection for a freshly readied task (e.g. `futex_wake`).
///
/// Priority:
/// 1. Keep `home_cpu` (zero migration, warm cache/TLB) if allowed and free
///    (`is_idle(home_cpu) || is_halted(home_cpu)`).
/// 2. When `home_cpu` is busy running another task (or disallowed), pick an
///    allowed free CPU in staggered ring order after `home_cpu`: empty idle
///    -> non-empty idle (min queue_len) -> halted CPU (min queue_len).
/// 3. Under saturation (no allowed CPU is idle or halted), keep `home_cpu` if
///    allowed to avoid pointless migration churn.
/// 4. If `home_cpu` is disallowed (affinity/cpuset changed while blocked),
///    fall back to the least-loaded allowed CPU.
pub fn select_wake_affine_cpu(
    online_mask: u64,
    home_cpu: usize,
    allowed_cpus: u64,
    is_idle: impl Fn(usize) -> bool,
    is_halted: impl Fn(usize) -> bool,
    queue_len: impl Fn(usize) -> usize,
) -> Option<usize> {
    let eligible = eligible_cpu_mask(online_mask, allowed_cpus);
    if eligible == 0 {
        return None;
    }

    let home_allowed = home_cpu < 64 && (eligible & bit(home_cpu)) != 0;
    if home_allowed && (is_idle(home_cpu) || is_halted(home_cpu)) {
        return Some(home_cpu);
    }

    let mut first_empty_idle: Option<usize> = None;
    let mut best_idle: Option<(usize, usize)> = None;
    let mut best_halted: Option<(usize, usize)> = None;
    let mut least: Option<(usize, usize)> = None;

    for_each_staggered_cpu(eligible, home_cpu, |cpu| {
        let len = queue_len(cpu);
        if least.is_none_or(|(_, best_len)| len < best_len) {
            least = Some((cpu, len));
        }
        if cpu == home_cpu {
            return;
        }
        if is_idle(cpu) {
            if len == 0 && first_empty_idle.is_none() {
                first_empty_idle = Some(cpu);
            }
            if best_idle.is_none_or(|(_, best_len)| len < best_len) {
                best_idle = Some((cpu, len));
            }
        } else if is_halted(cpu) && best_halted.is_none_or(|(_, best_len)| len < best_len) {
            best_halted = Some((cpu, len));
        }
    });

    if let Some(cpu) = first_empty_idle {
        return Some(cpu);
    }
    if let Some((cpu, _)) = best_idle {
        return Some(cpu);
    }
    if let Some((cpu, _)) = best_halted {
        return Some(cpu);
    }
    if home_allowed {
        return Some(home_cpu);
    }
    least.map(|(cpu, _)| cpu)
}

/// The publication hook: the task `pid` became Ready (`Process::enter_ready_at`
/// for a task that is on its CPU, otherwise through `note_publication`).
#[inline]
pub fn note_ready(pid: usize) {
    if let Some(queue) = crate::steal_hint::hint().queue_cpu(pid) {
        note_ready_on(queue);
    }
}

/// A task in `queue`'s queue became Ready.
#[inline]
pub fn note_ready_on(queue: usize) {
    KICKS.publish(cpu_local::current_cpu_id(), queue);
}

/// This CPU's sequence before a pass, for [`halt_until_event`].
#[derive(Debug, Clone, Copy)]
pub struct WaitSnapshot {
    cpu: usize,
    seq: u64,
}

/// Read this CPU's sequence. Call it before the pass whose outcome decides
/// whether to halt.
#[inline]
pub fn snapshot() -> WaitSnapshot {
    let cpu = cpu_local::current_cpu_id();
    WaitSnapshot {
        cpu,
        seq: KICKS.ready_seq(cpu),
    }
}

/// Which loop halts. Only blocked waits are counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HaltSite {
    /// `block_until_resolved` and the waitpid loops.
    Wait,
    /// The idle loops.
    Idle,
}

/// Architecture hooks for tickless `NO_HZ_IDLE` (LAPIC TSC-deadline or LAPIC
/// one-shot countdown timer).
///
/// Registered once during boot by `kernel/src/main.rs`.
#[derive(Clone, Copy)]
pub struct TicklessIdleHooks {
    /// Lock-free query whether `cpu` supports tickless `NO_HZ_IDLE`.
    pub can_enter_idle: fn(cpu: usize) -> bool,
    /// Arm a multi-millisecond tickless timer for `cpu` with IRQs masked.
    /// Returns `true` if the CPU entered tickless idle mode.
    pub enter_idle: fn(cpu: usize, delta_ns: u64) -> bool,
    /// Re-arm the normal 1 ms tick on `cpu` after `hlt` returns with IRQs masked.
    /// Returns elapsed skipped ticks to catch up on BSP (0 if timer IRQ already caught up).
    pub exit_idle: fn(cpu: usize) -> u64,
    /// Lock-free `SeqCst` query whether `cpu` is currently parked in tickless idle.
    pub is_tickless: fn(cpu: usize) -> bool,
}

static TICKLESS_IDLE_HOOKS: spin::Once<TicklessIdleHooks> = spin::Once::new();

#[repr(align(64))]
struct DeferredHeartbeatFlag(AtomicBool);

static DEFERRED_WATCHDOG_HEARTBEAT: [DeferredHeartbeatFlag; cpu_local::MAX_CPUS] =
    [const { DeferredHeartbeatFlag(AtomicBool::new(false)) }; cpu_local::MAX_CPUS];

/// Mark that `cpu`'s waking probed reschedule IRQ retired `CPU_IDLE_BIT` using
/// a cached clock sample, so `KernelHalt::after_halt_exit()` should refresh
/// `cpu_heartbeat` with a live hardware monotonic timestamp outside the timed
/// wake path.
#[inline]
pub fn mark_deferred_watchdog_heartbeat(cpu: usize) {
    if let Some(flag) = DEFERRED_WATCHDOG_HEARTBEAT.get(cpu) {
        flag.0.store(true, Ordering::Release);
    }
}

#[inline]
fn take_deferred_watchdog_heartbeat(cpu: usize) -> bool {
    DEFERRED_WATCHDOG_HEARTBEAT
        .get(cpu)
        .is_some_and(|flag| flag.0.swap(false, Ordering::AcqRel))
}

/// Register LAPIC tickless idle hooks from `arch`.
pub fn register_tickless_idle_hooks(hooks: TicklessIdleHooks) {
    TICKLESS_IDLE_HOOKS.call_once(|| hooks);
}

/// Account elapsed milliseconds recovered when exiting tickless `NO_HZ_IDLE`
/// early on a non-timer wakeup (e.g. reschedule IPI or device IRQ).
///
/// Only acts when `catchup_ms > 0` (meaning the timer IRQ did not already
/// service this sleep), so timer-driven exits are never double-accounted.
/// Advances global time on BSP, per-CPU idle statistics, and the per-CPU
/// [`crate::steal_hint`] full-pass cadence so repeated early non-timer wakeups
/// still trigger periodic full-queue recovery scans.
#[inline]
fn account_tickless_idle_catchup(cpu: usize, catchup_ms: u64) {
    if catchup_ms == 0 {
        return;
    }
    if cpu == 0 {
        crate::time::on_timer_tick_delta(catchup_ms);
    }
    crate::process::note_cpu_idle_ticks(cpu, catchup_ms);
    crate::steal_hint::hint().tick_delta(
        cpu,
        catchup_ms,
        crate::steal_hint::FULL_PASS_PERIOD_TICKS,
    );
}

struct KernelHalt<F: FnMut() -> bool> {
    cpu: usize,
    site: HaltSite,
    entered_eqs: bool,
    entered_tickless: bool,
    work_pending: F,
}

impl<F: FnMut() -> bool> HaltOps for KernelHalt<F> {
    #[inline]
    fn disable_interrupts(&mut self) {
        x86_64::instructions::interrupts::disable();
    }

    #[inline]
    fn enable_interrupts(&mut self) {
        x86_64::instructions::interrupts::enable();
    }

    #[inline]
    fn enable_interrupts_and_halt(&mut self) {
        self.entered_eqs = if self.site == HaltSite::Idle {
            crate::rcu::enter_idle_eqs(self.cpu)
        } else {
            false
        };

        self.entered_tickless = false;
        if self.site == HaltSite::Idle {
            if let Some(hooks) = TICKLESS_IDLE_HOOKS.get() {
                if (hooks.can_enter_idle)(self.cpu) {
                    let delta_ns = crate::time::next_idle_wake_delta_ns(self.cpu);
                    if delta_ns >= 2_000_000 && (hooks.enter_idle)(self.cpu, delta_ns) {
                        // Dekker closure for BSP (cpu == 0): `enter_idle` published
                        // `PER_CPU_IN_TICKLESS[0] = true` with SeqCst. Re-verify
                        // every other online CPU is still in idle EQS so an AP
                        // waking concurrently cannot execute while BSP's tick is
                        // suppressed.
                        if self.cpu == 0 && !crate::rcu::all_other_online_cpus_idle(0) {
                            let catchup_ms = (hooks.exit_idle)(0);
                            account_tickless_idle_catchup(0, catchup_ms);
                            if crate::hrtimer::next_expiry_ns(0) != u64::MAX {
                                let _ = crate::hrtimer::reprogram_local_cpu(
                                    0,
                                    crate::time::monotonic_ns(),
                                );
                            }
                        } else {
                            self.entered_tickless = true;
                        }
                    }
                }
            }
        }

        // Mark this CPU intentionally halted in `sti; hlt` so tickless idle or
        // blocked-wait halt never false-trips the neighbour CPU lockup detector.
        // The idle entry timestamp is unused while `CPU_IDLE_BIT` is set, so use
        // the lock-free cached monotonic timestamp without an HPET MMIO read.
        trace::watchdog::cpu_enter_idle(self.cpu, crate::time::last_monotonic_ns() / 1_000_000);

        // SAFETY: `sti` takes effect after `hlt`, so any interrupt pending while
        // masked wakes `hlt` at once. The trailing `cli` re-masks interrupts
        // immediately on wake so `clear_halted` and `exits` publish back-to-back
        // without an intervening IRQ or HPET MMIO stall; `after_halt_exit` then
        // finishes post-halt cleanup and re-enables interrupts. Ring 0 only.
        // Not `nomem`: the compiler must keep `halted`/`exits` stores ordered.
        unsafe {
            core::arch::asm!("sti", "hlt", "cli", options(nostack, preserves_flags));
        }
    }

    #[inline]
    fn after_halt_exit(&mut self) {
        // If a probed reschedule IRQ retired `CPU_IDLE_BIT` using a cached
        // monotonic floor inside the timed wake window, refresh the watchdog
        // heartbeat with a live hardware clock sample now (outside the timed
        // interval). Otherwise retire `CPU_IDLE_BIT` only if still set.
        if take_deferred_watchdog_heartbeat(self.cpu) {
            trace::watchdog::cpu_heartbeat(self.cpu, crate::time::monotonic_ns() / 1_000_000);
        } else {
            trace::watchdog::cpu_exit_idle_on_irq(self.cpu, || {
                crate::time::monotonic_ns() / 1_000_000
            });
        }

        if self.entered_tickless {
            if let Some(hooks) = TICKLESS_IDLE_HOOKS.get() {
                let catchup_ms = (hooks.exit_idle)(self.cpu);
                account_tickless_idle_catchup(self.cpu, catchup_ms);
            }
            if crate::hrtimer::next_expiry_ns(self.cpu) != u64::MAX {
                let _ = crate::hrtimer::reprogram_local_cpu(self.cpu, crate::time::monotonic_ns());
            }
        }
        if self.entered_eqs {
            crate::rcu::exit_idle_eqs(self.cpu);
        }
        x86_64::instructions::interrupts::enable();

        // Dekker partner for AP (cpu > 0): after clearing our idle EQS bit
        // with SeqCst, if BSP is currently parked in tickless idle, kick
        // CPU 0 so it immediately resumes 1 ms ticks for global TICK_COUNT
        // and timer servicing while this AP runs.
        if (self.entered_eqs || self.entered_tickless) && self.cpu != 0 {
            if let Some(hooks) = TICKLESS_IDLE_HOOKS.get() {
                if (hooks.is_tickless)(0) {
                    if let Some(kick) = KICK_CPU.get() {
                        kick(0);
                    }
                }
            }
        }
    }

    #[inline]
    fn work_pending(&mut self) -> bool {
        (self.work_pending)()
    }
}

struct PollDepthGuard(usize);

impl PollDepthGuard {
    /// Pin the polling task to `cpu` via `preempt_disable` for the duration of
    /// the short pre-halt spin so IRQ-return preemption can never context-switch
    /// another task onto `cpu` while `polling_depth[cpu] != 0`. That keeps
    /// `is_polling(cpu)` exact for remote Dekker IPI elision.
    #[inline]
    fn enter(cpu: usize) -> Option<Self> {
        let per_cpu = cpu_local::PER_CPU_DATA.get_cpu(cpu)?;
        per_cpu.preempt_disable();
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        if cpu_local::current_cpu_id() != cpu {
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
            per_cpu.preempt_enable();
            return None;
        }
        KICKS.enter_polling(cpu);
        Some(Self(cpu))
    }
}

impl Drop for PollDepthGuard {
    #[inline]
    fn drop(&mut self) {
        KICKS.leave_polling(self.0);
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        if let Some(per_cpu) = cpu_local::PER_CPU_DATA.get_cpu(self.0) {
            per_cpu.preempt_enable();
        }
    }
}

/// Bounded adaptive pre-halt polling (SMP, IF=1).
///
/// Spins with `pause` for at most `budget` TSC cycles (and `HALT_POLL_MAX_ITERS`
/// iterations) watching `ready_seq` and `work_pending`. Returns `Some(outcome)`
/// on an early wake so the caller avoids `KVM_EXIT_HLT` and `BOOT_CR3`
/// switching; returns `None` if the window expires so the caller falls through
/// to the exact `cli` / `mark_halted` / `sti; hlt` Dekker handshake.
#[inline]
fn poll_before_halt(
    snap: WaitSnapshot,
    budget: u64,
    work_pending: &mut impl FnMut() -> bool,
) -> Option<HaltOutcome> {
    if !KICKS.seq_unchanged(snap.cpu, snap.seq) {
        return Some(HaltOutcome::SeqMoved);
    }
    if work_pending() {
        return Some(HaltOutcome::WorkPending);
    }
    let Some(_polling) = PollDepthGuard::enter(snap.cpu) else {
        return Some(HaltOutcome::SeqMoved);
    };
    let start = crate::time::read_tsc();
    for _ in 0..HALT_POLL_MAX_ITERS {
        core::hint::spin_loop();
        if cpu_local::current_cpu_id() != snap.cpu {
            return Some(HaltOutcome::SeqMoved);
        }
        if !KICKS.seq_unchanged(snap.cpu, snap.seq) {
            let elapsed = crate::time::read_tsc().saturating_sub(start);
            KICKS.record_poll_hit(snap.cpu, elapsed);
            return Some(HaltOutcome::SeqMoved);
        }
        if work_pending() {
            let elapsed = crate::time::read_tsc().saturating_sub(start);
            KICKS.record_poll_hit(snap.cpu, elapsed);
            return Some(HaltOutcome::WorkPending);
        }
        if crate::time::read_tsc().saturating_sub(start) >= budget {
            break;
        }
    }
    None
}

fn halt_until_event_inner(
    snap: WaitSnapshot,
    site: HaltSite,
    mut lazy_tlb: Option<&mut BlockedWaitLazyTlb>,
    mut work_pending: impl FnMut() -> bool,
) -> HaltOutcome {
    if cfg!(not(target_os = "none")) || !x86_64::instructions::interrupts::are_enabled() {
        return HaltOutcome::WorkPending;
    }
    // A switch is the only way to change CPU, and none can happen between
    // this check and the halt.
    if cpu_local::current_cpu_id() != snap.cpu {
        return HaltOutcome::SeqMoved;
    }

    let smp = cpu_local::online_cpu_mask().count_ones() > 1;
    let mut polled_budget = 0u64;
    if smp {
        let budget = KICKS.poll_budget(snap.cpu);
        if budget != 0 {
            polled_budget = budget;
            if let Some(outcome) = poll_before_halt(snap, budget, &mut work_pending) {
                if site == HaltSite::Wait && outcome == HaltOutcome::SeqMoved {
                    KICKS.count(snap.cpu, |c| &c.seq_aborts);
                }
                return outcome;
            }
            if cpu_local::current_cpu_id() != snap.cpu {
                return HaltOutcome::SeqMoved;
            }
        }
    }

    if let Some(guard) = lazy_tlb.as_mut() {
        guard.enter_before_halt(snap);
    }

    // Settle and park the current task's execution clock AFTER adaptive polling
    // (which is real CPU execution) and strictly BEFORE `halt_sequence()` masks
    // interrupts, keeping `halt_sequence()` lock-free (W7) while guaranteeing
    // halted wait intervals are never billed even if `force_reschedule()` hit
    // transient lock contention or a remote wake clears sleep flags before IRQ.
    if site == HaltSite::Wait {
        crate::process::settle_current_exec_for_park_process_ctx();
    }

    let before_hlt = if smp { crate::time::read_tsc() } else { 0 };
    let outcome = halt_sequence(
        &KICKS,
        snap.cpu,
        snap.seq,
        &mut KernelHalt {
            cpu: snap.cpu,
            site,
            entered_eqs: false,
            entered_tickless: false,
            work_pending,
        },
    );
    // Balance the park above for ALL outcomes (`Halted`, `SeqMoved`,
    // `WorkPending`) so aborted halts and in-place wakes immediately resume
    // exact execution accounting without stranding the clock in `Parked`.
    if site == HaltSite::Wait {
        crate::process::resume_current_exec_after_halt_process_ctx();
    }
    if smp && outcome == HaltOutcome::Halted {
        let halt_cycles = crate::time::read_tsc().saturating_sub(before_hlt);
        KICKS.record_halt_duration(snap.cpu, polled_budget.saturating_add(halt_cycles));
    }
    if site == HaltSite::Wait {
        match outcome {
            HaltOutcome::Halted => KICKS.count(snap.cpu, |c| &c.halts),
            HaltOutcome::SeqMoved => KICKS.count(snap.cpu, |c| &c.seq_aborts),
            HaltOutcome::WorkPending => {}
        }
    }
    outcome
}

/// Halt this CPU until an interrupt, unless something was published for its
/// queue since `snap` or `work_pending` (read with interrupts masked) is
/// true. Returns at once if interrupts are masked on entry or the caller has
/// moved to another CPU since `snap`, and always in a hosted build, where a
/// wait loop then polls as it did before.
pub fn halt_until_event(
    snap: WaitSnapshot,
    site: HaltSite,
    work_pending: impl FnMut() -> bool,
) -> HaltOutcome {
    halt_until_event_inner(snap, site, None, work_pending)
}

/// Operations backing [`BlockedWaitLazyTlbState`]; mocked in hosted tests.
pub trait LazyTlbOps {
    /// Whether this wait is ready to halt (same CPU, `ready_seq` unchanged,
    /// no reschedule or blocked-wait drain pending).
    fn ready_to_halt(&self) -> bool;
    /// Switch this CPU onto `BOOT_CR3` if currently on a user root.
    /// Returns `true` iff this call performed the switch.
    fn enter_boot_cr3(&mut self) -> bool;
    /// Restore the blocked task's user CR3 if still parked on `BOOT_CR3`.
    fn leave_boot_cr3(&mut self);
}

/// Pure, hosted-testable state machine for blocked-wait lazy-TLB parking.
///
/// Tracks whether this guard instance owns a restore obligation (`entered`).
/// Nested guards compose cleanly: an inner guard's `enter_boot_cr3()` sees the
/// CPU already on `BOOT_CR3`, returns `false`, and leaves the outer guard to
/// stay parked across repeated timer-tick halts and restore once on exit.
pub struct BlockedWaitLazyTlbState<O: LazyTlbOps> {
    ops: O,
    entered: bool,
}

impl<O: LazyTlbOps> BlockedWaitLazyTlbState<O> {
    #[inline]
    pub fn new(ops: O) -> Self {
        Self {
            ops,
            entered: false,
        }
    }

    /// Park on `BOOT_CR3` right before halting if no wake or work is already
    /// pending. Safe to call on every loop iteration: if a context switch
    /// swapped this task out and back in (reloading its user CR3) while it
    /// stayed blocked, the next iteration re-enters `BOOT_CR3`.
    #[inline]
    pub fn enter_before_halt(&mut self) {
        if !self.ops.ready_to_halt() {
            return;
        }
        if self.ops.enter_boot_cr3() {
            self.entered = true;
        }
    }

    /// Restore the user address space if this guard switched to `BOOT_CR3`.
    /// Idempotent with [`Drop`].
    #[inline]
    pub fn restore(&mut self) {
        if self.entered {
            self.entered = false;
            self.ops.leave_boot_cr3();
        }
    }

    #[cfg(test)]
    fn is_entered(&self) -> bool {
        self.entered
    }
}

impl<O: LazyTlbOps> Drop for BlockedWaitLazyTlbState<O> {
    #[inline]
    fn drop(&mut self) {
        self.restore();
    }
}

struct KernelLazyTlbOps {
    pid: usize,
    snap: Option<WaitSnapshot>,
}

impl LazyTlbOps for KernelLazyTlbOps {
    #[inline]
    fn ready_to_halt(&self) -> bool {
        if cfg!(not(target_os = "none")) || !x86_64::instructions::interrupts::are_enabled() {
            return false;
        }
        let Some(snap) = self.snap else {
            return false;
        };
        if cpu_local::current_cpu_id() != snap.cpu {
            return false;
        }
        KICKS.seq_unchanged(snap.cpu, snap.seq)
            && !cpu_local::current_cpu()
                .need_resched
                .load(Ordering::Acquire)
            && !crate::process::blocked_wait_work_pending()
    }

    #[inline]
    fn enter_boot_cr3(&mut self) -> bool {
        crate::process::enter_lazy_kernel_cr3()
    }

    #[inline]
    fn leave_boot_cr3(&mut self) {
        crate::process::leave_lazy_kernel_cr3(self.pid);
    }
}

/// RAII guard that parks a blocked waiter's CPU on `BOOT_CR3` across halts
/// (lazy-TLB) and restores the task's user address space before returning.
pub struct BlockedWaitLazyTlb {
    inner: BlockedWaitLazyTlbState<KernelLazyTlbOps>,
}

impl BlockedWaitLazyTlb {
    #[inline]
    pub fn new(pid: usize) -> Self {
        Self {
            inner: BlockedWaitLazyTlbState::new(KernelLazyTlbOps { pid, snap: None }),
        }
    }

    /// Enter `BOOT_CR3` before `halt_blocked_wait(snap)` when no wake or
    /// reschedule is already pending.
    #[inline]
    pub fn enter_before_halt(&mut self, snap: WaitSnapshot) {
        self.inner.ops.snap = Some(snap);
        self.inner.enter_before_halt();
    }

    /// Restore the task's user address space early (idempotent with `Drop`).
    #[inline]
    pub fn restore(&mut self) {
        self.inner.restore();
    }
}

/// The halt of a blocked wait (`block_until_resolved`, the waitpid loops):
/// not while a reschedule is requested or a drain the waiter may depend on is
/// flagged (`run_blocked_wait_drains`).
///
/// Uses an outer [`BlockedWaitLazyTlb`] guard when provided so `BOOT_CR3`
/// parking is deferred until after any short adaptive pre-halt poll expires,
/// and stays parked across repeated halts in a multi-iteration wait loop.
pub fn halt_blocked_wait_with_lazy_tlb(
    snap: WaitSnapshot,
    lazy_tlb: &mut BlockedWaitLazyTlb,
) -> HaltOutcome {
    halt_until_event_inner(snap, HaltSite::Wait, Some(lazy_tlb), || {
        cpu_local::current_cpu().need_resched.load(Ordering::SeqCst)
            || crate::process::blocked_wait_work_pending()
    })
}

/// The halt of a blocked wait (`waitpid` loops without an outer
/// [`BlockedWaitLazyTlb`]): runs adaptive pre-halt polling first, and only
/// switches to `BOOT_CR3` if the poll expires and the CPU enters `hlt`.
pub fn halt_blocked_wait(snap: WaitSnapshot) -> HaltOutcome {
    let mut lazy_tlb = crate::process::current_pid().map(BlockedWaitLazyTlb::new);
    halt_until_event_inner(snap, HaltSite::Wait, lazy_tlb.as_mut(), || {
        cpu_local::current_cpu().need_resched.load(Ordering::SeqCst)
            || crate::process::blocked_wait_work_pending()
    })
}

fn set_need_resched(cpu: usize) {
    if let Some(data) = cpu_local::PER_CPU_DATA.get_cpu(cpu) {
        data.need_resched.store(true, Ordering::SeqCst);
    }
}

#[inline]
fn take_published_irq_safe(this: usize) -> u64 {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| KICKS.take_published(this))
    }
    #[cfg(not(target_os = "none"))]
    {
        KICKS.take_published(this)
    }
}

fn dispatch_published_kicks(this: usize, mask: u64, kick: fn(usize)) -> Option<u64> {
    KICKS.count(this, |c| &c.notified);
    if mask == 0 {
        return crate::signal::kernel_kick_reschedule().then_some(!bit(this));
    }
    if (mask & bit(this)) != 0 {
        cpu_local::current_cpu().set_need_resched();
    }
    let mut sent = 0u64;
    let others = mask & !bit(this);
    for cpu in cpus_of(others) {
        set_need_resched(cpu);
        // Dekker SeqCst check: if the target CPU is actively polling in
        // `poll_before_halt` and not halted, `need_resched=true` (and the
        // preceding `ready_seq` increment) already wakes it without an APIC
        // ICR VMEXIT; if it entered `halt_sequence` before our store,
        // `is_halted(cpu)` is true so we still send the IPI.
        if KICKS.should_elide_remote_ipi(cpu) {
            continue;
        }
        kick(cpu);
        sent |= bit(cpu);
        KICKS.count(this, |c| &c.targeted);
    }
    Some(sent)
}

/// Send the kicks this CPU recorded to the CPUs that are still halted, or
/// promote atomically to targeted wakeup preemption when
/// `SCHED_FLAG_WAKE_PREEMPT` is armed. Call only where no lock is held and not
/// from an interrupt.
///
/// Atomically inspects `SCHED_FLAG_WAKE_PREEMPT` and drains either
/// `published[this]` (clearing `SCHED_FLAG_WAKE_PREEMPT | SCHED_FLAG_WAKE_KICK`)
/// or `pending[this]` inside a single `without_interrupts` section so a racing
/// IRQ can neither lose its published mask nor leave a stale
/// `SCHED_FLAG_WAKE_PREEMPT` behind an empty mask.
pub fn flush_wake_kicks() {
    enum TakenKicks {
        Pending(u64),
        Published(u64),
    }

    let Some(kick) = KICK_CPU.get().copied() else {
        return;
    };
    let this = cpu_local::current_cpu_id();
    let take_kicks = || {
        let cur = cpu_local::current_cpu()
            .sched_pending_flags
            .load(Ordering::Acquire);
        if (cur & cpu_local::SCHED_FLAG_WAKE_PREEMPT) != 0 {
            TakenKicks::Published(KICKS.take_published(this))
        } else {
            TakenKicks::Pending(KICKS.take_pending(this))
        }
    };
    #[cfg(target_os = "none")]
    let taken = x86_64::instructions::interrupts::without_interrupts(take_kicks);
    #[cfg(not(target_os = "none"))]
    let taken = take_kicks();
    match taken {
        TakenKicks::Published(mask) => {
            let _ = dispatch_published_kicks(this, mask, kick);
        }
        TakenKicks::Pending(pending) => {
            for cpu in cpus_of(pending) {
                if cpu == this {
                    cpu_local::current_cpu().set_need_resched();
                } else if KICKS.is_halted(cpu) {
                    set_need_resched(cpu);
                    kick(cpu);
                    KICKS.count(this, |c| &c.kicks);
                }
            }
        }
    }
}

/// Lock-free check for whether `cpu` has any pending deferred wake kicks.
#[inline]
pub fn has_pending_wake_kicks(cpu: usize) -> bool {
    cpu < KICKS.pending.len()
        && (KICKS.pending[cpu].0.load(Ordering::Relaxed) != 0
            || KICKS.published[cpu].0.load(Ordering::Relaxed) != 0)
}

/// After a wake that notifies (a signal with a handler, SIGCONT, a kill or
/// exit request, a child's exit, the reaper wake), with every lock released:
/// set `need_resched` on this CPU and on every CPU whose queue the
/// wake published for, and send each remote CPU one IPI unless Dekker proves
/// it is actively polling in `poll_before_halt` (`!is_halted && is_polling`),
/// in which case it observes `need_resched=true` directly without an IPI.
/// The broadcast this replaces notified every CPU. If the wake published for
/// no queue at all, it falls back to that broadcast.
///
/// Returns the mask of remote CPUs actually sent an IPI, or `None` before the
/// scheduler registered its kick.
pub fn kick_published() -> Option<u64> {
    let kick = KICK_CPU.get().copied()?;
    let this = cpu_local::current_cpu_id();
    let mask = take_published_irq_safe(this);
    dispatch_published_kicks(this, mask, kick)
}

/// Broadcast a reschedule kick after a notifying wake that could not resolve
/// every target's queue CPU (e.g. a `Provisioning` or transiently migrating
/// task). Drains this CPU's `published` mask first so stale bits do not linger.
pub fn kick_broadcast() -> bool {
    let this = cpu_local::current_cpu_id();
    let _ = take_published_irq_safe(this);
    KICKS.count(this, |c| &c.notified);
    crate::signal::kernel_kick_reschedule()
}

/// The `/proc/schedstat` `wait` line's values.
pub fn stats() -> WaitStats {
    KICKS.stats()
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec::Vec;

    #[test]
    fn wait_kick_probe_counts_only_the_senders_halted_flushes() {
        let kicks = WaitKicks::<4>::new();
        kicks.count(0, |c| &c.kicks);
        let before = kicks.flush_kicks_from(0);
        kicks.count(1, |c| &c.kicks);
        kicks.count(0, |c| &c.targeted);
        assert_eq!(kicks.flush_kicks_from(0), before);
        kicks.count(0, |c| &c.kicks);
        assert_eq!(kicks.flush_kicks_from(0).wrapping_sub(before), 1);
        assert_eq!(kicks.stats().kicks, 3);
        assert_eq!(kicks.flush_kicks_from(4), 0);
    }

    #[test]
    fn wait_kick_publish_moves_sequence_and_records_halted_queues_only() {
        let kicks = WaitKicks::<4>::new();
        kicks.publish(0, 2);
        assert_eq!(kicks.ready_seq(2), 1);
        assert_eq!(kicks.take_pending(0), 0, "a running CPU needs no kick");

        kicks.mark_halted(3);
        kicks.publish(1, 3);
        assert_eq!(kicks.ready_seq(3), 1);
        assert_eq!(kicks.take_pending(1), bit(3));
        assert_eq!(kicks.take_pending(1), 0, "taken once");
    }

    #[test]
    fn wait_kick_published_mask_covers_a_multi_task_wake() {
        let kicks = WaitKicks::<8>::new();
        kicks.mark_halted(5);
        kicks.publish(2, 1);
        kicks.publish(2, 5);
        kicks.publish(2, 5);
        kicks.publish(2, 2);
        assert_eq!(kicks.take_published(2), bit(1) | bit(2) | bit(5));
        assert_eq!(
            kicks.take_pending(2),
            0,
            "CPUs notified as published are not kicked again"
        );
        assert_eq!(kicks.take_published(2), 0);
    }

    #[test]
    fn wait_kick_flush_clears_the_published_mask() {
        let kicks = WaitKicks::<4>::new();
        kicks.publish(0, 1);
        assert_eq!(kicks.take_pending(0), 0);
        assert_eq!(
            kicks.take_published(0),
            0,
            "a flush starts a new published mask"
        );
    }

    #[test]
    fn wait_kick_out_of_range_cpus_are_ignored() {
        let kicks = WaitKicks::<2>::new();
        kicks.publish(0, 7);
        kicks.publish(9, 1);
        assert_eq!(kicks.ready_seq(1), 1, "the queue's sequence still moves");
        assert_eq!(kicks.take_pending(9), 0);
        assert_eq!(kicks.take_published(9), 0);
        assert!(!kicks.is_halted(7));
    }

    struct Scripted {
        irq: bool,
        halted_in_hlt: bool,
        work: bool,
        log: Vec<&'static str>,
    }

    impl HaltOps for Scripted {
        fn disable_interrupts(&mut self) {
            self.irq = false;
            self.log.push("cli");
        }
        fn enable_interrupts(&mut self) {
            self.irq = true;
            self.log.push("sti");
        }
        fn enable_interrupts_and_halt(&mut self) {
            self.irq = true;
            self.halted_in_hlt = true;
            self.log.push("sti;hlt");
        }
        fn work_pending(&mut self) -> bool {
            self.log.push("check");
            self.work
        }
    }

    fn scripted(work: bool) -> Scripted {
        Scripted {
            irq: true,
            halted_in_hlt: false,
            work,
            log: Vec::new(),
        }
    }

    #[test]
    fn wait_kick_halt_decision() {
        let kicks = WaitKicks::<2>::new();
        let seq = kicks.ready_seq(0);

        let mut ops = scripted(false);
        assert_eq!(halt_sequence(&kicks, 0, seq, &mut ops), HaltOutcome::Halted);
        assert_eq!(ops.log, ["cli", "check", "sti;hlt"]);
        assert!(ops.irq && ops.halted_in_hlt);
        assert!(!kicks.is_halted(0), "the flag ends with the halt");
        assert_eq!(kicks.halt_exits(0), 1);

        let mut ops = scripted(true);
        assert_eq!(
            halt_sequence(&kicks, 0, seq, &mut ops),
            HaltOutcome::WorkPending
        );
        assert_eq!(ops.log, ["cli", "check", "sti"]);
        assert!(ops.irq && !ops.halted_in_hlt && !kicks.is_halted(0));

        kicks.publish(1, 0);
        let mut ops = scripted(false);
        assert_eq!(
            halt_sequence(&kicks, 0, seq, &mut ops),
            HaltOutcome::SeqMoved
        );
        assert_eq!(ops.log, ["cli", "sti"]);
        assert!(ops.irq && !ops.halted_in_hlt && !kicks.is_halted(0));
    }

    // ------------------------------------------------------------------
    // The model: one waiter on CPU 0, one waker on CPU 1.
    // ------------------------------------------------------------------

    /// The waker's operations, in order.
    #[derive(Clone, Copy, Debug)]
    enum WakerOp {
        /// Under the waiter's PCB lock: the task becomes Ready, and the hook
        /// publishes it for queue 0.
        Wake,
        /// At the waker's next safe point: send the recorded kicks.
        Flush,
    }

    const WAKER: [WakerOp; 2] = [WakerOp::Wake, WakerOp::Flush];

    struct Model<'a> {
        kicks: &'a WaitKicks<2>,
        task_ready: bool,
        need_resched: bool,
        irq: bool,
        /// An interrupt arrived while masked and waits for the unmask.
        irq_pending: bool,
        /// The waiter is in HLT.
        asleep: bool,
        /// The waiter slept with its task Ready and no interrupt coming
        /// before the next tick.
        lost: bool,
        /// Waiter step points so far; the waker's op `i` runs at point `at[i]`.
        point: usize,
        at: [usize; 2],
        next: usize,
    }

    impl Model<'_> {
        fn interrupt(&mut self) {
            // The reschedule IPI's handler sets need_resched (as the flush
            // already did) and returns.
            self.need_resched = true;
            if !self.irq {
                self.irq_pending = true;
            } else if self.asleep {
                self.asleep = false;
            }
        }

        fn run_waker(&mut self, op: WakerOp) {
            match op {
                WakerOp::Wake => {
                    self.task_ready = true;
                    self.kicks.publish(1, 0);
                }
                WakerOp::Flush => {
                    let pending = self.kicks.take_pending(1);
                    if pending & bit(0) != 0 && self.kicks.is_halted(0) {
                        self.interrupt();
                    }
                }
            }
        }

        /// Run the waker's operations scheduled at the current point.
        fn advance(&mut self) {
            while self.next < WAKER.len() && self.at[self.next] <= self.point {
                let op = WAKER[self.next];
                self.next += 1;
                self.run_waker(op);
            }
            self.point += 1;
        }

        /// The waker finishes while the waiter sleeps.
        fn finish(&mut self) {
            while self.next < WAKER.len() {
                let op = WAKER[self.next];
                self.next += 1;
                self.run_waker(op);
            }
        }
    }

    impl HaltOps for Model<'_> {
        fn disable_interrupts(&mut self) {
            self.irq = false;
        }
        fn enable_interrupts(&mut self) {
            self.irq = true;
            self.irq_pending = false;
        }
        fn enable_interrupts_and_halt(&mut self) {
            self.irq = true;
            if core::mem::replace(&mut self.irq_pending, false) {
                return;
            }
            self.asleep = true;
            self.finish();
            if self.asleep && self.task_ready {
                self.lost = true;
            }
            self.asleep = false;
        }
        fn work_pending(&mut self) -> bool {
            self.need_resched
        }
        fn step(&mut self) {
            self.advance();
        }
    }

    /// The waiter's pass and halt with the waker's two operations at points
    /// `at`. Returns whether a wake was lost.
    fn run_model(at: [usize; 2]) -> bool {
        let kicks = WaitKicks::<2>::new();
        let mut model = Model {
            kicks: &kicks,
            task_ready: false,
            need_resched: false,
            irq: true,
            irq_pending: false,
            asleep: false,
            lost: false,
            point: 0,
            at,
            next: 0,
        };
        model.advance();
        let seq = kicks.ready_seq(0);
        model.advance();
        // The pass: the scheduler leaves the Blocked task current and clears
        // need_resched; the waiter re-reads its state.
        model.need_resched = false;
        if model.task_ready {
            return false;
        }
        model.advance();
        halt_sequence(&kicks, 0, seq, &mut model);
        model.finish();
        model.lost
    }

    #[test]
    fn wait_kick_model_loses_no_wake_in_any_interleaving() {
        // Points: before the snapshot, before the pass, before the halt,
        // the four steps inside the halt, and after it.
        const POINTS: usize = 8;
        let mut runs = 0;
        for wake in 0..POINTS {
            for flush in wake..POINTS {
                runs += 1;
                assert!(
                    !run_model([wake, flush]),
                    "wake at point {}, flush at point {}: the waiter slept through the wake",
                    wake,
                    flush
                );
            }
        }
        assert_eq!(runs, POINTS * (POINTS + 1) / 2);
    }

    // ------------------------------------------------------------------
    // The kernel's instance
    // ------------------------------------------------------------------
    //
    // It is global, and hosted process tests publish into it for low CPU
    // numbers through the real `Process` methods (the steal-hint model). These
    // tests run one at a time, use CPUs from 40 up, and check only those.

    static KERNEL_STATE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static KICKED: AtomicU64 = AtomicU64::new(0);
    const MINE: u64 = !((1u64 << 40) - 1);

    fn record_kick(cpu: usize) {
        KICKED.fetch_or(bit(cpu), Ordering::SeqCst);
    }

    fn kicked_in(mask: u64) -> u64 {
        KICKED.load(Ordering::SeqCst) & mask
    }

    /// Runs `publish` and returns the CPUs that `kick_published` notified.
    ///
    /// Tests outside this module run on the same CPU and may take its published
    /// mask at any time. They take all of it, so `marker`, published first, is
    /// missing from the result whenever that has happened.
    fn kick_undisturbed(marker: usize, clear_mask: u64, mut publish: impl FnMut()) -> u64 {
        crate::retry_hosted_contention(|| {
            KICKED.fetch_and(!(clear_mask | bit(marker)), Ordering::SeqCst);
            let _ = kicks().take_published(0);
            note_ready_on(marker);
            publish();
            let sent = kick_published()?;
            (sent & bit(marker) != 0).then_some(sent)
        })
    }

    #[test]
    fn wait_kick_is_sent_at_safe_points_only() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mask = bit(42) | bit(43);
        register_cpu_kick(record_kick);
        kicks().mark_halted(43);
        crate::retry_hosted_contention(|| {
            KICKED.fetch_and(!mask, Ordering::SeqCst);
            let _ = kicks().take_pending(0);
            let _ = kicks().take_published(0);
            cpu_local::current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            let notified_before = KICKS.stats().notified;
            let kicks_before = KICKS.stats().kicks;
            note_ready_on(43);
            let before_flush = kicked_in(mask);
            // Retry if a concurrent `kick_published()` interfered or a delayed
            // callback from an earlier retried attempt landed here. A defect
            // where `note_ready_on` kicks immediately fails every attempt.
            if before_flush != 0 || KICKS.stats().notified != notified_before {
                return None;
            }
            flush_wake_kicks();
            let after_flush = kicked_in(mask);
            if KICKS.stats().notified != notified_before
                || (KICKS.pending[0].0.load(Ordering::Acquire) & bit(43)) != 0
                || KICKS.stats().kicks == kicks_before
            {
                return None;
            }
            assert_eq!(after_flush, bit(43));
            Some(())
        });
        kicks().clear_halted(43);

        // A CPU that stopped halting before the flush is not kicked.
        crate::retry_hosted_contention(|| {
            KICKED.fetch_and(!mask, Ordering::SeqCst);
            let _ = kicks().take_pending(0);
            let _ = kicks().take_published(0);
            cpu_local::current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            let notified_before = KICKS.stats().notified;
            kicks().mark_halted(42);
            note_ready_on(42);
            kicks().clear_halted(42);
            flush_wake_kicks();
            let after_flush = kicked_in(mask);
            if KICKS.stats().notified != notified_before
                || (KICKS.pending[0].0.load(Ordering::Acquire) & bit(42)) != 0
                || after_flush != 0
            {
                return None;
            }
            Some(())
        });
    }

    #[test]
    fn wait_kick_syscall_return_flushes() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let mask = bit(44);
        register_cpu_kick(record_kick);
        kicks().mark_halted(44);
        let observed = crate::retry_hosted_contention(|| {
            KICKED.fetch_and(!mask, Ordering::SeqCst);
            let _ = kicks().take_pending(0);
            let _ = kicks().take_published(0);
            cpu_local::current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            let notified_before = KICKS.stats().notified;
            let kicks_before = KICKS.stats().kicks;
            note_ready_on(44);
            crate::reschedule_if_needed();
            let after = kicked_in(mask);
            // `flush_wake_kicks()` takes the `pending` path (incrementing
            // `kicks`, never `notified`) when `WAKE_PREEMPT` is clear. If
            // `notified` changed, a concurrent `kick_published()` interfered;
            // if `pending[0]` still holds `bit(44)` or `kicks` did not advance
            // (e.g. a concurrent `take_published()` drained `pending[0]` before
            // bumping `notified`), retry cleanly.
            if KICKS.stats().notified != notified_before
                || (KICKS.pending[0].0.load(Ordering::Acquire) & bit(44)) != 0
                || KICKS.stats().kicks == kicks_before
            {
                return None;
            }
            Some(after)
        });
        assert_eq!(
            observed,
            bit(44),
            "the syscall-return hook sends the recorded kick"
        );
        kicks().clear_halted(44);
    }

    #[test]
    fn wait_kick_published_notifies_the_published_cpus_once() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        register_cpu_kick(record_kick);
        let before = stats();
        let published = bit(45) | bit(46) | bit(47);
        let sent = kick_undisturbed(47, published, || {
            note_ready_on(45);
            note_ready_on(46);
            note_ready_on(45);
            note_ready_on(0);
        });
        assert_eq!(sent & MINE, published);
        assert_eq!(sent & bit(0), 0, "this CPU gets need_resched, not an IPI");
        assert_eq!(
            kicked_in(published),
            published,
            "one IPI to each published CPU"
        );
        let after = stats();
        assert!(after.notified > before.notified);
        assert!(after.targeted >= before.targeted + 3);
    }

    #[test]
    fn wait_kick_halt_clears_halted_before_advancing_exits() {
        struct Observer<'a> {
            kicks: &'a WaitKicks<2>,
            after_hlt: bool,
            saw_cleared_before_exit: bool,
            saw_exit_while_halted: bool,
        }
        impl HaltOps for Observer<'_> {
            fn disable_interrupts(&mut self) {}
            fn enable_interrupts(&mut self) {}
            fn enable_interrupts_and_halt(&mut self) {
                assert!(self.kicks.is_halted(0));
                assert_eq!(self.kicks.halt_exits(0), 0);
                self.after_hlt = true;
            }
            fn work_pending(&mut self) -> bool {
                false
            }
            fn step(&mut self) {
                if self.after_hlt {
                    let halted = self.kicks.is_halted(0);
                    let exits = self.kicks.halt_exits(0);
                    if !halted && exits == 0 {
                        self.saw_cleared_before_exit = true;
                    }
                    if halted && exits > 0 {
                        self.saw_exit_while_halted = true;
                    }
                }
            }
        }

        let kicks = WaitKicks::<2>::new();
        let seq = kicks.ready_seq(0);
        let mut obs = Observer {
            kicks: &kicks,
            after_hlt: false,
            saw_cleared_before_exit: false,
            saw_exit_while_halted: false,
        };
        assert_eq!(halt_sequence(&kicks, 0, seq, &mut obs), HaltOutcome::Halted);
        assert!(
            obs.saw_cleared_before_exit,
            "halted must be cleared before exits advances"
        );
        assert!(
            !obs.saw_exit_while_halted,
            "exits must never advance while halted is still set"
        );
        assert!(!kicks.is_halted(0));
        assert_eq!(kicks.halt_exits(0), 1);
    }

    #[test]
    fn wait_kick_halt_runs_after_halt_exit_after_publishing_exit() {
        struct MaskedPostHalt<'a> {
            kicks: &'a WaitKicks<2>,
            irq: bool,
            work: bool,
            after_exit_calls: usize,
        }
        impl HaltOps for MaskedPostHalt<'_> {
            fn disable_interrupts(&mut self) {
                self.irq = false;
            }
            fn enable_interrupts(&mut self) {
                self.irq = true;
            }
            fn enable_interrupts_and_halt(&mut self) {
                assert!(!self.irq);
                assert!(self.kicks.is_halted(0));
                assert_eq!(self.kicks.halt_exits(0), 0);
                // Models `sti; hlt; cli`: leaves interrupts masked until after
                // `clear_halted` and `exits` publication.
                self.irq = false;
            }
            fn after_halt_exit(&mut self) {
                assert!(!self.irq, "interrupts stay masked through exit publication");
                assert!(!self.kicks.is_halted(0), "halted cleared before cleanup");
                assert_eq!(
                    self.kicks.halt_exits(0),
                    1,
                    "exits published before cleanup"
                );
                self.after_exit_calls += 1;
                self.irq = true;
            }
            fn work_pending(&mut self) -> bool {
                self.work
            }
        }

        let kicks = WaitKicks::<2>::new();
        let seq = kicks.ready_seq(0);

        // Aborted halts (`WorkPending` and `SeqMoved`) must not invoke
        // `after_halt_exit` and must re-enable IRQs.
        let mut aborted = MaskedPostHalt {
            kicks: &kicks,
            irq: true,
            work: true,
            after_exit_calls: 0,
        };
        assert_eq!(
            halt_sequence(&kicks, 0, seq, &mut aborted),
            HaltOutcome::WorkPending
        );
        assert!(aborted.irq);
        assert_eq!(aborted.after_exit_calls, 0);

        let mut seq_moved = MaskedPostHalt {
            kicks: &kicks,
            irq: true,
            work: false,
            after_exit_calls: 0,
        };
        assert_eq!(
            halt_sequence(&kicks, 0, seq.wrapping_sub(1), &mut seq_moved),
            HaltOutcome::SeqMoved
        );
        assert!(seq_moved.irq);
        assert_eq!(seq_moved.after_exit_calls, 0);

        // Completed halts publish `clear_halted` + `exits` while masked, then run cleanup.
        let mut halted = MaskedPostHalt {
            kicks: &kicks,
            irq: true,
            work: false,
            after_exit_calls: 0,
        };
        assert_eq!(
            halt_sequence(&kicks, 0, seq, &mut halted),
            HaltOutcome::Halted
        );
        assert!(halted.irq);
        assert_eq!(halted.after_exit_calls, 1);

        // Deferred watchdog heartbeat mark/take is one-shot and bounds-checked.
        assert!(!take_deferred_watchdog_heartbeat(cpu_local::MAX_CPUS));
        mark_deferred_watchdog_heartbeat(cpu_local::MAX_CPUS);
        assert!(!take_deferred_watchdog_heartbeat(cpu_local::MAX_CPUS));
        let test_cpu = cpu_local::MAX_CPUS - 1;
        let _ = take_deferred_watchdog_heartbeat(test_cpu);
        mark_deferred_watchdog_heartbeat(test_cpu);
        assert!(take_deferred_watchdog_heartbeat(test_cpu));
        assert!(!take_deferred_watchdog_heartbeat(test_cpu));
    }

    #[test]
    fn tickless_early_exit_catchup_advances_steal_hint_without_zero_double_count() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let test_cpu = cpu_local::MAX_CPUS - 1;
        let saved_stats = crate::process::snapshot_cpu_time_stats(test_cpu);
        let hint = crate::steal_hint::hint();
        let period = crate::steal_hint::FULL_PASS_PERIOD_TICKS;

        // Align `test_cpu` to an exact period boundary so assertions do not
        // depend on prior test execution order.
        if hint.full_pass_due(test_cpu) {
            hint.complete_full_pass(test_cpu);
        }
        for _ in 0..period {
            hint.tick(test_cpu, period);
            if hint.full_pass_due(test_cpu) {
                hint.complete_full_pass(test_cpu);
                break;
            }
        }
        assert!(!hint.full_pass_due(test_cpu));

        // Timer-driven exits return `catchup_ms == 0` and must never advance
        // the steal-hint cadence again.
        for _ in 0..(period * 2) {
            account_tickless_idle_catchup(test_cpu, 0);
        }
        assert!(!hint.full_pass_due(test_cpu));
        assert_eq!(
            crate::process::snapshot_cpu_time_stats(test_cpu).idle_ticks,
            saved_stats.idle_ticks
        );

        // Repeated early non-timer wakeups (4 x 20 ms = 80 ms) must cross the
        // 64 ms full-pass period on the fourth wakeup.
        for i in 1..=3u64 {
            account_tickless_idle_catchup(test_cpu, 20);
            assert!(!hint.full_pass_due(test_cpu));
            assert_eq!(
                crate::process::snapshot_cpu_time_stats(test_cpu).idle_ticks,
                saved_stats.idle_ticks + i * 20
            );
        }
        account_tickless_idle_catchup(test_cpu, 20);
        assert!(hint.full_pass_due(test_cpu));
        assert_eq!(
            crate::process::snapshot_cpu_time_stats(test_cpu).idle_ticks,
            saved_stats.idle_ticks + 80
        );
        hint.complete_full_pass(test_cpu);
        assert!(!hint.full_pass_due(test_cpu));
        crate::process::restore_cpu_time_stats(test_cpu, saved_stats);
    }

    #[test]
    fn wait_kick_fatal_exit_records_running_queue_and_broadcasts_if_unqueued() {
        use crate::process::{request_process_exit_locked, FatalExitPost, Process, ProcessState};
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        register_cpu_kick(record_kick);

        // Case 1: Running target on CPU 48 — must record CPU 48 even when
        // another unrelated CPU (49) is already in `published[0]`.
        let pid = 4010;
        crate::steal_hint::hint().note_enqueued(pid, 48, 1);
        let sent = kick_undisturbed(49, bit(48) | bit(49), || {
            let mut running = Process::new(pid, 1, alloc::string::String::from("run-kill"), 120);
            running.state = ProcessState::Running;
            running.on_cpu.store(true, Ordering::Release);
            let post = request_process_exit_locked(&mut running, 137, 10);
            assert_eq!(post, FatalExitPost::Kick);
        });
        assert_eq!(
            sent & MINE,
            bit(48) | bit(49),
            "running target's queue CPU must be kicked alongside prior wakes"
        );
        crate::steal_hint::hint().note_removed(pid, 48, 0, false);

        // Case 2: Unqueued target (e.g. Provisioning or migrating) must request
        // Broadcast even if merged with a targeted Kick from another sibling.
        let mut unqueued =
            Process::new(0x178_3502, 1, alloc::string::String::from("unq-kill"), 120);
        unqueued.state = ProcessState::Provisioning;
        let post_unq = request_process_exit_locked(&mut unqueued, 137, 11);
        assert_eq!(post_unq, FatalExitPost::Broadcast);
        assert_eq!(
            FatalExitPost::Kick.merge(post_unq),
            FatalExitPost::Broadcast
        );
        assert_eq!(
            post_unq.merge(FatalExitPost::Kick),
            FatalExitPost::Broadcast
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn fatal_signal_posts_and_kicks_every_live_thread_before_return() {
        use crate::process::{self, ProcessState};
        use crate::signal::{send_signal_kernel, send_signal_kernel_thread, Signal, SignalAction};
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        register_cpu_kick(record_kick);
        for (sig, process_directed, deferred_self) in [
            (Signal::SIGKILL, true, false),
            (Signal::SIGTERM, false, false),
            (Signal::SIGPIPE, false, true),
        ] {
            let fixture = process::HostedTasks::<4>::new();
            let [leader, tid, _, _] = fixture.pids;
            fixture.join_thread(0, 1);
            fixture.join_thread(0, 2);
            process::set_current_pid(deferred_self.then_some(tid));
            let mask = bit(48) | bit(49) | bit(50);
            for (i, task) in fixture.tasks[..3].iter().enumerate() {
                let mut p = task.lock();
                p.state = ProcessState::Blocked;
                p.stopped = i == 2;
                crate::steal_hint::hint().note_enqueued(p.pid, 48 + i, 1);
            }
            let _ = kicks().take_published(0);
            KICKED.fetch_and(!mask, Ordering::SeqCst);
            let sent = if process_directed {
                send_signal_kernel(leader, sig)
            } else {
                send_signal_kernel_thread(tid, sig)
            };
            assert_eq!(sent, Ok(SignalAction::Terminate));
            assert_eq!(kicked_in(mask), mask, "missing sibling IPI for {sig:?}");
            for (i, task) in fixture.tasks[..3].iter().enumerate() {
                let p = task.lock();
                crate::steal_hint::hint().note_removed(p.pid, 48 + i, 0, false);
                assert!(p.thread_group.closed());
                assert!(p.pending_kill.load(Ordering::Acquire) && p.group_fatal);
                assert_eq!(
                    p.pending_exit_code.load(Ordering::Acquire),
                    128 + sig.as_i32()
                );
                assert_eq!(p.state, ProcessState::Ready);
                assert!(!p.stopped);
            }
            assert!(!fixture.tasks[3].lock().pending_kill.load(Ordering::Acquire));
        }
    }

    #[test]
    fn wake_affine_keeps_home_cpu_when_idle_or_halted() {
        let online = 0b1111u64;
        // Home CPU 2 is halted (e.g. parked on the blocked waiter) while CPU 3 is empty idle.
        // Wake-affine must keep CPU 2 for warm cache/TLB and zero migration.
        let picked = select_wake_affine_cpu(
            online,
            2,
            0,
            |cpu| cpu == 3,
            |cpu| cpu == 2,
            |cpu| usize::from(cpu != 3),
        );
        assert_eq!(picked, Some(2));

        // Home CPU 1 is truly idle: must stay on CPU 1.
        let picked_idle =
            select_wake_affine_cpu(online, 1, 0, |cpu| cpu == 1 || cpu == 3, |_| false, |_| 0);
        assert_eq!(picked_idle, Some(1));
    }

    #[test]
    fn wake_affine_migrates_to_idle_cpu_when_home_cpu_busy() {
        let online = 0b1111_1111u64;
        // Home CPU 2 is busy. CPUs 0 and 5 are empty idle; staggered scan after 2
        // must pick CPU 5 first instead of colliding on CPU 0.
        let picked = select_wake_affine_cpu(
            online,
            2,
            0,
            |cpu| cpu == 0 || cpu == 5,
            |cpu| cpu == 3,
            |cpu| if cpu == 0 || cpu == 5 { 0 } else { 1 },
        );
        assert_eq!(picked, Some(5));

        // No empty idle CPU: prefer non-empty idle (CPU 4) over halted CPU (CPU 3).
        let picked_idle = select_wake_affine_cpu(
            online,
            2,
            0,
            |cpu| cpu == 4,
            |cpu| cpu == 3,
            |cpu| if cpu == 4 { 2 } else { 1 },
        );
        assert_eq!(picked_idle, Some(4));

        // No truly idle CPU: fall back to halted CPU with shortest queue (CPU 6).
        let picked_halted = select_wake_affine_cpu(
            online,
            2,
            0,
            |_| false,
            |cpu| cpu == 3 || cpu == 6,
            |cpu| if cpu == 6 { 1 } else { 3 },
        );
        assert_eq!(picked_halted, Some(6));
    }

    #[test]
    fn wake_affine_stays_on_home_cpu_when_all_cpus_busy() {
        let online = 0b1111u64;
        // Every CPU is busy running tasks; home CPU 1 has queue_len 3 while CPU 0 has 1.
        // Saturated wake-affine must keep home CPU 1 to prevent migration churn.
        let picked = select_wake_affine_cpu(
            online,
            1,
            0,
            |_| false,
            |_| false,
            |cpu| if cpu == 1 { 3 } else { 1 },
        );
        assert_eq!(picked, Some(1));
    }

    #[test]
    fn wake_affine_respects_allowed_cpus_and_cpuset_isolation() {
        let online = 0b1111_1111u64;
        // Only CPUs 4 and 6 are allowed. Even though CPU 3 is empty idle and CPU 2
        // is halted, selection must never escape {4, 6}; halted CPU 6 wins.
        let allowed = bit(4) | bit(6);
        let picked = select_wake_affine_cpu(
            online,
            2,
            allowed,
            |cpu| cpu == 3,
            |cpu| cpu == 2 || cpu == 6,
            |cpu| if cpu == 4 { 1 } else { 2 },
        );
        assert_eq!(picked, Some(6));

        // Saturated and home CPU 2 disallowed: must pick least-loaded allowed CPU (4).
        let picked_sat = select_wake_affine_cpu(
            online,
            2,
            allowed,
            |_| false,
            |_| false,
            |cpu| if cpu == 4 { 1 } else { 3 },
        );
        assert_eq!(picked_sat, Some(4));

        // Disjoint affinity mask: returns None (fail closed).
        assert_eq!(
            select_wake_affine_cpu(online, 2, bit(10), |_| true, |_| false, |_| 0),
            None
        );
    }

    #[test]
    fn new_work_spreads_across_idle_cpus_before_packing_preferred() {
        let online = 0b1111u64;
        // Parent running on busy CPU 0 (queue_len=1); CPUs 1..3 are idle with len=0.
        // Successive spawns must land on CPUs 1, 2, 3 instead of stacking on CPU 0.
        let mut lens = [1usize, 0, 0, 0];
        let mut picked = [0usize; 3];
        for slot in &mut picked {
            let cpu =
                select_target_cpu_for_new_work(online, 0, 0, 1, |c| c != 0, |_| false, |c| lens[c])
                    .expect("eligible idle CPU");
            lens[cpu] += 1;
            *slot = cpu;
        }
        assert_eq!(picked, [1, 2, 3]);

        // When preferred CPU itself is idle (e.g. boot), stay on preferred CPU.
        let boot_pick = select_target_cpu_for_new_work(online, 0, 0, 1, |_| true, |_| false, |_| 0);
        assert_eq!(boot_pick, Some(0));

        // Polling-aware placement prefers a warm actively-polling empty idle
        // CPU (CPU 3) over cold halted empty idle CPUs (CPUs 1, 2).
        let warm_pick = select_target_cpu_for_new_work_polling_aware(
            online,
            0,
            0,
            1,
            |c| c != 0,
            |c| c == 1 || c == 2,
            |c| c == 3,
            |c| if c == 0 { 1 } else { 0 },
        );
        assert_eq!(warm_pick, Some(3));

        // When all CPUs are busy within LOAD_IMBALANCE_THRESHOLD (1), preserve preferred CPU.
        let sat_keep = select_target_cpu_for_new_work(
            online,
            2,
            0,
            1,
            |_| false,
            |_| false,
            |c| if c == 2 { 2 } else { 1 },
        );
        assert_eq!(sat_keep, Some(2));

        // When imbalance exceeds threshold, move to least-loaded allowed CPU (staggered after 2 -> 3).
        let sat_spread = select_target_cpu_for_new_work(
            online,
            2,
            0,
            1,
            |_| false,
            |_| false,
            |c| if c == 2 { 3 } else { 1 },
        );
        assert_eq!(sat_spread, Some(3));
    }

    #[test]
    fn process_resched_steal_gate_skips_running_syscall_returns() {
        assert!(!should_try_steal_on_process_resched(false, false, false));
        assert!(should_try_steal_on_process_resched(true, false, false));
        assert!(should_try_steal_on_process_resched(false, true, false));
        assert!(should_try_steal_on_process_resched(false, false, true));
    }

    #[test]
    fn voluntary_yield_steal_gate_skips_remote_scans_unless_idle_or_resched_armed() {
        // Voluntary yield on a running CPU with need_resched clear must NOT steal.
        assert!(!should_try_steal_on_process_resched_with_yield(
            false, true, false, true
        ));
        assert!(!should_try_steal_on_process_resched_with_yield(
            false, false, false, true
        ));
        // Idle CPU or armed need_resched still permits stealing.
        assert!(should_try_steal_on_process_resched_with_yield(
            true, true, false, true
        ));
        assert!(should_try_steal_on_process_resched_with_yield(
            false, true, true, true
        ));
        // Non-yield forced reschedules (blocking wait, exit, halt loop) still steal.
        assert!(should_try_steal_on_process_resched_with_yield(
            false, true, false, false
        ));
    }

    #[test]
    fn voluntary_yield_short_circuit_only_when_sole_resident_and_clean() {
        // Sole running task with no reschedule or pending drain/prev: fast return.
        assert!(can_short_circuit_voluntary_yield(false, false, 0, false));
        assert!(can_short_circuit_voluntary_yield(false, false, 1, false));
        // Another resident in the local queue must enter prepare_switch() immediately.
        assert!(!can_short_circuit_voluntary_yield(false, false, 2, false));
        // Idle CPU, armed need_resched, or pending drain/prev must not short-circuit.
        assert!(!can_short_circuit_voluntary_yield(true, false, 1, false));
        assert!(!can_short_circuit_voluntary_yield(false, true, 1, false));
        assert!(!can_short_circuit_voluntary_yield(false, false, 1, true));
    }

    #[test]
    fn take_pending_fast_path_preserves_publish_and_clears_masks() {
        let kicks: WaitKicks<4> = WaitKicks::new();
        assert_eq!(kicks.take_pending(0), 0);

        // Publish to a non-halted CPU populates `published` only; take_pending clears it.
        kicks.publish(0, 2);
        assert_eq!(kicks.take_pending(0), 0);
        assert_eq!(kicks.take_published(0), 0);

        // Publish to a halted CPU populates both `published` and `pending`.
        kicks.mark_halted(3);
        kicks.publish(0, 3);
        assert_eq!(kicks.take_pending(0), bit(3));
        assert_eq!(kicks.take_pending(0), 0);
        assert_eq!(kicks.take_published(0), 0);
    }

    #[test]
    fn disallowed_task_idle_handoff_requires_runnable_unpinned_and_online_target() {
        let online = bit(0) | bit(1) | bit(2) | bit(3);
        // Running task on CPU 1 pinned to CPU 0 (which is online): must hand off.
        assert!(should_handoff_disallowed_task_to_idle(
            true,
            false,
            true,
            1,
            bit(0),
            online
        ));
        // Unrestricted (mask 0) or already on an allowed CPU: stay running.
        assert!(!should_handoff_disallowed_task_to_idle(
            true, false, true, 1, 0, online
        ));
        assert!(!should_handoff_disallowed_task_to_idle(
            true,
            false,
            true,
            1,
            bit(1) | bit(2),
            online
        ));
        // Non-runnable, stopped, off-CPU, or no online target CPU: never hand off.
        assert!(!should_handoff_disallowed_task_to_idle(
            false,
            false,
            true,
            1,
            bit(0),
            online
        ));
        assert!(!should_handoff_disallowed_task_to_idle(
            true,
            true,
            true,
            1,
            bit(0),
            online
        ));
        assert!(!should_handoff_disallowed_task_to_idle(
            true,
            false,
            false,
            1,
            bit(0),
            online
        ));
        assert!(!should_handoff_disallowed_task_to_idle(
            true,
            false,
            true,
            1,
            bit(7),
            online
        ));
    }

    #[test]
    fn irq_return_disallowed_drain_handoff_only_triggers_when_pending_with_task() {
        assert!(should_handoff_for_disallowed_drain(true, true, true));
        assert!(!should_handoff_for_disallowed_drain(false, true, true));
        assert!(!should_handoff_for_disallowed_drain(true, false, true));
        assert!(!should_handoff_for_disallowed_drain(true, true, false));
    }

    #[test]
    fn wake_affine_relocates_disallowed_idle_home_cpu() {
        // Regression test (Codex audit Finding 1): waiter sits on idle CPU 0
        // after its affinity narrowed to busy CPU 1 only. Placement must NOT
        // keep idle CPU 0; it must select allowed CPU 1 so the waiter is
        // migrated and armed there instead of stranding on CPU 0.
        let online = bit(0) | bit(1);
        let picked = select_wake_affine_cpu(online, 0, bit(1), |cpu| cpu == 0, |_| false, |_| 1);
        assert_eq!(picked, Some(1));
    }

    #[test]
    fn wake_affine_hook_dispatches_registered_pid() {
        static SEEN_PID: AtomicU64 = AtomicU64::new(0);
        static SEEN_GEN: AtomicU64 = AtomicU64::new(0);
        fn record_wake(pid: usize, generation: u64) {
            SEEN_PID.store(pid as u64, Ordering::SeqCst);
            SEEN_GEN.store(generation, Ordering::SeqCst);
        }

        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        SEEN_PID.store(0, Ordering::SeqCst);
        SEEN_GEN.store(0, Ordering::SeqCst);
        register_wake_affine_hook(record_wake);
        note_wake_affine(4242, 99);
        assert_eq!(SEEN_PID.load(Ordering::SeqCst), 4242);
        assert_eq!(SEEN_GEN.load(Ordering::SeqCst), 99);
    }

    #[test]
    fn lazy_tlb_enters_once_and_composes_with_inner_guard_until_drop() {
        use core::cell::RefCell;
        use std::rc::Rc;

        #[derive(Default)]
        struct SharedCpu {
            on_boot_cr3: bool,
            ready: bool,
            enters: usize,
            restores: usize,
        }

        struct MockOps(Rc<RefCell<SharedCpu>>);
        impl LazyTlbOps for MockOps {
            fn ready_to_halt(&self) -> bool {
                self.0.borrow().ready
            }
            fn enter_boot_cr3(&mut self) -> bool {
                let mut cpu = self.0.borrow_mut();
                if cpu.on_boot_cr3 {
                    return false;
                }
                cpu.on_boot_cr3 = true;
                cpu.enters += 1;
                true
            }
            fn leave_boot_cr3(&mut self) {
                let mut cpu = self.0.borrow_mut();
                if cpu.on_boot_cr3 {
                    cpu.on_boot_cr3 = false;
                    cpu.restores += 1;
                }
            }
        }

        let cpu = Rc::new(RefCell::new(SharedCpu {
            on_boot_cr3: false,
            ready: true,
            enters: 0,
            restores: 0,
        }));

        {
            let mut outer = BlockedWaitLazyTlbState::new(MockOps(Rc::clone(&cpu)));
            outer.enter_before_halt();
            assert!(outer.is_entered());
            assert!(cpu.borrow().on_boot_cr3);
            assert_eq!(cpu.borrow().enters, 1);

            // Inner guard (like `halt_blocked_wait` inside `block_until_resolved`)
            // sees CPU already on BOOT_CR3, must not re-enter or restore on drop.
            for _ in 0..3 {
                let mut inner = BlockedWaitLazyTlbState::new(MockOps(Rc::clone(&cpu)));
                inner.enter_before_halt();
                assert!(!inner.is_entered());
            }
            assert!(cpu.borrow().on_boot_cr3);
            assert_eq!(cpu.borrow().enters, 1);
            assert_eq!(cpu.borrow().restores, 0);
        }

        // Dropping the outer guard restores user CR3 exactly once.
        assert!(!cpu.borrow().on_boot_cr3);
        assert_eq!(cpu.borrow().enters, 1);
        assert_eq!(cpu.borrow().restores, 1);
    }

    #[test]
    fn lazy_tlb_skips_entry_when_wake_or_work_already_pending() {
        struct PendingOps {
            enters: usize,
            restores: usize,
        }
        impl LazyTlbOps for PendingOps {
            fn ready_to_halt(&self) -> bool {
                false
            }
            fn enter_boot_cr3(&mut self) -> bool {
                self.enters += 1;
                true
            }
            fn leave_boot_cr3(&mut self) {
                self.restores += 1;
            }
        }

        let mut guard = BlockedWaitLazyTlbState::new(PendingOps {
            enters: 0,
            restores: 0,
        });
        guard.enter_before_halt();
        assert!(!guard.is_entered());
        assert_eq!(guard.ops.enters, 0);
        guard.restore();
        assert_eq!(guard.ops.restores, 0);
    }

    #[test]
    fn lazy_tlb_reenters_after_context_switch_and_skips_redundant_restore() {
        use core::cell::RefCell;
        use std::rc::Rc;

        struct SharedCpu {
            on_boot_cr3: bool,
            enters: usize,
            restores: usize,
        }
        struct MockOps(Rc<RefCell<SharedCpu>>);
        impl LazyTlbOps for MockOps {
            fn ready_to_halt(&self) -> bool {
                true
            }
            fn enter_boot_cr3(&mut self) -> bool {
                let mut cpu = self.0.borrow_mut();
                if cpu.on_boot_cr3 {
                    return false;
                }
                cpu.on_boot_cr3 = true;
                cpu.enters += 1;
                true
            }
            fn leave_boot_cr3(&mut self) {
                let mut cpu = self.0.borrow_mut();
                if cpu.on_boot_cr3 {
                    cpu.on_boot_cr3 = false;
                    cpu.restores += 1;
                }
            }
        }

        let cpu = Rc::new(RefCell::new(SharedCpu {
            on_boot_cr3: false,
            enters: 0,
            restores: 0,
        }));

        {
            let mut guard = BlockedWaitLazyTlbState::new(MockOps(Rc::clone(&cpu)));
            guard.enter_before_halt();
            assert_eq!(cpu.borrow().enters, 1);

            // Simulate scheduler switching to another task and later resuming
            // this task with its user CR3 restored by `execute_switch`.
            cpu.borrow_mut().on_boot_cr3 = false;

            // Still blocked on next pass -> must re-enter BOOT_CR3.
            guard.enter_before_halt();
            assert!(cpu.borrow().on_boot_cr3);
            assert_eq!(cpu.borrow().enters, 2);

            // Simulate another switch-away and wake-resume restoring user CR3
            // before the guard drops -> drop must skip redundant restore.
            cpu.borrow_mut().on_boot_cr3 = false;
        }
        assert_eq!(cpu.borrow().restores, 0);
    }

    #[test]
    fn lazy_tlb_noop_when_already_on_boot_cr3() {
        struct KernelThreadOps {
            restores: usize,
        }
        impl LazyTlbOps for KernelThreadOps {
            fn ready_to_halt(&self) -> bool {
                true
            }
            fn enter_boot_cr3(&mut self) -> bool {
                // Already on BOOT_CR3 (kernel thread).
                false
            }
            fn leave_boot_cr3(&mut self) {
                self.restores += 1;
            }
        }

        let mut guard = BlockedWaitLazyTlbState::new(KernelThreadOps { restores: 0 });
        guard.enter_before_halt();
        assert!(!guard.is_entered());
        guard.restore();
        assert_eq!(guard.ops.restores, 0);
    }

    #[test]
    fn wait_kick_halt_poll_budget_adapts_and_decays_to_zero() {
        // Boot starts at 0 and stays 0 on long tick halts.
        assert_eq!(next_halt_poll_budget(0, false, HALT_POLL_MAX_CYCLES), 0);
        assert_eq!(
            next_halt_poll_budget(0, false, HALT_POLL_MAX_CYCLES * 10),
            0
        );

        // Short halts grow exponentially from MIN up to MAX.
        let b1 = next_halt_poll_budget(0, false, 10_000);
        assert_eq!(b1, HALT_POLL_MIN_CYCLES);
        let b2 = next_halt_poll_budget(b1, false, 30_000);
        assert_eq!(b2, HALT_POLL_MIN_CYCLES * 2);
        let b_max = next_halt_poll_budget(HALT_POLL_MAX_CYCLES, false, 50_000);
        assert_eq!(b_max, HALT_POLL_MAX_CYCLES);

        // Early poll hit preserves budget; late poll hit nudges upward.
        assert_eq!(next_halt_poll_budget(b2, true, 1_000), b2);
        assert_eq!(next_halt_poll_budget(b2, true, b2 - 1), b2 * 2);

        // Long halts decay cleanly back to 0 so idle CPUs do not spin.
        let mut b = HALT_POLL_MAX_CYCLES;
        for _ in 0..8 {
            b = next_halt_poll_budget(b, false, HALT_POLL_MAX_CYCLES);
        }
        assert_eq!(b, 0);
    }

    #[test]
    fn wait_kick_polling_depth_updates_halted_hint_only() {
        let kicks = WaitKicks::<4>::new();
        assert!(!kicks.is_halted(1));
        assert!(!kicks.is_halted_hint(1));

        kicks.enter_polling(1);
        assert!(
            !kicks.is_halted(1),
            "polling must not set Dekker halted flag"
        );
        assert!(kicks.is_halted_hint(1));

        // Nested enter/leave (e.g. migration race) preserves non-zero count.
        kicks.enter_polling(1);
        kicks.leave_polling(1);
        assert!(kicks.is_halted_hint(1));
        kicks.leave_polling(1);
        assert!(!kicks.is_halted_hint(1));

        // Publish while polling must not queue an IPI kick.
        kicks.enter_polling(2);
        assert!(kicks.should_elide_remote_ipi(2));
        kicks.publish(0, 2);
        assert_eq!(kicks.ready_seq(2), 1);
        assert_eq!(kicks.take_pending(0), 0);

        // Halted CPUs must NEVER elide the IPI even defensively.
        kicks.mark_halted(2);
        assert!(!kicks.should_elide_remote_ipi(2));
        kicks.clear_halted(2);
        assert!(kicks.should_elide_remote_ipi(2));
        kicks.leave_polling(2);
        // Running non-polling CPUs must also retain their IPI.
        assert!(!kicks.should_elide_remote_ipi(2));
    }

    #[test]
    fn wait_kick_flush_promotes_to_kick_published_when_wake_preempt_is_armed() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let this = cpu_local::current_cpu_id();
        // Dedicated high CPU slot (`>= 40`) unique to this test.
        let remote = 50;
        register_cpu_kick(record_kick);

        // Simulate a wake on a busy remote CPU (`!is_halted`) with
        // `SCHED_FLAG_WAKE_PREEMPT` armed: `flush_wake_kicks()` must promote
        // atomically to `kick_published()` instead of wiping `published[this]`.
        KICKS.clear_halted(remote);
        crate::retry_hosted_contention(|| {
            let _ = KICKS.take_published(this);
            let _ = KICKS.take_pending(this);
            KICKED.fetch_and(!bit(remote), Ordering::SeqCst);
            cpu_local::current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            let targeted_before = KICKS.stats().targeted;
            KICKS.publish(this, remote);
            cpu_local::current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            flush_wake_kicks();
            // Inspect `published[this]` directly without calling `take_published()`
            // so we never clear `SCHED_FLAG_WAKE_PREEMPT` before checking it.
            if (KICKS.published[this].0.load(Ordering::Acquire) & bit(remote)) != 0 {
                return None;
            }
            assert_eq!(
                cpu_local::current_cpu()
                    .sched_pending_flags
                    .load(Ordering::Acquire)
                    & cpu_local::SCHED_FLAG_WAKE_PREEMPT,
                0
            );
            if kicked_in(bit(remote)) == 0 || KICKS.stats().targeted <= targeted_before {
                return None;
            }
            Some(())
        });
    }

    #[test]
    fn wait_kick_take_published_clears_wake_preempt_preventing_spurious_broadcast() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let this = cpu_local::current_cpu_id();
        // Dedicated high CPU slot (`>= 40`) unique to this test.
        let remote = 51;
        register_cpu_kick(record_kick);

        crate::retry_hosted_contention(|| {
            let _ = KICKS.take_published(this);
            let _ = KICKS.take_pending(this);
            cpu_local::current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);

            KICKS.publish(this, remote);
            cpu_local::current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
            let sent = kick_published()?;
            if (sent & bit(remote)) == 0 {
                return None;
            }
            assert_eq!(
                cpu_local::current_cpu()
                    .sched_pending_flags
                    .load(Ordering::Acquire)
                    & cpu_local::SCHED_FLAG_WAKE_PREEMPT,
                0,
                "kick_published must clear SCHED_FLAG_WAKE_PREEMPT atomically with published mask"
            );

            let notified_before = KICKS.stats().notified;
            flush_wake_kicks();
            (KICKS.stats().notified == notified_before).then_some(())
        });
    }

    #[test]
    fn wait_kick_published_remote_only_does_not_arm_local_need_resched() {
        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let this = cpu_local::current_cpu_id();
        // Dedicated high CPU slot (`>= 40`) unique to this test.
        let remote = 52;
        // Ensure a kick callback is registered (idempotent across tests).
        register_cpu_kick(record_kick);
        // The tests that clear `need_resched` hold this lock.
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let need_resched = &cpu_local::current_cpu().need_resched;
        // Clears the flag, publishes `remote` and then `local`, and kicks. `None`
        // if `remote` is missing: a test outside this module took the mask.
        let armed_by_kick = |local: Option<usize>| {
            let _ = KICKS.take_published(this);
            need_resched.store(false, Ordering::SeqCst);
            KICKS.publish(this, remote);
            if let Some(cpu) = local {
                KICKS.publish(this, cpu);
            }
            let sent = kick_published()?;
            (sent & bit(remote) != 0).then(|| need_resched.load(Ordering::SeqCst))
        };

        // Publish only a remote CPU bit and kick: local CPU must NOT be
        // spuriously forced to reschedule itself. A wake in another test can arm
        // the flag in between, but a defect here arms it in every attempt.
        crate::retry_hosted_contention(|| (armed_by_kick(None) == Some(false)).then_some(()));

        // Publishing ONLY the local CPU bit MUST arm local need_resched
        // (regression check when no remote CPUs are targeted).
        assert!(crate::retry_hosted_contention(|| {
            let _ = KICKS.take_published(this);
            need_resched.store(false, Ordering::SeqCst);
            KICKS.publish(this, this);
            let sent = kick_published()?;
            // `sent == 0` proves our local-only bit was consumed without
            // falling back to an empty-mask broadcast (`!bit(this)`) and
            // without a concurrent remote bit published by another test.
            (sent == 0).then(|| need_resched.load(Ordering::SeqCst))
        }));

        // Publishing the local CPU bit alongside a remote CPU MUST also arm local need_resched.
        assert!(crate::retry_hosted_contention(|| armed_by_kick(Some(this))));
        need_resched.store(false, Ordering::SeqCst);
    }

    #[test]
    fn wake_affine_sync_hook_dispatches_registered_pid() {
        static SEEN_SYNC_PID: AtomicU64 = AtomicU64::new(0);
        static SEEN_SYNC_GEN: AtomicU64 = AtomicU64::new(0);
        fn record_sync(pid: usize, generation: u64) {
            SEEN_SYNC_PID.store(pid as u64, Ordering::SeqCst);
            SEEN_SYNC_GEN.store(generation, Ordering::SeqCst);
        }

        let _serial = KERNEL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        SEEN_SYNC_PID.store(0, Ordering::SeqCst);
        SEEN_SYNC_GEN.store(0, Ordering::SeqCst);
        register_wake_affine_sync_hook(record_sync);
        note_wake_affine_sync(5151, 77);
        assert_eq!(SEEN_SYNC_PID.load(Ordering::SeqCst), 5151);
        assert_eq!(SEEN_SYNC_GEN.load(Ordering::SeqCst), 77);
    }
}
