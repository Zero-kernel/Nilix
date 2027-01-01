//! 增强型调度器
//!
//! 实现多级反馈队列调度和时钟中断集成
//!
//! 使用 Arc<Mutex<Process>> 共享引用与 PROCESS_TABLE 同步状态
//!
//! 就绪队列使用优先级分桶：BTreeMap<Priority, BTreeMap<Pid, PCB>>
//! - 外层按优先级排序（数值越小优先级越高）
//! - 内层按 PID 排序实现同优先级的 FIFO
//!
//! # R67-4 FIX: Per-CPU Scheduler State
//!
//! CURRENT_PROCESS and need_resched are now per-CPU to prevent cross-CPU races:
//! - Each CPU tracks its own current process via CpuLocal
//! - Reschedule flag uses cpu_local::current_cpu().need_resched
//!
//! # R69-1 FIX: Per-CPU Run Queues
//!
//! Ready queues are now per-CPU (CpuLocal<Mutex<...>>) with work stealing and
//! periodic load balancing to avoid global lock contention. This improves SMP
//! scalability by eliminating the global queue lock as a bottleneck.

use alloc::sync::Arc;
use core::cell::UnsafeCell;
use core::ops::Bound;
use core::ops::Bound::{Excluded, Included, Unbounded};
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use cpu_local::{current_cpu, current_cpu_id, max_cpus, CpuLocal, NO_FPU_OWNER, PER_CPU_DATA};
use kernel_core::cgroup;
use kernel_core::process::{
    self, Priority, Process, ProcessArc, ProcessId, ProcessNameSnapshot, ProcessState,
};
use kernel_core::sched_policy::{self, EevdfRunqueueState, SchedCandidate, SchedClass};
use kernel_core::steal_hint::{self, ScanOutcome};
use lazy_static::lazy_static;
use mm::{AdmittedMap, HeapClass, PreparedAdmittedMapCapacity, RetiredAdmittedMapCapacity};
use spin::{Mutex, Once};
use x86_64::instructions::interrupts;

// Cpuset: Import cpuset module for effective CPU mask computation
use crate::cpuset::{self, CpusetId};

// 导入arch模块的上下文切换功能
use arch::ipi::{send_ipi, IpiType};
use arch::Context as ArchContext;
use arch::{assert_kernel_context, stage_pending_tls_bases, switch_context, switch_to_user};
use arch::{default_kernel_stack_top, set_kernel_stack};

// Observability: Per-CPU counter integration
use trace::counters::{increment_counter, TraceCounter};
// Observability: Watchdog heartbeat for hung-task detection
use trace::watchdog::{cpu_heartbeat, try_heartbeat, WatchdogHandle};

/// Security owns the mitigation implementation; the scheduler
/// owns the switch point. Root wiring bridges them without a crate cycle.
///
/// The `u8` bitmask matches `security::spectre::SWITCH_FLAG_*`:
/// - bit 0: address space changed (`old_space != next_space`)
/// - bit 1: cross-security-domain switch (different euid/egid or unknown outgoing task)
/// - bit 2: outgoing or incoming task has `SPEC_FLAG_IB` (seccomp/pledge/prctl)
/// - bit 3: incoming task requires `SPEC_CTRL_SSBD`
/// - bit 4: incoming task requires `SPEC_CTRL_STIBP`
const SWITCH_FLAG_ADDR_SPACE_CHANGED: u8 = 1 << 0;
const SWITCH_FLAG_CROSS_DOMAIN: u8 = 1 << 1;
const SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB: u8 = 1 << 2;
const SWITCH_FLAG_NEXT_SSBD: u8 = 1 << 3;
const SWITCH_FLAG_NEXT_STIBP: u8 = 1 << 4;

static SECURITY_SWITCH_HOOK: Once<fn(u8)> = Once::new();

pub fn register_security_switch_hook(callback: fn(u8)) {
    SECURITY_SWITCH_HOOK.call_once(|| callback);
}

/// 调度器调试输出开关
///
/// 设置为 true 启用详细调度日志，设置为 false 禁用
/// 在生产环境或使用 shell 时应设置为 false
const SCHED_DEBUG: bool = false;

/// Work-stealing and load balancing tunables
///
/// LOAD_BALANCE_INTERVAL_TICKS: How often (in timer ticks) to run the load balancer.
/// LOAD_IMBALANCE_THRESHOLD: Minimum difference in queue lengths before migrating.
const LOAD_BALANCE_INTERVAL_TICKS: u64 = steal_hint::FULL_PASS_PERIOD_TICKS;
const LOAD_IMBALANCE_THRESHOLD: usize = 1;

/// Cgroup: Timer tick duration in nanoseconds
///
/// Assumes 1ms tick interval (PIT/APIC timer). Used for cgroup CPU accounting.
const TICK_NS: u64 = 1_000_000;

/// Hard cap on PCB observations per selection window. The priority prefix
/// and rotating window each have this bound, and explicit wake hints are
/// separately capped by WAKE_HINT_SLOTS. Timer-return scheduling runs with
/// IF=0, so oversized scans must resume across scheduling entries.
const SELECT_VISIT_BUDGET: usize = 16;

/// C3 (#90): bounded selection windows a thief runs in one hold of a source
/// queue's lock, worth `STEAL_VISITS_PER_HOLD` visits. A hold may need one
/// window more, because a window ends early where the cursor's cycle began,
/// but never more visits. A longer queue never gives a conclusive scan: it is
/// examined on every pass.
const STEAL_WINDOWS_PER_HOLD: usize = 3;
const STEAL_VISITS_PER_HOLD: usize = STEAL_WINDOWS_PER_HOLD * SELECT_VISIT_BUDGET;

/// 调度器调试输出宏
macro_rules! sched_debug {
    ($($arg:tt)*) => {
        if SCHED_DEBUG {
            kprintln!($($arg)*);
        }
    };
}

// 类型别名以保持兼容性
pub type Pid = ProcessId;
pub type ProcessControlBlock = ProcessArc;

/// 优先级分桶的就绪队列类型
///
/// 结构: Priority -> (Pid -> ProcessControlBlock)
/// - 按优先级从低到高排序（优先级数值越小越优先）
/// - 同优先级内按 PID 先入先出
/// One lexicographically ordered `(priority, pid)` map preserves priority/PID
/// traversal without embedding 256 heap-owning map headers in every per-CPU
/// slot. The old representation forced CpuLocal to infallibly allocate at
/// least 512 KiB of uncharged empty headers across MAX_CPUS before one task was
/// queued. Runtime backing remains fallibly admitted and detached-prepared.
/// Runqueue membership lanes inside [`PriorityQueues`].
///
/// Keeping runnable entries in `LANE_RUNNABLE` (prefix of the sorted map)
/// separates active dispatch/steal candidates from parked timed/throttled
/// (`LANE_TIMED`) and blocked/stopped/provisioning/zombie (`LANE_BLOCKED`)
/// residents with zero heap allocation on any state transition.
const LANE_RUNNABLE: u8 = 0;
const LANE_TIMED: u8 = 1;
const LANE_BLOCKED: u8 = 2;

type QueueEntryKey = (u8, Priority, Pid);
type ReadyMapKey = (Priority, Pid);
type PreparedReadyBacking<T> = PreparedAdmittedMapCapacity<QueueEntryKey, T>;
type RetiredReadyBacking<T> = RetiredAdmittedMapCapacity<QueueEntryKey, T>;

#[derive(Clone, Copy)]
struct PriorityBucketRef<'a, T> {
    entries: &'a AdmittedMap<QueueEntryKey, T>,
    lane: u8,
    priority: Priority,
}

impl<'a, T> PriorityBucketRef<'a, T> {
    fn get(self, pid: &Pid) -> Option<&'a T> {
        self.entries.get(&(self.lane, self.priority, *pid))
    }

    fn contains_key(self, pid: &Pid) -> bool {
        self.entries
            .get(&(self.lane, self.priority, *pid))
            .is_some()
    }

    fn iter(self) -> impl DoubleEndedIterator<Item = (&'a Pid, &'a T)> + 'a {
        self.entries
            .range((self.lane, self.priority, 0)..=(self.lane, self.priority, Pid::MAX))
            .map(|(key, value)| (&key.2, value))
    }

    fn range(
        self,
        bounds: (Bound<Pid>, Bound<Pid>),
    ) -> impl DoubleEndedIterator<Item = (&'a Pid, &'a T)> + 'a {
        let lower = match bounds.0 {
            Included(pid) => Included((self.lane, self.priority, pid)),
            Excluded(pid) => Excluded((self.lane, self.priority, pid)),
            Unbounded => Included((self.lane, self.priority, 0)),
        };
        let upper = match bounds.1 {
            Included(pid) => Included((self.lane, self.priority, pid)),
            Excluded(pid) => Excluded((self.lane, self.priority, pid)),
            Unbounded => Included((self.lane, self.priority, Pid::MAX)),
        };
        self.entries
            .range((lower, upper))
            .map(|(key, value)| (&key.2, value))
    }

    fn len(self) -> usize {
        self.iter().count()
    }

    fn is_empty(self) -> bool {
        self.iter().next().is_none()
    }

    /// Capacity belongs to the compact aggregate map, not one priority view.
    fn capacity(self) -> usize {
        self.entries.capacity()
    }
}

struct PriorityBucketMut<'a, T> {
    entries: &'a mut AdmittedMap<QueueEntryKey, T>,
    mutation_seq: &'a mut u64,
    priority_mutation_seq: &'a mut u64,
    runnable_count: &'a mut usize,
    timed_count: &'a mut usize,
    lane: u8,
    priority: Priority,
}

impl<T> PriorityBucketMut<'_, T> {
    #[inline]
    fn bump_mutation_seqs(&mut self) {
        *self.mutation_seq = self.mutation_seq.wrapping_add(1);
        if self.lane == LANE_RUNNABLE && self.priority < 100 {
            *self.priority_mutation_seq = self.priority_mutation_seq.wrapping_add(1);
        }
    }

    #[inline]
    fn on_inserted(&mut self) {
        match self.lane {
            LANE_RUNNABLE => *self.runnable_count += 1,
            LANE_TIMED => *self.timed_count += 1,
            _ => {}
        }
    }

    #[inline]
    fn on_removed(&mut self) {
        match self.lane {
            LANE_RUNNABLE => *self.runnable_count = self.runnable_count.saturating_sub(1),
            LANE_TIMED => *self.timed_count = self.timed_count.saturating_sub(1),
            _ => {}
        }
    }

    fn try_insert(&mut self, pid: Pid, value: T) -> Result<Option<T>, mm::AdmittedAllocError> {
        let res = self
            .entries
            .try_insert((self.lane, self.priority, pid), value)?;
        if res.is_none() {
            self.on_inserted();
        }
        steal_hint::hint().set_pid_priority(pid, self.priority < 100);
        self.bump_mutation_seqs();
        Ok(res)
    }

    fn insert_unique_reserved(&mut self, pid: Pid, value: T) -> Result<(), (Pid, T)> {
        self.entries
            .insert_unique_reserved((self.lane, self.priority, pid), value)
            .map_err(|((_lane, _priority, pid), value)| (pid, value))?;
        self.on_inserted();
        steal_hint::hint().set_pid_priority(pid, self.priority < 100);
        self.bump_mutation_seqs();
        Ok(())
    }

    fn remove_retaining_capacity(&mut self, pid: &Pid) -> Option<T> {
        let removed = self
            .entries
            .remove_retaining_capacity(&(self.lane, self.priority, *pid));
        if removed.is_some() {
            self.on_removed();
            self.bump_mutation_seqs();
        }
        removed
    }

    fn install_prepared_deferred(
        &mut self,
        prepared: PreparedReadyBacking<T>,
    ) -> Result<RetiredReadyBacking<T>, mm::AdmittedAllocError> {
        self.entries.install_prepared_deferred(prepared)
    }
}

struct PriorityQueues<T> {
    entries: AdmittedMap<QueueEntryKey, T>,
    /// Capacity slots held exclusively for remove-then-publish rollback.
    /// The compact aggregate map allows any retained slot to restore any
    /// lane/priority/PID key, so one count is both sufficient and exact.
    /// Ordinary enqueue/removal paths preserve this count until migration
    /// either restores the source membership or commits its removal.
    rollback_slots: usize,
    /// Monotonic mutation counter bumped on every membership or lane change
    /// so process-context batch scans (`query_task_rq_fair_load`) can
    /// revalidate queue coherence after dropping the queue lock (A5-MINOR-05 / B5-M03).
    mutation_seq: u64,
    /// Monotonic counter bumped only when `LANE_RUNNABLE` EDF/RT buckets
    /// (`priority < 100`) change, so Fair/Idle unparking cannot starve a
    /// multi-window priority prefix scan.
    priority_mutation_seq: u64,
    /// Exact count of active runnable entries (`LANE_RUNNABLE`, i.e. `nr_running`).
    runnable_count: usize,
    /// Exact count of parked sleeping/throttled entries (`LANE_TIMED`).
    timed_count: usize,
}

impl<T> PriorityQueues<T> {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::Scheduler),
            rollback_slots: 0,
            mutation_seq: 0,
            priority_mutation_seq: 0,
            runnable_count: 0,
            timed_count: 0,
        }
    }

    #[inline]
    fn bucket_in_lane(&self, lane: u8, priority: Priority) -> PriorityBucketRef<'_, T> {
        PriorityBucketRef {
            entries: &self.entries,
            lane,
            priority,
        }
    }

    #[inline]
    fn bucket_mut_in_lane(&mut self, lane: u8, priority: Priority) -> PriorityBucketMut<'_, T> {
        PriorityBucketMut {
            entries: &mut self.entries,
            mutation_seq: &mut self.mutation_seq,
            priority_mutation_seq: &mut self.priority_mutation_seq,
            runnable_count: &mut self.runnable_count,
            timed_count: &mut self.timed_count,
            lane,
            priority,
        }
    }

    #[inline]
    fn bucket(&self, priority: Priority) -> PriorityBucketRef<'_, T> {
        self.bucket_in_lane(LANE_RUNNABLE, priority)
    }

    #[inline]
    fn bucket_mut(&mut self, priority: Priority) -> PriorityBucketMut<'_, T> {
        self.bucket_mut_in_lane(LANE_RUNNABLE, priority)
    }

    /// Iterate only non-empty priority buckets in `lane` in ascending priority order.
    #[inline]
    fn iter_lane(&self, lane: u8) -> impl Iterator<Item = (Priority, PriorityBucketRef<'_, T>)> {
        let mut next_priority: Option<Priority> = Some(0);
        core::iter::from_fn(move || {
            let start = next_priority?;
            let (&(entry_lane, priority, _), _) = self
                .entries
                .range((lane, start, 0)..=(lane, Priority::MAX, Pid::MAX))
                .next()?;
            debug_assert_eq!(entry_lane, lane);
            next_priority = priority.checked_add(1);
            Some((priority, self.bucket_in_lane(lane, priority)))
        })
    }

    /// Iterate only non-empty priority buckets in `LANE_RUNNABLE` (#109 / #460).
    #[inline]
    fn iter(&self) -> impl Iterator<Item = (Priority, PriorityBucketRef<'_, T>)> {
        self.iter_lane(LANE_RUNNABLE)
    }

    /// Iterate all non-empty `(lane, priority, bucket)` tuples across every lane
    /// (for reap, cancellation, priority re-bucketing, and recycled-PID checks).
    #[inline]
    fn iter_all_lanes(&self) -> impl Iterator<Item = (u8, Priority, PriorityBucketRef<'_, T>)> {
        let mut next_key: Option<(u8, Priority)> = Some((LANE_RUNNABLE, 0));
        core::iter::from_fn(move || {
            let (lane, start_prio) = next_key?;
            let (&(found_lane, found_prio, _), _) =
                self.entries.range((lane, start_prio, 0)..).next()?;
            next_key = match found_prio.checked_add(1) {
                Some(p) => Some((found_lane, p)),
                None => found_lane.checked_add(1).map(|l| (l, 0)),
            };
            Some((
                found_lane,
                found_prio,
                self.bucket_in_lane(found_lane, found_prio),
            ))
        })
    }

    #[inline]
    fn values(&self) -> impl Iterator<Item = PriorityBucketRef<'_, T>> {
        self.iter().map(|(_, bucket)| bucket)
    }

    #[inline]
    fn protected_slots(&self, _priority: Priority) -> usize {
        self.rollback_slots
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[inline]
    fn runnable_len(&self) -> usize {
        self.runnable_count
    }

    #[inline]
    fn timed_len(&self) -> usize {
        self.timed_count
    }

    #[inline]
    fn blocked_len(&self) -> usize {
        self.entries
            .len()
            .saturating_sub(self.runnable_count.saturating_add(self.timed_count))
    }

    #[inline]
    fn parked_len(&self) -> usize {
        self.entries.len().saturating_sub(self.runnable_count)
    }

    #[inline]
    fn contains_key_any_lane(&self, priority: Priority, pid: Pid) -> bool {
        self.entries.contains_key(&(LANE_RUNNABLE, priority, pid))
            || self.entries.contains_key(&(LANE_TIMED, priority, pid))
            || self.entries.contains_key(&(LANE_BLOCKED, priority, pid))
    }

    #[inline]
    fn contains_pid_any_lane(&self, pid: Pid) -> bool {
        self.iter_all_lanes()
            .any(|(lane, prio, _)| self.entries.contains_key(&(lane, prio, pid)))
    }

    #[inline]
    fn get_runnable_by_pid(&self, pid: Pid) -> Option<&T> {
        for (_, bucket) in self.iter_lane(LANE_RUNNABLE) {
            if let Some(val) = bucket.get(&pid) {
                return Some(val);
            }
        }
        None
    }

    /// Move an existing entry `(from_lane, priority, pid)` to `to_lane` in
    /// place with zero heap allocation (total length and backing capacity stay
    /// identical).
    fn move_lane(&mut self, from_lane: u8, to_lane: u8, priority: Priority, pid: Pid) -> bool {
        if from_lane == to_lane {
            return false;
        }
        if self.entries.contains_key(&(to_lane, priority, pid)) {
            return false;
        }
        let Some(value) = self
            .bucket_mut_in_lane(from_lane, priority)
            .remove_retaining_capacity(&pid)
        else {
            return false;
        };
        if let Err((_pid, returned)) = self
            .bucket_mut_in_lane(to_lane, priority)
            .insert_unique_reserved(pid, value)
        {
            let _ = self
                .bucket_mut_in_lane(from_lane, priority)
                .insert_unique_reserved(pid, returned);
            return false;
        }
        true
    }

    /// Move every parked entry for `pid` (in `LANE_TIMED` or `LANE_BLOCKED`)
    /// back into `LANE_RUNNABLE` with zero allocation. Returns the number of
    /// entries moved.
    fn unpark_pid(&mut self, pid: Pid) -> usize {
        if self.parked_len() == 0 {
            return 0;
        }
        let mut to_move = [(0u8, 0u8); 4];
        let mut count = 0usize;
        for lane in [LANE_TIMED, LANE_BLOCKED] {
            for (prio, bucket) in self.iter_lane(lane) {
                if bucket.contains_key(&pid) && count < to_move.len() {
                    to_move[count] = (lane, prio);
                    count += 1;
                }
            }
        }
        let mut moved = 0usize;
        for &(lane, prio) in &to_move[..count] {
            if self.move_lane(lane, LANE_RUNNABLE, prio, pid) {
                moved += 1;
            }
        }
        moved
    }

    /// Remove one membership from `lane` without destroying either its value or
    /// an empty allocator backing while the ready-queue lock is held.
    #[must_use = "removed values and retired backing must leave the ready-queue lock"]
    fn remove_ordinary_in_lane(
        &mut self,
        lane: u8,
        priority: Priority,
        pid: &Pid,
    ) -> (Option<T>, Option<RetiredReadyBacking<T>>) {
        let protected = self.rollback_slots != 0;
        let removed = self
            .bucket_mut_in_lane(lane, priority)
            .remove_retaining_capacity(pid);
        let retired = if removed.is_some() && !protected {
            self.entries.take_empty_capacity()
        } else {
            None
        };
        (removed, retired)
    }

    /// Remove one membership without destroying either its value or an empty
    /// allocator backing while the ready-queue lock is held. The caller owns
    /// both returned values and must drop them after releasing the lock.
    #[must_use = "removed values and retired backing must leave the ready-queue lock"]
    fn remove_ordinary(
        &mut self,
        priority: Priority,
        pid: &Pid,
    ) -> (Option<T>, Option<RetiredReadyBacking<T>>) {
        self.remove_ordinary_in_lane(LANE_RUNNABLE, priority, pid)
    }

    fn remove_for_migration_in_lane(
        &mut self,
        lane: u8,
        priority: Priority,
        pid: &Pid,
    ) -> Option<T> {
        let removed = self
            .bucket_mut_in_lane(lane, priority)
            .remove_retaining_capacity(pid)?;
        self.rollback_slots = self
            .rollback_slots
            .checked_add(1)
            .expect("scheduler rollback-slot count overflow");
        Some(removed)
    }

    fn remove_for_migration(&mut self, priority: Priority, pid: &Pid) -> Option<T> {
        self.remove_for_migration_in_lane(LANE_RUNNABLE, priority, pid)
    }

    fn restore_migration_in_lane(
        &mut self,
        lane: u8,
        priority: Priority,
        pid: Pid,
        value: T,
    ) -> Result<(), (Pid, T)> {
        assert!(
            self.rollback_slots != 0,
            "scheduler migration restore without protected source slot"
        );
        self.bucket_mut_in_lane(lane, priority)
            .insert_unique_reserved(pid, value)?;
        self.rollback_slots -= 1;
        Ok(())
    }

    fn restore_migration(
        &mut self,
        priority: Priority,
        pid: Pid,
        value: T,
    ) -> Result<(), (Pid, T)> {
        self.restore_migration_in_lane(LANE_RUNNABLE, priority, pid, value)
    }

    /// Commit a remove-then-publish transaction without physically retiring an
    /// empty source backing under the source queue lock.
    #[must_use = "retired scheduler backing must be dropped outside the source lock"]
    fn commit_migration_removal(&mut self, priority: Priority) -> Option<RetiredReadyBacking<T>> {
        let _ = priority;
        assert!(
            self.rollback_slots != 0,
            "scheduler migration commit without protected source slot"
        );
        self.rollback_slots -= 1;
        if self.rollback_slots == 0 {
            self.entries.take_empty_capacity()
        } else {
            None
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

type ReadyQueues = PriorityQueues<ProcessControlBlock>;

const _: () = assert!(
    core::mem::size_of::<Mutex<ReadyQueues>>() * cpu_local::MAX_CPUS
        + 2 * core::mem::size_of::<usize>()
        <= mm::NORMAL_UNADMITTED_RESERVE_BYTES / 8
);

const READY_INSERT_RETRY_LIMIT: usize = 4;

/// Per-CPU assembly save/restore storage. Neither switch pointer can refer
/// into a PCB: once its guard drops, another CPU can borrow the entire
/// Process mutably, even while `on_cpu` still prevents a second dispatch.
///
/// Safety: Each CPU only mutates its own slot in reschedule_now() with
/// interrupts disabled, so cross-CPU aliasing cannot occur.
///
/// Note: Uses kernel_core::process::Context which is ABI-compatible with
/// arch::Context (same #[repr(C, align(64))] layout). Cast to ArchContext
/// pointer when passing to context switch functions.
#[repr(C, align(64))]
struct ContextShadow {
    buf: UnsafeCell<process::Context>,
}

unsafe impl Send for ContextShadow {}
unsafe impl Sync for ContextShadow {}

impl ContextShadow {
    const fn new() -> Self {
        Self {
            buf: UnsafeCell::new(process::Context::new_zeroed()),
        }
    }

    /// Copy the context register header (`0..offset_of!(Context, fx)`, 192 B)
    /// into the shadow buffer and return a stable pointer.
    ///
    /// Neither `switch_context` nor `switch_to_user` reads `ctx.fx` (both arm
    /// `CR0.TS = 1` for lazy `#NM` restore from `pcb.context.fx`), so skipping
    /// the 832-byte `fx` payload saves 13 cache lines of copy per switch.
    ///
    /// Must be called with interrupts disabled to prevent preemption.
    #[inline]
    fn store(&self, ctx: &process::Context) -> *const ArchContext {
        // Safety: We have exclusive access (per-CPU, interrupts disabled)
        // process::Context and arch::Context have identical ABI layout.
        const HEADER_BYTES: usize = core::mem::offset_of!(process::Context, fx);
        unsafe {
            core::ptr::copy_nonoverlapping(
                ctx as *const process::Context as *const u8,
                self.buf.get() as *mut u8,
                HEADER_BYTES,
            );
            self.buf.get() as *const ArchContext
        }
    }

    /// Commit the assembly save under the outgoing PCB lock. Both save
    /// halves write every register through SS. Lazy FPU save already updated
    /// the PCB in place and must never be overwritten by the shadow.
    #[inline]
    fn commit_registers(&self, dst: &mut process::Context) {
        const REG_BYTES: usize =
            core::mem::offset_of!(process::Context, ss) + core::mem::size_of::<u64>();
        // SAFETY: this CPU owns its outgoing slot with IF clear. The switch
        // has completed and a failed finish_pending_prev prevents another
        // switch from reusing the slot. The locked PCB is disjoint storage.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.buf.get().cast::<u8>(),
                core::ptr::from_mut(dst).cast::<u8>(),
                REG_BYTES,
            );
        }
    }

    /// Stage a Ring-3 register frame (`rax..r15`, `rsp`, `rip`, `rflags`) into
    /// this CPU's shadow buffer and return a stable pointer for `switch_to_user`.
    ///
    /// Must be called with interrupts disabled.
    #[inline]
    fn store_user_frame(
        &self,
        frame: &kernel_core::syscall::SyscallFrame,
        rip: u64,
        rflags: u64,
    ) -> *const ArchContext {
        unsafe {
            let dst = &mut *self.buf.get();
            dst.rax = frame.rax;
            dst.rbx = frame.rbx;
            dst.rcx = frame.rcx;
            dst.rdx = frame.rdx;
            dst.rsi = frame.rsi;
            dst.rdi = frame.rdi;
            dst.rbp = frame.rbp;
            dst.rsp = frame.rsp;
            dst.r8 = frame.r8;
            dst.r9 = frame.r9;
            dst.r10 = frame.r10;
            dst.r11 = frame.r11;
            dst.r12 = frame.r12;
            dst.r13 = frame.r13;
            dst.r14 = frame.r14;
            dst.r15 = frame.r15;
            dst.rip = rip;
            dst.rflags = rflags;
            dst.cs = arch::USER_CODE_SELECTOR;
            dst.ss = arch::USER_DATA_SELECTOR;
            self.buf.get() as *const ArchContext
        }
    }
}

/// Per-CPU 64B-aligned scratch space in static `.bss` for staging the next
/// task's Context before the PCB lock is released. Avoids heap allocation and
/// `CpuLocal` indirection on every context switch.
static NEXT_CONTEXT_SHADOW: [ContextShadow; cpu_local::MAX_CPUS] =
    [const { ContextShadow::new() }; cpu_local::MAX_CPUS];

#[inline]
fn next_context_shadow() -> &'static ContextShadow {
    let cpu = current_cpu_id();
    &NEXT_CONTEXT_SHADOW[cpu.min(cpu_local::MAX_CPUS - 1)]
}

/// Keep the outgoing save separate from the incoming restore, including
/// while a contended switch tail waits for the outgoing PCB. No PCB grows.
static PREV_CONTEXT_SHADOW: [ContextShadow; cpu_local::MAX_CPUS] =
    [const { ContextShadow::new() }; cpu_local::MAX_CPUS];

#[inline]
fn prev_context_shadow() -> &'static ContextShadow {
    let cpu = current_cpu_id();
    &PREV_CONTEXT_SHADOW[cpu.min(cpu_local::MAX_CPUS - 1)]
}

// Static assert: ensure process::Context and arch::Context have identical size/align
// This guards against future drift between the two types which would cause UB.
const _: () = {
    use core::mem::{align_of, size_of};
    assert!(size_of::<process::Context>() == size_of::<ArchContext>());
    assert!(align_of::<process::Context>() == align_of::<ArchContext>());
    // Both naked assembly save halves end with the 8-byte store at 0x98.
    assert!(core::mem::offset_of!(process::Context, ss) == 0x98);
    assert!(core::mem::offset_of!(process::Context, ss) == core::mem::offset_of!(ArchContext, ss));
    assert!(core::mem::offset_of!(process::Context, fx) == core::mem::offset_of!(ArchContext, fx));
};

/// Per-CPU no-process context parked while this CPU runs tasks. Its original
/// AP idle/BSP shell stack lasts for the CPU's lifetime and can receive a
/// terminal task even when no other task is runnable on this CPU.
#[repr(C, align(64))]
struct BootstrapContext {
    buf: UnsafeCell<ArchContext>,
    metadata: UnsafeCell<BootstrapMetadata>,
}

#[derive(Clone, Copy, Default)]
struct BootstrapMetadata {
    saved: bool,
    kernel_stack_top: u64,
    fs_base: u64,
    gs_base: u64,
}

#[derive(Clone, Copy)]
struct BootstrapTarget {
    context: *const ArchContext,
    kernel_stack_top: u64,
    fs_base: u64,
    gs_base: u64,
    cs: u64,
}

unsafe impl Send for BootstrapContext {}
unsafe impl Sync for BootstrapContext {}

impl BootstrapContext {
    const fn new() -> Self {
        Self {
            buf: UnsafeCell::new(ArchContext::new()),
            metadata: UnsafeCell::new(BootstrapMetadata {
                saved: false,
                kernel_stack_top: 0,
                fs_base: 0,
                gs_base: 0,
            }),
        }
    }

    /// Capture before the incoming task overwrites TSS/TLS. The caller owns this
    /// CPU with IF clear through the following assembly save. No task can ask
    /// to restore this slot before that save has completed.
    #[inline]
    fn prepare_save(&self, kernel_stack_top: u64, fs_base: u64, gs_base: u64) -> *mut ArchContext {
        // SAFETY: only this CPU accesses its slot, with interrupts disabled.
        unsafe {
            *self.metadata.get() = BootstrapMetadata {
                saved: true,
                kernel_stack_top,
                fs_base,
                gs_base,
            };
        }
        self.buf.get()
    }

    /// Read a parked context with IF clear. It remains immutable until this
    /// CPU resumes it and later dispatches another task from current_pid=None.
    fn target(&self) -> Option<BootstrapTarget> {
        // SAFETY: per-CPU ownership excludes concurrent access; the preceding
        // departure saved the context before any task could run on this CPU.
        let (context, metadata) = unsafe { (&*self.buf.get(), *self.metadata.get()) };
        if !metadata.saved
            || metadata.kernel_stack_top == 0
            || context.rip >> 47 != 0x1ffff
            || context.rsp == 0
            || context.cs & 3 != 0
            || context.ss & 3 != 0
            || context.rflags & (1 << 9) != 0
        {
            return None;
        }
        Some(BootstrapTarget {
            context: self.buf.get().cast_const(),
            kernel_stack_top: metadata.kernel_stack_top,
            fs_base: metadata.fs_base,
            gs_base: metadata.gs_base,
            cs: context.cs,
        })
    }
}

/// Per-CPU 64B-aligned parked idle/bootstrap context in static `.bss`.
static BOOTSTRAP_CONTEXT: [BootstrapContext; cpu_local::MAX_CPUS] =
    [const { BootstrapContext::new() }; cpu_local::MAX_CPUS];

#[inline]
fn bootstrap_context() -> &'static BootstrapContext {
    let cpu = current_cpu_id();
    &BOOTSTRAP_CONTEXT[cpu.min(cpu_local::MAX_CPUS - 1)]
}

/// Per-CPU current process tracking.
///
/// Each CPU tracks its own current process. This prevents races where
/// multiple CPUs could believe they own the same process.
static CURRENT_PROCESS: CpuLocal<Mutex<Option<Pid>>> = CpuLocal::new(|| Mutex::new(None));

/// per-CPU "previous task whose outgoing context save just completed but
/// whose `on_cpu` gate has not yet been cleared" — the Linux `finish_task_switch` model.
/// Identified by (pid, generation), NOT a raw pointer: a self-exiting/killed outgoing
/// task can become `Zombie` and be REAPED (its PCB freed) before the next
/// `reschedule_now`, so a raw `*const Process::on_cpu` would dangle (UAF). Resolving via
/// `get_process(pid)` returns `None` for a reaped task (no UAF), and the generation guard
/// rejects a recycled pid (so a NEW task that reused the pid and is genuinely running is
/// never wrongly un-gated → no double-run). STAGED right before the actual
/// `switch_to_user`/`switch_context`; CLEARED at the TOP of the next `reschedule_now` on
/// this CPU (by which point the previous switch has fully completed). pid 0 = empty.
struct PrevOnCpu {
    pid: AtomicU64,
    generation: AtomicU64,
}
static PENDING_PREV_ON_CPU: CpuLocal<PrevOnCpu> = CpuLocal::new(|| PrevOnCpu {
    pid: AtomicU64::new(0),
    generation: AtomicU64::new(0),
});

/// Outcome of a nonblocking effective-affinity lookup (`cpuset ∩ task affinity`).
/// Distinguishes transient lock contention (must retry) from a genuinely empty
/// effective cpuset (no online target exists; never spin or force idle handoffs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EffectiveMaskLookup {
    Allowed(u64),
    Empty,
    Contended,
}

/// fail-closed, nonblocking affinity lookup for IRQ return.
///
/// Uses lock-free `ROOT_CPUSET_MASK` / `CPUSET_FAST_MASK_CACHE` via
/// `cpuset::try_cpuset_effective_mask` so scheduling candidates avoid taking
/// `CPUSET_REGISTRY.try_read()` on every pick/steal and never issue a second
/// registry lookup when intersecting with `task_affinity` yields zero.
#[inline]
fn try_effective_allowed_cpus_state_inner(proc: &process::Process) -> EffectiveMaskLookup {
    effective_mask_for(proc, proc.allowed_cpus)
}

#[inline]
fn effective_mask_for(proc: &Process, requested: u64) -> EffectiveMaskLookup {
    let online = cpuset::online_cpu_mask();
    let Some(cg_cpus) = kernel_core::cgroup::try_effective_cpuset_cpus(proc.cgroup_id, online)
    else {
        return EffectiveMaskLookup::Contended;
    };
    if cg_cpus == 0 {
        return EffectiveMaskLookup::Empty;
    }

    let cpuset_id = CpusetId(proc.cpuset_id);
    let Some(cpuset_mask) = cpuset::try_cpuset_effective_mask(cpuset_id) else {
        return EffectiveMaskLookup::Contended;
    };

    let affinity = if requested == 0 { online } else { requested };
    let effective = online & cpuset_mask & cg_cpus & affinity;
    if effective != 0 {
        return EffectiveMaskLookup::Allowed(effective);
    }

    // Explicitly pinned kthreads (`is_kthread && requested != 0`) must never
    // fall back to `cpuset_only` on an empty intersection, which would select or
    // migrate them onto a different CPU.
    if proc.is_kthread && requested != 0 {
        return EffectiveMaskLookup::Empty;
    }

    let cpuset_only = online & cpuset_mask & cg_cpus;
    if cpuset_only != 0 {
        EffectiveMaskLookup::Allowed(cpuset_only)
    } else {
        EffectiveMaskLookup::Empty
    }
}

/// Status readers need to distinguish an empty set from lock contention.
/// Use the same task, cpuset and cgroup decision as the scheduler's picks.
pub(crate) fn try_task_cpu_mask(task: &Process, affinity: u64) -> Option<u64> {
    match effective_mask_for(task, affinity) {
        EffectiveMaskLookup::Allowed(mask) => Some(mask),
        EffectiveMaskLookup::Empty => Some(0),
        EffectiveMaskLookup::Contended => None,
    }
}

/// Per-CPU pending state for outgoing Ready tasks whose effective CPU affinity
/// excludes this CPU.
///
/// `pending` is the authoritative level-triggered obligation (never lost on
/// consecutive switches or transient lock contention). `hint_pid`/`hint_gen`
/// provide an O(1) fast-path when a single disallowed task switched out; a
/// second switch before drain sets `overflow` so the drain scans the local
/// queue for every stranded disallowed resident and re-arms `pending` if any
/// contention or incomplete batch remains.
struct PendingAffinityPush {
    pending: AtomicBool,
    overflow: AtomicBool,
    hint_pid: AtomicU64,
    hint_gen: AtomicU64,
}

static PENDING_AFFINITY_MIGRATE: CpuLocal<PendingAffinityPush> =
    CpuLocal::new(|| PendingAffinityPush {
        pending: AtomicBool::new(false),
        overflow: AtomicBool::new(false),
        hint_pid: AtomicU64::new(0),
        hint_gen: AtomicU64::new(0),
    });

/// F11 diagnostic (stress builds only): once the guest console has been
/// silent for `STALL_TICKS`, print every online CPU's current task, published
/// generation and pending-previous slot, then the task table. Process context
/// with interrupts enabled; every read is an atomic load or a try-lock.
#[cfg(feature = "stall_dump")]
fn stall_dump_if_silent() {
    const STALL_TICKS: u64 = 10_000;
    static DUMPED: AtomicBool = AtomicBool::new(false);
    let last = process::LAST_CONSOLE_WRITE_TICK.load(Ordering::Relaxed);
    let now = kernel_core::get_ticks();
    if last == 0 || now.saturating_sub(last) < STALL_TICKS || DUMPED.swap(true, Ordering::AcqRel) {
        return;
    }
    klog_always!(
        "STALL-DUMP begin: console silent for {} ticks, dumping from cpu {}",
        now - last,
        current_cpu_id()
    );
    for cpu in Scheduler::online_cpu_ids() {
        let current = CURRENT_PROCESS
            .get_cpu(cpu)
            .and_then(|slot| slot.try_lock().map(|pid| *pid));
        let pending = PENDING_PREV_ON_CPU.get_cpu(cpu).map(|slot| {
            (
                slot.pid.load(Ordering::Acquire),
                slot.generation.load(Ordering::Relaxed),
            )
        });
        let need_resched = PER_CPU_DATA
            .get_cpu(cpu)
            .map(|data| data.need_resched.load(Ordering::Acquire));
        klog_always!(
            "STALL-DUMP cpu={} current={:?} current_gen={} pending_prev={:?} need_resched={:?}",
            cpu,
            current,
            CURRENT_GENERATION[cpu].load(Ordering::Acquire),
            pending,
            need_resched
        );
        match Scheduler::ready_queue_for_cpu(cpu).and_then(|queue| queue.try_lock()) {
            Some(queue) => {
                klog_always!("STALL-DUMP queue cpu={} len={}", cpu, queue.len());
                for (priority, pid) in queue
                    .values()
                    .flat_map(|bucket| {
                        let priority = bucket.priority;
                        bucket.iter().map(move |(pid, _)| (priority, *pid))
                    })
                    .take(16)
                {
                    klog_always!("STALL-DUMP queue cpu={} prio={} pid={}", cpu, priority, pid);
                }
            }
            None => klog_always!("STALL-DUMP queue cpu={} <locked>", cpu),
        }
    }
    process::dump_tasks_for_stall();
    klog_always!("STALL-DUMP end");
}

/// Record the outgoing (pid, generation) to be cleared at the next
/// `reschedule_now` on this CPU. Called (IRQs off) right before the actual switch.
/// `pid == 0` (the bootstrap path) stages nothing.
#[inline]
fn stage_prev_on_cpu(pid: u64, generation: u64) {
    PENDING_PREV_ON_CPU.with(|s| {
        // generation first, pid last (pid != 0 publishes a valid pair on this CPU; same-CPU
        // IRQs-off single-writer so ordering vs concurrent readers is moot, but keep it tidy).
        s.generation.store(generation, Ordering::Relaxed);
        s.pid.store(pid, Ordering::Release);
    });
    if pid != 0 {
        current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_PENDING_PREV);
    }
}

/// F4/F6: identities of a corrupted dispatch context, captured under the
/// scheduler locks and formatted only after they are released.
#[cfg(debug_assertions)]
struct SchedTrapEvent {
    pid: Pid,
    rip: u64,
    rsp: u64,
    rcx: u64,
    cs: u64,
    old_pid: Option<Pid>,
}

#[cfg(debug_assertions)]
impl SchedTrapEvent {
    #[cold]
    fn fire(self) -> ! {
        panic!(
            "SCHED-TRAP: pid {} kernel context rip={:#x} rsp={:#x} rcx={:#x} cs={:#x} old_pid={:?}",
            self.pid, self.rip, self.rsp, self.rcx, self.cs, self.old_pid
        );
    }
}

/// F6: compiled (release too) switch/resume sentinel. A resumed task
/// must find the per-CPU scheduler identity publishing its own pid and
/// generation on the CPU it is now running on; any mismatch means a context
/// was resumed under a stale or foreign identity (the fork-chimera family).
struct SwitchSentinel {
    pid: Pid,
    generation: u64,
    cpu: usize,
}

/// Last resume verified on each CPU: (pid, generation, departed_cpu).
#[repr(align(64))]
struct LastResumeSlot(AtomicU64, AtomicU64, AtomicU64);

impl LastResumeSlot {
    const fn new() -> Self {
        Self(AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0))
    }
}

static LAST_RESUME: [LastResumeSlot; cpu_local::max_cpus()] =
    [const { LastResumeSlot::new() }; cpu_local::max_cpus()];

impl SwitchSentinel {
    #[inline]
    fn departing(pid: Pid, generation: u64) -> Self {
        Self {
            pid,
            generation,
            cpu: current_cpu_id(),
        }
    }

    /// Runs with IF clear and no scheduler/PCB lock held, so the mismatch
    /// report may format directly.
    #[inline]
    fn verify_resumed(&self) {
        // The bootstrap/idle context (pid 0) carries no task identity.
        if self.pid == 0 {
            return;
        }
        let cpu = current_cpu_id();
        let current = process::current_pid().unwrap_or(0);
        let generation = CURRENT_GENERATION[cpu].load(Ordering::Acquire);
        if current != self.pid || generation != self.generation {
            Self::mismatch(
                self.pid,
                self.generation,
                self.cpu,
                cpu,
                current,
                generation,
            );
        }
        let slot = &LAST_RESUME[cpu];
        slot.0.store(self.pid as u64, Ordering::Relaxed);
        slot.1.store(self.generation, Ordering::Relaxed);
        slot.2.store(self.cpu as u64, Ordering::Relaxed);
    }

    #[cold]
    #[inline(never)]
    fn mismatch(pid: Pid, generation: u64, from: usize, on: usize, cur: Pid, cur_gen: u64) -> ! {
        panic!(
            "SWITCH-SENTINEL: resumed pid {} gen {} (departed cpu {}) on cpu {} but cpu publishes pid {} gen {}",
            pid, generation, from, on, cur, cur_gen
        );
    }
}

/// Republish the task's live per-CPU syscall-frame binding upon returning from
/// `execute_switch` on the resumed CPU (which may differ from the departing CPU
/// after migration). Runs with `IF=0` immediately after `SwitchSentinel::verify_resumed`
/// confirms this CPU's identity matches `resumed_pid`.
///
/// Only non-null bindings owned by `resumed_pid` are republished: kernel threads,
/// idle/bootstrap contexts (`resumed_pid == 0`), and tasks preempted in Ring 3 or
/// non-syscall Ring-0 handlers (`#PF`/IRQ) depart with `departing_fp == 0` and
/// remain unbound (`D1-ARC-ENTRY-STATE`).
#[inline]
fn restore_resumed_syscall_frame_binding(
    resumed_pid: Pid,
    departing_fp: u64,
    departing_owner: u64,
) {
    if resumed_pid != 0
        && kernel_core::syscall::is_valid_frame_binding(departing_fp, departing_owner, resumed_pid)
    {
        kernel_core::syscall::publish_syscall_frame_binding(departing_fp, departing_owner);
    }
}

/// Complete a reaper wake that could not become final until the exiting task's
/// context save published `on_cpu=false`.
fn wake_reaper_after_switch(parent_pid: Pid, child_pid: Pid, generation: u64) -> bool {
    let outcome =
        process::try_with_two_process_refs_irq(parent_pid, child_pid, |parent_opt, child_opt| {
            let Some(child) = child_opt else {
                return Ok(false);
            };
            if parent_pid == 0 || parent_pid == child_pid || parent_opt.is_none() {
                let Some(child) = child.try_lock() else {
                    return Err(());
                };
                if child.generation == generation {
                    // Revalidate parent identity under child's lock: if reparenting
                    // moved this child to a new adopter after the caller snapshotted
                    // `parent_pid`, keep `switch_reap_pending` set so `finish_pending_prev`
                    // retries and wakes the adopter instead of dropping the wake.
                    if child.ppid != parent_pid {
                        return Err(());
                    }
                    child.switch_reap_pending.store(false, Ordering::Release);
                }
                return Ok(false);
            }
            let parent = parent_opt.expect("parent_opt checked Some");
            // Use try locks for both origins: this is a cross-PCB handoff and must not
            // introduce a parent<->child lock-order cycle. The pending-prev slot retries.
            let Some(mut parent) = parent.try_lock() else {
                return Err(());
            };
            let Some(child) = child.try_lock() else {
                return Err(());
            };
            if child.generation != generation {
                return Ok(false);
            }
            if child.ppid != parent_pid {
                return Err(());
            }
            // Publish reappability while the parent's guard still prevents it from
            // running. A parent made Ready below can therefore never observe the old
            // on_cpu/reap-pending state and re-block without a matching wake.
            child.switch_reap_pending.store(false, Ordering::Release);
            let woke = parent.wake_for_child_exit(child_pid, kernel_core::get_ticks());
            Ok(woke)
        });
    let woke = match outcome {
        None | Some(Err(())) => return false,
        Some(Ok(woke)) => woke,
    };
    // C3 repair 3 (#90): kick the parent's CPU, not every CPU.
    if woke && kernel_core::wait_kick::kick_published().is_none() {
        Scheduler::kick_all_for_reschedule();
    }
    true
}

/// Clear the previously-switched-out task's `on_cpu` gate (Linux
/// `finish_task_switch`). Runs at the TOP of `reschedule_now` on the switching CPU, after
/// the previous switch has fully completed — so the outgoing task is now truly off-CPU
/// (its context durable, its kernel stack no longer aliased) and becomes claimable.
/// Runs in PROCESS context (IRQs off, no other lock held), so `get_process` (PROCESS_TABLE
/// lock) + the PCB lock are safe. Idempotent: a no-switch `reschedule_now` finds pid 0.
///
/// TRACKED RESIDUAL (R172-03, liveness-only — NOT a safety gap; Codex-converged
/// not-UNSAFE): this clear runs ONLY at a `reschedule_now` entry. It cannot run from the
/// timer IRQ because the pid+generation resolution needs PROCESS_TABLE/PCB locks (unsafe
/// in IRQ) and adding a lock to `on_clock_tick` would regress the M4-1 no-lock-in-IRQ
/// invariant. So a task switched out on a CPU that then runs a NEW task in an infinite
/// syscall-free ring-3 loop (which already monopolizes that CPU — there is no preemptive
/// reschedule for syscall-free loops in this kernel) stays `on_cpu`-gated and thus
/// un-stealable by OTHER CPUs until the switching CPU next re-enters process-context
/// scheduling. The double-run / torn-context / privesc classes are fully closed; this is
/// purely a cross-CPU load-balancing delay under a degenerate runaway workload. A prompt
/// IRQ-safe clear (a lifetime-pinned PCB handle + lock-free `on_cpu` store from the timer
/// IRQ, with the Arc drop deferred to process context) is the future full convergence.
struct PendingNextDebugRegs(UnsafeCell<Option<process::ActiveDebugRegs>>);
unsafe impl Sync for PendingNextDebugRegs {}

impl PendingNextDebugRegs {
    const fn new() -> Self {
        Self(UnsafeCell::new(None))
    }
}

/// Per-CPU staged hardware debug registers for the incoming task across
/// `switch_to_user` / `switch_context`. Populated in `execute_switch` (IF=0)
/// and consumed at the top of `finish_pending_prev` (IF=0) right after the
/// outgoing switch-out scrub completes.
static PENDING_NEXT_DEBUG_REGS: [PendingNextDebugRegs; cpu_local::MAX_CPUS] =
    [const { PendingNextDebugRegs::new() }; cpu_local::MAX_CPUS];

#[inline]
fn stage_next_debug_regs(regs: Option<process::ActiveDebugRegs>) {
    let cpu = current_cpu_id();
    if cpu < cpu_local::MAX_CPUS {
        // SAFETY: per-CPU slot, accessed strictly with IF=0.
        unsafe {
            *PENDING_NEXT_DEBUG_REGS[cpu].0.get() = regs;
        }
    }
}

#[inline]
fn apply_pending_next_debug_regs() {
    let cpu = current_cpu_id();
    if cpu < cpu_local::MAX_CPUS {
        // SAFETY: per-CPU slot, accessed strictly with IF=0.
        let pending = unsafe { (*PENDING_NEXT_DEBUG_REGS[cpu].0.get()).take() };
        if let Some(regs) = pending {
            arch::syscall::apply_user_debug_regs(Some(regs));
        }
    }
}

#[inline]
fn finish_pending_prev() -> bool {
    // Load the incoming task's hardware debug registers (if any) immediately
    // after switch-out DR scrubbing completed, even when switching from idle
    // (`pid == 0`) or when the outgoing PCB lock is temporarily contended.
    apply_pending_next_debug_regs();
    let (pid, generation) = PENDING_PREV_ON_CPU.with(|s| {
        (
            s.pid.load(Ordering::Acquire),
            s.generation.load(Ordering::Relaxed),
        )
    });
    if pid == 0 {
        return true;
    }
    let reaper = match process::try_with_process_ref_irq(pid as usize, |pcb| {
        let Some(mut proc) = pcb.try_lock() else {
            return Err(());
        };
        let mut reaper = None;
        // Generation guard: a reaped+recycled pid now names a DIFFERENT task; clearing its
        // on_cpu while it runs would re-open the double-run hole. Only clear if it is still
        // the same task instance whose save we just completed.
        if proc.generation == generation {
            if proc.state == ProcessState::Zombie && proc.teardown_done.load(Ordering::Acquire) {
                proc.switch_reap_pending.store(true, Ordering::Release);
                reaper = Some(proc.ppid);
            }
            if proc.on_cpu.load(Ordering::Acquire) {
                prev_context_shadow().commit_registers(&mut proc.context);
                proc.on_cpu.store(false, Ordering::Release);
            }
            // C3 (#90): a task that became Ready while it was still on this
            // CPU was not published then, because nobody could steal it.
            // Now another CPU can.
            if proc.state == ProcessState::Ready {
                process::note_publication(pid as Pid);
                // If this outgoing Ready task is disallowed on the local CPU
                // (e.g. after `sched_setaffinity`) and has an online allowed
                // target, record a level-triggered push obligation so process
                // context (or an IRQ-return idle handoff if the replacement
                // loops without syscalls) migrates it promptly without loss.
                if !proc.is_sched_stopped() {
                    let local_cpu = current_cpu_id();
                    let need_push = match try_effective_allowed_cpus_state_inner(&proc) {
                        EffectiveMaskLookup::Allowed(mask) => {
                            !Scheduler::cpu_allowed(local_cpu, mask)
                                && (mask & Scheduler::ready_online_cpu_mask()) != 0
                        }
                        // Contended cpuset lookup: conservatively request a
                        // process-context check so a disallowed task cannot strand.
                        EffectiveMaskLookup::Contended => true,
                        // Empty effective cpuset: no eligible target exists.
                        EffectiveMaskLookup::Empty => false,
                    };
                    if need_push {
                        PENDING_AFFINITY_MIGRATE.with(|slot| {
                            if slot.pending.load(Ordering::Acquire) {
                                slot.overflow.store(true, Ordering::SeqCst);
                            } else {
                                slot.hint_gen.store(generation, Ordering::Release);
                                slot.hint_pid.store(pid, Ordering::Release);
                                if slot.pending.swap(true, Ordering::SeqCst) {
                                    // Remote restore_to_source armed pending concurrently.
                                    slot.overflow.store(true, Ordering::SeqCst);
                                }
                            }
                        });
                        current_cpu()
                            .set_sched_pending_flag(cpu_local::SCHED_FLAG_AFFINITY_MIGRATE);
                    }
                }
            }
        }
        Ok(reaper)
    }) {
        None | Some(Some(Err(()))) => return false,
        Some(None) => None,
        Some(Some(Ok(reaper))) => reaper,
    };
    if let Some(parent_pid) = reaper {
        if !wake_reaper_after_switch(parent_pid, pid as Pid, generation) {
            return false;
        }
    }
    PENDING_PREV_ON_CPU.with(|s| {
        if s.pid.load(Ordering::Acquire) == pid {
            s.pid.store(0, Ordering::Release);
            current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_PENDING_PREV);
        }
    });
    // get_process == None => the outgoing task was already reaped; its on_cpu is gone with
    // its PCB, nothing to clear (and definitely no UAF).
    true
}

/// Post-switch tail invoked by `switch_to_user` after switching `RSP` onto the
/// incoming user task's private kernel stack (with IF=0 and kernel CR3/GS still
/// active). Immediately releases the outgoing task's `on_cpu` gate and wakes
/// any blocked parent/reaper instead of stalling until the new child's first
/// syscall or timer tick.
extern "C" fn finish_pending_prev_after_user_switch(
    new_ctx: *const ArchContext,
) -> *const ArchContext {
    if !finish_pending_prev() {
        current_cpu().set_need_resched();
    }
    new_ctx
}

/// Post-switch tail for a freshly spawned user task that has a pending initial
/// ptrace stop (`PTRACE_O_TRACEFORK`/`VFORK`/`CLONE` or `CLONE_PTRACE` auto-attach)
/// or was already marked `pending_kill` before its first Ring-3 entry.
///
/// Copies the initial user register header onto the child's own kernel stack
/// before enabling interrupts, delivers the initial ptrace stop (allowing full
/// `PTRACE_GETREGS`/`SETREGS`/`SINGLESTEP`/signal-injection handling), and
/// stages the final post-resume register header into the CURRENT CPU's shadow
/// buffer with interrupts disabled before returning to `switch_to_user`.
extern "C" fn finish_pending_prev_and_ptrace_first_stop(
    new_ctx: *const ArchContext,
) -> *const ArchContext {
    if !finish_pending_prev() {
        current_cpu().set_need_resched();
    }
    // SAFETY: IF=0 and `new_ctx` points to this CPU's `NEXT_CONTEXT_SHADOW`
    // containing the incoming user task's initial register header.
    let (mut frame, mut rip, mut rflags) = unsafe {
        let src = &*new_ctx;
        let f = kernel_core::syscall::SyscallFrame {
            r15: src.r15,
            r14: src.r14,
            r13: src.r13,
            r12: src.r12,
            rbp: src.rbp,
            rbx: src.rbx,
            r11: src.r11,
            r10: src.r10,
            r9: src.r9,
            r8: src.r8,
            rax: src.rax,
            rcx: src.rcx,
            rdx: src.rdx,
            rsi: src.rsi,
            rdi: src.rdi,
            rsp: src.rsp,
        };
        (f, src.rip, src.rflags)
    };
    interrupts::enable();
    kernel_core::syscall::handle_ptrace_first_user_entry_stop(&mut frame, &mut rip, &mut rflags);
    interrupts::disable();
    #[cfg(target_os = "none")]
    unsafe {
        use x86_64::registers::control::{Cr0, Cr0Flags};
        let mut cr0 = Cr0::read();
        if !cr0.contains(Cr0Flags::TASK_SWITCHED) {
            cr0.insert(Cr0Flags::TASK_SWITCHED);
            Cr0::write(cr0);
        }
    }
    next_context_shadow().store_user_frame(&frame, rip, rflags)
}

/// Per-CPU ready queues - each CPU has its own priority-bucketed queue.
///
/// Using CpuLocal splits the lock across CPUs, reducing cross-CPU contention and
/// enabling work stealing for load balancing.
pub static READY_QUEUE: CpuLocal<Mutex<ReadyQueues>> =
    CpuLocal::new(|| Mutex::new(ReadyQueues::new()));

/// Cache-line isolated per-CPU scheduler counters so high-frequency `fork()`,
/// `remove_process()`, context switches, and timer ticks never contend on a
/// global spinlock or bounce a shared cache line across cores.
#[repr(align(64))]
struct PerCpuSchedStats {
    total_switches: AtomicU64,
    total_ticks: AtomicU64,
    processes_created: AtomicU64,
    processes_terminated: AtomicU64,
}

impl PerCpuSchedStats {
    const fn new() -> Self {
        Self {
            total_switches: AtomicU64::new(0),
            total_ticks: AtomicU64::new(0),
            processes_created: AtomicU64::new(0),
            processes_terminated: AtomicU64::new(0),
        }
    }
}

static PER_CPU_SCHED_STATS: [PerCpuSchedStats; cpu_local::max_cpus()] =
    [const { PerCpuSchedStats::new() }; cpu_local::max_cpus()];

/// Emit the built-in `sched:sched_switch` tracepoint (`TP_SCHED_SWITCH`, ID 1)
/// with `[prev_pid, next_pid]` outside all scheduler/PCB locks when enabled.
#[inline]
fn emit_sched_switch_tracepoint(prev_pid: usize, next_pid: usize) {
    if trace::TP_SCHED_SWITCH.is_enabled() {
        emit_sched_switch_tracepoint_slow(prev_pid, next_pid);
    }
}

#[cold]
#[inline(never)]
fn emit_sched_switch_tracepoint_slow(prev_pid: usize, next_pid: usize) {
    let ts = kernel_core::time::monotonic_ns();
    let _ = trace::TP_SCHED_SWITCH.emit(ts, &[prev_pid as u64, next_pid as u64]);
}

fn record_sched_stat_switch(cpu_id: usize) {
    if let Some(slot) = PER_CPU_SCHED_STATS.get(cpu_id) {
        slot.total_switches.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_sched_stat_tick(cpu_id: usize) {
    if let Some(slot) = PER_CPU_SCHED_STATS.get(cpu_id) {
        slot.total_ticks.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_sched_stat_created() {
    if let Some(slot) = PER_CPU_SCHED_STATS.get(cpu_local::current_cpu_id()) {
        slot.processes_created.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_sched_stat_terminated() {
    if let Some(slot) = PER_CPU_SCHED_STATS.get(cpu_local::current_cpu_id()) {
        slot.processes_terminated.fetch_add(1, Ordering::Relaxed);
    }
}

fn snapshot_sched_stats() -> SchedulerStats {
    let mut snap = SchedulerStats::new();
    for slot in &PER_CPU_SCHED_STATS {
        snap.total_switches = snap
            .total_switches
            .saturating_add(slot.total_switches.load(Ordering::Relaxed));
        snap.total_ticks = snap
            .total_ticks
            .saturating_add(slot.total_ticks.load(Ordering::Relaxed));
        snap.processes_created = snap
            .processes_created
            .saturating_add(slot.processes_created.load(Ordering::Relaxed));
        snap.processes_terminated = snap
            .processes_terminated
            .saturating_add(slot.processes_terminated.load(Ordering::Relaxed));
    }
    snap
}

/// Load balancing tick counter (only driven on CPU0 to reduce contention)
static BALANCE_TICKER: AtomicU64 = AtomicU64::new(0);

/// Preserve ticks when PROCESS_TABLE or the current PCB is
/// contended. Each slot is owned by one CPU and accessed with IRQs disabled.
/// Cache-line-aligned atomic helpers to prevent cross-CPU false sharing on hot
/// per-CPU scheduler metadata arrays.
#[repr(align(64))]
struct CacheAlignedAtomicU64(AtomicU64);

impl CacheAlignedAtomicU64 {
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

impl core::ops::Deref for CacheAlignedAtomicU64 {
    type Target = AtomicU64;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[repr(align(64))]
struct CacheAlignedAtomicBool(AtomicBool);

impl CacheAlignedAtomicBool {
    const fn new(v: bool) -> Self {
        Self(AtomicBool::new(v))
    }
}

impl core::ops::Deref for CacheAlignedAtomicBool {
    type Target = AtomicBool;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// The generation is load-bearing: a raw PID can be reaped and reused before
/// the process-context drain runs. Tracks `(pid, generation, user_ticks, sys_ticks)`.
#[repr(align(64))]
struct TickDebt(UnsafeCell<(Pid, u64, u64, u64)>);
unsafe impl Send for TickDebt {}
unsafe impl Sync for TickDebt {}
impl TickDebt {
    const fn new() -> Self {
        Self(UnsafeCell::new((0, 0, 0, 0)))
    }
}
static TICK_DEBT: [TickDebt; cpu_local::max_cpus()] =
    [const { TickDebt::new() }; cpu_local::max_cpus()];
/// Lock-free mirror of whether `TICK_DEBT[cpu]` holds pending tick debt,
/// allowing `reschedule_now` to skip `cli`/`sti` on the 99% non-reschedule path.
static TICK_DEBT_PENDING: [CacheAlignedAtomicBool; cpu_local::max_cpus()] =
    [const { CacheAlignedAtomicBool::new(false) }; cpu_local::max_cpus()];
/// Lock-free cross-CPU mirror of `TICK_DEBT[cpu]` `(pid, generation, packed_samples)`
/// so remote pre-migration cgroup settlement can attribute pending Ring-0 kernel
/// tick samples to the originating cgroup before membership changes (B4-04 / C4-M4).
static TICK_DEBT_MIRROR_PID: [core::sync::atomic::AtomicUsize; cpu_local::max_cpus()] =
    [const { core::sync::atomic::AtomicUsize::new(0) }; cpu_local::max_cpus()];
static TICK_DEBT_MIRROR_GEN: [CacheAlignedAtomicU64; cpu_local::max_cpus()] =
    [const { CacheAlignedAtomicU64::new(0) }; cpu_local::max_cpus()];
static TICK_DEBT_MIRROR_SAMPLES: [CacheAlignedAtomicU64; cpu_local::max_cpus()] =
    [const { CacheAlignedAtomicU64::new(0) }; cpu_local::max_cpus()];

/// Validated per-CPU snapshot of queued runnable Fair/Idle load, serialized by
/// `READY_QUEUE[cpu]`.
///
/// Only marked `valid == true` after a complete, unskipped selection scan and
/// counts strictly QUEUED Fair/Idle peers (never `current_fair`, which may
/// block in-place without mutating `queue.mutation_seq`). On fallback
/// exhaustion, `query_task_rq_fair_load` accepts this snapshot ONLY when queue
/// mutation sequence, wake sequence, tick, RT throttle state, and target CPU
/// ownership all match — otherwise returning `None` (A7-MINOR-04 / B7-M02).
#[derive(Clone, Copy)]
struct PublishedFairLoadSnapshot {
    valid: bool,
    load: u64,
    mutation_seq: u64,
    wake_seq: u64,
    tick: u64,
    rt_throttled: bool,
}

impl PublishedFairLoadSnapshot {
    const fn invalid() -> Self {
        Self {
            valid: false,
            load: 0,
            mutation_seq: 0,
            wake_seq: 0,
            tick: 0,
            rt_throttled: false,
        }
    }
}

#[repr(align(64))]
struct PerCpuPublishedFairLoad(UnsafeCell<PublishedFairLoadSnapshot>);
// SAFETY: Every access to `RQ_PUBLISHED_FAIR_LOAD[cpu]` is serialized by holding `READY_QUEUE[cpu]`.
unsafe impl Sync for PerCpuPublishedFairLoad {}

impl PerCpuPublishedFairLoad {
    const fn new() -> Self {
        Self(UnsafeCell::new(PublishedFairLoadSnapshot::invalid()))
    }
}

static RQ_PUBLISHED_FAIR_LOAD: [PerCpuPublishedFairLoad; cpu_local::max_cpus()] =
    [const { PerCpuPublishedFairLoad::new() }; cpu_local::max_cpus()];

/// Generation paired with the scheduler's per-CPU current PID. A fixed array
/// avoids lazy allocation on the timer IRQ's first touch.
static CURRENT_GENERATION: [CacheAlignedAtomicU64; cpu_local::max_cpus()] =
    [const { CacheAlignedAtomicU64::new(0) }; cpu_local::max_cpus()];

/// Resume an oversized EDF or RT prefix without retaining a PCB reference
/// across unlock. Changes to `LANE_RUNNABLE` EDF/RT buckets (`priority_mutation_seq`),
/// RT/DL/cgroup throttle replenishment transitions, or a different current task
/// (`skip`) invalidate the prefix. Unrelated Fair/Idle wakeups or unparking
/// cannot starve forward progress; any freshly woken higher-class peer is still
/// evaluated by `Pass::Wake` from `wake_hints`. The previous winner is always
/// revalidated.
#[derive(Clone, Copy)]
struct PriorityResume {
    next: ReadyMapKey,
    best: Option<ReadyMapKey>,
    priority_mutation_seq: u64,
    skip: Option<Pid>,
    rt_throttled: bool,
    rt_bw_epoch: u64,
    cgroup_elig_epoch: u64,
    prio_overflow_epoch: u64,
    min_replenish_ns: u64,
    min_sleep_tick: u64,
    min_sleep_mono_ns: u64,
}

/// Persistent bounded-scan state for one physical ready queue.
///
/// `cycle_start` survives across scheduling entries, allowing a 17/32/N-entry
/// empty scan to prove completion after multiple bounded windows.
#[derive(Clone, Copy)]
struct SelectionCursorState {
    priority_resume: Option<PriorityResume>,
    deferred_idle: Option<ReadyMapKey>,
    after: Option<(Priority, Pid)>,
    cycle_start: Option<(Priority, Pid)>,
    observed_epoch: u64,
    sleep_scan_epoch: u64,
    throttle_scan_epoch: u64,
    dl_scan_epoch: u64,
    scan_epochs_valid: bool,
    /// Independent bounded non-wrapping overflow-recovery cursor for deferred
    /// cgroup debt that advances BEFORE `SCHED_DEADLINE` early-return selection
    /// so overflowed debtors cannot starve and overflow clears cleanly after
    /// one uncontended sweep (R6-01 / R6-02).
    debt_recovery: sched_policy::DeferredDebtRecoveryState<QueueEntryKey>,
}
impl SelectionCursorState {
    const fn new() -> Self {
        Self {
            priority_resume: None,
            deferred_idle: None,
            after: None,
            cycle_start: None,
            observed_epoch: 0,
            sleep_scan_epoch: 0,
            throttle_scan_epoch: 0,
            dl_scan_epoch: 0,
            scan_epochs_valid: false,
            debt_recovery: sched_policy::DeferredDebtRecoveryState::new(),
        }
    }
}

/// Every access to slot C is serialized by ready queue C's lock.
#[repr(align(64))]
struct QueueSelectionCursor(UnsafeCell<SelectionCursorState>);
unsafe impl Send for QueueSelectionCursor {}
unsafe impl Sync for QueueSelectionCursor {}
impl QueueSelectionCursor {
    const fn new() -> Self {
        Self(UnsafeCell::new(SelectionCursorState::new()))
    }
}
static OWNER_SELECTION_CURSOR: [QueueSelectionCursor; cpu_local::max_cpus()] =
    [const { QueueSelectionCursor::new() }; cpu_local::max_cpus()];
/// Thieves/migration filter candidates for another CPU and therefore must not
/// advance the owner-dispatch continuation past owner-affine work.
static MIGRATION_SELECTION_CURSOR: [QueueSelectionCursor; cpu_local::max_cpus()] =
    [const { QueueSelectionCursor::new() }; cpu_local::max_cpus()];
/// Structural mutation generation for each physical ready queue. Enqueue,
/// removal, and migration increment this while holding that queue's lock.
static QUEUE_MUTATION_EPOCH: [CacheAlignedAtomicU64; cpu_local::max_cpus()] =
    [const { CacheAlignedAtomicU64::new(0) }; cpu_local::max_cpus()];

/// Per-CPU reconciliation state for parked lanes (`LANE_TIMED` and
/// `LANE_BLOCKED`), serialized strictly by `READY_QUEUE[cpu]`.
#[derive(Clone, Copy)]
struct ParkedReconcileState {
    synced_blocked_epoch: u64,
    synced_priority_blocked_epoch: u64,
    blocked_sweep_target_epoch: u64,
    blocked_sweep_target_prio_epoch: u64,
    blocked_sweep_includes_priority: bool,
    blocked_cursor: Option<ReadyMapKey>,
    blocked_sweep_contended: bool,
    blocked_priority_contended: bool,
    blocked_sweep_prio_overflow_epoch: Option<u64>,
    synced_timed_epoch: u64,
    synced_priority_timed_epoch: u64,
    timed_sweep_target_epoch: u64,
    timed_sweep_target_prio_epoch: u64,
    timed_sweep_includes_priority: bool,
    timed_priority_restart_needed: bool,
    timed_cursor: Option<ReadyMapKey>,
    timed_sweep_contended: bool,
    timed_priority_contended: bool,
    timed_sweep_rt_throttled: bool,
    timed_sweep_rt_bw_epoch: u64,
    timed_sweep_cgroup_elig_epoch: Option<u64>,
    timed_sweep_prio_overflow_epoch: Option<u64>,
    earliest_sleep_tick: u64,
    earliest_sleep_mono_ns: u64,
    earliest_throttle_ns: u64,
    earliest_rt_ns: u64,
    sweep_next_sleep_tick: u64,
    sweep_next_real_sleep_tick: u64,
    sweep_next_sleep_mono_ns: u64,
    sweep_next_throttle_ns: u64,
    sweep_next_rt_ns: u64,
}

impl ParkedReconcileState {
    const fn new() -> Self {
        Self {
            synced_blocked_epoch: 0,
            synced_priority_blocked_epoch: 0,
            blocked_sweep_target_epoch: 0,
            blocked_sweep_target_prio_epoch: 0,
            blocked_sweep_includes_priority: false,
            blocked_cursor: None,
            blocked_sweep_contended: false,
            blocked_priority_contended: false,
            blocked_sweep_prio_overflow_epoch: None,
            synced_timed_epoch: 0,
            synced_priority_timed_epoch: 0,
            timed_sweep_target_epoch: 0,
            timed_sweep_target_prio_epoch: 0,
            timed_sweep_includes_priority: false,
            timed_priority_restart_needed: false,
            timed_cursor: None,
            timed_sweep_contended: false,
            timed_priority_contended: false,
            timed_sweep_rt_throttled: false,
            timed_sweep_rt_bw_epoch: 0,
            timed_sweep_cgroup_elig_epoch: None,
            timed_sweep_prio_overflow_epoch: None,
            earliest_sleep_tick: 0,
            earliest_sleep_mono_ns: 0,
            earliest_throttle_ns: 0,
            earliest_rt_ns: 0,
            sweep_next_sleep_tick: 0,
            sweep_next_real_sleep_tick: 0,
            sweep_next_sleep_mono_ns: 0,
            sweep_next_throttle_ns: 0,
            sweep_next_rt_ns: 0,
        }
    }

    #[inline]
    fn fold_min(slot: &mut u64, value: Option<u64>) {
        if let Some(v) = value {
            if v != 0 && v != u64::MAX && (*slot == 0 || v < *slot) {
                *slot = v;
            }
        }
    }

    #[inline]
    fn record_timed_watermark(
        &mut self,
        sleep_tick: Option<u64>,
        real_sleep_tick: Option<u64>,
        sleep_mono_ns: Option<u64>,
        throttle_ns: Option<u64>,
        rt_ns: Option<u64>,
    ) {
        Self::fold_min(&mut self.earliest_sleep_tick, sleep_tick);
        Self::fold_min(&mut self.earliest_sleep_mono_ns, sleep_mono_ns);
        Self::fold_min(&mut self.earliest_throttle_ns, throttle_ns);
        Self::fold_min(&mut self.earliest_rt_ns, rt_ns);
        if self.timed_cursor.is_some() {
            // A resumable `LANE_TIMED` sweep is mid-flight; fold any newly
            // inserted timed task's deadline (including its real tick deadline)
            // into the in-progress sweep minimum so completing the sweep cannot
            // overwrite or miss an earlier deadline inserted behind `timed_cursor`.
            self.record_sweep_watermark(
                sleep_tick,
                real_sleep_tick,
                sleep_mono_ns,
                throttle_ns,
                rt_ns,
            );
        }
    }

    #[inline]
    fn record_sweep_watermark(
        &mut self,
        sleep_tick: Option<u64>,
        real_sleep_tick: Option<u64>,
        sleep_mono_ns: Option<u64>,
        throttle_ns: Option<u64>,
        rt_ns: Option<u64>,
    ) {
        Self::fold_min(&mut self.sweep_next_sleep_tick, sleep_tick);
        Self::fold_min(&mut self.sweep_next_real_sleep_tick, real_sleep_tick);
        Self::fold_min(&mut self.sweep_next_sleep_mono_ns, sleep_mono_ns);
        Self::fold_min(&mut self.sweep_next_throttle_ns, throttle_ns);
        Self::fold_min(&mut self.sweep_next_rt_ns, rt_ns);
        if rt_ns.is_some() {
            // An RT task parked into `LANE_TIMED` while a sweep is active
            // (possibly behind `timed_cursor` after starting unthrottled);
            // arm `timed_sweep_rt_throttled` so sub-tick replenishment
            // invalidates and restarts the sweep from priority 0.
            self.timed_sweep_rt_throttled = true;
        }
    }

    #[inline]
    fn timed_deadline_due(&self, now_tick: u64, now_ns: u64, mono_ns: u64, rt_now_ns: u64) -> bool {
        (self.earliest_sleep_tick != 0 && now_tick >= self.earliest_sleep_tick)
            || (self.earliest_sleep_mono_ns != 0 && mono_ns >= self.earliest_sleep_mono_ns)
            || (self.earliest_throttle_ns != 0 && now_ns >= self.earliest_throttle_ns)
            || (self.earliest_rt_ns != 0 && rt_now_ns >= self.earliest_rt_ns)
    }

    #[inline]
    fn fold_sweep_watermarks_into_earliest(&mut self) {
        Self::fold_min(
            &mut self.earliest_sleep_tick,
            (self.sweep_next_sleep_tick != 0).then_some(self.sweep_next_sleep_tick),
        );
        Self::fold_min(
            &mut self.earliest_sleep_mono_ns,
            (self.sweep_next_sleep_mono_ns != 0).then_some(self.sweep_next_sleep_mono_ns),
        );
        Self::fold_min(
            &mut self.earliest_throttle_ns,
            (self.sweep_next_throttle_ns != 0).then_some(self.sweep_next_throttle_ns),
        );
        Self::fold_min(
            &mut self.earliest_rt_ns,
            (self.sweep_next_rt_ns != 0).then_some(self.sweep_next_rt_ns),
        );
    }

    #[inline]
    fn clear_timed_watermarks(&mut self) {
        self.earliest_sleep_tick = 0;
        self.earliest_sleep_mono_ns = 0;
        self.earliest_throttle_ns = 0;
        self.earliest_rt_ns = 0;
        self.sweep_next_sleep_tick = 0;
        self.sweep_next_real_sleep_tick = 0;
        self.sweep_next_sleep_mono_ns = 0;
        self.sweep_next_throttle_ns = 0;
        self.sweep_next_rt_ns = 0;
        self.timed_cursor = None;
        self.timed_sweep_contended = false;
        self.timed_priority_contended = false;
        self.timed_priority_restart_needed = false;
    }
}

#[repr(align(64))]
struct PerCpuParkedReconcile(UnsafeCell<ParkedReconcileState>);
// SAFETY: Every access to `PARKED_RECONCILE_STATE[cpu]` is serialized by `READY_QUEUE[cpu]`.
unsafe impl Sync for PerCpuParkedReconcile {}

impl PerCpuParkedReconcile {
    const fn new() -> Self {
        Self(UnsafeCell::new(ParkedReconcileState::new()))
    }
}

static PARKED_RECONCILE_STATE: [PerCpuParkedReconcile; cpu_local::max_cpus()] =
    [const { PerCpuParkedReconcile::new() }; cpu_local::max_cpus()];

#[derive(Clone, Copy)]
struct PreParkEpochs {
    blocked: u64,
    priority_blocked: u64,
    timed: u64,
    priority_timed: u64,
}

impl PreParkEpochs {
    #[inline]
    fn sample(cpu: usize) -> Self {
        if cpu >= max_cpus() {
            return Self {
                blocked: 0,
                priority_blocked: 0,
                timed: 0,
                priority_timed: 0,
            };
        }
        let hint = steal_hint::hint();
        // Sample general epochs before priority epochs (reverse of publish order)
        // so any concurrent thaw/quota-relax/priority-overflow that fires during
        // classification leaves at least one epoch mismatched.
        let blocked = hint.reconcile_blocked_epoch(cpu);
        let priority_blocked = hint.reconcile_priority_blocked_epoch(cpu);
        let timed = hint.reconcile_timed_epoch(cpu);
        let priority_timed = hint.reconcile_priority_timed_epoch(cpu);
        Self {
            blocked,
            priority_blocked,
            timed,
            priority_timed,
        }
    }
}

enum TaskLaneClassification {
    Runnable,
    Blocked,
    Timed {
        sleep_tick: Option<u64>,
        real_sleep_tick: Option<u64>,
        sleep_mono_ns: Option<u64>,
        throttle_ns: Option<u64>,
        rt_ns: Option<u64>,
    },
}

/// Per-CPU cache-aligned proof that a full local ready-queue scan in
/// `prepare_switch` conclusively found zero other runnable peers on this CPU.
/// Stores `steal_hint::hint().wake_seq(cpu).wrapping_add(1)` when valid, or `0`
/// when invalidated (initial state or after any context switch on this CPU).
#[repr(align(64))]
struct LocalNoPeerSeq(AtomicU64);

static LOCAL_NO_PEER_SEEN_SEQ: [LocalNoPeerSeq; cpu_local::max_cpus()] =
    [const { LocalNoPeerSeq(AtomicU64::new(0)) }; cpu_local::max_cpus()];

/// Per-CPU EEVDF runqueue clock and RT sequence state serialized by `READY_QUEUE[cpu]`.
#[repr(align(64))]
struct PerCpuEevdfState(UnsafeCell<EevdfRunqueueState>);

// SAFETY: Every access to `EEVDF_RQ_STATE[cpu]` is serialized by holding `READY_QUEUE[cpu]`.
unsafe impl Sync for PerCpuEevdfState {}

impl PerCpuEevdfState {
    const fn new() -> Self {
        Self(UnsafeCell::new(EevdfRunqueueState::new()))
    }
}

static EEVDF_RQ_STATE: [PerCpuEevdfState; cpu_local::max_cpus()] =
    [const { PerCpuEevdfState::new() }; cpu_local::max_cpus()];

/// Lock-free per-CPU mirror of `avg_vruntime` so `on_clock_tick` and cross-CPU
/// migration can read/advance virtual time without acquiring `READY_QUEUE`.
#[repr(align(64))]
struct PerCpuAvgVruntime(AtomicI64);

static EEVDF_AVG_VRUNTIME_ATOMIC: [PerCpuAvgVruntime; cpu_local::max_cpus()] =
    [const { PerCpuAvgVruntime(AtomicI64::new(0)) }; cpu_local::max_cpus()];

static EEVDF_IDLE_AVG_VRUNTIME_ATOMIC: [PerCpuAvgVruntime; cpu_local::max_cpus()] =
    [const { PerCpuAvgVruntime(AtomicI64::new(0)) }; cpu_local::max_cpus()];

#[inline]
fn read_avg_vruntime_atomic(cpu: usize) -> i64 {
    if cpu < max_cpus() {
        EEVDF_AVG_VRUNTIME_ATOMIC[cpu].0.load(Ordering::Acquire)
    } else {
        0
    }
}

#[inline]
fn read_idle_avg_vruntime_atomic(cpu: usize) -> i64 {
    if cpu < max_cpus() {
        EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[cpu]
            .0
            .load(Ordering::Acquire)
    } else {
        0
    }
}

#[inline]
fn advance_avg_vruntime_atomic(cpu: usize, running_vruntime: i64) {
    if cpu < max_cpus() {
        let _ = EEVDF_AVG_VRUNTIME_ATOMIC[cpu].0.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                if sched_policy::vruntime_before(cur, running_vruntime) {
                    Some(running_vruntime)
                } else {
                    None
                }
            },
        );
    }
}

#[inline]
fn advance_idle_avg_vruntime_atomic(cpu: usize, running_vruntime: i64) {
    if cpu < max_cpus() {
        let _ = EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[cpu].0.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                if sched_policy::vruntime_before(cur, running_vruntime) {
                    Some(running_vruntime)
                } else {
                    None
                }
            },
        );
    }
}

/// Apply the target CPU's bandwidth to scheduling decisions, never to
/// the stored PI donation. Handoffs and migrations retain their priority.
#[inline]
fn dispatch_class(proc: &Process, cpu: usize, now_ns: u64) -> Option<SchedClass> {
    sched_policy::dispatch_class(proc.sched_policy, proc.sched_class(), cpu, now_ns)
}

#[inline]
fn build_sched_candidate(proc: &Process, class: SchedClass) -> SchedCandidate {
    SchedCandidate {
        pid: proc.pid,
        class,
        effective_priority: proc.effective_priority(),
        rt_enqueue_seq: proc.eevdf.rt_enqueue_seq,
        dl_abs_deadline_ns: proc.dl.abs_deadline_ns,
        vruntime: proc.eevdf.vruntime,
        vdeadline: proc.eevdf.vdeadline,
        weight: proc.eevdf.weight,
    }
}

/// Settled fair/idle virtual-time contribution of the currently running task,
/// folded into the EEVDF eligibility average during candidate ranking (without
/// including `old_pid` in the challenger set).
#[derive(Clone, Copy, Debug)]
struct CurrentFairContribution {
    class: SchedClass,
    vruntime: i64,
    weight: u64,
}

/// Result of draining per-CPU deferred tick debt before `prepare_switch`.
#[derive(Clone, Copy, Debug)]
struct DrainTickDebtOutcome {
    ready: bool,
    dl_exhausted: bool,
}

enum PrepareSwitchOutcome {
    Switch(PreparedSwitch),
    /// Outgoing task was locked and verified eligible to continue (or CPU idle).
    VerifiedContinue,
    /// Inconclusive lock contention before switching or verifying eligibility;
    /// any persistent mandatory-descheduling obligation remains armed.
    Contended,
}

#[derive(Default)]
struct SelectionResult {
    /// A lower class cannot run until another bounded window completes.
    priority_retry: bool,
    candidate: Option<(Pid, Priority)>,
    selected_candidate: Option<SchedCandidate>,
    avg_vruntime: i64,
    idle_avg_vruntime: i64,
    /// Weighted average virtual runtime of waiting Fair peers (excluding `current`).
    peer_fair_avg: i64,
    /// Total load weight of waiting Fair peers (excluding `current`).
    peer_fair_weight: u64,
    /// Weighted average virtual runtime of waiting Idle peers (excluding `current`).
    peer_idle_avg: i64,
    /// Total load weight of waiting Idle peers (excluding `current`).
    peer_idle_weight: u64,
    visited: usize,
    complete_cycle: bool,
    /// C3 (#90): some visited entry was rejected for a reason that can end
    /// without a publication (`SelectReject::ends_without_publication`). A
    /// scan with this set proves nothing about the queue's future.
    transient_reject: bool,
}

/// Why the bounded selector passed over an entry.
///
/// C3 (#90): the work-stealing hint needs to know whether the entry can
/// become dispatchable without the kernel publishing it (`steal_hint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectReject {
    /// The caller asked for this PID to be skipped.
    Skipped,
    /// A timer-interrupt kill owns the task until it is a Zombie.
    PendingIrqKill,
    /// The PCB lock is held elsewhere.
    PcbContended,
    /// Not Ready, stopped, or still on a CPU.
    NotRunnable,
    /// The cpuset registry's lock is held elsewhere, or the cpuset is empty.
    CpusetUnavailable,
    /// The target CPU is outside the task's effective mask.
    NotAllowed,
    /// The task's cgroup has used up its CPU quota for this period.
    Throttled,
    /// The task is sleeping in `nanosleep` / `clock_nanosleep` until a future tick.
    Sleeping,
}

impl SelectReject {
    const ALL: [Self; 8] = [
        Self::Skipped,
        Self::PendingIrqKill,
        Self::PcbContended,
        Self::NotRunnable,
        Self::CpusetUnavailable,
        Self::NotAllowed,
        Self::Throttled,
        Self::Sleeping,
    ];

    /// Whether the reason can go away with no publication: a lock is
    /// released, or time passes. Every other reason ends in an event that
    /// increments the queue's wake sequence, or never ends. No wildcard arm:
    /// a new reason must be classified here.
    const fn ends_without_publication(self) -> bool {
        match self {
            Self::PcbContended | Self::CpusetUnavailable | Self::Throttled | Self::Sleeping => true,
            Self::Skipped | Self::PendingIrqKill | Self::NotRunnable | Self::NotAllowed => false,
        }
    }
}

/// Stolen task bundle carried from a source queue to the stealing CPU.
type StolenTask = (
    Pid,
    ProcessControlBlock,
    Priority,
    usize,
    Priority,
    sched_policy::MigrationDebtState,
    u64,
);

/// What one hold of a source queue's lock gave a thief (C3, #90).
struct StealHold {
    /// The task removed from the queue, with the priority of the bucket that
    /// held it.
    stolen: Option<(Pid, ProcessControlBlock, Priority, Priority)>,
    /// Transferred deferred cgroup execution-debt state captured under the
    /// victim's PCB lock before removal (R7-01 / R7-2).
    stolen_debt: sched_policy::MigrationDebtState,
    /// Tick-derived timestamp (`now_ns`) associated with `stolen_debt`.
    stolen_now_ns: u64,
    /// Entries visited in this hold.
    visited: usize,
    /// Nothing was a candidate, every entry was visited, and none was
    /// rejected for a reason that ends without a publication.
    conclusive: bool,
}

/// Fully prepared context switch. PCB/table/cpuset locks have all been
/// released. The outgoing PCB remains pinned by PROCESS_TABLE while `on_cpu`
/// is true; deferred teardown now refuses to proceed until finish-task-switch
/// clears that publication. Assembly only accesses CPU-local shadows or
/// the CPU's permanent bootstrap context.
struct PreparedSwitch {
    old_pid: Pid,
    old_generation: u64,
    old_space: usize,
    old_ctx_ptr: *mut ArchContext,
    next_space: usize,
    next_user_space: usize,
    next_single_mm: bool,
    next_membarrier_global: bool,
    next_membarrier_reg_epoch: u64,
    next_ctx_ptr: *const ArchContext,
    next_kstack_top: u64,
    next_cs: u64,
    next_fs_base: u64,
    next_gs_base: u64,
    next_debug_regs: Option<process::ActiveDebugRegs>,
    next_wd_handle: Option<WatchdogHandle>,
    next_kcov_token: usize,
    next_ptrace_first_stop: bool,
    security_switch_flags: u8,
}

/// An ordinary synchronous teardown must finish before its stack is abandoned.
/// IRQ-kill handoffs intentionally complete heavy teardown after going off CPU.
fn terminal_needs_idle(state: ProcessState, teardown_done: bool, irq_kill_pending: bool) -> bool {
    irq_kill_pending || (state == ProcessState::Zombie && teardown_done)
}

#[inline]
fn defer_current_tick(pid: Pid, in_user_mode: bool, delta_ticks: u64) {
    let generation = CURRENT_GENERATION[current_cpu_id()].load(Ordering::Acquire);
    if generation == 0 {
        current_cpu().set_need_resched();
        return;
    }
    let delta = delta_ticks.max(1);
    let cpu_id = current_cpu_id();
    let slot = unsafe { &mut *TICK_DEBT[cpu_id].0.get() };
    if slot.0 == 0 || (slot.0 == pid && slot.1 == generation) {
        slot.0 = pid;
        slot.1 = generation;
        if in_user_mode {
            slot.2 = slot.2.saturating_add(delta);
        } else {
            slot.3 = slot.3.saturating_add(delta);
        }
        let packed = (slot.2.min(u32::MAX as u64)) | ((slot.3.min(u32::MAX as u64)) << 32);
        TICK_DEBT_MIRROR_GEN[cpu_id].store(0, Ordering::Release);
        TICK_DEBT_MIRROR_PID[cpu_id].store(pid, Ordering::Relaxed);
        TICK_DEBT_MIRROR_SAMPLES[cpu_id].store(packed, Ordering::Relaxed);
        TICK_DEBT_MIRROR_GEN[cpu_id].store(generation, Ordering::Release);
        TICK_DEBT_PENDING[cpu_id].store(true, Ordering::Release);
        current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
    } else {
        // A switch with debt outstanding is handled by the process-context
        // drain before the next scheduling decision. Preserve the older debt.
        current_cpu().set_need_resched();
    }
}

#[inline]
fn take_current_tick_debt(pid: Pid, generation: u64) -> (u64, u64) {
    let cpu_id = current_cpu_id();
    let slot = unsafe { &mut *TICK_DEBT[cpu_id].0.get() };
    if slot.0 == pid && slot.1 == generation {
        let pair = (slot.2, slot.3);
        *slot = (0, 0, 0, 0);
        TICK_DEBT_MIRROR_GEN[cpu_id].store(0, Ordering::Release);
        TICK_DEBT_MIRROR_PID[cpu_id].store(0, Ordering::Relaxed);
        TICK_DEBT_MIRROR_SAMPLES[cpu_id].store(0, Ordering::Relaxed);
        TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
        current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
        pair
    } else {
        (0, 0)
    }
}

/// Lock-free cross-CPU peek of any deferred `(user_ticks, sys_ticks)` queued on
/// `cpu_id` for `(pid, generation)` without consuming them (B4-04 / C4-M4).
#[inline]
fn peek_remote_tick_debt_samples(cpu_id: usize, pid: Pid, generation: u64) -> (u64, u64) {
    if cpu_id >= max_cpus() || pid == 0 || generation == 0 {
        return (0, 0);
    }
    if !TICK_DEBT_PENDING[cpu_id].load(Ordering::Acquire) {
        return (0, 0);
    }
    let g1 = TICK_DEBT_MIRROR_GEN[cpu_id].load(Ordering::Acquire);
    if g1 != generation {
        return (0, 0);
    }
    let p = TICK_DEBT_MIRROR_PID[cpu_id].load(Ordering::Acquire);
    let packed = TICK_DEBT_MIRROR_SAMPLES[cpu_id].load(Ordering::Acquire);
    let g2 = TICK_DEBT_MIRROR_GEN[cpu_id].load(Ordering::Acquire);
    if p == pid && g2 == generation {
        (packed & 0xffff_ffff, packed >> 32)
    } else {
        (0, 0)
    }
}

/// Fold any tick that could not acquire the current PCB before switching away.
///
/// A false return means the identity is still live but contended. The caller
/// must not switch and overwrite the single per-CPU debt slot in that case.
/// Production core of the runnable branch of [`drain_tick_debt_before_switch`],
/// taking explicit timestamps so hosted regressions directly exercise the exact
/// production runnable debt-drain accounting sequence (A3-MAJOR-01 / B3-02 / C-M5).
fn drain_runnable_tick_debt_locked_at(
    proc: &mut Process,
    cpu_id: usize,
    now_tick: u64,
    now_mono_ns: u64,
    user_ticks: u64,
    sys_ticks: u64,
) -> (sched_policy::ExecBudgetResult, bool) {
    let ticks = user_ticks.saturating_add(sys_ticks);
    let ns = TICK_NS.saturating_mul(ticks);
    let now_ns = now_tick.saturating_mul(TICK_NS);
    let rt_now_ns = sched_policy::rt_clock_now_ns(now_mono_ns, now_ns);
    let exec_delta_ns = proc.eevdf.take_elapsed_or_fallback(now_mono_ns, ns);
    process::note_cpu_user_ticks(cpu_id, user_ticks, proc.nice > 0);
    process::note_cpu_system_ticks(cpu_id, sys_ticks);
    proc.thread_group.account_cpu_itimer_tick(
        proc.tgid,
        TICK_NS.saturating_mul(user_ticks),
        TICK_NS.saturating_mul(sys_ticks),
    );
    // Settle active execution BEFORE initial placement so any unplaced running
    // interval crossing a live weight publication uses its exact historical
    // weight/transitions before `place_running_fair_if_needed` refreshes weight
    // for future service (A6-MAJOR-03 / B6-05).
    let budget = sched_policy::charge_task_exec_budgets_with_samples_and_rt(
        proc,
        cpu_id,
        now_ns,
        rt_now_ns,
        exec_delta_ns,
        TICK_NS,
        user_ticks,
        sys_ticks,
    );
    let unplaced_slice_expired = Scheduler::place_running_fair_if_needed(proc, cpu_id, rt_now_ns);
    (budget, unplaced_slice_expired)
}

/// Production core of `on_clock_tick`'s active-running accounting sequence,
/// taking explicit timestamps so hosted regressions exercise the real tick
/// path without reimplementing it (C-M5).
fn account_running_tick_locked_at(
    proc: &mut Process,
    cpu_id: usize,
    now_tick: u64,
    now_mono_ns: u64,
    in_user_mode: bool,
    tick_delta: u64,
) -> (sched_policy::ExecBudgetResult, bool, u64) {
    let now_ns = now_tick.saturating_mul(TICK_NS);
    let (debt_user, debt_sys) = take_current_tick_debt(proc.pid, proc.generation);
    let accounted_user = debt_user.saturating_add(if in_user_mode { tick_delta } else { 0 });
    let accounted_sys = debt_sys.saturating_add(if !in_user_mode { tick_delta } else { 0 });
    let accounted_ticks = accounted_user.saturating_add(accounted_sys);
    let accounted_ns = TICK_NS.saturating_mul(accounted_ticks);
    let settle_rt_ns = sched_policy::rt_clock_now_ns(now_mono_ns, now_ns);
    let exec_delta_ns = proc
        .eevdf
        .take_elapsed_or_fallback(now_mono_ns, accounted_ns);

    // Tick sampling provides the user/nice/system split for `/proc/stat`,
    // sys_ticks, and CPU itimers; exact monotonic execution delta charges
    // cpu_time, cgroup cpuacct/cpu.max, RT bandwidth, CBS, RR, and EEVDF.
    process::note_cpu_user_ticks(cpu_id, accounted_user, proc.nice > 0);
    process::note_cpu_system_ticks(cpu_id, accounted_sys);
    proc.thread_group.account_cpu_itimer_tick(
        proc.tgid,
        TICK_NS.saturating_mul(accounted_user),
        TICK_NS.saturating_mul(accounted_sys),
    );

    // Settle active execution BEFORE initial placement so unplaced intervals
    // crossing a live weight change preserve exact historical weight splits
    // before placement refreshes weight for future service (A6-MAJOR-03 / B6-05).
    let budget = sched_policy::charge_task_exec_budgets_with_samples_and_rt(
        proc,
        cpu_id,
        now_ns,
        settle_rt_ns,
        exec_delta_ns,
        TICK_NS,
        accounted_user,
        accounted_sys,
    );
    let unplaced_slice_expired =
        Scheduler::place_running_fair_if_needed(proc, cpu_id, settle_rt_ns);
    (budget, unplaced_slice_expired, settle_rt_ns)
}

/// Production core of `prepare_switch`'s pre-selection switch-out settlement
/// sequence, taking explicit timestamps so hosted regressions directly test
/// tick -> switch-out and no-tick switch-out with exact zero double-billing (C-M5).
fn settle_switch_out_prev_locked_at(
    old: &mut Process,
    local_cpu: usize,
    settle_now_ns: u64,
    settle_mono_ns: u64,
    old_terminal: bool,
) -> Option<sched_policy::ExecBudgetResult> {
    let settle_rt_ns = sched_policy::rt_clock_now_ns(settle_mono_ns, settle_now_ns);
    let old_delta_ns = old.eevdf.take_elapsed_ns(settle_mono_ns);
    let has_debt = sched_policy::has_pending_cgroup_debt(old);
    let res = if old_delta_ns > 0 || has_debt {
        Some(sched_policy::charge_task_exec_budgets_with_samples_and_rt(
            old,
            local_cpu,
            settle_now_ns,
            settle_rt_ns,
            old_delta_ns,
            TICK_NS,
            0,
            0,
        ))
    } else {
        None
    };
    if !old_terminal {
        let _ = Scheduler::place_running_fair_if_needed(old, local_cpu, settle_rt_ns);
    }
    res
}

/// Deterministic-timestamp blocked/stopped physically-active tick-debt
/// settlement helper (called by `drain_tick_debt_before_switch`).
///
/// Charges outstanding execution BEFORE placing an unplaced Fair/Idle entity so
/// historical weight transitions are split accurately before `place_running_fair_if_needed`
/// refreshes `eevdf.weight` and `weight_gen` (A7-MAJOR-03 / B7-03 / C7-M3).
fn settle_blocked_active_tick_debt_locked_at(
    proc: &mut Process,
    cpu_id: usize,
    now_mono_ns: u64,
    now_ns: u64,
    user_ticks: u64,
    sys_ticks: u64,
) -> (bool, bool) {
    let physically_parked = proc.eevdf.is_exec_parked()
        || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated);
    let rt_now_ns = sched_policy::rt_clock_now_ns(now_mono_ns, now_ns);
    let active_fallback_ns = TICK_NS.saturating_mul(user_ticks.saturating_add(sys_ticks));
    let exec_delta_ns = if physically_parked {
        0
    } else {
        proc.eevdf
            .take_elapsed_or_fallback(now_mono_ns, active_fallback_ns)
    };
    let mut dl_exhausted = false;
    let mut mandatory_desched = false;
    let mut resched_requested = false;
    let has_debt = sched_policy::has_pending_cgroup_debt(proc);
    // All `sys_ticks` in `TICK_DEBT` were captured while the task was
    // physically executing (before parking); preserve them even when
    // drained after parking (A-MINOR-01 / B2-05 / C-M5).
    if exec_delta_ns > 0 || has_debt {
        let budget = sched_policy::charge_task_exec_budgets_with_samples_and_rt(
            proc,
            cpu_id,
            now_ns,
            rt_now_ns,
            exec_delta_ns,
            TICK_NS,
            user_ticks,
            sys_ticks,
        );
        if budget.preempted_by_quota
            || budget.rt_throttled
            || budget.dl_throttled
            || (budget.quota_contention_deferred && !proc.is_cgroup_throttle_exempt())
        {
            mandatory_desched = true;
            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
        } else if sched_policy::should_resched_after_budget_settlement(&budget) {
            resched_requested = true;
            current_cpu().set_need_resched();
        }
        if budget.quota_contention_deferred && !proc.is_cgroup_throttle_exempt() {
            cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(TICK_NS));
        }
        if budget.dl_replenish_ns > 0 {
            process::note_dl_replenish_ns(cpu_id, budget.dl_replenish_ns);
        }
        dl_exhausted = budget.dl_throttled;
    } else if user_ticks > 0 || sys_ticks > 0 {
        sched_policy::reconcile_parked_deferred_samples(
            proc, cpu_id, TICK_NS, user_ticks, sys_ticks,
        );
    }
    // Place unplaced Fair/Idle entity AFTER charging outstanding execution so
    // historical weight transitions are never overwritten before settlement
    // (A7-MAJOR-03 / B7-03 / C7-M3).
    let unplaced_slice_expired = if !physically_parked {
        Scheduler::place_running_fair_if_needed(proc, cpu_id, rt_now_ns)
    } else {
        false
    };
    if unplaced_slice_expired && !mandatory_desched && !resched_requested {
        current_cpu().set_need_resched();
    }
    (dl_exhausted, unplaced_slice_expired)
}

/// Deterministic-timestamp blocked/stopped physically-active clock-tick
/// settlement helper (called by `on_clock_tick`).
///
/// Charges residual execution BEFORE placing an unplaced Fair/Idle entity
/// (A7-MAJOR-03 / B7-03 / C7-M3) and passes BOTH `debt_user` and `sys_total`
/// through `reconcile_parked_deferred_samples` when zero residual execution
/// elapsed so peeked migration samples are always deducted cleanly (B7-05).
fn settle_blocked_active_clock_tick_locked_at(
    proc: &mut Process,
    cpu_id: usize,
    now_mono_ns: u64,
    now_ns: u64,
    debt_user: u64,
    sys_total: u64,
) -> (u64, bool) {
    let active_fallback_ns = TICK_NS.saturating_mul(debt_user.saturating_add(sys_total));
    let settle_rt_ns = sched_policy::rt_clock_now_ns(now_mono_ns, now_ns);
    let residual_ns = proc
        .eevdf
        .take_elapsed_or_fallback(now_mono_ns, active_fallback_ns);
    let has_debt = sched_policy::has_pending_cgroup_debt(proc);
    let mut mandatory_desched = false;
    let mut resched_requested = false;
    if residual_ns > 0 || has_debt {
        let outcome = sched_policy::charge_task_exec_budgets_with_samples_and_rt(
            proc,
            cpu_id,
            now_ns,
            settle_rt_ns,
            residual_ns,
            TICK_NS,
            debt_user,
            sys_total,
        );
        if outcome.preempted_by_quota
            || outcome.rt_throttled
            || outcome.dl_throttled
            || (outcome.quota_contention_deferred && !proc.is_cgroup_throttle_exempt())
        {
            mandatory_desched = true;
            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
        } else if sched_policy::should_resched_after_budget_settlement(&outcome) {
            resched_requested = true;
            current_cpu().set_need_resched();
        }
        if outcome.quota_contention_deferred && !proc.is_cgroup_throttle_exempt() {
            cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(TICK_NS));
        }
        if outcome.dl_replenish_ns > 0 {
            process::note_dl_replenish_ns(cpu_id, outcome.dl_replenish_ns);
        }
    } else if debt_user > 0 || sys_total > 0 {
        sched_policy::reconcile_parked_deferred_samples(
            proc, cpu_id, TICK_NS, debt_user, sys_total,
        );
    }
    let unplaced_slice_expired =
        Scheduler::place_running_fair_if_needed(proc, cpu_id, settle_rt_ns);
    if unplaced_slice_expired && !mandatory_desched && !resched_requested {
        current_cpu().set_need_resched();
    }
    (settle_rt_ns, unplaced_slice_expired)
}

fn drain_tick_debt_before_switch() -> DrainTickDebtOutcome {
    let cpu_id = current_cpu_id();
    let slot = unsafe { &mut *TICK_DEBT[cpu_id].0.get() };
    let (pid, generation, user_ticks, sys_ticks) = *slot;
    let ticks = user_ticks.saturating_add(sys_ticks);
    if pid == 0 || ticks == 0 {
        TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
        current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
        return DrainTickDebtOutcome {
            ready: true,
            dl_exhausted: false,
        };
    }
    match process::try_with_process_ref_irq(pid, |pcb| {
        let Some(mut proc) = pcb.try_lock() else {
            current_cpu().set_need_resched();
            return DrainTickDebtOutcome {
                ready: false,
                dl_exhausted: false,
            };
        };
        if proc.generation != generation
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        {
            *slot = (0, 0, 0, 0);
            TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
            current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
            process::note_cpu_user_ticks(cpu_id, user_ticks, proc.nice > 0);
            process::note_cpu_system_ticks(cpu_id, sys_ticks);
            return DrainTickDebtOutcome {
                ready: true,
                dl_exhausted: false,
            };
        }
        if proc.is_sleep_armed()
            || proc.is_sched_stopped()
            || !matches!(proc.state, ProcessState::Running | ProcessState::Ready)
            || proc.eevdf.is_exec_parked()
        {
            *slot = (0, 0, 0, 0);
            TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
            current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
            // Deferred Ring-3 user ticks interrupted user execution before parking;
            // deferred Ring-0 sys ticks are credited as idle in `/proc/stat`.
            // Resource budgets consume the exact elapsed execution interval once
            // (never fabricating whole ticks when the monotonic clock is live, and
            // never dropping pre-block execution when `user_ticks == 0`).
            let user_ns = TICK_NS.saturating_mul(user_ticks);
            let sys_ns = TICK_NS.saturating_mul(sys_ticks);
            if user_ticks > 0 {
                process::note_cpu_user_ticks(cpu_id, user_ticks, proc.nice > 0);
                proc.thread_group
                    .account_cpu_itimer_tick(proc.tgid, user_ns, 0);
            }
            // Any deferred Ring-0 tick in `TICK_DEBT` was captured while the CPU
            // was physically active (`on_clock_tick` credits parked HLT ticks as
            // idle directly), so preserve its system and `ITIMER_PROF` attribution.
            if sys_ticks > 0 {
                process::note_cpu_system_ticks(cpu_id, sys_ticks);
                proc.thread_group
                    .account_cpu_itimer_tick(proc.tgid, 0, sys_ns);
            }
            let now_mono_ns = kernel_core::time::monotonic_ns();
            let now_ns = kernel_core::get_ticks().saturating_mul(TICK_NS);
            let (dl_exhausted, _unplaced_exp) = settle_blocked_active_tick_debt_locked_at(
                &mut proc,
                cpu_id,
                now_mono_ns,
                now_ns,
                user_ticks,
                sys_ticks,
            );
            return DrainTickDebtOutcome {
                ready: true,
                dl_exhausted,
            };
        }
        // Consume only after identity and lifecycle validation. Nothing below may
        // re-resolve the PID or resurrect a teardown state.
        *slot = (0, 0, 0, 0);
        TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
        current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
        let now_tick = kernel_core::get_ticks();
        let now_ns = now_tick.saturating_mul(TICK_NS);
        let now_mono_ns = kernel_core::time::monotonic_ns();
        let (budget, unplaced_slice_expired) = drain_runnable_tick_debt_locked_at(
            &mut proc,
            cpu_id,
            now_tick,
            now_mono_ns,
            user_ticks,
            sys_ticks,
        );
        if unplaced_slice_expired {
            current_cpu().set_need_resched();
        }

        if budget.preempted_by_quota {
            if proc.state == ProcessState::Running {
                proc.enter_ready_at(now_tick);
            }
            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
        }
        if budget.quota_contention_deferred {
            if !proc.is_cgroup_throttle_exempt() {
                cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(TICK_NS));
                kernel_core::scheduler_hook::mark_mandatory_desched_retry();
            } else {
                current_cpu().set_need_resched();
            }
        }
        if budget.rt_throttled {
            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
        }
        if budget.dl_throttled {
            if budget.dl_replenish_ns > 0 {
                process::note_dl_replenish_ns(cpu_id, budget.dl_replenish_ns);
            }
            if proc.state == ProcessState::Running {
                proc.enter_ready_at(now_tick);
            }
            if proc.state == ProcessState::Ready {
                kernel_core::scheduler_hook::mark_mandatory_desched_retry();
            }
        }
        if budget.rr_expired {
            if proc.state == ProcessState::Running {
                proc.enter_ready_at(now_tick);
            }
            if proc.state == ProcessState::Ready {
                current_cpu().set_need_resched();
            }
        }
        if matches!(budget.charged_class, SchedClass::Fair | SchedClass::Idle) {
            let has_local_peers = (Scheduler::published_queue_len(cpu_id) > 1
                || steal_hint::hint().has_pending_unpark(cpu_id))
                && !Scheduler::local_no_peer_verified(cpu_id);
            if !has_local_peers {
                match budget.charged_class {
                    SchedClass::Fair => advance_avg_vruntime_atomic(cpu_id, proc.eevdf.vruntime),
                    SchedClass::Idle => {
                        advance_idle_avg_vruntime_atomic(cpu_id, proc.eevdf.vruntime)
                    }
                    SchedClass::Deadline | SchedClass::RealTime => {}
                }
            }
            if budget.fair_slice_expired {
                if proc.state == ProcessState::Running {
                    proc.enter_ready_at(now_tick);
                }
                if proc.state == ProcessState::Ready {
                    current_cpu().set_need_resched();
                }
            }
        }
        DrainTickDebtOutcome {
            ready: true,
            dl_exhausted: budget.dl_throttled,
        }
    }) {
        None => {
            current_cpu().set_need_resched();
            DrainTickDebtOutcome {
                ready: false,
                dl_exhausted: false,
            }
        }
        Some(None) => {
            *slot = (0, 0, 0, 0);
            TICK_DEBT_PENDING[cpu_id].store(false, Ordering::Release);
            current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
            process::note_cpu_user_ticks(cpu_id, user_ticks, false);
            process::note_cpu_system_ticks(cpu_id, sys_ticks);
            DrainTickDebtOutcome {
                ready: true,
                dl_exhausted: false,
            }
        }
        Some(Some(outcome)) => outcome,
    }
}

/// Set on CPU0 by the timer tick when the 64-tick load-balance interval elapses;
/// consumed (`swap(false)`) in `reschedule_now`'s prologue, where the allocating
/// `balance_queues` now runs in process context instead of in the IRQ tick.
static BALANCE_DUE: AtomicBool = AtomicBool::new(false);

/// 调度器统计信息
pub struct SchedulerStats {
    pub total_switches: u64,
    pub total_ticks: u64,
    pub processes_created: u64,
    pub processes_terminated: u64,
}

impl SchedulerStats {
    pub fn new() -> Self {
        SchedulerStats {
            total_switches: 0,
            total_ticks: 0,
            processes_created: 0,
            processes_terminated: 0,
        }
    }

    pub fn print(&self) {
        klog!(Info, "=== Scheduler Statistics ===");
        klog!(Info, "Context switches: {}", self.total_switches);
        klog!(Info, "Total ticks:      {}", self.total_ticks);
        klog!(Info, "Processes created: {}", self.processes_created);
        klog!(Info, "Processes terminated: {}", self.processes_terminated);
    }
}

/// 调度器
pub struct Scheduler;

impl Scheduler {
    // ========================================================================
    // 内部辅助函数
    // ========================================================================

    /// Return the next runnable-lane entry immediately after `after`, wrapping
    /// at the end of `LANE_RUNNABLE`. Single O(log N) lookup on the
    /// lexicographically ordered `(lane, priority, pid)` map (#109 / #460);
    /// the caller imposes the hard PCB-visit bound.
    fn next_queue_entry<'a, T>(
        queue: &'a PriorityQueues<T>,
        after: Option<(Priority, Pid)>,
    ) -> Option<((Priority, Pid), &'a T)> {
        if queue.runnable_len() == 0 {
            return None;
        }
        if let Some((after_prio, after_pid)) = after {
            if let Some((&(_lane, prio, pid), pcb)) = queue
                .entries
                .range((
                    Excluded((LANE_RUNNABLE, after_prio, after_pid)),
                    Excluded((LANE_TIMED, 0, 0)),
                ))
                .next()
            {
                return Some(((prio, pid), pcb));
            }
        }
        queue
            .entries
            .range((LANE_RUNNABLE, 0, 0)..(LANE_TIMED, 0, 0))
            .next()
            .map(|(&(_lane, prio, pid), pcb)| ((prio, pid), pcb))
    }

    /// Classify a locked task into its scheduler lane (`LANE_RUNNABLE`,
    /// `LANE_TIMED`, or `LANE_BLOCKED`).
    ///
    /// Returns `None` on transient quota-lock contention so the caller leaves
    /// the entry conservatively runnable (or retries timed reconciliation).
    /// When `allow_on_cpu_park` is `false` (selector/reconcile paths), a live
    /// task that still holds `on_cpu == true` remains in `LANE_RUNNABLE` until
    /// switch-out (`prepare_switch_inner` sets `allow_on_cpu_park = true`).
    #[allow(clippy::too_many_arguments)]
    fn classify_task_lane_locked(
        proc: &Process,
        cpu: usize,
        now_tick: u64,
        now_ns: u64,
        mono_ns: u64,
        rt_now_ns: u64,
        probe_only: bool,
        allow_on_cpu_park: bool,
    ) -> Option<TaskLaneClassification> {
        if process::is_pending_irq_kill(proc.pid)
            || matches!(
                proc.state,
                ProcessState::Blocked
                    | ProcessState::Stopped
                    | ProcessState::Provisioning
                    | ProcessState::Zombie
                    | ProcessState::Terminated
            )
            || proc.is_sched_stopped()
        {
            return Some(TaskLaneClassification::Blocked);
        }
        if !allow_on_cpu_park && proc.on_cpu.load(Ordering::Acquire) {
            return Some(TaskLaneClassification::Runnable);
        }
        if let Some(wake_tick) = proc.active_sleep_deadline_at(now_tick, mono_ns) {
            if !probe_only {
                process::note_sleep_wake_tick(cpu, wake_tick);
            }
            let raw_sleep_tick = proc.sleep_until_tick.load(Ordering::Acquire);
            let real_sleep_tick =
                (raw_sleep_tick != 0 && now_tick < raw_sleep_tick).then_some(raw_sleep_tick);
            let sleep_ns = proc.sleep_until_ns.load(Ordering::Acquire);
            let sleep_mono_ns = (sleep_ns != 0 && mono_ns < sleep_ns).then_some(sleep_ns);
            return Some(TaskLaneClassification::Timed {
                sleep_tick: Some(wake_tick),
                real_sleep_tick,
                sleep_mono_ns,
                throttle_ns: None,
                rt_ns: None,
            });
        }
        if !proc.is_cgroup_throttle_exempt() {
            match cgroup::check_cpu_quota_eligibility_for_cpu(
                proc.cgroup_id,
                now_ns,
                (!probe_only).then_some(cpu),
            ) {
                cgroup::CpuQuotaEligibility::ThrottledUntil(until) => {
                    return Some(TaskLaneClassification::Timed {
                        sleep_tick: None,
                        real_sleep_tick: None,
                        sleep_mono_ns: None,
                        throttle_ns: Some(until),
                        rt_ns: None,
                    });
                }
                cgroup::CpuQuotaEligibility::Contended => {
                    if !probe_only {
                        cgroup::note_throttle_expiry_on_cpu(cpu, now_ns.saturating_add(TICK_NS));
                    }
                    return None;
                }
                cgroup::CpuQuotaEligibility::Eligible => {}
            }
        }
        if proc.sched_policy == sched_policy::SCHED_DEADLINE && proc.dl.is_throttled_at(now_ns) {
            if !probe_only {
                process::note_dl_replenish_ns(cpu, proc.dl.replenish_ns);
            }
            return Some(TaskLaneClassification::Timed {
                sleep_tick: None,
                real_sleep_tick: None,
                sleep_mono_ns: None,
                throttle_ns: Some(proc.dl.replenish_ns),
                rt_ns: None,
            });
        }
        if dispatch_class(proc, cpu, rt_now_ns).is_none() {
            let rt_deadline =
                sched_policy::rt_bandwidth_throttled_until_ns(cpu).unwrap_or_else(|| {
                    if sched_policy::rt_bandwidth_is_throttled(cpu, rt_now_ns) {
                        rt_now_ns.saturating_add(TICK_NS)
                    } else {
                        rt_now_ns.max(1)
                    }
                });
            return Some(TaskLaneClassification::Timed {
                sleep_tick: None,
                real_sleep_tick: None,
                sleep_mono_ns: None,
                throttle_ns: None,
                rt_ns: Some(rt_deadline),
            });
        }
        Some(TaskLaneClassification::Runnable)
    }

    /// Park an already-locked task currently in `LANE_RUNNABLE` on `cpu` into
    /// `LANE_BLOCKED` or `LANE_TIMED` with zero heap allocation, publishing the
    /// updated `nr_running` (`queue.runnable_len()`) to `steal_hint`.
    ///
    /// Must be called while holding BOTH `READY_QUEUE[cpu]` AND the task's PCB
    /// lock so no concurrent waker can publish `pid` before its lane move.
    fn park_locked_task_in_queue(
        queue: &mut ReadyQueues,
        cpu: usize,
        pid: Pid,
        priority_hint: Option<Priority>,
        classification: TaskLaneClassification,
        pre_epochs: PreParkEpochs,
    ) -> bool {
        if cpu >= max_cpus() || steal_hint::hint().queue_cpu(pid) != Some(cpu) {
            return false;
        }
        let target_lane = match classification {
            TaskLaneClassification::Runnable => return false,
            TaskLaneClassification::Blocked => LANE_BLOCKED,
            TaskLaneClassification::Timed { .. } => LANE_TIMED,
        };
        let prio = match priority_hint {
            Some(p) if queue.bucket_in_lane(LANE_RUNNABLE, p).contains_key(&pid) => p,
            _ => {
                let Some(found) = queue
                    .iter_lane(LANE_RUNNABLE)
                    .find_map(|(p, b)| b.contains_key(&pid).then_some(p))
                else {
                    return false;
                };
                found
            }
        };
        let was_empty_parked = match target_lane {
            LANE_BLOCKED => queue.blocked_len() == 0,
            LANE_TIMED => queue.timed_len() == 0,
            _ => false,
        };
        if !queue.move_lane(LANE_RUNNABLE, target_lane, prio, pid) {
            return false;
        }
        // SAFETY: caller holds `READY_QUEUE[cpu]`.
        let state = unsafe { &mut *PARKED_RECONCILE_STATE[cpu].0.get() };
        if was_empty_parked {
            if target_lane == LANE_BLOCKED {
                state.blocked_cursor = None;
                state.blocked_sweep_contended = false;
                state.blocked_priority_contended = false;
                state.synced_blocked_epoch = pre_epochs.blocked;
                state.synced_priority_blocked_epoch = pre_epochs.priority_blocked;
            } else if target_lane == LANE_TIMED {
                state.timed_cursor = None;
                state.timed_sweep_contended = false;
                state.timed_priority_contended = false;
                state.synced_timed_epoch = pre_epochs.timed;
                state.synced_priority_timed_epoch = pre_epochs.priority_timed;
                state.clear_timed_watermarks();
            }
        }
        if let TaskLaneClassification::Timed {
            sleep_tick,
            real_sleep_tick,
            sleep_mono_ns,
            throttle_ns,
            rt_ns,
        } = classification
        {
            state.record_timed_watermark(
                sleep_tick,
                real_sleep_tick,
                sleep_mono_ns,
                throttle_ns,
                rt_ns,
            );
        }
        Self::mark_queue_mutated(cpu);
        steal_hint::hint().set_runnable_len(cpu, queue.runnable_len());
        true
    }

    /// Synchronize `queue`'s active runnable index (`LANE_RUNNABLE`) against
    /// lock-free wake publications (`wake_ring`), timed/throttled expiries
    /// (`LANE_TIMED`), and rare ring-overflow reconciliations (`LANE_BLOCKED`).
    ///
    /// Runs strictly under `READY_QUEUE[cpu]` with zero heap allocation and
    /// bounded IRQ-off visit work (`<= SELECT_VISIT_BUDGET` per parked lane).
    /// Returns `true` if a bounded reconciliation sweep is still in progress
    /// or encountered transient contention (requiring another scheduling pass).
    #[allow(clippy::too_many_arguments)]
    fn sync_runnable_index_locked(
        queue: &mut ReadyQueues,
        cpu: usize,
        now_tick: u64,
        now_ns: u64,
        mono_ns: u64,
        rt_now_ns: u64,
        probe_only: bool,
    ) -> bool {
        let mut pids = [0; steal_hint::WAKE_HINT_SLOTS];
        Self::sync_runnable_index_with_wakes(
            queue,
            cpu,
            now_tick,
            now_ns,
            mono_ns,
            rt_now_ns,
            cgroup::cpu_eligibility_epoch(),
            probe_only,
            &mut pids,
        )
        .0
    }

    /// Return the same batch to the picker that was used to unpark tasks.
    /// Probes (including migration, stealing and load queries) leave it live.
    #[allow(clippy::too_many_arguments)]
    fn sync_runnable_index_with_wakes(
        queue: &mut ReadyQueues,
        cpu: usize,
        now_tick: u64,
        now_ns: u64,
        mono_ns: u64,
        rt_now_ns: u64,
        cgroup_elig_epoch: Option<u64>,
        probe_only: bool,
        wake_pids: &mut [Pid; steal_hint::WAKE_HINT_SLOTS],
    ) -> (bool, usize, bool) {
        if cpu >= max_cpus() {
            return (false, 0, false);
        }
        let hint = steal_hint::hint();
        // SAFETY: caller holds `READY_QUEUE[cpu]`.
        let state = unsafe { &mut *PARKED_RECONCILE_STATE[cpu].0.get() };
        let mut mutated = false;
        let mut incomplete = false;
        let mut timed_priority_pending = false;
        let mut blocked_priority_pending = false;

        // 1. O(k) fast path: drain per-CPU lock-free wake ring and unpark
        //    explicitly woken PIDs unconditionally (zero PCB lock required so
        //    concurrent wakers still holding PCB lock can never lose a wake).
        let (wake_count, ring_overflow) = if probe_only {
            (hint.peek_wake_hints(cpu, wake_pids), false)
        } else {
            hint.drain_wake_hints_with_overflow(cpu, wake_pids)
        };
        if ring_overflow {
            hint.mark_overflow_reconcile(cpu);
        }
        if wake_count > 0 && queue.parked_len() > 0 {
            for &pid in wake_pids.iter().take(wake_count) {
                if pid != 0 && queue.unpark_pid(pid) > 0 {
                    mutated = true;
                }
            }
        }

        // 2. Bounded reconciliation of `LANE_TIMED` when a sleep deadline or
        //    quota/DL/RT replenishment epoch has fired (or an active sweep is
        //    in progress). Skipped in O(1) when no timed tasks exist or no
        //    deadline has been reached.
        let live_timed_epoch = hint.reconcile_timed_epoch(cpu);
        let live_prio_timed_epoch = hint.reconcile_priority_timed_epoch(cpu);
        if queue.timed_len() == 0 {
            state.clear_timed_watermarks();
            state.synced_timed_epoch = live_timed_epoch;
            state.synced_priority_timed_epoch = live_prio_timed_epoch;
        } else {
            let timed_deadline_due_now =
                state.timed_deadline_due(now_tick, now_ns, mono_ns, rt_now_ns);
            let timed_needed = state.timed_cursor.is_some()
                || state.timed_priority_restart_needed
                || state.synced_timed_epoch != live_timed_epoch
                || state.synced_priority_timed_epoch != live_prio_timed_epoch
                || timed_deadline_due_now;
            if timed_needed {
                let rt_throttled_now = sched_policy::rt_bandwidth_is_throttled(cpu, rt_now_ns);
                let rt_bw_epoch_now = sched_policy::rt_bandwidth_eligibility_epoch(cpu);
                let prio_overflow_now = hint.priority_overflow_epoch(cpu);
                let need_priority_timed_now = state.timed_priority_restart_needed
                    || state.synced_priority_timed_epoch != live_prio_timed_epoch
                    || timed_deadline_due_now
                    || prio_overflow_now.is_none();
                let elig_invalidated_entry = state.timed_cursor.is_some()
                    && ((!state.timed_sweep_includes_priority && need_priority_timed_now)
                        || (state.timed_sweep_includes_priority
                            && ((state.timed_sweep_rt_throttled && !rt_throttled_now)
                                || state.timed_sweep_rt_bw_epoch != rt_bw_epoch_now
                                || (state.sweep_next_real_sleep_tick != 0
                                    && now_tick >= state.sweep_next_real_sleep_tick)
                                || (state.sweep_next_sleep_mono_ns != 0
                                    && mono_ns >= state.sweep_next_sleep_mono_ns)
                                || (state.sweep_next_throttle_ns != 0
                                    && now_ns >= state.sweep_next_throttle_ns)
                                || state.timed_sweep_prio_overflow_epoch.is_none()
                                || prio_overflow_now != state.timed_sweep_prio_overflow_epoch
                                || state.timed_sweep_cgroup_elig_epoch.is_none()
                                || cgroup_elig_epoch != state.timed_sweep_cgroup_elig_epoch)));
                if elig_invalidated_entry {
                    // Restart from priority 0 on genuine RT/DL/sleep/cgroup
                    // eligibility transitions or an evicted priority wake
                    // (never on Fair wake-ring overflow or synthetic 1-tick polling).
                    state.timed_cursor = None;
                }
                if state.timed_cursor.is_none() {
                    let include_priority = need_priority_timed_now || elig_invalidated_entry;
                    state.timed_sweep_target_epoch = live_timed_epoch;
                    state.timed_sweep_target_prio_epoch = live_prio_timed_epoch;
                    state.timed_sweep_includes_priority = include_priority;
                    if include_priority {
                        state.timed_priority_restart_needed = false;
                    }
                    state.timed_sweep_contended = false;
                    state.timed_priority_contended = false;
                    state.timed_sweep_rt_throttled = rt_throttled_now;
                    state.timed_sweep_rt_bw_epoch = rt_bw_epoch_now;
                    state.timed_sweep_cgroup_elig_epoch = cgroup_elig_epoch;
                    state.timed_sweep_prio_overflow_epoch = prio_overflow_now;
                    state.sweep_next_sleep_tick = 0;
                    state.sweep_next_real_sleep_tick = 0;
                    state.sweep_next_sleep_mono_ns = 0;
                    state.sweep_next_throttle_ns = 0;
                    state.sweep_next_rt_ns = 0;
                }
                let mut moves = [(0u8, 0u8, 0usize); SELECT_VISIT_BUDGET];
                let mut move_len = 0usize;
                let mut last_key: Option<ReadyMapKey> = None;
                let mut reached_end = true;
                let bounds = match state.timed_cursor {
                    Some((ap, apid)) => (
                        Excluded((LANE_TIMED, ap, apid)),
                        Excluded((LANE_BLOCKED, 0, 0)),
                    ),
                    None if state.timed_sweep_includes_priority => {
                        (Included((LANE_TIMED, 0, 0)), Excluded((LANE_BLOCKED, 0, 0)))
                    }
                    None => (
                        Included((LANE_TIMED, 100, 0)),
                        Excluded((LANE_BLOCKED, 0, 0)),
                    ),
                };
                for (visited, (&(_lane, prio, pid), pcb)) in queue.entries.range(bounds).enumerate()
                {
                    if visited >= SELECT_VISIT_BUDGET {
                        reached_end = false;
                        break;
                    }
                    last_key = Some((prio, pid));
                    let Some(mut proc) = pcb.try_lock() else {
                        state.timed_sweep_contended = true;
                        incomplete = true;
                        if prio < 100 {
                            state.timed_priority_contended = true;
                            timed_priority_pending = true;
                        }
                        continue;
                    };
                    // Always record sleep/throttle/DL deadlines when scanning
                    // `LANE_TIMED` (`probe_only = false` for deadline notes) so
                    // `NO_HZ_IDLE` never drops a wakeup timer even during a
                    // `probe_only` pass.
                    match Self::classify_task_lane_locked(
                        &proc, cpu, now_tick, now_ns, mono_ns, rt_now_ns, false, false,
                    ) {
                        None => {
                            state.timed_sweep_contended = true;
                            incomplete = true;
                            if prio < 100 {
                                state.timed_priority_contended = true;
                                timed_priority_pending = true;
                            }
                        }
                        Some(TaskLaneClassification::Runnable) => {
                            if probe_only {
                                state.timed_sweep_contended = true;
                                incomplete = true;
                                if prio < 100 {
                                    state.timed_priority_contended = true;
                                    timed_priority_pending = true;
                                }
                            } else if proc.sleep_until_tick.load(Ordering::Acquire) != 0
                                || proc.sleep_until_ns.load(Ordering::Acquire) != 0
                            {
                                proc.clear_sleep_deadlines_locked(now_tick);
                                if proc.sched_policy == sched_policy::SCHED_DEADLINE {
                                    proc.dl.needs_cbs_wakeup = true;
                                }
                            }
                            if move_len < moves.len() {
                                moves[move_len] = (LANE_RUNNABLE, prio, pid);
                                move_len += 1;
                            }
                        }
                        Some(TaskLaneClassification::Blocked) => {
                            if move_len < moves.len() {
                                moves[move_len] = (LANE_BLOCKED, prio, pid);
                                move_len += 1;
                            }
                        }
                        Some(TaskLaneClassification::Timed {
                            sleep_tick,
                            real_sleep_tick,
                            sleep_mono_ns,
                            throttle_ns,
                            rt_ns,
                        }) => {
                            state.record_sweep_watermark(
                                sleep_tick,
                                real_sleep_tick,
                                sleep_mono_ns,
                                throttle_ns,
                                rt_ns,
                            );
                        }
                    }
                }
                for &(to_lane, prio, pid) in &moves[..move_len] {
                    if queue.move_lane(LANE_TIMED, to_lane, prio, pid) {
                        mutated = true;
                    }
                }
                let latest_timed = hint.reconcile_timed_epoch(cpu);
                let latest_prio_timed = hint.reconcile_priority_timed_epoch(cpu);
                let epoch_changed = latest_timed != state.timed_sweep_target_epoch;
                let tick_after = kernel_core::get_ticks();
                let now_ns_after = tick_after.saturating_mul(TICK_NS);
                let mono_ns_after = kernel_core::time::monotonic_ns();
                let rt_now_after = sched_policy::rt_clock_now_ns(mono_ns_after, now_ns_after);
                let rt_throttled_after = sched_policy::rt_bandwidth_is_throttled(cpu, rt_now_after);
                let rt_bw_epoch_after = sched_policy::rt_bandwidth_eligibility_epoch(cpu);
                let prio_overflow_after = hint.priority_overflow_epoch(cpu);
                let has_priority_timed = queue
                    .entries
                    .range((LANE_TIMED, 0, 0)..(LANE_TIMED, 100, 0))
                    .next()
                    .is_some();
                if state.timed_sweep_includes_priority {
                    let elig_invalidated_exit = (state.timed_sweep_rt_throttled
                        && !rt_throttled_after)
                        || state.timed_sweep_rt_bw_epoch != rt_bw_epoch_after
                        || (state.sweep_next_real_sleep_tick != 0
                            && tick_after >= state.sweep_next_real_sleep_tick)
                        || (state.sweep_next_sleep_mono_ns != 0
                            && mono_ns_after >= state.sweep_next_sleep_mono_ns)
                        || (state.sweep_next_throttle_ns != 0
                            && now_ns_after >= state.sweep_next_throttle_ns)
                        || state.timed_sweep_prio_overflow_epoch.is_none()
                        || prio_overflow_after != state.timed_sweep_prio_overflow_epoch
                        || state.timed_sweep_cgroup_elig_epoch.is_none()
                        || cgroup::cpu_eligibility_epoch() != state.timed_sweep_cgroup_elig_epoch;
                    let prio_prefix_clean =
                        !state.timed_priority_contended && !elig_invalidated_exit;
                    if reached_end {
                        let prio_contended = state.timed_priority_contended;
                        let clean = !state.timed_sweep_contended
                            && !epoch_changed
                            && !elig_invalidated_exit;
                        state.timed_cursor = None;
                        state.timed_sweep_contended = false;
                        state.timed_priority_contended = false;
                        if prio_prefix_clean {
                            // Always merge scanned priority deadline minima into
                            // persistent watermarks before acknowledging the
                            // priority epoch so shortened deadlines cannot be
                            // discarded if `!clean` triggers a Fair-only retry.
                            state.fold_sweep_watermarks_into_earliest();
                            state.synced_priority_timed_epoch = latest_prio_timed;
                        }
                        if clean {
                            state.synced_timed_epoch = state.timed_sweep_target_epoch;
                            state.earliest_sleep_tick = state.sweep_next_sleep_tick;
                            state.earliest_sleep_mono_ns = state.sweep_next_sleep_mono_ns;
                            state.earliest_throttle_ns = state.sweep_next_throttle_ns;
                            state.earliest_rt_ns = state.sweep_next_rt_ns;
                        } else {
                            incomplete = true;
                            if prio_contended || (elig_invalidated_exit && has_priority_timed) {
                                state.timed_priority_restart_needed = true;
                                timed_priority_pending = true;
                            }
                        }
                    } else {
                        incomplete = true;
                        if elig_invalidated_exit {
                            state.timed_cursor = None;
                            state.timed_sweep_contended = false;
                            state.timed_priority_contended = false;
                            if has_priority_timed {
                                state.timed_priority_restart_needed = true;
                                timed_priority_pending = true;
                            }
                        } else if state.timed_priority_contended {
                            // A priority entry (< 100) hit contention earlier in
                            // this sweep; restart cleanly from the beginning on
                            // the next pass before dispatching any lower-priority task.
                            state.timed_cursor = None;
                            state.timed_sweep_contended = false;
                            state.timed_priority_contended = false;
                            state.timed_priority_restart_needed = true;
                            timed_priority_pending = true;
                        } else {
                            state.timed_cursor = last_key;
                            if last_key.is_some_and(|(p, _)| p < 100) {
                                timed_priority_pending = true;
                            } else if prio_prefix_clean {
                                state.fold_sweep_watermarks_into_earliest();
                                state.synced_priority_timed_epoch = latest_prio_timed;
                            }
                        }
                    }
                } else {
                    // Fair-only overflow sweep starting at priority 100: never
                    // overwrite `< 100` earliest watermarks and never trigger
                    // priority-pending retries unless a real priority timed
                    // event arrived mid-sweep.
                    let prio_timed_arrived = latest_prio_timed != state.synced_priority_timed_epoch
                        || state.timed_deadline_due(
                            tick_after,
                            now_ns_after,
                            mono_ns_after,
                            rt_now_after,
                        )
                        || prio_overflow_after.is_none();
                    if prio_timed_arrived {
                        state.timed_cursor = None;
                        state.timed_sweep_contended = false;
                        state.timed_priority_contended = false;
                        incomplete = true;
                        if has_priority_timed {
                            state.timed_priority_restart_needed = true;
                            timed_priority_pending = true;
                        }
                    } else if reached_end {
                        let clean = !state.timed_sweep_contended && !epoch_changed;
                        state.timed_cursor = None;
                        state.timed_sweep_contended = false;
                        state.timed_priority_contended = false;
                        if clean {
                            state.synced_timed_epoch = state.timed_sweep_target_epoch;
                            state.fold_sweep_watermarks_into_earliest();
                        } else {
                            incomplete = true;
                        }
                    } else {
                        incomplete = true;
                        state.timed_cursor = last_key;
                    }
                }
            }
        }

        // 3. Bounded reconciliation of `LANE_BLOCKED` ONLY on rare wake-ring
        //    overflow (>64 simultaneous unconsumed wakes) or explicit bulk
        //    reconcile. Zero cost in steady state even with thousands of
        //    blocked threads.
        let live_blocked_epoch = hint.reconcile_blocked_epoch(cpu);
        let live_prio_blocked_epoch = hint.reconcile_priority_blocked_epoch(cpu);
        if queue.blocked_len() == 0 {
            state.blocked_cursor = None;
            state.blocked_sweep_contended = false;
            state.blocked_priority_contended = false;
            state.synced_blocked_epoch = live_blocked_epoch;
            state.synced_priority_blocked_epoch = live_prio_blocked_epoch;
        } else if state.blocked_cursor.is_some()
            || state.synced_blocked_epoch != live_blocked_epoch
            || state.synced_priority_blocked_epoch != live_prio_blocked_epoch
        {
            let blocked_prio_overflow_now = hint.priority_overflow_epoch(cpu);
            let need_priority_blocked_now = state.synced_priority_blocked_epoch
                != live_prio_blocked_epoch
                || blocked_prio_overflow_now.is_none();
            if state.blocked_cursor.is_some()
                && ((!state.blocked_sweep_includes_priority && need_priority_blocked_now)
                    || (state.blocked_sweep_includes_priority
                        && (state.blocked_sweep_prio_overflow_epoch.is_none()
                            || blocked_prio_overflow_now
                                != state.blocked_sweep_prio_overflow_epoch)))
            {
                state.blocked_cursor = None;
            }
            if state.blocked_cursor.is_none() {
                state.blocked_sweep_target_epoch = live_blocked_epoch;
                state.blocked_sweep_target_prio_epoch = live_prio_blocked_epoch;
                state.blocked_sweep_includes_priority = need_priority_blocked_now;
                state.blocked_sweep_contended = false;
                state.blocked_priority_contended = false;
                state.blocked_sweep_prio_overflow_epoch = blocked_prio_overflow_now;
            }
            let mut moves = [(0u8, 0u8, 0usize); SELECT_VISIT_BUDGET];
            let mut move_len = 0usize;
            let mut last_key: Option<ReadyMapKey> = None;
            let mut reached_end = true;
            let bounds = match state.blocked_cursor {
                Some((ap, apid)) => (
                    Excluded((LANE_BLOCKED, ap, apid)),
                    Included((LANE_BLOCKED, Priority::MAX, Pid::MAX)),
                ),
                None if state.blocked_sweep_includes_priority => (
                    Included((LANE_BLOCKED, 0, 0)),
                    Included((LANE_BLOCKED, Priority::MAX, Pid::MAX)),
                ),
                None => (
                    Included((LANE_BLOCKED, 100, 0)),
                    Included((LANE_BLOCKED, Priority::MAX, Pid::MAX)),
                ),
            };
            for (visited, (&(_lane, prio, pid), pcb)) in queue.entries.range(bounds).enumerate() {
                if visited >= SELECT_VISIT_BUDGET {
                    reached_end = false;
                    break;
                }
                last_key = Some((prio, pid));
                let Some(proc) = pcb.try_lock() else {
                    state.blocked_sweep_contended = true;
                    incomplete = true;
                    if prio < 100 {
                        state.blocked_priority_contended = true;
                        blocked_priority_pending = true;
                    }
                    continue;
                };
                match Self::classify_task_lane_locked(
                    &proc, cpu, now_tick, now_ns, mono_ns, rt_now_ns, false, false,
                ) {
                    None => {
                        state.blocked_sweep_contended = true;
                        incomplete = true;
                        if prio < 100 {
                            state.blocked_priority_contended = true;
                            blocked_priority_pending = true;
                        }
                    }
                    Some(TaskLaneClassification::Runnable) => {
                        if move_len < moves.len() {
                            moves[move_len] = (LANE_RUNNABLE, prio, pid);
                            move_len += 1;
                        }
                    }
                    Some(TaskLaneClassification::Timed {
                        sleep_tick,
                        real_sleep_tick,
                        sleep_mono_ns,
                        throttle_ns,
                        rt_ns,
                    }) => {
                        state.record_timed_watermark(
                            sleep_tick,
                            real_sleep_tick,
                            sleep_mono_ns,
                            throttle_ns,
                            rt_ns,
                        );
                        if move_len < moves.len() {
                            moves[move_len] = (LANE_TIMED, prio, pid);
                            move_len += 1;
                        }
                    }
                    Some(TaskLaneClassification::Blocked) => {}
                }
            }
            for &(to_lane, prio, pid) in &moves[..move_len] {
                if queue.move_lane(LANE_BLOCKED, to_lane, prio, pid) {
                    mutated = true;
                }
            }
            let latest_blocked = hint.reconcile_blocked_epoch(cpu);
            let latest_prio_blocked = hint.reconcile_priority_blocked_epoch(cpu);
            let blocked_prio_overflow_after = hint.priority_overflow_epoch(cpu);
            let has_priority_blocked = queue
                .entries
                .range((LANE_BLOCKED, 0, 0)..(LANE_BLOCKED, 100, 0))
                .next()
                .is_some();
            if state.blocked_sweep_includes_priority {
                let blocked_prio_invalidated = state.blocked_sweep_prio_overflow_epoch.is_none()
                    || blocked_prio_overflow_after != state.blocked_sweep_prio_overflow_epoch;
                let prio_prefix_clean = !state.blocked_priority_contended
                    && !blocked_prio_invalidated
                    && latest_prio_blocked == state.blocked_sweep_target_prio_epoch;
                if reached_end {
                    let prio_contended = state.blocked_priority_contended;
                    let prio_epoch_changed =
                        latest_prio_blocked != state.blocked_sweep_target_prio_epoch;
                    let clean = !state.blocked_sweep_contended
                        && latest_blocked == state.blocked_sweep_target_epoch
                        && !prio_epoch_changed
                        && !blocked_prio_invalidated;
                    state.blocked_cursor = None;
                    state.blocked_sweep_contended = false;
                    state.blocked_priority_contended = false;
                    if prio_prefix_clean {
                        state.synced_priority_blocked_epoch = state.blocked_sweep_target_prio_epoch;
                    }
                    if clean {
                        state.synced_blocked_epoch = state.blocked_sweep_target_epoch;
                    } else {
                        incomplete = true;
                        if prio_contended
                            || ((blocked_prio_invalidated || prio_epoch_changed)
                                && has_priority_blocked)
                        {
                            blocked_priority_pending = true;
                        }
                    }
                } else {
                    incomplete = true;
                    if blocked_prio_invalidated {
                        state.blocked_cursor = None;
                        state.blocked_sweep_contended = false;
                        state.blocked_priority_contended = false;
                        if has_priority_blocked {
                            blocked_priority_pending = true;
                        }
                    } else if state.blocked_priority_contended {
                        state.blocked_cursor = None;
                        state.blocked_sweep_contended = false;
                        state.blocked_priority_contended = false;
                        blocked_priority_pending = true;
                    } else {
                        state.blocked_cursor = last_key;
                        if last_key.is_some_and(|(p, _)| p < 100) {
                            blocked_priority_pending = true;
                        } else if prio_prefix_clean {
                            state.synced_priority_blocked_epoch =
                                state.blocked_sweep_target_prio_epoch;
                        }
                    }
                }
            } else {
                // Fair-only overflow sweep starting at priority 100: never
                // stall priority dispatch unless a real priority blocked
                // reconcile event arrived mid-sweep.
                let prio_blocked_arrived = latest_prio_blocked
                    != state.synced_priority_blocked_epoch
                    || blocked_prio_overflow_after.is_none();
                if prio_blocked_arrived {
                    state.blocked_cursor = None;
                    state.blocked_sweep_contended = false;
                    state.blocked_priority_contended = false;
                    incomplete = true;
                    if has_priority_blocked {
                        blocked_priority_pending = true;
                    }
                } else if reached_end {
                    let clean = !state.blocked_sweep_contended
                        && latest_blocked == state.blocked_sweep_target_epoch;
                    state.blocked_cursor = None;
                    state.blocked_sweep_contended = false;
                    state.blocked_priority_contended = false;
                    if clean {
                        state.synced_blocked_epoch = state.blocked_sweep_target_epoch;
                    } else {
                        incomplete = true;
                    }
                } else {
                    incomplete = true;
                    state.blocked_cursor = last_key;
                }
            }
        }

        if mutated {
            Self::mark_queue_mutated(cpu);
        }
        hint.set_runnable_len(cpu, queue.runnable_len());
        if !incomplete {
            hint.clear_pending_reconcile_if_synced(
                cpu,
                state.synced_blocked_epoch,
                state.synced_priority_blocked_epoch,
                state.synced_timed_epoch,
                state.synced_priority_timed_epoch,
            );
        }
        (
            incomplete,
            wake_count,
            timed_priority_pending || blocked_priority_pending,
        )
    }

    /// Advance one persistent, bounded window over a queue.
    ///
    /// This contains the cursor/epoch contract shared by production selection
    /// and the allocation-light executable probes. `visit` decides whether an
    /// observed value is runnable; every callback invocation consumes exactly
    /// one unit of the hard visit budget.
    fn scan_queue_window<T, F>(
        queue: &PriorityQueues<T>,
        cursor: &mut SelectionCursorState,
        queue_epoch: u64,
        visit_budget: usize,
        mut visit: F,
    ) -> (usize, bool)
    where
        F: FnMut((Priority, Pid), &T),
    {
        let mut visited = 0usize;
        let mut complete_cycle = false;

        if cursor.observed_epoch != queue_epoch {
            cursor.observed_epoch = queue_epoch;
            cursor.cycle_start = None;
        }

        if let Some((priority, pid)) = cursor.cycle_start {
            if !queue.bucket(priority).contains_key(&pid) {
                cursor.cycle_start = None;
            }
        }

        while visited < visit_budget {
            let Some((key, value)) = Self::next_queue_entry(queue, cursor.after) else {
                complete_cycle = true;
                break;
            };
            if cursor.cycle_start == Some(key) {
                complete_cycle = true;
                break;
            }
            if cursor.cycle_start.is_none() {
                cursor.cycle_start = Some(key);
            }
            cursor.after = Some(key);
            visited += 1;
            visit(key, value);
        }

        // A successor peek proves exact-budget completion without consuming an
        // extra PCB observation.
        if !complete_cycle && visited == visit_budget {
            complete_cycle = Self::next_queue_entry(queue, cursor.after)
                .map(|(entry, _)| Some(entry) == cursor.cycle_start)
                .unwrap_or(true);
        }
        if complete_cycle {
            cursor.cycle_start = None;
        }
        (visited, complete_cycle)
    }

    /// Bounded unified selection core with strict RT precedence and EEVDF fair selection.
    fn select_next_with_cursor(
        queue: &mut ReadyQueues,
        target_cpu: usize,
        skip_pid: Option<Pid>,
        cursor: &mut SelectionCursorState,
        queue_epoch: u64,
        visit_budget: usize,
    ) -> SelectionResult {
        Self::select_next_with_cursor_in_queue(
            queue,
            None,
            target_cpu,
            skip_pid,
            cursor,
            queue_epoch,
            visit_budget,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_next_with_cursor_in_queue(
        queue: &mut ReadyQueues,
        queue_cpu: Option<usize>,
        target_cpu: usize,
        skip_pid: Option<Pid>,
        cursor: &mut SelectionCursorState,
        queue_epoch: u64,
        visit_budget: usize,
        probe_only: bool,
        current_fair: Option<CurrentFairContribution>,
    ) -> SelectionResult {
        let now_tick = kernel_core::get_ticks();
        let now_ns = now_tick.saturating_mul(TICK_NS);
        let mono_ns = kernel_core::time::monotonic_ns();
        let rt_now_ns_entry = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
        let mut transient_reject = false;
        // Sample cgroup CPU eligibility epoch strictly BEFORE reconciling
        // parked lanes so a thaw or quota relaxation landing between
        // `sync_runnable_index_with_wakes()` and selection still triggers
        // retry and unparks newly eligible higher-priority tasks.
        let cgroup_elig_epoch_before = cgroup::cpu_eligibility_epoch();
        let prio_overflow_epoch_before =
            queue_cpu.and_then(|cpu| steal_hint::hint().priority_overflow_epoch(cpu));

        // Reconcile lock-free wake publications and timed/throttled expiries
        // into `LANE_RUNNABLE` before scanning so newly woken tasks are found
        // in O(1) while blocked/sleeping/throttled residents stay off the hot
        // runnable scan path (#460 / sched-3).
        let mut wake_hints = [0; steal_hint::WAKE_HINT_SLOTS];
        let (incomplete_reconcile, hint_count, timed_priority_pending) =
            if let Some(cpu) = queue_cpu {
                Self::sync_runnable_index_with_wakes(
                    queue,
                    cpu,
                    now_tick,
                    now_ns,
                    mono_ns,
                    rt_now_ns_entry,
                    cgroup_elig_epoch_before,
                    probe_only,
                    &mut wake_hints,
                )
            } else {
                (false, 0, false)
            };
        if incomplete_reconcile {
            transient_reject = true;
            cursor.scan_epochs_valid = false;
        }
        let local_pick_entry = !probe_only || queue_cpu.is_none_or(|cpu| cpu == target_cpu);
        if local_pick_entry && timed_priority_pending {
            // Preserve `cursor.priority_resume`: if reconciliation unparked a
            // `< 100` task into `LANE_RUNNABLE`, `queue.priority_mutation_seq`
            // already incremented and `PriorityResume` validation will restart
            // automatically; otherwise an unrelated parked-sweep retry keeps
            // validated runnable forward progress intact.
            cursor.deferred_idle = None;
            cursor.cycle_start = None;
            cursor.scan_epochs_valid = false;
            if let Some(cpu) = queue_cpu.filter(|_| !probe_only) {
                for &wake in &wake_hints[..hint_count] {
                    steal_hint::hint().repush_wake_hint(cpu, wake);
                }
            }
            return SelectionResult {
                priority_retry: true,
                visited: SELECT_VISIT_BUDGET,
                transient_reject: true,
                ..Default::default()
            };
        }
        let queue_epoch = match queue_cpu {
            Some(cpu) if cpu < max_cpus() && incomplete_reconcile => {
                QUEUE_MUTATION_EPOCH[cpu].load(Ordering::Acquire)
            }
            Some(cpu) if cpu < max_cpus() => QUEUE_MUTATION_EPOCH[cpu]
                .load(Ordering::Acquire)
                .max(queue_epoch),
            _ => queue_epoch,
        };

        // Sync per-CPU EEVDF fair and idle virtual clocks if operating on a physical ready queue.
        let (fallback_avg, mut fallback_idle_avg) = match queue_cpu {
            Some(cpu) if cpu < max_cpus() => {
                // SAFETY: caller holds READY_QUEUE[cpu] lock.
                let rq = unsafe { &mut *EEVDF_RQ_STATE[cpu].0.get() };
                let atomic_avg = read_avg_vruntime_atomic(cpu);
                if sched_policy::vruntime_before(rq.avg_vruntime, atomic_avg) {
                    rq.avg_vruntime = atomic_avg;
                }
                let atomic_idle_avg = read_idle_avg_vruntime_atomic(cpu);
                if sched_policy::vruntime_before(rq.idle_avg_vruntime, atomic_idle_avg) {
                    rq.idle_avg_vruntime = atomic_idle_avg;
                }
                (rq.avg_vruntime, rq.idle_avg_vruntime)
            }
            _ => (0, 0),
        };

        // Track whether this cycle observed every entry with `probe_only == false`
        // so `finish_*_full_scan` can never clear overflow after a `probe_only`
        // pass skipped deadline recording. Do NOT reset `cursor.after = None` when
        // RT buckets are non-empty, or a single blocked RT task would starve Fair
        // tasks past index `SELECT_VISIT_BUDGET - 1`.
        let starting_fresh_cycle =
            cursor.cycle_start.is_none() || cursor.observed_epoch != queue_epoch;
        if probe_only || incomplete_reconcile {
            cursor.scan_epochs_valid = false;
        } else if starting_fresh_cycle {
            if let Some(cpu) = queue_cpu {
                cursor.sleep_scan_epoch = process::begin_sleep_full_scan(cpu);
                cursor.throttle_scan_epoch = cgroup::begin_throttle_full_scan(cpu);
                cursor.dl_scan_epoch = process::begin_dl_full_scan(cpu);
                cursor.scan_epochs_valid = true;
            } else {
                cursor.scan_epochs_valid = false;
            }
        }

        // The bounded cursor keeps making progress across every bucket,
        // including stale keys and PI fallback. Extra class and wake probes
        // must not inflate the cursor's coverage or certify a partial scan.
        let mut observed: [Option<(SchedCandidate, bool)>; SELECT_VISIT_BUDGET] =
            [const { None }; SELECT_VISIT_BUDGET];
        let mut observed_len = 0usize;
        let mut placed_fair: [(i64, u64); SELECT_VISIT_BUDGET] = [(0, 0); SELECT_VISIT_BUDGET];
        let mut placed_len = 0usize;
        let mut placed_idle: [(i64, u64); SELECT_VISIT_BUDGET] = [(0, 0); SELECT_VISIT_BUDGET];
        let mut placed_idle_len = 0usize;
        let mut overflow_best: Option<SchedCandidate> = None;
        let note_throttle_cpu = if probe_only { None } else { queue_cpu };

        // Drain any per-CPU deferred cgroup execution debt BEFORE the
        // priority scan so a higher-priority DL sibling
        // sharing a constrained ancestor never bypasses uncommitted quota
        // consumption from a blocked or sleeping peer, and run a bounded
        // independent overflow recovery pass whenever the 8-slot tracker has
        // overflowed so overflow clears cleanly after one uncontended sweep.
        if let Some(cpu) = note_throttle_cpu {
            let debt_drain = sched_policy::drain_deferred_cgroup_debt_for_cpu(cpu, now_ns, TICK_NS);
            if debt_drain.any_deferred_or_contended {
                transient_reject = true;
                cursor.scan_epochs_valid = false;
            }
            if debt_drain.overflow_active {
                let rec_step = sched_policy::advance_non_wrapping_recovery(
                    &mut cursor.debt_recovery,
                    debt_drain.overflow_epoch,
                    queue_epoch,
                    SELECT_VISIT_BUDGET,
                    |after| match after {
                        Some(after_key) => queue
                            .entries
                            .range((Bound::Excluded(after_key), Bound::Unbounded))
                            .next()
                            .map(|(&k, pcb)| (k, pcb)),
                        None => queue.entries.range(..).next().map(|(&k, pcb)| (k, pcb)),
                    },
                    |key, pcb| match pcb.try_lock() {
                        None => false,
                        Some(mut proc) => {
                            if sched_policy::has_pending_cgroup_debt(&proc) {
                                match sched_policy::retry_cgroup_exec_debt_locked(&mut proc, now_ns)
                                {
                                    cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                                        sched_policy::record_deferred_cgroup_debt(cpu, key.2);
                                        false
                                    }
                                    cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                                        sched_policy::record_deferred_cgroup_debt(cpu, key.2);
                                        true
                                    }
                                    cgroup::CpuQuotaStatus::Throttled(until) => {
                                        cgroup::note_throttle_expiry_on_cpu(cpu, until);
                                        if sched_policy::has_pending_cgroup_debt(&proc) {
                                            sched_policy::record_deferred_cgroup_debt(cpu, key.2);
                                        }
                                        true
                                    }
                                    cgroup::CpuQuotaStatus::Allowed
                                    | cgroup::CpuQuotaStatus::Unlimited => {
                                        if sched_policy::has_pending_cgroup_debt(&proc) {
                                            sched_policy::record_deferred_cgroup_debt(cpu, key.2);
                                        }
                                        true
                                    }
                                }
                            } else {
                                true
                            }
                        }
                    },
                );
                match rec_step {
                    sched_policy::DeferredDebtRecoveryStep::SweepCertified(started_epoch) => {
                        if !sched_policy::finish_deferred_cgroup_debt_overflow(cpu, started_epoch) {
                            transient_reject = true;
                            cursor.scan_epochs_valid = false;
                            cgroup::note_throttle_expiry_on_cpu(
                                cpu,
                                now_ns.saturating_add(TICK_NS),
                            );
                        }
                    }
                    sched_policy::DeferredDebtRecoveryStep::SweepCompletedNeedsRecert => {
                        transient_reject = true;
                        cursor.scan_epochs_valid = false;
                        cgroup::note_throttle_expiry_on_cpu(cpu, now_ns.saturating_add(TICK_NS));
                    }
                    sched_policy::DeferredDebtRecoveryStep::InProgress => {
                        transient_reject = true;
                        cgroup::note_throttle_expiry_on_cpu(cpu, now_ns.saturating_add(TICK_NS));
                    }
                }
            } else {
                cursor.debt_recovery.reset();
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Pass {
            Priority,
            Window,
            Wake,
        }
        let mut scan_had_blind_skip = false;
        let mut priority_blind_skip = false;
        let priority_min_replenish_ns = core::cell::Cell::new(u64::MAX);
        let priority_min_sleep_tick = core::cell::Cell::new(u64::MAX);
        let priority_min_sleep_mono_ns = core::cell::Cell::new(u64::MAX);
        let mut eval_candidate = |pid: Pid,
                                  pcb: &ProcessControlBlock,
                                  pass: Pass|
         -> Result<SchedClass, SelectReject> {
            if Some(pid) == skip_pid {
                return Err(SelectReject::Skipped);
            }
            if pass == Pass::Wake
                && observed
                    .iter()
                    .take(observed_len)
                    .any(|slot| slot.as_ref().is_some_and(|(c, _)| c.pid == pid))
            {
                return Err(SelectReject::Skipped);
            }
            if process::is_pending_irq_kill(pid) {
                return Err(SelectReject::PendingIrqKill);
            }
            let Some(mut proc) = pcb.try_lock() else {
                return Err(SelectReject::PcbContended);
            };
            // Retry deferred cgroup debt even for blocked/sleeping tasks so
            // their cgroup's cpuacct & quota settle without waiting for wakeup.
            let mut debt_throttled_until: Option<u64> = None;
            if !probe_only && sched_policy::has_pending_cgroup_debt(&proc) {
                match sched_policy::retry_cgroup_exec_debt_locked(&mut proc, now_ns) {
                    cgroup::CpuQuotaStatus::Throttled(until) => {
                        if let Some(cpu) = note_throttle_cpu {
                            cgroup::note_throttle_expiry_on_cpu(cpu, until);
                        }
                        debt_throttled_until = Some(until);
                    }
                    cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                        if let Some(cpu) = note_throttle_cpu {
                            cgroup::note_throttle_expiry_on_cpu(
                                cpu,
                                now_ns.saturating_add(TICK_NS),
                            );
                        }
                        if !proc.is_cgroup_throttle_exempt() {
                            return Err(SelectReject::CpusetUnavailable);
                        }
                    }
                    cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                        if let Some(cpu) = note_throttle_cpu {
                            sched_policy::record_deferred_cgroup_debt(cpu, proc.pid);
                        }
                    }
                    cgroup::CpuQuotaStatus::Allowed | cgroup::CpuQuotaStatus::Unlimited => {}
                }
            }
            if proc.state != ProcessState::Ready
                || proc.is_sched_stopped()
                || proc.on_cpu.load(Ordering::Acquire)
            {
                return Err(SelectReject::NotRunnable);
            }
            if let Some(wake_tick) = proc.active_sleep_deadline(now_tick) {
                if !probe_only {
                    if let Some(cpu) = queue_cpu {
                        process::note_sleep_wake_tick(cpu, wake_tick);
                    }
                }
                if pass == Pass::Priority {
                    let raw_sleep_tick = proc.sleep_until_tick.load(Ordering::Acquire);
                    let raw_sleep_ns = proc.sleep_until_ns.load(Ordering::Acquire);
                    let mut recorded = false;
                    if raw_sleep_tick != 0 && now_tick < raw_sleep_tick {
                        priority_min_sleep_tick
                            .set(priority_min_sleep_tick.get().min(raw_sleep_tick));
                        recorded = true;
                    }
                    if raw_sleep_ns != 0 && mono_ns < raw_sleep_ns {
                        priority_min_sleep_mono_ns
                            .set(priority_min_sleep_mono_ns.get().min(raw_sleep_ns));
                        recorded = true;
                    }
                    if !recorded {
                        priority_min_sleep_tick.set(now_tick);
                    }
                }
                return Err(SelectReject::Sleeping);
            }
            if !probe_only
                && (proc.sleep_until_tick.load(Ordering::Acquire) != 0
                    || proc.sleep_until_ns.load(Ordering::Acquire) != 0)
            {
                proc.clear_sleep_deadlines_locked(now_tick);
                if proc.sched_policy == sched_policy::SCHED_DEADLINE {
                    proc.dl.needs_cbs_wakeup = true;
                }
            }

            proc.age_wait_ticks_to(now_tick);
            let effective_mask = match try_effective_allowed_cpus_state_inner(&proc) {
                EffectiveMaskLookup::Allowed(mask) => mask,
                EffectiveMaskLookup::Empty => return Err(SelectReject::NotAllowed),
                EffectiveMaskLookup::Contended => return Err(SelectReject::CpusetUnavailable),
            };
            if !Self::cpu_allowed(target_cpu, effective_mask) {
                return Err(SelectReject::NotAllowed);
            }
            if let Some(until) = debt_throttled_until {
                if !proc.is_cgroup_throttle_exempt() {
                    if pass == Pass::Priority {
                        priority_min_replenish_ns.set(priority_min_replenish_ns.get().min(until));
                    }
                    return Err(SelectReject::Throttled);
                }
            }
            if !proc.is_cgroup_throttle_exempt() {
                match cgroup::check_cpu_quota_eligibility_for_cpu(
                    proc.cgroup_id,
                    now_ns,
                    note_throttle_cpu,
                ) {
                    cgroup::CpuQuotaEligibility::ThrottledUntil(until_ns) => {
                        if pass == Pass::Priority {
                            priority_min_replenish_ns
                                .set(priority_min_replenish_ns.get().min(until_ns));
                        }
                        return Err(SelectReject::Throttled);
                    }
                    cgroup::CpuQuotaEligibility::Contended if !probe_only => {
                        if let Some(cpu) = note_throttle_cpu {
                            cgroup::note_throttle_expiry_on_cpu(
                                cpu,
                                now_ns.saturating_add(TICK_NS),
                            );
                        }
                        return Err(SelectReject::CpusetUnavailable);
                    }
                    cgroup::CpuQuotaEligibility::Eligible
                    | cgroup::CpuQuotaEligibility::Contended => {}
                }
            }
            let mut effective_dl_deadline = proc.dl.abs_deadline_ns;
            if proc.sched_policy == sched_policy::SCHED_DEADLINE {
                if proc.dl.is_throttled_at(now_ns) {
                    if pass == Pass::Priority {
                        priority_min_replenish_ns
                            .set(priority_min_replenish_ns.get().min(proc.dl.replenish_ns));
                    }
                    if !probe_only {
                        if let Some(cpu) = queue_cpu {
                            process::note_dl_replenish_ns(cpu, proc.dl.replenish_ns);
                        }
                    }
                    return Err(SelectReject::Throttled);
                }
                if !probe_only {
                    let (dl_rt, dl_dl, dl_per) =
                        (proc.sched_runtime, proc.sched_deadline, proc.sched_period);
                    if proc.dl.throttled {
                        proc.dl.replenish(now_ns, dl_rt, dl_dl);
                    } else if proc.dl.needs_cbs_wakeup {
                        proc.dl.check_cbs_wakeup(now_ns, dl_rt, dl_dl, dl_per);
                    } else if proc.dl.abs_deadline_ns == 0 {
                        proc.dl.init_cbs(now_ns, dl_rt, dl_dl);
                    }
                    effective_dl_deadline = proc.dl.abs_deadline_ns;
                } else if proc.dl.throttled {
                    if proc.dl.remaining_runtime_ns > 0 && proc.dl.abs_deadline_ns > now_ns {
                        effective_dl_deadline = proc.dl.abs_deadline_ns;
                    } else {
                        effective_dl_deadline = now_ns.saturating_add(proc.sched_deadline);
                    }
                } else if proc.dl.abs_deadline_ns == 0 {
                    effective_dl_deadline = now_ns.saturating_add(proc.sched_deadline);
                }
            }
            proc.refresh_eevdf_weight();
            let rt_now_ns =
                sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns);
            let class =
                dispatch_class(&proc, target_cpu, rt_now_ns).ok_or(SelectReject::Throttled)?;
            if pass == Pass::Priority
                && !matches!(class, SchedClass::Deadline | SchedClass::RealTime)
            {
                return Err(SelectReject::Skipped);
            }
            if !probe_only && class == SchedClass::RealTime && proc.eevdf.rt_enqueue_seq == 0 {
                if let Some(cpu) = queue_cpu.filter(|&c| c < max_cpus()) {
                    let rq = unsafe { &mut *EEVDF_RQ_STATE[cpu].0.get() };
                    proc.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                }
            }
            let mut needs_place = proc.eevdf.needs_vruntime_place;
            if observed_len >= SELECT_VISIT_BUDGET
                && needs_place
                && !matches!(class, SchedClass::Deadline | SchedClass::RealTime)
                && !probe_only
            {
                let cmp_avg = if class == SchedClass::Idle {
                    fallback_idle_avg
                } else {
                    fallback_avg
                };
                let _ = sched_policy::place_eevdf_and_apply_unplaced(
                    &mut proc, cmp_avg, false, TICK_NS,
                );
                needs_place = false;
            }
            let mut cand = build_sched_candidate(&proc, class);
            cand.dl_abs_deadline_ns = effective_dl_deadline;
            drop(proc);

            if pass != Pass::Priority && observed_len < SELECT_VISIT_BUDGET {
                if !needs_place {
                    match cand.class {
                        SchedClass::Fair => {
                            placed_fair[placed_len] = (cand.vruntime, cand.weight);
                            placed_len += 1;
                        }
                        SchedClass::Idle => {
                            placed_idle[placed_idle_len] = (cand.vruntime, cand.weight);
                            placed_idle_len += 1;
                        }
                        SchedClass::Deadline | SchedClass::RealTime => {}
                    }
                }
                observed[observed_len] = Some((cand, needs_place));
                observed_len += 1;
            } else {
                let cmp_avg = if cand.class == SchedClass::Idle {
                    fallback_idle_avg
                } else {
                    fallback_avg
                };
                if needs_place && !matches!(cand.class, SchedClass::Deadline | SchedClass::RealTime)
                {
                    cand.vruntime = cmp_avg;
                    cand.vdeadline = sched_policy::calc_vdeadline(
                        cmp_avg,
                        sched_policy::DEFAULT_SLICE_NS,
                        cand.weight,
                    );
                }
                let better = match overflow_best.as_ref() {
                    None => true,
                    Some(cur) => {
                        sched_policy::compare_candidates(&cand, cur, cmp_avg)
                            == core::cmp::Ordering::Less
                    }
                };
                if better {
                    overflow_best = Some(cand);
                }
            }
            Ok(class)
        };

        // Sample `wake_seq` BEFORE scanning so a previously inspected blocked
        // task waking mid-scan invalidates `PublishedFairLoadSnapshot` (B9-M02).
        let wake_seq_before = queue_cpu
            .map(|cpu| steal_hint::hint().wake_seq(cpu))
            .unwrap_or(0);

        // A cursor starting in the middle of a long Fair lane cannot
        // establish class precedence. Walk the sorted runnable prefix first:
        // all EDF peers (bucket 0), then FIFO/RR (1..=99) through the first
        // eligible priority. Equal-priority tasks are ordered by enqueue
        // sequence, not by their PID keys. Use the very same eligibility
        // checks as the window (including CBS, quota, PI and RT throttling).
        let partial_window = queue.runnable_len() > visit_budget || cursor.cycle_start.is_some();
        // A thief only samples a remote queue. Preserve its hard limit on
        // PCB visits per hold. Local dispatch enforces class ordering.
        let local_pick = !probe_only || queue_cpu.is_none_or(|cpu| cpu == target_cpu);
        let mut winning_bucket = None;
        let resume = cursor.priority_resume.take();
        if partial_window && local_pick {
            let rt_now_ns_before =
                sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns);
            let rt_throttled_now =
                sched_policy::rt_bandwidth_is_throttled(target_cpu, rt_now_ns_before);
            let rt_bw_epoch_now = sched_policy::rt_bandwidth_eligibility_epoch(target_cpu);
            let mut start = (LANE_RUNNABLE, 0, 0);
            let mut checked = 0;
            if let Some(scan) = resume.filter(|scan| {
                scan.priority_mutation_seq == queue.priority_mutation_seq
                    && scan.skip == skip_pid
                    && (!scan.rt_throttled || rt_throttled_now)
                    && scan.rt_bw_epoch == rt_bw_epoch_now
                    && cgroup_elig_epoch_before == Some(scan.cgroup_elig_epoch)
                    && queue_cpu.is_none_or(|_| {
                        prio_overflow_epoch_before == Some(scan.prio_overflow_epoch)
                    })
                    && now_ns < scan.min_replenish_ns
                    && now_tick < scan.min_sleep_tick
                    && mono_ns < scan.min_sleep_mono_ns
            }) {
                let valid = scan.best.is_none_or(|(prio, pid)| {
                    checked += 1;
                    queue
                        .bucket(prio)
                        .get(&pid)
                        .is_some_and(|pcb| eval_candidate(pid, pcb, Pass::Priority).is_ok())
                });
                if valid {
                    winning_bucket = scan.best.map(|key| key.0);
                    priority_min_replenish_ns
                        .set(priority_min_replenish_ns.get().min(scan.min_replenish_ns));
                    priority_min_sleep_tick
                        .set(priority_min_sleep_tick.get().min(scan.min_sleep_tick));
                    priority_min_sleep_mono_ns
                        .set(priority_min_sleep_mono_ns.get().min(scan.min_sleep_mono_ns));
                    start = (LANE_RUNNABLE, scan.next.0, scan.next.1);
                }
            }
            for (&(_, prio, pid), pcb) in queue.entries.range(start..(LANE_RUNNABLE, 100, 0)) {
                if winning_bucket.is_some_and(|winner| prio != winner) {
                    break;
                }
                if checked == SELECT_VISIT_BUDGET {
                    let elig_after = cgroup::cpu_eligibility_epoch();
                    let elig_coherent =
                        cgroup_elig_epoch_before.is_some_and(|before| elig_after == Some(before));
                    let prio_overflow_after =
                        queue_cpu.and_then(|cpu| steal_hint::hint().priority_overflow_epoch(cpu));
                    let prio_overflow_coherent = queue_cpu.is_none_or(|_| {
                        prio_overflow_epoch_before
                            .is_some_and(|before| prio_overflow_after == Some(before))
                    });
                    if elig_coherent && prio_overflow_coherent && !scan_had_blind_skip {
                        if let Some(cgroup_elig_epoch) = elig_after {
                            cursor.priority_resume = Some(PriorityResume {
                                next: (prio, pid),
                                best: winning_bucket
                                    .zip(overflow_best.as_ref().map(|cand| cand.pid)),
                                priority_mutation_seq: queue.priority_mutation_seq,
                                skip: skip_pid,
                                rt_throttled: rt_throttled_now,
                                rt_bw_epoch: rt_bw_epoch_now,
                                cgroup_elig_epoch,
                                prio_overflow_epoch: prio_overflow_after.unwrap_or(0),
                                min_replenish_ns: priority_min_replenish_ns.get(),
                                min_sleep_tick: priority_min_sleep_tick.get(),
                                min_sleep_mono_ns: priority_min_sleep_mono_ns.get(),
                            });
                        }
                    } else if !elig_coherent || !prio_overflow_coherent {
                        cursor.deferred_idle = None;
                        cursor.cycle_start = None;
                        if let Some(cpu) = queue_cpu.filter(|&cpu| !probe_only && cpu < max_cpus())
                        {
                            // SAFETY: caller holds `READY_QUEUE[cpu]`.
                            let rstate = unsafe { &mut *PARKED_RECONCILE_STATE[cpu].0.get() };
                            if !elig_coherent || !prio_overflow_coherent {
                                rstate.timed_cursor = None;
                                rstate.timed_sweep_contended = false;
                                rstate.timed_priority_contended = false;
                                steal_hint::hint().mark_timed_reconcile(cpu);
                            }
                            if !prio_overflow_coherent {
                                rstate.blocked_cursor = None;
                                rstate.blocked_sweep_contended = false;
                                rstate.blocked_priority_contended = false;
                                steal_hint::hint().mark_blocked_reconcile(cpu);
                            }
                        }
                    }
                    cursor.scan_epochs_valid = false;
                    if let Some(cpu) = queue_cpu.filter(|_| !probe_only) {
                        for &wake in &wake_hints[..hint_count] {
                            steal_hint::hint().repush_wake_hint(cpu, wake);
                        }
                    }
                    return SelectionResult {
                        priority_retry: true,
                        visited: checked,
                        transient_reject: true,
                        ..Default::default()
                    };
                }
                checked += 1;
                match eval_candidate(pid, pcb, Pass::Priority) {
                    Ok(_) => winning_bucket = Some(prio),
                    Err(reason) => {
                        transient_reject |= reason.ends_without_publication();
                        if matches!(
                            reason,
                            SelectReject::PcbContended | SelectReject::CpusetUnavailable
                        ) {
                            scan_had_blind_skip = true;
                            priority_blind_skip = true;
                        }
                    }
                }
            }
        }

        // Track non-runnable entries observed in `LANE_RUNNABLE` for tracked
        // PIDs on live CPUs so they are lazily parked into `LANE_BLOCKED` or
        // `LANE_TIMED` under their PCB lock immediately after the window scan.
        let mut to_park = [(0u8, 0usize); SELECT_VISIT_BUDGET];
        let mut to_park_len = 0usize;
        let mut idle_key = cursor
            .deferred_idle
            .take()
            .filter(|_| !starting_fresh_cycle);
        let mut saw_idle = false;
        let mut saw_non_idle = winning_bucket.is_some();
        let (visited, complete_cycle) =
            Self::scan_queue_window(queue, cursor, queue_epoch, visit_budget, |key, pcb| {
                let result = eval_candidate(key.1, pcb, Pass::Window);
                if let Ok(class) = result {
                    if class == SchedClass::Idle {
                        saw_idle = true;
                        idle_key = Some(key);
                    } else {
                        saw_non_idle = true;
                    }
                } else if let Err(reason) = result {
                    if matches!(
                        reason,
                        SelectReject::PcbContended | SelectReject::CpusetUnavailable
                    ) {
                        scan_had_blind_skip = true;
                        if key.0 < 100 {
                            priority_blind_skip = true;
                        }
                    }
                    if matches!(
                        reason,
                        SelectReject::NotRunnable
                            | SelectReject::PendingIrqKill
                            | SelectReject::Sleeping
                            | SelectReject::Throttled
                    ) && to_park_len < to_park.len()
                    {
                        if let Some(cpu) = queue_cpu {
                            if steal_hint::hint().queue_cpu(key.1) == Some(cpu) {
                                to_park[to_park_len] = key;
                                to_park_len += 1;
                            }
                        }
                    }
                    transient_reject |= reason.ends_without_publication();
                }
            });

        // Race-free lazy parking: re-verify each non-runnable candidate while
        // holding BOTH `queue` (L3) and its PCB lock (L5), then move it out of
        // `LANE_RUNNABLE` before releasing its PCB lock so no concurrent wake
        // can ever be lost.
        if !probe_only {
            if let Some(cpu) = queue_cpu {
                if to_park_len > 0 {
                    let hint = steal_hint::hint();
                    let park_mono_ns = kernel_core::time::monotonic_ns();
                    let park_rt_ns = sched_policy::rt_clock_now_ns(park_mono_ns, now_ns);
                    for &(prio, pid) in &to_park[..to_park_len] {
                        let Some(pcb) =
                            queue.bucket_in_lane(LANE_RUNNABLE, prio).get(&pid).cloned()
                        else {
                            continue;
                        };
                        let Some(proc) = pcb.try_lock() else {
                            continue;
                        };
                        // Sample reconcile epochs BEFORE classifying so a
                        // concurrent SMP thaw / quota relax cannot be hidden by
                        // `was_empty_parked` epoch initialization.
                        let pre_epochs = PreParkEpochs::sample(cpu);
                        let Some(classification) = Self::classify_task_lane_locked(
                            &proc,
                            cpu,
                            now_tick,
                            now_ns,
                            park_mono_ns,
                            park_rt_ns,
                            false,
                            false,
                        ) else {
                            continue;
                        };
                        let _ = Self::park_locked_task_in_queue(
                            queue,
                            cpu,
                            pid,
                            Some(prio),
                            classification,
                            pre_epochs,
                        );
                        drop(proc);
                    }
                }
            }
        }

        // O(1) fast-wakeup discovery: when this CPU's active runnable lane
        // holds more tasks than one bounded cursor window, probe recently woken
        // PIDs published to this CPU's lock-free wake ring so freshly woken
        // interactive tasks are dispatched immediately.
        let mut live_wake_hints = [0usize; kernel_core::steal_hint::WAKE_HINT_SLOTS];
        let mut live_wake_hint_len = 0usize;
        // Use the original coverage: parking rejected entries may have
        // shrunk the lane without ever visiting a hinted task.
        if !probe_only && partial_window {
            if let Some(cpu) = queue_cpu {
                for &pid in wake_hints.iter().take(hint_count) {
                    if pid == 0 || Some(pid) == skip_pid {
                        continue;
                    }
                    // Queue lock is held, so `queue_cpu(pid) == Some(cpu)` proves
                    // `pid` is currently resident in this exact queue.
                    if kernel_core::steal_hint::hint().queue_cpu(pid) != Some(cpu) {
                        continue;
                    }
                    match process::try_with_process_ref_irq(pid, |pcb| {
                        eval_candidate(pid, pcb, Pass::Wake)
                    }) {
                        Some(Some(res)) => {
                            if let Ok(class) = res {
                                saw_idle |= class == SchedClass::Idle;
                                saw_non_idle |= class != SchedClass::Idle;
                            }
                            if matches!(
                                res,
                                Err(SelectReject::PcbContended | SelectReject::CpusetUnavailable)
                            ) {
                                transient_reject = true;
                                if kernel_core::steal_hint::hint().is_priority_pid(pid) {
                                    priority_blind_skip = true;
                                }
                            }
                            if matches!(
                                res,
                                Ok(_)
                                    | Err(SelectReject::Skipped)
                                    | Err(SelectReject::PcbContended)
                                    | Err(SelectReject::CpusetUnavailable)
                            ) && live_wake_hint_len < live_wake_hints.len()
                            {
                                live_wake_hints[live_wake_hint_len] = pid;
                                live_wake_hint_len += 1;
                            }
                        }
                        None => {
                            // Transient `PROCESS_TABLE` write-lock contention:
                            // preserve the drained wake hint and mark the scan
                            // inconclusive so it is retried on the next pass.
                            transient_reject = true;
                            if kernel_core::steal_hint::hint().is_priority_pid(pid) {
                                priority_blind_skip = true;
                            }
                            if live_wake_hint_len < live_wake_hints.len() {
                                live_wake_hints[live_wake_hint_len] = pid;
                                live_wake_hint_len += 1;
                            }
                        }
                        Some(None) => {}
                    }
                }
            }
        }

        // Fair and Idle can share bucket 139. Defer an idle-only window
        // until the cursor rules out Fair, rechecking a prior idle peer
        // if the final window has no candidate.
        let priority_retry =
            local_pick && !saw_non_idle && !complete_cycle && (saw_idle || idle_key.is_some());
        if priority_retry {
            cursor.deferred_idle = idle_key;
        } else if complete_cycle && !saw_idle && !saw_non_idle {
            if let Some((prio, pid)) = idle_key {
                if let Some(pcb) = queue.bucket(prio).get(&pid) {
                    if let Err(reason) = eval_candidate(pid, pcb, Pass::Wake) {
                        transient_reject |= reason.ends_without_publication();
                    }
                }
            }
        }

        if scan_had_blind_skip {
            cursor.scan_epochs_valid = false;
        }
        // Clear per-CPU deadline overflow fallback ONLY once a complete,
        // non-probe cycle has re-observed every resident sleeping/throttled
        // task (never while parked `LANE_TIMED` residents exist or a
        // reconciliation sweep is still incomplete).
        if complete_cycle {
            if !probe_only
                && cursor.scan_epochs_valid
                && !incomplete_reconcile
                && queue.timed_len() == 0
            {
                if let Some(cpu) = queue_cpu {
                    process::finish_sleep_full_scan(cpu, cursor.sleep_scan_epoch);
                    cgroup::finish_throttle_full_scan(cpu, cursor.throttle_scan_epoch);
                    process::finish_dl_full_scan(cpu, cursor.dl_scan_epoch);
                }
            }
            cursor.scan_epochs_valid = false;
        }

        // Compute monotonic weighted average virtual clocks, including the
        // settled current fair/idle task's contribution when runnable so
        // waiting challengers are ranked against the true eligibility domain.
        let mut avg_vruntime =
            sched_policy::compute_weighted_avg_vruntime(&placed_fair[..placed_len], fallback_avg);
        if let Some(cur) = current_fair.filter(|c| c.class == SchedClass::Fair) {
            let placed_weight: u64 = placed_fair[..placed_len]
                .iter()
                .fold(0u64, |acc, &(_, w)| acc.saturating_add(w.max(1)));
            avg_vruntime = if placed_weight > 0 {
                sched_policy::compute_weighted_avg_vruntime(
                    &[(avg_vruntime, placed_weight), (cur.vruntime, cur.weight)],
                    avg_vruntime,
                )
            } else {
                cur.vruntime
            };
        }
        if sched_policy::vruntime_before(avg_vruntime, fallback_avg) {
            avg_vruntime = fallback_avg;
        }
        let mut idle_avg_vruntime = sched_policy::compute_weighted_avg_vruntime(
            &placed_idle[..placed_idle_len],
            fallback_idle_avg,
        );
        if let Some(cur) = current_fair.filter(|c| c.class == SchedClass::Idle) {
            let placed_idle_weight: u64 = placed_idle[..placed_idle_len]
                .iter()
                .fold(0u64, |acc, &(_, w)| acc.saturating_add(w.max(1)));
            idle_avg_vruntime = if placed_idle_weight > 0 {
                sched_policy::compute_weighted_avg_vruntime(
                    &[
                        (idle_avg_vruntime, placed_idle_weight),
                        (cur.vruntime, cur.weight),
                    ],
                    idle_avg_vruntime,
                )
            } else {
                cur.vruntime
            };
        }
        if sched_policy::vruntime_before(idle_avg_vruntime, fallback_idle_avg) {
            idle_avg_vruntime = fallback_idle_avg;
        }

        // Place freshly woken, spawned, or migrated fair/idle entities relative to
        // their class virtual clock. Revalidate live dispatch class under the PCB
        // lock so a concurrent Fair -> RT/RR policy change never has its quantum
        // clobbered by `place()`.
        let mut peer_fair_weight: u64 = 0;
        let mut all_fair: [(i64, u64); SELECT_VISIT_BUDGET] = [(0, 0); SELECT_VISIT_BUDGET];
        let mut all_fair_len = 0usize;
        let mut peer_idle_weight: u64 = 0;
        let mut all_idle: [(i64, u64); SELECT_VISIT_BUDGET] = [(0, 0); SELECT_VISIT_BUDGET];
        let mut all_idle_len = 0usize;
        let mut had_placement_contention = false;
        for slot in observed.iter_mut().take(observed_len) {
            let mut drop_contended = false;
            if let Some((cand, needs_place)) = slot.as_mut() {
                if *needs_place
                    && !matches!(cand.class, SchedClass::Deadline | SchedClass::RealTime)
                {
                    let target_avg = if cand.class == SchedClass::Idle {
                        idle_avg_vruntime
                    } else {
                        avg_vruntime
                    };
                    if !probe_only {
                        if let Some(mut proc) = queue
                            .get_runnable_by_pid(cand.pid)
                            .and_then(|pcb| pcb.try_lock())
                        {
                            let rt_now_ns = sched_policy::rt_clock_now_ns(
                                kernel_core::time::monotonic_ns(),
                                now_ns,
                            );
                            let live_class = dispatch_class(&proc, target_cpu, rt_now_ns);
                            if live_class != Some(cand.class) {
                                transient_reject = true;
                                drop_contended = true;
                                had_placement_contention = true;
                            } else {
                                if proc.eevdf.needs_vruntime_place {
                                    let _ = sched_policy::place_eevdf_and_apply_unplaced(
                                        &mut proc, target_avg, false, TICK_NS,
                                    );
                                }
                                cand.vruntime = proc.eevdf.vruntime;
                                cand.vdeadline = proc.eevdf.vdeadline;
                                *needs_place = false;
                            }
                        } else {
                            transient_reject = true;
                            drop_contended = true;
                            had_placement_contention = true;
                        }
                    } else {
                        cand.vruntime = target_avg;
                        cand.vdeadline = sched_policy::calc_vdeadline(
                            target_avg,
                            sched_policy::DEFAULT_SLICE_NS,
                            cand.weight,
                        );
                    }
                }
                if !drop_contended {
                    match cand.class {
                        SchedClass::Fair => {
                            peer_fair_weight = peer_fair_weight.saturating_add(cand.weight);
                            if all_fair_len < SELECT_VISIT_BUDGET {
                                all_fair[all_fair_len] = (cand.vruntime, cand.weight);
                                all_fair_len += 1;
                            }
                        }
                        SchedClass::Idle => {
                            peer_idle_weight = peer_idle_weight.saturating_add(cand.weight);
                            if all_idle_len < SELECT_VISIT_BUDGET {
                                all_idle[all_idle_len] = (cand.vruntime, cand.weight);
                                all_idle_len += 1;
                            }
                        }
                        SchedClass::Deadline | SchedClass::RealTime => {}
                    }
                }
            }
            if drop_contended {
                *slot = None;
            }
        }
        let peer_fair_avg = if all_fair_len > 0 {
            sched_policy::compute_weighted_avg_vruntime(&all_fair[..all_fair_len], avg_vruntime)
        } else {
            fallback_avg
        };
        let mut included_current_fair = false;
        let mut post_place_avg = peer_fair_avg;
        if let Some(cur) = current_fair.filter(|c| c.class == SchedClass::Fair) {
            included_current_fair = true;
            post_place_avg = if peer_fair_weight > 0 {
                sched_policy::compute_weighted_avg_vruntime(
                    &[
                        (peer_fair_avg, peer_fair_weight),
                        (cur.vruntime, cur.weight),
                    ],
                    peer_fair_avg,
                )
            } else {
                cur.vruntime
            };
        }
        if sched_policy::vruntime_before(post_place_avg, fallback_avg) {
            post_place_avg = fallback_avg;
        }
        let peer_idle_avg = if all_idle_len > 0 {
            sched_policy::compute_weighted_avg_vruntime(
                &all_idle[..all_idle_len],
                idle_avg_vruntime,
            )
        } else {
            fallback_idle_avg
        };
        let mut post_place_idle_avg = peer_idle_avg;
        if let Some(cur) = current_fair.filter(|c| c.class == SchedClass::Idle) {
            post_place_idle_avg = if peer_idle_weight > 0 {
                sched_policy::compute_weighted_avg_vruntime(
                    &[
                        (peer_idle_avg, peer_idle_weight),
                        (cur.vruntime, cur.weight),
                    ],
                    peer_idle_avg,
                )
            } else {
                cur.vruntime
            };
        }
        if sched_policy::vruntime_before(post_place_idle_avg, fallback_idle_avg) {
            post_place_idle_avg = fallback_idle_avg;
        }

        if !probe_only {
            if let Some(cpu) = queue_cpu.filter(|&c| c < max_cpus()) {
                let rq = unsafe { &mut *EEVDF_RQ_STATE[cpu].0.get() };
                if (all_fair_len > 0 || included_current_fair)
                    && sched_policy::vruntime_before(rq.avg_vruntime, post_place_avg)
                {
                    rq.avg_vruntime = post_place_avg;
                    EEVDF_AVG_VRUNTIME_ATOMIC[cpu]
                        .0
                        .store(post_place_avg, Ordering::Release);
                }
                if (all_idle_len > 0 || current_fair.is_some_and(|c| c.class == SchedClass::Idle))
                    && sched_policy::vruntime_before(rq.idle_avg_vruntime, post_place_idle_avg)
                {
                    rq.idle_avg_vruntime = post_place_idle_avg;
                    fallback_idle_avg = post_place_idle_avg;
                    EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[cpu]
                        .0
                        .store(post_place_idle_avg, Ordering::Release);
                }
                // Publish validated queued-only Fair/Idle load snapshot under
                // `READY_QUEUE[cpu]` (A7-MINOR-04 / B7-M02 / A8-MINOR-01 /
                // B8-M02). Only mark valid when THIS single pass visited every
                // entry in `queue` (`visited == queue.len()`) with zero blind
                // skips and zero placement drops; a multi-window wrap that sets
                // `complete_cycle` only inspected the tail window! Exclude
                // `current_fair` because a running task can block in-place
                // without bumping `mutation_seq`.
                let pub_rt_now_ns =
                    sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns);
                let queued_published_load = if all_fair_len > 0 {
                    sched_policy::NICE_0_LOAD
                } else if all_idle_len > 0 {
                    sched_policy::SCHED_IDLE_WEIGHT
                } else {
                    0
                };
                let wake_seq_after = steal_hint::hint().wake_seq(cpu);
                // SAFETY: caller holds `READY_QUEUE[cpu]`.
                unsafe {
                    *RQ_PUBLISHED_FAIR_LOAD[cpu].0.get() = PublishedFairLoadSnapshot {
                        valid: visited >= queue.runnable_len()
                            && !incomplete_reconcile
                            && !scan_had_blind_skip
                            && !had_placement_contention
                            && wake_seq_before == wake_seq_after,
                        load: queued_published_load,
                        mutation_seq: queue.mutation_seq,
                        wake_seq: wake_seq_before,
                        tick: now_tick,
                        rt_throttled: sched_policy::rt_bandwidth_is_throttled(cpu, pub_rt_now_ns),
                    };
                }
            }
        }

        let mut best: Option<SchedCandidate> = overflow_best;
        for slot in observed.iter_mut().take(observed_len) {
            let Some((cand, _)) = slot.take() else {
                continue;
            };
            let cmp_avg = if cand.class == SchedClass::Idle {
                post_place_idle_avg
            } else {
                post_place_avg
            };
            let better = match best.as_ref() {
                None => true,
                Some(cur) => {
                    sched_policy::compare_candidates(&cand, cur, cmp_avg)
                        == core::cmp::Ordering::Less
                }
            };
            if better {
                best = Some(cand);
            }
        }

        let cgroup_elig_stable = cgroup_elig_epoch_before
            .is_some_and(|before| cgroup::cpu_eligibility_epoch() == Some(before));
        let prio_overflow_stable = queue_cpu.is_none_or(|cpu| {
            prio_overflow_epoch_before.is_some_and(|before| {
                steal_hint::hint().priority_overflow_epoch(cpu) == Some(before)
            })
        });
        if local_pick && (!cgroup_elig_stable || !prio_overflow_stable || priority_blind_skip) {
            // A cgroup thaw, CPU quota relaxation, priority wake-ring overflow,
            // or unresolved priority (`< 100`) PCB/cpuset contention overlapped
            // candidate selection. Discard the potentially skewed winner,
            // reset parked sweeps as needed, preserve drained wake hints, and
            // require a mandatory retry before accepting a lower-priority task.
            cursor.priority_resume = None;
            cursor.deferred_idle = None;
            cursor.cycle_start = None;
            cursor.scan_epochs_valid = false;
            if let Some(cpu) = queue_cpu.filter(|_| !probe_only) {
                if (!cgroup_elig_stable || !prio_overflow_stable) && cpu < max_cpus() {
                    // SAFETY: caller holds `READY_QUEUE[cpu]`.
                    let rstate = unsafe { &mut *PARKED_RECONCILE_STATE[cpu].0.get() };
                    rstate.timed_cursor = None;
                    rstate.timed_sweep_contended = false;
                    rstate.timed_priority_contended = false;
                    steal_hint::hint().mark_timed_reconcile(cpu);
                    if !prio_overflow_stable {
                        rstate.blocked_cursor = None;
                        rstate.blocked_sweep_contended = false;
                        rstate.blocked_priority_contended = false;
                        steal_hint::hint().mark_blocked_reconcile(cpu);
                    }
                }
                for &wake in &wake_hints[..hint_count] {
                    steal_hint::hint().repush_wake_hint(cpu, wake);
                }
            }
            return SelectionResult {
                priority_retry: true,
                visited,
                transient_reject: true,
                ..Default::default()
            };
        }

        let (candidate, selected_candidate) = match best.filter(|_| !priority_retry) {
            Some(cand) => (Some((cand.pid, cand.effective_priority)), Some(cand)),
            None => (None, None),
        };
        if !probe_only && live_wake_hint_len > 0 {
            if let Some(cpu) = queue_cpu {
                let chosen_pid = candidate.map(|(pid, _)| pid);
                for &pid in live_wake_hints.iter().take(live_wake_hint_len) {
                    if Some(pid) != chosen_pid {
                        kernel_core::steal_hint::hint().repush_wake_hint(cpu, pid);
                    }
                }
            }
        }
        if candidate.is_some() {
            cursor.cycle_start = None;
            cursor.scan_epochs_valid = false;
        }

        SelectionResult {
            priority_retry,
            candidate,
            selected_candidate,
            avg_vruntime: post_place_avg,
            idle_avg_vruntime: if all_idle_len > 0
                || current_fair.is_some_and(|c| c.class == SchedClass::Idle)
            {
                post_place_idle_avg
            } else {
                fallback_idle_avg
            },
            peer_fair_avg,
            peer_fair_weight,
            peer_idle_avg,
            peer_idle_weight,
            visited,
            complete_cycle,
            transient_reject,
        }
    }

    /// Observe local work without consuming a candidate needed by the later
    /// dispatch scan. Misses still advance the bounded cursor, so a runnable
    /// tail beyond one visit budget is eventually observed.
    fn probe_next_with_cursor(
        queue: &mut ReadyQueues,
        target_cpu: usize,
        skip_pid: Option<Pid>,
        cursor: &mut SelectionCursorState,
        queue_epoch: u64,
        visit_budget: usize,
    ) -> SelectionResult {
        let before = *cursor;
        let result = Self::select_next_with_cursor_in_queue(
            queue,
            None,
            target_cpu,
            skip_pid,
            cursor,
            queue_epoch,
            visit_budget,
            true,
            None,
        );
        if result.candidate.is_some() {
            *cursor = before;
        }
        result
    }

    /// The caller holds the local ready-queue lock, which serializes its cursor.
    fn probe_local_candidate_locked(
        queue: &mut ReadyQueues,
        local_cpu: usize,
        skip_pid: Option<Pid>,
    ) -> bool {
        debug_assert!(local_cpu < max_cpus());
        // SAFETY: the caller holds ready queue local_cpu's lock, as required
        // for every access to its owner-selection continuation.
        let cursor = unsafe { &mut *OWNER_SELECTION_CURSOR[local_cpu].0.get() };
        let queue_epoch = QUEUE_MUTATION_EPOCH[local_cpu].load(Ordering::Acquire);
        let before = *cursor;
        let result = Self::select_next_with_cursor_in_queue(
            queue,
            Some(local_cpu),
            local_cpu,
            skip_pid,
            cursor,
            queue_epoch,
            SELECT_VISIT_BUDGET,
            true,
            None,
        );
        if result.candidate.is_some() || result.priority_retry {
            *cursor = before;
        }
        result.candidate.is_some() || result.priority_retry
    }

    /// Select from queue `queue_cpu` for execution on `target_cpu`.
    ///
    /// The caller holds queue `queue_cpu`'s lock, which also serializes its
    /// continuation cursor. The target is explicit so migration and stealing
    /// never accidentally apply the executing CPU's affinity mask.
    fn select_next_result_locked(
        queue: &mut ReadyQueues,
        queue_cpu: usize,
        target_cpu: usize,
        skip_pid: Option<Pid>,
        current_fair: Option<CurrentFairContribution>,
    ) -> SelectionResult {
        debug_assert!(queue_cpu < max_cpus());
        let cursor = unsafe { &mut *OWNER_SELECTION_CURSOR[queue_cpu].0.get() };
        let queue_epoch = QUEUE_MUTATION_EPOCH[queue_cpu].load(Ordering::Acquire);
        let result = Self::select_next_with_cursor_in_queue(
            queue,
            Some(queue_cpu),
            target_cpu,
            skip_pid,
            cursor,
            queue_epoch,
            SELECT_VISIT_BUDGET,
            false,
            current_fair,
        );
        if let Some((_pid, _)) = result.candidate {
            sched_debug!(
                "[SCHED] selected pid={} after {} visits",
                _pid,
                result.visited
            );
        } else {
            sched_debug!(
                "[SCHED] no ready process in {} bounded visits",
                result.visited
            );
        }
        result
    }

    fn select_next_locked(
        queue: &mut ReadyQueues,
        queue_cpu: usize,
        target_cpu: usize,
        skip_pid: Option<Pid>,
    ) -> Option<(Pid, Priority)> {
        Self::select_next_result_locked(queue, queue_cpu, target_cpu, skip_pid, None).candidate
    }

    fn select_next_for_migration_locked(
        queue: &mut ReadyQueues,
        queue_cpu: usize,
        target_cpu: usize,
        skip_pid: Option<Pid>,
    ) -> Option<(Pid, Priority)> {
        debug_assert!(queue_cpu < max_cpus());
        let cursor = unsafe { &mut *MIGRATION_SELECTION_CURSOR[queue_cpu].0.get() };
        let queue_epoch = QUEUE_MUTATION_EPOCH[queue_cpu].load(Ordering::Acquire);
        Self::select_next_with_cursor_in_queue(
            queue,
            Some(queue_cpu),
            target_cpu,
            skip_pid,
            cursor,
            queue_epoch,
            SELECT_VISIT_BUDGET,
            true,
            None,
        )
        .candidate
    }

    // ========================================================================
    // Per-CPU Queue Helper Functions
    // ========================================================================

    /// Get the current CPU's ready queue
    #[inline]
    fn current_ready_queue() -> &'static Mutex<ReadyQueues> {
        READY_QUEUE.with(|q: &Mutex<ReadyQueues>| unsafe { &*(q as *const Mutex<ReadyQueues>) })
    }

    #[inline]
    fn current_process_slot() -> &'static Mutex<Option<Pid>> {
        CURRENT_PROCESS.with(|slot| unsafe { &*(slot as *const Mutex<Option<Pid>>) })
    }

    /// Get a specific CPU's ready queue
    #[inline]
    fn ready_queue_for_cpu(cpu_id: usize) -> Option<&'static Mutex<ReadyQueues>> {
        READY_QUEUE.get_cpu(cpu_id)
    }

    /// A ready-queue owner may be performing an attacker-scaled
    /// sorted-map mutation with interrupts enabled. Never spin behind that
    /// owner after IF has been cleared: defer the scheduling point instead so
    /// the local CPU can restore IF and make forward progress.
    #[inline]
    fn lock_ready_queue_or_defer<'a>(
        queue: &'a Mutex<ReadyQueues>,
    ) -> Option<spin::MutexGuard<'a, ReadyQueues>> {
        if interrupts::are_enabled() {
            return Some(queue.lock());
        }

        match queue.try_lock() {
            Some(queue) => Some(queue),
            None => {
                current_cpu().set_need_resched();
                None
            }
        }
    }

    /// Calculate the length of a ready queue
    #[inline]
    fn queue_len(queue: &ReadyQueues) -> usize {
        queue.len()
    }

    /// Published runnable length (`nr_running`) of a CPU's queue, excluding
    /// blocked, sleeping, stopped, throttled, provisioning, and zombie tasks
    /// (#460 / sched-3).
    ///
    /// C3 (#90): one atomic load. Placement and balancing are heuristics, and
    /// a length that is one mutation stale is as good to them as the exact
    /// one; taking every queue's lock to read it made every new thread and
    /// every steal pass wait for all the other CPUs.
    #[inline]
    fn published_queue_len(cpu_id: usize) -> usize {
        steal_hint::hint().queue_len(cpu_id)
    }

    /// Record under queue `cpu_id`'s lock that `pid` entered `cpu_id`'s queue
    /// in `lane`, publishing `queue.runnable_len()` (`nr_running`).
    #[inline]
    fn note_enqueued_in_lane(
        queue: &ReadyQueues,
        cpu_id: usize,
        pid: Pid,
        lane: u8,
        priority: Priority,
    ) {
        steal_hint::hint().note_enqueued_with_priority(
            pid,
            cpu_id,
            queue.runnable_len(),
            lane == LANE_RUNNABLE,
            priority < 100,
        );
    }

    /// Record under queue `cpu_id`'s lock that `pid` is now one of its
    /// runnable residents.
    #[inline]
    fn note_enqueued(queue: &ReadyQueues, cpu_id: usize, pid: Pid, priority: Priority) {
        Self::note_enqueued_in_lane(queue, cpu_id, pid, LANE_RUNNABLE, priority);
    }

    /// Record under queue `cpu_id`'s lock that `pid` has left it, publishing
    /// the updated `queue.runnable_len()` (`nr_running`).
    ///
    /// The queue can still hold another entry with the same PID: a reaped
    /// task's PID can be live again before its old entry is dropped. The
    /// record then stays with the entry that remains.
    #[inline]
    fn note_removed(queue: &ReadyQueues, cpu_id: usize, pid: Pid) {
        // Jump only across distinct non-empty `(lane, priority)` buckets instead
        // of scanning all `N` queue entries.
        let same_pid_resident = queue.contains_pid_any_lane(pid);
        steal_hint::hint().note_removed(pid, cpu_id, queue.runnable_len(), same_pid_resident);
    }

    // ========================================================================
    // SMP Kick Mechanism
    //
    // When new work becomes runnable, wake idle CPUs so they can pick it up
    // immediately rather than waiting for the next timer tick.
    // ========================================================================

    /// Cpuset: Compute effective affinity: online CPUs ∩ cpuset mask ∩ task affinity.
    ///
    /// This function combines the process's cpuset membership with its personal
    /// CPU affinity mask to determine which CPUs the task can actually run on.
    /// The result respects both CPU isolation (cpuset) and user-set affinity.
    ///
    /// # R95-6 FIX: Cpuset isolation guarantee
    ///
    /// If the task's affinity mask is disjoint from its cpuset, the intersection
    /// would be empty (0). Since `cpu_allowed()` treats 0 as "all CPUs allowed",
    /// this would create a cpuset escape. To prevent this, an empty intersection
    /// falls back to the cpuset-only mask (ignoring the invalid affinity).
    ///
    /// Edge case: If the cpuset itself has no online CPUs (misconfiguration or
    /// hotplug), the fallback would also be 0. We handle this by returning 1
    /// (only CPU 0 allowed) as a fail-safe - the task will be constrained to
    /// CPU 0 rather than escaping to all CPUs.
    #[inline]
    fn effective_allowed_cpus(proc: &process::Process) -> Option<u64> {
        let online = cpu_local::online_cpu_mask();
        let cg_cpus = kernel_core::cgroup::effective_cpuset_cpus(proc.cgroup_id, online);
        if cg_cpus == 0 {
            return None;
        }
        let cpuset_id = CpusetId(proc.cpuset_id);
        let effective = cpuset::effective_cpus(cpuset_id, proc.allowed_cpus) & cg_cpus;

        // If affinity is disjoint from cpuset/cgroup cpuset, ignore affinity and
        // use the cpuset intersection itself. An empty cpuset has no safe CPU
        // fallback: manufacturing CPU 0 would cross the isolation boundary.
        if effective == 0 {
            if proc.is_kthread && proc.allowed_cpus != 0 {
                return None;
            }
            let cpuset_only = cpuset::effective_cpus(cpuset_id, 0) & cg_cpus;
            if cpuset_only == 0 {
                return None;
            }
            return Some(cpuset_only);
        }

        Some(effective)
    }

    /// fail-closed, nonblocking affinity lookup for IRQ return.
    #[inline]
    fn try_effective_allowed_cpus(proc: &process::Process) -> Option<u64> {
        match try_effective_allowed_cpus_state_inner(proc) {
            EffectiveMaskLookup::Allowed(mask) => Some(mask),
            EffectiveMaskLookup::Empty | EffectiveMaskLookup::Contended => None,
        }
    }

    /// Check whether a CPU is permitted by the affinity mask (bit N = CPU N).
    ///
    /// # R70-3 FIX: Consistent "allowed_cpus == 0" semantics
    ///
    /// Throughout the scheduler, `allowed_cpus == 0` is used to mean "no restriction"
    /// (all CPUs allowed). However, `select_next_locked` was using a direct bitmask
    /// check `(allowed_cpus & cpu_mask) != 0` which returns false when allowed_cpus == 0,
    /// making those tasks unschedulable.
    ///
    /// Fix: Treat `allowed_cpus == 0` as "allowed on all CPUs".
    ///
    /// Guards against CPU IDs >= 64 to avoid undefined behavior from shift overflow.
    #[inline]
    fn cpu_allowed(cpu_id: usize, allowed_cpus: u64) -> bool {
        // allowed_cpus == 0 means "no restriction" (all CPUs allowed)
        // Otherwise, check if the bit for this CPU is set
        allowed_cpus == 0 || (cpu_id < 64 && (allowed_cpus & (1u64 << cpu_id)) != 0)
    }

    /// Public wrapper for `cpu_allowed()` used by runtime tests.
    ///
    /// This allows testing the CPU affinity logic without exposing
    /// internal scheduler implementation details.
    #[inline]
    pub fn cpu_allowed_for_test(cpu_id: usize, allowed_cpus: u64) -> bool {
        Self::cpu_allowed(cpu_id, allowed_cpus)
    }

    /// Send a reschedule IPI to the target CPU.
    ///
    /// This wakes the CPU from its idle HLT loop, causing it to check for
    /// runnable work in its ready queue.
    ///
    /// Re-enabled after R70-4 (context shadow buffer) and R70-5 (AP stack
    /// allocation fix) resolved the double fault issue.
    #[inline]
    fn kick_cpu(cpu_id: usize) {
        send_ipi(cpu_id, IpiType::Reschedule);
    }

    /// Evict tasks executing on CPUs removed from a cpuset mask.
    ///
    /// Sets `need_resched` on every targeted online CPU and sends a reschedule
    /// IPI to remote CPUs so CPU-bound or `SCHED_FIFO` tasks cannot keep
    /// executing on a disallowed CPU after `cpuset_set_cpus` narrows their mask.
    pub(crate) fn kick_cpus_for_cpuset(cpu_mask: u64) {
        let local_cpu = current_cpu_id();
        let mut mask = cpu_mask & cpu_local::online_cpu_mask();
        while mask != 0 {
            let cpu = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if cpu >= max_cpus() {
                break;
            }
            if cpu == local_cpu {
                current_cpu().set_need_resched();
            } else if let Some(target) = PER_CPU_DATA.get_cpu(cpu) {
                target.need_resched.store(true, Ordering::SeqCst);
                Self::kick_cpu(cpu);
            }
        }
    }

    #[inline]
    fn publish_ready_signal<F>(need_resched: &AtomicBool, remote: bool, kick: F)
    where
        F: FnOnce(),
    {
        // Queue publication is level-triggered. Use `SeqCst` so remote callers
        // can pair this with a Dekker check against `wait_kick::is_halted`.
        need_resched.store(true, Ordering::SeqCst);
        if remote {
            kick();
        }
    }

    /// Arm the CPU that owns newly published runnable work. Remote publication
    /// sets `need_resched = true` (`SeqCst`) first and elides the APIC ICR IPI
    /// when Dekker proves the target CPU is not halted AND either actively
    /// polling in `poll_before_halt` or running in its post-boot idle loop
    /// (`!is_halted && (is_polling || (cpu_is_idle && process_deferred_work_ready()))`),
    /// so it observes `need_resched = true` without a KVM VMEXIT and never
    /// misses a halt wake.
    fn arm_ready_cpu(cpu_id: usize) {
        assert!(
            cpu_local::is_cpu_online(cpu_id),
            "runnable work published to an offline CPU"
        );
        let target = PER_CPU_DATA
            .get_cpu(cpu_id)
            .expect("online CPU lacks initialized scheduler state");
        let remote = cpu_id != current_cpu_id();
        Self::publish_ready_signal(&target.need_resched, remote, || {
            let kicks = kernel_core::wait_kick::kicks();
            if kicks.is_halted(cpu_id) {
                Self::kick_cpu(cpu_id);
                return;
            }
            if kicks.is_polling(cpu_id)
                || (Self::cpu_is_idle(cpu_id) && kernel_core::process_deferred_work_ready())
            {
                return;
            }
            Self::kick_cpu(cpu_id);
        });
    }

    /// Wake idle CPUs that are allowed to run the given work.
    ///
    /// Iterates through online CPUs (excluding self) and sends a reschedule IPI
    /// to any CPU that:
    /// 1. Is allowed by the process's CPU affinity mask
    /// 2. Has an empty ready queue (likely idle in HLT)
    ///
    /// This enables rapid work distribution when multiple idle CPUs exist.
    ///
    /// Re-enabled after fixing use-after-unlock race in reschedule_now()
    /// via per-CPU context shadow buffer.
    fn kick_idle_cpus(allowed_cpus: u64) {
        let self_cpu = current_cpu_id();
        for cpu_id in Self::online_cpu_ids() {
            if cpu_id == self_cpu {
                continue;
            }
            // Skip CPUs not in affinity mask (0 means all allowed)
            if allowed_cpus != 0 && !Self::cpu_allowed(cpu_id, allowed_cpus) {
                continue;
            }
            // Only kick if queue is empty (CPU likely idle in HLT)
            let queue_empty = Self::ready_queue_for_cpu(cpu_id)
                .and_then(|queue| Self::lock_ready_queue_or_defer(queue))
                .map(|queue| queue.is_empty())
                .unwrap_or(false);
            if queue_empty {
                Self::kick_cpu(cpu_id);
            }
        }
    }

    /// Send a reschedule IPI to a specific CPU.
    #[allow(dead_code)]
    fn kick_cpu_impl(cpu_id: usize) {
        send_ipi(cpu_id, IpiType::Reschedule);
    }

    /// sub-slice 1b: broadcast a reschedule IPI to ALL other online CPUs.
    ///
    /// Registered as `kernel_core::signal`'s kick callback and invoked after a signal-wake
    /// flips a blocked target `Blocked -> Ready`. Unlike `kick_idle_cpus`, this does NOT gate
    /// on an empty ready queue: a blocked task's PCB stays resident in its owning CPU's
    /// (non-empty) ready queue with state-filtered selection, so the empty-queue heuristic
    /// would skip exactly the CPU that must re-select the now-Ready task. Bounded — only ever
    /// called on an actual wake (a deliverable handler signal to a Blocked task).
    pub fn kick_all_for_reschedule() {
        let self_cpu = current_cpu_id();
        // Also flag the LOCAL CPU's need_resched. A signal that wakes a Blocked
        // sibling on THIS CPU (the dominant path on UP) was previously re-selected only at the
        // next unrelated reschedule (<=1 timeslice latency) because this broadcast only IPI'd
        // OTHER CPUs. Setting the local flag makes the woken task picked up at the next safe
        // point on this CPU too.
        current_cpu().set_need_resched();
        for cpu_id in Self::online_cpu_ids() {
            if cpu_id != self_cpu {
                Self::kick_cpu(cpu_id);
            }
        }
    }

    /// Snapshot the authoritative online-ID bitmap and iterate set
    /// bits. A population count is not an ID ceiling when topology is sparse.
    #[inline]
    fn online_cpu_ids() -> impl Iterator<Item = usize> {
        let mask = cpu_local::online_cpu_mask();
        (0..max_cpus().min(64)).filter(move |&cpu_id| (mask & (1u64 << cpu_id)) != 0)
    }

    /// Bitmap of online CPUs that have an initialized ready queue.
    #[inline]
    fn ready_online_cpu_mask() -> u64 {
        let mut mask = 0u64;
        for cpu_id in Self::online_cpu_ids() {
            if Self::ready_queue_for_cpu(cpu_id).is_some() {
                mask |= 1u64 << cpu_id;
            }
        }
        mask
    }

    /// Lock-free check for whether `cpu_id` currently has no task running on it.
    /// `CURRENT_GENERATION` is `0` when parked in idle/bootstrap and non-zero
    /// (`NEXT_GENERATION` starts at 1) while running any task.
    #[inline]
    fn cpu_is_idle(cpu_id: usize) -> bool {
        CURRENT_GENERATION
            .get(cpu_id)
            .is_some_and(|gen| gen.load(Ordering::Acquire) == 0)
    }

    /// Advisory halt-state check for wake-affine / new-work placement.
    #[inline]
    fn cpu_is_halted_hint(cpu_id: usize) -> bool {
        kernel_core::wait_kick::kicks().is_halted_hint(cpu_id)
    }

    /// Advisory polling-state check for new-work placement.
    #[inline]
    fn cpu_is_polling_hint(cpu_id: usize) -> bool {
        kernel_core::wait_kick::kicks().is_polling_hint(cpu_id)
    }

    /// Select target CPU for new work (idle-aware, polling-preferring, staggered placement).
    ///
    /// Prefers warm actively-polling empty idle CPUs over cold halted CPUs in
    /// staggered ring order after `preferred_cpu` when `preferred_cpu` is busy
    /// running the spawning task, avoiding packing newly spawned threads onto
    /// the parent's core and avoiding waking cold halted cores when a warm
    /// zero-IPI polling core is available.
    ///
    /// # Arguments
    /// * `preferred_cpu` - Default CPU (usually current CPU)
    /// * `allowed_cpus` - Affinity mask (bit N = CPU N allowed). If 0, all CPUs are considered.
    fn target_cpu_for_new_work(
        preferred_cpu: usize,
        allowed_cpus: u64,
        uclamp_min: u32,
        uclamp_max: u32,
    ) -> Option<usize> {
        let online_mask = Self::ready_online_cpu_mask();
        kernel_core::sched_domain::select_topology_target_cpu(
            online_mask,
            preferred_cpu,
            allowed_cpus,
            LOAD_IMBALANCE_THRESHOLD,
            uclamp_min,
            uclamp_max,
            Self::cpu_is_idle,
            Self::cpu_is_halted_hint,
            Self::cpu_is_polling_hint,
            Self::published_queue_len,
        )
    }

    /// Migrate one specific identity-verified Ready task from `src_cpu` to
    /// `dst_cpu`.
    ///
    /// Process context with interrupts enabled and no lock held. Maintains the
    /// canonical `READY_QUEUE -> PCB` lock order, uses non-blocking `try_lock`
    /// on the source queue and PCB, and retains a source rollback slot until
    /// destination publication commits.
    ///
    /// `allow_throttled` permits moving a disallowed task onto an allowed CPU's
    /// queue even while its cgroup quota is throttled (execution still enforces
    /// quota throttling in `select_next_with_cursor` and `prepare_switch`),
    /// preventing post-replenishment stranding on the disallowed queue.
    fn migrate_specific_ready(
        pid: Pid,
        generation: u64,
        src_cpu: usize,
        dst_cpu: usize,
        allow_throttled: bool,
    ) -> bool {
        if src_cpu == dst_cpu || !interrupts::are_enabled() {
            return false;
        }
        let Some(src_queue) = Self::ready_queue_for_cpu(src_cpu) else {
            return false;
        };
        let Some(dst_queue) = Self::ready_queue_for_cpu(dst_cpu) else {
            return false;
        };

        let removed = {
            let Some(mut guard) = src_queue.try_lock() else {
                return false;
            };
            // Membership-based lookup across all lanes (R171-M4-1 / #460: never
            // key by dynamic_priority because PI boosts can drift it, and a
            // freshly woken task may still sit in `LANE_BLOCKED`/`LANE_TIMED`
            // until its CPU drains `wake_ring`).
            let found = guard
                .iter_all_lanes()
                .find_map(|(lane, bucket_prio, bucket)| {
                    let pcb = bucket.get(&pid)?;
                    let mut proc = pcb.try_lock()?;
                    if proc.pid != pid
                        || proc.generation != generation
                        || proc.state != ProcessState::Ready
                        || proc.is_sched_stopped()
                        || proc.on_cpu.load(Ordering::Acquire)
                        || process::is_pending_irq_kill(pid)
                    {
                        return None;
                    }
                    let effective_mask = Self::try_effective_allowed_cpus(&proc)?;
                    if !Self::cpu_allowed(dst_cpu, effective_mask) {
                        return None;
                    }
                    let now_tick = kernel_core::get_ticks();
                    let now_ns = now_tick.saturating_mul(TICK_NS);
                    let debt_state =
                        sched_policy::settle_or_capture_migration_debt_locked(&mut proc, now_ns);
                    let existing_throttle_until = if proc.is_cgroup_throttle_exempt() {
                        None
                    } else {
                        cgroup::cpu_quota_is_throttled_for_cpu(proc.cgroup_id, now_ns, None)
                    };
                    let throttle_until = match (debt_state.throttle_until, existing_throttle_until)
                    {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    let dl_replenish = if proc.sched_policy == sched_policy::SCHED_DEADLINE
                        && proc.dl.is_throttled_at(now_ns)
                    {
                        Some(proc.dl.replenish_ns)
                    } else {
                        None
                    };
                    if !allow_throttled && (throttle_until.is_some() || dl_replenish.is_some()) {
                        if debt_state.throttle_until.is_some() {
                            sched_policy::publish_migrated_debt_tracking(
                                src_cpu,
                                pid,
                                sched_policy::MigrationDebtState {
                                    has_deferred_debt: false,
                                    throttle_until: debt_state.throttle_until,
                                },
                                now_ns,
                                TICK_NS,
                            );
                        }
                        return None;
                    }
                    let sleep_deadline = proc.active_sleep_deadline(now_tick);
                    let src_avg = if proc.sched_class() == SchedClass::Idle {
                        read_idle_avg_vruntime_atomic(src_cpu)
                    } else {
                        read_avg_vruntime_atomic(src_cpu)
                    };
                    proc.eevdf
                        .save_lag_for_reason(src_avg, sched_policy::DequeueReason::Migration);
                    if proc.sched_class() == SchedClass::RealTime {
                        proc.eevdf.rt_enqueue_seq = 0;
                    }
                    Some((
                        lane,
                        bucket_prio,
                        proc.sched_queue_bucket(),
                        sleep_deadline,
                        throttle_until,
                        dl_replenish,
                        debt_state,
                        now_ns,
                    ))
                });
            let Some((
                membership_lane,
                membership_priority,
                eff_prio,
                sleep_deadline,
                throttle_until,
                dl_replenish,
                debt_state,
                debt_now_ns,
            )) = found
            else {
                return false;
            };
            let pcb =
                guard.remove_for_migration_in_lane(membership_lane, membership_priority, &pid);
            if let Some(pcb) = pcb {
                Self::mark_queue_mutated(src_cpu);
                Self::note_removed(&guard, src_cpu, pid);
                Some((
                    pcb,
                    membership_priority,
                    eff_prio,
                    sleep_deadline,
                    throttle_until,
                    dl_replenish,
                    debt_state,
                    debt_now_ns,
                ))
            } else {
                None
            }
        };

        let Some((
            pcb,
            membership_priority,
            eff_prio,
            sleep_deadline,
            throttle_until,
            dl_replenish,
            debt_state,
            debt_now_ns,
        )) = removed
        else {
            return false;
        };

        let merged_debt = sched_policy::MigrationDebtState {
            has_deferred_debt: debt_state.has_deferred_debt,
            throttle_until,
        };
        match Self::try_insert_ready_with_debt(
            dst_queue,
            dst_cpu,
            eff_prio,
            pid,
            Arc::clone(&pcb),
            Some((merged_debt, debt_now_ns)),
        ) {
            Ok(()) => {
                let retired = {
                    src_queue
                        .lock()
                        .commit_migration_removal(membership_priority)
                };
                drop(retired);
                drop(pcb);
                // Re-arm sleep / DL wakeup trackers on `dst_cpu` (deferred-debt
                // and throttle-expiry tracking were already published atomically
                // before `dst_queue`'s lock was released — R8-1 / R8-01).
                if let Some(wake_tick) = sleep_deadline {
                    process::note_sleep_wake_tick(dst_cpu, wake_tick);
                }
                if let Some(dl_ns) = dl_replenish {
                    process::note_dl_replenish_ns(dst_cpu, dl_ns);
                }
                process::note_task_migration(dst_cpu);
                Self::arm_ready_cpu(dst_cpu);
                true
            }
            Err(_) => {
                Self::restore_to_source_with_debt(
                    src_cpu,
                    membership_priority,
                    pid,
                    pcb,
                    Some((merged_debt, debt_now_ns)),
                );
                // Re-note sleep / DL deadlines on `src_cpu` in case a full scan
                // cleared overflow while this task was detached in flight.
                if let Some(wake_tick) = sleep_deadline {
                    process::note_sleep_wake_tick(src_cpu, wake_tick);
                }
                if let Some(dl_ns) = dl_replenish {
                    process::note_dl_replenish_ns(src_cpu, dl_ns);
                }
                false
            }
        }
    }

    /// Wake-affine placement for a freshly readied task (e.g. `futex_wake`).
    ///
    /// Called with interrupts enabled and no lock held. Validates the exact
    /// `(pid, expected_generation)` captured at wake time (rejecting recycled
    /// PIDs) and effective affinity BEFORE keeping an idle/halted `home_cpu`,
    /// so a waiter whose affinity moved off `home_cpu` while blocked is
    /// relocated to an allowed CPU rather than stranded. When `home_cpu` is
    /// permitted and free (or all CPUs are busy), keeps the task on `home_cpu`
    /// for cache/TLB warmth and zero migration.
    pub fn wake_affine_place_pid(pid: Pid, expected_generation: u64) {
        if !interrupts::are_enabled() || cpu_local::online_cpu_mask().count_ones() < 2 {
            return;
        }
        let Some(home_cpu) = steal_hint::hint().queue_cpu(pid) else {
            return;
        };

        let pcb = match process::try_get_process(pid) {
            Some(Some(pcb)) => pcb,
            _ => return,
        };
        let (allowed_cpus, uclamp_min, uclamp_max) = {
            let Some(proc) = pcb.try_lock() else {
                return;
            };
            if proc.pid != pid
                || proc.generation != expected_generation
                || proc.state != ProcessState::Ready
                || proc.is_sched_stopped()
                || proc.on_cpu.load(Ordering::Acquire)
                || process::is_pending_irq_kill(pid)
            {
                return;
            }
            let Some(allowed_cpus) = Self::try_effective_allowed_cpus(&proc) else {
                return;
            };
            (allowed_cpus, proc.sched_util_min, proc.sched_util_max)
        };
        drop(pcb);

        // Zero-migration fast path only AFTER confirming `home_cpu` is still
        // allowed by effective affinity (cpuset ∩ task affinity).
        if Self::cpu_allowed(home_cpu, allowed_cpus)
            && (Self::cpu_is_idle(home_cpu) || Self::cpu_is_halted_hint(home_cpu))
        {
            return;
        }

        let online_mask = Self::ready_online_cpu_mask();
        let Some(target_cpu) = kernel_core::sched_domain::select_topology_wake_affine_cpu(
            online_mask,
            home_cpu,
            allowed_cpus,
            uclamp_min,
            uclamp_max,
            Self::cpu_is_idle,
            Self::cpu_is_halted_hint,
            Self::published_queue_len,
        ) else {
            return;
        };
        if target_cpu == home_cpu {
            return;
        }
        let _ = Self::migrate_specific_ready(pid, expected_generation, home_cpu, target_cpu, false);
    }

    /// Synchronous (`WF_SYNC`) wake-affine placement for pipe / AF_UNIX IPC
    /// wakeups. When the woken peer lives on a different *busy* CPU (e.g. a CPU
    /// running a background spinner) and the waker's own CPU is permitted by
    /// the peer's affinity, co-locates the peer onto the waker's CPU (or an
    /// idle CPU if one exists) so subsequent synchronous ping-pong rounds hit
    /// the local fast path with zero cross-CPU IPIs and zero spinner bouncing.
    pub fn wake_affine_place_pid_sync(pid: Pid, expected_generation: u64) {
        if !interrupts::are_enabled()
            || cpu_local::current_cpu().in_irq()
            || !cpu_local::current_cpu().preemptible()
            || cpu_local::online_cpu_mask().count_ones() < 2
        {
            return;
        }
        let this_cpu = current_cpu_id();
        let Some(home_cpu) = steal_hint::hint().queue_cpu(pid) else {
            return;
        };
        // Fast path: already co-located with the synchronous waker.
        if home_cpu == this_cpu {
            return;
        }

        let pcb = match process::try_get_process(pid) {
            Some(Some(pcb)) => pcb,
            _ => return,
        };
        let (allowed_cpus, uclamp_min, uclamp_max) = {
            let Some(proc) = pcb.try_lock() else {
                return;
            };
            if proc.pid != pid
                || proc.generation != expected_generation
                || proc.state != ProcessState::Ready
                || proc.is_sched_stopped()
                || proc.on_cpu.load(Ordering::Acquire)
                || process::is_pending_irq_kill(pid)
            {
                return;
            }
            let Some(allowed_cpus) = Self::try_effective_allowed_cpus(&proc) else {
                return;
            };
            (allowed_cpus, proc.sched_util_min, proc.sched_util_max)
        };
        drop(pcb);

        // If `home_cpu` is allowed and idle/halted, keep cache warmth there.
        if Self::cpu_allowed(home_cpu, allowed_cpus)
            && (Self::cpu_is_idle(home_cpu) || Self::cpu_is_halted_hint(home_cpu))
        {
            return;
        }

        let online_mask = Self::ready_online_cpu_mask();
        let topo_target = kernel_core::sched_domain::select_topology_wake_affine_cpu(
            online_mask,
            home_cpu,
            allowed_cpus,
            uclamp_min,
            uclamp_max,
            Self::cpu_is_idle,
            Self::cpu_is_halted_hint,
            Self::published_queue_len,
        );
        // Prefer an idle CPU if one exists; otherwise (saturated system where
        // `home_cpu` is busy running e.g. a CPU spinner), pull onto `this_cpu`
        // (Linux `WF_SYNC`) so the synchronous waker hands off directly without
        // cross-CPU IPIs or spinner contention.
        let target_cpu = match topo_target {
            Some(cpu)
                if cpu != home_cpu && (Self::cpu_is_idle(cpu) || Self::cpu_is_halted_hint(cpu)) =>
            {
                cpu
            }
            _ if Self::cpu_allowed(this_cpu, allowed_cpus) => this_cpu,
            Some(cpu) if cpu != home_cpu => cpu,
            _ => return,
        };
        let _ = Self::migrate_specific_ready(pid, expected_generation, home_cpu, target_cpu, false);
    }

    /// Push one specific disallowed off-CPU Ready task from `local_cpu` to an
    /// allowed online CPU. Returns `true` if the task is no longer stranded on
    /// `local_cpu` (migrated, already moved/reaped, or now allowed/unrunnable),
    /// or `false` if transient lock contention requires a retry.
    fn try_push_one_disallowed(local_cpu: usize, pid: Pid, expected_generation: u64) -> bool {
        if steal_hint::hint().queue_cpu(pid) != Some(local_cpu) {
            return true;
        }
        let allowed_cpus = match process::try_with_process_ref_irq(pid, |pcb| {
            let Some(proc) = pcb.try_lock() else {
                return Err(false);
            };
            if proc.pid != pid
                || proc.generation != expected_generation
                || proc.state != ProcessState::Ready
                || proc.is_sched_stopped()
                || proc.on_cpu.load(Ordering::Acquire)
                || process::is_pending_irq_kill(pid)
            {
                return Err(true);
            }
            let allowed_cpus = match try_effective_allowed_cpus_state_inner(&proc) {
                EffectiveMaskLookup::Allowed(mask) => mask,
                EffectiveMaskLookup::Empty => return Err(true),
                EffectiveMaskLookup::Contended => return Err(false),
            };
            if Self::cpu_allowed(local_cpu, allowed_cpus) {
                return Err(true);
            }
            Ok(allowed_cpus)
        }) {
            None => return false,
            Some(None) => return true,
            Some(Some(Err(done))) => return done,
            Some(Some(Ok(mask))) => mask,
        };

        let online_mask = Self::ready_online_cpu_mask();
        if (allowed_cpus & online_mask) == 0 {
            return true;
        }
        let Some(target_cpu) = kernel_core::wait_kick::select_wake_affine_cpu(
            online_mask,
            local_cpu,
            allowed_cpus,
            Self::cpu_is_idle,
            Self::cpu_is_halted_hint,
            Self::published_queue_len,
        ) else {
            return true;
        };
        if target_cpu == local_cpu {
            return true;
        }
        // Migrate disallowed residents onto an allowed CPU even if currently
        // quota-throttled (execution still enforces quota throttling), so quota
        // replenishment never leaves the task stranded on the disallowed queue.
        if Self::migrate_specific_ready(pid, expected_generation, local_cpu, target_cpu, true) {
            return true;
        }
        // If another CPU already stole or removed `pid` in the meantime, no
        // retry is needed (a concurrent rollback re-arms `source_cpu` in
        // `restore_to_source`); otherwise keep the obligation armed.
        steal_hint::hint().queue_cpu(pid) != Some(local_cpu)
    }

    /// Push all off-CPU Ready residents of `local_cpu` whose effective affinity
    /// excludes `local_cpu` onto allowed online CPUs (IF-on, no locks held).
    ///
    /// Re-arms `PENDING_AFFINITY_MIGRATE` whenever any lock contention or batch
    /// overflow leaves work unverified, so no disallowed task can ever strand.
    fn drain_pending_affinity_migrate() {
        if !interrupts::are_enabled() {
            return;
        }
        let has_pending =
            PENDING_AFFINITY_MIGRATE.with(|slot| slot.pending.load(Ordering::Acquire));
        if !has_pending {
            return;
        }
        let local_cpu = current_cpu_id();
        // Clear `pending` before `overflow` (reverse of remote `restore_to_source`'s
        // `overflow = true; pending = true` SeqCst pair) so no concurrent rollback
        // can have its `overflow` cleared without leaving `pending == true` with
        // `hint_pid == 0` (which forces a full scan on the next pass).
        let (overflow, hint_pid, hint_gen) = interrupts::without_interrupts(|| {
            current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_AFFINITY_MIGRATE);
            PENDING_AFFINITY_MIGRATE.with(|slot| {
                let pid = slot.hint_pid.swap(0, Ordering::AcqRel);
                let gen = if pid != 0 {
                    slot.hint_gen.load(Ordering::Acquire)
                } else {
                    0
                };
                slot.pending.store(false, Ordering::SeqCst);
                let overflow = slot.overflow.swap(false, Ordering::SeqCst);
                (overflow, pid, gen)
            })
        });

        // O(1) fast path: single disallowed task switched out with no overflow.
        if !overflow && hint_pid != 0 {
            if Self::try_push_one_disallowed(local_cpu, hint_pid as Pid, hint_gen) {
                return;
            }
        }

        // Full scan / retry path: inspect this CPU's ready queue for every
        // off-CPU Ready disallowed task (handles consecutive IRQ-return
        // handoffs, rollbacks, and transient lock contention without losing any task).
        const BATCH_CAP: usize = 8;
        let mut batch = [(0usize, 0u64); BATCH_CAP];
        let mut count = 0usize;
        let mut retry_needed = false;

        if let Some(queue_ref) = Self::ready_queue_for_cpu(local_cpu) {
            if let Some(guard) = queue_ref.try_lock() {
                let online_mask = Self::ready_online_cpu_mask();
                'scan: for (_prio, bucket) in guard.iter() {
                    for (&pid, pcb) in bucket.iter() {
                        if process::is_pending_irq_kill(pid) {
                            continue;
                        }
                        let Some(proc) = pcb.try_lock() else {
                            retry_needed = true;
                            continue;
                        };
                        if proc.state != ProcessState::Ready
                            || proc.is_sched_stopped()
                            || proc.on_cpu.load(Ordering::Acquire)
                        {
                            continue;
                        }
                        let mask = match try_effective_allowed_cpus_state_inner(&proc) {
                            EffectiveMaskLookup::Allowed(mask) => mask,
                            EffectiveMaskLookup::Empty => continue,
                            EffectiveMaskLookup::Contended => {
                                retry_needed = true;
                                continue;
                            }
                        };
                        if Self::cpu_allowed(local_cpu, mask) || (mask & online_mask) == 0 {
                            continue;
                        }
                        if count == BATCH_CAP {
                            retry_needed = true;
                            break 'scan;
                        }
                        batch[count] = (pid, proc.generation);
                        count += 1;
                    }
                }
            } else {
                retry_needed = true;
            }
        }

        for &(pid, gen) in &batch[..count] {
            if !Self::try_push_one_disallowed(local_cpu, pid, gen) {
                retry_needed = true;
            }
        }

        if retry_needed {
            interrupts::without_interrupts(|| {
                PENDING_AFFINITY_MIGRATE.with(|slot| {
                    slot.overflow.store(true, Ordering::SeqCst);
                    slot.pending.store(true, Ordering::SeqCst);
                });
                current_cpu().set_sched_pending_flag(cpu_local::SCHED_FLAG_AFFINITY_MIGRATE);
            });
        }
    }

    #[inline]
    fn mark_queue_mutated(cpu_id: usize) {
        if let Some(epoch) = QUEUE_MUTATION_EPOCH.get(cpu_id) {
            epoch.fetch_add(1, Ordering::Release); // lint-fetch-add: allow (queue generation)
        }
    }

    /// REVIEW FIX: publish one ready membership with detached backing
    /// preparation. Snapshot/recheck makes concurrent queue growth harmless:
    /// an undersized candidate is discarded outside the lock and retried. Both
    /// obsolete and unused backings leave the ready-queue critical section
    /// before their destructors run.
    fn try_insert_ready(
        queue_ref: &Mutex<ReadyQueues>,
        queue_cpu: usize,
        priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
    ) -> Result<(), process::SchedulerAddError> {
        if !interrupts::are_enabled() {
            return Err(process::SchedulerAddError::Unavailable);
        }
        Self::insert_ready_detached_with_debt(queue_ref, queue_cpu, priority, pid, pcb, None)
    }

    fn try_insert_ready_with_debt(
        queue_ref: &Mutex<ReadyQueues>,
        queue_cpu: usize,
        priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
        migrated_debt: Option<(sched_policy::MigrationDebtState, u64)>,
    ) -> Result<(), process::SchedulerAddError> {
        if !interrupts::are_enabled() {
            return Err(process::SchedulerAddError::Unavailable);
        }
        Self::insert_ready_detached_with_debt(
            queue_ref,
            queue_cpu,
            priority,
            pid,
            pcb,
            migrated_debt,
        )
    }

    /// The body of `try_insert_ready`. Every production caller goes through
    /// that function and its interrupts-on rule. The boot-time steal-hint
    /// probe calls this directly: it runs before the BSP enables interrupts,
    /// on a queue that no CPU schedules from yet.
    fn insert_ready_detached(
        queue_ref: &Mutex<ReadyQueues>,
        queue_cpu: usize,
        priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
    ) -> Result<(), process::SchedulerAddError> {
        Self::insert_ready_detached_with_debt(queue_ref, queue_cpu, priority, pid, pcb, None)
    }

    fn insert_ready_detached_with_debt(
        queue_ref: &Mutex<ReadyQueues>,
        queue_cpu: usize,
        priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
        migrated_debt: Option<(sched_policy::MigrationDebtState, u64)>,
    ) -> Result<(), process::SchedulerAddError> {
        let mut value = Some(pcb);
        let mut prepared: Option<PreparedReadyBacking<ProcessControlBlock>> = None;

        for _ in 0..READY_INSERT_RETRY_LIMIT {
            let candidate = prepared.take();
            let mut unused = None;
            let mut retired = None;
            // Process-context queue mutation deliberately runs with IF enabled.
            // AdmittedMap is Vec-backed, so backing replacement and sorted
            // insertion can move attacker-scaled entries.
            let step = (|| {
                let Some(mut queue) = Self::lock_ready_queue_or_defer(queue_ref) else {
                    unused = candidate;
                    return Err(process::SchedulerAddError::Unavailable);
                };
                if queue.contains_key_any_lane(priority, pid) {
                    unused = candidate;
                    return Err(process::SchedulerAddError::InvalidState);
                }

                let Some(required) = queue
                    .len()
                    .checked_add(queue.protected_slots(priority))
                    .and_then(|needed| needed.checked_add(1))
                else {
                    unused = candidate;
                    return Err(process::SchedulerAddError::NoMemory);
                };

                if required > queue.capacity() {
                    let Some(doubled) = queue.capacity().max(4).checked_mul(2) else {
                        unused = candidate;
                        return Err(process::SchedulerAddError::NoMemory);
                    };
                    let preferred = doubled.max(required);
                    match candidate {
                        Some(candidate) if candidate.capacity() >= required => {
                            retired = Some(
                                queue
                                    .bucket_mut(priority)
                                    .install_prepared_deferred(candidate)
                                    .expect("RF180-46 prepared scheduler backing invariant"),
                            );
                        }
                        stale => {
                            unused = stale;
                            return Ok(Some((preferred, required)));
                        }
                    }
                } else {
                    unused = candidate;
                }

                let entry = value
                    .take()
                    .expect("RF180-46 scheduler insert retried after publication");
                // Determine initial lane while holding BOTH `READY_QUEUE` (L3)
                // and `entry` PCB lock (L5) so non-runnable reservations
                // (`Provisioning`) and blocked/sleeping/throttled inserts never
                // inflate `nr_running` or race with a concurrent wake (#460).
                let tracked = queue_cpu < max_cpus() && steal_hint::hint().tracks_pid(pid);
                let lock_owner = if tracked { Some(entry.clone()) } else { None };
                let proc_guard = lock_owner.as_ref().and_then(|arc| arc.try_lock());
                let pre_epochs = PreParkEpochs::sample(queue_cpu);
                let (initial_lane, timed_watermarks) = if let Some(ref proc) = proc_guard {
                    let now_tick = kernel_core::get_ticks();
                    let now_ns = now_tick.saturating_mul(TICK_NS);
                    let mono_ns = kernel_core::time::monotonic_ns();
                    let rt_now_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
                    match Self::classify_task_lane_locked(
                        proc, queue_cpu, now_tick, now_ns, mono_ns, rt_now_ns, false, false,
                    ) {
                        Some(TaskLaneClassification::Blocked) => (LANE_BLOCKED, None),
                        Some(TaskLaneClassification::Timed {
                            sleep_tick,
                            real_sleep_tick,
                            sleep_mono_ns,
                            throttle_ns,
                            rt_ns,
                        }) => (
                            LANE_TIMED,
                            Some((
                                sleep_tick,
                                real_sleep_tick,
                                sleep_mono_ns,
                                throttle_ns,
                                rt_ns,
                            )),
                        ),
                        Some(TaskLaneClassification::Runnable) | None => (LANE_RUNNABLE, None),
                    }
                } else {
                    (LANE_RUNNABLE, None)
                };
                let was_empty_parked = match initial_lane {
                    LANE_BLOCKED => queue.blocked_len() == 0,
                    LANE_TIMED => queue.timed_len() == 0,
                    _ => false,
                };
                if let Err((_pid, returned)) = queue
                    .bucket_mut_in_lane(initial_lane, priority)
                    .insert_unique_reserved(pid, entry)
                {
                    drop(proc_guard);
                    value = Some(returned);
                    drop(lock_owner);
                    return Err(process::SchedulerAddError::InvalidState);
                }
                if queue_cpu < max_cpus() {
                    // SAFETY: caller holds `READY_QUEUE[queue_cpu]`.
                    let state = unsafe { &mut *PARKED_RECONCILE_STATE[queue_cpu].0.get() };
                    if was_empty_parked {
                        if initial_lane == LANE_BLOCKED {
                            state.blocked_cursor = None;
                            state.blocked_sweep_contended = false;
                            state.blocked_priority_contended = false;
                            state.synced_blocked_epoch = pre_epochs.blocked;
                            state.synced_priority_blocked_epoch = pre_epochs.priority_blocked;
                        } else if initial_lane == LANE_TIMED {
                            state.timed_cursor = None;
                            state.timed_sweep_contended = false;
                            state.timed_priority_contended = false;
                            state.synced_timed_epoch = pre_epochs.timed;
                            state.synced_priority_timed_epoch = pre_epochs.priority_timed;
                            state.clear_timed_watermarks();
                        }
                    }
                    if let Some((sleep_tick, real_sleep_tick, sleep_mono_ns, throttle_ns, rt_ns)) =
                        timed_watermarks
                    {
                        state.record_timed_watermark(
                            sleep_tick,
                            real_sleep_tick,
                            sleep_mono_ns,
                            throttle_ns,
                            rt_ns,
                        );
                    }
                }
                Self::mark_queue_mutated(queue_cpu);
                Self::note_enqueued_in_lane(&queue, queue_cpu, pid, initial_lane, priority);
                drop(proc_guard);
                drop(lock_owner);
                // Publish transferred deferred cgroup debt and throttle expiry
                // BEFORE releasing the destination queue lock so a remote
                // selector cannot admit a shared-cgroup DL sibling against
                // stale quota eligibility before source cleanup runs (R8-1 / R8-01).
                sched_policy::publish_migrated_debt_under_queue_lock(
                    queue_cpu,
                    pid,
                    migrated_debt,
                    TICK_NS,
                );
                Ok(None)
            })();

            // Dropping a prepared candidate rolls back its reservation; dropping
            // a retired backing frees storage before releasing its committed
            // charge. Neither destructor may run under a ready-queue lock.
            drop(unused);
            drop(retired);

            match step? {
                None => return Ok(()),
                Some((preferred, required)) => {
                    prepared =
                        match PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, preferred)
                        {
                            Ok(candidate) => Some(candidate),
                            Err(_) if preferred != required => Some(
                                PreparedAdmittedMapCapacity::try_new(
                                    HeapClass::Scheduler,
                                    required,
                                )
                                .map_err(|_| process::SchedulerAddError::NoMemory)?,
                            ),
                            Err(_) => return Err(process::SchedulerAddError::NoMemory),
                        };
                }
            }
        }

        Err(process::SchedulerAddError::NoMemory)
    }

    /// identity-bound membership remove on one ready queue.
    ///
    /// Drops the PID slot only when the queued PCB's generation matches.
    /// Generation mismatch (recycled PID) or missing entry → no-op.
    /// Zero heap allocation; process-context only (holds PCB lock briefly).
    fn remove_identity_from_ready_queues(
        queue: &mut ReadyQueues,
        queue_cpu: Option<usize>,
        pid: Pid,
        generation: u64,
    ) -> (
        Option<ProcessControlBlock>,
        Option<RetiredReadyBacking<ProcessControlBlock>>,
    ) {
        // Membership scan across all lanes: PI boost can drift dynamic_priority
        // from the bucket key, and reaped zombies normally sit in `LANE_BLOCKED`.
        let match_slot = queue.iter_all_lanes().find_map(|(lane, priority, bucket)| {
            let pcb = bucket.get(&pid)?;
            let proc = pcb.lock();
            if proc.pid == pid && proc.generation == generation {
                Some((lane, priority))
            } else {
                None
            }
        });
        let Some((lane, priority)) = match_slot else {
            return (None, None);
        };
        let removed = queue.remove_ordinary_in_lane(lane, priority, &pid);
        if removed.0.is_some() {
            if let Some(cpu_id) = queue_cpu {
                Self::mark_queue_mutated(cpu_id);
                Self::note_removed(queue, cpu_id, pid);
            }
        }
        removed
    }

    /// identity-bound queue purge for reaped tasks.
    ///
    /// `cleanup_zombie` clears the PROCESS_TABLE slot before the scheduler
    /// notifier runs. A recycled PID may already be live and enqueued under the
    /// same numeric id with a *new* generation. Removing by PID alone would
    /// orphan that successor (task-resurrection / ABA class).
    ///
    /// Contract:
    /// - Drop the slot only when the queued PCB's `(pid, generation)` matches.
    /// - Missing entry / generation mismatch: no-op (idempotent double-remove).
    /// - Process-context only (cleanup_zombie / reaper); may take PCB locks.
    ///
    /// C3 (#90): the task's queue is on record, so one lock is taken where
    /// this used to take every CPU's. The record is a hint, not the
    /// guarantee: a task that is not found where the record points (a
    /// recycled PID's record names the successor's queue) is looked for in
    /// every queue as before.
    fn remove_identity_from_all_queues(pid: Pid, generation: u64) {
        let recorded = steal_hint::hint().queue_cpu(pid);
        if let Some(cpu_id) = recorded {
            if Self::remove_identity_from_queue_of(cpu_id, pid, generation) {
                return;
            }
        }
        for cpu_id in 0..max_cpus() {
            if Some(cpu_id) != recorded {
                Self::remove_identity_from_queue_of(cpu_id, pid, generation);
            }
        }
    }

    /// Lock `cpu_id`'s queue and drop the exact identity from it. Returns
    /// whether it was there.
    fn remove_identity_from_queue_of(cpu_id: usize, pid: Pid, generation: u64) -> bool {
        let Some(queue) = Self::ready_queue_for_cpu(cpu_id) else {
            return false;
        };
        let (removed, retired) = {
            let mut guard = queue.lock();
            Self::remove_identity_from_ready_queues(&mut guard, Some(cpu_id), pid, generation)
        };
        let found = removed.is_some();
        drop(removed);
        drop(retired);
        found
    }

    /// Remove `pid` from whichever priority bucket of `queue` actually holds it — MEMBERSHIP
    /// based. NEVER key the removal off `pcb.dynamic_priority`: a futex PI boost
    /// (`Process::apply_pi_boost`) mutates `dynamic_priority` WITHOUT rebucketing the ready
    /// task (it only `request_resched`es — see ipc/futex.rs), so the live priority can drift
    /// away from the bucket key the task was inserted under. A priority-keyed remove would
    /// then silently miss the real bucket; if the caller still enqueues the task elsewhere
    /// (work-stealing), the SAME PCB ends up double-queued across two CPUs.
    /// Returns the removed PCB (the queue's own `Arc`), or `None` if `pid` was not present.
    fn remove_pid_from_queue(
        queue: &mut ReadyQueues,
        queue_cpu: Option<usize>,
        pid: Pid,
    ) -> Option<(ProcessControlBlock, Priority)> {
        let (lane, key) = queue.iter_all_lanes().find_map(|(lane, k, bucket)| {
            if bucket.contains_key(&pid) {
                Some((lane, k))
            } else {
                None
            }
        })?;
        // Migration is a remove-then-publish transaction. Protect the exact
        // admitted source slot from every competing enqueue until destination
        // publication succeeds or rollback restores this membership.
        let pcb = queue.remove_for_migration_in_lane(lane, key, &pid);
        if pcb.is_some() {
            if let Some(cpu_id) = queue_cpu {
                Self::mark_queue_mutated(cpu_id);
                Self::note_removed(queue, cpu_id, pid);
            }
        }
        pcb.map(|pcb| (pcb, key))
    }

    /// Pop a ready process from a queue (for migration)
    fn pop_ready_process(
        queue: &mut ReadyQueues,
        queue_cpu: usize,
        target_cpu: usize,
    ) -> Option<(Pid, ProcessControlBlock, Priority)> {
        let (pid, priority) =
            Self::select_next_for_migration_locked(queue, queue_cpu, target_cpu, None)?;
        let (removed, membership_priority) =
            Self::remove_pid_from_queue(queue, Some(queue_cpu), pid)
                .expect("selected migration candidate disappeared under its queue lock");
        let _ = priority;
        Some((pid, removed, membership_priority))
    }

    /// Try to steal a ready process from another CPU.
    ///
    /// F11: every other online CPU with queued work is a source, tried
    /// from the most to the least loaded. Trying only the most loaded queue
    /// stranded a task pinned to this CPU anywhere else: a stress worker that
    /// pinned itself to CPU 3 while running on CPU 2 was re-queued on CPU 2,
    /// which may not run it, while CPU 3 kept probing CPU 0 (longer only
    /// because it also held a Blocked task) and idled forever. Queue lengths
    /// count Blocked members, so the longest queue need not hold a candidate.
    ///
    /// C3 (#90): the scan waits for no lock. It skips a queue that has
    /// published nothing since this CPU last examined every entry of it
    /// (`steal_hint`), and it skips, for this pass, a queue whose lock is
    /// held. Under multi-threaded TCG each wait for one of these locks went
    /// through QEMU's global lock, and at 16 vCPUs 86% of the kernel's PAUSEs
    /// were such waits.
    fn steal_one(current_pid: Option<Pid>) -> Option<StolenTask> {
        let local_cpu = current_cpu_id();
        if cpu_local::online_cpu_mask().count_ones() < 2 {
            return None;
        }
        Self::steal_pass(local_cpu, Self::online_cpu_ids(), current_pid, true)
    }

    /// One steal pass of `local_cpu` over `candidates`.
    ///
    /// For each source: read its wake sequence, skip it if this CPU has seen
    /// that sequence, otherwise try its lock and examine it. The sequence is
    /// read before anything else about the queue; that order is what makes a
    /// stored mark safe (see `steal_hint`).
    ///
    /// Every `LOAD_BALANCE_INTERVAL_TICKS` of this CPU's ticks a pass ignores
    /// the marks, so a publication the kernel failed to make delays a steal
    /// and never loses it. That pass stays due until one has looked at every
    /// source: a pass cut short by a steal, or by a held lock, is repeated.
    /// Only a pass whose candidates are every online CPU (`all_sources`) can
    /// be that pass; the runtime probe's passes over one queue never are.
    fn steal_pass(
        local_cpu: usize,
        candidates: impl Iterator<Item = usize>,
        current_pid: Option<Pid>,
        all_sources: bool,
    ) -> Option<StolenTask> {
        let hint = steal_hint::hint();
        let full_pass = all_sources && hint.full_pass_due(local_cpu);

        // `online_cpu_ids` covers at most 64 CPUs.
        let mut sources = [(0usize, 0usize, 0u64); 64];
        let mut count = 0usize;
        for cpu_id in candidates {
            if cpu_id == local_cpu || count == sources.len() {
                continue;
            }
            let Some(seq) = hint.scan_begin(local_cpu, cpu_id, full_pass) else {
                continue;
            };
            let len = Self::published_queue_len(cpu_id);
            if len == 0 && !hint.has_pending_unpark(cpu_id) {
                hint.scan_end(local_cpu, cpu_id, seq, ScanOutcome::Empty);
                continue;
            }
            sources[count] = (len, cpu_id, seq);
            count += 1;
        }
        let sources = &mut sources[..count];
        Self::sort_steal_sources(local_cpu, sources);

        let mut every_source_examined = true;
        for &(_, source_cpu, seq) in sources.iter() {
            let (outcome, stolen) = Self::steal_from(source_cpu, local_cpu, current_pid);
            hint.scan_end(local_cpu, source_cpu, seq, outcome);
            if stolen.is_some() {
                return stolen;
            }
            every_source_examined &= outcome != ScanOutcome::LockHeld;
        }
        if full_pass && every_source_examined {
            hint.complete_full_pass(local_cpu);
        }
        None
    }

    /// Staggered ring distance from `local_cpu` so concurrent idle thieves
    /// break equal-length ties toward distinct source queues (#109).
    #[inline]
    fn steal_source_rank(local_cpu: usize, source_cpu: usize) -> usize {
        source_cpu.wrapping_sub(local_cpu) & 63
    }

    /// Sort candidate steal sources: strictly longer queues first, then
    /// staggered by distance from `local_cpu` to reduce lock collisions.
    fn sort_steal_sources(local_cpu: usize, sources: &mut [(usize, usize, u64)]) {
        sources.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0).then_with(|| {
                Self::steal_source_rank(local_cpu, a.1)
                    .cmp(&Self::steal_source_rank(local_cpu, b.1))
            })
        });
    }

    /// Look once at `source_cpu`'s queue for a task that may run on
    /// `local_cpu`, and remove it from that queue.
    ///
    /// C3 (#90): `try_lock` only. A held lock means another CPU is working on
    /// the queue; this pass skips it and the next one tries again.
    fn steal_from(
        source_cpu: usize,
        local_cpu: usize,
        current_pid: Option<Pid>,
    ) -> (ScanOutcome, Option<StolenTask>) {
        let Some(queue) = Self::ready_queue_for_cpu(source_cpu) else {
            return (ScanOutcome::Inconclusive, None);
        };
        let Some(mut guard) = queue.try_lock() else {
            return (ScanOutcome::LockHeld, None);
        };
        debug_assert!(source_cpu < max_cpus());
        // SAFETY: the guard above is queue `source_cpu`'s lock, which
        // serializes every access to its migration cursor.
        let cursor = unsafe { &mut *MIGRATION_SELECTION_CURSOR[source_cpu].0.get() };
        let hold =
            Self::steal_hold_locked(&mut guard, Some(source_cpu), cursor, local_cpu, current_pid);
        drop(guard);
        let outcome = Self::hold_outcome(&hold);
        // Stealing is a Ready-to-Ready migration. The normal
        // local selection transaction claims Running/on_cpu only after
        // destination publication has completed.
        let stolen_debt = hold.stolen_debt;
        let stolen_now_ns = hold.stolen_now_ns;
        let stolen = hold
            .stolen
            .map(|(pid, pcb, priority, membership_priority)| {
                (
                    pid,
                    pcb,
                    priority,
                    source_cpu,
                    membership_priority,
                    stolen_debt,
                    stolen_now_ns,
                )
            });
        (outcome, stolen)
    }

    /// What a hold tells the hint. Only a hold that proved the queue has
    /// nothing for this thief may be remembered.
    fn hold_outcome(hold: &StealHold) -> ScanOutcome {
        if hold.stolen.is_some() {
            ScanOutcome::Stolen
        } else if hold.conclusive {
            ScanOutcome::Conclusive
        } else {
            ScanOutcome::Inconclusive
        }
    }

    /// The work of one hold of a source queue's lock: windows of the bounded
    /// selector for `local_cpu`, at most `STEAL_VISITS_PER_HOLD`
    /// visits in all, each candidate revalidated under its PCB lock.
    ///
    /// The caller holds the queue's lock, which also serializes `cursor`.
    /// `queue_cpu` is `None` for a queue that is not a CPU's (the self-test).
    ///
    /// The hold is conclusive when it found no candidate at all, it visited
    /// every entry, and no entry was rejected for a reason that can end
    /// without a publication. The selector walks the queue in cyclic order
    /// and the windows of one hold continue each other, so `queue.len()`
    /// consecutive visits cover every entry wherever the cursor stood; until
    /// a candidate appears, a hold stops there. A hold whose candidate is
    /// then refused is never conclusive: the selector returns only the best
    /// entry of a window, and another runnable one may have been passed over
    /// behind it.
    fn steal_hold_locked(
        queue: &mut ReadyQueues,
        queue_cpu: Option<usize>,
        cursor: &mut SelectionCursorState,
        local_cpu: usize,
        current_pid: Option<Pid>,
    ) -> StealHold {
        // Reconcile pending wakes/expiries into `LANE_RUNNABLE` before reading
        // `residents = queue.runnable_len()` so thieves inspect ONLY runnable
        // tasks and achieve conclusive scans even when thousands of blocked
        // residents sit in `LANE_BLOCKED` (#460 / sched-3).
        let incomplete_reconcile = if let Some(cpu) = queue_cpu {
            let now_tick = kernel_core::get_ticks();
            let now_ns = now_tick.saturating_mul(TICK_NS);
            let mono_ns = kernel_core::time::monotonic_ns();
            let rt_now_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
            Self::sync_runnable_index_locked(queue, cpu, now_tick, now_ns, mono_ns, rt_now_ns, true)
        } else {
            false
        };
        let residents = queue.runnable_len();
        let queue_epoch = queue_cpu
            .and_then(|cpu_id| QUEUE_MUTATION_EPOCH.get(cpu_id))
            .map(|epoch| epoch.load(Ordering::Acquire))
            .unwrap_or(0);
        let mut visited = 0usize;
        let mut conclusive = !incomplete_reconcile;
        let mut candidate_seen = false;
        let mut skip_pid = current_pid;
        for _ in 0..=STEAL_WINDOWS_PER_HOLD {
            // After a refused candidate, later windows revisit the entries
            // the selector passed over behind it, as before C3.
            let turn = if candidate_seen {
                usize::MAX
            } else {
                residents.saturating_sub(visited)
            };
            let budget = SELECT_VISIT_BUDGET
                .min(STEAL_VISITS_PER_HOLD.saturating_sub(visited))
                .min(turn);
            if budget == 0 {
                break;
            }
            let selection = Self::select_next_with_cursor_in_queue(
                queue,
                queue_cpu,
                local_cpu,
                skip_pid,
                cursor,
                queue_epoch,
                budget,
                true,
                None,
            );
            visited = visited.saturating_add(selection.visited);
            conclusive &= !selection.transient_reject;
            let Some((pid, _selected_priority)) = selection.candidate else {
                continue;
            };
            candidate_seen = true;
            conclusive = false;
            skip_pid = Some(pid);
            // Skip if this is the current process
            if Some(pid) == current_pid {
                continue;
            }
            let Some(mut pcb) = queue.get_runnable_by_pid(pid).and_then(|p| p.try_lock()) else {
                continue;
            };
            // Source ready-queue locks are held while
            // selecting a victim.  The blocking cpuset registry read
            // would invert the scheduler/cpuset lock order and can
            // deadlock against affinity updates.  Use the non-blocking
            // snapshot; contention simply leaves the task in place for a
            // later steal attempt.
            let Some(effective_mask) = Self::try_effective_allowed_cpus(&pcb) else {
                continue;
            };
            let now_tick = kernel_core::get_ticks();
            let now_ns = now_tick.saturating_mul(TICK_NS);
            let debt_state =
                sched_policy::settle_or_capture_migration_debt_locked(&mut pcb, now_ns);
            let newly_throttled =
                !pcb.is_cgroup_throttle_exempt() && debt_state.throttle_until.is_some();
            if pcb.state != ProcessState::Ready
                || pcb.on_cpu.load(Ordering::Acquire) // Outgoing save not yet durable
                || pcb.is_sched_stopped() // Also skip job-control/ptrace stopped processes
                || process::is_pending_irq_kill(pid) // don't steal IRQ-killed tasks
                || !Self::cpu_allowed(local_cpu, effective_mask)
                || pcb.is_sleeping_at(now_tick)
                || newly_throttled
                || (!pcb.is_cgroup_throttle_exempt()
                    && cgroup::cpu_quota_is_throttled_for_cpu(pcb.cgroup_id, now_ns, queue_cpu)
                        .is_some())
                || (pcb.sched_policy == sched_policy::SCHED_DEADLINE
                    && pcb.dl.is_throttled_at(now_ns))
                || dispatch_class(
                    &pcb,
                    local_cpu,
                    sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns),
                )
                .is_none()
            {
                if let (Some(src_cpu), Some(until)) = (queue_cpu, debt_state.throttle_until) {
                    if until != u64::MAX {
                        cgroup::note_throttle_expiry_on_cpu(src_cpu, until);
                    }
                }
                continue;
            }
            let priority = pcb.sched_queue_bucket();
            let src_avg = queue_cpu.map_or(0, |c| {
                if pcb.sched_class() == SchedClass::Idle {
                    read_idle_avg_vruntime_atomic(c)
                } else {
                    read_avg_vruntime_atomic(c)
                }
            });
            pcb.eevdf
                .save_lag_for_reason(src_avg, sched_policy::DequeueReason::Migration);
            if pcb.sched_class() == SchedClass::RealTime {
                pcb.eevdf.rt_enqueue_seq = 0;
            }
            drop(pcb);
            // Remove from the source queue by MEMBERSHIP, NOT by the
            // (possibly PI-drifted) `priority` above. Keying the remove off
            // `pcb.dynamic_priority` could miss the real bucket and leave the PCB in the
            // source queue while the caller (`select_next_process`) inserts it locally —
            // double-queuing one PCB across two CPUs. Only steal if the remove succeeded.
            let (stolen, membership_priority) = Self::remove_pid_from_queue(queue, queue_cpu, pid)
                .expect("selected steal candidate disappeared under its queue lock");
            return StealHold {
                stolen: Some((pid, stolen, priority, membership_priority)),
                stolen_debt: debt_state,
                stolen_now_ns: now_ns,
                visited,
                conclusive: false,
            };
        }
        StealHold {
            stolen: None,
            stolen_debt: sched_policy::MigrationDebtState::default(),
            stolen_now_ns: 0,
            visited,
            conclusive: conclusive && visited >= residents,
        }
    }

    /// Put a task that was removed for a steal or a balance move back into
    /// its source queue. The queue kept a slot for it, so this cannot fail.
    fn restore_to_source(
        source_cpu: usize,
        source_priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
    ) {
        Self::restore_to_source_with_debt(source_cpu, source_priority, pid, pcb, None);
    }

    fn restore_to_source_with_debt(
        source_cpu: usize,
        source_priority: Priority,
        pid: Pid,
        pcb: ProcessControlBlock,
        migrated_debt: Option<(sched_policy::MigrationDebtState, u64)>,
    ) {
        // Check before locking `source` whether the rolled-back task is
        // disallowed on `source_cpu` or still carries pending cgroup execution
        // debt. A concurrent affinity drain or overflow-debt recovery sweep on
        // `source_cpu` may have observed `queue_cpu(pid) == None` while the
        // aborted migration was in flight and cleared its pending/overflow bit.
        let (needs_affinity_rearm, needs_debt_rearm) = match pcb.try_lock() {
            Some(proc) => {
                let affinity_rearm = proc.state == ProcessState::Ready
                    && !proc.is_sched_stopped()
                    && !proc.on_cpu.load(Ordering::Acquire)
                    && match try_effective_allowed_cpus_state_inner(&proc) {
                        EffectiveMaskLookup::Allowed(mask) => {
                            !Self::cpu_allowed(source_cpu, mask)
                                && (mask & Self::ready_online_cpu_mask()) != 0
                        }
                        EffectiveMaskLookup::Contended => true,
                        EffectiveMaskLookup::Empty => false,
                    };
                (affinity_rearm, sched_policy::has_pending_cgroup_debt(&proc))
            }
            None => (true, true),
        };
        let combined_debt = match (migrated_debt, needs_debt_rearm) {
            (Some((mut debt, now_ns)), rearm) => {
                debt.has_deferred_debt |= rearm;
                Some((debt, now_ns))
            }
            (None, true) => Some((
                sched_policy::MigrationDebtState {
                    has_deferred_debt: true,
                    throttle_until: None,
                },
                kernel_core::get_ticks().saturating_mul(TICK_NS),
            )),
            (None, false) => None,
        };
        {
            let source = Self::ready_queue_for_cpu(source_cpu)
                .expect("migration source queue disappeared before rollback");
            let mut source = source.lock();
            let restored = source.restore_migration(source_priority, pid, pcb);
            assert!(
                restored.is_ok(),
                "failed migration must restore retained source slot"
            );
            Self::mark_queue_mutated(source_cpu);
            Self::note_enqueued(&source, source_cpu, pid, source_priority);
            // Publish restored debt and throttle expiry BEFORE releasing the
            // source queue lock so `source_cpu` sees it atomically on its next
            // scheduling pass (R8-1 / R8-01).
            sched_policy::publish_migrated_debt_under_queue_lock(
                source_cpu,
                pid,
                combined_debt,
                TICK_NS,
            );
        }
        if needs_affinity_rearm {
            if let Some(slot) = PENDING_AFFINITY_MIGRATE.get_cpu(source_cpu) {
                // Store `overflow` before `pending` (reverse of drain's clear
                // order) so `source_cpu` performs a full scan after rollback.
                slot.overflow.store(true, Ordering::SeqCst);
                slot.pending.store(true, Ordering::SeqCst);
                cpu_local::set_cpu_sched_pending_flag(
                    source_cpu,
                    cpu_local::SCHED_FLAG_AFFINITY_MIGRATE,
                );
            }
        }
        Self::arm_ready_cpu(source_cpu);
    }

    // `maybe_balance` was REMOVED — its cheap CPU0 cadence check is inlined into
    // on_clock_tick (which now only sets BALANCE_DUE), and the allocating `balance_queues`
    // it called runs from reschedule_now's prologue in process context (off the IRQ tick).

    /// REVIEW FIX: pull one remote runnable task into the local queue
    /// while process-context detached allocation is legal. The source retains
    /// an exact rollback slot until destination publication commits.
    fn try_steal_to_local_queue(current_pid: Option<Pid>) -> bool {
        let local_cpu = current_cpu_id();
        let local = Self::current_ready_queue();
        let local_has_candidate = {
            let Some(mut queue) = Self::lock_ready_queue_or_defer(local) else {
                return false;
            };
            Self::probe_local_candidate_locked(&mut queue, local_cpu, current_pid)
        };
        if Self::arm_idle_for_local_candidate(
            local_has_candidate,
            current_pid,
            &current_cpu().need_resched,
        ) {
            process::note_idle_rearm();
        }
        if local_has_candidate {
            return false;
        }

        let stolen = Self::steal_one(current_pid);
        let Some((pid, pcb, priority, source_cpu, source_priority, debt_state, debt_now_ns)) =
            stolen
        else {
            return false;
        };

        if Self::try_insert_ready_with_debt(
            local,
            local_cpu,
            priority,
            pid,
            Arc::clone(&pcb),
            Some((debt_state, debt_now_ns)),
        )
        .is_ok()
        {
            let retired = {
                Self::ready_queue_for_cpu(source_cpu)
                    .expect("steal source queue disappeared after publication")
                    .lock()
                    .commit_migration_removal(source_priority)
            };
            drop(retired);
            drop(pcb);
            process::note_task_migration(local_cpu);
            Self::arm_ready_cpu(local_cpu);
            true
        } else {
            Self::restore_to_source_with_debt(
                source_cpu,
                source_priority,
                pid,
                pcb,
                Some((debt_state, debt_now_ns)),
            );
            false
        }
    }

    /// #92: arm an idle CPU whose own queue holds a runnable candidate.
    ///
    /// Publishing work arms its CPU once, and `reschedule_now` consumes that
    /// edge before selecting. When the selection then skips the only candidate
    /// for a transient reason (its PCB lock held elsewhere, `on_cpu` not yet
    /// released, a cpuset snapshot miss), the scan reads as complete and nothing
    /// armed the CPU again: every idle tick found the task here and halted.
    /// Once a bounded probe observes a candidate, preserve that window for
    /// dispatch and arm this CPU. A longer queue can take multiple idle passes
    /// to reach the candidate; transient contention can defer it further.
    /// A CPU running a task is never armed here, so syscall returns gain no
    /// preemption. The dispatch path still revalidates the candidate.
    ///
    /// Returns whether the bit was clear, not whether dispatch has completed.
    fn arm_idle_for_local_candidate(
        has_candidate: bool,
        current_pid: Option<Pid>,
        need_resched: &AtomicBool,
    ) -> bool {
        if !has_candidate || current_pid.is_some() {
            return false;
        }
        !need_resched.swap(true, Ordering::SeqCst)
    }

    /// Migrate a ready task using bottom-up topology-aware `sched_domain` balancing.
    fn balance_queues() {
        let online_mask = Self::ready_online_cpu_mask();
        if online_mask.count_ones() < 2 {
            return;
        }

        if let Some((src, dst)) = kernel_core::sched_domain::pick_domain_balance_pair(
            online_mask,
            LOAD_IMBALANCE_THRESHOLD,
            Self::published_queue_len,
        ) {
            Self::migrate_one_ready(src, dst);
        }
    }

    /// Migrate one ready process from source to destination CPU
    ///
    /// # R69-3 FIX: Respect CPU Affinity Mask
    ///
    /// Before migrating, checks if the destination CPU is in the task's effective affinity
    /// mask (cpuset ∩ task affinity). If not permitted, the task is put back in the source
    /// queue and migration is skipped. This prevents violating CPU isolation constraints.
    fn migrate_one_ready(src_cpu: usize, dst_cpu: usize) {
        let Some(src_queue) = Self::ready_queue_for_cpu(src_cpu) else {
            return;
        };

        let candidate = {
            // C3 (#90): balancing is periodic and optional. If the busiest
            // queue's lock is held, give up until the next period.
            let Some(mut guard) = src_queue.try_lock() else {
                return;
            };
            Self::pop_ready_process(&mut guard, src_cpu, dst_cpu)
        };

        if let Some((pid, pcb, _priority)) = candidate {
            // Check CPU affinity before migration
            // Use effective_allowed_cpus for cpuset-aware migration
            let Some(mut proc) = pcb.try_lock() else {
                // The source bucket retained its capacity when `pid` was
                // removed, so restoration is allocation-free and exact.
                Self::restore_to_source(src_cpu, _priority, pid, pcb);
                return;
            };
            let Some(allowed_cpus) = Self::effective_allowed_cpus(&proc) else {
                drop(proc);
                Self::restore_to_source(src_cpu, _priority, pid, pcb);
                return;
            };
            let now_ns = kernel_core::get_ticks().saturating_mul(TICK_NS);
            let debt_state =
                sched_policy::settle_or_capture_migration_debt_locked(&mut proc, now_ns);
            let newly_throttled =
                !proc.is_cgroup_throttle_exempt() && debt_state.throttle_until.is_some();
            let eff_prio = proc.sched_queue_bucket();
            let still_ready = proc.state == ProcessState::Ready
                && !proc.is_sched_stopped()
                && !proc.on_cpu.load(Ordering::Acquire);
            if still_ready && !newly_throttled && Self::cpu_allowed(dst_cpu, allowed_cpus) {
                let src_avg = if proc.sched_class() == SchedClass::Idle {
                    read_idle_avg_vruntime_atomic(src_cpu)
                } else {
                    read_avg_vruntime_atomic(src_cpu)
                };
                proc.eevdf
                    .save_lag_for_reason(src_avg, sched_policy::DequeueReason::Migration);
                if proc.sched_class() == SchedClass::RealTime {
                    proc.eevdf.rt_enqueue_seq = 0;
                }
            }
            drop(proc);

            // Check if destination CPU is allowed by effective mask (and task did
            // not just become quota-throttled during pre-migration debt retry).
            if !still_ready || newly_throttled || !Self::cpu_allowed(dst_cpu, allowed_cpus) {
                // Put the task back in its original retained-capacity bucket and
                // publish debt/throttle expiry atomically under the source lock.
                Self::restore_to_source_with_debt(
                    src_cpu,
                    _priority,
                    pid,
                    pcb,
                    Some((debt_state, now_ns)),
                );
                return;
            }

            let (target, target_cpu) = match Self::ready_queue_for_cpu(dst_cpu) {
                Some(target) => (target, dst_cpu),
                None => (Self::current_ready_queue(), current_cpu_id()),
            };
            match Self::try_insert_ready_with_debt(
                target,
                target_cpu,
                eff_prio,
                pid,
                Arc::clone(&pcb),
                Some((debt_state, now_ns)),
            ) {
                Ok(()) => {
                    let retired = { src_queue.lock().commit_migration_removal(_priority) };
                    drop(retired);
                    drop(pcb);
                    process::note_task_migration(target_cpu);
                    Self::arm_ready_cpu(target_cpu);
                }
                Err(_) => {
                    Self::restore_to_source_with_debt(
                        src_cpu,
                        _priority,
                        pid,
                        pcb,
                        Some((debt_state, now_ns)),
                    );
                }
            }
        }
    }

    // ========================================================================
    // 公开 API
    // ========================================================================

    /// 添加进程到就绪队列
    ///
    /// Uses load-aware CPU placement. The process is added to the
    /// least-loaded CPU's queue to balance work across cores.
    ///
    /// Kicks idle CPUs when new work is added so they can pick it up
    /// immediately rather than waiting for the next timer tick.
    ///
    /// Uses effective_allowed_cpus for cpuset-aware CPU placement.
    ///
    /// 锁顺序：READY_QUEUE -> SCHEDULER_STATS
    /// PREPARE: reserve the exact queue slot while the child is
    /// non-runnable. All allocation is confined to this method.
    pub fn reserve_process(
        pcb: ProcessControlBlock,
    ) -> Result<process::SchedulerAddToken, process::SchedulerAddError> {
        if !interrupts::are_enabled() {
            return Err(process::SchedulerAddError::Unavailable);
        }

        let (pid, generation, priority, allowed_cpus, uclamp_min, uclamp_max) = {
            let mut proc = pcb.lock();
            // Fork/clone arrive non-runnable. Standalone tasks may already
            // have been admitted as Ready before their first enqueue.
            if !matches!(proc.state, ProcessState::Provisioning | ProcessState::Ready)
                || proc.is_sched_stopped()
            {
                return Err(process::SchedulerAddError::InvalidState);
            }
            let allowed_cpus = Self::effective_allowed_cpus(&proc)
                .ok_or(process::SchedulerAddError::NoEligibleCpu)?;
            proc.state = ProcessState::Provisioning;
            (
                proc.pid,
                proc.generation,
                proc.sched_queue_bucket(),
                allowed_cpus,
                proc.sched_util_min,
                proc.sched_util_max,
            )
        };
        // Target selection takes only ready-queue locks and performs no heap
        // work. Detached queue backing is prepared afterward, with no lock held.
        let target_cpu =
            Self::target_cpu_for_new_work(current_cpu_id(), allowed_cpus, uclamp_min, uclamp_max)
                .ok_or(process::SchedulerAddError::NoEligibleCpu)?;
        sched_debug!(
            "[SCHED] add_process: pid={}, priority={}, target_cpu={}",
            pid,
            priority,
            target_cpu
        );

        let queue =
            Self::ready_queue_for_cpu(target_cpu).ok_or(process::SchedulerAddError::Unavailable)?;
        let queue_cpu = target_cpu;
        match Self::try_insert_ready(queue, queue_cpu, priority, pid, Arc::clone(&pcb)) {
            Ok(()) => Ok(process::SchedulerAddToken {
                cpu_id: queue_cpu,
                priority,
                pid,
                generation,
                process: pcb,
            }),
            Err(error) => Err(error),
        }
    }

    /// COMMIT: publish a prepared child with zero allocation.
    pub fn commit_reserved_process(token: process::SchedulerAddToken) {
        // This is post-COW publication. reserve_process established every
        // condition below and rollback is no longer possible, so an invariant
        // violation must fail-stop instead of silently stranding the child.
        assert!(
            interrupts::are_enabled(),
            "scheduler admission commit requires IF-on process context"
        );
        // Acquire READY_QUEUE (L3) -> PCB (L5) via non-blocking try_lock under
        // IF=0 with IRQs-enabled retry so TLB shootdown IPIs are never stalled,
        // and re-bucket in place if `inherit_sched_from(parent)` changed policy/nice
        // after `reserve_process`.
        let queue_ref = Self::ready_queue_for_cpu(token.cpu_id)
            .expect("reserved scheduler CPU queue missing at commit");
        let allowed_cpus = loop {
            let res = interrupts::without_interrupts(|| {
                let mut queue = queue_ref.try_lock()?;
                let mut proc = token.process.try_lock()?;
                assert!(
                    proc.pid == token.pid && proc.generation == token.generation,
                    "scheduler reservation identity mismatch at commit"
                );
                assert!(
                    proc.state == ProcessState::Provisioning,
                    "scheduler reservation left Provisioning before commit"
                );
                let allowed_cpus = match try_effective_allowed_cpus_state_inner(&proc) {
                    EffectiveMaskLookup::Allowed(mask) => mask,
                    EffectiveMaskLookup::Contended => return None,
                    EffectiveMaskLookup::Empty => {
                        panic!("reserved process lost every eligible CPU before commit")
                    }
                };
                assert!(
                    Self::cpu_allowed(token.cpu_id, allowed_cpus),
                    "reserved scheduler CPU left the process affinity before commit"
                );
                proc.refresh_eevdf_weight();
                let actual_bucket = proc.sched_queue_bucket();
                if proc.sched_class() == SchedClass::RealTime
                    && proc.eevdf.rt_enqueue_seq == 0
                    && token.cpu_id < max_cpus()
                {
                    let rq = unsafe { &mut *EEVDF_RQ_STATE[token.cpu_id].0.get() };
                    proc.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                }
                let reserved_lane =
                    [LANE_BLOCKED, LANE_TIMED, LANE_RUNNABLE]
                        .into_iter()
                        .find(|&lane| {
                            queue
                                .bucket_in_lane(lane, token.priority)
                                .get(&token.pid)
                                .map(|p| Arc::ptr_eq(p, &token.process))
                                .unwrap_or(false)
                        });
                if let Some(src_lane) = reserved_lane {
                    let target_prio = if actual_bucket != token.priority
                        && !queue.contains_key_any_lane(actual_bucket, token.pid)
                    {
                        actual_bucket
                    } else {
                        token.priority
                    };
                    if src_lane != LANE_RUNNABLE || target_prio != token.priority {
                        if let Some(entry) =
                            queue.remove_for_migration_in_lane(src_lane, token.priority, &token.pid)
                        {
                            if let Err((_pid, entry)) = queue.restore_migration_in_lane(
                                LANE_RUNNABLE,
                                target_prio,
                                token.pid,
                                entry,
                            ) {
                                let _ = queue.restore_migration_in_lane(
                                    src_lane,
                                    token.priority,
                                    token.pid,
                                    entry,
                                );
                            }
                        }
                    }
                }
                if token.cpu_id < max_cpus() {
                    LOCAL_NO_PEER_SEEN_SEQ[token.cpu_id]
                        .0
                        .store(0, Ordering::Release);
                }
                proc.publish_ready_at(kernel_core::get_ticks());
                steal_hint::hint().set_runnable_len(token.cpu_id, queue.runnable_len());
                Some(allowed_cpus)
            });
            if let Some(allowed_cpus) = res {
                break allowed_cpus;
            }
            core::hint::spin_loop();
        };
        Self::mark_queue_mutated(token.cpu_id);

        record_sched_stat_created();
        let _ = allowed_cpus;
        Self::arm_ready_cpu(token.cpu_id);
    }

    /// Re-reserve a `Provisioning` PCB after canceling a stale reservation
    /// during relocation, without ever exposing `ProcessState::Ready` early.
    fn reserve_provisioning_process(
        pcb: ProcessControlBlock,
    ) -> Result<process::SchedulerAddToken, process::SchedulerAddError> {
        if !interrupts::are_enabled() {
            return Err(process::SchedulerAddError::Unavailable);
        }

        let (pid, generation, priority, allowed_cpus, uclamp_min, uclamp_max) = {
            let proc = pcb.lock();
            if proc.state != ProcessState::Provisioning || proc.is_sched_stopped() {
                return Err(process::SchedulerAddError::InvalidState);
            }
            let allowed_cpus = Self::effective_allowed_cpus(&proc)
                .ok_or(process::SchedulerAddError::NoEligibleCpu)?;
            (
                proc.pid,
                proc.generation,
                proc.sched_queue_bucket(),
                allowed_cpus,
                proc.sched_util_min,
                proc.sched_util_max,
            )
        };
        let target_cpu =
            Self::target_cpu_for_new_work(current_cpu_id(), allowed_cpus, uclamp_min, uclamp_max)
                .ok_or(process::SchedulerAddError::NoEligibleCpu)?;
        let queue =
            Self::ready_queue_for_cpu(target_cpu).ok_or(process::SchedulerAddError::Unavailable)?;
        match Self::try_insert_ready(queue, target_cpu, priority, pid, Arc::clone(&pcb)) {
            Ok(()) => Ok(process::SchedulerAddToken {
                cpu_id: target_cpu,
                priority,
                pid,
                generation,
                process: pcb,
            }),
            Err(error) => Err(error),
        }
    }

    /// Fallible commit for long-lived reservations (`kthread_create` ->
    /// `kthread_wake`) where `cpuset_set_cpus` or CPU hotplug may narrow the
    /// allowed CPU mask before the first wake.
    ///
    /// - When `strict_pin == Some(want_cpu)`: validates `online & cpuset_mask &
    ///   (1 << want_cpu)` strictly (never falling back to `cpuset_only`) and
    ///   cancels the stale reservation without panicking if `want_cpu` is no
    ///   longer eligible.
    /// - When `strict_pin == None`: commits in-place if `token.cpu_id` is still
    ///   eligible; otherwise cancels and relocates to a currently eligible CPU.
    pub fn try_commit_reserved_process(
        mut token: process::SchedulerAddToken,
        strict_pin: Option<usize>,
    ) -> Result<usize, process::SchedulerAddError> {
        assert!(
            interrupts::are_enabled(),
            "scheduler admission commit requires IF-on process context"
        );
        const MAX_RELOCATIONS: usize = 8;

        enum AttemptOutcome {
            Committed(usize),
            Relocate,
            Reject,
        }

        for attempt in 0..=MAX_RELOCATIONS {
            let Some(queue_ref) = Self::ready_queue_for_cpu(token.cpu_id) else {
                Self::cancel_reserved_process(token);
                return Err(process::SchedulerAddError::Unavailable);
            };

            let outcome = loop {
                let res = interrupts::without_interrupts(|| {
                    let mut queue = queue_ref.try_lock()?;
                    let mut proc = token.process.try_lock()?;
                    if proc.pid != token.pid
                        || proc.generation != token.generation
                        || proc.state != ProcessState::Provisioning
                    {
                        return Some(AttemptOutcome::Reject);
                    }

                    if let Some(want_cpu) = strict_pin {
                        if want_cpu >= 64 {
                            return Some(AttemptOutcome::Reject);
                        }
                        let pin_bit = 1u64 << want_cpu;
                        let online = cpu_local::online_cpu_mask();
                        let Some(cg_cpus) =
                            kernel_core::cgroup::try_effective_cpuset_cpus(proc.cgroup_id, online)
                        else {
                            return None;
                        };
                        let Some(strict_eff) =
                            cpuset::try_effective_cpus(CpusetId(proc.cpuset_id), pin_bit)
                        else {
                            return None;
                        };
                        // Test the requested CPU bit directly: `cpu_allowed(_, 0)`
                        // treats 0 as unrestricted, whereas an empty intersection
                        // must reject and preserve the explicit pin.
                        if token.cpu_id != want_cpu || ((strict_eff & cg_cpus) & pin_bit) == 0 {
                            return Some(AttemptOutcome::Reject);
                        }
                    } else {
                        let allowed_cpus = match try_effective_allowed_cpus_state_inner(&proc) {
                            EffectiveMaskLookup::Allowed(mask) => mask,
                            EffectiveMaskLookup::Contended => return None,
                            EffectiveMaskLookup::Empty => return Some(AttemptOutcome::Reject),
                        };
                        if !Self::cpu_allowed(token.cpu_id, allowed_cpus) {
                            return Some(AttemptOutcome::Relocate);
                        }
                    }

                    proc.refresh_eevdf_weight();
                    let actual_bucket = proc.sched_queue_bucket();
                    if proc.sched_class() == SchedClass::RealTime
                        && proc.eevdf.rt_enqueue_seq == 0
                        && token.cpu_id < max_cpus()
                    {
                        let rq = unsafe { &mut *EEVDF_RQ_STATE[token.cpu_id].0.get() };
                        proc.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                    }
                    let reserved_lane =
                        [LANE_BLOCKED, LANE_TIMED, LANE_RUNNABLE]
                            .into_iter()
                            .find(|&lane| {
                                queue
                                    .bucket_in_lane(lane, token.priority)
                                    .get(&token.pid)
                                    .map(|p| Arc::ptr_eq(p, &token.process))
                                    .unwrap_or(false)
                            });
                    if let Some(src_lane) = reserved_lane {
                        let target_prio = if actual_bucket != token.priority
                            && !queue.contains_key_any_lane(actual_bucket, token.pid)
                        {
                            actual_bucket
                        } else {
                            token.priority
                        };
                        if src_lane != LANE_RUNNABLE || target_prio != token.priority {
                            if let Some(entry) = queue.remove_for_migration_in_lane(
                                src_lane,
                                token.priority,
                                &token.pid,
                            ) {
                                if let Err((_pid, entry)) = queue.restore_migration_in_lane(
                                    LANE_RUNNABLE,
                                    target_prio,
                                    token.pid,
                                    entry,
                                ) {
                                    let _ = queue.restore_migration_in_lane(
                                        src_lane,
                                        token.priority,
                                        token.pid,
                                        entry,
                                    );
                                }
                            }
                        }
                    }
                    if token.cpu_id < max_cpus() {
                        LOCAL_NO_PEER_SEEN_SEQ[token.cpu_id]
                            .0
                            .store(0, Ordering::Release);
                    }
                    proc.publish_ready_at(kernel_core::get_ticks());
                    steal_hint::hint().set_runnable_len(token.cpu_id, queue.runnable_len());
                    Some(AttemptOutcome::Committed(token.cpu_id))
                });
                if let Some(done) = res {
                    break done;
                }
                core::hint::spin_loop();
            };

            match outcome {
                AttemptOutcome::Committed(cpu_id) => {
                    Self::mark_queue_mutated(cpu_id);
                    record_sched_stat_created();
                    Self::arm_ready_cpu(cpu_id);
                    return Ok(cpu_id);
                }
                AttemptOutcome::Reject => {
                    Self::cancel_reserved_process(token);
                    return Err(process::SchedulerAddError::NoEligibleCpu);
                }
                AttemptOutcome::Relocate => {
                    let pcb = Arc::clone(&token.process);
                    Self::cancel_reserved_process(token);
                    if attempt == MAX_RELOCATIONS {
                        return Err(process::SchedulerAddError::NoEligibleCpu);
                    }
                    token = Self::reserve_provisioning_process(pcb)?;
                }
            }
        }
        Err(process::SchedulerAddError::NoEligibleCpu)
    }

    /// rollback: remove only the exact reserved generation.
    pub fn cancel_reserved_process(token: process::SchedulerAddToken) {
        assert!(
            interrupts::are_enabled(),
            "scheduler admission cancel requires IF-on process context"
        );
        let removal = (|| {
            let Some(queue) = Self::ready_queue_for_cpu(token.cpu_id) else {
                return (None, None);
            };
            let mut queue = queue.lock();
            let exact_lane = [LANE_BLOCKED, LANE_TIMED, LANE_RUNNABLE]
                .into_iter()
                .find(|&lane| {
                    queue
                        .bucket_in_lane(lane, token.priority)
                        .get(&token.pid)
                        .map(|pcb| Arc::ptr_eq(pcb, &token.process))
                        .unwrap_or(false)
                });
            let lane = exact_lane.expect("scheduler cancellation lost its exact reserved PCB");
            let removed = queue.remove_ordinary_in_lane(lane, token.priority, &token.pid);
            if removed.0.is_some() {
                Self::mark_queue_mutated(token.cpu_id);
                Self::note_removed(&queue, token.cpu_id, token.pid);
            }
            removed
        })();
        drop(removal.0);
        drop(removal.1);
    }

    /// Convenience path for kernel-created tasks that do not need to hold the
    /// permit across additional preparation.
    #[must_use]
    pub fn add_process(pcb: ProcessControlBlock) -> Result<(), process::SchedulerAddError> {
        let token = Self::reserve_process(pcb)?;
        Self::commit_reserved_process(token);
        Ok(())
    }

    /// 移除进程（reap-time; identity-bound）
    ///
    /// Removes process from all per-CPU queues.
    /// Generation is load-bearing — see
    /// [`remove_identity_from_all_queues`].
    ///
    /// 锁顺序：READY_QUEUE -> SCHEDULER_STATS
    pub fn remove_process(pid: Pid, generation: u64) {
        Self::remove_identity_from_all_queues(pid, generation);
        record_sched_stat_terminated();
    }

    /// identity-bound resume state machine.
    ///
    /// Every process remains resident in one scheduler queue while blocked or
    /// stopped. Resuming therefore mutates the exact supplied PCB in place. It
    /// must never re-resolve or remove by reusable PID.
    fn resume_stopped_locked(
        proc: &mut Process,
        expected_pid: Pid,
        expected_generation: u64,
    ) -> bool {
        kernel_core::process::resume_job_control_locked(proc, expected_pid, expected_generation)
    }

    pub fn resume_stopped(
        pcb: ProcessControlBlock,
        expected_pid: Pid,
        expected_generation: u64,
    ) -> bool {
        let mut proc = pcb.lock();
        Self::resume_stopped_locked(&mut proc, expected_pid, expected_generation)
    }

    /// 选择下一个要运行的进程
    ///
    /// Uses current CPU's queue.
    pub fn select_next() -> Option<Pid> {
        let mut queue = Self::lock_ready_queue_or_defer(Self::current_ready_queue())?;
        let cpu = current_cpu_id();
        Self::select_next_locked(&mut queue, cpu, cpu, None).map(|(pid, _)| pid)
    }

    /// 更新当前运行的进程
    ///
    /// Uses per-CPU storage.
    pub fn set_current(pid: Option<Pid>, generation: u64) {
        *Self::current_process_slot().lock() = pid;
        CURRENT_GENERATION[current_cpu_id()].store(generation, Ordering::Release);
    }

    /// 获取当前运行的进程
    ///
    /// Reads from per-CPU storage.
    pub fn get_current() -> Option<Pid> {
        *Self::current_process_slot().lock()
    }

    /// Only a task that still owns this CPU may consume timer
    /// accounting. `Ready + on_cpu` is a legitimate transient while an IRQ
    /// switch is being retried; every other non-Running lifecycle state must
    /// reach the scheduler without time-slice mutation.
    #[inline]
    fn current_task_may_consume_tick(proc: &Process) -> bool {
        proc.on_cpu.load(Ordering::Acquire)
            && !proc.is_sched_stopped()
            && !proc.is_sleep_armed()
            && matches!(proc.state, ProcessState::Running | ProcessState::Ready)
    }

    /// 处理时钟中断 - 更新时间片并设置重调度标志
    ///
    /// 锁顺序：CURRENT_PROCESS -> READY_QUEUE -> SCHEDULER_STATS
    /// 所有调度器函数必须遵循此顺序以避免死锁
    ///
    /// **重要**: 此函数在中断上下文中运行，只设置当前 CPU 的 need_resched 标志，
    /// 不执行实际的调度/CR3切换。这避免了在中断返回时运行在错误地址空间的问题。
    ///
    /// # R65-19 FIX: 饥饿防止
    ///
    /// 每次tick时，遍历所有就绪进程，增加等待计数器，并在超过阈值时
    /// 提升其优先级。这确保了即使低优先级进程被高优先级进程持续抢占，
    /// 也能在合理时间内获得CPU时间。
    ///
    /// # R67-4 FIX: Per-CPU State
    ///
    /// Uses per-CPU CURRENT_PROCESS and need_resched to avoid cross-CPU races.
    ///
    /// # R69-1 FIX: Per-CPU Queues
    ///
    /// Uses current CPU's ready queue for time slice management.
    pub fn on_clock_tick() {
        // 使用 without_interrupts 确保在持有锁期间不会被嵌套中断打断
        interrupts::without_interrupts(|| {
            // C3 (#90): count this CPU's own ticks towards its periodic full
            // steal pass. This comes before every early return below: a CPU
            // whose current task is blocked or contended must get its full
            // pass too. One atomic add and, once a period, one store; no
            // lock and no allocation.
            let cpu_id = current_cpu_id();
            let tick_delta = kernel_core::current_tick_delta();
            steal_hint::hint().tick_delta(cpu_id, tick_delta, LOAD_BALANCE_INTERVAL_TICKS);

            // Cgroup v2 cpu.max and local RT bandwidth replenishment:
            // wake throttled tasks promptly when their period resets.
            // Snapshot `rt_was_due` now, but defer `rt_bandwidth_poll_replenish`
            // until AFTER settling any interrupted task so an RT execution
            // interval crossing `period_end_ns` splits accurately across the
            // boundary instead of being billed entirely to the new window.
            let now_tick = kernel_core::get_ticks();
            let now_ns = now_tick.saturating_mul(TICK_NS);
            let (tick_rt_ns, rt_was_due) =
                if sched_policy::rt_bandwidth_has_pending_activity(cpu_id) {
                    let tick_mono_ns = kernel_core::time::monotonic_ns();
                    let rt_ns = sched_policy::rt_clock_now_ns(tick_mono_ns, now_ns);
                    (
                        Some(rt_ns),
                        sched_policy::rt_bandwidth_replenish_due(cpu_id, rt_ns),
                    )
                } else {
                    (None, false)
                };
            let cgroup_poll = cgroup::poll_throttle_replenishment_status(now_ns);
            if cgroup_poll != sched_policy::DeadlinePollOutcome::None {
                if cgroup_poll == sched_policy::DeadlinePollOutcome::Fired {
                    steal_hint::hint().mark_timed_reconcile(cpu_id);
                } else {
                    // Overflow-only tick poll: wake scheduling/thieves without
                    // bumping reconcile epochs when no tracked deadline fired
                    // (`ParkedReconcileState` watermarks handle parked expiries).
                    steal_hint::hint().publish_cpu(cpu_id);
                }
                if cpu_id < max_cpus() {
                    LOCAL_NO_PEER_SEEN_SEQ[cpu_id].0.store(0, Ordering::Release);
                }
                BALANCE_DUE.store(true, Ordering::Release);
                kernel_core::scheduler_hook::notify_deferred_work(
                    kernel_core::scheduler_hook::DEFERRED_BIT_BALANCE_DUE,
                );
                current_cpu().set_need_resched();
            }
            struct RtReplenishOnExit {
                cpu_id: usize,
                now_rt_ns: Option<u64>,
                fallback_now_ns: u64,
                was_due: bool,
            }
            impl RtReplenishOnExit {
                #[inline]
                fn update_rt_ns(&mut self, settle_rt_ns: u64) {
                    self.now_rt_ns = Some(
                        self.now_rt_ns
                            .map_or(settle_rt_ns, |cur| cur.max(settle_rt_ns)),
                    );
                }
            }
            impl Drop for RtReplenishOnExit {
                fn drop(&mut self) {
                    let replenished = if self.was_due
                        || sched_policy::rt_bandwidth_has_pending_activity(self.cpu_id)
                    {
                        let now_rt_ns = self.now_rt_ns.unwrap_or_else(|| {
                            sched_policy::rt_clock_now_ns(
                                kernel_core::time::monotonic_ns(),
                                self.fallback_now_ns,
                            )
                        });
                        sched_policy::rt_bandwidth_poll_replenish(self.cpu_id, now_rt_ns)
                    } else {
                        false
                    };
                    if replenished || self.was_due {
                        steal_hint::hint().mark_timed_reconcile(self.cpu_id);
                        if self.cpu_id < max_cpus() {
                            LOCAL_NO_PEER_SEEN_SEQ[self.cpu_id]
                                .0
                                .store(0, Ordering::Release);
                        }
                        BALANCE_DUE.store(true, Ordering::Release);
                        kernel_core::scheduler_hook::notify_deferred_work(
                            kernel_core::scheduler_hook::DEFERRED_BIT_BALANCE_DUE,
                        );
                        current_cpu().set_need_resched();
                    }
                }
            }
            let mut rt_replenish_guard = RtReplenishOnExit {
                cpu_id,
                now_rt_ns: tick_rt_ns,
                fallback_now_ns: now_ns,
                was_due: rt_was_due,
            };
            let sleep_poll = process::poll_sleep_wake_tick_status(cpu_id, now_tick);
            let dl_poll = process::poll_dl_replenish_ns_status(cpu_id, now_ns);
            if sleep_poll != sched_policy::DeadlinePollOutcome::None
                || dl_poll != sched_policy::DeadlinePollOutcome::None
            {
                if sleep_poll == sched_policy::DeadlinePollOutcome::Fired
                    || dl_poll == sched_policy::DeadlinePollOutcome::Fired
                {
                    steal_hint::hint().mark_timed_reconcile(cpu_id);
                } else {
                    // Overflow-only tick poll: avoid bumping timed reconcile
                    // epochs on every tick while a multi-pass priority sweep
                    // is in flight; `ParkedReconcileState` watermarks trigger
                    // reconciliation on genuine deadline expiry.
                    steal_hint::hint().publish_cpu(cpu_id);
                }
                if cpu_id < max_cpus() {
                    LOCAL_NO_PEER_SEEN_SEQ[cpu_id].0.store(0, Ordering::Release);
                }
                current_cpu().set_need_resched();
            }

            // If this CPU still owes a process-context push migration for an
            // off-CPU disallowed resident (e.g. a syscall-free task resumed an
            // IrqReturn continuation, or an earlier push hit transient lock
            // contention), request a reschedule so IRQ-return hands off to
            // idle (or the idle loop wakes) and completes the migration.
            if PENDING_AFFINITY_MIGRATE.with(|slot| slot.pending.load(Ordering::Acquire))
                || PENDING_PREV_ON_CPU.with(|slot| slot.pid.load(Ordering::Acquire) != 0)
            {
                current_cpu().set_need_resched();
            }

            // Use per-CPU current process
            let current_pid = process::current_pid();
            if current_pid
                .map(process::is_pending_irq_kill)
                .unwrap_or(false)
            {
                // The timer-kill handoff owns this still-on-CPU task until a
                // replacement context is saved. Do not let quantum expiry
                // resurrect its provisional Zombie/Blocked state.
                process::note_cpu_idle_ticks(cpu_id, tick_delta);
                current_cpu().set_need_resched();
                return;
            }
            // The hard-IRQ tick may never release the final PCB reference.
            // Borrow from the table only for accounting, before READY_QUEUE.
            let in_user_mode = kernel_core::current_tick_in_user_mode();
            let account_tick = |pcb: &ProcessArc| {
                let mut proc = pcb.try_lock()?;

                // A synchronous self-exit retries IRQ scheduling
                // with timer interrupts enabled from boot CR3. Its PCB remains
                // current/on-CPU but is already Zombie. Never let repeated ticks
                // expire that stale time slice and resurrect it through
                // enter_ready_at(). Blocked/stopped, parked, and stale-current
                // tasks use the same fail-closed path.
                if !Self::current_task_may_consume_tick(&proc) || proc.eevdf.is_exec_parked() {
                    // Drain any deferred tick samples for this task so a later
                    // debt drain can never double-bill them after residual
                    // settlement here.
                    let (debt_user, debt_sys) = take_current_tick_debt(proc.pid, proc.generation);
                    if debt_user > 0 {
                        let user_ns = TICK_NS.saturating_mul(debt_user);
                        process::note_cpu_user_ticks(cpu_id, debt_user, proc.nice > 0);
                        proc.thread_group
                            .account_cpu_itimer_tick(proc.tgid, user_ns, 0);
                    }
                    let physically_active = proc.on_cpu.load(Ordering::Acquire)
                        && !matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                        && !proc.eevdf.is_exec_parked();
                    if physically_active {
                        let sys_total = debt_sys.saturating_add(tick_delta);
                        let now_mono_ns = kernel_core::time::monotonic_ns();
                        let (settle_rt_ns, _unplaced_exp) =
                            settle_blocked_active_clock_tick_locked_at(
                                &mut proc,
                                cpu_id,
                                now_mono_ns,
                                now_ns,
                                debt_user,
                                sys_total,
                            );
                        rt_replenish_guard.update_rt_ns(settle_rt_ns);
                        process::note_cpu_system_ticks(cpu_id, sys_total);
                        proc.thread_group.account_cpu_itimer_tick(
                            proc.tgid,
                            0,
                            TICK_NS.saturating_mul(sys_total),
                        );
                    } else {
                        // Any deferred Ring-0 ticks in `TICK_DEBT` were captured
                        // while physically active before parking; preserve both
                        // system/profiling attribution, per-process fractional
                        // `pending_sys_samples`, and remote cgroup mode
                        // reconciliation (A6-MINOR-03), crediting only this
                        // halted tick as idle.
                        if debt_user > 0 || debt_sys > 0 {
                            sched_policy::reconcile_parked_deferred_samples(
                                &mut proc, cpu_id, TICK_NS, debt_user, debt_sys,
                            );
                            if debt_sys > 0 {
                                process::note_cpu_system_ticks(cpu_id, debt_sys);
                                proc.thread_group.account_cpu_itimer_tick(
                                    proc.tgid,
                                    0,
                                    TICK_NS.saturating_mul(debt_sys),
                                );
                            }
                        }
                        process::note_cpu_idle_ticks(cpu_id, tick_delta);
                    }
                    current_cpu().set_need_resched();
                    return Some(None);
                }

                let now_mono_ns = kernel_core::time::monotonic_ns();
                let (budget, unplaced_slice_expired, settle_rt_ns) = account_running_tick_locked_at(
                    &mut proc,
                    cpu_id,
                    now_tick,
                    now_mono_ns,
                    in_user_mode,
                    tick_delta,
                );
                rt_replenish_guard.update_rt_ns(settle_rt_ns);
                if unplaced_slice_expired {
                    current_cpu().set_need_resched();
                }

                let preempted_by_quota = budget.preempted_by_quota;
                if preempted_by_quota {
                    proc.enter_ready_at(now_tick);
                    kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                }
                if budget.quota_contention_deferred {
                    if !proc.is_cgroup_throttle_exempt() {
                        cgroup::note_throttle_expiry_on_cpu(cpu_id, now_ns.saturating_add(TICK_NS));
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    } else {
                        current_cpu().set_need_resched();
                    }
                }
                if budget.rt_throttled {
                    kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                }

                let running_class = budget.running_class;
                let running_rt_bound: Priority = match running_class {
                    SchedClass::Deadline => 1, // inspect exclusive bucket 0 for earlier-deadline DL peers
                    SchedClass::RealTime => proc.sched_queue_bucket(), // bucket 0 (DL) + 1..bucket (higher RT)
                    SchedClass::Fair | SchedClass::Idle => 100, // bucket 0 (DL) + 1..=99 (RT)
                };
                let running_rt_prio = proc.effective_priority();

                // CBS runtime, exact RR quantum, and EEVDF virtual runtime were
                // already charged in `charge_task_exec_budgets` (including when
                // cgroup quota preempted on this same tick). Apply scheduler
                // preemption / rotation notifications here.
                if proc.sched_policy == sched_policy::SCHED_DEADLINE {
                    if budget.dl_throttled {
                        if budget.dl_replenish_ns > 0 {
                            process::note_dl_replenish_ns(cpu_id, budget.dl_replenish_ns);
                        }
                        if proc.state == ProcessState::Running {
                            proc.enter_ready_at(now_tick);
                        }
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    }
                } else if proc.sched_policy == sched_policy::SCHED_RR {
                    if budget.rr_expired {
                        if proc.state == ProcessState::Running {
                            proc.enter_ready_at(now_tick);
                        }
                        current_cpu().set_need_resched();
                    }
                } else if matches!(budget.charged_class, SchedClass::Fair | SchedClass::Idle) {
                    let has_local_peers = (Self::published_queue_len(cpu_id) > 1
                        || steal_hint::hint().has_pending_unpark(cpu_id))
                        && !Self::local_no_peer_verified(cpu_id);
                    if !has_local_peers {
                        match budget.charged_class {
                            SchedClass::Fair => {
                                advance_avg_vruntime_atomic(cpu_id, proc.eevdf.vruntime);
                            }
                            SchedClass::Idle => {
                                advance_idle_avg_vruntime_atomic(cpu_id, proc.eevdf.vruntime);
                            }
                            SchedClass::Deadline | SchedClass::RealTime => {}
                        }
                    }
                    if !preempted_by_quota {
                        if budget.fair_slice_expired {
                            proc.enter_ready_at(now_tick);
                            current_cpu().set_need_resched();
                        } else if has_local_peers && running_class == SchedClass::Fair {
                            // Linux EEVDF `entity_tick()`: when runnable peers
                            // may be waiting on this CPU and `current` has
                            // outrun the runqueue virtual clock (becoming
                            // ineligible), trigger immediate preemption on
                            // this 1 ms tick instead of waiting 4-5 ms for
                            // full slice expiry.
                            let rq_avg = read_avg_vruntime_atomic(cpu_id);
                            if !sched_policy::is_eligible(proc.eevdf.vruntime, rq_avg) {
                                current_cpu().set_need_resched();
                            } else if proc.eevdf.slice_remaining_ns <= proc.eevdf.slice_ns / 2 {
                                // PREEMPT_LAZY: arm voluntary preemption for long Ring-0
                                // `cond_resched()` loops when peers are waiting on this CPU.
                                current_cpu().set_need_resched_lazy();
                            }
                        }
                    }
                }
                Some(Some((
                    running_class,
                    running_rt_bound,
                    running_rt_prio,
                    proc.dl.abs_deadline_ns,
                    settle_rt_ns,
                )))
            };
            if let Some(pid) = current_pid {
                let Some(accounted) = process::try_with_process_ref_irq(pid, account_tick)
                    .flatten()
                    .flatten()
                else {
                    if !in_user_mode && process::is_current_cpu_exec_parked(cpu_id) {
                        process::note_cpu_idle_ticks(cpu_id, tick_delta);
                    } else {
                        defer_current_tick(pid, in_user_mode, tick_delta);
                    }
                    return;
                };
                let Some((
                    running_class,
                    running_rt_bound,
                    running_rt_prio,
                    running_dl_deadline,
                    settle_rt_ns,
                )) = accounted
                else {
                    return;
                };
                // Both PROCESS_TABLE and the PCB are unlocked before checking peers.
                if running_rt_bound > 0 && !current_cpu().need_resched.load(Ordering::Acquire) {
                    if let Some(q) = Self::current_ready_queue().try_lock() {
                        let mut need_preempt = false;
                        let pending_unpark = steal_hint::hint().has_pending_unpark(cpu_id);
                        let check_timed = pending_unpark || q.timed_len() > 0;
                        let check_blocked = pending_unpark && q.blocked_len() > 0;
                        // Bounded scan in exclusive bucket 0 when DL tasks exist
                        // (capped to avoid unbounded IRQ-off scans if many blocked
                        // low-bandwidth DL tasks accumulate in bucket 0).
                        if sched_policy::dl_total_bw_units() != 0 {
                            let dl_lanes: [Option<u8>; 3] = [
                                Some(LANE_RUNNABLE),
                                check_timed.then_some(LANE_TIMED),
                                check_blocked.then_some(LANE_BLOCKED),
                            ];
                            'dl_lanes: for lane in dl_lanes.into_iter().flatten() {
                                for (idx, (&(_lane, _prio, dl_pid), dl_pcb)) in
                                    q.entries.range((lane, 0, 0)..(lane, 1, 0)).enumerate()
                                {
                                    if idx >= 16 {
                                        // Conservatively request rescheduling if more than 16
                                        // DL entries exist so ineligible entries cannot hide an
                                        // eligible higher-priority DL task behind the cap.
                                        need_preempt = true;
                                        break 'dl_lanes;
                                    }
                                    if process::is_pending_irq_kill(dl_pid) {
                                        continue;
                                    }
                                    let runnable_dl_higher = match dl_pcb.try_lock() {
                                        Some(dl_proc) => {
                                            let eligible = dl_proc.state == ProcessState::Ready
                                                && !dl_proc.is_sched_stopped()
                                                && !dl_proc.on_cpu.load(Ordering::Acquire)
                                                && !dl_proc.is_sleeping_at(now_tick)
                                                && Self::try_effective_allowed_cpus(&dl_proc)
                                                    .is_some_and(|mask| {
                                                        Self::cpu_allowed(cpu_id, mask)
                                                    })
                                                && (dl_proc.is_cgroup_throttle_exempt()
                                                    || cgroup::cpu_quota_is_throttled_for_cpu(
                                                        dl_proc.cgroup_id,
                                                        now_ns,
                                                        None,
                                                    )
                                                    .is_none())
                                                && dl_proc.sched_policy
                                                    == sched_policy::SCHED_DEADLINE
                                                && !dl_proc.dl.is_throttled_at(now_ns);
                                            if !eligible {
                                                false
                                            } else if running_class == SchedClass::Deadline {
                                                let cand_dl = if dl_proc.dl.throttled {
                                                    if dl_proc.dl.remaining_runtime_ns > 0
                                                        && dl_proc.dl.abs_deadline_ns > now_ns
                                                    {
                                                        dl_proc.dl.abs_deadline_ns
                                                    } else {
                                                        now_ns
                                                            .saturating_add(dl_proc.sched_deadline)
                                                    }
                                                } else if dl_proc.dl.abs_deadline_ns == 0 {
                                                    now_ns.saturating_add(dl_proc.sched_deadline)
                                                } else {
                                                    dl_proc.dl.abs_deadline_ns
                                                };
                                                cand_dl < running_dl_deadline
                                            } else {
                                                true
                                            }
                                        }
                                        None => true,
                                    };
                                    if runnable_dl_higher {
                                        need_preempt = true;
                                        break 'dl_lanes;
                                    }
                                }
                            }
                        }
                        if !need_preempt
                            && running_rt_bound > 1
                            && !sched_policy::rt_bandwidth_is_throttled(cpu_id, settle_rt_ns)
                        {
                            let rt_lanes: [Option<u8>; 3] = [
                                Some(LANE_RUNNABLE),
                                check_timed.then_some(LANE_TIMED),
                                check_blocked.then_some(LANE_BLOCKED),
                            ];
                            'rt_lanes: for lane in rt_lanes.into_iter().flatten() {
                                for (idx, (&(_lane, _prio, rt_pid), rt_pcb)) in q
                                    .entries
                                    .range((lane, 1, 0)..(lane, running_rt_bound, 0))
                                    .enumerate()
                                {
                                    if idx >= 8 {
                                        // Conservatively request rescheduling if more than 8
                                        // higher-priority RT entries exist in this lane so
                                        // ineligible entries cannot hide an eligible RT task.
                                        need_preempt = true;
                                        break 'rt_lanes;
                                    }
                                    if process::is_pending_irq_kill(rt_pid) {
                                        continue;
                                    }
                                    let runnable_higher = match rt_pcb.try_lock() {
                                        Some(rt_proc) => {
                                            let eligible = rt_proc.state == ProcessState::Ready
                                                && !rt_proc.is_sched_stopped()
                                                && !rt_proc.on_cpu.load(Ordering::Acquire)
                                                && !rt_proc.is_sleeping_at(now_tick)
                                                && Self::try_effective_allowed_cpus(&rt_proc)
                                                    .is_some_and(|mask| {
                                                        Self::cpu_allowed(cpu_id, mask)
                                                    })
                                                && (rt_proc.is_cgroup_throttle_exempt()
                                                    || cgroup::cpu_quota_is_throttled_for_cpu(
                                                        rt_proc.cgroup_id,
                                                        now_ns,
                                                        None,
                                                    )
                                                    .is_none());
                                            if !eligible {
                                                false
                                            } else {
                                                match (running_class, rt_proc.sched_class()) {
                                                    (
                                                        SchedClass::RealTime,
                                                        SchedClass::RealTime,
                                                    ) => {
                                                        rt_proc.effective_priority()
                                                            < running_rt_prio
                                                    }
                                                    (
                                                        SchedClass::Fair | SchedClass::Idle,
                                                        SchedClass::RealTime,
                                                    ) => true,
                                                    _ => false,
                                                }
                                            }
                                        }
                                        None => true,
                                    };
                                    if runnable_higher {
                                        need_preempt = true;
                                        break 'rt_lanes;
                                    }
                                }
                            }
                        }
                        if need_preempt {
                            current_cpu().set_need_resched();
                        }
                    }
                }
            } else {
                process::note_cpu_idle_ticks(cpu_id, tick_delta);
            }

            // 最后更新调度器统计（无锁 per-CPU 计数器）
            record_sched_stat_tick(cpu_id);

            // (PART B): keep the cheap, IRQ-safe load-balance CADENCE on the tick; the
            // ALLOCATING work (balance_queues Vec + migrate_one_ready BTreeMap inserts) now
            // runs from reschedule_now's prologue in process context. Just flag CPU0 when the
            // 64-tick interval elapses (wall-clock cadence preserved).
            if cpu_id == 0 {
                let t = BALANCE_TICKER.fetch_add(1, Ordering::Relaxed) + 1; // lint-fetch-add: allow (coarse cadence)
                if t % LOAD_BALANCE_INTERVAL_TICKS == 0 {
                    BALANCE_DUE.store(true, Ordering::Release);
                    kernel_core::scheduler_hook::notify_deferred_work(
                        kernel_core::scheduler_hook::DEFERRED_BIT_BALANCE_DUE,
                    );
                }
            }
        });
        // 注意：不再在中断上下文中调用 schedule()
        // 真正的上下文切换需要在受控路径中执行（如系统调用返回或显式调度点）
    }

    /// 查询是否需要重新调度
    ///
    /// Reads from per-CPU need_resched flag.
    pub fn need_resched() -> bool {
        current_cpu().need_resched.load(Ordering::SeqCst)
    }

    /// 清除重调度标志
    ///
    /// Clears this CPU's need_resched flag.
    pub fn clear_resched() {
        current_cpu().need_resched.store(false, Ordering::SeqCst);
    }

    /// Capture outgoing user TLS bases and FPU state before switching a live
    /// task off this CPU (either to another task or to the idle bootstrap
    /// context when migrating off a disallowed CPU).
    #[inline]
    fn save_outgoing_tls_and_fpu(old_pid: Pid, old: &mut process::Process) {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            use x86_64::registers::model_specific::Msr;
            const MSR_FS_BASE: u32 = 0xC000_0100;
            const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;
            unsafe {
                old.fs_base = Msr::new(MSR_FS_BASE).read();
                old.gs_base = Msr::new(MSR_KERNEL_GS_BASE).read();
            }
        }

        let per_cpu = current_cpu();
        if per_cpu.get_fpu_owner() == old_pid {
            unsafe {
                use x86_64::registers::control::{Cr0, Cr0Flags};
                let cr0 = Cr0::read();
                if cr0.contains(Cr0Flags::TASK_SWITCHED) {
                    let mut new_cr0 = cr0;
                    new_cr0.remove(Cr0Flags::TASK_SWITCHED);
                    Cr0::write(new_cr0);
                }
                kernel_core::fpu::save_fpu_state(old.context.fx.data.as_mut_ptr());
            }
            old.fpu_used = true;
            per_cpu.set_fpu_owner(NO_FPU_OWNER);
        }
    }

    /// Prepare one switch without a blocking lock.
    ///
    /// Both process-origin and IRQ-return scheduling enter here with IF clear.
    /// Every potentially contended lock is therefore try-only. A failed
    /// acquisition leaves all task/current publications unchanged and rearms
    /// the level-triggered reschedule request.
    fn prepare_switch(
        origin: kernel_core::ReschedOrigin,
        debt_dl_exhausted: bool,
    ) -> PrepareSwitchOutcome {
        let mut dl_yield_applied = false;
        Self::prepare_switch_inner(origin, debt_dl_exhausted, &mut dl_yield_applied, || {})
    }

    fn prepare_switch_with_dl_yield_state(
        origin: kernel_core::ReschedOrigin,
        debt_dl_exhausted: bool,
        dl_yield_applied: &mut bool,
    ) -> PrepareSwitchOutcome {
        Self::prepare_switch_inner(origin, debt_dl_exhausted, dl_yield_applied, || {})
    }

    #[cfg(test)]
    fn prepare_switch_with_pre_recheck_hook(
        origin: kernel_core::ReschedOrigin,
        debt_dl_exhausted: bool,
        on_before_recheck_clock: impl FnOnce(),
    ) -> PrepareSwitchOutcome {
        let mut dl_yield_applied = false;
        Self::prepare_switch_inner(
            origin,
            debt_dl_exhausted,
            &mut dl_yield_applied,
            on_before_recheck_clock,
        )
    }

    fn prepare_switch_inner(
        origin: kernel_core::ReschedOrigin,
        debt_dl_exhausted: bool,
        dl_yield_applied: &mut bool,
        on_before_recheck_clock: impl FnOnce(),
    ) -> PrepareSwitchOutcome {
        let current_slot = Self::current_process_slot();
        let Some(mut current_guard) = current_slot.try_lock() else {
            current_cpu().set_need_resched();
            return PrepareSwitchOutcome::Contended;
        };
        let old_pid = *current_guard;
        let local_cpu = current_cpu_id();
        let queue_ref = Self::current_ready_queue();
        let Some(mut queue) = Self::lock_ready_queue_or_defer(queue_ref) else {
            return PrepareSwitchOutcome::Contended;
        };

        // Pre-selection settlement: charge the outgoing task's exact elapsed
        // execution against cgroup cpuacct/cpu.max, local RT bandwidth, CBS,
        // RR quantum, and EEVDF BEFORE selecting a successor so siblings in a
        // newly-throttled cgroup or RT peers on an exhausted RT window cannot
        // be admitted using stale pre-charge eligibility.
        //
        // Release `old`'s PCB lock and `PROCESS_TABLE` read guard before
        // `select_next_result_locked` so the selector's wake-hint lookup never
        // nests under a held PCB lock (preserving canonical PROCESS_TABLE -> PCB order).
        let voluntary_yield = origin == kernel_core::ReschedOrigin::VoluntaryYield;
        let settle_tick = kernel_core::get_ticks();
        let settle_now_ns = settle_tick.saturating_mul(TICK_NS);
        let settle_mono_ns = kernel_core::time::monotonic_ns();
        let settle_rt_ns = sched_policy::rt_clock_now_ns(settle_mono_ns, settle_now_ns);
        let mut current_fair_contrib: Option<CurrentFairContribution> = None;
        let mut old_quota_deferred = false;
        let mut old_quota_deferred_cgid: cgroup::CgroupId = 0;
        let mut old_must_desched = debt_dl_exhausted;

        if let Some(pid) = old_pid {
            match process::try_with_process_ref_irq(pid, |old_pcb_ref| {
                let Some(mut old) = old_pcb_ref.try_lock() else {
                    return false;
                };
                let old_terminal = terminal_needs_idle(
                    old.state,
                    old.teardown_done.load(Ordering::Acquire),
                    process::is_pending_irq_kill(old.pid),
                );
                let mut dl_exhausted = debt_dl_exhausted;
                if let Some(outcome) = settle_switch_out_prev_locked_at(
                    &mut old,
                    local_cpu,
                    settle_now_ns,
                    settle_mono_ns,
                    old_terminal,
                ) {
                    if outcome.rt_throttled {
                        current_cpu().set_need_resched();
                    }
                    if outcome.dl_replenish_ns > 0 {
                        process::note_dl_replenish_ns(local_cpu, outcome.dl_replenish_ns);
                    }
                    if outcome.quota_contention_deferred && !old.is_cgroup_throttle_exempt() {
                        old_quota_deferred = true;
                        old_quota_deferred_cgid = outcome.charged_cgid;
                        cgroup::note_throttle_expiry_on_cpu(
                            local_cpu,
                            settle_now_ns.saturating_add(TICK_NS),
                        );
                        current_cpu().set_need_resched();
                    }
                    dl_exhausted |= outcome.dl_throttled;
                }
                if dl_exhausted {
                    // Once CBS accounting has exhausted the current period on any
                    // attempt, never surrender a subsequently replenished period
                    // on a priority/contention retry of the same voluntary yield.
                    *dl_yield_applied = true;
                }

                if old_terminal {
                    sched_policy::disarm_task_exec_on_switch_out(&mut old, local_cpu);
                    old_must_desched = true;
                    kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                } else {
                    // Reconcile expired CBS throttle, and apply voluntary DEADLINE
                    // yield strictly once (never double-surrendering a second period
                    // when `account_exec` already exhausted this period).
                    let mut old_dl_throttled_phase1 = false;
                    if old.sched_policy == sched_policy::SCHED_DEADLINE {
                        if old.dl.throttled && settle_now_ns >= old.dl.replenish_ns {
                            let (dl_rt, dl_dl) = (old.sched_runtime, old.sched_deadline);
                            old.dl.replenish(settle_now_ns, dl_rt, dl_dl);
                        }
                        if voluntary_yield
                            && !*dl_yield_applied
                            && !dl_exhausted
                            && !old.dl.throttled
                            && old.dl.remaining_runtime_ns > 0
                        {
                            let (dl_rt, dl_dl, dl_per) =
                                (old.sched_runtime, old.sched_deadline, old.sched_period);
                            old.dl.yield_period(settle_now_ns, dl_rt, dl_dl, dl_per);
                            *dl_yield_applied = true;
                        }
                        if old.dl.is_throttled_at(settle_now_ns) {
                            old_dl_throttled_phase1 = true;
                            process::note_dl_replenish_ns(local_cpu, old.dl.replenish_ns);
                        }
                    }

                    let post_class = dispatch_class(&old, local_cpu, settle_rt_ns);
                    let old_allowed = match try_effective_allowed_cpus_state_inner(&old) {
                        EffectiveMaskLookup::Allowed(mask) => Self::cpu_allowed(local_cpu, mask),
                        EffectiveMaskLookup::Empty => true,
                        EffectiveMaskLookup::Contended => {
                            // Since `effective = cpuset ∩ allowed_cpus ⊆ allowed_cpus`,
                            // a task mask excluding `local_cpu` while allowing another
                            // online CPU already proves `local_cpu` is disallowed even
                            // when the cpuset registry lock is contended (R7-02).
                            let online = Self::ready_online_cpu_mask();
                            Self::cpu_allowed(local_cpu, old.allowed_cpus)
                                || (old.allowed_cpus & online) == 0
                        }
                    };
                    let old_quota_throttled_phase1 = old_quota_deferred
                        || (!old.is_cgroup_throttle_exempt()
                            && !matches!(
                                cgroup::check_cpu_quota_eligibility_for_cpu(
                                    old.cgroup_id,
                                    settle_now_ns,
                                    Some(local_cpu),
                                ),
                                cgroup::CpuQuotaEligibility::Eligible
                            ));
                    let old_stopped = old.is_sched_stopped();
                    old_must_desched |= old_stopped && old.on_cpu.load(Ordering::Acquire);
                    let old_runnable_state =
                        matches!(old.state, ProcessState::Running | ProcessState::Ready)
                            && !old_stopped
                            && !old.is_sleeping_at(settle_tick);
                    if old_runnable_state
                        && (old_dl_throttled_phase1
                            || post_class.is_none()
                            || old_quota_throttled_phase1
                            || !old_allowed)
                    {
                        old_must_desched = true;
                    }
                    if old_must_desched {
                        // Persist mandatory descheduling obligation BEFORE releasing
                        // `old`'s PCB lock so consecutive Phase-2 / Phase-1 lock
                        // contention retries cannot lose it (R5-1 / R5-01).
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    }
                    let old_runnable_for_avg = old_runnable_state
                        && !process::is_pending_irq_kill(old.pid)
                        && old_allowed
                        && !old_dl_throttled_phase1
                        && !old_quota_throttled_phase1;
                    if old_runnable_for_avg {
                        if let Some(class @ (SchedClass::Fair | SchedClass::Idle)) = post_class {
                            old.refresh_eevdf_weight();
                            current_fair_contrib = Some(CurrentFairContribution {
                                class,
                                vruntime: old.eevdf.vruntime,
                                weight: old.eevdf.weight,
                            });
                        }
                    }
                }
                drop(old);
                true
            }) {
                Some(Some(true)) => {}
                _ => {
                    current_cpu().set_need_resched();
                    return PrepareSwitchOutcome::Contended;
                }
            }
        }

        let local_wake_seq = steal_hint::hint().wake_seq(local_cpu);
        let selection = Self::select_next_result_locked(
            &mut queue,
            local_cpu,
            local_cpu,
            old_pid,
            current_fair_contrib,
        );
        // G8: a task ended at a timer interrupt is terminated, and an
        // exited non-leader thread is reaped, by deferred drains that run only
        // in process context (syscall return, nanosleep, blocked waits, the idle
        // loop). Switching straight to a Ready task that spins in user mode would
        // postpone that drain, and the wake of a parent waiting for this task or
        // its group, until some task enters the kernel. Hand off to the idle
        // context instead: once this context is saved, its next pass drains the
        // task and then schedules normally.
        let old_needs_drain = old_pid
            .map(|pid| process::is_pending_irq_kill(pid) || process::is_thread_autoreap_marked(pid))
            .unwrap_or(false);
        let disallowed_drain_handoff = kernel_core::wait_kick::should_handoff_for_disallowed_drain(
            origin == kernel_core::ReschedOrigin::IrqReturn,
            PENDING_AFFINITY_MIGRATE.with(|slot| slot.pending.load(Ordering::Acquire)),
            old_pid.is_some(),
        );
        let force_idle_for_drain = old_needs_drain || disallowed_drain_handoff;
        if selection.priority_retry && !force_idle_for_drain {
            // Release queue and PCB locks and let the IRQ/process boundary
            // retry with interrupts enabled between bounded passes.
            kernel_core::scheduler_hook::mark_mandatory_desched_retry();
            return PrepareSwitchOutcome::Contended;
        }
        let candidate_deferred = force_idle_for_drain && selection.candidate.is_some();
        let candidate = if force_idle_for_drain {
            if queue.runnable_len() > SELECT_VISIT_BUDGET {
                if let Some((next_pid, _)) = selection.candidate {
                    steal_hint::hint().repush_wake_hint(local_cpu, next_pid);
                }
            }
            None
        } else {
            selection.candidate
        };
        // Validate `candidate` and, if eligible, prepare the full switch while
        // borrowing both `next` and `old` under a single non-blocking
        // `PROCESS_TABLE.try_read()` guard (zero `ProcessArc` clone/drop in
        // `IF=0` HARDIRQ context). If the candidate is transiently contended or
        // became ineligible, fall through to the outgoing handoff path so an
        // already-throttled/terminal `old` still hands off to bootstrap idle.
        struct SwitchCommit {
            prepared: PreparedSwitch,
            next_pid: Pid,
            next_generation: u64,
            next_heap_owner: Arc<mm::heap_admission::HeapOwner>,
            next_cgroup_id: cgroup::CgroupId,
            next_has_syscall_iretq: bool,
            next_tg_slow_event_slot: u16,
        }
        enum Phase2Outcome {
            Switch(SwitchCommit),
            Continue {
                old_affinity_contended: bool,
            },
            OldContended,
            Rejected {
                repush_hint: bool,
            },
            #[cfg(debug_assertions)]
            DebugTrap(SchedTrapEvent),
        }

        let mut candidate_rejected = false;
        if let Some((next_pid, _priority)) = candidate {
            let phase2 = process::try_with_two_process_refs_irq(
                next_pid,
                old_pid.unwrap_or(0),
                |next_pcb_opt, old_pcb_opt| {
                    let Some(next_pcb) = next_pcb_opt else {
                        return Phase2Outcome::Rejected { repush_hint: false };
                    };
                    let Some(mut next) = next_pcb.try_lock() else {
                        return Phase2Outcome::Rejected { repush_hint: true };
                    };
                    let now_tick = kernel_core::get_ticks();
                    let now_ns = now_tick.saturating_mul(TICK_NS);
                    let mut valid = true;
                    let mut repush_hint = false;

                    let effective_mask = match Self::try_effective_allowed_cpus(&next) {
                        Some(mask) => Some(mask),
                        None => {
                            valid = false;
                            repush_hint = true;
                            None
                        }
                    };
                    let next_class = if valid {
                        let rt_now_ns = sched_policy::rt_clock_now_ns(
                            kernel_core::time::monotonic_ns(),
                            now_ns,
                        );
                        match dispatch_class(&next, local_cpu, rt_now_ns) {
                            Some(c) => Some(c),
                            None => {
                                valid = false;
                                None
                            }
                        }
                    } else {
                        None
                    };
                    if valid && sched_policy::has_pending_cgroup_debt(&next) {
                        match sched_policy::retry_cgroup_exec_debt_locked(&mut next, now_ns) {
                            cgroup::CpuQuotaStatus::Throttled(until) => {
                                cgroup::note_throttle_expiry_on_cpu(local_cpu, until);
                                if !next.is_cgroup_throttle_exempt() {
                                    valid = false;
                                }
                            }
                            cgroup::CpuQuotaStatus::ContentionDeferred(_) => {
                                cgroup::note_throttle_expiry_on_cpu(
                                    local_cpu,
                                    now_ns.saturating_add(TICK_NS),
                                );
                                if !next.is_cgroup_throttle_exempt() {
                                    valid = false;
                                }
                            }
                            cgroup::CpuQuotaStatus::UsageContentionDeferred => {
                                sched_policy::record_deferred_cgroup_debt(local_cpu, next.pid);
                            }
                            cgroup::CpuQuotaStatus::Allowed | cgroup::CpuQuotaStatus::Unlimited => {
                            }
                        }
                    }
                    if valid {
                        let next_quota_blocked = if next.is_cgroup_throttle_exempt() {
                            false
                        } else {
                            match cgroup::check_cpu_quota_eligibility_for_cpu(
                                next.cgroup_id,
                                now_ns,
                                Some(local_cpu),
                            ) {
                                cgroup::CpuQuotaEligibility::Eligible => false,
                                cgroup::CpuQuotaEligibility::ThrottledUntil(_) => true,
                                cgroup::CpuQuotaEligibility::Contended => {
                                    cgroup::note_throttle_expiry_on_cpu(
                                        local_cpu,
                                        now_ns.saturating_add(TICK_NS),
                                    );
                                    true
                                }
                            }
                        };
                        let mask_ok = effective_mask
                            .map(|m| Self::cpu_allowed(local_cpu, m))
                            .unwrap_or(false);
                        if next.state != ProcessState::Ready
                            || next.is_sched_stopped()
                            || next.on_cpu.load(Ordering::Acquire)
                            || process::is_pending_irq_kill(next_pid)
                            || !mask_ok
                            || next.is_sleeping_at(now_tick)
                            || next_quota_blocked
                            || (next.sched_policy == sched_policy::SCHED_DEADLINE
                                && next.dl.is_throttled_at(now_ns))
                        {
                            valid = false;
                        }
                    }
                    if !valid {
                        drop(next);
                        return Phase2Outcome::Rejected { repush_hint };
                    }
                    let next_class = next_class.expect("valid candidate has dispatch class");

                    on_before_recheck_clock();
                    let mut old = match old_pid {
                        Some(opid) if opid != next_pid => match old_pcb_opt {
                            Some(old_pcb) => match old_pcb.try_lock() {
                                Some(old) => Some(old),
                                None => {
                                    drop(next);
                                    return Phase2Outcome::OldContended;
                                }
                            },
                            None => {
                                drop(next);
                                return Phase2Outcome::OldContended;
                            }
                        },
                        Some(_) => {
                            drop(next);
                            return Phase2Outcome::OldContended;
                        }
                        None => None,
                    };

                    // Strict RT & EEVDF preemption check when `old` is still runnable on this CPU.
                    // Outgoing execution was already settled before selection; revalidate `old`'s
                    // live policy, cgroup, quota, CBS, and affinity state after reacquiring its PCB.
                    let mut combined_avg = selection.avg_vruntime;
                    let mut combined_idle_avg = selection.idle_avg_vruntime;
                    let rt_now_ns =
                        sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns);
                    let old_class = old
                        .as_ref()
                        .and_then(|proc| dispatch_class(proc, local_cpu, rt_now_ns));
                    if let Some(old_ref) = old.as_mut() {
                        let (old_allowed, old_affinity_contended) =
                            match try_effective_allowed_cpus_state_inner(old_ref) {
                                EffectiveMaskLookup::Allowed(mask) => {
                                    (Self::cpu_allowed(local_cpu, mask), false)
                                }
                                EffectiveMaskLookup::Contended => (true, true),
                                EffectiveMaskLookup::Empty => (true, false),
                            };
                        if old_ref.sched_policy == sched_policy::SCHED_DEADLINE
                            && old_ref.dl.throttled
                            && now_ns >= old_ref.dl.replenish_ns
                        {
                            let (dl_rt, dl_dl) = (old_ref.sched_runtime, old_ref.sched_deadline);
                            old_ref.dl.replenish(now_ns, dl_rt, dl_dl);
                        }
                        let old_still_quota_deferred = old_quota_deferred
                            && !old_ref.is_cgroup_throttle_exempt()
                            && old_ref.cgroup_id == old_quota_deferred_cgid
                            && old_ref.cpu_quota_debt_ns > 0;
                        let old_quota_blocked = old_still_quota_deferred
                            || if old_ref.is_cgroup_throttle_exempt() {
                                false
                            } else {
                                match cgroup::check_cpu_quota_eligibility_for_cpu(
                                    old_ref.cgroup_id,
                                    now_ns,
                                    Some(local_cpu),
                                ) {
                                    cgroup::CpuQuotaEligibility::Eligible => false,
                                    cgroup::CpuQuotaEligibility::ThrottledUntil(_) => true,
                                    cgroup::CpuQuotaEligibility::Contended => {
                                        cgroup::note_throttle_expiry_on_cpu(
                                            local_cpu,
                                            now_ns.saturating_add(TICK_NS),
                                        );
                                        true
                                    }
                                }
                            };
                        let old_dl_throttled = old_ref.sched_policy == sched_policy::SCHED_DEADLINE
                            && old_ref.dl.is_throttled_at(now_ns);
                        let old_still_runnable =
                            matches!(old_ref.state, ProcessState::Running | ProcessState::Ready)
                                && !old_ref.is_sched_stopped()
                                && !process::is_pending_irq_kill(old_ref.pid)
                                && old_allowed
                                && !old_ref.is_sleeping_at(now_tick)
                                && !old_dl_throttled
                                && !old_quota_blocked;

                        if let Some(class) = old_class.filter(|_| old_still_runnable) {
                            old_ref.refresh_eevdf_weight();
                            if class == SchedClass::RealTime && old_ref.eevdf.rt_enqueue_seq == 0 {
                                // SAFETY: `queue` lock for `local_cpu` is held.
                                let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                                old_ref.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                            } else if !matches!(class, SchedClass::Deadline | SchedClass::RealTime)
                                && old_ref.eevdf.needs_vruntime_place
                            {
                                let target_avg = if class == SchedClass::Idle {
                                    selection.peer_idle_avg
                                } else {
                                    selection.peer_fair_avg
                                };
                                let _ = sched_policy::place_eevdf_and_apply_unplaced(
                                    old_ref, target_avg, false, TICK_NS,
                                );
                            }
                            if class == SchedClass::Fair {
                                // Recompute weighted average from waiting peers + live `old`
                                // so any weight/vruntime/policy change while `old` was
                                // unlocked cannot leave a stale `current_fair_contrib`.
                                combined_avg = if selection.peer_fair_weight > 0 {
                                    sched_policy::compute_weighted_avg_vruntime(
                                        &[
                                            (selection.peer_fair_avg, selection.peer_fair_weight),
                                            (old_ref.eevdf.vruntime, old_ref.eevdf.weight),
                                        ],
                                        selection.peer_fair_avg,
                                    )
                                } else {
                                    old_ref.eevdf.vruntime
                                };
                                let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                                if sched_policy::vruntime_before(combined_avg, rq.avg_vruntime) {
                                    combined_avg = rq.avg_vruntime;
                                }
                                rq.avg_vruntime = combined_avg;
                                EEVDF_AVG_VRUNTIME_ATOMIC[local_cpu]
                                    .0
                                    .store(combined_avg, Ordering::Release);
                            } else if class == SchedClass::Idle {
                                combined_idle_avg = if selection.peer_idle_weight > 0 {
                                    sched_policy::compute_weighted_avg_vruntime(
                                        &[
                                            (selection.peer_idle_avg, selection.peer_idle_weight),
                                            (old_ref.eevdf.vruntime, old_ref.eevdf.weight),
                                        ],
                                        selection.peer_idle_avg,
                                    )
                                } else {
                                    old_ref.eevdf.vruntime
                                };
                                let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                                if sched_policy::vruntime_before(
                                    combined_idle_avg,
                                    rq.idle_avg_vruntime,
                                ) {
                                    combined_idle_avg = rq.idle_avg_vruntime;
                                }
                                rq.idle_avg_vruntime = combined_idle_avg;
                                EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[local_cpu]
                                    .0
                                    .store(combined_idle_avg, Ordering::Release);
                            }

                            let old_cand = build_sched_candidate(old_ref, class);
                            let next_cand = build_sched_candidate(&next, next_class);
                            let cmp_avg = if old_cand.class == SchedClass::Idle
                                && next_cand.class == SchedClass::Idle
                            {
                                combined_idle_avg
                            } else {
                                combined_avg
                            };
                            if !sched_policy::should_preempt_current(
                                &old_cand,
                                &next_cand,
                                cmp_avg,
                                voluntary_yield,
                            ) {
                                if queue.runnable_len() > SELECT_VISIT_BUDGET {
                                    steal_hint::hint().repush_wake_hint(local_cpu, next_pid);
                                }
                                if old_ref.on_cpu.load(Ordering::Acquire) {
                                    if old_ref.state == ProcessState::Ready {
                                        old_ref.enter_running_at(now_tick);
                                    } else if !old_ref.eevdf.is_exec_active()
                                        && !old_ref.is_sleep_armed()
                                    {
                                        sched_policy::arm_task_exec(
                                            old_ref,
                                            local_cpu,
                                            settle_mono_ns,
                                            settle_rt_ns,
                                        );
                                    }
                                    process::set_current_cpu_exec_parked(local_cpu, false);
                                }
                                if !old_affinity_contended {
                                    // Clear while still holding `old`'s PCB guard so a remote
                                    // SIGSTOP cannot arm a fresh obligation after unlock and
                                    // have it wiped out here.
                                    kernel_core::scheduler_hook::clear_mandatory_desched_retry();
                                }
                                return Phase2Outcome::Continue {
                                    old_affinity_contended,
                                };
                            }
                        }
                    }

                    if let (Some(old_pid), Some(old)) = (old_pid, old.as_mut()) {
                        Self::save_outgoing_tls_and_fpu(old_pid, old);
                    }

                    let (old_ctx_ptr, old_generation, old_space) = if let Some(old) = old.as_ref() {
                        (
                            prev_context_shadow().buf.get().cast::<ArchContext>(),
                            old.generation,
                            old.active_switch_memory_spaces().0,
                        )
                    } else {
                        use x86_64::registers::model_specific::Msr;
                        // Save the CPU-owned stack and bootstrap TLS before execute_switch
                        // installs the incoming task's stack and TLS.
                        let kernel_stack_top = default_kernel_stack_top();
                        let (fs_base, gs_base) =
                            unsafe { (Msr::new(0xC000_0100).read(), Msr::new(0xC000_0102).read()) };
                        (
                            bootstrap_context().prepare_save(kernel_stack_top, fs_base, gs_base),
                            0,
                            0,
                        )
                    };
                    // DIAG (fork chimera family): trap a corrupted kernel-cs context at
                    // DISPATCH, with identities. The asm save-half ud2 guard covers the save
                    // side; if this fires without that ud2 having fired, the PCB context was
                    // clobbered in memory between save and dispatch.
                    // F4/F6: capture a fixed-size event under the locks and format it
                    // only after every scheduler/PCB lock is released, so the panic path
                    // cannot recurse into a held run-queue or PCB lock via the console.
                    #[cfg(debug_assertions)]
                    if next.context.cs & 0x3 == 0 && next.context.rip >> 47 != 0x1ffff {
                        let event = SchedTrapEvent {
                            pid: next_pid,
                            rip: next.context.rip,
                            rsp: next.context.rsp,
                            rcx: next.context.rcx,
                            cs: next.context.cs,
                            old_pid,
                        };
                        drop(old);
                        drop(next);
                        return Phase2Outcome::DebugTrap(event);
                    }

                    let next_ctx_ptr = next_context_shadow().store(&next.context);
                    let (next_space, next_user_space, next_single_mm) =
                        next.active_switch_memory_spaces();
                    let (next_membarrier_global, next_membarrier_reg_epoch) =
                        next.membarrier_global_registered_hint();
                    let next_kstack_top = next.kernel_stack_top.as_u64();
                    let next_cs = next.context.cs;
                    let next_ptrace_first_stop = (next_cs & 0x3) == 0x3
                        && (next.needs_exit_progress()
                            || (next.tracer_pid.is_some() && next.ptrace_request_stop_sig != 0));
                    let next_fs_base = next.fs_base;
                    let next_gs_base = next.gs_base;
                    let next_debug_regs = next.active_debug_regs();
                    let next_wd_handle = next.watchdog_handle;
                    let next_kcov_token = process::task_kcov_switch_token(&next);
                    let next_generation = next.generation;
                    let next_heap_owner = next.thread_group.heap_owner.clone();
                    let next_cgroup_id = next.cgroup_id;

                    // Compute Linux-aligned Spectre switch flags while both PCBs are already
                    // locked (zero extra lock acquisitions; fail closed on contention or
                    // missing outgoing PCB).
                    let addr_space_changed = old_space != next_space;
                    let cross_domain = if !addr_space_changed {
                        false
                    } else if let Some(old_ref) = old.as_ref() {
                        match (old_ref.try_security_domain(), next.try_security_domain()) {
                            (Some(old_dom), Some(next_dom)) => old_dom != next_dom,
                            _ => true,
                        }
                    } else {
                        true
                    };
                    let old_spec = old
                        .as_ref()
                        .map_or(0, |o| o.spec_ctrl_flags.load(Ordering::Acquire));
                    let next_spec = next.spec_ctrl_flags.load(Ordering::Acquire);
                    let mut security_switch_flags: u8 = 0;
                    if addr_space_changed {
                        security_switch_flags |= SWITCH_FLAG_ADDR_SPACE_CHANGED;
                    }
                    if cross_domain {
                        security_switch_flags |= SWITCH_FLAG_CROSS_DOMAIN;
                    }
                    if ((old_spec | next_spec) & process::SPEC_FLAG_IB) != 0 {
                        security_switch_flags |= SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB;
                    }
                    if (next_spec & process::SPEC_FLAG_SSBD) != 0 {
                        security_switch_flags |= SWITCH_FLAG_NEXT_SSBD;
                    }
                    if (next_spec & process::SPEC_FLAG_IB) != 0 {
                        security_switch_flags |= SWITCH_FLAG_NEXT_STIBP;
                    }

                    if let Some(old) = old.as_mut() {
                        // Preserve a live task-owned syscall frame binding before `switch_context`
                        // clears per-CPU `frame_ptr`, so a single-threaded task that entered an
                        // indefinite wait via the fast cache can still publish a valid user frame
                        // when `PTRACE_ATTACH`/`PTRACE_INTERRUPT` wakes it later.
                        let (fp, owner) = kernel_core::syscall::current_syscall_frame_binding();
                        if kernel_core::syscall::is_valid_frame_binding(fp, owner, old.pid) {
                            old.saved_frame_ptr = fp;
                            old.saved_frame_owner = owner;
                        }
                        let class = old_class.unwrap_or(SchedClass::RealTime);
                        let old_still_quota_deferred = old_quota_deferred
                            && !old.is_cgroup_throttle_exempt()
                            && old.cgroup_id == old_quota_deferred_cgid
                            && old.cpu_quota_debt_ns > 0;
                        let old_quota_throttled = old_still_quota_deferred
                            || (!old.is_cgroup_throttle_exempt()
                                && !matches!(
                                    cgroup::check_cpu_quota_eligibility_for_cpu(
                                        old.cgroup_id,
                                        now_ns,
                                        Some(local_cpu),
                                    ),
                                    cgroup::CpuQuotaEligibility::Eligible
                                ));
                        let old_dl_throttled = old.sched_policy == sched_policy::SCHED_DEADLINE
                            && old.dl.is_throttled_at(now_ns);
                        let old_is_runnable_stay =
                            matches!(old.state, ProcessState::Running | ProcessState::Ready)
                                && !old.is_sched_stopped()
                                && !old.is_sleeping_at(now_tick)
                                && !old_dl_throttled
                                && old_class.is_some()
                                && !old_quota_throttled;
                        if old_is_runnable_stay {
                            if voluntary_yield {
                                match class {
                                    SchedClass::Deadline => {}
                                    SchedClass::RealTime => {
                                        let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                                        old.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                                    }
                                    SchedClass::Fair | SchedClass::Idle => {
                                        let target_avg = if class == SchedClass::Idle {
                                            combined_idle_avg
                                        } else {
                                            combined_avg
                                        };
                                        old.eevdf.on_fair_yield(target_avg);
                                    }
                                }
                            }
                            if old.rseq_addr != 0 {
                                old.rseq_preempt_seq = old.rseq_preempt_seq.wrapping_add(1);
                            }
                            sched_policy::disarm_task_exec_on_switch_out(old, local_cpu);
                            old.enter_ready_at(now_tick);
                            if queue.runnable_len() > SELECT_VISIT_BUDGET {
                                steal_hint::hint().repush_wake_hint(local_cpu, old.pid);
                            }
                        } else {
                            // Blocking, stopping, sleeping (`nanosleep`), or throttled:
                            // - RT tasks clear `rt_enqueue_seq` so wakeup joins the tail of their priority list.
                            // - Fair/Idle tasks save clamped virtual lag using an explicit dequeue reason so
                            //   throttled/stopped/exiting tasks never earn voluntary short-burst credit.
                            let dequeue_reason = if matches!(
                                old.state,
                                ProcessState::Zombie | ProcessState::Terminated
                            ) || old.needs_exit_progress()
                            {
                                sched_policy::DequeueReason::Exit
                            } else if old.is_sched_stopped() {
                                sched_policy::DequeueReason::Stop
                            } else if old_quota_throttled || old_dl_throttled || old_class.is_none()
                            {
                                sched_policy::DequeueReason::Throttle
                            } else {
                                sched_policy::DequeueReason::VoluntaryBlock
                            };
                            match class {
                                SchedClass::Deadline => {
                                    if old.dl.throttled && old.dl.replenish_ns > 0 {
                                        process::note_dl_replenish_ns(
                                            local_cpu,
                                            old.dl.replenish_ns,
                                        );
                                    }
                                }
                                SchedClass::RealTime => {
                                    old.eevdf.rt_enqueue_seq = 0;
                                }
                                SchedClass::Fair | SchedClass::Idle => {
                                    // Exact elapsed execution was already accounted in
                                    // pre-selection settlement; compute pre-dequeue
                                    // weighted average INCLUDING `old` before saving lag.
                                    // When unresolved weight work is still pending on `old`,
                                    // also capture `(peer_avg, peer_weight, dequeue_reason)`
                                    // so lag is recalculated and clamped ONCE against the
                                    // resolved `vruntime` and resolved `weight` after replay
                                    // completes (`B-02`).
                                    let (peer_avg, peer_weight, fallback_avg) =
                                        if class == SchedClass::Idle {
                                            (
                                                selection.peer_idle_avg,
                                                selection.peer_idle_weight,
                                                combined_idle_avg,
                                            )
                                        } else {
                                            (
                                                selection.peer_fair_avg,
                                                selection.peer_fair_weight,
                                                combined_avg,
                                            )
                                        };
                                    let target_avg = if peer_weight > 0 {
                                        sched_policy::compute_weighted_avg_vruntime(
                                            &[
                                                (peer_avg, peer_weight),
                                                (old.eevdf.vruntime, old.eevdf.weight),
                                            ],
                                            fallback_avg,
                                        )
                                    } else {
                                        old.eevdf.vruntime
                                    };
                                    old.eevdf.save_lag_for_reason(target_avg, dequeue_reason);
                                    if old.exec_ext().has_unresolved_weight_work() {
                                        sched_policy::record_deferred_dequeue_lag_locked(
                                            old,
                                            peer_avg,
                                            peer_weight,
                                            dequeue_reason,
                                        );
                                    }
                                }
                            }
                            if old.rseq_addr != 0 {
                                old.rseq_preempt_seq = old.rseq_preempt_seq.wrapping_add(1);
                            }
                            sched_policy::disarm_task_exec_on_switch_out(old, local_cpu);
                            if let Some(wake_tick) = old.active_sleep_deadline(now_tick) {
                                process::note_sleep_wake_tick(local_cpu, wake_tick);
                            }
                            if old.state == ProcessState::Running {
                                old.enter_ready_at(now_tick);
                            }
                            // Dequeue the outgoing blocked/stopped/sleeping/throttled/exiting
                            // task from `LANE_RUNNABLE` while holding BOTH `queue` (L3) and
                            // `old` PCB lock (L5) so it never slows down future pick/steal
                            // scans and no concurrent wake can race ahead of parking (#460).
                            let pre_epochs = PreParkEpochs::sample(local_cpu);
                            let park_mono = kernel_core::time::monotonic_ns();
                            let park_rt = sched_policy::rt_clock_now_ns(park_mono, now_ns);
                            if let Some(cls) = Self::classify_task_lane_locked(
                                old, local_cpu, now_tick, now_ns, park_mono, park_rt, false, true,
                            ) {
                                let _ = Self::park_locked_task_in_queue(
                                    &mut queue,
                                    local_cpu,
                                    old.pid,
                                    Some(old.sched_queue_bucket()),
                                    cls,
                                    pre_epochs,
                                );
                            }
                        }
                    }
                    next.enter_running_at(now_tick);
                    next.last_cpu = local_cpu as u8;
                    next.on_cpu.store(true, Ordering::Release);
                    if !matches!(next_class, SchedClass::Deadline | SchedClass::RealTime)
                        && next.eevdf.needs_vruntime_place
                    {
                        let target_avg = if next_class == SchedClass::Idle {
                            combined_idle_avg
                        } else {
                            combined_avg
                        };
                        let _ = sched_policy::place_eevdf_and_apply_unplaced(
                            &mut next, target_avg, false, TICK_NS,
                        );
                    }
                    if matches!(
                        next.sched_policy,
                        sched_policy::SCHED_FIFO | sched_policy::SCHED_DEADLINE
                    ) {
                        next.time_slice = u32::MAX;
                    } else if next.sched_policy == sched_policy::SCHED_RR {
                        if next.eevdf.slice_remaining_ns == 0
                            || next.eevdf.slice_remaining_ns > sched_policy::RR_QUANTUM_NS
                        {
                            next.eevdf.slice_remaining_ns = sched_policy::RR_QUANTUM_NS;
                        }
                        next.time_slice =
                            next.eevdf.slice_remaining_ns.div_ceil(TICK_NS).max(1) as u32;
                    } else {
                        next.refresh_eevdf_weight();
                        if next.eevdf.slice_remaining_ns == 0 {
                            next.eevdf.slice_remaining_ns = next.eevdf.slice_ns;
                        }
                        next.time_slice = (next.eevdf.slice_remaining_ns / TICK_NS).max(1) as u32;
                    }
                    // Sample a fresh monotonic timestamp right before committing the switch
                    // so selector scan overhead is not billed to `next`, and arm across ALL
                    // scheduling classes (DEADLINE, RT, Fair, Idle) while recording PI
                    // fallback execution state (A3-MAJOR-03).
                    let arm_mono_ns = kernel_core::time::monotonic_ns();
                    let arm_rt_ns = sched_policy::rt_clock_now_ns(arm_mono_ns, now_ns);
                    sched_policy::arm_task_exec(&mut next, local_cpu, arm_mono_ns, arm_rt_ns);
                    process::set_current_cpu_exec_parked(local_cpu, false);

                    let next_has_syscall_iretq = next.ptrace_irq_rip_rflags.is_syscall();
                    let next_tg_slow_event_slot = next.thread_group.slow_event_slot();
                    // Clear any prior mandatory-desched obligation for `old` strictly
                    // BEFORE releasing `next`'s PCB lock, so a remote SIGSTOP targeting
                    // `next` (which requires `next`'s lock after `next.on_cpu = true`)
                    // can never have its fresh obligation erased.
                    kernel_core::scheduler_hook::clear_mandatory_desched_retry();
                    drop(old);
                    drop(next);

                    Phase2Outcome::Switch(SwitchCommit {
                        prepared: PreparedSwitch {
                            old_pid: old_pid.unwrap_or(0),
                            old_generation,
                            old_space,
                            old_ctx_ptr,
                            next_space,
                            next_user_space,
                            next_single_mm,
                            next_membarrier_global,
                            next_membarrier_reg_epoch,
                            next_ctx_ptr,
                            next_kstack_top,
                            next_cs,
                            next_fs_base,
                            next_gs_base,
                            next_debug_regs,
                            next_wd_handle,
                            next_kcov_token,
                            next_ptrace_first_stop,
                            security_switch_flags,
                        },
                        next_pid,
                        next_generation,
                        next_heap_owner,
                        next_cgroup_id,
                        next_has_syscall_iretq,
                        next_tg_slow_event_slot,
                    })
                },
            );
            match phase2 {
                Some(Phase2Outcome::Switch(commit)) => {
                    drop(queue);
                    *current_guard = Some(commit.next_pid);
                    CURRENT_GENERATION[local_cpu].store(commit.next_generation, Ordering::Release);
                    drop(current_guard);
                    mm::heap_admission::set_current_owner(Some(commit.next_heap_owner));
                    process::set_current_task_context(
                        commit.next_pid,
                        commit.next_generation,
                        commit.next_tg_slow_event_slot,
                        commit.next_has_syscall_iretq,
                    );
                    process::set_current_cgroup_id_fast(commit.next_cgroup_id);
                    kernel_core::syscall::publish_syscall_frame_binding(0, commit.next_pid as u64);
                    process::note_context_switch(local_cpu);
                    emit_sched_switch_tracepoint(old_pid.unwrap_or(0), commit.next_pid);
                    record_sched_stat_switch(local_cpu);
                    return PrepareSwitchOutcome::Switch(commit.prepared);
                }
                Some(Phase2Outcome::Continue {
                    old_affinity_contended,
                }) => {
                    if old_affinity_contended {
                        current_cpu().set_need_resched();
                        return PrepareSwitchOutcome::Contended;
                    }
                    return PrepareSwitchOutcome::VerifiedContinue;
                }
                Some(Phase2Outcome::OldContended) => {
                    if queue.runnable_len() > SELECT_VISIT_BUDGET {
                        steal_hint::hint().repush_wake_hint(local_cpu, next_pid);
                    }
                    if old_must_desched || force_idle_for_drain {
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    } else {
                        current_cpu().set_need_resched();
                    }
                    return PrepareSwitchOutcome::Contended;
                }
                #[cfg(debug_assertions)]
                Some(Phase2Outcome::DebugTrap(event)) => {
                    drop(queue);
                    drop(current_guard);
                    event.fire();
                }
                Some(Phase2Outcome::Rejected { repush_hint }) => {
                    if repush_hint && queue.runnable_len() > SELECT_VISIT_BUDGET {
                        steal_hint::hint().repush_wake_hint(local_cpu, next_pid);
                    }
                    candidate_rejected = true;
                }
                None => {
                    if queue.runnable_len() > SELECT_VISIT_BUDGET {
                        steal_hint::hint().repush_wake_hint(local_cpu, next_pid);
                    }
                    candidate_rejected = true;
                }
            }
        }

        enum FallbackOutcome {
            Switch {
                prepared: PreparedSwitch,
                old_pid: Pid,
                set_need_resched: bool,
            },
            Contended {
                mandatory_retry: bool,
            },
            Continue,
        }
        if let Some(old_pid_val) = old_pid {
            let fallback = process::try_with_process_ref_irq(old_pid_val, |old_pcb| {
                let Some(mut old) = old_pcb.try_lock() else {
                    return FallbackOutcome::Contended {
                        mandatory_retry: old_must_desched || force_idle_for_drain,
                    };
                };
                if terminal_needs_idle(
                    old.state,
                    old.teardown_done.load(Ordering::Acquire),
                    process::is_pending_irq_kill(old.pid),
                ) {
                    // An exited task cannot supply its own idle
                    // stack. Keep on_cpu set until a real restore returns
                    // to this CPU's permanently parked no-process frame.
                    assert!(old.on_cpu.load(Ordering::Acquire));
                    sched_policy::disarm_task_exec_on_switch_out(&mut old, local_cpu);
                    let bootstrap = bootstrap_context()
                        .target()
                        .expect("terminal idle handoff lacks a saved kernel context");
                    let old_pid = old.pid;
                    let old_generation = old.generation;
                    let old_space = old.active_switch_memory_spaces().0;
                    let old_spec_ib =
                        (old.spec_ctrl_flags.load(Ordering::Acquire) & process::SPEC_FLAG_IB) != 0;
                    let old_ctx_ptr = prev_context_shadow().buf.get().cast::<ArchContext>();
                    current_cpu().clear_fpu_owner_if(old_pid);
                    let _ = Self::park_locked_task_in_queue(
                        &mut queue,
                        local_cpu,
                        old_pid,
                        Some(old.sched_queue_bucket()),
                        TaskLaneClassification::Blocked,
                        PreParkEpochs::sample(local_cpu),
                    );
                    drop(old);
                    let mut security_switch_flags = if old_space != 0 {
                        SWITCH_FLAG_ADDR_SPACE_CHANGED | SWITCH_FLAG_CROSS_DOMAIN
                    } else {
                        0
                    };
                    if old_spec_ib {
                        security_switch_flags |= SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB;
                    }
                    return FallbackOutcome::Switch {
                        prepared: PreparedSwitch {
                            old_pid,
                            old_generation,
                            old_space,
                            old_ctx_ptr,
                            next_space: 0,
                            next_user_space: 0,
                            next_single_mm: false,
                            next_membarrier_global: false,
                            next_membarrier_reg_epoch: 0,
                            next_ctx_ptr: bootstrap.context,
                            next_kstack_top: bootstrap.kernel_stack_top,
                            next_cs: bootstrap.cs,
                            next_fs_base: bootstrap.fs_base,
                            next_gs_base: bootstrap.gs_base,
                            next_debug_regs: None,
                            next_wd_handle: None,
                            next_kcov_token: 0,
                            next_ptrace_first_stop: false,
                            security_switch_flags,
                        },
                        old_pid,
                        set_need_resched: !selection.complete_cycle
                            || candidate_deferred
                            || candidate_rejected
                            || old_needs_drain,
                    };
                }
                let old_runnable = matches!(old.state, ProcessState::Running | ProcessState::Ready);
                let old_on_cpu = old.on_cpu.load(Ordering::Acquire);
                let now_tick = kernel_core::get_ticks();
                let now_ns = now_tick.saturating_mul(TICK_NS);
                let rt_now_ns =
                    sched_policy::rt_clock_now_ns(kernel_core::time::monotonic_ns(), now_ns);
                let old_class = dispatch_class(&old, local_cpu, rt_now_ns);
                let old_still_quota_deferred = old_quota_deferred
                    && !old.is_cgroup_throttle_exempt()
                    && old.cgroup_id == old_quota_deferred_cgid
                    && old.cpu_quota_debt_ns > 0;
                let mut old_affinity_contended = false;
                // A remote stop is mandatory even when this CPU has no
                // successor. Recheck under the lock in case SIGCONT raced
                // selection. Preserve an underlying blocking wait.
                let old_stopped = old.is_sched_stopped();
                if old_on_cpu && (old_runnable || old_stopped) {
                    let need_affinity_idle = match try_effective_allowed_cpus_state_inner(&old) {
                        EffectiveMaskLookup::Contended => {
                            old_affinity_contended = true;
                            current_cpu().set_need_resched();
                            false
                        }
                        EffectiveMaskLookup::Empty => false,
                        EffectiveMaskLookup::Allowed(effective_mask) => {
                            kernel_core::wait_kick::should_handoff_disallowed_task_to_idle(
                                true,
                                false,
                                true,
                                local_cpu,
                                effective_mask,
                                Self::ready_online_cpu_mask(),
                            )
                        }
                    };
                    if old.sched_policy == sched_policy::SCHED_DEADLINE
                        && old.dl.throttled
                        && now_ns >= old.dl.replenish_ns
                    {
                        let (dl_rt, dl_dl) = (old.sched_runtime, old.sched_deadline);
                        old.dl.replenish(now_ns, dl_rt, dl_dl);
                    }
                    let old_dl_throttled = old.sched_policy == sched_policy::SCHED_DEADLINE
                        && old.dl.is_throttled_at(now_ns);
                    if old_dl_throttled {
                        // Re-publish after selection so a complete scan that
                        // skipped `old_pid` cannot clear overflow prematurely.
                        process::note_dl_replenish_ns(local_cpu, old.dl.replenish_ns);
                    }
                    let old_rt_throttled = old_class.is_none();
                    let old_cgroup_elig = if old.is_cgroup_throttle_exempt() {
                        cgroup::CpuQuotaEligibility::Eligible
                    } else {
                        cgroup::check_cpu_quota_eligibility_for_cpu(
                            old.cgroup_id,
                            now_ns,
                            Some(local_cpu),
                        )
                    };
                    let old_cgroup_contended =
                        matches!(old_cgroup_elig, cgroup::CpuQuotaEligibility::Contended);
                    if old_cgroup_contended {
                        cgroup::note_throttle_expiry_on_cpu(
                            local_cpu,
                            now_ns.saturating_add(TICK_NS),
                        );
                    }
                    let old_cgroup_throttled = old_still_quota_deferred
                        || !matches!(old_cgroup_elig, cgroup::CpuQuotaEligibility::Eligible);
                    if old_stopped
                        || need_affinity_idle
                        || disallowed_drain_handoff
                        || old_dl_throttled
                        || old_rt_throttled
                        || old_cgroup_throttled
                    {
                        if let Some(bootstrap) = bootstrap_context().target() {
                            let old_pid = old.pid;
                            let old_generation = old.generation;
                            let old_space = old.active_switch_memory_spaces().0;
                            let old_spec_ib = (old.spec_ctrl_flags.load(Ordering::Acquire)
                                & process::SPEC_FLAG_IB)
                                != 0;
                            let (fp, owner) = kernel_core::syscall::current_syscall_frame_binding();
                            if kernel_core::syscall::is_valid_frame_binding(fp, owner, old_pid) {
                                old.saved_frame_ptr = fp;
                                old.saved_frame_owner = owner;
                            }
                            Self::save_outgoing_tls_and_fpu(old_pid, &mut old);
                            if old.rseq_addr != 0 {
                                old.rseq_preempt_seq = old.rseq_preempt_seq.wrapping_add(1);
                            }
                            sched_policy::disarm_task_exec_on_switch_out(&mut old, local_cpu);
                            if old_stopped {
                                // As on a switch to a peer, a stop rejoins
                                // the RT tail or saves Fair/Idle lag. With
                                // no eligible peers the lag is zero.
                                match old_class {
                                    Some(SchedClass::Fair | SchedClass::Idle) => {
                                        let avg = old.eevdf.vruntime;
                                        let reason = sched_policy::DequeueReason::Stop;
                                        old.eevdf.save_lag_for_reason(avg, reason);
                                        if old.exec_ext().has_unresolved_weight_work() {
                                            sched_policy::record_deferred_dequeue_lag_locked(
                                                &mut old, avg, 0, reason,
                                            );
                                        }
                                    }
                                    Some(SchedClass::Deadline) => {}
                                    Some(SchedClass::RealTime) | None => {
                                        old.eevdf.rt_enqueue_seq = 0
                                    }
                                }
                            }
                            if old_runnable {
                                old.enter_ready_at(now_tick);
                            }
                            if old_stopped
                                || (!need_affinity_idle
                                    && !disallowed_drain_handoff
                                    && (old_dl_throttled
                                        || old_rt_throttled
                                        || old_cgroup_throttled))
                            {
                                let pre_epochs = PreParkEpochs::sample(local_cpu);
                                let park_mono = kernel_core::time::monotonic_ns();
                                let park_rt = sched_policy::rt_clock_now_ns(park_mono, now_ns);
                                if let Some(cls) = Self::classify_task_lane_locked(
                                    &old, local_cpu, now_tick, now_ns, park_mono, park_rt, false,
                                    true,
                                ) {
                                    let _ = Self::park_locked_task_in_queue(
                                        &mut queue,
                                        local_cpu,
                                        old_pid,
                                        Some(old.sched_queue_bucket()),
                                        cls,
                                        pre_epochs,
                                    );
                                }
                            } else if queue.runnable_len() > SELECT_VISIT_BUDGET
                                && disallowed_drain_handoff
                                && !need_affinity_idle
                                && !old_dl_throttled
                                && !old_rt_throttled
                                && !old_cgroup_throttled
                            {
                                steal_hint::hint().repush_wake_hint(local_cpu, old_pid);
                            }
                            let old_ctx_ptr = prev_context_shadow().buf.get().cast::<ArchContext>();
                            drop(old);
                            let mut security_switch_flags = if old_space != 0 {
                                SWITCH_FLAG_ADDR_SPACE_CHANGED | SWITCH_FLAG_CROSS_DOMAIN
                            } else {
                                0
                            };
                            if old_spec_ib {
                                security_switch_flags |= SWITCH_FLAG_PREV_OR_NEXT_SPEC_IB;
                            }
                            return FallbackOutcome::Switch {
                                prepared: PreparedSwitch {
                                    old_pid,
                                    old_generation,
                                    old_space,
                                    old_ctx_ptr,
                                    next_space: 0,
                                    next_user_space: 0,
                                    next_single_mm: false,
                                    next_membarrier_global: false,
                                    next_membarrier_reg_epoch: 0,
                                    next_ctx_ptr: bootstrap.context,
                                    next_kstack_top: bootstrap.kernel_stack_top,
                                    next_cs: bootstrap.cs,
                                    next_fs_base: bootstrap.fs_base,
                                    next_gs_base: bootstrap.gs_base,
                                    next_debug_regs: None,
                                    next_wd_handle: None,
                                    next_kcov_token: 0,
                                    next_ptrace_first_stop: false,
                                    security_switch_flags,
                                },
                                old_pid,
                                set_need_resched: !selection.complete_cycle
                                    || candidate_deferred
                                    || candidate_rejected
                                    || disallowed_drain_handoff
                                    || old_still_quota_deferred
                                    || old_cgroup_contended,
                            };
                        }
                        // No valid parked frame yet. Never acknowledge a
                        // mandatory stop by returning to Ring 3.
                        if old_stopped {
                            return FallbackOutcome::Contended {
                                mandatory_retry: true,
                            };
                        }
                    }
                }
                if old_on_cpu {
                    if old_runnable && !old.is_sched_stopped() && !old.is_sleep_armed() {
                        if old.state == ProcessState::Ready {
                            old.enter_running_at(kernel_core::get_ticks());
                        } else if !old.eevdf.is_exec_active() {
                            sched_policy::arm_task_exec(
                                &mut old,
                                local_cpu,
                                settle_mono_ns,
                                settle_rt_ns,
                            );
                        }
                        process::set_current_cpu_exec_parked(local_cpu, false);
                    } else if !old.eevdf.is_exec_active() && !old.eevdf.is_exec_parked() {
                        // Task is still physically executing on-CPU (e.g.
                        // adaptive poll or wait/stop prologue before HLT).
                        // Only physical HLT sites transition to `Parked`.
                        sched_policy::arm_task_exec(
                            &mut old,
                            local_cpu,
                            settle_mono_ns,
                            settle_rt_ns,
                        );
                        process::set_current_cpu_exec_parked(local_cpu, false);
                    }
                }
                if old_class == Some(SchedClass::RealTime)
                    && old.eevdf.rt_enqueue_seq == 0
                    && local_cpu < max_cpus()
                {
                    let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                    old.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                } else if selection.complete_cycle
                    && !selection.transient_reject
                    && !force_idle_for_drain
                    && !candidate_rejected
                    && local_cpu < max_cpus()
                {
                    // Confirmed sole runnable task on this CPU (even when
                    // `queue.len() > SELECT_VISIT_BUDGET` due to sleeping
                    // residents): keep the virtual clock synchronized.
                    let rq = unsafe { &mut *EEVDF_RQ_STATE[local_cpu].0.get() };
                    match old_class.unwrap_or(SchedClass::RealTime) {
                        SchedClass::Fair => {
                            rq.advance_clock_for_running(old.eevdf.vruntime);
                            advance_avg_vruntime_atomic(local_cpu, rq.avg_vruntime);
                        }
                        SchedClass::Idle => {
                            rq.advance_idle_clock_for_running(old.eevdf.vruntime);
                            advance_idle_avg_vruntime_atomic(local_cpu, rq.idle_avg_vruntime);
                        }
                        SchedClass::Deadline | SchedClass::RealTime => {}
                    }
                }
                if old_affinity_contended {
                    FallbackOutcome::Contended {
                        mandatory_retry: false,
                    }
                } else {
                    // Clear while still holding `old`'s PCB guard so a remote
                    // SIGSTOP cannot arm a fresh obligation after unlock and
                    // have it wiped out here.
                    kernel_core::scheduler_hook::clear_mandatory_desched_retry();
                    FallbackOutcome::Continue
                }
            });
            match fallback {
                Some(Some(FallbackOutcome::Switch {
                    prepared,
                    old_pid,
                    set_need_resched,
                })) => {
                    drop(queue);
                    *current_guard = None;
                    CURRENT_GENERATION[local_cpu].store(0, Ordering::Release);
                    drop(current_guard);
                    mm::heap_admission::set_current_owner(None);
                    process::set_current_pid(None);
                    kernel_core::syscall::publish_syscall_frame_binding(0, 0);
                    process::note_context_switch(local_cpu);
                    emit_sched_switch_tracepoint(old_pid, 0);
                    if set_need_resched {
                        current_cpu().set_need_resched();
                    }
                    record_sched_stat_switch(local_cpu);
                    process::set_current_cpu_exec_parked(local_cpu, false);
                    kernel_core::scheduler_hook::clear_mandatory_desched_retry();
                    return PrepareSwitchOutcome::Switch(prepared);
                }
                Some(Some(FallbackOutcome::Contended { mandatory_retry })) => {
                    LOCAL_NO_PEER_SEEN_SEQ[local_cpu]
                        .0
                        .store(0, Ordering::Release);
                    if mandatory_retry {
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    } else {
                        current_cpu().set_need_resched();
                    }
                    return PrepareSwitchOutcome::Contended;
                }
                None => {
                    LOCAL_NO_PEER_SEEN_SEQ[local_cpu]
                        .0
                        .store(0, Ordering::Release);
                    if old_must_desched || force_idle_for_drain {
                        kernel_core::scheduler_hook::mark_mandatory_desched_retry();
                    } else {
                        current_cpu().set_need_resched();
                    }
                    return PrepareSwitchOutcome::Contended;
                }
                Some(None) => {
                    kernel_core::scheduler_hook::clear_mandatory_desched_retry();
                }
                Some(Some(FallbackOutcome::Continue)) => {}
            }
        } else {
            kernel_core::scheduler_hook::clear_mandatory_desched_retry();
        }
        if old_pid.is_some()
            && !force_idle_for_drain
            && !old_quota_deferred
            && !candidate_rejected
            && selection.complete_cycle
            && !selection.transient_reject
            && selection.visited >= queue.runnable_len()
        {
            LOCAL_NO_PEER_SEEN_SEQ[local_cpu]
                .0
                .store(local_wake_seq.wrapping_add(1), Ordering::Release);
        } else {
            LOCAL_NO_PEER_SEEN_SEQ[local_cpu]
                .0
                .store(0, Ordering::Release);
        }
        if !selection.complete_cycle || candidate_rejected {
            current_cpu().set_need_resched();
        }
        PrepareSwitchOutcome::VerifiedContinue
    }

    /// Complete a switch prepared by `prepare_switch`; no PCB/cpuset/table
    /// lock is acquired on this path.
    fn execute_switch(prepared: PreparedSwitch) {
        let local_cpu = current_cpu_id();
        if local_cpu < max_cpus() {
            LOCAL_NO_PEER_SEEN_SEQ[local_cpu]
                .0
                .store(0, Ordering::Release);
        }
        let effective_kstack_top = if prepared.next_kstack_top != 0 {
            prepared.next_kstack_top
        } else {
            default_kernel_stack_top()
        };
        unsafe {
            set_kernel_stack(effective_kstack_top);
        }

        increment_counter(TraceCounter::ContextSwitches, 1);
        let now_mono_ms = kernel_core::time::monotonic_ns() / 1_000_000;
        cpu_heartbeat(local_cpu, now_mono_ms);
        if let Some(ref handle) = prepared.next_wd_handle {
            let _ = try_heartbeat(handle, now_mono_ms);
        }

        process::activate_memory_space_with_membarrier(
            prepared.next_space,
            Some(prepared.next_user_space),
            prepared.next_single_mm,
            Some((
                prepared.next_membarrier_global,
                prepared.next_membarrier_reg_epoch,
            )),
        );
        // KSA SMP TLS: stage_pending_tls_bases atomically updates both staged
        // pending_* and live IA32_FS_BASE/IA32_KERNEL_GS_BASE MSRs (skipping
        // redundant wrmsr writes when the incoming task's bases already match).
        stage_pending_tls_bases(prepared.next_fs_base, prepared.next_gs_base);
        stage_next_debug_regs(prepared.next_debug_regs);
        stage_prev_on_cpu(prepared.old_pid as u64, prepared.old_generation);
        let switch_hook = SECURITY_SWITCH_HOOK
            .get()
            .copied()
            .expect("scheduler security switch hook not registered");
        switch_hook(prepared.security_switch_flags);

        let next_is_user = (prepared.next_cs & 0x3) == 0x3;
        if next_is_user {
            let tail = if prepared.next_kstack_top != 0 {
                if prepared.next_ptrace_first_stop {
                    Some(
                        finish_pending_prev_and_ptrace_first_stop
                            as extern "C" fn(*const ArchContext) -> *const ArchContext,
                    )
                } else {
                    Some(
                        finish_pending_prev_after_user_switch
                            as extern "C" fn(*const ArchContext) -> *const ArchContext,
                    )
                }
            } else {
                None
            };
            unsafe {
                process::publish_current_kcov_token(prepared.next_kcov_token);
                switch_to_user(
                    prepared.old_ctx_ptr,
                    prepared.next_ctx_ptr,
                    prepared.next_kstack_top,
                    tail,
                );
            }
        } else {
            unsafe {
                assert_kernel_context(prepared.next_ctx_ptr);
                process::publish_current_kcov_token(prepared.next_kcov_token);
                switch_context(prepared.old_ctx_ptr, prepared.next_ctx_ptr);
            }
        }
    }

    /// 主动让出CPU
    ///
    /// Uses current CPU's ready queue.
    ///
    /// 返回值：如果发生进程切换，返回 (新进程PID, 新进程地址空间)
    pub fn yield_cpu() -> Option<(Pid, usize)> {
        Self::reschedule_now(true, kernel_core::ReschedOrigin::Process);
        None
    }

    /// 获取进程数量
    ///
    /// Sums across all per-CPU queues.
    pub fn process_count() -> Result<usize, SchedulerSnapshotError> {
        if !interrupts::are_enabled() {
            return Err(SchedulerSnapshotError::InterruptsDisabled);
        }

        let mut guards = core::array::from_fn::<_, { cpu_local::max_cpus() }, _>(|_| None);
        for cpu_id in Self::online_cpu_ids() {
            let queue = Self::ready_queue_for_cpu(cpu_id)
                .ok_or(SchedulerSnapshotError::QueueUnavailable)?;
            let Some(guard) = queue.try_lock() else {
                return Err(SchedulerSnapshotError::Contended);
            };
            guards[cpu_id] = Some(guard);
        }

        let mut total = 0usize;
        for guard in guards.iter().flatten() {
            total = total
                .checked_add(Self::queue_len(guard))
                .ok_or(SchedulerSnapshotError::Overflow)?;
        }
        Ok(total)
    }

    /// 打印调度统计信息
    pub fn print_stats() {
        snapshot_sched_stats().print();
    }

    /// 在安全上下文中执行完整上下文切换（含 CR3）
    ///
    /// # Arguments
    /// * `force` - true 无视 need_resched 立即尝试切换（用于 sys_yield）
    ///           - false 只有 need_resched 置位时才切换（用于系统调用返回点）
    ///
    /// 此函数是调度器的核心入口点，负责：
    /// 1. 检查是否需要调度
    /// 2. 选择下一个进程
    /// 3. 保存旧进程上下文（在旧地址空间中）
    /// 4. 切换地址空间（CR3）
    /// 5. 根据目标进程特权级选择切换方式：
    ///    - Ring 0：使用 switch_context 直接切换
    ///    - Ring 3：使用 save_context + enter_usermode (IRETQ)
    ///
    /// # R67-4 FIX: Per-CPU State
    ///
    /// Uses per-CPU need_resched and CURRENT_PROCESS to avoid cross-CPU races.
    ///
    /// # R69-3 FIX: Preemptibility Check
    ///
    /// Checks if preemption is allowed (irq_count and preempt_count must be zero).
    /// If not preemptible, defers the reschedule by setting need_resched flag.
    ///
    #[inline]
    fn local_no_peer_verified(local_cpu: usize) -> bool {
        if local_cpu >= max_cpus() {
            return false;
        }
        let seen = LOCAL_NO_PEER_SEEN_SEQ[local_cpu].0.load(Ordering::Acquire);
        seen != 0 && seen == steal_hint::hint().wake_seq(local_cpu).wrapping_add(1)
    }

    /// Lock-free check for fast-leaf `sched_yield(2)`: returns `true` iff this
    /// CPU is running a task with no other local runnable peer and no pending
    /// scheduler bookkeeping that requires entering `reschedule_now`.
    #[inline]
    pub fn can_fast_voluntary_yield_noop(local_cpu: usize) -> bool {
        interrupts::are_enabled()
            && !Self::cpu_is_idle(local_cpu)
            && !steal_hint::hint().has_pending_unpark(local_cpu)
            && (Self::published_queue_len(local_cpu) <= 1
                || Self::local_no_peer_verified(local_cpu))
            && !BALANCE_DUE.load(Ordering::Relaxed)
            && PENDING_PREV_ON_CPU.with(|s| s.pid.load(Ordering::Acquire) == 0)
            && !PENDING_AFFINITY_MIGRATE.with(|slot| slot.pending.load(Ordering::Acquire))
            && !kernel_core::wait_kick::has_pending_wake_kicks(local_cpu)
            && sched_policy::dl_total_bw_units() == 0
    }

    /// **警告**: 此函数可能不会返回（如果发生上下文切换）
    pub fn reschedule_now(force: bool, origin: kernel_core::ReschedOrigin) {
        let is_voluntary_yield = origin == kernel_core::ReschedOrigin::VoluntaryYield;
        // Allocating load distribution stays in IF-on process
        // context. The actual claim/save transaction below is shared with IRQ
        // return and is entirely try-only once IF is cleared.
        if matches!(
            origin,
            kernel_core::ReschedOrigin::Process | kernel_core::ReschedOrigin::VoluntaryYield
        ) && interrupts::are_enabled()
        {
            // Push any outgoing disallowed task whose on_cpu gate cleared on an
            // earlier IRQ-return or switch_to_user boundary before checking local
            // queues or stealing.
            Self::drain_pending_affinity_migrate();
            // C3 repair 3 (#90) + wakeup preemption: dispatch targeted wakeup
            // preemption or halted kicks before a blocking wait or exit switches away.
            kernel_core::flush_wake_kicks_or_preempt();
            #[cfg(feature = "stall_dump")]
            stall_dump_if_silent();
            if BALANCE_DUE.load(Ordering::Relaxed) && BALANCE_DUE.swap(false, Ordering::Relaxed) {
                Self::balance_queues();
            }
            let local_cpu = current_cpu_id();
            // Refresh CPU watchdog only when the CPU is genuinely preemptible
            // (a non-preemptible kernel loop repeatedly calling reschedule must
            // NOT conceal a soft lockup, while a sole runnable preemptible task
            // calling `yield_cpu()` makes legitimate progress).
            if current_cpu().preemptible() {
                cpu_heartbeat(local_cpu, kernel_core::time::monotonic_ns() / 1_000_000);
            }
            let need_resched = current_cpu().need_resched.load(Ordering::Acquire);
            let cpu_is_idle = Self::cpu_is_idle(local_cpu);
            if is_voluntary_yield {
                let old_needs_drain = process::current_pid()
                    .map(|pid| {
                        process::is_pending_irq_kill(pid) || process::is_thread_autoreap_marked(pid)
                    })
                    .unwrap_or(false);
                let has_pending_prev =
                    PENDING_PREV_ON_CPU.with(|s| s.pid.load(Ordering::Acquire) != 0);
                let has_active_dl = sched_policy::dl_total_bw_units() != 0;
                let effective_qlen = if steal_hint::hint().has_pending_unpark(local_cpu) {
                    Self::published_queue_len(local_cpu).max(2)
                } else if Self::local_no_peer_verified(local_cpu) {
                    1
                } else {
                    Self::published_queue_len(local_cpu)
                };
                if kernel_core::wait_kick::can_short_circuit_voluntary_yield(
                    cpu_is_idle,
                    need_resched,
                    effective_qlen,
                    old_needs_drain || has_pending_prev || has_active_dl,
                ) {
                    return;
                }
            }
            if kernel_core::wait_kick::should_try_steal_on_process_resched_with_yield(
                cpu_is_idle,
                force,
                need_resched,
                is_voluntary_yield,
            ) {
                let current_pid = Self::get_current();
                let _ = Self::try_steal_to_local_queue(current_pid);
            }
        }

        // Fast path: when no reschedule is forced or pending and this CPU has
        // neither deferred tick debt nor a staged outgoing task, avoid disabling
        // interrupts (`cli`/`sti`) and the unconditional SeqCst `swap` in
        // `clear_need_resched()` on the dominant syscall-return path.
        if !force
            && !current_cpu().need_resched.load(Ordering::Acquire)
            && !kernel_core::scheduler_hook::is_mandatory_desched_pending()
            && !TICK_DEBT_PENDING[current_cpu_id()].load(Ordering::Acquire)
            && PENDING_PREV_ON_CPU.with(|s| s.pid.load(Ordering::Acquire) == 0)
        {
            return;
        }

        // P1-A D1-ARC-ENTRY-STATE: enforce exact-slot kernel GS before entering
        // the IRQ-disabled scheduler switch path.
        kernel_core::scheduler_hook::assert_kernel_entry_state();

        let entry_if_enabled = interrupts::are_enabled();
        let attempt_origin = origin;
        let mut attempt_force = force;
        let mut dl_yield_applied = false;
        loop {
            let mut attempt_result =
                kernel_core::scheduler_hook::ReschedAttemptResult::VerifiedContinue;
            let mut attempt_preemptible = true;
            interrupts::without_interrupts(|| {
                let debt = drain_tick_debt_before_switch();
                dl_yield_applied |= debt.dl_exhausted;
                if !debt.ready || !finish_pending_prev() {
                    current_cpu().set_need_resched();
                    attempt_result = kernel_core::scheduler_hook::ReschedAttemptResult::Contended;
                    return;
                }
                let mandatory = kernel_core::scheduler_hook::is_mandatory_desched_pending();
                if !attempt_force && !mandatory && !current_cpu().clear_need_resched() {
                    attempt_result =
                        kernel_core::scheduler_hook::ReschedAttemptResult::VerifiedContinue;
                    return;
                }
                if !current_cpu().preemptible() {
                    current_cpu().set_need_resched();
                    attempt_preemptible = false;
                    attempt_result = kernel_core::scheduler_hook::ReschedAttemptResult::Contended;
                    return;
                }
                current_cpu().need_resched.store(false, Ordering::SeqCst);
                // Capture the outgoing task's live syscall-frame binding BEFORE
                // `prepare_switch` / `switch_context` zeroes this CPU's `frame_ptr`.
                // Kept on this task's private kernel stack so a syscall that yields
                // or is preempted (e.g. `clone`/`clone3`/`fork` waiting on
                // `ForkMmReservation`) restores its own valid binding on resume,
                // even after migrating to another CPU.
                let (departing_fp, departing_owner) =
                    kernel_core::syscall::current_syscall_frame_binding();
                match Self::prepare_switch_with_dl_yield_state(
                    attempt_origin,
                    debt.dl_exhausted,
                    &mut dl_yield_applied,
                ) {
                    PrepareSwitchOutcome::Switch(prepared) => {
                        // F6: these locals live on the outgoing task's own stack,
                        // so after execute_switch returns they name the task that was
                        // just resumed here, whichever CPU resumed it.
                        let sentinel =
                            SwitchSentinel::departing(prepared.old_pid, prepared.old_generation);
                        Self::execute_switch(prepared);
                        sentinel.verify_resumed();
                        restore_resumed_syscall_frame_binding(
                            sentinel.pid,
                            departing_fp,
                            departing_owner,
                        );
                        // This line runs on the restored task/bootstrap stack, after
                        // the outgoing save has completed. It is now safe to release
                        // the previous task's on_cpu gate and finish its reaper wake.
                        if !finish_pending_prev() {
                            current_cpu().set_need_resched();
                        }
                        attempt_result =
                            kernel_core::scheduler_hook::ReschedAttemptResult::Switched;
                    }
                    PrepareSwitchOutcome::VerifiedContinue => {
                        attempt_result =
                            kernel_core::scheduler_hook::ReschedAttemptResult::VerifiedContinue;
                    }
                    PrepareSwitchOutcome::Contended => {
                        attempt_result =
                            kernel_core::scheduler_hook::ReschedAttemptResult::Contended;
                    }
                }
            });
            match kernel_core::scheduler_hook::mandatory_desched_next_action(
                kernel_core::scheduler_hook::is_mandatory_desched_pending(),
                attempt_result,
                attempt_preemptible,
                entry_if_enabled,
            ) {
                kernel_core::scheduler_hook::MandatoryDeschedNext::Done
                | kernel_core::scheduler_hook::MandatoryDeschedNext::ReturnForIrqBoundaryRetry => {
                    break;
                }
                kernel_core::scheduler_hook::MandatoryDeschedNext::RetryInProcessCtx => {
                    // Process context (IF=1 outside `without_interrupts`): all
                    // scheduler locks are released and IRQs are unmasked so
                    // remote PCB lock holders / TLB shootdowns complete without
                    // deadlocking. Preserve `VoluntaryYield` across priority
                    // retries while `dl_yield_applied` prevents duplicate CBS
                    // period surrender.
                    attempt_force = true;
                    core::hint::spin_loop();
                }
            }
        }

        if matches!(
            origin,
            kernel_core::ReschedOrigin::Process | kernel_core::ReschedOrigin::VoluntaryYield
        ) && interrupts::are_enabled()
        {
            Self::drain_pending_affinity_migrate();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerSnapshotError {
    InterruptsDisabled,
    QueueUnavailable,
    Contended,
    Overflow,
}

/// executable probes for the bounded rotating selector.
pub fn run_bounded_selector_self_test() {
    #[derive(Clone, Copy)]
    struct ProbeEntry {
        runnable: bool,
        contended: bool,
        allowed_cpus: u64,
    }
    type ProbeQueues = PriorityQueues<ProbeEntry>;

    const BLOCKED: ProbeEntry = ProbeEntry {
        runnable: false,
        contended: false,
        allowed_cpus: 0,
    };
    const READY: ProbeEntry = ProbeEntry {
        runnable: true,
        contended: false,
        allowed_cpus: 0,
    };

    fn insert(queue: &mut ProbeQueues, pid: Pid, entry: ProbeEntry) {
        insert_at(queue, 120, pid, entry);
    }

    fn insert_at(queue: &mut ProbeQueues, priority: Priority, pid: Pid, entry: ProbeEntry) {
        queue
            .bucket_mut(priority)
            .try_insert(pid, entry)
            .expect("bounded-selector probe insert");
    }

    fn scan(
        queue: &ProbeQueues,
        target_cpu: usize,
        skip_pid: Option<Pid>,
        cursor: &mut SelectionCursorState,
        epoch: u64,
        budget: usize,
    ) -> (Option<Pid>, usize, bool) {
        let mut best: Option<(Priority, Pid)> = None;
        let (visited, complete) =
            Scheduler::scan_queue_window(queue, cursor, epoch, budget, |key, entry| {
                if Some(key.1) == skip_pid
                    || entry.contended
                    || !entry.runnable
                    || !Scheduler::cpu_allowed(target_cpu, entry.allowed_cpus)
                {
                    return;
                }
                if best.map(|current| key < current).unwrap_or(true) {
                    best = Some(key);
                }
            });
        if best.is_some() {
            cursor.cycle_start = None;
        }
        (best.map(|key| key.1), visited, complete)
    }

    // A runnable tail beyond two bounded windows must eventually be observed.
    {
        let mut queue = ProbeQueues::new();
        let blocked_count = SELECT_VISIT_BUDGET * 2 + 2;
        for offset in 0..blocked_count {
            insert(&mut queue, 0x178_3300usize + offset, BLOCKED);
        }
        let tail_pid = 0x178_3300usize + blocked_count;
        insert(&mut queue, tail_pid, READY);
        let mut cursor = SelectionCursorState::new();
        let mut found = false;
        for _ in 0..4 {
            let (candidate, visited, _) =
                scan(&queue, 0, None, &mut cursor, 0, SELECT_VISIT_BUDGET);
            assert!(visited <= SELECT_VISIT_BUDGET);
            if candidate == Some(tail_pid) {
                found = true;
                break;
            }
        }
        assert!(found, "rotating cursor must reach a runnable tail entry");
    }

    // Exact-budget and two-window empty queues must prove a complete cycle.
    {
        let mut queue = ProbeQueues::new();
        for offset in 0..SELECT_VISIT_BUDGET {
            insert(&mut queue, 0x178_3380usize + offset, BLOCKED);
        }
        let mut cursor = SelectionCursorState::new();
        let (candidate, visited, complete) =
            scan(&queue, 0, None, &mut cursor, 0, SELECT_VISIT_BUDGET);
        assert!(candidate.is_none());
        assert_eq!(visited, SELECT_VISIT_BUDGET);
        assert!(complete, "exact-budget queue completes one cycle");
    }
    {
        let mut queue = ProbeQueues::new();
        for offset in 0..(SELECT_VISIT_BUDGET * 2) {
            insert(&mut queue, 0x178_33a0usize + offset, BLOCKED);
        }
        let mut cursor = SelectionCursorState::new();
        assert!(!scan(&queue, 0, None, &mut cursor, 0, SELECT_VISIT_BUDGET).2);
        assert!(scan(&queue, 0, None, &mut cursor, 0, SELECT_VISIT_BUDGET).2);
    }

    // Mutation invalidates the old anchor, including a new key in the already
    // visited range. The persistent cursor reaches it after wrapping.
    {
        let mut queue = ProbeQueues::new();
        for offset in 0..(SELECT_VISIT_BUDGET * 2) {
            insert(&mut queue, 0x178_33c0usize + offset * 2, BLOCKED);
        }
        let mut cursor = SelectionCursorState::new();
        assert!(!scan(&queue, 0, None, &mut cursor, 0, SELECT_VISIT_BUDGET).2);
        let inserted_pid = 0x178_33c1usize;
        insert(&mut queue, inserted_pid, READY);
        assert!(!scan(&queue, 0, None, &mut cursor, 1, SELECT_VISIT_BUDGET).2);
        assert_eq!(
            scan(&queue, 0, None, &mut cursor, 1, SELECT_VISIT_BUDGET).0,
            Some(inserted_pid)
        );
    }

    // Current-only, contention, affinity, and independent owner/thief cursors.
    {
        let pid = 0x178_33f0usize;
        let mut queue = ProbeQueues::new();
        insert(&mut queue, pid, READY);
        let mut cursor = SelectionCursorState::new();
        let result = scan(&queue, 0, Some(pid), &mut cursor, 0, SELECT_VISIT_BUDGET);
        assert!(result.0.is_none() && result.2);
    }
    {
        let owner_pid = 0x178_33f8usize;
        let mut queue = ProbeQueues::new();
        insert(
            &mut queue,
            owner_pid,
            ProbeEntry {
                allowed_cpus: 1,
                ..READY
            },
        );
        for offset in 1..(SELECT_VISIT_BUDGET * 2) {
            insert(&mut queue, owner_pid + offset, BLOCKED);
        }
        let mut thief_cursor = SelectionCursorState::new();
        assert!(
            scan(&queue, 1, None, &mut thief_cursor, 0, SELECT_VISIT_BUDGET,)
                .0
                .is_none()
        );
        let mut owner_cursor = SelectionCursorState::new();
        assert_eq!(
            scan(&queue, 0, None, &mut owner_cursor, 0, SELECT_VISIT_BUDGET,).0,
            Some(owner_pid)
        );
    }
    {
        let held_pid = 0x178_3400usize;
        let ready_pid = held_pid + 1;
        let mut queue = ProbeQueues::new();
        insert(
            &mut queue,
            held_pid,
            ProbeEntry {
                contended: true,
                ..READY
            },
        );
        insert(&mut queue, ready_pid, READY);
        let mut cursor = SelectionCursorState::new();
        let result = scan(&queue, 0, None, &mut cursor, 0, 2);
        assert_eq!((result.0, result.1), (Some(ready_pid), 2));
    }
    {
        let pid = 0x178_3500usize;
        let mut queue = ProbeQueues::new();
        insert(
            &mut queue,
            pid,
            ProbeEntry {
                allowed_cpus: 1,
                ..READY
            },
        );
        let mut cursor = SelectionCursorState::new();
        assert!(scan(&queue, 1, None, &mut cursor, 0, 1).0.is_none());
        cursor.after = Some((u8::MAX, usize::MAX));
        cursor.cycle_start = None;
        assert_eq!(scan(&queue, 0, None, &mut cursor, 0, 1).0, Some(pid));
    }
    {
        let mut queue = ProbeQueues::new();
        insert_at(&mut queue, 0, 0x180_4600, READY);
        insert_at(&mut queue, 120, 0x180_4601, BLOCKED);
        insert_at(&mut queue, u8::MAX, 0x180_4602, READY);
        let mut cursor = SelectionCursorState::new();
        assert_eq!(scan(&queue, 0, None, &mut cursor, 0, 1).0, Some(0x180_4600));
        assert_eq!(scan(&queue, 0, None, &mut cursor, 0, 2).0, Some(0x180_4602));
        assert!(scan(&queue, 0, None, &mut cursor, 0, 3).2);
    }

    // A contended terminal handoff can retry while timer IRQs wake its boot-CR3
    // loop. Such wakes must never make the Zombie eligible for tick mutation.
    // Issue #391: while still `Running` + `on_cpu = true`, also verify that an
    // armed `sleep_until_tick` or `sleep_until_ns` deadline excludes the task
    // from tick billing (reusing the same fixture PCB so `CoreProcess` boot
    // admission stays unchanged).
    let mut exiting = Process::new(
        0x178_3700,
        1,
        alloc::string::String::from("rf178-33-sync-exit"),
        139,
    );
    exiting.enter_running_at(0);
    exiting.on_cpu.store(true, Ordering::Release);
    assert!(Scheduler::current_task_may_consume_tick(&exiting));
    exiting.sleep_until_tick.store(100, Ordering::Release);
    assert!(!Scheduler::current_task_may_consume_tick(&exiting));
    exiting.sleep_until_tick.store(0, Ordering::Release);
    assert!(Scheduler::current_task_may_consume_tick(&exiting));
    exiting.sleep_until_ns.store(50_000_000, Ordering::Release);
    assert!(!Scheduler::current_task_may_consume_tick(&exiting));
    exiting.sleep_until_ns.store(0, Ordering::Release);
    assert!(Scheduler::current_task_may_consume_tick(&exiting));

    exiting.state = ProcessState::Zombie;
    let exit_slice = exiting.time_slice;
    for _ in 0..=300 {
        assert!(!Scheduler::current_task_may_consume_tick(&exiting));
    }
    assert_eq!(exiting.state, ProcessState::Zombie);
    assert_eq!(exiting.time_slice, exit_slice);

    // Production terminal/idle eligibility never abandons a live
    // task or incomplete synchronous teardown, and never edits its on_cpu gate.
    for state in [
        ProcessState::Provisioning,
        ProcessState::Running,
        ProcessState::Ready,
        ProcessState::Blocked,
        ProcessState::Sleeping,
        ProcessState::Stopped,
        ProcessState::Terminated,
    ] {
        assert!(!terminal_needs_idle(state, false, false));
        assert!(!terminal_needs_idle(state, true, false));
        assert!(terminal_needs_idle(state, false, true));
    }
    assert!(!terminal_needs_idle(ProcessState::Zombie, false, false));
    assert!(terminal_needs_idle(ProcessState::Zombie, true, false));
    assert!(exiting.on_cpu.load(Ordering::Acquire));

    // Exercise the actual saved-context validator with isolated CPU-lifetime
    // storage. Metadata is captured separately from the subsequent asm save.
    let bootstrap = BootstrapContext::new();
    assert!(bootstrap.target().is_none());
    let saved = bootstrap.prepare_save(0xffff_ffff_9000_8000, 0x1234, 0x5678);
    assert!(bootstrap.target().is_none());
    // SAFETY: this private fixture has one owner and no concurrent observer.
    unsafe {
        *saved = ArchContext::init_for_process(0xffff_ffff_8010_0100, 0x0fff_f000);
        (*saved).rflags = 2;
    }
    let target = bootstrap.target().expect("saved kernel bootstrap context");
    assert_eq!(target.context, saved.cast_const());
    assert_eq!(target.kernel_stack_top, 0xffff_ffff_9000_8000);
    assert_eq!((target.fs_base, target.gs_base), (0x1234, 0x5678));
    for (cs, ss, rip, rsp, flags) in [
        (0x23, 0x10, 0xffff_ffff_8010_0100, 0x0fff_f000, 2),
        (8, 0x1b, 0xffff_ffff_8010_0100, 0x0fff_f000, 2),
        (8, 0x10, 0x400000, 0x0fff_f000, 2),
        (8, 0x10, 0xffff_ffff_8010_0100, 0, 2),
        (8, 0x10, 0xffff_ffff_8010_0100, 0x0fff_f000, 0x202),
    ] {
        // SAFETY: only this fixture mutates its private context.
        unsafe {
            (*saved).cs = cs;
            (*saved).ss = ss;
            (*saved).rip = rip;
            (*saved).rsp = rsp;
            (*saved).rflags = flags;
        }
        assert!(bootstrap.target().is_none());
    }

    // #109: PriorityQueues::iter() visits only non-empty priorities including
    // 0 and u8::MAX boundaries, and next_queue_entry wraps cleanly from the
    // maximum key back to the minimum entry.
    {
        let mut queue = ProbeQueues::new();
        assert_eq!(queue.iter().count(), 0);
        assert!(Scheduler::next_queue_entry(&queue, None).is_none());

        insert_at(&mut queue, 0, 10, READY);
        insert_at(&mut queue, 120, 20, READY);
        insert_at(&mut queue, 120, 25, READY);
        insert_at(&mut queue, u8::MAX, 30, READY);

        let mut seen_priorities = [0u8; 4];
        let mut seen_count = 0usize;
        for (prio, _bucket) in queue.iter() {
            seen_priorities[seen_count] = prio;
            seen_count += 1;
        }
        assert_eq!(seen_count, 3);
        assert_eq!(&seen_priorities[..3], &[0, 120, u8::MAX]);
        assert_eq!(
            Scheduler::next_queue_entry(&queue, None).map(|(k, _)| k),
            Some((0, 10))
        );
        assert_eq!(
            Scheduler::next_queue_entry(&queue, Some((0, 10))).map(|(k, _)| k),
            Some((120, 20))
        );
        assert_eq!(
            Scheduler::next_queue_entry(&queue, Some((120, 20))).map(|(k, _)| k),
            Some((120, 25))
        );
        assert_eq!(
            Scheduler::next_queue_entry(&queue, Some((120, 25))).map(|(k, _)| k),
            Some((u8::MAX, 30))
        );
        assert_eq!(
            Scheduler::next_queue_entry(&queue, Some((u8::MAX, 30))).map(|(k, _)| k),
            Some((0, 10))
        );
        assert_eq!(
            Scheduler::next_queue_entry(&queue, Some((u8::MAX, Pid::MAX))).map(|(k, _)| k),
            Some((0, 10))
        );
    }

    // #109: sort_steal_sources puts strictly busier queues first and staggers
    // equal-length ties by distance from local_cpu.
    {
        let base = [(2usize, 1usize, 0u64), (2, 2, 0), (2, 3, 0), (4, 0, 0)];
        let mut s_cpu0 = base;
        Scheduler::sort_steal_sources(0, &mut s_cpu0);
        assert_eq!(s_cpu0[0].1, 0);
        assert_eq!([s_cpu0[1].1, s_cpu0[2].1, s_cpu0[3].1], [1, 2, 3]);

        let mut s_cpu2 = base;
        Scheduler::sort_steal_sources(2, &mut s_cpu2);
        assert_eq!(s_cpu2[0].1, 0);
        assert_eq!([s_cpu2[1].1, s_cpu2[2].1, s_cpu2[3].1], [2, 3, 1]);

        let mut s_cpu3 = base;
        Scheduler::sort_steal_sources(3, &mut s_cpu3);
        assert_eq!(s_cpu3[0].1, 0);
        assert_eq!([s_cpu3[1].1, s_cpu3[2].1, s_cpu3[3].1], [3, 1, 2]);
    }
}

/// Executable probe for identity-bound reap cleanup.
///
/// Builds a local ready queue with two PCBs sharing the same PID (recycled)
/// and proves only the matching generation is removed.
pub fn run_identity_cleanup_self_test() {
    let old_pcb = Process::try_new_pcb(
        0x178_33c1,
        1,
        ProcessNameSnapshot::from_parts("rf178-33-old", ""),
        120,
    )
    .expect("RF178-33 old PCB fixture");
    let (old_pid, old_gen) = {
        let old = old_pcb.lock();
        (old.pid, old.generation)
    };

    let new_pcb = Process::try_new_pcb(
        0x178_33c1, // same numeric PID (recycle)
        1,
        ProcessNameSnapshot::from_parts("rf178-33-new", ""),
        120,
    )
    .expect("RF178-33 successor PCB fixture");
    let new_gen = {
        let mut successor = new_pcb.lock();
        assert_eq!(successor.pid, old_pid);
        assert_ne!(
            successor.generation, old_gen,
            "NEXT_GENERATION must mint distinct generations"
        );
        successor.enter_ready_at(10);
        successor.generation
    };

    let mut queue = ReadyQueues::new();
    // Only the successor is queued (the reaped task may still appear if exit
    // raced with a stale Ready mark — cover both present and absent cases).
    queue
        .bucket_mut(120)
        .try_insert(old_pid, Arc::clone(&new_pcb))
        .expect("successor queue insert");

    // Reaper of the OLD identity must NOT remove the successor.
    let (removed, retired) =
        Scheduler::remove_identity_from_ready_queues(&mut queue, None, old_pid, old_gen);
    assert!(removed.is_none());
    assert!(retired.is_none());
    assert!(
        queue.bucket(120).get(&old_pid).is_some(),
        "recycled-PID successor must survive old-generation cleanup"
    );

    // Matching identity removes exactly once; second call is idempotent.
    let (removed, retired) =
        Scheduler::remove_identity_from_ready_queues(&mut queue, None, old_pid, new_gen);
    assert!(removed.is_some());
    drop(removed);
    drop(retired);
    assert!(queue.bucket(120).get(&old_pid).is_none());
    let (removed, retired) =
        Scheduler::remove_identity_from_ready_queues(&mut queue, None, old_pid, new_gen);
    assert!(removed.is_none());
    assert!(retired.is_none());

    // Stale reaped PCB still in queue (zombie residual) is removed by old gen.
    queue
        .bucket_mut(120)
        .try_insert(old_pid, Arc::clone(&old_pcb))
        .expect("stale queue insert");
    let (removed, retired) =
        Scheduler::remove_identity_from_ready_queues(&mut queue, None, old_pid, old_gen);
    assert!(removed.is_some());
    drop(removed);
    drop(retired);
    assert!(queue.bucket(120).get(&old_pid).is_none());

    let _ = (old_pcb, new_pcb);
}

/// executable probe for the scheduler admission invariant: queue
/// storage is acquired during PREPARE; publishing Provisioning->Ready changes
/// no container length or capacity and therefore cannot allocate.
pub fn run_scheduler_admission_self_test() {
    let pcb = Process::try_new_pcb(
        0x180_1901,
        1,
        ProcessNameSnapshot::from_parts("r180-19-admission", ""),
        120,
    )
    .expect("R180-19 scheduler-admission PCB fixture");
    assert!(matches!(
        Scheduler::reserve_process(Arc::clone(&pcb)),
        Err(process::SchedulerAddError::Unavailable)
    ));
    assert_eq!(
        Scheduler::process_count(),
        Err(SchedulerSnapshotError::InterruptsDisabled)
    );

    let ordered = AtomicBool::new(false);
    Scheduler::publish_ready_signal(&ordered, true, || {
        assert!(ordered.load(Ordering::Acquire));
    });
    assert!(ordered.load(Ordering::Acquire));
    let local = AtomicBool::new(false);
    Scheduler::publish_ready_signal(&local, false, || {
        panic!("local ready publication must not emit an IPI")
    });
    assert!(local.load(Ordering::Acquire));
    let pid = {
        let mut proc = pcb.lock();
        proc.state = ProcessState::Provisioning;
        proc.pid
    };

    let mut queue = ReadyQueues::new();
    let prepared = PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, 3)
        .expect("detached scheduler admission reserve");
    let retired = queue
        .bucket_mut(120)
        .install_prepared_deferred(prepared)
        .expect("detached scheduler admission install");
    drop(retired);
    let prepared_insert = queue
        .bucket_mut(120)
        .insert_unique_reserved(pid, Arc::clone(&pcb));
    assert!(prepared_insert.is_ok(), "prepared admission insert");
    let capacity = queue.bucket(120).capacity();
    let len = queue.bucket(120).len();

    pcb.lock().publish_ready_at(1);
    assert_eq!(queue.bucket(120).capacity(), capacity);
    assert_eq!(queue.bucket(120).len(), len);
    assert_eq!(pcb.lock().state, ProcessState::Ready);

    // rollback probe: two detached memberships at different priority
    // boundaries reserve two aggregate slots. Ordinary publication must size
    // around both reservations, and both restores remain allocation-free.
    let edge_low = pid + 1;
    let edge_high = pid + 2;
    queue
        .bucket_mut(0)
        .insert_unique_reserved(edge_low, Arc::clone(&pcb))
        .expect("low-priority boundary insert");
    queue
        .bucket_mut(u8::MAX)
        .insert_unique_reserved(edge_high, Arc::clone(&pcb))
        .expect("high-priority boundary insert");
    let low = queue
        .remove_for_migration(0, &edge_low)
        .expect("low-priority migration remove");
    let high = queue
        .remove_for_migration(u8::MAX, &edge_high)
        .expect("high-priority migration remove");
    assert_eq!(queue.protected_slots(120), 2);
    let required = queue
        .len()
        .checked_add(queue.protected_slots(120))
        .and_then(|needed| needed.checked_add(1))
        .expect("scheduler test capacity arithmetic");
    assert!(required > queue.capacity());
    let growth = PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, required)
        .expect("multi-slot scheduler growth preparation");
    let retired = queue
        .bucket_mut(120)
        .install_prepared_deferred(growth)
        .expect("multi-slot scheduler growth install");
    drop(retired);
    assert!(required <= queue.capacity());
    let grown_capacity = queue.bucket(120).capacity();
    queue
        .restore_migration(0, edge_low, low)
        .expect("low-priority retained slot restore");
    queue
        .restore_migration(u8::MAX, edge_high, high)
        .expect("high-priority retained slot restore");
    assert_eq!(queue.protected_slots(120), 0);

    let (removed, membership_priority) =
        Scheduler::remove_pid_from_queue(&mut queue, None, pid).expect("migration remove");
    assert_eq!(membership_priority, 120);
    assert!(queue.bucket(120).is_empty());
    assert_eq!(queue.bucket(120).capacity(), grown_capacity);
    assert_eq!(queue.protected_slots(120), 1);

    // A competing enqueue must grow around, never consume, the protected
    // rollback slot.
    let competing_pid = pid + 3;
    let competing_insert = queue
        .bucket_mut(120)
        .insert_unique_reserved(competing_pid, Arc::clone(&pcb));
    assert!(
        competing_insert.is_ok(),
        "competing enqueue preserves rollback capacity"
    );

    let mut unprepared_destination = ReadyQueues::new();
    let (pid, removed) = unprepared_destination
        .bucket_mut(120)
        .insert_unique_reserved(pid, removed)
        .expect_err("unprepared destination must reject without allocating");
    queue
        .restore_migration(membership_priority, pid, removed)
        .expect("retained source slot must restore allocation-free");
    assert_eq!(queue.protected_slots(120), 0);
    assert!(queue.bucket(120).contains_key(&pid));
    assert!(queue.bucket(120).contains_key(&competing_pid));
    let (removed, retired) = queue.remove_ordinary(0, &edge_low);
    drop(removed);
    drop(retired);
    let (removed, retired) = queue.remove_ordinary(u8::MAX, &edge_high);
    drop(removed);
    drop(retired);

    // Removals detach, rather than destroy, the final backing while
    // the caller conceptually owns the queue lock. Its lifetime charge remains
    // committed until the retirement owner is dropped in the safe context.
    let (removed, retired) = queue.remove_ordinary(120, &competing_pid);
    assert!(removed.is_some());
    assert!(retired.is_none());
    drop(removed);
    let (removed, retired) = queue.remove_ordinary(120, &pid);
    assert!(removed.is_some());
    let retired = retired.expect("final scheduler backing must detach");
    assert_eq!(queue.bucket(120).capacity(), 0);
    drop(removed);
    drop(retired);
}

/// #92 executable probe: an idle pass arms its CPU for a runnable local
/// candidate, waits out a transient skip without arming, and never arms a CPU
/// that is running a task.
pub fn run_idle_rearm_self_test() {
    fn idle_pass(queue: &mut ReadyQueues, current: Option<Pid>, need_resched: &AtomicBool) -> bool {
        let mut cursor = SelectionCursorState::new();
        let has_candidate = Scheduler::probe_next_with_cursor(
            queue,
            current_cpu_id(),
            current,
            &mut cursor,
            0,
            SELECT_VISIT_BUDGET,
        )
        .candidate
        .is_some();
        Scheduler::arm_idle_for_local_candidate(has_candidate, current, need_resched)
    }

    let pcb = Process::try_new_pcb(
        0x92_0001,
        1,
        ProcessNameSnapshot::from_parts("sched-stall-92", ""),
        120,
    )
    .expect("#92 idle-rearm PCB fixture");
    let pid = {
        let mut proc = pcb.lock();
        proc.state = ProcessState::Provisioning;
        proc.publish_ready_at(kernel_core::get_ticks());
        proc.pid
    };
    let mut queue = ReadyQueues::new();
    let prepared = PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, 1)
        .expect("#92 idle-rearm queue reserve");
    let retired = queue
        .bucket_mut(120)
        .install_prepared_deferred(prepared)
        .expect("#92 idle-rearm queue install");
    drop(retired);
    let inserted = queue
        .bucket_mut(120)
        .insert_unique_reserved(pid, Arc::clone(&pcb));
    assert!(inserted.is_ok(), "#92 idle-rearm insert");
    let need_resched = AtomicBool::new(false);

    // The edge was consumed, and the only candidate's PCB lock is held
    // elsewhere: the pass must neither arm nor report a candidate (no spin).
    {
        let _held = pcb.lock();
        assert!(!idle_pass(&mut queue, None, &need_resched));
        assert!(!need_resched.load(Ordering::Acquire));
    }
    // The next idle tick finds the task and arms its CPU.
    assert!(idle_pass(&mut queue, None, &need_resched));
    assert!(need_resched.load(Ordering::Acquire));
    // An already armed CPU stays armed and is not counted as a recovery.
    assert!(!idle_pass(&mut queue, None, &need_resched));
    assert!(need_resched.load(Ordering::Acquire));

    // Same for an outgoing save that has not released `on_cpu` yet.
    need_resched.store(false, Ordering::Release);
    pcb.lock().on_cpu.store(true, Ordering::Release);
    assert!(!idle_pass(&mut queue, None, &need_resched));
    assert!(!need_resched.load(Ordering::Acquire));
    pcb.lock().on_cpu.store(false, Ordering::Release);
    assert!(idle_pass(&mut queue, None, &need_resched));

    // A CPU running another task is never armed by this path.
    need_resched.store(false, Ordering::Release);
    assert!(!idle_pass(&mut queue, Some(pid + 1), &need_resched));
    assert!(!need_resched.load(Ordering::Acquire));

    let (removed, retired) = queue.remove_ordinary(120, &pid);
    drop(removed);
    drop(retired);
}

/// PR96-1: exercise the shared cursor through the production idle probe and
/// dispatch selector. A probe hit must not consume the candidate's window;
/// a probe miss must retain progress toward runnable entries beyond the budget.
pub fn run_idle_probe_cursor_self_test() {
    for count in [
        2 * SELECT_VISIT_BUDGET,
        2 * SELECT_VISIT_BUDGET + 1,
        4 * SELECT_VISIT_BUDGET,
    ] {
        for ready_offset in [0, SELECT_VISIT_BUDGET, count - 1] {
            let mut queue = ReadyQueues::new();
            let backing = PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, count)
                .expect("PR96-1 cursor fixture reserve");
            let retired = queue
                .bucket_mut(120)
                .install_prepared_deferred(backing)
                .expect("PR96-1 cursor fixture install");
            drop(retired);
            let first_pid = 0x96_0000;
            for offset in 0..count {
                let pid = first_pid + offset;
                let pcb = Process::try_new_pcb(
                    pid,
                    1,
                    ProcessNameSnapshot::from_parts("idle-probe-cursor", ""),
                    120,
                )
                .expect("PR96-1 cursor fixture PCB");
                {
                    let mut proc = pcb.lock();
                    proc.state = ProcessState::Provisioning;
                    if offset == ready_offset {
                        proc.publish_ready_at(kernel_core::get_ticks());
                    } else {
                        proc.state = ProcessState::Blocked;
                    }
                }
                assert!(queue
                    .bucket_mut(120)
                    .insert_unique_reserved(pid, pcb)
                    .is_ok());
            }
            let mut cursor = SelectionCursorState::new();
            let need_resched = AtomicBool::new(false);
            let mut selected = None;
            for _ in 0..(count / SELECT_VISIT_BUDGET + 2) {
                let observed = Scheduler::probe_next_with_cursor(
                    &mut queue,
                    current_cpu_id(),
                    None,
                    &mut cursor,
                    0,
                    SELECT_VISIT_BUDGET,
                );
                assert!(observed.visited <= SELECT_VISIT_BUDGET);
                Scheduler::arm_idle_for_local_candidate(
                    observed.candidate.is_some(),
                    None,
                    &need_resched,
                );
                // Match reschedule_now's request consumption, then the second
                // bounded selection in prepare_switch using the same cursor.
                if !need_resched.swap(false, Ordering::SeqCst) {
                    continue;
                }
                let dispatch = Scheduler::select_next_with_cursor(
                    &mut queue,
                    current_cpu_id(),
                    None,
                    &mut cursor,
                    0,
                    SELECT_VISIT_BUDGET,
                );
                assert!(dispatch.visited <= SELECT_VISIT_BUDGET);
                if let Some((pid, _)) = dispatch.candidate {
                    selected = Some(pid);
                    break;
                }
                if !dispatch.complete_cycle {
                    need_resched.store(true, Ordering::SeqCst);
                }
            }
            assert_eq!(
                selected,
                Some(first_pid + ready_offset),
                "PR96-1 idle probe must preserve a candidate for dispatch"
            );
        }
    }
}

/// C3 (#90) executable probes for the scheduler's side of the work-stealing
/// hint: which selector rejections end without a publication, what makes one
/// hold of a source queue conclusive, and that only a conclusive hold is
/// remembered. The hint's own protocol is tested hosted, in
/// `kernel_core::steal_hint`.
pub fn run_steal_hint_self_test() {
    const PRIORITY: Priority = 120;
    // Above PID_MAX: these PCBs have no record in the kernel's hint.
    const FIRST_PID: Pid = 0xc3_0000;

    fn queue_of(count: usize) -> ReadyQueues {
        let mut queue = ReadyQueues::new();
        // One slot more than the residents: a steal keeps its rollback slot.
        let backing = PreparedAdmittedMapCapacity::try_new(HeapClass::Scheduler, count + 1)
            .expect("C3 steal-hint fixture reserve");
        let retired = queue
            .bucket_mut(PRIORITY)
            .install_prepared_deferred(backing)
            .expect("C3 steal-hint fixture install");
        drop(retired);
        for offset in 0..count {
            let pid = FIRST_PID + offset;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("steal-hint", ""),
                PRIORITY,
            )
            .expect("C3 steal-hint fixture PCB");
            pcb.lock().enter_blocked_at(0);
            assert!(queue
                .bucket_mut(PRIORITY)
                .insert_unique_reserved(pid, pcb)
                .is_ok());
        }
        queue
    }

    fn pcb_of(queue: &ReadyQueues, offset: usize) -> ProcessControlBlock {
        Arc::clone(
            queue
                .bucket(PRIORITY)
                .get(&(FIRST_PID + offset))
                .expect("C3 steal-hint fixture member"),
        )
    }

    fn hold(queue: &mut ReadyQueues, cursor: &mut SelectionCursorState, thief: usize) -> StealHold {
        Scheduler::steal_hold_locked(queue, None, cursor, thief, None)
    }

    // Every rejection reason is classified, and the classes are these.
    for reason in SelectReject::ALL {
        let silent = matches!(
            reason,
            SelectReject::PcbContended
                | SelectReject::CpusetUnavailable
                | SelectReject::Throttled
                | SelectReject::Sleeping
        );
        assert_eq!(
            reason.ends_without_publication(),
            silent,
            "C3 steal hint: {:?} is in the wrong class",
            reason
        );
    }

    let me = current_cpu_id();
    // A thief other than the CPU the fixture pins its task to. It may be
    // offline, outside the root cpuset: it is never expected to take a task.
    let other = (me + 1) % max_cpus();
    let now = kernel_core::get_ticks();

    // The selector reports each rejection in its class, and the hold's
    // verdict follows: blocked, stopped, on a CPU and pinned elsewhere all
    // end in a publication; a held PCB lock does not.
    {
        let mut queue = queue_of(4);
        let mut cursor = SelectionCursorState::new();
        let first = hold(&mut queue, &mut cursor, other);
        assert!(first.stolen.is_none() && first.conclusive && first.visited == 4);

        {
            let stopped = pcb_of(&queue, 0);
            let mut proc = stopped.lock();
            proc.enter_ready_at(now);
            proc.stopped = true;
        }
        {
            let running = pcb_of(&queue, 1);
            let mut proc = running.lock();
            proc.enter_ready_at(now);
            proc.on_cpu.store(true, Ordering::Release);
        }
        let pinned = pcb_of(&queue, 2);
        {
            let mut proc = pinned.lock();
            proc.allowed_cpus = 1u64 << me;
            proc.enter_ready_at(now);
        }
        let seen = hold(&mut queue, &mut cursor, other);
        assert!(seen.stolen.is_none() && seen.conclusive && seen.visited == 4);

        let contended = pcb_of(&queue, 3);
        {
            let _held = contended.lock();
            let unsure = hold(&mut queue, &mut cursor, other);
            assert!(unsure.stolen.is_none());
            assert!(
                !unsure.conclusive,
                "C3 steal hint: a hold that met a locked PCB proved nothing"
            );
        }
        assert!(hold(&mut queue, &mut cursor, other).conclusive);

        // What one CPU saw says nothing about another (GAP-6 F11): the pinned
        // task is this CPU's to take from the very same queue.
        let taken = hold(&mut queue, &mut cursor, me);
        let (pid, pcb, _, membership_priority) = taken
            .stolen
            .expect("C3 steal hint: the pinned task belongs to its own CPU");
        assert!(pid == FIRST_PID + 2 && Arc::ptr_eq(&pcb, &pinned) && !taken.conclusive);
        assert_eq!(queue.len(), 3);
        queue
            .restore_migration(membership_priority, pid, pcb)
            .expect("C3 steal-hint fixture restore");
        pcb_of(&queue, 1)
            .lock()
            .on_cpu
            .store(false, Ordering::Release);
    }

    // A hold is conclusive only if it visited every entry. Wherever the
    // cursor stood when it began, a hold that finds no candidate makes one
    // full turn, and never more than `STEAL_VISITS_PER_HOLD` visits.
    let reach = STEAL_VISITS_PER_HOLD;
    for (count, expect_conclusive) in [
        (0, true),
        (SELECT_VISIT_BUDGET + 4, true),
        (reach, true),
        (reach + 1, false),
    ] {
        let mut queue = queue_of(count);
        let mut cursor = SelectionCursorState::new();
        // Leave the cursor in the middle of the queue, as an earlier pass does.
        let _ = Scheduler::select_next_with_cursor(&mut queue, other, None, &mut cursor, 0, 5);
        for _ in 0..2 {
            let result = hold(&mut queue, &mut cursor, other);
            assert!(result.stolen.is_none());
            assert_eq!(result.visited, count.min(reach));
            assert_eq!(
                result.conclusive, expect_conclusive,
                "C3 steal hint: a hold over {} entries",
                count
            );
        }
    }

    // Only a conclusive hold is remembered. The thief here is this CPU, the
    // one CPU sure to be in the cpuset at every CPU count.
    {
        let hint: steal_hint::StealHint<2, 1> = steal_hint::StealHint::new();
        let mut queue = queue_of(2);
        let mut cursor = SelectionCursorState::new();
        let member = pcb_of(&queue, 0);

        let seq = hint.scan_begin(0, 1, false).expect("first look");
        {
            let _held = member.lock();
            let unsure = hold(&mut queue, &mut cursor, me);
            hint.scan_end(0, 1, seq, Scheduler::hold_outcome(&unsure));
        }
        assert!(
            !hint.would_skip(0, 1),
            "C3 steal hint: an inconclusive scan must not be remembered"
        );

        let seq = hint.scan_begin(0, 1, false).expect("not remembered");
        let sure = hold(&mut queue, &mut cursor, me);
        hint.scan_end(0, 1, seq, Scheduler::hold_outcome(&sure));
        assert!(hint.would_skip(0, 1));

        member.lock().enter_ready_at(now);
        hint.publish_cpu(1);
        let seq = hint.scan_begin(0, 1, false).expect("published");
        let taken = hold(&mut queue, &mut cursor, me);
        hint.scan_end(0, 1, seq, Scheduler::hold_outcome(&taken));
        assert!(!hint.would_skip(0, 1));
        let (pid, pcb, _, membership_priority) =
            taken.stolen.expect("C3 steal hint: a Ready task is taken");
        queue
            .restore_migration(membership_priority, pid, pcb)
            .expect("C3 steal-hint fixture restore");
    }
}

/// C3 (#90) runtime probe: the hint on the kernel's own queues.
///
/// A task that only this CPU may run sits blocked in another CPU's queue.
/// This CPU's steal pass examines that queue and then rules it out. The wake
/// must publish, so that the next pass looks again and takes the task. The
/// per-task queue record and the published lengths are checked through the
/// insert, a steal and its rollback, a steal and its commit, and the reap.
///
/// The task is a bare PCB with no context to run, so it is never left Ready
/// in a queue: the first steal is rolled back at once, the second is blocked
/// before it is committed to this CPU's queue, and the task is blocked again
/// and removed before this returns, whatever the result. The probe drives the
/// scan up to the removal from the source queue; it does not dispatch.
///
/// It needs a second online CPU, and runs with interrupts off: this CPU
/// stays the thief throughout and never schedules, and no other CPU may run
/// the task, so nothing can dispatch it. The task's PID lies outside the PID
/// range, so no real task shares its record. At boot no CPU schedules yet and
/// every step is deterministic. From the shell other CPUs may hold the source
/// queue's lock or publish to it, which the retry bounds absorb; other work
/// in the source queue that this CPU may run keeps the first scan from being
/// conclusive, and the probe then fails without leaving the task queued.
pub fn run_steal_hint_runtime_probe() -> Result<(), &'static str> {
    interrupts::without_interrupts(steal_hint_probe)
}

fn steal_hint_probe() -> Result<(), &'static str> {
    const PROBE_PID: Pid = steal_hint::PROBE_PID;
    const PASSES: usize = 16;

    type Stolen = (
        Pid,
        ProcessControlBlock,
        Priority,
        usize,
        Priority,
        sched_policy::MigrationDebtState,
        u64,
    );

    let thief = current_cpu_id();
    let Some(source) = Scheduler::online_cpu_ids().find(|&cpu_id| cpu_id != thief) else {
        return Err("no second online CPU");
    };
    let hint = steal_hint::hint();
    if hint.queue_cpu(PROBE_PID).is_some() {
        return Err("another probe is running");
    }
    let source_queue =
        Scheduler::ready_queue_for_cpu(source).ok_or("the source CPU has no ready queue")?;
    let local_queue = Scheduler::ready_queue_for_cpu(thief).ok_or("this CPU has no ready queue")?;

    let pcb = Process::try_new_pcb(
        PROBE_PID,
        1,
        ProcessNameSnapshot::from_parts("steal-hint-probe", ""),
        120,
    )
    .map_err(|_| "no memory for the probe's PCB")?;
    let generation = {
        let mut proc = pcb.lock();
        proc.allowed_cpus = 1u64 << thief;
        proc.enter_blocked_at(kernel_core::get_ticks());
        proc.generation
    };
    Scheduler::insert_ready_detached(source_queue, source, 120, PROBE_PID, Arc::clone(&pcb))
        .map_err(|_| "the probe could not be queued")?;

    // The published runnable length (`nr_running`) is written under the queue's
    // lock, so it matches `queue.runnable_len()` (excluding blocked tasks).
    let published_len_is_exact = || {
        source_queue.lock().runnable_len() == hint.queue_len(source)
            && local_queue.lock().runnable_len() == hint.queue_len(thief)
    };
    let pass = || Scheduler::steal_pass(thief, core::iter::once(source), None, false);
    let give_back = |stolen: Stolen| {
        let (pid, pcb, _, source_cpu, source_priority, _, _) = stolen;
        Scheduler::restore_to_source(source_cpu, source_priority, pid, pcb);
    };

    let result = (|| {
        if hint.queue_cpu(PROBE_PID) != Some(source) {
            return Err("the insert did not record the task's queue");
        }
        if !published_len_is_exact() {
            return Err("the published length is wrong after the insert");
        }

        // Blocked: nothing to take. The scan is conclusive and the hint rules
        // the queue out.
        let mut ruled_out = false;
        for _ in 0..PASSES {
            if let Some(stolen) = pass() {
                let was_probe = stolen.0 == PROBE_PID;
                give_back(stolen);
                if was_probe {
                    return Err("a blocked task was stolen");
                }
                continue;
            }
            if hint.would_skip(thief, source) {
                ruled_out = true;
                break;
            }
        }
        if !ruled_out {
            return Err("no conclusive scan of a queue that holds nothing to run");
        }

        // The wake goes through the same function as every other wake.
        pcb.lock().enter_ready_at(kernel_core::get_ticks());
        if hint.would_skip(thief, source) {
            return Err("a wake did not publish to the steal hint");
        }

        // The next pass that gets the queue's lock takes the task.
        let mut taken = false;
        let mut recorded_while_carried = false;
        for _ in 0..PASSES {
            let Some(stolen) = pass() else {
                continue;
            };
            let was_probe = stolen.0 == PROBE_PID && Arc::ptr_eq(&stolen.1, &pcb);
            if was_probe {
                recorded_while_carried = hint.queue_cpu(PROBE_PID).is_some();
            }
            give_back(stolen);
            if was_probe {
                taken = true;
                break;
            }
        }
        if !taken {
            return Err("a pinned task woken in another CPU's queue was not taken");
        }
        if recorded_while_carried {
            return Err("a stolen task kept its queue record");
        }
        if hint.queue_cpu(PROBE_PID) != Some(source) {
            return Err("the rollback did not restore the task's queue record");
        }
        if !published_len_is_exact() {
            return Err("the published length is wrong after the rollback");
        }

        // The rollback published the queue again. This time the steal
        // commits, as `try_steal_to_local_queue` does it, and the record
        // follows the task.
        let mut carried = None;
        for _ in 0..PASSES {
            let Some(stolen) = pass() else {
                continue;
            };
            if stolen.0 == PROBE_PID && Arc::ptr_eq(&stolen.1, &pcb) {
                carried = Some(stolen);
                break;
            }
            give_back(stolen);
        }
        let (pid, stolen, priority, source_cpu, source_priority, _, _) =
            carried.ok_or("a task given back to its queue was not taken again")?;
        stolen.lock().enter_blocked_at(kernel_core::get_ticks());
        if Scheduler::insert_ready_detached(local_queue, thief, priority, pid, Arc::clone(&stolen))
            .is_err()
        {
            Scheduler::restore_to_source(source_cpu, source_priority, pid, stolen);
            return Err("the probe could not commit its steal");
        }
        let retired = source_queue
            .lock()
            .commit_migration_removal(source_priority);
        drop(retired);
        drop(stolen);
        if hint.queue_cpu(PROBE_PID) != Some(thief) {
            return Err("the commit did not move the task's queue record");
        }
        if !published_len_is_exact() {
            return Err("the published length is wrong after the commit");
        }
        Ok(())
    })();

    // Whatever happened: block the task again and take it out of its queue.
    pcb.lock().enter_blocked_at(kernel_core::get_ticks());
    Scheduler::remove_identity_from_all_queues(PROBE_PID, generation);
    result?;
    if hint.queue_cpu(PROBE_PID).is_some() {
        return Err("the reap did not clear the task's queue record");
    }
    if !published_len_is_exact() {
        return Err("the published length is wrong after the reap");
    }
    Ok(())
}

/// runtime probe: verify that `Scheduler::steal_pass`
/// refuses to steal a Ready task on another CPU while its `on_cpu` gate is
/// still `true` (mid-switch-out context save in flight), and immediately steals
/// the same task once `on_cpu` is cleared to `false`.
pub fn run_work_stealing_on_cpu_gate_probe() -> Result<(), &'static str> {
    interrupts::without_interrupts(work_stealing_on_cpu_gate_probe)
}

fn work_stealing_on_cpu_gate_probe() -> Result<(), &'static str> {
    const PROBE_PID: Pid = steal_hint::PROBE_PID;
    const PASSES: usize = 16;

    let thief = current_cpu_id();
    let Some(source) = Scheduler::online_cpu_ids().find(|&cpu_id| cpu_id != thief) else {
        return Err("no second online CPU");
    };
    let hint = steal_hint::hint();
    if hint.queue_cpu(PROBE_PID).is_some() {
        return Err("another scheduler probe is already active");
    }
    let source_queue =
        Scheduler::ready_queue_for_cpu(source).ok_or("the source CPU has no ready queue")?;

    let pcb = Process::try_new_pcb(
        PROBE_PID,
        1,
        ProcessNameSnapshot::from_parts("on-cpu-gate-probe", ""),
        120,
    )
    .map_err(|_| "no memory for on_cpu gate probe PCB")?;
    let generation = {
        let mut proc = pcb.lock();
        proc.allowed_cpus = 1u64 << thief;
        proc.enter_ready_at(kernel_core::get_ticks());
        // Simulate an outgoing task whose context save has not yet completed.
        proc.on_cpu.store(true, Ordering::Release);
        proc.generation
    };

    Scheduler::insert_ready_detached(source_queue, source, 120, PROBE_PID, Arc::clone(&pcb))
        .map_err(|_| "failed to enqueue on_cpu gate probe")?;

    let pass = || Scheduler::steal_pass(thief, core::iter::once(source), None, false);
    let give_back = |stolen: (
        Pid,
        ProcessControlBlock,
        Priority,
        usize,
        Priority,
        sched_policy::MigrationDebtState,
        u64,
    )| {
        let (pid, pcb, _, source_cpu, source_priority, _, _) = stolen;
        Scheduler::restore_to_source(source_cpu, source_priority, pid, pcb);
    };

    let result = (|| {
        // Phase 1: with on_cpu == true, steal_pass MUST NEVER steal PROBE_PID.
        for _ in 0..PASSES {
            if let Some(stolen) = pass() {
                let was_probe = stolen.0 == PROBE_PID && Arc::ptr_eq(&stolen.1, &pcb);
                give_back(stolen);
                if was_probe {
                    return Err("task with on_cpu=true was stolen before context save completed");
                }
            }
        }

        // Phase 2: once finish_task_switch clears on_cpu -> false and publishes
        // the queue, steal_pass MUST be able to steal PROBE_PID.
        pcb.lock().on_cpu.store(false, Ordering::Release);
        hint.publish_cpu(source);

        let mut stolen_after_clear = false;
        for _ in 0..PASSES {
            let Some(stolen) = pass() else {
                continue;
            };
            let was_probe = stolen.0 == PROBE_PID && Arc::ptr_eq(&stolen.1, &pcb);
            give_back(stolen);
            if was_probe {
                stolen_after_clear = true;
                break;
            }
        }
        if !stolen_after_clear {
            return Err("task was not stolen after on_cpu gate cleared to false");
        }
        Ok(())
    })();

    // Always clear on_cpu, block, and remove probe PCB from all queues.
    {
        let mut proc = pcb.lock();
        proc.on_cpu.store(false, Ordering::Release);
        proc.enter_blocked_at(kernel_core::get_ticks());
    }
    Scheduler::remove_identity_from_all_queues(PROBE_PID, generation);
    result?;
    if hint.queue_cpu(PROBE_PID).is_some() {
        return Err("probe cleanup did not clear steal_hint queue record");
    }
    Ok(())
}

/// executable probe for identity-bound stopped/fatal resume.
pub fn run_identity_resume_self_test() {
    let mut proc = Process::new(
        0x178_3601,
        1,
        alloc::string::String::from("rf178-36-resume"),
        120,
    );
    let pid = proc.pid;
    let generation = proc.generation;

    proc.enter_ready_at(10);
    proc.stopped = true;
    assert!(Scheduler::resume_stopped_locked(&mut proc, pid, generation));
    assert_eq!(proc.state, ProcessState::Ready);
    assert!(!proc.stopped);

    // Neither half of the identity tuple is advisory.
    proc.stopped = true;
    assert!(!Scheduler::resume_stopped_locked(
        &mut proc,
        pid + 1,
        generation,
    ));
    assert!(proc.stopped);
    assert!(!Scheduler::resume_stopped_locked(
        &mut proc,
        pid,
        generation.wrapping_add(1),
    ));
    assert!(proc.stopped);

    // Plain SIGCONT releases job control but preserves an unrelated block.
    proc.enter_blocked_at(20);
    proc.stopped = true;
    assert!(!Scheduler::resume_stopped_locked(
        &mut proc, pid, generation
    ));
    assert_eq!(proc.state, ProcessState::Blocked);
    assert!(!proc.stopped);

    // Fatal publication performs its own normalization. A stale
    // SIGCONT callback observed before that publication is now a no-op.
    proc.enter_ready_at(30);
    proc.pending_kill.store(true, Ordering::Release);
    assert!(!Scheduler::resume_stopped_locked(
        &mut proc, pid, generation
    ));
    assert_eq!(proc.state, ProcessState::Ready);
    proc.pending_kill.store(false, Ordering::Release);

    proc.enter_running_at(40);
    proc.stopped = true;
    assert!(!Scheduler::resume_stopped_locked(
        &mut proc, pid, generation
    ));
    assert_eq!(proc.state, ProcessState::Running);
    assert!(!proc.stopped);

    for terminal in [ProcessState::Zombie, ProcessState::Terminated] {
        proc.state = terminal;
        proc.stopped = true;
        assert!(!Scheduler::resume_stopped_locked(
            &mut proc, pid, generation
        ));
        assert_eq!(proc.state, terminal);
    }

    // Resumed syscall-frame binding restoration: valid task-owned binding is
    // republished on the resumed CPU, while null frames (kernel/IRQ/#PF context),
    // foreign owners, and idle (`pid == 0`) remain fail-closed (`frame_ptr == 0`).
    let (res_valid, res_null, res_mismatch, res_idle) = interrupts::without_interrupts(|| {
        let (orig_fp, orig_owner) = kernel_core::syscall::current_syscall_frame_binding();

        kernel_core::syscall::publish_syscall_frame_binding(0, 77);
        restore_resumed_syscall_frame_binding(77, 0xDEAD_BEE0, 77);
        let valid = kernel_core::syscall::current_syscall_frame_binding();

        kernel_core::syscall::publish_syscall_frame_binding(0, 77);
        restore_resumed_syscall_frame_binding(77, 0, 77);
        let null_fp = kernel_core::syscall::current_syscall_frame_binding();

        kernel_core::syscall::publish_syscall_frame_binding(0, 77);
        restore_resumed_syscall_frame_binding(77, 0xDEAD_BEE0, 88);
        let mismatch = kernel_core::syscall::current_syscall_frame_binding();

        kernel_core::syscall::publish_syscall_frame_binding(0, 0);
        restore_resumed_syscall_frame_binding(0, 0xDEAD_BEE0, 0);
        let idle = kernel_core::syscall::current_syscall_frame_binding();

        kernel_core::syscall::publish_syscall_frame_binding(orig_fp, orig_owner);
        (valid, null_fp, mismatch, idle)
    });
    assert_eq!(
        res_valid,
        (0xDEAD_BEE0, 77),
        "resumed syscall task must republish its own live frame binding"
    );
    assert_eq!(
        res_null,
        (0, 77),
        "non-syscall resumed task must keep frame_ptr == 0"
    );
    assert_eq!(
        res_mismatch,
        (0, 77),
        "owner mismatch must not republish foreign frame_ptr"
    );
    assert_eq!(
        res_idle,
        (0, 0),
        "bootstrap/idle pid 0 must never republish a syscall frame"
    );
}

/// force-init the scheduler's per-CPU CpuLocal statics (READY_QUEUE,
/// CURRENT_PROCESS, NEXT_CONTEXT_SHADOW) so the first AP timer tick never lazily
/// heap-allocates a slab in IRQ (the R151-5 deadlock class). Called from init() BEFORE
/// register_timer_callback wires on_clock_tick — the only path that touches these statics.
fn force_init_sched_locals() {
    READY_QUEUE.force_init();
    CURRENT_PROCESS.force_init();
    PENDING_PREV_ON_CPU.force_init(); // per-CPU finish_task_switch slot
    PENDING_AFFINITY_MIGRATE.force_init(); // Immediate affinity push slot (IF-off writer)
}

impl Scheduler {
    /// Re-bucket `pid` in its owning ready queue and arm preemption after its
    /// scheduling policy, RT priority, or nice value changed in process context.
    ///
    /// Uses non-blocking `try_lock` inside `IF=0` (with IRQs-enabled retry) in
    /// canonical `READY_QUEUE` (L3) -> `PCB` (L5) order with zero heap allocation,
    /// verifying queue ownership and `Arc::ptr_eq` identity against concurrent
    /// migration or recycled-PID collisions.
    pub fn on_sched_param_changed(pid: Pid) {
        if !interrupts::are_enabled() {
            return;
        }
        let Some(pcb) = process::get_process(pid) else {
            return;
        };

        let mut missing_queue_spins = 0usize;
        loop {
            let Some(home_cpu) = steal_hint::hint().queue_cpu(pid) else {
                // Provisioning tasks have not been committed yet (or had a
                // failed relocation reservation canceled): leave them alone so
                // their current priority is applied atomically at commit without
                // spinning or disturbing reserved bucket lookup on cancel.
                let state = pcb.lock().state;
                if matches!(
                    state,
                    ProcessState::Provisioning | ProcessState::Zombie | ProcessState::Terminated
                ) {
                    return;
                }
                missing_queue_spins += 1;
                if missing_queue_spins > 65_536 {
                    return;
                }
                core::hint::spin_loop();
                continue;
            };
            missing_queue_spins = 0;
            let Some(queue_ref) = Self::ready_queue_for_cpu(home_cpu) else {
                return;
            };

            enum Attempt {
                Retry,
                Done {
                    need_kick: bool,
                    is_current_self: bool,
                },
            }

            let attempt = interrupts::without_interrupts(|| {
                let Some(mut queue) = queue_ref.try_lock() else {
                    return Attempt::Retry;
                };
                let Some(mut proc) = pcb.try_lock() else {
                    return Attempt::Retry;
                };
                if steal_hint::hint().queue_cpu(pid) != Some(home_cpu) {
                    return Attempt::Retry;
                }
                if proc.state == ProcessState::Provisioning {
                    // Defer runqueue re-bucketing while Provisioning so
                    // `cancel_reserved_process` always finds its reserved bucket
                    // and commit applies the updated priority atomically.
                    return Attempt::Done {
                        need_kick: false,
                        is_current_self: false,
                    };
                }
                proc.refresh_eevdf_weight();
                let new_prio = proc.sched_queue_bucket();
                let is_rt = proc.sched_class() == SchedClass::RealTime;
                if is_rt && proc.eevdf.rt_enqueue_seq == 0 && home_cpu < max_cpus() {
                    let rq = unsafe { &mut *EEVDF_RQ_STATE[home_cpu].0.get() };
                    proc.eevdf.rt_enqueue_seq = rq.alloc_rt_seq();
                } else if !is_rt
                    && proc.sched_policy != sched_policy::SCHED_DEADLINE
                    && proc.on_cpu.load(Ordering::Acquire)
                    && proc.eevdf.needs_vruntime_place
                    && home_cpu < max_cpus()
                {
                    let rt_now_ns = sched_policy::rt_clock_now_ns(
                        kernel_core::time::monotonic_ns(),
                        kernel_core::get_ticks().saturating_mul(TICK_NS),
                    );
                    let _ = Self::place_running_fair_if_needed(&mut proc, home_cpu, rt_now_ns);
                }
                // Jump only across distinct non-empty `(lane, priority)` buckets
                // and match exact Arc identity so a stale recycled-PID zombie entry
                // in the same queue can never collide or panic.
                let old_slot = queue.iter_all_lanes().find_map(|(lane, prio, _)| {
                    queue
                        .entries
                        .get(&(lane, prio, pid))
                        .filter(|entry_pcb| Arc::ptr_eq(entry_pcb, &pcb))
                        .map(|_| (lane, prio))
                });
                let now_tick = kernel_core::get_ticks();
                let now_ns = now_tick.saturating_mul(TICK_NS);
                let mono_ns = kernel_core::time::monotonic_ns();
                let rt_now_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
                let desired_cls = Self::classify_task_lane_locked(
                    &proc, home_cpu, now_tick, now_ns, mono_ns, rt_now_ns, false, false,
                );
                let target_lane = match desired_cls {
                    Some(TaskLaneClassification::Blocked) => LANE_BLOCKED,
                    Some(TaskLaneClassification::Timed { .. }) => LANE_TIMED,
                    Some(TaskLaneClassification::Runnable) | None => LANE_RUNNABLE,
                };
                if let Some((old_lane, old_prio)) = old_slot {
                    let target_prio =
                        if old_prio != new_prio && !queue.contains_key_any_lane(new_prio, pid) {
                            new_prio
                        } else {
                            old_prio
                        };
                    if old_lane != target_lane || old_prio != target_prio {
                        if let Some(entry) =
                            queue.remove_for_migration_in_lane(old_lane, old_prio, &pid)
                        {
                            match queue.restore_migration_in_lane(
                                target_lane,
                                target_prio,
                                pid,
                                entry,
                            ) {
                                Ok(()) => {
                                    if let Some(TaskLaneClassification::Timed {
                                        sleep_tick,
                                        real_sleep_tick,
                                        sleep_mono_ns,
                                        throttle_ns,
                                        rt_ns,
                                    }) = desired_cls
                                    {
                                        if home_cpu < max_cpus() {
                                            let state = unsafe {
                                                &mut *PARKED_RECONCILE_STATE[home_cpu].0.get()
                                            };
                                            state.record_timed_watermark(
                                                sleep_tick,
                                                real_sleep_tick,
                                                sleep_mono_ns,
                                                throttle_ns,
                                                rt_ns,
                                            );
                                        }
                                    }
                                    Self::mark_queue_mutated(home_cpu);
                                    steal_hint::hint()
                                        .set_runnable_len(home_cpu, queue.runnable_len());
                                }
                                Err((_pid, entry)) => {
                                    let _ = queue
                                        .restore_migration_in_lane(old_lane, old_prio, pid, entry);
                                }
                            }
                        }
                    }
                }
                if home_cpu < max_cpus() {
                    LOCAL_NO_PEER_SEEN_SEQ[home_cpu]
                        .0
                        .store(0, Ordering::Release);
                }
                let runnable = matches!(proc.state, ProcessState::Ready | ProcessState::Running)
                    && !proc.is_sched_stopped();
                let is_self = process::current_pid() == Some(pid);
                Attempt::Done {
                    need_kick: runnable,
                    is_current_self: is_self,
                }
            });

            match attempt {
                Attempt::Retry => {
                    core::hint::spin_loop();
                }
                Attempt::Done {
                    need_kick,
                    is_current_self,
                } => {
                    if need_kick {
                        steal_hint::hint().publish_cpu(home_cpu);
                    }
                    if is_current_self || (need_kick && home_cpu == current_cpu_id()) {
                        current_cpu().set_need_resched();
                    } else if need_kick {
                        Self::arm_ready_cpu(home_cpu);
                    }
                    return;
                }
            }
        }
    }
    /// Post-switch tail for freshly entered Ring-0 kernel threads whose entry
    /// trampoline lands directly from `switch_context` (skipping `reschedule_now`'s
    /// resumed-task tail). Clears the outgoing task's `on_cpu` flag with IRQs disabled.
    pub fn finish_kthread_entry_tail() {
        interrupts::without_interrupts(|| {
            if !finish_pending_prev() {
                current_cpu().set_need_resched();
            }
        });
    }

    /// Place an actively running Fair/Idle entity that still has
    /// `needs_vruntime_place == true` AFTER consuming its elapsed execution
    /// delta, and immediately apply any accumulated `unplaced_fair_exec_ns` /
    /// `unplaced_fair_vruntime_ns`.
    ///
    /// Lock-free with respect to `READY_QUEUE`: reads ONLY the atomic
    /// `AVG_VRUNTIME_ATOMIC` / `IDLE_AVG_VRUNTIME_ATOMIC` mirrors (NEVER
    /// dereferencing `EEVDF_RQ_STATE[cpu]` without holding `READY_QUEUE[cpu]` —
    /// B3-01). Returns `true` if applying pending unplaced execution expired
    /// the freshly placed slice.
    #[inline]
    fn place_running_fair_if_needed(proc: &mut Process, cpu_id: usize, rt_now_ns: u64) -> bool {
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || !proc.eevdf.needs_vruntime_place
            || cpu_id >= max_cpus()
        {
            return false;
        }
        let pre_class = if proc.exec_ext().exec_pi_fallback_until_ns != 0 {
            Some(sched_policy::classify_task(proc.sched_policy, false))
        } else {
            dispatch_class(proc, cpu_id, rt_now_ns)
        };
        if !matches!(pre_class, Some(SchedClass::Fair | SchedClass::Idle)) {
            return false;
        }
        let target_avg = if pre_class == Some(SchedClass::Idle) {
            read_idle_avg_vruntime_atomic(cpu_id)
        } else {
            read_avg_vruntime_atomic(cpu_id)
        };
        proc.refresh_eevdf_weight();
        sched_policy::place_eevdf_and_apply_unplaced(proc, target_avg, false, TICK_NS)
    }

    /// Scan `entries` for any runnable Fair or `SCHED_IDLE` task (Linux 6.12
    /// `fair_sched_class` parity — B-M3-01 / A4-MINOR-03 / A5-MINOR-04), returning:
    /// - `Some(weight > 0)` immediately upon observing any runnable Fair/Idle task
    /// - `Some(0)` ONLY when every entry was acquired uncontended and none was runnable
    /// - `None` when any PCB `try_lock()` contended before finding runnable Fair/Idle load
    ///
    /// Uses `Process::is_runnable_fair_load_contributor_on_cpu` so active
    /// PI-boosted Fair/Idle fallback tasks during RT throttling ARE counted
    /// while physically parked, sleeping, stopped, and blocked tasks are excluded.
    fn scan_fair_load_in_queue(
        queue: &ReadyQueues,
        target_cpu: usize,
        now_tick: u64,
        rt_now_ns: u64,
    ) -> Option<u64> {
        let mut saw_contended = false;
        for (&(_lane, _prio, _pid), pcb) in queue
            .entries
            .range((LANE_RUNNABLE, 0, 0)..(LANE_TIMED, 0, 0))
        {
            match pcb.try_lock() {
                Some(proc) => {
                    if proc
                        .is_runnable_fair_load_contributor_on_cpu(target_cpu, now_tick, rt_now_ns)
                    {
                        return Some(proc.eevdf.weight.max(1));
                    }
                }
                None => {
                    saw_contended = true;
                }
            }
        }
        if saw_contended {
            None
        } else {
            Some(0)
        }
    }

    /// Collect the next batch (up to `contended.len()`) of contended PCBs from
    /// `queue`'s active runnable lane starting strictly after `after_key`
    /// without heap allocation so `query_task_rq_fair_load` can inspect
    /// arbitrarily many contended peers conclusively in `IF=1` process context
    /// AFTER releasing `READY_QUEUE` (M4-02 / A5-MINOR-05 / B5-M03).
    ///
    /// Returns:
    /// - `Ok(Some(weight))` if an uncontended runnable Fair/Idle task was found
    /// - `Ok(None)` if the iterator reached the end with 0 contended PCBs in this batch
    /// - `Err((n, reached_end))` with `n > 0` contended PCBs collected in `contended[..n]`
    fn scan_or_collect_contended_fair_load_batch(
        queue: &ReadyQueues,
        target_cpu: usize,
        now_tick: u64,
        rt_now_ns: u64,
        after_key: &mut Option<ReadyMapKey>,
        contended: &mut [Option<(ReadyMapKey, ProcessControlBlock)>],
    ) -> Result<Option<u64>, (usize, bool)> {
        use core::ops::Bound::{Excluded, Included};
        let mut n = 0usize;
        let bounds = match *after_key {
            Some((ap, apid)) => (
                Excluded((LANE_RUNNABLE, ap, apid)),
                Excluded((LANE_TIMED, 0, 0)),
            ),
            None => (
                Included((LANE_RUNNABLE, 0, 0)),
                Excluded((LANE_TIMED, 0, 0)),
            ),
        };
        for (&(_lane, prio, pid), pcb) in queue.entries.range(bounds) {
            let key = (prio, pid);
            match pcb.try_lock() {
                Some(proc) => {
                    *after_key = Some(key);
                    if proc
                        .is_runnable_fair_load_contributor_on_cpu(target_cpu, now_tick, rt_now_ns)
                    {
                        return Ok(Some(proc.eevdf.weight.max(1)));
                    }
                }
                None => {
                    if n < contended.len() {
                        contended[n] = Some((key, pcb.clone()));
                        n += 1;
                        *after_key = Some(key);
                    } else {
                        // Batch full with more entries remaining after `*after_key`.
                        return Err((n, false));
                    }
                }
            }
        }
        if n == 0 {
            Ok(None)
        } else {
            Err((n, true))
        }
    }

    /// Query a coherent snapshot of runnable Fair/Idle load on the runqueue
    /// currently owning `pid` (falling back to `fallback_cpu` when off-queue)
    /// for Linux 6.12-parity `sched_rr_get_interval(2)` (A3-MINOR-04 / B3-06 /
    /// B-M3-01 / C-M4 / A4-MINOR-03 / M4-02 / A5-MINOR-04 / A5-MINOR-05 / B5-M03).
    ///
    /// Strictly process context (`IF=1`, NEVER disables interrupts across
    /// `READY_QUEUE` acquisition), canonical `READY_QUEUE -> PCB` lock order on
    /// the fast path, `O(1)` early exit on the first runnable Fair/Idle task,
    /// bounded `try_lock` retries, followed by a cursor-batched,
    /// queue-mutation-sequence-revalidated outside-queue blocking PCB inspection
    /// handling arbitrarily many (>16) contended peers with zero heap allocation
    /// and zero fallback to stale published load or false `Some(0)`.
    pub fn query_task_rq_fair_load(pid: usize, fallback_cpu: usize) -> Option<u64> {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        if !interrupts::are_enabled() {
            return None;
        }
        const MAX_ATTEMPTS: usize = 64;
        const CONTENDED_CAP: usize = 16;
        const MAX_FALLBACK_ROUNDS: usize = 16;
        let mut last_target_cpu = fallback_cpu;
        for _ in 0..MAX_ATTEMPTS {
            let owned_cpu = steal_hint::hint().queue_cpu(pid);
            let target_cpu = owned_cpu.unwrap_or(fallback_cpu);
            last_target_cpu = target_cpu;
            if target_cpu >= max_cpus() {
                return Some(0);
            }
            let Some(queue_ref) = Self::ready_queue_for_cpu(target_cpu) else {
                return Some(0);
            };
            let now_tick = kernel_core::get_ticks();
            let now_ns = now_tick.saturating_mul(TICK_NS);
            let mono_ns = kernel_core::time::monotonic_ns();
            let rt_now_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
            let sample = {
                let mut queue = queue_ref.lock();
                if steal_hint::hint().queue_cpu(pid) != owned_cpu {
                    None
                } else {
                    let incomplete = Self::sync_runnable_index_locked(
                        &mut queue, target_cpu, now_tick, now_ns, mono_ns, rt_now_ns, true,
                    );
                    if incomplete {
                        None
                    } else {
                        Self::scan_fair_load_in_queue(&queue, target_cpu, now_tick, rt_now_ns)
                    }
                }
            };
            if let Some(load) = sample {
                return Some(load);
            }
            core::hint::spin_loop();
        }

        #[cfg(test)]
        QUERY_FAIR_LOAD_FALLBACK_ENTERED.store(true, Ordering::Release);

        // Conclusive process-context cursor-batched fallback (M4-02 / A5-MINOR-05 / B5-M03):
        // iterates arbitrarily many (>16) contended peers in 16-entry zero-alloc
        // batches while validating both `queue_cpu(pid)` ownership AND
        // `queue.mutation_seq` coherence across external blocking PCB locks.
        let mut contended: [Option<(ReadyMapKey, ProcessControlBlock)>; CONTENDED_CAP] =
            core::array::from_fn(|_| None);
        for _round in 0..MAX_FALLBACK_ROUNDS {
            let owned_cpu = steal_hint::hint().queue_cpu(pid);
            let target_cpu = owned_cpu.unwrap_or(last_target_cpu);
            last_target_cpu = target_cpu;
            if target_cpu >= max_cpus() {
                return Some(0);
            }
            let Some(queue_ref) = Self::ready_queue_for_cpu(target_cpu) else {
                return Some(0);
            };
            let mut after_key: Option<ReadyMapKey> = None;
            let mut expected_seq: Option<u64> = None;
            let mut restart_round = false;

            loop {
                let now_tick = kernel_core::get_ticks();
                let rt_now_ns = sched_policy::rt_clock_now_ns(
                    kernel_core::time::monotonic_ns(),
                    now_tick.saturating_mul(TICK_NS),
                );
                let batch_step = {
                    let mut queue = queue_ref.lock();
                    if steal_hint::hint().queue_cpu(pid) != owned_cpu {
                        restart_round = true;
                        Ok(None)
                    } else if let Some(seq) = expected_seq {
                        if queue.mutation_seq != seq {
                            restart_round = true;
                            Ok(None)
                        } else {
                            Self::scan_or_collect_contended_fair_load_batch(
                                &queue,
                                target_cpu,
                                now_tick,
                                rt_now_ns,
                                &mut after_key,
                                &mut contended,
                            )
                        }
                    } else {
                        let now_ns = now_tick.saturating_mul(TICK_NS);
                        let mono_ns = kernel_core::time::monotonic_ns();
                        let _ = Self::sync_runnable_index_locked(
                            &mut queue, target_cpu, now_tick, now_ns, mono_ns, rt_now_ns, true,
                        );
                        expected_seq = Some(queue.mutation_seq);
                        Self::scan_or_collect_contended_fair_load_batch(
                            &queue,
                            target_cpu,
                            now_tick,
                            rt_now_ns,
                            &mut after_key,
                            &mut contended,
                        )
                    }
                };
                if restart_round {
                    for slot in &mut contended {
                        let _ = slot.take();
                    }
                    break;
                }
                #[cfg(test)]
                QUERY_FAIR_LOAD_BATCH_COUNT.fetch_add(1, Ordering::AcqRel);
                match batch_step {
                    Ok(Some(load)) => return Some(load),
                    Ok(None) => {
                        // Reached end with zero contended peers in this final batch.
                        return Some(0);
                    }
                    Err((n_contended, reached_end)) => {
                        #[cfg(test)]
                        if !reached_end {
                            QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED.store(true, Ordering::Release);
                        }
                        let check_tick = kernel_core::get_ticks();
                        let check_rt_now = sched_policy::rt_clock_now_ns(
                            kernel_core::time::monotonic_ns(),
                            check_tick.saturating_mul(TICK_NS),
                        );
                        let mut positive_candidate: Option<(ReadyMapKey, u64)> = None;
                        for slot in contended.iter_mut().take(n_contended) {
                            if let Some((peer_key, pcb)) = slot.take() {
                                if positive_candidate.is_none() {
                                    let proc = pcb.lock();
                                    let peer_still_here = steal_hint::hint().queue_cpu(peer_key.1)
                                        == Some(target_cpu);
                                    if peer_still_here
                                        && proc.is_runnable_fair_load_contributor_on_cpu(
                                            target_cpu,
                                            check_tick,
                                            check_rt_now,
                                        )
                                    {
                                        positive_candidate =
                                            Some((peer_key, proc.eevdf.weight.max(1)));
                                    }
                                }
                            }
                        }
                        if let Some((peer_key, cand_load)) = positive_candidate {
                            // Revalidate target ownership and peer presence under
                            // `READY_QUEUE` after releasing the peer PCB guard so
                            // a migrated target never inherits its old queue's
                            // positive load (A6-MINOR-04).
                            let valid = {
                                let queue = queue_ref.lock();
                                steal_hint::hint().queue_cpu(pid) == owned_cpu
                                    && queue.contains_key_any_lane(peer_key.0, peer_key.1)
                            };
                            if valid {
                                return Some(cand_load);
                            }
                            break;
                        }
                        if reached_end {
                            // Revalidate queue ownership and mutation_seq before concluding 0!
                            let still_coherent = {
                                let queue = queue_ref.lock();
                                steal_hint::hint().queue_cpu(pid) == owned_cpu
                                    && expected_seq == Some(queue.mutation_seq)
                            };
                            if still_coherent {
                                return Some(0);
                            }
                            break;
                        }
                    }
                }
            }
        }
        // Exhausted all fallback rounds under extreme concurrent queue churn:
        // ONLY accept the published queued Fair/Idle load snapshot when queue
        // mutation sequence, wake sequence, tick, RT throttle state, AND target
        // CPU ownership all remain validated under `READY_QUEUE`; otherwise
        // return `None` rather than presenting stale load as coherent
        // (A7-MINOR-04 / B7-M02).
        let owned_cpu = steal_hint::hint().queue_cpu(pid);
        let target_cpu = owned_cpu.unwrap_or(last_target_cpu);
        if target_cpu < max_cpus() {
            if let Some(queue_ref) = Self::ready_queue_for_cpu(target_cpu) {
                let now_tick = kernel_core::get_ticks();
                let rt_now_ns = sched_policy::rt_clock_now_ns(
                    kernel_core::time::monotonic_ns(),
                    now_tick.saturating_mul(TICK_NS),
                );
                let rt_throttled = sched_policy::rt_bandwidth_is_throttled(target_cpu, rt_now_ns);
                let queue = queue_ref.lock();
                // SAFETY: `READY_QUEUE[target_cpu]` is held here.
                let snap = unsafe { *RQ_PUBLISHED_FAIR_LOAD[target_cpu].0.get() };
                if steal_hint::hint().queue_cpu(pid) == owned_cpu
                    && snap.valid
                    && snap.mutation_seq == queue.mutation_seq
                    && snap.wake_seq == steal_hint::hint().wake_seq(target_cpu)
                    && snap.tick == now_tick
                    && snap.rt_throttled == rt_throttled
                {
                    return Some(snap.load);
                }
            }
        }
        None
    }
}

/// Deterministic test-only hooks verifying fallback entry and multi-batch cursor
/// continuation (C5-m5 / C6-m2).
#[cfg(test)]
static QUERY_FAIR_LOAD_FALLBACK_ENTERED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static QUERY_FAIR_LOAD_BATCH_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// 初始化调度器
pub fn init() {
    // (force-init): pre-allocate the scheduler per-CPU statics BEFORE
    // register_timer_callback (below) wires on_clock_tick into the timer ISR.
    force_init_sched_locals();
    kernel_core::sched_domain::detect_and_register_current_cpu_topology(
        current_cpu_id(),
        current_cpu_id() as u32,
    );

    // 注册进程清理回调，确保进程终止时调度器同步更新
    process::register_cleanup_notifier(Scheduler::remove_process);

    // Register the transactional scheduler admission API. Reserve is
    // the sole fallible phase; commit/cancel mutate an already-backed slot.
    process::register_scheduler_admission(
        Scheduler::reserve_process,
        Scheduler::commit_reserved_process,
        Scheduler::cancel_reserved_process,
    );
    process::register_scheduler_try_commit(Scheduler::try_commit_reserved_process);

    // 注册定时器回调，让 arch 模块的定时器中断能调用调度器
    kernel_core::register_timer_callback(Scheduler::on_clock_tick)
        .expect("scheduler timer callback slots exhausted");

    // 注册重调度回调，让系统调用返回时能触发调度
    kernel_core::register_resched_callback(Scheduler::reschedule_now);
    kernel_core::scheduler_hook::register_fast_voluntary_yield_noop_callback(
        Scheduler::can_fast_voluntary_yield_noop,
    );
    kernel_core::scheduler_hook::register_sched_param_changed_callback(
        Scheduler::on_sched_param_changed,
    );
    kernel_core::scheduler_hook::register_kthread_entry_tail_callback(
        Scheduler::finish_kthread_entry_tail,
    );
    kernel_core::scheduler_hook::register_take_current_tick_debt_callback(take_current_tick_debt);
    kernel_core::scheduler_hook::register_peek_remote_tick_debt_callback(
        peek_remote_tick_debt_samples,
    );
    kernel_core::scheduler_hook::register_rq_fair_load_callback(Scheduler::query_task_rq_fair_load);

    // 注册信号恢复回调，让 SIGCONT 能正确恢复暂停的进程
    kernel_core::register_resume_callback(Scheduler::resume_stopped);

    // 1b: register the cross-CPU reschedule-kick so a signal-wake's Blocked->Ready flip
    // promptly re-selects the target on the (idle, non-empty-queue) CPU that owns it.
    kernel_core::register_kick_callback(Scheduler::kick_all_for_reschedule);
    // C3 repair 3 (#90): one reschedule IPI to one CPU, for wake kicks.
    kernel_core::wait_kick::register_cpu_kick(Scheduler::kick_cpu);
    // Wake-affine placement for freshly readied tasks (e.g. futex wakeups).
    kernel_core::wait_kick::register_wake_affine_hook(Scheduler::wake_affine_place_pid);
    // Synchronous (WF_SYNC) wake-affine placement for pipe / AF_UNIX IPC wakeups.
    kernel_core::wait_kick::register_wake_affine_sync_hook(Scheduler::wake_affine_place_pid_sync);

    klog_always!("Enhanced scheduler initialized");
    klog_always!("  Ready queue: per-CPU with work stealing (R69-1)");
    klog_always!("  Scheduling algorithm: EEVDF fair + strict SCHED_FIFO/SCHED_RR + hierarchical cgroup v2 CPU");
    klog_always!("  SMP kick: IPI wake on new work (R70-2)");
    klog_always!("  Context switch: Enabled with CR3 switching + Ring 3 IRETQ support");
}

#[cfg(test)]
mod exact_exec_integration_tests {
    extern crate std;

    use super::*;
    use kernel_core::cgroup::{self, CgroupControllers, CgroupLimits};
    use kernel_core::process::{Process, ProcessNameSnapshot};
    use std::sync::Mutex as StdMutex;

    static SCHED_INTEGRATION_LOCK: StdMutex<()> = StdMutex::new(());

    /// Scoped RAII fixture restoring per-CPU parked state, generation,
    /// `TICK_DEBT`, `CURRENT_PID`, RT bandwidth, and deferred cgroup debt
    /// trackers on both normal return and unwind (C-m1).
    struct SchedTestGuard {
        cpu: usize,
        saved_parked: bool,
        saved_gen: u64,
        saved_current_pid: Option<usize>,
        saved_avg_vruntime: i64,
        saved_avg_vruntime_atomic: i64,
        saved_idle_avg_vruntime: i64,
        saved_idle_avg_vruntime_atomic: i64,
        saved_published_fair_load: PublishedFairLoadSnapshot,
        saved_cpu_time_stats: process::CpuTimeStats,
    }

    impl SchedTestGuard {
        fn new(cpu: usize) -> Self {
            mm::publish_heap_budgets();
            cgroup::init();
            force_init_sched_locals();
            process::force_init_current_pid();
            let saved_parked = process::is_current_cpu_exec_parked(cpu);
            let saved_gen = CURRENT_GENERATION[cpu].load(Ordering::Acquire);
            let saved_current_pid = process::current_pid();
            let (saved_avg_vruntime, saved_idle_avg_vruntime, saved_published_fair_load) =
                if let Some(q) = Scheduler::ready_queue_for_cpu(cpu) {
                    let _ql = q.lock();
                    // SAFETY: `READY_QUEUE[cpu]` is held exclusively here.
                    let rq = unsafe { &*EEVDF_RQ_STATE[cpu].0.get() };
                    let pub_snap = unsafe { *RQ_PUBLISHED_FAIR_LOAD[cpu].0.get() };
                    (rq.avg_vruntime, rq.idle_avg_vruntime, pub_snap)
                } else {
                    (0, 0, PublishedFairLoadSnapshot::invalid())
                };
            let saved_avg_vruntime_atomic =
                EEVDF_AVG_VRUNTIME_ATOMIC[cpu].0.load(Ordering::Acquire);
            let saved_idle_avg_vruntime_atomic = EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[cpu]
                .0
                .load(Ordering::Acquire);
            let saved_cpu_time_stats = process::snapshot_cpu_time_stats(cpu);
            Self::clear_tick_debt(cpu);
            sched_policy::reset_rt_bandwidth_for_test();
            sched_policy::reset_deferred_cgroup_debt_for_test();
            Self {
                cpu,
                saved_parked,
                saved_gen,
                saved_current_pid,
                saved_avg_vruntime,
                saved_avg_vruntime_atomic,
                saved_idle_avg_vruntime,
                saved_idle_avg_vruntime_atomic,
                saved_published_fair_load,
                saved_cpu_time_stats,
            }
        }

        fn clear_tick_debt(cpu: usize) {
            if cpu < max_cpus() {
                // SAFETY: `SCHED_INTEGRATION_LOCK` serializes all tests in this module.
                unsafe {
                    *TICK_DEBT[cpu].0.get() = (0, 0, 0, 0);
                }
                TICK_DEBT_MIRROR_GEN[cpu].store(0, Ordering::Release);
                TICK_DEBT_MIRROR_PID[cpu].store(0, Ordering::Relaxed);
                TICK_DEBT_MIRROR_SAMPLES[cpu].store(0, Ordering::Relaxed);
                TICK_DEBT_PENDING[cpu].store(false, Ordering::Release);
                current_cpu().clear_sched_pending_flag(cpu_local::SCHED_FLAG_TICK_DEBT);
            }
        }
    }

    impl Drop for SchedTestGuard {
        fn drop(&mut self) {
            Self::clear_tick_debt(self.cpu);
            if let Some(q) = Scheduler::ready_queue_for_cpu(self.cpu) {
                let _ql = q.lock();
                // SAFETY: `READY_QUEUE[self.cpu]` is held exclusively here.
                let rq = unsafe { &mut *EEVDF_RQ_STATE[self.cpu].0.get() };
                rq.avg_vruntime = self.saved_avg_vruntime;
                rq.idle_avg_vruntime = self.saved_idle_avg_vruntime;
                *unsafe { &mut *RQ_PUBLISHED_FAIR_LOAD[self.cpu].0.get() } =
                    self.saved_published_fair_load;
            }
            EEVDF_AVG_VRUNTIME_ATOMIC[self.cpu]
                .0
                .store(self.saved_avg_vruntime_atomic, Ordering::Release);
            EEVDF_IDLE_AVG_VRUNTIME_ATOMIC[self.cpu]
                .0
                .store(self.saved_idle_avg_vruntime_atomic, Ordering::Release);
            process::restore_cpu_time_stats(self.cpu, self.saved_cpu_time_stats);
            process::set_current_cpu_exec_parked(self.cpu, self.saved_parked);
            CURRENT_GENERATION[self.cpu].store(self.saved_gen, Ordering::Release);
            process::set_current_pid(self.saved_current_pid);
            sched_policy::reset_rt_bandwidth_for_test();
            sched_policy::reset_deferred_cgroup_debt_for_test();
            QUERY_FAIR_LOAD_FALLBACK_ENTERED.store(false, Ordering::Release);
            QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED.store(false, Ordering::Release);
            QUERY_FAIR_LOAD_BATCH_COUNT.store(0, Ordering::Release);
        }
    }

    /// Unwind-safe RAII cgroup deletion guard for scheduler integration tests (C4-m2).
    struct CgroupCleanupGuard(u64);
    impl Drop for CgroupCleanupGuard {
        fn drop(&mut self) {
            let _ = cgroup::delete_cgroup(self.0);
        }
    }

    /// Unwind-safe RAII ready-queue entry + `steal_hint` cleanup guard (C4-m2).
    struct QueueEntryGuard {
        cpu: usize,
        prio: u8,
        pid: usize,
    }
    impl Drop for QueueEntryGuard {
        fn drop(&mut self) {
            if let Some(q) = Scheduler::ready_queue_for_cpu(self.cpu) {
                let mut queue = q.lock();
                for lane in [LANE_RUNNABLE, LANE_TIMED, LANE_BLOCKED] {
                    let (removed, retired) =
                        queue.remove_ordinary_in_lane(lane, self.prio, &self.pid);
                    drop(removed);
                    drop(retired);
                }
                steal_hint::hint().note_removed(self.pid, self.cpu, queue.runnable_len(), false);
            }
        }
    }

    /// Explicit test-binary callback fixture installer (C4-m2).
    fn install_sched_test_callbacks() {
        kernel_core::scheduler_hook::register_take_current_tick_debt_callback(
            take_current_tick_debt,
        );
        kernel_core::scheduler_hook::register_peek_remote_tick_debt_callback(
            peek_remote_tick_debt_samples,
        );
        kernel_core::scheduler_hook::register_rq_fair_load_callback(
            Scheduler::query_task_rq_fair_load,
        );
    }

    #[test]
    fn tick_switch_out_unplaced_fair_and_deferred_sys_tick_integration() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("sched integration cg");
        let _cg_guard = CgroupCleanupGuard(cg.id());
        cg.set_limit(CgroupLimits {
            cpu_max: Some((5_000, 100_000)),
            ..Default::default()
        })
        .expect("set quota");

        let pcb = Process::try_new_pcb(
            920_001,
            0,
            ProcessNameSnapshot::from_parts("sched_integ", ""),
            120,
        )
        .expect("sched integ pcb");

        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            proc.state = ProcessState::Running;
            proc.on_cpu.store(true, Ordering::Release);
            proc.eevdf.short_burst = false;
            let gen = proc.generation.max(1);
            proc.generation = gen;
            CURRENT_GENERATION[0].store(gen, Ordering::Release);
            process::set_current_pid(Some(proc.pid));

            // 1. Production `account_running_tick_locked_at` + `settle_switch_out_prev_locked_at`
            //    with unplaced Fair exec (300 us pre-weighted) -> tick at +600 us ->
            //    switch-out at +400 us (total exact 1.0 ms billed once, zero double-billing! C-M5).
            proc.eevdf.needs_vruntime_place = true;
            proc.exec_ext_mut().unplaced_fair_exec_ns = 300_000;
            proc.exec_ext_mut().unplaced_fair_vruntime_ns = 300_000;
            proc.eevdf.arm_exec(10_000_000);

            let (tick_budget, unplaced_exp, _rt_ts) =
                account_running_tick_locked_at(&mut proc, 0, 10, 10_600_000, false, 1);
            assert!(!unplaced_exp);
            assert!(!proc.eevdf.needs_vruntime_place);
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
            assert_eq!(tick_budget.charged_class, SchedClass::Fair);
            assert_eq!(cg.get_stats().cpu_time_ns, 600_000);
            assert_eq!(cg.get_stats().cpu_system_ns, 600_000);
            assert_eq!(proc.cpu_time, 0);
            assert_eq!(proc.pending_sys_samples, 1);

            let sw_budget =
                settle_switch_out_prev_locked_at(&mut proc, 0, 11_000_000, 11_000_000, false)
                    .expect("switch-out settles remaining 400 us");
            assert_eq!(sw_budget.charged_class, SchedClass::Fair);
            assert_eq!(proc.cpu_time, 1);
            assert_eq!(proc.sys_ticks, 1);
            assert_eq!(proc.pending_sys_samples, 0);
            assert_eq!(cg.get_stats().cpu_time_ns, 1_000_000);
            assert_eq!(cg.get_stats().cpu_system_ns, 600_000);
            assert_eq!(cg.get_stats().cpu_user_ns, 400_000);

            // Second switch-out settlement at identical timestamp adds ZERO (no double charge).
            assert!(
                settle_switch_out_prev_locked_at(&mut proc, 0, 11_000_000, 11_000_000, false)
                    .is_none()
            );
            assert_eq!(cg.get_stats().cpu_time_ns, 1_000_000);

            // 2. Production `settle_self_exec_locked_at` wiring with `ActiveUnclocked`
            //    + deferred Ring-0 tick in `TICK_DEBT[0]` (A3-MINOR-02 / C-M2 / C-M5):
            //    proves `process.rs` consumes `take_current_tick_debt_for_self` and
            //    applies the `ActiveUnclocked` 1 ms fallback when establishing baseline!
            proc.eevdf.exec_clock_state = sched_policy::ExecClockState::ActiveUnclocked;
            proc.eevdf.exec_start_ns = 0;
            defer_current_tick(proc.pid, false, 1);
            assert!(TICK_DEBT_PENDING[0].load(Ordering::Acquire));
            process::settle_self_exec_locked_at(
                &mut proc,
                0,
                15_000_000,
                15_000_000,
                sched_policy::ExecDisarmMode::Park,
            );
            assert!(
                !TICK_DEBT_PENDING[0].load(Ordering::Acquire),
                "settle_self_exec_locked_at must consume per-CPU TICK_DEBT via registered callback"
            );
            assert!(proc.eevdf.is_exec_parked());
            assert!(process::is_current_cpu_exec_parked(0));
            assert_eq!(proc.cpu_time, 2);
            assert_eq!(proc.sys_ticks, 2);
            assert_eq!(cg.get_stats().cpu_time_ns, 2_000_000);

            // Resume clears parked state cleanly (C-m1).
            sched_policy::arm_task_exec(&mut proc, 0, 16_000_000, 16_000_000);
            process::set_current_cpu_exec_parked(0, false);
            assert!(!process::is_current_cpu_exec_parked(0));

            // 3. Runnable `drain_runnable_tick_debt_locked_at` crossing an RT boundary
            //    [99.6 ms, 100.4 ms] with coarse tick = 100 ms (A3-MAJOR-01 / B3-02):
            //    MUST charge exact 400 us into new RT period [100 ms, 200 ms), NOT 0 ns!
            sched_policy::set_rt_runtime_us(50_000).expect("50 ms rt runtime");
            sched_policy::set_rt_period_us(100_000).expect("100 ms rt period");
            assert!(!sched_policy::rt_bandwidth_account(
                0,
                0,
                SchedClass::RealTime,
                49_600_000
            ));
            proc.sched_policy = sched_policy::SCHED_FIFO;
            proc.sched_rt_priority = 50;
            proc.priority = 50;
            proc.dynamic_priority = 50;
            sched_policy::arm_task_exec(&mut proc, 0, 99_600_000, 99_600_000);
            let (debt_budget, _) =
                drain_runnable_tick_debt_locked_at(&mut proc, 0, 100, 100_400_000, 0, 1);
            assert_eq!(debt_budget.charged_class, SchedClass::RealTime);
            // Exhausting remaining 49.6 ms in [100 ms, 200 ms) hits 50.0 ms iff exact 400 us landed!
            assert!(
                !sched_policy::rt_bandwidth_account(
                    0,
                    150_000_000,
                    SchedClass::RealTime,
                    49_599_999
                ),
                "49_599_999 ns + 400_000 ns = 49_999_999 ns must stay 1 ns below 50 ms limit"
            );
            assert!(
                sched_policy::rt_bandwidth_account(0, 150_000_001, SchedClass::RealTime, 1),
                "runnable tick-debt drain must charge exact 400 us to new RT period using monotonic clock"
            );
        }
    }

    #[test]
    fn place_running_fair_is_lock_free_under_concurrent_ready_queue_mutations() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);

        let pcb = Process::try_new_pcb(
            920_002,
            0,
            ProcessNameSnapshot::from_parts("conc_place", ""),
            120,
        )
        .expect("conc place pcb");

        // Bounded-timeout mpsc handshake (C4-m1 / C5-m5): the worker acquires
        // `READY_QUEUE[0]` EXCLUSIVELY, updates `EEVDF_RQ_STATE[0]` + atomic
        // mirror, signals `locked_tx`, and HOLDS `READY_QUEUE[0]` until the
        // reader completes `place_running_fair_if_needed` and sends on
        // `release_tx`. Any blocking `READY_QUEUE[0]` acquisition inside
        // `place_running_fair_if_needed` times out cleanly in <= 2s instead of
        // deadlocking the test runner!
        let (locked_tx, locked_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let stop = std::sync::Arc::new(AtomicBool::new(false));

        struct WorkerJoinGuard {
            stop: std::sync::Arc<AtomicBool>,
            release_tx: Option<std::sync::mpsc::Sender<()>>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for WorkerJoinGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                // Dropping `release_tx` unblocks any waiting `release_rx.recv_timeout`.
                let _ = self.release_tx.take();
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }

        let stop_w = stop.clone();
        let writer = std::thread::spawn(move || {
            let queue_ref = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
            let mut v = 10_000_000i64;
            for _ in 0..64 {
                if stop_w.load(Ordering::Acquire) {
                    break;
                }
                let _q = queue_ref.lock();
                // SAFETY: `READY_QUEUE[0]` is held exclusively here.
                let rq = unsafe { &mut *EEVDF_RQ_STATE[0].0.get() };
                v = v.wrapping_add(1_000);
                rq.avg_vruntime = v;
                advance_avg_vruntime_atomic(0, v);
                if locked_tx.send(()).is_err() {
                    break;
                }
                // Keep READY_QUEUE[0] held UNTIL reader finishes lock-free placement!
                if release_rx
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .is_err()
                {
                    break;
                }
                drop(_q);
            }
        });
        let mut join_guard = WorkerJoinGuard {
            stop: stop.clone(),
            release_tx: Some(release_tx),
            handle: Some(writer),
        };

        for _ in 0..64 {
            locked_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("worker must acquire READY_QUEUE[0] within 2s");
            {
                let mut proc = pcb.lock();
                proc.state = ProcessState::Running;
                proc.eevdf.needs_vruntime_place = true;
                proc.exec_ext_mut().unplaced_fair_exec_ns = 10_000;
                proc.exec_ext_mut().unplaced_fair_vruntime_ns = 10_000;
                let _ = Scheduler::place_running_fair_if_needed(&mut proc, 0, 10_000_000);
                assert!(!proc.eevdf.needs_vruntime_place);
                assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
                assert!(proc.eevdf.vruntime >= 10_001_000);
            }
            join_guard
                .release_tx
                .as_ref()
                .expect("release channel open")
                .send(())
                .expect("release worker");
        }
        stop.store(true, Ordering::Release);
        let _ = join_guard.release_tx.take();
        if let Some(h) = join_guard.handle.take() {
            h.join().expect("join writer");
        }
    }

    #[test]
    fn query_task_rq_fair_load_handles_populated_idle_contended_and_migrated_queues() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard0 = SchedTestGuard::new(0);
        let _guard1 = SchedTestGuard::new(1);

        // 1. Empty queue returns coherent Some(0).
        assert_eq!(Scheduler::query_task_rq_fair_load(30_010, 0), Some(0));

        // 2. Populated SCHED_IDLE-only queue returns nonzero load (Linux 6.12 parity — B-M3-01).
        let idle_pcb = Process::try_new_pcb(
            30_011,
            0,
            ProcessNameSnapshot::from_parts("rq_idle", ""),
            139,
        )
        .expect("idle pcb");
        {
            let mut p = idle_pcb.lock();
            p.sched_policy = sched_policy::SCHED_IDLE;
            p.state = ProcessState::Ready;
            p.refresh_eevdf_weight();
        }
        let q1 = Scheduler::ready_queue_for_cpu(1).expect("rq 1");
        let _entry_guard = {
            let mut queue = q1.lock();
            queue
                .bucket_mut(139)
                .try_insert(30_011, idle_pcb.clone())
                .expect("insert idle task");
            steal_hint::hint().note_enqueued(30_011, 1, queue.len());
            QueueEntryGuard {
                cpu: 1,
                prio: 139,
                pid: 30_011,
            }
        };

        // Migrated task with stale `last_cpu = 0` (empty) but `queue_cpu == 1` (populated):
        // MUST resolve CPU 1 and report nonzero SCHED_IDLE weight (A3-MINOR-04 / B-M3-01 / C-M4)!
        assert_eq!(
            Scheduler::query_task_rq_fair_load(30_011, 0),
            Some(sched_policy::SCHED_IDLE_WEIGHT)
        );

        // 3a. Contended PCB on sole runnable Fair/Idle task MUST return `None`
        //     from fast-path `scan_fair_load_in_queue`, NOT false `Some(0)` (A3-MINOR-04 / C-M4)!
        {
            let _held_pcb = idle_pcb.lock();
            let queue = q1.lock();
            assert_eq!(Scheduler::scan_fair_load_in_queue(&queue, 1, 0, 0), None);
        }

        // 3b. Sleeping target sharing CPU 1 with a transiently contended runnable
        //     peer MUST deterministically enter fallback (signaled via
        //     `QUERY_FAIR_LOAD_FALLBACK_ENTERED`, zero fixed sleep — C5-m5) and
        //     obtain conclusive nonzero peer load (never false 0 — M4-02)!
        QUERY_FAIR_LOAD_FALLBACK_ENTERED.store(false, Ordering::Release);
        let (locked_tx, locked_rx) = std::sync::mpsc::channel::<()>();
        let peer_for_thread = idle_pcb.clone();
        let holder = std::thread::spawn(move || {
            let _held = peer_for_thread.lock();
            let _ = locked_tx.send(());
            let start = std::time::Instant::now();
            while !QUERY_FAIR_LOAD_FALLBACK_ENTERED.load(Ordering::Acquire)
                && start.elapsed() < std::time::Duration::from_secs(2)
            {
                std::thread::yield_now();
            }
        });
        locked_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("holder locked peer");
        let queried = Scheduler::query_task_rq_fair_load(30_012, 1);
        holder.join().expect("join peer holder");
        assert!(
            QUERY_FAIR_LOAD_FALLBACK_ENTERED.load(Ordering::Acquire),
            "contended peer test must deterministically exercise fallback path (C5-m5)"
        );
        assert_eq!(
            queried,
            Some(sched_policy::SCHED_IDLE_WEIGHT),
            "sleeping task with contended runnable peer must receive nonzero peer load"
        );

        // 3c. >16 simultaneously contended peers (20 peers: 19 non-Fair RT +
        //     20th runnable Fair peer): cursor-batched fallback MUST traverse
        //     beyond batch 1 (16 entries) and report exact Fair peer weight
        //     without relying on stale RQ_PUBLISHED_FAIR_LOAD (A5-MINOR-05 / B5-M03)!
        drop(_entry_guard);
        let mut peer_pcbs = alloc::vec::Vec::new();
        let mut peer_guards = alloc::vec::Vec::new();
        for idx in 0..20usize {
            let ppid = 30_100 + idx;
            let prio = if idx < 19 { 10u8 } else { 120u8 };
            let pcb =
                Process::try_new_pcb(ppid, 0, ProcessNameSnapshot::from_parts("peer20", ""), prio)
                    .expect("peer20 pcb");
            {
                let mut p = pcb.lock();
                if idx < 19 {
                    p.sched_policy = sched_policy::SCHED_FIFO;
                    p.sched_rt_priority = 50;
                    p.state = ProcessState::Ready;
                } else {
                    p.sched_policy = sched_policy::SCHED_OTHER;
                    p.nice = 0;
                    p.state = ProcessState::Ready;
                    p.refresh_eevdf_weight();
                }
            }
            {
                let mut queue = q1.lock();
                queue
                    .bucket_mut(prio)
                    .try_insert(ppid, pcb.clone())
                    .expect("insert peer20");
                steal_hint::hint().note_enqueued(ppid, 1, queue.len());
            }
            peer_guards.push(QueueEntryGuard {
                cpu: 1,
                prio,
                pid: ppid,
            });
            peer_pcbs.push(pcb);
        }
        QUERY_FAIR_LOAD_FALLBACK_ENTERED.store(false, Ordering::Release);
        QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED.store(false, Ordering::Release);
        QUERY_FAIR_LOAD_BATCH_COUNT.store(0, Ordering::Release);
        let (all_locked_tx, all_locked_rx) = std::sync::mpsc::channel::<()>();
        let peers_for_holder = peer_pcbs.clone();
        let holder20 = std::thread::spawn(move || {
            let mut guards = alloc::vec::Vec::with_capacity(peers_for_holder.len());
            for p in &peers_for_holder {
                guards.push(p.lock());
            }
            let _ = all_locked_tx.send(());
            // Hold ALL 20 locks until the fallback has collected a FULL first
            // batch with `reached_end == false` (C6-m2), proving cursor
            // continuation across >= 2 batches!
            let start = std::time::Instant::now();
            while !QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED.load(Ordering::Acquire)
                && start.elapsed() < std::time::Duration::from_secs(2)
            {
                std::thread::yield_now();
            }
            drop(guards);
        });
        all_locked_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("holder20 locked all 20 peers");
        let queried20 = Scheduler::query_task_rq_fair_load(30_199, 1);
        holder20.join().expect("join holder20");
        assert!(
            QUERY_FAIR_LOAD_MULTI_BATCH_ENTERED.load(Ordering::Acquire),
            "20-peer fallback test must collect a full first batch before releasing locks (C6-m2)"
        );
        assert!(
            QUERY_FAIR_LOAD_BATCH_COUNT.load(Ordering::Acquire) >= 2,
            "fallback must scan at least two batches across >16 contended peers (C6-m2)"
        );
        assert_eq!(
            queried20,
            Some(sched_policy::NICE_0_LOAD),
            "cursor-batched fallback must discover the 20th contended runnable Fair peer (A5-MINOR-05 / B5-M03)"
        );
        drop(peer_guards);
        drop(peer_pcbs);

        // 4. Physically parked Fair task (`on_cpu == true`, `ExecClockState::Parked`)
        //    on an otherwise empty queue MUST NOT contribute runnable load (A4-MINOR-03)!
        let parked_pcb = Process::try_new_pcb(
            30_013,
            0,
            ProcessNameSnapshot::from_parts("rq_parked", ""),
            120,
        )
        .expect("parked pcb");
        {
            let mut p = parked_pcb.lock();
            p.state = ProcessState::Running;
            p.on_cpu.store(true, Ordering::Release);
            p.eevdf.park_exec();
            assert!(!p.is_runnable_fair_load_contributor_on_cpu(1, 0, 0));
        }
        let _parked_guard = {
            let mut queue = q1.lock();
            queue
                .bucket_mut(120)
                .try_insert(30_013, parked_pcb.clone())
                .expect("insert parked task");
            steal_hint::hint().note_enqueued(30_013, 1, queue.len());
            QueueEntryGuard {
                cpu: 1,
                prio: 120,
                pid: 30_013,
            }
        };
        assert_eq!(
            Scheduler::query_task_rq_fair_load(30_013, 1),
            Some(0),
            "parked Fair task must not contribute runnable Fair load"
        );
        drop(_parked_guard);

        // 5. PI-boosted Fair task running in Fair fallback during RT bandwidth
        //    throttling MUST contribute runnable Fair load (A5-MINOR-04)!
        {
            struct RtParamRestore(i64, u64);
            impl Drop for RtParamRestore {
                fn drop(&mut self) {
                    let _ = sched_policy::set_rt_period_us(self.1);
                    let _ = sched_policy::set_rt_runtime_us(self.0);
                }
            }
            let _rt_restore = RtParamRestore(
                sched_policy::get_rt_runtime_us(),
                sched_policy::get_rt_period_us(),
            );
            const PI_CPU: usize = 7;
            const BASE_NS: u64 = 1_000_000_000_000;
            sched_policy::set_rt_runtime_us(50_000).expect("50 ms runtime");
            sched_policy::set_rt_period_us(100_000).expect("100 ms period");
            assert!(sched_policy::rt_bandwidth_account(
                PI_CPU,
                BASE_NS,
                sched_policy::SchedClass::RealTime,
                50_000_000
            ));
            let pi_pcb = Process::try_new_pcb(
                30_014,
                0,
                ProcessNameSnapshot::from_parts("rq_pi_fb", ""),
                120,
            )
            .expect("pi fallback pcb");
            {
                let mut p = pi_pcb.lock();
                p.sched_policy = sched_policy::SCHED_OTHER;
                p.nice = 0;
                p.state = ProcessState::Ready;
                p.last_cpu = PI_CPU as u8;
                p.refresh_eevdf_weight();
                let _ = p.pi_boosts.try_insert(
                    (1, 0x9000),
                    sched_policy::PiPriority::new(sched_policy::SchedClass::RealTime, 20),
                );
                p.recompute_effective_priority();
                assert_eq!(p.sched_class(), sched_policy::SchedClass::RealTime);
                // While PI_CPU RT bandwidth is throttled (rt_now = BASE_NS + 10 ms < BASE_NS + 100 ms),
                // dispatch_class falls back to Fair -> MUST count as runnable Fair load!
                assert!(p.is_runnable_fair_load_contributor_on_cpu(
                    PI_CPU,
                    10,
                    BASE_NS + 10_000_000
                ));
                // After replenishment (rt_now = BASE_NS + 100 ms), it runs as RT -> NOT Fair load!
                assert!(!p.is_runnable_fair_load_contributor_on_cpu(
                    PI_CPU,
                    100,
                    BASE_NS + 100_000_000
                ));
            }
        }
        assert_eq!(Scheduler::query_task_rq_fair_load(30_011, 1), Some(0));
    }

    #[test]
    fn unplaced_running_fair_tick_preserves_historical_weight_split_before_placement() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        mm::publish_heap_budgets();
        cgroup::init();

        let cg = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("unplaced cg");
        let _cg_guard = CgroupCleanupGuard(cg.id());
        let scale_init =
            cgroup::effective_cpu_weight_scale_blocking(cg.id()).expect("initial scale");
        let gen_init = cgroup::cpu_weight_generation();

        let pcb = Process::try_new_pcb(
            30_020,
            0,
            ProcessNameSnapshot::from_parts("unpl_tick", ""),
            120,
        )
        .expect("unplaced tick pcb");
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg.id();
            proc.state = ProcessState::Running;
            proc.last_cpu = 0;
            proc.on_cpu.store(true, Ordering::Release);
            proc.nice = 0;
            proc.eevdf.short_burst = false;
            proc.apply_eevdf_weight_scale(scale_init, gen_init);
            assert_eq!(proc.eevdf.weight, sched_policy::NICE_0_LOAD);
            proc.eevdf.needs_vruntime_place = true;
            proc.eevdf.arm_exec(10_000_000);
        }

        // Publish weight 100 -> 200 at midpoint 10.4 ms while task is unplaced
        // (simulating owner tick arriving before subtree sweep reaches PCB).
        cg.set_limit_with_clock(
            cgroup::CgroupLimits {
                cpu_weight: Some(200),
                ..Default::default()
            },
            || (10_400_000, 10_000_000),
        )
        .expect("publish weight 200");

        // Set deterministic runqueue avg_vruntime = 50_000_000 for placement.
        {
            let q0 = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
            let _ql = q0.lock();
            let rq = unsafe { &mut *EEVDF_RQ_STATE[0].0.get() };
            rq.avg_vruntime = 50_000_000;
            EEVDF_AVG_VRUNTIME_ATOMIC[0]
                .0
                .store(50_000_000, Ordering::Release);
        }

        // Owner tick at 10.8 ms settles [10.0, 10.8] BEFORE placement:
        // 400 us @ w=1024 (400_000) + 400 us @ w=2048 (200_000) = EXACT 600_000 ns
        // (NOT 400_000 ns from premature refresh before settlement — A6-MAJOR-03 / B6-05)!
        {
            let mut proc = pcb.lock();
            let (_budget, _unplaced_exp, _rt) =
                account_running_tick_locked_at(&mut proc, 0, 10, 10_800_000, true, 1);
            assert!(!proc.eevdf.needs_vruntime_place);
            assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
            assert_eq!(
                proc.eevdf.weight,
                sched_policy::effective_fair_weight(sched_policy::SCHED_OTHER, 0, 200)
            );
            assert_eq!(
                proc.eevdf.vruntime,
                50_000_000 + 600_000,
                "unplaced running tick crossing midpoint weight change must charge exact 600_000 ns before placement (A6-MAJOR-03 / B6-05)"
            );
        }
    }

    #[test]
    fn blocked_active_tick_and_debt_drain_preserve_historical_weight_split_before_placement() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let stats_before = process::snapshot_cpu_time_stats(0);
        {
            let _guard = SchedTestGuard::new(0);
            mm::publish_heap_budgets();
            cgroup::init();

            let cg = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU)
                .expect("blocked active cg");
            let _cg_guard = CgroupCleanupGuard(cg.id());
            let scale_init =
                cgroup::effective_cpu_weight_scale_blocking(cg.id()).expect("initial scale");
            let gen_init = cgroup::cpu_weight_generation();

            let pcb_tick = Process::try_new_pcb(
                30_021,
                0,
                ProcessNameSnapshot::from_parts("blk_tick", ""),
                120,
            )
            .expect("blocked tick pcb");
            let pcb_debt = Process::try_new_pcb(
                30_022,
                0,
                ProcessNameSnapshot::from_parts("blk_debt", ""),
                120,
            )
            .expect("blocked debt pcb");
            for (pcb, state) in [
                (&pcb_tick, ProcessState::Blocked),
                (&pcb_debt, ProcessState::Stopped),
            ] {
                let mut proc = pcb.lock();
                proc.cgroup_id = cg.id();
                proc.state = state;
                proc.last_cpu = 0;
                proc.on_cpu.store(true, Ordering::Release);
                proc.nice = 0;
                proc.eevdf.short_burst = false;
                proc.apply_eevdf_weight_scale(scale_init, gen_init);
                assert_eq!(proc.eevdf.weight, sched_policy::NICE_0_LOAD);
                proc.eevdf.needs_vruntime_place = true;
                proc.eevdf.arm_exec(10_000_000);
            }

            // Publish weight 100 -> 200 at midpoint 10.4 ms while both blocked/stopped
            // physically active tasks are unplaced.
            cg.set_limit_with_clock(
                cgroup::CgroupLimits {
                    cpu_weight: Some(200),
                    ..Default::default()
                },
                || (10_400_000, 10_000_000),
            )
            .expect("publish weight 200");

            {
                let q0 = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
                let _ql = q0.lock();
                let rq = unsafe { &mut *EEVDF_RQ_STATE[0].0.get() };
                rq.avg_vruntime = 50_000_000;
                EEVDF_AVG_VRUNTIME_ATOMIC[0]
                    .0
                    .store(50_000_000, Ordering::Release);
            }

            // Path 1: blocked physically-active clock tick at 10.8 ms -> exact 600_000 ns
            // (400 us @ w=1024 + 400 us @ w=2048), NOT 400_000 ns (A7-MAJOR-03 / B7-03 / C7-M3).
            {
                let mut proc = pcb_tick.lock();
                let (_rt, _exp) = settle_blocked_active_clock_tick_locked_at(
                    &mut proc, 0, 10_800_000, 10_000_000, 0, 1,
                );
                assert!(!proc.eevdf.needs_vruntime_place);
                assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
                assert_eq!(
                    proc.eevdf.vruntime,
                    50_000_000 + 600_000,
                    "blocked-active clock tick must settle historical weight split before placement"
                );
            }

            // Path 2: stopped physically-active tick-debt drain at 10.8 ms -> exact 600_000 ns!
            {
                let mut proc = pcb_debt.lock();
                let (_dl, _exp) = settle_blocked_active_tick_debt_locked_at(
                    &mut proc, 0, 10_800_000, 10_000_000, 0, 1,
                );
                assert!(!proc.eevdf.needs_vruntime_place);
                assert_eq!(proc.exec_ext().unplaced_fair_exec_ns, 0);
                assert_eq!(
                    proc.eevdf.vruntime,
                    50_000_000 + 600_000,
                    "blocked-active debt drain must settle historical weight split before placement"
                );
            }

            // Exercise per-CPU time counter mutation so we verify `SchedTestGuard::drop` restores it (C7-m1).
            process::note_cpu_system_ticks(0, 7);
            process::note_cpu_user_ticks(0, 3, false);
        }
        assert_eq!(
            process::snapshot_cpu_time_stats(0),
            stats_before,
            "SchedTestGuard must restore PER_CPU_TIME_STATS on drop (C7-m1)"
        );
    }

    #[test]
    fn multi_migration_production_tick_debt_peek_deduplicates_user_and_sys_samples() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();
        mm::publish_heap_budgets();
        cgroup::init();

        let cg_src = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg src");
        let _g_src = CgroupCleanupGuard(cg_src.id());
        let cg_mid = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg mid");
        let _g_mid = CgroupCleanupGuard(cg_mid.id());
        let cg_dst = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg dst");
        let _g_dst = CgroupCleanupGuard(cg_dst.id());

        let pcb = Process::try_new_pcb(
            30_030,
            0,
            ProcessNameSnapshot::from_parts("mig_peek", ""),
            120,
        )
        .expect("mig peek pcb");
        let gen = pcb.lock().generation;
        {
            let mut proc = pcb.lock();
            proc.cgroup_id = cg_src.id();
            proc.state = ProcessState::Running;
            proc.last_cpu = 0;
            proc.on_cpu.store(true, Ordering::Release);
            proc.eevdf.arm_exec(20_000_000);
        }

        // Seed real `TICK_DEBT` mirror on CPU 0 with 1 deferred user sample + 1 deferred sys sample
        // (matching production `record_tick_debt` mirror layout — C7-M5).
        unsafe {
            *TICK_DEBT[0].0.get() = (30_030, gen, 1, 1);
        }
        TICK_DEBT_MIRROR_PID[0].store(30_030, Ordering::Relaxed);
        TICK_DEBT_MIRROR_SAMPLES[0].store((1u64 << 32) | 1u64, Ordering::Relaxed);
        TICK_DEBT_MIRROR_GEN[0].store(gen, Ordering::Release);
        TICK_DEBT_PENDING[0].store(true, Ordering::Release);
        assert_eq!(peek_remote_tick_debt_samples(0, 30_030, gen), (1, 1));

        // Migration 1 (`cg_src` -> `cg_mid`): remote settlement produces 1 ms unclassified
        // in `cg_src`. Production `take_cgroup_debts_locked` peeks `(1, 1)` -> allocates
        // 1 ms sys (`avail_peek_sys` consumes 1 sys sample) and records
        // `mode_peeked_sys_samples = 1, mode_peeked_user_samples = 0`!
        let snap1 = {
            let mut proc = pcb.lock();
            assert_eq!(
                sched_policy::settle_remote_exec_locked(
                    &mut proc, 21_000_000, 21_000_000, TICK_NS, false
                ),
                Some(0)
            );
            let s = process::take_cgroup_debts_locked(&mut proc);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 1);
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 0);
            proc.cgroup_id = cg_mid.id();
            s
        };
        process::flush_cgroup_debt_snapshot(snap1, 21_000_000);
        let src_stats = cg_src.get_stats();
        assert_eq!(src_stats.cpu_time_ns, 1_000_000);
        assert_eq!(src_stats.cpu_system_ns, 1_000_000);
        assert_eq!(src_stats.cpu_user_ns, 0);

        // Migration 2 (`cg_mid` -> `cg_dst`) BEFORE owner drains `TICK_DEBT`:
        // remote settlement produces 1 ms unclassified in `cg_mid`.
        // Production `take_cgroup_debts_locked` peeks `(1, 1)` again, deducts
        // `mode_peeked_sys_samples == 1` -> `avail_peek_sys == 0, avail_peek_user == 1`!
        // Therefore `cg_mid` MUST receive 1 ms USER (NEVER reusing the already-consumed
        // sys sample!) and `mode_peeked_user_samples` increments to `1`!
        let snap2 = {
            let mut proc = pcb.lock();
            assert_eq!(
                sched_policy::settle_remote_exec_locked(
                    &mut proc, 22_000_000, 22_000_000, TICK_NS, false
                ),
                Some(0)
            );
            let s = process::take_cgroup_debts_locked(&mut proc);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 1);
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 1);
            proc.cgroup_id = cg_dst.id();
            s
        };
        process::flush_cgroup_debt_snapshot(snap2, 22_000_000);
        let mid_stats = cg_mid.get_stats();
        assert_eq!(mid_stats.cpu_time_ns, 1_000_000);
        assert_eq!(
            mid_stats.cpu_system_ns, 0,
            "second migration must NOT reuse sys sample already consumed by first migration (C7-M5)"
        );
        assert_eq!(mid_stats.cpu_user_ns, 1_000_000);

        // Owner finally drains `TICK_DEBT` `(1 user, 1 sys)` at 22.0 ms (zero physical delta)
        // via production `settle_current_exec_locked_with_samples`:
        // - Task ticks receive the full raw `(1 user, 1 sys)` (`sys_ticks == 1, user_ticks == 1`)!
        // - Both `mode_peeked_user_samples` and `mode_peeked_sys_samples` deduct cleanly to 0 (B7-05 / C7-M5)!
        // - `cg_dst` receives 0 spurious mode attribution!
        {
            let (u_debt, s_debt) = take_current_tick_debt(30_030, gen);
            assert_eq!((u_debt, s_debt), (1, 1));
            let mut proc = pcb.lock();
            let _ = sched_policy::settle_current_exec_locked_with_samples(
                &mut proc,
                0,
                22_000_000,
                22_000_000,
                TICK_NS,
                u_debt,
                s_debt,
                sched_policy::ExecDisarmMode::KeepArmed,
            );
            assert_eq!(proc.cpu_time, 2);
            assert_eq!(proc.sys_ticks_u64(), 1);
            assert_eq!(proc.user_ticks(), 1);
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 0);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 0);

            // Subsequent fresh 1 ms sys execution in `cg_dst` MUST NOT have its
            // sys sample eaten by any stale peek counter (B7-05)!
            let _ = sched_policy::settle_current_exec_locked_with_samples(
                &mut proc,
                0,
                23_000_000,
                23_000_000,
                TICK_NS,
                0,
                1,
                sched_policy::ExecDisarmMode::Disarm,
            );
        }
        let dst_stats = cg_dst.get_stats();
        assert_eq!(dst_stats.cpu_time_ns, 1_000_000);
        assert_eq!(dst_stats.cpu_system_ns, 1_000_000);
        assert_eq!(dst_stats.cpu_user_ns, 0);

        // C8-M4: Also exercise the EXACT production migration helper
        // `process::settle_exec_for_cgroup_migrate_locked_at` (`defer_cgroup_for_blocking_flush = true`)
        // across two consecutive migrations (`cg_src2` -> `cg_mid2` -> `cg_dst2`),
        // verifying `cpu_quota_debt_ns == 1_000_000` and
        // `cpu_quota_unclassified_debt_ns == 1_000_000` before `take_cgroup_debts_locked`,
        // exact snapshot split, flush, and non-duplicated `(sys, user)` attribution!
        let cg_src2 = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg src2");
        let _g_src2 = CgroupCleanupGuard(cg_src2.id());
        let cg_mid2 = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg mid2");
        let _g_mid2 = CgroupCleanupGuard(cg_mid2.id());
        let cg_dst2 = cgroup::create_cgroup(0, cgroup::CgroupControllers::CPU).expect("cg dst2");
        let _g_dst2 = CgroupCleanupGuard(cg_dst2.id());

        let pcb2 = Process::try_new_pcb(
            30_031,
            0,
            ProcessNameSnapshot::from_parts("mig_prod", ""),
            120,
        )
        .expect("mig prod pcb");
        let gen2 = pcb2.lock().generation;
        {
            let mut proc = pcb2.lock();
            proc.cgroup_id = cg_src2.id();
            proc.state = ProcessState::Running;
            proc.last_cpu = 0;
            proc.on_cpu.store(true, Ordering::Release);
            proc.eevdf.arm_exec(40_000_000);
        }
        unsafe {
            *TICK_DEBT[0].0.get() = (30_031, gen2, 1, 1);
        }
        TICK_DEBT_MIRROR_PID[0].store(30_031, Ordering::Relaxed);
        TICK_DEBT_MIRROR_SAMPLES[0].store((1u64 << 32) | 1u64, Ordering::Relaxed);
        TICK_DEBT_MIRROR_GEN[0].store(gen2, Ordering::Release);
        TICK_DEBT_PENDING[0].store(true, Ordering::Release);

        // Migration 1 via production `settle_exec_for_cgroup_migrate_locked_at`
        // (`defer_cgroup_for_blocking_flush = true`):
        let snap_p1 = {
            let mut proc = pcb2.lock();
            assert_eq!(
                process::settle_exec_for_cgroup_migrate_locked_at(
                    &mut proc, 41_000_000, 41_000_000
                ),
                Some(0)
            );
            assert_eq!(proc.cpu_quota_debt_ns, 1_000_000);
            assert_eq!(proc.exec_ext().cpu_quota_unclassified_debt_ns, 1_000_000);
            let s = process::take_cgroup_debts_locked(&mut proc);
            assert_eq!(s.quota_ns, 1_000_000);
            assert_eq!(s.quota_sys_ns, 1_000_000);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 1);
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 0);
            proc.cgroup_id = cg_mid2.id();
            s
        };
        process::flush_cgroup_debt_snapshot(snap_p1, 41_000_000);
        let src2_st = cg_src2.get_stats();
        assert_eq!(src2_st.cpu_time_ns, 1_000_000);
        assert_eq!(src2_st.cpu_system_ns, 1_000_000);
        assert_eq!(src2_st.cpu_user_ns, 0);

        // Migration 2 via production `settle_exec_for_cgroup_migrate_locked_at`:
        let snap_p2 = {
            let mut proc = pcb2.lock();
            assert_eq!(
                process::settle_exec_for_cgroup_migrate_locked_at(
                    &mut proc, 42_000_000, 42_000_000
                ),
                Some(0)
            );
            assert_eq!(proc.cpu_quota_debt_ns, 1_000_000);
            assert_eq!(proc.exec_ext().cpu_quota_unclassified_debt_ns, 1_000_000);
            let s = process::take_cgroup_debts_locked(&mut proc);
            assert_eq!(s.quota_ns, 1_000_000);
            assert_eq!(s.quota_sys_ns, 0);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 1);
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 1);
            proc.cgroup_id = cg_dst2.id();
            s
        };
        process::flush_cgroup_debt_snapshot(snap_p2, 42_000_000);
        let mid2_st = cg_mid2.get_stats();
        assert_eq!(mid2_st.cpu_time_ns, 1_000_000);
        assert_eq!(mid2_st.cpu_system_ns, 0);
        assert_eq!(mid2_st.cpu_user_ns, 1_000_000);

        // Owner drains `TICK_DEBT` (1 user, 1 sys), clearing peek counters cleanly,
        // then runs 1 ms sys in `cg_dst2`:
        {
            let (u_debt, s_debt) = take_current_tick_debt(30_031, gen2);
            assert_eq!((u_debt, s_debt), (1, 1));
            let mut proc = pcb2.lock();
            let _ = sched_policy::settle_current_exec_locked_with_samples(
                &mut proc,
                0,
                42_000_000,
                42_000_000,
                TICK_NS,
                u_debt,
                s_debt,
                sched_policy::ExecDisarmMode::KeepArmed,
            );
            assert_eq!(proc.exec_ext().mode_peeked_user_samples, 0);
            assert_eq!(proc.exec_ext().mode_peeked_sys_samples, 0);
            let _ = sched_policy::settle_current_exec_locked_with_samples(
                &mut proc,
                0,
                43_000_000,
                43_000_000,
                TICK_NS,
                0,
                1,
                sched_policy::ExecDisarmMode::Disarm,
            );
        }
        let dst2_st = cg_dst2.get_stats();
        assert_eq!(dst2_st.cpu_time_ns, 1_000_000);
        assert_eq!(dst2_st.cpu_system_ns, 1_000_000);
        assert_eq!(dst2_st.cpu_user_ns, 0);
    }

    #[test]
    fn multi_window_cursor_wrap_never_publishes_valid_zero_fair_load_snapshot() {
        // C8-m2 / A8-MINOR-01 / B8-M02: A 17-entry queue (`> SELECT_VISIT_BUDGET = 16`)
        // with a runnable Fair peer in window 1 (entries 0..16) and only a non-Fair
        // task in window 2 (entry 16) sets `complete_cycle == true` on window 2
        // with `all_fair_len == 0`, yet MUST NOT publish `valid == true`!
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();

        let mut queue = ReadyQueues::new();
        let mut cursor = SelectionCursorState::new();
        // Entry 0: resident Fair task (priority 120) in window 1 — initially
        // Blocked during pass 1 so pass 1 ends without selecting a candidate,
        // then wakes in-place to Ready before pass 2 without mutating `queue`!
        let fair_pcb = Process::try_new_pcb(
            30_100,
            0,
            ProcessNameSnapshot::from_parts("mw_fair", ""),
            120,
        )
        .expect("mw fair pcb");
        {
            let mut p = fair_pcb.lock();
            p.state = ProcessState::Blocked;
            p.sched_policy = sched_policy::SCHED_OTHER;
            p.eevdf.place(10_000_000, false);
        }
        queue
            .bucket_mut(120)
            .try_insert(30_100, fair_pcb.clone())
            .expect("insert mw fair");

        // Entries 1..=16: 16 blocked tasks (priority 121) so total queue
        // length = 17 > SELECT_VISIT_BUDGET (16).
        for i in 1..=16usize {
            let pid = 30_100 + i;
            let pcb =
                Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("mw_blk", ""), 121)
                    .expect("mw blk pcb");
            {
                let mut p = pcb.lock();
                p.state = ProcessState::Blocked;
                p.sched_policy = sched_policy::SCHED_OTHER;
            }
            queue
                .bucket_mut(121)
                .try_insert(pid, pcb)
                .expect("insert mw blk");
        }
        assert_eq!(queue.len(), 17);

        let q0 = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
        let _q0_guard = q0.lock();

        // Pass 1 (window 1): visits 16 entries, no runnable candidate ->
        // preserves `cycle_start = Some((120, 30_100))`, `complete_cycle == false`.
        let mseq1 = queue.mutation_seq;
        let sel1 = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            mseq1,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert!(!sel1.complete_cycle);
        assert_eq!(sel1.visited, SELECT_VISIT_BUDGET);
        let pub1 = unsafe { *RQ_PUBLISHED_FAIR_LOAD[0].0.get() };
        assert!(
            !pub1.valid,
            "partial window 1 (16/17) must not publish valid snapshot"
        );

        // Resident Fair peer `30_100` in window 1 wakes in-place before pass 2!
        fair_pcb.lock().state = ProcessState::Ready;

        // Pass 2 (window 2): visits ONLY the remaining 1 entry (blocked 30_116),
        // wraps back to `cycle_start` -> `complete_cycle == true` with `all_fair_len == 0`!
        let mseq2 = queue.mutation_seq;
        let sel2 = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            mseq2,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert!(sel2.complete_cycle);
        assert_eq!(sel2.visited, 1);
        let pub2 = unsafe { *RQ_PUBLISHED_FAIR_LOAD[0].0.get() };
        assert!(
            !pub2.valid,
            "multi-window tail wrap (visited=1 < queue.len()=17) must NEVER publish valid=true zero load (A8-MINOR-01 / B8-M02 / C8-m2)"
        );
    }

    #[test]
    fn verified_continue_preserves_unsettled_pi_fallback_across_rt_reconfiguration() {
        // C15-m1 / A14-3 / B14-04 / B16-06: Real `Scheduler::prepare_switch`
        // returning `PrepareSwitchOutcome::VerifiedContinue` MUST NOT overwrite
        // or clear `old`'s `exec_pi_fallback_until_ns` using the later Phase-2
        // `rt_now_ns` while `old`'s execution clock is still armed at the
        // earlier Phase-1 `settle_rt_ns` — so a concurrent RT runtime raise
        // (`5 ms -> 8 ms` at `+2 ms`) between settlement (`+1 ms`) and Phase-2
        // recheck (`+4 ms`) still charges `[+1, +2)` ms to Fair and `[+2, +4)`
        // ms to RT on the next settlement!
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();

        struct CurrentSlotGuard(Option<Pid>);
        impl Drop for CurrentSlotGuard {
            fn drop(&mut self) {
                *Scheduler::current_process_slot().lock() = self.0;
            }
        }
        struct ProcessTableEntryGuard {
            pid: Pid,
            prev: Option<process::ProcessArc>,
        }
        impl Drop for ProcessTableEntryGuard {
            fn drop(&mut self) {
                let mut table = process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = self.prev.take();
                }
            }
        }

        if kernel_core::get_ticks() < 20 {
            kernel_core::time::on_timer_tick_delta(20);
        }
        let base_tick = kernel_core::get_ticks();
        let base_ns = sched_policy::rt_clock_now_ns(
            kernel_core::time::monotonic_ns(),
            base_tick.saturating_mul(TICK_NS),
        );

        sched_policy::set_rt_runtime_us(5_000).expect("rt=5ms");
        sched_policy::set_rt_period_us(10_000).expect("period=10ms");
        assert!(sched_policy::rt_bandwidth_account(
            0,
            base_ns,
            SchedClass::RealTime,
            5_000_000
        ));
        let orig_until_ns = base_ns.saturating_add(5_000_000);
        assert_eq!(
            sched_policy::rt_bandwidth_throttled_until_ns(0),
            Some(orig_until_ns)
        );

        let old_pid: Pid = 201;
        let peer_pid: Pid = 202;
        let old_pcb = Process::try_new_pcb(
            old_pid,
            0,
            ProcessNameSnapshot::from_parts("vc_old", ""),
            120,
        )
        .expect("vc_old pcb");
        let peer_pcb = Process::try_new_pcb(
            peer_pid,
            0,
            ProcessNameSnapshot::from_parts("vc_peer", ""),
            120,
        )
        .expect("vc_peer pcb");

        {
            let mut old = old_pcb.lock();
            old.state = ProcessState::Running;
            old.sched_policy = sched_policy::SCHED_OTHER;
            old.eevdf.short_burst = false;
            old.eevdf.slice_ns = sched_policy::DEFAULT_SLICE_NS;
            old.eevdf.place(10_000_000, false);
            let _ = old
                .try_update_pi_boost_at(
                    (71, 0xC151),
                    Some(sched_policy::PiPriority::new(SchedClass::RealTime, 10)),
                    base_ns,
                    base_ns,
                )
                .expect("pi boost old");
            old.on_cpu.store(true, Ordering::Release);
            sched_policy::arm_task_exec(&mut old, 0, base_ns, base_ns);
            assert_eq!(old.exec_ext().exec_pi_fallback_until_ns, orig_until_ns);
            assert_ne!(old.exec_ext().exec_pi_fallback_rt_epoch, 0);
        }
        {
            let mut peer = peer_pcb.lock();
            peer.state = ProcessState::Ready;
            peer.sched_policy = sched_policy::SCHED_OTHER;
            peer.eevdf.short_burst = false;
            peer.eevdf.slice_ns = sched_policy::DEFAULT_SLICE_NS;
            peer.eevdf.place(100_000_000, false);
        }

        let (prev_table_slot, prev_peer_slot) = {
            let mut table = process::PROCESS_TABLE.lock();
            let need_len = old_pid.max(peer_pid) + 1;
            if table.len() < need_len {
                let need = need_len - table.len();
                table
                    .try_reserve_exact(need)
                    .expect("reserve PROCESS_TABLE for vc_old");
                for _ in 0..need {
                    table
                        .push_reserved(None)
                        .unwrap_or_else(|_| panic!("push_reserved failed"));
                }
            }
            (
                table[old_pid].replace(old_pcb.clone()),
                table[peer_pid].replace(peer_pcb.clone()),
            )
        };
        let _table_guard = ProcessTableEntryGuard {
            pid: old_pid,
            prev: prev_table_slot,
        };
        let _peer_table_guard = ProcessTableEntryGuard {
            pid: peer_pid,
            prev: prev_peer_slot,
        };
        let saved_cur_slot = {
            let mut cur = Scheduler::current_process_slot().lock();
            cur.replace(old_pid)
        };
        let _cur_guard = CurrentSlotGuard(saved_cur_slot);
        process::set_current_pid(Some(old_pid));
        CURRENT_GENERATION[0].store(old_pcb.lock().generation, Ordering::Release);
        {
            let q0 = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
            let mut queue = q0.lock();
            queue
                .bucket_mut(120)
                .try_insert(peer_pid, peer_pcb.clone())
                .expect("insert peer");
            steal_hint::hint().note_enqueued(peer_pid, 0, queue.len());
        }
        let _peer_guard = QueueEntryGuard {
            cpu: 0,
            prio: 120,
            pid: peer_pid,
        };

        // Advance 1 ms to `base_ns + 1ms` for Phase-1 settlement, then inside
        // the Phase-1 -> Phase-2 window advance to `base_ns + 2ms`, raise RT
        // runtime `5 ms -> 8 ms` (lifting CPU 0's throttle at `+2 ms`), and
        // advance to `base_ns + 4ms` (strictly inside the `[base_ns - 5ms, base_ns + 5ms)`
        // period) before Phase-2 recheck!
        kernel_core::time::on_timer_tick_delta(1);
        let settle_ns = base_ns.saturating_add(1_000_000);
        let recheck_ns = base_ns.saturating_add(4_000_000);

        let outcome = Scheduler::prepare_switch_with_pre_recheck_hook(
            kernel_core::ReschedOrigin::IrqReturn,
            false,
            || {
                kernel_core::time::on_timer_tick_delta(1);
                sched_policy::set_rt_runtime_us(8_000).expect("raise rt_runtime_us to 8ms");
                kernel_core::time::on_timer_tick_delta(2);
            },
        );
        assert!(
            matches!(outcome, PrepareSwitchOutcome::VerifiedContinue),
            "PI-boosted old task must continue without preemption (VerifiedContinue)"
        );

        // Phase-1 settled `[base_ns, base_ns + 1ms)` = 1 ms Fair (`10ms -> 11ms`),
        // and `VerifiedContinue` MUST preserve the armed fallback marker intact!
        {
            let mut old = old_pcb.lock();
            assert_eq!(old.eevdf.vruntime, 11_000_000);
            assert_eq!(old.eevdf.exec_start_ns, settle_ns);
            assert_eq!(
                old.exec_ext().exec_pi_fallback_until_ns,
                orig_until_ns,
                "VerifiedContinue must NOT prematurely clear unsettled PI fallback deadline (A14-3 / B14-04 / C15-m1)"
            );

            // Next settlement at `recheck_ns` (`+4 ms`, covering 3 ms `[+1, +4)`):
            // `[+1, +2)` (1 ms before unthrottle at `+2 ms`) -> Fair (`11ms -> 12ms`),
            // `[+2, +4)` (2 ms after unthrottle) -> RT (`5ms + 2ms = 7ms < 8ms`, NOT throttled!).
            let vr_before = old.eevdf.vruntime;
            let out = sched_policy::settle_current_exec_locked_with_samples(
                &mut old,
                0,
                recheck_ns,
                recheck_ns,
                TICK_NS,
                0,
                0,
                sched_policy::ExecDisarmMode::KeepArmed,
            )
            .expect("settle post-VerifiedContinue interval");
            assert_eq!(out.charged_class, SchedClass::RealTime);
            assert_eq!(
                old.eevdf.vruntime - vr_before,
                1_000_000,
                "post-VerifiedContinue settlement must charge [+1,+2) = 1ms Fair (A14-3 / B14-04 / C15-m1)"
            );
            assert!(
                !out.rt_throttled,
                "only [+2,+4) = 2ms should be charged to RT (5+2=7ms < 8ms); clearing fallback would overcharge 3ms -> 8ms throttled"
            );
            assert!(
                sched_policy::rt_bandwidth_account(
                    0,
                    recheck_ns.saturating_add(500_000),
                    SchedClass::RealTime,
                    1_000_000
                ),
                "remaining RT budget in the same period must be exactly 1ms (7ms + 1ms = 8ms throttles)"
            );
            assert_eq!(
                sched_policy::rt_bandwidth_throttled_until_ns(0),
                Some(orig_until_ns)
            );
        }
    }

    #[test]
    fn prepare_switch_records_and_resolves_deferred_dequeue_lag() {
        // C29-m3 / B-02: Real `Scheduler::prepare_switch_inner` dequeue of a
        // blocking Fair task whose switch-out settlement buffers unresolved
        // staged weight execution (`1024 -> 512 @ base_ns + 1ms` across
        // `[base_ns, base_ns + 3ms)`) MUST capture the exact `(peer_avg,
        // peer_weight, VoluntaryBlock)` snapshot via
        // `record_deferred_dequeue_lag_locked()` and resolve `vlag == 0` with
        // 0 Fair peers and exact resolved-average `vlag` with 1 Fair peer!
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();

        struct CurrentSlotGuard(Option<Pid>);
        impl Drop for CurrentSlotGuard {
            fn drop(&mut self) {
                *Scheduler::current_process_slot().lock() = self.0;
            }
        }
        struct ProcessTableEntryGuard {
            pid: Pid,
            prev: Option<process::ProcessArc>,
        }
        impl Drop for ProcessTableEntryGuard {
            fn drop(&mut self) {
                let mut table = process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = self.prev.take();
                }
            }
        }
        struct CgroupCleanupGuard(Option<kernel_core::cgroup::CgroupId>);
        impl Drop for CgroupCleanupGuard {
            fn drop(&mut self) {
                if let Some(id) = self.0.take() {
                    let _ = kernel_core::cgroup::delete_cgroup(id);
                }
            }
        }

        if kernel_core::get_ticks() < 40 {
            kernel_core::time::on_timer_tick_delta(40);
        }

        for has_peer in [false, true] {
            let cg =
                kernel_core::cgroup::create_cgroup(0, kernel_core::cgroup::CgroupControllers::CPU)
                    .expect("C29-m3 cg");
            let _cg_guard = CgroupCleanupGuard(Some(cg.id()));
            let g0 = kernel_core::cgroup::cpu_weight_generation();

            let base_tick = kernel_core::get_ticks();
            let base_ns = sched_policy::rt_clock_now_ns(
                kernel_core::time::monotonic_ns(),
                base_tick.saturating_mul(TICK_NS),
            );
            let old_pid: Pid = if has_peer { 213 } else { 211 };
            let next_pid: Pid = if has_peer { 214 } else { 212 };
            let old_pcb = Process::try_new_pcb(
                old_pid,
                0,
                ProcessNameSnapshot::from_parts("b02_sw_old", ""),
                120,
            )
            .expect("b02_sw_old pcb");
            let next_pcb = Process::try_new_pcb(
                next_pid,
                0,
                ProcessNameSnapshot::from_parts("b02_sw_nxt", ""),
                if has_peer { 120 } else { 10 },
            )
            .expect("b02_sw_nxt pcb");

            {
                let mut old = old_pcb.lock();
                old.state = ProcessState::Blocked;
                old.cgroup_id = cg.id();
                old.sched_policy = sched_policy::SCHED_OTHER;
                old.eevdf.short_burst = false;
                old.eevdf.slice_ns = sched_policy::DEFAULT_SLICE_NS;
                old.apply_eevdf_weight_scale(100, g0);
                old.eevdf.place(10_000_000, false);
                old.on_cpu.store(true, Ordering::Release);
                sched_policy::arm_task_exec(&mut old, 0, base_ns, base_ns);
            }
            {
                let mut nxt = next_pcb.lock();
                nxt.state = ProcessState::Ready;
                nxt.context.cs = 0x1b;
                nxt.context.rip = 0x1000;
                if has_peer {
                    nxt.sched_policy = sched_policy::SCHED_OTHER;
                    nxt.eevdf.short_burst = false;
                    nxt.eevdf.slice_ns = sched_policy::DEFAULT_SLICE_NS;
                    nxt.eevdf.place(10_000_000, false);
                } else {
                    nxt.sched_policy = sched_policy::SCHED_FIFO;
                    nxt.dynamic_priority = 10;
                    nxt.priority = 10;
                }
            }

            let prev_old_slot = {
                let mut table = process::PROCESS_TABLE.lock();
                let need_len = old_pid.max(next_pid) + 1;
                if table.len() < need_len {
                    let need = need_len - table.len();
                    table
                        .try_reserve_exact(need)
                        .expect("reserve PROCESS_TABLE for C29-m3");
                    for _ in 0..need {
                        table
                            .push_reserved(None)
                            .unwrap_or_else(|_| panic!("push_reserved failed"));
                    }
                }
                table[old_pid].replace(old_pcb.clone())
            };
            let _old_table_guard = ProcessTableEntryGuard {
                pid: old_pid,
                prev: prev_old_slot,
            };
            let prev_next_slot = {
                let mut table = process::PROCESS_TABLE.lock();
                table[next_pid].replace(next_pcb.clone())
            };
            let _next_table_guard = ProcessTableEntryGuard {
                pid: next_pid,
                prev: prev_next_slot,
            };
            let saved_cur_slot = {
                let mut cur = Scheduler::current_process_slot().lock();
                cur.replace(old_pid)
            };
            let _cur_guard = CurrentSlotGuard(saved_cur_slot);
            process::set_current_pid(Some(old_pid));
            CURRENT_GENERATION[0].store(old_pcb.lock().generation, Ordering::Release);

            let next_prio: u8 = if has_peer { 120 } else { 10 };
            {
                let q0 = Scheduler::ready_queue_for_cpu(0).expect("rq 0");
                let mut queue = q0.lock();
                queue
                    .bucket_mut(next_prio)
                    .try_insert(next_pid, next_pcb.clone())
                    .expect("insert next");
                steal_hint::hint().note_enqueued(next_pid, 0, queue.len());
            }
            let _next_queue_guard = QueueEntryGuard {
                cpu: 0,
                prio: next_prio,
                pid: next_pid,
            };

            // Advance 3ms: `[base_ns, base_ns + 1ms)` at weight 1024 (1ms vns) +
            // `[base_ns + 1ms, base_ns + 3ms)` at staged weight 512 (4ms vns) =
            // 5ms total vns (`v_resolved = 15_000_000`).
            kernel_core::time::on_timer_tick_delta(3);
            let boundary_ns = base_ns.saturating_add(1_000_000);
            cg.set_limit_with_clock_and_hooks(
                kernel_core::cgroup::CgroupLimits {
                    cpu_weight: Some(50),
                    ..Default::default()
                },
                || (boundary_ns, boundary_ns),
                || {},
                || {
                    let outcome = Scheduler::prepare_switch_with_pre_recheck_hook(
                        kernel_core::ReschedOrigin::Process,
                        false,
                        || {},
                    );
                    assert!(
                        matches!(outcome, PrepareSwitchOutcome::Switch(_)),
                        "blocked old task must switch to next inside prepare_switch_inner (C29-m3)"
                    );
                    let old = old_pcb.lock();
                    assert!(
                        old.exec_ext().has_unresolved_weight_work(),
                        "switch-out settlement during active staging must leave unresolved work pending"
                    );
                    assert_eq!(
                        old.exec_ext().deferred_lag_len,
                        1,
                        "prepare_switch_inner must record VoluntaryBlock deferred dequeue lag epoch (C29-m3)"
                    );
                    assert_eq!(
                        old.exec_ext().deferred_lag_epochs[0].reason,
                        1,
                        "prepare_switch_inner must record VoluntaryBlock reason (C29-m3)"
                    );
                },
            )
            .expect("C29-m3 commit 50 @ base+1ms");

            // Release `next` on_cpu before flushing `old`.
            next_pcb.lock().on_cpu.store(false, Ordering::Release);
            let mut old = old_pcb.lock();
            let _ = sched_policy::flush_unresolved_fair_weight_exec(&mut old, TICK_NS);
            assert!(!old.exec_ext().has_unresolved_weight_work());
            assert_eq!(old.eevdf.weight, 512);
            assert_eq!(old.exec_ext().deferred_lag_len, 0);
            assert_eq!(old.eevdf.vruntime, 15_000_000);
            if !has_peer {
                assert_eq!(
                    old.eevdf.vlag, 0,
                    "real prepare_switch_inner 0-peer dequeue must resolve vlag == 0 (C29-m3 / B-02)"
                );
            } else {
                let expected_avg = sched_policy::compute_weighted_avg_vruntime(
                    &[(10_000_000, 1024), (15_000_000, 512)],
                    15_000_000,
                );
                let expected_lag = sched_policy::clamp_wakeup_lag(
                    expected_avg.wrapping_sub(15_000_000),
                    old.eevdf.slice_ns,
                    512,
                );
                assert_eq!(
                    old.eevdf.vlag, expected_lag,
                    "real prepare_switch_inner 1-peer dequeue must resolve exact weighted-average lag (C29-m3 / B-02)"
                );
            }
        }
    }

    /// Regression test for #463 (`trace-klog-coverage-6`): enabling built-in
    /// `sched:sched_switch` (`TP_SCHED_SWITCH`) must emit `[prev_pid, next_pid]`
    /// on scheduler context switches and remain silent while disabled.
    #[test]
    fn sched_switch_tracepoint_emits_prev_and_next_pid_when_enabled() {
        use core::sync::atomic::{AtomicU64, Ordering};

        static HITS: AtomicU64 = AtomicU64::new(0);
        static LAST_PREV: AtomicU64 = AtomicU64::new(u64::MAX);
        static LAST_NEXT: AtomicU64 = AtomicU64::new(u64::MAX);

        fn on_sched_switch(rec: &trace::TraceRecord) {
            LAST_PREV.store(rec.args[0], Ordering::Release);
            LAST_NEXT.store(rec.args[1], Ordering::Release);
            // lint-fetch-add: allow (test-only hit counter)
            HITS.fetch_add(1, Ordering::AcqRel);
        }

        HITS.store(0, Ordering::Release);
        LAST_PREV.store(u64::MAX, Ordering::Release);
        LAST_NEXT.store(u64::MAX, Ordering::Release);

        struct TpGuard;
        impl Drop for TpGuard {
            fn drop(&mut self) {
                trace::TP_SCHED_SWITCH.disable();
                trace::TP_SCHED_SWITCH.clear_callback();
            }
        }
        trace::TP_SCHED_SWITCH.clear_callback();
        trace::TP_SCHED_SWITCH
            .install_callback(on_sched_switch)
            .expect("install sched_switch callback");
        let _guard = TpGuard;

        emit_sched_switch_tracepoint(11, 22);
        assert_eq!(HITS.load(Ordering::Acquire), 0);

        trace::TP_SCHED_SWITCH.enable();
        emit_sched_switch_tracepoint(11, 22);
        assert_eq!(HITS.load(Ordering::Acquire), 1);
        assert_eq!(LAST_PREV.load(Ordering::Acquire), 11);
        assert_eq!(LAST_NEXT.load(Ordering::Acquire), 22);

        emit_sched_switch_tracepoint(22, 0);
        assert_eq!(HITS.load(Ordering::Acquire), 2);
        assert_eq!(LAST_PREV.load(Ordering::Acquire), 22);
        assert_eq!(LAST_NEXT.load(Ordering::Acquire), 0);
    }

    /// Regression test for #443 / PR #853: a Ready task in a quota-throttled
    /// cgroup is blocked from selection by default, but remains selectable
    /// while `exec_peak_held` (`is_cgroup_throttle_exempt()`) is set.
    #[test]
    fn throttled_cgroup_selection_permits_exec_peak_held_task() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        install_sched_test_callbacks();

        if kernel_core::get_ticks() < 20 {
            kernel_core::time::on_timer_tick_delta(20);
        }
        let now_ns = kernel_core::get_ticks().saturating_mul(TICK_NS);

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("throttle cg");
        let _cg_guard = CgroupCleanupGuard(cg.id());
        cg.set_limit(CgroupLimits {
            cpu_max: Some((1_000, 100_000)),
            ..Default::default()
        })
        .expect("set 1ms/100ms quota");

        let status = cgroup::charge_cpu_quota(cg.id(), 2_000_000, now_ns);
        assert!(
            matches!(status, cgroup::CpuQuotaStatus::Throttled(_)),
            "2ms charge against 1ms quota must throttle cgroup, got {:?}",
            status
        );
        assert!(
            matches!(
                cgroup::check_cpu_quota_eligibility_for_cpu(cg.id(), now_ns, None),
                cgroup::CpuQuotaEligibility::ThrottledUntil(_)
            ),
            "cgroup must report ThrottledUntil before selection"
        );

        let test_pid: Pid = 920_853;
        let pcb = Process::try_new_pcb(
            test_pid,
            0,
            ProcessNameSnapshot::from_parts("exec_exempt", ""),
            120,
        )
        .expect("exec_exempt pcb");
        {
            let mut p = pcb.lock();
            p.cgroup_id = cg.id();
            p.state = ProcessState::Ready;
            p.sched_policy = sched_policy::SCHED_OTHER;
            p.eevdf.place(10_000_000, false);
            assert!(!p.is_cgroup_throttle_exempt());
        }

        let mut queue = ReadyQueues::new();
        queue
            .bucket_mut(120)
            .try_insert(test_pid, pcb.clone())
            .expect("insert exec_exempt");

        // 1. Without `exec_peak_held`, throttled cgroup suppresses selection.
        let mut cursor = SelectionCursorState::new();
        let blocked = Scheduler::select_next_with_cursor(
            &mut queue,
            0,
            None,
            &mut cursor,
            1,
            SELECT_VISIT_BUDGET,
        );
        assert!(
            blocked.candidate.is_none(),
            "non-exempt task in throttled cgroup must not be selected"
        );

        // 2. Setting `exec_peak_held` enables `is_cgroup_throttle_exempt()`, so
        //    selection immediately picks the task despite the throttled cgroup.
        pcb.lock().exec_peak_held.store(true, Ordering::Release);
        assert!(pcb.lock().is_cgroup_throttle_exempt());
        let mut cursor = SelectionCursorState::new();
        let allowed = Scheduler::select_next_with_cursor(
            &mut queue,
            0,
            None,
            &mut cursor,
            2,
            SELECT_VISIT_BUDGET,
        );
        assert_eq!(
            allowed.candidate.map(|(pid, _)| pid),
            Some(test_pid),
            "exec_peak_held task must bypass cgroup cpu.max throttling during selection"
        );

        // 3. Clearing `exec_peak_held` restores cgroup throttling immediately.
        pcb.lock().exec_peak_held.store(false, Ordering::Release);
        assert!(!pcb.lock().is_cgroup_throttle_exempt());
        let mut cursor = SelectionCursorState::new();
        let blocked_again = Scheduler::select_next_with_cursor(
            &mut queue,
            0,
            None,
            &mut cursor,
            3,
            SELECT_VISIT_BUDGET,
        );
        assert!(
            blocked_again.candidate.is_none(),
            "clearing exec_peak_held must re-subject task to cgroup throttling"
        );
    }

    /// Cleanup guard for `sched-3` tests that enqueue many real-range PIDs onto
    /// `READY_QUEUE[cpu]` via `insert_ready_detached`.
    struct MultiPidQueueCleanupGuard {
        cpu: usize,
        entries: std::vec::Vec<(Pid, u64)>,
    }
    impl Drop for MultiPidQueueCleanupGuard {
        fn drop(&mut self) {
            if let Some(q) = Scheduler::ready_queue_for_cpu(self.cpu) {
                let mut retired_list = std::vec::Vec::new();
                let mut removed_list = std::vec::Vec::new();
                {
                    let mut guard = q.lock();
                    for &(pid, generation) in &self.entries {
                        let (rem, ret) = Scheduler::remove_identity_from_ready_queues(
                            &mut guard,
                            Some(self.cpu),
                            pid,
                            generation,
                        );
                        if let Some(p) = rem {
                            removed_list.push(p);
                        }
                        if let Some(r) = ret {
                            retired_list.push(r);
                        }
                    }
                    // Reset per-CPU parked reconcile state synced with current
                    // global monotonic epochs for subsequent tests.
                    let hint = steal_hint::hint();
                    let mut scratch = [0usize; steal_hint::WAKE_HINT_SLOTS];
                    let _ = hint.drain_wake_hints_with_overflow(self.cpu, &mut scratch);
                    let mut reset = ParkedReconcileState::new();
                    reset.synced_blocked_epoch = hint.reconcile_blocked_epoch(self.cpu);
                    reset.synced_priority_blocked_epoch =
                        hint.reconcile_priority_blocked_epoch(self.cpu);
                    reset.synced_timed_epoch = hint.reconcile_timed_epoch(self.cpu);
                    reset.synced_priority_timed_epoch =
                        hint.reconcile_priority_timed_epoch(self.cpu);
                    hint.clear_pending_reconcile_if_synced(
                        self.cpu,
                        reset.synced_blocked_epoch,
                        reset.synced_priority_blocked_epoch,
                        reset.synced_timed_epoch,
                        reset.synced_priority_timed_epoch,
                    );
                    unsafe {
                        *PARKED_RECONCILE_STATE[self.cpu].0.get() = reset;
                    }
                }
                drop(removed_list);
                drop(retired_list);
            }
        }
    }

    #[test]
    fn deadline_and_fifo_rr_precede_a_full_fair_window_without_losing_wakes() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        let q = Scheduler::current_ready_queue();
        let mut cleanup = MultiPidQueueCleanupGuard {
            cpu: 0,
            entries: std::vec::Vec::new(),
        };
        let ids = process::reserve_test_pids::<25>();
        let mut tasks = std::vec::Vec::new();
        for (i, &pid) in ids.iter().enumerate() {
            let (policy, priority, seq) = match i {
                0 => (sched_policy::SCHED_DEADLINE, 0, 0),
                1 => (sched_policy::SCHED_FIFO, 5, 2),
                2 => (sched_policy::SCHED_RR, 5, 1),
                3 => (sched_policy::SCHED_FIFO, 40, 1),
                _ => (sched_policy::SCHED_OTHER, 120, 0),
            };
            let pcb = Process::try_new_pcb(
                pid,
                0,
                ProcessNameSnapshot::from_parts("priority", ""),
                priority,
            )
            .unwrap();
            let bucket = {
                let mut task = pcb.lock();
                task.sched_policy = policy;
                task.allowed_cpus = 1;
                task.state = if i == 24 {
                    ProcessState::Blocked
                } else {
                    ProcessState::Ready
                };
                task.sched_runtime = 100_000;
                task.sched_deadline = 1_000_000;
                task.sched_period = 1_000_000;
                task.eevdf.rt_enqueue_seq = seq;
                task.eevdf
                    .place(if i == 24 { 0 } else { 100_000_000 }, false);
                cleanup.entries.push((pid, task.generation));
                task.sched_queue_bucket()
            };
            process::insert_process_for_test(pid, pcb.clone());
            Scheduler::insert_ready_detached(q, 0, bucket, pid, pcb.clone()).expect("enqueue");
            tasks.push(pcb);
        }
        let hint = steal_hint::hint();
        let mut hints = [0; steal_hint::WAKE_HINT_SLOTS];
        hint.drain_wake_hints(0, &mut hints);
        // Only the previously parked Fair task has a hint. The cursor
        // cannot see it or any of the higher classes in its next 16 visits.
        tasks[24].lock().enter_ready_at(kernel_core::get_ticks());
        let mut queue = q.lock();
        let mut pick = |probe_only| {
            let mut cursor = SelectionCursorState::new();
            cursor.after = Some((120, ids[4]));
            let result = Scheduler::select_next_with_cursor_in_queue(
                &mut queue,
                Some(0),
                0,
                None,
                &mut cursor,
                0,
                SELECT_VISIT_BUDGET,
                probe_only,
                None,
            );
            assert_eq!(result.visited, SELECT_VISIT_BUDGET);
            result.candidate.unwrap().0
        };
        assert_eq!(pick(true), ids[0]);
        assert_eq!(hint.peek_wake_hints(0, &mut hints), 1);
        assert_eq!(hints[0], ids[24]);
        assert_eq!(pick(false), ids[0]);
        tasks[0].lock().stopped = true;
        assert_eq!(
            pick(false),
            ids[2],
            "earlier RR at the highest eligible priority"
        );
        tasks[2].lock().stopped = true;
        assert_eq!(pick(false), ids[1]);
        tasks[1].lock().stopped = true;
        assert_eq!(pick(false), ids[3]);
        tasks[3].lock().stopped = true;
        assert_eq!(
            pick(false),
            ids[24],
            "unselected wake survives higher-class dispatches"
        );
        assert_eq!(hint.peek_wake_hints(0, &mut hints), 0);
        drop(queue);
        for (pid, pcb) in ids.into_iter().zip(&tasks) {
            process::remove_process_for_test(pid, pcb);
        }
    }

    #[test]
    fn long_priority_tie_and_idle_only_window_obey_class_order() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        for rt in [true, false] {
            let mut queue = ReadyQueues::new();
            let last = 30_000 + SELECT_VISIT_BUDGET;
            for pid in 30_000..=last {
                let prio = if rt { 31 } else { 139 };
                let pcb = Process::try_new_pcb(
                    pid,
                    0,
                    ProcessNameSnapshot::from_parts("priority-tie", ""),
                    prio,
                )
                .unwrap();
                let bucket = {
                    let mut p = pcb.lock();
                    p.state = ProcessState::Ready;
                    p.allowed_cpus = 1;
                    p.sched_policy = if rt {
                        // The FIFO head sorts last by PID.
                        p.eevdf.rt_enqueue_seq = (last - pid + 1) as u64;
                        sched_policy::SCHED_FIFO
                    } else if pid == last {
                        sched_policy::SCHED_OTHER
                    } else {
                        sched_policy::SCHED_IDLE
                    };
                    p.sched_queue_bucket()
                };
                queue.bucket_mut(bucket).try_insert(pid, pcb).unwrap();
            }
            let mut cursor = SelectionCursorState::new();
            let mut pick = || {
                Scheduler::select_next_with_cursor(
                    &mut queue,
                    0,
                    None,
                    &mut cursor,
                    0,
                    SELECT_VISIT_BUDGET,
                )
            };
            let first = pick();
            assert_eq!(first.visited, SELECT_VISIT_BUDGET);
            assert!(first.priority_retry && first.candidate.is_none());
            assert_eq!(pick().candidate.unwrap().0, last);
        }
    }

    #[test]
    fn priority_resume_not_starved_by_unrelated_wake_seq_bumps() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        let mut queue = ReadyQueues::new();
        let last = 31_000 + SELECT_VISIT_BUDGET;
        for pid in 31_000..=last {
            let pcb = Process::try_new_pcb(
                pid,
                0,
                ProcessNameSnapshot::from_parts("prio-resume", ""),
                31,
            )
            .unwrap();
            let bucket = {
                let mut p = pcb.lock();
                p.state = ProcessState::Ready;
                p.allowed_cpus = 1;
                p.eevdf.rt_enqueue_seq = (last - pid + 1) as u64;
                p.sched_policy = sched_policy::SCHED_FIFO;
                p.sched_queue_bucket()
            };
            queue.bucket_mut(bucket).try_insert(pid, pcb).unwrap();
        }
        let mut cursor = SelectionCursorState::new();
        let first = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            0,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert_eq!(first.visited, SELECT_VISIT_BUDGET);
        assert!(first.priority_retry && first.candidate.is_none());
        // Simulate real Fair wakeups: unpark a Fair task from LANE_BLOCKED
        // into LANE_RUNNABLE (incrementing `queue.mutation_seq` and `wake_seq`)
        // between bounded priority-prefix windows.
        let fair_pid = last + 1;
        let fair_pcb = Process::try_new_pcb(
            fair_pid,
            0,
            ProcessNameSnapshot::from_parts("fair-unpark", ""),
            120,
        )
        .unwrap();
        {
            let mut p = fair_pcb.lock();
            p.state = ProcessState::Ready;
            p.allowed_cpus = 1;
            p.sched_policy = sched_policy::SCHED_OTHER;
        }
        queue
            .bucket_mut_in_lane(LANE_BLOCKED, 120)
            .try_insert(fair_pid, Arc::clone(&fair_pcb))
            .unwrap();
        let moved = queue
            .bucket_mut_in_lane(LANE_BLOCKED, 120)
            .remove_retaining_capacity(&fair_pid)
            .unwrap();
        queue.bucket_mut(120).try_insert(fair_pid, moved).unwrap();
        steal_hint::hint().publish_cpu(0);
        // Active unthrottled RT execution charges between passes must also
        // leave `PriorityResume` intact (only RT unthrottle/replenish events
        // advance `rt_bandwidth_eligibility_epoch`).
        let rt_now_ns = sched_policy::rt_clock_now_ns(
            kernel_core::time::monotonic_ns(),
            kernel_core::get_ticks().saturating_mul(TICK_NS),
        );
        let _ = sched_policy::rt_bandwidth_account(0, rt_now_ns, SchedClass::RealTime, 10_000);
        let second = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            0,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert!(!second.priority_retry);
        assert_eq!(second.candidate.unwrap().0, last);
    }

    #[test]
    fn priority_resume_invalidates_on_rt_bandwidth_replenish() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        let prev_period = sched_policy::get_rt_period_us();
        let prev_runtime = sched_policy::get_rt_runtime_us();
        struct RtCfgRestore(u64, i64);
        impl Drop for RtCfgRestore {
            fn drop(&mut self) {
                let _ = sched_policy::set_rt_period_us(self.0);
                let _ = sched_policy::set_rt_runtime_us(self.1);
            }
        }
        let _restore = RtCfgRestore(prev_period, prev_runtime);

        let mut queue = ReadyQueues::new();
        let high_pid = 32_000;
        let high_pcb = Process::try_new_pcb(
            high_pid,
            0,
            ProcessNameSnapshot::from_parts("rt-high", ""),
            10,
        )
        .unwrap();
        {
            let mut p = high_pcb.lock();
            p.state = ProcessState::Ready;
            p.allowed_cpus = 1;
            p.sched_policy = sched_policy::SCHED_FIFO;
        }
        queue.bucket_mut(10).try_insert(high_pid, high_pcb).unwrap();
        for offset in 1..=(SELECT_VISIT_BUDGET + 2) {
            let pid = high_pid + offset;
            let pcb =
                Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("rt-low", ""), 40)
                    .unwrap();
            {
                let mut p = pcb.lock();
                p.state = ProcessState::Ready;
                p.allowed_cpus = 1;
                p.sched_policy = sched_policy::SCHED_FIFO;
            }
            queue.bucket_mut(40).try_insert(pid, pcb).unwrap();
        }

        // Throttle RT bandwidth during Pass 1 so the high-priority bucket-10
        // task is rejected as throttled and Pass 1 pauses at SELECT_VISIT_BUDGET.
        assert!(sched_policy::set_rt_runtime_us(0).is_ok());
        let mut cursor = SelectionCursorState::new();
        let first = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            0,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert_eq!(first.visited, SELECT_VISIT_BUDGET);
        assert!(first.priority_retry && first.candidate.is_none());

        // Replenish / unthrottle RT bandwidth between passes without mutating
        // `queue.entries` or pushing individual wake hints.
        assert!(sched_policy::set_rt_runtime_us(950_000).is_ok());
        let second = Scheduler::select_next_with_cursor_in_queue(
            &mut queue,
            Some(0),
            0,
            None,
            &mut cursor,
            0,
            SELECT_VISIT_BUDGET,
            false,
            None,
        );
        assert!(!second.priority_retry);
        assert_eq!(second.candidate.unwrap().0, high_pid);
    }

    #[test]
    fn stopped_last_task_hands_off_to_idle_and_commits_isolated_registers() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        let [pid] = process::reserve_test_pids::<1>();
        let pcb = Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("stopped", ""), 120)
            .expect("stop PCB");
        let generation = {
            let mut old = pcb.lock();
            old.state = ProcessState::Running;
            old.on_cpu.store(true, Ordering::Release);
            old.context.rip = 0x4000;
            old.eevdf.place(100_000, false);
            old.generation
        };
        process::insert_process_for_test(pid, pcb.clone());
        let q = Scheduler::current_ready_queue();
        Scheduler::insert_ready_detached(q, 0, 120, pid, pcb.clone()).expect("enqueue");
        let _cleanup = MultiPidQueueCleanupGuard {
            cpu: 0,
            entries: std::vec![(pid, generation)],
        };
        let prev = Scheduler::current_process_slot().lock().replace(pid);
        process::set_current_pid(Some(pid));
        CURRENT_GENERATION[0].store(generation, Ordering::Release);
        pcb.lock().stopped = true;
        let idle = bootstrap_context();
        // SAFETY: SCHED_INTEGRATION_LOCK owns the simulated CPU, including
        // both switch shadows and the otherwise unused bootstrap frame.
        let saved = unsafe { (*idle.buf.get(), *idle.metadata.get()) };
        let frame = idle.prepare_save(0xffff_ffff_9000_8000, 0, 0);
        // SAFETY: the hosted fixture models the preceding bootstrap save.
        unsafe {
            (*frame).rip = 0;
        }
        let attempt = || Scheduler::prepare_switch(kernel_core::ReschedOrigin::IrqReturn, false);
        assert!(matches!(attempt(), PrepareSwitchOutcome::Contended));
        assert!(kernel_core::scheduler_hook::is_mandatory_desched_pending());
        // SAFETY: still the exclusive owner of this simulated CPU.
        unsafe {
            *frame = ArchContext::init_for_process(0xffff_ffff_8010_0100, 0x0fff_f000);
            (*frame).rflags = 2;
        }
        let PrepareSwitchOutcome::Switch(sw) = attempt() else {
            panic!("stopped task must switch to bootstrap without a runnable peer");
        };
        assert_eq!(sw.next_ctx_ptr, frame.cast_const());
        assert!(!kernel_core::scheduler_hook::is_mandatory_desched_pending());
        assert_eq!(q.lock().blocked_len(), 1);
        assert_eq!(process::current_pid(), None);
        stage_prev_on_cpu(sw.old_pid as u64, sw.old_generation);
        {
            let mut remote = pcb.lock();
            let start = core::ptr::from_ref(&*remote).addr();
            assert!(
                !(start..start + core::mem::size_of::<Process>()).contains(&sw.old_ctx_ptr.addr())
            );
            // SAFETY: simulate the switch assembly while another CPU has
            // borrowed the whole PCB. Only the outgoing shadow is written.
            unsafe {
                (*sw.old_ctx_ptr).rip = 0xffff_ffff_8000_1234;
                (*sw.old_ctx_ptr).ss = 0x10;
            }
            remote.context.fx.data[0] = 0x5a;
            assert!(
                !finish_pending_prev(),
                "contended tail must retain the save"
            );
            assert!(remote.on_cpu.load(Ordering::Acquire));
            assert_eq!(remote.context.rip, 0x4000);
        }
        assert!(finish_pending_prev());
        {
            let mut old = pcb.lock();
            assert!(!old.on_cpu.load(Ordering::Acquire));
            assert_eq!(old.context.rip, 0xffff_ffff_8000_1234);
            assert_eq!(old.context.ss, 0x10);
            assert_eq!(old.context.fx.data[0], 0x5a);
            assert!(old.eevdf.needs_vruntime_place);
            assert_eq!(old.eevdf.vlag, 0);
            assert!(old.is_sched_stopped());
            assert!(process::resume_job_control_locked(
                &mut old, pid, generation
            ));
            assert_eq!(old.state, ProcessState::Ready);
        }
        // SAFETY: return the exclusive test slot to its original state.
        unsafe {
            (*idle.buf.get(), *idle.metadata.get()) = saved;
        }
        *Scheduler::current_process_slot().lock() = prev;
        process::remove_process_for_test(pid, &pcb);
    }

    /// Regression test for #460 (`sched-3`): 2,000 blocked threads + 20 runnable
    /// threads pinned to one CPU must publish `nr_running == 20` (excluding
    /// blocked residents), select a runnable task in 1 single bounded pass, and
    /// immediately unpark woken threads without scanning blocked residents.
    #[test]
    fn audit_460_sched_3_blocked_and_sleeping_tasks_excluded_from_nr_running_and_pick_cost() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        mm::publish_heap_budgets();
        let cpu = 0usize;
        let q = Scheduler::ready_queue_for_cpu(cpu).expect("rq 0");
        let base_runnable = q.lock().runnable_len();
        let base_total = q.lock().len();

        const BLOCKED_COUNT: usize = 52; // > 3 * SELECT_VISIT_BUDGET (16) and <= 64-PCB 1x CoreProcess budget
        const RUNNABLE_COUNT: usize = 6;
        const BASE_PID: usize = 10_000;
        let mut cleanup = MultiPidQueueCleanupGuard {
            cpu,
            entries: std::vec::Vec::with_capacity(BLOCKED_COUNT + RUNNABLE_COUNT),
        };
        let mut blocked_pcbs = std::vec::Vec::with_capacity(BLOCKED_COUNT);
        let mut runnable_pcbs = std::vec::Vec::with_capacity(RUNNABLE_COUNT);

        // Insert 2,000 blocked tasks with LOWER PIDs so they would sit ahead of
        // runnable tasks if mixed in a single map.
        for i in 0..BLOCKED_COUNT {
            let pid = BASE_PID + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("sched3-blk", ""),
                120,
            )
            .expect("sched3 blocked pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << cpu;
                proc.enter_blocked_at(0);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, cpu, 120, pid, Arc::clone(&pcb))
                .expect("enqueue blocked");
            cleanup.entries.push((pid, gen));
            blocked_pcbs.push(pcb);
        }

        // Published length MUST exclude all 2,000 blocked tasks!
        assert_eq!(Scheduler::published_queue_len(cpu), base_runnable);
        {
            let guard = q.lock();
            assert_eq!(guard.runnable_len(), base_runnable);
            assert_eq!(guard.blocked_len(), BLOCKED_COUNT);
            assert_eq!(guard.len(), base_total + BLOCKED_COUNT);
        }

        // Insert 20 runnable tasks at higher PIDs.
        for i in 0..RUNNABLE_COUNT {
            let pid = BASE_PID + BLOCKED_COUNT + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("sched3-run", ""),
                120,
            )
            .expect("sched3 runnable pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << cpu;
                proc.enter_ready_at(0);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, cpu, 120, pid, Arc::clone(&pcb))
                .expect("enqueue runnable");
            cleanup.entries.push((pid, gen));
            runnable_pcbs.push(pcb);
        }

        assert_eq!(
            Scheduler::published_queue_len(cpu),
            base_runnable + RUNNABLE_COUNT,
            "published nr_running must count ONLY the 20 runnable threads, not 2,000 blocked"
        );

        // Single bounded selection pass MUST find one of the 20 runnable tasks
        // immediately in 1 pass (<= SELECT_VISIT_BUDGET visits, 0 blocked visits).
        {
            let mut guard = q.lock();
            let sel = Scheduler::select_next_result_locked(&mut guard, cpu, cpu, None, None);
            let (chosen_pid, _) = sel
                .candidate
                .expect("must select a runnable task in 1 single pass despite 2,000 blocked tasks");
            assert!(
                chosen_pid >= BASE_PID + BLOCKED_COUNT
                    && chosen_pid < BASE_PID + BLOCKED_COUNT + RUNNABLE_COUNT
            );
            assert!(sel.visited <= SELECT_VISIT_BUDGET);
        }

        // Block all 20 runnable tasks off-CPU -> lazy parking during selection
        // must move all 20 into `LANE_BLOCKED` and drop published `nr_running` to 0!
        for pcb in &runnable_pcbs {
            pcb.lock().enter_blocked_at(0);
        }
        {
            let mut guard = q.lock();
            for _ in 0..3 {
                let sel = Scheduler::select_next_result_locked(&mut guard, cpu, cpu, None, None);
                assert!(sel.candidate.is_none());
            }
            assert_eq!(guard.runnable_len(), base_runnable);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable);
        }

        // Wake a single previously blocked task (`BASE_PID + 47`): `enter_ready_at`
        // publishes via `wake_ring`, and the very next single selection pass
        // unparks and selects it immediately with `visited == 1`!
        let woken_pid = BASE_PID + 47;
        blocked_pcbs[47].lock().enter_ready_at(1);
        {
            let mut guard = q.lock();
            let sel = Scheduler::select_next_result_locked(&mut guard, cpu, cpu, None, None);
            assert_eq!(
                sel.candidate.map(|(pid, _)| pid),
                Some(woken_pid),
                "woken task must be unparked and selected in 1 pass"
            );
            assert_eq!(sel.visited, base_runnable + 1);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + 1);
        }
    }

    /// Regression test for #460 (`sched-3`): work-stealing skips a queue of
    /// 80 blocked tasks (> STEAL_VISITS_PER_HOLD = 48) in O(1) (`nr_running == 0`)
    /// and completes a conclusive steal hold in `R` visits when `R = 4` pinned
    /// runnable tasks coexist with blocked residents; also verifies `PriorityQueues`
    /// lane isolation directly at 2,000 parked residents + 20 runnable entries.
    #[test]
    fn audit_460_sched_3_steal_hold_conclusive_with_blocked_residents() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        mm::publish_heap_budgets();
        let src_cpu = 0usize;
        let thief_cpu = 1usize;
        let q = Scheduler::ready_queue_for_cpu(src_cpu).expect("rq 0");
        let base_runnable = q.lock().runnable_len();

        const BLOCKED_COUNT: usize = 52; // > STEAL_VISITS_PER_HOLD (48), <= 64-PCB 1x CoreProcess budget
        const PINNED_RUNNABLE: usize = 4;
        const BASE_PID: usize = 13_000;
        let mut cleanup = MultiPidQueueCleanupGuard {
            cpu: src_cpu,
            entries: std::vec::Vec::with_capacity(BLOCKED_COUNT + PINNED_RUNNABLE),
        };

        for i in 0..BLOCKED_COUNT {
            let pid = BASE_PID + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("sched3-sblk", ""),
                120,
            )
            .expect("sched3 steal blocked pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << src_cpu;
                proc.enter_blocked_at(0);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, src_cpu, 120, pid, pcb).expect("enqueue blocked");
            cleanup.entries.push((pid, gen));
        }

        // 0 runnable tasks -> published len is 0, steal hold visits 0 and is conclusive!
        assert_eq!(Scheduler::published_queue_len(src_cpu), base_runnable);
        {
            let mut guard = q.lock();
            let mut cursor = SelectionCursorState::new();
            let hold = Scheduler::steal_hold_locked(
                &mut guard,
                Some(src_cpu),
                &mut cursor,
                thief_cpu,
                None,
            );
            assert!(hold.stolen.is_none());
            assert!(hold.conclusive);
            assert_eq!(hold.visited, base_runnable);
        }

        // Add 4 runnable tasks pinned strictly to `src_cpu`: thief `thief_cpu`
        // must examine ONLY those 4 entries and finish conclusively!
        for i in 0..PINNED_RUNNABLE {
            let pid = BASE_PID + BLOCKED_COUNT + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("sched3-spin", ""),
                120,
            )
            .expect("sched3 steal pinned pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << src_cpu;
                proc.enter_ready_at(0);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, src_cpu, 120, pid, pcb).expect("enqueue pinned");
            cleanup.entries.push((pid, gen));
        }

        assert_eq!(
            Scheduler::published_queue_len(src_cpu),
            base_runnable + PINNED_RUNNABLE
        );
        {
            let mut guard = q.lock();
            let mut cursor = SelectionCursorState::new();
            let hold = Scheduler::steal_hold_locked(
                &mut guard,
                Some(src_cpu),
                &mut cursor,
                thief_cpu,
                None,
            );
            assert!(hold.stolen.is_none());
            assert!(
                hold.conclusive,
                "steal hold with blocked + 4 pinned runnable tasks must be conclusive"
            );
            assert_eq!(hold.visited, base_runnable + PINNED_RUNNABLE);
        }

        // Direct 2,000-resident scale check on `PriorityQueues`: iterating
        // `LANE_RUNNABLE` touches ONLY the 20 runnable entries, never the 2,000 parked ones.
        let mut scale_q: PriorityQueues<usize> = PriorityQueues::new();
        for i in 0..2_000usize {
            scale_q
                .bucket_mut_in_lane(LANE_BLOCKED, 120)
                .try_insert(1000 + i, i)
                .expect("insert parked");
        }
        for i in 0..20usize {
            scale_q
                .bucket_mut_in_lane(LANE_RUNNABLE, 120)
                .try_insert(5000 + i, i)
                .expect("insert runnable");
        }
        assert_eq!(scale_q.len(), 2_020);
        assert_eq!(scale_q.runnable_len(), 20);
        assert_eq!(scale_q.blocked_len(), 2_000);
        let mut visited_runnable = 0usize;
        for (_prio, bucket) in scale_q.iter_lane(LANE_RUNNABLE) {
            for (pid, _) in bucket.iter() {
                assert!((5000..5020).contains(pid));
                visited_runnable += 1;
            }
        }
        assert_eq!(visited_runnable, 20);
    }

    /// Regression test for #460 (`sched-3`): bursting > WAKE_HINT_SLOTS (100)
    /// simultaneous wakes loses zero tasks (overflow reconciliation unparks
    /// all 100), and sleeping tasks in `LANE_TIMED` stay excluded until their
    /// deadline expires and unpark immediately thereafter.
    #[test]
    fn audit_460_sched_3_wake_ring_overflow_and_timed_sleep_unpark_lossless() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        mm::publish_heap_budgets();
        let cpu = 0usize;
        let q = Scheduler::ready_queue_for_cpu(cpu).expect("rq 0");
        let base_runnable = q.lock().runnable_len();

        const BURST: usize = 50; // <= 64-PCB 1x CoreProcess budget; we push >64 wake hints to overflow the 64-slot ring
        const BASE_PID: usize = 16_000;
        let mut cleanup = MultiPidQueueCleanupGuard {
            cpu,
            entries: std::vec::Vec::with_capacity(BURST + 1),
        };
        let mut pcbs = std::vec::Vec::with_capacity(BURST);

        for i in 0..BURST {
            let pid = BASE_PID + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("sched3-ovf", ""),
                120,
            )
            .expect("sched3 overflow pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << cpu;
                proc.enter_blocked_at(0);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, cpu, 120, pid, Arc::clone(&pcb))
                .expect("enqueue burst");
            cleanup.entries.push((pid, gen));
            pcbs.push(pcb);
        }
        assert_eq!(Scheduler::published_queue_len(cpu), base_runnable);

        // Simultaneously wake all 50 tasks and push 20 extra hints so total
        // pushes (70) overflow the 64-slot ring and arm blocked reconciliation.
        for pcb in &pcbs {
            pcb.lock().enter_ready_at(1);
        }
        for i in 0..20usize {
            steal_hint::hint().publish_pid(BASE_PID + i);
        }
        assert!(steal_hint::hint().has_pending_unpark(cpu));

        // Drive bounded sync passes until reconciliation completes; ALL 100
        // tasks must be unparked with zero losses!
        {
            let mut guard = q.lock();
            for _ in 0..16 {
                let now_tick = kernel_core::get_ticks();
                let now_ns = now_tick.saturating_mul(TICK_NS);
                let mono_ns = kernel_core::time::monotonic_ns();
                let rt_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
                if !Scheduler::sync_runnable_index_locked(
                    &mut guard, cpu, now_tick, now_ns, mono_ns, rt_ns, false,
                ) {
                    break;
                }
            }
            assert_eq!(
                guard.runnable_len(),
                base_runnable + BURST,
                "lossless overflow reconciliation must unpark all 100 woken tasks"
            );
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + BURST);
        }

        // Now test a sleeping task landing in `LANE_TIMED`: excluded before
        // deadline, then unparked when the deadline expires.
        let sleep_pid = BASE_PID + BURST;
        let sleep_pcb = Process::try_new_pcb(
            sleep_pid,
            1,
            ProcessNameSnapshot::from_parts("sched3-slp", ""),
            120,
        )
        .expect("sched3 sleep pcb");
        let now_tick = kernel_core::get_ticks();
        let wake_tick = now_tick.saturating_add(50);
        let gen = {
            let mut proc = sleep_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.enter_ready_at(now_tick);
            proc.set_sleep_until_tick_locked(wake_tick, now_tick);
            proc.generation
        };
        Scheduler::insert_ready_detached(q, cpu, 120, sleep_pid, Arc::clone(&sleep_pcb))
            .expect("enqueue sleeper");
        cleanup.entries.push((sleep_pid, gen));

        {
            let guard = q.lock();
            assert_eq!(guard.timed_len(), 1);
            assert_eq!(guard.runnable_len(), base_runnable + BURST);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + BURST);
        }

        // Simulate deadline expiry (`now_tick == wake_tick`) and reconcile.
        {
            let mut guard = q.lock();
            let wake_ns = wake_tick.saturating_mul(TICK_NS);
            let mono_ns = kernel_core::time::monotonic_ns();
            let rt_ns = sched_policy::rt_clock_now_ns(mono_ns, wake_ns);
            let _ = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, wake_tick, wake_ns, mono_ns, rt_ns, false,
            );
            assert_eq!(guard.timed_len(), 0);
            assert_eq!(guard.runnable_len(), base_runnable + BURST + 1);
            assert_eq!(
                Scheduler::published_queue_len(cpu),
                base_runnable + BURST + 1
            );
        }
    }

    /// Regression test for #460 (`sched-3`):
    /// (a) a cgroup-throttled (`CpuQuotaEligibility::ThrottledUntil`) task is
    ///     parked in `LANE_TIMED`, excluded from `nr_running`, and unparked
    ///     back into `LANE_RUNNABLE` once its throttle expires and
    ///     `mark_timed_reconcile_all()` + `sync_runnable_index_locked()` run;
    /// (b) `request_process_exit_locked()` unparks both a `ptrace_stopped` task
    ///     and a sleeping (`sleep_until_tick`) task back into `LANE_RUNNABLE`.
    #[test]
    fn audit_460_sched_3_cgroup_throttle_and_fatal_exit_unpark() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let _guard = SchedTestGuard::new(0);
        mm::publish_heap_budgets();
        let cpu = 0usize;
        let q = Scheduler::ready_queue_for_cpu(cpu).expect("rq 0");
        let base_runnable = q.lock().runnable_len();

        let cg = cgroup::create_cgroup(0, CgroupControllers::CPU).expect("sched3 throttle cg");
        let _cg_guard = CgroupCleanupGuard(cg.id());
        cg.set_limit(CgroupLimits {
            cpu_max: Some((5_000, 100_000)),
            ..Default::default()
        })
        .expect("set cgroup cpu quota");

        let mut cleanup = MultiPidQueueCleanupGuard {
            cpu,
            entries: std::vec::Vec::with_capacity(3),
        };

        let now_tick = kernel_core::get_ticks();
        let now_ns = now_tick.saturating_mul(TICK_NS);
        let mono_ns = kernel_core::time::monotonic_ns();
        let rt_ns = sched_policy::rt_clock_now_ns(mono_ns, now_ns);

        // Exhaust the 5 ms quota at `now_ns` so the cgroup becomes throttled.
        let _ = cgroup::charge_cpu_quota(cg.id(), 10_000_000, now_ns);
        let throttle_until =
            match cgroup::check_cpu_quota_eligibility_for_cpu(cg.id(), now_ns, None) {
                cgroup::CpuQuotaEligibility::ThrottledUntil(until) => until,
                other => panic!("expected ThrottledUntil after quota overrun, got {other:?}"),
            };
        assert!(throttle_until > now_ns);

        // (a) Insert Ready task belonging to the throttled cgroup: must park in
        //     `LANE_TIMED` and remain excluded from `nr_running`.
        let throttled_pid = 17_001usize;
        let throttled_pcb = Process::try_new_pcb(
            throttled_pid,
            1,
            ProcessNameSnapshot::from_parts("sched3-thr", ""),
            120,
        )
        .expect("sched3 throttled pcb");
        let throttled_gen = {
            let mut proc = throttled_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.cgroup_id = cg.id();
            proc.enter_ready_at(now_tick);
            proc.generation
        };
        Scheduler::insert_ready_detached(q, cpu, 120, throttled_pid, Arc::clone(&throttled_pcb))
            .expect("enqueue throttled task");
        cleanup.entries.push((throttled_pid, throttled_gen));

        {
            let mut guard = q.lock();
            assert_eq!(guard.timed_len(), 1);
            assert!(guard
                .bucket_in_lane(LANE_TIMED, 120)
                .contains_key(&throttled_pid));
            assert_eq!(guard.runnable_len(), base_runnable);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable);

            // Reconciling before throttle expiry keeps the task parked in `LANE_TIMED`.
            let _ = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, now_tick, now_ns, mono_ns, rt_ns, false,
            );
            assert_eq!(guard.timed_len(), 1);
            assert_eq!(guard.runnable_len(), base_runnable);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable);
        }

        // Once the throttle window expires, `mark_timed_reconcile_all()` +
        // `sync_runnable_index_locked()` unparks it back into `LANE_RUNNABLE`.
        let expired_ns = throttle_until;
        let expired_tick = expired_ns.div_ceil(TICK_NS);
        let expired_rt_ns = sched_policy::rt_clock_now_ns(mono_ns, expired_ns);
        assert_eq!(
            cgroup::check_cpu_quota_eligibility_for_cpu(cg.id(), expired_ns, None),
            cgroup::CpuQuotaEligibility::Eligible
        );
        steal_hint::hint().mark_timed_reconcile_all();
        {
            let mut guard = q.lock();
            let _ = Scheduler::sync_runnable_index_locked(
                &mut guard,
                cpu,
                expired_tick,
                expired_ns,
                mono_ns,
                expired_rt_ns,
                false,
            );
            assert_eq!(guard.timed_len(), 0);
            assert!(guard
                .bucket_in_lane(LANE_RUNNABLE, 120)
                .contains_key(&throttled_pid));
            assert_eq!(guard.runnable_len(), base_runnable + 1);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + 1);
        }

        // (b) `request_process_exit_locked()` (via `request_process_exit_arc`)
        //     must unpark both a `ptrace_stopped` task (in `LANE_BLOCKED`) and
        //     a sleeping (`sleep_until_tick`) task (in `LANE_TIMED`) back into
        //     `LANE_RUNNABLE` even before the sleep deadline expires.
        let ptrace_pid = 17_002usize;
        let ptrace_pcb = Process::try_new_pcb(
            ptrace_pid,
            1,
            ProcessNameSnapshot::from_parts("sched3-ptr", ""),
            120,
        )
        .expect("sched3 ptrace pcb");
        let ptrace_gen = {
            let mut proc = ptrace_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.enter_ready_at(now_tick);
            proc.ptrace_stopped = true;
            proc.generation
        };
        Scheduler::insert_ready_detached(q, cpu, 120, ptrace_pid, Arc::clone(&ptrace_pcb))
            .expect("enqueue ptrace_stopped task");
        cleanup.entries.push((ptrace_pid, ptrace_gen));

        let sleep_pid = 17_003usize;
        let sleep_pcb = Process::try_new_pcb(
            sleep_pid,
            1,
            ProcessNameSnapshot::from_parts("sched3-slpk", ""),
            120,
        )
        .expect("sched3 sleeping pcb");
        let sleep_gen = {
            let mut proc = sleep_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.enter_ready_at(now_tick);
            proc.set_sleep_until_tick_locked(now_tick.saturating_add(1_000), now_tick);
            proc.generation
        };
        Scheduler::insert_ready_detached(q, cpu, 120, sleep_pid, Arc::clone(&sleep_pcb))
            .expect("enqueue sleeping task");
        cleanup.entries.push((sleep_pid, sleep_gen));

        {
            let guard = q.lock();
            assert!(guard
                .bucket_in_lane(LANE_BLOCKED, 120)
                .contains_key(&ptrace_pid));
            assert!(guard
                .bucket_in_lane(LANE_TIMED, 120)
                .contains_key(&sleep_pid));
            assert_eq!(guard.runnable_len(), base_runnable + 1);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + 1);
        }

        assert!(process::request_process_exit_arc(&ptrace_pcb, 128 + 9));
        assert!(process::request_process_exit_arc(&sleep_pcb, 128 + 9));
        assert!(!ptrace_pcb.lock().ptrace_stopped);
        assert_eq!(sleep_pcb.lock().sleep_until_tick.load(Ordering::Acquire), 0);
        assert!(steal_hint::hint().has_pending_unpark(cpu));

        {
            let mut guard = q.lock();
            let _ = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, now_tick, now_ns, mono_ns, rt_ns, false,
            );
            assert!(!guard
                .bucket_in_lane(LANE_BLOCKED, 120)
                .contains_key(&ptrace_pid));
            assert!(!guard
                .bucket_in_lane(LANE_TIMED, 120)
                .contains_key(&sleep_pid));
            assert!(guard
                .bucket_in_lane(LANE_RUNNABLE, 120)
                .contains_key(&ptrace_pid));
            assert!(guard
                .bucket_in_lane(LANE_RUNNABLE, 120)
                .contains_key(&sleep_pid));
            assert_eq!(guard.runnable_len(), base_runnable + 3);
            assert_eq!(Scheduler::published_queue_len(cpu), base_runnable + 3);
        }
    }

    #[test]
    fn rt_bandwidth_replenish_between_completed_sweeps_unparks_before_timer_irq() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let cpu = 0usize;
        let _guard = SchedTestGuard::new(cpu);
        let prev_period = sched_policy::get_rt_period_us();
        let prev_runtime = sched_policy::get_rt_runtime_us();
        struct RtCfgRestore(u64, i64);
        impl Drop for RtCfgRestore {
            fn drop(&mut self) {
                let _ = sched_policy::set_rt_runtime_us(-1);
                let _ = sched_policy::set_rt_period_us(self.0);
                let _ = sched_policy::set_rt_runtime_us(self.1);
            }
        }
        let _restore = RtCfgRestore(prev_period, prev_runtime);

        // Configure a sub-tick RT bandwidth period (500 us < 1 ms TICK_NS) so
        // replenishment happens strictly before the synthetic `rt_now + TICK_NS`
        // polling fallback and before any timer IRQ publishes reconciliation.
        assert!(sched_policy::set_rt_runtime_us(100).is_ok());
        assert!(sched_policy::set_rt_period_us(500).is_ok());
        // Advance one tick past the new RT configuration epoch timestamp so
        // subsequent RT accounting is strictly post-epoch (`now_ns > cfg_epoch_since_ns`).
        kernel_core::time::on_timer_tick();

        let q = Scheduler::current_ready_queue();
        let now_tick = kernel_core::get_ticks();
        let now_ns = now_tick.saturating_mul(TICK_NS);
        let mono_ns = kernel_core::time::monotonic_ns();
        let rt_now = sched_policy::rt_clock_now_ns(mono_ns, now_ns);
        assert!(sched_policy::rt_bandwidth_account(
            cpu,
            rt_now,
            SchedClass::RealTime,
            150_000,
        ));
        let until = sched_policy::rt_bandwidth_throttled_until_ns(cpu)
            .expect("finite RT bandwidth throttle deadline");
        assert!(
            until > rt_now && until < rt_now.saturating_add(TICK_NS),
            "expected sub-tick RT deadline: rt_now={rt_now} until={until}"
        );

        let rt_pid = 17_101usize;
        let fair_pid = 17_102usize;
        let rt_pcb = Process::try_new_pcb(
            rt_pid,
            1,
            ProcessNameSnapshot::from_parts("rt-subtick", ""),
            10,
        )
        .expect("rt pcb");
        let rt_gen = {
            let mut proc = rt_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.sched_policy = sched_policy::SCHED_FIFO;
            proc.enter_ready_at(now_tick);
            proc.generation
        };
        let fair_pcb = Process::try_new_pcb(
            fair_pid,
            1,
            ProcessNameSnapshot::from_parts("fair-peer", ""),
            120,
        )
        .expect("fair pcb");
        let fair_gen = {
            let mut proc = fair_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.enter_ready_at(now_tick);
            proc.generation
        };

        struct Cleanup {
            cpu: usize,
            entries: alloc::vec::Vec<(Pid, u64)>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut guard = Scheduler::current_ready_queue().lock();
                for &(pid, generation) in &self.entries {
                    let _ = Scheduler::remove_identity_from_ready_queues(
                        &mut guard,
                        Some(self.cpu),
                        pid,
                        generation,
                    );
                }
            }
        }
        let mut cleanup = Cleanup {
            cpu,
            entries: alloc::vec::Vec::new(),
        };
        Scheduler::insert_ready_detached(q, cpu, 10, rt_pid, Arc::clone(&rt_pcb))
            .expect("enqueue rt");
        cleanup.entries.push((rt_pid, rt_gen));
        Scheduler::insert_ready_detached(q, cpu, 120, fair_pid, Arc::clone(&fair_pcb))
            .expect("enqueue fair");
        cleanup.entries.push((fair_pid, fair_gen));

        // Pass 1 (while throttled): RT task parks in `LANE_TIMED` with its real
        // sub-tick replenishment deadline recorded in `earliest_rt_ns`, and a
        // completed sweep dispatches the lower-priority Fair peer.
        let mut cursor = SelectionCursorState::new();
        {
            let mut guard = q.lock();
            let first = Scheduler::select_next_with_cursor_in_queue(
                &mut guard,
                Some(cpu),
                cpu,
                None,
                &mut cursor,
                0,
                SELECT_VISIT_BUDGET,
                false,
                None,
            );
            assert_eq!(
                first.candidate.as_ref().map(|(pid, _)| *pid),
                Some(fair_pid),
                "throttled RT task must park while Fair peer runs"
            );
            assert!(guard.bucket_in_lane(LANE_TIMED, 10).contains_key(&rt_pid));
            // SAFETY: caller holds `READY_QUEUE[cpu]`.
            let rstate = unsafe { &*PARKED_RECONCILE_STATE[cpu].0.get() };
            assert_eq!(
                rstate.earliest_rt_ns, until,
                "PARKED_RECONCILE_STATE must persist the real RT replenish deadline"
            );
            assert!(rstate.timed_cursor.is_none());
        }

        // Before `until`, `timed_deadline_due` stays false; the instant the RT
        // clock reaches `until` (strictly `< rt_now + TICK_NS`, with ZERO tick
        // advance, ZERO timer IRQ, and ZERO `mark_timed_reconcile`),
        // `timed_deadline_due` fires and `sync_runnable_index_locked` unparks
        // `rt_pid` back into `LANE_RUNNABLE` immediately.
        {
            let mut guard = q.lock();
            // SAFETY: caller holds `READY_QUEUE[cpu]`.
            let rstate = unsafe { &*PARKED_RECONCILE_STATE[cpu].0.get() };
            assert!(!rstate.timed_deadline_due(now_tick, now_ns, mono_ns, rt_now));
            assert!(rstate.timed_deadline_due(now_tick, now_ns, mono_ns, until));

            let incomplete = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, now_tick, now_ns, mono_ns, until, false,
            );
            assert!(!incomplete);
            assert!(!guard.bucket_in_lane(LANE_TIMED, 10).contains_key(&rt_pid));
            assert!(guard
                .bucket_in_lane(LANE_RUNNABLE, 10)
                .contains_key(&rt_pid));
            assert_eq!(
                dispatch_class(&rt_pcb.lock(), cpu, until),
                Some(SchedClass::RealTime)
            );
        }

        // Verify zero-runtime throttling (`rt_runtime_us == 0`, where
        // `rt_bandwidth_throttled_until_ns` is `None`) retains the synthetic
        // `rt_now + TICK_NS` polling fallback.
        assert!(sched_policy::set_rt_runtime_us(0).is_ok());
        assert_eq!(sched_policy::rt_bandwidth_throttled_until_ns(cpu), None);
        let fallback_cls = Scheduler::classify_task_lane_locked(
            &rt_pcb.lock(),
            cpu,
            now_tick,
            now_ns,
            mono_ns,
            until,
            false,
            false,
        );
        assert!(matches!(
            fallback_cls,
            Some(TaskLaneClassification::Timed {
                rt_ns: Some(ns),
                ..
            }) if ns == until.saturating_add(TICK_NS)
        ));
    }

    #[test]
    fn rt_bandwidth_replenish_mid_sweep_with_fair_cursor_restarts_and_unparks() {
        let _serial = SCHED_INTEGRATION_LOCK.lock().expect("sched test lock");
        let cpu = 0usize;
        let _guard = SchedTestGuard::new(cpu);
        let prev_period = sched_policy::get_rt_period_us();
        let prev_runtime = sched_policy::get_rt_runtime_us();
        struct RtCfgRestore(u64, i64);
        impl Drop for RtCfgRestore {
            fn drop(&mut self) {
                let _ = sched_policy::set_rt_runtime_us(-1);
                let _ = sched_policy::set_rt_period_us(self.0);
                let _ = sched_policy::set_rt_runtime_us(self.1);
            }
        }
        let _restore = RtCfgRestore(prev_period, prev_runtime);

        assert!(sched_policy::set_rt_runtime_us(100).is_ok());
        assert!(sched_policy::set_rt_period_us(500).is_ok());
        kernel_core::time::on_timer_tick();

        let q = Scheduler::current_ready_queue();
        let now_tick = kernel_core::get_ticks();
        let now_ns = now_tick.saturating_mul(TICK_NS);
        let mono_ns = kernel_core::time::monotonic_ns();
        let rt_now = sched_policy::rt_clock_now_ns(mono_ns, now_ns);

        struct Cleanup {
            cpu: usize,
            entries: alloc::vec::Vec<(Pid, u64)>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut guard = Scheduler::current_ready_queue().lock();
                for &(pid, generation) in &self.entries {
                    let _ = Scheduler::remove_identity_from_ready_queues(
                        &mut guard,
                        Some(self.cpu),
                        pid,
                        generation,
                    );
                }
            }
        }
        let mut cleanup = Cleanup {
            cpu,
            entries: alloc::vec::Vec::new(),
        };

        // Populate `LANE_TIMED` with > SELECT_VISIT_BUDGET sleeping Fair tasks
        // so a priority-inclusive sweep starts while RT is UNTHROTTLED and
        // pauses with a Fair-tail `timed_cursor = Some((120, _))`.
        let base_fair_pid = 17_200usize;
        for i in 0..(SELECT_VISIT_BUDGET + 4) {
            let pid = base_fair_pid + i;
            let pcb = Process::try_new_pcb(
                pid,
                1,
                ProcessNameSnapshot::from_parts("fair-sleep", ""),
                120,
            )
            .expect("fair sleep pcb");
            let gen = {
                let mut proc = pcb.lock();
                proc.allowed_cpus = 1u64 << cpu;
                proc.enter_ready_at(now_tick);
                proc.set_sleep_until_tick_locked(now_tick.saturating_add(1_000), now_tick);
                proc.generation
            };
            Scheduler::insert_ready_detached(q, cpu, 120, pid, pcb).expect("enqueue fair sleep");
            cleanup.entries.push((pid, gen));
        }

        // Start a priority-inclusive timed sweep while RT is unthrottled.
        steal_hint::hint().mark_timed_reconcile(cpu);
        {
            let mut guard = q.lock();
            let incomplete = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, now_tick, now_ns, mono_ns, rt_now, false,
            );
            assert!(incomplete);
            // SAFETY: caller holds `READY_QUEUE[cpu]`.
            let rstate = unsafe { &*PARKED_RECONCILE_STATE[cpu].0.get() };
            assert!(rstate.timed_sweep_includes_priority);
            assert!(!rstate.timed_sweep_rt_throttled);
            assert!(rstate.timed_cursor.is_some_and(|(prio, _)| prio == 120));
        }

        // Mid-sweep: throttle RT with a sub-tick deadline and park a Ready RT
        // task behind the active Fair-tail `timed_cursor`.
        assert!(sched_policy::rt_bandwidth_account(
            cpu,
            rt_now,
            SchedClass::RealTime,
            150_000,
        ));
        let until = sched_policy::rt_bandwidth_throttled_until_ns(cpu)
            .expect("finite RT bandwidth throttle deadline");
        assert!(until > rt_now && until < rt_now.saturating_add(TICK_NS));

        let rt_pid = 17_299usize;
        let rt_pcb = Process::try_new_pcb(
            rt_pid,
            1,
            ProcessNameSnapshot::from_parts("rt-midsweep", ""),
            10,
        )
        .expect("rt midsweep pcb");
        let rt_gen = {
            let mut proc = rt_pcb.lock();
            proc.allowed_cpus = 1u64 << cpu;
            proc.sched_policy = sched_policy::SCHED_FIFO;
            proc.enter_ready_at(now_tick);
            proc.generation
        };
        Scheduler::insert_ready_detached(q, cpu, 10, rt_pid, Arc::clone(&rt_pcb))
            .expect("enqueue throttled rt behind fair cursor");
        cleanup.entries.push((rt_pid, rt_gen));

        {
            let mut guard = q.lock();
            assert!(guard.bucket_in_lane(LANE_TIMED, 10).contains_key(&rt_pid));
            // SAFETY: caller holds `READY_QUEUE[cpu]`.
            let rstate = unsafe { &*PARKED_RECONCILE_STATE[cpu].0.get() };
            assert!(
                rstate.timed_sweep_rt_throttled,
                "parking RT behind an active Fair-tail cursor must arm timed_sweep_rt_throttled"
            );
            assert!(rstate.timed_cursor.is_some_and(|(prio, _)| prio == 120));

            // Sub-tick replenishment before any timer IRQ or `mark_timed_reconcile`:
            // resuming the sweep at `rt_now_ns = until` must invalidate the
            // Fair-tail cursor, restart from priority 0, and unpark `rt_pid`.
            let _ = Scheduler::sync_runnable_index_locked(
                &mut guard, cpu, now_tick, now_ns, mono_ns, until, false,
            );
            assert!(!guard.bucket_in_lane(LANE_TIMED, 10).contains_key(&rt_pid));
            assert!(guard
                .bucket_in_lane(LANE_RUNNABLE, 10)
                .contains_key(&rt_pid));
        }
    }
}
