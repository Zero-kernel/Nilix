//! 同步原语
//!
//! 提供内核空间的同步机制，包括：
//! - 等待队列（WaitQueue）：用于进程阻塞/唤醒
//! - 互斥锁（KMutex）：内核互斥锁（可阻塞）
//! - 信号量（Semaphore）：计数信号量
//!
//! 这些原语是管道、消息队列阻塞操作的基础

use core::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use kernel_core::process::{self, ProcessId, ProcessState};
use mm::{
    AdmittedAllocError, AdmittedDeque, HeapAdmissionError, HeapClass,
    PreparedAdmittedDequeCapacity, RetiredAdmittedDequeCapacity,
};
use spin::Mutex;
use x86_64::instructions::interrupts;

/// 纳秒到毫秒 Tick 的转换常量（时钟频率 1kHz）
const NS_PER_MS: u64 = 1_000_000;

/// High bit tags a WaitQueue entry generation as a **process** generation
/// (`Process.generation`) rather than a per-queue wait counter.
///
/// `prepare_to_wait` (pipe / condvar path — the R171 residual producer) stamps
/// `(Process.generation | PROCESS_GEN_TAG)`. `wait_with_timeout` keeps plain
/// queue-local gens (tag clear). Wake paths that see the tag require
/// `pcb.generation == stamped` before readying — closing PID-recycling
/// misdirect when a stale non-Blocked entry lingers and the PID is reused.
const PROCESS_GEN_TAG: u64 = 1u64 << 63;

#[inline]
fn stamp_process_generation(process_gen: u64) -> u64 {
    (process_gen & !PROCESS_GEN_TAG) | PROCESS_GEN_TAG
}

#[inline]
fn is_process_generation_stamp(entry_gen: u64) -> bool {
    (entry_gen & PROCESS_GEN_TAG) != 0
}

#[inline]
fn unstamp_process_generation(entry_gen: u64) -> u64 {
    entry_gen & !PROCESS_GEN_TAG
}

/// 等待结果
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    /// 被正常唤醒
    Woken,
    /// 等待超时
    TimedOut,
    /// 队列已关闭
    Closed,
    /// 无当前进程
    NoProcess,
    /// (F3): 等待期间检测到挂起的 kill —— 以 EINTR 中断阻塞，而非重新挂起。
    Interrupted,
    /// Waiter or timer metadata admission failed without publishing
    /// a partial wait transaction.
    ResourceExhausted,
}

/// Linear token for one fully published queue/timer wait. The exact
/// generation and sequence make finish/cancel unable to consume a newer wait.
pub(crate) struct WaitTicket {
    pid: ProcessId,
    generation: u64,
    wait_seq: Option<u64>,
    /// PI parity (review D2-2): only a kill or an exec handoff to this
    /// task (review D2-A) ends this wait; a handler signal neither aborts the
    /// arm nor ends the sleep (Linux `TASK_KILLABLE`).
    killable: bool,
}

pub(crate) enum PrepareWait {
    Immediate(WaitOutcome),
    Armed(WaitTicket),
}

/// Each live entry owns one reference to its PID, across all queues. A zero
/// count proves absence. Nonzero counts (including stale entries on other
/// queues) require an exact search of this FIFO. Saturation sticks at MAX
/// so even overlapping registrations can never wrap to a false negative.
///
/// The queue lock orders publication and revalidation of its own entries.
/// Cross-queue updates need only atomic modification order, since they cannot
/// remove a reference owned by this queue. No per-queue allocation is needed.
static QUEUED_PID_REFS: [AtomicU8; process::PID_MAX + 1] =
    [const { AtomicU8::new(0) }; process::PID_MAX + 1];

struct WaitQueueEntry {
    pid: ProcessId,
    generation: u64,
}

impl WaitQueueEntry {
    fn new(pid: ProcessId, generation: u64) -> Self {
        if let Some(slot) = QUEUED_PID_REFS.get(pid) {
            let _ = slot.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1));
        }
        Self { pid, generation }
    }

    fn position<'a>(mut entries: impl Iterator<Item = &'a Self>, pid: ProcessId) -> Option<usize> {
        if QUEUED_PID_REFS
            .get(pid)
            .is_some_and(|slot| slot.load(Ordering::Relaxed) == 0)
        {
            return None;
        }
        entries.position(|entry| entry.pid == pid)
    }

    fn into_parts(self) -> (ProcessId, u64) {
        (self.pid, self.generation)
    }
}

// Moving entries during admitted growth preserves their references. Removal,
// failed publication, draining and destruction all release them exactly once.
impl Drop for WaitQueueEntry {
    fn drop(&mut self) {
        if let Some(slot) = QUEUED_PID_REFS.get(self.pid) {
            let _ = slot.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                if n == u8::MAX {
                    None
                } else {
                    n.checked_sub(1)
                }
            });
        }
    }
}

/// Backing prepared outside resource locks for one possible WaitQueue enqueue.
///
/// Both unused prepared backing and retired installed backing remain owned by
/// this token.  Callers that hold another resource lock (notably `Pipe.inner`)
/// keep the token alive until that lock is released, so neither allocation nor
/// deallocation can recurse into the global heap from the critical section.
#[must_use = "prepared wait capacity owns heap state until it is dropped safely"]
pub(crate) struct PreparedWaitQueueCapacity {
    pid: Option<ProcessId>,
    prepared: Option<PreparedAdmittedDequeCapacity<WaitQueueEntry>>,
    retired_replaced: Option<RetiredAdmittedDequeCapacity<WaitQueueEntry>>,
    retired_empty: Option<RetiredAdmittedDequeCapacity<WaitQueueEntry>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrepareToWaitCapacityOutcome {
    Prepared(bool),
    RetryCapacity,
}

struct PreparedWaitTransactionCapacity {
    queue: PreparedWaitQueueCapacity,
    timer_prepared: Option<PreparedAdmittedDequeCapacity<TimedWaiter>>,
    timer_retired_replaced: Option<RetiredAdmittedDequeCapacity<TimedWaiter>>,
    timer_retired_empty: Option<RetiredAdmittedDequeCapacity<TimedWaiter>>,
}

/// 定时等待者记录
#[derive(Debug, Clone, Copy)]
struct TimedWaiter {
    /// 等待的进程ID
    pid: ProcessId,
    /// 超时截止时间（tick）
    deadline_tick: u64,
    /// The globally-unique wait sequence (`process::alloc_wait_seq`) this
    /// timer belongs to. The timer IRQ matches it against the PCB's
    /// `active_wait_seq` to wake EXACTLY this wait WITHOUT dereferencing a
    /// `WaitQueue` — replacing the former `queue: usize` pointer that was the SMP
    /// use-after-free (the IRQ could deref it after a concurrent `WaitQueue` free).
    seq: u64,
    /// The exact `wait_with_timeout` generation this timer belongs to.
    /// Carried into the per-PCB `wq_timeout_marker` (via `wq_timeout_wake_by_seq`)
    /// so the wait epilogue's exact-gen `consume_wq_timeout` can match it and reject
    /// stale flags.
    generation: u64,
}

/// Number of cache-line-aligned shards backing timed futex/WaitQueue waits.
/// Sharded by `pid & (TIMED_WAITER_SHARDS - 1)` so independent CPUs do not
/// contend on one global lock during arm/cancel or timer-tick expiry.
const TIMED_WAITER_SHARDS: usize = 16;

#[inline]
fn timed_waiter_shard_index(pid: ProcessId) -> usize {
    pid & (TIMED_WAITER_SHARDS - 1)
}

/// Sentinel stored in `TIMED_WAITER_SLOTS[pid]` when `pid` has no entry in
/// its shard's min-heap.
const TIMED_WAITER_SLOT_ABSENT: u16 = u16::MAX;

/// O(1) PID -> heap-index lookup table. Each slot `pid` is read/written ONLY
/// while holding `TIMED_WAITERS[timed_waiter_shard_index(pid)].heap` lock
/// (since INVARIANT VII guarantees at most one in-flight timed wait per PID).
static TIMED_WAITER_SLOTS: [AtomicU16; process::PID_MAX + 1] =
    [const { AtomicU16::new(TIMED_WAITER_SLOT_ABSENT) }; process::PID_MAX + 1];

#[inline]
fn timer_earlier(a: &TimedWaiter, b: &TimedWaiter) -> bool {
    (a.deadline_tick, a.seq) < (b.deadline_tick, b.seq)
}

/// Binary min-heap of [`TimedWaiter`] ordered by `(deadline_tick, seq)` over
/// an [`AdmittedDeque`] charged to [`HeapClass::Futex`].
///
/// Supports O(1) earliest-deadline peek, O(log n) upsert/replace/cancel (with
/// O(1) PID lookup via `TIMED_WAITER_SLOTS` on production shards), and
/// allocation-free IRQ expiry in deadline order.
struct TimedWaiterHeap {
    entries: AdmittedDeque<TimedWaiter>,
    use_pid_index: bool,
}

impl TimedWaiterHeap {
    const fn new_indexed() -> Self {
        Self {
            entries: AdmittedDeque::new(HeapClass::Futex),
            use_pid_index: true,
        }
    }

    fn new_local() -> Self {
        Self {
            entries: AdmittedDeque::new(HeapClass::Futex),
            use_pid_index: false,
        }
    }

    #[inline]
    fn class(&self) -> HeapClass {
        self.entries.class()
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn earliest_deadline(&self) -> u64 {
        self.entries
            .front()
            .map_or(u64::MAX, |timer| timer.deadline_tick)
    }

    #[inline]
    fn set_pid_slot(&self, pid: ProcessId, idx: usize) {
        if self.use_pid_index && pid <= process::PID_MAX {
            let encoded = if idx < TIMED_WAITER_SLOT_ABSENT as usize {
                idx as u16
            } else {
                TIMED_WAITER_SLOT_ABSENT
            };
            TIMED_WAITER_SLOTS[pid].store(encoded, Ordering::Relaxed);
        }
    }

    #[inline]
    fn clear_pid_slot(&self, pid: ProcessId) {
        if self.use_pid_index && pid <= process::PID_MAX {
            TIMED_WAITER_SLOTS[pid].store(TIMED_WAITER_SLOT_ABSENT, Ordering::Relaxed);
        }
    }

    fn position_of(&self, pid: ProcessId) -> Option<usize> {
        if self.use_pid_index && pid <= process::PID_MAX {
            let slot = TIMED_WAITER_SLOTS[pid].load(Ordering::Relaxed);
            if slot != TIMED_WAITER_SLOT_ABSENT {
                let idx = slot as usize;
                if let Some(entry) = self.entries.get(idx) {
                    if entry.pid == pid {
                        return Some(idx);
                    }
                }
            }
            if self.entries.len() < TIMED_WAITER_SLOT_ABSENT as usize {
                return None;
            }
        }
        self.entries.iter().position(|timer| timer.pid == pid)
    }

    #[inline]
    fn contains_pid(&self, pid: ProcessId) -> bool {
        self.position_of(pid).is_some()
    }

    fn swap_at(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let va = self.entries[a];
        let vb = self.entries[b];
        self.entries[a] = vb;
        self.entries[b] = va;
        self.set_pid_slot(vb.pid, a);
        self.set_pid_slot(va.pid, b);
    }

    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if timer_earlier(&self.entries[idx], &self.entries[parent]) {
                self.swap_at(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.entries.len();
        loop {
            let left = idx * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest =
                if right < len && timer_earlier(&self.entries[right], &self.entries[left]) {
                    right
                } else {
                    left
                };
            if timer_earlier(&self.entries[smallest], &self.entries[idx]) {
                self.swap_at(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }

    fn upsert_reserved(&mut self, timer: TimedWaiter) -> Result<(), TimedWaiter> {
        if let Some(pos) = self.position_of(timer.pid) {
            self.entries[pos] = timer;
            self.set_pid_slot(timer.pid, pos);
            self.sift_up(pos);
            let cur = self.position_of(timer.pid).unwrap_or(pos);
            self.sift_down(cur);
            return Ok(());
        }
        let pos = self.entries.len();
        self.entries.push_back_reserved(timer)?;
        self.set_pid_slot(timer.pid, pos);
        self.sift_up(pos);
        Ok(())
    }

    fn remove_at(&mut self, idx: usize) -> TimedWaiter {
        let removed = self.entries[idx];
        self.clear_pid_slot(removed.pid);
        let last = self.entries.len() - 1;
        if idx == last {
            let _ = self.entries.pop_back_retaining_capacity();
            return removed;
        }
        let moved = self
            .entries
            .pop_back_retaining_capacity()
            .expect("non-empty TimedWaiterHeap");
        self.entries[idx] = moved;
        self.set_pid_slot(moved.pid, idx);
        self.sift_up(idx);
        let cur = self.position_of(moved.pid).unwrap_or(idx);
        self.sift_down(cur);
        removed
    }

    fn remove_exact(&mut self, pid: ProcessId, seq: u64) -> bool {
        if let Some(pos) = self.position_of(pid) {
            if self.entries[pos].seq == seq {
                let _ = self.remove_at(pos);
                return true;
            }
            return false;
        }
        if !self.use_pid_index {
            if let Some(pos) = self
                .entries
                .iter()
                .position(|timer| timer.pid == pid && timer.seq == seq)
            {
                let _ = self.remove_at(pos);
                return true;
            }
        }
        false
    }

    /// Collect up to `MAX_TIMEOUTS_PER_TICK` due entries without allocating or
    /// mutating the heap.
    ///
    /// - When `cursor < MAX_EXAMINED_PER_TICK` (normal fast path and early
    ///   contention rotation), extracts due entries in earliest-deadline order
    ///   via a bounded min-heap frontier, skipping `cursor` earliest entries.
    /// - Once `cursor >= MAX_EXAMINED_PER_TICK` (more than 64 earliest entries
    ///   stayed contended), switches to a bounded O(1)-per-tick linear sweep
    ///   over `self.entries[array_idx..len]` so the 65th+ expired waiter can
    ///   never starve regardless of heap size.
    ///
    /// Returns `(collected_count, next_contended_cursor)` where
    /// `next_contended_cursor == 0` wraps back to earliest-deadline heap mode.
    fn collect_due(
        &self,
        now_ticks: u64,
        cursor: usize,
        out: &mut [Option<TimedWaiter>; MAX_TIMEOUTS_PER_TICK],
    ) -> (usize, usize) {
        let len = self.entries.len();
        if len == 0 || self.entries[0].deadline_tick > now_ticks {
            return (0, 0);
        }

        // Mode 2: linear rotating sweep past the first `MAX_EXAMINED_PER_TICK`
        // earliest entries when sustained contention blocks the heap front.
        if cursor >= MAX_EXAMINED_PER_TICK {
            let array_idx = cursor - MAX_EXAMINED_PER_TICK;
            if array_idx < len {
                let mut examined = 0usize;
                let mut collected = 0usize;
                while examined < MAX_EXAMINED_PER_TICK
                    && array_idx + examined < len
                    && collected < MAX_TIMEOUTS_PER_TICK
                {
                    let entry = self.entries[array_idx + examined];
                    examined += 1;
                    if entry.deadline_tick <= now_ticks {
                        out[collected] = Some(entry);
                        collected += 1;
                    }
                }
                let next_array_idx = array_idx + examined;
                let next_cursor = if next_array_idx < len {
                    MAX_EXAMINED_PER_TICK.saturating_add(next_array_idx)
                } else {
                    0
                };
                return (collected, next_cursor);
            }
            // Heap shrank below `array_idx`: wrap immediately to Mode 1 below.
        }

        // Mode 1: bounded earliest-deadline-first min-heap frontier.
        let mut pass_skip = if cursor < MAX_EXAMINED_PER_TICK {
            cursor.min(MAX_EXAMINED_PER_TICK - MAX_TIMEOUTS_PER_TICK)
        } else {
            0
        };
        for attempt in 0..2 {
            // Each popped due node adds at most 2 children (-1 + 2 = +1 net),
            // so `frontier` never exceeds `MAX_EXAMINED_PER_TICK + 1`.
            let mut frontier = [0usize; MAX_EXAMINED_PER_TICK + 2];
            let mut flen = 1usize;
            frontier[0] = 0;

            let mut visited = 0usize;
            let mut skipped = 0usize;
            let mut collected = 0usize;

            while flen > 0 && collected < MAX_TIMEOUTS_PER_TICK && visited < MAX_EXAMINED_PER_TICK {
                let mut best_f = 0usize;
                for f in 1..flen {
                    if timer_earlier(&self.entries[frontier[f]], &self.entries[frontier[best_f]]) {
                        best_f = f;
                    }
                }
                let idx = frontier[best_f];
                flen -= 1;
                frontier[best_f] = frontier[flen];

                let entry = self.entries[idx];
                if entry.deadline_tick > now_ticks {
                    break;
                }
                visited += 1;

                let left = idx * 2 + 1;
                if left < len
                    && self.entries[left].deadline_tick <= now_ticks
                    && flen < frontier.len()
                {
                    frontier[flen] = left;
                    flen += 1;
                }
                let right = left + 1;
                if right < len
                    && self.entries[right].deadline_tick <= now_ticks
                    && flen < frontier.len()
                {
                    frontier[flen] = right;
                    flen += 1;
                }

                if skipped < pass_skip {
                    skipped += 1;
                    continue;
                }
                out[collected] = Some(entry);
                collected += 1;
            }

            if collected > 0 || pass_skip == 0 || attempt == 1 {
                let next_cursor = if collected == MAX_TIMEOUTS_PER_TICK && flen > 0 {
                    // Advances `0 -> 16 -> 32 -> 48 -> 64`; reaching
                    // `MAX_EXAMINED_PER_TICK` transitions cleanly to Mode 2
                    // linear sweep starting at `array_idx = 0`.
                    pass_skip.saturating_add(collected)
                } else {
                    0
                };
                return (collected, next_cursor);
            }
            // `pass_skip` exceeded the current number of due entries: wrap to 0
            // immediately so due waiters never wait an extra tick.
            pass_skip = 0;
        }
        (0, 0)
    }

    fn install_prepared_deferred(
        &mut self,
        candidate: PreparedAdmittedDequeCapacity<TimedWaiter>,
    ) -> Result<RetiredAdmittedDequeCapacity<TimedWaiter>, AdmittedAllocError> {
        self.entries.install_prepared_deferred(candidate)
    }

    fn take_empty_capacity(&mut self) -> Option<RetiredAdmittedDequeCapacity<TimedWaiter>> {
        self.entries.take_empty_capacity()
    }
}

#[repr(align(64))]
struct TimedWaiterShard {
    heap: Mutex<TimedWaiterHeap>,
    /// Lock-free exact lower bound on the earliest pending `deadline_tick` in
    /// this shard (`u64::MAX` when empty). Allows `waitqueue_timer_tick` to
    /// skip locking the shard in O(1) when no timeout is due.
    earliest_deadline: AtomicU64,
    /// Rotation offset used only when a tick's full batch of due entries was
    /// contended, preventing front starvation under lock contention.
    scan_cursor: AtomicUsize,
    /// Sequence number of the heap root (`entries[0]`) when contention rotation
    /// began (`0` when not rotating). If the root changes due to cancellation or
    /// a newly inserted earlier deadline, rotation resets to 0 immediately so
    /// newly due uncontended roots are never delayed behind stale cursors.
    contended_root_seq: AtomicU64,
    /// Last global tick on which this shard was drained (`u64::MAX` initially),
    /// ensuring CPU 0's backstop never drains a shard a second time in the same
    /// tick after its primary owner CPU already serviced it.
    last_drained_tick: AtomicU64,
    /// Serializes concurrent drain attempts (primary owner CPU vs. CPU 0
    /// backstop) so `scan_cursor` cannot double-advance or duplicate wakes.
    draining: AtomicBool,
    /// Set by IRQ expiry when the shard empties so soft-progress reclaims its
    /// backing outside hardirq context.
    needs_reclaim: AtomicBool,
}

impl TimedWaiterShard {
    const fn new() -> Self {
        Self {
            heap: Mutex::new(TimedWaiterHeap::new_indexed()),
            earliest_deadline: AtomicU64::new(u64::MAX),
            scan_cursor: AtomicUsize::new(0),
            contended_root_seq: AtomicU64::new(0),
            last_drained_tick: AtomicU64::new(u64::MAX),
            draining: AtomicBool::new(false),
            needs_reclaim: AtomicBool::new(false),
        }
    }
}

struct ShardDrainGuard<'a>(&'a AtomicBool);

impl<'a> ShardDrainGuard<'a> {
    #[inline]
    fn try_claim(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self(flag))
    }
}

impl Drop for ShardDrainGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Sharded timed-waiter min-heaps (Futex is the sole production timed-wait
/// producer; kept inside `HeapClass::Futex`).
static TIMED_WAITERS: [TimedWaiterShard; TIMED_WAITER_SHARDS] =
    [const { TimedWaiterShard::new() }; TIMED_WAITER_SHARDS];

#[cfg(test)]
pub(crate) fn timed_waiter_heap_class_for_test() -> HeapClass {
    TIMED_WAITERS[0].heap.lock().class()
}

/// Deterministic, single-shot admission failure used by the boot/hosted
/// convergence probe below. It is false in production and is consumed before
/// any waiter state is published.
static FAIL_NEXT_WAIT_CAPACITY: AtomicBool = AtomicBool::new(false);

/// 定时器回调是否已注册
static WAITQUEUE_TIMER_INIT: AtomicBool = AtomicBool::new(false);

fn prepare_deque_growth<T>(
    class: HeapClass,
    len: usize,
    capacity: usize,
) -> Result<Option<PreparedAdmittedDequeCapacity<T>>, AdmittedAllocError> {
    let required = len.checked_add(1).ok_or(AdmittedAllocError::Admission(
        HeapAdmissionError::ArithmeticOverflow,
    ))?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = capacity
        .max(4)
        .checked_mul(2)
        .map(|doubled| doubled.max(required))
        .ok_or(AdmittedAllocError::Admission(
            HeapAdmissionError::ArithmeticOverflow,
        ))?;
    match PreparedAdmittedDequeCapacity::try_new(class, preferred) {
        Ok(prepared) => Ok(Some(prepared)),
        Err(_) if preferred != required => {
            PreparedAdmittedDequeCapacity::try_new(class, required).map(Some)
        }
        Err(error) => Err(error),
    }
}

/// 等待队列
///
/// 用于进程阻塞和唤醒。当资源不可用时，进程加入等待队列；
/// 当资源可用时，唤醒等待队列中的进程。
///
/// # X-6 安全增强
///
/// 添加 `closed` 标志防止在端点销毁后新的等待者加入，
/// 避免永久阻塞和资源泄漏。
///
/// # R39-6 FIX: 超时支持
///
/// 超时唤醒与正常唤醒的区分通过每-PCB 的 `Process.wq_timeout_marker`
/// 标记完成（M4-1b：取代了原先在定时器 IRQ 中分配堆节点的 `timed_out`
/// 集合）。标记在 `process::wq_timeout_wake_by_seq` 的 Blocked->Ready 过程中、
/// 持有 proc 锁时写入，由等待者自身的 epilogue 经 `process::consume_wq_timeout`
/// 消费。M1-02：定时器 IRQ 不再解引用 WaitQueue —— 它仅凭每-PCB 的
/// `active_wait_seq` 唤醒，从根本上消除了原 `timeout_wake` 的 SMP use-after-free。
pub struct WaitQueue {
    /// 等待的进程ID列表
    /// Each waiter is tagged with the `wait_with_timeout` generation
    /// that enqueued it (or a fresh generation for the condvar prepare_to_wait
    /// path); the epilogue's exact-gen `consume_wq_timeout` uses it to reject a
    /// stale timeout marker. M1-02: the timer IRQ no longer matches against this
    /// deque at all (that membership check was the freed-queue deref) — it wakes by
    /// the per-PCB `active_wait_seq`, and the timed-out waiter self-dequeues here in
    /// its own epilogue.
    waiters: Mutex<AdmittedDeque<WaitQueueEntry>>,
    /// 当为 true 时不再接受新的等待者（用于端点销毁时取消阻塞）
    closed: AtomicBool,
    // The former `timed_out: Mutex<BTreeMap<ProcessId, u64>>` was removed —
    // its `insert` allocated a node in TIMER-IRQ context (`timeout_wake`, the
    // deadlock class). The timeout marker now lives per-PCB in
    // `Process.wq_timeout_marker`, set under the proc lock at the Blocked->Ready
    // transition and consumed by the waiter's epilogue via
    // `process::consume_wq_timeout`. The marker dies with the PCB, so no per-queue
    // map and no exit-time prune are needed.
    /// Monotonic generation counter, incremented on each wait_with_timeout call.
    wait_generation: AtomicU64,
    /// Mirror of `waiters.len()`, maintained under `self.waiters.lock()`.
    queued_len: AtomicUsize,
    /// Count of waiters currently arming (`try_prepare_inner` / `try_prepare_to_wait_with_capacity`).
    /// Dekker partner of `wake_one`/`wake_all`: incremented (`SeqCst`) BEFORE
    /// acquiring `self.waiters.lock()` / evaluating `check()` and decremented on
    /// drop after `queued_len` is published, so wakers can safely skip the lock
    /// when `queued_len == 0 && arming == 0` after a `SeqCst` fence.
    arming: AtomicUsize,
    /// Hosted unit-test virtual-waiter mode: when enabled, `wake_one_locked`
    /// and `wake_all_locked` pop queued virtual waiter PIDs without requiring
    /// bare-metal `PROCESS_TABLE` PCBs and record woken PIDs for assertions.
    #[cfg(test)]
    test_virtual_waiters: AtomicBool,
    #[cfg(test)]
    test_woken_pids: Mutex<alloc::vec::Vec<ProcessId>>,
}

struct ArmingGuard<'a>(&'a AtomicUsize);

impl<'a> ArmingGuard<'a> {
    #[inline]
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for ArmingGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl WaitQueue {
    /// 创建新的等待队列
    pub const fn new(class: HeapClass) -> Self {
        WaitQueue {
            waiters: Mutex::new(AdmittedDeque::new(class)),
            closed: AtomicBool::new(false),
            wait_generation: AtomicU64::new(0),
            queued_len: AtomicUsize::new(0),
            arming: AtomicUsize::new(0),
            #[cfg(test)]
            test_virtual_waiters: AtomicBool::new(false),
            #[cfg(test)]
            test_woken_pids: Mutex::new(alloc::vec::Vec::new()),
        }
    }

    /// Create a wait queue with pre-allocated admitted waiter capacity (trying
    /// `preferred`, falling back to `1` under tight budget) so cold untimed
    /// futex waits can arm via the zero-allocation fast path without a second
    /// detached preparation round-trip.
    pub fn try_new_with_capacity(
        class: HeapClass,
        preferred: usize,
    ) -> Result<Self, AdmittedAllocError> {
        let preferred = preferred.max(1);
        let prepared =
            match PreparedAdmittedDequeCapacity::<WaitQueueEntry>::try_new(class, preferred) {
                Ok(p) => p,
                Err(_) if preferred > 1 => {
                    PreparedAdmittedDequeCapacity::<WaitQueueEntry>::try_new(class, 1)?
                }
                Err(err) => return Err(err),
            };
        let mut waiters = AdmittedDeque::new(class);
        let retired = waiters
            .install_prepared_deferred(prepared)
            .expect("WaitQueue fresh deque prepared-capacity invariant");
        drop(retired);
        Ok(WaitQueue {
            waiters: Mutex::new(waiters),
            closed: AtomicBool::new(false),
            wait_generation: AtomicU64::new(0),
            queued_len: AtomicUsize::new(0),
            arming: AtomicUsize::new(0),
            #[cfg(test)]
            test_virtual_waiters: AtomicBool::new(false),
            #[cfg(test)]
            test_woken_pids: Mutex::new(alloc::vec::Vec::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn waiters_capacity_for_test(&self) -> usize {
        self.waiters.lock().capacity()
    }

    /// Lock-free check for whether any waiter is queued or arming on this queue.
    /// Safe without an extra fence when the caller holds the condition lock
    /// (e.g., `Pipe::inner`) that serializes `try_prepare_to_wait_with_capacity`.
    /// Reads `arming` strictly BEFORE `queued_len`: a waiter increments `arming`
    /// before publishing `queued_len > 0` and decrements `arming` (Release) after
    /// publishing `queued_len`, so observing `arming == 0` (Acquire) first
    /// guarantees any waiter that finished arming is already visible in
    /// `queued_len`.
    #[inline]
    pub fn has_waiters(&self) -> bool {
        self.arming.load(Ordering::Acquire) != 0 || self.queued_len.load(Ordering::Acquire) != 0
    }

    fn prepare_queue_capacity_for_pid(
        &self,
        pid: Option<ProcessId>,
    ) -> Result<PreparedWaitQueueCapacity, AdmittedAllocError> {
        let (class, len, capacity, already_queued) = {
            let waiters = self.waiters.lock();
            (
                waiters.class(),
                waiters.len(),
                waiters.capacity(),
                // With room for another entry, neither case needs growth.
                waiters.len() == waiters.capacity()
                    && pid
                        .is_some_and(|pid| WaitQueueEntry::position(waiters.iter(), pid).is_some()),
            )
        };
        let prepared = if already_queued {
            None
        } else {
            prepare_deque_growth(class, len, capacity)?
        };
        Ok(PreparedWaitQueueCapacity {
            pid,
            prepared,
            retired_replaced: None,
            retired_empty: None,
        })
    }

    /// Prepare possible queue growth before a caller takes the
    /// resource lock that protects its blocking condition.
    pub(crate) fn prepare_current_wait_capacity(
        &self,
    ) -> Result<PreparedWaitQueueCapacity, AdmittedAllocError> {
        if FAIL_NEXT_WAIT_CAPACITY.swap(false, Ordering::AcqRel) {
            return Err(AdmittedAllocError::AllocationFailed);
        }
        self.prepare_queue_capacity_for_pid(process::current_pid())
    }

    /// Ensure a new entry can be published without allocating or freeing.
    /// Returns false when the detached snapshot lost a race and the caller must
    /// leave its resource lock, prepare again, and recheck the condition.
    fn ensure_queue_capacity_locked(
        queue: &mut AdmittedDeque<WaitQueueEntry>,
        prepared: &mut PreparedWaitQueueCapacity,
    ) -> bool {
        if queue.len() < queue.capacity() {
            return true;
        }
        let Some(candidate) = prepared.prepared.take() else {
            return false;
        };
        if candidate.class() != queue.class() || candidate.capacity() <= queue.len() {
            prepared.prepared = Some(candidate);
            return false;
        }
        debug_assert!(prepared.retired_replaced.is_none());
        prepared.retired_replaced = Some(
            queue
                .install_prepared_deferred(candidate)
                .expect("RF180-42 WaitQueue prepared-capacity invariant"),
        );
        true
    }

    /// The position is always revalidated under the same lock as publication.
    /// Renewing a wait preserves both its FIFO position and its PID reference.
    fn publish_waiter_locked(
        &self,
        queue: &mut AdmittedDeque<WaitQueueEntry>,
        position: Option<usize>,
        pid: ProcessId,
        generation: u64,
    ) {
        if let Some(pos) = position {
            queue[pos].generation = generation;
        } else {
            queue
                .push_back_reserved(WaitQueueEntry::new(pid, generation))
                .unwrap_or_else(|_| panic!("RF180-42 queue capacity vanished under lock"));
            self.queued_len.store(queue.len(), Ordering::Release);
        }
    }

    fn retire_empty_queue_locked(
        queue: &mut AdmittedDeque<WaitQueueEntry>,
        prepared: &mut PreparedWaitQueueCapacity,
    ) {
        if prepared.retired_empty.is_none() {
            prepared.retired_empty = queue.take_empty_capacity();
        }
    }

    /// Serialize the final close check with publication. If close already
    /// drained the queue, no waiter may arm behind its last wake_all.
    fn lock_open_waiters(
        &self,
        capacity: &mut PreparedWaitQueueCapacity,
    ) -> Result<spin::MutexGuard<'_, AdmittedDeque<WaitQueueEntry>>, WaitOutcome> {
        let mut queue = self.waiters.lock();
        if self.closed.load(Ordering::Acquire) {
            Self::retire_empty_queue_locked(&mut queue, capacity);
            return Err(WaitOutcome::Closed);
        }
        Ok(queue)
    }

    fn prepare_transaction_capacity(
        &self,
        pid: ProcessId,
        timed: bool,
    ) -> Result<PreparedWaitTransactionCapacity, AdmittedAllocError> {
        let queue = self.prepare_queue_capacity_for_pid(Some(pid))?;
        let timer_prepared = if timed {
            let shard = &TIMED_WAITERS[timed_waiter_shard_index(pid)];
            let (class, len, capacity, already_registered) = interrupts::without_interrupts(|| {
                let timers = shard.heap.lock();
                (
                    timers.class(),
                    timers.len(),
                    timers.capacity(),
                    timers.contains_pid(pid),
                )
            });
            if already_registered {
                None
            } else {
                prepare_deque_growth(class, len, capacity)?
            }
        } else {
            None
        };
        Ok(PreparedWaitTransactionCapacity {
            queue,
            timer_prepared,
            timer_retired_replaced: None,
            timer_retired_empty: None,
        })
    }

    fn ensure_timer_capacity_locked(
        timers: &mut TimedWaiterHeap,
        prepared: &mut PreparedWaitTransactionCapacity,
    ) -> bool {
        if timers.len() < timers.capacity() {
            return true;
        }
        let Some(candidate) = prepared.timer_prepared.take() else {
            return false;
        };
        if candidate.class() != timers.class() || candidate.capacity() <= timers.len() {
            prepared.timer_prepared = Some(candidate);
            return false;
        }
        debug_assert!(prepared.timer_retired_replaced.is_none());
        prepared.timer_retired_replaced = Some(
            timers
                .install_prepared_deferred(candidate)
                .expect("RF180-42 timed-wait prepared-capacity invariant"),
        );
        true
    }

    fn retire_empty_timer_locked(
        timers: &mut TimedWaiterHeap,
        prepared: &mut PreparedWaitTransactionCapacity,
    ) {
        if prepared.timer_retired_empty.is_none() {
            prepared.timer_retired_empty = timers.take_empty_capacity();
        }
    }

    fn reclaim_empty_waiter_capacity(&self) {
        let retired = self.waiters.lock().take_empty_capacity();
        drop(retired);
    }

    fn reclaim_empty_timer_capacity_for_shard(shard: &TimedWaiterShard) {
        let retired = interrupts::without_interrupts(|| shard.heap.lock().take_empty_capacity());
        drop(retired);
    }

    fn reclaim_empty_timer_capacity() {
        for shard in &TIMED_WAITERS {
            if shard.needs_reclaim.swap(false, Ordering::AcqRel) {
                Self::reclaim_empty_timer_capacity_for_shard(shard);
            }
        }
    }

    /// 将当前进程加入等待队列并阻塞
    ///
    /// 返回true表示成功阻塞后被唤醒，false表示无当前进程或队列已关闭
    ///
    /// # X-6 安全增强
    ///
    /// 如果队列已关闭（如端点被销毁），立即返回 false 而不阻塞，
    /// 防止进程在已销毁的端点上永久阻塞。
    pub fn wait(&self) -> bool {
        matches!(self.wait_with_timeout(None), WaitOutcome::Woken)
    }

    /// 将当前进程加入等待队列并阻塞（可选超时）
    ///
    /// # Arguments
    ///
    /// * `timeout_ns` - 超时时间（纳秒），None 表示无限等待
    ///
    /// # Returns
    ///
    /// 返回等待结果，用于区分正常唤醒与超时唤醒。
    pub fn wait_with_timeout(&self, timeout_ns: Option<u64>) -> WaitOutcome {
        match self
            .try_prepare_with_timeout_after(timeout_ns, || Ok::<(), core::convert::Infallible>(()))
        {
            Ok(Ok(PrepareWait::Immediate(outcome))) => outcome,
            Ok(Ok(PrepareWait::Armed(ticket))) => self.finish_prepared(ticket),
            Ok(Err(never)) => match never {},
            Err(_) => WaitOutcome::ResourceExhausted,
        }
    }
    /// Fallibly publish a complete queue/timer transaction without
    /// yielding, with a **caller-supplied recheck under `waiters` lock**.
    ///
    /// # Lost-wake class elimination (P2-B / R172 residual)
    ///
    /// Classic futex lost-wake: value-check → (race: store+wake) → enqueue+block.
    /// This API closes that class for any caller that supplies a recheck of the
    /// wait condition:
    ///
    /// 1. Take `waiters` under IRQs-off (all normal wakers take the same lock first).
    /// 2. Run `check` **while still holding `waiters`** (before any enqueue).
    /// 3. Only if `check` returns `Ok(())`: publish waiter + `Blocked` (+ timer).
    ///
    /// A concurrent wake either (a) runs before we take `waiters` — then the under-
    /// lock recheck observes the store and aborts without blocking, or (b) runs
    /// while/after we hold `waiters` — then it observes the published waiter.
    ///
    /// Callers that need to sleep after a successful arm use [`finish_prepared`].
    /// Callers that arm and then discover the condition elsewhere must use
    /// [`cancel_wait`] / exact remove — do **not** recheck only *after* publish and
    /// then sleep without cancel (that would re-open a different lost-wake shape).
    pub(crate) fn try_prepare_with_timeout_after<F, E>(
        &self,
        timeout_ns: Option<u64>,
        check: F,
    ) -> Result<Result<PrepareWait, E>, AdmittedAllocError>
    where
        F: FnMut() -> Result<(), E>,
    {
        self.try_prepare_inner(timeout_ns, check, false, true)
            .map(|res| res.expect("allow_grow=true always resolves"))
    }

    /// Zero-allocation fast path of [`Self::try_prepare_with_timeout_after`].
    ///
    /// Attempts to arm the wait using only already-resident queue and
    /// `TIMED_WAITERS` capacity, without allocating any detached backing.
    /// Returns `None` if either deque needs capacity growth so callers can
    /// serialize detached preparation (for example under `FutexPreparePermit`)
    /// before falling back to [`Self::try_prepare_with_timeout_after`].
    pub(crate) fn try_prepare_noalloc_with_timeout_after<F, E>(
        &self,
        timeout_ns: Option<u64>,
        check: F,
    ) -> Option<Result<PrepareWait, E>>
    where
        F: FnMut() -> Result<(), E>,
    {
        match self.try_prepare_inner(timeout_ns, check, false, false) {
            Ok(done) => done,
            Err(_) => unreachable!("allow_grow=false never allocates"),
        }
    }

    /// PI parity (review D2-2): [`Self::try_prepare_with_timeout_after`]
    /// for a wait that only a kill or an exec handoff may end (Linux
    /// `TASK_KILLABLE`, as the
    /// rt-mutex wait behind FUTEX_LOCK_PI behaves once its restart is taken
    /// into account). A pending handler signal neither aborts the arm nor ends
    /// the sleep; [`Self::finish_prepared`] reports `Interrupted` only for a
    /// kill or an exec handoff. The handler runs when the task next returns to
    /// user mode.
    pub(crate) fn try_prepare_killable_with_timeout_after<F, E>(
        &self,
        timeout_ns: Option<u64>,
        check: F,
    ) -> Result<Result<PrepareWait, E>, AdmittedAllocError>
    where
        F: FnMut() -> Result<(), E>,
    {
        self.try_prepare_inner(timeout_ns, check, true, true)
            .map(|res| res.expect("allow_grow=true always resolves"))
    }

    /// Whether an arm must give up instead of publishing `Blocked`. Called
    /// under the PCB lock at the Blocked-commit point.
    fn arm_must_abort(proc: &process::Process, killable: bool) -> bool {
        if killable {
            // PI review D2-A: an exec handed to this leader also ends a
            // killable wait; a publish that lands between the loop-top check
            // and this arm finds the leader still running and wakes nobody.
            process::wait_abort_locked(proc)
        } else {
            kernel_core::signal::should_abort_pending_block(proc)
        }
    }

    fn try_prepare_inner<F, E>(
        &self,
        timeout_ns: Option<u64>,
        mut check: F,
        killable: bool,
        allow_grow: bool,
    ) -> Result<Option<Result<PrepareWait, E>>, AdmittedAllocError>
    where
        F: FnMut() -> Result<(), E>,
    {
        enum ArmAttempt<E> {
            RetryCapacity,
            Complete(Result<PrepareWait, E>),
        }

        let pid = match process::current_pid() {
            Some(pid) => pid,
            None => return Ok(Some(Ok(PrepareWait::Immediate(WaitOutcome::NoProcess)))),
        };
        if self.closed.load(Ordering::Acquire) {
            return Ok(Some(Ok(PrepareWait::Immediate(WaitOutcome::Closed))));
        }
        if matches!(timeout_ns, Some(0)) {
            return Ok(Some(Ok(PrepareWait::Immediate(WaitOutcome::TimedOut))));
        }

        let _arming = ArmingGuard::enter(&self.arming);
        let deadline_tick = timeout_ns.map(|ns| {
            let ticks = ns.checked_add(NS_PER_MS - 1).unwrap_or(u64::MAX) / NS_PER_MS;
            // Add +1 tick to account for the partially elapsed current 1ms tick
            // so timed WaitQueue sleeps never expire earlier than `ns`.
            kernel_core::get_ticks().saturating_add(ticks.max(1).saturating_add(1))
        });
        let wait_seq = deadline_tick.map(|_| process::alloc_wait_seq());
        if wait_seq.is_some() && !WAITQUEUE_TIMER_INIT.load(Ordering::Acquire) {
            return Ok(Some(Ok(PrepareWait::Immediate(
                WaitOutcome::ResourceExhausted,
            ))));
        }
        let process = match process::get_process(pid) {
            Some(process) => process,
            None => return Ok(Some(Ok(PrepareWait::Immediate(WaitOutcome::NoProcess)))),
        };
        let generation = self.wait_generation.fetch_add(1, Ordering::Relaxed);

        loop {
            // Reserve and physically allocate both possible
            // backings before taking WaitQueue/PCB/TIMED_WAITERS locks. A race
            // can consume the snapshot capacity; that case publishes nothing,
            // drops the detached owners after IRQs are restored, and retries.
            // When `allow_grow == false`, skip pre-allocation and return `None`
            // if resident capacity does not fit.
            let mut capacity = if allow_grow {
                self.prepare_transaction_capacity(pid, deadline_tick.is_some())?
            } else {
                PreparedWaitTransactionCapacity {
                    queue: PreparedWaitQueueCapacity {
                        pid: Some(pid),
                        prepared: None,
                        retired_replaced: None,
                        retired_empty: None,
                    },
                    timer_prepared: None,
                    timer_retired_replaced: None,
                    timer_retired_empty: None,
                }
            };
            debug_assert_eq!(capacity.queue.pid, Some(pid));

            // `self.waiters` is process-context-only (timer IRQ only touches
            // `TIMED_WAITERS`), so keep hardware interrupts enabled across
            // `self.waiters.lock()`, `check()`, and `process.lock()` to avoid
            // blocking SMP TLB shootdown IPIs. Only the leaf `TIMED_WAITERS`
            // critical section below runs under `without_interrupts`.
            let attempt = (|| {
                let mut queue = match self.lock_open_waiters(&mut capacity.queue) {
                    Ok(queue) => queue,
                    Err(outcome) => {
                        return ArmAttempt::Complete(Ok(PrepareWait::Immediate(outcome)))
                    }
                };
                let queue_pos = WaitQueueEntry::position(queue.iter(), pid);
                if queue_pos.is_none()
                    && !Self::ensure_queue_capacity_locked(&mut queue, &mut capacity.queue)
                {
                    Self::retire_empty_queue_locked(&mut queue, &mut capacity.queue);
                    return ArmAttempt::RetryCapacity;
                }

                // The futex condition must remain serialized against ordinary
                // wakers by queue, but must run before TIMED_WAITERS is taken:
                // user-memory revalidation may take PT_LOCK and timer IRQ takes
                // TIMED_WAITERS, so the reverse order would deadlock.
                if let Err(error) = check() {
                    Self::retire_empty_queue_locked(&mut queue, &mut capacity.queue);
                    return ArmAttempt::Complete(Err(error));
                }

                if let (Some(deadline_tick), Some(seq)) = (deadline_tick, wait_seq) {
                    // Lock order: `WaitQueue.waiters -> PCB -> TIMED_WAITERS` (strict leaf).
                    // `waitqueue_timer_tick` acquires `TIMED_WAITERS` from hardirq context,
                    // while scheduler/syscall paths hold PCB locks with IF=1; nesting
                    // `TIMED_WAITERS -> PCB` would AB-BA deadlock across a timer IRQ.
                    let mut proc = process.lock();
                    if Self::arm_must_abort(&proc, killable) {
                        Self::retire_empty_queue_locked(&mut queue, &mut capacity.queue);
                        return ArmAttempt::Complete(Ok(PrepareWait::Immediate(
                            WaitOutcome::Interrupted,
                        )));
                    }

                    let shard = &TIMED_WAITERS[timed_waiter_shard_index(pid)];
                    let timer_armed = interrupts::without_interrupts(|| {
                        let mut timers = shard.heap.lock();
                        let already_registered = timers.contains_pid(pid);
                        if !already_registered
                            && !Self::ensure_timer_capacity_locked(&mut timers, &mut capacity)
                        {
                            Self::retire_empty_timer_locked(&mut timers, &mut capacity);
                            return false;
                        }

                        let timer = TimedWaiter {
                            pid,
                            deadline_tick,
                            seq,
                            generation,
                        };
                        timers.upsert_reserved(timer).unwrap_or_else(|_| {
                            panic!("RF180-42 timer capacity vanished under lock")
                        });
                        shard
                            .earliest_deadline
                            .store(timers.earliest_deadline(), Ordering::Release);
                        true
                    });
                    if !timer_armed {
                        Self::retire_empty_queue_locked(&mut queue, &mut capacity.queue);
                        return ArmAttempt::RetryCapacity;
                    }

                    self.publish_waiter_locked(&mut queue, queue_pos, pid, generation);
                    proc.wq_timeout_marker.store(0, Ordering::Relaxed);
                    proc.active_wait_seq.store(seq, Ordering::Relaxed);
                    proc.waitq_addr = self as *const Self as usize;
                    proc.enter_blocked_at(kernel_core::get_ticks());

                    ArmAttempt::Complete(Ok(PrepareWait::Armed(WaitTicket {
                        pid,
                        generation,
                        wait_seq: Some(seq),
                        killable,
                    })))
                } else {
                    let mut proc = process.lock();
                    if Self::arm_must_abort(&proc, killable) {
                        Self::retire_empty_queue_locked(&mut queue, &mut capacity.queue);
                        return ArmAttempt::Complete(Ok(PrepareWait::Immediate(
                            WaitOutcome::Interrupted,
                        )));
                    }
                    self.publish_waiter_locked(&mut queue, queue_pos, pid, generation);
                    proc.wq_timeout_marker.store(0, Ordering::Relaxed);
                    proc.waitq_addr = self as *const Self as usize;
                    proc.enter_blocked_at(kernel_core::get_ticks());
                    ArmAttempt::Complete(Ok(PrepareWait::Armed(WaitTicket {
                        pid,
                        generation,
                        wait_seq: None,
                        killable,
                    })))
                }
            })();

            // Detached prepared/retired allocations are destroyed only after
            // IRQs and every live queue/timer/PCB lock have been released.
            drop(capacity);
            match attempt {
                ArmAttempt::RetryCapacity if !allow_grow => return Ok(None),
                ArmAttempt::RetryCapacity => continue,
                ArmAttempt::Complete(result) => return Ok(Some(result)),
            }
        }
    }

    fn remove_waiter_exact(&self, pid: ProcessId, generation: u64) {
        let mut waiters = self.waiters.lock();
        waiters.retain_capacity(|entry| entry.pid != pid || entry.generation != generation);
        self.queued_len.store(waiters.len(), Ordering::Release);
        if let Some(proc_arc) = process::get_process(pid) {
            let mut proc = proc_arc.lock();
            if proc.waitq_addr == self as *const Self as usize {
                proc.waitq_addr = 0;
            }
        }
    }

    fn disarm_ticket_timer(&self, ticket: &WaitTicket) {
        if let Some(seq) = ticket.wait_seq {
            let shard = &TIMED_WAITERS[timed_waiter_shard_index(ticket.pid)];
            interrupts::without_interrupts(|| {
                cancel_timed_wait_exact(ticket.pid, seq);
            });
            Self::reclaim_empty_timer_capacity_for_shard(shard);
            if let Some(process) = process::get_process(ticket.pid) {
                let proc = process.lock();
                if proc.active_wait_seq.load(Ordering::Relaxed) == seq {
                    proc.active_wait_seq.store(0, Ordering::Relaxed);
                }
            }
        }
    }

    /// Yield until the armed wait is resolved: a waker, the timeout or a kill
    /// has made the task runnable, or a handler signal is pending.
    ///
    /// `force_reschedule` can return without a switch while the task is still
    /// `Blocked`: when nothing else on this CPU can run (the scheduler hands the
    /// CPU to its idle frame only for an exiting task) or on try-lock
    /// contention. Taking that return as a wake made a futex wait report a
    /// wake nobody sent, disarm its timer, and go back to user mode still
    /// `Blocked` and queued; the next switch away then never re-queued the
    /// task. A musl `pthread_cond_timedwait` with no other runnable task lost
    /// PID 1 this way on one CPU. `wait_reap_core` loops for the same reason.
    ///
    /// With interrupts off neither the timer nor a cross-CPU wake can resolve
    /// the wait, so that (invalid) context keeps the single reschedule.
    ///
    /// A `killable` wait (GAP-5 PI parity) is not resolved by a pending
    /// handler signal, only by a waker, the timeout, a kill or an exec
    /// handoff.
    ///
    /// C3 repair 3 (#90): a pass that finds the wait standing halts the CPU
    /// until an interrupt instead of polling. The snapshot is read before the
    /// pass, so a wake after the pass's state check moves it and the halt is
    /// not taken; a wake that finds the CPU halted kicks it
    /// (`kernel_core::wait_kick`). The tick ends every halt, so the drains
    /// still run at least once per tick and a wake is never lost for longer.
    fn block_until_resolved(pid: ProcessId, killable: bool, waitq_addr: usize) -> (bool, bool) {
        if !interrupts::are_enabled() {
            kernel_core::force_reschedule();
            let aborted = process::wait_should_abort(pid)
                || (!killable && kernel_core::signal::has_deliverable_signal(pid));
            let still_queued =
                process::with_process_ref(pid, |p| p.lock().waitq_addr == waitq_addr)
                    .unwrap_or(false);
            return (aborted, still_queued);
        }
        // Resolve the ProcessArc ONCE before the wait loop so each pass checks
        // `state == Blocked`, pending-kill, and deliverable signals under ONE
        // PCB lock with zero repeated `PROCESS_TABLE.read()` acquisitions.
        let process = process::get_process(pid);
        // Lazy-TLB: keep this CPU parked on `BOOT_CR3` across repeated halts
        // in this wait loop so sibling `munmap`/`mprotect`/CoW TLB shootdowns
        // skip this CPU and do not wake it out of HLT. `Drop` restores the
        // task's user CR3 before returning to any caller that accesses user
        // memory or returns to Ring 3.
        let mut lazy_tlb = kernel_core::wait_kick::BlockedWaitLazyTlb::new(pid);
        loop {
            let snapshot = kernel_core::wait_kick::snapshot();
            kernel_core::force_reschedule();
            // A reschedule with nothing else runnable leaves this task on the
            // CPU, so run the idle loop's drains it may be waiting for.
            process::run_blocked_wait_drains();
            let (still_blocked, aborted, still_queued) = match process.as_ref() {
                Some(proc_arc) => {
                    let proc = proc_arc.lock();
                    let aborted = Self::arm_must_abort(&proc, killable);
                    (
                        proc.state == ProcessState::Blocked,
                        aborted,
                        proc.waitq_addr == waitq_addr,
                    )
                }
                None => (false, false, false),
            };
            if !still_blocked || aborted {
                if !still_blocked {
                    process::rearm_current_exec_clock_process_ctx();
                }
                return (aborted, still_queued);
            }
            kernel_core::wait_kick::halt_blocked_wait_with_lazy_tlb(snapshot, &mut lazy_tlb);
        }
    }

    pub(crate) fn finish_prepared(&self, ticket: WaitTicket) -> WaitOutcome {
        let waitq_addr = self as *const Self as usize;
        let (aborted, still_queued) =
            Self::block_until_resolved(ticket.pid, ticket.killable, waitq_addr);
        self.disarm_ticket_timer(&ticket);

        let outcome = if aborted
            || process::wait_should_abort(ticket.pid)
            || (!ticket.killable && kernel_core::signal::has_deliverable_signal(ticket.pid))
        {
            self.remove_waiter_exact(ticket.pid, ticket.generation);
            if ticket.wait_seq.is_some() {
                self.consume_timeout_flag(ticket.pid, ticket.generation);
            }
            WaitOutcome::Interrupted
        } else if ticket.wait_seq.is_some()
            && self.consume_timeout_flag(ticket.pid, ticket.generation)
        {
            self.remove_waiter_exact(ticket.pid, ticket.generation);
            WaitOutcome::TimedOut
        } else {
            if still_queued {
                self.remove_waiter_exact(ticket.pid, ticket.generation);
            }
            WaitOutcome::Woken
        };
        self.reclaim_empty_waiter_capacity();
        process::rearm_current_exec_clock_process_ctx();
        outcome
    }

    // Consume the timeout flag only on an EXACT generation match.
    // A stored generation strictly less than `expected_gen` is a stale leftover
    // from an earlier wait by this PID (its consumer raced a normal wake); drop
    // it without reporting a timeout. A stored generation greater than expected
    // is impossible (a single PID cannot have two concurrent waits). Tightening
    // R164-10's `>=` to `==` closes the spurious-ETIMEDOUT path.
    //
    // The marker now lives per-PCB in `Process.wq_timeout_marker`;
    // `process::consume_wq_timeout` does the swap-to-clear with the SAME exact-gen
    // semantics (stored != expected => false + cleared; == => true). It is
    // process-context-only (blocking PROCESS_TABLE); all callers below are wait
    // epilogues. The proc lock it takes is the synchronizing edge that pairs with
    // the IRQ-side store-under-proc-lock.
    fn consume_timeout_flag(&self, pid: ProcessId, expected_gen: u64) -> bool {
        process::consume_wq_timeout(pid, expected_gen)
    }

    /// Remove stale entries for an exiting process.
    pub fn cleanup_for_pid(&self, pid: ProcessId) {
        {
            let mut waiters = self.waiters.lock();
            waiters.retain_capacity(|entry| entry.pid != pid);
            self.queued_len.store(waiters.len(), Ordering::Release);
            // No `timed_out` map to prune — the per-PCB `wq_timeout_marker`
            // dies with the PCB. The `waiters` membership retain stays (a stale
            // deque entry for a dead PID is still reachable by `wake_one`/`wake_n`).
        }
        self.reclaim_empty_waiter_capacity();
    }

    /// identity-bound wait-queue cleanup for a reaped process.
    ///
    /// Removes entries for `pid` only when they belong to the reaped generation:
    /// - Process-generation stamps (`PROCESS_GEN_TAG`): remove on exact match.
    /// - Plain wait-counter stamps: remove only if no live PCB owns `pid` with a
    ///   different generation (successor already published → leave its entries).
    pub fn cleanup_for_identity(&self, pid: ProcessId, generation: u64) {
        let live_gen = process::get_process(pid).map(|p| p.lock().generation);
        {
            let mut waiters = self.waiters.lock();
            waiters.retain_capacity(|entry| {
                if entry.pid != pid {
                    return true;
                }
                let entry_gen = entry.generation;
                if is_process_generation_stamp(entry_gen) {
                    let stamped = unstamp_process_generation(entry_gen);
                    // Keep only if stamp is NOT the reaped generation.
                    return stamped != generation;
                }
                // Untagged (wait-counter) entry: drop if no live successor, or
                // if the live PCB is still the reaped identity (should not
                // happen after slot take — belt-and-suspenders).
                match live_gen {
                    Some(g) if g != generation => true, // successor — keep
                    _ => false,                         // reaped or empty slot — drop
                }
            });
            self.queued_len.store(waiters.len(), Ordering::Release);
        }
        self.reclaim_empty_waiter_capacity();
    }

    /// 唤醒等待队列中的一个进程
    ///
    /// 返回被唤醒的进程ID，如果队列为空返回None
    ///
    /// # P3-A (R171 residual)
    ///
    /// Skip non-Blocked entries. Additionally, if the entry was stamped
    /// with a **process** generation (`PROCESS_GEN_TAG`), require
    /// `pcb.generation == stamped` so a recycled PID cannot be readied by a
    /// stale queue entry left after signal/kill interrupt of a pipe wait.
    pub fn wake_one(&self) -> Option<ProcessId> {
        self.wake_one_with_gen().map(|(pid, _)| pid)
    }

    /// Wake one blocked waiter and return its exact `(pid, generation)` identity
    /// for synchronous (`WF_SYNC`) wake-affine placement after locks are released.
    pub fn wake_one_with_gen(&self) -> Option<(ProcessId, u64)> {
        // Dekker fast path: if no waiter is queued AND no waiter is currently
        // arming after the caller's condition publish, skip CLI/STI and lock.
        core::sync::atomic::fence(Ordering::SeqCst);
        self.wake_one_after_seqcst_with_gen()
    }

    /// Variant of [`Self::wake_one`] when the caller has ALREADY executed a
    /// `SeqCst` operation (e.g., `notify_wait_key`'s `SeqCst` epoch bump)
    /// strictly after publishing the shared wake condition. Preserves exact
    /// Dekker ordering without a redundant back-to-back `mfence`.
    #[inline]
    pub fn wake_one_after_seqcst(&self) -> Option<ProcessId> {
        self.wake_one_after_seqcst_with_gen().map(|(pid, _)| pid)
    }

    /// Variant of [`Self::wake_one_with_gen`] when the caller has already
    /// executed a `SeqCst` fence/RMW after publishing the shared wake condition.
    #[inline]
    pub fn wake_one_after_seqcst_with_gen(&self) -> Option<(ProcessId, u64)> {
        if self.arming.load(Ordering::Acquire) == 0 && self.queued_len.load(Ordering::Acquire) == 0
        {
            return None;
        }
        self.wake_one_locked_with(|_, _, _| {})
    }

    /// Wake one runnable waiter, invoking `before_ready(pid, generation, has_more_waiters)`
    /// while holding the waiter's PCB lock strictly BEFORE transitioning the task
    /// from `Blocked` to `Ready`. Because the task cannot execute or enter a
    /// concurrent job-control/ptrace stop while its PCB lock is held, callers
    /// can atomically register in-flight handoff state with zero SMP race.
    /// `before_ready` must only touch leaf locks and must not allocate/deallocate
    /// or re-enter `WaitQueue` / `Process` locks.
    #[inline]
    pub fn wake_one_with_before_ready<F>(
        &self,
        after_seqcst: bool,
        before_ready: F,
    ) -> Option<(ProcessId, u64)>
    where
        F: FnMut(ProcessId, u64, bool),
    {
        if !after_seqcst {
            core::sync::atomic::fence(Ordering::SeqCst);
        }
        if !self.has_waiters_or_arming() {
            return None;
        }
        self.wake_one_locked_with(before_ready)
    }

    /// Fast Dekker check: returns `true` if at least one waiter is queued or
    /// currently arming on this queue. Callers MUST have executed a `SeqCst`
    /// fence/RMW after publishing the wake condition before relying on `false`.
    #[inline]
    pub fn has_waiters_or_arming(&self) -> bool {
        self.arming.load(Ordering::Acquire) != 0 || self.queued_len.load(Ordering::Acquire) != 0
    }

    #[inline(never)]
    fn wake_one_locked_with<F>(&self, mut before_ready: F) -> Option<(ProcessId, u64)>
    where
        F: FnMut(ProcessId, u64, bool),
    {
        let mut waiters = self.waiters.lock();
        while let Some((pid, entry_gen)) = waiters
            .pop_front_retaining_capacity()
            .map(WaitQueueEntry::into_parts)
        {
            let remaining = waiters.len();
            self.queued_len.store(remaining, Ordering::Release);
            #[cfg(test)]
            if self.test_virtual_waiters.load(Ordering::Acquire) {
                self.test_woken_pids.lock().push(pid);
                return Some((pid, entry_gen));
            }
            if let Some(proc_arc) = process::get_process(pid) {
                let mut proc = proc_arc.lock();
                if is_process_generation_stamp(entry_gen) {
                    let stamped = unstamp_process_generation(entry_gen);
                    if stamped != proc.generation {
                        // Stale recycled-PID entry — drop, do not ready.
                        continue;
                    }
                }
                let self_addr = self as *const Self as usize;
                if proc.waitq_addr == self_addr {
                    proc.waitq_addr = 0;
                }
                if proc.state != ProcessState::Blocked {
                    continue;
                }
                let generation = proc.generation;
                if proc.is_sched_stopped() {
                    // A job-control / ptrace-stopped task cannot execute until
                    // resumed (`SIGCONT` / `PTRACE_CONT`). Marking it `Ready`
                    // preserves the H-34 resume invariant, while continuing the
                    // loop prevents a stopped waiter from consuming the sole
                    // `wake_one` baton and stranding runnable waiters.
                    proc.enter_ready_at(kernel_core::get_ticks());
                    continue;
                }
                before_ready(pid, generation, remaining > 0);
                proc.enter_ready_at(kernel_core::get_ticks());
                kernel_core::request_wake_preempt();
                return Some((pid, generation));
            }
        }
        None
    }

    /// 唤醒等待队列中的所有进程
    ///
    /// 返回被唤醒的进程数量
    pub fn wake_all(&self) -> usize {
        core::sync::atomic::fence(Ordering::SeqCst);
        self.wake_all_after_seqcst()
    }

    /// Variant of [`Self::wake_all`] when the caller has ALREADY executed a
    /// `SeqCst` operation strictly after publishing the shared wake condition.
    #[inline]
    pub fn wake_all_after_seqcst(&self) -> usize {
        if self.arming.load(Ordering::Acquire) == 0 && self.queued_len.load(Ordering::Acquire) == 0
        {
            return 0;
        }
        self.wake_all_locked()
    }

    #[inline(never)]
    fn wake_all_locked(&self) -> usize {
        let mut waiters = self.waiters.lock();
        self.wake_all_with_guard(&mut waiters)
    }

    fn wake_all_with_guard(&self, waiters: &mut AdmittedDeque<WaitQueueEntry>) -> usize {
        let mut woken = 0usize;

        while let Some((pid, entry_gen)) = waiters
            .pop_front_retaining_capacity()
            .map(WaitQueueEntry::into_parts)
        {
            #[cfg(test)]
            if self.test_virtual_waiters.load(Ordering::Acquire) {
                self.test_woken_pids.lock().push(pid);
                woken += 1;
                continue;
            }
            // No PID-only timer cancel here.
            // process-generation identity gate (same as wake_one).
            if let Some(proc_arc) = process::get_process(pid) {
                let mut proc = proc_arc.lock();
                if is_process_generation_stamp(entry_gen) {
                    let stamped = unstamp_process_generation(entry_gen);
                    if stamped != proc.generation {
                        continue;
                    }
                }
                let self_addr = self as *const Self as usize;
                if proc.waitq_addr == self_addr {
                    proc.waitq_addr = 0;
                }
                if proc.state != ProcessState::Blocked {
                    continue;
                }
                proc.enter_ready_at(kernel_core::get_ticks());
                kernel_core::request_wake_preempt();
                woken += 1;
            }
        }
        self.queued_len.store(waiters.len(), Ordering::Release);

        woken
    }

    /// 唤醒等待队列中的最多 n 个进程
    ///
    /// 用于 futex FUTEX_WAKE 操作，只唤醒指定数量的等待者
    ///
    /// # Arguments
    ///
    /// * `n` - 最多唤醒的进程数量
    ///
    /// # Returns
    ///
    /// 实际唤醒的进程数量
    pub fn wake_n(&self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }

        let mut waiters = self.waiters.lock();
        let mut woken = 0;

        while woken < n {
            if let Some((pid, entry_gen)) = waiters
                .pop_front_retaining_capacity()
                .map(WaitQueueEntry::into_parts)
            {
                self.queued_len.store(waiters.len(), Ordering::Release);
                // No PID-only timer cancel here.
                // process-generation identity gate.
                if let Some(proc_arc) = process::get_process(pid) {
                    let mut proc = proc_arc.lock();
                    if is_process_generation_stamp(entry_gen) {
                        let stamped = unstamp_process_generation(entry_gen);
                        if stamped != proc.generation {
                            continue;
                        }
                    }
                    let self_addr = self as *const Self as usize;
                    if proc.waitq_addr == self_addr {
                        proc.waitq_addr = 0;
                    }
                    if proc.state != ProcessState::Blocked {
                        continue;
                    }
                    proc.enter_ready_at(kernel_core::get_ticks());
                    kernel_core::request_wake_preempt();
                    woken += 1;
                }
            } else {
                break;
            }
        }

        woken
    }

    /// PI: 唤醒指定的等待者（如果存在）
    ///
    /// 用于需要精确唤醒特定进程的场景（例如 FUTEX_LOCK_PI 选择最高优先级等待者）。
    ///
    /// # Arguments
    ///
    /// * `pid` - 要唤醒的进程 ID
    ///
    /// # Returns
    ///
    /// 如果成功唤醒该进程返回 true，否则返回 false
    pub fn wake_specific(&self, pid: ProcessId) -> bool {
        self.wake_specific_if(pid, || true)
    }

    /// Wake `pid` if present and return the exact generation of the readied
    /// PCB (if a live PCB transitioned `Blocked -> Ready`).
    pub(crate) fn wake_specific_with_generation(&self, pid: ProcessId) -> Option<u64> {
        self.wake_specific_if_with_generation(pid, || true)
    }

    /// futex parity: [`Self::wake_specific`], but only if `still_wanted`,
    /// evaluated under this queue's waiters lock, returns true. A futex waker
    /// that readies a task after dropping the bucket lock passes a check of
    /// the task's wake mark: a wait that the task starts later clears the mark
    /// before it arms under this same lock, so a late wake cannot end it.
    pub fn wake_specific_if(&self, pid: ProcessId, still_wanted: impl FnOnce() -> bool) -> bool {
        let mut waiters = self.waiters.lock();
        if !still_wanted() {
            return false;
        }
        if let Some(pos) = waiters.iter().position(|entry| entry.pid == pid) {
            let entry_gen = waiters[pos].generation;
            waiters.remove_retaining_capacity(pos);
            self.queued_len.store(waiters.len(), Ordering::Release);
            // No PID-only timer cancel here.
            // process-generation identity gate.
            if let Some(proc_arc) = process::get_process(pid) {
                let mut proc = proc_arc.lock();
                if is_process_generation_stamp(entry_gen) {
                    let stamped = unstamp_process_generation(entry_gen);
                    if stamped != proc.generation {
                        return false;
                    }
                }
                if proc.waitq_addr == self as *const Self as usize {
                    proc.waitq_addr = 0;
                }
                if proc.state != ProcessState::Blocked {
                    return false;
                }
                proc.enter_ready_at(kernel_core::get_ticks());
                kernel_core::request_wake_preempt();
            }
            true
        } else {
            false
        }
    }

    /// Identity-preserving variant of [`Self::wake_specific_if`] that returns
    /// `Some(proc.generation)` when a live Blocked PCB was readied, allowing
    /// deferred wake-affine placement outside the wait-queue lock to reject a
    /// recycled PID (generation ABA).
    pub(crate) fn wake_specific_if_with_generation(
        &self,
        pid: ProcessId,
        still_wanted: impl FnOnce() -> bool,
    ) -> Option<u64> {
        let mut waiters = self.waiters.lock();
        if !still_wanted() {
            return None;
        }
        let pos = waiters.iter().position(|entry| entry.pid == pid)?;
        let entry_gen = waiters[pos].generation;
        waiters.remove_retaining_capacity(pos);
        self.queued_len.store(waiters.len(), Ordering::Release);
        let proc_arc = process::get_process(pid)?;
        let mut proc = proc_arc.lock();
        if is_process_generation_stamp(entry_gen) {
            let stamped = unstamp_process_generation(entry_gen);
            if stamped != proc.generation {
                return None;
            }
        }
        if proc.waitq_addr == self as *const Self as usize {
            proc.waitq_addr = 0;
        }
        if proc.state != ProcessState::Blocked {
            return None;
        }
        let generation = proc.generation;
        proc.enter_ready_at(kernel_core::get_ticks());
        kernel_core::request_wake_preempt();
        Some(generation)
    }

    /// 检查等待队列是否为空
    pub fn is_empty(&self) -> bool {
        self.waiters.lock().is_empty()
    }

    /// 获取等待队列中的进程数量
    pub fn len(&self) -> usize {
        self.waiters.lock().len()
    }

    /// Z-11 fix: 准备等待（添加到队列但不立即阻塞）
    ///
    /// 用于实现条件变量语义，避免 lost-wakeup 竞态条件。
    /// 调用者应在持有相关锁的情况下调用此函数，然后释放锁，
    /// 最后调用 `finish_wait()` 来实际阻塞。
    ///
    /// # Returns
    ///
    /// 如果成功加入队列返回 true，如果无当前进程或队列已关闭返回 false
    pub fn prepare_to_wait(&self) -> Result<(), WaitOutcome> {
        match self.try_prepare_to_wait() {
            Ok(true) => Ok(()),
            Err(_) => Err(WaitOutcome::ResourceExhausted),
            Ok(false) => {
                if self.is_closed() {
                    return Err(WaitOutcome::Closed);
                }
                let Some(pid) = process::current_pid() else {
                    return Err(WaitOutcome::NoProcess);
                };
                if process::wait_should_abort(pid)
                    || kernel_core::signal::has_deliverable_signal(pid)
                {
                    Err(WaitOutcome::Interrupted)
                } else {
                    // The current PCB disappeared or changed between detached
                    // preparation and the locked publication recheck.
                    Err(WaitOutcome::NoProcess)
                }
            }
        }
    }

    /// Fallible form of `prepare_to_wait`.
    ///
    /// Reservation and enqueue share the waiters lock, so capacity cannot be
    /// consumed by another producer between `try_reserve` and `push_back`.
    pub fn try_prepare_to_wait(&self) -> Result<bool, AdmittedAllocError> {
        loop {
            let mut capacity = self.prepare_current_wait_capacity()?;
            let outcome = self.try_prepare_to_wait_with_capacity(&mut capacity);
            // Any unused detached backing or retired live backing is destroyed
            // only after IRQs and the WaitQueue lock are released.
            drop(capacity);
            match outcome {
                PrepareToWaitCapacityOutcome::Prepared(prepared) => return Ok(prepared),
                PrepareToWaitCapacityOutcome::RetryCapacity => continue,
            }
        }
    }

    /// allocation/deallocation-free arm operation for callers that
    /// already hold the lock protecting their blocking condition.
    pub(crate) fn try_prepare_to_wait_with_capacity(
        &self,
        capacity: &mut PreparedWaitQueueCapacity,
    ) -> PrepareToWaitCapacityOutcome {
        let pid = match capacity.pid {
            Some(pid) if process::current_pid() == Some(pid) => pid,
            _ => return PrepareToWaitCapacityOutcome::Prepared(false),
        };

        let _arming = ArmingGuard::enter(&self.arming);
        let proc_arc = process::get_process(pid);
        let Ok(mut waiters) = self.lock_open_waiters(capacity) else {
            return PrepareToWaitCapacityOutcome::Prepared(false);
        };

        if let Some(pos) = WaitQueueEntry::position(waiters.iter(), pid) {
            if let Some(proc_arc) = proc_arc {
                let mut proc = proc_arc.lock();
                if kernel_core::signal::should_abort_pending_block(&proc) {
                    waiters.retain_capacity(|entry| entry.pid != pid);
                    self.queued_len.store(waiters.len(), Ordering::Release);
                    Self::retire_empty_queue_locked(&mut waiters, capacity);
                    return PrepareToWaitCapacityOutcome::Prepared(false);
                }
                waiters[pos].generation = stamp_process_generation(proc.generation);
                if proc.state != ProcessState::Blocked {
                    proc.enter_blocked_at(kernel_core::get_ticks());
                }
                return PrepareToWaitCapacityOutcome::Prepared(true);
            }
            waiters.retain_capacity(|entry| entry.pid != pid);
            self.queued_len.store(waiters.len(), Ordering::Release);
            Self::retire_empty_queue_locked(&mut waiters, capacity);
            return PrepareToWaitCapacityOutcome::Prepared(false);
        }

        if !Self::ensure_queue_capacity_locked(&mut waiters, capacity) {
            return PrepareToWaitCapacityOutcome::RetryCapacity;
        }

        let Some(proc_arc) = proc_arc else {
            Self::retire_empty_queue_locked(&mut waiters, capacity);
            return PrepareToWaitCapacityOutcome::Prepared(false);
        };
        let mut proc = proc_arc.lock();
        if kernel_core::signal::should_abort_pending_block(&proc) {
            Self::retire_empty_queue_locked(&mut waiters, capacity);
            return PrepareToWaitCapacityOutcome::Prepared(false);
        }
        let generation = stamp_process_generation(proc.generation);
        self.publish_waiter_locked(&mut waiters, None, pid, generation);
        proc.waitq_addr = self as *const Self as usize;
        proc.enter_blocked_at(kernel_core::get_ticks());
        PrepareToWaitCapacityOutcome::Prepared(true)
    }

    /// Z-11 fix: 完成等待（实际阻塞）
    ///
    /// 必须在 `prepare_to_wait()` 返回 true 之后调用。
    /// 在调用此函数之前应释放相关锁。
    ///
    /// (F13 class): a reschedule that returns without a switch is not a
    /// wake. Returning then left the task `Blocked` and queued while callers
    /// that found their condition true on the re-check (a pipe read that takes
    /// data another reader was woken for, a KMutex/semaphore CAS that wins, a
    /// condvar reacquire) went on to run, and returned to user mode, still
    /// `Blocked`; the next switch away dropped the task until some later wake.
    /// Wait like `finish_prepared` until a waker, a kill or a handler signal
    /// resolves the wait. Every producer of these queues wakes them.
    pub fn finish_wait(&self) {
        match process::current_pid() {
            Some(pid) => {
                let (aborted, still_queued) =
                    Self::block_until_resolved(pid, false, self as *const Self as usize);
                // Normal wakeups clear `proc.waitq_addr` under the PCB lock on
                // dequeue, keeping the common path O(1) without touching the
                // waiters lock. Signal-readied wakeups (including when another
                // thread later switches the signal to `SIG_IGN`) leave
                // `waitq_addr` pointing to `self`, so we dequeue the stale entry.
                if aborted || still_queued {
                    self.cancel_wait();
                }
            }
            None => kernel_core::force_reschedule(),
        }
        self.reclaim_empty_waiter_capacity();
    }

    /// Z-11 fix: 取消等待（从队列移除）
    ///
    /// 如果在 `prepare_to_wait()` 后发现条件已满足，
    /// 调用此函数取消等待而不阻塞。
    ///
    /// # Returns
    ///
    /// 如果成功从队列移除返回 true
    pub fn cancel_wait(&self) -> bool {
        let pid = match process::current_pid() {
            Some(p) => p,
            None => return false,
        };

        let proc_arc = process::get_process(pid);
        let removed = {
            let mut waiters = self.waiters.lock();

            // 从队列中移除当前进程
            if let Some(pos) = waiters.iter().position(|entry| entry.pid == pid) {
                waiters.remove_retaining_capacity(pos);
                self.queued_len.store(waiters.len(), Ordering::Release);
                // 取消定时等待
                // 恢复进程状态为就绪
                //
                // Restore Ready ONLY when the state is still the
                // `Blocked` our own prepare_to_wait() wrote (the exact undo).
                // cancel_wait is also reached from paths where the caller has
                // already RESUMED and is Running (the futex_lock_pi success /
                // EAGAIN exits after a non-dequeuing wake): tasks stay in the
                // ready queue while Running, and `state == Ready` is the
                // scheduler's claim gate, so an unconditional Ready re-stamp
                // would let another CPU's pick/steal claim a task that is
                // still executing here (same-task-on-two-CPUs). The guard
                // also stops resurrecting a Zombie/Terminated task to Ready.
                // Every legacy caller cancels immediately after
                // prepare_to_wait (state IS Blocked), so their behavior is
                // byte-identical.
                if let Some(proc_arc) = proc_arc {
                    let is_current = process::current_pid() == Some(pid);
                    let mut proc = proc_arc.lock();
                    if proc.waitq_addr == self as *const Self as usize {
                        proc.waitq_addr = 0;
                    }
                    if proc.state == ProcessState::Blocked {
                        proc.enter_ready_at(kernel_core::get_ticks());
                    }
                    if is_current
                        && proc.on_cpu.load(Ordering::Acquire)
                        && !proc.is_sleep_armed()
                        && matches!(proc.state, ProcessState::Running | ProcessState::Ready)
                        && !proc.eevdf.is_exec_active()
                    {
                        proc.arm_exec_clock_now();
                    }
                }

                true
            } else {
                false
            }
        };
        self.reclaim_empty_waiter_capacity();
        removed
    }

    /// 检查队列是否已关闭（例如端点被销毁）
    ///
    /// # X-6 安全增强
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// 关闭队列并唤醒所有等待者
    ///
    /// 用于端点销毁时，确保所有等待者被唤醒并得到错误返回。
    /// 关闭后的队列不再接受新的等待者。
    ///
    /// # X-6 安全增强
    pub fn close(&self) {
        let mut waiters = self.waiters.lock();
        self.closed.store(true, Ordering::Release);
        let _ = self.wake_all_with_guard(&mut waiters);
    }

    /// Hosted unit-test helper: enable virtual-waiter mode so `wake_one` /
    /// `wake_all` pop queued PIDs and record wakeups without requiring live
    /// bare-metal `PROCESS_TABLE` entries.
    #[cfg(test)]
    pub(crate) fn enable_virtual_waiters_for_test(&self) {
        self.test_virtual_waiters.store(true, Ordering::Release);
    }

    /// Hosted unit-test helper: enqueue a virtual waiter PID into this queue.
    #[cfg(test)]
    pub(crate) fn push_virtual_waiter_for_test(&self, pid: ProcessId) {
        let mut capacity = self.prepare_queue_capacity_for_pid(Some(pid)).unwrap();
        let mut waiters = self.waiters.lock();
        let position = WaitQueueEntry::position(waiters.iter(), pid);
        assert!(
            position.is_some() || Self::ensure_queue_capacity_locked(&mut waiters, &mut capacity)
        );
        self.publish_waiter_locked(&mut waiters, position, pid, 1);
    }

    /// Hosted unit-test helper: drain all recorded virtual waiter wakeups.
    #[cfg(test)]
    pub(crate) fn take_virtual_woken_pids_for_test(&self) -> alloc::vec::Vec<ProcessId> {
        core::mem::take(&mut *self.test_woken_pids.lock())
    }

    /// Hosted unit-test helper: inspect current queued waiter count.
    #[cfg(test)]
    pub(crate) fn queued_len_for_test(&self) -> usize {
        self.queued_len.load(Ordering::Acquire)
    }

    /// Hosted unit-test helper: clear and release admitted waiter backing.
    #[cfg(test)]
    pub(crate) fn clear_virtual_waiters_for_test(&self) {
        let retired = {
            let mut waiters = self.waiters.lock();
            waiters.clear_retaining_capacity();
            self.queued_len.store(0, Ordering::Release);
            waiters.take_empty_capacity()
        };
        drop(retired);
        self.test_woken_pids.lock().clear();
    }
}

impl Default for WaitQueue {
    fn default() -> Self {
        Self::new(HeapClass::Scheduler)
    }
}

/// 内核互斥锁
///
/// 可阻塞的互斥锁，当锁不可用时进程会被阻塞。
/// 适用于需要长时间持有锁的场景。
pub struct KMutex {
    /// 锁状态：true表示已锁定
    locked: AtomicBool,
    /// 等待队列
    wait_queue: WaitQueue,
    /// 当前持有锁的进程ID（调试用）
    owner: Mutex<Option<ProcessId>>,
}

impl KMutex {
    /// 创建新的互斥锁
    pub fn new() -> Self {
        KMutex {
            locked: AtomicBool::new(false),
            wait_queue: WaitQueue::new(HeapClass::Scheduler),
            owner: Mutex::new(None),
        }
    }

    /// Use prepare_to_wait/cancel_wait pattern (same as R154-6 Semaphore)
    /// to prevent lost-wakeup race where unlock() calls wake_one() between our
    /// CAS failure and enqueue, seeing an empty queue.
    pub fn lock(&self) -> Result<(), WaitOutcome> {
        loop {
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                if let Some(pid) = process::current_pid() {
                    *self.owner.lock() = Some(pid);
                }
                return Ok(());
            }

            self.wait_queue.prepare_to_wait()?;

            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                self.wait_queue.cancel_wait();
                if let Some(pid) = process::current_pid() {
                    *self.owner.lock() = Some(pid);
                }
                return Ok(());
            }

            self.wait_queue.finish_wait();
        }
    }

    /// 尝试获取锁（非阻塞）
    ///
    /// 如果锁可用，获取锁并返回true；否则返回false
    pub fn try_lock(&self) -> bool {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            if let Some(pid) = process::current_pid() {
                *self.owner.lock() = Some(pid);
            }
            true
        } else {
            false
        }
    }

    /// Condvar return invariant: once the associated mutex has been released,
    /// every return to the caller must hold it again. This allocation-free
    /// fallback cannot fail because it performs only the ownership CAS and a
    /// scheduler yield; it deliberately ignores interruptible wait admission.
    fn reacquire_after_condvar(&self) {
        while !self.try_lock() {
            kernel_core::force_reschedule();
        }
    }

    /// 释放锁
    ///
    /// Ownership is a release-build safety boundary. A
    /// non-owner must never clear the atomic lock and wake waiters, otherwise
    /// mutual exclusion is silently destroyed.
    pub fn unlock(&self) {
        let mut owner = self.owner.lock();
        if owner.is_some() && *owner != process::current_pid() {
            panic!("KMutex::unlock() called by non-owner");
        }
        *owner = None;
        drop(owner);
        self.locked.store(false, Ordering::Release);

        // 唤醒一个等待者
        self.wait_queue.wake_one();
    }

    /// 检查锁是否被持有
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Relaxed)
    }
}

impl Default for KMutex {
    fn default() -> Self {
        Self::new()
    }
}

/// 计数信号量
///
/// 用于控制对有限资源的并发访问
pub struct Semaphore {
    /// 当前计数
    count: AtomicU32,
    /// 等待队列
    wait_queue: WaitQueue,
}

impl Semaphore {
    /// 创建新的信号量
    ///
    /// # Arguments
    ///
    /// * `initial` - 初始计数值
    pub fn new(initial: u32) -> Self {
        Semaphore {
            count: AtomicU32::new(initial),
            wait_queue: WaitQueue::new(HeapClass::Scheduler),
        }
    }

    /// P操作（等待/获取）
    ///
    /// 如果计数大于0，减1并继续；否则阻塞直到计数大于0
    ///
    /// # R154-6 FIX: Use prepare_to_wait/cancel_wait pattern to prevent lost wakeup.
    ///
    /// The old sequence had a classic lost-wakeup race: (1) load count=0,
    /// (2) signal() fires — count becomes 1, wake_one() sees empty queue,
    /// (3) process enters wait_queue.wait() and blocks forever.
    /// Now we register in the wait queue BEFORE checking count, so any
    /// signal() between check and block will find us in the queue.
    pub fn wait(&self) -> Result<(), WaitOutcome> {
        loop {
            // Fast path: try to decrement without blocking
            let current = self.count.load(Ordering::SeqCst);
            if current > 0 {
                if self
                    .count
                    .compare_exchange(current, current - 1, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
                {
                    return Ok(());
                }
                continue;
            }

            // Register in wait queue BEFORE re-checking count.
            self.wait_queue.prepare_to_wait()?;

            // Re-check count after registration: a signal() between our
            // initial load and prepare_to_wait would have incremented count
            // AND called wake_one (which now sees us in the queue).
            let current = self.count.load(Ordering::SeqCst);
            if current > 0 {
                if self
                    .count
                    .compare_exchange(current, current - 1, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
                {
                    // Got the permit — cancel the wait, don't block.
                    self.wait_queue.cancel_wait();
                    return Ok(());
                }
                // CAS failed — someone else grabbed it. Stay in queue and block.
            }

            // Block until woken by signal()
            self.wait_queue.finish_wait();
        }
    }

    /// P操作（非阻塞）
    ///
    /// 如果计数大于0，减1并返回true；否则返回false
    pub fn try_wait(&self) -> bool {
        loop {
            let current = self.count.load(Ordering::SeqCst);
            if current == 0 {
                return false;
            }
            if self
                .count
                .compare_exchange(current, current - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// V操作（发布/释放）
    ///
    /// 增加计数并唤醒一个等待者
    ///
    /// Use saturating increment to prevent u32 wrap-around
    /// that would clear all permits (count wraps from MAX to 0).
    pub fn signal(&self) {
        let _ = self
            .count
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.saturating_add(1))
            });
        self.wait_queue.wake_one();
    }

    /// 获取当前计数
    pub fn count(&self) -> u32 {
        self.count.load(Ordering::Relaxed)
    }
}

/// 条件变量
///
/// 用于等待特定条件成立
pub struct CondVar {
    /// 等待队列
    wait_queue: WaitQueue,
}

impl CondVar {
    /// 创建新的条件变量
    pub fn new() -> Self {
        CondVar {
            wait_queue: WaitQueue::new(HeapClass::Scheduler),
        }
    }

    /// 等待条件成立
    ///
    /// 调用者必须在持有相关锁的情况下调用此函数。
    /// 此函数会释放锁、等待唤醒、然后重新获取锁。
    ///
    /// # R153-7 FIX: Use prepare_to_wait/finish_wait pattern.
    ///
    /// The old sequence (unlock → wait) had a lost-wakeup window: if
    /// notify_one() fires between mutex.unlock() and wait_queue enqueue,
    /// the wake signal is lost because the waiter is not yet registered.
    /// Now we register BEFORE releasing the mutex, so the wake cannot
    /// be missed.
    ///
    /// # Arguments
    ///
    /// * `mutex` - 保护条件的互斥锁
    pub fn wait(&self, mutex: &KMutex) -> Result<(), WaitOutcome> {
        // Register in wait queue BEFORE releasing mutex.
        // If notify_one() fires after mutex release, our PID is already
        // in the queue and the wake signal will be delivered.
        self.wait_queue.prepare_to_wait()?;

        // 释放锁 — notifiers can now run
        mutex.unlock();

        // 实际阻塞
        self.wait_queue.finish_wait();

        // 重新获取锁
        mutex.reacquire_after_condvar();
        Ok(())
    }

    /// 唤醒一个等待者
    pub fn notify_one(&self) {
        self.wait_queue.wake_one();
    }

    /// 唤醒所有等待者
    pub fn notify_all(&self) {
        self.wait_queue.wake_all();
    }
}

impl Default for CondVar {
    fn default() -> Self {
        Self::new()
    }
}

/// executable convergence probe for fallible synchronization waits.
/// Admission failure must never be reported as successful lock/permit
/// acquisition, and a condvar failure before release must leave its mutex held.
pub fn run_blocking_sync_failure_self_test() {
    let mutex = KMutex::new();
    mutex.lock().expect("RF180-42 mutex fixture lock");
    FAIL_NEXT_WAIT_CAPACITY.store(true, Ordering::Release);
    assert_eq!(mutex.lock(), Err(WaitOutcome::ResourceExhausted));
    assert!(mutex.is_locked());

    let condvar = CondVar::new();
    FAIL_NEXT_WAIT_CAPACITY.store(true, Ordering::Release);
    assert_eq!(condvar.wait(&mutex), Err(WaitOutcome::ResourceExhausted));
    assert!(
        mutex.is_locked(),
        "RF180-42 condvar prepare failure released its mutex"
    );
    mutex.unlock();

    let semaphore = Semaphore::new(0);
    FAIL_NEXT_WAIT_CAPACITY.store(true, Ordering::Release);
    assert_eq!(semaphore.wait(), Err(WaitOutcome::ResourceExhausted));
    assert_eq!(semaphore.count(), 0);
}

// =============================================================================
// WaitQueue 超时支持辅助函数
// =============================================================================

/// 初始化 WaitQueue 定时器回调
///
/// 在 IPC 模块初始化时调用，注册定时器回调以处理超时唤醒。
pub fn init_waitqueue_timers() {
    ensure_waitqueue_timer_registered();
}

fn reclaim_empty_timed_waiter_backing() {
    WaitQueue::reclaim_empty_timer_capacity();
}

/// 确保定时器回调已注册（只注册一次）
fn ensure_waitqueue_timer_registered() {
    if WAITQUEUE_TIMER_INIT
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        kernel_core::register_soft_progress_callback(reclaim_empty_timed_waiter_backing)
            .expect("waitqueue deferred-reclaim callback slots exhausted");
        kernel_core::register_timer_callback(waitqueue_timer_tick)
            .expect("waitqueue timer callback slots exhausted");
    }
}

/// 注册定时等待
///
/// Keyed by `pid` (the per-PCB `active_wait_seq` is the timer-IRQ
/// disambiguator; NO queue pointer is stored — that pointer was the SMP
/// use-after-free). The old R143-5 `queue >= 0xFFFF_FFFF_8000_0000` debug_assert is
/// DELETED: it was ineffective (the sole timed registrant, futex, is a HEAP
/// `Arc<WaitQueue>` whose address IS in the high-half range, so the assert never
/// fired) and was release-stripped anyway.
///
/// INVARIANT VII: at most ONE in-flight timed wait per PCB — a suspended PID is
/// blocked in exactly one `wait_with_timeout`, and futex (`futex.rs:203`) is the
/// ONLY `ipc::sync::WaitQueue` timed producer. Dedup/replace by `pid` alone is
/// therefore exact. A future SECOND timed-wait producer for an already-timed-waiting
/// PID would need a richer key here (it would otherwise silently drop one timer — a
/// missed timeout, NOT a UAF).
/// 取消定时等待 (M1-02: keyed by `pid`, one in-flight timed wait per PCB)
fn cancel_timed_wait_exact(pid: ProcessId, seq: u64) {
    let shard = &TIMED_WAITERS[timed_waiter_shard_index(pid)];
    let mut waits = shard.heap.lock();
    if waits.remove_exact(pid, seq) {
        shard
            .earliest_deadline
            .store(waits.earliest_deadline(), Ordering::Release);
    }
}

/// Maximum number of timeouts to process per shard per tick (prevents allocation in IRQ context)
const MAX_TIMEOUTS_PER_TICK: usize = 16;
/// Maximum number of due min-heap nodes inspected per shard per tick with `IF=0`.
const MAX_EXAMINED_PER_TICK: usize = 64;

/// Pure, testable core of the WaitQueue timeout drain (copy-don't-remove over
/// an earliest-deadline-first binary min-heap + exact `(pid, seq)` removal).
///
/// # Lock order (LOAD-BEARING)
///
/// The shard heap lock MUST be DROPPED across the `wake` call. Phase 1 copies
/// up to `MAX_TIMEOUTS_PER_TICK` due entries in deadline order without
/// mutating or reallocating the heap, Phase 2 wakes them without holding any
/// timer lock, and Phase 3 removes only completed `(pid, seq)` entries in
/// O(log n) while preserving capacity (alloc-free in IRQ).
fn drain_expired_timeouts(
    waits: &Mutex<TimedWaiterHeap>,
    cursor: &AtomicUsize,
    now_ticks: u64,
    wake: impl FnMut(&TimedWaiter) -> bool,
) -> bool {
    drain_expired_timeouts_full(waits, cursor, None, None, None, now_ticks, false, wake)
}

fn drain_expired_timeouts_with_hint(
    waits: &Mutex<TimedWaiterHeap>,
    cursor: &AtomicUsize,
    earliest: Option<&AtomicU64>,
    now_ticks: u64,
    try_lock_only: bool,
    wake: impl FnMut(&TimedWaiter) -> bool,
) -> bool {
    drain_expired_timeouts_full(
        waits,
        cursor,
        earliest,
        None,
        None,
        now_ticks,
        try_lock_only,
        wake,
    )
}

#[allow(clippy::too_many_arguments)]
fn drain_expired_timeouts_full(
    waits: &Mutex<TimedWaiterHeap>,
    cursor: &AtomicUsize,
    earliest: Option<&AtomicU64>,
    contended_root_seq: Option<&AtomicU64>,
    last_drained_tick: Option<&AtomicU64>,
    now_ticks: u64,
    try_lock_only: bool,
    mut wake: impl FnMut(&TimedWaiter) -> bool,
) -> bool {
    // Phase 1: COPY up to MAX_TIMEOUTS_PER_TICK due entries without
    // allocating or mutating the heap.
    let mut expired: [Option<TimedWaiter>; MAX_TIMEOUTS_PER_TICK] = [None; MAX_TIMEOUTS_PER_TICK];
    let (count, skip_cursor, next_cursor, root_seq) = {
        let waits_guard = if try_lock_only {
            match waits.try_lock() {
                Some(guard) => guard,
                None => return false,
            }
        } else {
            waits.lock()
        };
        if let Some(last_tick) = last_drained_tick {
            let prev = last_tick.load(Ordering::Acquire);
            if prev != u64::MAX && now_ticks <= prev {
                return false;
            }
            last_tick.store(now_ticks, Ordering::Release);
        }
        let min_deadline = waits_guard.earliest_deadline();
        if let Some(earliest) = earliest {
            earliest.store(min_deadline, Ordering::Release);
        }
        if min_deadline > now_ticks {
            cursor.store(0, Ordering::Relaxed);
            if let Some(root_cell) = contended_root_seq {
                root_cell.store(0, Ordering::Relaxed);
            }
            return false;
        }
        let root_seq = waits_guard.entries.front().map_or(0, |e| e.seq);
        let mut skip_cursor = cursor.load(Ordering::Relaxed);
        if skip_cursor > 0 {
            if let Some(root_cell) = contended_root_seq {
                if root_cell.load(Ordering::Relaxed) != root_seq {
                    // The contended front changed (cancelled or superseded by an
                    // earlier deadline): return to earliest-deadline root mode
                    // immediately so newly due timers are never delayed.
                    skip_cursor = 0;
                    cursor.store(0, Ordering::Relaxed);
                    root_cell.store(0, Ordering::Relaxed);
                }
            }
        }
        let (count, next_cursor) = waits_guard.collect_due(now_ticks, skip_cursor, &mut expired);
        (count, skip_cursor, next_cursor, root_seq)
    };

    // Phase 2: wake each expired waiter WITHOUT holding the timer shard lock.
    let mut woke: [Option<TimedWaiter>; MAX_TIMEOUTS_PER_TICK] = [None; MAX_TIMEOUTS_PER_TICK];
    let mut woke_count = 0;
    for waiter in expired.iter().take(count).flatten() {
        if wake(waiter) {
            woke[woke_count] = Some(*waiter);
            woke_count += 1;
        }
    }

    // Cursor progression:
    // - Starting from root (`skip_cursor == 0`): enter contention rotation ONLY
    //   when the entire batch was contended and more due entries remain, pinning
    //   `contended_root_seq` to the stalled root.
    // - Already in rotation (`skip_cursor > 0`): keep advancing through the lap
    //   even when some later waiters succeed (`woke_count > 0`) so mixed
    //   contention can never starve entries further in the heap, resetting to 0
    //   once the lap completes (`next_cursor == 0`).
    let next_stored = if skip_cursor > 0 {
        next_cursor
    } else if woke_count == 0 && next_cursor != 0 {
        next_cursor
    } else {
        0
    };
    cursor.store(next_stored, Ordering::Relaxed);
    if let Some(root_cell) = contended_root_seq {
        if next_stored > 0 {
            root_cell.store(root_seq, Ordering::Relaxed);
        } else {
            root_cell.store(0, Ordering::Relaxed);
        }
    }

    // Phase 3: remove completed waiters by exact `(pid, seq)` in O(log n) and
    // refresh `earliest_deadline` from the new min-heap root in O(1).
    // In `try_lock_only` backstop mode, never spin on a contended shard lock:
    // the woken task's disarm path or the next tick's stale-seq cleanup will
    // remove any completed entry.
    if woke_count > 0 {
        let mut waits_guard = if try_lock_only {
            match waits.try_lock() {
                Some(guard) => guard,
                None => return false,
            }
        } else {
            waits.lock()
        };
        for done in woke.iter().take(woke_count).flatten() {
            let _ = waits_guard.remove_exact(done.pid, done.seq);
        }
        if let Some(earliest) = earliest {
            earliest.store(waits_guard.earliest_deadline(), Ordering::Release);
        }
        waits_guard.is_empty()
    } else {
        false
    }
}

fn process_waitqueue_shard_timeouts(shard: &TimedWaiterShard, now_ticks: u64, try_lock_only: bool) {
    let prev_tick = shard.last_drained_tick.load(Ordering::Acquire);
    if prev_tick != u64::MAX && now_ticks <= prev_tick {
        return;
    }
    let Some(_drain_guard) = ShardDrainGuard::try_claim(&shard.draining) else {
        return;
    };
    let needs_reclaim = drain_expired_timeouts_full(
        &shard.heap,
        &shard.scan_cursor,
        Some(&shard.earliest_deadline),
        Some(&shard.contended_root_seq),
        Some(&shard.last_drained_tick),
        now_ticks,
        try_lock_only,
        |waiter| process::wq_timeout_wake_by_seq(waiter.pid, waiter.seq, waiter.generation),
    );
    if needs_reclaim {
        shard.needs_reclaim.store(true, Ordering::Release);
        kernel_core::request_soft_progress_from_irq();
    }
}

/// self-test: the WaitQueue timeout drain core (copy-don't-remove min-heap +
/// contended rotation + exact-(pid,seq) removal). Drives a LOCAL heap + cursor
/// with a test-controlled fake `wake` — NEVER the global `TIMED_WAITERS`
/// static. Catches an IRQ realloc, a dropped fresh re-registered wait, a
/// missed/over-cap timeout, deadline inversion, and lost contended fairness.
pub fn run_wq_timeout_drain_self_test() {
    use core::cell::Cell;
    mm::publish_heap_budgets();

    fn registry_with_capacity(capacity: usize) -> Mutex<TimedWaiterHeap> {
        let mut heap = TimedWaiterHeap::new_local();
        heap.entries
            .try_reserve_exact(capacity)
            .expect("RF180-42 timed-wait test backing");
        Mutex::new(heap)
    }
    let q1: u64 = 0x1000;
    let q2: u64 = 0x2000;
    let mk = |seq: u64, pid: ProcessId, generation: u64, deadline_tick: u64| TimedWaiter {
        pid,
        deadline_tick,
        seq,
        generation,
    };

    // (1) NO-REALLOC AT IRQ HIGH-WATER: fill to MAX live entries, force every wake to
    // FAIL (full retry path), assert capacity unchanged.
    {
        let waits = registry_with_capacity(MAX_TIMEOUTS_PER_TICK);
        for i in 0..MAX_TIMEOUTS_PER_TICK {
            waits
                .lock()
                .upsert_reserved(mk(q1 + i as u64, i, i as u64, 1))
                .expect("preallocated timeout slot");
        }
        let cap0 = waits.lock().capacity();
        let cur = AtomicUsize::new(0);
        drain_expired_timeouts(&waits, &cur, 100, |_| false); // all contended
        assert!(
            waits.lock().capacity() == cap0,
            "M4-1c: TIMED_WAITERS realloc'd in the IRQ drain path"
        );
        assert!(
            waits.lock().len() == MAX_TIMEOUTS_PER_TICK,
            "M4-1c: contended waiters must be retained (defer-not-drop)"
        );
    }

    // (2) RETRY-PRESERVES-MEMBERSHIP: a failed wake leaves the entry with its
    // ORIGINAL generation + deadline.
    {
        let waits = registry_with_capacity(1);
        waits
            .lock()
            .upsert_reserved(mk(q1, 7, 5, 10))
            .expect("preallocated timeout slot");
        let cur = AtomicUsize::new(0);
        drain_expired_timeouts(&waits, &cur, 100, |_| false);
        let v = waits.lock();
        assert!(
            v.len() == 1 && v.entries[0].generation == 5 && v.entries[0].deadline_tick == 10,
            "M4-1c: contended retry must preserve the original entry"
        );
    }

    // (3) EXACT-SEQ RETRY (headline): a concurrent re-register during the wake
    // replaces the PID's entry with a NEW seq; Phase 3 (keyed by pid+seq) must remove
    // ONLY the completed original seq and NOT drop the fresh re-registered wait.
    {
        let waits = registry_with_capacity(1);
        waits
            .lock()
            .upsert_reserved(mk(q1, 7, 5, 10))
            .expect("preallocated timeout slot"); // seq=q1, pid=7, gen=5
        let cur = AtomicUsize::new(0);
        drain_expired_timeouts(&waits, &cur, 100, |w| {
            // Simulate upsert replace-semantics racing between Phase-1 copy and
            // Phase-3 removal.
            let mut v = waits.lock();
            v.upsert_reserved(TimedWaiter {
                pid: w.pid,
                deadline_tick: 999,
                seq: 9999, // a fresh, distinct seq for the re-registered wait
                generation: 7,
            })
            .expect("retained timeout capacity");
            true // the original (seq=q1) wake completes
        });
        let v = waits.lock();
        assert!(
            v.entries
                .iter()
                .any(|t| t.pid == 7 && t.seq == 9999 && t.generation == 7),
            "M1-02: fresh re-registered (new seq) wait must survive the drain"
        );
        assert!(
            !v.entries.iter().any(|t| t.seq == q1),
            "M1-02: the completed original-seq entry must be removed (keyed by pid+seq)"
        );
    }

    // (4) CAP HONORED + REMAINDER SURVIVES: MAX+3 expired, all wake succeed; one tick
    // removes exactly MAX, 3 remain (caught next tick).
    {
        let waits = registry_with_capacity(MAX_TIMEOUTS_PER_TICK + 3);
        for i in 0..(MAX_TIMEOUTS_PER_TICK + 3) {
            waits
                .lock()
                .upsert_reserved(mk(q1 + i as u64, i, i as u64, 1))
                .expect("preallocated timeout slot");
        }
        let cur = AtomicUsize::new(0);
        let woke = Cell::new(0usize);
        drain_expired_timeouts(&waits, &cur, 100, |_| {
            woke.set(woke.get() + 1);
            true
        });
        assert!(
            woke.get() == MAX_TIMEOUTS_PER_TICK,
            "M4-1c: must cap wakes per tick at MAX_TIMEOUTS_PER_TICK"
        );
        assert!(
            waits.lock().len() == 3,
            "M4-1c: the over-cap expired remainder must survive for the next tick"
        );
    }

    // (5) NON-EXPIRED UNTOUCHED: a future-deadline entry is neither woken nor removed.
    {
        let waits = registry_with_capacity(2);
        waits
            .lock()
            .upsert_reserved(mk(q1, 1, 1, 1))
            .expect("preallocated timeout slot"); // expired
        waits
            .lock()
            .upsert_reserved(mk(q2, 2, 2, 1_000))
            .expect("preallocated timeout slot"); // future
        let cur = AtomicUsize::new(0);
        let woke = Cell::new(0usize);
        drain_expired_timeouts(&waits, &cur, 100, |_| {
            woke.set(woke.get() + 1);
            true
        });
        let v = waits.lock();
        assert!(woke.get() == 1, "M4-1c: only the expired entry should wake");
        assert!(
            v.len() == 1 && v.entries[0].pid == 2,
            "M4-1c: the future-deadline entry must remain"
        );
    }

    // (6) CONTENDED FAIRNESS: MAX+4 expired, all-contended; over ceil(n/MAX) ticks
    // the rotating skip offset examines EVERY entry (no permanent front starvation).
    {
        let total = MAX_TIMEOUTS_PER_TICK + 4;
        let waits = registry_with_capacity(total);
        for i in 0..total {
            waits
                .lock()
                .upsert_reserved(mk(q1 + i as u64, i, i as u64, 1))
                .expect("preallocated timeout slot");
        }
        let cur = AtomicUsize::new(0);
        let seen = Cell::new(0u64); // bitmask of examined pids (total < 64)
        for _ in 0..2 {
            drain_expired_timeouts(&waits, &cur, 100, |w| {
                seen.set(seen.get() | (1u64 << w.pid));
                false // all contended -> nothing removed, heap stable across ticks
            });
        }
        let full = (1u64 << total) - 1;
        assert!(
            seen.get() == full,
            "M4-1c: the rotating cursor must examine every waiter within ceil(n/MAX) ticks"
        );
    }
}

/// Pure structural self-test for the under-lock recheck-before-publish
/// contract that closes the futex compare/enqueue lost-wake class.
///
/// Drives a LOCAL WaitQueue only. Proves:
/// (1) a failing recheck never Arms a ticket and leaves the queue empty;
/// (2) a passing recheck (with a current process) Arms and publishes one waiter;
/// (3) cancel_wait undoes a published waiter.
///
/// Concurrent wake serialization is by construction (all wake_* take `waiters`
/// first). This test pins the prepare/check/publish shape a green boot cannot
/// exercise alone.
pub fn run_futex_lost_wake_prepare_self_test() {
    let q = WaitQueue::new(HeapClass::Scheduler);

    // (1) Failing recheck → never Armed; queue stays empty.
    {
        let r = q.try_prepare_with_timeout_after(None, || Err(()));
        let prepared = r.expect("empty-queue reserve must succeed");
        // Outer Result: Ok = reservation ok; inner Result: Ok(PrepareWait) or Err(check).
        match prepared {
            Ok(PrepareWait::Armed(_)) => {
                panic!("P2-B: failing recheck (or no-process path) must not Arm")
            }
            Ok(PrepareWait::Immediate(_)) => {
                // No current process / closed — still not Armed.
            }
            Err(()) => {
                // check ran under waiters lock and rejected — the closed shape.
            }
        }
        assert!(
            q.is_empty(),
            "P2-B: non-Arm prepare path must leave waiters empty"
        );
    }

    // (2) Passing recheck with a current process → Armed + published; cancel undoes.
    if process::current_pid().is_some() {
        let r = q
            .try_prepare_with_timeout_after(None, || Ok(()))
            .expect("reserve must not fail");
        match r {
            Ok(PrepareWait::Armed(_ticket)) => {
                assert!(
                    !q.is_empty(),
                    "P2-B: successful recheck must publish a waiter"
                );
                assert!(
                    q.cancel_wait(),
                    "P2-B: cancel_wait must remove the published waiter"
                );
                assert!(
                    q.is_empty(),
                    "P2-B: after cancel_wait the queue must be empty"
                );
            }
            Ok(PrepareWait::Immediate(WaitOutcome::Interrupted))
            | Ok(PrepareWait::Immediate(WaitOutcome::Closed))
            | Ok(PrepareWait::Immediate(WaitOutcome::NoProcess)) => {
                // Benign races (pending kill/signal).
            }
            Ok(PrepareWait::Immediate(other)) => {
                panic!("P2-B: unexpected Immediate outcome: {:?}", other)
            }
            Err(()) => {
                panic!("P2-B: passing check must not return Err")
            }
        }
    }
}

/// Pure structural self-test for process-generation identity on wake.
///
/// Proves the tag helpers and that a process-stamped entry whose generation
/// does not match would be refused by the wake gate (logic only — no real PCB
/// table mutations beyond helpers).
pub fn run_process_gen_stamp_self_test() {
    let g = 42u64;
    let stamped = stamp_process_generation(g);
    assert!(is_process_generation_stamp(stamped));
    assert_eq!(unstamp_process_generation(stamped), g);
    assert!(!is_process_generation_stamp(7)); // plain queue gen
    assert!(!is_process_generation_stamp(0));
    // Tag bit must not collide with unstamped value for normal generations
    // (NEXT_GENERATION is far below 2^63).
    assert_ne!(stamped, g);
    // Mismatch simulation: stamped for gen 42, live gen 99 → refuse.
    let live = 99u64;
    assert!(is_process_generation_stamp(stamped));
    assert_ne!(unstamp_process_generation(stamped), live);
}

/// 定时器回调：每个 tick 检查超时
///
/// Each online CPU drains its own slice of `TIMED_WAITERS` shards in parallel
/// (`shard_idx % ncpus == cpu`). CPU 0 additionally acts as a zero-spin
/// `try_lock` backstop for any due shard whose owning CPU has not yet ticked.
fn waitqueue_timer_tick() {
    let now = kernel_core::get_ticks();
    let cpu = kernel_core::current_cpu_id();
    let ncpus = kernel_core::num_online_cpus().max(1);
    for (shard_idx, shard) in TIMED_WAITERS.iter().enumerate() {
        let primary_owner = (shard_idx % ncpus) == cpu;
        if !primary_owner && cpu != 0 {
            continue;
        }
        if now < shard.earliest_deadline.load(Ordering::Acquire) {
            continue;
        }
        process_waitqueue_shard_timeouts(shard, now, !primary_owner);
    }
}

// =============================================================================
// Writer-Fair Sleeping Read-Write Semaphore (`KRwSem`)
// =============================================================================

/// Bit layout of `KRwSem::state`:
/// - `[0..32]`  : active reader count (max `RWSEM_MAX_READERS`)
/// - `[32]`     : `RWSEM_WRITER_ACTIVE` (1 = exclusive writer holds lock)
/// - `[33..63]` : `RWSEM_WRITER_WAITERS` count (blocks new readers to avoid writer starvation)
const RWSEM_READER_MASK: u64 = 0xFFFF_FFFF;
const RWSEM_MAX_READERS: u64 = 0x3FFF_FFFF;
const RWSEM_WRITER_ACTIVE: u64 = 1u64 << 32;
const RWSEM_WRITER_WAITERS_SHIFT: u32 = 33;
const RWSEM_WRITER_WAITERS_UNIT: u64 = 1u64 << RWSEM_WRITER_WAITERS_SHIFT;
const RWSEM_MAX_WRITER_WAITERS: u64 = 0x3FFF_FFFF;

/// Writer-fair sleeping read-write semaphore (mirrors Linux `struct rw_semaphore`).
///
/// - Multiple concurrent readers may hold the lock simultaneously when no writer
///   is active or waiting.
/// - Queued writers block new readers from jumping ahead (preventing writer starvation).
/// - Uses the lost-wakeup-free `prepare_to_wait` / re-check / `cancel_wait` /
///   `finish_wait` protocol and a RAII [`WriterWaiterGuard`] so aborting/interrupted
///   writers never strand blocked readers.
pub struct KRwSem {
    state: AtomicU64,
    read_waitq: WaitQueue,
    write_waitq: WaitQueue,
    writer_owner: Mutex<Option<ProcessId>>,
}

/// RAII guard maintaining the `RWSEM_WRITER_WAITERS` counter while a writer is
/// queued in `write_lock()`. If the last waiting writer exits while no writer
/// holds the lock (e.g. interrupted by signal or resource exhaustion), Drop
/// wakes blocked readers so they cannot remain stranded.
struct WriterWaiterGuard<'a> {
    sem: &'a KRwSem,
}

impl<'a> WriterWaiterGuard<'a> {
    fn enter(sem: &'a KRwSem) -> Result<Self, WaitOutcome> {
        loop {
            let cur = sem.state.load(Ordering::Acquire);
            let waiters = cur >> RWSEM_WRITER_WAITERS_SHIFT;
            if waiters >= RWSEM_MAX_WRITER_WAITERS {
                return Err(WaitOutcome::ResourceExhausted);
            }
            if sem
                .state
                .compare_exchange_weak(
                    cur,
                    cur + RWSEM_WRITER_WAITERS_UNIT,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                return Ok(Self { sem });
            }
        }
    }
}

impl Drop for WriterWaiterGuard<'_> {
    fn drop(&mut self) {
        let prev = self
            .sem
            .state
            .fetch_sub(RWSEM_WRITER_WAITERS_UNIT, Ordering::AcqRel);
        let prev_waiters = prev >> RWSEM_WRITER_WAITERS_SHIFT;
        debug_assert!(prev_waiters > 0, "KRwSem writer waiter count underflow");
        if prev_waiters == 1 && (prev & RWSEM_WRITER_ACTIVE) == 0 {
            // Last queued writer departed without acquiring (e.g. EINTR/OOM);
            // release any readers that yielded to writer preference.
            self.sem.read_waitq.wake_all();
        }
    }
}

/// RAII shared read guard for [`KRwSem`].
pub struct KRwSemReadGuard<'a> {
    sem: &'a KRwSem,
}

impl Drop for KRwSemReadGuard<'_> {
    fn drop(&mut self) {
        self.sem.read_unlock();
    }
}

/// RAII exclusive write guard for [`KRwSem`].
///
/// Intentionally `!Send` (`PhantomData<*const ()>`) so safe code cannot transfer
/// ownership to another task where `write_unlock`/`downgrade_write` would panic
/// on the `writer_owner` check.
pub struct KRwSemWriteGuard<'a> {
    sem: &'a KRwSem,
    _not_send: core::marker::PhantomData<*const ()>,
}

impl<'a> KRwSemWriteGuard<'a> {
    /// Atomically downgrade this exclusive write lock to a shared read lock.
    pub fn downgrade(self) -> KRwSemReadGuard<'a> {
        let sem = self.sem;
        core::mem::forget(self);
        sem.downgrade_write();
        KRwSemReadGuard { sem }
    }
}

impl Drop for KRwSemWriteGuard<'_> {
    fn drop(&mut self) {
        self.sem.write_unlock();
    }
}

impl KRwSem {
    /// Create a new unlocked sleeping read-write semaphore.
    pub fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            read_waitq: WaitQueue::new(HeapClass::Scheduler),
            write_waitq: WaitQueue::new(HeapClass::Scheduler),
            writer_owner: Mutex::new(None),
        }
    }

    /// Non-blocking shared read acquisition.
    ///
    /// Fails if a writer is active, a writer is waiting (writer-fairness), or
    /// the active reader count is at [`RWSEM_MAX_READERS`].
    pub fn try_read(&self) -> bool {
        loop {
            let cur = self.state.load(Ordering::Acquire);
            if (cur & RWSEM_WRITER_ACTIVE) != 0 || (cur >> RWSEM_WRITER_WAITERS_SHIFT) != 0 {
                return false;
            }
            let readers = cur & RWSEM_READER_MASK;
            if readers >= RWSEM_MAX_READERS {
                return false;
            }
            if self
                .state
                .compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Blocking shared read acquisition.
    pub fn read_lock(&self) -> Result<(), WaitOutcome> {
        loop {
            if self.try_read() {
                return Ok(());
            }

            self.read_waitq.prepare_to_wait()?;

            if self.try_read() {
                self.read_waitq.cancel_wait();
                return Ok(());
            }

            self.read_waitq.finish_wait();
        }
    }

    /// Acquire a shared read lock returning an RAII guard.
    pub fn read(&self) -> Result<KRwSemReadGuard<'_>, WaitOutcome> {
        self.read_lock()?;
        Ok(KRwSemReadGuard { sem: self })
    }

    /// Release a shared read lock.
    pub fn read_unlock(&self) {
        let prev = self.state.fetch_sub(1, Ordering::Release);
        let prev_readers = prev & RWSEM_READER_MASK;
        assert!(
            prev_readers > 0,
            "KRwSem::read_unlock() without active reader"
        );
        if prev_readers == 1 && (prev >> RWSEM_WRITER_WAITERS_SHIFT) > 0 {
            self.write_waitq.wake_one();
        }
    }

    /// Non-blocking exclusive write acquisition.
    pub fn try_write(&self) -> bool {
        loop {
            let cur = self.state.load(Ordering::Acquire);
            if (cur & (RWSEM_WRITER_ACTIVE | RWSEM_READER_MASK)) != 0 {
                return false;
            }
            if self
                .state
                .compare_exchange_weak(
                    cur,
                    cur | RWSEM_WRITER_ACTIVE,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                if let Some(pid) = process::current_pid() {
                    *self.writer_owner.lock() = Some(pid);
                }
                return true;
            }
        }
    }

    /// Blocking exclusive write acquisition with writer-fairness preference.
    pub fn write_lock(&self) -> Result<(), WaitOutcome> {
        if self.try_write() {
            return Ok(());
        }

        let _waiter_guard = WriterWaiterGuard::enter(self)?;
        loop {
            if self.try_write() {
                return Ok(());
            }

            self.write_waitq.prepare_to_wait()?;

            if self.try_write() {
                self.write_waitq.cancel_wait();
                return Ok(());
            }

            self.write_waitq.finish_wait();
        }
    }

    /// Acquire an exclusive write lock returning an RAII guard.
    pub fn write(&self) -> Result<KRwSemWriteGuard<'_>, WaitOutcome> {
        self.write_lock()?;
        Ok(KRwSemWriteGuard {
            sem: self,
            _not_send: core::marker::PhantomData,
        })
    }

    /// Release an exclusive write lock.
    ///
    /// Ownership is enforced in release builds (mirroring `KMutex::unlock`).
    pub fn write_unlock(&self) {
        let mut owner = self.writer_owner.lock();
        if owner.is_some() && *owner != process::current_pid() {
            panic!("KRwSem::write_unlock() called by non-owner");
        }
        *owner = None;
        drop(owner);

        let prev = self
            .state
            .fetch_and(!RWSEM_WRITER_ACTIVE, Ordering::Release);
        assert!(
            (prev & RWSEM_WRITER_ACTIVE) != 0,
            "KRwSem::write_unlock() without active writer"
        );
        if (prev >> RWSEM_WRITER_WAITERS_SHIFT) > 0 {
            self.write_waitq.wake_one();
        } else {
            self.read_waitq.wake_all();
        }
    }

    /// Atomically downgrade an active exclusive write lock to a shared read lock.
    pub fn downgrade_write(&self) {
        let mut owner = self.writer_owner.lock();
        if owner.is_some() && *owner != process::current_pid() {
            panic!("KRwSem::downgrade_write() called by non-owner");
        }
        *owner = None;
        drop(owner);

        let prev = loop {
            let cur = self.state.load(Ordering::Acquire);
            assert!(
                (cur & RWSEM_WRITER_ACTIVE) != 0,
                "KRwSem::downgrade_write() without active writer"
            );
            assert_eq!(
                cur & RWSEM_READER_MASK,
                0,
                "KRwSem::downgrade_write() observed active readers"
            );
            let next = (cur & !RWSEM_WRITER_ACTIVE) + 1;
            if self
                .state
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                break cur;
            }
        };

        if (prev >> RWSEM_WRITER_WAITERS_SHIFT) == 0 {
            self.read_waitq.wake_all();
        }
    }

    /// Number of currently active readers.
    #[inline]
    pub fn reader_count(&self) -> u32 {
        (self.state.load(Ordering::Relaxed) & RWSEM_READER_MASK) as u32
    }

    /// True if an exclusive writer currently holds the lock.
    #[inline]
    pub fn is_write_locked(&self) -> bool {
        (self.state.load(Ordering::Relaxed) & RWSEM_WRITER_ACTIVE) != 0
    }

    /// Number of writers currently waiting for exclusive access.
    #[inline]
    pub fn waiting_writers(&self) -> u32 {
        (self.state.load(Ordering::Relaxed) >> RWSEM_WRITER_WAITERS_SHIFT) as u32
    }
}

impl Default for KRwSem {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod wait_queue_tests {
    use super::*;

    #[test]
    fn futex_parity_wait_queue_close_between_preparation_and_arm_retires_backing() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        extern crate std;
        let [pid] = process::reserve_test_pids();
        let pcb = process::Process::try_new_pcb(
            pid,
            0,
            process::ProcessNameSnapshot::from_parts("wait-close", ""),
            120,
        )
        .unwrap();
        pcb.lock().state = ProcessState::Running;
        process::insert_process_for_test(pid, pcb.clone());
        let before = mm::heap_class_snapshot(HeapClass::Scheduler);
        let queue = WaitQueue::try_new_with_capacity(HeapClass::Scheduler, 1).unwrap();

        // Hold the publication lock until the waiter passes its first close
        // check. With resident capacity it goes straight to this lock.
        let closed = std::thread::scope(|scope| {
            let guard = queue.waiters.lock();
            let waiter = scope.spawn(|| {
                let previous = process::current_pid();
                process::set_current_pid(Some(pid));
                let result = queue.try_prepare_inner(None, || Err(()), false, false);
                process::set_current_pid(previous);
                matches!(
                    result,
                    Ok(Some(Ok(PrepareWait::Immediate(WaitOutcome::Closed))))
                )
            });
            while queue.wait_generation.load(Ordering::Acquire) == 0 && !waiter.is_finished() {
                std::thread::yield_now();
            }
            // Split close's store and wake_all around the guard. Even if
            // wake_all wins the lock first, the waiter must never arm.
            queue.closed.store(true, Ordering::Release);
            drop(guard);
            queue.wake_all();
            waiter.join().unwrap()
        });
        process::remove_process_for_test(pid, &pcb);
        assert!(closed);
        assert_eq!(queue.queued_len_for_test(), 0);
        assert_eq!(queue.waiters_capacity_for_test(), 0);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Scheduler), before);
    }

    #[test]
    fn futex_parity_wait_queue_distinct_pid_probes_and_fifo() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::Scheduler);
        let queue = WaitQueue::new(HeapClass::Scheduler);
        queue.enable_virtual_waiters_for_test();

        // A permutation of 512 PIDs, including PID_MAX. Count actual entries
        // visited with and without the negative membership check.
        let pids = (0..512).map(|i| process::PID_MAX - (i * 211 % 512));
        let mut linear_probes = 0;
        let mut indexed_probes = 0;
        for pid in pids.clone() {
            let mut capacity = queue.prepare_queue_capacity_for_pid(Some(pid)).unwrap();
            let mut entries = queue.waiters.lock();
            assert!(!entries.iter().any(|entry| {
                linear_probes += 1;
                entry.pid == pid
            }));
            let position =
                WaitQueueEntry::position(entries.iter().inspect(|_| indexed_probes += 1), pid);
            assert_eq!(position, None);
            assert!(WaitQueue::ensure_queue_capacity_locked(
                &mut entries,
                &mut capacity
            ));
            queue.publish_waiter_locked(&mut entries, position, pid, 1);
        }
        assert_eq!(linear_probes, 130_816);
        assert_eq!(indexed_probes, 0);
        assert_eq!(queue.queued_len_for_test(), 512);

        // A full FIFO can renew an existing registration without growing.
        let duplicate = process::PID_MAX - 211;
        let capacity = queue
            .prepare_queue_capacity_for_pid(Some(duplicate))
            .unwrap();
        assert!(capacity.prepared.is_none());
        queue.push_virtual_waiter_for_test(duplicate);
        assert_eq!(queue.queued_len_for_test(), 512);
        assert_eq!(queue.wake_one(), Some(process::PID_MAX));
        queue.push_virtual_waiter_for_test(process::PID_MAX);
        queue.close();
        assert!(queue.is_closed());
        assert!(queue.is_empty());
        let mut expected: alloc::vec::Vec<_> = pids.collect();
        expected.push(process::PID_MAX);
        assert_eq!(queue.take_virtual_woken_pids_for_test(), expected);
        queue.reclaim_empty_waiter_capacity();
        assert_eq!(mm::heap_class_snapshot(HeapClass::Scheduler), before);
    }

    #[test]
    fn futex_parity_wait_queue_rechecks_after_prepare_and_cross_queue_cleanup() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let queue = WaitQueue::new(HeapClass::Scheduler);
        queue.enable_virtual_waiters_for_test();
        let pid = 30_001;
        let slot = &QUEUED_PID_REFS[pid];
        assert_eq!(slot.load(Ordering::Relaxed), 0);
        let stale = queue.prepare_queue_capacity_for_pid(Some(pid)).unwrap();
        {
            let other = WaitQueue::new(HeapClass::Scheduler);
            other.push_virtual_waiter_for_test(pid);
            queue.push_virtual_waiter_for_test(30_002);
            queue.push_virtual_waiter_for_test(pid);
            assert_eq!(slot.load(Ordering::Relaxed), 2);
        }
        assert_eq!(slot.load(Ordering::Relaxed), 1);

        // The queue changed after detached preparation. The locked search
        // must renew the generation in place, even after a different queue
        // dropped its entry for the same PID.
        {
            let mut entries = queue.waiters.lock();
            let position = WaitQueueEntry::position(entries.iter(), stale.pid.unwrap());
            assert_eq!(position, Some(1));
            queue.publish_waiter_locked(&mut entries, position, pid, 9);
            assert_eq!(entries[1].generation, 9);
        }
        drop(stale);
        assert_eq!(slot.load(Ordering::Relaxed), 1);
        queue.cleanup_for_pid(pid);
        assert_eq!(slot.load(Ordering::Relaxed), 0);
        queue.push_virtual_waiter_for_test(pid);
        assert_eq!(queue.wake_all(), 2);
        assert_eq!(queue.take_virtual_woken_pids_for_test(), [30_002, pid]);
        assert_eq!(slot.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
mod rwsem_tests {
    use super::*;

    #[test]
    fn rwsem_multiple_readers_exclude_writer() {
        let sem = KRwSem::new();
        assert!(sem.try_read());
        assert!(sem.try_read());
        assert_eq!(sem.reader_count(), 2);
        assert!(!sem.is_write_locked());
        assert!(!sem.try_write());

        sem.read_unlock();
        assert_eq!(sem.reader_count(), 1);
        assert!(!sem.try_write());

        sem.read_unlock();
        assert_eq!(sem.reader_count(), 0);
        assert!(sem.try_write());
        assert!(sem.is_write_locked());
        assert!(!sem.try_read());
        assert!(!sem.try_write());

        sem.write_unlock();
        assert!(!sem.is_write_locked());
    }

    #[test]
    fn rwsem_writer_preference_and_waiter_guard_drop() {
        let sem = KRwSem::new();
        assert!(sem.try_read());
        {
            let _wg = WriterWaiterGuard::enter(&sem).expect("enter waiter guard");
            assert_eq!(sem.waiting_writers(), 1);
            // New readers must yield while a writer is waiting.
            assert!(!sem.try_read());
        }
        // Guard drop restored waiting_writers to 0 so readers can acquire again.
        assert_eq!(sem.waiting_writers(), 0);
        assert!(sem.try_read());
        assert_eq!(sem.reader_count(), 2);
        sem.read_unlock();
        sem.read_unlock();
    }

    #[test]
    fn rwsem_downgrade_write_to_read_and_guards() {
        let sem = KRwSem::new();
        let wguard = sem.write().expect("acquire write");
        assert!(sem.is_write_locked());
        assert_eq!(sem.reader_count(), 0);

        let rguard = wguard.downgrade();
        assert!(!sem.is_write_locked());
        assert_eq!(sem.reader_count(), 1);
        // Another reader may now enter concurrently.
        assert!(sem.try_read());
        assert_eq!(sem.reader_count(), 2);
        sem.read_unlock();
        drop(rguard);
        assert_eq!(sem.reader_count(), 0);
        assert!(sem.try_write());
        sem.write_unlock();
    }

    #[test]
    fn futex_parity_timed_waiter_drain_self_test_suite() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        run_wq_timeout_drain_self_test();
    }

    #[test]
    fn futex_parity_timed_waiter_short_deadline_expires_immediately_behind_2000_long_waits() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let mut heap = TimedWaiterHeap::new_local();
        heap.entries
            .try_reserve_exact(2001)
            .expect("reserve 2001 timed waiters");
        for i in 0..2000usize {
            heap.upsert_reserved(TimedWaiter {
                pid: 100 + i,
                deadline_tick: 50_000 + (i as u64),
                seq: 10_000 + (i as u64),
                generation: 1,
            })
            .expect("insert long waiter");
        }
        // Short 5 ms waiter inserted AFTER 2,000 long timeouts.
        heap.upsert_reserved(TimedWaiter {
            pid: 9999,
            deadline_tick: 105,
            seq: 99_999,
            generation: 7,
        })
        .expect("insert short waiter");

        let waits = Mutex::new(heap);
        let cursor = AtomicUsize::new(0);
        let earliest = AtomicU64::new(105);

        let mut woken_pid = None;
        let mut woken_count = 0usize;
        drain_expired_timeouts_with_hint(&waits, &cursor, Some(&earliest), 105, false, |w| {
            woken_pid = Some(w.pid);
            woken_count += 1;
            true
        });

        assert_eq!(woken_count, 1);
        assert_eq!(woken_pid, Some(9999));
        assert_eq!(waits.lock().len(), 2000);
        assert_eq!(earliest.load(Ordering::Acquire), 50_000);

        // Contended rotation past MAX_EXAMINED_PER_TICK (64): 80 due entries
        // where the earliest 64 stay contended must still reach and wake the
        // 65th..80th entries without starving.
        let mut big_heap = TimedWaiterHeap::new_local();
        big_heap
            .entries
            .try_reserve_exact(80)
            .expect("reserve 80 entries");
        for i in 0..80usize {
            big_heap
                .upsert_reserved(TimedWaiter {
                    pid: 100 + i,
                    deadline_tick: 10 + (i as u64),
                    seq: (i + 1) as u64,
                    generation: 1,
                })
                .expect("insert due waiter");
        }
        let big_waits = Mutex::new(big_heap);
        let big_cursor = AtomicUsize::new(0);
        let mut woke_late = 0usize;
        for _ in 0..12 {
            drain_expired_timeouts_with_hint(&big_waits, &big_cursor, None, 1000, false, |w| {
                if w.pid >= 164 {
                    woke_late += 1;
                    true
                } else {
                    false
                }
            });
        }
        assert_eq!(
            woke_late, 16,
            "65th..80th expired waiters must wake even while earliest 64 remain contended"
        );
        assert_eq!(big_waits.lock().len(), 64);

        // `try_lock_only` must never spin/block in Phase 3 when the shard heap
        // lock is held concurrently.
        let mut try_heap = TimedWaiterHeap::new_local();
        try_heap.entries.try_reserve_exact(1).expect("reserve 1");
        try_heap
            .upsert_reserved(TimedWaiter {
                pid: 42,
                deadline_tick: 1,
                seq: 1,
                generation: 1,
            })
            .expect("insert 1");
        let try_waits = Mutex::new(try_heap);
        let try_cursor = AtomicUsize::new(0);
        let mut held_guard = None;
        let emptied =
            drain_expired_timeouts_with_hint(&try_waits, &try_cursor, None, 10, true, |_| {
                held_guard = Some(try_waits.lock());
                true
            });
        assert!(!emptied);
        drop(held_guard);
        assert_eq!(try_waits.lock().len(), 1);

        // Shard drain claim prevents concurrent owner + CPU-0 backstop races,
        // and `last_drained_tick` enforces at-most-once draining per global tick.
        let draining = AtomicBool::new(false);
        let first = ShardDrainGuard::try_claim(&draining);
        assert!(first.is_some());
        assert!(ShardDrainGuard::try_claim(&draining).is_none());
        drop(first);
        assert!(ShardDrainGuard::try_claim(&draining).is_some());

        // Mixed contention (`[1..63, 66, 64, 65, 67]` with re-arming of 66) must
        // NOT starve rank 65, and cancelling the contended root must immediately
        // reset a stale linear cursor to wake a newly due root on the next tick.
        let mut mix_heap = TimedWaiterHeap::new_local();
        mix_heap.entries.try_reserve_exact(80).expect("reserve 80");
        for r in 1..=63usize {
            mix_heap
                .upsert_reserved(TimedWaiter {
                    pid: r,
                    deadline_tick: r as u64,
                    seq: r as u64,
                    generation: 1,
                })
                .unwrap();
        }
        for &(pid, d) in &[(66usize, 66u64), (64, 64), (65, 65), (67, 67)] {
            mix_heap
                .upsert_reserved(TimedWaiter {
                    pid,
                    deadline_tick: d,
                    seq: pid as u64,
                    generation: 1,
                })
                .unwrap();
        }
        let mix_waits = Mutex::new(mix_heap);
        let mix_cursor = AtomicUsize::new(0);
        let mix_root = AtomicU64::new(0);
        let mix_tick = AtomicU64::new(u64::MAX);
        let mut woke_65 = false;
        let mut next_seq = 1000u64;
        for tick in 100..120u64 {
            let mut rearm_66 = false;
            drain_expired_timeouts_full(
                &mix_waits,
                &mix_cursor,
                None,
                Some(&mix_root),
                Some(&mix_tick),
                tick,
                false,
                |w| {
                    if w.pid == 65 {
                        woke_65 = true;
                        true
                    } else if w.pid == 66 {
                        rearm_66 = true;
                        true
                    } else {
                        false
                    }
                },
            );
            // Same-tick duplicate drain (CPU 0 backstop) must be a no-op.
            let mut dup_called = false;
            drain_expired_timeouts_full(
                &mix_waits,
                &mix_cursor,
                None,
                Some(&mix_root),
                Some(&mix_tick),
                tick,
                true,
                |_| {
                    dup_called = true;
                    true
                },
            );
            assert!(!dup_called, "same-tick second drain must be skipped");
            if rearm_66 {
                next_seq += 1;
                mix_waits
                    .lock()
                    .upsert_reserved(TimedWaiter {
                        pid: 66,
                        deadline_tick: 68,
                        seq: next_seq,
                        generation: 1,
                    })
                    .unwrap();
            }
            if woke_65 {
                break;
            }
        }
        assert!(woke_65, "rank 65 must wake under mixed contention");

        // Stale linear cursor resets immediately when the contended root changes.
        mix_cursor.store(MAX_EXAMINED_PER_TICK + 16, Ordering::Relaxed);
        mix_root.store(1, Ordering::Relaxed);
        mix_waits.lock().remove_exact(1, 1);
        let mut woke_root = false;
        drain_expired_timeouts_full(
            &mix_waits,
            &mix_cursor,
            None,
            Some(&mix_root),
            Some(&mix_tick),
            200,
            false,
            |w| {
                if w.pid == 2 {
                    woke_root = true;
                }
                true
            },
        );
        assert!(
            woke_root,
            "new uncontended root must wake immediately after contended root cancellation"
        );

        // An out-of-order delayed drain for an older tick (199 after 200) must
        // be skipped without overwriting `last_drained_tick`, so a repeat drain
        // at tick 200 is still deduplicated.
        let mut stale_called = false;
        drain_expired_timeouts_full(
            &mix_waits,
            &mix_cursor,
            None,
            Some(&mix_root),
            Some(&mix_tick),
            199,
            false,
            |_| {
                stale_called = true;
                true
            },
        );
        drain_expired_timeouts_full(
            &mix_waits,
            &mix_cursor,
            None,
            Some(&mix_root),
            Some(&mix_tick),
            200,
            false,
            |_| {
                stale_called = true;
                true
            },
        );
        assert!(
            !stale_called,
            "older or repeated ticks must never regress last_drained_tick or drain twice"
        );
    }

    #[test]
    fn futex_parity_timed_waiter_indexed_upsert_replace_and_cancel_preserve_heap_order() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Pick 4 PIDs that all map to shard 3 to test indexed min-heap ops.
        let pids = [3usize, 19, 35, 51];
        let shard_idx = timed_waiter_shard_index(pids[0]);
        for &p in &pids {
            assert_eq!(timed_waiter_shard_index(p), shard_idx);
        }
        let shard = &TIMED_WAITERS[shard_idx];
        {
            let mut heap = shard.heap.lock();
            heap.entries
                .try_reserve_exact(8)
                .expect("reserve shard heap");
            heap.upsert_reserved(TimedWaiter {
                pid: pids[0],
                deadline_tick: 500,
                seq: 10,
                generation: 1,
            })
            .expect("insert 500");
            heap.upsert_reserved(TimedWaiter {
                pid: pids[1],
                deadline_tick: 200,
                seq: 11,
                generation: 1,
            })
            .expect("insert 200");
            heap.upsert_reserved(TimedWaiter {
                pid: pids[2],
                deadline_tick: 800,
                seq: 12,
                generation: 1,
            })
            .expect("insert 800");
            heap.upsert_reserved(TimedWaiter {
                pid: pids[3],
                deadline_tick: 300,
                seq: 13,
                generation: 1,
            })
            .expect("insert 300");
            assert_eq!(heap.earliest_deadline(), 200);
            for &p in &pids {
                assert!(heap.contains_pid(p));
            }
            // Replace pids[2] (800 -> 150) in place: becomes the new min root.
            heap.upsert_reserved(TimedWaiter {
                pid: pids[2],
                deadline_tick: 150,
                seq: 14,
                generation: 2,
            })
            .expect("replace 150");
            assert_eq!(heap.len(), 4);
            assert_eq!(heap.earliest_deadline(), 150);
            shard
                .earliest_deadline
                .store(heap.earliest_deadline(), Ordering::Release);
        }

        // Stale seq cancel must be a no-op; exact seq cancel removes 150 -> root becomes 200.
        cancel_timed_wait_exact(pids[2], 12);
        assert_eq!(shard.earliest_deadline.load(Ordering::Acquire), 150);
        cancel_timed_wait_exact(pids[2], 14);
        assert_eq!(shard.earliest_deadline.load(Ordering::Acquire), 200);
        assert_eq!(
            TIMED_WAITER_SLOTS[pids[2]].load(Ordering::Relaxed),
            TIMED_WAITER_SLOT_ABSENT
        );

        // Cancel remaining entries and verify clean empty state + backing reclaim.
        cancel_timed_wait_exact(pids[1], 11);
        assert_eq!(shard.earliest_deadline.load(Ordering::Acquire), 300);
        cancel_timed_wait_exact(pids[3], 13);
        assert_eq!(shard.earliest_deadline.load(Ordering::Acquire), 500);
        cancel_timed_wait_exact(pids[0], 10);
        assert_eq!(shard.earliest_deadline.load(Ordering::Acquire), u64::MAX);
        for &p in &pids {
            assert_eq!(
                TIMED_WAITER_SLOTS[p].load(Ordering::Relaxed),
                TIMED_WAITER_SLOT_ABSENT
            );
        }
        let retired = shard.heap.lock().take_empty_capacity();
        drop(retired);
    }

    #[test]
    fn waitq_close_serializes_with_lock_open_waiters_and_wakes_under_lock() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let queue = WaitQueue::new(HeapClass::Pipe);
        queue.enable_virtual_waiters_for_test();
        queue.push_virtual_waiter_for_test(42);
        assert!(queue.has_waiters());
        assert!(queue.has_waiters_or_arming());
        assert!(!queue.is_closed());

        // `close()` must mark `closed == true` and drain+wake all queued waiters
        // atomically under `self.waiters.lock()` so a concurrent waiter entering
        // `lock_open_waiters()` cannot observe `closed == false` after `wake_all`.
        queue.close();
        assert!(queue.is_closed());
        let mut cap = queue.prepare_queue_capacity_for_pid(Some(43)).unwrap();
        assert!(queue.lock_open_waiters(&mut cap).is_err());
        assert!(!queue.has_waiters());
        assert!(!queue.has_waiters_or_arming());
        assert_eq!(queue.take_virtual_woken_pids_for_test(), alloc::vec![42]);
    }
}
