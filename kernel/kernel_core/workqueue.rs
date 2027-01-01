//! Concurrency-Managed Kernel Workqueues (`workqueue`)
//!
//! Provides Linux-style deferred work execution built on [`crate::kthread`] and
//! heap-admitted bounded queues (`mm::AdmittedDeque` / `mm::AdmittedVec`):
//! - Dedicated or global system workqueues (`system_wq`, `system_highpri_wq`,
//!   `system_unbound_wq`) backed by kernel worker threads (lazily spawned in
//!   task context on first submission through ANY global handle with fail-closed
//!   startup propagation so callbacks never execute under `SoftProgressGuard`).
//! - Immediate work (`queue_work`) and timer-driven delayed work
//!   (`queue_delayed_work`), stored in an O(log N) binary min-heap
//!   (`DelayedMinHeap`) with a lock-free timer hook ([`workqueue_timer_tick`])
//!   arming soft-progress promotion ([`poll_all_delayed_work`]) and `fetch_min`
//!   deadline merging.
//! - Zero-allocation dispatch bookkeeping: running slots and active flush
//!   barriers live in fixed inline arrays so `WQ_MEM_RECLAIM` callbacks and
//!   active `flush()` barriers never allocate at dispatch time.
//! - Synchronous cancellation (`cancel_work_sync`) and sequence+deadline-bounded
//!   flush barriers (`flush`) carried directly into worker dispatch so barrier-
//!   eligible work takes precedence across both `pending` and `delayed` without
//!   deadlocking behind future timers or post-barrier callbacks.
//! - Workqueue-owned [`net::WaitQueue`] for worker, `flush`, `cancel_work_sync`,
//!   and `drain_and_destroy` waits, keeping idle workers asleep even if the
//!   shared userspace `poll`/`select` wait pool is full.
//!
//! # Lock Ordering
//!
//! - `Workqueue::inner` is a **strict leaf spinlock**: it is NEVER held while
//!   executing a work callback, waking `wait_q`/`notify_wait_key`,
//!   waking/spawning/stopping kthreads, or waiting in `flush()` / `cancel_work_sync()`.
//! - `DELAYED_WQ_REGISTRY` and `WORKER_PASS_TABLE` are **strict leaf spinlocks**.

#[cfg(feature = "host_harness")]
extern crate std;

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, Once};

use crate::kthread::{
    drain_detached_kthread_zombies, effective_kthread_nice, has_pending_detached_zombies,
    kthread_create_with_options, kthread_run, kthread_should_stop, kthread_stop,
    kthread_wake_by_pid, KthreadError, KthreadHandle, KTHREAD_DEFAULT_PRIORITY,
    KTHREAD_HIGHPRI_PRIORITY,
};
use crate::process::{current_pid, get_process, ProcessArc, ProcessId};
use crate::time;
use crate::wait_key::{notify_wait_key, WaitKey};

/// Maximum number of worker kthreads per workqueue.
pub const WQ_MAX_WORKERS: usize = 16;

/// Fixed inline capacity for simultaneously active work items (zero heap alloc at dispatch).
const MAX_RUNNING_SLOTS: usize = WQ_MAX_WORKERS + 1;

/// Bounded backoff interval (ms) when a full `pending` queue prevents soft-progress
/// timer promotion, avoiding syscall fast-path churn until capacity frees up.
const DELAYED_BACKPRESSURE_BACKOFF_MS: u64 = 50;

/// Default maximum pending immediate work items per workqueue.
pub const WQ_DEFAULT_MAX_PENDING: usize = 1024;

/// Default maximum pending delayed work items per workqueue.
pub const WQ_DEFAULT_MAX_DELAYED: usize = 512;

/// Maximum workqueues tracked for timer-driven delayed work polling.
pub const MAX_DELAYED_WORKQUEUES: usize = 32;

/// Work callback function pointer (zero heap allocation per item).
pub type WorkFn = fn(usize);

/// Unique identifier for a queued work item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkId(pub u64);

/// Configuration flags mirroring Linux `WQ_*` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkqueueFlags(u32);

impl WorkqueueFlags {
    pub const EMPTY: Self = Self(0);
    /// Workers are not pinned to a single CPU.
    pub const UNBOUND: Self = Self(1 << 0);
    /// Workers run at elevated kernel priority (EEVDF nice -10).
    pub const HIGHPRI: Self = Self(1 << 1);
    /// Work items may consume substantial CPU time.
    pub const CPU_INTENSIVE: Self = Self(1 << 2);
    /// Workqueue participates in memory reclaim and reserves dispatch headroom.
    pub const MEM_RECLAIM: Self = Self(1 << 3);
    /// Strictly serialize execution (`max_active == 1`, FIFO order).
    pub const ORDERED: Self = Self(1 << 4);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Construction parameters for a [`Workqueue`].
#[derive(Debug, Clone, Copy)]
pub struct WorkqueueConfig {
    pub name: &'static str,
    pub flags: WorkqueueFlags,
    pub max_workers: usize,
    pub max_pending: usize,
    pub max_delayed: usize,
    pub pinned_cpu: Option<usize>,
}

impl WorkqueueConfig {
    pub const fn unbound(name: &'static str, max_workers: usize) -> Self {
        Self {
            name,
            flags: WorkqueueFlags::UNBOUND,
            max_workers,
            max_pending: WQ_DEFAULT_MAX_PENDING,
            max_delayed: WQ_DEFAULT_MAX_DELAYED,
            pinned_cpu: None,
        }
    }

    pub const fn ordered(name: &'static str) -> Self {
        Self {
            name,
            flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::ORDERED),
            max_workers: 1,
            max_pending: WQ_DEFAULT_MAX_PENDING,
            max_delayed: WQ_DEFAULT_MAX_DELAYED,
            pinned_cpu: None,
        }
    }

    pub fn validate(&self) -> Result<(), WorkqueueError> {
        if self.name.is_empty()
            || self.max_workers == 0
            || self.max_workers > WQ_MAX_WORKERS
            || self.max_pending == 0
            || self.max_pending > 16_384
            || self.max_delayed > 16_384
        {
            return Err(WorkqueueError::InvalidConfig);
        }
        if self.flags.contains(WorkqueueFlags::ORDERED) && self.max_workers != 1 {
            return Err(WorkqueueError::InvalidConfig);
        }
        if let Some(cpu) = self.pinned_cpu {
            if cpu >= cpu_local::max_cpus().min(64) {
                return Err(WorkqueueError::InvalidConfig);
            }
        }
        Ok(())
    }
}

/// Errors returned by workqueue operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkqueueError {
    InvalidConfig,
    QueueFull,
    Draining,
    OutOfMemory,
    NotInitialized,
    KthreadFailed(KthreadError),
}

/// Point-in-time telemetry snapshot of a [`Workqueue`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkqueueStats {
    pub pending: usize,
    pub delayed: usize,
    pub running: usize,
    pub workers: usize,
    pub submitted: u64,
    pub completed: u64,
    pub canceled: u64,
    pub draining: bool,
}

#[derive(Clone, Copy)]
struct PendingWork {
    id: WorkId,
    seq: u64,
    /// `0` for immediate work; original `deadline_ms` for promoted delayed work
    /// so `flush_at(cutoff_ms)` preserves barrier membership even if a future
    /// timer expires and promotes concurrently on another CPU.
    eligible_at_ms: u64,
    func: WorkFn,
    arg: usize,
}

#[derive(Clone, Copy)]
struct DelayedWork {
    id: WorkId,
    seq: u64,
    deadline_ms: u64,
    func: WorkFn,
    arg: usize,
}

/// A task keeps its PID across migration. Before the scheduler starts, inline
/// dispatch has no PID and cannot migrate. Hosted threads all share simulated
/// CPU 0 (and its PID), so only the host thread identifies a callback there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkRunner {
    Pid(ProcessId),
    BootCpu(usize),
    #[cfg(feature = "host_harness")]
    Hosted(std::thread::ThreadId),
}

impl WorkRunner {
    fn current() -> Self {
        #[cfg(feature = "host_harness")]
        {
            Self::Hosted(std::thread::current().id())
        }
        #[cfg(not(feature = "host_harness"))]
        {
            let cpu = cpu_local::current_cpu_id();
            crate::process::current_pid_on_cpu(cpu).map_or(Self::BootCpu(cpu), Self::Pid)
        }
    }
}

#[derive(Clone, Copy)]
struct RunningWork {
    id: WorkId,
    seq: u64,
    eligible_at_ms: u64,
    runner: WorkRunner,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FlushBarrier {
    seq: u64,
    cutoff_ms: u64,
}

/// Heap-admitted binary min-heap of [`DelayedWork`] ordered by `(deadline_ms, seq)`.
///
/// Gives O(1) earliest-deadline peek and O(log N) insertion, timer pop, and
/// arbitrary-index removal without linear suffix shifts.
struct DelayedMinHeap {
    items: AdmittedVec<DelayedWork>,
}

impl DelayedMinHeap {
    fn new() -> Self {
        Self {
            items: AdmittedVec::new(HeapClass::Scheduler),
        }
    }

    #[inline]
    fn key(item: &DelayedWork) -> (u64, u64) {
        (item.deadline_ms, item.seq)
    }

    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.items.clear();
    }

    #[inline]
    fn peek(&self) -> Option<&DelayedWork> {
        self.items.get(0)
    }

    #[inline]
    fn iter(&self) -> core::slice::Iter<'_, DelayedWork> {
        self.items.iter()
    }

    fn try_push(&mut self, item: DelayedWork) -> Result<(), WorkqueueError> {
        self.items
            .try_push(item)
            .map_err(|_| WorkqueueError::OutOfMemory)?;
        let idx = self.items.len() - 1;
        self.sift_up(idx);
        Ok(())
    }

    fn pop_min(&mut self) -> Option<DelayedWork> {
        self.remove_at(0)
    }

    fn remove_at(&mut self, idx: usize) -> Option<DelayedWork> {
        let len = self.items.len();
        if idx >= len {
            return None;
        }
        let last = len - 1;
        if idx != last {
            self.items.as_mut_slice().swap(idx, last);
        }
        let removed = self.items.pop();
        if idx < self.items.len() && !self.sift_up(idx) {
            self.sift_down(idx);
        }
        removed
    }

    fn sift_up(&mut self, mut idx: usize) -> bool {
        let slice = self.items.as_mut_slice();
        let mut moved = false;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if Self::key(&slice[idx]) < Self::key(&slice[parent]) {
                slice.swap(idx, parent);
                idx = parent;
                moved = true;
            } else {
                break;
            }
        }
        moved
    }

    fn sift_down(&mut self, mut idx: usize) {
        let slice = self.items.as_mut_slice();
        let len = slice.len();
        loop {
            let left = idx * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut smallest = idx;
            if Self::key(&slice[left]) < Self::key(&slice[smallest]) {
                smallest = left;
            }
            if right < len && Self::key(&slice[right]) < Self::key(&slice[smallest]) {
                smallest = right;
            }
            if smallest != idx {
                slice.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
}

struct BarrierNode {
    barrier: FlushBarrier,
    owner_pid: Option<ProcessId>,
    prev: *mut BarrierNode,
    next: *mut BarrierNode,
    linked: bool,
}

impl BarrierNode {
    const fn new(barrier: FlushBarrier, owner_pid: Option<ProcessId>) -> Self {
        Self {
            barrier,
            owner_pid,
            prev: core::ptr::null_mut(),
            next: core::ptr::null_mut(),
            linked: false,
        }
    }
}

/// Sorted intrusive doubly-linked list of active `flush()` barriers owned by
/// `WorkqueueInner` (protected by `Workqueue::inner` mutex).
///
/// Nodes are stack-pinned in `flush_inner` and unlinked deterministically either
/// by `FlushBarrierGuard::drop` on normal/unwind return OR by
/// [`on_task_terminate_proc`] before the exiting task
/// abandons its stack, preserving every distinct barrier under arbitrary
/// concurrency and total heap OOM with zero heap allocation.
struct ActiveBarrierList {
    head: *mut BarrierNode,
    tail: *mut BarrierNode,
    count: usize,
}

// SAFETY: All accesses to `ActiveBarrierList` and its linked `BarrierNode`s
// occur strictly under `Workqueue::inner: Mutex<WorkqueueInner>`, and every
// node is unlinked under that same mutex before its owning stack frame exits
// or is abandoned via `kthread_exit()`.
unsafe impl Send for ActiveBarrierList {}

impl ActiveBarrierList {
    const fn new() -> Self {
        Self {
            head: core::ptr::null_mut(),
            tail: core::ptr::null_mut(),
            count: 0,
        }
    }

    /// Insert `node` in ascending `(seq, cutoff_ms)` order (O(1) tail append
    /// in the common monotonic case).
    ///
    /// # Safety
    /// `node` must remain pinned at a stable address and not be dropped or
    /// reclaimed until `unlink(node)` or `unlink_by_owner(pid)` runs under the
    /// same `Workqueue::inner` lock.
    unsafe fn insert(&mut self, node: *mut BarrierNode) {
        let key = {
            let n = &mut *node;
            debug_assert!(!n.linked);
            n.prev = core::ptr::null_mut();
            n.next = core::ptr::null_mut();
            n.linked = true;
            (n.barrier.seq, n.barrier.cutoff_ms)
        };

        let mut cur = self.tail;
        while !cur.is_null() {
            let cur_b = (*cur).barrier;
            if (cur_b.seq, cur_b.cutoff_ms) <= key {
                break;
            }
            cur = (*cur).prev;
        }

        if cur.is_null() {
            (*node).next = self.head;
            if !self.head.is_null() {
                (*self.head).prev = node;
            } else {
                self.tail = node;
            }
            self.head = node;
        } else {
            let after = (*cur).next;
            (*node).prev = cur;
            (*node).next = after;
            (*cur).next = node;
            if !after.is_null() {
                (*after).prev = node;
            } else {
                self.tail = node;
            }
        }
        self.count += 1;
    }

    /// Unlink `node` in O(1).
    ///
    /// # Safety
    /// `node` must be a valid pointer previously inserted into this list (or unlinked).
    unsafe fn unlink(&mut self, node: *mut BarrierNode) {
        if !(*node).linked {
            return;
        }
        let prev = (*node).prev;
        let next = (*node).next;
        if !prev.is_null() {
            (*prev).next = next;
        } else {
            self.head = next;
        }
        if !next.is_null() {
            (*next).prev = prev;
        } else {
            self.tail = prev;
        }
        (*node).prev = core::ptr::null_mut();
        (*node).next = core::ptr::null_mut();
        (*node).linked = false;
        self.count = self.count.saturating_sub(1);
    }

    /// Unlink every barrier owned by `pid` (called from `kthread_exit()` before
    /// the kthread abandons its kernel stack). Returns the count unlinked.
    fn unlink_by_owner(&mut self, pid: ProcessId) -> usize {
        let mut removed = 0usize;
        let mut cur = self.head;
        while !cur.is_null() {
            // SAFETY: `Workqueue::inner` mutex is held and all linked nodes are live.
            let next = unsafe { (*cur).next };
            let matches = unsafe { (*cur).owner_pid == Some(pid) };
            if matches {
                unsafe {
                    self.unlink(cur);
                }
                removed += 1;
            }
            cur = next;
        }
        removed
    }

    #[inline]
    fn max_cutoff(&self) -> u64 {
        let mut max_cutoff = 0u64;
        let mut cur = self.head;
        while !cur.is_null() {
            // SAFETY: `Workqueue::inner` mutex is held and all linked nodes remain live.
            let cutoff = unsafe { (*cur).barrier.cutoff_ms };
            if cutoff > max_cutoff {
                max_cutoff = cutoff;
            }
            cur = unsafe { (*cur).next };
        }
        max_cutoff
    }
}

struct FlushBarrierGuard<'a> {
    core: &'a WorkqueueCore,
    node: *mut BarrierNode,
}

impl Drop for FlushBarrierGuard<'_> {
    fn drop(&mut self) {
        let unlinked = {
            let mut inner = self.core.inner.lock();
            // SAFETY: `self.node` is pinned in the caller's stack frame and
            // outlives `self` because the node local is declared before this guard.
            let was_linked = unsafe { (*self.node).linked };
            if was_linked {
                unsafe {
                    inner.active_barriers.unlink(self.node);
                }
            }
            was_linked
        };
        if unlinked {
            self.core.notify_waiters();
        }
    }
}

/// Kind of active stack-pinned workqueue state tracked on a task's [`Process::wq_frames`].
enum TaskWqFrameKind {
    /// Active stack-pinned flush barrier linked in `core.inner.active_barriers`.
    FlushBarrier(*mut BarrierNode),
    /// Active running work slot in `core.inner.running`.
    RunningWork(WorkId),
    /// Ownership of `core.destroying` during `drain_and_destroy`.
    DestroyOwner,
    /// Active backing worker kthread for `core`, pointing to its stack-owned
    /// `Option<Arc<WorkqueueCore>>` so abnormal exit releases the cloned `Arc`,
    /// detaches the dead worker handle, updates `workers_started`, and arranges
    /// an executor for already-accepted work.
    BackingWorker {
        wq_slot: *mut Option<Arc<WorkqueueCore>>,
        worker_pid: ProcessId,
    },
}

/// Stack-pinned teardown registration linked into [`Process::wq_frames`].
struct TaskWqFrame {
    core: *const WorkqueueCore,
    kind: TaskWqFrameKind,
    prev: *mut TaskWqFrame,
    next: *mut TaskWqFrame,
    linked: bool,
}

impl TaskWqFrame {
    const fn new(core: *const WorkqueueCore, kind: TaskWqFrameKind) -> Self {
        Self {
            core,
            kind,
            prev: core::ptr::null_mut(),
            next: core::ptr::null_mut(),
            linked: false,
        }
    }
}

/// Per-task doubly-linked stack of active workqueue teardown registrations.
///
/// Zero heap allocation; drained on common task termination (`terminate_process`
/// for self-exit and off-CPU kthreads, otherwise before stack reclamation) so
/// neither `kthread_exit`, fatal self-signals (`terminate_group_self_and_halt`),
/// nor `Arc::try_unwrap` on custom workqueues can ever strand a stack pointer,
/// running slot, teardown lock, or backing worker.
#[derive(Debug)]
pub(crate) struct TaskWqFrameList {
    head: *mut TaskWqFrame,
}

// SAFETY: Only accessed while holding the owning `Process` lock, and every
// node stays pinned on that task's live kernel stack until popped by its RAII
// guard or drained by `on_task_terminate*` prior to stack reclamation.
unsafe impl Send for TaskWqFrameList {}

impl TaskWqFrameList {
    pub(crate) const fn new() -> Self {
        Self {
            head: core::ptr::null_mut(),
        }
    }

    unsafe fn push(&mut self, frame: *mut TaskWqFrame) {
        let f = &mut *frame;
        debug_assert!(!f.linked);
        f.prev = core::ptr::null_mut();
        f.next = self.head;
        f.linked = true;
        if !self.head.is_null() {
            (*self.head).prev = frame;
        }
        self.head = frame;
    }

    unsafe fn unlink(&mut self, frame: *mut TaskWqFrame) {
        if !(*frame).linked {
            return;
        }
        let prev = (*frame).prev;
        let next = (*frame).next;
        if !prev.is_null() {
            (*prev).next = next;
        } else {
            self.head = next;
        }
        if !next.is_null() {
            (*next).prev = prev;
        }
        (*frame).prev = core::ptr::null_mut();
        (*frame).next = core::ptr::null_mut();
        (*frame).linked = false;
    }

    unsafe fn pop_head(&mut self) -> Option<*mut TaskWqFrame> {
        if self.head.is_null() {
            return None;
        }
        let top = self.head;
        self.unlink(top);
        Some(top)
    }
}

/// RAII guard linking a stack-pinned [`TaskWqFrame`] onto the current task's
/// [`Process::wq_frames`] and unlinking it on normal/unwind return.
///
/// Stores only the plain `ProcessId` (never a strong `ProcessArc`) so abnormal
/// exit via `kthread_exit` or fatal self-signal can never strand a PCB reference
/// on an abandoned kernel stack.
struct TaskWqFrameGuard {
    pid: Option<ProcessId>,
    frame: *mut TaskWqFrame,
}

impl TaskWqFrameGuard {
    /// Link `frame` onto the current process's teardown list (no-op in bare
    /// `host_harness` unit tests where `current_pid()` is `None`).
    unsafe fn link_current(frame: *mut TaskWqFrame) -> Self {
        let pid = current_pid();
        if let Some(p) = pid.and_then(get_process) {
            let mut proc = p.lock();
            proc.wq_frames.push(frame);
        }
        Self { pid, frame }
    }
}

impl Drop for TaskWqFrameGuard {
    fn drop(&mut self) {
        if let Some(p) = self.pid.and_then(get_process) {
            let mut proc = p.lock();
            // SAFETY: `self.frame` outlives `self` in the caller's stack frame
            // and `unlink` is idempotent if `on_task_terminate*` already popped it.
            unsafe {
                proc.wq_frames.unlink(self.frame);
            }
        }
    }
}

/// Retire a single popped [`TaskWqFrame`] in LIFO order outside the PCB lock.
unsafe fn retire_task_wq_frame(frame: *mut TaskWqFrame) {
    let core = &*(*frame).core;
    match (*frame).kind {
        TaskWqFrameKind::RunningWork(work_id) => {
            let removed = {
                let mut inner = core.inner.lock();
                inner.remove_running(work_id)
            };
            if removed {
                core.notify_waiters();
            }
        }
        TaskWqFrameKind::FlushBarrier(node_ptr) => {
            let unlinked = {
                let mut inner = core.inner.lock();
                let was_linked = (*node_ptr).linked;
                if was_linked {
                    inner.active_barriers.unlink(node_ptr);
                }
                was_linked
            };
            if unlinked {
                core.notify_waiters();
            }
        }
        TaskWqFrameKind::DestroyOwner => {
            if !core.destroyed.load(Ordering::Acquire) {
                core.destroying.store(false, Ordering::Release);
                core.notify_waiters();
            }
        }
        TaskWqFrameKind::BackingWorker {
            wq_slot,
            worker_pid,
        } => {
            let wq_arc_ref = (*wq_slot).as_ref();
            core.retire_backing_worker(worker_pid, wq_arc_ref);
            // Drop the worker's cloned `Arc<WorkqueueCore>` off its abandoned stack
            // strictly LAST, after all `core` operations above have finished.
            let dropped_arc = (*wq_slot).take();
            drop(dropped_arc);
        }
    }
}

/// Drain all active workqueue registrations belonging to `proc_arc` strictly
/// before its kernel stack can be abandoned or reclaimed.
pub(crate) fn on_task_terminate_proc(proc_arc: &ProcessArc) {
    loop {
        let frame = {
            let mut proc = proc_arc.lock();
            // SAFETY: `proc` lock held; popped frames belong to this dying task's
            // still-live stack before abandonment/reclamation.
            unsafe { proc.wq_frames.pop_head() }
        };
        let Some(frame) = frame else {
            break;
        };
        // SAFETY: Frame was popped exclusively and its stack frame is still live.
        unsafe {
            retire_task_wq_frame(frame);
        }
    }
}

struct WorkqueueInner {
    pending: AdmittedDeque<PendingWork>,
    delayed: DelayedMinHeap,
    /// Fixed inline running table so dispatch NEVER allocates heap memory
    /// (essential for `WQ_MEM_RECLAIM` forward progress under OOM).
    running: [Option<RunningWork>; MAX_RUNNING_SLOTS],
    running_count: usize,
    /// Unlimited, zero-allocation sorted list of active `flush()` barriers
    /// propagated to worker and inline dispatch.
    active_barriers: ActiveBarrierList,
    workers: AdmittedVec<KthreadHandle>,
    /// Number of currently live backing worker kthreads (synced with `workers_started`
    /// under `WorkqueueCore::inner`).
    live_workers: usize,
    /// True once `start_workers` has ever installed workers on this queue, so a
    /// subsequent submission racing with the last worker's exit establishes a
    /// durable replacement request atomically under `WorkqueueCore::inner`.
    ever_started_workers: bool,
    /// Set when `poll_delayed_work_with_next` encountered due timers blocked by a
    /// full `pending` queue so draining a pending slot immediately rearms promotion.
    delayed_backpressured: bool,
    next_seq: u64,
    completed: u64,
    canceled: u64,
    draining: bool,
}

impl WorkqueueInner {
    fn new() -> Self {
        Self {
            pending: AdmittedDeque::new(HeapClass::Scheduler),
            delayed: DelayedMinHeap::new(),
            running: [None; MAX_RUNNING_SLOTS],
            running_count: 0,
            active_barriers: ActiveBarrierList::new(),
            workers: AdmittedVec::new(HeapClass::Scheduler),
            live_workers: 0,
            ever_started_workers: false,
            delayed_backpressured: false,
            next_seq: 0,
            completed: 0,
            canceled: 0,
            draining: false,
        }
    }

    #[inline]
    fn has_queued_for_barrier(&self, max_seq: u64, cutoff_ms: u64) -> bool {
        self.pending
            .iter()
            .any(|w| w.seq <= max_seq && w.eligible_at_ms <= cutoff_ms)
            || self
                .delayed
                .iter()
                .any(|d| d.seq <= max_seq && d.deadline_ms <= cutoff_ms)
    }

    /// True if claiming one dispatch slot right now would prevent an older
    /// concurrent inline flusher from dispatching its own eligible work.
    #[inline]
    fn taking_slot_would_block_older_flusher(&self, flags: WorkqueueFlags) -> bool {
        flags.contains(WorkqueueFlags::ORDERED) || self.running_count + 1 >= MAX_RUNNING_SLOTS
    }

    /// Exact dispatchability predicate shared by dequeue and worker wait recheck.
    #[inline]
    fn can_dispatch_now(&self, flags: WorkqueueFlags) -> bool {
        if self.running_count >= MAX_RUNNING_SLOTS {
            return false;
        }
        if flags.contains(WorkqueueFlags::ORDERED) && self.running_count > 0 {
            return false;
        }
        true
    }

    #[inline]
    fn max_active_barrier_cutoff(&self) -> u64 {
        self.active_barriers.max_cutoff()
    }

    #[inline]
    fn has_dispatchable_work(&self, flags: WorkqueueFlags, now_ms: u64) -> bool {
        if !self.can_dispatch_now(flags) {
            return false;
        }
        if !self.pending.is_empty() {
            return true;
        }
        let effective_now = now_ms.max(self.max_active_barrier_cutoff());
        self.delayed
            .peek()
            .is_some_and(|d| d.deadline_ms <= effective_now)
    }

    /// Pop one item belonging to `(max_seq, cutoff_ms)` from `pending` or `delayed`.
    ///
    /// Checks `pending.front()` (O(1)) and `delayed.peek()` (O(1) + O(log N) pop)
    /// first so draining large backlogs of due timers is O(N log N) without linear
    /// suffix shifts, falling back to targeted scan only when post-barrier items
    /// sit at the head.
    fn pop_for_barrier(&mut self, max_seq: u64, cutoff_ms: u64) -> Option<PendingWork> {
        if self
            .pending
            .front()
            .is_some_and(|w| w.seq <= max_seq && w.eligible_at_ms <= cutoff_ms)
        {
            return self.pending.pop_front_retaining_capacity();
        }
        if self
            .delayed
            .peek()
            .is_some_and(|d| d.deadline_ms <= cutoff_ms && d.seq <= max_seq)
        {
            return self.delayed.pop_min().map(|d| PendingWork {
                id: d.id,
                seq: d.seq,
                eligible_at_ms: d.deadline_ms,
                func: d.func,
                arg: d.arg,
            });
        }
        if let Some(pos) = self
            .pending
            .iter()
            .position(|w| w.seq <= max_seq && w.eligible_at_ms <= cutoff_ms)
        {
            return self.pending.remove_retaining_capacity(pos);
        }
        if self
            .delayed
            .peek()
            .is_some_and(|d| d.deadline_ms <= cutoff_ms)
        {
            if let Some(dpos) = self
                .delayed
                .iter()
                .position(|d| d.seq <= max_seq && d.deadline_ms <= cutoff_ms)
            {
                return self.delayed.remove_at(dpos).map(|d| PendingWork {
                    id: d.id,
                    seq: d.seq,
                    eligible_at_ms: d.deadline_ms,
                    func: d.func,
                    arg: d.arg,
                });
            }
        }
        None
    }

    /// Pop one item for an inline `flush()` caller bounded by `(max_seq, cutoff_ms)`.
    ///
    /// Strictly prefers any older active barrier's eligible work within the
    /// caller's own sequence and cutoff bounds. If an older barrier (`b.seq < max_seq`)
    /// still has queued eligible work outside this caller's `cutoff_ms`, defers
    /// ONLY when claiming a slot would prevent that older flusher from dispatching
    /// (i.e., `ORDERED` or the last remaining dispatch slot); unordered queues with
    /// spare slots allow concurrent inline dispatch to make forward progress.
    fn pop_for_inline_barrier(
        &mut self,
        flags: WorkqueueFlags,
        max_seq: u64,
        cutoff_ms: u64,
    ) -> Option<PendingWork> {
        let mut cur = self.active_barriers.head;
        while !cur.is_null() {
            // SAFETY: `Workqueue::inner` mutex is held and all linked nodes remain live.
            let b = unsafe { (*cur).barrier };
            cur = unsafe { (*cur).next };
            if b.seq > max_seq {
                break;
            }
            let eff_seq = b.seq.min(max_seq);
            let eff_cutoff = b.cutoff_ms.min(cutoff_ms);
            if let Some(work) = self.pop_for_barrier(eff_seq, eff_cutoff) {
                return Some(work);
            }
            if b.seq < max_seq
                && self.taking_slot_would_block_older_flusher(flags)
                && self.has_queued_for_barrier(b.seq, b.cutoff_ms)
            {
                return None;
            }
        }
        self.pop_for_barrier(max_seq, cutoff_ms)
    }

    /// Pop the next ready item for a worker (or unbounded inline dispatch) at `now_ms`.
    ///
    /// Active flush barriers take strict precedence across both `pending` and
    /// `delayed` in ascending `(seq, cutoff_ms)` order so neither a future-cutoff
    /// timer nor a post-barrier immediate item can ever block a single-worker
    /// `flush()`.
    fn pop_next_for_worker(&mut self, now_ms: u64) -> Option<PendingWork> {
        let mut cur = self.active_barriers.head;
        while !cur.is_null() {
            // SAFETY: `Workqueue::inner` mutex is held and all linked nodes remain live.
            let b = unsafe { (*cur).barrier };
            cur = unsafe { (*cur).next };
            if let Some(work) = self.pop_for_barrier(b.seq, b.cutoff_ms) {
                return Some(work);
            }
        }

        if let Some(top) = self.delayed.peek() {
            if top.deadline_ms <= now_ms
                && self.pending.front().is_none_or(|front| top.seq < front.seq)
            {
                return self.delayed.pop_min().map(|d| PendingWork {
                    id: d.id,
                    seq: d.seq,
                    eligible_at_ms: d.deadline_ms,
                    func: d.func,
                    arg: d.arg,
                });
            }
        }
        self.pending.pop_front_retaining_capacity()
    }

    fn insert_running(&mut self, item: RunningWork) -> bool {
        for slot in self.running.iter_mut() {
            if slot.is_none() {
                *slot = Some(item);
                self.running_count += 1;
                return true;
            }
        }
        false
    }

    fn remove_running(&mut self, id: WorkId) -> bool {
        for slot in self.running.iter_mut() {
            if slot.is_some_and(|r| r.id == id) {
                *slot = None;
                self.running_count = self.running_count.saturating_sub(1);
                return true;
            }
        }
        false
    }

    /// True if every item with `seq <= barrier_seq` AND `eligible_at_ms <= cutoff_ms`
    /// has completed across `pending`, `running`, and `delayed`.
    ///
    /// Future timers (`deadline_ms > cutoff_ms`) remain excluded even if another
    /// CPU promotes them into `pending` or `running` mid-flush.
    fn barrier_satisfied(&self, barrier_seq: u64, cutoff_ms: u64) -> bool {
        !self
            .pending
            .iter()
            .any(|w| w.seq <= barrier_seq && w.eligible_at_ms <= cutoff_ms)
            && !self
                .running
                .iter()
                .flatten()
                .any(|w| w.seq <= barrier_seq && w.eligible_at_ms <= cutoff_ms)
            && !self
                .delayed
                .iter()
                .any(|d| d.seq <= barrier_seq && d.deadline_ms <= cutoff_ms)
    }

    /// Check every slot, including outer callbacks nested by inline dispatch.
    fn is_current_runner(&self) -> bool {
        let caller = WorkRunner::current();
        self.running.iter().flatten().any(|w| w.runner == caller)
    }

    fn is_running(&self, id: WorkId) -> bool {
        self.running.iter().flatten().any(|w| w.id == id)
    }

    #[inline]
    fn earliest_delayed_deadline(&self) -> Option<u64> {
        self.delayed.peek().map(|d| d.deadline_ms)
    }
}

/// Perform one uninterruptible wait step on a workqueue-owned [`net::WaitQueue`].
///
/// Uses [`crate::syscall::wait_queue_uninterruptible_since`] so idle workers,
/// `flush()`, `cancel_work_sync()`, and `drain_and_destroy()` callers truly
/// enter `ProcessState::Blocked` even when all 64 shared `PollWaitGuard` slots
/// are occupied OR when the caller has a pending deliverable handler signal.
#[inline]
fn wait_queue_uninterruptible_step(wait_q: &net::WaitQueue, epoch: u64, timeout_ns: u64) {
    match crate::syscall::wait_queue_uninterruptible_since(wait_q, epoch, Some(timeout_ns)) {
        net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
        _ => crate::force_reschedule(),
    }
}

/// Heap-pinned core state of a [`Workqueue`], giving timer registration,
/// worker pass slots, respawn entries, and task teardown frames a stable
/// identity even if a caller moves or unwraps/rewraps the outer `Workqueue`.
struct WorkqueueCore {
    id: u64,
    config: WorkqueueConfig,
    /// True for global system queues (`system_wq`, `system_highpri_wq`, `system_unbound_wq`)
    /// so any submission through those handles automatically guarantees live workers.
    auto_start_workers: bool,
    inner: Mutex<WorkqueueInner>,
    /// Dedicated wait queue owned by this workqueue for worker sleep, `flush`,
    /// `cancel_work_sync`, and `drain_and_destroy` waits.
    wait_q: net::WaitQueue,
    /// Lock-free deferred worker-wake latch set by `try_queue_work_nosleep`
    /// and drained in sleepable process context by `drain_deferred_workqueue_wakes`
    /// so `try_queue_work_nosleep` NEVER invokes blocking `wait_q.wake_all()`
    /// (`SOCKET_WAITERS`/`PROCESS_TABLE`/`Process` locks).
    deferred_wake_pending: AtomicBool,
    /// Conservative fast-path hint set under `inner.lock()` whenever at least
    /// one delayed work item is queued, avoiding spurious `inner.lock()`
    /// contention from global delayed-work scans on idle queues.
    has_delayed_work: AtomicBool,
    workers_started: AtomicBool,
    starting_workers: AtomicBool,
    /// Set when the last backing worker exited abnormally while work remained,
    /// prompting task-context recovery to spawn a replacement executor.
    needs_worker_respawn: AtomicBool,
    /// Monotonic generation bumped on every respawn request under `RESPAWN_QUEUE`
    /// so an older `start_workers()` completion can never clear a newer request
    /// and concurrent submitters always publish generations in strict order.
    respawn_gen: AtomicU64,
    /// Permanently set under `RESPAWN_QUEUE` during `drain_and_destroy()` so a
    /// stale submitter/worker can never republish a torn-down queue into a slot.
    respawn_closed: AtomicBool,
    /// Serializes concurrent `drain_and_destroy()` callers through final worker join.
    destroying: AtomicBool,
    destroyed: AtomicBool,
    _heap_charge: HeapCharge,
}

/// A concurrency-managed kernel workqueue.
pub struct Workqueue {
    core: Arc<WorkqueueCore>,
}

static NEXT_WQ_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WORK_ID: AtomicU64 = AtomicU64::new(1);

/// Earliest known delayed-work deadline across all registered workqueues
/// (`u64::MAX` when no delayed work is armed). Read lock-free from timer IRQ.
static NEXT_DELAYED_DEADLINE_MS: AtomicU64 = AtomicU64::new(u64::MAX);
/// Global lock-free hint that at least one workqueue has a pending deferred
/// process-context worker wakeup from `try_queue_work_nosleep`.
static WORKQUEUE_DEFERRED_WAKES_PENDING: AtomicBool = AtomicBool::new(false);

struct RespawnEntry {
    core: Arc<WorkqueueCore>,
    gen: u64,
}

/// Durable replacement queue holding a strong `Arc<WorkqueueCore>` and request
/// generation for every queue awaiting worker replacement in the task-context
/// `kworker/manager` kthread (NEVER inside `SoftProgressGuard`). Strong
/// ownership keeps already-accepted callbacks alive across transient startup
/// failures (e.g. `RegistryFull`) even if the caller dropped its `Arc<Workqueue>`.
static RESPAWN_QUEUE: Mutex<[Option<RespawnEntry>; MAX_DELAYED_WORKQUEUES]> =
    Mutex::new([const { None }; MAX_DELAYED_WORKQUEUES]);
static RESPAWN_WAIT_Q: Once<net::WaitQueue> = Once::new();
static RESPAWN_MANAGER_STARTED: AtomicBool = AtomicBool::new(false);
static RESPAWN_MANAGER_STARTING: AtomicBool = AtomicBool::new(false);

#[inline]
fn respawn_wait_q() -> &'static net::WaitQueue {
    RESPAWN_WAIT_Q.call_once(|| net::WaitQueue::new(HeapClass::Scheduler))
}

/// Wake the dedicated task-context respawn manager (e.g. when a kthread
/// registry slot is freed after zombie reaping).
#[inline]
pub(crate) fn notify_respawn_manager() {
    if let Some(wq) = RESPAWN_WAIT_Q.get() {
        wq.wake_all();
    }
}

/// Durably enqueue `core` for replacement worker startup in normal task context.
///
/// Generation assignment, queue publication, `needs_worker_respawn`, and closure
/// checks are all serialized under `RESPAWN_QUEUE` so:
/// - generations publish strictly in order (an older submitter can never
///   overwrite a newer worker-exit generation), and
/// - a torn-down queue (`respawn_closed`) can never consume a slot after
///   `drain_and_destroy()` releases its timer registry slot.
///
/// Returns the monotonic respawn generation recorded for this request, or `0` if
/// respawn is already closed for this queue.
fn enqueue_worker_respawn(core: &Arc<WorkqueueCore>) -> u64 {
    let new_gen = {
        let mut q = RESPAWN_QUEUE.lock();
        if core.respawn_closed.load(Ordering::Acquire) || core.destroyed.load(Ordering::Acquire) {
            return 0;
        }
        let gen = core
            .respawn_gen
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |g| g.checked_add(1))
            .map(|prev| prev + 1)
            .unwrap_or(u64::MAX);
        let mut free_slot: Option<usize> = None;
        let mut updated = false;
        for (idx, slot) in q.iter_mut().enumerate() {
            match slot {
                Some(entry) => {
                    if entry.core.id == core.id {
                        entry.gen = gen;
                        updated = true;
                        break;
                    }
                }
                None => {
                    if free_slot.is_none() {
                        free_slot = Some(idx);
                    }
                }
            }
        }
        if !updated {
            if let Some(idx) = free_slot {
                q[idx] = Some(RespawnEntry {
                    core: Arc::clone(core),
                    gen,
                });
            }
        }
        core.needs_worker_respawn.store(true, Ordering::Release);
        gen
    };
    respawn_wait_q().wake_all();
    new_gen
}

/// Acknowledge and remove a respawn request ONLY if its generation still matches
/// `expected_gen`, clearing `needs_worker_respawn` under the same `RESPAWN_QUEUE`
/// lock so an older `start_workers()` completion never erases a newer request.
fn remove_worker_respawn_if_gen(wq_id: u64, expected_gen: u64) -> bool {
    let mut dropped: Option<Arc<WorkqueueCore>> = None;
    let mut removed = false;
    {
        let mut q = RESPAWN_QUEUE.lock();
        for slot in q.iter_mut() {
            if slot
                .as_ref()
                .is_some_and(|e| e.core.id == wq_id && e.gen == expected_gen)
            {
                if let Some(entry) = slot.take() {
                    if entry.core.respawn_gen.load(Ordering::Acquire) == expected_gen {
                        entry
                            .core
                            .needs_worker_respawn
                            .store(false, Ordering::Release);
                    }
                    dropped = Some(entry.core);
                    removed = true;
                }
                break;
            }
        }
    }
    // Drop `Arc<WorkqueueCore>` strictly outside `RESPAWN_QUEUE` lock.
    drop(dropped);
    removed
}

/// Permanently close respawn insertion for `core` and remove any queued entry
/// atomically under `RESPAWN_QUEUE` (used on teardown / draining).
fn close_worker_respawn(core: &WorkqueueCore) {
    let mut dropped: Option<Arc<WorkqueueCore>> = None;
    {
        let mut q = RESPAWN_QUEUE.lock();
        core.respawn_closed.store(true, Ordering::Release);
        core.needs_worker_respawn.store(false, Ordering::Release);
        for slot in q.iter_mut() {
            if slot.as_ref().is_some_and(|e| e.core.id == core.id) {
                if let Some(entry) = slot.take() {
                    dropped = Some(entry.core);
                }
                break;
            }
        }
    }
    drop(dropped);
}

fn has_pending_respawns() -> bool {
    let q = RESPAWN_QUEUE.lock();
    q.iter().any(|slot| slot.is_some())
}

/// Process one pass of durable replacement worker requests in normal task context
/// (outside `SoftProgressGuard`). Returns `true` if any queue hit a transient
/// startup failure and remains queued for retry.
fn process_worker_respawn_pass() -> bool {
    let mut pending: [Option<(Arc<WorkqueueCore>, u64)>; MAX_DELAYED_WORKQUEUES] =
        [const { None }; MAX_DELAYED_WORKQUEUES];
    let mut count = 0usize;
    {
        let q = RESPAWN_QUEUE.lock();
        for entry in q.iter().flatten() {
            if count < MAX_DELAYED_WORKQUEUES {
                pending[count] = Some((Arc::clone(&entry.core), entry.gen));
                count += 1;
            }
        }
    }

    let mut any_retry = false;
    for (core, captured_gen) in pending.iter().take(count).flatten() {
        // Reap any detached dead worker zombies first so their kthread slots
        // are available before calling `start_workers()`.
        let _ = drain_detached_kthread_zombies();

        let (draining_or_destroyed, still_needed) = {
            let inner = core.inner.lock();
            let dead = inner.draining || core.destroyed.load(Ordering::Acquire);
            let needed = !dead
                && inner.live_workers == 0
                && (!inner.pending.is_empty() || !inner.delayed.is_empty());
            (dead, needed)
        };
        if draining_or_destroyed {
            close_worker_respawn(core);
            continue;
        }
        if !still_needed {
            let _ = remove_worker_respawn_if_gen(core.id, *captured_gen);
            continue;
        }

        match core.start_workers() {
            Ok(n) if n > 0 => {
                let _ = remove_worker_respawn_if_gen(core.id, *captured_gen);
            }
            Err(WorkqueueError::Draining) => {
                close_worker_respawn(core);
            }
            _ => {
                // Keep strong `RespawnEntry` queued and retry with backoff until
                // a worker is installed or explicit destruction takes over.
                any_retry = true;
            }
        }
    }
    any_retry
}

const WORKER_IDLE_SAFETY_TIMEOUT_NS: u64 = 5_000_000_000;
const RESPAWN_MANAGER_RETRY_WAIT_NS: u64 = 10_000_000;
const RESPAWN_MANAGER_IDLE_WAIT_NS: u64 = 5_000_000_000;

#[inline]
fn respawn_manager_wait_ns(any_retry: bool) -> u64 {
    if any_retry {
        RESPAWN_MANAGER_RETRY_WAIT_NS
    } else {
        RESPAWN_MANAGER_IDLE_WAIT_NS
    }
}

/// Dedicated task-context manager kthread (`kworker/manager`) that respawns
/// replacement workqueue workers strictly outside `SoftProgressGuard`.
fn workqueue_respawn_manager_main(_arg: usize) -> i32 {
    while !kthread_should_stop() {
        let any_retry = process_worker_respawn_pass();
        let wait_q = respawn_wait_q();
        let epoch = wait_q.wake_epoch();
        if kthread_should_stop() {
            break;
        }
        if !any_retry && has_pending_respawns() {
            continue;
        }
        let wait_ns = respawn_manager_wait_ns(any_retry);
        wait_queue_uninterruptible_step(wait_q, epoch, wait_ns);
    }
    RESPAWN_MANAGER_STARTED.store(false, Ordering::Release);
    0
}

/// Ensure the dedicated task-context respawn manager kthread is running before
/// installing backing workers. Serializes concurrent starters so no worker can
/// steal the manager's kthread slot, and fails closed if manager startup fails.
fn ensure_respawn_manager_started() -> Result<(), WorkqueueError> {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        loop {
            if RESPAWN_MANAGER_STARTED.load(Ordering::Acquire) {
                return Ok(());
            }
            if !x86_64::instructions::interrupts::are_enabled()
                || !crate::scheduler_hook::process_deferred_work_ready()
            {
                return Err(WorkqueueError::NotInitialized);
            }
            if RESPAWN_MANAGER_STARTING
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                struct ManagerStartGate<'a>(&'a AtomicBool);
                impl Drop for ManagerStartGate<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                        respawn_wait_q().wake_all();
                    }
                }
                let _gate = ManagerStartGate(&RESPAWN_MANAGER_STARTING);
                if RESPAWN_MANAGER_STARTED.load(Ordering::Acquire) {
                    return Ok(());
                }
                let handle = kthread_run("kworker/manager", workqueue_respawn_manager_main, 0)
                    .map_err(WorkqueueError::KthreadFailed)?;
                RESPAWN_MANAGER_STARTED.store(true, Ordering::Release);
                // Detach handle: manager lives for kernel lifetime.
                drop(handle);
                return Ok(());
            }
            let wait_q = respawn_wait_q();
            let epoch = wait_q.wake_epoch();
            if RESPAWN_MANAGER_STARTED.load(Ordering::Acquire)
                || !RESPAWN_MANAGER_STARTING.load(Ordering::Acquire)
            {
                continue;
            }
            wait_queue_uninterruptible_step(wait_q, epoch, 5_000_000);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        Ok(())
    }
}

#[inline]
fn alloc_wq_id() -> Result<u64, WorkqueueError> {
    NEXT_WQ_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| WorkqueueError::QueueFull)
}

#[inline]
fn alloc_work_id() -> Result<WorkId, WorkqueueError> {
    NEXT_WORK_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map(WorkId)
        .map_err(|_| WorkqueueError::QueueFull)
}

#[inline]
fn publish_earlier_deadline(deadline_ms: u64) {
    let _ = NEXT_DELAYED_DEADLINE_MS.fetch_min(deadline_ms, Ordering::AcqRel);
}

struct DelayedWqRegistry {
    slots: [Option<Weak<WorkqueueCore>>; MAX_DELAYED_WORKQUEUES],
}

impl DelayedWqRegistry {
    const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_DELAYED_WORKQUEUES],
        }
    }

    fn register(&mut self, core: &Arc<WorkqueueCore>) -> Result<(), WorkqueueError> {
        let mut free_slot: Option<usize> = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Some(existing) => {
                    if let Some(strong) = existing.upgrade() {
                        if Arc::ptr_eq(&strong, core) {
                            return Ok(());
                        }
                    } else {
                        *slot = None;
                        if free_slot.is_none() {
                            free_slot = Some(idx);
                        }
                    }
                }
                None => {
                    if free_slot.is_none() {
                        free_slot = Some(idx);
                    }
                }
            }
        }
        let Some(idx) = free_slot else {
            return Err(WorkqueueError::QueueFull);
        };
        self.slots[idx] = Some(Arc::downgrade(core));
        Ok(())
    }

    fn unregister_by_id(&mut self, id: u64) {
        for slot in self.slots.iter_mut() {
            let matches = match slot {
                Some(w) => match w.upgrade() {
                    Some(strong) => strong.id == id,
                    None => true,
                },
                None => false,
            };
            if matches {
                *slot = None;
            }
        }
    }
}

static DELAYED_WQ_REGISTRY: Mutex<DelayedWqRegistry> = Mutex::new(DelayedWqRegistry::new());
static WORKER_PASS_TABLE: Mutex<[Option<Arc<WorkqueueCore>>; MAX_DELAYED_WORKQUEUES]> =
    Mutex::new([const { None }; MAX_DELAYED_WORKQUEUES]);

/// Worker kthread main loop for a [`WorkqueueCore`].
fn workqueue_worker_main(slot_idx: usize) -> i32 {
    let mut wq_slot = {
        let table = WORKER_PASS_TABLE.lock();
        table.get(slot_idx).and_then(|s| s.as_ref().cloned())
    };
    let Some(core_ptr) = wq_slot.as_ref().map(Arc::as_ptr) else {
        return -1;
    };

    let worker_pid = current_pid().unwrap_or(0);
    let mut worker_frame = TaskWqFrame::new(
        core_ptr,
        TaskWqFrameKind::BackingWorker {
            wq_slot: &mut wq_slot as *mut Option<Arc<WorkqueueCore>>,
            worker_pid,
        },
    );
    // SAFETY: `worker_frame` and `wq_slot` live in this stack frame until either
    // `_worker_guard` drops on normal return OR `on_task_terminate` retires this
    // frame (releasing `wq_slot`) before stack abandonment on abnormal exit.
    let _worker_guard = unsafe { TaskWqFrameGuard::link_current(&mut worker_frame) };

    // SAFETY: `wq_slot` holds a strong `Arc<WorkqueueCore>` for the duration of this loop.
    let core: &WorkqueueCore = unsafe { &*core_ptr };
    while !kthread_should_stop() {
        let now_ms = time::current_timestamp_ms();
        let _ = core.poll_delayed_work(now_ms);

        let executed = core.run_pending_inline(8);
        if executed > 0 {
            crate::scheduler_hook::cond_resched();
            continue;
        }

        if core.is_draining_and_empty() {
            break;
        }

        let epoch = core.wait_q.wake_epoch();
        let now_ms = time::current_timestamp_ms();
        // Use the exact same dispatchability predicate as dequeue so an ORDERED
        // worker sleeps cleanly while an inline caller holds the slot, and never
        // spins even if the shared `poll`/`select` wait pool is full.
        if kthread_should_stop()
            || core.is_draining_and_empty()
            || core.has_dispatchable_work_at(now_ms)
        {
            continue;
        }
        let wait_ns = core.next_delayed_wait_ns(now_ms);
        wait_queue_uninterruptible_step(&core.wait_q, epoch, wait_ns);
    }

    drop(_worker_guard);
    core.retire_backing_worker(worker_pid, wq_slot.as_ref());
    drop(wq_slot);
    0
}

impl WorkqueueCore {
    /// Retire a backing worker kthread (on either normal or abnormal callback exit).
    ///
    /// - When `inner.draining == true`: preserves the worker's `KthreadHandle`
    ///   in `inner.workers` so `drain_and_destroy()` synchronously joins and
    ///   reaps the worker via `kthread_stop(handle)` before returning.
    /// - When `inner.draining == false` (abnormal callback exit): removes and
    ///   detaches the dead worker's `KthreadHandle` (outside `self.inner`) so
    ///   detached zombie reaping reclaims its PCB, clears `workers_started` when
    ///   no live workers remain, and durably enqueues a strong `Arc<WorkqueueCore>`
    ///   onto `RESPAWN_QUEUE` for the task-context `kworker/manager` if work remains.
    fn retire_backing_worker(&self, worker_pid: ProcessId, core_arc: Option<&Arc<WorkqueueCore>>) {
        let (removed_handle, respawn_target) = {
            let mut inner = self.inner.lock();
            let removed = if !inner.draining && worker_pid != 0 {
                if let Some(pos) = inner.workers.iter().position(|h| h.pid() == worker_pid) {
                    let last = inner.workers.len() - 1;
                    if pos != last {
                        inner.workers.as_mut_slice().swap(pos, last);
                    }
                    inner.workers.pop()
                } else {
                    None
                }
            } else {
                None
            };
            inner.live_workers = inner.live_workers.saturating_sub(1);
            let mut respawn = None;
            if inner.live_workers == 0 {
                self.workers_started.store(false, Ordering::Release);
                if !inner.draining && (!inner.pending.is_empty() || !inner.delayed.is_empty()) {
                    respawn = core_arc.cloned();
                }
            }
            (removed, respawn)
        };
        // Drop handle strictly outside `self.inner` so detached zombie handoff
        // never nests locks.
        drop(removed_handle);
        if let Some(ref target) = respawn_target {
            let _ = enqueue_worker_respawn(target);
        }
        self.notify_waiters();
    }

    /// Rearm delayed-work promotion immediately if draining a `pending` slot
    /// relieved prior timer backpressure.
    fn maybe_rearm_backpressured_delayed(&self) {
        let due_deadline = {
            let mut inner = self.inner.lock();
            if inner.delayed_backpressured && inner.pending.len() < self.config.max_pending {
                inner.delayed_backpressured = false;
                inner.earliest_delayed_deadline()
            } else {
                None
            }
        };
        if let Some(dl) = due_deadline {
            publish_earlier_deadline(dl);
            if dl <= time::current_timestamp_ms() {
                crate::scheduler_hook::request_soft_progress_from_irq();
            }
        }
    }

    fn try_new_inner(
        config: WorkqueueConfig,
        auto_start_workers: bool,
    ) -> Result<Arc<Self>, WorkqueueError> {
        config.validate()?;
        let id = alloc_wq_id()?;
        let core_bytes =
            arc_charge_bytes::<WorkqueueCore>().map_err(|_| WorkqueueError::OutOfMemory)?;
        let outer_bytes =
            arc_charge_bytes::<Workqueue>().map_err(|_| WorkqueueError::OutOfMemory)?;
        let total_bytes = core_bytes
            .checked_add(outer_bytes)
            .ok_or(WorkqueueError::OutOfMemory)?;
        let heap_charge = try_reserve_heap(HeapClass::Scheduler, total_bytes)
            .map_err(|_| WorkqueueError::OutOfMemory)?
            .commit()
            .map_err(|_| WorkqueueError::OutOfMemory)?;

        let mut inner = WorkqueueInner::new();
        if config.flags.contains(WorkqueueFlags::MEM_RECLAIM) {
            let pre_reserve = 8usize.min(config.max_pending).max(1);
            inner
                .pending
                .try_reserve(pre_reserve)
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }

        let core = Arc::new(Self {
            id,
            config,
            auto_start_workers,
            inner: Mutex::new(inner),
            wait_q: net::WaitQueue::new(HeapClass::Scheduler),
            deferred_wake_pending: AtomicBool::new(false),
            has_delayed_work: AtomicBool::new(false),
            workers_started: AtomicBool::new(false),
            starting_workers: AtomicBool::new(false),
            needs_worker_respawn: AtomicBool::new(false),
            respawn_gen: AtomicU64::new(0),
            respawn_closed: AtomicBool::new(false),
            destroying: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            _heap_charge: heap_charge,
        });
        DELAYED_WQ_REGISTRY.lock().register(&core)?;
        Ok(core)
    }

    /// Spawn up to `config.max_workers` backing kernel threads for this workqueue.
    fn start_workers(self: &Arc<Self>) -> Result<usize, WorkqueueError> {
        loop {
            if self.workers_started.load(Ordering::Acquire) {
                return Ok(self.inner.lock().live_workers);
            }
            if self
                .starting_workers
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
            let epoch = self.wait_q.wake_epoch();
            if self.workers_started.load(Ordering::Acquire)
                || !self.starting_workers.load(Ordering::Acquire)
            {
                continue;
            }
            wait_queue_uninterruptible_step(&self.wait_q, epoch, 5_000_000);
        }

        struct StartGate<'a>(&'a WorkqueueCore);
        impl Drop for StartGate<'_> {
            fn drop(&mut self) {
                self.0.starting_workers.store(false, Ordering::Release);
                self.0.notify_waiters();
            }
        }
        let _gate = StartGate(self);

        if self.workers_started.load(Ordering::Acquire) {
            return Ok(self.inner.lock().live_workers);
        }

        // Fail closed unless the dedicated task-context respawn manager is live.
        ensure_respawn_manager_started()?;

        {
            let mut inner = self.inner.lock();
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if inner.workers.try_reserve(self.config.max_workers).is_err() {
                return Err(WorkqueueError::OutOfMemory);
            }
        }

        let (pass_slot, reused_pass_slot) = {
            let mut table = WORKER_PASS_TABLE.lock();
            let mut chosen = None;
            let mut reused = false;
            for (idx, slot) in table.iter_mut().enumerate() {
                if slot.as_ref().is_some_and(|w| w.id == self.id) {
                    *slot = Some(Arc::clone(self));
                    chosen = Some(idx);
                    reused = true;
                    break;
                }
            }
            if chosen.is_none() {
                for (idx, slot) in table.iter_mut().enumerate() {
                    if slot.is_none() {
                        *slot = Some(Arc::clone(self));
                        chosen = Some(idx);
                        break;
                    }
                }
            }
            (chosen, reused)
        };
        let Some(pass_slot) = pass_slot else {
            return Err(WorkqueueError::QueueFull);
        };

        if self.inner.lock().draining {
            let dropped = WORKER_PASS_TABLE.lock()[pass_slot].take();
            drop(dropped);
            return Err(WorkqueueError::Draining);
        }

        let start_gen = {
            let _q = RESPAWN_QUEUE.lock();
            self.respawn_gen.load(Ordering::Acquire)
        };
        let priority = if self.config.flags.contains(WorkqueueFlags::HIGHPRI) {
            KTHREAD_HIGHPRI_PRIORITY
        } else {
            KTHREAD_DEFAULT_PRIORITY
        };
        let nice = effective_kthread_nice(priority);

        let mut spawned = 0usize;
        let mut last_err = KthreadError::AlreadyStopped;
        for _ in 0..self.config.max_workers {
            if self.inner.lock().draining {
                break;
            }
            // Create unwoken first so `KthreadHandle` ownership is published in
            // `inner.workers` strictly BEFORE the worker can execute a single
            // instruction (eliminating any race between early exit and push).
            let handle = match kthread_create_with_options(
                self.config.name,
                priority,
                nice,
                self.config.pinned_cpu,
                workqueue_worker_main,
                pass_slot,
            ) {
                Ok(h) => h,
                Err(err) => {
                    last_err = err;
                    break;
                }
            };
            let worker_pid = handle.pid();

            let published = {
                let mut inner = self.inner.lock();
                if inner.draining {
                    Err(handle)
                } else {
                    match inner.workers.push_reserved(handle) {
                        Ok(()) => {
                            inner.live_workers += 1;
                            inner.ever_started_workers = true;
                            Ok(())
                        }
                        Err(h) => Err(h),
                    }
                }
            };
            if let Err(unwoken) = published {
                drop(unwoken);
                break;
            }

            if !kthread_wake_by_pid(worker_pid) {
                let (unwoken, need_respawn) = {
                    let mut inner = self.inner.lock();
                    inner.live_workers = inner.live_workers.saturating_sub(1);
                    let removed = if let Some(pos) =
                        inner.workers.iter().position(|h| h.pid() == worker_pid)
                    {
                        let last = inner.workers.len() - 1;
                        if pos != last {
                            inner.workers.as_mut_slice().swap(pos, last);
                        }
                        inner.workers.pop()
                    } else {
                        None
                    };
                    let respawn = inner.live_workers == 0
                        && !inner.draining
                        && (!inner.pending.is_empty() || !inner.delayed.is_empty());
                    (removed, respawn)
                };
                drop(unwoken);
                if need_respawn {
                    let _ = enqueue_worker_respawn(self);
                }
                last_err = KthreadError::InvalidCpu;
                break;
            }
            spawned += 1;
        }

        let (live_now, is_draining, need_recovery) = {
            let inner = self.inner.lock();
            if inner.live_workers > 0 {
                self.workers_started.store(true, Ordering::Release);
            }
            let recover = inner.live_workers == 0
                && !inner.draining
                && (self.auto_start_workers || inner.ever_started_workers)
                && (!inner.pending.is_empty() || !inner.delayed.is_empty());
            (inner.live_workers, inner.draining, recover)
        };

        if live_now == 0 {
            if is_draining {
                let dropped = WORKER_PASS_TABLE.lock()[pass_slot].take();
                drop(dropped);
                return Err(WorkqueueError::Draining);
            }
            if need_recovery {
                let _ = enqueue_worker_respawn(self);
            }
            if spawned == 0 && !reused_pass_slot {
                let dropped = WORKER_PASS_TABLE.lock()[pass_slot].take();
                drop(dropped);
            }
            return Err(WorkqueueError::KthreadFailed(last_err));
        }

        // Only acknowledge the respawn generation captured BEFORE waking workers;
        // if a newly spawned worker already exited and bumped `respawn_gen`, leave
        // the newer request intact for `kworker/manager`.
        let _ = remove_worker_respawn_if_gen(self.id, start_gen);
        self.notify_waiters();
        Ok(live_now)
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn name(&self) -> &'static str {
        self.config.name
    }

    #[inline]
    pub fn flags(&self) -> WorkqueueFlags {
        self.config.flags
    }

    #[inline]
    pub fn wait_key(&self) -> WaitKey {
        WaitKey::Workqueue(self.id)
    }

    #[inline]
    fn notify_waiters(&self) {
        self.wait_q.wake_all();
        notify_wait_key(self.wait_key());
    }

    /// Non-blocking, zero-allocation wake for worker threads sleeping on `wait_q`.
    #[inline]
    fn try_notify_waiters_nonblocking(&self) -> bool {
        let q_ok = crate::syscall::try_wake_all_socket_waiters(&self.wait_q);
        let k_ok = crate::wait_key::try_notify_wait_key(self.wait_key());
        q_ok && k_ok
    }

    /// Pre-reserve `pending` deque capacity in task context so softirq /
    /// deferred callers can enqueue items without allocating under locks.
    fn try_preallocate_pending(&self, min_cap: usize) -> Result<(), WorkqueueError> {
        let target = min_cap.min(self.config.max_pending);
        let mut inner = self.inner.lock();
        if inner.pending.capacity() < target {
            let additional = target.saturating_sub(inner.pending.len());
            inner
                .pending
                .try_reserve_exact(additional)
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }
        Ok(())
    }

    /// Strictly non-blocking, zero-allocation work submission for softirq /
    /// deferred wait-key notification hooks:
    /// - Never spawns workers or blocks in `ensure_auto_workers()`.
    /// - Never acquires blocking `self.inner.lock()`.
    /// - Never allocates heap memory (requires preallocated `pending` capacity).
    /// - Never invokes blocking `wake_all()` or `notify_wait_key()`.
    ///
    /// Returns `Ok((work_id, waiters_notified))` when the work item was durably
    /// enqueued; returns `Err(WorkqueueError::QueueFull)` if workers are not
    /// live, `self.inner` is contended, or preallocated capacity is exhausted.
    fn try_queue_work_nonblocking(
        self: &Arc<Self>,
        func: WorkFn,
        arg: usize,
    ) -> Result<(WorkId, bool), WorkqueueError> {
        if !self.workers_started.load(Ordering::Acquire) {
            return Err(WorkqueueError::QueueFull);
        }
        let Some(mut inner) = self.inner.try_lock() else {
            return Err(WorkqueueError::QueueFull);
        };
        if inner.draining {
            return Err(WorkqueueError::Draining);
        }
        if inner.live_workers == 0
            || inner.pending.len() >= self.config.max_pending
            || inner.pending.len() >= inner.pending.capacity()
        {
            return Err(WorkqueueError::QueueFull);
        }
        let id = alloc_work_id()?;
        inner.next_seq = inner.next_seq.saturating_add(1);
        let seq = inner.next_seq;
        inner
            .pending
            .try_push_back(PendingWork {
                id,
                seq,
                eligible_at_ms: 0,
                func,
                arg,
            })
            .map_err(|_| WorkqueueError::OutOfMemory)?;
        drop(inner);
        let woken = self.try_notify_waiters_nonblocking();
        Ok((id, woken))
    }

    #[inline]
    pub fn workers_started(&self) -> bool {
        self.workers_started.load(Ordering::Acquire)
    }

    #[inline]
    fn has_dispatchable_work_at(&self, now_ms: u64) -> bool {
        self.inner
            .lock()
            .has_dispatchable_work(self.config.flags, now_ms)
    }

    #[inline]
    fn is_draining_and_empty(&self) -> bool {
        let g = self.inner.lock();
        g.draining && g.pending.is_empty() && g.delayed.is_empty()
    }

    fn next_delayed_wait_ns(&self, now_ms: u64) -> u64 {
        let g = self.inner.lock();
        let Some(min_deadline) = g.earliest_delayed_deadline() else {
            return WORKER_IDLE_SAFETY_TIMEOUT_NS;
        };
        let delta_ms = min_deadline.saturating_sub(now_ms);
        if delta_ms == 0 {
            1_000_000
        } else {
            delta_ms
                .saturating_mul(1_000_000)
                .min(WORKER_IDLE_SAFETY_TIMEOUT_NS)
        }
    }

    /// For auto-starting global system queues (`system_wq`, `system_highpri_wq`,
    /// `system_unbound_wq`), guarantee a live worker executor before accepting work.
    #[inline]
    fn ensure_auto_workers(self: &Arc<Self>) -> Result<(), WorkqueueError> {
        if !self.auto_start_workers || self.workers_started.load(Ordering::Acquire) {
            return Ok(());
        }
        ensure_system_workers_started(self)?;
        Ok(())
    }

    /// Enqueue an immediate work item. Fallible under backpressure or heap exhaustion.
    fn queue_work(self: &Arc<Self>, func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
        self.ensure_auto_workers()?;
        let id = alloc_work_id()?;
        let need_respawn = {
            let mut inner = self.inner.lock();
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if inner.pending.len() >= self.config.max_pending {
                return Err(WorkqueueError::QueueFull);
            }
            inner.next_seq = inner.next_seq.saturating_add(1);
            let seq = inner.next_seq;
            inner
                .pending
                .try_push_back(PendingWork {
                    id,
                    seq,
                    eligible_at_ms: 0,
                    func,
                    arg,
                })
                .map_err(|_| WorkqueueError::OutOfMemory)?;
            // Atomically detect if the last backing worker exited between
            // `ensure_auto_workers()` and publishing this item under `inner`.
            inner.live_workers == 0 && (self.auto_start_workers || inner.ever_started_workers)
        };
        if need_respawn {
            let _ = enqueue_worker_respawn(self);
        }
        self.notify_waiters();
        Ok(id)
    }

    /// Strict non-sleeping, non-blocking, zero-allocation work submission for
    /// softirq / IRQ-safe callers.
    ///
    /// Never calls `ensure_auto_workers()`, never spawns or waits for worker
    /// kthreads, never blocks on `self.inner`, never allocates heap storage
    /// (requires pre-reserved capacity), and NEVER invokes blocking
    /// `self.wait_q.wake_all()` or `try_notify_wait_key()` (`SOCKET_WAITERS`/
    /// `PROCESS_TABLE`/`Process` locks). Advances `self.wait_q`'s and the
    /// workqueue wait-key's lock-free epochs immediately and arms a deferred
    /// process-context worker wakeup drained by `drain_deferred_workqueue_wakes()`.
    /// Returns an error if any precondition is not met so the caller can retain
    /// a deferred retry bit.
    fn try_queue_work_nosleep(
        self: &Arc<Self>,
        func: WorkFn,
        arg: usize,
    ) -> Result<WorkId, WorkqueueError> {
        if !self.workers_started.load(Ordering::Acquire) {
            return Err(WorkqueueError::NotInitialized);
        }
        let id = alloc_work_id()?;
        {
            let mut inner = self.inner.try_lock().ok_or(WorkqueueError::QueueFull)?;
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if inner.live_workers == 0 {
                return Err(WorkqueueError::NotInitialized);
            }
            if inner.pending.len() >= self.config.max_pending
                || inner.pending.len() >= inner.pending.capacity()
            {
                return Err(WorkqueueError::QueueFull);
            }
            inner.next_seq = inner.next_seq.saturating_add(1);
            let seq = inner.next_seq;
            inner
                .pending
                .try_push_back(PendingWork {
                    id,
                    seq,
                    eligible_at_ms: 0,
                    func,
                    arg,
                })
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }
        // Strictly lock-free wake epoch bump + deferred process-context wake
        // handoff. NEVER calls `wait_q.wake_all()` or `try_notify_wait_key()`
        // here because matching `watch_all` poll slots invoke
        // `POLL_WAIT_QUEUES[...].wake_all()`, which acquires blocking
        // `SOCKET_WAITERS`, `PROCESS_TABLE`, and PCB locks.
        self.wait_q.bump_wake_epoch();
        let _ = crate::wait_key::bump_wait_key_epoch_irq(self.wait_key());
        self.deferred_wake_pending.store(true, Ordering::Release);
        WORKQUEUE_DEFERRED_WAKES_PENDING.store(true, Ordering::Release);
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_PERF_PROCESS_WORK,
        );
        crate::request_resched_from_irq();
        Ok(id)
    }

    /// Enqueue a delayed work item to become runnable at `now_ms + delay_ms`.
    fn queue_delayed_work_at(
        self: &Arc<Self>,
        func: WorkFn,
        arg: usize,
        now_ms: u64,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        if delay_ms == 0 {
            return self.queue_work(func, arg);
        }
        self.ensure_auto_workers()?;
        let id = alloc_work_id()?;
        let deadline_ms = now_ms.saturating_add(delay_ms);
        let need_respawn = {
            let mut inner = self.inner.lock();
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if self.config.max_delayed == 0 || inner.delayed.len() >= self.config.max_delayed {
                return Err(WorkqueueError::QueueFull);
            }
            inner.next_seq = inner.next_seq.saturating_add(1);
            let seq = inner.next_seq;
            inner.delayed.try_push(DelayedWork {
                id,
                seq,
                deadline_ms,
                func,
                arg,
            })?;
            self.has_delayed_work.store(true, Ordering::Release);
            inner.live_workers == 0 && (self.auto_start_workers || inner.ever_started_workers)
        };
        if need_respawn {
            let _ = enqueue_worker_respawn(self);
        }
        publish_earlier_deadline(deadline_ms);
        if deadline_ms <= now_ms {
            crate::scheduler_hook::request_soft_progress_from_irq();
        }
        self.notify_waiters();
        Ok(id)
    }

    /// Enqueue a delayed work item relative to the current monotonic clock.
    fn queue_delayed_work(
        self: &Arc<Self>,
        func: WorkFn,
        arg: usize,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        self.queue_delayed_work_at(func, arg, time::current_timestamp_ms(), delay_ms)
    }

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue
    /// from the `(deadline_ms, seq)` min-heap in O(K log N) time.
    ///
    /// Returns `(promoted_count, next_check_deadline_ms)`. If due timers remain
    /// blocked by a full `pending` queue or OOM, records `delayed_backpressured`
    /// and returns a bounded backoff deadline (`now_ms + DELAYED_BACKPRESSURE_BACKOFF_MS`)
    /// so `poll_all_delayed_work` does not re-arm soft-progress on every syscall
    /// safe point; draining a `pending` slot immediately rearms promotion.
    pub fn poll_delayed_work_with_next(&self, now_ms: u64) -> (usize, Option<u64>) {
        if !self.has_delayed_work.load(Ordering::Acquire) {
            return (0, None);
        }
        let mut promoted = 0usize;
        let next_deadline = {
            let mut inner = self.inner.lock();
            let mut backpressured = false;
            while let Some(top) = inner.delayed.peek() {
                if top.deadline_ms > now_ms {
                    break;
                }
                if inner.pending.len() >= self.config.max_pending
                    || inner.pending.try_reserve(1).is_err()
                {
                    backpressured = true;
                    break;
                }
                let d = inner.delayed.pop_min().expect("peeked delayed work item");
                let _ = inner.pending.push_back_reserved(PendingWork {
                    id: d.id,
                    seq: d.seq,
                    eligible_at_ms: d.deadline_ms,
                    func: d.func,
                    arg: d.arg,
                });
                promoted += 1;
            }
            if inner.delayed.is_empty() {
                self.has_delayed_work.store(false, Ordering::Release);
            }
            inner.delayed_backpressured = backpressured;
            if backpressured {
                Some(now_ms.saturating_add(DELAYED_BACKPRESSURE_BACKOFF_MS))
            } else {
                inner.earliest_delayed_deadline()
            }
        };
        if promoted > 0 {
            self.notify_waiters();
        }
        (promoted, next_deadline)
    }

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue.
    pub fn poll_delayed_work(&self, now_ms: u64) -> usize {
        self.poll_delayed_work_with_next(now_ms).0
    }

    /// Execute up to `budget` ready work items inline.
    ///
    /// When `barrier` is `Some((max_seq, cutoff_ms))`:
    /// - Only dispatches items with `seq <= max_seq && eligible_at_ms <= cutoff_ms`.
    /// - If no eligible item is in `pending` (for instance, `pending` is full of
    ///   post-barrier successors), directly promotes a due pre-barrier item from
    ///   `delayed` straight into an inline `running` slot so a full `pending`
    ///   queue can never deadlock `flush()`.
    pub fn run_pending_inline_up_to(&self, budget: usize, barrier: Option<(u64, u64)>) -> usize {
        self.run_pending_inline_at(budget, barrier, time::current_timestamp_ms())
    }

    /// Deterministic core for inline/worker dispatch at monotonic time `now_ms`.
    ///
    /// - When `barrier` is `None` (worker or general inline dispatch), if a due
    ///   delayed item (`deadline_ms <= now_ms`) carries an earlier `seq` than
    ///   `pending.front()`, it is dispatched directly BEFORE higher-sequence
    ///   pending successors so a full `max_pending = 1` single-worker queue
    ///   cannot starve a due pre-barrier timer behind a post-barrier callback.
    /// - When `barrier` is `Some((max_seq, cutoff_ms))`, only dispatches items
    ///   with `seq <= max_seq && eligible_at_ms <= cutoff_ms`.
    pub fn run_pending_inline_at(
        &self,
        budget: usize,
        barrier: Option<(u64, u64)>,
        now_ms: u64,
    ) -> usize {
        let mut executed = 0usize;
        for _ in 0..budget {
            let item = {
                let mut inner = self.inner.lock();
                if !inner.can_dispatch_now(self.config.flags) {
                    None
                } else {
                    let popped = match barrier {
                        None => inner.pop_next_for_worker(now_ms),
                        Some((max_seq, cutoff_ms)) => {
                            inner.pop_for_inline_barrier(self.config.flags, max_seq, cutoff_ms)
                        }
                    };
                    if let Some(work) = popped {
                        let ok = inner.insert_running(RunningWork {
                            id: work.id,
                            seq: work.seq,
                            eligible_at_ms: work.eligible_at_ms,
                            runner: WorkRunner::current(),
                        });
                        debug_assert!(ok, "inline running table must have free slot");
                        Some(work)
                    } else {
                        None
                    }
                }
            };

            let Some(work) = item else {
                break;
            };

            self.maybe_rearm_backpressured_delayed();

            // Track this active running slot on the current task so abnormal
            // exit (`kthread_exit` or fatal self-signal) inside `(work.func)`
            // retires the running slot immediately before stack abandonment.
            let mut run_frame = TaskWqFrame::new(
                self as *const WorkqueueCore,
                TaskWqFrameKind::RunningWork(work.id),
            );
            // SAFETY: `run_frame` outlives `_run_guard` in this loop iteration.
            let _run_guard = unsafe { TaskWqFrameGuard::link_current(&mut run_frame) };

            // Invoke callback strictly outside all workqueue locks.
            (work.func)(work.arg);

            drop(_run_guard);

            {
                let mut inner = self.inner.lock();
                let _ = inner.remove_running(work.id);
                inner.completed = inner.completed.saturating_add(1);
            }
            self.notify_waiters();
            executed += 1;
        }
        executed
    }

    /// Execute up to `budget` ready work items inline in the caller's context.
    pub fn run_pending_inline(&self, budget: usize) -> usize {
        self.run_pending_inline_up_to(budget, None)
    }

    /// Cancel a pending or delayed work item without sleeping or joining if it
    /// is already running (safe to invoke from another workqueue callback).
    pub fn cancel_work_async(&self, id: WorkId) -> bool {
        let mut inner = self.inner.lock();
        if let Some(pos) = inner.pending.iter().position(|w| w.id == id) {
            let _ = inner.pending.remove_retaining_capacity(pos);
            inner.canceled = inner.canceled.saturating_add(1);
            drop(inner);
            self.maybe_rearm_backpressured_delayed();
            self.notify_waiters();
            return true;
        }
        if let Some(pos) = inner.delayed.iter().position(|w| w.id == id) {
            let _ = inner.delayed.remove_at(pos);
            inner.canceled = inner.canceled.saturating_add(1);
            drop(inner);
            self.notify_waiters();
            return true;
        }
        false
    }

    /// Cancel queued work immediately. A callback must never wait for itself
    /// or a peer on this queue (two callbacks could wait for each other).
    pub fn cancel_work_sync(&self, id: WorkId) -> bool {
        if self.cancel_work_async(id) {
            return true;
        }
        loop {
            let epoch = self.wait_q.wake_epoch();
            {
                let inner = self.inner.lock();
                if !inner.is_running(id) || inner.is_current_runner() {
                    return false;
                }
            }
            wait_queue_uninterruptible_step(&self.wait_q, epoch, 5_000_000);
        }
    }

    /// Core flush implementation. When `cutoff_override` is `None` (`flush()`),
    /// samples the monotonic clock INSIDE `self.inner.lock()` alongside `next_seq`
    /// so concurrent `flush()` calls always produce mutually monotonic
    /// `(seq, cutoff_ms)` barriers.
    ///
    /// Atomically links a stack-pinned [`BarrierNode`] tagged with `current_pid()`
    /// into `active_barriers` under `self.inner`:
    /// - Zero heap allocation under arbitrary concurrency and total heap OOM.
    /// - Preserves every distinct barrier verbatim.
    /// - Unlinked deterministically on normal return (`FlushBarrierGuard::drop`)
    ///   OR by [`on_task_terminate_proc`] during termination before the
    ///   flushing kthread can abandon its stack.
    fn flush_inner(&self, cutoff_override: Option<u64>) -> bool {
        if self.destroyed.load(Ordering::Acquire) {
            return true;
        }
        let mut barrier_node = BarrierNode::new(
            FlushBarrier {
                seq: 0,
                cutoff_ms: 0,
            },
            current_pid(),
        );
        let node_ptr: *mut BarrierNode = &mut barrier_node;
        let _barrier_guard = FlushBarrierGuard {
            core: self,
            node: node_ptr,
        };
        let mut barrier_frame = TaskWqFrame::new(
            self as *const WorkqueueCore,
            TaskWqFrameKind::FlushBarrier(node_ptr),
        );
        // SAFETY: `barrier_node` and `barrier_frame` outlive `_barrier_frame_guard`
        // (dropped first on normal return, or retired by `on_task_terminate*`
        // before stack abandonment/reclamation on any task exit).
        let _barrier_frame_guard = unsafe { TaskWqFrameGuard::link_current(&mut barrier_frame) };

        let (barrier_seq, cutoff_ms) = {
            let mut inner = self.inner.lock();
            // Reject before linking a barrier. Even when the cutoff excludes
            // this callback it may occupy the queue's only dispatch slot.
            if inner.is_current_runner() {
                return false;
            }
            let seq = inner.next_seq;
            if seq == 0 {
                return true;
            }
            let cutoff_ms = cutoff_override.unwrap_or_else(time::current_timestamp_ms);
            // SAFETY: `barrier_node` outlives `_barrier_guard` in this stack frame
            // and is unlinked by `FlushBarrierGuard::drop` (or by
            // `on_task_terminate_proc` during task termination) before the
            // stack can ever be reclaimed.
            unsafe {
                (*node_ptr).barrier = FlushBarrier { seq, cutoff_ms };
                inner.active_barriers.insert(node_ptr);
            }
            (seq, cutoff_ms)
        };
        self.notify_waiters();

        loop {
            if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                return true;
            }
            // Capture wake epoch BEFORE attempting inline dispatch so a concurrent
            // older flusher completing during our deferral wakes us immediately.
            let epoch = self.wait_q.wake_epoch();
            if !self.workers_started.load(Ordering::Acquire) {
                let promoted = self.poll_delayed_work(cutoff_ms);
                let ran = self.run_pending_inline_up_to(16, Some((barrier_seq, cutoff_ms)));
                if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                    return true;
                }
                if promoted > 0 || ran > 0 {
                    continue;
                }
            } else {
                let _ = self.poll_delayed_work(cutoff_ms);
                if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                    return true;
                }
            }
            if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                return true;
            }
            wait_queue_uninterruptible_step(&self.wait_q, epoch, 5_000_000);
        }
    }

    /// Wait until all immediate items queued before this call AND all pre-barrier
    /// delayed items already due at `cutoff_ms` have completed.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn flush_at(&self, cutoff_ms: u64) -> bool {
        self.flush_inner(Some(cutoff_ms))
    }

    /// Wait until all immediate and already-due work queued prior to this call finishes.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn flush(&self) -> bool {
        self.flush_inner(None)
    }

    /// Reject new submissions, wait for any concurrent `start_workers()` to finish,
    /// flush all queued immediate work, and stop all backing kthreads.
    ///
    /// Serialized so concurrent `drain_and_destroy()` callers wait until the
    /// teardown owner finishes joining every worker and clearing `WORKER_PASS_TABLE`.
    /// If the teardown owner exits abnormally (e.g. a workerless callback calls
    /// `kthread_exit` or delivers a fatal self-signal), `on_task_terminate*`
    /// releases teardown ownership so a waiting or subsequent caller finishes.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn drain_and_destroy(&self) -> bool {
        // Check before claiming teardown or waiting for an owner that may
        // itself be flushing this callback. Leave the queue fully usable.
        if self.inner.lock().is_current_runner() {
            return false;
        }
        loop {
            if self.destroyed.load(Ordering::Acquire) {
                return true;
            }
            if self
                .destroying
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
            let epoch = self.wait_q.wake_epoch();
            if self.destroyed.load(Ordering::Acquire) || !self.destroying.load(Ordering::Acquire) {
                continue;
            }
            wait_queue_uninterruptible_step(&self.wait_q, epoch, 5_000_000);
        }

        let mut destroy_frame =
            TaskWqFrame::new(self as *const WorkqueueCore, TaskWqFrameKind::DestroyOwner);
        // SAFETY: `destroy_frame` outlives `_destroy_guard`; if this task exits
        // abnormally before `destroyed.store(true)`, `on_task_terminate*` clears
        // `destroying` and wakes waiting callers to finish teardown.
        let _destroy_guard = unsafe { TaskWqFrameGuard::link_current(&mut destroy_frame) };

        {
            let mut inner = self.inner.lock();
            inner.draining = true;
            inner.delayed_backpressured = false;
            let delayed_canceled = inner.delayed.len() as u64;
            inner.delayed.clear();
            inner.canceled = inner.canceled.saturating_add(delayed_canceled);
        }
        close_worker_respawn(self);
        self.notify_waiters();

        while self.starting_workers.load(Ordering::Acquire) {
            let epoch = self.wait_q.wake_epoch();
            if !self.starting_workers.load(Ordering::Acquire) {
                break;
            }
            wait_queue_uninterruptible_step(&self.wait_q, epoch, 5_000_000);
        }

        // Submissions are closed and `delayed` is already cleared, so an unbounded
        // cutoff drains EVERY already-promoted `pending` item and currently-running
        // callback regardless of its `eligible_at_ms` timestamp.
        self.flush_at(u64::MAX);
        self.notify_waiters();

        let mut workers = AdmittedVec::new(HeapClass::Scheduler);
        {
            let mut inner = self.inner.lock();
            core::mem::swap(&mut workers, &mut inner.workers);
        }
        while let Some(handle) = workers.pop() {
            let _ = kthread_stop(handle);
        }

        let mut cleared_pass: [Option<Arc<WorkqueueCore>>; MAX_DELAYED_WORKQUEUES] =
            [const { None }; MAX_DELAYED_WORKQUEUES];
        let mut cleared_count = 0usize;
        {
            let mut table = WORKER_PASS_TABLE.lock();
            for slot in table.iter_mut() {
                if slot.as_ref().is_some_and(|w| w.id == self.id) {
                    if let Some(entry) = slot.take() {
                        if cleared_count < MAX_DELAYED_WORKQUEUES {
                            cleared_pass[cleared_count] = Some(entry);
                            cleared_count += 1;
                        }
                    }
                }
            }
        }
        drop(cleared_pass);
        DELAYED_WQ_REGISTRY.lock().unregister_by_id(self.id);
        self.workers_started.store(false, Ordering::Release);
        self.destroyed.store(true, Ordering::Release);
        drop(_destroy_guard);
        self.notify_waiters();
        true
    }

    /// Capture point-in-time queue statistics.
    fn stats(&self) -> WorkqueueStats {
        let inner = self.inner.lock();
        WorkqueueStats {
            pending: inner.pending.len(),
            delayed: inner.delayed.len(),
            running: inner.running_count,
            workers: inner.workers.len(),
            submitted: inner.next_seq,
            completed: inner.completed,
            canceled: inner.canceled,
            draining: inner.draining,
        }
    }
}

impl Workqueue {
    fn try_new_inner(
        config: WorkqueueConfig,
        auto_start_workers: bool,
    ) -> Result<Arc<Self>, WorkqueueError> {
        let core = WorkqueueCore::try_new_inner(config, auto_start_workers)?;
        Ok(Arc::new(Self { core }))
    }

    /// Allocate a new [`Workqueue`] without spawning worker kthreads yet.
    ///
    /// Fails closed with [`WorkqueueError::QueueFull`] if all
    /// [`MAX_DELAYED_WORKQUEUES`] registry slots are occupied.
    pub fn try_new(config: WorkqueueConfig) -> Result<Arc<Self>, WorkqueueError> {
        Self::try_new_inner(config, false)
    }

    /// Spawn up to `config.max_workers` backing kernel threads for this workqueue.
    pub fn start_workers(self: &Arc<Self>) -> Result<usize, WorkqueueError> {
        self.core.start_workers()
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.core.id()
    }

    #[inline]
    pub fn name(&self) -> &'static str {
        self.core.name()
    }

    #[inline]
    pub fn flags(&self) -> WorkqueueFlags {
        self.core.flags()
    }

    #[inline]
    pub fn wait_key(&self) -> WaitKey {
        self.core.wait_key()
    }

    #[inline]
    pub fn workers_started(&self) -> bool {
        self.core.workers_started()
    }

    /// Enqueue an immediate work item. Fallible under backpressure or heap exhaustion.
    pub fn queue_work(&self, func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
        self.core.queue_work(func, arg)
    }

    /// Pre-reserve immediate pending capacity in task context for non-blocking producers.
    pub fn try_preallocate_pending(&self, min_cap: usize) -> Result<(), WorkqueueError> {
        self.core.try_preallocate_pending(min_cap)
    }

    /// Strictly non-blocking, zero-allocation work submission for deferred/softirq hooks.
    pub fn try_queue_work_nonblocking(
        &self,
        func: WorkFn,
        arg: usize,
    ) -> Result<(WorkId, bool), WorkqueueError> {
        self.core.try_queue_work_nonblocking(func, arg)
    }

    /// Non-blocking, zero-allocation wake for sleeping workers.
    pub fn try_notify_waiters_nonblocking(&self) -> bool {
        self.core.try_notify_waiters_nonblocking()
    }

    #[cfg(test)]
    pub(crate) fn set_test_virtual_worker_ready(&self, ready: bool) {
        let mut inner = self.core.inner.lock();
        if ready {
            if inner.live_workers == 0 {
                inner.live_workers = 1;
            }
            self.core.workers_started.store(true, Ordering::Release);
        } else {
            inner.live_workers = 0;
            self.core.workers_started.store(false, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(crate) fn clear_test_pending_items(&self) {
        let mut inner = self.core.inner.lock();
        while inner.pending.pop_front_retaining_capacity().is_some() {}
    }

    #[cfg(test)]
    pub(crate) fn test_pending_has_fn(&self, func: WorkFn) -> bool {
        let inner = self.core.inner.lock();
        inner
            .pending
            .iter()
            .any(|item| core::ptr::fn_addr_eq(item.func, func))
    }

    /// Strict non-sleeping, non-blocking, zero-allocation work submission safe
    /// for softirq / bottom-half handlers.
    pub fn try_queue_work_nosleep(
        &self,
        func: WorkFn,
        arg: usize,
    ) -> Result<WorkId, WorkqueueError> {
        self.core.try_queue_work_nosleep(func, arg)
    }

    /// Enqueue a delayed work item to become runnable at `now_ms + delay_ms`.
    pub fn queue_delayed_work_at(
        &self,
        func: WorkFn,
        arg: usize,
        now_ms: u64,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        self.core.queue_delayed_work_at(func, arg, now_ms, delay_ms)
    }

    /// Enqueue a delayed work item relative to the current monotonic clock.
    pub fn queue_delayed_work(
        &self,
        func: WorkFn,
        arg: usize,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        self.core.queue_delayed_work(func, arg, delay_ms)
    }

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue
    /// from the `(deadline_ms, seq)` min-heap in O(K log N) time.
    pub fn poll_delayed_work_with_next(&self, now_ms: u64) -> (usize, Option<u64>) {
        self.core.poll_delayed_work_with_next(now_ms)
    }

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue.
    pub fn poll_delayed_work(&self, now_ms: u64) -> usize {
        self.core.poll_delayed_work(now_ms)
    }

    /// Execute up to `budget` ready work items inline.
    pub fn run_pending_inline_up_to(&self, budget: usize, barrier: Option<(u64, u64)>) -> usize {
        self.core.run_pending_inline_up_to(budget, barrier)
    }

    /// Deterministic core for inline/worker dispatch at monotonic time `now_ms`.
    pub fn run_pending_inline_at(
        &self,
        budget: usize,
        barrier: Option<(u64, u64)>,
        now_ms: u64,
    ) -> usize {
        self.core.run_pending_inline_at(budget, barrier, now_ms)
    }

    /// Execute up to `budget` ready work items inline in the caller's context.
    pub fn run_pending_inline(&self, budget: usize) -> usize {
        self.core.run_pending_inline(budget)
    }

    /// Cancel a pending or delayed work item without sleeping or joining if running.
    pub fn cancel_work_async(&self, id: WorkId) -> bool {
        self.core.cancel_work_async(id)
    }

    /// Returns `true` if pending or delayed work was cancelled. If already
    /// running, waits for completion and returns `false`. A callback on this
    /// queue returns `false` immediately for running work, including itself.
    pub fn cancel_work_sync(&self, id: WorkId) -> bool {
        self.core.cancel_work_sync(id)
    }

    /// Wait until all immediate items queued before this call AND all pre-barrier
    /// delayed items already due at `cutoff_ms` have completed.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn flush_at(&self, cutoff_ms: u64) -> bool {
        self.core.flush_at(cutoff_ms)
    }

    /// Wait until all immediate and already-due work queued prior to this call finishes.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn flush(&self) -> bool {
        self.core.flush()
    }

    /// Reject new submissions, wait for any concurrent `start_workers()` to finish,
    /// flush all queued work, and stop all backing kthreads.
    /// Returns `false` without waiting or changing the queue from its own callback.
    pub fn drain_and_destroy(&self) -> bool {
        self.core.drain_and_destroy()
    }

    /// Capture point-in-time queue statistics.
    pub fn stats(&self) -> WorkqueueStats {
        self.core.stats()
    }
}

// ============================================================================
// Global System Workqueues & Timer / Soft-Progress Promotion Hooks
// ============================================================================

static SYSTEM_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_HIGHPRI_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_UNBOUND_WQ: Once<Arc<Workqueue>> = Once::new();
static DELAYED_POLL_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Initialize the global system workqueue objects.
///
/// Worker kthreads are lazily spawned in process context on the first submission
/// through ANY of `system_wq`, `system_highpri_wq`, `system_unbound_wq`,
/// `schedule_work`, or `schedule_delayed_work` (failing closed if workers cannot
/// be started).
pub fn init_system_workqueues() -> Result<(), WorkqueueError> {
    let online = cpu_local::max_cpus().clamp(1, 4);

    let sys = Workqueue::try_new_inner(
        WorkqueueConfig {
            name: "kworker/sys",
            flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::MEM_RECLAIM),
            max_workers: online.min(2),
            max_pending: WQ_DEFAULT_MAX_PENDING,
            max_delayed: WQ_DEFAULT_MAX_DELAYED,
            pinned_cpu: None,
        },
        true,
    )?;
    let _ = sys.try_preallocate_pending(8);
    let _ = SYSTEM_WQ.call_once(|| sys);

    let highpri = Workqueue::try_new_inner(
        WorkqueueConfig {
            name: "kworker/hp",
            flags: WorkqueueFlags::UNBOUND
                .union(WorkqueueFlags::HIGHPRI)
                .union(WorkqueueFlags::MEM_RECLAIM),
            max_workers: 1,
            max_pending: 512,
            max_delayed: 256,
            pinned_cpu: None,
        },
        true,
    )?;
    let _ = highpri.try_preallocate_pending(8);
    let _ = SYSTEM_HIGHPRI_WQ.call_once(|| highpri);

    let unbound = Workqueue::try_new_inner(
        WorkqueueConfig {
            name: "kworker/u",
            flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::CPU_INTENSIVE),
            max_workers: online.min(2),
            max_pending: WQ_DEFAULT_MAX_PENDING,
            max_delayed: WQ_DEFAULT_MAX_DELAYED,
            pinned_cpu: None,
        },
        true,
    )?;
    let _ = unbound.try_preallocate_pending(8);
    let _ = SYSTEM_UNBOUND_WQ.call_once(|| unbound);

    Ok(())
}

/// Start backing kernel worker threads for all initialized system workqueues.
pub fn start_system_workqueue_workers() -> usize {
    #[cfg(feature = "host_harness")]
    {
        return 0;
    }
    #[cfg(not(feature = "host_harness"))]
    {
        let mut started = 0usize;
        if let Some(wq) = SYSTEM_WQ.get() {
            started += wq.start_workers().unwrap_or(0);
        }
        if let Some(wq) = SYSTEM_HIGHPRI_WQ.get() {
            started += wq.start_workers().unwrap_or(0);
        }
        if let Some(wq) = SYSTEM_UNBOUND_WQ.get() {
            started += wq.start_workers().unwrap_or(0);
        }
        started
    }
}

/// Ensure the target system workqueue has a live worker executor before
/// accepting a submission. Fails closed if workers cannot be started yet.
#[inline]
fn ensure_system_workers_started(core: &Arc<WorkqueueCore>) -> Result<(), WorkqueueError> {
    if core.workers_started() {
        return Ok(());
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || !crate::scheduler_hook::process_deferred_work_ready()
        {
            return Err(WorkqueueError::NotInitialized);
        }
        let started = core.start_workers()?;
        if started == 0 {
            return Err(WorkqueueError::NotInitialized);
        }
        Ok(())
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        let _ = core;
        Ok(())
    }
}

#[inline]
pub fn system_wq() -> Option<&'static Arc<Workqueue>> {
    SYSTEM_WQ.get()
}

#[inline]
pub fn system_highpri_wq() -> Option<&'static Arc<Workqueue>> {
    SYSTEM_HIGHPRI_WQ.get()
}

#[inline]
pub fn system_unbound_wq() -> Option<&'static Arc<Workqueue>> {
    SYSTEM_UNBOUND_WQ.get()
}

/// Queue a work item on the default global [`system_wq`].
pub fn schedule_work(func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
    let wq = system_wq().ok_or(WorkqueueError::NotInitialized)?;
    wq.queue_work(func, arg)
}

/// Strict non-sleeping, non-blocking, zero-allocation submission onto the
/// prestarted global [`system_wq`], safe for softirq / bottom-half handlers.
pub fn try_schedule_work_nosleep(func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
    let wq = system_wq().ok_or(WorkqueueError::NotInitialized)?;
    wq.try_queue_work_nosleep(func, arg)
}

/// Queue a delayed work item on the default global [`system_wq`].
pub fn schedule_delayed_work(
    func: WorkFn,
    arg: usize,
    delay_ms: u64,
) -> Result<WorkId, WorkqueueError> {
    let wq = system_wq().ok_or(WorkqueueError::NotInitialized)?;
    wq.queue_delayed_work(func, arg, delay_ms)
}

/// Flush all immediate and already-due work currently queued on [`system_wq`].
/// Returns `false` when called from a callback on that queue.
pub fn flush_scheduled_work() -> bool {
    system_wq().is_none_or(|wq| wq.flush())
}

/// Lock-free timer IRQ callback: checks the earliest armed delayed-work deadline
/// and detached-kthread zombie count, arming soft-progress promotion when due.
pub fn workqueue_timer_tick() {
    let next = NEXT_DELAYED_DEADLINE_MS.load(Ordering::Acquire);
    if (next != u64::MAX && time::current_timestamp_ms() >= next) || has_pending_detached_zombies()
    {
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
}

/// Scan all live workqueues in `registry` at explicit monotonic time `now_ms`,
/// pruning dead weak slots and returning the earliest remaining deadline.
fn poll_delayed_registry_at(registry: &Mutex<DelayedWqRegistry>, now_ms: u64) -> Option<u64> {
    let mut live: [Option<Arc<WorkqueueCore>>; MAX_DELAYED_WORKQUEUES] =
        [const { None }; MAX_DELAYED_WORKQUEUES];
    let mut count = 0usize;
    {
        let mut reg = registry.lock();
        for slot in reg.slots.iter_mut() {
            if let Some(weak) = slot {
                if let Some(strong) = weak.upgrade() {
                    if count < MAX_DELAYED_WORKQUEUES {
                        live[count] = Some(strong);
                        count += 1;
                    }
                } else {
                    *slot = None;
                }
            }
        }
    }

    let mut min_remaining = u64::MAX;
    for entry in live.iter().take(count).flatten() {
        let (_, next_opt) = entry.poll_delayed_work_with_next(now_ms);
        if let Some(dl) = next_opt {
            if dl < min_remaining {
                min_remaining = dl;
            }
        }
    }
    if min_remaining != u64::MAX {
        Some(min_remaining)
    } else {
        None
    }
}

/// Drain any deferred worker wakeups armed by IRQ/softirq callers of
/// `try_queue_work_nosleep` strictly in sleepable process context (called from
/// `scheduler_hook::reschedule_if_needed_inner` with IRQs enabled).
pub(crate) fn drain_deferred_workqueue_wakes() {
    if !WORKQUEUE_DEFERRED_WAKES_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut to_wake: [Option<Arc<WorkqueueCore>>; MAX_DELAYED_WORKQUEUES] =
        [const { None }; MAX_DELAYED_WORKQUEUES];
    let mut count = 0usize;
    {
        let mut reg = DELAYED_WQ_REGISTRY.lock();
        for slot in reg.slots.iter_mut() {
            if let Some(weak) = slot {
                if let Some(strong) = weak.upgrade() {
                    if strong.deferred_wake_pending.swap(false, Ordering::AcqRel)
                        && count < MAX_DELAYED_WORKQUEUES
                    {
                        to_wake[count] = Some(strong);
                        count += 1;
                    }
                } else {
                    *slot = None;
                }
            }
        }
    }
    for entry in to_wake.iter().take(count).flatten() {
        entry.wait_q.wake_all();
        crate::wait_key::notify_wait_key(entry.wait_key());
    }
}

/// Soft-progress callback invoked with `IF = 1` under `SoftProgressGuard`.
///
/// - Reaps detached exited kthread zombies safely after their final context switch.
/// - Promotes expired delayed items and wakes worker kthreads (backing off when a
///   full `pending` queue prevents promotion so the syscall fast-path stays clear).
/// - NEVER calls `start_workers()`, `force_reschedule()`, or `kthread_stop()`
///   under `SoftProgressGuard`; worker respawn runs exclusively in the dedicated
///   task-context `kworker/manager` kthread.
pub fn poll_all_delayed_work() {
    // lint-fetch-add: allow
    DELAYED_POLL_CALLS.fetch_add(1, Ordering::Relaxed);
    let _ = drain_detached_kthread_zombies();

    // Fast-path skip on unrelated soft-progress drains (e.g. IOMMU/TTY/net RX)
    // when no delayed work across any queue has reached its deadline yet.
    let earliest = NEXT_DELAYED_DEADLINE_MS.load(Ordering::Acquire);
    if earliest == u64::MAX {
        return;
    }
    let now_ms = time::current_timestamp_ms();
    if now_ms < earliest {
        return;
    }

    NEXT_DELAYED_DEADLINE_MS.store(u64::MAX, Ordering::Release);

    if let Some(min_remaining) = poll_delayed_registry_at(&DELAYED_WQ_REGISTRY, now_ms) {
        publish_earlier_deadline(min_remaining);
        if min_remaining <= now_ms {
            crate::scheduler_hook::request_soft_progress_from_irq();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestAccum {
        total: AtomicUsize,
    }

    struct TestOrderLog {
        items: Mutex<[usize; 8]>,
        idx: AtomicUsize,
    }

    struct RequeueCtx {
        wq: *const Workqueue,
        post_barrier_ran: AtomicBool,
        pre_barrier_ran: AtomicBool,
    }

    fn add_10_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        // lint-fetch-add: allow
        acc.total.fetch_add(10, Ordering::SeqCst);
    }

    fn add_20_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        // lint-fetch-add: allow
        acc.total.fetch_add(20, Ordering::SeqCst);
    }

    fn add_100_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        // lint-fetch-add: allow
        acc.total.fetch_add(100, Ordering::SeqCst);
    }

    fn noop_work(_arg: usize) {}

    fn successor_work(ptr: usize) {
        let ctx = unsafe { &*(ptr as *const RequeueCtx) };
        ctx.post_barrier_ran.store(true, Ordering::SeqCst);
    }

    fn requeue_self_once(ptr: usize) {
        let ctx = unsafe { &*(ptr as *const RequeueCtx) };
        ctx.pre_barrier_ran.store(true, Ordering::SeqCst);
        let wq = unsafe { &*ctx.wq };
        let _ = wq.queue_work(successor_work, ptr);
    }

    fn record_val_11(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
        // lint-fetch-add: allow
        let i = log.idx.fetch_add(1, Ordering::SeqCst);
        let mut guard = log.items.lock();
        if i < guard.len() {
            guard[i] = 11;
        }
    }

    fn record_val_22(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
        // lint-fetch-add: allow
        let i = log.idx.fetch_add(1, Ordering::SeqCst);
        let mut guard = log.items.lock();
        if i < guard.len() {
            guard[i] = 22;
        }
    }

    fn record_val_33(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
        // lint-fetch-add: allow
        let i = log.idx.fetch_add(1, Ordering::SeqCst);
        let mut guard = log.items.lock();
        if i < guard.len() {
            guard[i] = 33;
        }
    }

    #[test]
    fn workqueue_config_validation_rejects_invalid_params() {
        assert_eq!(
            Workqueue::try_new(WorkqueueConfig::unbound("", 1)).err(),
            Some(WorkqueueError::InvalidConfig)
        );
        assert_eq!(
            Workqueue::try_new(WorkqueueConfig::unbound("zero", 0)).err(),
            Some(WorkqueueError::InvalidConfig)
        );
        assert_eq!(
            Workqueue::try_new(WorkqueueConfig::unbound("too_many", WQ_MAX_WORKERS + 1)).err(),
            Some(WorkqueueError::InvalidConfig)
        );
        let bad_ordered = WorkqueueConfig {
            name: "bad_ordered",
            flags: WorkqueueFlags::ORDERED,
            max_workers: 2,
            max_pending: 16,
            max_delayed: 16,
            pinned_cpu: None,
        };
        assert_eq!(
            Workqueue::try_new(bad_ordered).err(),
            Some(WorkqueueError::InvalidConfig)
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn workqueue_callback_refuses_own_waits_without_starting_teardown() {
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        std::thread_local! {
            static QUEUE: Arc<Workqueue> =
                Workqueue::try_new(WorkqueueConfig::ordered("self-wait")).unwrap();
        }

        fn callback(_: usize) {
            QUEUE.with(|wq| {
                let id = wq.core.inner.lock().running[0].unwrap().id;
                assert!(!wq.flush());
                assert!(!wq.flush_at(u64::MAX));
                assert!(!wq.cancel_work_sync(id));
                assert!(!wq.drain_and_destroy());
                assert!(!wq.stats().draining);
                assert!(!wq.core.destroying.load(Ordering::Acquire));
                assert_eq!(wq.core.inner.lock().active_barriers.count, 0);

                // The cutoff excludes this delayed callback. A different host
                // thread with the same simulated CPU/PID can still flush.
                assert!(!wq.flush_at(0));
                std::thread::scope(|s| assert!(s.spawn(|| wq.flush_at(0)).join().unwrap()));
                let pending = wq.queue_work(noop_work, 0).unwrap();
                assert!(wq.cancel_work_sync(pending));
            });
        }

        QUEUE.with(|wq| {
            wq.queue_delayed_work_at(callback, 0, 0, 10).unwrap();
            assert_eq!(wq.run_pending_inline_at(1, None, 10), 1);
            assert!(wq.flush());
            // An outer destroy may itself be dispatching the callback inline.
            wq.queue_work(|_| QUEUE.with(|q| assert!(!q.drain_and_destroy())), 0)
                .unwrap();
            assert!(wq.drain_and_destroy());
            assert_eq!(wq.stats().completed, 2);
            assert_eq!(wq.stats().running, 0);
        });
    }

    #[test]
    fn workqueue_ordered_fifo_execution_and_stats() {
        let log = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let ptr = &log as *const TestOrderLog as usize;

        let wq = Workqueue::try_new(WorkqueueConfig::ordered("test_fifo")).expect("create wq");
        let _ = wq.queue_work(record_val_11, ptr).expect("q1");
        let _ = wq.queue_work(record_val_22, ptr).expect("q2");
        let _ = wq.queue_work(record_val_33, ptr).expect("q3");

        assert_eq!(wq.stats().pending, 3);
        assert_eq!(wq.run_pending_inline(2), 2);
        assert_eq!(wq.stats().pending, 1);
        assert_eq!(wq.stats().completed, 2);

        wq.flush();
        assert_eq!(wq.stats().pending, 0);
        assert_eq!(wq.stats().completed, 3);
        assert_eq!(&log.items.lock()[..3], &[11, 22, 33]);
        wq.drain_and_destroy();
    }

    #[test]
    fn workqueue_delayed_promotion_cancel_and_flush_preserves_future_deadlines() {
        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let ptr = &acc as *const TestAccum as usize;
        let wq = Workqueue::try_new(WorkqueueConfig::unbound("test_delayed", 2)).expect("create");

        let id_early = wq
            .queue_delayed_work_at(add_10_to_ptr, ptr, 1000, 50)
            .expect("d1");
        let id_cancel = wq
            .queue_delayed_work_at(add_100_to_ptr, ptr, 1000, 100)
            .expect("d2");
        let id_future = wq
            .queue_delayed_work_at(add_20_to_ptr, ptr, 1000, 5000)
            .expect("d3");

        assert_eq!(wq.stats().delayed, 3);
        assert!(wq.cancel_work_sync(id_cancel));
        assert!(!wq.cancel_work_sync(id_cancel));
        assert_eq!(wq.stats().delayed, 2);
        assert_eq!(wq.stats().canceled, 1);

        // Even if the future timer (deadline 6000) is promoted into `pending`,
        // a flush with cutoff 1049 must NOT run or block on it.
        let _ = wq.queue_work(add_10_to_ptr, ptr).expect("immediate");
        assert_eq!(wq.poll_delayed_work(6000), 2);
        wq.flush_at(1049);
        assert_eq!(acc.total.load(Ordering::SeqCst), 10);
        assert_eq!(wq.stats().pending, 2);

        // Flush at cutoff 1050 runs id_early (eligible 1050) but still skips id_future (6000).
        wq.flush_at(1050);
        assert_eq!(acc.total.load(Ordering::SeqCst), 20);
        assert_eq!(wq.stats().pending, 1);

        assert!(!wq.cancel_work_sync(id_early));
        assert!(wq.cancel_work_sync(id_future));
        wq.drain_and_destroy();
    }

    #[test]
    fn workqueue_flush_bounds_inline_dispatch_and_handles_full_pending_queue() {
        // Test max_pending = 1 with BOTH a due delayed item and an immediate item
        // that fills the sole pending slot with a post-barrier successor.
        let cfg = WorkqueueConfig {
            name: "test_full_flush",
            flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::ORDERED),
            max_workers: 1,
            max_pending: 1,
            max_delayed: 2,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let ctx = RequeueCtx {
            wq: Arc::as_ptr(&wq),
            post_barrier_ran: AtomicBool::new(false),
            pre_barrier_ran: AtomicBool::new(false),
        };
        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let ctx_ptr = &ctx as *const RequeueCtx as usize;
        let acc_ptr = &acc as *const TestAccum as usize;

        let _ = wq.queue_work(requeue_self_once, ctx_ptr).expect("imm seq1");
        let _ = wq
            .queue_delayed_work_at(add_10_to_ptr, acc_ptr, 100, 50)
            .expect("due seq2");

        // At cutoff 150, seq1 runs and queues post-barrier successor (seq3) into
        // the single pending slot; seq2 must still be dispatched directly from
        // `delayed` into a running slot without running seq3 or deadlocking!
        wq.flush_at(150);
        assert!(ctx.pre_barrier_ran.load(Ordering::SeqCst));
        assert_eq!(acc.total.load(Ordering::SeqCst), 10);
        assert!(!ctx.post_barrier_ran.load(Ordering::SeqCst));
        assert_eq!(wq.stats().pending, 1);

        // Second flush drains the post-barrier successor.
        wq.flush_at(150);
        assert!(ctx.post_barrier_ran.load(Ordering::SeqCst));
        wq.drain_and_destroy();
    }

    #[test]
    fn workqueue_worker_dispatch_prioritizes_earlier_due_delayed_over_successor() {
        let cfg = WorkqueueConfig {
            name: "test_worker_prio",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 2,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let ctx = RequeueCtx {
            wq: Arc::as_ptr(&wq),
            post_barrier_ran: AtomicBool::new(false),
            pre_barrier_ran: AtomicBool::new(false),
        };
        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let ctx_ptr = &ctx as *const RequeueCtx as usize;
        let acc_ptr = &acc as *const TestAccum as usize;

        // seq 1 immediate occupies the sole pending slot; seq 2 is due at t=150.
        let _ = wq.queue_work(requeue_self_once, ctx_ptr).expect("imm seq1");
        let _ = wq
            .queue_delayed_work_at(add_10_to_ptr, acc_ptr, 100, 50)
            .expect("due seq2");

        // Step 1: worker runs seq 1, which fills `pending` with seq 3 (successor).
        assert_eq!(wq.run_pending_inline_at(1, None, 150), 1);
        assert!(ctx.pre_barrier_ran.load(Ordering::SeqCst));
        assert!(!ctx.post_barrier_ran.load(Ordering::SeqCst));
        assert_eq!(acc.total.load(Ordering::SeqCst), 0);

        // Step 2: on the next worker dispatch at t=150, due seq 2 MUST run BEFORE
        // higher-sequence successor seq 3 so a single worker cannot deadlock a flusher.
        assert_eq!(wq.run_pending_inline_at(1, None, 150), 1);
        assert_eq!(acc.total.load(Ordering::SeqCst), 10);
        assert!(!ctx.post_barrier_ran.load(Ordering::SeqCst));

        // Step 3: successor seq 3 runs after seq 2.
        assert_eq!(wq.run_pending_inline_at(1, None, 150), 1);
        assert!(ctx.post_barrier_ran.load(Ordering::SeqCst));
        wq.drain_and_destroy();
    }

    #[test]
    fn workqueue_backpressure_and_drain_rejection() {
        let cfg = WorkqueueConfig {
            name: "test_bounded",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 2,
            max_delayed: 1,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create bounded");
        let id1 = wq.queue_work(noop_work, 0).expect("1");
        let _id2 = wq.queue_work(noop_work, 0).expect("2");
        assert_eq!(wq.queue_work(noop_work, 0), Err(WorkqueueError::QueueFull));
        assert!(wq.cancel_work_sync(id1));
        assert!(wq.queue_work(noop_work, 0).is_ok());

        let _d1 = wq.queue_delayed_work_at(noop_work, 0, 10, 50).expect("d1");
        assert_eq!(
            wq.queue_delayed_work_at(noop_work, 0, 10, 50),
            Err(WorkqueueError::QueueFull)
        );

        wq.drain_and_destroy();
        assert_eq!(wq.queue_work(noop_work, 0), Err(WorkqueueError::Draining));
        assert_eq!(
            wq.queue_delayed_work_at(noop_work, 0, 10, 50),
            Err(WorkqueueError::Draining)
        );
        assert_eq!(wq.stats().pending, 0);
        assert_eq!(wq.stats().delayed, 0);
    }

    #[test]
    fn workqueue_delayed_registry_reports_queue_full() {
        let mut reg = DelayedWqRegistry::new();
        let mut held: alloc::vec::Vec<Arc<WorkqueueCore>> = alloc::vec::Vec::new();
        for _ in 0..MAX_DELAYED_WORKQUEUES {
            let charge_bytes = arc_charge_bytes::<WorkqueueCore>().expect("charge bytes");
            let charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
                .expect("reserve")
                .commit()
                .expect("commit");
            let wq = Arc::new(WorkqueueCore {
                id: alloc_wq_id().expect("id"),
                config: WorkqueueConfig::ordered("reg_test"),
                auto_start_workers: false,
                inner: Mutex::new(WorkqueueInner::new()),
                wait_q: net::WaitQueue::new(HeapClass::Scheduler),
                deferred_wake_pending: AtomicBool::new(false),
                has_delayed_work: AtomicBool::new(false),
                workers_started: AtomicBool::new(false),
                starting_workers: AtomicBool::new(false),
                needs_worker_respawn: AtomicBool::new(false),
                respawn_gen: AtomicU64::new(0),
                respawn_closed: AtomicBool::new(false),
                destroying: AtomicBool::new(false),
                destroyed: AtomicBool::new(false),
                _heap_charge: charge,
            });
            assert_eq!(reg.register(&wq), Ok(()));
            held.push(wq);
        }

        let charge_bytes = arc_charge_bytes::<WorkqueueCore>().expect("charge bytes");
        let charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
            .expect("reserve")
            .commit()
            .expect("commit");
        let extra = Arc::new(WorkqueueCore {
            id: alloc_wq_id().expect("id"),
            config: WorkqueueConfig::ordered("reg_overflow"),
            auto_start_workers: false,
            inner: Mutex::new(WorkqueueInner::new()),
            wait_q: net::WaitQueue::new(HeapClass::Scheduler),
            deferred_wake_pending: AtomicBool::new(false),
            has_delayed_work: AtomicBool::new(false),
            workers_started: AtomicBool::new(false),
            starting_workers: AtomicBool::new(false),
            needs_worker_respawn: AtomicBool::new(false),
            respawn_gen: AtomicU64::new(0),
            respawn_closed: AtomicBool::new(false),
            destroying: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            _heap_charge: charge,
        });
        assert_eq!(reg.register(&extra), Err(WorkqueueError::QueueFull));

        let dropped = held.pop().unwrap();
        let dropped_id = dropped.id();
        drop(dropped);
        reg.unregister_by_id(dropped_id);
        assert_eq!(reg.register(&extra), Ok(()));
    }

    #[test]
    fn workqueue_active_flush_barrier_prioritizes_eligible_work_over_later_due_timer_and_post_barrier(
    ) {
        // Scenario 1: single-worker max_pending = 1. Timer seq=1 (due at 50)
        // queued first, immediate seq=2 queued second. Flush starts at cutoff=10
        // (before timer is due). When worker dispatches at t=60, active barrier
        // (seq=2, cutoff=10) must select immediate seq=2 ahead of timer seq=1.
        let cfg = WorkqueueConfig {
            name: "test_barrier_worker",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let log = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log_ptr = &log as *const TestOrderLog as usize;

        let _t1 = wq
            .queue_delayed_work_at(record_val_11, log_ptr, 0, 50)
            .expect("timer seq=1");
        let _i2 = wq.queue_work(record_val_22, log_ptr).expect("imm seq=2");

        let mut b1_node = BarrierNode::new(
            FlushBarrier {
                seq: 2,
                cutoff_ms: 10,
            },
            None,
        );
        let b1_ptr: *mut BarrierNode = &mut b1_node;
        let b1_guard = FlushBarrierGuard {
            core: &wq.core,
            node: b1_ptr,
        };
        unsafe {
            wq.core.inner.lock().active_barriers.insert(b1_ptr);
        }

        assert_eq!(wq.run_pending_inline_at(1, None, 60), 1);
        assert_eq!(log.items.lock()[0], 22);
        assert!(wq.core.inner.lock().barrier_satisfied(2, 10));

        drop(b1_guard);
        assert_eq!(wq.run_pending_inline_at(1, None, 60), 1);
        assert_eq!(log.items.lock()[1], 11);

        // Scenario 2: already-due pre-barrier timer promoted behind a post-barrier
        // callback in `pending` must still run first under the active flush barrier.
        let cfg2 = WorkqueueConfig {
            name: "test_barrier_promoted",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 4,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq2 = Workqueue::try_new(cfg2).expect("create2");
        let log2 = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log2_ptr = &log2 as *const TestOrderLog as usize;

        let _pre_timer = wq2
            .queue_delayed_work_at(record_val_11, log2_ptr, 0, 10)
            .expect("pre timer seq=1");
        let mut b2_node = BarrierNode::new(
            FlushBarrier {
                seq: 1,
                cutoff_ms: 10,
            },
            None,
        );
        let b2_ptr: *mut BarrierNode = &mut b2_node;
        let b2_guard = FlushBarrierGuard {
            core: &wq2.core,
            node: b2_ptr,
        };
        unsafe {
            wq2.core.inner.lock().active_barriers.insert(b2_ptr);
        }
        let _post_imm = wq2
            .queue_work(record_val_22, log2_ptr)
            .expect("post imm seq=2");
        assert_eq!(wq2.poll_delayed_work(10), 1);

        assert_eq!(wq2.run_pending_inline_at(1, None, 10), 1);
        assert_eq!(log2.items.lock()[0], 11);
        drop(b2_guard);
        assert_eq!(wq2.run_pending_inline_at(1, None, 10), 1);
        assert_eq!(log2.items.lock()[1], 22);
    }

    #[test]
    fn workqueue_inline_flusher_respects_older_active_barrier_and_defers_for_higher_cutoff() {
        // Part A: older active barrier within caller's cutoff -> inline flusher runs it first.
        let cfg = WorkqueueConfig {
            name: "test_inline_older_barrier",
            flags: WorkqueueFlags::ORDERED,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let log = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log_ptr = &log as *const TestOrderLog as usize;

        let _t1 = wq
            .queue_delayed_work_at(record_val_11, log_ptr, 0, 10)
            .expect("timer seq=1");
        let _i2 = wq.queue_work(noop_work, 0).expect("imm seq=2");
        assert_eq!(wq.run_pending_inline_at(1, Some((2, 10)), 10), 1);
        let mut f1_node = BarrierNode::new(
            FlushBarrier {
                seq: 2,
                cutoff_ms: 10,
            },
            None,
        );
        let f1_ptr: *mut BarrierNode = &mut f1_node;
        let flush1_guard = FlushBarrierGuard {
            core: &wq.core,
            node: f1_ptr,
        };
        unsafe {
            wq.core.inner.lock().active_barriers.insert(f1_ptr);
        }
        let _succ3 = wq.queue_work(record_val_22, log_ptr).expect("succ seq=3");

        assert_eq!(wq.run_pending_inline_at(1, Some((3, 10)), 10), 1);
        assert_eq!(log.items.lock()[0], 11);
        assert!(wq.core.inner.lock().barrier_satisfied(2, 10));

        drop(flush1_guard);
        assert_eq!(wq.run_pending_inline_at(1, Some((3, 10)), 10), 1);
        assert_eq!(log.items.lock()[1], 22);

        // Part B: older active barrier at cutoff=100 has timer due at 100; newer
        // flusher at cutoff=50 must defer instead of running seq=2 ahead of it.
        let cfg_b = WorkqueueConfig {
            name: "test_inline_defer_cutoff",
            flags: WorkqueueFlags::ORDERED,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq_b = Workqueue::try_new(cfg_b).expect("create b");
        let log_b = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log_b_ptr = &log_b as *const TestOrderLog as usize;

        let _timer_100 = wq_b
            .queue_delayed_work_at(record_val_11, log_b_ptr, 0, 100)
            .expect("timer seq=1 due 100");
        let mut older_node = BarrierNode::new(
            FlushBarrier {
                seq: 1,
                cutoff_ms: 100,
            },
            None,
        );
        let older_ptr: *mut BarrierNode = &mut older_node;
        let older_guard = FlushBarrierGuard {
            core: &wq_b.core,
            node: older_ptr,
        };
        unsafe {
            wq_b.core.inner.lock().active_barriers.insert(older_ptr);
        }
        let _imm_2 = wq_b
            .queue_work(record_val_22, log_b_ptr)
            .expect("imm seq=2");

        // Newer flusher (seq=2, cutoff=50) MUST defer so ordered slot stays free for older flusher.
        assert_eq!(wq_b.run_pending_inline_at(1, Some((2, 50)), 50), 0);
        // Older flusher (seq=1, cutoff=100) runs timer seq=1 and finishes.
        assert_eq!(wq_b.run_pending_inline_at(1, Some((1, 100)), 100), 1);
        assert_eq!(log_b.items.lock()[0], 11);
        drop(older_guard);
        // Now newer flusher (seq=2, cutoff=50) runs imm seq=2 cleanly.
        assert_eq!(wq_b.run_pending_inline_at(1, Some((2, 50)), 50), 1);
        assert_eq!(log_b.items.lock()[1], 22);
    }

    #[test]
    fn workqueue_unbounded_active_barriers_preserve_distinct_33rd_and_34th_flushers() {
        let cfg = WorkqueueConfig {
            name: "test_34_barriers",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 4,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let log = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log_ptr = &log as *const TestOrderLog as usize;

        let mut nodes = [const {
            BarrierNode::new(
                FlushBarrier {
                    seq: 1,
                    cutoff_ms: 10,
                },
                None,
            )
        }; 34];
        for n in nodes.iter_mut().take(32) {
            unsafe {
                wq.core
                    .inner
                    .lock()
                    .active_barriers
                    .insert(n as *mut BarrierNode);
            }
        }
        // 33rd flusher captures seq=1 (cutoff=10), 34th captures seq=2 (cutoff=20),
        // then post-34th callback seq=3 sits ahead of promoted timer seq=2 in pending.
        let _i1 = wq.queue_work(noop_work, 0).expect("seq=1");
        nodes[32] = BarrierNode::new(
            FlushBarrier {
                seq: 1,
                cutoff_ms: 10,
            },
            None,
        );
        unsafe {
            wq.core
                .inner
                .lock()
                .active_barriers
                .insert(&mut nodes[32] as *mut BarrierNode);
        }

        let _t2 = wq
            .queue_delayed_work_at(record_val_11, log_ptr, 0, 20)
            .expect("due timer seq=2");
        nodes[33] = BarrierNode::new(
            FlushBarrier {
                seq: 2,
                cutoff_ms: 20,
            },
            None,
        );
        unsafe {
            wq.core
                .inner
                .lock()
                .active_barriers
                .insert(&mut nodes[33] as *mut BarrierNode);
        }
        let _post3 = wq
            .queue_work(record_val_22, log_ptr)
            .expect("post imm seq=3");
        assert_eq!(wq.poll_delayed_work(20), 1);

        // First runs seq=1 (33rd barrier), next MUST run seq=2 (34th distinct barrier)
        // ahead of post-barrier seq=3!
        assert_eq!(wq.run_pending_inline_at(1, None, 20), 1);
        assert_eq!(wq.run_pending_inline_at(1, None, 20), 1);
        assert_eq!(log.items.lock()[0], 11);

        {
            let mut inner = wq.core.inner.lock();
            for n in nodes.iter_mut() {
                unsafe {
                    inner.active_barriers.unlink(n as *mut BarrierNode);
                }
            }
            assert_eq!(inner.active_barriers.count, 0);
        }
        assert_eq!(wq.run_pending_inline_at(1, None, 20), 1);
        assert_eq!(log.items.lock()[1], 22);
    }

    #[test]
    fn workqueue_task_frame_teardown_retires_running_barrier_destroy_and_worker() {
        let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let (pcb, ctrl, handle) = crate::kthread::tests::register_test_kthread();
        let worker_pid = handle.pid();
        let orig =
            Workqueue::try_new(WorkqueueConfig::ordered("test_task_teardown")).expect("create");
        let unwrapped = Arc::try_unwrap(orig).ok().expect("sole owner unwrap");
        let wq = Arc::new(unwrapped);

        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let acc_ptr = &acc as *const TestAccum as usize;
        let _ = wq.queue_work(add_10_to_ptr, acc_ptr).expect("queue");

        let mut worker_wq_slot = Some(Arc::clone(&wq.core));
        let mut b_node = BarrierNode::new(
            FlushBarrier {
                seq: 1,
                cutoff_ms: 0,
            },
            Some(worker_pid),
        );

        let core_ptr = Arc::as_ptr(&wq.core);
        let mut f_worker = TaskWqFrame::new(
            core_ptr,
            TaskWqFrameKind::BackingWorker {
                wq_slot: &mut worker_wq_slot as *mut Option<Arc<WorkqueueCore>>,
                worker_pid,
            },
        );
        let mut f_destroy = TaskWqFrame::new(core_ptr, TaskWqFrameKind::DestroyOwner);
        let mut f_barrier = TaskWqFrame::new(
            core_ptr,
            TaskWqFrameKind::FlushBarrier(&mut b_node as *mut BarrierNode),
        );
        let mut f_running =
            TaskWqFrame::new(core_ptr, TaskWqFrameKind::RunningWork(WorkId(999_999)));

        {
            let mut inner = wq.core.inner.lock();
            assert!(inner.workers.try_push(handle).is_ok());
            inner.live_workers = 1;
            wq.core.workers_started.store(true, Ordering::Release);
            wq.core.destroying.store(true, Ordering::Release);
            assert!(inner.insert_running(RunningWork {
                id: WorkId(999_999),
                seq: 1,
                eligible_at_ms: 0,
                runner: WorkRunner::current(),
            }));
            unsafe {
                inner
                    .active_barriers
                    .insert(&mut b_node as *mut BarrierNode);
            }
        }

        // SAFETY: The PCB is never scheduled. All frames and their targets
        // stay on this stack until direct termination drains them in LIFO order.
        unsafe {
            let mut proc = pcb.lock();
            proc.wq_frames.push(&mut f_worker);
            proc.wq_frames.push(&mut f_destroy);
            proc.wq_frames.push(&mut f_barrier);
            proc.wq_frames.push(&mut f_running);
        }
        crate::process::terminate_process(worker_pid, -1);
        assert!(ctrl.is_exited());
        assert!(wq.core.inner.lock().workers.is_empty());
        crate::kthread::drain_detached_kthread_zombies();
        assert!(get_process(worker_pid).is_none());

        assert!(
            worker_wq_slot.is_none(),
            "worker Arc must be released on exit"
        );
        assert!(
            !wq.workers_started(),
            "workers_started must clear when last worker exits"
        );
        assert!(
            wq.core.needs_worker_respawn.load(Ordering::Acquire),
            "orphaned non-draining queue with pending work must request replacement worker"
        );
        assert!(
            !wq.core.destroying.load(Ordering::Acquire),
            "destroying ownership must be recoverable when teardown owner exits"
        );
        {
            let inner = wq.core.inner.lock();
            assert_eq!(inner.running_count, 0);
            assert_eq!(inner.active_barriers.count, 0);
            assert!(!b_node.linked);
            assert!(inner.can_dispatch_now(WorkqueueFlags::ORDERED));
        }
        // Subsequent caller can now complete `drain_and_destroy` and execute queued work.
        wq.drain_and_destroy();
        assert_eq!(acc.total.load(Ordering::SeqCst), 10);
        assert!(wq.core.destroyed.load(Ordering::Acquire));
    }

    #[test]
    fn remote_kthread_terminate_while_on_cpu_defers_wq_retire_until_off_cpu() {
        let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let (pcb, ctrl, handle) = crate::kthread::tests::register_test_kthread();
        let worker_pid = handle.pid();
        let orig = Workqueue::try_new(WorkqueueConfig::ordered("test_remote_on_cpu_teardown"))
            .expect("create");
        let unwrapped = Arc::try_unwrap(orig).ok().expect("sole owner unwrap");
        let wq = unwrapped;

        let mut worker_wq_slot = Some(Arc::clone(&wq.core));
        let core_ptr = Arc::as_ptr(&wq.core);
        let mut f_worker = TaskWqFrame::new(
            core_ptr,
            TaskWqFrameKind::BackingWorker {
                wq_slot: &mut worker_wq_slot as *mut Option<Arc<WorkqueueCore>>,
                worker_pid,
            },
        );
        let mut f_running =
            TaskWqFrame::new(core_ptr, TaskWqFrameKind::RunningWork(WorkId(999_998)));

        {
            let mut inner = wq.core.inner.lock();
            assert!(inner.workers.try_push(handle).is_ok());
            inner.live_workers = 1;
            wq.core.workers_started.store(true, Ordering::Release);
            assert!(inner.insert_running(RunningWork {
                id: WorkId(999_998),
                seq: 1,
                eligible_at_ms: 0,
                runner: WorkRunner::current(),
            }));
        }

        // Simulate a kthread currently executing on a remote CPU (`on_cpu == true`).
        unsafe {
            let mut proc = pcb.lock();
            proc.on_cpu.store(true, Ordering::Release);
            proc.wq_frames.push(&mut f_worker);
            proc.wq_frames.push(&mut f_running);
        }

        crate::process::terminate_process(worker_pid, -1);
        assert!(ctrl.is_exited());
        assert_eq!(pcb.lock().state, crate::process::ProcessState::Zombie);
        // While `on_cpu == true`, stack-pinned `TaskWqFrame`s MUST NOT be retired.
        assert!(
            worker_wq_slot.is_some(),
            "remote kthread frames must not be retired while on_cpu == true"
        );
        assert!(
            !wq.core.inner.lock().workers.is_empty(),
            "workqueue handle must stay attached until worker is off CPU"
        );
        assert!(crate::process::has_deferred_kthread_wq_retires());
        // Draining while still `on_cpu == true` must not touch frames or reap PCB.
        crate::kthread::drain_detached_kthread_zombies();
        assert!(worker_wq_slot.is_some());
        assert!(get_process(worker_pid).is_some());

        // Once `finish_task_switch` clears `on_cpu -> false`, a direct zombie
        // reap MUST STILL be refused while `wq_retire_pending == true` so the
        // kernel stack cannot be freed before `on_task_terminate_proc` completes.
        let worker_gen = pcb.lock().generation;
        pcb.lock().on_cpu.store(false, Ordering::SeqCst);
        assert!(crate::process::is_kthread_wq_retire_pending(
            worker_pid, worker_gen
        ));
        crate::process::cleanup_zombie_with_generation(worker_pid, worker_gen);
        assert!(
            get_process(worker_pid).is_some(),
            "cleanup_zombie must refuse reaping while wq_retire_pending is set"
        );
        assert!(worker_wq_slot.is_some());

        crate::process::wake_deferred_kthread_wq_retires();
        crate::kthread::drain_detached_kthread_zombies();

        assert!(
            worker_wq_slot.is_none(),
            "deferred retirement must clear BackingWorker frame once off CPU"
        );
        assert!(!crate::process::is_kthread_wq_retire_pending(
            worker_pid, worker_gen
        ));
        assert!(wq.core.inner.lock().workers.is_empty());
        assert_eq!(wq.core.inner.lock().running_count, 0);
        assert!(get_process(worker_pid).is_none());
        assert!(!crate::process::has_deferred_kthread_wq_retires());

        wq.drain_and_destroy();
        assert!(wq.core.destroyed.load(Ordering::Acquire));
    }

    #[test]
    fn workqueue_unordered_inline_flusher_uses_spare_slots_despite_older_higher_cutoff() {
        let cfg = WorkqueueConfig {
            name: "test_unordered_spare",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 2,
            max_pending: 4,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let log = TestOrderLog {
            items: Mutex::new([0; 8]),
            idx: AtomicUsize::new(0),
        };
        let log_ptr = &log as *const TestOrderLog as usize;

        let _timer_100 = wq
            .queue_delayed_work_at(record_val_11, log_ptr, 0, 100)
            .expect("timer seq=1 due 100");
        let mut older_node = BarrierNode::new(
            FlushBarrier {
                seq: 1,
                cutoff_ms: 100,
            },
            None,
        );
        let older_ptr: *mut BarrierNode = &mut older_node;
        let older_guard = FlushBarrierGuard {
            core: &wq.core,
            node: older_ptr,
        };
        unsafe {
            wq.core.inner.lock().active_barriers.insert(older_ptr);
        }
        let _imm_2 = wq.queue_work(record_val_22, log_ptr).expect("imm seq=2");

        // Unordered queue has spare slots: newer flusher (seq=2, cutoff=50)
        // must NOT block behind older timer due at 100.
        assert_eq!(wq.run_pending_inline_at(1, Some((2, 50)), 50), 1);
        assert_eq!(log.items.lock()[0], 22);
        drop(older_guard);
    }

    #[test]
    fn workqueue_backpressured_timer_backs_off_and_rearms_when_capacity_frees() {
        let cfg = WorkqueueConfig {
            name: "test_backoff",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 4,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let _p1 = wq.queue_work(noop_work, 0).expect("fill pending");
        let _d1 = wq
            .queue_delayed_work_at(noop_work, 0, 10, 10)
            .expect("queue timer due 20");

        let (promoted, next_dl) = wq.poll_delayed_work_with_next(100);
        assert_eq!(promoted, 0);
        assert_eq!(
            next_dl,
            Some(100 + DELAYED_BACKPRESSURE_BACKOFF_MS),
            "full pending queue must back off past now_ms to avoid syscall safe-point churn"
        );
        assert!(wq.core.inner.lock().delayed_backpressured);

        // Draining the pending slot must clear the backpressure latch and rearm immediately.
        assert_eq!(wq.run_pending_inline_at(1, None, 10), 1);
        assert!(!wq.core.inner.lock().delayed_backpressured);
        let (promoted2, next_dl2) = wq.poll_delayed_work_with_next(100);
        assert_eq!(promoted2, 1);
        assert_eq!(next_dl2, None);
    }

    #[test]
    fn workqueue_submission_after_last_worker_exit_records_durable_respawn_even_when_rewrapped() {
        let orig =
            Workqueue::try_new(WorkqueueConfig::ordered("test_submit_race")).expect("create");
        let unwrapped = Arc::try_unwrap(orig).ok().expect("sole owner unwrap");
        let wq = Arc::new(unwrapped);
        {
            let mut inner = wq.core.inner.lock();
            inner.ever_started_workers = true;
            inner.live_workers = 0;
        }

        let _ = wq.queue_work(noop_work, 0).expect("queue immediate");
        assert!(
            wq.core.needs_worker_respawn.load(Ordering::Acquire),
            "submission observing live_workers==0 must durably request worker respawn"
        );
        assert!(
            has_pending_respawns(),
            "durable RESPAWN_QUEUE must retain the exact rewrapped queue identity"
        );

        // Destruction clears the durable respawn entry cleanly.
        wq.drain_and_destroy();
        assert!(!wq.core.needs_worker_respawn.load(Ordering::Acquire));
    }

    #[test]
    fn workqueue_draining_worker_preserves_handle_for_synchronous_destroy_join() {
        let wq =
            Workqueue::try_new(WorkqueueConfig::ordered("test_drain_preserve")).expect("create");
        {
            let mut inner = wq.core.inner.lock();
            inner.draining = true;
            inner.live_workers = 1;
        }
        wq.core.workers_started.store(true, Ordering::Release);

        // Retiring while `draining == true` must NOT request respawn and must
        // clear `workers_started` cleanly while leaving any stored worker handle
        // intact for `drain_and_destroy` to join.
        wq.core.retire_backing_worker(4242, Some(&wq.core));
        assert!(!wq.workers_started());
        assert!(!wq.core.needs_worker_respawn.load(Ordering::Acquire));
        assert_eq!(wq.core.inner.lock().live_workers, 0);
    }

    #[test]
    fn workqueue_respawn_generation_does_not_clear_newer_request_and_retains_strong_ref() {
        let wq = Workqueue::try_new(WorkqueueConfig::ordered("test_respawn_gen")).expect("create");
        let wq_id = wq.id();
        let weak_core = Arc::downgrade(&wq.core);
        let _ = wq.queue_work(noop_work, 0).expect("queue");

        let gen1 = enqueue_worker_respawn(&wq.core);
        let gen2 = enqueue_worker_respawn(&wq.core);
        assert!(gen2 > gen1);

        // Unregister this fixture from the global timer registry before dropping
        // `wq` so parallel tests scanning `DELAYED_WQ_REGISTRY` cannot transiently
        // upgrade `weak_core` across the final reference assertion.
        DELAYED_WQ_REGISTRY.lock().unregister_by_id(wq_id);

        // Drop the caller's outer Arc<Workqueue>: RESPAWN_QUEUE must still hold
        // a strong Arc<WorkqueueCore> keeping accepted callbacks alive!
        drop(wq);
        assert!(
            weak_core.upgrade().is_some(),
            "RESPAWN_QUEUE must retain strong ownership until recovery or destruction"
        );

        // Acknowledging stale gen1 MUST NOT remove the newer gen2 request!
        assert!(!remove_worker_respawn_if_gen(wq_id, gen1));
        assert!(weak_core.upgrade().is_some());

        // Acknowledging matching gen2 removes the entry and releases the strong ref.
        assert!(remove_worker_respawn_if_gen(wq_id, gen2));
        assert!(weak_core.upgrade().is_none());
    }

    #[test]
    fn workqueue_closed_respawn_cannot_republish_after_drain_and_destroy() {
        let wq =
            Workqueue::try_new(WorkqueueConfig::ordered("test_closed_respawn")).expect("create");
        let wq_id = wq.id();
        let _ = wq.queue_work(noop_work, 0).expect("queue");
        let gen1 = enqueue_worker_respawn(&wq.core);
        assert!(gen1 > 0);

        wq.drain_and_destroy();
        assert!(!wq.core.needs_worker_respawn.load(Ordering::Acquire));
        assert!(
            !RESPAWN_QUEUE
                .lock()
                .iter()
                .flatten()
                .any(|e| e.core.id == wq_id),
            "drain_and_destroy must remove existing respawn slot"
        );

        // Late submitter/worker attempting to enqueue after teardown must be ignored.
        assert_eq!(enqueue_worker_respawn(&wq.core), 0);
        assert!(!wq.core.needs_worker_respawn.load(Ordering::Acquire));
        assert!(
            !RESPAWN_QUEUE
                .lock()
                .iter()
                .flatten()
                .any(|e| e.core.id == wq_id),
            "torn-down queue must never republish into RESPAWN_QUEUE"
        );
    }

    #[test]
    fn workqueue_delayed_registration_survives_arc_try_unwrap_and_rewrap() {
        let cfg = WorkqueueConfig {
            name: "test_move_timer",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 4,
            max_delayed: 1,
            pinned_cpu: None,
        };
        let orig = Workqueue::try_new(cfg).expect("create");
        // Register in a test-local registry BEFORE `Arc::try_unwrap` + rewrap so
        // this test is independent of global `TICK_COUNT` and parallel tests.
        let local_reg = Mutex::new(DelayedWqRegistry::new());
        local_reg
            .lock()
            .register(&orig.core)
            .expect("register local");

        let unwrapped = Arc::try_unwrap(orig).ok().expect("sole owner unwrap");
        let wq = Arc::new(unwrapped);

        // Queue a timer due at tick 1, then scan the local registry at explicit
        // `now_ms = 1`. Because the registry tracks the heap-pinned `WorkqueueCore`,
        // the registration survives `Arc::try_unwrap` + rewrap and promotes the timer.
        let _ = wq
            .queue_delayed_work_at(noop_work, 0, 0, 1)
            .expect("queue delayed 1");
        assert_eq!(poll_delayed_registry_at(&local_reg, 0), Some(1));
        assert_eq!(wq.stats().delayed, 1);
        assert_eq!(poll_delayed_registry_at(&local_reg, 1), None);
        assert_eq!(wq.stats().delayed, 0);
        assert_eq!(wq.stats().pending, 1);

        // Second delayed submission now succeeds (no stale QueueFull).
        let _ = wq
            .queue_delayed_work_at(noop_work, 0, 1_000_000_000, 100)
            .expect("second delayed after promotion");
        local_reg.lock().unregister_by_id(wq.id());
        wq.drain_and_destroy();
    }

    #[test]
    fn workqueue_drain_and_destroy_flushes_future_timestamp_promoted_work() {
        let wq = Workqueue::try_new(WorkqueueConfig::ordered("test_drain_future")).expect("create");
        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let acc_ptr = &acc as *const TestAccum as usize;

        // Queue a timer with a far-future deadline and explicitly promote it into
        // `pending` ahead of the monotonic clock.
        let future_deadline = time::current_timestamp_ms().saturating_add(1_000_000);
        let _ = wq
            .queue_delayed_work_at(add_10_to_ptr, acc_ptr, future_deadline, 1)
            .expect("queue future timer");
        assert_eq!(wq.poll_delayed_work(future_deadline + 1), 1);
        assert_eq!(wq.stats().pending, 1);
        assert_eq!(wq.stats().delayed, 0);

        wq.drain_and_destroy();
        assert_eq!(
            acc.total.load(Ordering::SeqCst),
            10,
            "drain_and_destroy must execute already-promoted work regardless of eligible_at_ms"
        );
        assert_eq!(wq.stats().pending, 0);
        assert_eq!(wq.stats().delayed, 0);
        assert_eq!(wq.stats().running, 0);
        assert_eq!(wq.run_pending_inline(8), 0);
    }

    #[test]
    fn workqueue_min_heap_drains_many_due_timers_with_full_pending_slot() {
        let cfg = WorkqueueConfig {
            name: "test_heap_1024",
            flags: WorkqueueFlags::UNBOUND,
            max_workers: 1,
            max_pending: 1,
            max_delayed: 1024,
            pinned_cpu: None,
        };
        let wq = Workqueue::try_new(cfg).expect("create");
        let acc = TestAccum {
            total: AtomicUsize::new(0),
        };
        let acc_ptr = &acc as *const TestAccum as usize;

        // Enqueue 1,024 timers in reverse deadline order, then fill the sole
        // pending slot with a newer immediate item.
        for i in (1..=1024u64).rev() {
            let _ = wq
                .queue_delayed_work_at(add_10_to_ptr, acc_ptr, 0, i)
                .expect("queue timer");
        }
        let _ = wq.queue_work(add_100_to_ptr, acc_ptr).expect("queue imm");

        assert_eq!(wq.run_pending_inline_at(1024, None, 2000), 1024);
        assert_eq!(acc.total.load(Ordering::SeqCst), 1024 * 10);
        assert_eq!(wq.stats().delayed, 0);
        assert_eq!(wq.stats().pending, 1);

        assert_eq!(wq.run_pending_inline_at(1, None, 2000), 1);
        assert_eq!(acc.total.load(Ordering::SeqCst), 1024 * 10 + 100);
    }

    #[test]
    fn workqueue_owned_wait_queue_wakes_independently_of_poll_pool() {
        let wq = Workqueue::try_new(WorkqueueConfig::ordered("test_wq_waitq")).expect("create");
        let e0 = wq.core.wait_q.wake_epoch();
        let _ = wq.queue_work(noop_work, 0).expect("queue");
        let e1 = wq.core.wait_q.wake_epoch();
        assert_ne!(
            e0, e1,
            "queue_work must wake workqueue-owned WaitQueue independently of PollWaitGuard"
        );
        assert_eq!(wq.run_pending_inline(1), 1);
        let e2 = wq.core.wait_q.wake_epoch();
        assert_ne!(
            e1, e2,
            "work completion must advance workqueue WaitQueue epoch"
        );
    }

    /// Regression test for #445 (`kc-infra-10`): idle workqueue workers and the
    /// respawn manager use a multi-second safety-net timeout instead of polling
    /// every 20 ms / 50 ms, while delayed submissions wake the wait queue and
    /// honor exact sub-second deadlines.
    #[test]
    fn idle_workqueue_and_respawn_manager_avoid_short_polling_timeouts() {
        let wq =
            Workqueue::try_new(WorkqueueConfig::ordered("test_wq_idle_sleep")).expect("create");
        assert_eq!(
            wq.core.next_delayed_wait_ns(1_000),
            WORKER_IDLE_SAFETY_TIMEOUT_NS
        );
        assert!(WORKER_IDLE_SAFETY_TIMEOUT_NS >= 1_000_000_000);

        // Queueing a 500 ms delayed item wakes waiters and sleeps the full 500 ms
        // rather than waking 25 times on a 20 ms polling cap.
        let e0 = wq.core.wait_q.wake_epoch();
        let _ = wq
            .queue_delayed_work_at(noop_work, 0, 1_000, 500)
            .expect("queue 500ms delayed");
        let e1 = wq.core.wait_q.wake_epoch();
        assert_ne!(e0, e1, "delayed enqueue must wake sleeping workers");
        assert_eq!(wq.core.next_delayed_wait_ns(1_000), 500_000_000);

        // An earlier 15 ms delayed item wakes waiters again and narrows the sleep.
        let _ = wq
            .queue_delayed_work_at(noop_work, 0, 1_000, 15)
            .expect("queue 15ms delayed");
        let e2 = wq.core.wait_q.wake_epoch();
        assert_ne!(e1, e2, "earlier delayed enqueue must wake sleeping workers");
        assert_eq!(wq.core.next_delayed_wait_ns(1_000), 15_000_000);
        assert_eq!(wq.core.next_delayed_wait_ns(1_020), 1_000_000);

        // Respawn manager sleeps for seconds when idle and retains 10 ms retry backoff.
        assert_eq!(respawn_manager_wait_ns(false), RESPAWN_MANAGER_IDLE_WAIT_NS);
        assert!(RESPAWN_MANAGER_IDLE_WAIT_NS >= 1_000_000_000);
        assert_eq!(respawn_manager_wait_ns(true), RESPAWN_MANAGER_RETRY_WAIT_NS);
    }

    #[test]
    fn workqueue_try_queue_nosleep_never_starts_workers_or_blocks() {
        let wq = Workqueue::try_new(WorkqueueConfig {
            name: "test_wq_nosleep",
            flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::MEM_RECLAIM),
            max_workers: 1,
            max_pending: 8,
            max_delayed: 4,
            pinned_cpu: None,
        })
        .expect("create");
        // Before workers are started, `try_queue_work_nosleep` MUST fail closed
        // without lazily spawning workers or sleeping.
        assert_eq!(
            wq.try_queue_work_nosleep(noop_work, 0),
            Err(WorkqueueError::NotInitialized)
        );
        assert!(!wq.workers_started());

        // Once workers are marked live, pre-reserved MEM_RECLAIM capacity allows
        // non-blocking, zero-allocation enqueue, rejects cleanly under `inner`
        // lock contention without spinning, and NEVER blocks on `PROCESS_TABLE`
        // (because `wait_q.wake_all()` is deferred to process context).
        wq.core.workers_started.store(true, Ordering::Release);
        wq.core.inner.lock().live_workers = 1;
        {
            let _held = wq.core.inner.lock();
            assert_eq!(
                wq.try_queue_work_nosleep(noop_work, 0),
                Err(WorkqueueError::QueueFull)
            );
        }
        let _wait_key_lock = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let watch_all_keys: [crate::wait_key::WaitKey; 17] =
            core::array::from_fn(|i| crate::wait_key::WaitKey::PerfEvent(77001 + i as u64));
        let poll_guard = crate::wait_key::PollWaitGuard::try_acquire(&watch_all_keys)
            .expect("acquire watch_all poll slot");
        poll_guard.prepare_scan();
        let poll_epoch_before = poll_guard.wake_epoch();
        let epoch_before = wq.core.wait_q.wake_epoch();
        crate::wait_key::reset_poll_lock_attempts_for_test();
        {
            // Hold `PROCESS_TABLE` write lock across `try_queue_work_nosleep`
            // with an active `watch_all` poll waiter installed: if the submit
            // path entered `wait_q.wake_all()` OR `try_notify_wait_key()` ->
            // `wake_poll_slots_for::<true>()` -> `POLL_WAIT_QUEUES[...].wake_all()`,
            // it would hit thread-local `POLL_LOCK_ATTEMPTS` and reach blocking
            // `SOCKET_WAITERS` / `PROCESS_TABLE` locks.
            let _pt_guard = crate::process::PROCESS_TABLE.lock();
            assert!(wq.try_queue_work_nosleep(noop_work, 1).is_ok());
        }
        assert_eq!(
            crate::wait_key::poll_lock_attempts_for_test(),
            0,
            "try_queue_work_nosleep must NOT enter poll-slot wake machinery"
        );
        assert!(
            wq.core.wait_q.wake_epoch() > epoch_before,
            "try_queue_work_nosleep must advance lock-free wait_q epoch immediately"
        );
        assert!(
            wq.core.deferred_wake_pending.load(Ordering::Acquire),
            "try_queue_work_nosleep must arm deferred process-context worker wake"
        );
        drain_deferred_workqueue_wakes();
        assert!(!wq.core.deferred_wake_pending.load(Ordering::Acquire));
        assert!(
            crate::wait_key::poll_lock_attempts_for_test() > 0,
            "process-context deferred wake drain must deliver wait-key wake to watch_all pollers"
        );
        assert!(
            poll_guard.wake_epoch() > poll_epoch_before,
            "process-context deferred wake drain must advance watch_all poll wait-queue epoch"
        );
        assert_eq!(wq.run_pending_inline(8), 1);
    }
}
