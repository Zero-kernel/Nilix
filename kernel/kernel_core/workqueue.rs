//! Concurrency-Managed Kernel Workqueues (`workqueue`)
//!
//! Provides Linux-style deferred work execution built on [`crate::kthread`] and
//! heap-admitted bounded queues (`mm::AdmittedDeque` / `mm::AdmittedVec`):
//! - Dedicated or global system workqueues (`system_wq`, `system_highpri_wq`,
//!   `system_unbound_wq`) backed by kernel worker threads (or cooperative inline
//!   soft-progress fallback before workers are started).
//! - Immediate work (`queue_work`) and timer-driven delayed work
//!   (`queue_delayed_work`), with automatic promotion via [`poll_all_delayed_work`].
//! - Synchronous cancellation (`cancel_work_sync`) and flush barriers (`flush`),
//!   matching Linux `cancel_work_sync()` / `flush_workqueue()` guarantees.
//! - Strict backpressure (`max_pending`, `max_delayed`) and fallible heap admission
//!   so work floods return `Err(WorkqueueError::QueueFull | OutOfMemory)` instead
//!   of panicking the kernel.
//!
//! # Lock Ordering
//!
//! - `Workqueue::inner` is a **strict leaf spinlock**: it is NEVER held while
//!   executing a work callback, calling `notify_wait_key`, waking kthreads, or
//!   waiting in `flush()` / `cancel_work_sync()`.
//! - `DELAYED_WQ_REGISTRY` is a **strict leaf spinlock**: `poll_all_delayed_work`
//!   snapshots live `Arc<Workqueue>`s into a fixed stack array, releases the lock,
//!   and polls each queue independently.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, Once};

use crate::kthread::{
    kthread_run_with_options, kthread_should_stop, kthread_stop, KthreadError, KthreadHandle,
    KTHREAD_DEFAULT_PRIORITY, KTHREAD_HIGHPRI_PRIORITY,
};
use crate::time;
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};

/// Maximum number of worker kthreads per workqueue.
pub const WQ_MAX_WORKERS: usize = 16;

/// Default maximum pending immediate work items per workqueue.
pub const WQ_DEFAULT_MAX_PENDING: usize = 1024;

/// Default maximum pending delayed work items per workqueue.
pub const WQ_DEFAULT_MAX_DELAYED: usize = 512;

/// Maximum workqueues tracked for timer-driven delayed work polling.
const MAX_DELAYED_WORKQUEUES: usize = 32;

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
    /// Workers run at elevated kernel priority.
    pub const HIGHPRI: Self = Self(1 << 1);
    /// Work items may consume substantial CPU time.
    pub const CPU_INTENSIVE: Self = Self(1 << 2);
    /// Workqueue participates in memory reclaim and reserves at least one rescuer worker.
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

#[derive(Clone, Copy)]
struct RunningWork {
    id: WorkId,
    seq: u64,
}

struct WorkqueueInner {
    pending: AdmittedDeque<PendingWork>,
    delayed: AdmittedVec<DelayedWork>,
    running: AdmittedVec<RunningWork>,
    workers: AdmittedVec<KthreadHandle>,
    next_seq: u64,
    completed: u64,
    canceled: u64,
    draining: bool,
}

impl WorkqueueInner {
    fn new() -> Self {
        Self {
            pending: AdmittedDeque::new(HeapClass::Scheduler),
            delayed: AdmittedVec::new(HeapClass::Scheduler),
            running: AdmittedVec::new(HeapClass::Scheduler),
            workers: AdmittedVec::new(HeapClass::Scheduler),
            next_seq: 0,
            completed: 0,
            canceled: 0,
            draining: false,
        }
    }

    /// True if all items with `seq <= barrier_seq` have finished (neither pending,
    /// nor delayed, nor currently running).
    fn barrier_satisfied(&self, barrier_seq: u64) -> bool {
        !self.pending.iter().any(|w| w.seq <= barrier_seq)
            && !self.delayed.iter().any(|w| w.seq <= barrier_seq)
            && !self.running.iter().any(|w| w.seq <= barrier_seq)
    }

    fn is_running(&self, id: WorkId) -> bool {
        self.running.iter().any(|w| w.id == id)
    }
}

/// A concurrency-managed kernel workqueue.
pub struct Workqueue {
    id: u64,
    config: WorkqueueConfig,
    inner: Mutex<WorkqueueInner>,
    workers_started: AtomicBool,
    _heap_charge: HeapCharge,
}

static NEXT_WQ_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WORK_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_wq_id() -> u64 {
    loop {
        let id = NEXT_WQ_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

#[inline]
fn alloc_work_id() -> WorkId {
    loop {
        let id = NEXT_WORK_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return WorkId(id);
        }
    }
}

struct DelayedWqRegistry {
    slots: [Option<Weak<Workqueue>>; MAX_DELAYED_WORKQUEUES],
}

impl DelayedWqRegistry {
    const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_DELAYED_WORKQUEUES],
        }
    }

    fn register(&mut self, wq: &Arc<Workqueue>) {
        let mut free_slot: Option<usize> = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Some(existing) => {
                    if let Some(strong) = existing.upgrade() {
                        if Arc::ptr_eq(&strong, wq) {
                            return;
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
        if let Some(idx) = free_slot {
            self.slots[idx] = Some(Arc::downgrade(wq));
        }
    }
}

static DELAYED_WQ_REGISTRY: Mutex<DelayedWqRegistry> = Mutex::new(DelayedWqRegistry::new());
static WORKER_PASS_TABLE: Mutex<[Option<Arc<Workqueue>>; MAX_DELAYED_WORKQUEUES]> =
    Mutex::new([const { None }; MAX_DELAYED_WORKQUEUES]);

/// Worker kthread main loop for a [`Workqueue`].
fn workqueue_worker_main(slot_idx: usize) -> i32 {
    let wq = {
        let table = WORKER_PASS_TABLE.lock();
        table.get(slot_idx).and_then(|s| s.as_ref().cloned())
    };
    let Some(wq) = wq else {
        return -1;
    };

    let key = wq.wait_key();
    let guard = PollWaitGuard::try_acquire(&[key]);

    while !kthread_should_stop() {
        let _ = wq.poll_delayed_work(time::current_timestamp_ms());

        let executed = wq.run_pending_inline(8);
        if executed > 0 {
            continue;
        }

        if wq.is_draining_and_empty() {
            break;
        }

        if let Some(ref g) = guard {
            g.prepare_scan();
            if kthread_should_stop() || wq.has_ready_work() {
                continue;
            }
            let wait_ns = wq.next_delayed_wait_ns(time::current_timestamp_ms());
            let _ = g.wait_with_timeout(Some(wait_ns));
        } else {
            crate::force_reschedule();
        }
    }

    0
}

impl Workqueue {
    /// Allocate a new [`Workqueue`] without spawning worker kthreads yet.
    ///
    /// Call [`Workqueue::start_workers`] once the scheduler is active, or drive
    /// work deterministically via [`Workqueue::run_pending_inline`].
    pub fn try_new(config: WorkqueueConfig) -> Result<Arc<Self>, WorkqueueError> {
        config.validate()?;
        let charge_bytes = arc_charge_bytes::<Self>().map_err(|_| WorkqueueError::OutOfMemory)?;
        let heap_charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
            .map_err(|_| WorkqueueError::OutOfMemory)?
            .commit()
            .map_err(|_| WorkqueueError::OutOfMemory)?;
        let wq = Arc::new(Self {
            id: alloc_wq_id(),
            config,
            inner: Mutex::new(WorkqueueInner::new()),
            workers_started: AtomicBool::new(false),
            _heap_charge: heap_charge,
        });
        DELAYED_WQ_REGISTRY.lock().register(&wq);
        Ok(wq)
    }

    /// Spawn up to `config.max_workers` backing kernel threads for this workqueue.
    pub fn start_workers(self: &Arc<Self>) -> Result<usize, WorkqueueError> {
        if self.workers_started.swap(true, Ordering::AcqRel) {
            return Ok(self.inner.lock().workers.len());
        }

        // Pre-reserve worker handle storage BEFORE spawning any kthread so no
        // spawned handle can ever be lost to an OOM push failure.
        {
            let mut inner = self.inner.lock();
            if inner.draining {
                self.workers_started.store(false, Ordering::Release);
                return Err(WorkqueueError::Draining);
            }
            if inner.workers.try_reserve(self.config.max_workers).is_err() {
                self.workers_started.store(false, Ordering::Release);
                return Err(WorkqueueError::OutOfMemory);
            }
        }

        let pass_slot = {
            let mut table = WORKER_PASS_TABLE.lock();
            let mut chosen = None;
            for (idx, slot) in table.iter_mut().enumerate() {
                if slot.is_none() {
                    *slot = Some(Arc::clone(self));
                    chosen = Some(idx);
                    break;
                }
            }
            chosen
        };
        let Some(pass_slot) = pass_slot else {
            self.workers_started.store(false, Ordering::Release);
            return Err(WorkqueueError::QueueFull);
        };

        let priority = if self.config.flags.contains(WorkqueueFlags::HIGHPRI) {
            KTHREAD_HIGHPRI_PRIORITY
        } else {
            KTHREAD_DEFAULT_PRIORITY
        };

        let mut spawned = 0usize;
        for _ in 0..self.config.max_workers {
            let handle = match kthread_run_with_options(
                self.config.name,
                priority,
                self.config.pinned_cpu,
                workqueue_worker_main,
                pass_slot,
            ) {
                Ok(h) => h,
                Err(err) => {
                    if spawned == 0 {
                        WORKER_PASS_TABLE.lock()[pass_slot] = None;
                        self.workers_started.store(false, Ordering::Release);
                        return Err(WorkqueueError::KthreadFailed(err));
                    }
                    break;
                }
            };
            let push_res = self.inner.lock().workers.push_reserved(handle);
            if let Err(untracked) = push_res {
                let _ = kthread_stop(untracked);
                break;
            }
            spawned += 1;
        }

        Ok(spawned)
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
    pub fn workers_started(&self) -> bool {
        self.workers_started.load(Ordering::Acquire)
    }

    #[inline]
    fn has_ready_work(&self) -> bool {
        !self.inner.lock().pending.is_empty()
    }

    #[inline]
    fn is_draining_and_empty(&self) -> bool {
        let g = self.inner.lock();
        g.draining && g.pending.is_empty() && g.delayed.is_empty()
    }

    fn next_delayed_wait_ns(&self, now_ms: u64) -> u64 {
        const DEFAULT_IDLE_NS: u64 = 20_000_000;
        let g = self.inner.lock();
        let Some(min_deadline) = g.delayed.iter().map(|d| d.deadline_ms).min() else {
            return DEFAULT_IDLE_NS;
        };
        let delta_ms = min_deadline.saturating_sub(now_ms);
        if delta_ms == 0 {
            1_000_000
        } else {
            delta_ms.saturating_mul(1_000_000).min(DEFAULT_IDLE_NS)
        }
    }

    /// Enqueue an immediate work item. Fallible under backpressure or heap exhaustion.
    pub fn queue_work(&self, func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
        let id = alloc_work_id();
        {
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
                .try_push_back(PendingWork { id, seq, func, arg })
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }
        notify_wait_key(self.wait_key());
        Ok(id)
    }

    /// Enqueue a delayed work item to become runnable at `now_ms + delay_ms`.
    pub fn queue_delayed_work_at(
        &self,
        func: WorkFn,
        arg: usize,
        now_ms: u64,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        if delay_ms == 0 {
            return self.queue_work(func, arg);
        }
        let id = alloc_work_id();
        let deadline_ms = now_ms.saturating_add(delay_ms);
        {
            let mut inner = self.inner.lock();
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if self.config.max_delayed == 0 || inner.delayed.len() >= self.config.max_delayed {
                return Err(WorkqueueError::QueueFull);
            }
            inner.next_seq = inner.next_seq.saturating_add(1);
            let seq = inner.next_seq;
            inner
                .delayed
                .try_push(DelayedWork {
                    id,
                    seq,
                    deadline_ms,
                    func,
                    arg,
                })
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }
        notify_wait_key(self.wait_key());
        Ok(id)
    }

    /// Enqueue a delayed work item relative to the current monotonic clock.
    pub fn queue_delayed_work(
        &self,
        func: WorkFn,
        arg: usize,
        delay_ms: u64,
    ) -> Result<WorkId, WorkqueueError> {
        self.queue_delayed_work_at(func, arg, time::current_timestamp_ms(), delay_ms)
    }

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue.
    ///
    /// Returns the number of promoted items.
    pub fn poll_delayed_work(&self, now_ms: u64) -> usize {
        let mut promoted = 0usize;
        {
            let mut inner = self.inner.lock();
            let mut idx = 0usize;
            while idx < inner.delayed.len() {
                if inner
                    .delayed
                    .get(idx)
                    .is_some_and(|d| d.deadline_ms <= now_ms)
                {
                    if inner.pending.len() >= self.config.max_pending {
                        break;
                    }
                    let d = *inner.delayed.get(idx).unwrap();
                    if inner
                        .pending
                        .try_push_back(PendingWork {
                            id: d.id,
                            seq: d.seq,
                            func: d.func,
                            arg: d.arg,
                        })
                        .is_err()
                    {
                        break;
                    }
                    let _ = inner.delayed.remove(idx);
                    promoted += 1;
                } else {
                    idx += 1;
                }
            }
        }
        if promoted > 0 {
            notify_wait_key(self.wait_key());
        }
        promoted
    }

    /// Execute up to `budget` ready work items inline in the caller's context.
    ///
    /// Strictly respects `ORDERED` serialization, pre-reserves `running` before
    /// popping from `pending`, and drops `inner` before invoking each callback.
    pub fn run_pending_inline(&self, budget: usize) -> usize {
        let mut executed = 0usize;
        for _ in 0..budget {
            let item = {
                let mut inner = self.inner.lock();
                let ordered_busy = self.config.flags.contains(WorkqueueFlags::ORDERED)
                    && !inner.running.is_empty();
                if ordered_busy || inner.pending.is_empty() || inner.running.try_reserve(1).is_err()
                {
                    None
                } else if let Some(work) = inner.pending.pop_front_retaining_capacity() {
                    let _ = inner.running.push_reserved(RunningWork {
                        id: work.id,
                        seq: work.seq,
                    });
                    Some(work)
                } else {
                    None
                }
            };

            let Some(work) = item else {
                break;
            };

            // Invoke callback strictly outside all workqueue locks.
            (work.func)(work.arg);

            {
                let mut inner = self.inner.lock();
                if let Some(pos) = inner.running.iter().position(|r| r.id == work.id) {
                    let _ = inner.running.remove_retaining_capacity(pos);
                }
                inner.completed = inner.completed.saturating_add(1);
            }
            notify_wait_key(self.wait_key());
            executed += 1;
        }
        executed
    }

    /// Cancel a pending or delayed work item, or wait if it is already executing.
    ///
    /// Matches Linux `cancel_work_sync`:
    /// - Returns `true` if the item was removed before execution started.
    /// - Returns `false` if the item was not pending (either already finished or
    ///   currently running; if currently running, blocks until it completes).
    pub fn cancel_work_sync(&self, id: WorkId) -> bool {
        let mut was_running = false;
        {
            let mut inner = self.inner.lock();
            if let Some(pos) = inner.pending.iter().position(|w| w.id == id) {
                let _ = inner.pending.remove_retaining_capacity(pos);
                inner.canceled = inner.canceled.saturating_add(1);
                drop(inner);
                notify_wait_key(self.wait_key());
                return true;
            }
            if let Some(pos) = inner.delayed.iter().position(|w| w.id == id) {
                let _ = inner.delayed.remove(pos);
                inner.canceled = inner.canceled.saturating_add(1);
                drop(inner);
                notify_wait_key(self.wait_key());
                return true;
            }
            if inner.is_running(id) {
                was_running = true;
            }
        }

        if was_running {
            let key = self.wait_key();
            let guard = PollWaitGuard::try_acquire(&[key]);
            while self.inner.lock().is_running(id) {
                if let Some(ref g) = guard {
                    g.prepare_scan();
                    if !self.inner.lock().is_running(id) {
                        break;
                    }
                    let _ = g.wait_with_timeout(Some(5_000_000));
                } else {
                    crate::force_reschedule();
                }
            }
        }

        false
    }

    /// Wait until all work items queued prior to this call have completed.
    ///
    /// If no worker kthreads are running (e.g. early boot or hosted tests),
    /// drives pending work inline to guarantee forward progress.
    pub fn flush(&self) {
        let barrier_seq = self.inner.lock().next_seq;
        if barrier_seq == 0 {
            return;
        }
        let key = self.wait_key();
        let guard = PollWaitGuard::try_acquire(&[key]);
        loop {
            if self.inner.lock().barrier_satisfied(barrier_seq) {
                return;
            }
            if !self.workers_started.load(Ordering::Acquire) {
                let _ = self.poll_delayed_work(u64::MAX);
                if self.run_pending_inline(16) == 0
                    && self.inner.lock().barrier_satisfied(barrier_seq)
                {
                    return;
                }
                continue;
            }
            if let Some(ref g) = guard {
                g.prepare_scan();
                if self.inner.lock().barrier_satisfied(barrier_seq) {
                    return;
                }
                let _ = g.wait_with_timeout(Some(5_000_000));
            } else {
                crate::force_reschedule();
            }
        }
    }

    /// Reject new submissions, flush all queued work, and stop all backing kthreads.
    pub fn drain_and_destroy(&self) {
        {
            let mut inner = self.inner.lock();
            inner.draining = true;
            let delayed_canceled = inner.delayed.len() as u64;
            inner.delayed.clear();
            inner.canceled = inner.canceled.saturating_add(delayed_canceled);
        }
        notify_wait_key(self.wait_key());
        self.flush();

        // Extract worker handles outside the lock before calling kthread_stop.
        let mut workers = AdmittedVec::new(HeapClass::Scheduler);
        {
            let mut inner = self.inner.lock();
            core::mem::swap(&mut workers, &mut inner.workers);
        }
        while let Some(handle) = workers.pop() {
            let _ = kthread_stop(handle);
        }

        let mut table = WORKER_PASS_TABLE.lock();
        for slot in table.iter_mut() {
            if slot.as_ref().is_some_and(|w| w.id == self.id) {
                *slot = None;
            }
        }
        self.workers_started.store(false, Ordering::Release);
    }

    /// Capture point-in-time queue statistics.
    pub fn stats(&self) -> WorkqueueStats {
        let inner = self.inner.lock();
        WorkqueueStats {
            pending: inner.pending.len(),
            delayed: inner.delayed.len(),
            running: inner.running.len(),
            workers: inner.workers.len(),
            submitted: inner.next_seq,
            completed: inner.completed,
            canceled: inner.canceled,
            draining: inner.draining,
        }
    }
}

// ============================================================================
// Global System Workqueues & Timer Polling Hook
// ============================================================================

static SYSTEM_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_HIGHPRI_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_UNBOUND_WQ: Once<Arc<Workqueue>> = Once::new();
static DELAYED_POLL_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Initialize the global system workqueue objects.
///
/// Worker kthreads are NOT eagerly spawned during early boot so PID-1
/// reservation for Ring-3 init remains undisturbed; pending work is still
/// progressed via [`poll_all_delayed_work`] until callers invoke
/// [`Workqueue::start_workers`] (or [`start_system_workqueue_workers`]).
pub fn init_system_workqueues() -> Result<(), WorkqueueError> {
    let online = cpu_local::max_cpus().clamp(1, 4);

    let sys = Workqueue::try_new(WorkqueueConfig {
        name: "kworker/sys",
        flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::MEM_RECLAIM),
        max_workers: online.min(2),
        max_pending: WQ_DEFAULT_MAX_PENDING,
        max_delayed: WQ_DEFAULT_MAX_DELAYED,
        pinned_cpu: None,
    })?;
    let _ = SYSTEM_WQ.call_once(|| sys);

    let highpri = Workqueue::try_new(WorkqueueConfig {
        name: "kworker/hp",
        flags: WorkqueueFlags::UNBOUND
            .union(WorkqueueFlags::HIGHPRI)
            .union(WorkqueueFlags::MEM_RECLAIM),
        max_workers: 1,
        max_pending: 512,
        max_delayed: 256,
        pinned_cpu: None,
    })?;
    let _ = SYSTEM_HIGHPRI_WQ.call_once(|| highpri);

    let unbound = Workqueue::try_new(WorkqueueConfig {
        name: "kworker/u",
        flags: WorkqueueFlags::UNBOUND.union(WorkqueueFlags::CPU_INTENSIVE),
        max_workers: online.min(2),
        max_pending: WQ_DEFAULT_MAX_PENDING,
        max_delayed: WQ_DEFAULT_MAX_DELAYED,
        pinned_cpu: None,
    })?;
    let _ = SYSTEM_UNBOUND_WQ.call_once(|| unbound);

    Ok(())
}

/// Start backing kernel worker threads for all initialized system workqueues.
///
/// Must be called with interrupts enabled (`IF=1`) after Ring-3 init PID setup.
pub fn start_system_workqueue_workers() -> usize {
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

/// Queue a delayed work item on the default global [`system_wq`].
pub fn schedule_delayed_work(
    func: WorkFn,
    arg: usize,
    delay_ms: u64,
) -> Result<WorkId, WorkqueueError> {
    let wq = system_wq().ok_or(WorkqueueError::NotInitialized)?;
    wq.queue_delayed_work(func, arg, delay_ms)
}

/// Flush all work currently queued on [`system_wq`].
pub fn flush_scheduled_work() {
    if let Some(wq) = system_wq() {
        wq.flush();
    }
}

/// Soft-progress callback invoked periodically with `IF = 1` to promote expired
/// delayed work across all live workqueues (and cooperatively drain bounded
/// batches on workqueues whose dedicated worker kthreads are not yet started).
pub fn poll_all_delayed_work() {
    DELAYED_POLL_CALLS.fetch_add(1, Ordering::Relaxed);
    let now_ms = time::current_timestamp_ms();

    let mut live: [Option<Arc<Workqueue>>; MAX_DELAYED_WORKQUEUES] =
        [const { None }; MAX_DELAYED_WORKQUEUES];
    let mut count = 0usize;
    {
        let mut reg = DELAYED_WQ_REGISTRY.lock();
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

    for entry in live.iter().take(count).flatten() {
        let _ = entry.poll_delayed_work(now_ms);
        if !entry.workers_started() {
            let _ = entry.run_pending_inline(4);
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

    fn add_10_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        acc.total.fetch_add(10, Ordering::SeqCst);
    }

    fn add_20_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        acc.total.fetch_add(20, Ordering::SeqCst);
    }

    fn add_100_to_ptr(ptr: usize) {
        let acc = unsafe { &*(ptr as *const TestAccum) };
        acc.total.fetch_add(100, Ordering::SeqCst);
    }

    fn noop_work(_arg: usize) {}

    fn record_val_11(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
        let i = log.idx.fetch_add(1, Ordering::SeqCst);
        let mut guard = log.items.lock();
        if i < guard.len() {
            guard[i] = 11;
        }
    }

    fn record_val_22(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
        let i = log.idx.fetch_add(1, Ordering::SeqCst);
        let mut guard = log.items.lock();
        if i < guard.len() {
            guard[i] = 22;
        }
    }

    fn record_val_33(ptr: usize) {
        let log = unsafe { &*(ptr as *const TestOrderLog) };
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
    }

    #[test]
    fn workqueue_delayed_promotion_and_cancel_sync() {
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
        let id_late = wq
            .queue_delayed_work_at(add_20_to_ptr, ptr, 1000, 200)
            .expect("d3");

        assert_eq!(wq.stats().delayed, 3);
        assert!(wq.cancel_work_sync(id_cancel));
        assert!(!wq.cancel_work_sync(id_cancel));
        assert_eq!(wq.stats().delayed, 2);
        assert_eq!(wq.stats().canceled, 1);

        assert_eq!(wq.poll_delayed_work(1049), 0);
        assert_eq!(wq.poll_delayed_work(1050), 1);
        assert_eq!(wq.run_pending_inline(4), 1);
        assert_eq!(acc.total.load(Ordering::SeqCst), 10);

        assert!(!wq.cancel_work_sync(id_early));
        assert_eq!(wq.poll_delayed_work(1200), 1);
        assert_eq!(wq.run_pending_inline(4), 1);
        assert_eq!(acc.total.load(Ordering::SeqCst), 30);
        assert!(!wq.cancel_work_sync(id_late));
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
}
