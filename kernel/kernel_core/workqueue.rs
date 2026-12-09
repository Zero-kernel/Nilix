//! Concurrency-Managed Kernel Workqueues (`workqueue`)
//!
//! Provides Linux-style deferred work execution built on [`crate::kthread`] and
//! heap-admitted bounded queues (`mm::AdmittedDeque` / `mm::AdmittedVec`):
//! - Dedicated or global system workqueues (`system_wq`, `system_highpri_wq`,
//!   `system_unbound_wq`) backed by kernel worker threads (lazily spawned in
//!   task context on first submission through ANY global handle with fail-closed
//!   startup propagation so callbacks never execute under `SoftProgressGuard`).
//! - Immediate work (`queue_work`) and timer-driven delayed work
//!   (`queue_delayed_work`), with a lock-free timer hook ([`workqueue_timer_tick`])
//!   arming soft-progress promotion ([`poll_all_delayed_work`]), O(N) single-pass
//!   timer compaction, and `fetch_min` deadline merging.
//! - Zero-allocation dispatch bookkeeping: running slots live in a fixed inline
//!   array (`[Option<RunningWork>; WQ_MAX_WORKERS + 1]`) so `WQ_MEM_RECLAIM`
//!   callbacks can always be dispatched even under heap exhaustion.
//! - Synchronous cancellation (`cancel_work_sync`) and sequence+deadline-bounded
//!   flush barriers (`flush`) that preserve un-expired future timers even if
//!   promoted concurrently, never execute post-barrier successors, and dispatch
//!   due pre-barrier timers directly into running slots if `pending` is full.
//!
//! # Lock Ordering
//!
//! - `Workqueue::inner` is a **strict leaf spinlock**: it is NEVER held while
//!   executing a work callback, calling `notify_wait_key`, waking/spawning/stopping
//!   kthreads, or waiting in `flush()` / `cancel_work_sync()`.
//! - `DELAYED_WQ_REGISTRY` and `WORKER_PASS_TABLE` are **strict leaf spinlocks**.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, Once};

use crate::kthread::{
    drain_detached_kthread_zombies, has_pending_detached_zombies, kthread_run_with_options,
    kthread_should_stop, kthread_stop, wait_uninterruptible_step, KthreadError, KthreadHandle,
    KTHREAD_DEFAULT_PRIORITY, KTHREAD_HIGHPRI_PRIORITY,
};
use crate::time;
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};

/// Maximum number of worker kthreads per workqueue.
pub const WQ_MAX_WORKERS: usize = 16;

/// Fixed inline capacity for simultaneously active work items (zero heap alloc at dispatch).
const MAX_RUNNING_SLOTS: usize = WQ_MAX_WORKERS + 1;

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

#[derive(Clone, Copy)]
struct RunningWork {
    id: WorkId,
    seq: u64,
    eligible_at_ms: u64,
}

struct WorkqueueInner {
    pending: AdmittedDeque<PendingWork>,
    delayed: AdmittedVec<DelayedWork>,
    /// Fixed inline running table so dispatch NEVER allocates heap memory
    /// (essential for `WQ_MEM_RECLAIM` forward progress under OOM).
    running: [Option<RunningWork>; MAX_RUNNING_SLOTS],
    running_count: usize,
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
            running: [None; MAX_RUNNING_SLOTS],
            running_count: 0,
            workers: AdmittedVec::new(HeapClass::Scheduler),
            next_seq: 0,
            completed: 0,
            canceled: 0,
            draining: false,
        }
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
    fn has_dispatchable_work(&self, flags: WorkqueueFlags) -> bool {
        !self.pending.is_empty() && self.can_dispatch_now(flags)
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

    fn remove_running(&mut self, id: WorkId) {
        for slot in self.running.iter_mut() {
            if slot.is_some_and(|r| r.id == id) {
                *slot = None;
                self.running_count = self.running_count.saturating_sub(1);
                return;
            }
        }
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

    fn is_running(&self, id: WorkId) -> bool {
        self.running.iter().flatten().any(|w| w.id == id)
    }

    fn earliest_delayed_deadline(&self) -> Option<u64> {
        self.delayed.iter().map(|d| d.deadline_ms).min()
    }
}

/// A concurrency-managed kernel workqueue.
pub struct Workqueue {
    id: u64,
    config: WorkqueueConfig,
    /// True for global system queues (`system_wq`, `system_highpri_wq`, `system_unbound_wq`)
    /// so any submission through those handles automatically guarantees live workers.
    auto_start_workers: bool,
    inner: Mutex<WorkqueueInner>,
    workers_started: AtomicBool,
    starting_workers: AtomicBool,
    /// Serializes concurrent `drain_and_destroy()` callers through final worker join.
    destroying: AtomicBool,
    destroyed: AtomicBool,
    _heap_charge: HeapCharge,
}

static NEXT_WQ_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WORK_ID: AtomicU64 = AtomicU64::new(1);

/// Earliest known delayed-work deadline across all registered workqueues
/// (`u64::MAX` when no delayed work is armed). Read lock-free from timer IRQ.
static NEXT_DELAYED_DEADLINE_MS: AtomicU64 = AtomicU64::new(u64::MAX);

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
    slots: [Option<Weak<Workqueue>>; MAX_DELAYED_WORKQUEUES],
}

impl DelayedWqRegistry {
    const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_DELAYED_WORKQUEUES],
        }
    }

    fn register(&mut self, wq: &Arc<Workqueue>) -> Result<(), WorkqueueError> {
        let mut free_slot: Option<usize> = None;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Some(existing) => {
                    if let Some(strong) = existing.upgrade() {
                        if Arc::ptr_eq(&strong, wq) {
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
        self.slots[idx] = Some(Arc::downgrade(wq));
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
    let mut guard = PollWaitGuard::try_acquire(&[key]);

    while !kthread_should_stop() {
        let _ = wq.poll_delayed_work(time::current_timestamp_ms());

        let executed = wq.run_pending_inline(8);
        if executed > 0 {
            crate::scheduler_hook::cond_resched();
            continue;
        }

        if wq.is_draining_and_empty() {
            break;
        }

        if guard.is_none() {
            guard = PollWaitGuard::try_acquire(&[key]);
        }

        if let Some(ref g) = guard {
            g.prepare_scan();
            // Use the exact same dispatchability predicate as dequeue so an
            // ORDERED worker yields/sleeps while an inline caller holds the slot.
            if kthread_should_stop() || wq.has_dispatchable_work() {
                continue;
            }
            let wait_ns = wq.next_delayed_wait_ns(time::current_timestamp_ms());
            wait_uninterruptible_step(&guard, wait_ns);
        } else {
            crate::force_reschedule();
        }
    }

    0
}

impl Workqueue {
    fn try_new_inner(
        config: WorkqueueConfig,
        auto_start_workers: bool,
    ) -> Result<Arc<Self>, WorkqueueError> {
        config.validate()?;
        let id = alloc_wq_id()?;
        let charge_bytes = arc_charge_bytes::<Self>().map_err(|_| WorkqueueError::OutOfMemory)?;
        let heap_charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
            .map_err(|_| WorkqueueError::OutOfMemory)?
            .commit()
            .map_err(|_| WorkqueueError::OutOfMemory)?;

        let mut inner = WorkqueueInner::new();
        if config.flags.contains(WorkqueueFlags::MEM_RECLAIM) {
            inner
                .pending
                .try_reserve(1)
                .map_err(|_| WorkqueueError::OutOfMemory)?;
        }

        let wq = Arc::new(Self {
            id,
            config,
            auto_start_workers,
            inner: Mutex::new(inner),
            workers_started: AtomicBool::new(false),
            starting_workers: AtomicBool::new(false),
            destroying: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            _heap_charge: heap_charge,
        });
        DELAYED_WQ_REGISTRY.lock().register(&wq)?;
        Ok(wq)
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
        loop {
            if self.workers_started.load(Ordering::Acquire) {
                return Ok(self.inner.lock().workers.len());
            }
            if self
                .starting_workers
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
            crate::force_reschedule();
        }

        struct StartGate<'a>(&'a AtomicBool);
        impl Drop for StartGate<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _gate = StartGate(&self.starting_workers);

        if self.workers_started.load(Ordering::Acquire) {
            return Ok(self.inner.lock().workers.len());
        }

        {
            let mut inner = self.inner.lock();
            if inner.draining {
                return Err(WorkqueueError::Draining);
            }
            if inner.workers.try_reserve(self.config.max_workers).is_err() {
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
            return Err(WorkqueueError::QueueFull);
        };

        if self.inner.lock().draining {
            WORKER_PASS_TABLE.lock()[pass_slot] = None;
            return Err(WorkqueueError::Draining);
        }

        let priority = if self.config.flags.contains(WorkqueueFlags::HIGHPRI) {
            KTHREAD_HIGHPRI_PRIORITY
        } else {
            KTHREAD_DEFAULT_PRIORITY
        };

        let mut spawned = 0usize;
        for _ in 0..self.config.max_workers {
            if self.inner.lock().draining {
                break;
            }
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
                        return Err(WorkqueueError::KthreadFailed(err));
                    }
                    break;
                }
            };

            let store_res = {
                let mut inner = self.inner.lock();
                if inner.draining {
                    Err(handle)
                } else {
                    inner.workers.push_reserved(handle)
                }
            };
            if let Err(untracked) = store_res {
                let _ = kthread_stop(untracked);
                break;
            }
            spawned += 1;
        }

        if spawned == 0 {
            WORKER_PASS_TABLE.lock()[pass_slot] = None;
            return Err(WorkqueueError::Draining);
        }

        self.workers_started.store(true, Ordering::Release);
        notify_wait_key(self.wait_key());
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
    fn has_dispatchable_work(&self) -> bool {
        self.inner.lock().has_dispatchable_work(self.config.flags)
    }

    #[inline]
    fn is_draining_and_empty(&self) -> bool {
        let g = self.inner.lock();
        g.draining && g.pending.is_empty() && g.delayed.is_empty()
    }

    fn next_delayed_wait_ns(&self, now_ms: u64) -> u64 {
        const DEFAULT_IDLE_NS: u64 = 20_000_000;
        let g = self.inner.lock();
        let Some(min_deadline) = g.earliest_delayed_deadline() else {
            return DEFAULT_IDLE_NS;
        };
        let delta_ms = min_deadline.saturating_sub(now_ms);
        if delta_ms == 0 {
            1_000_000
        } else {
            delta_ms.saturating_mul(1_000_000).min(DEFAULT_IDLE_NS)
        }
    }

    /// For auto-starting global system queues (`system_wq`, `system_highpri_wq`,
    /// `system_unbound_wq`), guarantee a live worker executor before accepting work.
    #[inline]
    fn ensure_auto_workers(&self) -> Result<(), WorkqueueError> {
        if !self.auto_start_workers || self.workers_started.load(Ordering::Acquire) {
            return Ok(());
        }
        if let Some(global_arc) = system_wq_by_id(self.id) {
            ensure_system_workers_started(global_arc)?;
        }
        Ok(())
    }

    /// Enqueue an immediate work item. Fallible under backpressure or heap exhaustion.
    pub fn queue_work(&self, func: WorkFn, arg: usize) -> Result<WorkId, WorkqueueError> {
        self.ensure_auto_workers()?;
        let id = alloc_work_id()?;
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
                .try_push_back(PendingWork {
                    id,
                    seq,
                    eligible_at_ms: 0,
                    func,
                    arg,
                })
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
        self.ensure_auto_workers()?;
        let id = alloc_work_id()?;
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
        publish_earlier_deadline(deadline_ms);
        if deadline_ms <= now_ms {
            crate::scheduler_hook::request_soft_progress_from_irq();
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

    /// Promote all delayed items with `deadline_ms <= now_ms` into the ready queue
    /// using a single O(N) stable compaction pass (zero O(N^2) prefix shifting).
    ///
    /// Returns `(promoted_count, earliest_remaining_deadline)`.
    pub fn poll_delayed_work_with_next(&self, now_ms: u64) -> (usize, Option<u64>) {
        let mut promoted = 0usize;
        let next_deadline = {
            let mut inner = self.inner.lock();
            let total = inner.delayed.len();
            let mut write_idx = 0usize;
            let mut min_remaining: Option<u64> = None;
            let mut backpressured = false;

            for read_idx in 0..total {
                let d = *inner.delayed.get(read_idx).unwrap();
                let mut moved = false;
                if !backpressured && d.deadline_ms <= now_ms {
                    if inner.pending.len() >= self.config.max_pending {
                        backpressured = true;
                    } else if inner
                        .pending
                        .try_push_back(PendingWork {
                            id: d.id,
                            seq: d.seq,
                            eligible_at_ms: d.deadline_ms,
                            func: d.func,
                            arg: d.arg,
                        })
                        .is_ok()
                    {
                        promoted += 1;
                        moved = true;
                    } else {
                        backpressured = true;
                    }
                }
                if !moved {
                    if write_idx != read_idx {
                        inner.delayed.as_mut_slice()[write_idx] = d;
                    }
                    write_idx += 1;
                    min_remaining = Some(match min_remaining {
                        Some(cur) => cur.min(d.deadline_ms),
                        None => d.deadline_ms,
                    });
                }
            }

            while inner.delayed.len() > write_idx {
                let _ = inner.delayed.pop();
            }
            min_remaining
        };
        if promoted > 0 {
            notify_wait_key(self.wait_key());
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
            let item =
                {
                    let mut inner = self.inner.lock();
                    if !inner.can_dispatch_now(self.config.flags) {
                        None
                    } else {
                        let popped =
                            match barrier {
                                None => {
                                    let front_seq = inner.pending.front().map(|w| w.seq);
                                    let earlier_due_pos = inner
                                        .delayed
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, d)| {
                                            d.deadline_ms <= now_ms
                                                && front_seq.is_none_or(|fseq| d.seq < fseq)
                                        })
                                        .min_by_key(|(_, d)| d.seq)
                                        .map(|(idx, _)| idx);
                                    if let Some(dpos) = earlier_due_pos {
                                        inner.delayed.remove(dpos).map(|d| PendingWork {
                                            id: d.id,
                                            seq: d.seq,
                                            eligible_at_ms: d.deadline_ms,
                                            func: d.func,
                                            arg: d.arg,
                                        })
                                    } else {
                                        inner.pending.pop_front_retaining_capacity()
                                    }
                                }
                                Some((max_seq, cutoff_ms)) => {
                                    if let Some(pos) = inner.pending.iter().position(|w| {
                                        w.seq <= max_seq && w.eligible_at_ms <= cutoff_ms
                                    }) {
                                        inner.pending.remove_retaining_capacity(pos)
                                    } else if let Some(dpos) = inner.delayed.iter().position(|d| {
                                        d.seq <= max_seq && d.deadline_ms <= cutoff_ms
                                    }) {
                                        inner.delayed.remove(dpos).map(|d| PendingWork {
                                            id: d.id,
                                            seq: d.seq,
                                            eligible_at_ms: d.deadline_ms,
                                            func: d.func,
                                            arg: d.arg,
                                        })
                                    } else {
                                        None
                                    }
                                }
                            };
                        if let Some(work) = popped {
                            let ok = inner.insert_running(RunningWork {
                                id: work.id,
                                seq: work.seq,
                                eligible_at_ms: work.eligible_at_ms,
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

            // Invoke callback strictly outside all workqueue locks.
            (work.func)(work.arg);

            {
                let mut inner = self.inner.lock();
                inner.remove_running(work.id);
                inner.completed = inner.completed.saturating_add(1);
            }
            notify_wait_key(self.wait_key());
            executed += 1;
        }
        executed
    }

    /// Execute up to `budget` ready work items inline in the caller's context.
    pub fn run_pending_inline(&self, budget: usize) -> usize {
        self.run_pending_inline_up_to(budget, None)
    }

    /// Cancel a pending or delayed work item, or wait if it is already executing.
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
                }
                wait_uninterruptible_step(&guard, 5_000_000);
            }
        }

        false
    }

    /// Wait until all immediate items queued before this call AND all pre-barrier
    /// delayed items already due at `cutoff_ms` have completed.
    pub fn flush_at(&self, cutoff_ms: u64) {
        let barrier_seq = self.inner.lock().next_seq;
        if barrier_seq == 0 {
            return;
        }
        let key = self.wait_key();
        let guard = PollWaitGuard::try_acquire(&[key]);
        loop {
            if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                return;
            }
            if !self.workers_started.load(Ordering::Acquire) {
                let promoted = self.poll_delayed_work(cutoff_ms);
                let ran = self.run_pending_inline_up_to(16, Some((barrier_seq, cutoff_ms)));
                if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                    return;
                }
                if promoted > 0 || ran > 0 {
                    continue;
                }
            } else {
                let _ = self.poll_delayed_work(cutoff_ms);
                if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                    return;
                }
            }
            if let Some(ref g) = guard {
                g.prepare_scan();
                if self.inner.lock().barrier_satisfied(barrier_seq, cutoff_ms) {
                    return;
                }
            }
            wait_uninterruptible_step(&guard, 5_000_000);
        }
    }

    /// Wait until all immediate and already-due work queued prior to this call finishes.
    pub fn flush(&self) {
        self.flush_at(time::current_timestamp_ms());
    }

    /// Reject new submissions, wait for any concurrent `start_workers()` to finish,
    /// flush all queued immediate work, and stop all backing kthreads.
    ///
    /// Serialized so concurrent `drain_and_destroy()` callers wait until the
    /// sole teardown owner has joined every worker and cleared `WORKER_PASS_TABLE`.
    pub fn drain_and_destroy(&self) {
        if self
            .destroying
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let key = self.wait_key();
            let guard = PollWaitGuard::try_acquire(&[key]);
            while !self.destroyed.load(Ordering::Acquire) {
                if let Some(ref g) = guard {
                    g.prepare_scan();
                    if self.destroyed.load(Ordering::Acquire) {
                        break;
                    }
                }
                wait_uninterruptible_step(&guard, 5_000_000);
            }
            return;
        }

        {
            let mut inner = self.inner.lock();
            inner.draining = true;
            let delayed_canceled = inner.delayed.len() as u64;
            inner.delayed.clear();
            inner.canceled = inner.canceled.saturating_add(delayed_canceled);
        }
        notify_wait_key(self.wait_key());

        while self.starting_workers.load(Ordering::Acquire) {
            crate::force_reschedule();
        }

        self.flush();

        let mut workers = AdmittedVec::new(HeapClass::Scheduler);
        {
            let mut inner = self.inner.lock();
            core::mem::swap(&mut workers, &mut inner.workers);
        }
        while let Some(handle) = workers.pop() {
            let _ = kthread_stop(handle);
        }

        {
            let mut table = WORKER_PASS_TABLE.lock();
            for slot in table.iter_mut() {
                if slot.as_ref().is_some_and(|w| w.id == self.id) {
                    *slot = None;
                }
            }
        }
        DELAYED_WQ_REGISTRY.lock().unregister_by_id(self.id);
        self.workers_started.store(false, Ordering::Release);
        self.destroyed.store(true, Ordering::Release);
        notify_wait_key(self.wait_key());
    }

    /// Capture point-in-time queue statistics.
    pub fn stats(&self) -> WorkqueueStats {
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

// ============================================================================
// Global System Workqueues & Timer / Soft-Progress Promotion Hooks
// ============================================================================

static SYSTEM_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_HIGHPRI_WQ: Once<Arc<Workqueue>> = Once::new();
static SYSTEM_UNBOUND_WQ: Once<Arc<Workqueue>> = Once::new();
static DELAYED_POLL_CALLS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn system_wq_by_id(id: u64) -> Option<&'static Arc<Workqueue>> {
    if let Some(wq) = SYSTEM_WQ.get() {
        if wq.id == id {
            return Some(wq);
        }
    }
    if let Some(wq) = SYSTEM_HIGHPRI_WQ.get() {
        if wq.id == id {
            return Some(wq);
        }
    }
    if let Some(wq) = SYSTEM_UNBOUND_WQ.get() {
        if wq.id == id {
            return Some(wq);
        }
    }
    None
}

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
    let _ = SYSTEM_UNBOUND_WQ.call_once(|| unbound);

    Ok(())
}

/// Start backing kernel worker threads for all initialized system workqueues.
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

/// Ensure the target system workqueue has a live worker executor before
/// accepting a submission. Fails closed if workers cannot be started yet.
#[inline]
fn ensure_system_workers_started(wq: &Arc<Workqueue>) -> Result<(), WorkqueueError> {
    if wq.workers_started() {
        return Ok(());
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        if !x86_64::instructions::interrupts::are_enabled()
            || !crate::scheduler_hook::process_deferred_work_ready()
        {
            return Err(WorkqueueError::NotInitialized);
        }
        let started = wq.start_workers()?;
        if started == 0 {
            return Err(WorkqueueError::NotInitialized);
        }
        Ok(())
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        let _ = wq;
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
pub fn flush_scheduled_work() {
    if let Some(wq) = system_wq() {
        wq.flush();
    }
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

/// Soft-progress callback invoked with `IF = 1` under `SoftProgressGuard`.
///
/// - Promotes expired delayed items and wakes worker kthreads via `WaitKey`
///   (never invokes arbitrary work callbacks under `SoftProgressGuard`).
/// - Resets `NEXT_DELAYED_DEADLINE_MS` before scanning and merges the scanned
///   minimum back with `fetch_min` so any earlier deadline published concurrently
///   on another CPU is never overwritten.
/// - Reaps detached exited kthread zombies safely after their final context switch.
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
        publish_earlier_deadline(min_remaining);
        if min_remaining <= time::current_timestamp_ms() {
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
        let mut held: alloc::vec::Vec<Arc<Workqueue>> = alloc::vec::Vec::new();
        for _ in 0..MAX_DELAYED_WORKQUEUES {
            let charge_bytes = arc_charge_bytes::<Workqueue>().expect("charge bytes");
            let charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
                .expect("reserve")
                .commit()
                .expect("commit");
            let wq = Arc::new(Workqueue {
                id: alloc_wq_id().expect("id"),
                config: WorkqueueConfig::ordered("reg_test"),
                auto_start_workers: false,
                inner: Mutex::new(WorkqueueInner::new()),
                workers_started: AtomicBool::new(false),
                starting_workers: AtomicBool::new(false),
                destroying: AtomicBool::new(false),
                destroyed: AtomicBool::new(false),
                _heap_charge: charge,
            });
            assert_eq!(reg.register(&wq), Ok(()));
            held.push(wq);
        }

        let charge_bytes = arc_charge_bytes::<Workqueue>().expect("charge bytes");
        let charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
            .expect("reserve")
            .commit()
            .expect("commit");
        let extra = Arc::new(Workqueue {
            id: alloc_wq_id().expect("id"),
            config: WorkqueueConfig::ordered("reg_overflow"),
            auto_start_workers: false,
            inner: Mutex::new(WorkqueueInner::new()),
            workers_started: AtomicBool::new(false),
            starting_workers: AtomicBool::new(false),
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
}
