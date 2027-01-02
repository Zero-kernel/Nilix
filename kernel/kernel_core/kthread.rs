//! Kernel Threads (`kthread`) Infrastructure
//!
//! Provides Linux-style pure Ring-0 kernel threads (`PF_KTHREAD`):
//! - Runs exclusively in kernel mode (`memory_space == 0`, boot kernel CR3,
//!   `cs = 0x08`, `ss = 0x10`, `rflags = 0x202`) with its own guarded kernel stack.
//! - Immune to userspace signals (`Process::is_kthread = true`, set before
//!   `PROCESS_TABLE` publication), rejected by `sched_setaffinity`, and skipped
//!   by the OOM killer.
//! - Transactional creation (`kthread_create` / `kthread_create_on_cpu`) validates
//!   online CPU masks and scheduler-reserved CPU affinity up front, and
//!   `kthread_wake` uses fallible commit (`try_commit`) to safely relocate
//!   unpinned kthreads or cleanly reject pinned kthreads if `cpuset_set_cpus`
//!   narrowed the allowed CPU mask before the first wake.
//! - Unreaped kthreads retain their [`KTHREAD_REGISTRY`] slot until actually
//!   reaped (by `kthread_stop`, unwoken `Drop`, or detached deferred reaping),
//!   so `MAX_KTHREADS` strictly bounds live + unreaped kthreads and the detached
//!   reaping table can never overflow or drop a cleanup obligation.
//! - Atomic generation-checked zombie reaping (`cleanup_zombie_with_generation`)
//!   ensures recycled PIDs can never be mistakenly reaped by a racing CPU.
//!
//! # Lock Ordering
//!
//! `KTHREAD_REGISTRY` and `DETACHED_ZOMBIES` are **strict leaf spinlocks**:
//! - They are NEVER held across `PROCESS_TABLE`, PCB locks, scheduler admission,
//!   `terminate_process`, `cleanup_zombie_with_generation`, `notify_wait_key`,
//!   or sleeping waits.
//! - Callers clone `Arc<KthreadControl>` out of the registry, drop the lock,
//!   and perform all blocking or process-table operations outside the lock.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::Mutex;

use crate::process::{
    cleanup_zombie_with_generation, create_kthread_process_arc, current_pid, get_process,
    prepare_scheduler_add_process, sched_online_cpu_mask, terminate_process, KthreadPcbSetup,
    Priority, ProcessArc, ProcessId, ProcessState, SchedulerAddError, SchedulerAddPermit,
};
use crate::wait_key::{notify_wait_key, WaitKey};

/// Maximum simultaneously live + unreaped kernel threads across the system.
/// Sized to comfortably host per-CPU `ksoftirqd/N` threads (up to 32+ vCPUs),
/// background MM kthreads, workqueue workers, and dynamic `io_uring` kthreads.
pub const MAX_KTHREADS: usize = 128;

/// Default scheduling priority for normal kernel threads.
pub const KTHREAD_DEFAULT_PRIORITY: Priority = 100;

/// Elevated scheduling priority for `HIGHPRI` / reclaim kernel threads.
pub const KTHREAD_HIGHPRI_PRIORITY: Priority = 40;

/// Default EEVDF nice value for normal kernel threads.
pub const KTHREAD_DEFAULT_NICE: i8 = 0;

/// Elevated EEVDF nice value for `HIGHPRI` kernel threads (higher EEVDF weight).
pub const KTHREAD_HIGHPRI_NICE: i8 = -10;

/// Entry function signature for a kernel thread. Returns an integer exit code.
pub type KthreadEntry = fn(usize) -> i32;

/// Lifecycle state of a kernel thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KthreadState {
    /// Created and scheduler-reserved, awaiting `kthread_wake`.
    Created = 0,
    /// Active and running (or runnable) in the scheduler.
    Running = 1,
    /// Cooperatively parked inside `kthread_parkme()`.
    Parked = 2,
    /// Stop requested; awaiting `kthread_exit()`.
    Stopping = 3,
    /// Terminated; `exit_code` is published.
    Exited = 4,
}

impl KthreadState {
    #[inline]
    fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Created,
            1 => Self::Running,
            2 => Self::Parked,
            3 => Self::Stopping,
            _ => Self::Exited,
        }
    }
}

/// Errors returned by kernel-thread management APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KthreadError {
    /// All [`MAX_KTHREADS`] registry slots are currently occupied.
    RegistryFull,
    /// Underlying PCB or kernel-stack allocation failed.
    ProcessCreateFailed,
    /// Scheduler admission unavailable (e.g. interrupts disabled or scheduler not initialized).
    SchedulerUnavailable,
    /// Heap admission budget exhausted.
    OutOfMemory,
    /// Requested CPU ID exceeds bounds or is offline.
    InvalidCpu,
    /// A kthread attempted to call `kthread_stop()` on itself.
    WouldDeadlock,
    /// Kthread already stopped or exited.
    AlreadyStopped,
    /// Unknown or already-reaped kthread ID.
    NotFound,
}

/// Snapshot of a kernel thread for diagnostics/introspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KthreadInfo {
    pub id: u64,
    pub pid: ProcessId,
    pub state: KthreadState,
    pub pinned_cpu: Option<usize>,
    pub should_stop: bool,
    pub exit_code: i32,
}

/// Perform one uninterruptible wait step on a kthread-owned [`net::WaitQueue`].
///
/// Uses [`crate::syscall::wait_queue_uninterruptible_since`] so parked kthreads
/// and `kthread_stop()` callers truly enter `ProcessState::Blocked` even when
/// all 64 shared poll/select slots are held OR when the caller has a pending
/// deliverable handler signal (preventing a `SCHED_FIFO` stopper from starving
/// a lower-priority target kthread pinned to the same CPU).
#[inline]
fn kthread_wait_step(wait_q: &net::WaitQueue, epoch: u64, timeout_ns: u64) {
    match crate::syscall::wait_queue_uninterruptible_since(wait_q, epoch, Some(timeout_ns)) {
        net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
        _ => crate::force_reschedule(),
    }
}

/// Start/reservation lifecycle state for a kernel thread.
enum KthreadStartState {
    /// Created with an active scheduler runqueue reservation waiting for first wake.
    UnwokenReserved(SchedulerAddPermit),
    /// Created and still unwoken (`Provisioning`), with no active queue reservation
    /// (e.g. a previous `kthread_wake` canceled a reservation excluded by `cpuset_set_cpus`).
    UnwokenUnreserved,
    /// Committed to a scheduler runqueue and started.
    Started,
    /// Retired before ever starting.
    Retired,
}

/// Shared control block for one kernel thread.
pub struct KthreadControl {
    id: u64,
    pid: ProcessId,
    generation: u64,
    entry: KthreadEntry,
    arg: usize,
    pinned_cpu: Option<usize>,
    nice: i8,
    state: AtomicU8,
    should_stop: AtomicBool,
    park_requested: AtomicBool,
    exited: AtomicBool,
    detached: AtomicBool,
    detached_enqueued: AtomicBool,
    reaped: AtomicBool,
    exit_code: AtomicI32,
    /// Serialized start/reservation lifecycle (auto-cancels any held permit on retire).
    start_state: Mutex<KthreadStartState>,
    /// Kthread-owned wait queue for `kthread_parkme`, `kthread_stop`, and zombie
    /// reap waits, completely independent of the 64-slot shared `PollWaitGuard` pool.
    wait_q: net::WaitQueue,
    _heap_charge: HeapCharge,
}

impl KthreadControl {
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn pid(&self) -> ProcessId {
        self.pid
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn nice(&self) -> i8 {
        self.nice
    }

    #[inline]
    pub fn state(&self) -> KthreadState {
        KthreadState::from_u8(self.state.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    #[inline]
    pub fn exit_code(&self) -> i32 {
        self.exit_code.load(Ordering::Acquire)
    }

    #[inline]
    pub fn wait_key(&self) -> WaitKey {
        WaitKey::Kthread(self.id)
    }

    #[inline]
    fn notify_waiters(&self) {
        self.wait_q.wake_all();
        notify_wait_key(self.wait_key());
    }

    /// Claim the single detached-reap enqueue obligation so a racing handle drop
    /// and `on_task_terminate` can never enqueue the same kthread ID twice.
    #[inline]
    fn enqueue_detached_once(&self) {
        if !self.detached_enqueued.swap(true, Ordering::AcqRel) {
            enqueue_detached_zombie(self.id, self.pid, self.generation);
        }
    }

    /// True if `PROCESS_TABLE[self.pid]` still holds the PCB belonging to this
    /// exact kthread generation.
    #[inline]
    fn pcb_still_present(&self) -> bool {
        pcb_matches_generation(self.pid, self.generation)
    }

    /// Repeatedly attempt atomic generation-checked reaping until the kthread
    /// has left its CPU, finished teardown, and disappeared from `PROCESS_TABLE`,
    /// then release its [`KTHREAD_REGISTRY`] slot.
    fn wait_and_reap_checked(&self) {
        if !self.reaped.load(Ordering::Acquire) {
            while self.pcb_still_present() {
                let epoch = self.wait_q.wake_epoch();
                crate::process::drain_deferred_kthread_wq_retires();
                cleanup_zombie_with_generation(self.pid, self.generation);
                if !self.pcb_still_present() {
                    break;
                }
                kthread_wait_step(&self.wait_q, epoch, 1_000_000);
            }
            self.reaped.store(true, Ordering::Release);
        }
        let removed = KTHREAD_REGISTRY.lock().remove_by_id(self.id);
        if removed.is_some() {
            crate::workqueue::notify_respawn_manager();
        }
    }

    /// Retire an unwoken (`Created`) thread whose permit was never committed.
    fn retire_unwoken(&self, permit: Option<SchedulerAddPermit>) {
        self.should_stop.store(true, Ordering::Release);
        self.park_requested.store(false, Ordering::Release);
        drop(permit);
        if self.pcb_still_present() {
            terminate_process(self.pid, 0);
        }
        self.wait_and_reap_checked();
    }
}

#[inline]
fn pcb_matches_generation(pid: ProcessId, generation: u64) -> bool {
    get_process(pid).is_some_and(|p| p.lock().generation == generation)
}

/// Unique owning handle to a kernel thread created via [`kthread_create`] or
/// [`kthread_run`].
///
/// Intentionally non-`Clone` so only one owner can call [`kthread_stop`] and
/// reap the underlying PCB. Dropping an unwoken handle retires it immediately;
/// dropping a started handle detaches it so its zombie PCB is reaped via
/// [`drain_detached_kthread_zombies`] once it exits its CPU.
pub struct KthreadHandle {
    ctrl: Option<Arc<KthreadControl>>,
}

impl KthreadHandle {
    #[inline]
    fn ctrl(&self) -> &Arc<KthreadControl> {
        self.ctrl
            .as_ref()
            .expect("KthreadHandle accessed after consumption")
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.ctrl().id
    }

    #[inline]
    pub fn pid(&self) -> ProcessId {
        self.ctrl().pid
    }

    #[inline]
    pub fn nice(&self) -> i8 {
        self.ctrl().nice
    }

    #[inline]
    pub fn state(&self) -> KthreadState {
        self.ctrl().state()
    }

    #[inline]
    pub fn is_exited(&self) -> bool {
        self.ctrl().is_exited()
    }

    #[inline]
    pub fn pinned_cpu(&self) -> Option<usize> {
        self.ctrl().pinned_cpu
    }
}

impl Drop for KthreadHandle {
    fn drop(&mut self) {
        let Some(ctrl) = self.ctrl.take() else {
            return;
        };
        let unwoken = {
            let mut start = ctrl.start_state.lock();
            match core::mem::replace(&mut *start, KthreadStartState::Started) {
                KthreadStartState::UnwokenReserved(permit) => {
                    *start = KthreadStartState::Retired;
                    Some(Some(permit))
                }
                KthreadStartState::UnwokenUnreserved => {
                    *start = KthreadStartState::Retired;
                    Some(None)
                }
                KthreadStartState::Retired => {
                    *start = KthreadStartState::Retired;
                    return;
                }
                KthreadStartState::Started => {
                    *start = KthreadStartState::Started;
                    None
                }
            }
        };
        if let Some(maybe_permit) = unwoken {
            ctrl.retire_unwoken(maybe_permit);
            return;
        }
        // Started kthread detached without `kthread_stop`: publish `detached`
        // with SeqCst before reading `exited` (paired with `on_task_terminate`'s
        // SeqCst store `exited = true` + load `detached`) so at least one side
        // observes the handoff and queues deferred zombie reaping.
        ctrl.detached.store(true, Ordering::SeqCst);
        if ctrl.exited.load(Ordering::SeqCst) {
            ctrl.enqueue_detached_once();
        }
    }
}

struct KthreadRegistry {
    slots: [Option<Arc<KthreadControl>>; MAX_KTHREADS],
    active: usize,
}

impl KthreadRegistry {
    const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_KTHREADS],
            active: 0,
        }
    }

    fn insert(&mut self, ctrl: Arc<KthreadControl>) -> Result<usize, KthreadError> {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(ctrl);
                self.active += 1;
                return Ok(idx);
            }
        }
        Err(KthreadError::RegistryFull)
    }

    fn get_by_id(&self, id: u64) -> Option<Arc<KthreadControl>> {
        self.slots.iter().flatten().find(|c| c.id == id).cloned()
    }

    fn get_live_by_pid(&self, pid: ProcessId) -> Option<Arc<KthreadControl>> {
        self.slots
            .iter()
            .flatten()
            .find(|c| c.pid == pid && !c.exited.load(Ordering::Acquire))
            .cloned()
    }

    fn get_by_pid_and_gen(&self, pid: ProcessId, generation: u64) -> Option<Arc<KthreadControl>> {
        self.slots
            .iter()
            .flatten()
            .find(|c| c.pid == pid && c.generation == generation)
            .cloned()
    }

    fn remove_by_id(&mut self, id: u64) -> Option<Arc<KthreadControl>> {
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|c| c.id == id) {
                self.active = self.active.saturating_sub(1);
                return slot.take();
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DetachedZombieEntry {
    kthread_id: u64,
    pid: ProcessId,
    generation: u64,
    /// True while a drainer owns this entry for reaping, preventing two CPUs
    /// from racing to reap the same `(pid, generation)`.
    in_flight: bool,
}

/// Bounded queue of detached exited kthreads awaiting deferred zombie reaping.
///
/// Because unreaped kthreads retain their [`KTHREAD_REGISTRY`] slot until
/// reaped, at most [`MAX_KTHREADS`] unreaped kthreads can exist simultaneously,
/// so `DetachedZombieTable` (capacity [`MAX_KTHREADS`]) can never overflow.
struct DetachedZombieTable {
    entries: [Option<DetachedZombieEntry>; MAX_KTHREADS],
    count: usize,
}

impl DetachedZombieTable {
    const fn new() -> Self {
        Self {
            entries: [None; MAX_KTHREADS],
            count: 0,
        }
    }

    fn enqueue(&mut self, kthread_id: u64, pid: ProcessId, generation: u64) -> bool {
        let mut free: Option<usize> = None;
        for (idx, slot) in self.entries.iter().enumerate() {
            match *slot {
                Some(e) if e.kthread_id == kthread_id => return false,
                None if free.is_none() => free = Some(idx),
                _ => {}
            }
        }
        if let Some(idx) = free {
            self.entries[idx] = Some(DetachedZombieEntry {
                kthread_id,
                pid,
                generation,
                in_flight: false,
            });
            self.count += 1;
            true
        } else {
            false
        }
    }

    /// Exclusively claim up to `out.len()` non-in-flight entries so concurrent
    /// drainers on different CPUs never attempt to reap the same zombie simultaneously.
    fn claim_batch(&mut self, out: &mut [Option<DetachedZombieEntry>]) -> usize {
        let mut n = 0usize;
        let cap = out.len();
        for slot in self.entries.iter_mut() {
            if n >= cap {
                break;
            }
            if let Some(entry) = slot.as_mut() {
                if !entry.in_flight {
                    entry.in_flight = true;
                    out[n] = Some(*entry);
                    n += 1;
                }
            }
        }
        n
    }

    fn finish_entry(&mut self, kthread_id: u64, reaped: bool) -> usize {
        for slot in self.entries.iter_mut() {
            if let Some(entry) = slot.as_mut() {
                if entry.kthread_id == kthread_id {
                    if reaped {
                        *slot = None;
                        self.count = self.count.saturating_sub(1);
                    } else {
                        entry.in_flight = false;
                    }
                    break;
                }
            }
        }
        self.count
    }
}

static NEXT_KTHREAD_ID: AtomicU64 = AtomicU64::new(1);
static KTHREAD_REGISTRY: Mutex<KthreadRegistry> = Mutex::new(KthreadRegistry::new());
static DETACHED_ZOMBIES: Mutex<DetachedZombieTable> = Mutex::new(DetachedZombieTable::new());
static DETACHED_ZOMBIE_PENDING: AtomicUsize = AtomicUsize::new(0);
static TOTAL_KTHREADS_SPAWNED: AtomicUsize = AtomicUsize::new(0);

fn enqueue_detached_zombie(kthread_id: u64, pid: ProcessId, generation: u64) {
    let inserted = {
        let mut tbl = DETACHED_ZOMBIES.lock();
        let inserted = tbl.enqueue(kthread_id, pid, generation);
        if inserted {
            // Publish exact count under the SAME lock used for removal so a
            // concurrent drainer cannot leave a stale nonzero count.
            DETACHED_ZOMBIE_PENDING.store(tbl.count, Ordering::Release);
        }
        inserted
    };
    if inserted {
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
}

/// True when detached exited kthreads are awaiting deferred zombie reaping or
/// off-CPU workqueue frame retirement.
#[inline]
pub fn has_pending_detached_zombies() -> bool {
    DETACHED_ZOMBIE_PENDING.load(Ordering::Acquire) > 0
        || crate::process::has_deferred_kthread_wq_retires()
}

/// Soft-progress reaper for detached exited kthreads.
///
/// First retires any remotely terminated zombie kthreads whose workqueue frames
/// were deferred until `on_cpu == false` (breaking circular ownership where the
/// workqueue holds the sole `KthreadHandle`), then claims entries exclusively
/// under `DETACHED_ZOMBIES`, invokes atomic `cleanup_zombie_with_generation`,
/// and releases each reaped kthread's [`KTHREAD_REGISTRY`] slot once its PCB
/// disappears.
pub fn drain_detached_kthread_zombies() -> usize {
    crate::process::drain_deferred_kthread_wq_retires();
    if DETACHED_ZOMBIE_PENDING.load(Ordering::Acquire) == 0 {
        return 0;
    }

    const REAP_BATCH: usize = 32;
    let mut reaped_count = 0usize;
    let mut still_pending = false;

    for _ in 0..MAX_KTHREADS.div_ceil(REAP_BATCH) {
        let mut batch: [Option<DetachedZombieEntry>; REAP_BATCH] = [None; REAP_BATCH];
        let n = DETACHED_ZOMBIES.lock().claim_batch(&mut batch);
        if n == 0 {
            break;
        }

        for entry in batch.iter().take(n).flatten() {
            cleanup_zombie_with_generation(entry.pid, entry.generation);
            let gone = !pcb_matches_generation(entry.pid, entry.generation);
            // Retire the detached slot BEFORE releasing the KTHREAD_REGISTRY slot
            // so any newly admitted kthread is guaranteed a free detached slot.
            {
                let mut tbl = DETACHED_ZOMBIES.lock();
                let remaining = tbl.finish_entry(entry.kthread_id, gone);
                DETACHED_ZOMBIE_PENDING.store(remaining, Ordering::Release);
            }
            if gone {
                if let Some(ctrl) = KTHREAD_REGISTRY.lock().remove_by_id(entry.kthread_id) {
                    ctrl.reaped.store(true, Ordering::Release);
                }
                reaped_count += 1;
            } else {
                still_pending = true;
            }
        }

        if n < REAP_BATCH {
            break;
        }
    }

    if reaped_count > 0 {
        crate::workqueue::notify_respawn_manager();
    }

    if still_pending || has_pending_detached_zombies() {
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
    reaped_count
}

#[inline]
fn alloc_kthread_id() -> Result<u64, KthreadError> {
    NEXT_KTHREAD_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| KthreadError::RegistryFull)
}

/// Compute the initial x86_64 SysV-ABI-aligned stack pointer (`rsp % 16 == 8`)
/// for entering `extern "C" fn(usize) -> !` via `switch_context`'s `ret`.
#[inline]
pub(crate) fn compute_kthread_initial_rsp(kernel_stack_top: u64) -> u64 {
    (kernel_stack_top & !0xFu64).saturating_sub(8)
}

/// Map legacy kernel priority to effective EEVDF nice value so high-priority
/// kernel threads receive higher EEVDF load weight.
#[inline]
pub(crate) const fn effective_kthread_nice(priority: Priority) -> i8 {
    if priority <= KTHREAD_HIGHPRI_PRIORITY {
        KTHREAD_HIGHPRI_NICE
    } else {
        KTHREAD_DEFAULT_NICE
    }
}

/// Validate a requested CPU pin against both the maximum CPU bound and the
/// currently online CPU mask.
#[inline]
pub(crate) fn validate_pinned_cpu_with_mask(
    cpu: Option<usize>,
    online_mask: u64,
) -> Result<Option<usize>, KthreadError> {
    let Some(cpu_id) = cpu else {
        return Ok(None);
    };
    let limit = cpu_local::max_cpus().min(64);
    if cpu_id >= limit {
        return Err(KthreadError::InvalidCpu);
    }
    if online_mask != 0 && (online_mask & (1u64 << cpu_id)) == 0 {
        return Err(KthreadError::InvalidCpu);
    }
    Ok(Some(cpu_id))
}

#[inline]
fn validate_pinned_cpu(cpu: Option<usize>) -> Result<Option<usize>, KthreadError> {
    validate_pinned_cpu_with_mask(cpu, sched_online_cpu_mask())
}

/// Bare-metal Ring-0 entry trampoline reached directly by `arch::switch_context`.
///
/// Drops the `Arc<KthreadControl>` BEFORE invoking `entry` so an entry function
/// calling `kthread_exit()` directly never leaks a control block on the stack.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
extern "C" fn kthread_entry_trampoline(kthread_id: usize) -> ! {
    // Complete the scheduler post-switch tail (`finish_pending_prev`) on this
    // incoming kernel stack before running the entry callback so the outgoing
    // task's `on_cpu` flag is cleared immediately.
    crate::scheduler_hook::finish_kthread_entry_tail();

    let dispatch = {
        let ctrl = KTHREAD_REGISTRY.lock().get_by_id(kthread_id as u64);
        ctrl.map(|c| {
            c.state
                .store(KthreadState::Running as u8, Ordering::Release);
            c.notify_waiters();
            let should_stop = c.should_stop.load(Ordering::Acquire);
            (c.entry, c.arg, should_stop)
        })
    };
    let Some((entry, arg, should_stop)) = dispatch else {
        kthread_exit(-1);
    };

    let code = if should_stop { 0 } else { entry(arg) };
    kthread_exit(code);
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
extern "C" fn kthread_entry_trampoline(_kthread_id: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Create a pure Ring-0 kernel thread in the [`KthreadState::Created`] state.
pub fn kthread_create(
    name: &str,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    kthread_create_with_options(
        name,
        KTHREAD_DEFAULT_PRIORITY,
        KTHREAD_DEFAULT_NICE,
        None,
        entry,
        arg,
    )
}

/// Create a pure Ring-0 kernel thread pinned to a specific online CPU.
pub fn kthread_create_on_cpu(
    name: &str,
    cpu_id: usize,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    kthread_create_with_options(
        name,
        KTHREAD_DEFAULT_PRIORITY,
        KTHREAD_DEFAULT_NICE,
        Some(cpu_id),
        entry,
        arg,
    )
}

/// Create a pure Ring-0 kernel thread with explicit priority, effective EEVDF
/// nice value, and optional online CPU pin.
pub fn kthread_create_with_options(
    name: &str,
    priority: Priority,
    nice: i8,
    pinned_cpu: Option<usize>,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let pinned_cpu = validate_pinned_cpu(pinned_cpu)?;
    let clamped_nice = nice.clamp(-20, 19);

    {
        let reg = KTHREAD_REGISTRY.lock();
        if reg.active >= MAX_KTHREADS {
            return Err(KthreadError::RegistryFull);
        }
    }

    let charge_bytes =
        arc_charge_bytes::<KthreadControl>().map_err(|_| KthreadError::OutOfMemory)?;
    let heap_charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
        .map_err(|_| KthreadError::OutOfMemory)?
        .commit()
        .map_err(|_| KthreadError::OutOfMemory)?;

    let kthread_id = alloc_kthread_id()?;
    let entry_addr = kthread_entry_trampoline as *const () as usize as u64;

    let (pid, proc_arc): (ProcessId, ProcessArc) = create_kthread_process_arc(
        name,
        priority,
        KthreadPcbSetup {
            entry_addr,
            kthread_id,
            pinned_cpu,
            nice: clamped_nice,
        },
    )
    .map_err(|_| KthreadError::ProcessCreateFailed)?;

    let generation = proc_arc.lock().generation;

    let permit = match prepare_scheduler_add_process(Arc::clone(&proc_arc)) {
        Ok(permit) => permit,
        Err(err) => {
            terminate_process(pid, -1);
            cleanup_zombie_with_generation(pid, generation);
            return Err(match err {
                SchedulerAddError::NoMemory => KthreadError::OutOfMemory,
                SchedulerAddError::NoEligibleCpu => KthreadError::InvalidCpu,
                _ => KthreadError::SchedulerUnavailable,
            });
        }
    };

    // Enforce exact CPU pin match: never admit a pinned kthread if the scheduler
    // fell back to a different CPU (e.g. target CPU went offline concurrently).
    if let Some(want_cpu) = pinned_cpu {
        if permit.reserved_cpu() != Some(want_cpu) {
            drop(permit);
            terminate_process(pid, -1);
            cleanup_zombie_with_generation(pid, generation);
            return Err(KthreadError::InvalidCpu);
        }
    }

    let ctrl = match Arc::try_new(KthreadControl {
        id: kthread_id,
        pid,
        generation,
        entry,
        arg,
        pinned_cpu,
        nice: clamped_nice,
        state: AtomicU8::new(KthreadState::Created as u8),
        should_stop: AtomicBool::new(false),
        park_requested: AtomicBool::new(false),
        exited: AtomicBool::new(false),
        detached: AtomicBool::new(false),
        detached_enqueued: AtomicBool::new(false),
        reaped: AtomicBool::new(false),
        exit_code: AtomicI32::new(0),
        start_state: Mutex::new(KthreadStartState::UnwokenReserved(permit)),
        wait_q: net::WaitQueue::new(HeapClass::Scheduler),
        _heap_charge: heap_charge,
    }) {
        Ok(ctrl) => ctrl,
        Err(_) => {
            // `KthreadControl` (carrying `permit` and `_heap_charge`) was
            // dropped on allocation failure, canceling the scheduler
            // reservation and uncharging `HeapClass::Scheduler`. Reap the
            // unpublished worker PCB via the generation-checked path.
            terminate_process(pid, -1);
            cleanup_zombie_with_generation(pid, generation);
            return Err(KthreadError::OutOfMemory);
        }
    };

    // Save result in a separate statement so the KTHREAD_REGISTRY MutexGuard is
    // strictly dropped BEFORE `retire_unwoken()` re-acquires the registry lock.
    let insert_res = KTHREAD_REGISTRY.lock().insert(Arc::clone(&ctrl));
    if let Err(err) = insert_res {
        let permit = {
            let mut start = ctrl.start_state.lock();
            match core::mem::replace(&mut *start, KthreadStartState::Retired) {
                KthreadStartState::UnwokenReserved(p) => Some(p),
                _ => None,
            }
        };
        ctrl.retire_unwoken(permit);
        return Err(err);
    }

    // lint-fetch-add: allow
    TOTAL_KTHREADS_SPAWNED.fetch_add(1, Ordering::Relaxed);
    Ok(KthreadHandle { ctrl: Some(ctrl) })
}

fn wake_kthread_ctrl(ctrl: &Arc<KthreadControl>) -> bool {
    if ctrl.exited.load(Ordering::Acquire) {
        return false;
    }

    let mut start = ctrl.start_state.lock();
    match core::mem::replace(&mut *start, KthreadStartState::UnwokenUnreserved) {
        KthreadStartState::UnwokenReserved(permit) => match permit.try_commit(ctrl.pinned_cpu) {
            Ok(actual_cpu) => {
                *start = KthreadStartState::Started;
                let _ = ctrl.state.compare_exchange(
                    KthreadState::Created as u8,
                    KthreadState::Running as u8,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                drop(start);
                crate::wait_kick::kick_target_cpu(actual_cpu);
                ctrl.notify_waiters();
                return true;
            }
            Err(_) => {
                *start = KthreadStartState::UnwokenUnreserved;
                return false;
            }
        },
        KthreadStartState::UnwokenUnreserved => {
            let Some(proc_arc) = get_process(ctrl.pid) else {
                *start = KthreadStartState::Retired;
                return false;
            };
            let ready_for_reserve = {
                let mut proc = proc_arc.lock();
                if proc.generation == ctrl.generation && proc.state == ProcessState::Provisioning {
                    proc.state = ProcessState::Ready;
                    true
                } else {
                    false
                }
            };
            if !ready_for_reserve {
                *start = KthreadStartState::Retired;
                return false;
            }
            let permit = match prepare_scheduler_add_process(Arc::clone(&proc_arc)) {
                Ok(p) => p,
                Err(_) => {
                    let mut proc = proc_arc.lock();
                    if proc.generation == ctrl.generation && proc.state == ProcessState::Ready {
                        proc.state = ProcessState::Provisioning;
                    }
                    *start = KthreadStartState::UnwokenUnreserved;
                    return false;
                }
            };
            if let Some(want_cpu) = ctrl.pinned_cpu {
                if permit.reserved_cpu() != Some(want_cpu) {
                    drop(permit);
                    *start = KthreadStartState::UnwokenUnreserved;
                    return false;
                }
            }
            match permit.try_commit(ctrl.pinned_cpu) {
                Ok(actual_cpu) => {
                    *start = KthreadStartState::Started;
                    let _ = ctrl.state.compare_exchange(
                        KthreadState::Created as u8,
                        KthreadState::Running as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    drop(start);
                    crate::wait_kick::kick_target_cpu(actual_cpu);
                    ctrl.notify_waiters();
                    return true;
                }
                Err(_) => {
                    *start = KthreadStartState::UnwokenUnreserved;
                    return false;
                }
            }
        }
        KthreadStartState::Retired => {
            *start = KthreadStartState::Retired;
            return false;
        }
        KthreadStartState::Started => {
            *start = KthreadStartState::Started;
            drop(start);
        }
    }

    ctrl.notify_waiters();
    if let Some(cpu_id) = ctrl.pinned_cpu {
        crate::wait_kick::kick_target_cpu(cpu_id);
    }
    true
}

/// Wake a newly created or parked kernel thread so it enters the scheduler runqueue.
///
/// Returns `false` without panicking if the kthread has already exited or if a
/// cpuset change excluded its explicit CPU pin at wake time (leaving the kthread
/// cleanly in `Created` so a later wake can retry or `kthread_stop`/handle drop
/// can retire it).
pub fn kthread_wake(handle: &KthreadHandle) -> bool {
    wake_kthread_ctrl(handle.ctrl())
}

/// Wake a registered kernel thread by PID after its owning [`KthreadHandle`]
/// has already been published into a subsystem table (e.g. `Workqueue::start_workers`).
pub(crate) fn kthread_wake_by_pid(pid: ProcessId) -> bool {
    let Some(ctrl) = KTHREAD_REGISTRY.lock().get_live_by_pid(pid) else {
        return false;
    };
    wake_kthread_ctrl(&ctrl)
}

/// Create and immediately start a kernel thread.
pub fn kthread_run(
    name: &str,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let handle = kthread_create(name, entry, arg)?;
    if !kthread_wake(&handle) {
        drop(handle);
        return Err(KthreadError::InvalidCpu);
    }
    Ok(handle)
}

/// Create and immediately start a kernel thread pinned to `cpu_id`.
pub fn kthread_run_on_cpu(
    name: &str,
    cpu_id: usize,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let handle = kthread_create_on_cpu(name, cpu_id, entry, arg)?;
    if !kthread_wake(&handle) {
        drop(handle);
        return Err(KthreadError::InvalidCpu);
    }
    Ok(handle)
}

/// Create and immediately start a kernel thread with custom priority, EEVDF nice, and CPU pin.
pub fn kthread_run_with_options(
    name: &str,
    priority: Priority,
    pinned_cpu: Option<usize>,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let nice = effective_kthread_nice(priority);
    let handle = kthread_create_with_options(name, priority, nice, pinned_cpu, entry, arg)?;
    if !kthread_wake(&handle) {
        drop(handle);
        return Err(KthreadError::InvalidCpu);
    }
    Ok(handle)
}

/// Returns `true` if the current task is a kernel thread and `kthread_stop()` has
/// been requested for it.
#[inline]
pub fn kthread_should_stop() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let ctrl = KTHREAD_REGISTRY.lock().get_live_by_pid(pid);
    ctrl.is_some_and(|c| c.should_stop.load(Ordering::Acquire))
}

/// Returns `true` if the current task is a kernel thread and `kthread_park()` has
/// been requested for it.
#[inline]
pub fn kthread_should_park() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let ctrl = KTHREAD_REGISTRY.lock().get_live_by_pid(pid);
    ctrl.is_some_and(|c| c.park_requested.load(Ordering::Acquire))
}

/// Returns `true` if the currently executing task is registered as a kernel thread.
#[inline]
pub fn is_current_kthread() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    if let Some(proc_arc) = get_process(pid) {
        return proc_arc.lock().is_kthread;
    }
    false
}

/// Request that a kernel thread cooperatively park inside [`kthread_parkme`].
pub fn kthread_park(handle: &KthreadHandle) -> Result<(), KthreadError> {
    let ctrl = handle.ctrl();
    if ctrl.exited.load(Ordering::Acquire) {
        return Err(KthreadError::AlreadyStopped);
    }
    ctrl.park_requested.store(true, Ordering::Release);
    ctrl.notify_waiters();
    Ok(())
}

/// Clear a park request and wake the kernel thread.
pub fn kthread_unpark(handle: &KthreadHandle) {
    let ctrl = handle.ctrl();
    ctrl.park_requested.store(false, Ordering::Release);
    let _ = ctrl.state.compare_exchange(
        KthreadState::Parked as u8,
        KthreadState::Running as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    let _ = kthread_wake(handle);
}

/// Cooperatively park the calling kernel thread until unparked or stopped.
pub fn kthread_parkme() {
    let Some(pid) = current_pid() else {
        return;
    };
    let Some(ctrl) = KTHREAD_REGISTRY.lock().get_live_by_pid(pid) else {
        return;
    };
    while ctrl.park_requested.load(Ordering::Acquire) && !ctrl.should_stop.load(Ordering::Acquire) {
        if ctrl
            .state
            .swap(KthreadState::Parked as u8, Ordering::AcqRel)
            != KthreadState::Parked as u8
        {
            notify_wait_key(ctrl.wait_key());
        }
        let epoch = ctrl.wait_q.wake_epoch();
        if !ctrl.park_requested.load(Ordering::Acquire) || ctrl.should_stop.load(Ordering::Acquire)
        {
            break;
        }
        kthread_wait_step(&ctrl.wait_q, epoch, 10_000_000);
    }
    if !ctrl.exited.load(Ordering::Acquire) {
        ctrl.state
            .store(KthreadState::Running as u8, Ordering::Release);
    }
}

/// Request a kernel thread to stop, wait for it to exit its CPU and become
/// fully reaped, and return its exit code.
///
/// Fails closed with [`KthreadError::WouldDeadlock`] if a kthread tries to stop itself
/// (leaving `handle` intact so its `Drop` still records detached cleanup).
pub fn kthread_stop(mut handle: KthreadHandle) -> Result<i32, KthreadError> {
    if current_pid() == Some(handle.pid()) {
        return Err(KthreadError::WouldDeadlock);
    }

    let ctrl = handle.ctrl.take().ok_or(KthreadError::NotFound)?;

    ctrl.should_stop.store(true, Ordering::Release);
    ctrl.park_requested.store(false, Ordering::Release);

    let unwoken = {
        let mut start = ctrl.start_state.lock();
        match core::mem::replace(&mut *start, KthreadStartState::Started) {
            KthreadStartState::UnwokenReserved(permit) => {
                *start = KthreadStartState::Retired;
                Some(Some(permit))
            }
            KthreadStartState::UnwokenUnreserved => {
                *start = KthreadStartState::Retired;
                Some(None)
            }
            KthreadStartState::Retired => {
                *start = KthreadStartState::Retired;
                return Ok(0);
            }
            KthreadStartState::Started => {
                *start = KthreadStartState::Started;
                None
            }
        }
    };
    if let Some(maybe_permit) = unwoken {
        ctrl.retire_unwoken(maybe_permit);
        return Ok(ctrl.exit_code());
    }

    let _ = ctrl.state.compare_exchange(
        KthreadState::Running as u8,
        KthreadState::Stopping as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    let _ = ctrl.state.compare_exchange(
        KthreadState::Parked as u8,
        KthreadState::Stopping as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );

    ctrl.notify_waiters();
    if let Some(cpu_id) = ctrl.pinned_cpu {
        crate::wait_kick::kick_target_cpu(cpu_id);
    } else {
        crate::signal::trigger_kick_all();
    }

    while !ctrl.exited.load(Ordering::Acquire) {
        let epoch = ctrl.wait_q.wake_epoch();
        if ctrl.exited.load(Ordering::Acquire) {
            break;
        }
        kthread_wait_step(&ctrl.wait_q, epoch, 5_000_000);
    }

    let code = ctrl.exit_code.load(Ordering::Acquire);
    ctrl.wait_and_reap_checked();
    Ok(code)
}

/// Wake any `kthread_stop` caller waiting in `wait_and_reap_checked()` once
/// deferred off-CPU workqueue retirement completes and clears `wq_retire_pending`.
pub(crate) fn notify_kthread_reap_ready(pid: ProcessId, generation: u64) {
    let ctrl = KTHREAD_REGISTRY.lock().get_by_pid_and_gen(pid, generation);
    if let Some(ctrl) = ctrl {
        ctrl.notify_waiters();
    }
}

/// Publish exit for every termination path while the PCB still pins this PID.
/// The registry lock serializes the live lookup and publication. Neither
/// detached reaping nor waiter notification may run under this leaf lock.
pub(crate) fn on_task_terminate(pid: ProcessId, code: i32) {
    let ctrl = {
        let registry = KTHREAD_REGISTRY.lock();
        let Some(ctrl) = registry.get_live_by_pid(pid) else {
            // Already published, or creation rolled back before registration.
            return;
        };
        ctrl.exit_code.store(code, Ordering::Release);
        ctrl.state
            .store(KthreadState::Exited as u8, Ordering::Release);
        // Paired with KthreadHandle::drop's SeqCst detached store + exited load.
        ctrl.exited.store(true, Ordering::SeqCst);
        ctrl
    };
    if ctrl.detached.load(Ordering::SeqCst) {
        ctrl.enqueue_detached_once();
    }
    ctrl.notify_waiters();
}

/// Terminate the currently executing kernel thread with `code`. Never returns.
///
/// Retains the [`KTHREAD_REGISTRY`] slot until the stopper or detached reaper
/// actually reaps the zombie PCB so total unreaped kthreads remain strictly
/// bounded by [`MAX_KTHREADS`].
pub fn kthread_exit(code: i32) -> ! {
    if let Some(pid) = current_pid() {
        terminate_process(pid, code);
    }

    loop {
        crate::force_reschedule();
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        x86_64::instructions::hlt();
        #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
        core::hint::spin_loop();
    }
}

/// Number of currently registered (live + unreaped) kernel threads.
#[inline]
pub fn active_kthread_count() -> usize {
    KTHREAD_REGISTRY.lock().active
}

/// Total kernel threads spawned since boot.
#[inline]
pub fn total_kthreads_spawned() -> usize {
    TOTAL_KTHREADS_SPAWNED.load(Ordering::Relaxed)
}

/// Capture a bounded snapshot of all active kernel threads (zero heap allocation).
pub fn kthread_snapshot(out: &mut [Option<KthreadInfo>]) -> usize {
    let reg = KTHREAD_REGISTRY.lock();
    let mut written = 0usize;
    for ctrl in reg.slots.iter().flatten() {
        if written >= out.len() {
            break;
        }
        out[written] = Some(KthreadInfo {
            id: ctrl.id,
            pid: ctrl.pid,
            state: ctrl.state(),
            pinned_cpu: ctrl.pinned_cpu,
            should_stop: ctrl.should_stop.load(Ordering::Acquire),
            exit_code: ctrl.exit_code.load(Ordering::Acquire),
        });
        written += 1;
    }
    written
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn dummy_entry(arg: usize) -> i32 {
        arg as i32
    }

    fn make_mock_ctrl(id: u64, pid: ProcessId, pinned_cpu: Option<usize>) -> Arc<KthreadControl> {
        let charge_bytes =
            arc_charge_bytes::<KthreadControl>().expect("arc charge bytes for KthreadControl");
        let charge = try_reserve_heap(HeapClass::Scheduler, charge_bytes)
            .expect("reserve heap for KthreadControl")
            .commit()
            .expect("commit heap for KthreadControl");
        Arc::new(KthreadControl {
            id,
            pid,
            generation: id,
            entry: dummy_entry,
            arg: 42,
            pinned_cpu,
            nice: KTHREAD_DEFAULT_NICE,
            state: AtomicU8::new(KthreadState::Created as u8),
            should_stop: AtomicBool::new(false),
            park_requested: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            detached: AtomicBool::new(false),
            detached_enqueued: AtomicBool::new(false),
            reaped: AtomicBool::new(false),
            exit_code: AtomicI32::new(0),
            start_state: Mutex::new(KthreadStartState::Started),
            wait_q: net::WaitQueue::new(HeapClass::Scheduler),
            _heap_charge: charge,
        })
    }

    #[test]
    fn kthread_initial_rsp_satisfies_sysv_abi_alignment() {
        for top in [
            0xffff_ffff_9000_8000u64,
            0xffff_ffff_9000_8008u64,
            0xffff_ffff_9000_7ff0u64,
            0x0000_0000_0001_0000u64,
        ] {
            let rsp = compute_kthread_initial_rsp(top);
            assert_eq!(
                rsp % 16,
                8,
                "rsp {:#x} from top {:#x} must be 8 mod 16",
                rsp,
                top
            );
            assert!(rsp <= top);
        }
    }

    #[test]
    fn kthread_cpu_pin_validation_and_highpri_nice_mapping() {
        assert_eq!(validate_pinned_cpu_with_mask(None, 0b1), Ok(None));
        assert_eq!(validate_pinned_cpu_with_mask(Some(0), 0b1), Ok(Some(0)));
        assert_eq!(
            validate_pinned_cpu_with_mask(Some(1), 0b1),
            Err(KthreadError::InvalidCpu)
        );
        assert_eq!(
            validate_pinned_cpu_with_mask(Some(cpu_local::max_cpus()), u64::MAX),
            Err(KthreadError::InvalidCpu)
        );
        assert_eq!(
            effective_kthread_nice(KTHREAD_HIGHPRI_PRIORITY),
            KTHREAD_HIGHPRI_NICE
        );
        assert_eq!(
            effective_kthread_nice(KTHREAD_DEFAULT_PRIORITY),
            KTHREAD_DEFAULT_NICE
        );
    }

    #[test]
    fn kthread_registry_enforces_capacity_and_reuse() {
        let mut reg = KthreadRegistry::new();
        for i in 0..MAX_KTHREADS {
            let ctrl = make_mock_ctrl((i + 1) as u64, 1000 + i, None);
            assert!(reg.insert(ctrl).is_ok());
        }
        assert_eq!(reg.active, MAX_KTHREADS);

        let overflow = make_mock_ctrl(9999, 9999, None);
        assert_eq!(reg.insert(overflow), Err(KthreadError::RegistryFull));

        let found = reg.get_by_id(5).expect("id 5 present");
        assert_eq!(found.pid(), 1004);
        assert_eq!(reg.get_live_by_pid(1004).unwrap().id(), 5);

        let removed = reg.remove_by_id(5).expect("remove id 5");
        assert_eq!(removed.id(), 5);
        assert_eq!(reg.active, MAX_KTHREADS - 1);
        assert!(reg.get_by_id(5).is_none());

        let replacement = make_mock_ctrl(777, 7777, Some(0));
        assert!(reg.insert(replacement).is_ok());
        assert_eq!(reg.active, MAX_KTHREADS);
        assert_eq!(reg.get_by_id(777).unwrap().pinned_cpu, Some(0));
    }

    #[test]
    fn kthread_park_unpark_and_exit_state_transitions() {
        let ctrl = make_mock_ctrl(501, 5010, Some(0));
        let handle = KthreadHandle {
            ctrl: Some(Arc::clone(&ctrl)),
        };
        assert_eq!(handle.state(), KthreadState::Created);
        assert!(!handle.is_exited());

        ctrl.state
            .store(KthreadState::Running as u8, Ordering::Release);
        assert_eq!(kthread_park(&handle), Ok(()));
        assert!(ctrl.park_requested.load(Ordering::Acquire));

        ctrl.state
            .store(KthreadState::Parked as u8, Ordering::Release);
        assert_eq!(handle.state(), KthreadState::Parked);

        kthread_unpark(&handle);
        assert!(!ctrl.park_requested.load(Ordering::Acquire));
        assert_eq!(handle.state(), KthreadState::Running);

        ctrl.exit_code.store(7, Ordering::Release);
        ctrl.state
            .store(KthreadState::Exited as u8, Ordering::Release);
        ctrl.exited.store(true, Ordering::Release);
        assert!(handle.is_exited());
        assert_eq!(ctrl.exit_code(), 7);
        assert_eq!(kthread_park(&handle), Err(KthreadError::AlreadyStopped));
    }

    /// Register a real, never-scheduled PCB and simulate the start transition.
    pub(crate) fn register_test_kthread() -> (ProcessArc, Arc<KthreadControl>, KthreadHandle) {
        use crate::process::{
            insert_process_for_test, reserve_test_pids, Process, ProcessNameSnapshot,
        };

        mm::publish_heap_budgets();
        let [pid] = reserve_test_pids();
        let pcb = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("direct-exit", ""),
            KTHREAD_DEFAULT_PRIORITY,
        )
        .unwrap();
        pcb.lock().is_kthread = true;
        let mut ctrl = make_mock_ctrl(alloc_kthread_id().unwrap(), pid, None);
        Arc::get_mut(&mut ctrl).unwrap().generation = pcb.lock().generation;
        ctrl.state
            .store(KthreadState::Running as u8, Ordering::Release);
        insert_process_for_test(pid, Arc::clone(&pcb));
        KTHREAD_REGISTRY.lock().insert(Arc::clone(&ctrl)).unwrap();
        let handle = KthreadHandle {
            ctrl: Some(Arc::clone(&ctrl)),
        };
        (pcb, ctrl, handle)
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn kthread_direct_terminate_wakes_joiners_and_reaps_both_detach_orders() {
        let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        for detach_first in [true, false] {
            let (pcb, ctrl, handle) = register_test_kthread();
            let mut handle = Some(handle);
            pcb.lock()
                .switch_reap_pending
                .store(true, Ordering::Release);
            if detach_first {
                drop(handle.take());
            }
            let before = ctrl.wait_q.wake_epoch();
            terminate_process(ctrl.pid, -17);
            assert!(ctrl.is_exited());
            assert_eq!(ctrl.state(), KthreadState::Exited);
            assert_eq!(pcb.lock().state, ProcessState::Zombie);
            let after = ctrl.wait_q.wake_epoch();
            assert_ne!(before, after);
            on_task_terminate(ctrl.pid, 99);
            assert_eq!(ctrl.exit_code(), -17);
            assert_eq!(ctrl.wait_q.wake_epoch(), after);
            drop(handle);
            assert!(ctrl.detached_enqueued.load(Ordering::Acquire));
            drain_detached_kthread_zombies();
            assert!(ctrl.pcb_still_present());
            assert!(KTHREAD_REGISTRY.lock().get_by_id(ctrl.id).is_some());

            pcb.lock()
                .switch_reap_pending
                .store(false, Ordering::Release);
            drain_detached_kthread_zombies();
            assert!(!ctrl.pcb_still_present());
            assert!(ctrl.reaped.load(Ordering::Acquire));
            assert!(KTHREAD_REGISTRY.lock().get_by_id(ctrl.id).is_none());
            assert!(!DETACHED_ZOMBIES
                .lock()
                .entries
                .iter()
                .flatten()
                .any(|e| e.kthread_id == ctrl.id));
        }

        let (_pcb, ctrl, handle) = register_test_kthread();
        terminate_process(ctrl.pid, 42);
        assert!(handle.is_exited());
        assert_eq!(kthread_stop(handle), Ok(42));
        assert!(!ctrl.pcb_still_present());
        assert!(!ctrl.detached_enqueued.load(Ordering::Acquire));
        assert!(KTHREAD_REGISTRY.lock().get_by_id(ctrl.id).is_none());
    }

    #[test]
    fn kthread_wait_key_uniqueness_and_entry_invocation() {
        let ctrl = make_mock_ctrl(601, 6010, None);
        assert_eq!(ctrl.wait_key(), WaitKey::Kthread(601));
        assert_eq!((ctrl.entry)(ctrl.arg), 42);
    }

    #[test]
    fn kthread_detached_zombie_table_exclusive_claim_dedup_and_caps() {
        let mut tbl = DetachedZombieTable::new();
        assert!(tbl.enqueue(1, 10, 100));
        assert!(!tbl.enqueue(1, 10, 100)); // duplicate suppressed
        assert_eq!(tbl.count, 1);

        let mut batch1 = [None; MAX_KTHREADS];
        let mut batch2 = [None; MAX_KTHREADS];
        assert_eq!(tbl.claim_batch(&mut batch1), 1);
        // Second concurrent drainer must NOT claim the same in-flight entry.
        assert_eq!(tbl.claim_batch(&mut batch2), 0);

        // Retry path releases in_flight; reaped path removes entry.
        assert_eq!(tbl.finish_entry(1, false), 1);
        assert_eq!(tbl.claim_batch(&mut batch2), 1);
        assert_eq!(tbl.finish_entry(1, true), 0);

        for i in 0..MAX_KTHREADS {
            assert!(tbl.enqueue((i + 10) as u64, 10 + i, 100 + i as u64));
        }
        assert_eq!(tbl.count, MAX_KTHREADS);
        assert!(!tbl.enqueue(9999, 9999, 9999));
    }
}
