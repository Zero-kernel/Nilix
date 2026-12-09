//! Kernel Threads (`kthread`) Infrastructure
//!
//! Provides Linux-style pure Ring-0 kernel threads (`PF_KTHREAD`):
//! - Runs exclusively in kernel mode (`memory_space == 0`, boot kernel CR3,
//!   `cs = 0x08`, `ss = 0x10`, `rflags = 0x202`) with its own guarded kernel stack.
//! - Immune to userspace signals (`Process::is_kthread = true`, set before
//!   `PROCESS_TABLE` publication), rejected by `sched_setaffinity`, and skipped
//!   by the OOM killer.
//! - Transactional creation (`kthread_create` / `kthread_create_on_cpu`) validates
//!   online CPU masks and verifies scheduler-reserved CPU affinity up front so
//!   `kthread_wake` is infallible.
//! - Dropping an unwoken [`KthreadHandle`] retires its reservation, registry slot,
//!   and PCB immediately; dropping a started handle marks the kthread detached so
//!   its zombie PCB is reaped cleanly after its final context switch.
//! - Cooperative lifecycle control: `kthread_should_stop()`, `kthread_park()` /
//!   `kthread_parkme()` / `kthread_unpark()`, and `kthread_stop()` with
//!   uninterruptible yield-on-signal completion waits and generation-checked
//!   zombie reaping.
//!
//! # Lock Ordering
//!
//! `KTHREAD_REGISTRY` and `DETACHED_ZOMBIES` are **strict leaf spinlocks**:
//! - They are NEVER held across `PROCESS_TABLE`, PCB locks, scheduler admission,
//!   `terminate_process`, `cleanup_zombie`, `notify_wait_key`, or sleeping waits.
//! - Callers clone `Arc<KthreadControl>` out of the registry, drop the lock,
//!   and perform all blocking or process-table operations outside the lock.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::Mutex;

use crate::process::{
    cleanup_zombie, create_kthread_process_arc, current_pid, get_process,
    prepare_scheduler_add_process, sched_online_cpu_mask, terminate_process, KthreadPcbSetup,
    Priority, ProcessArc, ProcessId, SchedulerAddError, SchedulerAddPermit,
};
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};

/// Maximum simultaneously live kernel threads across the system.
pub const MAX_KTHREADS: usize = 64;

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

/// Perform one uninterruptible wait step using `guard`, falling back to an
/// explicit `force_reschedule()` if `PollWaitGuard` returns immediately due to
/// a pending signal (`Interrupted`) or unavailable wait slot.
#[inline]
pub(crate) fn wait_uninterruptible_step(guard: &Option<PollWaitGuard>, timeout_ns: u64) {
    if let Some(ref g) = guard {
        match g.wait_with_timeout(Some(timeout_ns)) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
            _ => crate::force_reschedule(),
        }
    } else {
        crate::force_reschedule();
    }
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
    reaped: AtomicBool,
    exit_code: AtomicI32,
    /// Held between `kthread_create` and `kthread_wake` (auto-cancelled on Drop).
    pending_permit: Mutex<Option<SchedulerAddPermit>>,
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

    /// True if `PROCESS_TABLE[self.pid]` still holds the PCB belonging to this
    /// exact kthread generation.
    #[inline]
    fn pcb_still_present(&self) -> bool {
        pcb_matches_generation(self.pid, self.generation)
    }

    /// Repeatedly attempt `cleanup_zombie(self.pid)` until the kthread has left
    /// its CPU, finished teardown, and disappeared from `PROCESS_TABLE`.
    fn wait_and_reap_checked(&self) {
        if self.reaped.load(Ordering::Acquire) {
            return;
        }
        let key = self.wait_key();
        let guard = PollWaitGuard::try_acquire(&[key]);
        while self.pcb_still_present() {
            cleanup_zombie(self.pid);
            if !self.pcb_still_present() {
                break;
            }
            if let Some(ref g) = guard {
                g.prepare_scan();
                if !self.pcb_still_present() {
                    break;
                }
            }
            wait_uninterruptible_step(&guard, 1_000_000);
        }
        self.reaped.store(true, Ordering::Release);
    }

    /// Retire an unwoken (`Created`) thread whose permit was never committed.
    fn retire_unwoken(&self, permit: SchedulerAddPermit) {
        self.should_stop.store(true, Ordering::Release);
        self.park_requested.store(false, Ordering::Release);
        drop(permit);
        self.exit_code.store(0, Ordering::Release);
        self.state
            .store(KthreadState::Exited as u8, Ordering::Release);
        self.exited.store(true, Ordering::Release);
        let _ = KTHREAD_REGISTRY.lock().remove_by_id(self.id);
        notify_wait_key(self.wait_key());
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
        let permit = ctrl.pending_permit.lock().take();
        if let Some(permit) = permit {
            ctrl.retire_unwoken(permit);
            return;
        }
        // Started kthread detached without `kthread_stop`: publish `detached`
        // with SeqCst before reading `exited` (paired with `kthread_exit`'s
        // SeqCst store `exited = true` + load `detached`) so at least one side
        // observes the handoff and queues deferred zombie reaping.
        ctrl.detached.store(true, Ordering::SeqCst);
        if ctrl.exited.load(Ordering::SeqCst) {
            enqueue_detached_zombie(ctrl.pid, ctrl.generation);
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

    fn get_by_pid(&self, pid: ProcessId) -> Option<Arc<KthreadControl>> {
        self.slots.iter().flatten().find(|c| c.pid == pid).cloned()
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

/// Bounded queue of detached exited kthreads awaiting deferred zombie reaping
/// once their exiting CPU completes its final context switch.
struct DetachedZombieTable {
    entries: [Option<(ProcessId, u64)>; MAX_KTHREADS],
    count: usize,
}

impl DetachedZombieTable {
    const fn new() -> Self {
        Self {
            entries: [None; MAX_KTHREADS],
            count: 0,
        }
    }

    fn enqueue(&mut self, pid: ProcessId, generation: u64) -> bool {
        let mut free: Option<usize> = None;
        for (idx, slot) in self.entries.iter().enumerate() {
            match *slot {
                Some((p, g)) if p == pid && g == generation => return false,
                None if free.is_none() => free = Some(idx),
                _ => {}
            }
        }
        if let Some(idx) = free {
            self.entries[idx] = Some((pid, generation));
            self.count += 1;
            true
        } else {
            false
        }
    }
}

static NEXT_KTHREAD_ID: AtomicU64 = AtomicU64::new(1);
static KTHREAD_REGISTRY: Mutex<KthreadRegistry> = Mutex::new(KthreadRegistry::new());
static DETACHED_ZOMBIES: Mutex<DetachedZombieTable> = Mutex::new(DetachedZombieTable::new());
static DETACHED_ZOMBIE_PENDING: AtomicUsize = AtomicUsize::new(0);
static TOTAL_KTHREADS_SPAWNED: AtomicUsize = AtomicUsize::new(0);

fn enqueue_detached_zombie(pid: ProcessId, generation: u64) {
    let inserted = DETACHED_ZOMBIES.lock().enqueue(pid, generation);
    if inserted {
        // lint-fetch-add: allow
        DETACHED_ZOMBIE_PENDING.fetch_add(1, Ordering::AcqRel);
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
}

/// True when detached exited kthreads are awaiting deferred zombie reaping.
#[inline]
pub fn has_pending_detached_zombies() -> bool {
    DETACHED_ZOMBIE_PENDING.load(Ordering::Acquire) > 0
}

/// Soft-progress reaper for detached exited kthreads.
///
/// Calls `cleanup_zombie(pid)` for each generation-verified detached kthread
/// outside the table lock and removes entries once `PROCESS_TABLE[pid]` clears.
pub fn drain_detached_kthread_zombies() -> usize {
    if !has_pending_detached_zombies() {
        return 0;
    }

    let mut batch: [Option<(ProcessId, u64)>; MAX_KTHREADS] = [None; MAX_KTHREADS];
    let mut n = 0usize;
    {
        let tbl = DETACHED_ZOMBIES.lock();
        for entry in tbl.entries.iter().flatten() {
            if n < MAX_KTHREADS {
                batch[n] = Some(*entry);
                n += 1;
            }
        }
    }

    let mut reaped_count = 0usize;
    let mut still_pending = false;
    for &(pid, generation) in batch.iter().take(n).flatten() {
        if pcb_matches_generation(pid, generation) {
            cleanup_zombie(pid);
        }
        if !pcb_matches_generation(pid, generation) {
            let mut tbl = DETACHED_ZOMBIES.lock();
            for slot in tbl.entries.iter_mut() {
                if *slot == Some((pid, generation)) {
                    *slot = None;
                    tbl.count = tbl.count.saturating_sub(1);
                    DETACHED_ZOMBIE_PENDING.store(tbl.count, Ordering::Release);
                    reaped_count += 1;
                    break;
                }
            }
        } else {
            still_pending = true;
        }
    }

    if still_pending {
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
    let dispatch = {
        let ctrl = KTHREAD_REGISTRY.lock().get_by_id(kthread_id as u64);
        ctrl.map(|c| {
            c.state
                .store(KthreadState::Running as u8, Ordering::Release);
            notify_wait_key(c.wait_key());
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
            cleanup_zombie(pid);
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
            cleanup_zombie(pid);
            return Err(KthreadError::InvalidCpu);
        }
    }

    let ctrl = Arc::new(KthreadControl {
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
        reaped: AtomicBool::new(false),
        exit_code: AtomicI32::new(0),
        pending_permit: Mutex::new(Some(permit)),
        _heap_charge: heap_charge,
    });

    // Save result in a separate statement so the KTHREAD_REGISTRY MutexGuard is
    // strictly dropped BEFORE `retire_unwoken()` re-acquires the registry lock.
    let insert_res = KTHREAD_REGISTRY.lock().insert(Arc::clone(&ctrl));
    if let Err(err) = insert_res {
        let permit = ctrl.pending_permit.lock().take();
        if let Some(p) = permit {
            ctrl.retire_unwoken(p);
        }
        return Err(err);
    }

    // lint-fetch-add: allow
    TOTAL_KTHREADS_SPAWNED.fetch_add(1, Ordering::Relaxed);
    Ok(KthreadHandle { ctrl: Some(ctrl) })
}

/// Wake a newly created or parked kernel thread so it enters the scheduler runqueue.
pub fn kthread_wake(handle: &KthreadHandle) -> bool {
    let ctrl = handle.ctrl();
    if ctrl.exited.load(Ordering::Acquire) {
        return false;
    }

    let permit = ctrl.pending_permit.lock().take();
    if let Some(p) = permit {
        let _ = ctrl.state.compare_exchange(
            KthreadState::Created as u8,
            KthreadState::Running as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        p.commit();
        if let Some(cpu_id) = ctrl.pinned_cpu {
            crate::wait_kick::kick_target_cpu(cpu_id);
        } else {
            crate::signal::trigger_kick_all();
        }
        notify_wait_key(ctrl.wait_key());
        return true;
    }

    notify_wait_key(ctrl.wait_key());
    if let Some(cpu_id) = ctrl.pinned_cpu {
        crate::wait_kick::kick_target_cpu(cpu_id);
    }
    true
}

/// Create and immediately start a kernel thread.
pub fn kthread_run(
    name: &str,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let handle = kthread_create(name, entry, arg)?;
    let _ = kthread_wake(&handle);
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
    let _ = kthread_wake(&handle);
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
    let _ = kthread_wake(&handle);
    Ok(handle)
}

/// Returns `true` if the current task is a kernel thread and `kthread_stop()` has
/// been requested for it.
#[inline]
pub fn kthread_should_stop() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let ctrl = KTHREAD_REGISTRY.lock().get_by_pid(pid);
    ctrl.is_some_and(|c| c.should_stop.load(Ordering::Acquire))
}

/// Returns `true` if the current task is a kernel thread and `kthread_park()` has
/// been requested for it.
#[inline]
pub fn kthread_should_park() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let ctrl = KTHREAD_REGISTRY.lock().get_by_pid(pid);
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
    notify_wait_key(ctrl.wait_key());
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
    let Some(ctrl) = KTHREAD_REGISTRY.lock().get_by_pid(pid) else {
        return;
    };
    let key = ctrl.wait_key();
    let guard = PollWaitGuard::try_acquire(&[key]);
    while ctrl.park_requested.load(Ordering::Acquire) && !ctrl.should_stop.load(Ordering::Acquire) {
        ctrl.state
            .store(KthreadState::Parked as u8, Ordering::Release);
        notify_wait_key(key);
        if let Some(ref g) = guard {
            g.prepare_scan();
            if !ctrl.park_requested.load(Ordering::Acquire)
                || ctrl.should_stop.load(Ordering::Acquire)
            {
                break;
            }
        }
        wait_uninterruptible_step(&guard, 10_000_000);
    }
    if !ctrl.exited.load(Ordering::Acquire) {
        ctrl.state
            .store(KthreadState::Running as u8, Ordering::Release);
    }
}

/// Request a kernel thread to stop, wait for it to exit its CPU and become
/// fully reaped, and return its exit code.
///
/// Fails closed with [`KthreadError::WouldDeadlock`] if a kthread tries to stop itself.
pub fn kthread_stop(mut handle: KthreadHandle) -> Result<i32, KthreadError> {
    let ctrl = handle.ctrl.take().ok_or(KthreadError::NotFound)?;

    if current_pid() == Some(ctrl.pid) {
        return Err(KthreadError::WouldDeadlock);
    }

    ctrl.should_stop.store(true, Ordering::Release);
    ctrl.park_requested.store(false, Ordering::Release);

    let pending = ctrl.pending_permit.lock().take();
    if let Some(permit) = pending {
        ctrl.retire_unwoken(permit);
        return Ok(0);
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

    let key = ctrl.wait_key();
    notify_wait_key(key);
    if let Some(cpu_id) = ctrl.pinned_cpu {
        crate::wait_kick::kick_target_cpu(cpu_id);
    } else {
        crate::signal::trigger_kick_all();
    }

    let guard = PollWaitGuard::try_acquire(&[key]);
    while !ctrl.exited.load(Ordering::Acquire) {
        if let Some(ref g) = guard {
            g.prepare_scan();
            if ctrl.exited.load(Ordering::Acquire) {
                break;
            }
        }
        wait_uninterruptible_step(&guard, 5_000_000);
    }
    drop(guard);

    let code = ctrl.exit_code.load(Ordering::Acquire);
    let _ = KTHREAD_REGISTRY.lock().remove_by_id(ctrl.id);
    ctrl.wait_and_reap_checked();
    Ok(code)
}

/// Terminate the currently executing kernel thread with `code`. Never returns.
pub fn kthread_exit(code: i32) -> ! {
    let (key, detached_reap) = {
        let ctrl = current_pid().and_then(|pid| KTHREAD_REGISTRY.lock().get_by_pid(pid));
        let pid = ctrl.as_ref().map(|c| c.pid).or_else(current_pid);
        if let Some(p) = pid {
            terminate_process(p, code);
        }
        if let Some(c) = ctrl {
            c.exit_code.store(code, Ordering::Release);
            c.state.store(KthreadState::Exited as u8, Ordering::Release);
            // SeqCst paired with `KthreadHandle::drop`'s `detached.store(SeqCst)`
            // + `exited.load(SeqCst)`.
            c.exited.store(true, Ordering::SeqCst);
            let detached_pair = if c.detached.load(Ordering::SeqCst) {
                Some((c.pid, c.generation))
            } else {
                None
            };
            let _ = KTHREAD_REGISTRY.lock().remove_by_id(c.id);
            let k = c.wait_key();
            drop(c);
            (Some(k), detached_pair)
        } else {
            (None, None)
        }
    };

    if let Some((pid, generation)) = detached_reap {
        enqueue_detached_zombie(pid, generation);
    }
    if let Some(k) = key {
        notify_wait_key(k);
    }

    loop {
        crate::force_reschedule();
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        x86_64::instructions::hlt();
        #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
        core::hint::spin_loop();
    }
}

/// Number of currently registered kernel threads.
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
mod tests {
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
            reaped: AtomicBool::new(false),
            exit_code: AtomicI32::new(0),
            pending_permit: Mutex::new(None),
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
        // Offline CPU 1 must be rejected when only CPU 0 is online.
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
        assert_eq!(reg.get_by_pid(1004).unwrap().id(), 5);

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

    #[test]
    fn kthread_wait_key_uniqueness_and_entry_invocation() {
        let ctrl = make_mock_ctrl(601, 6010, None);
        assert_eq!(ctrl.wait_key(), WaitKey::Kthread(601));
        assert_eq!((ctrl.entry)(ctrl.arg), 42);
    }

    #[test]
    fn kthread_detached_zombie_table_deduplicates_and_caps() {
        let mut tbl = DetachedZombieTable::new();
        assert!(tbl.enqueue(10, 100));
        assert!(!tbl.enqueue(10, 100)); // duplicate suppressed
        assert_eq!(tbl.count, 1);
        for i in 1..MAX_KTHREADS {
            assert!(tbl.enqueue(10 + i, 100 + i as u64));
        }
        assert_eq!(tbl.count, MAX_KTHREADS);
        assert!(!tbl.enqueue(9999, 9999));
    }
}
