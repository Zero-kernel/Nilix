//! Kernel Threads (`kthread`) Infrastructure
//!
//! Provides Linux-style pure Ring-0 kernel threads (`PF_KTHREAD`):
//! - Runs exclusively in kernel mode (`memory_space == 0`, boot kernel CR3,
//!   `cs = 0x08`, `ss = 0x10`, `rflags = 0x202`) with its own guarded kernel stack.
//! - Immune to userspace signals (`Process::is_kthread = true`) and skipped by the
//!   OOM killer.
//! - Transactional creation (`kthread_create` / `kthread_create_on_cpu`) reserves
//!   scheduler admission up front so `kthread_wake` is infallible; `kthread_run`
//!   creates and starts in one call.
//! - Cooperative lifecycle control: `kthread_should_stop()`, `kthread_park()` /
//!   `kthread_parkme()` / `kthread_unpark()`, and `kthread_stop()` with
//!   generation-checked, once-only zombie reaping and self-stop deadlock guard.
//!
//! # Lock Ordering
//!
//! `KTHREAD_REGISTRY` is a **strict leaf spinlock**:
//! - It is NEVER held across `PROCESS_TABLE`, PCB locks, scheduler admission,
//!   `terminate_process`, `cleanup_zombie`, `notify_wait_key`, or sleeping waits.
//! - Callers clone `Arc<KthreadControl>` out of the registry, drop the lock,
//!   and perform all blocking or process-table operations outside the lock.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::Mutex;

use crate::process::{
    cleanup_zombie, create_process_arc, current_pid, get_process, prepare_scheduler_add_process,
    terminate_process, Priority, ProcessArc, ProcessId, ProcessState, SchedulerAddError,
    SchedulerAddPermit,
};
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};

/// Maximum simultaneously live kernel threads across the system.
pub const MAX_KTHREADS: usize = 64;

/// Default scheduling priority for normal kernel threads.
pub const KTHREAD_DEFAULT_PRIORITY: Priority = 100;

/// Elevated scheduling priority for `HIGHPRI` / reclaim kernel threads.
pub const KTHREAD_HIGHPRI_PRIORITY: Priority = 40;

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
    /// Requested CPU ID exceeds online/max CPU bounds.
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

/// Shared control block for one kernel thread.
pub struct KthreadControl {
    id: u64,
    pid: ProcessId,
    generation: u64,
    entry: KthreadEntry,
    arg: usize,
    pinned_cpu: Option<usize>,
    state: AtomicU8,
    should_stop: AtomicBool,
    park_requested: AtomicBool,
    exited: AtomicBool,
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

    /// Reap the zombie PCB at most once, and only if `PROCESS_TABLE[pid]` still
    /// matches this kthread's exact `generation`.
    fn reap_once_checked(&self) {
        if self.reaped.swap(true, Ordering::AcqRel) {
            return;
        }
        let still_ours =
            get_process(self.pid).is_some_and(|p| p.lock().generation == self.generation);
        if still_ours {
            cleanup_zombie(self.pid);
        }
    }
}

/// Unique owning handle to a kernel thread created via [`kthread_create`] or
/// [`kthread_run`].
///
/// Intentionally non-`Clone` so only one owner can call [`kthread_stop`] and
/// reap the underlying PCB.
pub struct KthreadHandle {
    ctrl: Arc<KthreadControl>,
}

impl KthreadHandle {
    #[inline]
    pub fn id(&self) -> u64 {
        self.ctrl.id
    }

    #[inline]
    pub fn pid(&self) -> ProcessId {
        self.ctrl.pid
    }

    #[inline]
    pub fn state(&self) -> KthreadState {
        self.ctrl.state()
    }

    #[inline]
    pub fn is_exited(&self) -> bool {
        self.ctrl.is_exited()
    }

    #[inline]
    pub fn pinned_cpu(&self) -> Option<usize> {
        self.ctrl.pinned_cpu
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

static NEXT_KTHREAD_ID: AtomicU64 = AtomicU64::new(1);
static KTHREAD_REGISTRY: Mutex<KthreadRegistry> = Mutex::new(KthreadRegistry::new());
static TOTAL_KTHREADS_SPAWNED: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn alloc_kthread_id() -> u64 {
    loop {
        let id = NEXT_KTHREAD_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// Compute the initial x86_64 SysV-ABI-aligned stack pointer (`rsp % 16 == 8`)
/// for entering `extern "C" fn(usize) -> !` via `switch_context`'s `ret`.
#[inline]
pub(crate) fn compute_kthread_initial_rsp(kernel_stack_top: u64) -> u64 {
    (kernel_stack_top & !0xFu64).saturating_sub(8)
}

/// Validate a requested CPU pin against the runtime maximum CPU count.
#[inline]
fn validate_pinned_cpu(cpu: Option<usize>) -> Result<Option<usize>, KthreadError> {
    let Some(cpu_id) = cpu else {
        return Ok(None);
    };
    let limit = cpu_local::max_cpus().min(64);
    if cpu_id >= limit {
        return Err(KthreadError::InvalidCpu);
    }
    Ok(Some(cpu_id))
}

/// Bare-metal Ring-0 entry trampoline reached directly by `arch::switch_context`.
///
/// `switch_context` restores `rdi = ctx.rdi = kthread_id` and enters this
/// function via `ret` with `rsp % 16 == 8` and `IF = 1`.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
extern "C" fn kthread_entry_trampoline(kthread_id: usize) -> ! {
    let ctrl = KTHREAD_REGISTRY.lock().get_by_id(kthread_id as u64);
    let Some(ctrl) = ctrl else {
        kthread_exit(-1);
    };

    ctrl.state
        .store(KthreadState::Running as u8, Ordering::Release);
    notify_wait_key(ctrl.wait_key());

    let code = if ctrl.should_stop.load(Ordering::Acquire) {
        0
    } else {
        (ctrl.entry)(ctrl.arg)
    };
    kthread_exit_with_ctrl(Some(ctrl), code);
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
extern "C" fn kthread_entry_trampoline(_kthread_id: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Create a pure Ring-0 kernel thread in the [`KthreadState::Created`] state.
///
/// The thread's scheduler slot is reserved transactionally; call [`kthread_wake`]
/// to make it runnable.
pub fn kthread_create(
    name: &str,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    kthread_create_with_options(name, KTHREAD_DEFAULT_PRIORITY, None, entry, arg)
}

/// Create a pure Ring-0 kernel thread pinned to a specific CPU.
pub fn kthread_create_on_cpu(
    name: &str,
    cpu_id: usize,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    kthread_create_with_options(name, KTHREAD_DEFAULT_PRIORITY, Some(cpu_id), entry, arg)
}

/// Create a pure Ring-0 kernel thread with explicit priority and optional CPU pin.
pub fn kthread_create_with_options(
    name: &str,
    priority: Priority,
    pinned_cpu: Option<usize>,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let pinned_cpu = validate_pinned_cpu(pinned_cpu)?;

    // Fast fail-closed check before creating a PCB if registry is full.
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

    let kthread_id = alloc_kthread_id();

    let (pid, proc_arc): (ProcessId, ProcessArc) =
        create_process_arc(name, 0, priority).map_err(|_| KthreadError::ProcessCreateFailed)?;

    // Configure the PCB strictly as a Ring-0 kernel thread before scheduler admission.
    let generation = {
        let mut proc = proc_arc.lock();
        proc.is_kthread = true;
        proc.memory_space = 0;
        proc.user_memory_space = 0;
        proc.state = ProcessState::Ready;
        if let Some(cpu_id) = pinned_cpu {
            proc.allowed_cpus = 1u64 << cpu_id;
        }
        let initial_rsp = compute_kthread_initial_rsp(proc.kernel_stack_top.as_u64());
        let entry_addr = kthread_entry_trampoline as *const () as usize as u64;
        let mut ctx = crate::process::Context::new_zeroed();
        ctx.rip = entry_addr;
        ctx.rsp = initial_rsp;
        ctx.rdi = kthread_id;
        ctx.rbp = 0;
        ctx.cs = 0x08;
        ctx.ss = 0x10;
        ctx.rflags = 0x202;
        proc.context = ctx;
        proc.generation
    };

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

    let ctrl = Arc::new(KthreadControl {
        id: kthread_id,
        pid,
        generation,
        entry,
        arg,
        pinned_cpu,
        state: AtomicU8::new(KthreadState::Created as u8),
        should_stop: AtomicBool::new(false),
        park_requested: AtomicBool::new(false),
        exited: AtomicBool::new(false),
        reaped: AtomicBool::new(false),
        exit_code: AtomicI32::new(0),
        pending_permit: Mutex::new(Some(permit)),
        _heap_charge: heap_charge,
    });

    if let Err(err) = KTHREAD_REGISTRY.lock().insert(Arc::clone(&ctrl)) {
        // Drop the reserved scheduler permit (auto-cancels via Drop) and tear down PCB.
        drop(ctrl.pending_permit.lock().take());
        terminate_process(pid, -1);
        ctrl.reap_once_checked();
        return Err(err);
    }

    TOTAL_KTHREADS_SPAWNED.fetch_add(1, Ordering::Relaxed);
    Ok(KthreadHandle { ctrl })
}

/// Wake a newly created or parked kernel thread so it enters the scheduler runqueue.
///
/// Returns `true` if a wakeup or initial scheduler commit was performed.
pub fn kthread_wake(handle: &KthreadHandle) -> bool {
    if handle.ctrl.exited.load(Ordering::Acquire) {
        return false;
    }

    // First wake commits the pre-reserved scheduler permit (infallible).
    let permit = handle.ctrl.pending_permit.lock().take();
    if let Some(p) = permit {
        let _ = handle.ctrl.state.compare_exchange(
            KthreadState::Created as u8,
            KthreadState::Running as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        p.commit();
        if let Some(cpu_id) = handle.ctrl.pinned_cpu {
            crate::wait_kick::kick_target_cpu(cpu_id);
        } else {
            crate::signal::trigger_kick_all();
        }
        notify_wait_key(handle.ctrl.wait_key());
        return true;
    }

    // Already scheduled: notify its WaitKey (wakes parked/sleeping kthread).
    notify_wait_key(handle.ctrl.wait_key());
    if let Some(cpu_id) = handle.ctrl.pinned_cpu {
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

/// Create and immediately start a kernel thread with custom priority and CPU pin.
pub fn kthread_run_with_options(
    name: &str,
    priority: Priority,
    pinned_cpu: Option<usize>,
    entry: KthreadEntry,
    arg: usize,
) -> Result<KthreadHandle, KthreadError> {
    let handle = kthread_create_with_options(name, priority, pinned_cpu, entry, arg)?;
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
    if handle.ctrl.exited.load(Ordering::Acquire) {
        return Err(KthreadError::AlreadyStopped);
    }
    handle.ctrl.park_requested.store(true, Ordering::Release);
    notify_wait_key(handle.ctrl.wait_key());
    Ok(())
}

/// Clear a park request and wake the kernel thread.
pub fn kthread_unpark(handle: &KthreadHandle) {
    handle.ctrl.park_requested.store(false, Ordering::Release);
    let _ = handle.ctrl.state.compare_exchange(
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
            let _ = g.wait_with_timeout(Some(10_000_000)); // 10 ms bounded safety wakeup
        } else {
            crate::force_reschedule();
        }
    }
    if !ctrl.exited.load(Ordering::Acquire) {
        ctrl.state
            .store(KthreadState::Running as u8, Ordering::Release);
    }
}

/// Request a kernel thread to stop, wait for it to exit, reap its zombie PCB,
/// and return its exit code.
///
/// Fails closed with [`KthreadError::WouldDeadlock`] if a kthread tries to stop itself.
pub fn kthread_stop(handle: KthreadHandle) -> Result<i32, KthreadError> {
    if current_pid() == Some(handle.ctrl.pid) {
        return Err(KthreadError::WouldDeadlock);
    }

    let ctrl = handle.ctrl;
    ctrl.should_stop.store(true, Ordering::Release);
    ctrl.park_requested.store(false, Ordering::Release);

    // If the kthread was never woken, dropping its reserved permit cancels
    // scheduler admission cleanly without blocking.
    if let Some(permit) = ctrl.pending_permit.lock().take() {
        drop(permit);
        ctrl.exit_code.store(0, Ordering::Release);
        ctrl.state
            .store(KthreadState::Exited as u8, Ordering::Release);
        ctrl.exited.store(true, Ordering::Release);
        let _ = KTHREAD_REGISTRY.lock().remove_by_id(ctrl.id);
        notify_wait_key(ctrl.wait_key());
        terminate_process(ctrl.pid, 0);
        ctrl.reap_once_checked();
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

    // Wait for cooperative exit.
    let guard = PollWaitGuard::try_acquire(&[key]);
    while !ctrl.exited.load(Ordering::Acquire) {
        if let Some(ref g) = guard {
            g.prepare_scan();
            if ctrl.exited.load(Ordering::Acquire) {
                break;
            }
            let _ = g.wait_with_timeout(Some(5_000_000)); // 5 ms safety bound
        } else {
            crate::force_reschedule();
        }
    }
    drop(guard);

    let code = ctrl.exit_code.load(Ordering::Acquire);
    let _ = KTHREAD_REGISTRY.lock().remove_by_id(ctrl.id);
    ctrl.reap_once_checked();
    Ok(code)
}

/// Terminate the currently executing kernel thread with `code`. Never returns.
pub fn kthread_exit(code: i32) -> ! {
    let ctrl = current_pid().and_then(|pid| KTHREAD_REGISTRY.lock().get_by_pid(pid));
    kthread_exit_with_ctrl(ctrl, code)
}

fn kthread_exit_with_ctrl(ctrl: Option<Arc<KthreadControl>>, code: i32) -> ! {
    let pid = ctrl.as_ref().map(|c| c.pid).or_else(current_pid);
    if let Some(ref c) = ctrl {
        c.exit_code.store(code, Ordering::Release);
        c.state.store(KthreadState::Exited as u8, Ordering::Release);
        c.exited.store(true, Ordering::Release);
        let _ = KTHREAD_REGISTRY.lock().remove_by_id(c.id);
        notify_wait_key(c.wait_key());
    }
    if let Some(pid) = pid {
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
            state: AtomicU8::new(KthreadState::Created as u8),
            should_stop: AtomicBool::new(false),
            park_requested: AtomicBool::new(false),
            exited: AtomicBool::new(false),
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
    fn kthread_cpu_pin_validation_enforces_bounds() {
        assert_eq!(validate_pinned_cpu(None), Ok(None));
        assert_eq!(validate_pinned_cpu(Some(0)), Ok(Some(0)));
        assert_eq!(
            validate_pinned_cpu(Some(cpu_local::max_cpus())),
            Err(KthreadError::InvalidCpu)
        );
        assert_eq!(
            validate_pinned_cpu(Some(usize::MAX)),
            Err(KthreadError::InvalidCpu)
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
            ctrl: Arc::clone(&ctrl),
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
}
