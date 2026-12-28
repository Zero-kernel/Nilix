//! BSD Process Accounting (`acct(163)` — Linux `struct acct_v3`, 64 bytes)
//!
//! Implements Linux `acct_v3` process accounting records written on thread-group
//! exit when enabled via `acct(const char *filename)`.
//!
//! # Performance, Context & Lock Discipline
//! - `ACCT_ACTIVE` atomic fast-path skips record construction, lock
//!   acquisition, and worker wakeups on process exit when accounting is
//!   disabled (lightweight atomic thread-group exit accumulators remain on
//!   `ThreadGroup` so enabling accounting mid-process still has consistent
//!   group metadata).
//! - Accounting control is scoped to the initial user and PID namespaces
//!   (per-child-PID-namespace sessions are not yet supported).
//! - Process exit (`record_process_exit`) never performs VFS I/O, never
//!   allocates, never spawns kernel threads, never sleeps, and never drops an
//!   `Arc<AcctTarget>` on overflow: it builds the 64-byte record up front,
//!   checks active target and ring capacity under a single leaf spinlock
//!   (`ACCT_STATE`), pushes the entry, drops `ACCT_STATE`, and wakes the
//!   dedicated `kacctd` worker thread via a static `.bss` [`net::WaitQueue`].
//! - `kacctd` is started eagerly from sleepable process context inside
//!   `enable_acct()` before publishing `ACCT_ACTIVE = true`, eliminating lazy
//!   kthread creation or workqueue deque growth on the Zombie exit path.
//! - At most one drainer owns `drainer_active` at a time, serializing 64-byte
//!   appends without holding any accounting spinlock across VFS I/O or
//!   `AcctTarget` drops.
//! - Sequence-tracked completion (`completed_seq` advances strictly AFTER both
//!   the VFS append and `drop(entry)` complete) and explicit target-retirement
//!   tracking (`retiring_targets`) let `disable_acct()`, `enable_acct()` file
//!   switches, and `shutdown_acct()` sleep uninterruptibly on
//!   `ACCT_FLUSH_WAITQ` until every record admitted to the retired target has
//!   finished writing and every retired target descriptor has released its
//!   mount reference.
//! - Lock order: `AcctCtrlGuard` (sleepable) -> `ACCT_WORKER_HANDLE` ->
//!   `ACCT_STATE` (strict leaf spinlock). Candidate VFS `open` happens outside
//!   `AcctCtrlGuard` so a slow open cannot stall `disable_acct()` or shutdown.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

use crate::kthread::KthreadHandle;
use crate::process::{FileDescriptor, ProcessId};
use crate::syscall::SyscallError;

/// Maximum number of 64-byte `acct_v3` records buffered between process exit
/// and asynchronous `kacctd` writeback. Fixed capacity avoids allocation on
/// the exit path and bounds memory even under rapid exit storms.
pub const ACCT_RING_CAP: usize = 256;

/// Maximum records drained by `kacctd` per batch before yielding via
/// `cond_resched()` so sustained exit storms cannot monopolize a CPU.
const ACCT_WORKER_BATCH: usize = 32;

/// Linux `ACCT_VERSION` for `struct acct_v3` (64 bytes).
pub const ACCT_VERSION_V3: u8 = 3;

/// `ac_flag`: process forked but did not `exec`.
pub const AFORK: u8 = 0x01;
/// `ac_flag`: used super-user privileges.
pub const ASU: u8 = 0x02;
/// `ac_flag`: dumped core.
pub const ACORE: u8 = 0x08;
/// `ac_flag`: killed by a signal.
pub const AXSIG: u8 = 0x10;

/// Linux `AHZ` accounting clock frequency (100 Hz = 10 ms ticks).
pub const AHZ: u64 = 100;
/// Nanoseconds per Linux `AHZ` accounting clock tick, derived from [`AHZ`].
const ACCT_NS_PER_TICK: u64 = 1_000_000_000 / AHZ;

/// VFS callbacks registered by `vfs` for opening, appending, and syncing the
/// process accounting backing file without touching process FD tables.
#[derive(Clone, Copy)]
pub struct VfsAcctCallbacks {
    /// Open `path` as a writable regular file (must already exist, matching
    /// Linux `acct(2)` semantics: returns `ENOENT` if missing, `EACCES`/`EISDIR`
    /// if not a writable regular file).
    pub open_existing_regular: fn(&str) -> Result<FileDescriptor, SyscallError>,
    /// Append `data` to the end of the accounting file.
    pub append: fn(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
    /// Flush any buffered writes and backing filesystem metadata/journal for
    /// this accounting descriptor through its own pinned filesystem reference
    /// (ensuring durability even after `MNT_DETACH` lazy unmount).
    pub sync: fn(&FileDescriptor) -> Result<(), SyscallError>,
}

/// Snapshot of process accounting queue and writeback counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AcctStats {
    /// Exit records dropped because the bounded ring was full (or sequence exhausted).
    pub dropped: u64,
    /// Appends that returned an error or wrote 0 bytes.
    pub write_errors: u64,
    /// Appends that wrote a non-zero byte count other than 64 bytes (stream misaligned).
    pub short_writes: u64,
    /// Subsequent records skipped for a session after a partial/misaligned write.
    pub poisoned_skips: u64,
    /// Target retirement durability sync barriers (`fsync` / `shutdown_sync`)
    /// that still failed after bounded transient retries.
    pub sync_errors: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerState {
    Stopped,
    Starting { generation: u64 },
    Running { generation: u64, pid: ProcessId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendOutcome {
    Ok,
    ZeroOrError,
    ShortOrOversized,
    PoisonedSkip,
}

/// Heap-admitted wrapper around an active BSD accounting backing descriptor.
///
/// `fd` is declared before `_charge` so descriptor cleanup precedes uncharging
/// `HeapClass::Vfs` from the whole-heap admission ledger when the last
/// `Arc<AcctTarget>` drops outside `ACCT_STATE`.
struct AcctTarget {
    fd: FileDescriptor,
    _charge: mm::HeapCharge,
}

/// Maximum retry attempts on transient admission/contention errors
/// (`ENOMEM`/`EAGAIN`) during sleepable accounting target retirement sync.
const ACCT_SYNC_TRANSIENT_RETRIES: usize = 3;

/// Run a best-effort durability sync on a retiring accounting target outside
/// `ACCT_STATE`, retrying boundedly on transient admission failures and
/// recording persistent errors in `AcctStats::sync_errors` with rate-limited
/// logging.
fn sync_target_with<F>(fd: &FileDescriptor, mut sync_fn: F)
where
    F: FnMut(&FileDescriptor) -> Result<(), SyscallError>,
{
    let mut last_err = None;
    for attempt in 0..=ACCT_SYNC_TRANSIENT_RETRIES {
        match sync_fn(fd) {
            Ok(()) => return,
            Err(err @ (SyscallError::ENOMEM | SyscallError::EAGAIN))
                if attempt < ACCT_SYNC_TRANSIENT_RETRIES =>
            {
                last_err = Some(err);
                crate::scheduler_hook::cond_resched();
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    if let Some(err) = last_err {
        let count = {
            let mut state = ACCT_STATE.lock();
            state.stats.sync_errors = state.stats.sync_errors.saturating_add(1);
            state.stats.sync_errors
        };
        if count <= 8 || count.is_power_of_two() {
            klog_always!(
                "acct: retiring target durability sync failed (err={:?}, sync_errors={})",
                err,
                count
            );
        }
    }
}

/// Test-only override for `AcctTarget::drop()` durability sync so hosted unit
/// tests can verify `AcctTarget::drop()` -> `sync_target_with()` ->
/// `AcctStats::sync_errors` end-to-end without VFS global callback registration.
#[cfg(test)]
static TEST_ACCT_SYNC_HOOK: Mutex<Option<fn(&FileDescriptor) -> Result<(), SyscallError>>> =
    Mutex::new(None);

impl Drop for AcctTarget {
    fn drop(&mut self) {
        // Best-effort durability barrier through the descriptor's own pinned
        // filesystem reference BEFORE releasing `self.fd` (and its
        // `MountWriterGuard`), so lazily detached mounts (`MNT_DETACH`) with
        // other retained references flush drained records to media before
        // rotation, `acct(NULL)`, or terminal shutdown power-off. Transient
        // admission failures are retried boundedly; persistent failures are
        // recorded in `AcctStats::sync_errors`.
        // Safe because the final `Arc<AcctTarget>` drops strictly from live
        // sleepable context (never in Zombie exit or under `ACCT_STATE`).
        #[cfg(test)]
        if let Some(test_sync) = *TEST_ACCT_SYNC_HOOK.lock() {
            sync_target_with(&self.fd, test_sync);
            return;
        }
        if let Some(cbs) = VFS_ACCT_CALLBACKS.get() {
            sync_target_with(&self.fd, cbs.sync);
        }
    }
}

impl AcctTarget {
    fn try_new(fd: FileDescriptor) -> Result<Arc<Self>, SyscallError> {
        let bytes = mm::arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = mm::try_reserve_heap(mm::HeapClass::Vfs, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            fd,
            _charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pid1ShutdownRequest {
    exit_code: i32,
    teardown_completed: bool,
}

#[derive(Clone, Copy)]
struct IdleShutdownRequest {
    reboot: bool,
    finish: fn(bool) -> !,
}

/// RAII tracker for an `Arc<AcctTarget>` that has been removed from
/// `ACCT_STATE.target` and is being destroyed outside `ACCT_STATE`.
///
/// Ensures `ACCT_STATE.retiring_targets` remains non-zero until after
/// `drop(target)` completes (releasing its `MountWriterGuard`), then wakes
/// `ACCT_FLUSH_WAITQ` (and `ACCT_WORKER_WAITQ` when the final retirement
/// completes during terminal shutdown) so synchronous `disable_acct()` /
/// `shutdown_acct()` and `kacctd` shutdown sync cannot race descriptor
/// destruction.
struct RetiringTarget(Option<Arc<AcctTarget>>);

impl Drop for RetiringTarget {
    fn drop(&mut self) {
        if let Some(target) = self.0.take() {
            drop(target);
            let wake_worker = {
                let mut state = ACCT_STATE.lock();
                state.retiring_targets = state.retiring_targets.saturating_sub(1);
                state.retiring_targets == 0
                    && (state.shutdown
                        || state.pid1_shutdown.is_some()
                        || state.idle_shutdown.is_some())
            };
            ACCT_FLUSH_WAITQ.wake_all();
            if wake_worker {
                ACCT_WORKER_WAITQ.wake_one();
            }
        }
    }
}

struct AcctPendingEntry {
    seq: u64,
    session_id: u64,
    target: Arc<AcctTarget>,
    record: [u8; 64],
}

struct AcctState {
    target: Option<Arc<AcctTarget>>,
    /// Number of `Arc<AcctTarget>` handles removed from `self.target` whose
    /// out-of-lock destruction has not yet finished.
    retiring_targets: usize,
    session_id: u64,
    /// If an append to a session writes a partial/oversized record (`n != 64`),
    /// record that session ID so remaining queued entries for that session are
    /// skipped rather than extending a misaligned 64-byte binary stream.
    poisoned_session: Option<u64>,
    /// Terminal shutdown latch: once `shutdown_acct()` runs, no new accounting
    /// session may be installed.
    shutdown: bool,
    /// Deferred PID 1 completion handoff executed by live sleepable `kacctd`
    /// (or startup-failure recovery) strictly after every admitted accounting
    /// record has drained and every retired target descriptor has dropped.
    pid1_shutdown: Option<Pid1ShutdownRequest>,
    /// Terminal BSP idle-loop shutdown handoff (ACPI power button / Ring-0
    /// shell `reboot`/`poweroff`) executed directly by live sleepable `kacctd`
    /// (including final hardware reboot/power-off) after draining all records,
    /// releasing retired target descriptors, and syncing filesystems.
    idle_shutdown: Option<IdleShutdownRequest>,
    entries: [Option<AcctPendingEntry>; ACCT_RING_CAP],
    head: usize,
    len: usize,
    /// Monotonic sequence number assigned to each accepted record.
    enqueued_seq: u64,
    /// Highest sequence number whose append AND `AcctTarget` drop have
    /// fully completed. Always satisfies `completed_seq <= enqueued_seq`.
    completed_seq: u64,
    /// Sequence number currently popped and being appended outside `ACCT_STATE`.
    in_flight_seq: Option<u64>,
    /// Exclusive ownership of draining the ring. Guarantees at most one
    /// concurrent writer so 64-byte records never interleave, without holding
    /// `ACCT_STATE` across VFS I/O.
    drainer_active: bool,
    worker: WorkerState,
    worker_gen: u64,
    stats: AcctStats,
}

impl AcctState {
    const fn new() -> Self {
        Self {
            target: None,
            retiring_targets: 0,
            session_id: 0,
            poisoned_session: None,
            shutdown: false,
            pid1_shutdown: None,
            idle_shutdown: None,
            entries: [const { None }; ACCT_RING_CAP],
            head: 0,
            len: 0,
            enqueued_seq: 0,
            completed_seq: 0,
            in_flight_seq: None,
            drainer_active: false,
            worker: WorkerState::Stopped,
            worker_gen: 0,
            stats: AcctStats {
                dropped: 0,
                write_errors: 0,
                short_writes: 0,
                poisoned_skips: 0,
                sync_errors: 0,
            },
        }
    }

    /// Track an `Arc<AcctTarget>` removed from `self.target` until its
    /// out-of-lock destruction completes.
    fn retire_target(&mut self, old: Option<Arc<AcctTarget>>) -> RetiringTarget {
        if old.is_some() {
            self.retiring_targets = self.retiring_targets.saturating_add(1);
        }
        RetiringTarget(old)
    }

    /// Atomically validate active target, ring capacity, and sequence space
    /// before cloning the target `Arc<AcctTarget>` and pushing into the
    /// bounded ring. Never drops an `Arc<AcctTarget>` on overflow.
    /// Returns `Some(need_wake)` when the record was admitted.
    fn try_admit_active(&mut self, record: [u8; 64]) -> Option<bool> {
        if self.shutdown {
            return None;
        }
        let target_ref = self.target.as_ref()?;
        if self.len >= ACCT_RING_CAP {
            self.stats.dropped = self.stats.dropped.saturating_add(1);
            return None;
        }
        let Some(seq) = self.enqueued_seq.checked_add(1) else {
            self.stats.dropped = self.stats.dropped.saturating_add(1);
            return None;
        };
        let target = Arc::clone(target_ref);
        let tail = (self.head + self.len) % ACCT_RING_CAP;
        self.entries[tail] = Some(AcctPendingEntry {
            seq,
            session_id: self.session_id,
            target,
            record,
        });
        self.len += 1;
        self.enqueued_seq = seq;
        let need_wake = self.len == 1 || !self.drainer_active;
        Some(need_wake)
    }

    fn pop(&mut self) -> Option<AcctPendingEntry> {
        if self.len == 0 {
            return None;
        }
        let entry = self.entries[self.head].take();
        self.head = (self.head + 1) % ACCT_RING_CAP;
        self.len -= 1;
        entry
    }
}

static VFS_ACCT_CALLBACKS: spin::Once<VfsAcctCallbacks> = spin::Once::new();
static ACCT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACCT_STATE: Mutex<AcctState> = Mutex::new(AcctState::new());
static ACCT_WORKER_HANDLE: Mutex<Option<KthreadHandle>> = Mutex::new(None);
static ACCT_WORKER_WAITQ: net::WaitQueue = net::WaitQueue::new_const();
static ACCT_FLUSH_WAITQ: net::WaitQueue = net::WaitQueue::new_const();
static ACCT_CTRL_WAITQ: net::WaitQueue = net::WaitQueue::new_const();
static ACCT_CTRL_LOCKED: AtomicBool = AtomicBool::new(false);

/// Sleepable control-path serialization guard for `enable_acct`, `disable_acct`,
/// and `shutdown_acct`. Never acquired on the process-exit path or by `kacctd`.
struct AcctCtrlGuard;

impl AcctCtrlGuard {
    fn acquire() -> Self {
        loop {
            let epoch = ACCT_CTRL_WAITQ.wake_epoch();
            if ACCT_CTRL_LOCKED
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Self;
            }
            acct_wait_uninterruptible(&ACCT_CTRL_WAITQ, epoch, 50_000_000);
        }
    }
}

impl Drop for AcctCtrlGuard {
    fn drop(&mut self) {
        ACCT_CTRL_LOCKED.store(false, Ordering::Release);
        ACCT_CTRL_WAITQ.wake_all();
    }
}

#[inline]
fn acct_wait_uninterruptible(wait_q: &net::WaitQueue, epoch: u64, timeout_ns: u64) {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        match crate::syscall::wait_queue_uninterruptible_since(wait_q, epoch, Some(timeout_ns)) {
            net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
            _ => crate::force_reschedule(),
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        let _ = (wait_q, epoch, timeout_ns);
        core::hint::spin_loop();
    }
}

/// Register VFS callbacks for BSD process accounting during VFS initialization.
pub fn register_vfs_acct_callbacks(callbacks: VfsAcctCallbacks) {
    VFS_ACCT_CALLBACKS.call_once(|| callbacks);
}

#[inline]
pub fn is_active() -> bool {
    ACCT_ACTIVE.load(Ordering::Acquire)
}

/// Observability accessor: number of accounting records dropped due to ring
/// saturation (for kernel diagnostics and unit tests).
#[inline]
pub fn dropped_records() -> u64 {
    ACCT_STATE.lock().stats.dropped
}

/// Observability accessor: snapshot accounting queue and writeback counters
/// (for kernel diagnostics and unit tests).
#[inline]
pub fn stats() -> AcctStats {
    ACCT_STATE.lock().stats
}

/// Linux `include/linux/kdev_t.h::old_encode_dev` legacy 16-bit device number
/// encoder used by `struct acct_v3.ac_tty` (`(major << 8) | minor`).
#[inline]
pub const fn encode_old_tty_dev(major: u16, minor: u32) -> u16 {
    (major << 8) | (minor as u16)
}

/// Linux `kernel/acct.c::encode_float` IEEE 754 binary32 bit encoder with
/// truncating mantissa shift, matching Linux `acct_v3.ac_etime` bit-for-bit.
#[inline]
pub fn encode_float(mut value: u64) -> u32 {
    if value == 0 {
        return 0;
    }
    let mut exp: u32 = 190;
    while (value as i64) > 0 {
        value <<= 1;
        exp -= 1;
    }
    let u = ((value >> 40) as u32) & 0x007f_ffff;
    u | (exp << 23)
}

/// Linux `comp_t` 16-bit base-8 floating-point encoder (3-bit exponent, 13-bit mantissa).
/// Matches Linux `kernel/acct.c::encode_comp_t`.
#[inline]
pub fn encode_comp_t(mut value: u64) -> u16 {
    const MANTSIZE: u32 = 13;
    const MAXFRACT: u64 = (1 << MANTSIZE) - 1;
    let mut exp: u16 = 0;
    let mut rnd: u64 = 0;

    while value > MAXFRACT {
        rnd = value & (1 << 2);
        value >>= 3;
        exp += 1;
    }
    if rnd != 0 && {
        value += 1;
        value > MAXFRACT
    } {
        value >>= 3;
        exp += 1;
    }
    if exp > 7 {
        return 0xffff;
    }
    (exp << MANTSIZE) | (value as u16)
}

/// Linux `struct acct_v3` (exact 64-byte ABI layout on x86-64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AcctV3 {
    pub ac_flag: u8,
    pub ac_version: u8,
    pub ac_tty: u16,
    pub ac_exitcode: u32,
    pub ac_uid: u32,
    pub ac_gid: u32,
    pub ac_pid: u32,
    pub ac_ppid: u32,
    pub ac_btime: u32,
    pub ac_etime: f32,
    pub ac_utime: u16,
    pub ac_stime: u16,
    pub ac_mem: u16,
    pub ac_io: u16,
    pub ac_rw: u16,
    pub ac_minflt: u16,
    pub ac_majflt: u16,
    pub ac_swaps: u16,
    pub ac_comm: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<AcctV3>() == 64);

impl AcctV3 {
    /// Serialize this 64-byte `acct_v3` record into little-endian bytes.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0] = self.ac_flag;
        out[1] = self.ac_version;
        out[2..4].copy_from_slice(&self.ac_tty.to_le_bytes());
        out[4..8].copy_from_slice(&self.ac_exitcode.to_le_bytes());
        out[8..12].copy_from_slice(&self.ac_uid.to_le_bytes());
        out[12..16].copy_from_slice(&self.ac_gid.to_le_bytes());
        out[16..20].copy_from_slice(&self.ac_pid.to_le_bytes());
        out[20..24].copy_from_slice(&self.ac_ppid.to_le_bytes());
        out[24..28].copy_from_slice(&self.ac_btime.to_le_bytes());
        out[28..32].copy_from_slice(&self.ac_etime.to_bits().to_le_bytes());
        out[32..34].copy_from_slice(&self.ac_utime.to_le_bytes());
        out[34..36].copy_from_slice(&self.ac_stime.to_le_bytes());
        out[36..38].copy_from_slice(&self.ac_mem.to_le_bytes());
        out[38..40].copy_from_slice(&self.ac_io.to_le_bytes());
        out[40..42].copy_from_slice(&self.ac_rw.to_le_bytes());
        out[42..44].copy_from_slice(&self.ac_minflt.to_le_bytes());
        out[44..46].copy_from_slice(&self.ac_majflt.to_le_bytes());
        out[46..48].copy_from_slice(&self.ac_swaps.to_le_bytes());
        out[48..64].copy_from_slice(&self.ac_comm);
        out
    }
}

fn complete_pid1_shutdown_request(req: Pid1ShutdownRequest) {
    crate::syscall::invoke_vfs_shutdown_sync();
    if req.teardown_completed {
        klog_always!(
            "CI-EXIT pid=1 code={} stage=teardown-complete",
            req.exit_code
        );
    }
    drivers::vga_buffer::flush_serial_sync();
}

/// Recover from a failed `kacctd` startup: transition matching `Starting`
/// back to `Stopped` and take ownership of any pending PID 1 or idle shutdown
/// handoff that arrived while `kthread_run()` was in flight so shutdown
/// completion can never be stranded.
fn handle_worker_startup_failure_with<F>(
    generation: u64,
    append_fn: F,
    complete_pid1: fn(Pid1ShutdownRequest),
) where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    let (retired, target_seq, idle_req, pid1_req) = {
        let mut state = ACCT_STATE.lock();
        if matches!(
            state.worker,
            WorkerState::Starting { generation: g } if g == generation
        ) {
            state.worker = WorkerState::Stopped;
        }
        let idle = state.idle_shutdown.take();
        let pid1 = state.pid1_shutdown.take();
        let retired = if idle.is_some() || pid1.is_some() {
            let old = state.target.take();
            state.retire_target(old)
        } else {
            RetiringTarget(None)
        };
        (retired, state.enqueued_seq, idle, pid1)
    };
    drop(retired);
    ACCT_FLUSH_WAITQ.wake_all();

    if idle_req.is_some() || pid1_req.is_some() {
        flush_to_seq_with(target_seq, append_fn);
        if let Some(req) = idle_req {
            crate::syscall::invoke_vfs_shutdown_sync();
            (req.finish)(req.reboot);
        }
        if let Some(req) = pid1_req {
            complete_pid1(req);
        }
    }
}

/// Ensure the dedicated `kacctd` background worker is running before enabling
/// process accounting on bare metal. Caller MUST hold `AcctCtrlGuard`.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
fn ensure_worker_started() -> Result<(), SyscallError> {
    let generation = {
        let mut state = ACCT_STATE.lock();
        if state.shutdown {
            return Err(SyscallError::EACCES);
        }
        match state.worker {
            WorkerState::Running { .. } | WorkerState::Starting { .. } => return Ok(()),
            WorkerState::Stopped => {
                let next_gen = state
                    .worker_gen
                    .checked_add(1)
                    .ok_or(SyscallError::EOVERFLOW)?;
                state.worker_gen = next_gen;
                state.worker = WorkerState::Starting {
                    generation: next_gen,
                };
                next_gen
            }
        }
    };

    match crate::kthread::kthread_run("kacctd", acct_worker_main, generation as usize) {
        Ok(handle) => {
            let pid = handle.pid();
            let prev_handle = ACCT_WORKER_HANDLE.lock().replace(handle);
            drop(prev_handle);
            {
                let mut state = ACCT_STATE.lock();
                if matches!(
                    state.worker,
                    WorkerState::Starting { generation: g } if g == generation
                ) {
                    state.worker = WorkerState::Running { generation, pid };
                }
            }
            ACCT_WORKER_WAITQ.wake_one();
            Ok(())
        }
        Err(_) => {
            handle_worker_startup_failure_with(
                generation,
                default_append,
                complete_pid1_shutdown_request,
            );
            Err(SyscallError::ENOMEM)
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
fn ensure_worker_started() -> Result<(), SyscallError> {
    Ok(())
}

/// Dedicated kernel thread (`kacctd`) that drains queued `acct_v3` records from
/// sleepable kernel thread context in bounded batches.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
fn acct_worker_main(gen_raw: usize) -> i32 {
    let generation = gen_raw as u64;
    let my_pid = crate::process::current_pid().unwrap_or(0);

    struct WorkerExitGuard {
        generation: u64,
    }
    impl Drop for WorkerExitGuard {
        fn drop(&mut self) {
            {
                let mut state = ACCT_STATE.lock();
                let matches_gen = match state.worker {
                    WorkerState::Starting { generation: g }
                    | WorkerState::Running { generation: g, .. } => g == self.generation,
                    WorkerState::Stopped => false,
                };
                if matches_gen {
                    state.worker = WorkerState::Stopped;
                    state.drainer_active = false;
                }
            }
            ACCT_FLUSH_WAITQ.wake_all();
        }
    }

    let _exit_guard = WorkerExitGuard { generation };
    {
        let mut state = ACCT_STATE.lock();
        match state.worker {
            WorkerState::Starting { generation: g } if g == generation => {
                state.worker = WorkerState::Running {
                    generation,
                    pid: my_pid,
                };
            }
            WorkerState::Running { generation: g, .. } if g == generation => {
                state.worker = WorkerState::Running {
                    generation,
                    pid: my_pid,
                };
            }
            _ => return 0,
        }
    }

    while !crate::kthread::kthread_should_stop() {
        let epoch = ACCT_WORKER_WAITQ.wake_epoch();
        let (gen_still_current, retired_target, claimed, idle_req, pid1_req) = {
            let mut state = ACCT_STATE.lock();
            let current = matches!(
                state.worker,
                WorkerState::Running { generation: g, .. } if g == generation
            );
            if !current {
                (false, RetiringTarget(None), false, None, None)
            } else if state.shutdown && state.target.is_some() {
                let old = state.target.take();
                let retired = state.retire_target(old);
                (true, retired, false, None, None)
            } else if state.len > 0 && !state.drainer_active {
                state.drainer_active = true;
                (true, RetiringTarget(None), true, None, None)
            } else if state.len == 0
                && !state.drainer_active
                && state.in_flight_seq.is_none()
                && state.target.is_none()
                && state.retiring_targets == 0
            {
                let idle = state.idle_shutdown.take();
                let pid1 = if idle.is_some() {
                    None
                } else {
                    state.pid1_shutdown.take()
                };
                (true, RetiringTarget(None), false, idle, pid1)
            } else {
                (true, RetiringTarget(None), false, None, None)
            }
        };

        if retired_target.0.is_some() {
            // Release retired accounting target strictly outside `ACCT_STATE`,
            // decrementing `retiring_targets` and waking waiters on drop, then
            // re-check state before running any terminal shutdown sync.
            drop(retired_target);
            continue;
        }

        if !gen_still_current {
            break;
        }
        if claimed {
            let (_, has_more) = drain_batch_as_owner_with(ACCT_WORKER_BATCH, default_append);
            if has_more {
                crate::scheduler_hook::cond_resched();
            }
            continue;
        }
        if let Some(req) = idle_req {
            // Every admitted accounting record has drained and every retired
            // target descriptor has released its mount reference. Run VFS
            // shutdown sync and the terminal hardware action directly from
            // live sleepable `kacctd` context (never returning to sleep on a
            // single-CPU machine while the BSP idle stack waits).
            crate::syscall::invoke_vfs_shutdown_sync();
            (req.finish)(req.reboot);
        }
        if let Some(req) = pid1_req {
            // Every admitted accounting record (including thread group 1's own
            // exit record) has drained and released its mount reference.
            complete_pid1_shutdown_request(req);
            continue;
        }

        acct_wait_uninterruptible(&ACCT_WORKER_WAITQ, epoch, 5_000_000_000);
    }

    0
}

fn default_append(target: &FileDescriptor, raw: &[u8]) -> Result<usize, SyscallError> {
    let Some(cbs) = VFS_ACCT_CALLBACKS.get() else {
        return Err(SyscallError::EOPNOTSUPP);
    };
    (cbs.append)(target, raw)
}

/// Enable BSD process accounting writing to an existing regular file at `path`.
///
/// Opens and validates the candidate file BEFORE acquiring the accounting
/// control guard so a slow/blocked open cannot delay `disable_acct()` or
/// shutdown. When replacing an active accounting file, flushes all records
/// previously admitted to the old file (including dropping its descriptor)
/// before returning.
pub fn enable_acct(path: &str) -> Result<(), SyscallError> {
    if path.is_empty() {
        return Err(SyscallError::ENOENT);
    }
    let cbs = VFS_ACCT_CALLBACKS.get().ok_or(SyscallError::EOPNOTSUPP)?;
    // Open candidate strictly outside `AcctCtrlGuard` and `ACCT_STATE`.
    let fd = (cbs.open_existing_regular)(path)?;
    let arc_target = AcctTarget::try_new(fd)?;
    install_target_and_flush_previous(arc_target, default_append)
}

fn install_target_and_flush_previous<F>(
    arc_target: Arc<AcctTarget>,
    append_fn: F,
) -> Result<(), SyscallError>
where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    let _ctrl = AcctCtrlGuard::acquire();
    if ACCT_STATE.lock().shutdown {
        drop(arc_target);
        return Err(SyscallError::EACCES);
    }
    ensure_worker_started()?;

    let install_result: Result<(RetiringTarget, u64, bool), (Arc<AcctTarget>, SyscallError)> = {
        let mut state = ACCT_STATE.lock();
        if state.shutdown {
            Err((arc_target, SyscallError::EACCES))
        } else if let Some(next_session) = state.session_id.checked_add(1) {
            state.session_id = next_session;
            let prev = state.target.replace(arc_target);
            let had_prev = prev.is_some();
            let retired = state.retire_target(prev);
            ACCT_ACTIVE.store(true, Ordering::Release);
            let prev_seq = if had_prev { state.enqueued_seq } else { 0 };
            Ok((retired, prev_seq, had_prev))
        } else {
            Err((arc_target, SyscallError::EOVERFLOW))
        }
    };

    let (old, prev_seq, had_prev) = match install_result {
        Ok(ok) => ok,
        Err((rejected_fd, err)) => {
            // Release candidate descriptor strictly outside `ACCT_STATE`.
            drop(rejected_fd);
            return Err(err);
        }
    };

    drop(old);
    if had_prev || prev_seq > 0 {
        flush_to_seq_with(prev_seq, append_fn);
    }
    Ok(())
}

/// Disable BSD process accounting, flush all previously admitted records from
/// process context, and release the active accounting file before returning.
pub fn disable_acct() {
    disable_acct_with(default_append);
}

fn disable_acct_with<F>(append_fn: F)
where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    let _ctrl = AcctCtrlGuard::acquire();
    let (old, target_seq) = {
        let mut state = ACCT_STATE.lock();
        ACCT_ACTIVE.store(false, Ordering::Release);
        let prev = state.target.take();
        let retired = state.retire_target(prev);
        (retired, state.enqueued_seq)
    };
    drop(old);
    flush_to_seq_with(target_seq, append_fn);
}

/// Permanently close accounting admission and flush all previously admitted
/// records prior to final VFS shutdown synchronization (`sys_reboot` restart,
/// halt, power-off, and kexec pre-handoff). Idempotent.
///
/// Must be called from a live, sleepable process context (never from a Zombie
/// exit or softirq context).
pub fn shutdown_acct() {
    shutdown_acct_with(default_append);
}

fn shutdown_acct_with<F>(append_fn: F)
where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    let _ctrl = AcctCtrlGuard::acquire();
    let (old, target_seq) = {
        let mut state = ACCT_STATE.lock();
        state.shutdown = true;
        ACCT_ACTIVE.store(false, Ordering::Release);
        let prev = state.target.take();
        let retired = state.retire_target(prev);
        (retired, state.enqueued_seq)
    };
    drop(old);
    flush_to_seq_with(target_seq, append_fn);
}

/// Atomically latch permanent accounting shutdown when no running worker,
/// target, or queued/in-flight/retiring work exists.
///
/// Called by thread group 1's last live member BEFORE `publish_zombie_locked()`
/// so a system that has not yet activated a running `kacctd` worker (including
/// an in-flight first `WorkerState::Starting` transition whose `kthread_run()`
/// may fail before PID 1 finishes teardown) performs VFS shutdown sync while
/// PID 1 is still a live, sleepable process (zero VFS I/O or heap allocation
/// after Zombie publication). Any concurrent `enable_acct()` that finishes
/// `kthread_run()` afterwards observes `state.shutdown == true` and rejects
/// target publication cleanly.
pub fn try_latch_shutdown_without_worker() -> bool {
    let mut state = ACCT_STATE.lock();
    if !matches!(state.worker, WorkerState::Running { .. })
        && state.target.is_none()
        && state.len == 0
        && state.in_flight_seq.is_none()
        && state.retiring_targets == 0
    {
        state.shutdown = true;
        ACCT_ACTIVE.store(false, Ordering::Release);
        true
    } else {
        false
    }
}

/// Hand off PID 1 final accounting drain, VFS shutdown sync, and `CI-EXIT`
/// emission to the live sleepable `kacctd` worker (or startup-failure recovery
/// if `kthread_run()` fails concurrently) when accounting was activated.
///
/// Safe to call from PID 1's already-Zombie exit teardown: acquires only the
/// leaf `ACCT_STATE` spinlock, performs zero heap allocation, zero VFS I/O,
/// zero `AcctTarget` drops, and never sleeps.
///
/// Returns `true` when `kacctd` (or startup-failure recovery) owns the final
/// drain + VFS sync + `CI-EXIT` sequence, or `false` when no worker is active.
pub fn request_pid1_shutdown_handoff(exit_code: i32, teardown_completed: bool) -> bool {
    let handed_off = {
        let mut state = ACCT_STATE.lock();
        state.shutdown = true;
        ACCT_ACTIVE.store(false, Ordering::Release);
        if matches!(
            state.worker,
            WorkerState::Starting { .. } | WorkerState::Running { .. }
        ) {
            state.pid1_shutdown = Some(Pid1ShutdownRequest {
                exit_code,
                teardown_completed,
            });
            true
        } else {
            false
        }
    };
    if handed_off {
        ACCT_WORKER_WAITQ.wake_one();
    }
    handed_off
}

/// Orderly terminal shutdown coordinator for non-process BSP idle-loop callers
/// (ACPI power-button handlers and Ring-0 shell `reboot`/`poweroff` commands).
///
/// Closes accounting admission immediately without calling
/// `wait_queue_uninterruptible_since`. When `kacctd` is active (`Starting` or
/// `Running`), transfers ownership of the complete terminal shutdown (draining
/// all records, releasing retired target descriptors, invoking VFS shutdown
/// sync, and calling `finish(reboot) -> !`) directly to live sleepable
/// `kacctd` (or startup-failure recovery) so a single-CPU machine can never
/// hang with `kacctd` sleeping while the BSP idle stack stays suspended.
pub fn execute_idle_shutdown_and_halt(reboot: bool, finish: fn(bool) -> !) -> ! {
    let (worker_active, target_seq, fallback_old) = {
        let mut state = ACCT_STATE.lock();
        state.shutdown = true;
        ACCT_ACTIVE.store(false, Ordering::Release);
        if matches!(
            state.worker,
            WorkerState::Starting { .. } | WorkerState::Running { .. }
        ) {
            state.idle_shutdown = Some(IdleShutdownRequest { reboot, finish });
            (true, state.enqueued_seq, RetiringTarget(None))
        } else {
            let prev = state.target.take();
            let retired = state.retire_target(prev);
            (false, state.enqueued_seq, retired)
        }
    };

    if !worker_active {
        drop(fallback_old);
        flush_to_seq_with(target_seq, default_append);
        crate::syscall::invoke_vfs_shutdown_sync();
        finish(reboot);
    }

    loop {
        let fallback_req = {
            let mut state = ACCT_STATE.lock();
            if matches!(state.worker, WorkerState::Stopped) {
                if let Some(req) = state.idle_shutdown.take() {
                    let prev = state.target.take();
                    let retired = state.retire_target(prev);
                    Some((req, retired, state.enqueued_seq))
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((req, retired, seq)) = fallback_req {
            drop(retired);
            flush_to_seq_with(seq, default_append);
            crate::syscall::invoke_vfs_shutdown_sync();
            (req.finish)(req.reboot);
        }
        ACCT_WORKER_WAITQ.wake_one();
        crate::reschedule_if_needed();
        core::hint::spin_loop();
    }
}

/// Drain up to `max_batch` queued accounting records while the caller already
/// holds logical ownership of `drainer_active == true`. No accounting spinlock
/// is held across `append_fn` or `FileDescriptor` destruction, and
/// `completed_seq` advances strictly after both finish.
///
/// Returns `(records_processed, has_more_queued)`.
fn drain_batch_as_owner_with<F>(max_batch: usize, mut append_fn: F) -> (usize, bool)
where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    struct DrainerOwnerGuard {
        active: bool,
    }
    impl Drop for DrainerOwnerGuard {
        fn drop(&mut self) {
            if self.active {
                ACCT_STATE.lock().drainer_active = false;
                ACCT_FLUSH_WAITQ.wake_all();
            }
        }
    }

    let mut owner_guard = DrainerOwnerGuard { active: true };
    let mut processed = 0usize;

    while processed < max_batch {
        let popped = {
            let mut state = ACCT_STATE.lock();
            match state.pop() {
                Some(entry) => {
                    let is_poisoned = state.poisoned_session == Some(entry.session_id);
                    state.in_flight_seq = Some(entry.seq);
                    Some((entry, is_poisoned))
                }
                None => {
                    state.drainer_active = false;
                    owner_guard.active = false;
                    None
                }
            }
        };

        let Some((entry, is_poisoned)) = popped else {
            if processed > 0 {
                ACCT_FLUSH_WAITQ.wake_all();
            }
            return (processed, false);
        };

        let seq = entry.seq;
        let session_id = entry.session_id;

        // Strictly outside ACCT_STATE: perform VFS append and drop entry
        // (releasing its `Arc<AcctTarget>` and mount pin) BEFORE advancing
        // `completed_seq`.
        let outcome = if is_poisoned {
            AppendOutcome::PoisonedSkip
        } else {
            match append_fn(&entry.target.fd, &entry.record) {
                Ok(64) => AppendOutcome::Ok,
                Ok(0) | Err(_) => AppendOutcome::ZeroOrError,
                Ok(_) => AppendOutcome::ShortOrOversized,
            }
        };
        drop(entry);

        processed += 1;
        let hit_batch_limit = processed >= max_batch;
        let has_more = {
            let mut state = ACCT_STATE.lock();
            match outcome {
                AppendOutcome::Ok => {}
                AppendOutcome::ZeroOrError => {
                    state.stats.write_errors = state.stats.write_errors.saturating_add(1);
                }
                AppendOutcome::ShortOrOversized => {
                    state.stats.short_writes = state.stats.short_writes.saturating_add(1);
                    state.poisoned_session = Some(session_id);
                }
                AppendOutcome::PoisonedSkip => {
                    state.stats.poisoned_skips = state.stats.poisoned_skips.saturating_add(1);
                }
            }
            state.in_flight_seq = None;
            state.completed_seq = seq;
            let more = state.len > 0;
            if hit_batch_limit {
                state.drainer_active = false;
                owner_guard.active = false;
            }
            more
        };

        ACCT_FLUSH_WAITQ.wake_all();

        if hit_batch_limit {
            return (processed, has_more);
        }
    }

    let has_more = {
        let mut state = ACCT_STATE.lock();
        state.drainer_active = false;
        owner_guard.active = false;
        state.len > 0
    };
    ACCT_FLUSH_WAITQ.wake_all();
    (processed, has_more)
}

/// Wait until every accounting record up to `target_seq` has completed its VFS
/// append AND every retired `Arc<AcctTarget>` has finished releasing its
/// descriptor and mount writer guard.
///
/// When no background worker is active (e.g. `host_harness` unit tests or if
/// `kacctd` has cleanly stopped with no in-flight record), drains inline while
/// respecting `drainer_active` mutual exclusion.
fn flush_to_seq_with<F>(target_seq: u64, mut append_fn: F)
where
    F: FnMut(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
{
    loop {
        let epoch = ACCT_FLUSH_WAITQ.wake_epoch();
        let (done, claim_inline) = {
            let mut state = ACCT_STATE.lock();
            let target_in_flight = state.in_flight_seq.is_some_and(|seq| seq <= target_seq);
            if state.completed_seq >= target_seq && !target_in_flight && state.retiring_targets == 0
            {
                (true, false)
            } else if state.completed_seq < target_seq
                && matches!(state.worker, WorkerState::Stopped)
                && !state.drainer_active
                && state.in_flight_seq.is_none()
            {
                state.drainer_active = true;
                (false, true)
            } else {
                (false, false)
            }
        };

        if done {
            return;
        }
        if claim_inline {
            let (drained, _) = drain_batch_as_owner_with(ACCT_RING_CAP, &mut append_fn);
            if drained == 0 {
                // Queue became empty; re-check retiring_targets in loop.
                continue;
            }
            continue;
        }

        ACCT_WORKER_WAITQ.wake_one();
        acct_wait_uninterruptible(&ACCT_FLUSH_WAITQ, epoch, 50_000_000);
    }
}

/// Snapshot metadata needed to emit a 64-byte `acct_v3` record on process exit.
pub struct AcctExitInfo {
    pub pid: ProcessId,
    pub ppid: ProcessId,
    pub uid: u32,
    pub gid: u32,
    pub exit_code: i32,
    pub flags: u8,
    /// Linux `old_encode_dev` controlling-terminal number (`0` if none).
    pub tty: u16,
    /// Final virtual address-space size in KiB for the thread group
    /// (encoded into `acct_v3.ac_mem`, matching Linux `acct_collect`).
    pub vsize_kb: u64,
    /// Monotonic creation timestamp in nanoseconds (`created_at_ms * 1_000_000`).
    pub start_time_ns: u64,
    pub user_time_ns: u64,
    pub sys_time_ns: u64,
    pub comm: [u8; 16],
}

/// Construct an `AcctV3` record from exit metadata and explicit clock samples.
///
/// Computes elapsed time strictly within the serviced-tick monotonic clock
/// domain (`monotonic_coarse_ns`, matching `Process::created_at`) so hardware
/// clock skew does not mix clock domains when computing `ac_etime`. Derives
/// `ac_btime` by truncating `realtime_now_ns` and `elapsed_ns` to whole seconds
/// separately before subtracting, and encodes `ac_etime` via Linux's integer
/// [`encode_float`] helper.
///
/// `ac_io`, `ac_rw`, `ac_minflt`, `ac_majflt`, and `ac_swaps` are currently
/// emitted as `0` because the kernel does not yet maintain per-process fault or
/// block-I/O counters.
pub fn build_acct_v3_record(
    info: &AcctExitInfo,
    mono_coarse_now_ns: u64,
    realtime_now_ns: u64,
) -> AcctV3 {
    let elapsed_ns = mono_coarse_now_ns.saturating_sub(info.start_time_ns);
    let realtime_sec = realtime_now_ns / 1_000_000_000;
    let elapsed_sec = elapsed_ns / 1_000_000_000;
    let btime_sec = realtime_sec
        .saturating_sub(elapsed_sec)
        .min(u32::MAX as u64) as u32;
    let etime_ticks = elapsed_ns / ACCT_NS_PER_TICK;
    let utime_ticks = info.user_time_ns / ACCT_NS_PER_TICK;
    let stime_ticks = info.sys_time_ns / ACCT_NS_PER_TICK;

    AcctV3 {
        ac_flag: info.flags,
        ac_version: ACCT_VERSION_V3,
        ac_tty: info.tty,
        ac_exitcode: info.exit_code as u32,
        ac_uid: info.uid,
        ac_gid: info.gid,
        ac_pid: info.pid as u32,
        ac_ppid: info.ppid as u32,
        ac_btime: btime_sec,
        ac_etime: f32::from_bits(encode_float(etime_ticks)),
        ac_utime: encode_comp_t(utime_ticks),
        ac_stime: encode_comp_t(stime_ticks),
        ac_mem: encode_comp_t(info.vsize_kb),
        ac_io: 0,
        ac_rw: 0,
        ac_minflt: 0,
        ac_majflt: 0,
        ac_swaps: 0,
        ac_comm: info.comm,
    }
}

/// Queue an `acct_v3` record for asynchronous `kacctd` writeback when
/// accounting is enabled. Performs zero heap allocation, zero VFS I/O, zero
/// sleeping, and never drops an `Arc<AcctTarget>` on the Zombie exit path.
pub fn record_process_exit(info: &AcctExitInfo) {
    if !is_active() {
        return;
    }
    if VFS_ACCT_CALLBACKS.get().is_none() {
        return;
    }

    let raw = build_acct_v3_record(
        info,
        crate::time::monotonic_coarse_ns(),
        crate::time::realtime_ns(),
    )
    .to_bytes();

    let need_wake = ACCT_STATE.lock().try_admit_active(raw);
    if need_wake == Some(true) {
        ACCT_WORKER_WAITQ.wake_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::any::Any;
    use core::sync::atomic::AtomicUsize;

    static ACCT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct DummyAcctFile {
        tag: u32,
        drops: Option<Arc<AtomicUsize>>,
    }

    impl Drop for DummyAcctFile {
        fn drop(&mut self) {
            if let Some(ref counter) = self.drops {
                // lint-fetch-add: allow (test drop counter)
                counter.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    impl crate::process::FileOps for DummyAcctFile {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            FileDescriptor::try_new(
                DummyAcctFile {
                    tag: self.tag,
                    drops: self.drops.clone(),
                },
                mm::HeapClass::Vfs,
            )
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn type_name(&self) -> &'static str {
            "DummyAcctFile"
        }
    }

    fn make_dummy_target(tag: u32, drops: Option<Arc<AtomicUsize>>) -> Arc<AcctTarget> {
        mm::publish_heap_budgets();
        let fd = FileDescriptor::try_new(DummyAcctFile { tag, drops }, mm::HeapClass::Vfs)
            .expect("dummy fd");
        AcctTarget::try_new(fd).expect("admitted dummy acct target")
    }

    fn fd_tag(fd: &FileDescriptor) -> u32 {
        fd.as_any()
            .downcast_ref::<DummyAcctFile>()
            .expect("dummy acct file")
            .tag
    }

    fn reset_test_state() {
        *TEST_ACCT_SYNC_HOOK.lock() = None;
        let (old_target, drained_entries) = {
            let mut state = ACCT_STATE.lock();
            ACCT_ACTIVE.store(false, Ordering::Release);
            let old_target = state.target.take();
            let mut drained = Vec::new();
            while let Some(entry) = state.pop() {
                drained.push(entry);
            }
            state.retiring_targets = 0;
            state.session_id = 0;
            state.poisoned_session = None;
            state.shutdown = false;
            state.pid1_shutdown = None;
            state.idle_shutdown = None;
            state.head = 0;
            state.len = 0;
            state.enqueued_seq = 0;
            state.completed_seq = 0;
            state.in_flight_seq = None;
            state.drainer_active = false;
            state.worker = WorkerState::Stopped;
            state.worker_gen = 0;
            state.stats = AcctStats::default();
            (old_target, drained)
        };
        // Drop descriptors strictly outside `ACCT_STATE`.
        drop(old_target);
        drop(drained_entries);
    }

    /// RAII fixture that serializes stateful accounting tests and resets global
    /// accounting state both on entry AND on drop (including panic unwind).
    struct AcctTestGuard {
        _lock: spin::MutexGuard<'static, ()>,
    }

    impl AcctTestGuard {
        fn new() -> Self {
            let lock = ACCT_TEST_LOCK.lock();
            reset_test_state();
            Self { _lock: lock }
        }
    }

    impl Drop for AcctTestGuard {
        fn drop(&mut self) {
            reset_test_state();
        }
    }

    fn admit_test_record(pid: u32) -> Option<bool> {
        let mut raw = [0u8; 64];
        raw[1] = ACCT_VERSION_V3;
        raw[16..20].copy_from_slice(&pid.to_le_bytes());
        ACCT_STATE.lock().try_admit_active(raw)
    }

    #[test]
    fn comp_t_and_acct_v3_layout() {
        assert_eq!(core::mem::size_of::<AcctV3>(), 64);
        assert_eq!(core::mem::align_of::<AcctV3>(), 4);
        assert_eq!(encode_comp_t(0), 0);
        assert_eq!(encode_comp_t(8191), 8191);
        // 8192 = 1024 * 8^1 -> exp=1, mant=1024 -> (1 << 13) | 1024 = 9216
        assert_eq!(encode_comp_t(8192), (1 << 13) | 1024);
        assert_eq!(encode_comp_t(u64::MAX), 0xffff);

        // Linux `encode_float()` truncates excess mantissa bits rather than
        // rounding to nearest-even: 16_777_219 encodes as 16_777_218.0f32.
        assert_eq!(encode_float(0), 0);
        assert_eq!(encode_float(1), 1.0f32.to_bits());
        assert_eq!(encode_float(550), 550.0f32.to_bits());
        assert_eq!(encode_float(16_777_219), 16_777_218.0f32.to_bits());

        // Linux `old_encode_dev` legacy 16-bit TTY device encoding: PTY major
        // 136 (0x88) with minor 255 -> 0x88ff, minor 256 -> 0x8900 (no 8-bit wrap).
        assert_eq!(encode_old_tty_dev(5, 1), 0x0501);
        assert_eq!(encode_old_tty_dev(136, 255), 0x88ff);
        assert_eq!(encode_old_tty_dev(136, 256), 0x8900);

        let mut comm = [0u8; 16];
        comm[..4].copy_from_slice(b"init");
        let info = AcctExitInfo {
            pid: 42,
            ppid: 1,
            uid: 1000,
            gid: 2000,
            exit_code: 0x0100,
            flags: AFORK | ASU | AXSIG,
            tty: (136u16 << 8) | 3u16,
            vsize_kb: 4096,
            // Process started 120s after boot, exited at 125.5s after boot.
            start_time_ns: 120 * 1_000_000_000,
            user_time_ns: 50_000_000, // 5 ticks
            sys_time_ns: 30_000_000,  // 3 ticks
            comm,
        };
        // Simulate 2s of hardware-vs-serviced-tick offset: `realtime_now_ns` is
        // 2s ahead of `boot_epoch + mono_coarse_now_ns`, while `ac_etime` stays
        // strictly 5.5s (550 AHZ ticks) in the coarse-monotonic domain and
        // `ac_btime` truncates realtime and elapsed seconds separately before
        // subtracting (matching Linux `kernel/acct.c`).
        let mono_coarse_now_ns = 125_500_000_000u64;
        let realtime_now_ns = 1_700_000_127_500_000_000u64;
        let rec = build_acct_v3_record(&info, mono_coarse_now_ns, realtime_now_ns);
        let bytes = rec.to_bytes();

        // Full 64-byte golden vector check.
        let mut expected = [0u8; 64];
        expected[0] = AFORK | ASU | AXSIG;
        expected[1] = ACCT_VERSION_V3;
        expected[2..4].copy_from_slice(&((136u16 << 8) | 3u16).to_le_bytes());
        expected[4..8].copy_from_slice(&0x0100u32.to_le_bytes());
        expected[8..12].copy_from_slice(&1000u32.to_le_bytes());
        expected[12..16].copy_from_slice(&2000u32.to_le_bytes());
        expected[16..20].copy_from_slice(&42u32.to_le_bytes());
        expected[20..24].copy_from_slice(&1u32.to_le_bytes());
        // ac_btime = floor(1_700_000_127.5s) - floor(5.5s) = 1_700_000_122
        expected[24..28].copy_from_slice(&1_700_000_122u32.to_le_bytes());
        // ac_etime = 5.5s = 550 AHZ ticks (strictly coarse-monotonic domain)
        expected[28..32].copy_from_slice(&encode_float(550).to_le_bytes());
        expected[32..34].copy_from_slice(&encode_comp_t(5).to_le_bytes());
        expected[34..36].copy_from_slice(&encode_comp_t(3).to_le_bytes());
        expected[36..38].copy_from_slice(&encode_comp_t(4096).to_le_bytes());
        expected[48..52].copy_from_slice(b"init");
        assert_eq!(bytes, expected);

        // Fractional-second boundary check matching Linux seconds-truncation
        // order: realtime 1000.1s, elapsed 0.9s -> floor(1000.1) - floor(0.9) = 1000.
        let frac_info = AcctExitInfo {
            start_time_ns: 10_000_000_000,
            ..info
        };
        let frac_rec = build_acct_v3_record(&frac_info, 10_900_000_000, 1_000_100_000_000);
        assert_eq!(frac_rec.ac_btime, 1000);
        assert_eq!(frac_rec.ac_etime.to_bits(), encode_float(90));
    }

    #[test]
    fn acct_queue_drains_without_holding_locks_and_allows_concurrent_enqueue() {
        let _guard = AcctTestGuard::new();

        let target = make_dummy_target(1, None);
        install_target_and_flush_previous(target, |_, _| Ok(64)).expect("install target");
        assert!(is_active());

        // First enqueue requests wake.
        assert_eq!(admit_test_record(101), Some(true));

        ACCT_STATE.lock().drainer_active = true;
        let mut seen_pids = Vec::new();
        let (drained, has_more) = drain_batch_as_owner_with(ACCT_RING_CAP, |_fd, raw| {
            // Regression check: NO accounting lock may be held during VFS append.
            assert!(!ACCT_STATE.is_locked());
            let pid = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            seen_pids.push(pid);

            // Simulate another process exiting concurrently while the first
            // append is in flight: must enqueue without spinning.
            if pid == 101 {
                assert_eq!(admit_test_record(202), Some(true));
            }
            Ok(64)
        });

        assert_eq!(drained, 2);
        assert!(!has_more);
        assert_eq!(seen_pids, [101, 202]);
        let st = ACCT_STATE.lock();
        assert_eq!(st.len, 0);
        assert!(!st.drainer_active);
        assert_eq!(st.completed_seq, 2);
        assert_eq!(st.enqueued_seq, 2);
        assert_eq!(st.in_flight_seq, None);
        assert_eq!(st.stats.dropped, 0);
    }

    #[test]
    fn acct_queue_enforces_fixed_ring_bound_counts_drops_and_never_drops_fd_on_overflow() {
        let _guard = AcctTestGuard::new();

        let drop_count = Arc::new(AtomicUsize::new(0));
        let target = make_dummy_target(7, Some(Arc::clone(&drop_count)));
        install_target_and_flush_previous(target, |_, _| Ok(64)).expect("install");

        let overflow = 5usize;
        for i in 0..(ACCT_RING_CAP + overflow) {
            let admitted = admit_test_record(i as u32);
            assert_eq!(admitted.is_some(), i < ACCT_RING_CAP);
        }

        assert_eq!(dropped_records(), overflow as u64);
        assert_eq!(drop_count.load(Ordering::Acquire), 0);

        let mut drained = Vec::new();
        disable_acct_with(|_fd, raw| {
            assert!(!ACCT_STATE.is_locked());
            drained.push(u32::from_le_bytes(raw[16..20].try_into().unwrap()));
            Ok(64)
        });

        assert!(!is_active());
        assert_eq!(drained.len(), ACCT_RING_CAP);
        assert_eq!(drained[0], 0);
        assert_eq!(drained[ACCT_RING_CAP - 1], (ACCT_RING_CAP - 1) as u32);
        // Original target FD must have been fully released before disable returned.
        assert_eq!(drop_count.load(Ordering::Acquire), 1);
        let st = ACCT_STATE.lock();
        assert!(!st.drainer_active);
        assert_eq!(st.completed_seq, ACCT_RING_CAP as u64);
    }

    #[test]
    fn acct_switch_flushes_old_target_releases_fd_and_retains_original_destination() {
        let _guard = AcctTestGuard::new();

        let old_drops = Arc::new(AtomicUsize::new(0));
        let new_drops = Arc::new(AtomicUsize::new(0));
        let target_a = make_dummy_target(10, Some(Arc::clone(&old_drops)));
        let target_b = make_dummy_target(20, Some(Arc::clone(&new_drops)));

        install_target_and_flush_previous(target_a, |_, _| Ok(64)).expect("enable A");
        assert!(admit_test_record(1001).is_some());
        assert!(admit_test_record(1002).is_some());

        // Switching to target B must flush A's queued entries to A and release
        // A's last FileDescriptor reference before returning.
        let mut flushed_to = Vec::new();
        install_target_and_flush_previous(target_b, |fd, raw| {
            let pid = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            flushed_to.push((fd_tag(fd), pid));
            Ok(64)
        })
        .expect("switch to B");

        assert_eq!(flushed_to, [(10, 1001), (10, 1002)]);
        assert_eq!(old_drops.load(Ordering::Acquire), 1);
        assert_eq!(new_drops.load(Ordering::Acquire), 0);

        // Subsequent exits write to target B.
        assert!(admit_test_record(2001).is_some());
        let mut flushed_b = Vec::new();
        disable_acct_with(|fd, raw| {
            let pid = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            flushed_b.push((fd_tag(fd), pid));
            Ok(64)
        });
        assert_eq!(flushed_b, [(20, 2001)]);
        assert_eq!(new_drops.load(Ordering::Acquire), 1);
    }

    #[test]
    fn acct_short_write_poisons_session_and_counts_errors_without_misaligning() {
        let _guard = AcctTestGuard::new();

        let target_a = make_dummy_target(1, None);
        install_target_and_flush_previous(target_a, |_, _| Ok(64)).expect("enable A");
        assert!(admit_test_record(1).is_some()); // normal write error
        assert!(admit_test_record(2).is_some()); // partial write -> poisons session 1
        assert!(admit_test_record(3).is_some()); // must be skipped due to poison

        let mut invoked_pids = Vec::new();
        disable_acct_with(|_fd, raw| {
            let pid = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            invoked_pids.push(pid);
            match pid {
                1 => Err(SyscallError::ENOSPC),
                2 => Ok(32), // partial record!
                _ => Ok(64),
            }
        });

        // Record 3 must NOT be appended after partial record 2.
        assert_eq!(invoked_pids, [1, 2]);
        let s = stats();
        assert_eq!(s.write_errors, 1);
        assert_eq!(s.short_writes, 1);
        assert_eq!(s.poisoned_skips, 1);

        // Re-enabling a fresh session succeeds and writes normally.
        let target_b = make_dummy_target(2, None);
        install_target_and_flush_previous(target_b, |_, _| Ok(64)).expect("enable B");
        assert!(admit_test_record(4).is_some());
        let mut session_b_pids = Vec::new();
        disable_acct_with(|_fd, raw| {
            session_b_pids.push(u32::from_le_bytes(raw[16..20].try_into().unwrap()));
            Ok(64)
        });
        assert_eq!(session_b_pids, [4]);
    }

    #[test]
    fn acct_ring_wraparound_batch_boundaries_and_terminal_shutdown() {
        let _guard = AcctTestGuard::new();

        let target = make_dummy_target(5, None);
        install_target_and_flush_previous(target, |_, _| Ok(64)).expect("enable");

        // Exercise ring wraparound across 281 total admitted records: enqueue 40,
        // drain one `ACCT_WORKER_BATCH` (32), then refill 241 more across the
        // `ACCT_RING_CAP` (256) boundary before draining the rest via shutdown.
        for i in 0..40u32 {
            assert!(admit_test_record(i).is_some());
        }
        let mut seen = Vec::new();
        ACCT_STATE.lock().drainer_active = true;
        let (n1, more1) = drain_batch_as_owner_with(ACCT_WORKER_BATCH, |_, raw| {
            seen.push(u32::from_le_bytes(raw[16..20].try_into().unwrap()));
            Ok(64)
        });
        assert_eq!(n1, ACCT_WORKER_BATCH);
        assert!(more1);

        // Refill across the ring boundary to wrap `tail` past `ACCT_RING_CAP`.
        for i in 40..(ACCT_RING_CAP as u32 + 25) {
            assert!(admit_test_record(i).is_some());
        }

        // Terminal shutdown must drain every remaining record in strict FIFO order
        // and permanently reject subsequent enable attempts.
        shutdown_acct_with(|_, raw| {
            seen.push(u32::from_le_bytes(raw[16..20].try_into().unwrap()));
            Ok(64)
        });
        let expected: Vec<u32> = (0..(ACCT_RING_CAP as u32 + 25)).collect();
        assert_eq!(seen, expected);
        assert!(!is_active());

        let post_shutdown_drops = Arc::new(AtomicUsize::new(0));
        let rejected = make_dummy_target(99, Some(Arc::clone(&post_shutdown_drops)));
        assert_eq!(
            install_target_and_flush_previous(rejected, |_, _| Ok(64)),
            Err(SyscallError::EACCES)
        );
        assert_eq!(post_shutdown_drops.load(Ordering::Acquire), 1);
    }

    #[test]
    fn acct_pid1_shutdown_handoff_preserves_target_for_worker_and_rejects_new_admission() {
        let _guard = AcctTestGuard::new();

        let drops = Arc::new(AtomicUsize::new(0));
        let target = make_dummy_target(42, Some(Arc::clone(&drops)));
        install_target_and_flush_previous(target, |_, _| Ok(64)).expect("enable");
        assert!(admit_test_record(1).is_some());

        // Simulate a live `kacctd` worker: PID 1 Zombie exit must latch
        // shutdown, hand off the completion request without dropping the target
        // descriptor inline, and prevent any further record admission.
        ACCT_STATE.lock().worker = WorkerState::Running {
            generation: 1,
            pid: 99,
        };
        assert!(request_pid1_shutdown_handoff(0, true));
        assert!(!is_active());
        assert_eq!(drops.load(Ordering::Acquire), 0);
        assert!(admit_test_record(2).is_none());
        {
            let st = ACCT_STATE.lock();
            assert!(st.shutdown);
            assert!(st.target.is_some());
            assert_eq!(
                st.pid1_shutdown,
                Some(Pid1ShutdownRequest {
                    exit_code: 0,
                    teardown_completed: true,
                })
            );
        }
    }

    #[test]
    fn acct_starting_worker_failure_completes_pending_pid1_shutdown_and_tracks_retiring_targets() {
        let _guard = AcctTestGuard::new();

        // 1. No-worker pre-Zombie latch succeeds cleanly when idle.
        assert!(try_latch_shutdown_without_worker());
        assert!(ACCT_STATE.lock().shutdown);
        reset_test_state();

        // 2. Starting (no target/work yet) -> pre-Zombie latch MUST succeed so
        // PID 1 performs VFS sync while live and a subsequent worker startup
        // failure cannot force Zombie-context VFS sync.
        {
            let mut st = ACCT_STATE.lock();
            st.worker = WorkerState::Starting { generation: 6 };
            st.worker_gen = 6;
        }
        assert!(try_latch_shutdown_without_worker());
        assert!(ACCT_STATE.lock().shutdown);
        handle_worker_startup_failure_with(
            6,
            |_, _| Ok(64),
            |_| panic!("pre-Zombie latched shutdown must not duplicate PID 1 completion"),
        );
        assert_eq!(ACCT_STATE.lock().worker, WorkerState::Stopped);
        // Concurrent target installation after shutdown latch must be rejected.
        let late_target = make_dummy_target(66, None);
        assert_eq!(
            install_target_and_flush_previous(late_target, |_, _| Ok(64)),
            Err(SyscallError::EACCES)
        );
        reset_test_state();

        // 3. Starting -> direct PID 1 handoff -> worker startup failure MUST
        // consume and complete the pending PID 1 shutdown request rather than
        // stranding it.
        {
            let mut st = ACCT_STATE.lock();
            st.worker = WorkerState::Starting { generation: 7 };
            st.worker_gen = 7;
        }
        assert!(request_pid1_shutdown_handoff(42, true));

        static COMPLETED_CODE: core::sync::atomic::AtomicI32 =
            core::sync::atomic::AtomicI32::new(-1);
        COMPLETED_CODE.store(-1, Ordering::Release);
        handle_worker_startup_failure_with(
            7,
            |_, _| Ok(64),
            |req| {
                assert!(req.teardown_completed);
                COMPLETED_CODE.store(req.exit_code, Ordering::Release);
            },
        );
        assert_eq!(COMPLETED_CODE.load(Ordering::Acquire), 42);
        {
            let st = ACCT_STATE.lock();
            assert_eq!(st.worker, WorkerState::Stopped);
            assert_eq!(st.pid1_shutdown, None);
            assert_eq!(st.retiring_targets, 0);
        }

        // 4. Target retirement accounting tracks out-of-lock destruction and
        // wakes `ACCT_WORKER_WAITQ` when the last retirement finishes during
        // terminal shutdown so `kacctd` never stalls on its poll timeout.
        reset_test_state();
        let drops = Arc::new(AtomicUsize::new(0));
        let target = make_dummy_target(77, Some(Arc::clone(&drops)));
        install_target_and_flush_previous(target, |_, _| Ok(64)).expect("enable");
        let retired = {
            let mut st = ACCT_STATE.lock();
            st.shutdown = true;
            st.pid1_shutdown = Some(Pid1ShutdownRequest {
                exit_code: 0,
                teardown_completed: true,
            });
            let old = st.target.take();
            st.retire_target(old)
        };
        let worker_epoch_before = ACCT_WORKER_WAITQ.wake_epoch();
        assert_eq!(ACCT_STATE.lock().retiring_targets, 1);
        assert_eq!(drops.load(Ordering::Acquire), 0);
        drop(retired);
        assert_eq!(ACCT_STATE.lock().retiring_targets, 0);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        assert!(
            ACCT_WORKER_WAITQ.wake_epoch() > worker_epoch_before,
            "final target retirement during shutdown must wake ACCT_WORKER_WAITQ"
        );
    }

    #[test]
    fn acct_rotation_does_not_wait_for_stalled_replacement_target_append() {
        extern crate std;
        let _guard = AcctTestGuard::new();

        struct WorkerJoinGuard {
            release: Arc<AtomicBool>,
            worker: Option<std::thread::JoinHandle<()>>,
            flusher: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for WorkerJoinGuard {
            fn drop(&mut self) {
                self.release.store(true, Ordering::Release);
                if let Some(h) = self.worker.take() {
                    let _ = h.join();
                }
                if let Some(h) = self.flusher.take() {
                    let _ = h.join();
                }
            }
        }

        // Install A and enqueue seq 1 against A.
        let target_a = make_dummy_target(100, None);
        install_target_and_flush_previous(target_a, |_, _| Ok(64)).expect("enable A");
        assert!(admit_test_record(1001).is_some());
        assert_eq!(ACCT_STATE.lock().enqueued_seq, 1);

        // Simulate a live background worker draining A (seq 1) and immediately
        // starting a deliberately stalled append to replacement target B (seq 2).
        {
            let mut st = ACCT_STATE.lock();
            st.worker = WorkerState::Running {
                generation: 1,
                pid: 99,
            };
            st.worker_gen = 1;
        }
        let target_b = make_dummy_target(200, None);
        let b_started = Arc::new(AtomicBool::new(false));
        let release_b = Arc::new(AtomicBool::new(false));
        let b_started_w = Arc::clone(&b_started);
        let release_b_w = Arc::clone(&release_b);

        // Install B (seq 1 belongs to A) and immediately enqueue seq 2 for B
        // before flushing A, then verify `flush_to_seq_with(1)` returns while
        // seq 2 against B is still blocked in-flight.
        let retired_a = {
            let mut st = ACCT_STATE.lock();
            st.session_id += 1;
            let old = st.target.replace(target_b);
            st.retire_target(old)
        };
        drop(retired_a);

        assert!(admit_test_record(2002).is_some());
        assert_eq!(ACCT_STATE.lock().enqueued_seq, 2);

        let mut join_guard = WorkerJoinGuard {
            release: Arc::clone(&release_b),
            worker: Some(std::thread::spawn(move || {
                ACCT_STATE.lock().drainer_active = true;
                let _ = drain_batch_as_owner_with(ACCT_RING_CAP, |fd, _| {
                    if fd_tag(fd) == 200 {
                        b_started_w.store(true, Ordering::Release);
                        while !release_b_w.load(Ordering::Acquire) {
                            std::thread::yield_now();
                        }
                    }
                    Ok(64)
                });
            })),
            flusher: None,
        };

        // Wait (with bounded timeout) until A (seq 1) has completed and B (seq 2)
        // is actively stalled in-flight.
        let start_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !b_started.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < start_deadline,
                "worker did not reach stalled target B append before timeout"
            );
            std::thread::yield_now();
        }
        assert_eq!(ACCT_STATE.lock().completed_seq, 1);
        assert_eq!(ACCT_STATE.lock().in_flight_seq, Some(2));

        // Run `flush_to_seq_with(1)` on a bounded helper thread so a future
        // regression can never deadlock `ACCT_TEST_LOCK`: on timeout or unwind,
        // `join_guard` releases B and joins both threads cleanly.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        join_guard.flusher = Some(std::thread::spawn(move || {
            flush_to_seq_with(1, |_, _| Ok(64));
            let _ = done_tx.send(());
        }));
        let flush_res = done_rx.recv_timeout(std::time::Duration::from_secs(2));
        let completed_while_b_blocked = flush_res.is_ok() && !release_b.load(Ordering::Acquire);

        release_b.store(true, Ordering::Release);
        join_guard
            .flusher
            .take()
            .expect("flusher handle")
            .join()
            .expect("flusher join");
        join_guard
            .worker
            .take()
            .expect("worker handle")
            .join()
            .expect("worker join");

        assert!(
            completed_while_b_blocked,
            "flush for retired target A must complete promptly while target B is still blocked"
        );
        assert_eq!(ACCT_STATE.lock().completed_seq, 2);
        assert_eq!(ACCT_STATE.lock().in_flight_seq, None);
    }

    #[test]
    fn acct_target_sync_retry_and_error_telemetry() {
        use core::sync::atomic::AtomicUsize;

        let _guard = AcctTestGuard::new();
        mm::publish_heap_budgets();

        // End-to-end `AcctTarget::drop()` -> `sync_target_with()` -> `AcctStats::sync_errors`
        // coverage (proving actual target retirement invokes the sync hook,
        // retries boundedly on transient ENOMEM, and records persistent errors).
        static DROP_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
        static DROP_MODE: AtomicUsize = AtomicUsize::new(0);
        fn test_drop_sync(_fd: &FileDescriptor) -> Result<(), SyscallError> {
            // lint-fetch-add: allow (test attempt counter)
            let n = DROP_ATTEMPTS.fetch_add(1, Ordering::SeqCst) + 1;
            match DROP_MODE.load(Ordering::Acquire) {
                // Mode 0: transient ENOMEM twice, then succeed on attempt 3.
                0 if n < 3 => Err(SyscallError::ENOMEM),
                0 => Ok(()),
                // Mode 1: persistent non-transient EIO (no retry).
                1 => Err(SyscallError::EIO),
                // Mode 2: exhausted transient ENOMEM retries.
                _ => Err(SyscallError::ENOMEM),
            }
        }
        *TEST_ACCT_SYNC_HOOK.lock() = Some(test_drop_sync);

        let make_target = |tag: u32| {
            let fd =
                FileDescriptor::try_new(DummyAcctFile { tag, drops: None }, mm::HeapClass::Vfs)
                    .expect("dummy fd");
            AcctTarget::try_new(fd).expect("AcctTarget::try_new")
        };

        // 1. Transient ENOMEM on first 2 attempts recovers cleanly on attempt 3
        // with zero `sync_errors` recorded when `AcctTarget` retires.
        DROP_ATTEMPTS.store(0, Ordering::SeqCst);
        DROP_MODE.store(0, Ordering::Release);
        drop(make_target(1));
        assert_eq!(DROP_ATTEMPTS.load(Ordering::SeqCst), 3);
        assert_eq!(stats().sync_errors, 0);

        // 2. Persistent EIO on `AcctTarget::drop()` increments `sync_errors`
        // immediately without retrying non-transient I/O errors.
        DROP_ATTEMPTS.store(0, Ordering::SeqCst);
        DROP_MODE.store(1, Ordering::Release);
        drop(make_target(2));
        assert_eq!(DROP_ATTEMPTS.load(Ordering::SeqCst), 1);
        assert_eq!(stats().sync_errors, 1);

        // 3. Exhausted transient ENOMEM retries on `AcctTarget::drop()` also
        // increment `sync_errors` after `ACCT_SYNC_TRANSIENT_RETRIES + 1` tries.
        DROP_ATTEMPTS.store(0, Ordering::SeqCst);
        DROP_MODE.store(2, Ordering::Release);
        drop(make_target(3));
        assert_eq!(
            DROP_ATTEMPTS.load(Ordering::SeqCst),
            ACCT_SYNC_TRANSIENT_RETRIES + 1
        );
        assert_eq!(stats().sync_errors, 2);
    }
}
