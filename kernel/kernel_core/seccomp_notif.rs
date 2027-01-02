//! Linux `seccomp(2)` User-Space Notification (`SECCOMP_RET_USER_NOTIF`).
//!
//! Implements:
//! - `SECCOMP_FILTER_FLAG_NEW_LISTENER` (`1 << 3`): creates an `O_CLOEXEC` listener FD
//! - `SECCOMP_FILTER_FLAG_TSYNC_ESRCH` (`1 << 4`): `-ESRCH` on TSYNC conflict
//! - `SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV` (`1 << 5`): killable-only wait after `RECV`
//! - `SECCOMP_IOCTL_NOTIF_RECV` (`0xC050_2100`)
//! - `SECCOMP_IOCTL_NOTIF_SEND` (`0xC018_2101`, including `SECCOMP_USER_NOTIF_FLAG_CONTINUE`)
//! - `SECCOMP_IOCTL_NOTIF_ID_VALID` (`0x4008_2102` and legacy `0x8008_2102`)
//! - `SECCOMP_IOCTL_NOTIF_ADDFD` (`0x4018_2103`, including `SETFD` and atomic `SEND`)
//! - `poll(2)` / `epoll(7)` readiness (`POLLIN` pending init, `POLLOUT` pending reply,
//!   `POLLHUP` when all tracees referencing the filter have exited).
//!
//! # Lock Ordering & Safety
//!
//! - `SeccompNotifListener::inner` is a **strict leaf spinlock**: it is NEVER held across
//!   `Process::inner`, `FilesTable`, `CapTable`, `SECCOMP_NOTIF_REGISTRY`, `copy_from_user`,
//!   `copy_to_user`, `lsm::hook_task_cap_modify`, `notify_wait_key`, `FileDescriptor` drops,
//!   heap allocations during teardown, or sleeping.
//! - `SECCOMP_IOCTL_NOTIF_ADDFD` NEVER acquires the tracee's `Process` or `FilesTable` lock
//!   from the supervisor thread. Instead, matching Linux `kernel/seccomp.c`, the supervisor
//!   extracts a detached descriptor from its own table, enqueues an `AddfdRequest` paired
//!   with a shared `Arc<AddfdCompletion>`, and sleeps on `completion.wait_q`; the
//!   blocked tracee wakes up via `listener.reply_wq`, installs the descriptor into its own
//!   `FilesTable`/`CapTable` with full cgroup + `RLIMIT_NOFILE` accounting, publishes the
//!   result into the shared completion cell (decoupled from `NotifEntry`'s lifetime), and
//!   wakes the supervisor on `completion.wait_q`. None of the notification wait paths
//!   consume slots from the global 256-slot poll waiter pool.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use spin::{Mutex, RwLock};

use crate::process::{current_pid, get_process, FileDescriptor, ProcessId};
use crate::syscall::helpers::{
    cap_error_to_syscall, lsm_error_to_syscall, lsm_process_ctx_from,
    prepare_process_cap_allocation_authorized, release_posix_locks_for_closed_fd,
};
use crate::syscall::{FdPublicationReservation, SyscallError, SyscallResult};
use crate::wait_key::{notify_wait_key, WaitKey};
use mm::fallible_map::FallibleOrderedMap;
use mm::{AdmittedVec, HeapClass};

const O_NONBLOCK_U32: u32 = 0o4000;
const O_CLOEXEC_U32: u32 = 0o200_0000;
const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;

/// Cap on active concurrent notifications per listener.
const MAX_PENDING_NOTIFS: usize = 256;
/// Cap on concurrent `ADDFD` requests queued on a single notification.
const MAX_PENDING_ADDFDS_PER_NOTIF: usize = 16;

/// Sentinel value stored in [`AddfdCompletion::state`] while an `ADDFD` request is pending.
const ADDFD_STATE_PENDING: i64 = i64::MIN;

/// Linux x86-64 `SECCOMP_IOCTL_NOTIF_*` ioctl numbers (`uapi/linux/seccomp.h`).
pub const SECCOMP_IOCTL_NOTIF_RECV: u64 = 0xc050_2100;
pub const SECCOMP_IOCTL_NOTIF_SEND: u64 = 0xc018_2101;
pub const SECCOMP_IOCTL_NOTIF_ID_VALID: u64 = 0x4008_2102;
/// Linux legacy `_IOR('!', 2, __u64)` alias kept for backward compatibility.
pub const SECCOMP_IOCTL_NOTIF_ID_VALID_WRONG_DIR: u64 = 0x8008_2102;
pub const SECCOMP_IOCTL_NOTIF_ADDFD: u64 = 0x4018_2103;

/// `seccomp_notif_resp.flags`: allow the kernel to execute the intercepted syscall normally.
pub const SECCOMP_USER_NOTIF_FLAG_CONTINUE: u32 = 1 << 0;

/// `seccomp_notif_addfd.flags`: install at exact `newfd` (like `dup2`).
pub const SECCOMP_ADDFD_FLAG_SETFD: u32 = 1 << 0;
/// `seccomp_notif_addfd.flags`: atomically complete the notification returning the new FD.
pub const SECCOMP_ADDFD_FLAG_SEND: u32 = 1 << 1;

/// Exact 64-byte Linux `struct seccomp_data` (`uapi/linux/seccomp.h`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SeccompData {
    pub nr: i32,
    pub arch: u32,
    pub instruction_pointer: u64,
    pub args: [u64; 6],
}
const _: () = assert!(core::mem::size_of::<SeccompData>() == 64);

/// Exact 80-byte Linux `struct seccomp_notif` (`uapi/linux/seccomp.h`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SeccompNotif {
    pub id: u64,
    pub pid: u32,
    pub flags: u32,
    pub data: SeccompData,
}
const _: () = assert!(core::mem::size_of::<SeccompNotif>() == 80);

impl SeccompNotif {
    pub fn to_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[0..8].copy_from_slice(&self.id.to_ne_bytes());
        out[8..12].copy_from_slice(&self.pid.to_ne_bytes());
        out[12..16].copy_from_slice(&self.flags.to_ne_bytes());
        out[16..20].copy_from_slice(&self.data.nr.to_ne_bytes());
        out[20..24].copy_from_slice(&self.data.arch.to_ne_bytes());
        out[24..32].copy_from_slice(&self.data.instruction_pointer.to_ne_bytes());
        for i in 0..6 {
            let off = 32 + i * 8;
            out[off..off + 8].copy_from_slice(&self.data.args[i].to_ne_bytes());
        }
        out
    }
}

/// Exact 24-byte Linux `struct seccomp_notif_resp` (`uapi/linux/seccomp.h`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SeccompNotifResp {
    pub id: u64,
    pub val: i64,
    pub error: i32,
    pub flags: u32,
}
const _: () = assert!(core::mem::size_of::<SeccompNotifResp>() == 24);

impl SeccompNotifResp {
    pub fn from_bytes(raw: &[u8; 24]) -> Self {
        Self {
            id: u64::from_ne_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            val: i64::from_ne_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            error: i32::from_ne_bytes([raw[16], raw[17], raw[18], raw[19]]),
            flags: u32::from_ne_bytes([raw[20], raw[21], raw[22], raw[23]]),
        }
    }
}

/// Exact 24-byte Linux `struct seccomp_notif_addfd` (`uapi/linux/seccomp.h`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SeccompNotifAddfd {
    pub id: u64,
    pub flags: u32,
    pub srcfd: u32,
    pub newfd: u32,
    pub newfd_flags: u32,
}
const _: () = assert!(core::mem::size_of::<SeccompNotifAddfd>() == 24);

impl SeccompNotifAddfd {
    pub fn from_bytes(raw: &[u8; 24]) -> Self {
        Self {
            id: u64::from_ne_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            flags: u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
            srcfd: u32::from_ne_bytes([raw[12], raw[13], raw[14], raw[15]]),
            newfd: u32::from_ne_bytes([raw[16], raw[17], raw[18], raw[19]]),
            newfd_flags: u32::from_ne_bytes([raw[20], raw[21], raw[22], raw[23]]),
        }
    }
}

/// Decoupled one-shot completion cell shared between `handle_notif_addfd` and
/// the tracee's `AddfdRequest`. Guarantees that `SECCOMP_ADDFD_FLAG_SEND` (or
/// concurrent `SEND`/teardown) never loses a published `Ok(new_fd)` when
/// `TraceeNotifCleanup::drop` removes the `NotifEntry`, and owns its own
/// [`net::WaitQueue`] so `ADDFD` never depends on the global poll pool.
struct AddfdCompletion {
    state: AtomicI64,
    wait_q: net::WaitQueue,
}

impl AddfdCompletion {
    fn try_new() -> Result<Arc<Self>, SyscallError> {
        Arc::try_new(Self {
            state: AtomicI64::new(ADDFD_STATE_PENDING),
            wait_q: net::WaitQueue::new(HeapClass::CoreProcess),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    fn complete_result(&self, res: Result<i32, SyscallError>) -> bool {
        let encoded = match res {
            Ok(fd) => fd as i64,
            Err(err) => err.as_i64(),
        };
        self.state
            .compare_exchange(
                ADDFD_STATE_PENDING,
                encoded,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    fn complete_enoent_if_pending(&self) -> bool {
        self.complete_result(Err(SyscallError::ENOENT))
    }

    fn wake_waiters(&self) {
        self.wait_q.wake_all();
    }

    fn poll(&self) -> Option<Result<i32, SyscallError>> {
        let raw = self.state.load(Ordering::Acquire);
        if raw == ADDFD_STATE_PENDING {
            return None;
        }
        if raw >= 0 {
            return Some(Ok(raw as i32));
        }
        Some(Err(decode_addfd_errno(raw)))
    }
}

fn decode_addfd_errno(raw: i64) -> SyscallError {
    if raw == SyscallError::EBADF.as_i64() {
        SyscallError::EBADF
    } else if raw == SyscallError::EMFILE.as_i64() {
        SyscallError::EMFILE
    } else if raw == SyscallError::ENOMEM.as_i64() {
        SyscallError::ENOMEM
    } else if raw == SyscallError::EPERM.as_i64() {
        SyscallError::EPERM
    } else if raw == SyscallError::ESRCH.as_i64() {
        SyscallError::ESRCH
    } else if raw == SyscallError::EINTR.as_i64() {
        SyscallError::EINTR
    } else if raw == SyscallError::EINVAL.as_i64() {
        SyscallError::EINVAL
    } else if raw == SyscallError::ENOENT.as_i64() {
        SyscallError::ENOENT
    } else {
        SyscallError::ENOMEM
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NotifState {
    /// Queued by tracee, waiting for supervisor `SECCOMP_IOCTL_NOTIF_RECV`.
    Init,
    /// Received by supervisor, waiting for `SECCOMP_IOCTL_NOTIF_SEND` / `ADDFD`.
    Sent,
    /// Supervisor sent a final reply.
    Replied { val: i64, error: i32, flags: u32 },
    /// Listener FD closed while tracee was blocked (tracee returns `-ENOSYS`).
    Closed,
}

struct AddfdRequest {
    req_id: u64,
    detached: Option<FileDescriptor>,
    cap_entry: Option<cap::CapEntry>,
    setfd: bool,
    newfd: i32,
    cloexec: bool,
    send_atomic: bool,
    completion: Arc<AddfdCompletion>,
}

struct NotifEntry {
    id: u64,
    tracee_global_pid: ProcessId,
    data: SeccompData,
    state: NotifState,
    addfd_in_flight: bool,
    send_atomic_pending: bool,
    recv_rollback_pending: bool,
    addfd_succeeded: bool,
    addfds: AdmittedVec<AddfdRequest>,
}

struct SeccompNotifInner {
    entries: AdmittedVec<NotifEntry>,
}

/// Shared listener state backing `SECCOMP_FILTER_FLAG_NEW_LISTENER`.
pub struct SeccompNotifListener {
    pub id: u64,
    wait_killable_recv: bool,
    nonblock: AtomicBool,
    closed: AtomicBool,
    all_tracees_exited: AtomicBool,
    open_fds: AtomicUsize,
    /// Listener-owned wait queue for supervisors blocked in `SECCOMP_IOCTL_NOTIF_RECV`.
    recv_wq: net::WaitQueue,
    /// Listener-owned wait queue for tracees waiting on reply, `ADDFD`, or close.
    reply_wq: net::WaitQueue,
    inner: Mutex<SeccompNotifInner>,
}

static NEXT_LISTENER_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_NOTIF_SEQ: AtomicU64 = AtomicU64::new(1);
static NEXT_ADDFD_REQ_ID: AtomicU64 = AtomicU64::new(1);
static NOTIF_COOKIE_SALT: spin::Once<u64> = spin::Once::new();

static SECCOMP_NOTIF_REGISTRY: RwLock<FallibleOrderedMap<u64, Arc<SeccompNotifListener>>> =
    RwLock::new(FallibleOrderedMap::new());

fn next_monotonic_id(counter: &AtomicU64) -> Result<u64, SyscallError> {
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

/// Bijective splitmix64 mixer seeded with boot ticks so notification cookie IDs
/// are guaranteed unique, non-zero, and non-sequential across the process.
fn next_notif_cookie_id() -> Result<u64, SyscallError> {
    let salt = *NOTIF_COOKIE_SALT.call_once(|| {
        let t = crate::time::get_ticks();
        t.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03
    });
    loop {
        let seq = next_monotonic_id(&NEXT_NOTIF_SEQ)?;
        let mut x = seq.wrapping_add(salt);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        if x != 0 {
            return Ok(x);
        }
    }
}

fn copy_from_user_checked(dest: &mut [u8], user_src: *const u8) -> Result<(), SyscallError> {
    let addr = user_src as usize;
    if addr == 0
        || addr
            .checked_add(dest.len())
            .is_none_or(|end| end > USER_SPACE_TOP)
    {
        return Err(SyscallError::EFAULT);
    }
    crate::usercopy::copy_from_user_safe(dest, user_src).map_err(|_| SyscallError::EFAULT)
}

fn copy_to_user_checked(user_dst: *mut u8, src: &[u8]) -> Result<(), SyscallError> {
    let addr = user_dst as usize;
    if addr == 0
        || addr
            .checked_add(src.len())
            .is_none_or(|end| end > USER_SPACE_TOP)
    {
        return Err(SyscallError::EFAULT);
    }
    crate::usercopy::copy_to_user_safe(user_dst, src).map_err(|_| SyscallError::EFAULT)
}

/// Callback registered with `seccomp::register_notif_filter_drop_hook` so that
/// dropping the final `Arc<SeccompFilter>` referencing `notif_id` (when all
/// tracees exit) immediately marks `POLLHUP` and wakes blocked `RECV` waiters.
fn on_filter_dropped(notif_id: u64) {
    let listener = { SECCOMP_NOTIF_REGISTRY.read().get(&notif_id).cloned() };
    if let Some(st) = listener {
        st.all_tracees_exited.store(true, Ordering::Release);
        st.recv_wq.wake_all();
        notify_wait_key(WaitKey::SeccompNotif(st.id));
    }
}

/// Ensure the `seccomp` filter-drop callback is installed.
#[inline]
pub fn ensure_drop_hook_registered() {
    seccomp::register_notif_filter_drop_hook(on_filter_dropped);
}

/// Create and register a new `SeccompNotifListener` + owning `SeccompNotifFile`.
pub fn create_listener(wait_killable_recv: bool) -> Result<(u64, SeccompNotifFile), SyscallError> {
    ensure_drop_hook_registered();
    let id = next_monotonic_id(&NEXT_LISTENER_ID)?;
    let listener = Arc::try_new(SeccompNotifListener {
        id,
        wait_killable_recv,
        nonblock: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        all_tracees_exited: AtomicBool::new(false),
        open_fds: AtomicUsize::new(1),
        recv_wq: net::WaitQueue::new(HeapClass::CoreProcess),
        reply_wq: net::WaitQueue::new(HeapClass::CoreProcess),
        inner: Mutex::new(SeccompNotifInner {
            entries: AdmittedVec::new(HeapClass::CoreProcess),
        }),
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    {
        let mut reg = SECCOMP_NOTIF_REGISTRY.write();
        if reg.try_insert(id, Arc::clone(&listener)).is_err() {
            return Err(SyscallError::ENOMEM);
        }
    }

    Ok((id, SeccompNotifFile { listener }))
}

/// Returns `true` if listener `id` is currently registered and open.
pub fn is_listener_live(id: u64) -> bool {
    let reg = SECCOMP_NOTIF_REGISTRY.read();
    reg.get(&id).is_some_and(|st| !st.is_closed())
}

fn lookup_listener(id: u64) -> Option<Arc<SeccompNotifListener>> {
    SECCOMP_NOTIF_REGISTRY.read().get(&id).cloned()
}

/// Abort all queued `addfds` on a single `NotifEntry`, extracting detached FDs
/// and completion cells into caller-provided stack batches (zero allocation under lock).
fn drain_entry_addfds_into_batch(
    entry: &mut NotifEntry,
    drop_fds: &mut [Option<FileDescriptor>; MAX_PENDING_ADDFDS_PER_NOTIF],
    drop_len: &mut usize,
    wake_addfds: &mut [Option<Arc<AddfdCompletion>>; MAX_PENDING_ADDFDS_PER_NOTIF],
    wake_len: &mut usize,
) {
    for req in entry.addfds.as_mut_slice() {
        if let Some(fd) = req.detached.take() {
            if *drop_len < drop_fds.len() {
                drop_fds[*drop_len] = Some(fd);
                *drop_len += 1;
            }
        }
        if req.completion.complete_enoent_if_pending() && *wake_len < wake_addfds.len() {
            wake_addfds[*wake_len] = Some(Arc::clone(&req.completion));
            *wake_len += 1;
        }
    }
    entry.addfds.clear();
}

impl SeccompNotifListener {
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn all_tracees_exited(&self) -> bool {
        self.all_tracees_exited.load(Ordering::Acquire)
    }

    /// Poll readiness matching Linux `seccomp_notify_poll`:
    /// - `readable` (`POLLIN | POLLRDNORM`): at least one `Init` notification waiting for `RECV`.
    /// - `writable` (`POLLOUT | POLLWRNORM`): at least one `Sent` notification waiting for `SEND`.
    /// - `hup` (`POLLHUP`): all tracees referencing this filter exited (or listener closed).
    pub fn poll_status(&self) -> crate::poll::PollStatus {
        let mut readable = false;
        let mut writable = false;
        {
            let inner = self.inner.lock();
            for entry in inner.entries.as_slice() {
                match entry.state {
                    NotifState::Init => readable = true,
                    NotifState::Sent => writable = true,
                    NotifState::Replied { .. } | NotifState::Closed => {}
                }
                if readable && writable {
                    break;
                }
            }
        }
        crate::poll::PollStatus {
            readable,
            writable,
            hup: self.all_tracees_exited() || self.is_closed(),
            err: false,
            rdhup: false,
        }
    }

    /// Close this listener and wake every blocked tracee and `ADDFD` supervisor
    /// using zero-allocation stack batches so neither `FileDescriptor::drop` nor
    /// heap allocation ever runs under `self.inner.lock()`.
    fn close_all(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        let _removed_arc = { SECCOMP_NOTIF_REGISTRY.write().remove(&self.id) };
        crate::epoll::detach_watches_for_wait_key(WaitKey::SeccompNotif(self.id));
        loop {
            let mut batch_fds: [Option<FileDescriptor>; 16] = Default::default();
            let mut batch_fds_len = 0usize;
            let mut wake_addfds: [Option<Arc<AddfdCompletion>>; 16] = Default::default();
            let mut wake_addfds_len = 0usize;
            let mut more_work = false;
            {
                let mut inner = self.inner.lock();
                for entry in inner.entries.as_mut_slice() {
                    if matches!(entry.state, NotifState::Init | NotifState::Sent) {
                        entry.state = NotifState::Closed;
                    }
                    for req in entry.addfds.as_mut_slice() {
                        // Only abort unconsumed ADDFDs (`req.detached.is_some()`).
                        // If the tracee already popped `detached`, it is mid-install
                        // and will publish the true `Ok(new_fd)` / `Err(...)` to
                        // `req.completion` and wake the supervisor itself.
                        if req.detached.is_some() {
                            if batch_fds_len < batch_fds.len()
                                && wake_addfds_len < wake_addfds.len()
                            {
                                batch_fds[batch_fds_len] = req.detached.take();
                                batch_fds_len += 1;
                                if req.completion.complete_enoent_if_pending() {
                                    wake_addfds[wake_addfds_len] =
                                        Some(Arc::clone(&req.completion));
                                    wake_addfds_len += 1;
                                }
                            } else {
                                more_work = true;
                            }
                        }
                    }
                }
            }
            // Drop descriptors and wake all waiters strictly OUTSIDE `self.inner.lock()`.
            drop(batch_fds);
            for cell in &mut wake_addfds[..wake_addfds_len] {
                if let Some(c) = cell.take() {
                    c.wake_waiters();
                }
            }
            if !more_work {
                break;
            }
        }
        self.reply_wq.close();
        self.reply_wq.wake_all();
        self.recv_wq.close();
        self.recv_wq.wake_all();
        notify_wait_key(WaitKey::SeccompNotif(self.id));
    }
}

/// File descriptor wrapper returned by `seccomp(SECCOMP_SET_MODE_FILTER, NEW_LISTENER, ...)`.
pub struct SeccompNotifFile {
    pub listener: Arc<SeccompNotifListener>,
}

impl Drop for SeccompNotifFile {
    fn drop(&mut self) {
        let prev = self.listener.open_fds.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.listener.close_all();
        }
    }
}

impl crate::process::FileOps for SeccompNotifFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(HeapClass::CoreProcess)?;
        self.listener
            .open_fds
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                if c == 0 {
                    None
                } else {
                    c.checked_add(1)
                }
            })
            .map_err(|_| ())?;
        Ok(prepared.finalize(Self {
            listener: Arc::clone(&self.listener),
        }))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "seccomp_notif"
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.listener.nonblock.load(Ordering::Acquire) {
            O_NONBLOCK_U32
        } else {
            0
        })
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let nonblock = (flags & O_NONBLOCK_U32) != 0;
        self.listener.nonblock.store(nonblock, Ordering::Release);
        if nonblock {
            // Wake supervisors blocked indefinitely in `SECCOMP_IOCTL_NOTIF_RECV`
            // so they observe `O_NONBLOCK` and return `EAGAIN`.
            self.listener.recv_wq.wake_all();
        }
        Ok(())
    }

    fn stat(&self) -> Result<crate::syscall::VfsStat, SyscallError> {
        Ok(crate::syscall::VfsStat {
            dev: 0,
            ino: self.listener.id,
            nlink: 1,
            mode: 0o100600,
            uid: 0,
            gid: 0,
            pad0: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime_sec: 0,
            atime_nsec: 0,
            mtime_sec: 0,
            mtime_nsec: 0,
            ctime_sec: 0,
            ctime_nsec: 0,
            unused0: 0,
            unused1: 0,
            unused2: 0,
        })
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let weak = Weak::from_raw(ptr as *const SeccompNotifListener);
            let status = if let Some(st) = weak.upgrade() {
                st.poll_status()
            } else {
                crate::poll::PollStatus {
                    readable: false,
                    writable: false,
                    hup: true,
                    err: false,
                    rdhup: false,
                }
            };
            let _ = Weak::into_raw(weak);
            status
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let weak = Weak::from_raw(ptr as *const SeccompNotifListener);
            let cloned = weak.clone();
            let _ = Weak::into_raw(weak);
            Weak::into_raw(cloned) as *const ()
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(Weak::from_raw(ptr as *const SeccompNotifListener));
        }
        let raw = Weak::into_raw(Arc::downgrade(&self.listener)) as *const ();
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                raw,
                poll_read,
                poll_write,
                clone_owner,
                drop_owner,
            )
        };
        crate::poll::PollArm::Dyn {
            probe,
            write_end: false,
            wait_key: Some(WaitKey::SeccompNotif(self.listener.id)),
        }
    }
}

/// Outcome returned to syscall entry dispatch after a `SECCOMP_RET_USER_NOTIF` wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserNotifOutcome {
    /// Supervisor sent `SECCOMP_USER_NOTIF_FLAG_CONTINUE`: execute the syscall normally.
    Continue,
    /// Return this raw `rax` value directly to userspace (error or synthetic return value).
    Return(i64),
    /// Interrupted by a deliverable signal or `exit_group`/`ExecHandoff` abort:
    /// route through `finish_syscall_tail_raw` with `SA_RESTART` eligibility.
    Interrupted,
}

fn read_tracee_user_ip(pid: ProcessId) -> u64 {
    let Some(proc_arc) = get_process(pid) else {
        return 0;
    };
    let proc = proc_arc.lock();
    let ptr = proc.saved_frame_ptr;
    let lo = proc.kernel_stack.as_u64();
    let hi = proc.kernel_stack_top.as_u64();
    let frame_sz = core::mem::size_of::<crate::syscall::SyscallFrame>() as u64;
    if ptr != 0
        && proc.saved_frame_owner == proc.pid as u64
        && (ptr & 0x7) == 0
        && lo != 0
        && hi > lo
        && ptr >= lo
        && ptr.checked_add(frame_sz).is_some_and(|end| end <= hi)
    {
        // SAFETY: `ptr` is aligned and bounded within the task's live kernel stack.
        unsafe { (*(ptr as *const crate::syscall::SyscallFrame)).rcx }
    } else {
        0
    }
}

/// Install a transferred `FileDescriptor` + optional `CapEntry` into the calling
/// (tracee) process's own `FilesTable` and `CapTable` atomically (zero cap leak).
fn install_addfd_in_current_tracee(
    pid: ProcessId,
    detached: FileDescriptor,
    mut cap_entry_opt: Option<cap::CapEntry>,
    setfd: bool,
    target_newfd: i32,
    cloexec: bool,
) -> Result<i32, SyscallError> {
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (credentials, cap_authority) = {
        let p = proc_arc.lock();
        (p.shared_credentials(), p.capability_table_authority())
    };

    if !setfd {
        let fd_res = match FdPublicationReservation::try_new(Arc::clone(&proc_arc), cloexec) {
            Ok(r) => r,
            Err(e) => {
                drop(detached);
                return Err(e);
            }
        };
        let mut cap_res = if cap_entry_opt.is_some() {
            let auth = credentials.begin_authorization();
            let proc = proc_arc.lock();
            match prepare_process_cap_allocation_authorized(&proc, &cap_authority, auth) {
                Ok(c) => Some(c),
                Err(e) => {
                    drop(proc);
                    drop(fd_res);
                    drop(detached);
                    return Err(e);
                }
            }
        } else {
            None
        };
        let mut rejected_fd: Option<FileDescriptor> = None;
        let mut cap_grant = None;
        let outcome = {
            let mut proc = proc_arc.lock();
            if let (Some(cap_entry), Some(res)) = (cap_entry_opt.take(), cap_res.take()) {
                let new_cap_id = res.cap_id();
                let grant = res.install(cap_entry);
                detached.set_cap_id(new_cap_id);
                cap_grant = Some(grant);
            }
            match fd_res.install_with_guard(&mut proc, detached) {
                Ok(fd) => Ok(fd),
                Err(desc) => {
                    proc.decrement_fd_cap(desc.as_ref());
                    cap_grant = None;
                    rejected_fd = Some(desc);
                    Err(SyscallError::EMFILE)
                }
            }
        };
        drop(cap_res);
        drop(rejected_fd);
        if let Some(grant) = cap_grant {
            let _ = grant.audit();
        }
        return outcome;
    }

    // SECCOMP_ADDFD_FLAG_SETFD: install at exact `target_newfd`.
    if target_newfd < 0 || target_newfd >= crate::process::MAX_FD {
        drop(detached);
        return Err(SyscallError::EBADF);
    }
    let mut cap_res = if cap_entry_opt.is_some() {
        let auth = credentials.begin_authorization();
        let proc = proc_arc.lock();
        if target_newfd >= proc.effective_fd_limit() {
            drop(proc);
            drop(detached);
            return Err(SyscallError::EBADF);
        }
        match prepare_process_cap_allocation_authorized(&proc, &cap_authority, auth) {
            Ok(c) => Some(c),
            Err(e) => {
                drop(proc);
                drop(detached);
                return Err(e);
            }
        }
    } else {
        None
    };

    let epoll_active = crate::epoll::has_active_instances();
    let mut rejected_fd: Option<FileDescriptor> = None;
    let mut cap_grant = None;
    let outcome = {
        let mut proc = proc_arc.lock();
        if target_newfd >= proc.effective_fd_limit() {
            rejected_fd = Some(detached);
            Err(SyscallError::EBADF)
        } else {
            if let (Some(cap_entry), Some(res)) = (cap_entry_opt.take(), cap_res.take()) {
                let new_cap_id = res.cap_id();
                let grant = res.install(cap_entry);
                detached.set_cap_id(new_cap_id);
                cap_grant = Some(grant);
            }
            match proc.replace_fd_charged_with_cloexec(target_newfd, detached, cloexec) {
                Ok(removed) => {
                    let tgid = proc.tgid;
                    let detach = if epoll_active {
                        removed.as_ref().and_then(|d| {
                            let arm = d.poll_arm();
                            let wk = arm.wait_key()?;
                            let write_end = arm.is_write_end();
                            (!proc.has_fd_with_wait_key(wk, write_end))
                                .then_some((tgid, wk, write_end))
                        })
                    } else {
                        None
                    };
                    Ok((removed, detach, tgid))
                }
                Err(rejected) => {
                    proc.decrement_fd_cap(rejected.as_ref());
                    cap_grant = None;
                    rejected_fd = Some(rejected);
                    Err(SyscallError::EMFILE)
                }
            }
        }
    };
    drop(cap_res);
    drop(rejected_fd);
    if let Some(grant) = cap_grant {
        let _ = grant.audit();
    }
    let (displaced_fd, detach_info, owner_tgid) = outcome?;
    if let Some((tgid, wk, write_end)) = detach_info {
        crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
    }
    if let Some(ref displaced) = displaced_fd {
        release_posix_locks_for_closed_fd(owner_tgid, displaced);
    }
    drop(displaced_fd);
    Ok(target_newfd)
}

/// Handle a `SECCOMP_RET_USER_NOTIF` verdict in the tracee's syscall entry path.
///
/// MUST be called with **zero kernel spinlocks held** and no `ProcessArc` held.
pub fn handle_seccomp_user_notif(
    pid: ProcessId,
    notif_listener_id: Option<u64>,
    syscall_nr: u64,
    args: &[u64; 6],
) -> UserNotifOutcome {
    let Some(listener_id) = notif_listener_id else {
        return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
    };
    let Some(listener) = lookup_listener(listener_id) else {
        return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
    };
    if listener.is_closed() {
        return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
    }

    let Ok(notif_id) = next_notif_cookie_id() else {
        return UserNotifOutcome::Return(SyscallError::ENOMEM.as_i64());
    };
    let user_ip = read_tracee_user_ip(pid);
    let data = SeccompData {
        nr: syscall_nr as i32,
        arch: seccomp::AUDIT_ARCH_X86_64,
        instruction_pointer: user_ip,
        args: *args,
    };

    {
        let mut inner = listener.inner.lock();
        if listener.is_closed() {
            return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
        }
        if inner.entries.len() >= MAX_PENDING_NOTIFS {
            return UserNotifOutcome::Return(SyscallError::ENOMEM.as_i64());
        }
        let entry = NotifEntry {
            id: notif_id,
            tracee_global_pid: pid,
            data,
            state: NotifState::Init,
            addfd_in_flight: false,
            send_atomic_pending: false,
            recv_rollback_pending: false,
            addfd_succeeded: false,
            addfds: AdmittedVec::new(HeapClass::CoreProcess),
        };
        if inner.entries.try_push(entry).is_err() {
            return UserNotifOutcome::Return(SyscallError::ENOMEM.as_i64());
        }
    }

    // Wake all waiting supervisors rather than `wake_one()` so a job-control
    // stopped waiter cannot absorb the sole wakeup and starve runnable peers.
    listener.recv_wq.wake_all();
    notify_wait_key(WaitKey::SeccompNotif(listener.id));

    struct TraceeNotifCleanup<'a> {
        listener: &'a SeccompNotifListener,
        notif_id: u64,
    }
    impl Drop for TraceeNotifCleanup<'_> {
        fn drop(&mut self) {
            let mut drop_fds: [Option<FileDescriptor>; MAX_PENDING_ADDFDS_PER_NOTIF] =
                Default::default();
            let mut drop_len = 0usize;
            let mut wake_addfds: [Option<Arc<AddfdCompletion>>; MAX_PENDING_ADDFDS_PER_NOTIF] =
                Default::default();
            let mut wake_len = 0usize;
            {
                let mut inner = self.listener.inner.lock();
                if let Some(pos) = inner
                    .entries
                    .as_slice()
                    .iter()
                    .position(|e| e.id == self.notif_id)
                {
                    if let Some(mut entry) = inner.entries.remove(pos) {
                        drain_entry_addfds_into_batch(
                            &mut entry,
                            &mut drop_fds,
                            &mut drop_len,
                            &mut wake_addfds,
                            &mut wake_len,
                        );
                    }
                }
            }
            drop(drop_fds);
            for cell in &mut wake_addfds[..wake_len] {
                if let Some(c) = cell.take() {
                    c.wake_waiters();
                }
            }
            notify_wait_key(WaitKey::SeccompNotif(self.listener.id));
        }
    }
    let _cleanup = TraceeNotifCleanup {
        listener: &listener,
        notif_id,
    };

    loop {
        // Snapshot the listener's reply wait-queue epoch BEFORE inspecting
        // `entries` so any concurrent `SEND`, `ADDFD`, or listener close advances
        // the epoch and prevents a lost wakeup.
        let reply_epoch = listener.reply_wq.wake_epoch();

        // 1. Pop at most one pending ADDFD request ONLY while `state == Sent`,
        //    marking `addfd_in_flight = true` to serialize against concurrent `SEND`.
        let pending_addfd = {
            let mut inner = listener.inner.lock();
            inner
                .entries
                .as_mut_slice()
                .iter_mut()
                .find(|e| e.id == notif_id && matches!(e.state, NotifState::Sent))
                .and_then(|entry| {
                    let found = entry.addfds.as_mut_slice().iter_mut().find_map(|req| {
                        if req.detached.is_some() && req.completion.poll().is_none() {
                            Some((
                                req.req_id,
                                req.detached.take().unwrap(),
                                req.cap_entry.take(),
                                req.setfd,
                                req.newfd,
                                req.cloexec,
                                req.send_atomic,
                                Arc::clone(&req.completion),
                            ))
                        } else {
                            None
                        }
                    });
                    if found.is_some() {
                        entry.addfd_in_flight = true;
                    }
                    found
                })
        };

        if let Some((
            req_id,
            detached,
            cap_entry,
            setfd,
            target_newfd,
            cloexec,
            send_atomic,
            completion,
        )) = pending_addfd
        {
            let install_res = install_addfd_in_current_tracee(
                pid,
                detached,
                cap_entry,
                setfd,
                target_newfd,
                cloexec,
            );
            let mut completed_send: Option<i32> = None;
            let mut deferred_rollback = false;
            let mut drop_fds: [Option<FileDescriptor>; MAX_PENDING_ADDFDS_PER_NOTIF] =
                Default::default();
            let mut drop_len = 0usize;
            let mut wake_others: [Option<Arc<AddfdCompletion>>; MAX_PENDING_ADDFDS_PER_NOTIF] =
                Default::default();
            let mut wake_others_len = 0usize;
            {
                let mut inner = listener.inner.lock();
                if let Some(entry) = inner
                    .entries
                    .as_mut_slice()
                    .iter_mut()
                    .find(|e| e.id == notif_id)
                {
                    entry.addfd_in_flight = false;
                    if let Some(pos) = entry
                        .addfds
                        .as_slice()
                        .iter()
                        .position(|r| r.req_id == req_id)
                    {
                        let _ = entry.addfds.remove(pos);
                    }
                    match install_res {
                        Ok(new_fd) => {
                            // A supervisor successfully mutated the tracee's fd
                            // table for this notification, so permanently
                            // suppress any immediate or deferred RECV rollback.
                            entry.addfd_succeeded = true;
                            entry.recv_rollback_pending = false;
                            if send_atomic {
                                // `ADDFD_FLAG_SEND` already installed `new_fd`
                                // into the tracee; commit the atomic reply even
                                // if listener close raced after we popped the
                                // request so supervisor and tracee agree.
                                entry.state = NotifState::Replied {
                                    val: new_fd as i64,
                                    error: 0,
                                    flags: 0,
                                };
                                entry.send_atomic_pending = false;
                                drain_entry_addfds_into_batch(
                                    entry,
                                    &mut drop_fds,
                                    &mut drop_len,
                                    &mut wake_others,
                                    &mut wake_others_len,
                                );
                                completed_send = Some(new_fd);
                            }
                        }
                        Err(_) => {
                            if send_atomic {
                                entry.send_atomic_pending = false;
                            }
                            // If a concurrent `RECV` copyout faulted while this
                            // `ADDFD` was in flight and installation failed with
                            // no other pending `ADDFD`s, finish rolling back to
                            // `Init` so another `RECV` can retrieve the event.
                            if entry.recv_rollback_pending
                                && !entry.addfd_succeeded
                                && matches!(entry.state, NotifState::Sent)
                                && !entry.send_atomic_pending
                                && entry.addfds.is_empty()
                            {
                                entry.state = NotifState::Init;
                                entry.recv_rollback_pending = false;
                                deferred_rollback = true;
                            }
                        }
                    }
                }
            }
            // Publish into the decoupled completion cell strictly AFTER
            // `entry.addfd_in_flight = false` is visible under `listener.inner`
            // so an immediately following `SECCOMP_IOCTL_NOTIF_SEND` never
            // observes a spurious `EINPROGRESS`.
            let _ = completion.complete_result(install_res);
            drop(drop_fds);
            completion.wake_waiters();
            for other in &mut wake_others[..wake_others_len] {
                if let Some(c) = other.take() {
                    c.wake_waiters();
                }
            }
            if deferred_rollback {
                listener.recv_wq.wake_all();
                listener.reply_wq.wake_all();
                notify_wait_key(WaitKey::SeccompNotif(listener.id));
            }
            if let Some(new_fd) = completed_send {
                return UserNotifOutcome::Return(new_fd as i64);
            }
            continue;
        }

        // 2. Inspect current notification state.
        //    `close_and_wake` transitions every un-replied entry to `Closed`
        //    under `listener.inner.lock()` before closing/waking `reply_wq`, so
        //    reading `cur_state` under the lock preserves any committed
        //    `Replied` result even when the listener closes immediately after
        //    `SEND`.
        let cur_state = {
            let inner = listener.inner.lock();
            inner
                .entries
                .as_slice()
                .iter()
                .find(|e| e.id == notif_id)
                .map(|e| e.state)
        };
        let is_sent = match cur_state {
            Some(NotifState::Replied { val, error, flags }) => {
                if (flags & SECCOMP_USER_NOTIF_FLAG_CONTINUE) != 0 {
                    return UserNotifOutcome::Continue;
                }
                let ret = if error != 0 { error as i64 } else { val };
                return UserNotifOutcome::Return(ret);
            }
            Some(NotifState::Closed) | None => {
                return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
            }
            Some(NotifState::Init) => false,
            Some(NotifState::Sent) => true,
        };

        // Linux `SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV`: once the notification
        // has been received (`is_sent`), only `TASK_KILLABLE` events (`SIGKILL` /
        // `exit_group` / `ExecHandoff` abort) may interrupt the tracee; both
        // catchable and default-terminate signals (e.g. SIGTERM/SIGINT) are
        // deferred until the supervisor finishes or closes the listener.
        if crate::process::wait_should_abort(pid) || crate::signal::has_pending_sigkill(pid) {
            return UserNotifOutcome::Interrupted;
        }
        let killable_only = is_sent && listener.wait_killable_recv;
        if !killable_only
            && (crate::signal::has_deliverable_signal(pid)
                || crate::signal::pending_fatal_signal(pid).is_some())
        {
            if listener.wait_killable_recv {
                // Atomically confirm the notification is still `Init` and
                // withdraw it before interrupting so a concurrent `RECV` that
                // already claimed it (`Sent`) cannot be broken by a catchable
                // signal.
                let still_init = {
                    let mut inner = listener.inner.lock();
                    if let Some(entry) = inner
                        .entries
                        .as_mut_slice()
                        .iter_mut()
                        .find(|e| e.id == notif_id)
                    {
                        if matches!(entry.state, NotifState::Init) {
                            entry.state = NotifState::Closed;
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                };
                if !still_init {
                    continue;
                }
            }
            return UserNotifOutcome::Interrupted;
        }

        // Park on the listener's own `reply_wq` (zero poll-pool slots consumed).
        // Under `WAIT_KILLABLE_RECV`, use true `TASK_KILLABLE` waiting so a
        // deferred catchable signal keeps the tracee blocked with 0% CPU usage
        // instead of busy-yielding.
        if killable_only {
            let _ =
                crate::syscall::wait_queue_killable_since(&listener.reply_wq, reply_epoch, None);
        } else {
            let _ = listener.reply_wq.wait_since(reply_epoch, None);
        }
    }
}

/// Validate a `SeccompNotifResp` payload per Linux `seccomp_notify_send` rules.
pub fn validate_notif_resp(resp: &SeccompNotifResp) -> Result<(), SyscallError> {
    if (resp.flags & !SECCOMP_USER_NOTIF_FLAG_CONTINUE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (resp.flags & SECCOMP_USER_NOTIF_FLAG_CONTINUE) != 0 && (resp.error != 0 || resp.val != 0) {
        return Err(SyscallError::EINVAL);
    }
    if resp.error > 0 {
        return Err(SyscallError::EINVAL);
    }
    if resp.error != 0 && resp.val != 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// Validate a `SeccompNotifAddfd` payload per Linux `seccomp_notify_addfd` rules.
pub fn validate_notif_addfd(req: &SeccompNotifAddfd) -> Result<(), SyscallError> {
    const VALID_FLAGS: u32 = SECCOMP_ADDFD_FLAG_SETFD | SECCOMP_ADDFD_FLAG_SEND;
    if (req.flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (req.newfd_flags & !O_CLOEXEC_U32) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let setfd = (req.flags & SECCOMP_ADDFD_FLAG_SETFD) != 0;
    if !setfd && req.newfd != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req.srcfd > i32::MAX as u32 {
        return Err(SyscallError::EBADF);
    }
    if setfd && req.newfd > i32::MAX as u32 {
        return Err(SyscallError::EBADF);
    }
    Ok(())
}

fn translate_pid_for_caller(caller_pid: ProcessId, target_global_pid: ProcessId) -> u32 {
    let Some(caller_proc) = get_process(caller_pid) else {
        return 0;
    };
    let viewer_ns = {
        let p = caller_proc.lock();
        crate::pid_namespace::owning_namespace(&p.pid_ns_chain)
    };
    let Some(ns) = viewer_ns else {
        return 0;
    };
    crate::pid_namespace::pid_in_namespace(&ns, target_global_pid).unwrap_or(0) as u32
}

fn handle_notif_recv(listener: &Arc<SeccompNotifListener>, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    // Linux `seccomp_notify_recv`: input `struct seccomp_notif` buffer must be zeroed.
    let mut probe = [0u8; 80];
    copy_from_user_checked(&mut probe, arg as *const u8)?;
    if probe.iter().any(|&b| b != 0) {
        return Err(SyscallError::EINVAL);
    }

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;

    loop {
        let recv_epoch = listener.recv_wq.wake_epoch();
        let claimed = {
            let mut inner = listener.inner.lock();
            inner
                .entries
                .as_mut_slice()
                .iter_mut()
                .find(|e| matches!(e.state, NotifState::Init))
                .map(|entry| {
                    entry.state = NotifState::Sent;
                    entry.recv_rollback_pending = false;
                    (entry.id, entry.tracee_global_pid, entry.data)
                })
        };

        if let Some((notif_id, tracee_global_pid, data)) = claimed {
            let visible_pid = translate_pid_for_caller(caller_pid, tracee_global_pid);
            let out = SeccompNotif {
                id: notif_id,
                pid: visible_pid,
                flags: 0,
                data,
            };
            let raw = out.to_bytes();
            if let Err(e) = copy_to_user_checked(arg as *mut u8, &raw) {
                // Roll back to `Init` immediately if no concurrent supervisor
                // thread has queued or started an `ADDFD`. Otherwise record a
                // deferred rollback so if the in-flight `ADDFD` fails or is
                // cancelled without mutating the tracee, the notification is
                // restored to `Init` instead of stranding the tracee in `Sent`.
                let rolled_back = {
                    let mut inner = listener.inner.lock();
                    if let Some(entry) = inner
                        .entries
                        .as_mut_slice()
                        .iter_mut()
                        .find(|e| e.id == notif_id && matches!(e.state, NotifState::Sent))
                    {
                        if entry.addfd_succeeded {
                            entry.recv_rollback_pending = false;
                            false
                        } else if !entry.addfd_in_flight
                            && !entry.send_atomic_pending
                            && entry.addfds.is_empty()
                        {
                            entry.state = NotifState::Init;
                            entry.recv_rollback_pending = false;
                            true
                        } else {
                            entry.recv_rollback_pending = true;
                            false
                        }
                    } else {
                        false
                    }
                };
                if rolled_back {
                    listener.recv_wq.wake_all();
                    // Also wake the tracee on `reply_wq`: reverting `Sent` -> `Init`
                    // restores interruptible waiting under `WAIT_KILLABLE_RECV` if a
                    // catchable signal arrived while the entry was transiently `Sent`.
                    listener.reply_wq.wake_all();
                    notify_wait_key(WaitKey::SeccompNotif(listener.id));
                }
                return Err(e);
            }
            // Wake tracees on `reply_wq` so any queued `ADDFD` (e.g. left over
            // across an earlier failed RECV rollback) is processed immediately
            // and `WAIT_KILLABLE_RECV` tracees transition to `TASK_KILLABLE`.
            listener.reply_wq.wake_all();
            // Wake poll/epoll waiters watching for POLLOUT (`Sent` state transition).
            notify_wait_key(WaitKey::SeccompNotif(listener.id));
            return Ok(0);
        }

        if listener.is_closed() || listener.all_tracees_exited() {
            return Err(SyscallError::ENOENT);
        }
        if listener.nonblock.load(Ordering::Acquire) {
            return Err(SyscallError::EAGAIN);
        }
        if crate::process::wait_should_abort(caller_pid)
            || crate::signal::has_deliverable_signal(caller_pid)
        {
            return Err(SyscallError::EINTR);
        }

        let _ = listener.recv_wq.wait_since(recv_epoch, None);
    }
}

fn handle_notif_send(listener: &Arc<SeccompNotifListener>, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 24];
    copy_from_user_checked(&mut raw, arg as *const u8)?;
    let resp = SeccompNotifResp::from_bytes(&raw);
    validate_notif_resp(&resp)?;

    let mut drop_fds: [Option<FileDescriptor>; MAX_PENDING_ADDFDS_PER_NOTIF] = Default::default();
    let mut drop_len = 0usize;
    let mut wake_addfds: [Option<Arc<AddfdCompletion>>; MAX_PENDING_ADDFDS_PER_NOTIF] =
        Default::default();
    let mut wake_len = 0usize;

    let res = {
        let mut inner = listener.inner.lock();
        if let Some(entry) = inner
            .entries
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.id == resp.id)
        {
            match entry.state {
                NotifState::Sent => {
                    if entry.addfd_in_flight || entry.send_atomic_pending {
                        Err(SyscallError::EINPROGRESS)
                    } else {
                        entry.state = NotifState::Replied {
                            val: resp.val,
                            error: resp.error,
                            flags: resp.flags,
                        };
                        entry.recv_rollback_pending = false;
                        drain_entry_addfds_into_batch(
                            entry,
                            &mut drop_fds,
                            &mut drop_len,
                            &mut wake_addfds,
                            &mut wake_len,
                        );
                        Ok(())
                    }
                }
                NotifState::Init => Err(SyscallError::EINPROGRESS),
                NotifState::Replied { .. } | NotifState::Closed => Err(SyscallError::ENOENT),
            }
        } else {
            Err(SyscallError::ENOENT)
        }
    };
    drop(drop_fds);
    for cell in &mut wake_addfds[..wake_len] {
        if let Some(c) = cell.take() {
            c.wake_waiters();
        }
    }
    res?;
    listener.reply_wq.wake_all();
    Ok(0)
}

fn handle_notif_id_valid(listener: &Arc<SeccompNotifListener>, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 8];
    copy_from_user_checked(&mut raw, arg as *const u8)?;
    let id = u64::from_ne_bytes(raw);

    let valid = {
        let inner = listener.inner.lock();
        !listener.is_closed()
            && inner
                .entries
                .as_slice()
                .iter()
                .any(|e| e.id == id && matches!(e.state, NotifState::Init | NotifState::Sent))
    };
    if valid {
        Ok(0)
    } else {
        Err(SyscallError::ENOENT)
    }
}

fn handle_notif_addfd(listener: &Arc<SeccompNotifListener>, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 24];
    copy_from_user_checked(&mut raw, arg as *const u8)?;
    let addfd = SeccompNotifAddfd::from_bytes(&raw);
    validate_notif_addfd(&addfd)?;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_proc = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let srcfd = addfd.srcfd as i32;
    let setfd = (addfd.flags & SECCOMP_ADDFD_FLAG_SETFD) != 0;
    let send_atomic = (addfd.flags & SECCOMP_ADDFD_FLAG_SEND) != 0;
    let cloexec = (addfd.newfd_flags & O_CLOEXEC_U32) != 0;
    let target_newfd = addfd.newfd as i32;

    // Extract a detached descriptor + optional capability entry from supervisor's table.
    let (detached, cap_entry_opt, delegate_cid, supervisor_ctx) = {
        let proc = caller_proc.lock();
        let ctx = lsm_process_ctx_from(&proc)?;
        let fd_obj = proc.get_fd(srcfd).ok_or(SyscallError::EBADF)?;
        let (cap_entry_opt, delegate_cid) = match fd_obj.cap_id() {
            Some(cid) => {
                let entry = proc.capability_lookup(cid).map_err(cap_error_to_syscall)?;
                if entry.flags.contains(cap::CapFlags::NOXFER) {
                    return Err(SyscallError::EPERM);
                }
                (
                    Some(cap::CapEntry::with_flags(
                        entry.object.clone(),
                        entry.rights,
                        entry.flags,
                    )),
                    Some(cid),
                )
            }
            None => (None, None),
        };
        let detached = fd_obj
            .try_clone_detached_for_transfer()
            .map_err(|_| SyscallError::ENOMEM)?;
        (detached, cap_entry_opt, delegate_cid, ctx)
    };

    if let Some(cid) = delegate_cid {
        if let Err(e) = lsm::hook_task_cap_modify(&supervisor_ctx, cid, lsm::cap_op::DELEGATE) {
            drop(detached);
            return Err(lsm_error_to_syscall(e));
        }
    }

    let req_id = match next_monotonic_id(&NEXT_ADDFD_REQ_ID) {
        Ok(id) => id,
        Err(e) => {
            drop(detached);
            return Err(e);
        }
    };
    let completion = match AddfdCompletion::try_new() {
        Ok(c) => c,
        Err(e) => {
            drop(detached);
            return Err(e);
        }
    };

    let mut rejected_fd: Option<FileDescriptor> = None;
    let enqueue_res = {
        let mut inner = listener.inner.lock();
        if listener.is_closed() {
            rejected_fd = Some(detached);
            Err(SyscallError::ENOENT)
        } else if let Some(entry) = inner
            .entries
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.id == addfd.id)
        {
            match entry.state {
                NotifState::Sent => {
                    if send_atomic && entry.send_atomic_pending {
                        rejected_fd = Some(detached);
                        Err(SyscallError::EINPROGRESS)
                    } else if entry.addfds.len() >= MAX_PENDING_ADDFDS_PER_NOTIF {
                        rejected_fd = Some(detached);
                        Err(SyscallError::ENOMEM)
                    } else {
                        let req = AddfdRequest {
                            req_id,
                            detached: Some(detached),
                            cap_entry: cap_entry_opt,
                            setfd,
                            newfd: target_newfd,
                            cloexec,
                            send_atomic,
                            completion: Arc::clone(&completion),
                        };
                        if let Err((_, mut returned)) = entry.addfds.try_push(req) {
                            rejected_fd = returned.detached.take();
                            Err(SyscallError::ENOMEM)
                        } else {
                            if send_atomic {
                                entry.send_atomic_pending = true;
                            }
                            Ok(())
                        }
                    }
                }
                NotifState::Init => {
                    rejected_fd = Some(detached);
                    Err(SyscallError::EINPROGRESS)
                }
                NotifState::Replied { .. } | NotifState::Closed => {
                    rejected_fd = Some(detached);
                    Err(SyscallError::ENOENT)
                }
            }
        } else {
            rejected_fd = Some(detached);
            Err(SyscallError::ENOENT)
        }
    };
    drop(rejected_fd);
    enqueue_res?;

    listener.reply_wq.wake_all();

    loop {
        let addfd_epoch = completion.wait_q.wake_epoch();
        // Always check decoupled completion cell first (immune to NotifEntry teardown).
        if let Some(res) = completion.poll() {
            return res.map(|fd| fd as usize);
        }

        let interrupted = crate::process::wait_should_abort(caller_pid)
            || crate::signal::has_deliverable_signal(caller_pid);
        if interrupted {
            // Cancel ONLY if tracee has not yet consumed `detached`; if tracee
            // is mid-install, sleep uninterruptibly on `completion.wait_q` until
            // `completion` resolves (no busy-yield).
            let mut cancelled_fd: Option<FileDescriptor> = None;
            let mut deferred_rollback = false;
            let cancelled = {
                let mut inner = listener.inner.lock();
                if let Some(entry) = inner
                    .entries
                    .as_mut_slice()
                    .iter_mut()
                    .find(|e| e.id == addfd.id)
                {
                    if let Some(pos) = entry
                        .addfds
                        .as_slice()
                        .iter()
                        .position(|r| r.req_id == req_id)
                    {
                        if entry.addfds.as_slice()[pos].detached.is_some()
                            && completion.poll().is_none()
                        {
                            let was_send = entry.addfds.as_slice()[pos].send_atomic;
                            cancelled_fd =
                                entry.addfds.remove(pos).and_then(|mut c| c.detached.take());
                            if was_send {
                                entry.send_atomic_pending = false;
                            }
                            if entry.recv_rollback_pending
                                && !entry.addfd_succeeded
                                && matches!(entry.state, NotifState::Sent)
                                && !entry.addfd_in_flight
                                && !entry.send_atomic_pending
                                && entry.addfds.is_empty()
                            {
                                entry.state = NotifState::Init;
                                entry.recv_rollback_pending = false;
                                deferred_rollback = true;
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            drop(cancelled_fd);
            if deferred_rollback {
                listener.recv_wq.wake_all();
                listener.reply_wq.wake_all();
                notify_wait_key(WaitKey::SeccompNotif(listener.id));
            }
            if cancelled {
                return Err(SyscallError::EINTR);
            }
            if let Some(res) = completion.poll() {
                return res.map(|fd| fd as usize);
            }
            let _ = crate::syscall::wait_queue_uninterruptible_since(
                &completion.wait_q,
                addfd_epoch,
                Some(5_000_000),
            );
            continue;
        }

        let _ = completion.wait_q.wait_since(addfd_epoch, None);
    }
}

/// Dispatch `SECCOMP_IOCTL_NOTIF_*` ioctls on a `SeccompNotifFile` descriptor.
pub fn handle_seccomp_notif_ioctl(
    listener: &Arc<SeccompNotifListener>,
    cmd: u64,
    arg: u64,
) -> SyscallResult {
    match cmd {
        SECCOMP_IOCTL_NOTIF_RECV => handle_notif_recv(listener, arg),
        SECCOMP_IOCTL_NOTIF_SEND => handle_notif_send(listener, arg),
        SECCOMP_IOCTL_NOTIF_ID_VALID | SECCOMP_IOCTL_NOTIF_ID_VALID_WRONG_DIR => {
            handle_notif_id_valid(listener, arg)
        }
        SECCOMP_IOCTL_NOTIF_ADDFD => handle_notif_addfd(listener, arg),
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seccomp::{
        decode_linux_seccomp_action, LinuxSockFilter, SeccompAction, SeccompFilter, SeccompFlags,
        SeccompState, SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO, SECCOMP_RET_KILL_PROCESS,
        SECCOMP_RET_LOG, SECCOMP_RET_TRACE, SECCOMP_RET_TRAP, SECCOMP_RET_USER_NOTIF,
    };

    #[test]
    fn seccomp_user_notif_abi_and_precedence_contract() {
        // 1. Exact Linux ABI bit assignments for SeccompFlags.
        assert_eq!(SeccompFlags::TSYNC.bits(), 1 << 0);
        assert_eq!(SeccompFlags::LOG.bits(), 1 << 1);
        assert_eq!(SeccompFlags::SPEC_ALLOW.bits(), 1 << 2);
        assert_eq!(SeccompFlags::NEW_LISTENER.bits(), 1 << 3);
        assert_eq!(SeccompFlags::TSYNC_ESRCH.bits(), 1 << 4);
        assert_eq!(SeccompFlags::WAIT_KILLABLE_RECV.bits(), 1 << 5);

        // 2. Exact Linux x86-64 ioctl numbers and struct sizes.
        assert_eq!(core::mem::size_of::<SeccompData>(), 64);
        assert_eq!(core::mem::size_of::<SeccompNotif>(), 80);
        assert_eq!(core::mem::size_of::<SeccompNotifResp>(), 24);
        assert_eq!(core::mem::size_of::<SeccompNotifAddfd>(), 24);
        assert_eq!(SECCOMP_IOCTL_NOTIF_RECV, 0xc050_2100);
        assert_eq!(SECCOMP_IOCTL_NOTIF_SEND, 0xc018_2101);
        assert_eq!(SECCOMP_IOCTL_NOTIF_ID_VALID, 0x4008_2102);
        assert_eq!(SECCOMP_IOCTL_NOTIF_ID_VALID_WRONG_DIR, 0x8008_2102);
        assert_eq!(SECCOMP_IOCTL_NOTIF_ADDFD, 0x4018_2103);

        // 3. Action decoding & strict Linux precedence:
        //    Kill > Trap > Errno > UserNotif > Trace > Log > Allow.
        assert_eq!(
            decode_linux_seccomp_action(SECCOMP_RET_USER_NOTIF),
            SeccompAction::UserNotif
        );
        assert_eq!(
            decode_linux_seccomp_action(SECCOMP_RET_TRAP | 0x002a),
            SeccompAction::Trap(0x002a)
        );
        assert!(SeccompAction::Kill.severity() > SeccompAction::Trap(0).severity());
        assert!(SeccompAction::Trap(0).severity() > SeccompAction::Errno(1).severity());
        assert!(SeccompAction::Errno(1).severity() > SeccompAction::UserNotif.severity());
        assert!(SeccompAction::UserNotif.severity() > SeccompAction::Trace(0).severity());
        assert!(SeccompAction::Trace(0).severity() > SeccompAction::Log.severity());
        assert!(SeccompAction::Log.severity() > SeccompAction::Allow.severity());

        // 4. Filter stacking propagates notif_id only for winning UserNotif filter.
        mm::publish_heap_budgets();
        let ret_trace = [LinuxSockFilter {
            code: 0x06, // BPF_RET | BPF_K
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_TRACE | 7,
        }];
        let ret_unotif = [LinuxSockFilter {
            code: 0x06,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_USER_NOTIF,
        }];
        let ret_errno = [LinuxSockFilter {
            code: 0x06,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO | 13,
        }];
        let f_trace = SeccompFilter::new_linux_cbpf(&ret_trace, SeccompFlags::empty()).unwrap();
        let mut f_unotif =
            SeccompFilter::new_linux_cbpf(&ret_unotif, SeccompFlags::NEW_LISTENER).unwrap();
        f_unotif.set_notif_id(77);
        let f_errno = SeccompFilter::new_linux_cbpf(&ret_errno, SeccompFlags::empty()).unwrap();

        let mut state = SeccompState::new();
        state.add_filter(f_trace).unwrap();
        state.add_filter(f_unotif).unwrap();
        let v1 = state.evaluate(39, &[0; 6]);
        assert_eq!(v1.action, SeccompAction::UserNotif);
        assert_eq!(v1.notif_id, Some(77));

        // Adding ERRNO overrides USER_NOTIF and clears notif_id.
        state.add_filter(f_errno).unwrap();
        let v2 = state.evaluate(39, &[0; 6]);
        assert_eq!(v2.action, SeccompAction::Errno(13));
        assert_eq!(v2.notif_id, None);
        let _ = (
            SECCOMP_RET_KILL_PROCESS,
            SECCOMP_RET_TRAP,
            SECCOMP_RET_LOG,
            SECCOMP_RET_ALLOW,
        );
    }

    #[test]
    fn issue_908_listener_watch_ends_at_final_close() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (id, listener) = create_listener(false).unwrap();
        crate::epoll::assert_dynamic_watch_lifetime(listener, WaitKey::SeccompNotif(id));
        assert!(!is_listener_live(id));
    }

    #[test]
    fn seccomp_user_notif_listener_lifecycle_and_validation() {
        mm::publish_heap_budgets();
        // Response & ADDFD validation rules.
        assert_eq!(
            validate_notif_resp(&SeccompNotifResp {
                id: 1,
                val: 0,
                error: 0,
                flags: SECCOMP_USER_NOTIF_FLAG_CONTINUE,
            }),
            Ok(())
        );
        assert_eq!(
            validate_notif_resp(&SeccompNotifResp {
                id: 1,
                val: 42,
                error: 0,
                flags: SECCOMP_USER_NOTIF_FLAG_CONTINUE,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_notif_resp(&SeccompNotifResp {
                id: 1,
                val: 0,
                error: -1,
                flags: SECCOMP_USER_NOTIF_FLAG_CONTINUE,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_notif_resp(&SeccompNotifResp {
                id: 1,
                val: 0,
                error: 1, // positive errno rejected
                flags: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_notif_resp(&SeccompNotifResp {
                id: 1,
                val: 99,
                error: -13, // both error and val set rejected
                flags: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_notif_addfd(&SeccompNotifAddfd {
                id: 1,
                flags: 0,
                srcfd: 3,
                newfd: 5, // non-zero newfd without SETFD rejected
                newfd_flags: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_notif_addfd(&SeccompNotifAddfd {
                id: 1,
                flags: SECCOMP_ADDFD_FLAG_SETFD | SECCOMP_ADDFD_FLAG_SEND,
                srcfd: 3,
                newfd: 5,
                newfd_flags: O_CLOEXEC_U32,
            }),
            Ok(())
        );
        assert_eq!(
            validate_notif_addfd(&SeccompNotifAddfd {
                id: 1,
                flags: 0,
                srcfd: 3,
                newfd: 0,
                newfd_flags: 1, // non-O_CLOEXEC rejected
            }),
            Err(SyscallError::EINVAL)
        );

        // Non-zero, non-sequential notification cookie IDs.
        let c1 = next_notif_cookie_id().expect("cookie 1");
        let c2 = next_notif_cookie_id().expect("cookie 2");
        assert_ne!(c1, 0);
        assert_ne!(c2, 0);
        assert_ne!(c1, c2);
        assert_ne!(c2, c1.wrapping_add(1));

        // Decoupled AddfdCompletion preserves Ok(fd) even if subsequent ENOENT
        // teardown runs (matching `SECCOMP_ADDFD_FLAG_SEND` + `TraceeNotifCleanup`).
        let cell = AddfdCompletion::try_new().expect("cell");
        assert_eq!(cell.poll(), None);
        assert!(cell.complete_result(Ok(17)));
        assert!(!cell.complete_enoent_if_pending());
        assert_eq!(cell.poll(), Some(Ok(17)));

        // Listener creation, poll readiness transitions, filter drop POLLHUP, and close cleanup.
        let (lid, file) = create_listener(true).expect("create listener");
        assert!(is_listener_live(lid));
        let st0 = file.listener.poll_status();
        assert!(!st0.readable && !st0.writable && !st0.hup);

        // Enqueue an Init entry -> POLLIN ready, POLLOUT not yet.
        {
            let mut inner = file.listener.inner.lock();
            assert!(inner
                .entries
                .try_push(NotifEntry {
                    id: c1,
                    tracee_global_pid: 99,
                    data: SeccompData {
                        nr: 39,
                        arch: seccomp::AUDIT_ARCH_X86_64,
                        instruction_pointer: 0x401000,
                        args: [1, 2, 3, 4, 5, 6],
                    },
                    state: NotifState::Init,
                    addfd_in_flight: false,
                    send_atomic_pending: false,
                    recv_rollback_pending: false,
                    addfd_succeeded: false,
                    addfds: AdmittedVec::new(HeapClass::CoreProcess),
                })
                .is_ok());
        }
        let st1 = file.listener.poll_status();
        assert!(st1.readable && !st1.writable && !st1.hup);

        // Transition to Sent -> POLLOUT ready, POLLIN cleared.
        {
            let mut inner = file.listener.inner.lock();
            inner.entries.as_mut_slice()[0].state = NotifState::Sent;
        }
        let st2 = file.listener.poll_status();
        assert!(!st2.readable && st2.writable && !st2.hup);

        // Dropping the last SeccompFilter via `take_filters` triggers POLLHUP immediately.
        {
            let ret_unotif = [LinuxSockFilter {
                code: 0x06,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_USER_NOTIF,
            }];
            let mut f =
                SeccompFilter::new_linux_cbpf(&ret_unotif, SeccompFlags::NEW_LISTENER).unwrap();
            f.set_notif_id(lid);
            let mut s = SeccompState::new();
            s.add_filter(f).unwrap();
            s.no_new_privs = true;
            let extracted = s.take_filters();
            assert!(s.no_new_privs);
            assert!(!s.has_filters());
            drop(extracted);
        }
        let st3 = file.listener.poll_status();
        assert!(st3.hup);

        // Dropping the last SeccompNotifFile closes and unregisters the listener.
        let weak = Arc::downgrade(&file.listener);
        drop(file);
        assert!(!is_listener_live(lid));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn seccomp_notif_owned_wait_queues_wake_independently_of_poll_pool() {
        mm::publish_heap_budgets();
        let (lid, file) = create_listener(true).expect("create listener");
        let listener = Arc::clone(&file.listener);

        let recv_ep0 = listener.recv_wq.wake_epoch();
        let reply_ep0 = listener.reply_wq.wake_epoch();

        // AddfdCompletion owns its own WaitQueue and wakes waiters on completion.
        let cell = AddfdCompletion::try_new().expect("completion");
        let addfd_ep0 = cell.wait_q.wake_epoch();
        assert!(cell.complete_result(Ok(9)));
        cell.wake_waiters();
        assert_ne!(cell.wait_q.wake_epoch(), addfd_ep0);

        // Filter drop wakes listener-owned recv_wq without touching global PollWaitGuard pool.
        on_filter_dropped(lid);
        assert!(listener.all_tracees_exited());
        assert_ne!(listener.recv_wq.wake_epoch(), recv_ep0);

        // Listener close closes both owned wait queues so blocked tracees/supervisors wake immediately.
        drop(file);
        assert!(listener.is_closed());
        assert!(listener.recv_wq.is_closed());
        assert!(listener.reply_wq.is_closed());
        assert_ne!(listener.reply_wq.wake_epoch(), reply_ep0);
    }
}
