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
//!   or sleeping.
//! - `SECCOMP_IOCTL_NOTIF_ADDFD` NEVER acquires the tracee's `Process` or `FilesTable` lock
//!   from the supervisor thread. Instead, matching Linux `kernel/seccomp.c`, the supervisor
//!   extracts a detached descriptor from its own table, enqueues an `AddfdRequest`, and sleeps
//!   on `WaitKey::SeccompNotifAddfd`; the blocked tracee wakes up, installs the descriptor into
//!   its own `FilesTable`/`CapTable` with full cgroup + `RLIMIT_NOFILE` accounting, and wakes
//!   the supervisor.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::{Mutex, RwLock};

use crate::process::{current_pid, get_process, FileDescriptor, ProcessId};
use crate::syscall::helpers::{
    cap_error_to_syscall, lsm_error_to_syscall, lsm_process_ctx_from,
    prepare_process_cap_allocation_authorized, release_posix_locks_for_closed_fd,
};
use crate::syscall::{FdPublicationReservation, SyscallError, SyscallResult};
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};
use mm::fallible_map::FallibleOrderedMap;
use mm::{AdmittedVec, HeapClass};

const O_NONBLOCK_U32: u32 = 0o4000;
const O_CLOEXEC_U32: u32 = 0o200_0000;
const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;
const MAX_ERRNO: i32 = 4095;

/// Cap on active concurrent notifications per listener.
const MAX_PENDING_NOTIFS: usize = 256;
/// Cap on concurrent `ADDFD` requests queued on a single notification.
const MAX_PENDING_ADDFDS_PER_NOTIF: usize = 16;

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
    result: Option<Result<i32, SyscallError>>,
}

struct NotifEntry {
    id: u64,
    tracee_global_pid: ProcessId,
    data: SeccompData,
    state: NotifState,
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
    inner: Mutex<SeccompNotifInner>,
}

static NEXT_LISTENER_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_NOTIF_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ADDFD_REQ_ID: AtomicU64 = AtomicU64::new(1);

static SECCOMP_NOTIF_REGISTRY: RwLock<FallibleOrderedMap<u64, Arc<SeccompNotifListener>>> =
    RwLock::new(FallibleOrderedMap::new());

fn next_monotonic_id(counter: &AtomicU64) -> Result<u64, SyscallError> {
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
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

    fn close_all(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        let _removed_arc = { SECCOMP_NOTIF_REGISTRY.write().remove(&self.id) };
        let mut wake_replies: AdmittedVec<u64> = AdmittedVec::new(HeapClass::CoreProcess);
        let mut wake_addfds: AdmittedVec<u64> = AdmittedVec::new(HeapClass::CoreProcess);
        // Drain detached FileDescriptors in small stack batches so we NEVER drop
        // a FileDescriptor under `listener.inner.lock()`, even under total OOM.
        loop {
            let mut batch: [Option<FileDescriptor>; 16] = Default::default();
            let mut batch_len = 0usize;
            {
                let mut inner = self.inner.lock();
                for entry in inner.entries.as_mut_slice() {
                    if matches!(entry.state, NotifState::Init | NotifState::Sent) {
                        entry.state = NotifState::Closed;
                        let _ = wake_replies.try_push(entry.id);
                    }
                    for req in entry.addfds.as_mut_slice() {
                        if req.result.is_none() {
                            req.result = Some(Err(SyscallError::ENOENT));
                            let _ = wake_addfds.try_push(req.req_id);
                        }
                        if batch_len < batch.len() {
                            if let Some(fd) = req.detached.take() {
                                batch[batch_len] = Some(fd);
                                batch_len += 1;
                            }
                        }
                    }
                }
            }
            if batch_len == 0 {
                break;
            }
            drop(batch);
        }
        for notif_id in wake_replies.as_slice() {
            notify_wait_key(WaitKey::SeccompNotifReply(*notif_id));
        }
        for req_id in wake_addfds.as_slice() {
            notify_wait_key(WaitKey::SeccompNotifAddfd(*req_id));
        }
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
        self.listener
            .nonblock
            .store((flags & O_NONBLOCK_U32) != 0, Ordering::Release);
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
    /// Tracee received a fatal signal while waiting and must terminate with `exit_code`.
    Fatal(i32),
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
/// (tracee) process's own `FilesTable` and `CapTable`.
fn install_addfd_in_current_tracee(
    pid: ProcessId,
    detached: FileDescriptor,
    cap_entry_opt: Option<cap::CapEntry>,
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
        let cap_res = if cap_entry_opt.is_some() {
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
        if let (Some(cap_entry), Some(cap_res)) = (cap_entry_opt, cap_res) {
            let new_cap_id = cap_res.cap_id();
            let grant = cap_res.install(cap_entry);
            detached.set_cap_id(new_cap_id);
            let _ = grant.audit();
        }
        return match fd_res.install(detached) {
            Ok(fd) => Ok(fd),
            Err(desc) => {
                drop(desc);
                Err(SyscallError::EMFILE)
            }
        };
    }

    // SECCOMP_ADDFD_FLAG_SETFD: install at exact `target_newfd`.
    if target_newfd < 0 || target_newfd >= crate::process::MAX_FD {
        drop(detached);
        return Err(SyscallError::EBADF);
    }
    let mut cap_entry_opt = cap_entry_opt;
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
    let outcome = {
        let mut proc = proc_arc.lock();
        if target_newfd >= proc.effective_fd_limit() {
            rejected_fd = Some(detached);
            Err(SyscallError::EBADF)
        } else {
            if let Some(ref res) = cap_res {
                detached.set_cap_id(res.cap_id());
            }
            match proc.replace_fd_charged_with_cloexec(target_newfd, detached, cloexec) {
                Ok(removed) => {
                    if let (Some(cap_entry), Some(res)) = (cap_entry_opt.take(), cap_res.take()) {
                        let grant = res.install(cap_entry);
                        let _ = grant.audit();
                    }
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
                    rejected_fd = Some(rejected);
                    Err(SyscallError::EMFILE)
                }
            }
        }
    };
    drop(cap_res);
    drop(rejected_fd);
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

    let Ok(notif_id) = next_monotonic_id(&NEXT_NOTIF_ID) else {
        return UserNotifOutcome::Return(SyscallError::ENOMEM.as_i64());
    };
    let user_ip = read_tracee_user_ip(pid);
    let data = SeccompData {
        nr: syscall_nr as i32,
        arch: seccomp::AUDIT_ARCH_X86_64,
        instruction_pointer: user_ip,
        args: *args,
    };

    // Arm reply wait key BEFORE enqueuing so an instant RECV+SEND on another CPU
    // cannot miss our waiter.
    let wait_keys = [WaitKey::SeccompNotifReply(notif_id)];
    let guard = PollWaitGuard::try_acquire(&wait_keys);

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
            addfds: AdmittedVec::new(HeapClass::CoreProcess),
        };
        if inner.entries.try_push(entry).is_err() {
            return UserNotifOutcome::Return(SyscallError::ENOMEM.as_i64());
        }
    }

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
            let mut wake_addfds: [u64; MAX_PENDING_ADDFDS_PER_NOTIF] =
                [0; MAX_PENDING_ADDFDS_PER_NOTIF];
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
                        for req in entry.addfds.as_mut_slice() {
                            if let Some(fd) = req.detached.take() {
                                if drop_len < drop_fds.len() {
                                    drop_fds[drop_len] = Some(fd);
                                    drop_len += 1;
                                }
                            }
                            if req.result.is_none() {
                                req.result = Some(Err(SyscallError::ENOENT));
                                if wake_len < wake_addfds.len() {
                                    wake_addfds[wake_len] = req.req_id;
                                    wake_len += 1;
                                }
                            }
                        }
                    }
                }
            }
            drop(drop_fds);
            for &req_id in &wake_addfds[..wake_len] {
                notify_wait_key(WaitKey::SeccompNotifAddfd(req_id));
            }
            notify_wait_key(WaitKey::SeccompNotif(self.listener.id));
        }
    }
    let _cleanup = TraceeNotifCleanup {
        listener: &listener,
        notif_id,
    };

    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }

        // 1. Pop at most one pending ADDFD request to service in tracee context
        //    strictly outside `listener.inner.lock()`.
        let pending_addfd = {
            let mut inner = listener.inner.lock();
            inner
                .entries
                .as_mut_slice()
                .iter_mut()
                .find(|e| e.id == notif_id)
                .and_then(|entry| {
                    entry.addfds.as_mut_slice().iter_mut().find_map(|req| {
                        if req.result.is_none() && req.detached.is_some() {
                            Some((
                                req.req_id,
                                req.detached.take().unwrap(),
                                req.cap_entry.take(),
                                req.setfd,
                                req.newfd,
                                req.cloexec,
                                req.send_atomic,
                            ))
                        } else {
                            None
                        }
                    })
                })
        };

        if let Some((req_id, detached, cap_entry, setfd, target_newfd, cloexec, send_atomic)) =
            pending_addfd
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
            {
                let mut inner = listener.inner.lock();
                if let Some(entry) = inner
                    .entries
                    .as_mut_slice()
                    .iter_mut()
                    .find(|e| e.id == notif_id)
                {
                    if let Some(req) = entry
                        .addfds
                        .as_mut_slice()
                        .iter_mut()
                        .find(|r| r.req_id == req_id)
                    {
                        req.result = Some(install_res);
                    }
                    if send_atomic {
                        if let Ok(new_fd) = install_res {
                            entry.state = NotifState::Replied {
                                val: new_fd as i64,
                                error: 0,
                                flags: 0,
                            };
                            completed_send = Some(new_fd);
                        }
                    }
                }
            }
            notify_wait_key(WaitKey::SeccompNotifAddfd(req_id));
            if let Some(new_fd) = completed_send {
                return UserNotifOutcome::Return(new_fd as i64);
            }
            continue;
        }

        // 2. Inspect current notification state.
        let cur_state = {
            let inner = listener.inner.lock();
            inner
                .entries
                .as_slice()
                .iter()
                .find(|e| e.id == notif_id)
                .map(|e| e.state)
        };
        match cur_state {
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
            Some(NotifState::Init) | Some(NotifState::Sent) => {
                if listener.is_closed() {
                    return UserNotifOutcome::Return(SyscallError::ENOSYS.as_i64());
                }
                if let Some(sig) = crate::signal::pending_fatal_signal(pid) {
                    return UserNotifOutcome::Fatal(128 + sig as i32);
                }
                let is_sent = matches!(cur_state, Some(NotifState::Sent));
                if (!is_sent || !listener.wait_killable_recv)
                    && crate::signal::has_pending_signals(pid)
                {
                    return UserNotifOutcome::Return(SyscallError::EINTR.as_i64());
                }
            }
        }

        if let Some(ref g) = guard {
            let _ = g.wait_with_timeout(Some(50_000_000));
        } else {
            crate::scheduler_hook::force_reschedule();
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
    if resp.error > 0 || resp.error < -MAX_ERRNO {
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
    let wait_keys = [WaitKey::SeccompNotif(listener.id)];
    let guard = PollWaitGuard::try_acquire(&wait_keys);

    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }
        let claimed = {
            let mut inner = listener.inner.lock();
            inner
                .entries
                .as_mut_slice()
                .iter_mut()
                .find(|e| matches!(e.state, NotifState::Init))
                .map(|entry| {
                    entry.state = NotifState::Sent;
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
                // Roll back to `Init` if the user pointer faulted so no notification is lost.
                {
                    let mut inner = listener.inner.lock();
                    if let Some(entry) = inner
                        .entries
                        .as_mut_slice()
                        .iter_mut()
                        .find(|e| e.id == notif_id && matches!(e.state, NotifState::Sent))
                    {
                        entry.state = NotifState::Init;
                    }
                }
                notify_wait_key(WaitKey::SeccompNotif(listener.id));
                return Err(e);
            }
            return Ok(0);
        }

        if listener.is_closed() || listener.all_tracees_exited() {
            return Err(SyscallError::ENOENT);
        }
        if listener.nonblock.load(Ordering::Acquire) {
            return Err(SyscallError::EAGAIN);
        }
        if crate::signal::has_pending_signals(caller_pid) {
            return Err(SyscallError::EINTR);
        }

        if let Some(ref g) = guard {
            let _ = g.wait_with_timeout(Some(50_000_000));
        } else {
            crate::scheduler_hook::force_reschedule();
        }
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
                    entry.state = NotifState::Replied {
                        val: resp.val,
                        error: resp.error,
                        flags: resp.flags,
                    };
                    Ok(())
                }
                NotifState::Init => Err(SyscallError::EINPROGRESS),
                NotifState::Replied { .. } | NotifState::Closed => Err(SyscallError::ENOENT),
            }
        } else {
            Err(SyscallError::ENOENT)
        }
    };
    res?;
    notify_wait_key(WaitKey::SeccompNotifReply(resp.id));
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

    // Arm waiter BEFORE queuing so an instant tracee install on another CPU is never missed.
    let wait_keys = [WaitKey::SeccompNotifAddfd(req_id)];
    let guard = PollWaitGuard::try_acquire(&wait_keys);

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
                    if entry.addfds.len() >= MAX_PENDING_ADDFDS_PER_NOTIF {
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
                            result: None,
                        };
                        if let Err((_, mut returned)) = entry.addfds.try_push(req) {
                            rejected_fd = returned.detached.take();
                            Err(SyscallError::ENOMEM)
                        } else {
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

    notify_wait_key(WaitKey::SeccompNotifReply(addfd.id));

    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }
        let mut drop_fd: Option<FileDescriptor> = None;
        let done = {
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
                    if let Some(res) = entry.addfds.as_slice()[pos].result {
                        drop_fd = entry
                            .addfds
                            .remove(pos)
                            .and_then(|mut finished| finished.detached.take());
                        Some(res)
                    } else if matches!(entry.state, NotifState::Replied { .. } | NotifState::Closed)
                    {
                        drop_fd = entry
                            .addfds
                            .remove(pos)
                            .and_then(|mut aborted| aborted.detached.take());
                        Some(Err(SyscallError::ENOENT))
                    } else {
                        None
                    }
                } else {
                    Some(Err(SyscallError::ENOENT))
                }
            } else {
                Some(Err(SyscallError::ENOENT))
            }
        };
        drop(drop_fd);

        if let Some(res) = done {
            return res.map(|fd| fd as usize);
        }

        if crate::signal::has_pending_signals(caller_pid) {
            // Cancel if still unconsumed by tracee; otherwise wait for completion result.
            let mut cancelled_fd: Option<FileDescriptor> = None;
            let outcome = {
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
                            && entry.addfds.as_slice()[pos].result.is_none()
                        {
                            cancelled_fd = entry
                                .addfds
                                .remove(pos)
                                .and_then(|mut cancelled| cancelled.detached.take());
                            Some(Err(SyscallError::EINTR))
                        } else if let Some(res) = entry.addfds.as_slice()[pos].result {
                            cancelled_fd = entry
                                .addfds
                                .remove(pos)
                                .and_then(|mut finished| finished.detached.take());
                            Some(res)
                        } else {
                            None
                        }
                    } else {
                        Some(Err(SyscallError::ENOENT))
                    }
                } else {
                    Some(Err(SyscallError::ENOENT))
                }
            };
            drop(cancelled_fd);
            if let Some(res) = outcome {
                return res.map(|fd| fd as usize);
            }
        }

        if let Some(ref g) = guard {
            let _ = g.wait_with_timeout(Some(50_000_000));
        } else {
            crate::scheduler_hook::force_reschedule();
        }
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
        assert!(SeccompAction::Kill.severity() > SeccompAction::Trap.severity());
        assert!(SeccompAction::Trap.severity() > SeccompAction::Errno(1).severity());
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
                    id: 500,
                    tracee_global_pid: 99,
                    data: SeccompData {
                        nr: 39,
                        arch: seccomp::AUDIT_ARCH_X86_64,
                        instruction_pointer: 0x401000,
                        args: [1, 2, 3, 4, 5, 6],
                    },
                    state: NotifState::Init,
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

        // Dropping the last SeccompFilter referencing `lid` triggers POLLHUP.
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
            drop(f);
        }
        let st3 = file.listener.poll_status();
        assert!(st3.hup);

        // Dropping the last SeccompNotifFile closes and unregisters the listener.
        let weak = Arc::downgrade(&file.listener);
        drop(file);
        assert!(!is_listener_live(lid));
        assert!(weak.upgrade().is_none());
    }
}
