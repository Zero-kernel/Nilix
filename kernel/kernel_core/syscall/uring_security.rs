//! Remaining 14 Linux P2 syscalls (alongside `mseal(462)` in `memory.rs`,
//! completing 100% P0 + 100% P1 + 100% P2 -> 322/386):
//! - `io_uring` (3): `io_uring_setup(425)`, `io_uring_enter(426)`, `io_uring_register(427)`
//! - `landlock` (3): `landlock_create_ruleset(444)`, `landlock_add_rule(445)`,
//!   `landlock_restrict_self(446)`
//! - `lsm` (3): `lsm_get_self_attr(459)`, `lsm_set_self_attr(460)`, `lsm_list_modules(461)`
//! - Security / MM / Tracing (5): `memfd_secret(447)`, `map_shadow_stack(453)`,
//!   `userfaultfd(323)`, `perf_event_open(298)`, `bpf(321)`

use super::*;
use core::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};

const CAP_SYS_PTRACE: u32 = 19;
const CAP_NET_ADMIN: u32 = 12;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_SYS_NICE: u32 = 23;
const CAP_PERFMON: u32 = 38;
const CAP_BPF: u32 = 39;

/// Global cap on simultaneous `IORING_SETUP_SQPOLL` rings so SQPOLL kernel
/// threads can never exhaust the fixed 64-slot global kthread registry
/// (`kernel_core::kthread::MAX_KTHREADS`) and starve system workqueues / io-wq.
const IORING_MAX_SQPOLL_RINGS: usize = 8;
static ACTIVE_SQPOLL_RINGS: AtomicUsize = AtomicUsize::new(0);

/// RAII token holding one slot in `ACTIVE_SQPOLL_RINGS` until transferred to
/// `IoUringState` or released on setup failure.
struct SqpollQuotaGuard {
    held: bool,
}

impl SqpollQuotaGuard {
    fn try_acquire() -> Result<Self, SyscallError> {
        ACTIVE_SQPOLL_RINGS
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < IORING_MAX_SQPOLL_RINGS).then_some(cur + 1)
            })
            .map_err(|_| SyscallError::EAGAIN)?;
        Ok(Self { held: true })
    }

    fn into_held(mut self) -> bool {
        let h = self.held;
        self.held = false;
        h
    }
}

impl Drop for SqpollQuotaGuard {
    fn drop(&mut self) {
        if self.held {
            ACTIVE_SQPOLL_RINGS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Hardware PMU overflow arm/disarm hooks registered once at boot by `arch::interrupts`.
#[derive(Clone, Copy)]
pub struct PmuHwCallbacks {
    pub arm:
        fn(hw_config: u64, period: u64, exclude_user: bool, exclude_kernel: bool) -> Option<usize>,
    pub disarm: fn(armed_cpu: usize),
}

static PMU_HW_CALLBACKS: spin::Once<PmuHwCallbacks> = spin::Once::new();

/// Register architectural PMU hardware callbacks from the `arch` crate.
pub fn register_pmu_hw_callbacks(cb: PmuHwCallbacks) {
    PMU_HW_CALLBACKS.call_once(|| cb);
}

const O_CLOEXEC_U32: u32 = 0o200_0000;
const O_NONBLOCK_U32: u32 = 0o4000;

static NEXT_SECURITY_OBJ_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_security_obj_id() -> Result<u64, SyscallError> {
    NEXT_SECURITY_OBJ_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

#[inline]
fn next_bpf_id() -> Result<u32, SyscallError> {
    NEXT_BPF_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

#[inline]
fn copy_struct_in<T: Copy + Default>(user_src: *const u8) -> Result<T, SyscallError> {
    if user_src.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut val = T::default();
    // lint-repr-c-copy: allow (destination is T::default() repr(C) Linux ABI struct)
    let dst = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut val as *mut T).cast::<u8>(),
            core::mem::size_of::<T>(),
        )
    };
    copy_from_user(dst, user_src)?;
    Ok(val)
}

#[inline]
fn copy_struct_out<T: Copy>(user_dst: *mut u8, val: &T) -> Result<(), SyscallError> {
    if user_dst.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // lint-repr-c-copy: allow (repr(C) Linux ABI struct with zeroed fields)
    let src = unsafe {
        core::slice::from_raw_parts((val as *const T).cast::<u8>(), core::mem::size_of::<T>())
    };
    copy_to_user(user_dst, src)
}

fn copy_extensible_struct_in<T: Copy + Default>(
    user_src: *const u8,
    user_size: usize,
    min_size: usize,
) -> Result<T, SyscallError> {
    if user_src.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let known = core::mem::size_of::<T>();
    if user_size < min_size || user_size > 4096 {
        return Err(SyscallError::EINVAL);
    }
    let copy_len = user_size.min(known);
    let mut val = T::default();
    // lint-repr-c-copy: allow (destination is T::default() extensible Linux ABI struct)
    let dst =
        unsafe { core::slice::from_raw_parts_mut((&mut val as *mut T).cast::<u8>(), copy_len) };
    copy_from_user(dst, user_src)?;
    if user_size > known {
        let mut tail = [0u8; 64];
        let mut off = known;
        while off < user_size {
            let chunk = (user_size - off).min(tail.len());
            let ptr = (user_src as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(&mut tail[..chunk], ptr)?;
            if tail[..chunk].iter().any(|&b| b != 0) {
                return Err(SyscallError::E2BIG);
            }
            off += chunk;
        }
    }
    Ok(val)
}

fn install_anon_security_fd<T: crate::process::FileOps + 'static>(
    file: T,
    cloexec: bool,
) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
        .map_err(|_| SyscallError::ENOMEM)?;
    let reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;
    let desc = descriptor.finalize(file);
    match reservation.install(desc) {
        Ok(fd) => Ok(fd as usize),
        Err(desc) => {
            drop(desc);
            Err(SyscallError::EMFILE)
        }
    }
}

fn current_has_root_cap(cap_bit: u32) -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<bool, SyscallError> {
        let proc = process.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        Ok(proc.user_ns.is_root() && creds.has_cap(cap_bit))
    })
    .ok_or(SyscallError::ESRCH)?
}

fn default_anon_stat(ino: u64, mode: u32) -> VfsStat {
    VfsStat {
        dev: 0,
        ino,
        nlink: 1,
        mode,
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
    }
}

// ============================================================================
// 1. io_uring (425, 426, 427)
// ============================================================================

const IORING_OFF_SQ_RING: u64 = 0;
const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
const IORING_OFF_SQES: u64 = 0x1000_0000;

const IORING_SETUP_SQPOLL: u32 = 1 << 1;
const IORING_SETUP_SQ_AFF: u32 = 1 << 2;
const IORING_SETUP_CQSIZE: u32 = 1 << 3;
const IORING_SETUP_CLAMP: u32 = 1 << 4;
const IORING_SETUP_R_DISABLED: u32 = 1 << 6;
const IORING_SETUP_SUBMIT_ALL: u32 = 1 << 7;
const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
const IORING_SETUP_SUPPORTED_FLAGS: u32 = IORING_SETUP_SQPOLL
    | IORING_SETUP_SQ_AFF
    | IORING_SETUP_CQSIZE
    | IORING_SETUP_CLAMP
    | IORING_SETUP_R_DISABLED
    | IORING_SETUP_SUBMIT_ALL
    | IORING_SETUP_COOP_TASKRUN
    | IORING_SETUP_SINGLE_ISSUER
    | IORING_SETUP_DEFER_TASKRUN;

const IORING_SQ_NEED_WAKEUP: u32 = 1 << 0;
const IORING_SQ_CQ_OVERFLOW: u32 = 1 << 1;
const IORING_MAX_CQ_OVERFLOW: usize = 4096;

const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_FEAT_NODROP: u32 = 1 << 1;
const IORING_FEAT_SUBMIT_STABLE: u32 = 1 << 2;
const IORING_FEAT_FAST_POLL: u32 = 1 << 5;
const IORING_FEAT_SQPOLL_NONFIXED: u32 = 1 << 7;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_SQ_WAKEUP: u32 = 1 << 1;
const IORING_ENTER_SQ_WAIT: u32 = 1 << 2;
const IORING_ENTER_EXT_ARG: u32 = 1 << 3;

const IORING_OP_NOP: u8 = 0;
const IORING_OP_READV: u8 = 1;
const IORING_OP_WRITEV: u8 = 2;
const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_WRITE_FIXED: u8 = 5;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_POLL_REMOVE: u8 = 7;
const IORING_OP_SYNC_FILE_RANGE: u8 = 8;
const IORING_OP_SENDMSG: u8 = 9;
const IORING_OP_RECVMSG: u8 = 10;
const IORING_OP_TIMEOUT: u8 = 11;
const IORING_OP_TIMEOUT_REMOVE: u8 = 12;
const IORING_OP_ACCEPT: u8 = 13;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_LINK_TIMEOUT: u8 = 15;
const IORING_OP_CONNECT: u8 = 16;
const IORING_OP_FALLOCATE: u8 = 17;
const IORING_OP_OPENAT: u8 = 18;
const IORING_OP_CLOSE: u8 = 19;
const IORING_OP_FILES_UPDATE: u8 = 20;
const IORING_OP_STATX: u8 = 21;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_OP_FADVISE: u8 = 24;
const IORING_OP_MADVISE: u8 = 25;
const IORING_OP_SEND: u8 = 26;
const IORING_OP_RECV: u8 = 27;
const IORING_OP_OPENAT2: u8 = 28;
const IORING_OP_EPOLL_CTL: u8 = 29;
const IORING_OP_SPLICE: u8 = 30;
const IORING_OP_PROVIDE_BUFFERS: u8 = 31;
const IORING_OP_REMOVE_BUFFERS: u8 = 32;
const IORING_OP_TEE: u8 = 33;
const IORING_OP_SHUTDOWN: u8 = 34;
const IORING_OP_RENAMEAT: u8 = 35;
const IORING_OP_UNLINKAT: u8 = 36;
const IORING_OP_MKDIRAT: u8 = 37;
const IORING_OP_SYMLINKAT: u8 = 38;
const IORING_OP_LINKAT: u8 = 39;
const IORING_OP_MSG_RING: u8 = 40;
const IORING_OP_FSETXATTR: u8 = 41;
const IORING_OP_SETXATTR: u8 = 42;
const IORING_OP_FGETXATTR: u8 = 43;
const IORING_OP_GETXATTR: u8 = 44;
const IORING_OP_SOCKET: u8 = 45;
const IORING_OP_FTRUNCATE: u8 = 55;
const IORING_OP_BIND: u8 = 56;
const IORING_OP_LISTEN: u8 = 57;
const IORING_OP_LAST_KNOWN: usize = 58;

const IORING_MSG_DATA: u64 = 0;
const IORING_MSG_SEND_FD: u64 = 1;
const IORING_MSG_RING_CQE_SKIP: u32 = 1 << 0;
const IORING_MSG_RING_FLAGS_PASS: u32 = 1 << 1;
const IORING_MSG_RING_SUPPORTED_FLAGS: u32 = IORING_MSG_RING_CQE_SKIP | IORING_MSG_RING_FLAGS_PASS;

/// Inline, allocation-free queue of `IORING_OP_MSG_RING` target ring IDs
/// handed back to the outermost `drain_ring_completions` loop so arbitrary
/// cross-ring `MSG_RING` chains drain iteratively in O(1) stack space without
/// relying on fallible workqueue enqueues.
struct MsgRingDrainQueue {
    ids: [u64; 64],
    head: usize,
    len: usize,
    overflow: bool,
}

impl MsgRingDrainQueue {
    const fn new() -> Self {
        Self {
            ids: [0; 64],
            head: 0,
            len: 0,
            overflow: false,
        }
    }

    fn push(&mut self, ring_id: u64) {
        if self.len < self.ids.len() {
            let tail = (self.head + self.len) % self.ids.len();
            self.ids[tail] = ring_id;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    fn pop(&mut self) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        let id = self.ids[self.head];
        self.head = (self.head + 1) % self.ids.len();
        self.len -= 1;
        Some(id)
    }
}

static MSG_RING_PENDING_DRAINS: spin::Mutex<MsgRingDrainQueue> =
    spin::Mutex::new(MsgRingDrainQueue::new());

const IOSQE_FIXED_FILE: u8 = 1 << 0;
const IOSQE_IO_DRAIN: u8 = 1 << 1;
const IOSQE_IO_LINK: u8 = 1 << 2;
const IOSQE_IO_HARDLINK: u8 = 1 << 3;
const IOSQE_ASYNC: u8 = 1 << 4;
const IOSQE_BUFFER_SELECT: u8 = 1 << 5;
const IOSQE_SUPPORTED_FLAGS: u8 = IOSQE_FIXED_FILE
    | IOSQE_IO_DRAIN
    | IOSQE_IO_LINK
    | IOSQE_IO_HARDLINK
    | IOSQE_ASYNC
    | IOSQE_BUFFER_SELECT;

const IORING_CQE_F_BUFFER: u32 = 1 << 0;
const IORING_CQE_F_MORE: u32 = 1 << 1;
const IORING_CQE_BUFFER_SHIFT: u32 = 16;

const IORING_POLL_ADD_MULTI: u32 = 1 << 0;
const IORING_ACCEPT_MULTISHOT: u16 = 1 << 0;
const IORING_RECV_MULTISHOT: u16 = 1 << 1;
const IORING_MULTISHOT_BATCH_LIMIT: usize = 16;
const IORING_ASYNC_CANCEL_ALL: u32 = 1 << 0;
const IORING_ASYNC_CANCEL_FD: u32 = 1 << 1;
const IORING_ASYNC_CANCEL_ANY: u32 = 1 << 2;
const IORING_ASYNC_CANCEL_FD_FIXED: u32 = 1 << 3;
const IORING_ASYNC_CANCEL_SUPPORTED_FLAGS: u32 = IORING_ASYNC_CANCEL_ALL
    | IORING_ASYNC_CANCEL_FD
    | IORING_ASYNC_CANCEL_ANY
    | IORING_ASYNC_CANCEL_FD_FIXED;

const IORING_MAX_ASYNC_REQS: usize = 8192;
const IORING_IOWQ_WORKERS: usize = 4;

const IORING_TIMEOUT_ABS: u32 = 1 << 0;
const IORING_ERR_ETIME: i32 = -62;
const IORING_ERR_ECANCELED: i32 = -125;

const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_UNREGISTER_FILES: u32 = 3;
const IORING_REGISTER_EVENTFD: u32 = 4;
const IORING_UNREGISTER_EVENTFD: u32 = 5;
const IORING_REGISTER_FILES_UPDATE: u32 = 6;
const IORING_REGISTER_EVENTFD_ASYNC: u32 = 7;
const IORING_REGISTER_PROBE: u32 = 8;
const IORING_REGISTER_ENABLE_RINGS: u32 = 12;
const IORING_REGISTER_IOWQ_MAX_WORKERS: u32 = 19;
const IORING_REGISTER_PBUF_RING: u32 = 22;
const IORING_UNREGISTER_PBUF_RING: u32 = 23;

const IORING_MAX_REGISTERED_FILES: usize = 65_536;
const IORING_MAX_REGISTERED_BUFFERS: usize = 16_384;
const IORING_MAX_PROVIDED_BUFFERS: usize = 65_536;
const IORING_MAX_PROVIDED_GROUPS: usize = 64;
const IORING_MAX_PBUF_RINGS: usize = 64;
const IORING_MAX_PBUF_RING_ENTRIES: u32 = 32_768;

/// Linux `<linux/io_uring.h>` `struct io_uring_buf_reg` (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct IoUringBufReg {
    ring_addr: u64,
    ring_entries: u32,
    bgid: u16,
    flags: u16,
    resv: [u64; 3],
}

const _: [(); 40] = [(); core::mem::size_of::<IoUringBufReg>()];
const _: [(); 0] = [(); core::mem::offset_of!(IoUringBufReg, ring_addr)];
const _: [(); 8] = [(); core::mem::offset_of!(IoUringBufReg, ring_entries)];
const _: [(); 12] = [(); core::mem::offset_of!(IoUringBufReg, bgid)];
const _: [(); 14] = [(); core::mem::offset_of!(IoUringBufReg, flags)];
const _: [(); 16] = [(); core::mem::offset_of!(IoUringBufReg, resv)];

/// Linux `<linux/io_uring.h>` `struct io_uring_buf` (16 bytes).
///
/// In the user-mapped `struct io_uring_buf_ring` union, the shared producer
/// `tail: u16` lives at byte offset 14 (overlapping `bufs[0].resv`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct IoUringBufEntry {
    addr: u64,
    len: u32,
    bid: u16,
    resv: u16,
}

const _: [(); 16] = [(); core::mem::size_of::<IoUringBufEntry>()];
const _: [(); 0] = [(); core::mem::offset_of!(IoUringBufEntry, addr)];
const _: [(); 8] = [(); core::mem::offset_of!(IoUringBufEntry, len)];
const _: [(); 12] = [(); core::mem::offset_of!(IoUringBufEntry, bid)];
const _: [(); 14] = [(); core::mem::offset_of!(IoUringBufEntry, resv)];
const IORING_PBUF_RING_TAIL_OFF: usize = 14;

const IO_URING_OP_SUPPORTED: u16 = 1;

#[inline]
const fn sqpoll_op_supported(op: u8) -> bool {
    matches!(
        op,
        IORING_OP_NOP
            | IORING_OP_READV
            | IORING_OP_WRITEV
            | IORING_OP_FSYNC
            | IORING_OP_READ_FIXED
            | IORING_OP_WRITE_FIXED
            | IORING_OP_POLL_ADD
            | IORING_OP_POLL_REMOVE
            | IORING_OP_TIMEOUT
            | IORING_OP_TIMEOUT_REMOVE
            | IORING_OP_ASYNC_CANCEL
            | IORING_OP_LINK_TIMEOUT
            | IORING_OP_CLOSE
            | IORING_OP_FILES_UPDATE
            | IORING_OP_READ
            | IORING_OP_WRITE
            | IORING_OP_FADVISE
            | IORING_OP_PROVIDE_BUFFERS
            | IORING_OP_REMOVE_BUFFERS
            | IORING_OP_MSG_RING
    )
}

#[inline]
const fn io_uring_op_supported_for_ring(op: u8, sqpoll_enabled: bool) -> bool {
    if sqpoll_enabled {
        sqpoll_op_supported(op)
    } else {
        io_uring_op_supported(op)
    }
}

#[inline]
const fn io_uring_op_supported(op: u8) -> bool {
    matches!(
        op,
        IORING_OP_NOP
            | IORING_OP_READV
            | IORING_OP_WRITEV
            | IORING_OP_FSYNC
            | IORING_OP_READ_FIXED
            | IORING_OP_WRITE_FIXED
            | IORING_OP_POLL_ADD
            | IORING_OP_POLL_REMOVE
            | IORING_OP_SYNC_FILE_RANGE
            | IORING_OP_SENDMSG
            | IORING_OP_RECVMSG
            | IORING_OP_TIMEOUT
            | IORING_OP_TIMEOUT_REMOVE
            | IORING_OP_ACCEPT
            | IORING_OP_ASYNC_CANCEL
            | IORING_OP_LINK_TIMEOUT
            | IORING_OP_CONNECT
            | IORING_OP_FALLOCATE
            | IORING_OP_OPENAT
            | IORING_OP_CLOSE
            | IORING_OP_FILES_UPDATE
            | IORING_OP_STATX
            | IORING_OP_READ
            | IORING_OP_WRITE
            | IORING_OP_FADVISE
            | IORING_OP_MADVISE
            | IORING_OP_SEND
            | IORING_OP_RECV
            | IORING_OP_OPENAT2
            | IORING_OP_EPOLL_CTL
            | IORING_OP_SPLICE
            | IORING_OP_PROVIDE_BUFFERS
            | IORING_OP_REMOVE_BUFFERS
            | IORING_OP_TEE
            | IORING_OP_SHUTDOWN
            | IORING_OP_RENAMEAT
            | IORING_OP_UNLINKAT
            | IORING_OP_MKDIRAT
            | IORING_OP_SYMLINKAT
            | IORING_OP_LINKAT
            | IORING_OP_MSG_RING
            | IORING_OP_FSETXATTR
            | IORING_OP_SETXATTR
            | IORING_OP_FGETXATTR
            | IORING_OP_GETXATTR
            | IORING_OP_SOCKET
            | IORING_OP_FTRUNCATE
            | IORING_OP_BIND
            | IORING_OP_LISTEN
    )
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IoSqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub flags: u32,
    pub dropped: u32,
    pub array: u32,
    pub resv1: u32,
    pub user_addr: u64,
}
const _: () = assert!(core::mem::size_of::<IoSqringOffsets>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IoCqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub overflow: u32,
    pub cqes: u32,
    pub flags: u32,
    pub resv1: u32,
    pub user_addr: u64,
}
const _: () = assert!(core::mem::size_of::<IoCqringOffsets>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IoUringParams {
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub flags: u32,
    pub sq_thread_cpu: u32,
    pub sq_thread_idle: u32,
    pub features: u32,
    pub wq_fd: u32,
    pub resv: [u32; 3],
    pub sq_off: IoSqringOffsets,
    pub cq_off: IoCqringOffsets,
}
const _: () = assert!(core::mem::size_of::<IoUringParams>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IoUringSqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub op_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub pad2: u64,
}
const _: () = assert!(core::mem::size_of::<IoUringSqe>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}
const _: () = assert!(core::mem::size_of::<IoUringCqe>() == 16);

// Ring layout inside single shared ring backing (`IORING_FEAT_SINGLE_MMAP`):
//   0x00: sq_head (u32)
//   0x04: sq_tail (u32)
//   0x08: sq_ring_mask (u32)
//   0x0c: sq_ring_entries (u32)
//   0x10: sq_flags (u32)
//   0x14: sq_dropped (u32)
//   0x18: cq_head (u32)
//   0x1c: cq_tail (u32)
//   0x20: cq_ring_mask (u32)
//   0x24: cq_ring_entries (u32)
//   0x28: cq_overflow (u32)
//   0x2c: cq_flags (u32)
//   0x40: cqes[cq_entries] (16 bytes each)
//   array_off (aligned to 64B after cqes): sq_array[sq_entries] (4 bytes each)
const RING_OFF_SQ_HEAD: usize = 0x00;
const RING_OFF_SQ_TAIL: usize = 0x04;
const RING_OFF_SQ_MASK: usize = 0x08;
const RING_OFF_SQ_ENTRIES: usize = 0x0c;
const RING_OFF_SQ_FLAGS: usize = 0x10;
const RING_OFF_SQ_DROPPED: usize = 0x14;
const RING_OFF_CQ_HEAD: usize = 0x18;
const RING_OFF_CQ_TAIL: usize = 0x1c;
const RING_OFF_CQ_MASK: usize = 0x20;
const RING_OFF_CQ_ENTRIES: usize = 0x24;
const RING_OFF_CQ_OVERFLOW: usize = 0x28;
const RING_OFF_CQ_FLAGS: usize = 0x2c;
const RING_OFF_CQES: usize = 0x40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IoUringProvidedBuf {
    addr: u64,
    len: u32,
    bid: u16,
}

/// Origin of a selected provided buffer so rollbacks never rewind `PBUF_RING`
/// `head` onto another consumer's completed slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickedBufOrigin {
    /// Popped from a legacy `IORING_OP_PROVIDE_BUFFERS` group.
    Legacy,
    /// Popped directly from `PBUF_RING` slot `consumed_head` at generation `ring_gen`.
    PbufRingSlot { ring_gen: u64, consumed_head: u16 },
    /// Re-popped from `PBUF_RING.returned` (already past `ring.head`; must never rewind `head`).
    PbufRingReturned { ring_gen: u64 },
}

/// One selected buffer from either a legacy `PROVIDE_BUFFERS` group or a
/// memory-mapped `IORING_REGISTER_PBUF_RING`.
#[derive(Clone)]
struct PickedProvidedBuf {
    buf: IoUringProvidedBuf,
    origin: PickedBufOrigin,
    /// Preserved registrant owner so `restore_front` on SQPOLL/io-wq rollback
    /// restores the original user address-space owner rather than the worker kthread.
    owner: Option<IoUringOwnerCtx>,
}

/// Kernel metadata for a registered user-mapped provided buffer ring (`IORING_REGISTER_PBUF_RING`).
struct IoUringPbufRing {
    ring_gen: u64,
    ring_addr: u64,
    ring_entries: u32,
    mask: u16,
    head: u16,
    owner: Option<IoUringOwnerCtx>,
    /// Number of buffers currently popped from this ring that have not yet been
    /// committed to a CQE or rolled back. `returned` always retains capacity for
    /// at least `returned.len() + inflight_slots` entries so out-of-order rollback
    /// is mathematically guaranteed infallible even under memory pressure.
    inflight_slots: usize,
    /// Rolled-back buffers that could not rewind `head` contiguously due to a
    /// concurrent consumer advancing `head` past them.
    returned: mm::AdmittedDeque<IoUringProvidedBuf>,
}

struct IoUringProvidedGroup {
    owner: Option<IoUringOwnerCtx>,
    bufs: mm::AdmittedDeque<IoUringProvidedBuf>,
}

struct IoUringProvidedBufTable {
    groups: mm::AdmittedMap<u16, IoUringProvidedGroup>,
    pbuf_rings: mm::AdmittedMap<u16, IoUringPbufRing>,
    next_pbuf_gen: u64,
    total_count: usize,
}

impl IoUringProvidedBufTable {
    const fn new() -> Self {
        Self {
            groups: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            pbuf_rings: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            next_pbuf_gen: 1,
            total_count: 0,
        }
    }

    fn parse_buf_reg(raw: &[u8; 40]) -> IoUringBufReg {
        IoUringBufReg {
            ring_addr: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
            ring_entries: u32::from_ne_bytes(raw[8..12].try_into().unwrap()),
            bgid: u16::from_ne_bytes(raw[12..14].try_into().unwrap()),
            flags: u16::from_ne_bytes(raw[14..16].try_into().unwrap()),
            resv: [
                u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
                u64::from_ne_bytes(raw[24..32].try_into().unwrap()),
                u64::from_ne_bytes(raw[32..40].try_into().unwrap()),
            ],
        }
    }

    fn validate_pbuf_reg(reg: &IoUringBufReg) -> Result<usize, SyscallError> {
        if reg.flags != 0 || reg.resv != [0, 0, 0] {
            return Err(SyscallError::EINVAL);
        }
        if reg.ring_entries == 0
            || reg.ring_entries > IORING_MAX_PBUF_RING_ENTRIES
            || !reg.ring_entries.is_power_of_two()
        {
            return Err(SyscallError::EINVAL);
        }
        if reg.ring_addr == 0 || (reg.ring_addr & 0xfff) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let total_bytes = (reg.ring_entries as usize)
            .checked_mul(core::mem::size_of::<IoUringBufEntry>())
            .ok_or(SyscallError::EFAULT)?;
        let _ = (reg.ring_addr as usize)
            .checked_add(total_bytes)
            .ok_or(SyscallError::EFAULT)?;
        Ok(total_bytes)
    }

    fn register_pbuf_ring(
        &mut self,
        reg: &IoUringBufReg,
        owner: Option<IoUringOwnerCtx>,
    ) -> Result<u64, SyscallError> {
        let _ = Self::validate_pbuf_reg(reg)?;
        if self.pbuf_rings.get(&reg.bgid).is_some() || self.groups.get(&reg.bgid).is_some() {
            return Err(SyscallError::EEXIST);
        }
        if self.pbuf_rings.len() >= IORING_MAX_PBUF_RINGS {
            return Err(SyscallError::ENOMEM);
        }
        let gen = self.next_pbuf_gen;
        self.next_pbuf_gen = self.next_pbuf_gen.wrapping_add(1).max(1);
        self.pbuf_rings
            .try_insert(
                reg.bgid,
                IoUringPbufRing {
                    ring_gen: gen,
                    ring_addr: reg.ring_addr,
                    ring_entries: reg.ring_entries,
                    mask: (reg.ring_entries - 1) as u16,
                    head: 0,
                    owner,
                    inflight_slots: 0,
                    returned: mm::AdmittedDeque::new(mm::HeapClass::CoreProcess),
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(gen)
    }

    fn unregister_pbuf_ring(&mut self, reg: &IoUringBufReg) -> Result<(), SyscallError> {
        if reg.ring_addr != 0 || reg.ring_entries != 0 || reg.flags != 0 || reg.resv != [0, 0, 0] {
            return Err(SyscallError::EINVAL);
        }
        self.pbuf_rings
            .remove(&reg.bgid)
            .map(|_| ())
            .ok_or(SyscallError::ENOENT)
    }

    /// Consume one entry from a registered `PBUF_RING` using a caller-supplied
    /// ring-memory reader closure (used in hosted unit tests).
    #[cfg(test)]
    fn pop_pbuf_ring_with<R>(
        &mut self,
        bgid: u16,
        mut read_bytes: R,
    ) -> Result<PickedProvidedBuf, SyscallError>
    where
        R: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
    {
        let ring = self
            .pbuf_rings
            .get_mut(&bgid)
            .ok_or(SyscallError::ENOBUFS)?;
        if let Some(buf) = ring.returned.pop_front_retaining_capacity() {
            ring.inflight_slots = ring.inflight_slots.saturating_add(1);
            return Ok(PickedProvidedBuf {
                buf,
                origin: PickedBufOrigin::PbufRingReturned {
                    ring_gen: ring.ring_gen,
                },
                owner: ring.owner.clone(),
            });
        }
        let mut tail_raw = [0u8; 2];
        let tail_addr = (ring.ring_addr as usize)
            .checked_add(IORING_PBUF_RING_TAIL_OFF)
            .ok_or(SyscallError::EFAULT)?;
        read_bytes(tail_addr, &mut tail_raw)?;
        let tail = u16::from_ne_bytes(tail_raw);
        if ring.head == tail {
            return Err(SyscallError::ENOBUFS);
        }
        let slot_idx = usize::from(ring.head & ring.mask);
        let entry_addr = (ring.ring_addr as usize)
            .checked_add(slot_idx * core::mem::size_of::<IoUringBufEntry>())
            .ok_or(SyscallError::EFAULT)?;
        let mut entry_raw = [0u8; 16];
        read_bytes(entry_addr, &mut entry_raw)?;
        let addr = u64::from_ne_bytes(entry_raw[0..8].try_into().unwrap());
        let len = u32::from_ne_bytes(entry_raw[8..12].try_into().unwrap());
        let bid = u16::from_ne_bytes(entry_raw[12..14].try_into().unwrap());
        if (len as usize) > MAX_RW_SIZE {
            return Err(SyscallError::EFAULT);
        }
        if len > 0 {
            if addr == 0 || addr.checked_add(u64::from(len)).is_none() {
                return Err(SyscallError::EFAULT);
            }
        }
        let next_inflight = ring
            .inflight_slots
            .checked_add(1)
            .ok_or(SyscallError::ENOMEM)?;
        ring.returned
            .try_reserve(next_inflight)
            .map_err(|_| SyscallError::ENOMEM)?;
        let old_head = ring.head;
        ring.head = old_head.wrapping_add(1);
        ring.inflight_slots = next_inflight;
        Ok(PickedProvidedBuf {
            buf: IoUringProvidedBuf { addr, len, bid },
            origin: PickedBufOrigin::PbufRingSlot {
                ring_gen: ring.ring_gen,
                consumed_head: old_head,
            },
            owner: ring.owner.clone(),
        })
    }

    fn restore_picked(&mut self, bgid: u16, picked: PickedProvidedBuf) {
        match picked.origin {
            PickedBufOrigin::PbufRingSlot {
                ring_gen,
                consumed_head,
            } => {
                if let Some(ring) = self.pbuf_rings.get_mut(&bgid) {
                    if ring.ring_gen == ring_gen {
                        ring.inflight_slots = ring.inflight_slots.saturating_sub(1);
                        if ring.head == consumed_head.wrapping_add(1) && ring.returned.is_empty() {
                            ring.head = consumed_head;
                        } else if let Err(buf) = ring.returned.push_front_reserved(picked.buf) {
                            let _ = ring.returned.try_push_front(buf);
                        }
                    }
                }
            }
            PickedBufOrigin::PbufRingReturned { ring_gen } => {
                if let Some(ring) = self.pbuf_rings.get_mut(&bgid) {
                    if ring.ring_gen == ring_gen {
                        ring.inflight_slots = ring.inflight_slots.saturating_sub(1);
                        if let Err(buf) = ring.returned.push_front_reserved(picked.buf) {
                            let _ = ring.returned.try_push_front(buf);
                        }
                    }
                }
            }
            PickedBufOrigin::Legacy => {
                self.restore_front(bgid, picked.buf, picked.owner);
            }
        }
    }

    fn commit_picked(&mut self, bgid: u16, picked: &PickedProvidedBuf) {
        match picked.origin {
            PickedBufOrigin::PbufRingSlot { ring_gen, .. }
            | PickedBufOrigin::PbufRingReturned { ring_gen } => {
                if let Some(ring) = self.pbuf_rings.get_mut(&bgid) {
                    if ring.ring_gen == ring_gen {
                        ring.inflight_slots = ring.inflight_slots.saturating_sub(1);
                    }
                }
            }
            PickedBufOrigin::Legacy => {}
        }
    }

    fn provide(
        &mut self,
        bgid: u16,
        base_addr: u64,
        buf_len: u32,
        nr: usize,
        start_bid: u16,
        owner: Option<IoUringOwnerCtx>,
    ) -> Result<(), SyscallError> {
        if self.pbuf_rings.get(&bgid).is_some() {
            return Err(SyscallError::EEXIST);
        }
        if nr == 0 || nr > IORING_MAX_PROVIDED_BUFFERS {
            return Err(SyscallError::EINVAL);
        }
        if self.total_count.saturating_add(nr) > IORING_MAX_PROVIDED_BUFFERS {
            return Err(SyscallError::ENOMEM);
        }
        // Validate the entire address range up front so `provide` is all-or-nothing.
        let total_span = (nr as u64)
            .checked_mul(u64::from(buf_len))
            .ok_or(SyscallError::EFAULT)?;
        let _ = base_addr
            .checked_add(total_span)
            .ok_or(SyscallError::EFAULT)?;

        let inserted_new = if let Some(existing) = self.groups.get(&bgid) {
            if let (Some(existing_owner), Some(new_owner)) =
                (existing.owner.as_ref(), owner.as_ref())
            {
                if !existing_owner.same_mm(new_owner) {
                    return Err(SyscallError::EACCES);
                }
            }
            false
        } else {
            if self.groups.len() >= IORING_MAX_PROVIDED_GROUPS {
                return Err(SyscallError::ENOMEM);
            }
            self.groups
                .try_insert(
                    bgid,
                    IoUringProvidedGroup {
                        owner,
                        bufs: mm::AdmittedDeque::new(mm::HeapClass::CoreProcess),
                    },
                )
                .map_err(|_| SyscallError::ENOMEM)?;
            true
        };
        let reserve_res = self
            .groups
            .get_mut(&bgid)
            .ok_or(SyscallError::ENOMEM)
            .and_then(|grp| grp.bufs.try_reserve(nr).map_err(|_| SyscallError::ENOMEM));
        if let Err(err) = reserve_res {
            if inserted_new {
                let _ = self.groups.remove(&bgid);
            }
            return Err(err);
        }
        let grp = self.groups.get_mut(&bgid).ok_or(SyscallError::ENOMEM)?;
        for i in 0..nr {
            let addr = base_addr + (i as u64) * u64::from(buf_len);
            grp.bufs
                .push_back_reserved(IoUringProvidedBuf {
                    addr,
                    len: buf_len,
                    bid: start_bid.wrapping_add(i as u16),
                })
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        self.total_count += nr;
        Ok(())
    }

    fn pop(
        &mut self,
        bgid: u16,
        caller_owner: Option<&IoUringOwnerCtx>,
    ) -> Result<(IoUringProvidedBuf, Option<IoUringOwnerCtx>), SyscallError> {
        let (buf, owner, remove_empty) = {
            let grp = self.groups.get_mut(&bgid).ok_or(SyscallError::ENOBUFS)?;
            if let Some(ref grp_owner) = grp.owner {
                match caller_owner {
                    Some(c) if grp_owner.same_mm(c) => {}
                    _ => return Err(SyscallError::EACCES),
                }
            }
            let buf = grp
                .bufs
                .pop_front_retaining_capacity()
                .ok_or(SyscallError::ENOBUFS)?;
            (buf, grp.owner.clone(), grp.bufs.is_empty())
        };
        self.total_count = self.total_count.saturating_sub(1);
        if remove_empty {
            let _ = self.groups.remove(&bgid);
        }
        Ok((buf, owner))
    }

    fn restore_front(
        &mut self,
        bgid: u16,
        buf: IoUringProvidedBuf,
        owner: Option<IoUringOwnerCtx>,
    ) {
        if self.total_count >= IORING_MAX_PROVIDED_BUFFERS {
            return;
        }
        if let Some(existing) = self.groups.get(&bgid) {
            // Never mix a restored buffer into a newly re-registered group belonging
            // to a different address space / exec generation.
            if let (Some(existing_owner), Some(buf_owner)) = (&existing.owner, &owner) {
                if !existing_owner.same_mm(buf_owner) {
                    return;
                }
            }
        } else {
            if self.groups.len() >= IORING_MAX_PROVIDED_GROUPS {
                return;
            }
            if self
                .groups
                .try_insert(
                    bgid,
                    IoUringProvidedGroup {
                        owner,
                        bufs: mm::AdmittedDeque::new(mm::HeapClass::CoreProcess),
                    },
                )
                .is_err()
            {
                return;
            }
        }
        if let Some(grp) = self.groups.get_mut(&bgid) {
            match grp.bufs.push_front_reserved(buf) {
                Ok(()) => self.total_count += 1,
                Err(b) => {
                    if grp.bufs.try_push_front(b).is_ok() {
                        self.total_count += 1;
                    } else if grp.bufs.is_empty() {
                        let _ = self.groups.remove(&bgid);
                    }
                }
            }
        }
    }

    fn remove(&mut self, bgid: u16, max_nr: usize) -> Result<usize, SyscallError> {
        if max_nr == 0 || self.pbuf_rings.get(&bgid).is_some() {
            return Err(SyscallError::EINVAL);
        }
        let mut removed = 0usize;
        let remove_empty = {
            let grp = self.groups.get_mut(&bgid).ok_or(SyscallError::ENOENT)?;
            while removed < max_nr {
                if grp.bufs.pop_front_retaining_capacity().is_some() {
                    removed += 1;
                } else {
                    break;
                }
            }
            grp.bufs.is_empty()
        };
        self.total_count = self.total_count.saturating_sub(removed);
        if remove_empty {
            let _ = self.groups.remove(&bgid);
        }
        if removed == 0 {
            Err(SyscallError::ENOENT)
        } else {
            Ok(removed)
        }
    }

    fn purge_owner_mm(&mut self, pid: crate::process::ProcessId, old_mm_ptr: usize) {
        let mut drop_pbufs: mm::AdmittedVec<u16> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        for (&bgid, ring) in self.pbuf_rings.iter() {
            if ring
                .owner
                .as_ref()
                .is_some_and(|o| o.pid == pid || (old_mm_ptr != 0 && o.mm_ptr == old_mm_ptr))
            {
                let _ = drop_pbufs.try_push(bgid);
            }
        }
        for &bgid in drop_pbufs.as_slice() {
            let _ = self.pbuf_rings.remove(&bgid);
        }
        let mut drop_groups: mm::AdmittedVec<u16> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        for (&bgid, grp) in self.groups.iter() {
            if grp
                .owner
                .as_ref()
                .is_some_and(|o| o.pid == pid || (old_mm_ptr != 0 && o.mm_ptr == old_mm_ptr))
            {
                let _ = drop_groups.try_push(bgid);
            }
        }
        for &bgid in drop_groups.as_slice() {
            if let Some(grp) = self.groups.remove(&bgid) {
                self.total_count = self.total_count.saturating_sub(grp.bufs.len());
            }
        }
    }
}

/// Pop one buffer from either a registered `IORING_REGISTER_PBUF_RING` or a legacy
/// `IORING_OP_PROVIDE_BUFFERS` group without ever holding `state.provided_buffers`
/// across user-memory reads.
///
/// Enforces that the registrant's address space (`ring.owner` / group owner)
/// matches the SQE submitter/execution owner (`caller_owner`) and is still at
/// the same `mm_exec_gen`, eliminating cross-process descriptor/payload mismatch.
fn pop_provided_or_pbuf_ring(
    state: &IoUringState,
    bgid: u16,
    caller_owner: Option<&IoUringOwnerCtx>,
) -> Result<PickedProvidedBuf, SyscallError> {
    const MAX_PBUF_CAS_RETRIES: usize = 16;
    for _ in 0..MAX_PBUF_CAS_RETRIES {
        enum Snapshot {
            Legacy(IoUringProvidedBuf, Option<IoUringOwnerCtx>),
            PbufReturned(PickedProvidedBuf, Option<IoUringOwnerCtx>),
            PbufRead {
                ring_gen: u64,
                ring_addr: u64,
                mask: u16,
                head: u16,
                owner: Option<IoUringOwnerCtx>,
            },
        }
        let snap = {
            let mut tbl = state.provided_buffers.lock();
            if let Some(ring) = tbl.pbuf_rings.get_mut(&bgid) {
                if let Some(ref ring_owner) = ring.owner {
                    match caller_owner {
                        Some(c) if ring_owner.same_mm(c) => {}
                        _ => return Err(SyscallError::EACCES),
                    }
                }
                if let Some(buf) = ring.returned.pop_front_retaining_capacity() {
                    ring.inflight_slots = ring.inflight_slots.saturating_add(1);
                    Snapshot::PbufReturned(
                        PickedProvidedBuf {
                            buf,
                            origin: PickedBufOrigin::PbufRingReturned {
                                ring_gen: ring.ring_gen,
                            },
                            owner: ring.owner.clone(),
                        },
                        ring.owner.clone(),
                    )
                } else {
                    Snapshot::PbufRead {
                        ring_gen: ring.ring_gen,
                        ring_addr: ring.ring_addr,
                        mask: ring.mask,
                        head: ring.head,
                        owner: ring.owner.clone(),
                    }
                }
            } else {
                let (buf, owner) = tbl.pop(bgid, caller_owner)?;
                Snapshot::Legacy(buf, owner)
            }
        };
        match snap {
            Snapshot::Legacy(buf, owner) => {
                if let Some(ref ctx) = owner {
                    if ctx.verify_live().is_err() {
                        restore_provided_or_pbuf_ring(
                            state,
                            bgid,
                            PickedProvidedBuf {
                                buf,
                                origin: PickedBufOrigin::Legacy,
                                owner,
                            },
                        );
                        return Err(SyscallError::ESRCH);
                    }
                }
                return Ok(PickedProvidedBuf {
                    buf,
                    origin: PickedBufOrigin::Legacy,
                    owner,
                });
            }
            Snapshot::PbufReturned(picked, owner) => {
                if let Some(ref ctx) = owner {
                    if ctx.verify_live().is_err() {
                        restore_provided_or_pbuf_ring(state, bgid, picked);
                        return Err(SyscallError::ESRCH);
                    }
                }
                return Ok(picked);
            }
            Snapshot::PbufRead {
                ring_gen,
                ring_addr,
                mask,
                head,
                owner,
            } => {
                let read_user = |addr: usize, out: &mut [u8]| -> Result<(), SyscallError> {
                    if let Some(ctx) = owner.as_ref() {
                        ctx.copy_from_user_bytes(addr, out)
                    } else {
                        copy_from_user(out, addr as *const u8)
                    }
                };
                let tail_addr = (ring_addr as usize)
                    .checked_add(IORING_PBUF_RING_TAIL_OFF)
                    .ok_or(SyscallError::EFAULT)?;
                let mut tail_raw = [0u8; 2];
                read_user(tail_addr, &mut tail_raw)?;
                let tail = u16::from_ne_bytes(tail_raw);
                if head == tail {
                    return Err(SyscallError::ENOBUFS);
                }
                let slot_idx = usize::from(head & mask);
                let entry_addr = (ring_addr as usize)
                    .checked_add(slot_idx * core::mem::size_of::<IoUringBufEntry>())
                    .ok_or(SyscallError::EFAULT)?;
                let mut entry_raw = [0u8; 16];
                read_user(entry_addr, &mut entry_raw)?;
                let addr = u64::from_ne_bytes(entry_raw[0..8].try_into().unwrap());
                let len = u32::from_ne_bytes(entry_raw[8..12].try_into().unwrap());
                let bid = u16::from_ne_bytes(entry_raw[12..14].try_into().unwrap());
                if (len as usize) > MAX_RW_SIZE {
                    return Err(SyscallError::EFAULT);
                }
                if len > 0 {
                    if addr == 0 || addr.checked_add(u64::from(len)).is_none() {
                        return Err(SyscallError::EFAULT);
                    }
                }
                let mut tbl = state.provided_buffers.lock();
                let Some(ring) = tbl.pbuf_rings.get_mut(&bgid) else {
                    return Err(SyscallError::ENOBUFS);
                };
                if ring.ring_gen != ring_gen {
                    return Err(SyscallError::ENOBUFS);
                }
                if ring.head == head {
                    let next_inflight = ring
                        .inflight_slots
                        .checked_add(1)
                        .ok_or(SyscallError::ENOMEM)?;
                    ring.returned
                        .try_reserve(next_inflight)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    ring.head = head.wrapping_add(1);
                    ring.inflight_slots = next_inflight;
                    return Ok(PickedProvidedBuf {
                        buf: IoUringProvidedBuf { addr, len, bid },
                        origin: PickedBufOrigin::PbufRingSlot {
                            ring_gen,
                            consumed_head: head,
                        },
                        owner,
                    });
                }
            }
        }
    }
    Err(SyscallError::EAGAIN)
}

#[inline]
fn restore_provided_or_pbuf_ring(state: &IoUringState, bgid: u16, picked: PickedProvidedBuf) {
    state.provided_buffers.lock().restore_picked(bgid, picked);
}

#[inline]
fn commit_provided_or_pbuf_ring(state: &IoUringState, bgid: u16, picked: &PickedProvidedBuf) {
    state.provided_buffers.lock().commit_picked(bgid, picked);
}

/// Owning process snapshot used by background `io-wq` and `SQPOLL` kthreads to
/// resolve file descriptors and copy user buffers safely across address spaces
/// without creating a strong `ProcessArc` reference cycle.
#[derive(Clone)]
struct IoUringOwnerCtx {
    pid: crate::process::ProcessId,
    proc_weak: crate::process::ProcessWeak,
    mm_ptr: usize,
    root_phys: u64,
    mm_exec_gen: u64,
    user_ns: Arc<crate::user_namespace::UserNamespace>,
}

impl IoUringOwnerCtx {
    fn capture_current() -> Option<Self> {
        let pid = current_pid()?;
        let proc_arc = get_process(pid)?;
        let proc = proc_arc.lock();
        let mm_exec_gen = proc.mm.lock().mm_exec_gen;
        Some(Self {
            pid,
            proc_weak: Arc::downgrade(&proc_arc),
            mm_ptr: Arc::as_ptr(&proc.mm) as usize,
            root_phys: proc.memory_space as u64,
            mm_exec_gen,
            user_ns: Arc::clone(&proc.user_ns),
        })
    }

    #[inline]
    fn same_mm(&self, other: &Self) -> bool {
        self.mm_ptr == other.mm_ptr
            && self.root_phys == other.root_phys
            && self.mm_exec_gen == other.mm_exec_gen
    }

    #[inline]
    fn matches_proc(&self, proc: &crate::process::Process) -> bool {
        Arc::as_ptr(&proc.mm) as usize == self.mm_ptr
            && proc.memory_space as u64 == self.root_phys
            && proc.mm.lock().mm_exec_gen == self.mm_exec_gen
    }

    fn verify_live(&self) -> Result<crate::process::ProcessArc, SyscallError> {
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        {
            let proc = proc_arc.lock();
            if !self.matches_proc(&proc) {
                return Err(SyscallError::ESRCH);
            }
        }
        Ok(proc_arc)
    }

    fn copy_from_user_bytes(&self, remote_addr: usize, out: &mut [u8]) -> Result<(), SyscallError> {
        if out.is_empty() {
            return Ok(());
        }
        if remote_addr == 0 {
            return Err(SyscallError::EFAULT);
        }
        if current_pid() == Some(self.pid) {
            let _ = self.verify_live()?;
            return copy_from_user(out, remote_addr as *const u8);
        }
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        super::ptrace::copy_from_process_vm(
            &proc_arc,
            self.mm_ptr,
            self.root_phys,
            Some(self.mm_exec_gen),
            &self.user_ns,
            remote_addr,
            out,
        )
    }

    fn copy_to_user_bytes(&self, remote_addr: usize, src: &[u8]) -> Result<(), SyscallError> {
        if src.is_empty() {
            return Ok(());
        }
        if remote_addr == 0 {
            return Err(SyscallError::EFAULT);
        }
        if current_pid() == Some(self.pid) {
            let _ = self.verify_live()?;
            return copy_to_user(remote_addr as *mut u8, src);
        }
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        let caller_pid = current_pid().unwrap_or(self.pid);
        super::ptrace::copy_to_process_vm(
            &proc_arc,
            self.mm_ptr,
            self.root_phys,
            Some(self.mm_exec_gen),
            caller_pid,
            &self.user_ns,
            remote_addr,
            src,
        )
    }

    /// Copy a NUL-terminated C string from the owning process's user address space
    /// into `out`, capping each read at page boundaries so strings near the end of
    /// a mapped page never fault on an unmapped following page.
    ///
    /// Returns `Ok(Some(len))` for the byte length excluding NUL, or `Ok(None)` if
    /// no NUL terminator appears within `out.len()` bytes.
    fn copy_cstr_from_user(
        &self,
        remote_addr: usize,
        out: &mut [u8],
    ) -> Result<Option<usize>, SyscallError> {
        if remote_addr == 0 {
            return Err(SyscallError::EFAULT);
        }
        let mut pos = 0usize;
        while pos < out.len() {
            let cur = remote_addr.checked_add(pos).ok_or(SyscallError::EFAULT)?;
            let page_rem = 0x1000 - (cur & 0xfff);
            let chunk = page_rem.min(out.len() - pos);
            self.copy_from_user_bytes(cur, &mut out[pos..pos + chunk])?;
            if let Some(rel_nul) = out[pos..pos + chunk].iter().position(|&b| b == 0) {
                return Ok(Some(pos + rel_nul));
            }
            pos += chunk;
        }
        Ok(None)
    }

    fn clone_fd(&self, fd: i32) -> Result<FileDescriptor, SyscallError> {
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        if !self.matches_proc(&proc) {
            return Err(SyscallError::ESRCH);
        }
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)
    }

    fn resolve_io_uring_state(&self, fd: i32) -> Result<Arc<IoUringState>, SyscallError> {
        if fd < 0 {
            return Err(SyscallError::EBADF);
        }
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        if !self.matches_proc(&proc) {
            return Err(SyscallError::ESRCH);
        }
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let uring = fd_obj
            .as_any()
            .downcast_ref::<IoUringFile>()
            .ok_or(SyscallError::EOPNOTSUPP)?;
        Ok(Arc::clone(&uring.state))
    }

    fn close_fd(&self, fd: i32) -> Result<(), SyscallError> {
        let proc_arc = self.verify_live()?;
        sys_close(fd, Some(&proc_arc)).map(|_| ())
    }

    /// Atomically remove `fd` under the shared `files` table lock ONLY if slot `fd`
    /// still holds the exact accepted capability `expected_cap_id` (preventing
    /// ring teardown from closing an unrelated file installed via `dup2`, even by
    /// a `CLONE_FILES` sibling).
    fn close_fd_if_cap_matches(&self, fd: i32, expected_cap_id: cap::CapId) {
        if let Some(proc_arc) = self.proc_weak.upgrade() {
            let removed = proc_arc
                .lock()
                .remove_fd_if_cap_matches(fd, expected_cap_id);
            // Drop strictly outside `proc_arc.lock()` to preserve lock ordering.
            drop(removed);
        }
    }

    fn classify_fd_with_cap(
        &self,
        fd: i32,
        fixed_desc: Option<FileDescriptor>,
    ) -> Result<(super::poll::FdKind, FileDescriptor, Option<cap::CapEntry>), SyscallError> {
        let proc_arc = self.proc_weak.upgrade().ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        if !self.matches_proc(&proc) {
            return Err(SyscallError::ESRCH);
        }
        let desc = match fixed_desc {
            Some(d) => d,
            None => proc
                .get_fd(fd)
                .ok_or(SyscallError::EBADF)?
                .try_clone_box()
                .map_err(|_| SyscallError::ENOMEM)?,
        };
        let kind = super::poll::poll_classify_ops(&proc, &*desc);
        if matches!(kind, super::poll::FdKind::Nval | super::poll::FdKind::Skip) {
            return Err(SyscallError::EBADF);
        }
        let cap_entry = desc
            .cap_id()
            .and_then(|cid| proc.capability_lookup(cid).ok());
        Ok((kind, desc, cap_entry))
    }

    fn classify_fd(
        &self,
        fd: i32,
        fixed_desc: Option<FileDescriptor>,
    ) -> Result<(super::poll::FdKind, FileDescriptor), SyscallError> {
        let (kind, desc, _) = self.classify_fd_with_cap(fd, fixed_desc)?;
        Ok((kind, desc))
    }
}

/// Shared wake/shutdown control block for a ring's `SQPOLL` kernel thread.
/// Held by both `IoUringState` and the `SQPOLL` kthread so the thread can sleep
/// on `waitq` without holding a strong `Arc<IoUringState>`.
struct SqpollControl {
    waitq: net::WaitQueue,
    closing: AtomicBool,
    ring_id: u64,
    idle_ms: u32,
}

/// Retained 1-slot CQE for a completed multishot shot whose CQ publication hit
/// a concurrently full CQ ring. For `MultishotAccept`, also records the exact
/// `CapId` minted for the accepted fd so teardown never closes a `dup2` replacement.
#[derive(Debug, Clone, Copy)]
struct PendingMultishotCqe {
    res: i32,
    flags: u32,
    accept_cap_id: Option<cap::CapId>,
}

enum AsyncReqKind {
    Poll {
        fd: i32,
        fixed: bool,
        watch_mask: i16,
        multishot: bool,
        /// Per-poll notification flag set only when this poll's own `wait_key`
        /// notifies, preventing unrelated descriptors from triggering spurious
        /// `IORING_CQE_F_MORE` shots.
        notify_pending: bool,
        kind: Arc<super::poll::FdKind>,
        /// Pins the open file description for the duration of the armed poll.
        file: Option<FileDescriptor>,
        wait_key: Option<crate::wait_key::WaitKey>,
    },
    MultishotAccept {
        fd: i32,
        accept_flags: i32,
        notify_pending: bool,
        shot_in_progress: bool,
        cancel_pending: bool,
        pending_cqe: Option<PendingMultishotCqe>,
        cap_entry: Option<cap::CapEntry>,
        kind: Arc<super::poll::FdKind>,
        file: Option<Arc<FileDescriptor>>,
        wait_key: Option<crate::wait_key::WaitKey>,
        owner: IoUringOwnerCtx,
    },
    MultishotRecv {
        fd: i32,
        recv_flags: i32,
        bgid: u16,
        is_stream: bool,
        notify_pending: bool,
        shot_in_progress: bool,
        cancel_pending: bool,
        pending_cqe: Option<PendingMultishotCqe>,
        cap_entry: Option<cap::CapEntry>,
        kind: Arc<super::poll::FdKind>,
        file: Option<Arc<FileDescriptor>>,
        wait_key: Option<crate::wait_key::WaitKey>,
        owner: IoUringOwnerCtx,
    },
    Timeout {
        deadline_ns: u64,
        start_cq_seq: u64,
        target_events: u32,
        /// When `Some(req_id)`, this entry is an `IORING_OP_LINK_TIMEOUT`
        /// guarding the async request identified by `req_id`.
        linked_target_id: Option<u64>,
        /// Generation bumped each time a delayed timer callback starts running,
        /// synchronizing `work_id` publication with callback startup.
        timer_gen: u32,
        // After expiration, the in-flight attempt owns both completions.
        claimed_by_worker: bool,
    },
    IoWq {
        fd: i32,
        fixed: bool,
        opcode: u8,
        /// Set to `true` once a worker commits to executing this request so
        /// late cancellations return `-EALREADY` instead of discarding results.
        running: bool,
        wait_key: Option<crate::wait_key::WaitKey>,
        notify_pending: bool,
        waiting: bool,
        cancel_if_blocked: bool,
        timer_expired: bool,
        // An already elapsed LINK_TIMEOUT has no entry of its own.
        immediate_timeout: Option<u64>,
        // The worker temporarily removes its job from the global table.
        // Keep the exec identity visible to cancellation during that gap.
        submitter: Option<(crate::process::ProcessId, usize, u64)>,
    },
}

/// Snapshotted submission inputs for deferred `EPOLL_CTL`, `BIND`, and `*XATTR`
/// SQEs so `IORING_FEAT_SUBMIT_STABLE` holds if userspace reuses or unmaps the
/// submission buffers after `io_uring_enter` returns.
struct DeferredXattrMeta {
    name: Result<mm::AdmittedVec<u8>, SyscallError>,
    path: Option<Result<mm::AdmittedVec<u8>, SyscallError>>,
    value: Option<Result<mm::AdmittedVec<u8>, SyscallError>>,
}

enum DeferredSubmitMeta {
    EpollEvent(Result<(u32, u64), SyscallError>),
    BindAddr {
        bytes: mm::AdmittedVec<u8>,
        err: Option<SyscallError>,
    },
    Xattr(Arc<DeferredXattrMeta>),
}

/// Linked SQE successors deferred until their asynchronous predecessor completes.
struct DeferredLinkChain {
    sqes: mm::AdmittedVec<IoUringSqe>,
    /// Pre-imported `(base, len)` iovecs parallel to `sqes` so deferred
    /// `READV`/`WRITEV` requests honor `IORING_FEAT_SUBMIT_STABLE`.
    iovecs: mm::AdmittedVec<Option<mm::AdmittedVec<(usize, usize)>>>,
    /// Pre-snapshotted submission metadata parallel to `sqes` so deferred
    /// `EPOLL_CTL`, `BIND`, and `*XATTR` honor `IORING_FEAT_SUBMIT_STABLE`.
    meta: mm::AdmittedVec<Option<DeferredSubmitMeta>>,
    hardlink: bool,
    owner: Option<IoUringOwnerCtx>,
}

struct AsyncReqEntry {
    req_id: u64,
    user_data: u64,
    kind: AsyncReqKind,
    linked_timeout_id: Option<u64>,
    work_id: Option<crate::workqueue::WorkId>,
    deferred_chain: Option<DeferredLinkChain>,
}

impl core::fmt::Debug for AsyncReqEntry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AsyncReqEntry")
            .field("req_id", &self.req_id)
            .field("user_data", &self.user_data)
            .finish()
    }
}

struct IoWqJob {
    ring_id: u64,
    sqe: IoUringSqe,
    file: Option<FileDescriptor>,
    picked_buf: Option<(u16, PickedProvidedBuf)>,
    /// Snapshotted `(base, len)` iovecs imported at submission time to satisfy
    /// `IORING_FEAT_SUBMIT_STABLE` for queued `READV` / `WRITEV` requests.
    iovecs: Option<mm::AdmittedVec<(usize, usize)>>,
    owner: Option<IoUringOwnerCtx>,
    slot_acquired: bool,
    subscription: Option<IoWqSubscription>,
}

static NEXT_ASYNC_REQ_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_async_req_id() -> Result<u64, SyscallError> {
    NEXT_ASYNC_REQ_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)
}

/// Shared global `io-wq` workqueue for blocking async I/O (lazily started on
/// first async `io_uring` request; falls back to `system_unbound_wq` if
/// `MAX_KTHREADS` is full).
static IO_URING_WQ: spin::Once<Option<Arc<crate::workqueue::Workqueue>>> = spin::Once::new();

/// Dedicated lightweight control workqueue for non-blocking `io_uring` timers
/// and poll readiness rechecks so they remain runnable even when all `io-wq`
/// workers are blocked in pipe/file I/O.
static IO_URING_CTRL_WQ: spin::Once<Option<Arc<crate::workqueue::Workqueue>>> = spin::Once::new();

/// Registry mapping live `IoUringState::id -> Weak<IoUringState>` (strict leaf lock).
static IO_URING_RINGS: spin::Mutex<mm::AdmittedMap<u64, alloc::sync::Weak<IoUringState>>> =
    spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::CoreProcess));

/// Event-driven poll subscriber index mapping watched `WaitKey -> [(ring_id, refcount)]`
/// (strict leaf lock; reference count keeps concurrent registration/completion race-free).
static IO_URING_POLL_SUBS: spin::Mutex<
    mm::AdmittedMap<crate::wait_key::WaitKey, mm::AdmittedVec<(u64, u32)>>,
> = spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::CoreProcess));

/// Pending `io-wq` async I/O jobs keyed by `req_id` (strict leaf lock).
static IO_URING_WQ_JOBS: spin::Mutex<mm::AdmittedMap<u64, IoWqJob>> =
    spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::CoreProcess));

/// Pending delayed timeout callbacks keyed by `req_id -> ring_id` (strict leaf lock).
static IO_URING_TIMEOUT_JOBS: spin::Mutex<mm::AdmittedMap<u64, u64>> =
    spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::CoreProcess));

/// Hand-off table passing `Arc<SqpollControl>` to newly spawned `SQPOLL` kthreads.
static SQPOLL_ARGS: spin::Mutex<mm::AdmittedMap<u64, Arc<SqpollControl>>> =
    spin::Mutex::new(mm::AdmittedMap::new(mm::HeapClass::CoreProcess));

/// Serializes ring-to-ring `IORING_OP_POLL_ADD` cycle detection and edge
/// publication so concurrent submissions on two rings cannot form a mutual
/// reference cycle.
static IO_URING_RING_POLL_LOCK: spin::Mutex<()> = spin::Mutex::new(());

fn io_uring_wq() -> Option<&'static Arc<crate::workqueue::Workqueue>> {
    crate::wait_key::register_io_uring_wait_key_hook(io_uring_on_wait_key_notify);
    // Blocking `io-wq` I/O NEVER falls back to `system_unbound_wq` so blocking
    // reads can never starve `io_uring_ctrl_wq` timers or readiness rechecks.
    let slot = IO_URING_WQ.call_once(|| {
        let cfg = crate::workqueue::WorkqueueConfig::unbound("io-wq", IORING_IOWQ_WORKERS);
        match crate::workqueue::Workqueue::try_new(cfg) {
            Ok(wq) => {
                #[cfg(not(feature = "host_harness"))]
                {
                    if !matches!(wq.start_workers(), Ok(n) if n > 0) {
                        return None;
                    }
                }
                Some(wq)
            }
            Err(_) => None,
        }
    });
    slot.as_ref()
}

fn io_uring_ctrl_wq() -> Option<&'static Arc<crate::workqueue::Workqueue>> {
    crate::wait_key::register_io_uring_wait_key_hook(io_uring_on_wait_key_notify);
    let slot = IO_URING_CTRL_WQ.call_once(|| {
        let cfg = crate::workqueue::WorkqueueConfig::unbound("io-ctrl", 2);
        match crate::workqueue::Workqueue::try_new(cfg) {
            Ok(wq) => {
                #[cfg(not(feature = "host_harness"))]
                {
                    if !matches!(wq.start_workers(), Ok(n) if n > 0) {
                        return None;
                    }
                }
                Some(wq)
            }
            Err(_) => None,
        }
    });
    slot.as_ref().or_else(crate::workqueue::system_unbound_wq)
}

fn register_uring_poll_sub(wait_key: crate::wait_key::WaitKey, ring_id: u64) -> bool {
    let mut subs = IO_URING_POLL_SUBS.lock();
    if let Some(vec) = subs.get_mut(&wait_key) {
        if let Some((_, ref mut rc)) = vec.as_mut_slice().iter_mut().find(|(id, _)| *id == ring_id)
        {
            *rc = rc.saturating_add(1);
            return true;
        }
        if vec.try_push((ring_id, 1)).is_ok() {
            vec.as_mut_slice().sort_unstable_by_key(|&(id, _)| id);
            return true;
        }
        return false;
    }
    let mut vec = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    if vec.try_push((ring_id, 1)).is_ok() {
        return subs.try_insert(wait_key, vec).is_ok();
    }
    false
}

fn unregister_uring_poll_sub(wait_key: crate::wait_key::WaitKey, ring_id: u64) {
    let mut subs = IO_URING_POLL_SUBS.lock();
    let remove_key = if let Some(vec) = subs.get_mut(&wait_key) {
        if let Some(pos) = vec.as_slice().iter().position(|&(id, _)| id == ring_id) {
            let slot = &mut vec.as_mut_slice()[pos];
            if slot.1 > 1 {
                slot.1 -= 1;
            } else {
                let _ = vec.remove(pos);
            }
        }
        vec.is_empty()
    } else {
        false
    };
    if remove_key {
        let _ = subs.remove(&wait_key);
    }
}

/// Callback invoked by `wait_key::notify_wait_key(key)` outside all wait-key and
/// file locks whenever an underlying readiness source transitions while at least
/// one async `IORING_OP_POLL_ADD` is armed.
fn io_uring_on_wait_key_notify(key: crate::wait_key::WaitKey) {
    let mut last_rid: u64 = 0;
    loop {
        let mut ring_ids = [0u64; 16];
        let mut count = 0usize;
        {
            let subs = IO_URING_POLL_SUBS.lock();
            if let Some(vec) = subs.get(&key) {
                for &(rid, _) in vec.as_slice().iter().filter(|&&(id, _)| id > last_rid) {
                    ring_ids[count] = rid;
                    count += 1;
                    if count == ring_ids.len() {
                        break;
                    }
                }
            }
        }
        if count == 0 {
            break;
        }
        last_rid = ring_ids[count - 1];
        for &rid in &ring_ids[..count] {
            let state = {
                let rings = IO_URING_RINGS.lock();
                rings.get(&rid).and_then(|w| w.upgrade())
            };
            let Some(state) = state else {
                continue;
            };
            // Mark ONLY polls watching this exact `WaitKey` as having a pending
            // notification so unrelated descriptors on the same ring never emit
            // spurious multishot `IORING_CQE_F_MORE` completions.
            let mut has_owner_multishot = false;
            {
                let mut reqs = state.async_reqs.lock();
                for req in reqs.as_mut_slice() {
                    match req.kind {
                        AsyncReqKind::IoWq {
                            wait_key: Some(wk),
                            ref mut notify_pending,
                            ..
                        }
                        | AsyncReqKind::Poll {
                            wait_key: Some(wk),
                            ref mut notify_pending,
                            ..
                        } if wk == key => {
                            *notify_pending = true;
                        }
                        AsyncReqKind::MultishotAccept {
                            wait_key: Some(wk),
                            ref mut notify_pending,
                            ..
                        }
                        | AsyncReqKind::MultishotRecv {
                            wait_key: Some(wk),
                            ref mut notify_pending,
                            ..
                        } if wk == key => {
                            *notify_pending = true;
                            has_owner_multishot = true;
                        }
                        _ => {}
                    }
                }
            }
            if has_owner_multishot {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            if state
                .poll_recheck_queued
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let mut queued = false;
                if let Some(wq) = io_uring_ctrl_wq() {
                    queued = wq
                        .queue_work(io_uring_poll_recheck_work, rid as usize)
                        .is_ok();
                }
                if !queued {
                    if let Some(sys_wq) = crate::workqueue::system_unbound_wq() {
                        queued = sys_wq
                            .queue_work(io_uring_poll_recheck_work, rid as usize)
                            .is_ok();
                    }
                }
                if !queued {
                    state.poll_recheck_queued.store(false, Ordering::Release);
                    if !matches!(key, crate::wait_key::WaitKey::IoUring(_)) {
                        let _ = check_async_polls(&state);
                    }
                    crate::wait_key::notify_wait_key_direct(crate::wait_key::WaitKey::IoUring(rid));
                }
            }
        }
        if count < ring_ids.len() {
            break;
        }
    }
}

fn io_uring_poll_recheck_work(ring_id: usize) {
    let rid = ring_id as u64;
    let state = {
        let rings = IO_URING_RINGS.lock();
        rings.get(&rid).and_then(|w| w.upgrade())
    };
    let Some(state) = state else {
        return;
    };
    state.poll_recheck_queued.store(false, Ordering::Release);
    if state.closing.load(Ordering::Acquire) {
        return;
    }
    check_async_polls_and_timeouts(&state);
}

fn io_uring_timeout_work(req_id_arg: usize) {
    let req_id = req_id_arg as u64;
    let ring_id = IO_URING_TIMEOUT_JOBS.lock().remove(&req_id);
    let Some(rid) = ring_id else {
        return;
    };
    let state = {
        let rings = IO_URING_RINGS.lock();
        rings.get(&rid).and_then(|w| w.upgrade())
    };
    let Some(state) = state else {
        return;
    };
    // Claim this timer firing by clearing `work_id` and bumping `timer_gen`
    // BEFORE expiring, preventing any concurrent `work_id` publication race or
    // self-deadlock on `cancel_work_sync`.
    {
        let mut reqs = state.async_reqs.lock();
        if let Some(entry) = reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id) {
            entry.work_id = None;
            if let AsyncReqKind::Timeout {
                ref mut timer_gen, ..
            } = entry.kind
            {
                *timer_gen = timer_gen.wrapping_add(1);
            }
        }
    }
    if state.closing.load(Ordering::Acquire) {
        return;
    }
    let now = crate::time::monotonic_ns();
    check_async_timeouts_at_inner(&state, now, Some(req_id));

    // If the timer fired slightly early due to tick granularity and `req_id` is
    // still armed, re-arm its delayed callback for the remaining interval.
    let rearm_info = {
        let reqs = state.async_reqs.lock();
        reqs.as_slice()
            .iter()
            .find(|r| r.req_id == req_id)
            .and_then(|r| match r.kind {
                AsyncReqKind::Timeout {
                    deadline_ns,
                    timer_gen,
                    claimed_by_worker: false,
                    ..
                } => Some((deadline_ns, timer_gen)),
                _ => None,
            })
    };
    if let Some((deadline_ns, expected_gen)) = rearm_info {
        if state.closing.load(Ordering::Acquire) {
            return;
        }
        let now2 = crate::time::monotonic_ns();
        if now2 >= deadline_ns {
            check_async_timeouts_at_inner(&state, now2, Some(req_id));
            return;
        }
        let rem = deadline_ns - now2;
        let delay_ms = rem.saturating_add(999_999) / 1_000_000;
        let mut rearmed = false;
        if let Some(wq) = io_uring_ctrl_wq() {
            let inserted = IO_URING_TIMEOUT_JOBS
                .lock()
                .try_insert(req_id, state.id)
                .is_ok();
            if inserted {
                match wq.queue_delayed_work(io_uring_timeout_work, req_id as usize, delay_ms.max(1))
                {
                    Ok(wid) => {
                        let stored = {
                            let mut reqs = state.async_reqs.lock();
                            if let Some(entry) =
                                reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id)
                            {
                                if matches!(
                                    entry.kind,
                                    AsyncReqKind::Timeout { timer_gen, .. }
                                        if timer_gen == expected_gen
                                ) {
                                    entry.work_id = Some(wid);
                                    true
                                } else {
                                    // The newly queued timer already started firing.
                                    true
                                }
                            } else {
                                false
                            }
                        };
                        if !stored {
                            let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&req_id);
                            let _ = wq.cancel_work_sync(wid);
                        }
                        rearmed = true;
                    }
                    Err(_) => {
                        let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&req_id);
                    }
                }
            }
        }
        if !rearmed {
            // Do not strand a timeout on an idle ring if re-arming fails.
            let removed = {
                let mut reqs = state.async_reqs.lock();
                if let Some(pos) = reqs.as_slice().iter().position(|r| r.req_id == req_id) {
                    let t = reqs.remove(pos);
                    if let Some(AsyncReqEntry {
                        kind:
                            AsyncReqKind::Timeout {
                                linked_target_id: Some(tid),
                                ..
                            },
                        ..
                    }) = t.as_ref()
                    {
                        if let Some(target) =
                            reqs.as_mut_slice().iter_mut().find(|r| r.req_id == *tid)
                        {
                            target.linked_timeout_id = None;
                        }
                    }
                    t
                } else {
                    None
                }
            };
            if let Some(mut entry) = removed {
                entry.work_id = None;
                finalize_removed_async_req(&state, entry, SyscallError::EAGAIN as i32, 0);
            }
        }
    }
}

pub struct IoUringState {
    pub id: u64,
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub sq_array_off: usize,
    pub sqpoll_enabled: bool,
    pub sq_thread_idle_ms: u32,
    pub ring_pages: Arc<crate::fork::SharedAnonPages>,
    pub sqe_pages: Arc<crate::fork::SharedAnonPages>,
    pub disabled: AtomicBool,
    pub submit_lock: spin::Mutex<()>,
    pub inflight_sqes: AtomicU32,
    pub registered_files: spin::Mutex<mm::AdmittedVec<Option<FileDescriptor>>>,
    pub registered_buffers: spin::Mutex<mm::AdmittedVec<(usize, usize)>>,
    pub registered_eventfd: spin::Mutex<Option<Arc<crate::event_fd::EventFdInstance>>>,
    pub eventfd_async: AtomicBool,
    provided_buffers: spin::Mutex<IoUringProvidedBufTable>,
    iowq_max_workers: spin::Mutex<[u32; 2]>,
    owner: Option<IoUringOwnerCtx>,
    closing: AtomicBool,
    poll_recheck_queued: AtomicBool,
    msg_drain_pending: AtomicBool,
    cq_posted_seq: AtomicU64,
    iowq_inflight: AtomicU32,
    pending_iowq: spin::Mutex<mm::AdmittedVec<u64>>,
    async_reqs: spin::Mutex<mm::AdmittedVec<AsyncReqEntry>>,
    /// FIFO queue of deferred linked SQE chains waiting for iterative execution
    /// on the outermost completion drain (prevents unbounded kernel-stack recursion).
    pending_deferred_chains: spin::Mutex<mm::AdmittedVec<(DeferredLinkChain, i32)>>,
    /// Single-atomic completion drain state (`DRAIN_IDLE` / `DRAIN_ACTIVE` / `DRAIN_NEEDED`)
    /// providing an atomic lock-free handoff with O(1) stack depth and no lost wakeups.
    completion_drain_state: AtomicU8,
    /// Authoritative shadow of `RING_OFF_SQ_FLAGS` so `IORING_SQ_NEED_WAKEUP` and
    /// `IORING_SQ_CQ_OVERFLOW` reads stay lock-free on hot paths.
    sq_flags_shadow: AtomicU32,
    /// Leaf lock serializing `sq_flags_shadow` mutation with publication into
    /// the mapped `RING_OFF_SQ_FLAGS` word so concurrent SQPOLL/overflow flag
    /// updates cannot overwrite each other out of order.
    sq_flags_lock: spin::Mutex<()>,
    /// Software CQ overflow FIFO ensuring `IORING_FEAT_NODROP` never drops
    /// completions while the shared CQ ring is full (guarded by `submit_lock`).
    cq_overflow: spin::Mutex<mm::AdmittedDeque<(u64, i32, u32)>>,
    /// True if this ring holds one slot in `ACTIVE_SQPOLL_RINGS`.
    sqpoll_quota_held: bool,
    sqpoll_ctrl: Option<Arc<SqpollControl>>,
    sqpoll_handle: spin::Mutex<Option<crate::kthread::KthreadHandle>>,
}

impl Drop for IoUringState {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Release);
        let _ = IO_URING_RINGS.lock().remove(&self.id);
        let _ = SQPOLL_ARGS.lock().remove(&self.id);
        if let Some(ref ctrl) = self.sqpoll_ctrl {
            ctrl.closing.store(true, Ordering::Release);
            ctrl.waitq.wake_all();
        }
        if let Some(handle) = self.sqpoll_handle.lock().take() {
            if current_pid() == Some(handle.pid()) {
                // Running on the SQPOLL kthread itself: detach so Drop reaps it safely.
                drop(handle);
            } else {
                let _ = crate::kthread::kthread_stop(handle);
            }
        }
        if self.sqpoll_quota_held {
            self.sqpoll_quota_held = false;
            ACTIVE_SQPOLL_RINGS.fetch_sub(1, Ordering::AcqRel);
        }
        self.pending_iowq.lock().clear();
        self.pending_deferred_chains.lock().clear();
        let drained_overflow = {
            let mut overflow = self.cq_overflow.lock();
            core::mem::replace(
                &mut *overflow,
                mm::AdmittedDeque::new(mm::HeapClass::CoreProcess),
            )
        };
        drop(drained_overflow);
        let drained = {
            let mut reqs = self.async_reqs.lock();
            core::mem::replace(&mut *reqs, mm::AdmittedVec::new(mm::HeapClass::CoreProcess))
        };
        let io_wq = IO_URING_WQ.get().and_then(|o| o.as_ref());
        let ctrl_wq = IO_URING_CTRL_WQ
            .get()
            .and_then(|o| o.as_ref())
            .or_else(crate::workqueue::system_unbound_wq);
        for req in drained.into_iter() {
            let removed_job = IO_URING_WQ_JOBS.lock().remove(&req.req_id);
            if let Some(job) = removed_job {
                if job.slot_acquired {
                    self.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
                }
                drop(job);
            }
            let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&req.req_id);
            if let Some(wid) = req.work_id {
                let target_wq = match req.kind {
                    AsyncReqKind::Timeout { .. } => ctrl_wq,
                    _ => io_wq,
                };
                if let Some(wq) = target_wq {
                    let _ = wq.cancel_work_sync(wid);
                }
            }
            match req.kind {
                AsyncReqKind::Poll { wait_key, file, .. } => {
                    crate::wait_key::dec_active_io_uring_polls();
                    if let Some(wk) = wait_key {
                        unregister_uring_poll_sub(wk, self.id);
                    }
                    drop(file);
                }
                AsyncReqKind::MultishotAccept {
                    wait_key,
                    file,
                    pending_cqe,
                    owner,
                    ..
                } => {
                    if let Some(pending) = pending_cqe {
                        if pending.res >= 0 {
                            if let Some(expected_cap_id) = pending.accept_cap_id {
                                owner.close_fd_if_cap_matches(pending.res, expected_cap_id);
                            }
                        }
                    }
                    crate::wait_key::dec_active_io_uring_polls();
                    if let Some(wk) = wait_key {
                        unregister_uring_poll_sub(wk, self.id);
                    }
                    drop(file);
                }
                AsyncReqKind::MultishotRecv { wait_key, file, .. } => {
                    crate::wait_key::dec_active_io_uring_polls();
                    if let Some(wk) = wait_key {
                        unregister_uring_poll_sub(wk, self.id);
                    }
                    drop(file);
                }
                _ => {}
            }
        }
    }
}

impl IoUringState {
    #[inline]
    fn has_pending_cqes(&self) -> bool {
        flush_cq_overflow(self);
        let cq_head = self
            .ring_pages
            .load_u32_acquire(RING_OFF_CQ_HEAD)
            .unwrap_or(0);
        let cq_tail = self
            .ring_pages
            .load_u32_acquire(RING_OFF_CQ_TAIL)
            .unwrap_or(0);
        cq_tail != cq_head || !self.cq_overflow.lock().is_empty()
    }

    #[inline]
    fn has_pending_sqes(&self) -> bool {
        let sq_head = self
            .ring_pages
            .load_u32_acquire(RING_OFF_SQ_HEAD)
            .unwrap_or(0);
        let sq_tail = self
            .ring_pages
            .load_u32_acquire(RING_OFF_SQ_TAIL)
            .unwrap_or(0);
        sq_tail != sq_head
    }

    #[inline]
    fn update_sq_flag_bit(&self, bit: u32, set: bool) {
        let _guard = self.sq_flags_lock.lock();
        let next = if set {
            self.sq_flags_shadow.fetch_or(bit, Ordering::AcqRel) | bit
        } else {
            self.sq_flags_shadow.fetch_and(!bit, Ordering::AcqRel) & !bit
        };
        let _ = self.ring_pages.store_u32_release(RING_OFF_SQ_FLAGS, next);
    }

    #[inline]
    fn set_sq_need_wakeup(&self, need_wakeup: bool) {
        self.update_sq_flag_bit(IORING_SQ_NEED_WAKEUP, need_wakeup);
    }

    #[inline]
    fn set_sq_cq_overflow(&self, overflow: bool) {
        self.update_sq_flag_bit(IORING_SQ_CQ_OVERFLOW, overflow);
    }

    #[inline]
    fn wake_sqpoll(&self) {
        if let Some(ref ctrl) = self.sqpoll_ctrl {
            ctrl.waitq.wake_all();
        }
    }

    #[inline]
    fn has_active_async_reqs(&self) -> bool {
        !self.async_reqs.lock().is_empty()
    }
}

/// Drain buffered `IORING_FEAT_NODROP` overflow CQEs into the shared CQ ring
/// while holding `state.submit_lock`. Returns `true` when `overflow` is empty.
fn flush_cq_overflow_locked(
    state: &IoUringState,
    overflow: &mut mm::AdmittedDeque<(u64, i32, u32)>,
) -> bool {
    if overflow.is_empty() {
        return true;
    }
    let cq_mask = state.cq_entries - 1;
    let cq_head = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_HEAD)
        .unwrap_or(0);
    let mut cq_tail = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_TAIL)
        .unwrap_or(0);
    let mut wrote_any = false;
    while cq_tail.wrapping_sub(cq_head) < state.cq_entries {
        let Some((ud, res, flags)) = overflow.pop_front_retaining_capacity() else {
            break;
        };
        let cqe_slot = (cq_tail & cq_mask) as usize;
        let mut cqe_raw = [0u8; 16];
        cqe_raw[0..8].copy_from_slice(&ud.to_ne_bytes());
        cqe_raw[8..12].copy_from_slice(&res.to_ne_bytes());
        cqe_raw[12..16].copy_from_slice(&flags.to_ne_bytes());
        let _ = state
            .ring_pages
            .write_bytes(RING_OFF_CQES + cqe_slot * 16, &cqe_raw);
        cq_tail = cq_tail.wrapping_add(1);
        wrote_any = true;
    }
    if wrote_any {
        let _ = state
            .ring_pages
            .store_u32_release(RING_OFF_CQ_TAIL, cq_tail);
    }
    let empty = overflow.is_empty();
    if empty {
        state.set_sq_cq_overflow(false);
    }
    empty
}

/// Flush any pending software overflow CQEs into the shared CQ ring.
fn flush_cq_overflow(state: &IoUringState) {
    if (state.sq_flags_shadow.load(Ordering::Acquire) & IORING_SQ_CQ_OVERFLOW) == 0 {
        return;
    }
    let _guard = state.submit_lock.lock();
    let mut overflow = state.cq_overflow.lock();
    let _ = flush_cq_overflow_locked(state, &mut overflow);
}

/// Write one CQE into `state`'s completion ring under `submit_lock` and advance
/// `cq_posted_seq`, returning `Some(new_cq_seq)` when posted (either directly
/// into the CQ ring or buffered in `cq_overflow` per `IORING_FEAT_NODROP`).
/// Does NOT invoke wait-key/eventfd wakeups (call [`notify_cqe_published`]
/// outside all locks).
///
/// Lock order: may be called while holding `state.async_reqs` (`async_reqs` -> `submit_lock` -> `cq_overflow`).
fn write_cqe_slot(state: &IoUringState, user_data: u64, res: i32, cqe_flags: u32) -> Option<u64> {
    write_cqe_slot_inner(state, user_data, res, cqe_flags, true)
}

fn write_cqe_slot_inner(
    state: &IoUringState,
    user_data: u64,
    res: i32,
    cqe_flags: u32,
    count_drop_on_full: bool,
) -> Option<u64> {
    let cq_mask = state.cq_entries - 1;
    let _guard = state.submit_lock.lock();
    let mut overflow = state.cq_overflow.lock();
    let overflow_empty = flush_cq_overflow_locked(state, &mut overflow);
    let cq_head = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_HEAD)
        .unwrap_or(0);
    let cq_tail = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_TAIL)
        .unwrap_or(0);
    if overflow_empty && cq_tail.wrapping_sub(cq_head) < state.cq_entries {
        let cqe_slot = (cq_tail & cq_mask) as usize;
        let mut cqe_raw = [0u8; 16];
        cqe_raw[0..8].copy_from_slice(&user_data.to_ne_bytes());
        cqe_raw[8..12].copy_from_slice(&res.to_ne_bytes());
        cqe_raw[12..16].copy_from_slice(&cqe_flags.to_ne_bytes());
        let _ = state
            .ring_pages
            .write_bytes(RING_OFF_CQES + cqe_slot * 16, &cqe_raw);
        let next_tail = cq_tail.wrapping_add(1);
        let _ = state
            .ring_pages
            .store_u32_release(RING_OFF_CQ_TAIL, next_tail);
        // 64-bit monotonic posted-CQE counter serialized by `submit_lock`. lint-fetch-add: allow
        let next_seq = state.cq_posted_seq.fetch_add(1, Ordering::AcqRel) + 1;
        Some(next_seq)
    } else if overflow.len() < IORING_MAX_CQ_OVERFLOW
        && overflow.try_push_back((user_data, res, cqe_flags)).is_ok()
    {
        state.set_sq_cq_overflow(true);
        // 64-bit monotonic posted-CQE counter serialized by `submit_lock`. lint-fetch-add: allow
        let next_seq = state.cq_posted_seq.fetch_add(1, Ordering::AcqRel) + 1;
        Some(next_seq)
    } else {
        if count_drop_on_full {
            let ov = state
                .ring_pages
                .load_u32_acquire(RING_OFF_CQ_OVERFLOW)
                .unwrap_or(0);
            let _ = state
                .ring_pages
                .store_u32_release(RING_OFF_CQ_OVERFLOW, ov.wrapping_add(1));
        }
        None
    }
}

/// Signal wait-key and registered `eventfd` after a CQE was written by [`write_cqe_slot`].
fn notify_cqe_published(state: &IoUringState, from_async: bool) {
    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
    let async_only = state.eventfd_async.load(Ordering::Acquire);
    if !async_only || from_async {
        let evfd = state.registered_eventfd.lock().clone();
        if let Some(ev) = evfd {
            let _ = ev.try_write_nonblock(&1u64.to_ne_bytes());
        }
    }
}

/// Publish one CQE into `state`'s completion ring, wake `poll`/`epoll`/`GETEVENTS`
/// waiters, and signal registered `eventfd` (honoring `eventfd_async`), returning
/// `Some(new_cq_seq)` when posted. Does NOT trigger count-based timeout scans.
fn publish_cqe_raw(
    state: &IoUringState,
    user_data: u64,
    res: i32,
    cqe_flags: u32,
    from_async: bool,
) -> Option<u64> {
    let seq = write_cqe_slot(state, user_data, res, cqe_flags)?;
    notify_cqe_published(state, from_async);
    Some(seq)
}

/// Publish one CQE into `state`'s completion ring and iteratively drain any
/// armed count-based `IORING_OP_TIMEOUT` entries and deferred linked chains in
/// constant O(1) kernel stack space.
fn publish_cqe(
    state: &IoUringState,
    user_data: u64,
    res: i32,
    cqe_flags: u32,
    from_async: bool,
) -> bool {
    if publish_cqe_raw(state, user_data, res, cqe_flags, from_async).is_some() {
        drain_ring_completions(state);
        true
    } else {
        false
    }
}

/// Queue a deferred linked SQE chain for iterative execution on the outermost
/// completion drain, preserving `inflight_sqes > 0` until the chain completes.
fn enqueue_deferred_chain(state: &IoUringState, chain: DeferredLinkChain, pred_res: i32) {
    let inflight_reserved = state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .is_ok();
    if inflight_reserved {
        let pushed = state
            .pending_deferred_chains
            .lock()
            .try_push((chain, pred_res));
        match pushed {
            Ok(()) => {
                mark_completion_drain_needed(state);
                return;
            }
            Err((_, failed_chain)) => {
                if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                    state.wake_sqpoll();
                }
                for sqe in failed_chain.0.sqes.as_slice() {
                    let _ = publish_cqe_raw(state, sqe.user_data, IORING_ERR_ECANCELED, 0, true);
                }
                mark_completion_drain_needed(state);
            }
        }
    } else {
        for sqe in chain.sqes.as_slice() {
            let _ = publish_cqe_raw(state, sqe.user_data, IORING_ERR_ECANCELED, 0, true);
        }
        mark_completion_drain_needed(state);
    }
}

/// Execute one deferred linked SQE chain (called strictly from the iterative
/// `drain_ring_completions` loop so nested completions never recurse).
fn execute_deferred_chain(state: &IoUringState, mut chain: DeferredLinkChain, pred_res: i32) {
    if (pred_res < 0 && !chain.hardlink) || state.closing.load(Ordering::Acquire) {
        for sqe in chain.sqes.as_slice() {
            let _ = publish_cqe_raw(state, sqe.user_data, IORING_ERR_ECANCELED, 0, true);
        }
        mark_completion_drain_needed(state);
        return;
    }
    let _ = submit_sqe_batch_inner(
        state,
        chain.sqes.as_slice(),
        Some(chain.iovecs.as_mut_slice()),
        Some(chain.meta.as_mut_slice()),
        true,
        true,
        chain.owner.as_ref(),
    );
}

fn enqueue_msg_ring_drain(target_state: &IoUringState) {
    target_state
        .msg_drain_pending
        .store(true, Ordering::Release);
    mark_completion_drain_needed(target_state);
    MSG_RING_PENDING_DRAINS.lock().push(target_state.id);
}

struct MsgRingOverflowScan {
    active: bool,
    cursor: u64,
    batch_ids: [u64; 64],
    batch_pos: usize,
    batch_len: usize,
}

impl MsgRingOverflowScan {
    const fn new() -> Self {
        Self {
            active: false,
            cursor: 0,
            batch_ids: [0; 64],
            batch_pos: 0,
            batch_len: 0,
        }
    }
}

fn pop_next_msg_ring_drain(scan: &mut MsgRingOverflowScan) -> Option<Arc<IoUringState>> {
    loop {
        let popped_id = MSG_RING_PENDING_DRAINS.lock().pop();
        if let Some(rid) = popped_id {
            let state = {
                let rings = IO_URING_RINGS.lock();
                rings.get(&rid).and_then(|w| w.upgrade())
            };
            if let Some(state) = state {
                if state.msg_drain_pending.swap(false, Ordering::AcqRel)
                    && !state.closing.load(Ordering::Acquire)
                {
                    return Some(state);
                }
            }
            continue;
        }

        while scan.batch_pos < scan.batch_len {
            let rid = scan.batch_ids[scan.batch_pos];
            scan.batch_pos += 1;
            let state = {
                let rings = IO_URING_RINGS.lock();
                rings.get(&rid).and_then(|w| w.upgrade())
            };
            if let Some(state) = state {
                if !state.closing.load(Ordering::Acquire)
                    && state.msg_drain_pending.swap(false, Ordering::AcqRel)
                {
                    return Some(state);
                }
            }
        }

        if !scan.active {
            let start_pass = {
                let mut q = MSG_RING_PENDING_DRAINS.lock();
                if q.overflow {
                    q.overflow = false;
                    true
                } else {
                    false
                }
            };
            if !start_pass {
                return None;
            }
            scan.active = true;
            scan.cursor = 0;
        }

        scan.batch_pos = 0;
        scan.batch_len = 0;
        {
            let rings = IO_URING_RINGS.lock();
            for (&rid, _) in rings.range((
                core::ops::Bound::Excluded(scan.cursor),
                core::ops::Bound::Unbounded,
            )) {
                scan.batch_ids[scan.batch_len] = rid;
                scan.batch_len += 1;
                if scan.batch_len == scan.batch_ids.len() {
                    break;
                }
            }
        }
        if scan.batch_len == 0 {
            scan.active = false;
            continue;
        }
        scan.cursor = scan.batch_ids[scan.batch_len - 1];
    }
}

const DRAIN_IDLE: u8 = 0;
const DRAIN_ACTIVE: u8 = 1;
const DRAIN_NEEDED: u8 = 2;

#[inline]
fn mark_completion_drain_needed(state: &IoUringState) {
    let _ = state.completion_drain_state.compare_exchange(
        DRAIN_ACTIVE,
        DRAIN_NEEDED,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
}

/// Complete all currently satisfied standalone count-based `IORING_OP_TIMEOUT`
/// entries iteratively without recursing into deferred chains (their own
/// deferred chains are queued onto `pending_deferred_chains` for the enclosing
/// `drain_ring_completions` loop).
fn complete_ready_count_timeouts_no_drain(state: &IoUringState) {
    loop {
        let next_ready = {
            let mut reqs = state.async_reqs.lock();
            let cur_seq = state.cq_posted_seq.load(Ordering::Acquire);
            let pos = reqs.as_slice().iter().position(|r| match r.kind {
                AsyncReqKind::Timeout {
                    start_cq_seq,
                    target_events,
                    linked_target_id: None,
                    ..
                } if target_events > 0 => {
                    cur_seq >= start_cq_seq.saturating_add(u64::from(target_events))
                }
                _ => false,
            });
            pos.and_then(|idx| reqs.remove(idx))
        };
        if let Some(entry) = next_ready {
            let _ = finalize_removed_async_req_no_drain(state, entry, 0, 0, true);
            continue;
        }
        break;
    }
}

/// Iteratively drain all queued deferred link chains and armed standalone
/// count-based `IORING_OP_TIMEOUT` entries on `state`, plus any cross-ring
/// `IORING_OP_MSG_RING` targets handed back to the outermost drainer, in O(1)
/// stack space with no fallible workqueue dependency.
fn drain_ring_completions(state: &IoUringState) {
    if drain_ring_completions_single(state) {
        let mut scan = MsgRingOverflowScan::new();
        while let Some(next_ring) = pop_next_msg_ring_drain(&mut scan) {
            let _ = drain_ring_completions_single(&next_ring);
        }
    }
}

/// Drain `state` alone, returning `true` iff this call acquired `DRAIN_ACTIVE`
/// and ran the drain loop (as opposed to marking `DRAIN_NEEDED` for an active
/// enclosing drainer).
fn drain_ring_completions_single(state: &IoUringState) -> bool {
    struct DrainGuard<'a> {
        state: &'a IoUringState,
        armed: bool,
    }
    impl Drop for DrainGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                self.state
                    .completion_drain_state
                    .store(DRAIN_IDLE, Ordering::Release);
            }
        }
    }

    let mut cur = state.completion_drain_state.load(Ordering::Acquire);
    loop {
        match cur {
            DRAIN_IDLE => {
                match state.completion_drain_state.compare_exchange_weak(
                    DRAIN_IDLE,
                    DRAIN_ACTIVE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
            DRAIN_ACTIVE => {
                match state.completion_drain_state.compare_exchange_weak(
                    DRAIN_ACTIVE,
                    DRAIN_NEEDED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return false,
                    Err(actual) => cur = actual,
                }
            }
            _ => {
                // Establish release-acquire ordering with the active drainer's
                // `DRAIN_NEEDED -> DRAIN_ACTIVE` CAS so our prior CQE/queue writes
                // are guaranteed visible if the drainer consumes `DRAIN_NEEDED`.
                match state.completion_drain_state.compare_exchange_weak(
                    DRAIN_NEEDED,
                    DRAIN_NEEDED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return false,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    let mut guard = DrainGuard { state, armed: true };
    loop {
        loop {
            // Complete satisfied count-based timeouts BEFORE executing queued
            // linked successors: when an async completion satisfies a count
            // timeout and also links a `TIMEOUT_REMOVE` targeting it, the
            // already-satisfied timeout must complete with `0` rather than
            // `-ECANCELED` (matching the original synchronous finalizer order).
            complete_ready_count_timeouts_no_drain(state);

            let next_chain = {
                let mut q = state.pending_deferred_chains.lock();
                if q.is_empty() {
                    None
                } else {
                    q.remove(0)
                }
            };
            if let Some((chain, pred_res)) = next_chain {
                execute_deferred_chain(state, chain, pred_res);
                if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                    state.wake_sqpoll();
                }
                continue;
            }
            break;
        }

        match state.completion_drain_state.compare_exchange(
            DRAIN_ACTIVE,
            DRAIN_IDLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                guard.armed = false;
                return true;
            }
            Err(_) => {
                // Transition `DRAIN_NEEDED -> DRAIN_ACTIVE` with `AcqRel` so any
                // producer that observed/set `DRAIN_NEEDED` synchronizes-with our
                // next drain iteration.
                let _ = state.completion_drain_state.compare_exchange(
                    DRAIN_NEEDED,
                    DRAIN_ACTIVE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
        }
    }
}

/// Iteratively drain all armed standalone count-based `IORING_OP_TIMEOUT`
/// entries whose `target_events` count has been satisfied against the coherent
/// 64-bit `cq_posted_seq`, avoiding wraparound underflow and recursive nesting.
fn complete_count_reached_timeouts(state: &IoUringState) {
    drain_ring_completions(state);
}

fn cancel_linked_timeout_no_drain(state: &IoUringState, timeout_req_id: u64) {
    let removed = {
        let mut reqs = state.async_reqs.lock();
        if let Some(pos) = reqs
            .as_slice()
            .iter()
            .position(|r| r.req_id == timeout_req_id)
        {
            reqs.remove(pos)
        } else {
            None
        }
    };
    let Some(entry) = removed else {
        return;
    };
    let _ = finalize_removed_async_req_no_drain(state, entry, IORING_ERR_ECANCELED, 0, false);
}

/// Cancel a linked `IORING_OP_LINK_TIMEOUT` when its parent async request completes
/// before the deadline, posting `-ECANCELED` for the linked timeout.
fn cancel_linked_timeout(state: &IoUringState, timeout_req_id: u64) {
    cancel_linked_timeout_no_drain(state, timeout_req_id);
    drain_ring_completions(state);
}

/// Complete or cancel a deferred linked SQE chain once its async predecessor finishes.
fn finish_deferred_chain(state: &IoUringState, chain: DeferredLinkChain, pred_res: i32) {
    enqueue_deferred_chain(state, chain, pred_res);
    drain_ring_completions(state);
}

/// Finalize a removed async request entry outside `state.async_reqs`.
fn finalize_removed_async_req(
    state: &IoUringState,
    entry: AsyncReqEntry,
    res: i32,
    cqe_flags: u32,
) {
    let _ = finalize_removed_async_req_no_drain(state, entry, res, cqe_flags, true);
    drain_ring_completions(state);
}

fn finalize_removed_async_req_already_posted(state: &IoUringState, entry: AsyncReqEntry, res: i32) {
    let _ = finalize_removed_async_req_inner(state, entry, res, 0, true, true);
    drain_ring_completions(state);
}

fn finalize_removed_async_req_no_drain(
    state: &IoUringState,
    entry: AsyncReqEntry,
    res: i32,
    cqe_flags: u32,
    allow_cancel_linked: bool,
) -> Option<u64> {
    finalize_removed_async_req_inner(state, entry, res, cqe_flags, allow_cancel_linked, false)
}

fn finalize_removed_async_req_inner(
    state: &IoUringState,
    entry: AsyncReqEntry,
    res: i32,
    cqe_flags: u32,
    allow_cancel_linked: bool,
    cqe_already_posted: bool,
) -> Option<u64> {
    // Release `IO_URING_WQ_JOBS` lock BEFORE dropping/pumping pending jobs
    // (Rust 2021 `if let` would keep the temporary MutexGuard live through the body).
    let removed_job = IO_URING_WQ_JOBS.lock().remove(&entry.req_id);
    if let Some(mut job) = removed_job {
        if let Some((bgid, buf)) = job.picked_buf.take() {
            restore_provided_or_pbuf_ring(state, bgid, buf);
        }
        let had_slot = job.slot_acquired;
        drop(job);
        if had_slot {
            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
            pump_pending_iowq_jobs(state);
        } else {
            let mut q = state.pending_iowq.lock();
            if let Some(pos) = q.as_slice().iter().position(|&id| id == entry.req_id) {
                let _ = q.remove(pos);
            }
        }
    }
    let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&entry.req_id);
    if let Some(wid) = entry.work_id {
        let target_wq = match entry.kind {
            AsyncReqKind::Timeout { .. } => IO_URING_CTRL_WQ
                .get()
                .and_then(|o| o.as_ref())
                .or_else(crate::workqueue::system_unbound_wq),
            _ => IO_URING_WQ.get().and_then(|o| o.as_ref()),
        };
        if let Some(wq) = target_wq {
            let _ = wq.cancel_work_sync(wid);
        }
    }
    match entry.kind {
        AsyncReqKind::Poll { wait_key, file, .. } => {
            crate::wait_key::dec_active_io_uring_polls();
            if let Some(wk) = wait_key {
                unregister_uring_poll_sub(wk, state.id);
            }
            drop(file);
        }
        AsyncReqKind::MultishotAccept { wait_key, file, .. }
        | AsyncReqKind::MultishotRecv { wait_key, file, .. } => {
            crate::wait_key::dec_active_io_uring_polls();
            if let Some(wk) = wait_key {
                unregister_uring_poll_sub(wk, state.id);
            }
            drop(file);
        }
        _ => {}
    }
    let posted_seq = if cqe_already_posted {
        notify_cqe_published(state, true);
        mark_completion_drain_needed(state);
        None
    } else {
        let seq = publish_cqe_raw(state, entry.user_data, res, cqe_flags, true);
        if seq.is_some() {
            mark_completion_drain_needed(state);
        }
        seq
    };
    if allow_cancel_linked {
        if let Some(lt_id) = entry.linked_timeout_id {
            cancel_linked_timeout_no_drain(state, lt_id);
        }
    }
    if let Some(chain) = entry.deferred_chain {
        enqueue_deferred_chain(state, chain, res);
    }
    if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
        state.wake_sqpoll();
    }
    posted_seq
}

/// Probe all armed `IORING_OP_POLL_ADD` requests on `state` strictly outside
/// `state.async_reqs` lock in bounded batches, completing ready oneshot polls
/// and emitting `IORING_CQE_F_MORE` CQEs for ready multishot polls only on
/// per-key readiness notifications.
fn check_async_polls(state: &IoUringState) -> usize {
    resume_ready_iowq_jobs(state);
    let mut completed = 0usize;
    let mut cursor_req_id: u64 = 0;
    loop {
        let mut snap: [(u64, i16, bool, Option<Arc<super::poll::FdKind>>); 32] =
            [const { (0, 0, false, None) }; 32];
        let mut snap_len = 0usize;
        {
            let mut reqs = state.async_reqs.lock();
            for req in reqs.as_mut_slice() {
                if req.req_id <= cursor_req_id {
                    continue;
                }
                if let AsyncReqKind::Poll {
                    watch_mask,
                    multishot,
                    ref mut notify_pending,
                    ref kind,
                    ..
                } = req.kind
                {
                    if multishot {
                        if !*notify_pending {
                            continue;
                        }
                        // Claim this notification before probing so any concurrent
                        // notification arriving during `poll_probe` re-sets it.
                        *notify_pending = false;
                    }
                    snap[snap_len] = (req.req_id, watch_mask, multishot, Some(Arc::clone(kind)));
                    snap_len += 1;
                    if snap_len == snap.len() {
                        break;
                    }
                }
            }
        }
        if snap_len == 0 {
            break;
        }
        cursor_req_id = snap[snap_len - 1].0;

        for item in snap.iter_mut().take(snap_len) {
            let req_id = item.0;
            let watch_mask = item.1;
            let multishot = item.2;
            let Some(kind) = item.3.take() else {
                continue;
            };
            let revents = super::poll::poll_probe(&kind) & watch_mask;
            drop(kind);
            if revents == 0 {
                continue;
            }
            if multishot {
                // Multishot poll stays armed unless `POLLHUP`/`POLLERR`/`POLLNVAL` terminal condition.
                let terminal = (revents
                    & (crate::poll::POLLHUP | crate::poll::POLLERR | crate::poll::POLLNVAL))
                    != 0;
                if terminal {
                    let removed = {
                        let mut reqs = state.async_reqs.lock();
                        reqs.as_slice()
                            .iter()
                            .position(|r| r.req_id == req_id)
                            .and_then(|pos| reqs.remove(pos))
                    };
                    if let Some(entry) = removed {
                        finalize_removed_async_req(state, entry, (revents as u16) as i32, 0);
                        completed += 1;
                    }
                } else {
                    // Serialize the non-terminal `IORING_CQE_F_MORE` CQE write
                    // under `state.async_reqs` so a concurrent `POLL_REMOVE`
                    // cannot remove the entry and write its terminal CQE before
                    // this `MORE` CQE lands in the CQ ring.
                    let posted = {
                        let mut reqs = state.async_reqs.lock();
                        if let Some(entry) =
                            reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id)
                        {
                            let ok = write_cqe_slot(
                                state,
                                entry.user_data,
                                (revents as u16) as i32,
                                IORING_CQE_F_MORE,
                            )
                            .is_some();
                            if !ok {
                                if let AsyncReqKind::Poll {
                                    ref mut notify_pending,
                                    ..
                                } = entry.kind
                                {
                                    *notify_pending = true;
                                }
                            }
                            ok
                        } else {
                            false
                        }
                    };
                    if posted {
                        notify_cqe_published(state, true);
                        complete_count_reached_timeouts(state);
                        completed += 1;
                    }
                }
            } else {
                let removed = {
                    let mut reqs = state.async_reqs.lock();
                    reqs.as_slice()
                        .iter()
                        .position(|r| r.req_id == req_id)
                        .and_then(|pos| reqs.remove(pos))
                };
                if let Some(entry) = removed {
                    finalize_removed_async_req(state, entry, (revents as u16) as i32, 0);
                    completed += 1;
                }
            }
        }
        if snap_len < snap.len() {
            break;
        }
    }
    completed += check_async_multishot_ops(state);
    completed
}

#[inline]
fn cq_has_free_slot(state: &IoUringState) -> bool {
    flush_cq_overflow(state);
    if (state.sq_flags_shadow.load(Ordering::Acquire) & IORING_SQ_CQ_OVERFLOW) != 0 {
        return false;
    }
    let head = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_HEAD)
        .unwrap_or(0);
    let tail = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_TAIL)
        .unwrap_or(0);
    tail.wrapping_sub(head) < state.cq_entries
}

/// Flush any retained 1-slot `pending_cqe` on idle multishot requests (whose
/// previous shot completed while the CQ ring filled concurrently). This touches
/// only `state.ring_pages`, so any caller/thread can flush pending completions as
/// soon as userspace advances `cq_head`.
fn flush_idle_pending_multishot_cqes(state: &IoUringState) -> usize {
    let mut flushed = 0usize;
    loop {
        let mut to_finalize: Option<(AsyncReqEntry, i32)> = None;
        let mut flushed_active = 0usize;
        {
            let mut reqs = state.async_reqs.lock();
            let mut idx = 0usize;
            while idx < reqs.len() {
                let mut flush_action: Option<(bool, i32)> = None;
                let user_data = reqs.as_slice()[idx].user_data;
                match reqs.as_mut_slice()[idx].kind {
                    AsyncReqKind::MultishotAccept {
                        shot_in_progress,
                        cancel_pending,
                        ref mut pending_cqe,
                        ref mut notify_pending,
                        ..
                    }
                    | AsyncReqKind::MultishotRecv {
                        shot_in_progress,
                        cancel_pending,
                        ref mut pending_cqe,
                        ref mut notify_pending,
                        ..
                    } => {
                        if !shot_in_progress {
                            if let Some(pending) = *pending_cqe {
                                let eff_flags = if cancel_pending {
                                    pending.flags & !IORING_CQE_F_MORE
                                } else {
                                    pending.flags
                                };
                                let terminal = (eff_flags & IORING_CQE_F_MORE) == 0;
                                if terminal && to_finalize.is_some() {
                                    break;
                                }
                                if write_cqe_slot(state, user_data, pending.res, eff_flags)
                                    .is_some()
                                {
                                    *pending_cqe = None;
                                    flush_action = Some((terminal, pending.res));
                                } else {
                                    *notify_pending = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                match flush_action {
                    Some((true, res)) => {
                        if let Some(entry) = reqs.remove(idx) {
                            to_finalize = Some((entry, res));
                            break;
                        }
                    }
                    Some((false, _)) => {
                        flushed_active += 1;
                    }
                    None => {}
                }
                idx += 1;
            }
        }
        if flushed_active > 0 {
            notify_cqe_published(state, true);
            complete_count_reached_timeouts(state);
            flushed += flushed_active;
        }
        let had_terminal = to_finalize.is_some();
        if let Some((entry, res)) = to_finalize {
            finalize_removed_async_req_already_posted(state, entry, res);
            flushed += 1;
        }
        if !had_terminal {
            break;
        }
    }
    flushed
}

/// Helper for releasing a claimed multishot shot (`shot_in_progress = false`)
/// when the loop exits without posting a terminal completion: honors any
/// concurrent `cancel_pending` by finalizing with `-ECANCELED`, otherwise
/// optionally re-arms `notify_pending`.
fn release_claimed_multishot_shot(
    state: &IoUringState,
    req_id: u64,
    rearm_notify: bool,
) -> Option<AsyncReqEntry> {
    let mut reqs = state.async_reqs.lock();
    let pos = reqs.as_slice().iter().position(|r| r.req_id == req_id)?;
    let should_cancel = match reqs.as_mut_slice()[pos].kind {
        AsyncReqKind::MultishotAccept {
            ref mut shot_in_progress,
            ref mut notify_pending,
            cancel_pending,
            ..
        }
        | AsyncReqKind::MultishotRecv {
            ref mut shot_in_progress,
            ref mut notify_pending,
            cancel_pending,
            ..
        } => {
            *shot_in_progress = false;
            if rearm_notify {
                *notify_pending = true;
            }
            cancel_pending
        }
        _ => false,
    };
    if should_cancel {
        reqs.remove(pos)
    } else {
        None
    }
}

/// Commit a completed non-terminal multishot shot `(res, base_flags)` under
/// `state.async_reqs.lock()`. If a concurrent cancel arrived while the shot was
/// executing, strips `IORING_CQE_F_MORE` so this shot becomes the final CQE. If
/// the CQ ring filled concurrently, retains the CQE in `pending_cqe` and releases
/// `shot_in_progress` so the next pass flushes it losslessly without closing an
/// accepted fd or discarding received bytes.
enum MultishotCommit {
    PostedActive,
    PostedAndFinalized(AsyncReqEntry, i32),
    RetainedPending,
}

fn commit_multishot_shot(
    state: &IoUringState,
    req_id: u64,
    res: i32,
    base_flags: u32,
    accept_cap_id: Option<cap::CapId>,
) -> MultishotCommit {
    let mut reqs = state.async_reqs.lock();
    let Some(pos) = reqs.as_slice().iter().position(|r| r.req_id == req_id) else {
        return MultishotCommit::RetainedPending;
    };
    let user_data = reqs.as_slice()[pos].user_data;
    let cancel_pending = match reqs.as_slice()[pos].kind {
        AsyncReqKind::MultishotAccept { cancel_pending, .. }
        | AsyncReqKind::MultishotRecv { cancel_pending, .. } => cancel_pending,
        _ => false,
    };
    let eff_flags = if cancel_pending {
        base_flags & !IORING_CQE_F_MORE
    } else {
        base_flags
    };
    let terminal = (eff_flags & IORING_CQE_F_MORE) == 0;
    if write_cqe_slot(state, user_data, res, eff_flags).is_some() {
        if terminal {
            if let Some(entry) = reqs.remove(pos) {
                return MultishotCommit::PostedAndFinalized(entry, res);
            }
        }
        MultishotCommit::PostedActive
    } else {
        if let AsyncReqKind::MultishotAccept {
            ref mut pending_cqe,
            ref mut notify_pending,
            ref mut shot_in_progress,
            ..
        }
        | AsyncReqKind::MultishotRecv {
            ref mut pending_cqe,
            ref mut notify_pending,
            ref mut shot_in_progress,
            ..
        } = reqs.as_mut_slice()[pos].kind
        {
            *pending_cqe = Some(PendingMultishotCqe {
                res,
                flags: eff_flags,
                accept_cap_id,
            });
            *notify_pending = true;
            *shot_in_progress = false;
        }
        MultishotCommit::RetainedPending
    }
}

/// Drain ready `IORING_ACCEPT_MULTISHOT` and `IORING_RECV_MULTISHOT` requests
/// from either the owning process context OR a background readiness worker
/// (`io-ctrl` / `SQPOLL`) using the retained `owner` context. Completing shots
/// directly on worker callbacks ensures CQEs are published and any `poll()`,
/// `epoll_wait()`, or registered `eventfd` waiter wakes immediately.
fn check_async_multishot_ops(state: &IoUringState) -> usize {
    enum ShotSnap {
        Accept {
            req_id: u64,
            accept_flags: i32,
            file: Arc<FileDescriptor>,
            cap_entry: Option<cap::CapEntry>,
            owner: IoUringOwnerCtx,
        },
        Recv {
            req_id: u64,
            recv_flags: i32,
            bgid: u16,
            is_stream: bool,
            file: Arc<FileDescriptor>,
            cap_entry: Option<cap::CapEntry>,
            owner: IoUringOwnerCtx,
        },
    }

    let mut completed = flush_idle_pending_multishot_cqes(state);
    let cur_pid = current_pid();
    let mut cursor_req_id: u64 = 0;

    loop {
        let mut snap: Option<ShotSnap> = None;
        let mut idle_canceled: Option<AsyncReqEntry> = None;
        {
            let mut reqs = state.async_reqs.lock();
            let mut idx = 0usize;
            while idx < reqs.len() {
                if reqs.as_slice()[idx].req_id <= cursor_req_id {
                    idx += 1;
                    continue;
                }
                let mut remove_for_cancel = false;
                let mut snapped = false;
                let req_id = reqs.as_slice()[idx].req_id;
                match reqs.as_mut_slice()[idx].kind {
                    AsyncReqKind::MultishotAccept {
                        accept_flags,
                        ref mut notify_pending,
                        ref mut shot_in_progress,
                        cancel_pending,
                        pending_cqe,
                        ref cap_entry,
                        ref file,
                        ref owner,
                        ..
                    } => {
                        if *shot_in_progress || pending_cqe.is_some() {
                            idx += 1;
                            continue;
                        }
                        if cancel_pending {
                            remove_for_cancel = true;
                        } else if !*notify_pending {
                            idx += 1;
                            continue;
                        } else if let Some(ref f) = file {
                            *shot_in_progress = true;
                            *notify_pending = false;
                            snap = Some(ShotSnap::Accept {
                                req_id,
                                accept_flags,
                                file: Arc::clone(f),
                                cap_entry: cap_entry.as_ref().map(|c| {
                                    cap::CapEntry::with_flags(c.object.clone(), c.rights, c.flags)
                                }),
                                owner: owner.clone(),
                            });
                            snapped = true;
                        }
                    }
                    AsyncReqKind::MultishotRecv {
                        recv_flags,
                        bgid,
                        is_stream,
                        ref mut notify_pending,
                        ref mut shot_in_progress,
                        cancel_pending,
                        pending_cqe,
                        ref cap_entry,
                        ref file,
                        ref owner,
                        ..
                    } => {
                        if *shot_in_progress || pending_cqe.is_some() {
                            idx += 1;
                            continue;
                        }
                        if cancel_pending {
                            remove_for_cancel = true;
                        } else if !*notify_pending {
                            idx += 1;
                            continue;
                        } else if let Some(ref f) = file {
                            *shot_in_progress = true;
                            *notify_pending = false;
                            snap = Some(ShotSnap::Recv {
                                req_id,
                                recv_flags,
                                bgid,
                                is_stream,
                                file: Arc::clone(f),
                                cap_entry: cap_entry.as_ref().map(|c| {
                                    cap::CapEntry::with_flags(c.object.clone(), c.rights, c.flags)
                                }),
                                owner: owner.clone(),
                            });
                            snapped = true;
                        }
                    }
                    _ => {}
                }
                if remove_for_cancel {
                    if let Some(entry) = reqs.remove(idx) {
                        idle_canceled = Some(entry);
                        break;
                    }
                }
                if snapped {
                    break;
                }
                idx += 1;
            }
        }
        if let Some(entry) = idle_canceled {
            finalize_removed_async_req(state, entry, IORING_ERR_ECANCELED, 0);
            completed += 1;
            continue;
        }
        let Some(shot) = snap else {
            break;
        };
        match shot {
            ShotSnap::Accept {
                req_id,
                accept_flags,
                file,
                cap_entry,
                owner,
            } => {
                cursor_req_id = req_id;
                let mut shots_this_pass = 0usize;
                let mut shot_released = false;
                let mut rearm_notify = false;
                let Ok(target_proc) = owner.verify_live() else {
                    match commit_multishot_shot(state, req_id, IORING_ERR_ECANCELED, 0, None) {
                        MultishotCommit::PostedAndFinalized(entry, res) => {
                            finalize_removed_async_req_already_posted(state, entry, res);
                            completed += 1;
                        }
                        MultishotCommit::RetainedPending | MultishotCommit::PostedActive => {}
                    }
                    continue;
                };
                while shots_this_pass < IORING_MULTISHOT_BATCH_LIMIT {
                    if owner.verify_live().is_err() {
                        match commit_multishot_shot(state, req_id, IORING_ERR_ECANCELED, 0, None) {
                            MultishotCommit::PostedAndFinalized(entry, res) => {
                                finalize_removed_async_req_already_posted(state, entry, res);
                                completed += 1;
                            }
                            MultishotCommit::RetainedPending | MultishotCommit::PostedActive => {}
                        }
                        shot_released = true;
                        break;
                    }
                    if !cq_has_free_slot(state) {
                        rearm_notify = true;
                        break;
                    }
                    match sys_accept4_file_nonblock_for_proc(
                        &target_proc,
                        &file,
                        cap_entry.as_ref(),
                        accept_flags,
                    ) {
                        Ok((new_fd, new_cap)) => {
                            // Close TOCTOU window: if the target process exec'd
                            // concurrently while accept installed `new_fd`, immediately
                            // revoke that exact FD by unique `new_cap` and cancel.
                            if owner.verify_live().is_err() {
                                owner.close_fd_if_cap_matches(new_fd as i32, new_cap);
                                match commit_multishot_shot(
                                    state,
                                    req_id,
                                    IORING_ERR_ECANCELED,
                                    0,
                                    None,
                                ) {
                                    MultishotCommit::PostedAndFinalized(entry, res) => {
                                        finalize_removed_async_req_already_posted(
                                            state, entry, res,
                                        );
                                        completed += 1;
                                    }
                                    MultishotCommit::RetainedPending
                                    | MultishotCommit::PostedActive => {}
                                }
                                shot_released = true;
                                break;
                            }
                            match commit_multishot_shot(
                                state,
                                req_id,
                                new_fd as i32,
                                IORING_CQE_F_MORE,
                                Some(new_cap),
                            ) {
                                MultishotCommit::PostedActive => {
                                    notify_cqe_published(state, true);
                                    complete_count_reached_timeouts(state);
                                    completed += 1;
                                    shots_this_pass += 1;
                                }
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                    shot_released = true;
                                    break;
                                }
                                MultishotCommit::RetainedPending => {
                                    shot_released = true;
                                    break;
                                }
                            }
                        }
                        Err(SyscallError::EAGAIN) => {
                            break;
                        }
                        Err(err) => {
                            match commit_multishot_shot(state, req_id, err as i32, 0, None) {
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                }
                                MultishotCommit::RetainedPending
                                | MultishotCommit::PostedActive => {}
                            }
                            shot_released = true;
                            break;
                        }
                    }
                }
                if !shot_released {
                    if shots_this_pass == IORING_MULTISHOT_BATCH_LIMIT {
                        rearm_notify = true;
                    }
                    if let Some(canceled_entry) =
                        release_claimed_multishot_shot(state, req_id, rearm_notify)
                    {
                        finalize_removed_async_req(state, canceled_entry, IORING_ERR_ECANCELED, 0);
                        completed += 1;
                    }
                }
            }
            ShotSnap::Recv {
                req_id,
                recv_flags,
                bgid,
                is_stream,
                file,
                cap_entry,
                owner,
            } => {
                cursor_req_id = req_id;
                let mut shots_this_pass = 0usize;
                let mut shot_released = false;
                let mut rearm_notify = false;
                let Ok(verified_proc) = owner.verify_live() else {
                    match commit_multishot_shot(state, req_id, IORING_ERR_ECANCELED, 0, None) {
                        MultishotCommit::PostedAndFinalized(entry, res) => {
                            finalize_removed_async_req_already_posted(state, entry, res);
                            completed += 1;
                        }
                        MultishotCommit::RetainedPending | MultishotCommit::PostedActive => {}
                    }
                    continue;
                };
                let in_owner_ctx = cur_pid == Some(owner.pid);
                while shots_this_pass < IORING_MULTISHOT_BATCH_LIMIT {
                    if owner.verify_live().is_err() {
                        match commit_multishot_shot(state, req_id, IORING_ERR_ECANCELED, 0, None) {
                            MultishotCommit::PostedAndFinalized(entry, res) => {
                                finalize_removed_async_req_already_posted(state, entry, res);
                                completed += 1;
                            }
                            MultishotCommit::RetainedPending | MultishotCommit::PostedActive => {}
                        }
                        shot_released = true;
                        break;
                    }
                    if !cq_has_free_slot(state) {
                        rearm_notify = true;
                        break;
                    }
                    let picked = match pop_provided_or_pbuf_ring(state, bgid, Some(&owner)) {
                        Ok(b) => b,
                        Err(err) => {
                            match commit_multishot_shot(state, req_id, err as i32, 0, None) {
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                }
                                MultishotCommit::RetainedPending
                                | MultishotCommit::PostedActive => {}
                            }
                            shot_released = true;
                            break;
                        }
                    };
                    let recv_res: SyscallResult = if in_owner_ctx {
                        sys_recvfrom_file_nonblock(
                            &file,
                            cap_entry.as_ref(),
                            picked.buf.addr as *mut u8,
                            picked.buf.len as usize,
                            recv_flags,
                        )
                    } else {
                        let buf_len = picked.buf.len as usize;
                        let mut dst_off = 0usize;
                        sys_recvfrom_file_nonblock_with_commit(
                            &verified_proc,
                            &file,
                            cap_entry.as_ref(),
                            buf_len,
                            recv_flags,
                            |chunk| {
                                let dst_addr = (picked.buf.addr as usize)
                                    .checked_add(dst_off)
                                    .ok_or(SyscallError::EFAULT)?;
                                owner.copy_to_user_bytes(dst_addr, chunk)?;
                                dst_off = dst_off.saturating_add(chunk.len());
                                Ok(())
                            },
                        )
                    };
                    match recv_res {
                        Ok(0) if is_stream => {
                            restore_provided_or_pbuf_ring(state, bgid, picked);
                            match commit_multishot_shot(state, req_id, 0, 0, None) {
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                }
                                MultishotCommit::RetainedPending
                                | MultishotCommit::PostedActive => {}
                            }
                            shot_released = true;
                            break;
                        }
                        Ok(n) => {
                            commit_provided_or_pbuf_ring(state, bgid, &picked);
                            let cqe_flags = IORING_CQE_F_MORE
                                | IORING_CQE_F_BUFFER
                                | (u32::from(picked.buf.bid) << IORING_CQE_BUFFER_SHIFT);
                            match commit_multishot_shot(state, req_id, n as i32, cqe_flags, None) {
                                MultishotCommit::PostedActive => {
                                    notify_cqe_published(state, true);
                                    complete_count_reached_timeouts(state);
                                    completed += 1;
                                    shots_this_pass += 1;
                                }
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                    shot_released = true;
                                    break;
                                }
                                MultishotCommit::RetainedPending => {
                                    shot_released = true;
                                    break;
                                }
                            }
                        }
                        Err(SyscallError::EAGAIN) => {
                            restore_provided_or_pbuf_ring(state, bgid, picked);
                            break;
                        }
                        Err(err) => {
                            restore_provided_or_pbuf_ring(state, bgid, picked);
                            match commit_multishot_shot(state, req_id, err as i32, 0, None) {
                                MultishotCommit::PostedAndFinalized(entry, res) => {
                                    finalize_removed_async_req_already_posted(state, entry, res);
                                    completed += 1;
                                }
                                MultishotCommit::RetainedPending
                                | MultishotCommit::PostedActive => {}
                            }
                            shot_released = true;
                            break;
                        }
                    }
                }
                if !shot_released {
                    if shots_this_pass == IORING_MULTISHOT_BATCH_LIMIT {
                        rearm_notify = true;
                    }
                    if let Some(canceled_entry) =
                        release_claimed_multishot_shot(state, req_id, rearm_notify)
                    {
                        finalize_removed_async_req(state, canceled_entry, IORING_ERR_ECANCELED, 0);
                        completed += 1;
                    }
                }
            }
        }
    }
    completed
}

/// Expire any armed `IORING_OP_TIMEOUT` or `IORING_OP_LINK_TIMEOUT` whose
/// monotonic deadline has elapsed. For an expired `LINK_TIMEOUT`, cancels its
/// linked target async request with `-ECANCELED` and posts `-ETIME` for the
/// timeout itself (unless the target is already executing on `io-wq`, in which
/// case the timeout completes with `-ECANCELED` and the running target finishes).
fn check_async_timeouts(state: &IoUringState) -> usize {
    let now = crate::time::monotonic_ns();
    check_async_timeouts_at_inner(state, now, None)
}

#[cfg_attr(not(test), allow(dead_code))]
fn check_async_timeouts_at(state: &IoUringState, now_ns: u64) -> usize {
    check_async_timeouts_at_inner(state, now_ns, None)
}

fn check_async_timeouts_at_inner(
    state: &IoUringState,
    now_ns: u64,
    executing_req_id: Option<u64>,
) -> usize {
    let mut total_expired = 0usize;
    loop {
        let mut expired: Option<(AsyncReqEntry, Option<AsyncReqEntry>, i32)> = None;
        {
            let mut reqs = state.async_reqs.lock();
            let mut idx = 0usize;
            while idx < reqs.len() {
                let is_expired = match reqs.as_slice()[idx].kind {
                    AsyncReqKind::Timeout {
                        deadline_ns,
                        claimed_by_worker: false,
                        ..
                    } => now_ns >= deadline_ns,
                    _ => false,
                };
                if is_expired {
                    // A stream attempt may still return zero-progress EAGAIN.
                    // Leave its expired timer attached until the worker can
                    // distinguish that case from a committed prefix.
                    if let AsyncReqKind::Timeout {
                        linked_target_id: Some(target),
                        ..
                    } = reqs.as_slice()[idx].kind
                    {
                        if let Some(parent) =
                            reqs.as_mut_slice().iter_mut().find(|r| r.req_id == target)
                        {
                            if let AsyncReqKind::IoWq {
                                running: true,
                                wait_key: Some(_),
                                ref mut cancel_if_blocked,
                                ref mut timer_expired,
                                ..
                            } = parent.kind
                            {
                                *cancel_if_blocked = true;
                                *timer_expired = true;
                                if let AsyncReqKind::Timeout {
                                    ref mut claimed_by_worker,
                                    ..
                                } = reqs.as_mut_slice()[idx].kind
                                {
                                    *claimed_by_worker = true;
                                }
                                if Some(reqs.as_slice()[idx].req_id) == executing_req_id {
                                    reqs.as_mut_slice()[idx].work_id = None;
                                }
                                idx += 1;
                                continue;
                            }
                        }
                    }
                    if let Some(mut t_entry) = reqs.remove(idx) {
                        if Some(t_entry.req_id) == executing_req_id {
                            t_entry.work_id = None;
                        }
                        let mut timeout_res = IORING_ERR_ETIME;
                        let target_entry = match t_entry.kind {
                            AsyncReqKind::Timeout {
                                linked_target_id: Some(tid),
                                ..
                            } => {
                                if let Some(pos) =
                                    reqs.as_slice().iter().position(|r| r.req_id == tid)
                                {
                                    // Do not cancel an `io-wq` request or active/pending multishot
                                    // request that has already committed to executing I/O; let its
                                    // in-progress shot finish cleanly (stopping after this shot).
                                    match reqs.as_mut_slice()[pos].kind {
                                        AsyncReqKind::IoWq {
                                            running: true,
                                            ref mut cancel_if_blocked,
                                            ..
                                        } => {
                                            *cancel_if_blocked = true;
                                            reqs.as_mut_slice()[pos].linked_timeout_id = None;
                                            timeout_res = IORING_ERR_ECANCELED;
                                            None
                                        }
                                        AsyncReqKind::MultishotAccept {
                                            shot_in_progress,
                                            pending_cqe,
                                            ref mut cancel_pending,
                                            ref mut notify_pending,
                                            ..
                                        }
                                        | AsyncReqKind::MultishotRecv {
                                            shot_in_progress,
                                            pending_cqe,
                                            ref mut cancel_pending,
                                            ref mut notify_pending,
                                            ..
                                        } if shot_in_progress || pending_cqe.is_some() => {
                                            *cancel_pending = true;
                                            *notify_pending = true;
                                            reqs.as_mut_slice()[pos].linked_timeout_id = None;
                                            timeout_res = IORING_ERR_ECANCELED;
                                            None
                                        }
                                        _ => {
                                            let mut target = reqs.remove(pos);
                                            if let Some(ref mut t) = target {
                                                t.linked_timeout_id = None;
                                            }
                                            target
                                        }
                                    }
                                } else {
                                    // Parent already won completion and was removed from `reqs`.
                                    timeout_res = IORING_ERR_ECANCELED;
                                    None
                                }
                            }
                            _ => None,
                        };
                        expired = Some((t_entry, target_entry, timeout_res));
                        break;
                    }
                }
                idx += 1;
            }
        }
        let Some((t_entry, target_opt, timeout_res)) = expired else {
            break;
        };
        if let Some(target) = target_opt {
            finalize_removed_async_req(state, target, IORING_ERR_ECANCELED, 0);
        }
        finalize_removed_async_req(state, t_entry, timeout_res, 0);
        total_expired += 1;
    }
    total_expired
}

/// Cancel all io_uring async requests, deferred chains, provided buffers, and
/// ring SQPOLL/ring state belonging to a process that is committing `execve`.
///
/// Called from `exec.rs` immediately after `mm_exec_gen` has been incremented
/// (and outside `proc.lock()`) so pre-exec multishot accept/recv/io-wq work
/// cannot inject file descriptors or copy into the post-exec process image.
pub(super) fn cancel_io_uring_for_exec(
    pid: crate::process::ProcessId,
    old_mm_ptr: usize,
    old_mm_exec_gen: u64,
) {
    let mut rings: mm::AdmittedVec<Arc<IoUringState>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    {
        let reg = IO_URING_RINGS.lock();
        for (_, weak) in reg.iter() {
            if let Some(st) = weak.upgrade() {
                let _ = rings.try_push(st);
            }
        }
    }

    for state in rings.as_slice() {
        let ring_owned_by_exec = state.owner.as_ref().is_some_and(|o| {
            o.pid == pid
                || (old_mm_ptr != 0 && o.mm_ptr == old_mm_ptr && o.mm_exec_gen == old_mm_exec_gen)
        });
        if ring_owned_by_exec {
            state.disabled.store(true, Ordering::Release);
            if let Some(ref ctrl) = state.sqpoll_ctrl {
                ctrl.closing.store(true, Ordering::Release);
                ctrl.waitq.wake_all();
            }
            if let Some(handle) = state.sqpoll_handle.lock().take() {
                if current_pid() != Some(handle.pid()) {
                    let _ = crate::kthread::kthread_stop(handle);
                } else {
                    drop(handle);
                }
            }
        }

        // Purge any provided buffer groups or pbuf rings registered by the pre-exec mm.
        state
            .provided_buffers
            .lock()
            .purge_owner_mm(pid, old_mm_ptr);

        // Drop any queued deferred link chains owned by the exec'ing process.
        {
            let mut chains = state.pending_deferred_chains.lock();
            let mut idx = 0usize;
            while idx < chains.len() {
                let matches = ring_owned_by_exec
                    || chains.as_slice()[idx].0.owner.as_ref().is_some_and(|o| {
                        o.pid == pid
                            || (old_mm_ptr != 0
                                && o.mm_ptr == old_mm_ptr
                                && o.mm_exec_gen == old_mm_exec_gen)
                    });
                if matches {
                    if let Some((dropped_chain, _)) = chains.remove(idx) {
                        drop(dropped_chain);
                        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(
                                state.id,
                            ));
                        }
                        continue;
                    }
                }
                idx += 1;
            }
        }

        // Cancel all matching async requests on this ring, waiting briefly for
        // any nonblocking in-flight multishot shot to exit before exec returns.
        // Only an actual scheduling retry consumes the retry budget. Bound
        // the sweep by the existing request generation, independently of
        // concurrent submissions from other owners.
        let before = NEXT_ASYNC_REQ_ID.load(Ordering::Acquire);
        let mut retries = 64;
        loop {
            let mut removed_one: Option<AsyncReqEntry> = None;
            let mut saw_in_progress = false;
            {
                let mut reqs = state.async_reqs.lock();
                let mut idx = 0usize;
                while idx < reqs.len() {
                    if reqs.as_slice()[idx].req_id >= before {
                        idx += 1;
                        continue;
                    }
                    let matches = ring_owned_by_exec
                        || match reqs.as_slice()[idx].kind {
                            AsyncReqKind::MultishotAccept { ref owner, .. }
                            | AsyncReqKind::MultishotRecv { ref owner, .. } => {
                                owner.pid == pid
                                    || (old_mm_ptr != 0
                                        && owner.mm_ptr == old_mm_ptr
                                        && owner.mm_exec_gen == old_mm_exec_gen)
                            }
                            AsyncReqKind::IoWq { submitter, .. } => {
                                submitter.is_some_and(|(owner, mm, gen)| {
                                    owner == pid
                                        || (old_mm_ptr != 0
                                            && mm == old_mm_ptr
                                            && gen == old_mm_exec_gen)
                                })
                            }
                            _ => false,
                        };
                    if !matches {
                        idx += 1;
                        continue;
                    }
                    let in_progress = match reqs.as_mut_slice()[idx].kind {
                        AsyncReqKind::Timeout {
                            claimed_by_worker: true,
                            ..
                        } => true,
                        AsyncReqKind::MultishotAccept {
                            shot_in_progress,
                            ref mut cancel_pending,
                            ref mut notify_pending,
                            ..
                        }
                        | AsyncReqKind::MultishotRecv {
                            shot_in_progress,
                            ref mut cancel_pending,
                            ref mut notify_pending,
                            ..
                        } if shot_in_progress => {
                            *cancel_pending = true;
                            *notify_pending = true;
                            true
                        }
                        AsyncReqKind::IoWq {
                            running: true,
                            ref mut cancel_if_blocked,
                            ..
                        } => {
                            *cancel_if_blocked = true;
                            true
                        }
                        _ => false,
                    };
                    if in_progress {
                        saw_in_progress = true;
                        idx += 1;
                        continue;
                    }
                    if let Some(entry) = reqs.remove(idx) {
                        removed_one = Some(entry);
                        break;
                    }
                    idx += 1;
                }
            }
            if let Some(entry) = removed_one {
                if let AsyncReqKind::MultishotAccept {
                    pending_cqe: Some(pending),
                    ref owner,
                    ..
                } = entry.kind
                {
                    if pending.res >= 0 {
                        if let Some(expected_cap_id) = pending.accept_cap_id {
                            owner.close_fd_if_cap_matches(pending.res, expected_cap_id);
                        }
                    }
                }
                finalize_removed_async_req(state, entry, IORING_ERR_ECANCELED, 0);
                continue;
            }
            if !saw_in_progress || retries == 0 {
                break;
            }
            retries -= 1;
            crate::scheduler_hook::force_reschedule();
        }
    }
}

/// Check both armed async polls and expired timeouts on `state`.
fn check_async_polls_and_timeouts(state: &IoUringState) -> usize {
    let p = check_async_polls(state);
    let t = check_async_timeouts(state);
    p + t
}

/// Return the earliest monotonic deadline (ns) among armed timeouts on `state`.
fn next_async_timeout_deadline(state: &IoUringState) -> Option<u64> {
    let reqs = state.async_reqs.lock();
    let mut earliest: Option<u64> = None;
    for req in reqs.as_slice() {
        if let AsyncReqKind::Timeout {
            deadline_ns,
            claimed_by_worker: false,
            ..
        } = req.kind
        {
            earliest = Some(match earliest {
                Some(cur) => cur.min(deadline_ns),
                None => deadline_ns,
            });
        }
    }
    earliest
}

/// Execute `IORING_OP_POLL_REMOVE`, `IORING_OP_TIMEOUT_REMOVE`, or
/// `IORING_OP_ASYNC_CANCEL` against `state.async_reqs`.
fn cancel_async_reqs(state: &IoUringState, sqe: &IoUringSqe) -> SyscallResult {
    let (filter_poll_only, filter_timeout_only, cancel_all, match_fd, match_any, match_fixed) =
        match sqe.opcode {
            IORING_OP_POLL_REMOVE => {
                if sqe.op_flags != 0 {
                    return Err(SyscallError::EINVAL);
                }
                (true, false, false, false, false, false)
            }
            IORING_OP_TIMEOUT_REMOVE => {
                if sqe.op_flags != 0 {
                    return Err(SyscallError::EINVAL);
                }
                (false, true, false, false, false, false)
            }
            IORING_OP_ASYNC_CANCEL => {
                if (sqe.op_flags & !IORING_ASYNC_CANCEL_SUPPORTED_FLAGS) != 0 {
                    return Err(SyscallError::EINVAL);
                }
                (
                    false,
                    false,
                    (sqe.op_flags & IORING_ASYNC_CANCEL_ALL) != 0,
                    (sqe.op_flags & IORING_ASYNC_CANCEL_FD) != 0,
                    (sqe.op_flags & IORING_ASYNC_CANCEL_ANY) != 0,
                    (sqe.op_flags & IORING_ASYNC_CANCEL_FD_FIXED) != 0,
                )
            }
            _ => return Err(SyscallError::EINVAL),
        };

    let mut canceled: mm::AdmittedVec<AsyncReqEntry> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut saw_running = false;
    {
        let mut reqs = state.async_reqs.lock();
        let mut idx = 0usize;
        while idx < reqs.len() {
            let entry = &reqs.as_slice()[idx];
            let kind_ok = if filter_poll_only {
                matches!(entry.kind, AsyncReqKind::Poll { .. })
            } else if filter_timeout_only {
                matches!(entry.kind, AsyncReqKind::Timeout { .. })
            } else {
                true
            };
            let target_ok = if match_any {
                true
            } else if match_fd {
                match entry.kind {
                    AsyncReqKind::Poll { fd, fixed, .. } | AsyncReqKind::IoWq { fd, fixed, .. } => {
                        fd == sqe.fd && fixed == match_fixed
                    }
                    AsyncReqKind::MultishotAccept { fd, .. }
                    | AsyncReqKind::MultishotRecv { fd, .. } => fd == sqe.fd && !match_fixed,
                    AsyncReqKind::Timeout { .. } => false,
                }
            } else {
                entry.user_data == sqe.addr
            };
            if kind_ok && target_ok {
                let busy_multishot = match reqs.as_mut_slice()[idx].kind {
                    AsyncReqKind::MultishotAccept {
                        shot_in_progress,
                        pending_cqe,
                        ref mut cancel_pending,
                        ref mut notify_pending,
                        ..
                    }
                    | AsyncReqKind::MultishotRecv {
                        shot_in_progress,
                        pending_cqe,
                        ref mut cancel_pending,
                        ref mut notify_pending,
                        ..
                    } if shot_in_progress || pending_cqe.is_some() => {
                        *cancel_pending = true;
                        *notify_pending = true;
                        true
                    }
                    _ => false,
                };
                if busy_multishot
                    || matches!(
                        reqs.as_slice()[idx].kind,
                        AsyncReqKind::IoWq { running: true, .. }
                            | AsyncReqKind::Timeout {
                                claimed_by_worker: true,
                                ..
                            }
                    )
                {
                    saw_running = true;
                    idx += 1;
                    if !cancel_all {
                        break;
                    }
                    continue;
                }
                // Reserve capacity BEFORE removing from `reqs` so allocation failure
                // never drops a live request without finalizing it.
                if canceled.try_reserve(1).is_err() {
                    break;
                }
                if let Some(removed) = reqs.remove(idx) {
                    if let Err((_, restored)) = canceled.try_push(removed) {
                        let _ = reqs.try_push(restored);
                        break;
                    }
                    if !cancel_all {
                        break;
                    }
                    continue;
                }
            }
            idx += 1;
        }
    }

    let count = canceled.len();
    if count == 0 {
        return if saw_running {
            Err(SyscallError::EALREADY)
        } else {
            Err(SyscallError::ENOENT)
        };
    }
    for entry in canceled.into_iter() {
        finalize_removed_async_req(state, entry, IORING_ERR_ECANCELED, 0);
    }
    if cancel_all {
        Ok(count)
    } else {
        Ok(0)
    }
}

/// Parse a Linux `struct __kernel_timespec` from user memory (either current
/// process or via `owner_ctx` remote VM helper) and compute its monotonic deadline.
fn parse_timeout_deadline_ns(
    owner_ctx: Option<&IoUringOwnerCtx>,
    sqe: &IoUringSqe,
) -> Result<u64, SyscallError> {
    if sqe.len != 1 || sqe.addr == 0 {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.op_flags & !IORING_TIMEOUT_ABS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut ts_raw = [0u8; 16];
    if let Some(owner) = owner_ctx {
        owner.copy_from_user_bytes(sqe.addr as usize, &mut ts_raw)?;
    } else {
        copy_from_user(&mut ts_raw, sqe.addr as *const u8)?;
    }
    let tv_sec = i64::from_ne_bytes([
        ts_raw[0], ts_raw[1], ts_raw[2], ts_raw[3], ts_raw[4], ts_raw[5], ts_raw[6], ts_raw[7],
    ]);
    let tv_nsec = i64::from_ne_bytes([
        ts_raw[8], ts_raw[9], ts_raw[10], ts_raw[11], ts_raw[12], ts_raw[13], ts_raw[14],
        ts_raw[15],
    ]);
    if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
        return Err(SyscallError::EINVAL);
    }
    let req_ns = (tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(tv_nsec as u64);
    let now_mono = crate::time::monotonic_ns();
    if (sqe.op_flags & IORING_TIMEOUT_ABS) != 0 {
        Ok(req_ns)
    } else {
        Ok(now_mono.saturating_add(req_ns))
    }
}

/// Outcome of attempting to arm `IORING_OP_TIMEOUT` or `IORING_OP_LINK_TIMEOUT`.
enum TimeoutArmOutcome {
    /// Armed asynchronously in `state.async_reqs` with assigned `req_id`.
    Armed(u64),
    /// Deadline already elapsed immediately (`-ETIME` / cancel linked target).
    ImmediateTimeout,
    /// `LINK_TIMEOUT`'s parent async request already completed (`-ECANCELED`).
    LinkedTargetGone,
}

/// Arm an asynchronous `IORING_OP_TIMEOUT` or `IORING_OP_LINK_TIMEOUT` in
/// `state.async_reqs` and schedule its `Workqueue` delayed timer callback.
fn arm_async_timeout(
    state: &IoUringState,
    sqe: &IoUringSqe,
    linked_target_id: Option<u64>,
    owner_ctx: Option<&IoUringOwnerCtx>,
    deferred_chain: &mut Option<DeferredLinkChain>,
) -> Result<TimeoutArmOutcome, SyscallError> {
    let deadline_ns = parse_timeout_deadline_ns(owner_ctx, sqe)?;
    let now_ns = crate::time::monotonic_ns();
    if now_ns >= deadline_ns {
        return Ok(TimeoutArmOutcome::ImmediateTimeout);
    }
    let req_id = next_async_req_id()?;
    let target_events = if linked_target_id.is_some() {
        0
    } else {
        sqe.off.min(u64::from(u32::MAX)) as u32
    };
    // Reserve inflight count before publishing into `async_reqs`.
    state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::EAGAIN)?;

    // Publish into `state.async_reqs`, snapshot `start_cq_seq`, and verify/attach
    // `linked_target_id` under the SAME `async_reqs` lock so count-based timeout
    // baselines are strictly serialized with `complete_count_reached_timeouts`.
    let push_res: Result<bool, SyscallError> = {
        let mut reqs = state.async_reqs.lock();
        let start_cq_seq = state.cq_posted_seq.load(Ordering::Acquire);
        let target_pos = if let Some(tid) = linked_target_id {
            reqs.as_slice().iter().position(|r| r.req_id == tid)
        } else {
            None
        };
        if linked_target_id.is_some() && target_pos.is_none() {
            Ok(false)
        } else if reqs.len() >= IORING_MAX_ASYNC_REQS {
            Err(SyscallError::ENOMEM)
        } else {
            let entry = AsyncReqEntry {
                req_id,
                user_data: sqe.user_data,
                kind: AsyncReqKind::Timeout {
                    deadline_ns,
                    start_cq_seq,
                    target_events,
                    linked_target_id,
                    timer_gen: 0,
                    claimed_by_worker: false,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: deferred_chain.take(),
            };
            match reqs.try_push(entry) {
                Ok(()) => {
                    if let Some(pos) = target_pos {
                        reqs.as_mut_slice()[pos].linked_timeout_id = Some(req_id);
                    }
                    Ok(true)
                }
                Err((_, failed)) => {
                    *deferred_chain = failed.deferred_chain;
                    Err(SyscallError::ENOMEM)
                }
            }
        }
    };
    match push_res {
        Ok(true) => {}
        Ok(false) => {
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            return Ok(TimeoutArmOutcome::LinkedTargetGone);
        }
        Err(err) => {
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            return Err(err);
        }
    }

    let delay_ms = deadline_ns.saturating_sub(now_ns).saturating_add(999_999) / 1_000_000;
    let schedule_err: Option<SyscallError> = if let Some(wq) = io_uring_ctrl_wq() {
        let inserted = IO_URING_TIMEOUT_JOBS
            .lock()
            .try_insert(req_id, state.id)
            .is_ok();
        if !inserted {
            Some(SyscallError::ENOMEM)
        } else {
            match wq.queue_delayed_work(io_uring_timeout_work, req_id as usize, delay_ms.max(1)) {
                Ok(wid) => {
                    let keep_timer = {
                        let mut reqs = state.async_reqs.lock();
                        if let Some(entry) =
                            reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id)
                        {
                            // Only store `wid` if `io_uring_timeout_work` has NOT already
                            // started firing (`timer_gen == 0`), avoiding any race where
                            // we overwrite the cleared handle of an executing callback.
                            if matches!(entry.kind, AsyncReqKind::Timeout { timer_gen: 0, .. }) {
                                entry.work_id = Some(wid);
                            }
                            true
                        } else {
                            false
                        }
                    };
                    if !keep_timer {
                        let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&req_id);
                        let _ = wq.cancel_work_sync(wid);
                    }
                    None
                }
                Err(_) => {
                    let _ = IO_URING_TIMEOUT_JOBS.lock().remove(&req_id);
                    Some(SyscallError::EAGAIN)
                }
            }
        }
    } else {
        Some(SyscallError::EAGAIN)
    };

    if let Some(err) = schedule_err {
        // Roll back the unpublished timer entry so an idle ring never strands a timeout.
        let removed = {
            let mut reqs = state.async_reqs.lock();
            if let Some(pos) = reqs.as_slice().iter().position(|r| r.req_id == req_id) {
                if let Some(tid) = linked_target_id {
                    if let Some(target) = reqs.as_mut_slice().iter_mut().find(|r| r.req_id == tid) {
                        if target.linked_timeout_id == Some(req_id) {
                            target.linked_timeout_id = None;
                        }
                    }
                }
                reqs.remove(pos)
            } else {
                None
            }
        };
        if let Some(entry) = removed {
            *deferred_chain = entry.deferred_chain;
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            return Err(err);
        }
    }

    Ok(TimeoutArmOutcome::Armed(req_id))
}

/// Bounded BFS checking whether `start` (or any `io_uring` transitively polled
/// by `start`) already polls `target_ring_id`, preventing self-polls and cycles.
fn uring_poll_reaches(start: &IoUringState, target_ring_id: u64) -> bool {
    if start.id == target_ring_id {
        return true;
    }
    let mut visited = [0u64; 64];
    let mut visited_len = 1usize;
    visited[0] = start.id;
    let mut queue = [0u64; 64];
    let mut q_head = 0usize;
    let mut q_tail = 1usize;
    queue[0] = start.id;

    while q_head < q_tail {
        let cur_id = queue[q_head];
        q_head += 1;
        let cur_state = if cur_id == start.id {
            None
        } else {
            let rings = IO_URING_RINGS.lock();
            rings.get(&cur_id).and_then(|w| w.upgrade())
        };
        let state_ref: &IoUringState = match cur_state.as_deref() {
            Some(s) => s,
            None if cur_id == start.id => start,
            None => continue,
        };
        let mut neighbors = [0u64; 32];
        let mut n_len = 0usize;
        {
            let reqs = state_ref.async_reqs.lock();
            for req in reqs.as_slice() {
                if let AsyncReqKind::Poll {
                    wait_key: Some(crate::wait_key::WaitKey::IoUring(next_id)),
                    ..
                } = req.kind
                {
                    if next_id == target_ring_id {
                        return true;
                    }
                    if n_len >= neighbors.len() {
                        // Fail closed when the neighbor buffer saturates so an
                        // omitted branch cannot hide a ring-to-ring cycle.
                        return true;
                    }
                    neighbors[n_len] = next_id;
                    n_len += 1;
                }
            }
        }
        for &next_id in &neighbors[..n_len] {
            if visited[..visited_len].contains(&next_id) {
                continue;
            }
            if visited_len >= visited.len() || q_tail >= queue.len() {
                return true;
            }
            visited[visited_len] = next_id;
            visited_len += 1;
            queue[q_tail] = next_id;
            q_tail += 1;
        }
    }
    false
}

/// Outcome of attempting to arm `IORING_OP_POLL_ADD`.
enum PollAddOutcome {
    /// Already ready synchronously (oneshot, non-`IOSQE_ASYNC`): immediate CQE.
    Immediate(i32, u32),
    /// Armed asynchronously in `state.async_reqs` with assigned `req_id`.
    Armed(u64),
}

fn arm_async_poll_add(
    state: &IoUringState,
    sqe: &IoUringSqe,
    fixed: bool,
    force_async: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    deferred_chain: &mut Option<DeferredLinkChain>,
) -> Result<PollAddOutcome, SyscallError> {
    if (sqe.len & !IORING_POLL_ADD_MULTI) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let multishot = (sqe.len & IORING_POLL_ADD_MULTI) != 0;
    let mask = (sqe.op_flags & 0xffff) as i16;
    let watch = mask | crate::poll::POLLERR | crate::poll::POLLHUP;
    let fixed_desc = if fixed {
        Some(clone_registered_file(state, sqe.fd)?)
    } else {
        None
    };
    let (kind, file) = if let Some(owner) = owner_ctx {
        owner.classify_fd(sqe.fd, fixed_desc)?
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let (k, f) = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let desc = match fixed_desc {
                Some(d) => d,
                None => proc
                    .get_fd(sqe.fd)
                    .ok_or(SyscallError::EBADF)?
                    .try_clone_box()
                    .map_err(|_| SyscallError::ENOMEM)?,
            };
            let k = super::poll::poll_classify_ops(&proc, &*desc);
            if matches!(k, super::poll::FdKind::Nval | super::poll::FdKind::Skip) {
                return Err(SyscallError::EBADF);
            }
            Ok((k, desc))
        })
        .ok_or(SyscallError::ESRCH)??;
        (k, f)
    };

    let is_ring_target = file.as_any().is::<IoUringFile>();

    // Fast path for non-multishot, non-IOSQE_ASYNC already-ready descriptors
    // (still reject ring-to-ring cycles before probing or arming).
    if !is_ring_target && !multishot && !force_async {
        let revents = super::poll::poll_probe(&kind) & watch;
        if revents != 0 {
            drop(file);
            return Ok(PollAddOutcome::Immediate((revents as u16) as i32, 0));
        }
    }

    let req_id = next_async_req_id()?;
    let wait_key = kind.wait_key();
    let kind_arc = Arc::try_new(kind).map_err(|_| SyscallError::ENOMEM)?;

    // For ring-to-ring polls, hold `IO_URING_RING_POLL_LOCK` across BOTH cycle
    // detection and publication into `state.async_reqs` so concurrent mutually
    // polling submissions cannot race and create an `Arc<IoUringState>` cycle.
    let _ring_poll_guard = if is_ring_target {
        let g = IO_URING_RING_POLL_LOCK.lock();
        if let Some(target_ring) = file.as_any().downcast_ref::<IoUringFile>() {
            if uring_poll_reaches(&target_ring.state, state.id) {
                drop(g);
                drop(file);
                return Err(SyscallError::EINVAL);
            }
        }
        if !multishot && !force_async {
            let revents = super::poll::poll_probe(&kind_arc) & watch;
            if revents != 0 {
                drop(g);
                drop(file);
                return Ok(PollAddOutcome::Immediate((revents as u16) as i32, 0));
            }
        }
        Some(g)
    } else {
        None
    };

    state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::EAGAIN)?;

    // Register wait-key subscription BEFORE re-probing (Dekker pairing with `notify_wait_key`).
    let _ = io_uring_ctrl_wq();
    crate::wait_key::inc_active_io_uring_polls();
    if let Some(wk) = wait_key {
        if !register_uring_poll_sub(wk, state.id) {
            drop(_ring_poll_guard);
            crate::wait_key::dec_active_io_uring_polls();
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            drop(file);
            return Err(SyscallError::ENOMEM);
        }
    }

    let push_res = {
        let mut reqs = state.async_reqs.lock();
        if reqs.len() >= IORING_MAX_ASYNC_REQS {
            Err((SyscallError::ENOMEM, file))
        } else {
            let entry = AsyncReqEntry {
                req_id,
                user_data: sqe.user_data,
                kind: AsyncReqKind::Poll {
                    fd: sqe.fd,
                    fixed,
                    watch_mask: watch,
                    multishot,
                    notify_pending: true,
                    kind: Arc::clone(&kind_arc),
                    file: Some(file),
                    wait_key,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: deferred_chain.take(),
            };
            if let Err((_, e)) = reqs.try_push(entry) {
                *deferred_chain = e.deferred_chain;
                let mut f_opt = None;
                if let AsyncReqKind::Poll { file, .. } = e.kind {
                    f_opt = file;
                }
                Err((SyscallError::ENOMEM, f_opt.unwrap()))
            } else {
                Ok(())
            }
        }
    };
    drop(_ring_poll_guard);
    if let Err((err, file)) = push_res {
        crate::wait_key::dec_active_io_uring_polls();
        if let Some(wk) = wait_key {
            unregister_uring_poll_sub(wk, state.id);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
        drop(file);
        return Err(err);
    }

    // Re-probe after arming subscription to close any lost-wakeup race.
    if super::poll::poll_probe(&kind_arc) & watch != 0 {
        if let Some(wq) = io_uring_ctrl_wq() {
            if state
                .poll_recheck_queued
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if wq
                    .queue_work(io_uring_poll_recheck_work, state.id as usize)
                    .is_err()
                {
                    state.poll_recheck_queued.store(false, Ordering::Release);
                    check_async_polls(state);
                }
            }
        } else {
            check_async_polls(state);
        }
    }

    Ok(PollAddOutcome::Armed(req_id))
}

fn validate_multishot_accept_sqe(
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
) -> Result<(), SyscallError> {
    if fixed || buf_select {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.ioprio & !IORING_ACCEPT_MULTISHOT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if sqe.addr != 0 || sqe.off != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.op_flags & !(SOCK_CLOEXEC | SOCK_NONBLOCK)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

fn validate_multishot_recv_sqe(
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
) -> Result<(), SyscallError> {
    if fixed || !buf_select {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.ioprio & !IORING_RECV_MULTISHOT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if sqe.addr != 0 || sqe.len != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.op_flags & MSG_PEEK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (sqe.op_flags & !(MSG_DONTWAIT | MSG_TRUNC)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

fn classify_socket_fd_for_multishot(
    fd: i32,
    owner_ctx: Option<&IoUringOwnerCtx>,
) -> Result<
    (
        super::poll::FdKind,
        Arc<FileDescriptor>,
        Option<cap::CapEntry>,
        IoUringOwnerCtx,
        bool,
    ),
    SyscallError,
> {
    let owner = match owner_ctx {
        Some(o) => o.clone(),
        None => IoUringOwnerCtx::capture_current().ok_or(SyscallError::ESRCH)?,
    };
    let (kind, file, cap_entry) = owner.classify_fd_with_cap(fd, None)?;
    let is_stream = match &kind {
        super::poll::FdKind::Socket { socket_id, .. } => net::socket_table()
            .get(*socket_id)
            .is_some_and(|s| s.ty == net::SocketType::Stream),
        super::poll::FdKind::UnixSocket { unix_id, .. } => {
            crate::unix_socket::get_unix_socket(*unix_id)
                .is_some_and(|s| s.ty != crate::unix_socket::UnixSockType::Dgram)
        }
        super::poll::FdKind::NetlinkSocket { .. } | super::poll::FdKind::PacketSocket { .. } => {
            false
        }
        super::poll::FdKind::Dyn { .. }
            if file.as_any().is::<super::vsock_sock::VsockSocketFile>() =>
        {
            true
        }
        _ => {
            drop(file);
            return Err(SyscallError::ENOTSOCK);
        }
    };
    let file_arc = Arc::try_new(file).map_err(|_| SyscallError::ENOMEM)?;
    Ok((kind, file_arc, cap_entry, owner, is_stream))
}

fn arm_async_multishot_accept(
    state: &IoUringState,
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    deferred_chain: &mut Option<DeferredLinkChain>,
) -> Result<u64, SyscallError> {
    validate_multishot_accept_sqe(sqe, fixed, buf_select)?;
    let (kind, file, cap_entry, owner, is_stream) =
        classify_socket_fd_for_multishot(sqe.fd, owner_ctx)?;
    if !is_stream {
        drop(file);
        return Err(SyscallError::EOPNOTSUPP);
    }
    let req_id = next_async_req_id()?;
    let wait_key = kind.wait_key();
    let kind_arc = Arc::try_new(kind).map_err(|_| SyscallError::ENOMEM)?;

    state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::EAGAIN)?;
    let _ = io_uring_ctrl_wq();
    crate::wait_key::inc_active_io_uring_polls();
    if let Some(wk) = wait_key {
        if !register_uring_poll_sub(wk, state.id) {
            crate::wait_key::dec_active_io_uring_polls();
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            drop(file);
            return Err(SyscallError::ENOMEM);
        }
    }

    let push_res = {
        let mut reqs = state.async_reqs.lock();
        if reqs.len() >= IORING_MAX_ASYNC_REQS {
            Err((SyscallError::ENOMEM, file))
        } else {
            let entry = AsyncReqEntry {
                req_id,
                user_data: sqe.user_data,
                kind: AsyncReqKind::MultishotAccept {
                    fd: sqe.fd,
                    accept_flags: sqe.op_flags as i32,
                    notify_pending: true,
                    shot_in_progress: false,
                    cancel_pending: false,
                    pending_cqe: None,
                    cap_entry,
                    kind: Arc::clone(&kind_arc),
                    file: Some(file),
                    wait_key,
                    owner,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: deferred_chain.take(),
            };
            if let Err((_, e)) = reqs.try_push(entry) {
                *deferred_chain = e.deferred_chain;
                let mut f_opt = None;
                if let AsyncReqKind::MultishotAccept { file, .. } = e.kind {
                    f_opt = file;
                }
                Err((SyscallError::ENOMEM, f_opt.unwrap()))
            } else {
                Ok(())
            }
        }
    };
    if let Err((err, file)) = push_res {
        crate::wait_key::dec_active_io_uring_polls();
        if let Some(wk) = wait_key {
            unregister_uring_poll_sub(wk, state.id);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
        drop(file);
        return Err(err);
    }

    let _ = check_async_multishot_ops(state);
    Ok(req_id)
}

fn arm_async_multishot_recv(
    state: &IoUringState,
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    deferred_chain: &mut Option<DeferredLinkChain>,
) -> Result<u64, SyscallError> {
    validate_multishot_recv_sqe(sqe, fixed, buf_select)?;
    let (kind, file, cap_entry, owner, is_stream) =
        classify_socket_fd_for_multishot(sqe.fd, owner_ctx)?;
    let req_id = next_async_req_id()?;
    let wait_key = kind.wait_key();
    let kind_arc = Arc::try_new(kind).map_err(|_| SyscallError::ENOMEM)?;

    state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::EAGAIN)?;
    let _ = io_uring_ctrl_wq();
    crate::wait_key::inc_active_io_uring_polls();
    if let Some(wk) = wait_key {
        if !register_uring_poll_sub(wk, state.id) {
            crate::wait_key::dec_active_io_uring_polls();
            if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                state.wake_sqpoll();
            }
            drop(file);
            return Err(SyscallError::ENOMEM);
        }
    }

    let push_res = {
        let mut reqs = state.async_reqs.lock();
        if reqs.len() >= IORING_MAX_ASYNC_REQS {
            Err((SyscallError::ENOMEM, file))
        } else {
            let entry = AsyncReqEntry {
                req_id,
                user_data: sqe.user_data,
                kind: AsyncReqKind::MultishotRecv {
                    fd: sqe.fd,
                    recv_flags: sqe.op_flags as i32,
                    bgid: sqe.buf_index,
                    is_stream,
                    notify_pending: true,
                    shot_in_progress: false,
                    cancel_pending: false,
                    pending_cqe: None,
                    cap_entry,
                    kind: Arc::clone(&kind_arc),
                    file: Some(file),
                    wait_key,
                    owner,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: deferred_chain.take(),
            };
            if let Err((_, e)) = reqs.try_push(entry) {
                *deferred_chain = e.deferred_chain;
                let mut f_opt = None;
                if let AsyncReqKind::MultishotRecv { file, .. } = e.kind {
                    f_opt = file;
                }
                Err((SyscallError::ENOMEM, f_opt.unwrap()))
            } else {
                Ok(())
            }
        }
    };
    if let Err((err, file)) = push_res {
        crate::wait_key::dec_active_io_uring_polls();
        if let Some(wk) = wait_key {
            unregister_uring_poll_sub(wk, state.id);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
        drop(file);
        return Err(err);
    }

    let _ = check_async_multishot_ops(state);
    Ok(req_id)
}

/// Dispatch queued `io-wq` jobs waiting in `state.pending_iowq` whenever a
/// per-ring `iowq_max_workers` slot is available.
fn pump_pending_iowq_jobs(state: &IoUringState) {
    let Some(wq) = io_uring_wq() else {
        return;
    };
    loop {
        if state.closing.load(Ordering::Acquire) {
            break;
        }
        if state.pending_iowq.lock().is_empty() {
            break;
        }
        let max_workers = state.iowq_max_workers.lock()[0].max(1);
        if state
            .iowq_inflight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                (c < max_workers).then_some(c + 1)
            })
            .is_err()
        {
            break;
        }
        let req_id = {
            let mut q = state.pending_iowq.lock();
            if q.is_empty() {
                None
            } else {
                q.remove(0)
            }
        };
        let Some(req_id) = req_id else {
            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
            break;
        };
        let marked = {
            let mut jobs = IO_URING_WQ_JOBS.lock();
            if let Some(job) = jobs.get_mut(&req_id) {
                job.slot_acquired = true;
                true
            } else {
                false
            }
        };
        if !marked {
            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
            continue;
        }
        match wq.queue_work(io_uring_iowq_run_job, req_id as usize) {
            Ok(wid) => {
                let mut reqs = state.async_reqs.lock();
                if let Some(entry) = reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id) {
                    // A stream may already be parked or on its next attempt.
                    // Cancellation removes the unique job, so late callbacks
                    // safely return without synchronously joining a stale ID.
                    if !matches!(
                        entry.kind,
                        AsyncReqKind::IoWq {
                            wait_key: Some(_),
                            ..
                        }
                    ) {
                        entry.work_id = Some(wid);
                    }
                }
            }
            Err(_) => {
                // Requeue backpressure: release slot without recursive pump and fail cleanly.
                let removed = {
                    let mut reqs = state.async_reqs.lock();
                    reqs.as_slice()
                        .iter()
                        .position(|r| r.req_id == req_id)
                        .and_then(|pos| reqs.remove(pos))
                };
                let removed_job = IO_URING_WQ_JOBS.lock().remove(&req_id);
                if let Some(mut job) = removed_job {
                    if let Some((bgid, buf)) = job.picked_buf.take() {
                        restore_provided_or_pbuf_ring(state, bgid, buf);
                    }
                    let had_slot = job.slot_acquired;
                    job.slot_acquired = false;
                    drop(job);
                    if had_slot {
                        state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                if let Some(entry) = removed {
                    finalize_removed_async_req(state, entry, SyscallError::EAGAIN as i32, 0);
                }
                // If no other worker remains active on this ring, drain any
                // remaining queued jobs cleanly with `-EAGAIN` instead of stranding them.
                if state.iowq_inflight.load(Ordering::Acquire) == 0 {
                    loop {
                        let next_id = {
                            let mut q = state.pending_iowq.lock();
                            if q.is_empty() {
                                None
                            } else {
                                q.remove(0)
                            }
                        };
                        let Some(pid_req) = next_id else {
                            break;
                        };
                        let rem_entry = {
                            let mut reqs = state.async_reqs.lock();
                            reqs.as_slice()
                                .iter()
                                .position(|r| r.req_id == pid_req)
                                .and_then(|pos| reqs.remove(pos))
                        };
                        if let Some(e) = rem_entry {
                            finalize_removed_async_req(state, e, SyscallError::EAGAIN as i32, 0);
                        }
                    }
                }
                break;
            }
        }
    }
}

/// Import a user `iovec` array at submission time so `IORING_FEAT_SUBMIT_STABLE`
/// holds for both direct `io-wq` jobs and deferred linked successors.
fn import_sqe_iovecs(
    sqe: &IoUringSqe,
    owner_ctx: Option<&IoUringOwnerCtx>,
) -> Result<Option<mm::AdmittedVec<(usize, usize)>>, SyscallError> {
    if !matches!(sqe.opcode, IORING_OP_READV | IORING_OP_WRITEV) {
        return Ok(None);
    }
    let iov_cnt = sqe.len as usize;
    if iov_cnt > 1024 {
        return Err(SyscallError::EINVAL);
    }
    let mut vecs: mm::AdmittedVec<(usize, usize)> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    if iov_cnt > 0 {
        vecs.try_reserve(iov_cnt)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    for i in 0..iov_cnt {
        let mut raw = [0u8; 16];
        let ptr = (sqe.addr as usize)
            .checked_add(i * 16)
            .ok_or(SyscallError::EFAULT)?;
        if let Some(ctx) = owner_ctx {
            ctx.copy_from_user_bytes(ptr, &mut raw)?;
        } else {
            copy_from_user(&mut raw, ptr as *const u8)?;
        }
        let base = u64::from_ne_bytes(raw[0..8].try_into().unwrap()) as usize;
        let len = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
        vecs.try_push((base, len))
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(Some(vecs))
}

/// Dispatch an `IOSQE_ASYNC`-eligible SQE onto the kernel `io-wq` workqueue.
/// Returns `Ok(Some(req_id))` when queued asynchronously (either immediately or
/// into `state.pending_iowq` if per-ring `iowq_max_workers` is saturated), or
/// `Ok(None)` if the opcode does not support remote `io-wq` execution and
/// should fall back inline.
#[inline]
const fn iowq_dispatch_eligible(opcode: u8) -> bool {
    matches!(
        opcode,
        IORING_OP_NOP
            | IORING_OP_READ
            | IORING_OP_WRITE
            | IORING_OP_READ_FIXED
            | IORING_OP_WRITE_FIXED
            | IORING_OP_READV
            | IORING_OP_WRITEV
            | IORING_OP_FSYNC
            | IORING_OP_CLOSE
            | IORING_OP_FILES_UPDATE
            | IORING_OP_FADVISE
    )
}

fn try_dispatch_iowq_sqe(
    state: &IoUringState,
    sqe: &IoUringSqe,
    from_async_ctx: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    deferred_chain: &mut Option<DeferredLinkChain>,
    preimported_iovecs: Option<mm::AdmittedVec<(usize, usize)>>,
) -> Result<Option<u64>, SyscallError> {
    if !iowq_dispatch_eligible(sqe.opcode) {
        return Ok(None);
    }
    let Some(wq) = io_uring_wq() else {
        return if from_async_ctx {
            Err(SyscallError::EAGAIN)
        } else {
            Ok(None)
        };
    };
    let fixed = (sqe.flags & IOSQE_FIXED_FILE) != 0;
    let buf_select = (sqe.flags & IOSQE_BUFFER_SELECT) != 0;
    if buf_select && sqe.opcode != IORING_OP_READ {
        return Err(SyscallError::EINVAL);
    }

    // Validate registered buffer up front so bad indices fail immediately.
    if matches!(sqe.opcode, IORING_OP_READ_FIXED | IORING_OP_WRITE_FIXED) {
        validate_registered_buffer(state, sqe.buf_index, sqe.addr, sqe.len)?;
    }

    let file = if matches!(
        sqe.opcode,
        IORING_OP_NOP | IORING_OP_CLOSE | IORING_OP_FILES_UPDATE
    ) {
        None
    } else if fixed {
        Some(clone_registered_file(state, sqe.fd)?)
    } else if let Some(ctx) = owner_ctx {
        Some(ctx.clone_fd(sqe.fd)?)
    } else if from_async_ctx {
        return Err(SyscallError::ESRCH);
    } else {
        return Ok(None);
    };

    let subscription = IoWqSubscription::arm(state.id, sqe, file.as_ref())?;
    let wait_key = subscription.as_ref().map(|s| s.key);
    let picked_buf = if buf_select {
        Some((
            sqe.buf_index,
            pop_provided_or_pbuf_ring(state, sqe.buf_index, owner_ctx)?,
        ))
    } else {
        None
    };

    // Use pre-imported iovecs if this SQE came from a deferred link chain, or
    // snapshot them right now to satisfy `IORING_FEAT_SUBMIT_STABLE`.
    let iovecs = if let Some(v) = preimported_iovecs {
        Some(v)
    } else {
        match import_sqe_iovecs(sqe, owner_ctx) {
            Ok(v) => v,
            Err(e) => {
                if let Some((bgid, buf)) = picked_buf {
                    restore_provided_or_pbuf_ring(state, bgid, buf);
                }
                return Err(e);
            }
        }
    };

    let req_id = next_async_req_id()?;
    if state
        .inflight_sqes
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .is_err()
    {
        if let Some((bgid, buf)) = picked_buf {
            restore_provided_or_pbuf_ring(state, bgid, buf);
        }
        return Err(SyscallError::EAGAIN);
    }

    // Try to acquire a per-ring worker slot; if saturated, queue into `pending_iowq`
    // so supported SQPOLL / IOSQE_ASYNC operations wait for a slot instead of failing.
    let max_workers = state.iowq_max_workers.lock()[0].max(1);
    let slot_acquired = state
        .iowq_inflight
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
            (c < max_workers).then_some(c + 1)
        })
        .is_ok();

    let job = IoWqJob {
        ring_id: state.id,
        sqe: *sqe,
        file,
        picked_buf,
        iovecs,
        owner: owner_ctx.cloned(),
        slot_acquired,
        subscription,
    };
    let insert_job_res: Result<(), IoWqJob> = {
        let mut jobs = IO_URING_WQ_JOBS.lock();
        if jobs.try_reserve(1).is_err() {
            Err(job)
        } else {
            jobs.insert_unique_reserved(req_id, job).map_err(|(_, j)| j)
        }
    };
    if let Err(mut job) = insert_job_res {
        if let Some((bgid, buf)) = job.picked_buf.take() {
            restore_provided_or_pbuf_ring(state, bgid, buf);
        }
        if slot_acquired {
            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
        }
        drop(job);
        return Err(SyscallError::ENOMEM);
    }

    // Publish into `state.async_reqs` BEFORE queueing onto `io-wq` / `pending_iowq`
    // so a worker can never run before the entry is visible.
    let push_res = {
        let mut reqs = state.async_reqs.lock();
        if reqs.len() >= IORING_MAX_ASYNC_REQS {
            Err(SyscallError::ENOMEM)
        } else {
            reqs.try_push(AsyncReqEntry {
                req_id,
                user_data: sqe.user_data,
                kind: AsyncReqKind::IoWq {
                    fd: sqe.fd,
                    fixed,
                    opcode: sqe.opcode,
                    running: false,
                    wait_key,
                    notify_pending: false,
                    waiting: false,
                    cancel_if_blocked: false,
                    timer_expired: false,
                    immediate_timeout: None,
                    submitter: owner_ctx.map(|o| (o.pid, o.mm_ptr, o.mm_exec_gen)),
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: deferred_chain.take(),
            })
            .map_err(|(_, failed)| {
                *deferred_chain = failed.deferred_chain;
                SyscallError::ENOMEM
            })
        }
    };
    if let Err(err) = push_res {
        let removed_job = IO_URING_WQ_JOBS.lock().remove(&req_id);
        if let Some(mut j) = removed_job {
            if let Some((bgid, buf)) = j.picked_buf.take() {
                restore_provided_or_pbuf_ring(state, bgid, buf);
            }
            if j.slot_acquired {
                state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
            }
            drop(j);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
        return Err(err);
    }

    if slot_acquired {
        match wq.queue_work(io_uring_iowq_run_job, req_id as usize) {
            Ok(wid) => {
                let mut reqs = state.async_reqs.lock();
                if let Some(entry) = reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id) {
                    // A stream may already be parked or on its next attempt.
                    // Cancellation removes the unique job, so late callbacks
                    // safely return without synchronously joining a stale ID.
                    if !matches!(
                        entry.kind,
                        AsyncReqKind::IoWq {
                            wait_key: Some(_),
                            ..
                        }
                    ) {
                        entry.work_id = Some(wid);
                    }
                }
            }
            Err(_) => {
                // Roll back only if a concurrent cancel did not already claim the entry.
                let removed = {
                    let mut reqs = state.async_reqs.lock();
                    reqs.as_slice()
                        .iter()
                        .position(|r| r.req_id == req_id)
                        .and_then(|pos| reqs.remove(pos))
                };
                if let Some(entry) = removed {
                    *deferred_chain = entry.deferred_chain;
                    let removed_job = IO_URING_WQ_JOBS.lock().remove(&req_id);
                    if let Some(mut j) = removed_job {
                        if let Some((bgid, buf)) = j.picked_buf.take() {
                            restore_provided_or_pbuf_ring(state, bgid, buf);
                        }
                        if j.slot_acquired {
                            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
                        }
                        drop(j);
                    }
                    if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(
                            state.id,
                        ));
                        state.wake_sqpoll();
                    }
                    return if from_async_ctx {
                        Err(SyscallError::EAGAIN)
                    } else {
                        Ok(None)
                    };
                }
            }
        }
    } else {
        if state.pending_iowq.lock().try_push(req_id).is_err() {
            let removed = {
                let mut reqs = state.async_reqs.lock();
                reqs.as_slice()
                    .iter()
                    .position(|r| r.req_id == req_id)
                    .and_then(|pos| reqs.remove(pos))
            };
            if let Some(entry) = removed {
                *deferred_chain = entry.deferred_chain;
                let removed_job = IO_URING_WQ_JOBS.lock().remove(&req_id);
                if let Some(mut j) = removed_job {
                    if let Some((bgid, buf)) = j.picked_buf.take() {
                        restore_provided_or_pbuf_ring(state, bgid, buf);
                    }
                    if j.slot_acquired {
                        state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
                    }
                    drop(j);
                }
                if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
                    state.wake_sqpoll();
                }
                return Err(SyscallError::ENOMEM);
            }
        }
        // Close the race where a worker freed a slot just before we enqueued.
        pump_pending_iowq_jobs(state);
    }

    Ok(Some(req_id))
}

/// An event-driven stream request owns one subscription from submission
/// through completion, including cancellation and errors before publication.
/// Register before the first nonblocking attempt so a concurrent readiness
/// transition can be latched while the worker still owns the job.
struct IoWqSubscription {
    ring_id: u64,
    key: crate::wait_key::WaitKey,
}

impl IoWqSubscription {
    fn arm(
        ring_id: u64,
        sqe: &IoUringSqe,
        desc: Option<&FileDescriptor>,
    ) -> Result<Option<Self>, SyscallError> {
        use crate::wait_key::WaitKey;
        let Some(desc) = desc else { return Ok(None) };
        let read = matches!(
            sqe.opcode,
            IORING_OP_READ | IORING_OP_READ_FIXED | IORING_OP_READV
        );
        let write = matches!(
            sqe.opcode,
            IORING_OP_WRITE | IORING_OP_WRITE_FIXED | IORING_OP_WRITEV
        );
        if sqe.off != u64::MAX || !(read || write) {
            return Ok(None);
        }
        let key = if let Some(id) = desc.pipe_id() {
            WaitKey::Pipe(id)
        } else if !read {
            return Ok(None);
        } else if let Some(file) = desc.as_any().downcast_ref::<super::InotifyFile>() {
            WaitKey::Inotify(file.inotify_id)
        } else if let Some(file) = desc.as_any().downcast_ref::<super::FanotifyFile>() {
            WaitKey::Fanotify(file.fanotify_id)
        } else if let Some(file) = desc
            .as_any()
            .downcast_ref::<crate::userfaultfd::UserfaultfdFile>()
        {
            WaitKey::Userfaultfd(file.state.id)
        } else {
            return Ok(None);
        };
        // Worker startup itself emits wait-key notifications. Initialize
        // the control queue before making this subscription visible.
        let _ = io_uring_ctrl_wq();
        if !register_uring_poll_sub(key, ring_id) {
            return Err(SyscallError::ENOMEM);
        }
        crate::wait_key::inc_active_io_uring_polls();
        Ok(Some(Self { ring_id, key }))
    }
}

impl Drop for IoWqSubscription {
    fn drop(&mut self) {
        unregister_uring_poll_sub(self.key, self.ring_id);
        crate::wait_key::dec_active_io_uring_polls();
    }
}

impl IoWqJob {
    /// Only an empty/full blocking stream is retryable. Never replay a
    /// successful prefix or an error returned by the user copy itself.
    fn read_once(
        &self,
        desc: &FileDescriptor,
        direct: &crate::poll::OwnedDirectRw,
        buf: &mut [u8],
        blocked: &mut bool,
        copy: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        use crate::wait_key::WaitKey;
        let Some(sub) = &self.subscription else {
            return direct.read_with_commit(buf, copy);
        };
        let nonblock = desc.status_flags()? & O_NONBLOCK_U32 != 0;
        let mut copying = false;
        let mut commit = |bytes: &[u8]| {
            copying = true;
            copy(bytes)
        };
        let result = match sub.key {
            WaitKey::Pipe(_) => {
                if desc.pipe_is_read_end() != Some(true) {
                    return Err(SyscallError::EBADF);
                }
                desc.pipe_read_with_partial_commit_opt_nonblock(buf, true, &mut |bytes| {
                    commit(bytes)?;
                    Ok(bytes.len())
                })
            }
            WaitKey::Inotify(id) => crate::fs_notify::get_inotify(id)
                .ok_or(SyscallError::EBADF)?
                .read_with_commit_mode(buf.len(), true, &mut commit),
            WaitKey::Fanotify(id) => crate::fs_notify::get_fanotify(id)
                .ok_or(SyscallError::EBADF)?
                .read_with_commit_mode(buf.len(), true, &mut commit),
            WaitKey::Userfaultfd(_) => desc
                .as_any()
                .downcast_ref::<crate::userfaultfd::UserfaultfdFile>()
                .ok_or(SyscallError::EBADF)?
                .state
                .read_events_mode(buf, true, &mut commit),
            _ => return Err(SyscallError::EINVAL),
        };
        *blocked = !copying && !nonblock && matches!(result, Err(SyscallError::EAGAIN));
        result
    }

    fn write_once(
        &self,
        desc: &FileDescriptor,
        direct: &crate::poll::OwnedDirectRw,
        buf: &[u8],
        blocked: &mut bool,
    ) -> Result<usize, SyscallError> {
        if self.subscription.is_none() {
            return direct.write(buf);
        }
        if desc.pipe_is_read_end() != Some(false) {
            return Err(SyscallError::EBADF);
        }
        let nonblock = desc.status_flags()? & O_NONBLOCK_U32 != 0;
        let result = desc.pipe_write_opt_nonblock(buf, true);
        *blocked = !nonblock && matches!(result, Err(SyscallError::EAGAIN));
        result
    }
}

/// Publish the entire job before clearing running. Cancellation then owns
/// either the parked job (including buffers and subscription) or nothing.
/// The worker slot is released separately, after publication.
fn park_iowq_job(
    state: &IoUringState,
    req_id: u64,
    mut job: IoWqJob,
) -> Result<(), (IoWqJob, i32)> {
    let mut reqs = state.async_reqs.lock();
    let Some(entry) = reqs.as_mut_slice().iter_mut().find(|e| e.req_id == req_id) else {
        return Err((job, IORING_ERR_ECANCELED));
    };
    let AsyncReqKind::IoWq {
        ref mut running,
        ref mut waiting,
        cancel_if_blocked,
        ..
    } = entry.kind
    else {
        return Err((job, IORING_ERR_ECANCELED));
    };
    if !*running
        || !job.slot_acquired
        || cancel_if_blocked
        || state.closing.load(Ordering::Acquire)
        || state.disabled.load(Ordering::Acquire)
    {
        return Err((job, IORING_ERR_ECANCELED));
    }
    let mut jobs = IO_URING_WQ_JOBS.lock();
    if jobs.try_reserve(1).is_err() {
        return Err((job, SyscallError::ENOMEM as i32));
    }
    job.slot_acquired = false;
    if let Err((_, mut job)) = jobs.insert_unique_reserved(req_id, job) {
        job.slot_acquired = true;
        return Err((job, SyscallError::ENOMEM as i32));
    }
    *running = false;
    *waiting = true;
    entry.work_id = None;
    Ok(())
}

/// Move notified sleepers to the normal FIFO once. A notification during
/// the attempt is retained until the worker parks. Queue admission failure
/// completes the affected request outside both locks.
fn resume_ready_iowq_jobs(state: &IoUringState) {
    let mut queued = false;
    loop {
        let failed = {
            let mut reqs = state.async_reqs.lock();
            let mut failure = None;
            for (idx, req) in reqs.as_mut_slice().iter_mut().enumerate() {
                if let AsyncReqKind::IoWq {
                    ref mut waiting,
                    notify_pending: true,
                    running: false,
                    ..
                } = req.kind
                {
                    if *waiting {
                        if state.pending_iowq.lock().try_push(req.req_id).is_err() {
                            failure = Some(idx);
                            break;
                        }
                        *waiting = false;
                        queued = true;
                    }
                }
            }
            failure.and_then(|idx| reqs.remove(idx))
        };
        let Some(entry) = failed else { break };
        finalize_removed_async_req(state, entry, SyscallError::ENOMEM as i32, 0);
    }
    if queued {
        pump_pending_iowq_jobs(state);
    }
}

fn execute_iowq_job_body(state: &IoUringState, job: &IoWqJob, blocked: &mut bool) -> (i32, u32) {
    let sqe = &job.sqe;
    let owner_ref = job.owner.as_ref().or(state.owner.as_ref());
    match sqe.opcode {
        IORING_OP_NOP => (0, 0),
        IORING_OP_FSYNC => {
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            let res = if let Some(r) = desc.try_fsync_fast() {
                r
            } else {
                desc.fsync_file()
            };
            match res {
                Ok(()) => (0, 0),
                Err(e) => (e as i32, 0),
            }
        }
        IORING_OP_READ | IORING_OP_READ_FIXED => {
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            let (dst_addr, count, cqe_flags) = if let Some((_, picked)) = &job.picked_buf {
                let len = if sqe.len == 0 {
                    picked.buf.len as usize
                } else {
                    sqe.len.min(picked.buf.len) as usize
                };
                (
                    picked.buf.addr as usize,
                    len,
                    IORING_CQE_F_BUFFER | (u32::from(picked.buf.bid) << IORING_CQE_BUFFER_SHIFT),
                )
            } else {
                (sqe.addr as usize, sqe.len as usize, 0)
            };
            if count == 0 {
                return (0, cqe_flags);
            }
            if count > MAX_RW_SIZE {
                return (SyscallError::E2BIG as i32, 0);
            }
            let Some(direct) = desc.direct_rw_arm() else {
                return (SyscallError::EOPNOTSUPP as i32, 0);
            };
            let Ok(mut tmp) = IoScratchBuffer::try_zeroed(count) else {
                return (SyscallError::ENOMEM as i32, 0);
            };
            let res = if sqe.off == u64::MAX {
                job.read_once(desc, &direct, tmp.as_mut_slice(), blocked, &mut |chunk| {
                    owner.copy_to_user_bytes(dst_addr, chunk)
                })
            } else if (sqe.off as i64) < 0 {
                Err(SyscallError::EINVAL)
            } else {
                direct.pread(sqe.off, tmp.as_mut_slice()).and_then(|n| {
                    let n = n.min(tmp.len());
                    if n > 0 {
                        owner.copy_to_user_bytes(dst_addr, &tmp.as_slice()[..n])?;
                    }
                    Ok(n)
                })
            };
            match res {
                Ok(n) => (n as i32, cqe_flags),
                Err(e) => (e as i32, 0),
            }
        }
        IORING_OP_WRITE | IORING_OP_WRITE_FIXED => {
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            let count = sqe.len as usize;
            if count == 0 {
                return (0, 0);
            }
            if count > MAX_RW_SIZE {
                return (SyscallError::E2BIG as i32, 0);
            }
            let Some(direct) = desc.direct_rw_arm() else {
                return (SyscallError::EOPNOTSUPP as i32, 0);
            };
            let Ok(mut tmp) = IoScratchBuffer::try_zeroed(count) else {
                return (SyscallError::ENOMEM as i32, 0);
            };
            if let Err(e) = owner.copy_from_user_bytes(sqe.addr as usize, tmp.as_mut_slice()) {
                return (e as i32, 0);
            }
            let res = if sqe.off == u64::MAX {
                job.write_once(desc, &direct, tmp.as_slice(), blocked)
            } else if (sqe.off as i64) < 0 {
                Err(SyscallError::EINVAL)
            } else {
                direct.pwrite(sqe.off, tmp.as_slice())
            };
            match res {
                Ok(n) => (n as i32, 0),
                Err(e) => (e as i32, 0),
            }
        }
        IORING_OP_READV => {
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            let Some(ref iovecs) = job.iovecs else {
                return (SyscallError::EINVAL as i32, 0);
            };
            if iovecs.is_empty() {
                return (0, 0);
            }
            let Some(direct) = desc.direct_rw_arm() else {
                return (SyscallError::EOPNOTSUPP as i32, 0);
            };
            let mut total = 0usize;
            let mut cur_off = sqe.off;
            for &(base, len) in iovecs.as_slice() {
                if len == 0 {
                    continue;
                }
                if len > MAX_RW_SIZE {
                    return (
                        if total > 0 {
                            total as i32
                        } else {
                            SyscallError::E2BIG as i32
                        },
                        0,
                    );
                }
                let Ok(mut tmp) = IoScratchBuffer::try_zeroed(len) else {
                    return (
                        if total > 0 {
                            total as i32
                        } else {
                            SyscallError::ENOMEM as i32
                        },
                        0,
                    );
                };
                let step = if cur_off == u64::MAX {
                    job.read_once(desc, &direct, tmp.as_mut_slice(), blocked, &mut |chunk| {
                        owner.copy_to_user_bytes(base, chunk)
                    })
                } else if (cur_off as i64) < 0 {
                    Err(SyscallError::EINVAL)
                } else {
                    direct.pread(cur_off, tmp.as_mut_slice()).and_then(|n| {
                        let n = n.min(tmp.len());
                        if n > 0 {
                            owner.copy_to_user_bytes(base, &tmp.as_slice()[..n])?;
                        }
                        Ok(n)
                    })
                };
                match step {
                    Ok(n) => {
                        total = total.saturating_add(n);
                        if cur_off != u64::MAX {
                            cur_off = cur_off.saturating_add(n as u64);
                        }
                        if n < len {
                            break;
                        }
                    }
                    Err(_) if total > 0 => break,
                    Err(e) => return (e as i32, 0),
                }
            }
            (total as i32, 0)
        }
        IORING_OP_WRITEV => {
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            let Some(ref iovecs) = job.iovecs else {
                return (SyscallError::EINVAL as i32, 0);
            };
            if iovecs.is_empty() {
                return (0, 0);
            }
            let Some(direct) = desc.direct_rw_arm() else {
                return (SyscallError::EOPNOTSUPP as i32, 0);
            };
            let mut total = 0usize;
            let mut cur_off = sqe.off;
            for &(base, len) in iovecs.as_slice() {
                if len == 0 {
                    continue;
                }
                if len > MAX_RW_SIZE {
                    return (
                        if total > 0 {
                            total as i32
                        } else {
                            SyscallError::E2BIG as i32
                        },
                        0,
                    );
                }
                let Ok(mut tmp) = IoScratchBuffer::try_zeroed(len) else {
                    return (
                        if total > 0 {
                            total as i32
                        } else {
                            SyscallError::ENOMEM as i32
                        },
                        0,
                    );
                };
                if let Err(e) = owner.copy_from_user_bytes(base, tmp.as_mut_slice()) {
                    return (if total > 0 { total as i32 } else { e as i32 }, 0);
                }
                let step = if cur_off == u64::MAX {
                    job.write_once(desc, &direct, tmp.as_slice(), blocked)
                } else if (cur_off as i64) < 0 {
                    Err(SyscallError::EINVAL)
                } else {
                    direct.pwrite(cur_off, tmp.as_slice())
                };
                match step {
                    Ok(n) => {
                        total = total.saturating_add(n);
                        if cur_off != u64::MAX {
                            cur_off = cur_off.saturating_add(n as u64);
                        }
                        if n < len {
                            break;
                        }
                    }
                    Err(_) if total > 0 => break,
                    Err(e) => return (e as i32, 0),
                }
            }
            (total as i32, 0)
        }
        IORING_OP_CLOSE => {
            if (sqe.flags & IOSQE_FIXED_FILE) != 0 {
                return (SyscallError::EINVAL as i32, 0);
            }
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            match owner.close_fd(sqe.fd) {
                Ok(()) => (0, 0),
                Err(e) => (e as i32, 0),
            }
        }
        IORING_OP_FILES_UPDATE => {
            if (sqe.flags & IOSQE_FIXED_FILE) != 0
                || sqe.off > u64::from(u32::MAX)
                || sqe.op_flags != 0
            {
                return (SyscallError::EINVAL as i32, 0);
            }
            let Some(owner) = owner_ref else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let count = sqe.len as usize;
            let offset = sqe.off as usize;
            let fds_ptr = sqe.addr as usize;
            if count == 0 || count > IORING_MAX_REGISTERED_FILES {
                return (SyscallError::EINVAL as i32, 0);
            }
            if fds_ptr == 0 {
                return (SyscallError::EFAULT as i32, 0);
            }
            let mut raw_fds = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if raw_fds.try_reserve(count).is_err() {
                return (SyscallError::ENOMEM as i32, 0);
            }
            for i in 0..count {
                let mut raw = [0u8; 4];
                let Some(ptr) = fds_ptr.checked_add(i * 4) else {
                    return (SyscallError::EFAULT as i32, 0);
                };
                if let Err(e) = owner.copy_from_user_bytes(ptr, &mut raw) {
                    return (e as i32, 0);
                }
                if raw_fds.try_push(i32::from_ne_bytes(raw)).is_err() {
                    return (SyscallError::ENOMEM as i32, 0);
                }
            }
            let Some(proc_arc) = owner.proc_weak.upgrade() else {
                return (SyscallError::ESRCH as i32, 0);
            };
            let mut updates: mm::AdmittedVec<Option<FileDescriptor>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if updates.try_reserve(count).is_err() {
                return (SyscallError::ENOMEM as i32, 0);
            }
            let clone_res: Result<(), SyscallError> = {
                let proc = proc_arc.lock();
                let mut err = Ok(());
                for &target_fd in raw_fds.as_slice() {
                    if target_fd == -1 {
                        if updates.try_push(None).is_err() {
                            err = Err(SyscallError::ENOMEM);
                            break;
                        }
                        continue;
                    }
                    let Some(fd_obj) = proc.get_fd(target_fd) else {
                        err = Err(SyscallError::EBADF);
                        break;
                    };
                    if fd_obj.as_any().is::<IoUringFile>()
                        || fd_obj.as_any().is::<super::abi::UnixSocketFile>()
                        || fd_obj.as_any().is::<super::abi::EpollFile>()
                    {
                        err = Err(SyscallError::EINVAL);
                        break;
                    }
                    match fd_obj.try_clone_box() {
                        Ok(cloned) => {
                            if updates.try_push(Some(cloned)).is_err() {
                                err = Err(SyscallError::ENOMEM);
                                break;
                            }
                        }
                        Err(_) => {
                            err = Err(SyscallError::ENOMEM);
                            break;
                        }
                    }
                }
                err
            };
            if let Err(e) = clone_res {
                return (e as i32, 0);
            }
            let mut old_descs: mm::AdmittedVec<Option<FileDescriptor>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            let _ = old_descs.try_reserve(count);
            let apply_res: Result<usize, SyscallError> = {
                let mut files = state.registered_files.lock();
                if offset
                    .checked_add(count)
                    .is_none_or(|end| end > files.len())
                {
                    Err(SyscallError::EINVAL)
                } else {
                    for (i, new_slot) in updates.into_iter().enumerate() {
                        let prev =
                            core::mem::replace(&mut files.as_mut_slice()[offset + i], new_slot);
                        let _ = old_descs.try_push(prev);
                    }
                    Ok(count)
                }
            };
            drop(old_descs);
            match apply_res {
                Ok(n) => (n as i32, 0),
                Err(e) => (e as i32, 0),
            }
        }
        IORING_OP_FADVISE => {
            const S_IFMT: u32 = 0o170000;
            const S_IFIFO: u32 = 0o010000;
            const S_IFSOCK: u32 = 0o140000;
            if (sqe.off as i64) < 0 || !matches!(sqe.op_flags as i32, 0..=5) {
                return (SyscallError::EINVAL as i32, 0);
            }
            let Some(ref desc) = job.file else {
                return (SyscallError::EBADF as i32, 0);
            };
            if desc.pipe_id().is_some()
                || desc.as_any().is::<SocketFile>()
                || desc.as_any().is::<UnixSocketFile>()
                || desc.as_any().is::<NetlinkSocketFile>()
                || desc.as_any().is::<PacketSocketFile>()
                || desc.as_any().is::<super::vsock_sock::VsockSocketFile>()
            {
                return (SyscallError::ESPIPE as i32, 0);
            }
            match desc.stat() {
                Ok(st) => {
                    let ft = st.mode & S_IFMT;
                    if ft == S_IFIFO || ft == S_IFSOCK {
                        (SyscallError::ESPIPE as i32, 0)
                    } else {
                        (0, 0)
                    }
                }
                Err(e) => (e as i32, 0),
            }
        }
        _ => (SyscallError::EOPNOTSUPP as i32, 0),
    }
}

fn io_uring_iowq_run_job(req_id_arg: usize) {
    let req_id = req_id_arg as u64;
    let Some(mut job) = IO_URING_WQ_JOBS.lock().remove(&req_id) else {
        return;
    };
    let state = {
        let rings = IO_URING_RINGS.lock();
        rings.get(&job.ring_id).and_then(|w| w.upgrade())
    };
    let Some(state) = state else {
        return;
    };
    // Atomically transition the request to `running = true` before starting I/O
    // so late cancellations return `-EALREADY` instead of discarding committed results.
    let claimed_running = if state.closing.load(Ordering::Acquire) {
        false
    } else {
        let mut reqs = state.async_reqs.lock();
        if let Some(entry) = reqs.as_mut_slice().iter_mut().find(|r| r.req_id == req_id) {
            if let AsyncReqKind::IoWq {
                ref mut running,
                ref mut notify_pending,
                ..
            } = entry.kind
            {
                *running = true;
                // Events after this point survive an empty attempt.
                *notify_pending = false;
            }
            true
        } else {
            false
        }
    };
    if !claimed_running {
        if let Some((bgid, buf)) = job.picked_buf.take() {
            restore_provided_or_pbuf_ring(&state, bgid, buf);
        }
        let had_slot = job.slot_acquired;
        drop(job);
        if had_slot {
            state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
            pump_pending_iowq_jobs(&state);
        }
        return;
    }

    let mut blocked = false;
    let (mut res, cqe_flags) = execute_iowq_job_body(&state, &job, &mut blocked);
    // A partial vector's positive result is final, even if its next element
    // would block. Only a zero-progress EAGAIN is safe to retry.
    if blocked && res == SyscallError::EAGAIN as i32 {
        match park_iowq_job(&state, req_id, job) {
            Ok(()) => {
                state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
                resume_ready_iowq_jobs(&state);
                pump_pending_iowq_jobs(&state);
                return;
            }
            Err((recovered, error)) => {
                job = recovered;
                res = error;
            }
        }
    }
    if res < 0 {
        if let Some((bgid, buf)) = job.picked_buf.take() {
            restore_provided_or_pbuf_ring(&state, bgid, buf);
        }
    } else if let Some((bgid, ref buf)) = job.picked_buf {
        commit_provided_or_pbuf_ring(&state, bgid, buf);
    }

    // Atomically claim completion in `state.async_reqs` so a racing cancel or
    // linked timeout can never double-post a CQE for the same `req_id`.
    let timeout_won = blocked && res == IORING_ERR_ECANCELED;
    let (claimed, expired) = {
        let mut reqs = state.async_reqs.lock();
        let mut claimed = reqs
            .as_slice()
            .iter()
            .position(|r| r.req_id == req_id)
            .and_then(|pos| reqs.remove(pos));
        // Claim both CQEs together so a concurrent scan cannot misreport
        // the linked timeout as canceled after its target lost the race.
        let expired = if timeout_won
            && claimed.as_ref().is_some_and(|e| {
                matches!(
                    e.kind,
                    AsyncReqKind::IoWq {
                        timer_expired: true,
                        ..
                    }
                )
            }) {
            claimed
                .as_mut()
                .and_then(|entry| entry.linked_timeout_id.take())
                .and_then(|lt| reqs.as_slice().iter().position(|r| r.req_id == lt))
                .and_then(|pos| reqs.remove(pos))
        } else {
            None
        };
        (claimed, expired)
    };
    let had_slot = job.slot_acquired;
    drop(job);
    if had_slot {
        state.iowq_inflight.fetch_sub(1, Ordering::AcqRel);
        pump_pending_iowq_jobs(&state);
    }
    if let Some(entry) = claimed {
        publish_cqe(&state, entry.user_data, res, cqe_flags, true);
        if let Some(timer) = expired {
            finalize_removed_async_req(&state, timer, IORING_ERR_ETIME, 0);
        }
        if let AsyncReqKind::IoWq {
            immediate_timeout: Some(data),
            ..
        } = entry.kind
        {
            publish_cqe(
                &state,
                data,
                if timeout_won {
                    IORING_ERR_ETIME
                } else {
                    IORING_ERR_ECANCELED
                },
                0,
                true,
            );
        }
        if let Some(lt_id) = entry.linked_timeout_id {
            cancel_linked_timeout(&state, lt_id);
        }
        if let Some(chain) = entry.deferred_chain {
            finish_deferred_chain(&state, chain, res);
        }
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
    }
}

/// Process pending SQEs in `state` from a background `SQPOLL` kthread (or unit
/// test driver) without requiring a userspace `io_uring_enter` syscall.
/// Preserves complete linked chains across the per-pass budget and defers
/// `IOSQE_IO_DRAIN`-marked chains until all earlier in-flight requests finish.
fn sqpoll_poll_once(state: &IoUringState) -> usize {
    if state.disabled.load(Ordering::Acquire) || state.closing.load(Ordering::Acquire) {
        return 0;
    }
    if let Some(ref owner) = state.owner {
        if owner.verify_live().is_err() {
            state.disabled.store(true, Ordering::Release);
            return 0;
        }
    }
    flush_cq_overflow(state);
    let async_done = check_async_polls_and_timeouts(state);
    if !state.has_pending_sqes() {
        return async_done;
    }
    let sq_mask = state.sq_entries - 1;
    let mut processed = 0usize;
    let max_batch = state.sq_entries.min(64) as usize;
    let max_chain = state.sq_entries as usize;
    let mut batch: mm::AdmittedVec<IoUringSqe> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);

    while processed < max_batch {
        batch.clear();
        let mut ring_empty = false;
        let mut drain_blocked = false;
        {
            let _guard = state.submit_lock.lock();
            let Some(start_head) = state.ring_pages.load_u32_acquire(RING_OFF_SQ_HEAD) else {
                break;
            };
            let Some(sq_tail) = state.ring_pages.load_u32_acquire(RING_OFF_SQ_TAIL) else {
                break;
            };
            if start_head == sq_tail {
                break;
            }
            let mut peek_head = start_head;
            let mut has_drain = false;
            let mut dropped_invalid = false;
            while batch.len() < max_chain {
                if peek_head == sq_tail {
                    ring_empty = true;
                    break;
                }
                let slot = (peek_head & sq_mask) as usize;
                let mut idx_bytes = [0u8; 4];
                if state
                    .ring_pages
                    .read_bytes(state.sq_array_off + slot * 4, &mut idx_bytes)
                    .is_err()
                {
                    ring_empty = true;
                    break;
                }
                let sqe_idx = u32::from_ne_bytes(idx_bytes);
                if sqe_idx >= state.sq_entries {
                    if batch.is_empty() {
                        let _ = state
                            .ring_pages
                            .store_u32_release(RING_OFF_SQ_HEAD, peek_head.wrapping_add(1));
                        let dropped = state
                            .ring_pages
                            .load_u32_acquire(RING_OFF_SQ_DROPPED)
                            .unwrap_or(0);
                        let _ = state
                            .ring_pages
                            .store_u32_release(RING_OFF_SQ_DROPPED, dropped.wrapping_add(1));
                        dropped_invalid = true;
                    }
                    break;
                }
                let mut sqe_raw = [0u8; 64];
                if state
                    .sqe_pages
                    .read_bytes((sqe_idx as usize) * 64, &mut sqe_raw)
                    .is_err()
                {
                    ring_empty = true;
                    break;
                }
                let sqe = decode_sqe_bytes(&sqe_raw);
                if (sqe.flags & IOSQE_IO_DRAIN) != 0 {
                    has_drain = true;
                }
                let continues_chain = (sqe.flags & (IOSQE_IO_LINK | IOSQE_IO_HARDLINK)) != 0;
                if batch.try_push(sqe).is_err() {
                    ring_empty = true;
                    break;
                }
                peek_head = peek_head.wrapping_add(1);
                if !continues_chain {
                    break;
                }
            }
            if !batch.is_empty() {
                if has_drain && state.inflight_sqes.load(Ordering::Acquire) > 0 {
                    // Defer drain-marked chain without advancing `RING_OFF_SQ_HEAD`.
                    batch.clear();
                    drain_blocked = true;
                } else if state
                    .inflight_sqes
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                        cur.checked_add(1)
                    })
                    .is_err()
                {
                    batch.clear();
                    drain_blocked = true;
                } else {
                    // Reserve `inflight_sqes` atomically under `submit_lock` alongside
                    // advancing `RING_OFF_SQ_HEAD` so a concurrent `io_uring_enter`
                    // drain cannot observe zero inflight work before this batch arms.
                    let _ = state
                        .ring_pages
                        .store_u32_release(RING_OFF_SQ_HEAD, peek_head);
                }
            } else if dropped_invalid {
                // Invalid SQ index dropped cleanly; continue checking next entry.
            }
        }
        if drain_blocked {
            break;
        }
        if batch.is_empty() {
            if ring_empty {
                break;
            }
            continue;
        }
        processed += submit_sqe_batch(state, batch.as_slice(), true, state.owner.as_ref());
        if state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(state.id));
            state.wake_sqpoll();
        }
        if ring_empty {
            break;
        }
    }
    processed + async_done
}

#[cfg(not(feature = "host_harness"))]
fn sqpoll_thread_fn(ring_id: usize) -> i32 {
    let rid = ring_id as u64;
    let Some(ctrl) = SQPOLL_ARGS.lock().remove(&rid) else {
        return 0;
    };
    let mut last_active_ms = crate::time::current_timestamp_ms();
    while !ctrl.closing.load(Ordering::Acquire) && !crate::kthread::kthread_should_stop() {
        let state = {
            let rings = IO_URING_RINGS.lock();
            rings.get(&rid).and_then(|w| w.upgrade())
        };
        let Some(state) = state else {
            break;
        };
        state.set_sq_need_wakeup(false);
        let work_done = sqpoll_poll_once(&state);
        if work_done > 0 {
            last_active_ms = crate::time::current_timestamp_ms();
            drop(state);
            crate::force_reschedule();
            continue;
        }
        let now_ms = crate::time::current_timestamp_ms();
        let epoch = ctrl.waitq.wake_epoch();
        if now_ms.saturating_sub(last_active_ms) < u64::from(ctrl.idle_ms) {
            // Stay active inside the idle window with `IORING_SQ_NEED_WAKEUP` cleared.
            drop(state);
            match crate::syscall::wait_queue_uninterruptible_since(
                &ctrl.waitq,
                epoch,
                Some(1_000_000),
            ) {
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
        } else {
            // Idle window elapsed: arm `IORING_SQ_NEED_WAKEUP`, recheck SQ to
            // prevent lost wakeups (unless blocked on `IOSQE_IO_DRAIN`), then sleep.
            state.set_sq_need_wakeup(true);
            let drain_waiting = state.inflight_sqes.load(Ordering::Acquire) > 0;
            if (state.has_pending_sqes() && !drain_waiting) || ctrl.closing.load(Ordering::Acquire)
            {
                state.set_sq_need_wakeup(false);
                continue;
            }
            let sleep_ns = next_async_timeout_deadline(&state)
                .map(|dl| {
                    dl.saturating_sub(crate::time::monotonic_ns())
                        .clamp(1_000_000, 50_000_000)
                })
                .unwrap_or(50_000_000);
            drop(state);
            match crate::syscall::wait_queue_uninterruptible_since(
                &ctrl.waitq,
                epoch,
                Some(sleep_ns),
            ) {
                net::WaitOutcome::Woken => {
                    last_active_ms = crate::time::current_timestamp_ms();
                }
                net::WaitOutcome::TimedOut => {}
                _ => crate::force_reschedule(),
            }
        }
    }
    0
}

#[inline]
fn decode_sqe_bytes(sqe_raw: &[u8; 64]) -> IoUringSqe {
    IoUringSqe {
        opcode: sqe_raw[0],
        flags: sqe_raw[1],
        ioprio: u16::from_ne_bytes([sqe_raw[2], sqe_raw[3]]),
        fd: i32::from_ne_bytes([sqe_raw[4], sqe_raw[5], sqe_raw[6], sqe_raw[7]]),
        off: u64::from_ne_bytes([
            sqe_raw[8],
            sqe_raw[9],
            sqe_raw[10],
            sqe_raw[11],
            sqe_raw[12],
            sqe_raw[13],
            sqe_raw[14],
            sqe_raw[15],
        ]),
        addr: u64::from_ne_bytes([
            sqe_raw[16],
            sqe_raw[17],
            sqe_raw[18],
            sqe_raw[19],
            sqe_raw[20],
            sqe_raw[21],
            sqe_raw[22],
            sqe_raw[23],
        ]),
        len: u32::from_ne_bytes([sqe_raw[24], sqe_raw[25], sqe_raw[26], sqe_raw[27]]),
        op_flags: u32::from_ne_bytes([sqe_raw[28], sqe_raw[29], sqe_raw[30], sqe_raw[31]]),
        user_data: u64::from_ne_bytes([
            sqe_raw[32],
            sqe_raw[33],
            sqe_raw[34],
            sqe_raw[35],
            sqe_raw[36],
            sqe_raw[37],
            sqe_raw[38],
            sqe_raw[39],
        ]),
        buf_index: u16::from_ne_bytes([sqe_raw[40], sqe_raw[41]]),
        personality: u16::from_ne_bytes([sqe_raw[42], sqe_raw[43]]),
        splice_fd_in: i32::from_ne_bytes([sqe_raw[44], sqe_raw[45], sqe_raw[46], sqe_raw[47]]),
        addr3: u64::from_ne_bytes([
            sqe_raw[48],
            sqe_raw[49],
            sqe_raw[50],
            sqe_raw[51],
            sqe_raw[52],
            sqe_raw[53],
            sqe_raw[54],
            sqe_raw[55],
        ]),
        pad2: u64::from_ne_bytes([
            sqe_raw[56],
            sqe_raw[57],
            sqe_raw[58],
            sqe_raw[59],
            sqe_raw[60],
            sqe_raw[61],
            sqe_raw[62],
            sqe_raw[63],
        ]),
    }
}

/// Capture submission-time user metadata for deferred `EPOLL_CTL`, `BIND`, and
/// `*XATTR` SQEs so `IORING_FEAT_SUBMIT_STABLE` holds if the caller reuses or
/// unmaps those input buffers immediately after `io_uring_enter` returns.
fn snapshot_deferred_submit_meta(
    sqe: &IoUringSqe,
    owner: Option<&IoUringOwnerCtx>,
) -> Result<Option<DeferredSubmitMeta>, SyscallError> {
    const XATTR_MAX_IO_LEN: usize = 65_536;
    const MAX_SOCK_ADDR: usize = 128;

    let Some(owner) = owner else {
        return Ok(None);
    };
    let fixed = (sqe.flags & IOSQE_FIXED_FILE) != 0;
    let buf_select = (sqe.flags & IOSQE_BUFFER_SELECT) != 0;
    if fixed || buf_select {
        return Ok(None);
    }

    match sqe.opcode {
        IORING_OP_EPOLL_CTL => {
            let Ok((_, op, _, ev_ptr)) = decode_io_uring_epoll_ctl_sqe(sqe, false) else {
                return Ok(None);
            };
            if matches!(
                op,
                crate::epoll::EPOLL_CTL_ADD | crate::epoll::EPOLL_CTL_MOD
            ) {
                let mut raw = [0u8; 12];
                let res = owner
                    .copy_from_user_bytes(ev_ptr as usize, &mut raw)
                    .map(|()| {
                        let events = u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
                        let data = u64::from_ne_bytes([
                            raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10], raw[11],
                        ]);
                        (events, data)
                    });
                Ok(Some(DeferredSubmitMeta::EpollEvent(res)))
            } else {
                Ok(None)
            }
        }
        IORING_OP_BIND => {
            if sqe.ioprio != 0
                || sqe.len != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                return Ok(None);
            }
            let Ok(addrlen) = u32::try_from(sqe.off) else {
                return Ok(None);
            };
            let empty = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if sqe.addr == 0 {
                return Ok(Some(DeferredSubmitMeta::BindAddr {
                    bytes: empty,
                    err: Some(SyscallError::EFAULT),
                }));
            }
            let cap = (addrlen as usize).min(MAX_SOCK_ADDR);
            if cap == 0 {
                return Ok(Some(DeferredSubmitMeta::BindAddr {
                    bytes: empty,
                    err: None,
                }));
            }
            let Ok(mut buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, cap) else {
                return Ok(Some(DeferredSubmitMeta::BindAddr {
                    bytes: empty,
                    err: Some(SyscallError::ENOMEM),
                }));
            };
            match owner.copy_from_user_bytes(sqe.addr as usize, buf.as_mut_slice()) {
                Ok(()) => Ok(Some(DeferredSubmitMeta::BindAddr {
                    bytes: buf,
                    err: None,
                })),
                Err(SyscallError::EFAULT) => {
                    let page_rem = (0x1000 - ((sqe.addr as usize) & 0xfff)).min(cap);
                    if page_rem > 0 && page_rem < cap {
                        let Ok(mut partial) =
                            mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, page_rem)
                        else {
                            return Ok(Some(DeferredSubmitMeta::BindAddr {
                                bytes: empty,
                                err: Some(SyscallError::ENOMEM),
                            }));
                        };
                        if owner
                            .copy_from_user_bytes(sqe.addr as usize, partial.as_mut_slice())
                            .is_ok()
                        {
                            return Ok(Some(DeferredSubmitMeta::BindAddr {
                                bytes: partial,
                                err: None,
                            }));
                        }
                    }
                    Ok(Some(DeferredSubmitMeta::BindAddr {
                        bytes: empty,
                        err: Some(SyscallError::EFAULT),
                    }))
                }
                Err(e) => Ok(Some(DeferredSubmitMeta::BindAddr {
                    bytes: empty,
                    err: Some(e),
                })),
            }
        }
        IORING_OP_FSETXATTR | IORING_OP_SETXATTR | IORING_OP_FGETXATTR | IORING_OP_GETXATTR => {
            let is_fd = matches!(sqe.opcode, IORING_OP_FSETXATTR | IORING_OP_FGETXATTR);
            let is_set = matches!(sqe.opcode, IORING_OP_FSETXATTR | IORING_OP_SETXATTR);
            if sqe.ioprio != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.pad2 != 0
                || (is_fd && sqe.addr3 != 0)
                || (!is_set && sqe.op_flags != 0)
            {
                return Ok(None);
            }
            let copy_exact = |slice: &[u8]| -> Result<mm::AdmittedVec<u8>, SyscallError> {
                let mut v = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                if !slice.is_empty() {
                    v.try_reserve_exact(slice.len())
                        .map_err(|_| SyscallError::ENOMEM)?;
                    for &b in slice {
                        v.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
                Ok(v)
            };
            let name = {
                let mut name_buf = [0u8; 256];
                match owner.copy_cstr_from_user(sqe.addr as usize, &mut name_buf) {
                    Ok(Some(0)) | Ok(None) => Err(SyscallError::ERANGE),
                    Ok(Some(nlen)) => match core::str::from_utf8(&name_buf[..nlen]) {
                        Ok(_) => copy_exact(&name_buf[..nlen]),
                        Err(_) => Err(SyscallError::EINVAL),
                    },
                    Err(e) => Err(e),
                }
            };
            let path = if is_fd {
                None
            } else {
                Some(
                    match mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 4096) {
                        Err(_) => Err(SyscallError::ENOMEM),
                        Ok(mut pbuf) => {
                            match owner.copy_cstr_from_user(sqe.addr3 as usize, pbuf.as_mut_slice())
                            {
                                Ok(None) => Err(SyscallError::ENAMETOOLONG),
                                Ok(Some(plen)) => {
                                    match core::str::from_utf8(&pbuf.as_slice()[..plen]) {
                                        Ok(_) => copy_exact(&pbuf.as_slice()[..plen]),
                                        Err(_) => Err(SyscallError::EINVAL),
                                    }
                                }
                                Err(e) => Err(e),
                            }
                        }
                    },
                )
            };
            let value = if is_set {
                let size = sqe.len as usize;
                Some(if size > XATTR_MAX_IO_LEN {
                    Err(SyscallError::E2BIG)
                } else if size > 0 && sqe.off == 0 {
                    Err(SyscallError::EFAULT)
                } else if size == 0 {
                    Ok(mm::AdmittedVec::new(mm::HeapClass::CoreProcess))
                } else {
                    match mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, size) {
                        Err(_) => Err(SyscallError::ENOMEM),
                        Ok(mut v) => {
                            match owner.copy_from_user_bytes(sqe.off as usize, v.as_mut_slice()) {
                                Ok(()) => Ok(v),
                                Err(e) => Err(e),
                            }
                        }
                    }
                })
            } else {
                None
            };
            let xm = Arc::try_new(DeferredXattrMeta { name, path, value })
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(Some(DeferredSubmitMeta::Xattr(xm)))
        }
        _ => Ok(None),
    }
}

fn restore_deferred_chain_snapshots(
    deferred: Option<DeferredLinkChain>,
    start_idx: usize,
    mut preimported_iovecs: Option<&mut [Option<mm::AdmittedVec<(usize, usize)>>]>,
    mut preimported_meta: Option<&mut [Option<DeferredSubmitMeta>]>,
) {
    let Some(chain) = deferred else {
        return;
    };
    if let Some(dst) = preimported_iovecs.as_deref_mut() {
        for (rel, slot) in chain.iovecs.into_iter().enumerate() {
            if let Some(target) = dst.get_mut(start_idx + rel) {
                if target.is_none() {
                    *target = slot;
                }
            }
        }
    }
    if let Some(dst) = preimported_meta.as_deref_mut() {
        for (rel, slot) in chain.meta.into_iter().enumerate() {
            if let Some(target) = dst.get_mut(start_idx + rel) {
                if target.is_none() {
                    *target = slot;
                }
            }
        }
    }
}

fn build_deferred_chain(
    batch: &[IoUringSqe],
    mut preimported: Option<&mut [Option<mm::AdmittedVec<(usize, usize)>>]>,
    mut preimported_meta: Option<&mut [Option<DeferredSubmitMeta>]>,
    start_idx: usize,
    hardlink: bool,
    owner: Option<&IoUringOwnerCtx>,
) -> Result<Option<DeferredLinkChain>, SyscallError> {
    if start_idx >= batch.len() {
        return Ok(None);
    }
    let tail_len = batch.len() - start_idx;
    let mut sqes = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    sqes.try_reserve_exact(tail_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut iovecs: mm::AdmittedVec<Option<mm::AdmittedVec<(usize, usize)>>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    iovecs
        .try_reserve_exact(tail_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut meta: mm::AdmittedVec<Option<DeferredSubmitMeta>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    meta.try_reserve_exact(tail_len)
        .map_err(|_| SyscallError::ENOMEM)?;
    for (rel, sqe) in batch[start_idx..].iter().enumerate() {
        let imported = if let Some(prev) = preimported
            .as_deref_mut()
            .and_then(|s| s.get_mut(start_idx + rel))
            .and_then(|slot| slot.take())
        {
            Some(prev)
        } else {
            // Best-effort snapshot for deferred `READV`/`WRITEV` so userspace
            // can safely reuse its iovec array after `io_uring_enter` returns;
            // invalid iovec arrays are left `None` so the successor itself
            // reports the exact error when its turn arrives.
            import_sqe_iovecs(sqe, owner).ok().flatten()
        };
        let captured_meta = if let Some(prev) = preimported_meta
            .as_deref_mut()
            .and_then(|s| s.get_mut(start_idx + rel))
            .and_then(|slot| slot.take())
        {
            Some(prev)
        } else {
            snapshot_deferred_submit_meta(sqe, owner)?
        };
        sqes.try_push(*sqe).map_err(|_| SyscallError::ENOMEM)?;
        iovecs
            .try_push(imported)
            .map_err(|_| SyscallError::ENOMEM)?;
        meta.try_push(captured_meta)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(Some(DeferredLinkChain {
        sqes,
        iovecs,
        meta,
        hardlink,
        owner: owner.cloned(),
    }))
}

/// Submit one standalone SQE or one linked chain (`batch`), dispatching async
/// `POLL_ADD`, `TIMEOUT`, `LINK_TIMEOUT`, and `IOSQE_ASYNC` requests without
/// blocking the submitter while deferring ordinary linked successors until
/// their asynchronous predecessor completes.
fn submit_sqe_batch(
    state: &IoUringState,
    batch: &[IoUringSqe],
    from_async_ctx: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
) -> usize {
    submit_sqe_batch_inner(state, batch, None, None, from_async_ctx, false, owner_ctx)
}

fn submit_sqe_batch_inner(
    state: &IoUringState,
    batch: &[IoUringSqe],
    mut preimported_iovecs: Option<&mut [Option<mm::AdmittedVec<(usize, usize)>>]>,
    mut preimported_meta: Option<&mut [Option<DeferredSubmitMeta>]>,
    from_async_ctx: bool,
    in_completion_drain: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
) -> usize {
    let mut in_link_chain = false;
    let mut link_broken = false;
    let mut last_async_req_id: Option<u64> = None;
    let mut tail_already_deferred = false;
    let mut idx = 0usize;

    while idx < batch.len() {
        // When executing a deferred linked chain inside `drain_ring_completions`,
        // complete any count-based timeout satisfied by the preceding inline SQE
        // before running the next linked SQE (e.g., `PROVIDE_BUFFERS -> TIMEOUT_REMOVE`).
        if from_async_ctx && idx > 0 {
            complete_ready_count_timeouts_no_drain(state);
        }
        let sqe = &batch[idx];
        let is_link = (sqe.flags & IOSQE_IO_LINK) != 0;
        let is_hardlink = (sqe.flags & IOSQE_IO_HARDLINK) != 0;
        let is_async_flag = (sqe.flags & IOSQE_ASYNC) != 0;
        let fixed = (sqe.flags & IOSQE_FIXED_FILE) != 0;

        if in_link_chain && link_broken {
            publish_cqe(
                state,
                sqe.user_data,
                IORING_ERR_ECANCELED,
                0,
                from_async_ctx,
            );
            if is_link || is_hardlink {
                in_link_chain = true;
            } else {
                in_link_chain = false;
                link_broken = false;
                last_async_req_id = None;
            }
            idx += 1;
            continue;
        }

        if (sqe.flags & !IOSQE_SUPPORTED_FLAGS) != 0 {
            let res = SyscallError::EOPNOTSUPP as i32;
            publish_cqe(state, sqe.user_data, res, 0, from_async_ctx);
            if is_link && !is_hardlink {
                link_broken = true;
            }
            in_link_chain = is_link || is_hardlink;
            last_async_req_id = None;
            idx += 1;
            continue;
        }

        // Handle `IORING_OP_LINK_TIMEOUT` attached to a preceding async op.
        if sqe.opcode == IORING_OP_LINK_TIMEOUT {
            if in_link_chain {
                if let Some(target_id) = last_async_req_id.take() {
                    let mut no_deferred = None;
                    match arm_async_timeout(
                        state,
                        sqe,
                        Some(target_id),
                        owner_ctx,
                        &mut no_deferred,
                    ) {
                        Ok(TimeoutArmOutcome::Armed(_tid)) => {
                            if tail_already_deferred {
                                break;
                            }
                            in_link_chain = is_link || is_hardlink;
                            idx += 1;
                            continue;
                        }
                        Ok(TimeoutArmOutcome::LinkedTargetGone) => {
                            publish_cqe(
                                state,
                                sqe.user_data,
                                IORING_ERR_ECANCELED,
                                0,
                                from_async_ctx,
                            );
                            if tail_already_deferred {
                                break;
                            }
                            in_link_chain = is_link || is_hardlink;
                            idx += 1;
                            continue;
                        }
                        Ok(TimeoutArmOutcome::ImmediateTimeout) => {
                            // Zero/already-elapsed linked timeout: cancel target if still live
                            // and NOT already committed to running I/O on `io-wq`.
                            let mut deferred = false;
                            let target_entry = {
                                let mut reqs = state.async_reqs.lock();
                                reqs.as_slice()
                                    .iter()
                                    .position(|r| r.req_id == target_id)
                                    .and_then(|pos| {
                                        if let AsyncReqKind::IoWq {
                                            running: true,
                                            ref mut cancel_if_blocked,
                                            wait_key,
                                            ref mut immediate_timeout,
                                            ..
                                        } = reqs.as_mut_slice()[pos].kind
                                        {
                                            if wait_key.is_some() && immediate_timeout.is_none() {
                                                *cancel_if_blocked = true;
                                                *immediate_timeout = Some(sqe.user_data);
                                                deferred = true;
                                            }
                                            return None;
                                        }
                                        reqs.remove(pos)
                                    })
                            };
                            if let Some(t) = target_entry {
                                finalize_removed_async_req(state, t, IORING_ERR_ECANCELED, 0);
                                publish_cqe(
                                    state,
                                    sqe.user_data,
                                    IORING_ERR_ETIME,
                                    0,
                                    from_async_ctx,
                                );
                                if is_link && !is_hardlink {
                                    link_broken = true;
                                }
                            } else if !deferred {
                                // Target already completed or is actively executing I/O.
                                publish_cqe(
                                    state,
                                    sqe.user_data,
                                    IORING_ERR_ECANCELED,
                                    0,
                                    from_async_ctx,
                                );
                            }
                            if tail_already_deferred {
                                break;
                            }
                            in_link_chain = is_link || is_hardlink;
                            idx += 1;
                            continue;
                        }
                        Err(e) => {
                            publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                            if tail_already_deferred {
                                break;
                            }
                            if is_link && !is_hardlink {
                                link_broken = true;
                            }
                            in_link_chain = is_link || is_hardlink;
                            idx += 1;
                            continue;
                        }
                    }
                }
            }
            // Preceding op already finished synchronously (or not linked): `-ECANCELED`.
            publish_cqe(
                state,
                sqe.user_data,
                IORING_ERR_ECANCELED,
                0,
                from_async_ctx,
            );
            in_link_chain = is_link || is_hardlink;
            last_async_req_id = None;
            idx += 1;
            continue;
        }

        // Compute deferred linked successors (if any) BEFORE arming an async op so
        // they are attached atomically before any worker/recheck can complete it.
        let has_immediate_link_timeout = (is_link || is_hardlink)
            && batch
                .get(idx + 1)
                .is_some_and(|next| next.opcode == IORING_OP_LINK_TIMEOUT);
        let deferred_tail_start = if has_immediate_link_timeout {
            let next = &batch[idx + 1];
            if (next.flags & (IOSQE_IO_LINK | IOSQE_IO_HARDLINK)) != 0 {
                idx + 2
            } else {
                batch.len()
            }
        } else if is_link || is_hardlink {
            idx + 1
        } else {
            batch.len()
        };

        // Async `IORING_OP_POLL_ADD`.
        if sqe.opcode == IORING_OP_POLL_ADD {
            let mut deferred = match build_deferred_chain(
                batch,
                preimported_iovecs.as_deref_mut(),
                preimported_meta.as_deref_mut(),
                deferred_tail_start,
                is_hardlink,
                owner_ctx,
            ) {
                Ok(d) => d,
                Err(e) => {
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            };
            match arm_async_poll_add(
                state,
                sqe,
                fixed,
                is_async_flag || from_async_ctx,
                owner_ctx,
                &mut deferred,
            ) {
                Ok(PollAddOutcome::Armed(req_id)) => {
                    if has_immediate_link_timeout {
                        last_async_req_id = Some(req_id);
                        in_link_chain = true;
                        tail_already_deferred = true;
                        idx += 1;
                        continue;
                    }
                    if deferred_tail_start < batch.len() {
                        break;
                    }
                    in_link_chain = false;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Ok(PollAddOutcome::Immediate(r, cf)) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, r, cf, from_async_ctx);
                    if r < 0 && is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Err(e) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            }
        }

        // Async `IORING_OP_TIMEOUT`.
        if sqe.opcode == IORING_OP_TIMEOUT {
            let mut deferred = match build_deferred_chain(
                batch,
                preimported_iovecs.as_deref_mut(),
                preimported_meta.as_deref_mut(),
                deferred_tail_start,
                is_hardlink,
                owner_ctx,
            ) {
                Ok(d) => d,
                Err(e) => {
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            };
            match arm_async_timeout(state, sqe, None, owner_ctx, &mut deferred) {
                Ok(TimeoutArmOutcome::Armed(req_id)) => {
                    if has_immediate_link_timeout {
                        last_async_req_id = Some(req_id);
                        in_link_chain = true;
                        tail_already_deferred = true;
                        idx += 1;
                        continue;
                    }
                    if deferred_tail_start < batch.len() {
                        break;
                    }
                    in_link_chain = false;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Ok(TimeoutArmOutcome::ImmediateTimeout | TimeoutArmOutcome::LinkedTargetGone) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, IORING_ERR_ETIME, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Err(e) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            }
        }

        // Async multishot `IORING_OP_ACCEPT` (`IORING_ACCEPT_MULTISHOT`) and
        // multishot `IORING_OP_RECV` (`IORING_RECV_MULTISHOT`).
        if (sqe.opcode == IORING_OP_ACCEPT && (sqe.ioprio & IORING_ACCEPT_MULTISHOT) != 0)
            || (sqe.opcode == IORING_OP_RECV && (sqe.ioprio & IORING_RECV_MULTISHOT) != 0)
        {
            let buf_select = (sqe.flags & IOSQE_BUFFER_SELECT) != 0;
            let mut deferred = match build_deferred_chain(
                batch,
                preimported_iovecs.as_deref_mut(),
                preimported_meta.as_deref_mut(),
                deferred_tail_start,
                is_hardlink,
                owner_ctx,
            ) {
                Ok(d) => d,
                Err(e) => {
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            };
            let arm_res = if sqe.opcode == IORING_OP_ACCEPT {
                arm_async_multishot_accept(state, sqe, fixed, buf_select, owner_ctx, &mut deferred)
            } else {
                arm_async_multishot_recv(state, sqe, fixed, buf_select, owner_ctx, &mut deferred)
            };
            match arm_res {
                Ok(req_id) => {
                    if has_immediate_link_timeout {
                        last_async_req_id = Some(req_id);
                        in_link_chain = true;
                        tail_already_deferred = true;
                        idx += 1;
                        continue;
                    }
                    if deferred_tail_start < batch.len() {
                        break;
                    }
                    in_link_chain = false;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Err(e) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            }
        }

        // Async `io-wq` dispatch when `IOSQE_ASYNC` is set or running on `SQPOLL`/deferred worker.
        // Guard on `iowq_dispatch_eligible` BEFORE calling `build_deferred_chain`
        // so inline async-context ops (such as `IORING_OP_MSG_RING` in a deferred
        // `TIMEOUT -> MSG_RING -> WRITEV` link chain) never steal and drop the
        // tail's `preimported_iovecs` or `preimported_meta` snapshots.
        if (is_async_flag || from_async_ctx) && iowq_dispatch_eligible(sqe.opcode) {
            let mut deferred = match build_deferred_chain(
                batch,
                preimported_iovecs.as_deref_mut(),
                preimported_meta.as_deref_mut(),
                deferred_tail_start,
                is_hardlink,
                owner_ctx,
            ) {
                Ok(d) => d,
                Err(e) => {
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            };
            let preimported_cur = preimported_iovecs
                .as_deref_mut()
                .and_then(|s| s.get_mut(idx))
                .and_then(|slot| slot.take());
            match try_dispatch_iowq_sqe(
                state,
                sqe,
                from_async_ctx,
                owner_ctx,
                &mut deferred,
                preimported_cur,
            ) {
                Ok(Some(req_id)) => {
                    if has_immediate_link_timeout {
                        last_async_req_id = Some(req_id);
                        in_link_chain = true;
                        tail_already_deferred = true;
                        idx += 1;
                        continue;
                    }
                    if deferred_tail_start < batch.len() {
                        break;
                    }
                    in_link_chain = false;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
                Ok(None) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                }
                Err(e) => {
                    restore_deferred_chain_snapshots(
                        deferred,
                        deferred_tail_start,
                        preimported_iovecs.as_deref_mut(),
                        preimported_meta.as_deref_mut(),
                    );
                    publish_cqe(state, sqe.user_data, e as i32, 0, from_async_ctx);
                    if is_link && !is_hardlink {
                        link_broken = true;
                    }
                    in_link_chain = is_link || is_hardlink;
                    last_async_req_id = None;
                    idx += 1;
                    continue;
                }
            }
        }

        // Synchronous inline execution (for non-async syscall context or ring-local ops).
        let (r, cf) = if from_async_ctx {
            match sqe.opcode {
                IORING_OP_NOP => (0, 0),
                IORING_OP_POLL_REMOVE | IORING_OP_TIMEOUT_REMOVE | IORING_OP_ASYNC_CANCEL => {
                    match cancel_async_reqs(state, sqe) {
                        Ok(v) => (v as i32, 0),
                        Err(e) => (e as i32, 0),
                    }
                }
                IORING_OP_PROVIDE_BUFFERS => {
                    let res = if fixed
                        || sqe.fd <= 0
                        || sqe.off > u64::from(u16::MAX)
                        || sqe.op_flags != 0
                        || (sqe.len as usize) > MAX_RW_SIZE
                    {
                        Err(SyscallError::EINVAL)
                    } else {
                        let nr = sqe.fd as usize;
                        nr.checked_mul(sqe.len as usize)
                            .ok_or(SyscallError::EFAULT)
                            .and_then(|tb| {
                                if tb > 0 {
                                    if sqe.addr == 0 {
                                        return Err(SyscallError::EFAULT);
                                    }
                                    validate_user_ptr_mut(sqe.addr as *mut u8, tb)?;
                                }
                                state.provided_buffers.lock().provide(
                                    sqe.buf_index,
                                    sqe.addr,
                                    sqe.len,
                                    nr,
                                    sqe.off as u16,
                                    owner_ctx.cloned(),
                                )?;
                                Ok(0)
                            })
                    };
                    match res {
                        Ok(v) => (v, 0),
                        Err(e) => (e as i32, 0),
                    }
                }
                IORING_OP_REMOVE_BUFFERS => {
                    let res = if fixed
                        || sqe.fd <= 0
                        || sqe.addr != 0
                        || sqe.len != 0
                        || sqe.off != 0
                        || sqe.op_flags != 0
                    {
                        Err(SyscallError::EINVAL)
                    } else {
                        state
                            .provided_buffers
                            .lock()
                            .remove(sqe.buf_index, sqe.fd as usize)
                    };
                    match res {
                        Ok(v) => (v as i32, 0),
                        Err(e) => (e as i32, 0),
                    }
                }
                IORING_OP_MSG_RING => {
                    match execute_io_uring_msg_ring(
                        sqe,
                        fixed,
                        (sqe.flags & IOSQE_BUFFER_SELECT) != 0,
                        owner_ctx,
                        in_completion_drain,
                    ) {
                        Ok(v) => (v as i32, 0),
                        Err(e) => (e as i32, 0),
                    }
                }
                IORING_OP_EPOLL_CTL | IORING_OP_FSETXATTR | IORING_OP_SETXATTR
                | IORING_OP_FGETXATTR | IORING_OP_GETXATTR | IORING_OP_FTRUNCATE
                | IORING_OP_BIND | IORING_OP_LISTEN => {
                    if state.sqpoll_enabled {
                        (SyscallError::EOPNOTSUPP as i32, 0)
                    } else {
                        let meta_cur = preimported_meta
                            .as_deref_mut()
                            .and_then(|s| s.get_mut(idx))
                            .and_then(|slot| slot.take());
                        execute_deferred_owner_syscall_sqe(
                            sqe,
                            fixed,
                            (sqe.flags & IOSQE_BUFFER_SELECT) != 0,
                            owner_ctx,
                            meta_cur,
                        )
                    }
                }
                _ => (SyscallError::EOPNOTSUPP as i32, 0),
            }
        } else {
            execute_io_uring_sqe(state, sqe, owner_ctx)
        };
        if r < 0 && is_link && !is_hardlink {
            link_broken = true;
        }
        publish_cqe(state, sqe.user_data, r, cf, from_async_ctx);
        if is_link || is_hardlink {
            in_link_chain = true;
        } else {
            in_link_chain = false;
            link_broken = false;
        }
        last_async_req_id = None;
        idx += 1;
    }

    batch.len()
}

pub struct IoUringFile {
    pub state: Arc<IoUringState>,
}

impl crate::process::FileOps for IoUringFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "io_uring"
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        if self.state.has_pending_cqes() {
            let ready = (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16;
            Some(ready & events)
        } else {
            Some(0)
        }
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let weak = alloc::sync::Weak::from_raw(ptr as *const IoUringState);
            let status = if let Some(state) = weak.upgrade() {
                crate::poll::PollStatus {
                    readable: state.has_pending_cqes(),
                    writable: false,
                    hup: false,
                    err: false,
                    rdhup: false,
                }
            } else {
                crate::poll::PollStatus {
                    readable: false,
                    writable: false,
                    hup: true,
                    err: false,
                    rdhup: false,
                }
            };
            let _ = alloc::sync::Weak::into_raw(weak);
            status
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let weak = alloc::sync::Weak::from_raw(ptr as *const IoUringState);
            let cloned = weak.clone();
            let _ = alloc::sync::Weak::into_raw(weak);
            alloc::sync::Weak::into_raw(cloned) as *const ()
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Weak::from_raw(ptr as *const IoUringState));
        }
        let raw = alloc::sync::Weak::into_raw(Arc::downgrade(&self.state)) as *const ();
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
            wait_key: Some(crate::wait_key::WaitKey::IoUring(self.state.id)),
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id, 0o100600))
    }
}

/// Called from `sys_mmap` when `fd >= 0` on a non-anonymous mapping.
pub(super) fn try_io_uring_mmap_backing(
    proc: &crate::process::Process,
    fd: i32,
    offset: u64,
    length_aligned: usize,
    is_shared: bool,
    prot: i32,
) -> Option<Result<Arc<crate::fork::SharedAnonPages>, SyscallError>> {
    let fd_obj = proc.get_fd(fd)?;
    let uring = fd_obj.as_any().downcast_ref::<IoUringFile>()?;
    if !is_shared || (prot & PROT_EXEC) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let backing = match offset {
        IORING_OFF_SQ_RING | IORING_OFF_CQ_RING => Arc::clone(&uring.state.ring_pages),
        IORING_OFF_SQES => Arc::clone(&uring.state.sqe_pages),
        _ => return Some(Err(SyscallError::EINVAL)),
    };
    let max_len = backing.page_count().saturating_mul(0x1000);
    if length_aligned == 0 || length_aligned > max_len {
        return Some(Err(SyscallError::EINVAL));
    }
    Some(Ok(backing))
}

fn round_up_pow2_clamped(n: u32, max_v: u32) -> Result<u32, SyscallError> {
    if n == 0 {
        return Err(SyscallError::EINVAL);
    }
    let capped = n.min(max_v);
    Ok(capped.next_power_of_two().min(max_v))
}

/// io_uring_setup(425) - create an `io_uring` instance with shared SQ/CQ/SQE memory rings.
pub(super) fn sys_io_uring_setup(entries: u32, params_ptr: *mut u8) -> SyscallResult {
    let mut params: IoUringParams = copy_struct_in(params_ptr)?;
    if params.resv != [0u32; 3] {
        return Err(SyscallError::EINVAL);
    }
    if (params.flags & !IORING_SETUP_SUPPORTED_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let sqpoll_enabled = (params.flags & IORING_SETUP_SQPOLL) != 0;
    if (params.flags & IORING_SETUP_SQ_AFF) != 0 {
        if !sqpoll_enabled || (params.sq_thread_cpu as usize) >= cpu_local::max_cpus() {
            return Err(SyscallError::EINVAL);
        }
    }
    if sqpoll_enabled
        && !current_has_root_cap(CAP_SYS_NICE)?
        && !current_has_root_cap(CAP_SYS_ADMIN)?
    {
        return Err(SyscallError::EPERM);
    }
    const IORING_MAX_ENTRIES: u32 = 32_768;
    const IORING_MAX_CQ_ENTRIES: u32 = 65_536;
    let clamp = (params.flags & IORING_SETUP_CLAMP) != 0;
    if entries == 0 || (!clamp && entries > IORING_MAX_ENTRIES) {
        return Err(SyscallError::EINVAL);
    }
    let sq_entries = round_up_pow2_clamped(entries, IORING_MAX_ENTRIES)?;
    let cq_entries = if (params.flags & IORING_SETUP_CQSIZE) != 0 {
        if params.cq_entries < sq_entries || (!clamp && params.cq_entries > IORING_MAX_CQ_ENTRIES) {
            return Err(SyscallError::EINVAL);
        }
        round_up_pow2_clamped(params.cq_entries, IORING_MAX_CQ_ENTRIES)?
    } else {
        (sq_entries.saturating_mul(2)).min(IORING_MAX_CQ_ENTRIES)
    };

    let cqe_bytes = (cq_entries as usize)
        .checked_mul(16)
        .ok_or(SyscallError::EINVAL)?;
    let sq_array_off = (RING_OFF_CQES + cqe_bytes + 63) & !63;
    let sq_array_bytes = (sq_entries as usize)
        .checked_mul(4)
        .ok_or(SyscallError::EINVAL)?;
    let ring_total_bytes = ((sq_array_off + sq_array_bytes) + 0xfff) & !0xfff;
    let sqe_total_bytes = (((sq_entries as usize) * 64) + 0xfff) & !0xfff;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (cgroup_id, owner_ctx) = {
        let proc = proc_arc.lock();
        let mm_exec_gen = proc.mm.lock().mm_exec_gen;
        (
            proc.cgroup_id,
            IoUringOwnerCtx {
                pid,
                proc_weak: Arc::downgrade(&proc_arc),
                mm_ptr: Arc::as_ptr(&proc.mm) as usize,
                root_phys: proc.memory_space as u64,
                mm_exec_gen,
                user_ns: Arc::clone(&proc.user_ns),
            },
        )
    };

    let ring_pages = crate::fork::SharedAnonPages::try_new(ring_total_bytes)
        .map_err(|_| SyscallError::ENOMEM)?;
    ring_pages
        .ensure_all_pages_allocated(cgroup_id)
        .map_err(|_| SyscallError::ENOMEM)?;

    let sqe_pages =
        crate::fork::SharedAnonPages::try_new(sqe_total_bytes).map_err(|_| SyscallError::ENOMEM)?;
    sqe_pages
        .ensure_all_pages_allocated(cgroup_id)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Initialize ring header fields directly in shared memory.
    let sq_mask = sq_entries - 1;
    let cq_mask = cq_entries - 1;
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_HEAD, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_TAIL, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_MASK, sq_mask);
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_ENTRIES, sq_entries);
    let sq_thread_idle_ms = if sqpoll_enabled {
        if params.sq_thread_idle == 0 {
            1_000
        } else {
            params.sq_thread_idle
        }
    } else {
        0
    };
    let _ = ring_pages.store_u32_release(
        RING_OFF_SQ_FLAGS,
        if sqpoll_enabled {
            IORING_SQ_NEED_WAKEUP
        } else {
            0
        },
    );
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_DROPPED, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_HEAD, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_TAIL, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_MASK, cq_mask);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_ENTRIES, cq_entries);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_OVERFLOW, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_FLAGS, 0);

    params.sq_entries = sq_entries;
    params.cq_entries = cq_entries;
    params.features = IORING_FEAT_SINGLE_MMAP
        | IORING_FEAT_SUBMIT_STABLE
        | IORING_FEAT_NODROP
        | IORING_FEAT_FAST_POLL
        | IORING_FEAT_SQPOLL_NONFIXED;
    params.sq_off = IoSqringOffsets {
        head: RING_OFF_SQ_HEAD as u32,
        tail: RING_OFF_SQ_TAIL as u32,
        ring_mask: RING_OFF_SQ_MASK as u32,
        ring_entries: RING_OFF_SQ_ENTRIES as u32,
        flags: RING_OFF_SQ_FLAGS as u32,
        dropped: RING_OFF_SQ_DROPPED as u32,
        array: sq_array_off as u32,
        resv1: 0,
        user_addr: 0,
    };
    params.cq_off = IoCqringOffsets {
        head: RING_OFF_CQ_HEAD as u32,
        tail: RING_OFF_CQ_TAIL as u32,
        ring_mask: RING_OFF_CQ_MASK as u32,
        ring_entries: RING_OFF_CQ_ENTRIES as u32,
        overflow: RING_OFF_CQ_OVERFLOW as u32,
        cqes: RING_OFF_CQES as u32,
        flags: RING_OFF_CQ_FLAGS as u32,
        resv1: 0,
        user_addr: 0,
    };

    let sqpoll_quota = if sqpoll_enabled {
        Some(SqpollQuotaGuard::try_acquire()?)
    } else {
        None
    };

    copy_struct_out(params_ptr, &params)?;

    let ring_id = next_security_obj_id()?;
    let sqpoll_ctrl = if sqpoll_enabled {
        Some(
            Arc::try_new(SqpollControl {
                waitq: net::WaitQueue::new_const(),
                closing: AtomicBool::new(false),
                ring_id,
                idle_ms: sq_thread_idle_ms,
            })
            .map_err(|_| SyscallError::ENOMEM)?,
        )
    } else {
        None
    };

    let state = Arc::try_new(IoUringState {
        id: ring_id,
        sq_entries,
        cq_entries,
        sq_array_off,
        sqpoll_enabled,
        sq_thread_idle_ms,
        ring_pages,
        sqe_pages,
        disabled: AtomicBool::new((params.flags & IORING_SETUP_R_DISABLED) != 0),
        submit_lock: spin::Mutex::new(()),
        inflight_sqes: AtomicU32::new(0),
        registered_files: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        registered_buffers: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        registered_eventfd: spin::Mutex::new(None),
        eventfd_async: AtomicBool::new(false),
        provided_buffers: spin::Mutex::new(IoUringProvidedBufTable::new()),
        iowq_max_workers: spin::Mutex::new([16, 16]),
        owner: Some(owner_ctx),
        closing: AtomicBool::new(false),
        poll_recheck_queued: AtomicBool::new(false),
        msg_drain_pending: AtomicBool::new(false),
        cq_posted_seq: AtomicU64::new(0),
        iowq_inflight: AtomicU32::new(0),
        pending_iowq: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        async_reqs: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        pending_deferred_chains: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        completion_drain_state: AtomicU8::new(DRAIN_IDLE),
        sq_flags_shadow: AtomicU32::new(if sqpoll_enabled {
            IORING_SQ_NEED_WAKEUP
        } else {
            0
        }),
        sq_flags_lock: spin::Mutex::new(()),
        cq_overflow: spin::Mutex::new(mm::AdmittedDeque::new(mm::HeapClass::CoreProcess)),
        sqpoll_quota_held: sqpoll_quota.map_or(false, SqpollQuotaGuard::into_held),
        sqpoll_ctrl: sqpoll_ctrl.clone(),
        sqpoll_handle: spin::Mutex::new(None),
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    if IO_URING_RINGS
        .lock()
        .try_insert(ring_id, Arc::downgrade(&state))
        .is_err()
    {
        return Err(SyscallError::ENOMEM);
    }

    #[cfg(not(feature = "host_harness"))]
    if let Some(ctrl) = sqpoll_ctrl {
        let pinned_cpu = if (params.flags & IORING_SETUP_SQ_AFF) != 0 {
            Some(params.sq_thread_cpu as usize)
        } else {
            None
        };
        if SQPOLL_ARGS.lock().try_insert(ring_id, ctrl).is_err() {
            return Err(SyscallError::ENOMEM);
        }
        match crate::kthread::kthread_create_with_options(
            "io_sqp",
            crate::kthread::KTHREAD_DEFAULT_PRIORITY,
            crate::kthread::KTHREAD_DEFAULT_NICE,
            pinned_cpu,
            sqpoll_thread_fn,
            ring_id as usize,
        ) {
            Ok(handle) => {
                let _ = crate::kthread::kthread_wake(&handle);
                *state.sqpoll_handle.lock() = Some(handle);
            }
            Err(_) => {
                let _ = SQPOLL_ARGS.lock().remove(&ring_id);
                return Err(SyscallError::EAGAIN);
            }
        }
    }

    install_anon_security_fd(IoUringFile { state }, true)
}

fn clone_registered_file(state: &IoUringState, index: i32) -> Result<FileDescriptor, SyscallError> {
    if index < 0 {
        return Err(SyscallError::EBADF);
    }
    let files = state.registered_files.lock();
    let slot = files
        .as_slice()
        .get(index as usize)
        .ok_or(SyscallError::EBADF)?;
    let desc = slot.as_ref().ok_or(SyscallError::EBADF)?;
    desc.try_clone_box().map_err(|_| SyscallError::ENOMEM)
}

fn validate_registered_buffer(
    state: &IoUringState,
    buf_index: u16,
    addr: u64,
    len: u32,
) -> Result<(), SyscallError> {
    let bufs = state.registered_buffers.lock();
    let &(base, reg_len) = bufs
        .as_slice()
        .get(buf_index as usize)
        .ok_or(SyscallError::EFAULT)?;
    let req_start = addr as usize;
    let req_end = req_start
        .checked_add(len as usize)
        .ok_or(SyscallError::EFAULT)?;
    let reg_end = base.checked_add(reg_len).ok_or(SyscallError::EFAULT)?;
    if req_start < base || req_end > reg_end {
        return Err(SyscallError::EFAULT);
    }
    Ok(())
}

fn fixed_file_read(
    desc: &FileDescriptor,
    buf: *mut u8,
    count: usize,
    offset: u64,
) -> SyscallResult {
    if count == 0 {
        return Ok(0);
    }
    if count > MAX_RW_SIZE {
        return Err(SyscallError::E2BIG);
    }
    validate_user_ptr_mut(buf, count)?;
    let direct = desc.direct_rw_arm().ok_or(SyscallError::EOPNOTSUPP)?;
    let mut tmp = IoScratchBuffer::try_zeroed(count)?;
    if offset == u64::MAX {
        direct.read_with_commit(tmp.as_mut_slice(), &mut |chunk| copy_to_user(buf, chunk))
    } else {
        if (offset as i64) < 0 {
            return Err(SyscallError::EINVAL);
        }
        let n = direct.pread(offset, tmp.as_mut_slice())?;
        let n = n.min(tmp.len());
        if n > 0 {
            copy_to_user(buf, &tmp.as_slice()[..n])?;
        }
        Ok(n)
    }
}

fn fixed_file_write(
    desc: &FileDescriptor,
    buf: *const u8,
    count: usize,
    offset: u64,
) -> SyscallResult {
    if count == 0 {
        return Ok(0);
    }
    if count > MAX_RW_SIZE {
        return Err(SyscallError::E2BIG);
    }
    validate_user_ptr(buf, count)?;
    let direct = desc.direct_rw_arm().ok_or(SyscallError::EOPNOTSUPP)?;
    let tmp = IoScratchBuffer::try_from_user(buf, count)?;
    if offset == u64::MAX {
        direct.write(tmp.as_slice())
    } else {
        if (offset as i64) < 0 {
            return Err(SyscallError::EINVAL);
        }
        direct.pwrite(offset, tmp.as_slice())
    }
}

fn execute_io_uring_poll_add(state: &IoUringState, sqe: &IoUringSqe, fixed: bool) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let mask = (sqe.op_flags & 0xffff) as i16;
    let watch = mask | crate::poll::POLLERR | crate::poll::POLLHUP;
    let fixed_desc = if fixed {
        Some(clone_registered_file(state, sqe.fd)?)
    } else {
        None
    };
    let classify = || -> Result<super::poll::FdKind, SyscallError> {
        let kind = crate::process::with_process_ref(pid, |process| {
            let proc = process.lock();
            if let Some(ref desc) = fixed_desc {
                super::poll::poll_classify_ops(&proc, &**desc)
            } else {
                super::poll::poll_classify(&proc, sqe.fd)
            }
        })
        .ok_or(SyscallError::ESRCH)?;
        if matches!(kind, super::poll::FdKind::Nval | super::poll::FdKind::Skip) {
            return Err(SyscallError::EBADF);
        }
        Ok(kind)
    };

    let kind = classify()?;
    let revents = super::poll::poll_probe(&kind) & watch;
    if revents != 0 {
        return Ok((revents as u16) as usize);
    }

    // Wait event-driven until a watched readiness bit becomes set (or a signal arrives).
    let wait_key = kind.wait_key();
    let mut keys_buf = [crate::wait_key::WaitKey::ConsoleStdin; 1];
    let guard = wait_key.and_then(|wk| {
        keys_buf[0] = wk;
        crate::wait_key::PollWaitGuard::try_acquire(&keys_buf)
    });
    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }
        let cur_kind = classify()?;
        let cur_revents = super::poll::poll_probe(&cur_kind) & watch;
        if cur_revents != 0 {
            return Ok((cur_revents as u16) as usize);
        }
        if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
            return Err(SyscallError::EINTR);
        }
        if let Some(ref g) = guard {
            let _ = g.wait_with_timeout(Some(5_000_000));
        } else {
            crate::scheduler_hook::force_reschedule();
        }
    }
}

fn execute_io_uring_timeout(state: &IoUringState, sqe: &IoUringSqe) -> i32 {
    if sqe.len != 1 || sqe.addr == 0 {
        return SyscallError::EINVAL as i32;
    }
    if (sqe.op_flags & !IORING_TIMEOUT_ABS) != 0 {
        return SyscallError::EINVAL as i32;
    }
    let mut ts_raw = [0u8; 16];
    if copy_from_user(&mut ts_raw, sqe.addr as *const u8).is_err() {
        return SyscallError::EFAULT as i32;
    }
    let tv_sec = i64::from_ne_bytes([
        ts_raw[0], ts_raw[1], ts_raw[2], ts_raw[3], ts_raw[4], ts_raw[5], ts_raw[6], ts_raw[7],
    ]);
    let tv_nsec = i64::from_ne_bytes([
        ts_raw[8], ts_raw[9], ts_raw[10], ts_raw[11], ts_raw[12], ts_raw[13], ts_raw[14],
        ts_raw[15],
    ]);
    if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
        return SyscallError::EINVAL as i32;
    }
    let req_ns = (tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(tv_nsec as u64);
    let now_mono = crate::time::monotonic_ns();
    let deadline = if (sqe.op_flags & IORING_TIMEOUT_ABS) != 0 {
        req_ns
    } else {
        now_mono.saturating_add(req_ns)
    };
    let Some(pid) = current_pid() else {
        return SyscallError::ESRCH as i32;
    };
    let target_events = sqe.off.min(u64::from(u32::MAX)) as u32;
    let start_cq_tail = state
        .ring_pages
        .load_u32_acquire(RING_OFF_CQ_TAIL)
        .unwrap_or(0);
    let wait_keys = [crate::wait_key::WaitKey::IoUring(state.id)];
    let guard = crate::wait_key::PollWaitGuard::try_acquire(&wait_keys);
    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }
        if target_events > 0 {
            let cur_tail = state
                .ring_pages
                .load_u32_acquire(RING_OFF_CQ_TAIL)
                .unwrap_or(start_cq_tail);
            if cur_tail.wrapping_sub(start_cq_tail) >= target_events {
                return 0;
            }
        }
        let now = crate::time::monotonic_ns();
        if now >= deadline {
            break;
        }
        if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
            return SyscallError::EINTR as i32;
        }
        let rem_ns = deadline.saturating_sub(now);
        if let Some(ref g) = guard {
            let _ = g.wait_with_timeout(Some(rem_ns));
        } else {
            crate::scheduler_hook::force_reschedule();
            #[cfg(target_os = "none")]
            unsafe {
                core::arch::asm!("hlt", options(nomem, nostack, preserves_flags));
            }
            #[cfg(not(target_os = "none"))]
            core::hint::spin_loop();
        }
    }
    IORING_ERR_ETIME
}

fn update_registered_files_from_user(
    state: &IoUringState,
    pid: crate::process::ProcessId,
    offset: usize,
    count: usize,
    fds_ptr: usize,
) -> SyscallResult {
    if count == 0 || count > IORING_MAX_REGISTERED_FILES {
        return Err(SyscallError::EINVAL);
    }
    if fds_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw_fds = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    raw_fds
        .try_reserve(count)
        .map_err(|_| SyscallError::ENOMEM)?;
    for i in 0..count {
        let mut raw = [0u8; 4];
        let ptr = fds_ptr.checked_add(i * 4).ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut raw, ptr)?;
        raw_fds
            .try_push(i32::from_ne_bytes(raw))
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    let mut updates: mm::AdmittedVec<Option<FileDescriptor>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    updates
        .try_reserve(count)
        .map_err(|_| SyscallError::ENOMEM)?;
    crate::process::with_process_ref(pid, |process| -> Result<(), SyscallError> {
        let proc = process.lock();
        for &target_fd in raw_fds.as_slice() {
            if target_fd == -1 {
                updates.try_push(None).map_err(|_| SyscallError::ENOMEM)?;
                continue;
            }
            let fd_obj = proc.get_fd(target_fd).ok_or(SyscallError::EBADF)?;
            if fd_obj.as_any().is::<IoUringFile>()
                || fd_obj.as_any().is::<super::abi::UnixSocketFile>()
                || fd_obj.as_any().is::<super::abi::EpollFile>()
            {
                return Err(SyscallError::EINVAL);
            }
            let cloned = fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)?;
            updates
                .try_push(Some(cloned))
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(())
    })
    .ok_or(SyscallError::ESRCH)??;
    let mut displaced: mm::AdmittedVec<Option<FileDescriptor>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    displaced
        .try_reserve(count)
        .map_err(|_| SyscallError::ENOMEM)?;
    {
        let mut files = state.registered_files.lock();
        if files.is_empty() {
            return Err(SyscallError::ENXIO);
        }
        let end = offset.checked_add(count).ok_or(SyscallError::EINVAL)?;
        if end > files.len() {
            return Err(SyscallError::EINVAL);
        }
        let dst = files.as_mut_slice();
        let src = updates.as_mut_slice();
        for i in 0..count {
            let prev = core::mem::replace(&mut dst[offset + i], src[i].take());
            let _ = displaced.try_push(prev);
        }
    }
    drop(displaced);
    Ok(count)
}

/// Validate `IORING_OP_MSG_RING` SQE fields against Linux `<linux/io_uring.h>`
/// (`IORING_MSG_DATA` contract) and return the target CQE flags on success.
fn validate_msg_ring_sqe(
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
) -> Result<u32, SyscallError> {
    if fixed
        || buf_select
        || sqe.buf_index != 0
        || sqe.personality != 0
        || sqe.pad2 != 0
        || (sqe.op_flags & !IORING_MSG_RING_SUPPORTED_FLAGS) != 0
    {
        return Err(SyscallError::EINVAL);
    }
    match sqe.addr {
        IORING_MSG_DATA => {
            if sqe.ioprio != 0 || sqe.addr3 != 0 || (sqe.op_flags & IORING_MSG_RING_CQE_SKIP) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pass_flags = (sqe.op_flags & IORING_MSG_RING_FLAGS_PASS) != 0;
            if !pass_flags && sqe.splice_fd_in != 0 {
                return Err(SyscallError::EINVAL);
            }
            Ok(if pass_flags {
                sqe.splice_fd_in as u32
            } else {
                0
            })
        }
        IORING_MSG_SEND_FD => Err(SyscallError::EOPNOTSUPP),
        _ => Err(SyscallError::EINVAL),
    }
}

/// Post one auxiliary `IORING_OP_MSG_RING` CQE to `target_state`, waking any
/// waiters/eventfd (`from_async = true`) and draining count-based timeouts /
/// deferred chains iteratively in O(1) kernel stack space (handing nested
/// targets back to the outermost `drain_ring_completions` loop when
/// `defer_drain` is true).
fn post_msg_ring_cqe(
    target_state: &IoUringState,
    user_data: u64,
    res: i32,
    cqe_flags: u32,
    defer_drain: bool,
) -> Result<(), SyscallError> {
    if target_state.closing.load(Ordering::Acquire) || target_state.disabled.load(Ordering::Acquire)
    {
        return Err(SyscallError::EBADF);
    }
    if write_cqe_slot_inner(target_state, user_data, res, cqe_flags, false).is_none() {
        return Err(SyscallError::EOVERFLOW);
    }
    notify_cqe_published(target_state, true);
    if defer_drain {
        enqueue_msg_ring_drain(target_state);
    } else {
        drain_ring_completions(target_state);
    }
    Ok(())
}

fn execute_io_uring_msg_ring(
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    defer_drain: bool,
) -> SyscallResult {
    let target_cqe_flags = validate_msg_ring_sqe(sqe, fixed, buf_select)?;
    if sqe.fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let target_state = if let Some(ctx) = owner_ctx {
        ctx.resolve_io_uring_state(sqe.fd)?
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(
            pid,
            |process| -> Result<Arc<IoUringState>, SyscallError> {
                let proc = process.lock();
                let fd_obj = proc.get_fd(sqe.fd).ok_or(SyscallError::EBADF)?;
                let uring = fd_obj
                    .as_any()
                    .downcast_ref::<IoUringFile>()
                    .ok_or(SyscallError::EOPNOTSUPP)?;
                Ok(Arc::clone(&uring.state))
            },
        )
        .ok_or(SyscallError::ESRCH)??
    };
    post_msg_ring_cqe(
        &target_state,
        sqe.off,
        sqe.len as i32,
        target_cqe_flags,
        defer_drain,
    )?;
    Ok(0)
}

fn execute_io_uring_sqe(
    state: &IoUringState,
    sqe: &IoUringSqe,
    owner_ctx: Option<&IoUringOwnerCtx>,
) -> (i32, u32) {
    if (sqe.flags & !IOSQE_SUPPORTED_FLAGS) != 0 {
        return (SyscallError::EOPNOTSUPP as i32, 0);
    }
    let fixed = (sqe.flags & IOSQE_FIXED_FILE) != 0;
    let buf_select = (sqe.flags & IOSQE_BUFFER_SELECT) != 0;
    if buf_select && !matches!(sqe.opcode, IORING_OP_READ | IORING_OP_RECV) {
        return (SyscallError::EINVAL as i32, 0);
    }
    if sqe.opcode == IORING_OP_TIMEOUT {
        return (execute_io_uring_timeout(state, sqe), 0);
    }
    if buf_select {
        let fallback_owner = if owner_ctx.is_none() {
            IoUringOwnerCtx::capture_current()
        } else {
            None
        };
        let eff_owner = owner_ctx.or(fallback_owner.as_ref());
        let picked = match pop_provided_or_pbuf_ring(state, sqe.buf_index, eff_owner) {
            Ok(b) => b,
            Err(e) => return (e as i32, 0),
        };
        let eff_len = if sqe.len == 0 {
            picked.buf.len as usize
        } else {
            (sqe.len.min(picked.buf.len)) as usize
        };
        let io_res: SyscallResult = match sqe.opcode {
            IORING_OP_READ => {
                if fixed {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        fixed_file_read(&desc, picked.buf.addr as *mut u8, eff_len, sqe.off)
                    })
                } else if sqe.off == u64::MAX {
                    sys_read(sqe.fd, picked.buf.addr as *mut u8, eff_len, None)
                } else {
                    sys_pread64(sqe.fd, picked.buf.addr as *mut u8, eff_len, sqe.off as i64)
                }
            }
            IORING_OP_RECV => {
                if fixed || (sqe.ioprio & !IORING_RECV_MULTISHOT) != 0 {
                    Err(SyscallError::EINVAL)
                } else {
                    sys_recvfrom(
                        sqe.fd,
                        picked.buf.addr as *mut u8,
                        eff_len,
                        sqe.op_flags as i32,
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        None,
                    )
                }
            }
            _ => Err(SyscallError::EINVAL),
        };
        return match io_res {
            Ok(v) => {
                commit_provided_or_pbuf_ring(state, sqe.buf_index, &picked);
                (
                    v as i32,
                    IORING_CQE_F_BUFFER | (u32::from(picked.buf.bid) << IORING_CQE_BUFFER_SHIFT),
                )
            }
            Err(e) => {
                restore_provided_or_pbuf_ring(state, sqe.buf_index, picked);
                (e as i32, 0)
            }
        };
    }
    let res: SyscallResult = match sqe.opcode {
        IORING_OP_NOP => Ok(0),
        IORING_OP_READ => {
            if fixed {
                clone_registered_file(state, sqe.fd).and_then(|desc| {
                    fixed_file_read(&desc, sqe.addr as *mut u8, sqe.len as usize, sqe.off)
                })
            } else if sqe.off == u64::MAX {
                sys_read(sqe.fd, sqe.addr as *mut u8, sqe.len as usize, None)
            } else {
                sys_pread64(
                    sqe.fd,
                    sqe.addr as *mut u8,
                    sqe.len as usize,
                    sqe.off as i64,
                )
            }
        }
        IORING_OP_WRITE => {
            if fixed {
                clone_registered_file(state, sqe.fd).and_then(|desc| {
                    fixed_file_write(&desc, sqe.addr as *const u8, sqe.len as usize, sqe.off)
                })
            } else if sqe.off == u64::MAX {
                sys_write(sqe.fd, sqe.addr as *const u8, sqe.len as usize, None)
            } else {
                sys_pwrite64(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.len as usize,
                    sqe.off as i64,
                )
            }
        }
        IORING_OP_READ_FIXED => validate_registered_buffer(state, sqe.buf_index, sqe.addr, sqe.len)
            .and_then(|()| {
                if fixed {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        fixed_file_read(&desc, sqe.addr as *mut u8, sqe.len as usize, sqe.off)
                    })
                } else if sqe.off == u64::MAX {
                    sys_read(sqe.fd, sqe.addr as *mut u8, sqe.len as usize, None)
                } else {
                    sys_pread64(
                        sqe.fd,
                        sqe.addr as *mut u8,
                        sqe.len as usize,
                        sqe.off as i64,
                    )
                }
            }),
        IORING_OP_WRITE_FIXED => {
            validate_registered_buffer(state, sqe.buf_index, sqe.addr, sqe.len).and_then(|()| {
                if fixed {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        fixed_file_write(&desc, sqe.addr as *const u8, sqe.len as usize, sqe.off)
                    })
                } else if sqe.off == u64::MAX {
                    sys_write(sqe.fd, sqe.addr as *const u8, sqe.len as usize, None)
                } else {
                    sys_pwrite64(
                        sqe.fd,
                        sqe.addr as *const u8,
                        sqe.len as usize,
                        sqe.off as i64,
                    )
                }
            })
        }
        IORING_OP_READV => {
            if fixed {
                let iov_cnt = sqe.len as usize;
                if iov_cnt > 1024 {
                    Err(SyscallError::EINVAL)
                } else {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        let mut total = 0usize;
                        let mut cur_off = sqe.off;
                        for idx in 0..iov_cnt {
                            let mut raw = [0u8; 16];
                            let ptr = (sqe.addr as usize)
                                .checked_add(idx * 16)
                                .ok_or(SyscallError::EFAULT)?
                                as *const u8;
                            copy_from_user(&mut raw, ptr)?;
                            let base = u64::from_ne_bytes(raw[0..8].try_into().unwrap()) as *mut u8;
                            let len = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
                            if len == 0 {
                                continue;
                            }
                            match fixed_file_read(&desc, base, len, cur_off) {
                                Ok(n) => {
                                    total = total.saturating_add(n);
                                    if cur_off != u64::MAX {
                                        cur_off = cur_off.saturating_add(n as u64);
                                    }
                                    if n < len {
                                        break;
                                    }
                                }
                                Err(_) if total > 0 => break,
                                Err(e) => return Err(e),
                            }
                        }
                        Ok(total)
                    })
                }
            } else if sqe.off == u64::MAX {
                sys_readv(sqe.fd, sqe.addr as *const Iovec, sqe.len as usize)
            } else {
                sys_preadv(
                    sqe.fd,
                    sqe.addr as *const Iovec,
                    sqe.len as usize,
                    sqe.off,
                    0,
                )
            }
        }
        IORING_OP_WRITEV => {
            if fixed {
                let iov_cnt = sqe.len as usize;
                if iov_cnt > 1024 {
                    Err(SyscallError::EINVAL)
                } else {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        let mut total = 0usize;
                        let mut cur_off = sqe.off;
                        for idx in 0..iov_cnt {
                            let mut raw = [0u8; 16];
                            let ptr = (sqe.addr as usize)
                                .checked_add(idx * 16)
                                .ok_or(SyscallError::EFAULT)?
                                as *const u8;
                            copy_from_user(&mut raw, ptr)?;
                            let base =
                                u64::from_ne_bytes(raw[0..8].try_into().unwrap()) as *const u8;
                            let len = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
                            if len == 0 {
                                continue;
                            }
                            match fixed_file_write(&desc, base, len, cur_off) {
                                Ok(n) => {
                                    total = total.saturating_add(n);
                                    if cur_off != u64::MAX {
                                        cur_off = cur_off.saturating_add(n as u64);
                                    }
                                    if n < len {
                                        break;
                                    }
                                }
                                Err(_) if total > 0 => break,
                                Err(e) => return Err(e),
                            }
                        }
                        Ok(total)
                    })
                }
            } else if sqe.off == u64::MAX {
                sys_writev(sqe.fd, sqe.addr as *const Iovec, sqe.len as usize)
            } else {
                sys_pwritev(
                    sqe.fd,
                    sqe.addr as *const Iovec,
                    sqe.len as usize,
                    sqe.off,
                    0,
                )
            }
        }
        IORING_OP_FSYNC => {
            if fixed {
                clone_registered_file(state, sqe.fd).and_then(|desc| {
                    if let Some(res) = desc.try_fsync_fast() {
                        res.map(|()| 0)
                    } else {
                        desc.fsync_file().map(|()| 0)
                    }
                })
            } else if (sqe.op_flags & 1) != 0 {
                sys_fdatasync(sqe.fd, None)
            } else {
                sys_fsync(sqe.fd, None)
            }
        }
        IORING_OP_POLL_ADD => execute_io_uring_poll_add(state, sqe, fixed),
        IORING_OP_POLL_REMOVE | IORING_OP_TIMEOUT_REMOVE | IORING_OP_ASYNC_CANCEL => {
            cancel_async_reqs(state, sqe)
        }
        IORING_OP_LINK_TIMEOUT => {
            // Standalone/post-completion linked timeout completes with `-ECANCELED`.
            Err(SyscallError::ECANCELED)
        }
        IORING_OP_SYNC_FILE_RANGE => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_sync_file_range(sqe.fd, sqe.off as i64, sqe.len as i64, sqe.op_flags)
            }
        }
        IORING_OP_FALLOCATE => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_fallocate(sqe.fd, sqe.len as i32, sqe.off as i64, sqe.addr as i64)
            }
        }
        IORING_OP_SOCKET => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_socket(sqe.fd, sqe.off as i32, sqe.len as i32)
            }
        }
        IORING_OP_ACCEPT => {
            if fixed || (sqe.ioprio & !IORING_ACCEPT_MULTISHOT) != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_accept4(
                    sqe.fd,
                    sqe.addr as *mut SockAddrIn,
                    sqe.off as *mut u32,
                    sqe.op_flags as i32,
                )
            }
        }
        IORING_OP_CONNECT => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_connect(sqe.fd, sqe.addr as *const SockAddrIn, sqe.off as u32)
            }
        }
        IORING_OP_SEND => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_sendto(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.len as usize,
                    sqe.op_flags as i32,
                    core::ptr::null(),
                    0,
                    None,
                )
            }
        }
        IORING_OP_RECV => {
            if fixed || (sqe.ioprio & !IORING_RECV_MULTISHOT) != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_recvfrom(
                    sqe.fd,
                    sqe.addr as *mut u8,
                    sqe.len as usize,
                    sqe.op_flags as i32,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    None,
                )
            }
        }
        IORING_OP_SENDMSG => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_sendmsg(sqe.fd, sqe.addr as *const MsgHdr, sqe.op_flags as i32)
            }
        }
        IORING_OP_RECVMSG => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_recvmsg(sqe.fd, sqe.addr as *mut MsgHdr, sqe.op_flags as i32)
            }
        }
        IORING_OP_SHUTDOWN => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_shutdown(sqe.fd, sqe.len as i32)
            }
        }
        IORING_OP_OPENAT => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_openat(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.op_flags as i32,
                    sqe.len,
                    None,
                )
            }
        }
        IORING_OP_CLOSE => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_close(sqe.fd, None)
            }
        }
        IORING_OP_STATX => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_statx(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.op_flags as i32,
                    sqe.len,
                    sqe.off as *mut u8,
                )
            }
        }
        IORING_OP_FILES_UPDATE => {
            if fixed || sqe.off > u64::from(u32::MAX) || sqe.op_flags != 0 {
                Err(SyscallError::EINVAL)
            } else if let Some(pid) = current_pid() {
                update_registered_files_from_user(
                    state,
                    pid,
                    sqe.off as usize,
                    sqe.len as usize,
                    sqe.addr as usize,
                )
            } else {
                Err(SyscallError::ESRCH)
            }
        }
        IORING_OP_FADVISE => {
            if fixed {
                const S_IFMT: u32 = 0o170000;
                const S_IFIFO: u32 = 0o010000;
                const S_IFSOCK: u32 = 0o140000;
                if (sqe.off as i64) < 0 || !matches!(sqe.op_flags as i32, 0..=5) {
                    Err(SyscallError::EINVAL)
                } else {
                    clone_registered_file(state, sqe.fd).and_then(|desc| {
                        if desc.pipe_id().is_some()
                            || desc.as_any().is::<SocketFile>()
                            || desc.as_any().is::<UnixSocketFile>()
                            || desc.as_any().is::<NetlinkSocketFile>()
                            || desc.as_any().is::<PacketSocketFile>()
                            || desc.as_any().is::<super::vsock_sock::VsockSocketFile>()
                        {
                            return Err(SyscallError::ESPIPE);
                        }
                        let st = desc.stat()?;
                        let ft = st.mode & S_IFMT;
                        if ft == S_IFIFO || ft == S_IFSOCK {
                            return Err(SyscallError::ESPIPE);
                        }
                        Ok(0)
                    })
                }
            } else {
                sys_fadvise64(
                    sqe.fd,
                    sqe.off as i64,
                    i64::from(sqe.len),
                    sqe.op_flags as i32,
                )
            }
        }
        IORING_OP_MADVISE => {
            if fixed || sqe.off != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_madvise(sqe.addr as usize, sqe.len as usize, sqe.op_flags as i32)
            }
        }
        IORING_OP_OPENAT2 => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_openat2(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.off as *const OpenHow,
                    sqe.len as usize,
                )
            }
        }
        IORING_OP_SPLICE => {
            const SPLICE_F_FD_IN_FIXED: u32 = 1u32 << 31;
            if fixed || (sqe.op_flags & SPLICE_F_FD_IN_FIXED) != 0 {
                Err(SyscallError::EINVAL)
            } else {
                let off_in_i64 = sqe.addr as i64;
                let off_out_i64 = sqe.off as i64;
                if off_in_i64 < -1 || off_out_i64 < -1 {
                    Err(SyscallError::EINVAL)
                } else {
                    let off_in = (off_in_i64 >= 0).then_some(off_in_i64 as u64);
                    let off_out = (off_out_i64 >= 0).then_some(off_out_i64 as u64);
                    sys_splice_with_offsets(
                        sqe.splice_fd_in,
                        off_in,
                        sqe.fd,
                        off_out,
                        sqe.len as usize,
                        sqe.op_flags,
                    )
                    .map(|(n, _, _)| n)
                }
            }
        }
        IORING_OP_TEE => {
            const SPLICE_F_FD_IN_FIXED: u32 = 1u32 << 31;
            if fixed || (sqe.op_flags & SPLICE_F_FD_IN_FIXED) != 0 || sqe.addr != 0 || sqe.off != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_tee(sqe.splice_fd_in, sqe.fd, sqe.len as usize, sqe.op_flags)
            }
        }
        IORING_OP_PROVIDE_BUFFERS => {
            if fixed
                || sqe.fd <= 0
                || sqe.off > u64::from(u16::MAX)
                || sqe.op_flags != 0
                || (sqe.len as usize) > MAX_RW_SIZE
            {
                Err(SyscallError::EINVAL)
            } else {
                let nr = sqe.fd as usize;
                let total_bytes = nr.checked_mul(sqe.len as usize).ok_or(SyscallError::EFAULT);
                total_bytes.and_then(|tb| {
                    if tb > 0 {
                        if sqe.addr == 0 {
                            return Err(SyscallError::EFAULT);
                        }
                        validate_user_ptr_mut(sqe.addr as *mut u8, tb)?;
                    }
                    let eff_owner = owner_ctx.cloned().or_else(IoUringOwnerCtx::capture_current);
                    state.provided_buffers.lock().provide(
                        sqe.buf_index,
                        sqe.addr,
                        sqe.len,
                        nr,
                        sqe.off as u16,
                        eff_owner,
                    )?;
                    Ok(0)
                })
            }
        }
        IORING_OP_REMOVE_BUFFERS => {
            if fixed
                || sqe.fd <= 0
                || sqe.addr != 0
                || sqe.len != 0
                || sqe.off != 0
                || sqe.op_flags != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                state
                    .provided_buffers
                    .lock()
                    .remove(sqe.buf_index, sqe.fd as usize)
            }
        }
        IORING_OP_RENAMEAT => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_renameat2(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.len as i32,
                    sqe.off as *const u8,
                    sqe.op_flags,
                )
            }
        }
        IORING_OP_UNLINKAT => {
            if fixed || sqe.off != 0 || sqe.len != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_unlinkat(sqe.fd, sqe.addr as *const u8, sqe.op_flags as i32)
            }
        }
        IORING_OP_MKDIRAT => {
            if fixed || sqe.off != 0 || sqe.op_flags != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_mkdirat(sqe.fd, sqe.addr as *const u8, sqe.len)
            }
        }
        IORING_OP_SYMLINKAT => {
            if fixed || sqe.len != 0 || sqe.op_flags != 0 {
                Err(SyscallError::EINVAL)
            } else {
                sys_symlinkat(sqe.addr as *const u8, sqe.fd, sqe.off as *const u8)
            }
        }
        IORING_OP_LINKAT => {
            if fixed {
                Err(SyscallError::EINVAL)
            } else {
                sys_linkat(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.len as i32,
                    sqe.off as *const u8,
                    sqe.op_flags as i32,
                )
            }
        }
        IORING_OP_EPOLL_CTL => {
            decode_io_uring_epoll_ctl_sqe(sqe, fixed).and_then(|(epfd, op, target_fd, ev_ptr)| {
                sys_epoll_ctl(epfd, op, target_fd, ev_ptr, None)
            })
        }
        IORING_OP_MSG_RING => execute_io_uring_msg_ring(sqe, fixed, buf_select, owner_ctx, false),
        IORING_OP_FSETXATTR => {
            if fixed
                || sqe.ioprio != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_fsetxattr(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.off as *const u8,
                    sqe.len as usize,
                    sqe.op_flags,
                )
            }
        }
        IORING_OP_SETXATTR => {
            if fixed
                || sqe.ioprio != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_setxattr(
                    sqe.addr3 as *const u8,
                    sqe.addr as *const u8,
                    sqe.off as *const u8,
                    sqe.len as usize,
                    sqe.op_flags,
                )
            }
        }
        IORING_OP_FGETXATTR => {
            if fixed
                || sqe.ioprio != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_fgetxattr(
                    sqe.fd,
                    sqe.addr as *const u8,
                    sqe.off as *mut u8,
                    sqe.len as usize,
                )
            }
        }
        IORING_OP_GETXATTR => {
            if fixed
                || sqe.ioprio != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_getxattr(
                    sqe.addr3 as *const u8,
                    sqe.addr as *const u8,
                    sqe.off as *mut u8,
                    sqe.len as usize,
                )
            }
        }
        IORING_OP_FTRUNCATE => {
            if fixed
                || sqe.ioprio != 0
                || sqe.addr != 0
                || sqe.len != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_ftruncate(sqe.fd, sqe.off as i64)
            }
        }
        IORING_OP_BIND => {
            if fixed
                || sqe.ioprio != 0
                || sqe.len != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                u32::try_from(sqe.off)
                    .map_err(|_| SyscallError::EINVAL)
                    .and_then(|addrlen| sys_bind(sqe.fd, sqe.addr as *const SockAddrIn, addrlen))
            }
        }
        IORING_OP_LISTEN => {
            if fixed
                || sqe.ioprio != 0
                || sqe.addr != 0
                || sqe.off != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                sys_listen(sqe.fd, sqe.len as i32)
            }
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    };
    match res {
        Ok(v) => (v as i32, 0),
        // SyscallError discriminants are already negative Linux errnos (e.g. EBADF = -9).
        Err(e) => (e as i32, 0),
    }
}

/// Decode a Linux `IORING_OP_EPOLL_CTL` SQE into `(epfd, op, target_fd, event_ptr)`.
///
/// Per Linux `io_uring/epoll.c` (`io_epoll_ctl_prep`), `sqe.fd` is the epoll fd,
/// `sqe.len` carries the `EPOLL_CTL_*` operation, `sqe.off` carries the target fd,
/// and `sqe.addr` points to `struct epoll_event`.
#[inline]
fn decode_io_uring_epoll_ctl_sqe(
    sqe: &IoUringSqe,
    fixed: bool,
) -> Result<(i32, i32, i32, *const u8), SyscallError> {
    if fixed
        || sqe.ioprio != 0
        || sqe.op_flags != 0
        || sqe.buf_index != 0
        || sqe.personality != 0
        || sqe.splice_fd_in != 0
        || sqe.addr3 != 0
        || sqe.pad2 != 0
    {
        return Err(SyscallError::EINVAL);
    }
    let op = sqe.len as i32;
    let target_fd = i32::try_from(sqe.off as i64).unwrap_or(-1);
    Ok((sqe.fd, op, target_fd, sqe.addr as *const u8))
}

/// Execute one of the deferred syscall-backed opcodes (`EPOLL_CTL`, `*XATTR`,
/// `FTRUNCATE`, `BIND`, `LISTEN`) on a non-SQPOLL ring using the captured
/// submitter `IoUringOwnerCtx` (rather than `current_pid()`, which is a kthread
/// when resuming a linked chain after an async predecessor completes).
fn execute_deferred_owner_syscall_sqe(
    sqe: &IoUringSqe,
    fixed: bool,
    buf_select: bool,
    owner_ctx: Option<&IoUringOwnerCtx>,
    meta: Option<DeferredSubmitMeta>,
) -> (i32, u32) {
    const AT_EMPTY_PATH_XATTR: i32 = 0x1000;
    const XATTR_MAX_IO_LEN: usize = 65_536;
    const XATTR_STACK_BUF_LEN: usize = 512;

    if buf_select {
        return (SyscallError::EINVAL as i32, 0);
    }

    let res: SyscallResult = match sqe.opcode {
        IORING_OP_EPOLL_CTL => {
            decode_io_uring_epoll_ctl_sqe(sqe, fixed).and_then(|(epfd, op, target_fd, ev_ptr)| {
                let owner = owner_ctx.ok_or(SyscallError::ESRCH)?;
                let proc_arc = owner.verify_live()?;
                let event_res = match op {
                    crate::epoll::EPOLL_CTL_ADD | crate::epoll::EPOLL_CTL_MOD => match meta {
                        Some(DeferredSubmitMeta::EpollEvent(saved)) => saved.map(Some),
                        _ => {
                            let mut raw = [0u8; 12];
                            owner
                                .copy_from_user_bytes(ev_ptr as usize, &mut raw)
                                .map(|()| {
                                    let events =
                                        u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
                                    let data = u64::from_ne_bytes([
                                        raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10],
                                        raw[11],
                                    ]);
                                    Some((events, data))
                                })
                        }
                    },
                    crate::epoll::EPOLL_CTL_DEL => Ok(None),
                    _ => Err(SyscallError::EINVAL),
                };
                sys_epoll_ctl_for_process(&proc_arc, epfd, op, target_fd, event_res)
            })
        }
        IORING_OP_FTRUNCATE => {
            if fixed
                || sqe.ioprio != 0
                || sqe.addr != 0
                || sqe.len != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else if sqe.fd < 0 {
                Err(SyscallError::EBADF)
            } else if (sqe.off as i64) < 0 {
                Err(SyscallError::EINVAL)
            } else {
                owner_ctx.ok_or(SyscallError::ESRCH).and_then(|owner| {
                    let proc_arc = owner.verify_live()?;
                    if let Some(r) = try_secretmem_ftruncate_for_process(&proc_arc, sqe.fd, sqe.off)
                    {
                        r?;
                        return Ok(0);
                    }
                    let cb = get_vfs_process_context_callbacks()?;
                    (cb.truncate)(&proc_arc, sqe.fd, sqe.off)?;
                    Ok(0)
                })
            }
        }
        IORING_OP_BIND => {
            if fixed
                || sqe.ioprio != 0
                || sqe.len != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                u32::try_from(sqe.off)
                    .map_err(|_| SyscallError::EINVAL)
                    .and_then(|addrlen| {
                        let owner = owner_ctx.ok_or(SyscallError::ESRCH)?;
                        let proc_arc = owner.verify_live()?;
                        if let Some(DeferredSubmitMeta::BindAddr { bytes, err }) = meta {
                            let mut copy_saved = |_ptr: usize, dst: &mut [u8]| {
                                if let Some(e) = err {
                                    return Err(e);
                                }
                                if dst.len() > bytes.len() {
                                    return Err(SyscallError::EFAULT);
                                }
                                dst.copy_from_slice(&bytes.as_slice()[..dst.len()]);
                                Ok(())
                            };
                            sys_bind_for_process(
                                &proc_arc,
                                sqe.fd,
                                sqe.addr as usize,
                                addrlen,
                                &mut copy_saved,
                            )
                        } else {
                            let mut copy_fn =
                                |ptr: usize, dst: &mut [u8]| owner.copy_from_user_bytes(ptr, dst);
                            sys_bind_for_process(
                                &proc_arc,
                                sqe.fd,
                                sqe.addr as usize,
                                addrlen,
                                &mut copy_fn,
                            )
                        }
                    })
            }
        }
        IORING_OP_LISTEN => {
            if fixed
                || sqe.ioprio != 0
                || sqe.addr != 0
                || sqe.off != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.addr3 != 0
                || sqe.pad2 != 0
            {
                Err(SyscallError::EINVAL)
            } else {
                owner_ctx.ok_or(SyscallError::ESRCH).and_then(|owner| {
                    let proc_arc = owner.verify_live()?;
                    sys_listen_for_process(&proc_arc, sqe.fd, sqe.len as i32)
                })
            }
        }
        IORING_OP_FSETXATTR | IORING_OP_SETXATTR => {
            let is_fd = sqe.opcode == IORING_OP_FSETXATTR;
            if fixed
                || sqe.ioprio != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.pad2 != 0
                || (is_fd && sqe.addr3 != 0)
            {
                Err(SyscallError::EINVAL)
            } else if is_fd && sqe.fd < 0 {
                Err(SyscallError::EBADF)
            } else {
                owner_ctx.ok_or(SyscallError::ESRCH).and_then(|owner| {
                    let proc_arc = owner.verify_live()?;
                    let size = sqe.len as usize;
                    if size > XATTR_MAX_IO_LEN {
                        return Err(SyscallError::E2BIG);
                    }
                    if size > 0 && sqe.off == 0 {
                        return Err(SyscallError::EFAULT);
                    }
                    if let Some(DeferredSubmitMeta::Xattr(xm)) = meta {
                        let name_bytes = xm.name.as_ref().map_err(|&e| e)?;
                        let name_str = core::str::from_utf8(name_bytes.as_slice())
                            .map_err(|_| SyscallError::EINVAL)?;
                        let cb = get_vfs_process_context_callbacks()?;
                        let val_bytes = xm
                            .value
                            .as_ref()
                            .ok_or(SyscallError::EINVAL)?
                            .as_ref()
                            .map_err(|&e| e)?;
                        if is_fd {
                            (cb.setxattr)(
                                &proc_arc,
                                sqe.fd,
                                None,
                                AT_EMPTY_PATH_XATTR,
                                name_str,
                                val_bytes.as_slice(),
                                sqe.op_flags,
                            )?;
                        } else {
                            let path_bytes = xm
                                .path
                                .as_ref()
                                .ok_or(SyscallError::EINVAL)?
                                .as_ref()
                                .map_err(|&e| e)?;
                            let path_str = core::str::from_utf8(path_bytes.as_slice())
                                .map_err(|_| SyscallError::EINVAL)?;
                            (cb.setxattr)(
                                &proc_arc,
                                AT_FDCWD,
                                Some(path_str),
                                0,
                                name_str,
                                val_bytes.as_slice(),
                                sqe.op_flags,
                            )?;
                        }
                        return Ok(0);
                    }
                    let mut name_buf = [0u8; 256];
                    let name_len = owner
                        .copy_cstr_from_user(sqe.addr as usize, &mut name_buf)?
                        .ok_or(SyscallError::ERANGE)?;
                    if name_len == 0 {
                        return Err(SyscallError::ERANGE);
                    }
                    let name_str = core::str::from_utf8(&name_buf[..name_len])
                        .map_err(|_| SyscallError::EINVAL)?;
                    let cb = get_vfs_process_context_callbacks()?;
                    let mut stack_val = [0u8; XATTR_STACK_BUF_LEN];
                    let heap_val: mm::AdmittedVec<u8>;
                    let val_slice: &[u8] = if size == 0 {
                        &[]
                    } else if size <= XATTR_STACK_BUF_LEN {
                        owner.copy_from_user_bytes(sqe.off as usize, &mut stack_val[..size])?;
                        &stack_val[..size]
                    } else {
                        let mut v = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, size)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        owner.copy_from_user_bytes(sqe.off as usize, v.as_mut_slice())?;
                        heap_val = v;
                        heap_val.as_slice()
                    };
                    if is_fd {
                        (cb.setxattr)(
                            &proc_arc,
                            sqe.fd,
                            None,
                            AT_EMPTY_PATH_XATTR,
                            name_str,
                            val_slice,
                            sqe.op_flags,
                        )?;
                    } else {
                        let mut path_buf =
                            mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 4096)
                                .map_err(|_| SyscallError::ENOMEM)?;
                        let path_len = owner
                            .copy_cstr_from_user(sqe.addr3 as usize, path_buf.as_mut_slice())?
                            .ok_or(SyscallError::ENAMETOOLONG)?;
                        let path_str = core::str::from_utf8(&path_buf.as_slice()[..path_len])
                            .map_err(|_| SyscallError::EINVAL)?;
                        (cb.setxattr)(
                            &proc_arc,
                            AT_FDCWD,
                            Some(path_str),
                            0,
                            name_str,
                            val_slice,
                            sqe.op_flags,
                        )?;
                    }
                    Ok(0)
                })
            }
        }
        IORING_OP_FGETXATTR | IORING_OP_GETXATTR => {
            let is_fd = sqe.opcode == IORING_OP_FGETXATTR;
            if fixed
                || sqe.ioprio != 0
                || sqe.op_flags != 0
                || sqe.buf_index != 0
                || sqe.personality != 0
                || sqe.splice_fd_in != 0
                || sqe.pad2 != 0
                || (is_fd && sqe.addr3 != 0)
            {
                Err(SyscallError::EINVAL)
            } else if is_fd && sqe.fd < 0 {
                Err(SyscallError::EBADF)
            } else {
                owner_ctx.ok_or(SyscallError::ESRCH).and_then(|owner| {
                    let proc_arc = owner.verify_live()?;
                    let size = sqe.len as usize;
                    if size > 0 && sqe.off == 0 {
                        return Err(SyscallError::EFAULT);
                    }
                    let mut name_buf = [0u8; 256];
                    let saved_xm = match meta {
                        Some(DeferredSubmitMeta::Xattr(xm)) => Some(xm),
                        _ => None,
                    };
                    let name_str: &str = if let Some(ref xm) = saved_xm {
                        let nb = xm.name.as_ref().map_err(|&e| e)?;
                        core::str::from_utf8(nb.as_slice()).map_err(|_| SyscallError::EINVAL)?
                    } else {
                        let name_len = owner
                            .copy_cstr_from_user(sqe.addr as usize, &mut name_buf)?
                            .ok_or(SyscallError::ERANGE)?;
                        if name_len == 0 {
                            return Err(SyscallError::ERANGE);
                        }
                        core::str::from_utf8(&name_buf[..name_len])
                            .map_err(|_| SyscallError::EINVAL)?
                    };
                    let cb = get_vfs_process_context_callbacks()?;
                    let path_holder: Option<mm::AdmittedVec<u8>>;
                    let (dirfd, path_opt, at_flags) = if is_fd {
                        path_holder = None;
                        (sqe.fd, None, AT_EMPTY_PATH_XATTR)
                    } else if let Some(ref xm) = saved_xm {
                        let pb = xm
                            .path
                            .as_ref()
                            .ok_or(SyscallError::EINVAL)?
                            .as_ref()
                            .map_err(|&e| e)?;
                        let _ = core::str::from_utf8(pb.as_slice())
                            .map_err(|_| SyscallError::EINVAL)?;
                        path_holder = None;
                        (AT_FDCWD, Some(pb.len()), 0)
                    } else {
                        let mut pbuf =
                            mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 4096)
                                .map_err(|_| SyscallError::ENOMEM)?;
                        let plen = owner
                            .copy_cstr_from_user(sqe.addr3 as usize, pbuf.as_mut_slice())?
                            .ok_or(SyscallError::ENAMETOOLONG)?;
                        let _ = core::str::from_utf8(&pbuf.as_slice()[..plen])
                            .map_err(|_| SyscallError::EINVAL)?;
                        path_holder = Some(pbuf);
                        (AT_FDCWD, Some(plen), 0)
                    };
                    let path_str_opt = match (&saved_xm, &path_holder, path_opt) {
                        (Some(xm), None, Some(_)) => {
                            let pb = xm
                                .path
                                .as_ref()
                                .ok_or(SyscallError::EINVAL)?
                                .as_ref()
                                .map_err(|&e| e)?;
                            Some(
                                core::str::from_utf8(pb.as_slice())
                                    .map_err(|_| SyscallError::EINVAL)?,
                            )
                        }
                        (_, Some(v), Some(plen)) => Some(
                            core::str::from_utf8(&v.as_slice()[..plen])
                                .map_err(|_| SyscallError::EINVAL)?,
                        ),
                        _ => None,
                    };
                    let cap = size.min(XATTR_MAX_IO_LEN);
                    if size == 0 {
                        return (cb.getxattr)(
                            &proc_arc,
                            dirfd,
                            path_str_opt,
                            at_flags,
                            name_str,
                            None,
                        );
                    }
                    if cap <= XATTR_STACK_BUF_LEN {
                        let mut stack_out = [0u8; XATTR_STACK_BUF_LEN];
                        let n = (cb.getxattr)(
                            &proc_arc,
                            dirfd,
                            path_str_opt,
                            at_flags,
                            name_str,
                            Some(&mut stack_out[..cap]),
                        )?;
                        if n > 0 {
                            owner.copy_to_user_bytes(sqe.off as usize, &stack_out[..n])?;
                        }
                        return Ok(n);
                    }
                    let mut out_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, cap)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    let n = (cb.getxattr)(
                        &proc_arc,
                        dirfd,
                        path_str_opt,
                        at_flags,
                        name_str,
                        Some(out_buf.as_mut_slice()),
                    )?;
                    if n > 0 {
                        owner.copy_to_user_bytes(sqe.off as usize, &out_buf.as_slice()[..n])?;
                    }
                    Ok(n)
                })
            }
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    };
    match res {
        Ok(v) => (v as i32, 0),
        Err(e) => (e as i32, 0),
    }
}

/// Fast-leaf `io_uring_enter(fd, 0, 0, 0, ...)` (426) via `files_ptr` (zero `PROCESS_TABLE` / `Arc::clone`).
#[inline(never)]
pub(super) fn sys_io_uring_enter_noop_fast_on_cpu(
    files_ptr: usize,
    fd: u32,
) -> Option<SyscallResult> {
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return None;
    }
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd_i32) else {
                return Err(SyscallError::EBADF);
            };
            let Some(uring) = fd_obj.as_any().downcast_ref::<IoUringFile>() else {
                return Err(SyscallError::EOPNOTSUPP);
            };
            if uring.state.disabled.load(Ordering::Acquire) {
                return Err(SyscallError::EBADF);
            }
            Ok(0)
        })
    };
    Some(res)
}

/// io_uring_enter(426) - submit SQEs and optionally wait for `min_complete` CQEs.
#[inline(never)]
pub(super) fn sys_io_uring_enter(
    fd: u32,
    to_submit: u32,
    min_complete: u32,
    flags: u32,
    arg: *const u8,
    argsz: usize,
) -> SyscallResult {
    const VALID_ENTER_FLAGS: u32 = IORING_ENTER_GETEVENTS
        | IORING_ENTER_SQ_WAKEUP
        | IORING_ENTER_SQ_WAIT
        | IORING_ENTER_EXT_ARG;
    if (flags & !VALID_ENTER_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    // Parse optional `struct io_uring_getevents_arg` (24B) when IORING_ENTER_EXT_ARG is set.
    let deadline_ns: Option<u64> = if (flags & IORING_ENTER_EXT_ARG) != 0 {
        if arg.is_null() || argsz != 24 {
            return Err(SyscallError::EINVAL);
        }
        let mut ext = [0u8; 24];
        copy_from_user(&mut ext, arg)?;
        let sigmask = u64::from_ne_bytes([
            ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7],
        ]);
        let sigmask_sz = u32::from_ne_bytes([ext[8], ext[9], ext[10], ext[11]]);
        let pad = u32::from_ne_bytes([ext[12], ext[13], ext[14], ext[15]]);
        if pad != 0 || (sigmask != 0 && sigmask_sz != 8) {
            return Err(SyscallError::EINVAL);
        }
        let ts_ptr = u64::from_ne_bytes([
            ext[16], ext[17], ext[18], ext[19], ext[20], ext[21], ext[22], ext[23],
        ]) as *const u8;
        if ts_ptr.is_null() {
            None
        } else {
            let mut ts_raw = [0u8; 16];
            copy_from_user(&mut ts_raw, ts_ptr)?;
            let tv_sec = i64::from_ne_bytes([
                ts_raw[0], ts_raw[1], ts_raw[2], ts_raw[3], ts_raw[4], ts_raw[5], ts_raw[6],
                ts_raw[7],
            ]);
            let tv_nsec = i64::from_ne_bytes([
                ts_raw[8], ts_raw[9], ts_raw[10], ts_raw[11], ts_raw[12], ts_raw[13], ts_raw[14],
                ts_raw[15],
            ]);
            if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
                return Err(SyscallError::EINVAL);
            }
            let rel_ns = (tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(tv_nsec as u64);
            Some(crate::time::monotonic_ns().saturating_add(rel_ns))
        }
    } else {
        None
    };

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let state = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd_i32).ok_or(SyscallError::EBADF)?;
        let uring = fd_obj
            .as_any()
            .downcast_ref::<IoUringFile>()
            .ok_or(SyscallError::EOPNOTSUPP)?;
        Ok(Arc::clone(&uring.state))
    })
    .ok_or(SyscallError::ESRCH)??;

    if state.disabled.load(Ordering::Acquire) {
        return Err(SyscallError::EBADF);
    }

    // N-13: An SQPOLL ring executes SQEs in the creator's mm/FD context;
    // reject submissions/wakeups from any other address space or post-exec image.
    if state.sqpoll_enabled {
        if let Some(ref ring_owner) = state.owner {
            let caller_ctx = IoUringOwnerCtx::capture_current().ok_or(SyscallError::ESRCH)?;
            if !ring_owner.same_mm(&caller_ctx) {
                return Err(SyscallError::EACCES);
            }
        }
    }

    flush_cq_overflow(&state);

    if state.sqpoll_enabled && ((flags & IORING_ENTER_SQ_WAKEUP) != 0 || to_submit > 0) {
        state.wake_sqpoll();
    }

    struct InflightGuard<'a> {
        state: &'a IoUringState,
    }
    impl<'a> Drop for InflightGuard<'a> {
        fn drop(&mut self) {
            if self.state.inflight_sqes.fetch_sub(1, Ordering::AcqRel) == 1 {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::IoUring(self.state.id));
                self.state.wake_sqpoll();
            }
        }
    }

    let mut submitted = 0usize;
    let max_submit = to_submit.min(state.sq_entries) as usize;
    let submitter_ctx = if max_submit > 0 {
        IoUringOwnerCtx::capture_current()
    } else {
        None
    };
    let mut consumed = 0usize;
    let sq_mask = state.sq_entries - 1;
    let mut batch: mm::AdmittedVec<IoUringSqe> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);

    while consumed < max_submit {
        if wait_should_abort(pid) {
            if submitted == 0 {
                return Err(SyscallError::EINTR);
            }
            break;
        }
        batch.clear();
        let mut ring_empty = false;
        let mut dequeue_err: Option<SyscallError> = None;
        // Peek either one standalone SQE or one complete linked chain under
        // `submit_lock` WITHOUT advancing `RING_OFF_SQ_HEAD` until any
        // `IOSQE_IO_DRAIN` prerequisite (`inflight_sqes == 0`) is satisfied and
        // `inflight_sqes` is reserved atomically. This guarantees neither
        // `SQPOLL` nor a concurrent `io_uring_enter` can leapfrog a drain.
        let mut drain_blocked = false;
        {
            let _guard = state.submit_lock.lock();
            let Some(start_head) = state.ring_pages.load_u32_acquire(RING_OFF_SQ_HEAD) else {
                dequeue_err = Some(SyscallError::EFAULT);
                break;
            };
            let Some(sq_tail) = state.ring_pages.load_u32_acquire(RING_OFF_SQ_TAIL) else {
                dequeue_err = Some(SyscallError::EFAULT);
                break;
            };
            if start_head == sq_tail {
                ring_empty = true;
            } else {
                let mut peek_head = start_head;
                let mut peeked = 0usize;
                let mut has_drain = false;
                while consumed + peeked < max_submit {
                    if peek_head == sq_tail {
                        ring_empty = true;
                        break;
                    }
                    let slot = (peek_head & sq_mask) as usize;
                    let mut idx_bytes = [0u8; 4];
                    if state
                        .ring_pages
                        .read_bytes(state.sq_array_off + slot * 4, &mut idx_bytes)
                        .is_err()
                    {
                        dequeue_err = Some(SyscallError::EFAULT);
                        break;
                    }
                    let sqe_idx = u32::from_ne_bytes(idx_bytes);
                    if sqe_idx >= state.sq_entries {
                        if batch.is_empty() {
                            let _ = state
                                .ring_pages
                                .store_u32_release(RING_OFF_SQ_HEAD, peek_head.wrapping_add(1));
                            let dropped = state
                                .ring_pages
                                .load_u32_acquire(RING_OFF_SQ_DROPPED)
                                .unwrap_or(0);
                            let _ = state
                                .ring_pages
                                .store_u32_release(RING_OFF_SQ_DROPPED, dropped.wrapping_add(1));
                            consumed += 1;
                        }
                        break;
                    }
                    let mut sqe_raw = [0u8; 64];
                    if state
                        .sqe_pages
                        .read_bytes((sqe_idx as usize) * 64, &mut sqe_raw)
                        .is_err()
                    {
                        dequeue_err = Some(SyscallError::EFAULT);
                        break;
                    }
                    let sqe = decode_sqe_bytes(&sqe_raw);
                    if (sqe.flags & IOSQE_IO_DRAIN) != 0 {
                        has_drain = true;
                    }
                    let continues_chain = (sqe.flags & (IOSQE_IO_LINK | IOSQE_IO_HARDLINK)) != 0;
                    if batch.try_push(sqe).is_err() {
                        dequeue_err = Some(SyscallError::ENOMEM);
                        break;
                    }
                    peek_head = peek_head.wrapping_add(1);
                    peeked += 1;
                    if !continues_chain {
                        break;
                    }
                }
                if !batch.is_empty() {
                    if has_drain && state.inflight_sqes.load(Ordering::Acquire) > 0 {
                        // Leave `RING_OFF_SQ_HEAD` at the drain SQE until earlier work finishes.
                        batch.clear();
                        drain_blocked = true;
                    } else if state
                        .inflight_sqes
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                            cur.checked_add(1)
                        })
                        .is_err()
                    {
                        batch.clear();
                        dequeue_err = Some(SyscallError::EAGAIN);
                    } else {
                        let _ = state
                            .ring_pages
                            .store_u32_release(RING_OFF_SQ_HEAD, peek_head);
                        consumed += peeked;
                    }
                }
            }
        }

        if drain_blocked {
            let wait_keys = [crate::wait_key::WaitKey::IoUring(state.id)];
            let guard = crate::wait_key::PollWaitGuard::try_acquire(&wait_keys);
            let mut aborted = false;
            while state.inflight_sqes.load(Ordering::Acquire) > 0 {
                if let Some(ref g) = guard {
                    g.prepare_scan();
                    if state.inflight_sqes.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    if wait_should_abort(pid) {
                        aborted = true;
                        break;
                    }
                    let _ = g.wait_with_timeout(Some(5_000_000));
                } else {
                    if wait_should_abort(pid) {
                        aborted = true;
                        break;
                    }
                    crate::scheduler_hook::force_reschedule();
                }
            }
            if aborted {
                if submitted == 0 {
                    return Err(SyscallError::EINTR);
                }
                break;
            }
            continue;
        }

        if batch.is_empty() {
            if let Some(err) = dequeue_err {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(err)
                };
            }
            if ring_empty {
                break;
            }
            continue;
        }

        let _inflight = InflightGuard { state: &state };
        // On an `SQPOLL` ring, always use `state.owner` consistently across both
        // `SQPOLL` and `io_uring_enter` so a child inheriting the ring cannot
        // observe scheduling-dependent fd/mm ownership.
        let exec_ctx = if state.sqpoll_enabled {
            state.owner.as_ref()
        } else {
            submitter_ctx.as_ref()
        };
        submitted += submit_sqe_batch(&state, batch.as_slice(), state.sqpoll_enabled, exec_ctx);
        drop(_inflight);
        if dequeue_err.is_some() || ring_empty {
            break;
        }
    }

    // Non-blocking reap on `IORING_ENTER_GETEVENTS` with `min_complete == 0`.
    if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete == 0 {
        flush_cq_overflow(&state);
        if state.has_active_async_reqs() {
            let _ = check_async_polls_and_timeouts(&state);
        }
        flush_cq_overflow(&state);
    }

    // Honor `min_complete` when `IORING_ENTER_GETEVENTS` is requested (event-driven wait).
    if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete > 0 {
        let target = min_complete.min(state.cq_entries);
        let wait_keys = [crate::wait_key::WaitKey::IoUring(state.id)];
        let guard = crate::wait_key::PollWaitGuard::try_acquire(&wait_keys);
        loop {
            if let Some(ref g) = guard {
                g.prepare_scan();
            }
            flush_cq_overflow(&state);
            if state.has_active_async_reqs() {
                let _ = check_async_polls_and_timeouts(&state);
                flush_cq_overflow(&state);
            }
            let cq_head = state
                .ring_pages
                .load_u32_acquire(RING_OFF_CQ_HEAD)
                .unwrap_or(0);
            let cq_tail = state
                .ring_pages
                .load_u32_acquire(RING_OFF_CQ_TAIL)
                .unwrap_or(0);
            if cq_tail.wrapping_sub(cq_head) >= target {
                break;
            }
            if wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid) {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EINTR)
                };
            }
            let now = crate::time::monotonic_ns();
            let mut rem_ns: Option<u64> = if let Some(dl) = deadline_ns {
                if now >= dl {
                    return if submitted > 0 {
                        Ok(submitted)
                    } else {
                        Err(SyscallError::ETIMEDOUT)
                    };
                }
                Some(dl.saturating_sub(now))
            } else {
                Some(5_000_000)
            };
            if let Some(t_dl) = next_async_timeout_deadline(&state) {
                let t_rem = t_dl.saturating_sub(now).max(1_000_000);
                rem_ns = Some(rem_ns.map_or(t_rem, |r| r.min(t_rem)));
            }
            if let Some(ref g) = guard {
                let _ = g.wait_with_timeout(rem_ns);
            } else {
                crate::scheduler_hook::force_reschedule();
                #[cfg(target_os = "none")]
                unsafe {
                    core::arch::asm!("hlt", options(nomem, nostack, preserves_flags));
                }
                #[cfg(not(target_os = "none"))]
                core::hint::spin_loop();
            }
        }
    }

    Ok(submitted)
}

/// Fast-leaf `io_uring_register(fd, IORING_REGISTER_PROBE, arg, nr_args <= 64)` (427)
/// via `files_ptr` and stack buffer (zero heap alloc, zero `PROCESS_TABLE`).
#[inline(never)]
pub(super) fn sys_io_uring_register_probe_fast_on_cpu(
    files_ptr: usize,
    fd: u32,
    opcode: u32,
    arg: *mut u8,
    nr_args: u32,
) -> Option<SyscallResult> {
    if opcode != IORING_REGISTER_PROBE || nr_args > 64 || files_ptr == 0 {
        return None;
    }
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if arg.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let sqpoll_enabled = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd_i32) else {
                return Err(SyscallError::EBADF);
            };
            let Some(uring) = fd_obj.as_any().downcast_ref::<IoUringFile>() else {
                return Err(SyscallError::EOPNOTSUPP);
            };
            Ok(uring.state.sqpoll_enabled)
        })
    };
    let sqpoll_enabled = match sqpoll_enabled {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let ops_len = (nr_args as usize).min(IORING_OP_LAST_KNOWN);
    let total_bytes = 16 + (nr_args as usize) * 8;
    let mut stack = [0u8; 16 + 64 * 8];
    let slice = &mut stack[..total_bytes];
    slice[0] = (IORING_OP_LAST_KNOWN - 1) as u8;
    slice[1] = ops_len as u8;
    for op in 0..ops_len {
        let off = 16 + op * 8;
        slice[off] = op as u8;
        let flags: u16 = if io_uring_op_supported_for_ring(op as u8, sqpoll_enabled) {
            IO_URING_OP_SUPPORTED
        } else {
            0
        };
        slice[off + 2..off + 4].copy_from_slice(&flags.to_ne_bytes());
    }
    Some(copy_to_user(arg, slice).map(|()| 0))
}

/// io_uring_register(427) - register resources or probe supported opcodes on an `io_uring` FD.
#[inline(never)]
pub(super) fn sys_io_uring_register(
    fd: u32,
    opcode: u32,
    arg: *mut u8,
    nr_args: u32,
) -> SyscallResult {
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let state = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd_i32).ok_or(SyscallError::EBADF)?;
        let uring = fd_obj
            .as_any()
            .downcast_ref::<IoUringFile>()
            .ok_or(SyscallError::EOPNOTSUPP)?;
        Ok(Arc::clone(&uring.state))
    })
    .ok_or(SyscallError::ESRCH)??;

    if state.sqpoll_enabled && opcode != IORING_REGISTER_PROBE {
        if let Some(ref ring_owner) = state.owner {
            let caller_ctx = IoUringOwnerCtx::capture_current().ok_or(SyscallError::ESRCH)?;
            if !ring_owner.same_mm(&caller_ctx) {
                return Err(SyscallError::EACCES);
            }
        }
    }

    match opcode {
        IORING_REGISTER_PROBE => {
            if arg.is_null() || nr_args > 256 {
                return Err(if arg.is_null() {
                    SyscallError::EFAULT
                } else {
                    SyscallError::EINVAL
                });
            }
            // struct io_uring_probe header (16B): last_op(u8), ops_len(u8), resv(u16), resv2([u32;3])
            // followed by ops[nr_args] (8B each: op(u8), resv(u8), flags(u16), resv2(u32)).
            let ops_len = (nr_args as usize).min(IORING_OP_LAST_KNOWN);
            let total_bytes = 16 + (nr_args as usize) * 8;
            let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, total_bytes)
                .map_err(|_| SyscallError::ENOMEM)?;
            let slice = kbuf.as_mut_slice();
            slice[0] = (IORING_OP_LAST_KNOWN - 1) as u8;
            slice[1] = ops_len as u8;
            for op in 0..ops_len {
                let off = 16 + op * 8;
                slice[off] = op as u8;
                let flags: u16 = if io_uring_op_supported_for_ring(op as u8, state.sqpoll_enabled) {
                    IO_URING_OP_SUPPORTED
                } else {
                    0
                };
                slice[off + 2..off + 4].copy_from_slice(&flags.to_ne_bytes());
            }
            copy_to_user(arg, slice)?;
            Ok(0)
        }
        IORING_REGISTER_ENABLE_RINGS => {
            if !arg.is_null() || nr_args != 0 {
                return Err(SyscallError::EINVAL);
            }
            if !state.disabled.swap(false, Ordering::AcqRel) {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        IORING_REGISTER_FILES => {
            let count = nr_args as usize;
            if count == 0 || count > IORING_MAX_REGISTERED_FILES {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut raw_fds = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            raw_fds
                .try_reserve(count)
                .map_err(|_| SyscallError::ENOMEM)?;
            for i in 0..count {
                let mut raw = [0u8; 4];
                let ptr = (arg as usize)
                    .checked_add(i * 4)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                copy_from_user(&mut raw, ptr)?;
                raw_fds
                    .try_push(i32::from_ne_bytes(raw))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            let mut resolved: mm::AdmittedVec<Option<FileDescriptor>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            resolved
                .try_reserve(count)
                .map_err(|_| SyscallError::ENOMEM)?;
            crate::process::with_process_ref(pid, |process| -> Result<(), SyscallError> {
                let proc = process.lock();
                for &target_fd in raw_fds.as_slice() {
                    if target_fd == -1 {
                        resolved.try_push(None).map_err(|_| SyscallError::ENOMEM)?;
                        continue;
                    }
                    let fd_obj = proc.get_fd(target_fd).ok_or(SyscallError::EBADF)?;
                    if fd_obj.as_any().is::<IoUringFile>()
                        || fd_obj.as_any().is::<super::abi::UnixSocketFile>()
                        || fd_obj.as_any().is::<super::abi::EpollFile>()
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    let cloned = fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)?;
                    resolved
                        .try_push(Some(cloned))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                Ok(())
            })
            .ok_or(SyscallError::ESRCH)??;
            let mut files = state.registered_files.lock();
            if !files.is_empty() {
                return Err(SyscallError::EBUSY);
            }
            *files = resolved;
            Ok(0)
        }
        IORING_UNREGISTER_FILES => {
            if !arg.is_null() || nr_args != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut files = state.registered_files.lock();
            if files.is_empty() {
                return Err(SyscallError::ENXIO);
            }
            let old = core::mem::replace(
                &mut *files,
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            );
            drop(files);
            drop(old);
            Ok(0)
        }
        IORING_REGISTER_FILES_UPDATE => {
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut hdr = [0u8; 16];
            copy_from_user(&mut hdr, arg as *const u8)?;
            let offset = u32::from_ne_bytes(hdr[0..4].try_into().unwrap()) as usize;
            let resv = u32::from_ne_bytes(hdr[4..8].try_into().unwrap());
            let fds_ptr = u64::from_ne_bytes(hdr[8..16].try_into().unwrap()) as usize;
            if resv != 0 || fds_ptr == 0 {
                return Err(SyscallError::EINVAL);
            }
            update_registered_files_from_user(&state, pid, offset, nr_args as usize, fds_ptr)
        }
        IORING_REGISTER_BUFFERS => {
            let count = nr_args as usize;
            if count == 0 || count > IORING_MAX_REGISTERED_BUFFERS {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut bufs: mm::AdmittedVec<(usize, usize)> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            bufs.try_reserve(count).map_err(|_| SyscallError::ENOMEM)?;
            for i in 0..count {
                let mut raw = [0u8; 16];
                let ptr = (arg as usize)
                    .checked_add(i * 16)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                copy_from_user(&mut raw, ptr)?;
                let base = u64::from_ne_bytes(raw[0..8].try_into().unwrap()) as usize;
                let len = u64::from_ne_bytes(raw[8..16].try_into().unwrap()) as usize;
                if len > MAX_RW_SIZE {
                    return Err(SyscallError::EINVAL);
                }
                if len > 0 {
                    validate_user_ptr_mut(base as *mut u8, len)?;
                }
                bufs.try_push((base, len))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            let mut reg = state.registered_buffers.lock();
            if !reg.is_empty() {
                return Err(SyscallError::EBUSY);
            }
            *reg = bufs;
            Ok(0)
        }
        IORING_UNREGISTER_BUFFERS => {
            if !arg.is_null() || nr_args != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut reg = state.registered_buffers.lock();
            if reg.is_empty() {
                return Err(SyscallError::ENXIO);
            }
            *reg = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            Ok(0)
        }
        IORING_REGISTER_EVENTFD | IORING_REGISTER_EVENTFD_ASYNC => {
            if nr_args != 1 {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, arg as *const u8)?;
            let ev_fd = i32::from_ne_bytes(raw);
            if ev_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let ev_instance =
                crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                    let proc = process.lock();
                    let fd_obj = proc.get_fd(ev_fd).ok_or(SyscallError::EBADF)?;
                    let ev_file = fd_obj
                        .as_any()
                        .downcast_ref::<EventFdFile>()
                        .ok_or(SyscallError::EINVAL)?;
                    if let Some(inst) = ev_file.upgrade_cached() {
                        return Ok(inst);
                    }
                    crate::event_fd::get_eventfd(ev_file.eventfd_id).ok_or(SyscallError::EBADF)
                })
                .ok_or(SyscallError::ESRCH)??;
            let mut slot = state.registered_eventfd.lock();
            if slot.is_some() {
                return Err(SyscallError::EBUSY);
            }
            state
                .eventfd_async
                .store(opcode == IORING_REGISTER_EVENTFD_ASYNC, Ordering::Release);
            *slot = Some(ev_instance);
            Ok(0)
        }
        IORING_UNREGISTER_EVENTFD => {
            if !arg.is_null() || nr_args != 0 {
                return Err(SyscallError::EINVAL);
            }
            let prev = state.registered_eventfd.lock().take();
            if prev.is_none() {
                return Err(SyscallError::ENXIO);
            }
            state.eventfd_async.store(false, Ordering::Release);
            Ok(0)
        }
        IORING_REGISTER_IOWQ_MAX_WORKERS => {
            if nr_args != 2 {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            validate_user_ptr_mut(arg, 8)?;
            let mut raw = [0u8; 8];
            copy_from_user(&mut raw, arg as *const u8)?;
            let req = [
                u32::from_ne_bytes(raw[0..4].try_into().unwrap()),
                u32::from_ne_bytes(raw[4..8].try_into().unwrap()),
            ];
            let mut cur = state.iowq_max_workers.lock();
            let prev = *cur;
            for i in 0..2 {
                if req[i] != 0 {
                    cur[i] = req[i].min(1024);
                }
            }
            drop(cur);
            raw[0..4].copy_from_slice(&prev[0].to_ne_bytes());
            raw[4..8].copy_from_slice(&prev[1].to_ne_bytes());
            copy_to_user(arg, &raw)?;
            Ok(0)
        }
        IORING_REGISTER_PBUF_RING => {
            if nr_args != 1 {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 40];
            copy_from_user(&mut raw, arg as *const u8)?;
            let reg = IoUringProvidedBufTable::parse_buf_reg(&raw);
            let total_bytes = IoUringProvidedBufTable::validate_pbuf_reg(&reg)?;
            validate_user_ptr(reg.ring_addr as *const u8, total_bytes)?;
            let owner = IoUringOwnerCtx::capture_current().ok_or(SyscallError::ESRCH)?;
            state
                .provided_buffers
                .lock()
                .register_pbuf_ring(&reg, Some(owner))?;
            Ok(0)
        }
        IORING_UNREGISTER_PBUF_RING => {
            if nr_args != 1 {
                return Err(SyscallError::EINVAL);
            }
            if arg.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 40];
            copy_from_user(&mut raw, arg as *const u8)?;
            let reg = IoUringProvidedBufTable::parse_buf_reg(&raw);
            state.provided_buffers.lock().unregister_pbuf_ring(&reg)?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

// ============================================================================
// 2. Landlock Unprivileged Sandboxing (444, 445, 446)
// ============================================================================

pub(super) const LANDLOCK_ABI_VERSION: usize = 4;
const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
const LANDLOCK_RULE_NET_PORT: u32 = 2;

/// Linux Landlock ABI v1-v4 filesystem access right bitmasks.
pub const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
pub const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
pub const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
pub const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
pub const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
pub const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
pub const LANDLOCK_ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
pub const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
pub const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
pub const LANDLOCK_ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
pub const LANDLOCK_ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
pub const LANDLOCK_ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
pub const LANDLOCK_ACCESS_FS_MAKE_SYM: u64 = 1 << 12;
pub const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
pub const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;

/// Access rights valid ONLY on directory `parent_fd`s in `LANDLOCK_RULE_PATH_BENEATH`.
pub const LANDLOCK_ACCESS_FS_DIR_ONLY: u64 = LANDLOCK_ACCESS_FS_READ_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
    | LANDLOCK_ACCESS_FS_REFER;

const LANDLOCK_ACCESS_FS_SUPPORTED: u64 = (1u64 << 15) - 1;
const LANDLOCK_ACCESS_NET_SUPPORTED: u64 = 0x3;
const LANDLOCK_MAX_RULES_PER_SET: usize = 256;
const LANDLOCK_MAX_LAYERS: usize = 16;

/// Live count of installed `LandlockDomain` layers that enforce filesystem access rights.
/// Zero-cost lock-free fast-path gate allowing VFS `fast_*_abs` paths to bypass Landlock
/// checks when no process has installed a filesystem Landlock domain.
static ACTIVE_LANDLOCK_FS_DOMAINS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Returns `true` if at least one live `LandlockDomain` enforces filesystem access rights.
#[inline]
pub fn has_active_landlock_fs_domains() -> bool {
    ACTIVE_LANDLOCK_FS_DOMAINS.load(Ordering::Acquire) != 0
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct LandlockRulesetAttr {
    pub handled_access_fs: u64,
    pub handled_access_net: u64,
    pub scoped: u64,
}

#[derive(Clone, Debug)]
pub struct LandlockPathRule {
    pub dev: u64,
    pub ino: u64,
    pub generation: u64,
    pub allowed_access: u64,
    // Numeric ancestor comparisons remain valid while the inode is pinned
    // (and `generation` distinguishes dynamic generation-based inodes that
    // reuse `(dev, ino)`, such as `devpts` PTYs and `procfs` PIDs).
    // Share this reference with each immutable domain built from the rule.
    pub(super) _inode: Arc<dyn core::any::Any + Send + Sync>,
}

impl LandlockPathRule {
    #[inline]
    pub fn new(
        dev: u64,
        ino: u64,
        generation: u64,
        allowed_access: u64,
        inode: Arc<dyn core::any::Any + Send + Sync>,
    ) -> Self {
        Self {
            dev,
            ino,
            generation,
            allowed_access,
            _inode: inode,
        }
    }
}

/// Compact per-(inode, layer) rule entry stored in sorted
/// `(dev, ino, generation, layer_idx)` order inside a [`LandlockDomain`].
///
/// All 15 Landlock ABI v4 filesystem rights fit in `u16`, keeping each entry to
/// 32 bytes (~128 KiB for the worst-case 16 × 256 = 4,096 rules) while letting
/// each ancestor visit perform a single `O(log R)` binary search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergedLandlockFsRule {
    pub dev: u64,
    pub ino: u64,
    pub generation: u64,
    pub access: u16,
    pub layer_idx: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandlockNetRule {
    pub port: u16,
    pub allowed_access: u64,
}

/// One immutable Landlock enforcement layer stacked inside a process's `LandlockDomain`.
#[derive(Debug)]
pub struct LandlockLayer {
    pub handled_access_fs: u64,
    pub handled_access_net: u64,
    pub path_rules: mm::AdmittedVec<LandlockPathRule>,
    pub net_rules: mm::AdmittedVec<LandlockNetRule>,
}

/// Lightweight immutable identity node for `LandlockDomain::is_same_or_ancestor`
/// so superseded parent domains can release their merged FS rule tables.
#[derive(Debug)]
struct LandlockDomainId {
    parent: Option<Arc<LandlockDomainId>>,
}

/// Shared chain keeping rule-referenced inodes pinned for the lifetime of a
/// domain and its descendants.
#[derive(Debug)]
struct LandlockPinNode {
    parent: Option<Arc<LandlockPinNode>>,
    _inodes: mm::AdmittedVec<Arc<dyn core::any::Any + Send + Sync>>,
}

/// Shared chain of active network-restriction layers.
#[derive(Debug)]
struct LandlockNetNode {
    parent: Option<Arc<LandlockNetNode>>,
    handled_access_net: u64,
    net_rules: mm::AdmittedVec<LandlockNetRule>,
}

/// Process-attached immutable Landlock domain (stack of up to 16 layers, inherited on fork/clone/exec).
#[derive(Debug)]
pub struct LandlockDomain {
    id: Arc<LandlockDomainId>,
    pub depth: u8,
    tracks_fs: bool,
    fs_handled: [u64; LANDLOCK_MAX_LAYERS],
    fs_layer_count: u8,
    merged_fs_rules: mm::AdmittedVec<MergedLandlockFsRule>,
    net_layers: Option<Arc<LandlockNetNode>>,
    _pin_chain: Option<Arc<LandlockPinNode>>,
}

#[cfg(test)]
#[test]
fn landlock_ptrace_requires_domain_ancestry_even_for_network_only_layers() {
    fn restrict(parent: Option<&Arc<LandlockDomain>>) -> Arc<LandlockDomain> {
        LandlockDomain::try_new(
            parent.cloned(),
            parent.map_or(1, |p| p.depth + 1),
            LandlockLayer {
                handled_access_fs: 0,
                handled_access_net: LANDLOCK_ACCESS_NET_SUPPORTED,
                path_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            },
        )
        .unwrap()
    }
    let parent = restrict(None);
    let child = restrict(Some(&parent));
    let grandchild = restrict(Some(&child));
    let sibling = restrict(Some(&parent));
    let allows = LandlockDomain::is_same_or_ancestor;
    assert!(allows(None, None));
    assert!(allows(None, Some(&child)));
    assert!(allows(Some(&child), Some(&child)));
    assert!(allows(Some(&parent), Some(&grandchild)));
    assert!(!allows(Some(&child), None));
    assert!(!allows(Some(&child), Some(&parent)));
    assert!(!allows(Some(&child), Some(&sibling)));
}

impl Drop for LandlockDomain {
    fn drop(&mut self) {
        if self.tracks_fs {
            ACTIVE_LANDLOCK_FS_DOMAINS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl LandlockDomain {
    /// Ptrace authority follows domain identity, including network-only layers.
    /// Restriction only adds immutable descendants. Equal rulesets installed
    /// independently create distinct domains and confer no tracing authority.
    pub fn is_same_or_ancestor(tracer: Option<&Arc<Self>>, target: Option<&Arc<Self>>) -> bool {
        let Some(tracer) = tracer else {
            return true;
        };
        let mut cur = target.map(|d| &d.id);
        while let Some(id) = cur {
            if Arc::ptr_eq(&tracer.id, id) {
                return true;
            }
            cur = id.parent.as_ref();
        }
        false
    }

    /// Construct a new immutable Landlock domain layer, merging all active
    /// filesystem rules into one `(dev, ino, generation, layer_idx)`-sorted
    /// compact table for `O(log R)` ancestor lookups and updating the global
    /// active-FS-domain counter when any layer restricts filesystem access.
    pub fn try_new(
        parent: Option<Arc<LandlockDomain>>,
        depth: u8,
        mut layer: LandlockLayer,
    ) -> Result<Arc<Self>, ()> {
        let id = Arc::try_new(LandlockDomainId {
            parent: parent.as_ref().map(|p| Arc::clone(&p.id)),
        })
        .map_err(|_| ())?;

        let layer_tracks_fs = layer.handled_access_fs != 0;

        let (fs_handled, fs_layer_count, merged_fs_rules, pin_chain) = if !layer_tracks_fs {
            if let Some(ref p) = parent {
                let copied = mm::AdmittedVec::try_copy_from_slice(
                    mm::HeapClass::CoreProcess,
                    p.merged_fs_rules.as_slice(),
                )
                .map_err(|_| ())?;
                (p.fs_handled, p.fs_layer_count, copied, p._pin_chain.clone())
            } else {
                (
                    [0u64; LANDLOCK_MAX_LAYERS],
                    0u8,
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    None,
                )
            }
        } else {
            let (mut handled, parent_count, parent_rules, parent_pins) = if let Some(ref p) = parent
            {
                (
                    p.fs_handled,
                    p.fs_layer_count as usize,
                    p.merged_fs_rules.as_slice(),
                    p._pin_chain.clone(),
                )
            } else {
                ([0u64; LANDLOCK_MAX_LAYERS], 0usize, &[][..], None)
            };
            if parent_count >= LANDLOCK_MAX_LAYERS {
                return Err(());
            }
            handled[parent_count] = layer.handled_access_fs;
            let new_layer_idx = parent_count as u8;

            layer
                .path_rules
                .as_mut_slice()
                .sort_unstable_by_key(|r| (r.dev, r.ino, r.generation));

            let mut pins = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            pins.try_reserve(layer.path_rules.len()).map_err(|_| ())?;
            for r in layer.path_rules.as_slice() {
                pins.try_push(Arc::clone(&r._inode)).map_err(|_| ())?;
            }
            let new_pin_chain = if pins.is_empty() {
                parent_pins
            } else {
                Some(
                    Arc::try_new(LandlockPinNode {
                        parent: parent_pins,
                        _inodes: pins,
                    })
                    .map_err(|_| ())?,
                )
            };

            let new_rules = layer.path_rules.as_slice();
            let mut merged = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            merged
                .try_reserve(parent_rules.len().saturating_add(new_rules.len()))
                .map_err(|_| ())?;

            let mut pi = 0usize;
            let mut ni = 0usize;
            while pi < parent_rules.len() || ni < new_rules.len() {
                let p_key = parent_rules
                    .get(pi)
                    .map(|r| (r.dev, r.ino, r.generation, r.layer_idx));
                let n_key = new_rules
                    .get(ni)
                    .map(|r| (r.dev, r.ino, r.generation, new_layer_idx));

                match (p_key, n_key) {
                    (Some(pk), Some(nk)) if pk < nk => {
                        merged.try_push(parent_rules[pi]).map_err(|_| ())?;
                        pi += 1;
                    }
                    (_, Some(nk)) => {
                        let mut acc = 0u64;
                        while ni < new_rules.len()
                            && (
                                new_rules[ni].dev,
                                new_rules[ni].ino,
                                new_rules[ni].generation,
                            ) == (nk.0, nk.1, nk.2)
                        {
                            acc |= new_rules[ni].allowed_access;
                            ni += 1;
                        }
                        merged
                            .try_push(MergedLandlockFsRule {
                                dev: nk.0,
                                ino: nk.1,
                                generation: nk.2,
                                access: (acc & LANDLOCK_ACCESS_FS_SUPPORTED) as u16,
                                layer_idx: new_layer_idx,
                            })
                            .map_err(|_| ())?;
                    }
                    (Some(_), None) => {
                        merged.try_push(parent_rules[pi]).map_err(|_| ())?;
                        pi += 1;
                    }
                    (None, None) => break,
                }
            }

            (handled, (parent_count + 1) as u8, merged, new_pin_chain)
        };

        let parent_net = parent.as_ref().and_then(|p| p.net_layers.clone());
        let net_layers = if layer.handled_access_net != 0 {
            Some(
                Arc::try_new(LandlockNetNode {
                    parent: parent_net,
                    handled_access_net: layer.handled_access_net,
                    net_rules: layer.net_rules,
                })
                .map_err(|_| ())?,
            )
        } else {
            parent_net
        };

        let tracks_fs = fs_layer_count > 0;
        if tracks_fs {
            ACTIVE_LANDLOCK_FS_DOMAINS
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1))
                .map_err(|_| ())?;
        }
        match Arc::try_new(Self {
            id,
            depth,
            tracks_fs,
            fs_handled,
            fs_layer_count,
            merged_fs_rules,
            net_layers,
            _pin_chain: pin_chain,
        }) {
            Ok(dom) => Ok(dom),
            Err(_) => {
                if tracks_fs {
                    ACTIVE_LANDLOCK_FS_DOMAINS.fetch_sub(1, Ordering::AcqRel);
                }
                Err(())
            }
        }
    }

    /// Returns `true` if any layer in this domain stack restricts filesystem access.
    #[inline]
    pub fn has_fs_restrictions(&self) -> bool {
        self.fs_layer_count > 0
    }

    /// Build a zero-allocation streaming evaluator over the merged sorted rule
    /// table for all active filesystem layers in this domain stack.
    #[inline]
    pub fn fs_evaluator(&self) -> LandlockFsEvaluator<'_> {
        LandlockFsEvaluator {
            handled: &self.fs_handled,
            rules: self.merged_fs_rules.as_slice(),
            granted: [0u64; LANDLOCK_MAX_LAYERS],
            count: self.fs_layer_count as usize,
            comparisons: 0,
        }
    }

    /// Check whether `required_access` is permitted by EVERY layer in this domain
    /// stack along the resolved `(dev, ino, generation)` ancestor chain, stopping
    /// early as soon as all layers satisfy `required_access`.
    pub fn permits_fs_access(&self, required_access: u64, ancestors: &[(u64, u64, u64)]) -> bool {
        if required_access == 0 {
            return true;
        }
        let mut eval = self.fs_evaluator();
        for &(dev, ino, generation) in ancestors {
            eval.visit_ancestor(dev, ino, generation);
            if eval.permits(required_access) {
                return true;
            }
        }
        eval.permits(required_access)
    }

    /// Check cross-directory reparenting (`rename` / `link`) under Linux Landlock
    /// ABI v1/v2 semantics: every layer that handles any FS access denies
    /// cross-directory reparenting unless it handles `LANDLOCK_ACCESS_FS_REFER`,
    /// grants `REFER` on both source and destination subtrees, and does not grant
    /// strictly wider handled rights on destination than on source.
    pub fn permits_fs_reparent(
        &self,
        src_ancestors: &[(u64, u64, u64)],
        dst_ancestors: &[(u64, u64, u64)],
        is_dir: bool,
    ) -> bool {
        let mut src_eval = self.fs_evaluator();
        for &(dev, ino, generation) in src_ancestors {
            src_eval.visit_ancestor(dev, ino, generation);
        }
        let mut dst_eval = self.fs_evaluator();
        for &(dev, ino, generation) in dst_ancestors {
            dst_eval.visit_ancestor(dev, ino, generation);
        }
        LandlockFsEvaluator::permits_reparent(&src_eval, &dst_eval, is_dir)
    }

    /// Check whether TCP `port` access (`1 = BIND_TCP`, `2 = CONNECT_TCP`) is allowed by all layers.
    pub fn permits_net_port(&self, port: u16, access: u64) -> bool {
        let mut cur = self.net_layers.as_deref();
        while let Some(node) = cur {
            if (node.handled_access_net & access) != 0 {
                let allowed = node
                    .net_rules
                    .as_slice()
                    .iter()
                    .any(|r| r.port == port && (r.allowed_access & access) == access);
                if !allowed {
                    return false;
                }
            }
            cur = node.parent.as_deref();
        }
        true
    }
}

/// Zero-allocation streaming evaluator for stacked Landlock filesystem layers.
pub struct LandlockFsEvaluator<'a> {
    handled: &'a [u64; LANDLOCK_MAX_LAYERS],
    rules: &'a [MergedLandlockFsRule],
    granted: [u64; LANDLOCK_MAX_LAYERS],
    count: usize,
    comparisons: usize,
}

impl<'a> LandlockFsEvaluator<'a> {
    /// Accumulate rights granted at ancestor `(dev, ino, generation)` across
    /// every active layer via a single `O(log R)` lower-bound binary search in
    /// the domain's merged sorted rule table.
    #[inline]
    pub fn visit_ancestor(&mut self, dev: u64, ino: u64, generation: u64) {
        let key = (dev, ino, generation);
        let mut lo = 0usize;
        let mut hi = self.rules.len();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            self.comparisons = self.comparisons.saturating_add(1);
            let rule = &self.rules[mid];
            if (rule.dev, rule.ino, rule.generation) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        while lo < self.rules.len() {
            let rule = &self.rules[lo];
            if (rule.dev, rule.ino, rule.generation) != key {
                break;
            }
            let idx = rule.layer_idx as usize;
            if idx < self.count {
                self.granted[idx] |= rule.access as u64;
            }
            lo += 1;
        }
    }

    /// Total binary-search rule comparisons performed by this evaluator.
    #[inline]
    pub fn rule_comparisons(&self) -> usize {
        self.comparisons
    }

    /// Returns `true` iff every layer permits all bits in `required_access` that it handles.
    #[inline]
    pub fn permits(&self, required_access: u64) -> bool {
        if required_access == 0 {
            return true;
        }
        for i in 0..self.count {
            let scoped = required_access & self.handled[i];
            if (self.granted[i] & scoped) != scoped {
                return false;
            }
        }
        true
    }

    /// Returns `true` iff cross-directory reparenting from `src` to `dst` is permitted
    /// by every active FS layer (Linux Landlock ABI v1/v2 `REFER` semantics).
    ///
    /// When reparenting a non-directory (`is_dir == false`), directory-only rights
    /// (`LANDLOCK_ACCESS_FS_DIR_ONLY`) do not apply to the moved object and are excluded
    /// from the privilege-widening comparison.
    #[inline]
    pub fn permits_reparent(src: &Self, dst: &Self, is_dir: bool) -> bool {
        let count = src.count.min(dst.count);
        for i in 0..count {
            let handled = src.handled[i];
            if handled == 0 {
                continue;
            }
            if (handled & LANDLOCK_ACCESS_FS_REFER) == 0 {
                return false;
            }
            if (src.granted[i] & LANDLOCK_ACCESS_FS_REFER) == 0
                || (dst.granted[i] & LANDLOCK_ACCESS_FS_REFER) == 0
            {
                return false;
            }
            let scope = if is_dir {
                handled
            } else {
                handled & !LANDLOCK_ACCESS_FS_DIR_ONLY
            };
            let widened = (dst.granted[i] & scope) & !(src.granted[i] & scope);
            if widened != 0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
#[test]
fn landlock_merged_sorted_table_bounds_comparisons_to_depth_times_log_rules() {
    mm::publish_heap_budgets();
    let pin: Arc<dyn core::any::Any + Send + Sync> = Arc::new(0u8);
    let target_ino = 9_999_999u64;
    // Stack all 16 layers with 64 rules/layer (1,024 merged rules total) so peak
    // CoreProcess heap usage stays ~83 KiB (well below the 512 KiB shared hosted
    // budget under parallel test execution) while still giving a ~100x gap between
    // O(depth * log(rules)) binary search and O(depth * layers * rules) scans.
    const RULES_PER_LAYER: usize = 64;

    let dom = crate::retry_hosted_contention(|| {
        let mut domain: Option<Arc<LandlockDomain>> = None;
        for layer_idx in 0..LANDLOCK_MAX_LAYERS {
            let mut path_rules = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            path_rules.try_reserve(RULES_PER_LAYER).ok()?;
            path_rules
                .try_push(LandlockPathRule::new(
                    1,
                    target_ino,
                    1,
                    LANDLOCK_ACCESS_FS_READ_FILE,
                    Arc::clone(&pin),
                ))
                .ok()?;
            for rule_idx in 1..RULES_PER_LAYER {
                let ino = ((layer_idx as u64) << 16) + (rule_idx as u64);
                path_rules
                    .try_push(LandlockPathRule::new(
                        1,
                        ino,
                        1,
                        LANDLOCK_ACCESS_FS_READ_FILE,
                        Arc::clone(&pin),
                    ))
                    .ok()?;
            }
            let layer = LandlockLayer {
                handled_access_fs: LANDLOCK_ACCESS_FS_READ_FILE,
                handled_access_net: 0,
                path_rules,
                net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            };
            domain = Some(LandlockDomain::try_new(domain, (layer_idx + 1) as u8, layer).ok()?);
        }
        domain
    });

    let mut eval = dom.fs_evaluator();
    // Depth-512 walk: 511 non-matching descendants, then the matching ancestor.
    for d in 0..511u64 {
        eval.visit_ancestor(1, 5_000_000 + d, 1);
        assert!(!eval.permits(LANDLOCK_ACCESS_FS_READ_FILE));
    }
    eval.visit_ancestor(1, target_ino, 1);
    assert!(eval.permits(LANDLOCK_ACCESS_FS_READ_FILE));
    // Binary search over 1,024 merged rules takes <= 11 comparisons per ancestor
    // (<= 6,144 total vs 524,288 for an O(layers * rules) linear scan).
    assert!(
        eval.rule_comparisons() <= 512 * 12,
        "expected O(depth * log(rules)) comparisons, got {}",
        eval.rule_comparisons()
    );
}

pub struct LandlockRulesetState {
    pub id: u64,
    pub handled_access_fs: u64,
    pub handled_access_net: u64,
    pub path_rules: mm::AdmittedVec<LandlockPathRule>,
    pub net_rules: mm::AdmittedVec<LandlockNetRule>,
}

pub struct LandlockRulesetFile {
    pub state: Arc<spin::Mutex<LandlockRulesetState>>,
}

impl crate::process::FileOps for LandlockRulesetFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "landlock_ruleset"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        let id = self.state.lock().id;
        Ok(default_anon_stat(id, 0o100600))
    }
}

/// Enforce active Landlock TCP port policy (`1 = BIND_TCP`, `2 = CONNECT_TCP`)
/// on the calling thread. Zero-overhead when no Landlock domain is installed.
pub(super) fn landlock_check_tcp(port: u16, access: u64) -> Result<(), SyscallError> {
    let Some(pid) = current_pid() else {
        return Ok(());
    };
    let allowed = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        match proc.landlock_domain.as_deref() {
            Some(dom) => dom.permits_net_port(port, access),
            None => true,
        }
    })
    .unwrap_or(true);
    if !allowed {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

pub(super) fn landlock_check_tcp_for_process(
    process: &crate::process::ProcessArc,
    port: u16,
    access: u64,
) -> Result<(), SyscallError> {
    let allowed = {
        let proc = process.lock();
        match proc.landlock_domain.as_deref() {
            Some(dom) => dom.permits_net_port(port, access),
            None => true,
        }
    };
    if !allowed {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

/// Fast-leaf `landlock_create_ruleset(attr, size, flags)` (444) using
/// `copy_from_user_safe_on_cpu` + single-lock `files_ptr` installation.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_landlock_create_ruleset_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    attr_ptr: *const u8,
    size: usize,
    flags: u32,
    files_ptr: usize,
    rlim_nofile_cur: u32,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !LANDLOCK_CREATE_RULESET_VERSION) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (flags & LANDLOCK_CREATE_RULESET_VERSION) != 0 {
        if !attr_ptr.is_null() || size != 0 {
            return Some(Err(SyscallError::EINVAL));
        }
        return Some(Ok(LANDLOCK_ABI_VERSION));
    }
    if files_ptr == 0 || cgroup_id != 0 || attr_ptr.is_null() || (size != 8 && size != 16) {
        return None;
    }
    let mut raw = [0u8; core::mem::size_of::<LandlockRulesetAttr>()];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw[..size], attr_ptr).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let handled_access_fs = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
    let handled_access_net = if size >= 16 {
        u64::from_ne_bytes(raw[8..16].try_into().unwrap())
    } else {
        0
    };
    let scoped = if size >= 24 {
        u64::from_ne_bytes(raw[16..24].try_into().unwrap())
    } else {
        0
    };
    if (handled_access_fs & !LANDLOCK_ACCESS_FS_SUPPORTED) != 0
        || (handled_access_net & !LANDLOCK_ACCESS_NET_SUPPORTED) != 0
        || scoped != 0
    {
        return Some(Err(SyscallError::EINVAL));
    }
    if handled_access_fs == 0 && handled_access_net == 0 {
        return Some(Err(SyscallError::ENOMSG));
    }
    let descriptor = match crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let id = match next_security_obj_id() {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    let state = match Arc::try_new(spin::Mutex::new(LandlockRulesetState {
        id,
        handled_access_fs,
        handled_access_net,
        path_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
    })) {
        Ok(s) => s,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let desc = descriptor.finalize(LandlockRulesetFile { state });
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.allocate_fd_no_cap_fast(desc, true, limit)
        })
    };
    match res {
        Ok(fd) => Some(Ok(fd as usize)),
        Err(rejected) => {
            drop(rejected);
            Some(Err(SyscallError::EMFILE))
        }
    }
}

/// Fast-leaf `landlock_add_rule(ruleset_fd, LANDLOCK_RULE_NET_PORT, rule_attr, 0)` (445)
/// using `copy_from_user_safe_on_cpu` + `with_files_ptr_locked`.
#[inline(never)]
pub(super) fn sys_landlock_add_rule_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ruleset_fd: i32,
    rule_type: u32,
    rule_attr: *const u8,
    flags: u32,
    files_ptr: usize,
) -> Option<SyscallResult> {
    if flags != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if ruleset_fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if rule_attr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if rule_type != LANDLOCK_RULE_NET_PORT || files_ptr == 0 {
        return None;
    }
    let mut raw = [0u8; 16];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, rule_attr).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let allowed_access = u64::from_ne_bytes(raw[0..8].try_into().unwrap());
    let port = u64::from_ne_bytes(raw[8..16].try_into().unwrap());
    if allowed_access == 0 {
        return Some(Err(SyscallError::ENOMSG));
    }
    if port > u16::MAX as u64 {
        return Some(Err(SyscallError::EINVAL));
    }
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| -> Result<usize, SyscallError> {
            let fd_obj = files.get_fd_direct(ruleset_fd).ok_or(SyscallError::EBADF)?;
            let rs_file = fd_obj
                .as_any()
                .downcast_ref::<LandlockRulesetFile>()
                .ok_or(SyscallError::EBADF)?;
            let mut rs = rs_file.state.lock();
            if (allowed_access & !rs.handled_access_net) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if rs.net_rules.len() >= LANDLOCK_MAX_RULES_PER_SET {
                return Err(SyscallError::E2BIG);
            }
            rs.net_rules
                .try_push(LandlockNetRule {
                    port: port as u16,
                    allowed_access,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(0)
        })
    };
    Some(res)
}

/// landlock_create_ruleset(444) - query Landlock ABI version or create a ruleset FD.
pub(super) fn sys_landlock_create_ruleset(
    attr_ptr: *const u8,
    size: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !LANDLOCK_CREATE_RULESET_VERSION) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & LANDLOCK_CREATE_RULESET_VERSION) != 0 {
        if !attr_ptr.is_null() || size != 0 {
            return Err(SyscallError::EINVAL);
        }
        return Ok(LANDLOCK_ABI_VERSION);
    }
    let attr: LandlockRulesetAttr = copy_extensible_struct_in(attr_ptr, size, 8)?;
    if (attr.handled_access_fs & !LANDLOCK_ACCESS_FS_SUPPORTED) != 0
        || (attr.handled_access_net & !LANDLOCK_ACCESS_NET_SUPPORTED) != 0
        || attr.scoped != 0
    {
        return Err(SyscallError::EINVAL);
    }
    if attr.handled_access_fs == 0 && attr.handled_access_net == 0 {
        return Err(SyscallError::ENOMSG);
    }
    let state = Arc::try_new(spin::Mutex::new(LandlockRulesetState {
        id: next_security_obj_id()?,
        handled_access_fs: attr.handled_access_fs,
        handled_access_net: attr.handled_access_net,
        path_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
    }))
    .map_err(|_| SyscallError::ENOMEM)?;
    install_anon_security_fd(LandlockRulesetFile { state }, true)
}

/// landlock_add_rule(445) - add a path-beneath or net-port rule to a Landlock ruleset FD.
pub(super) fn sys_landlock_add_rule(
    ruleset_fd: i32,
    rule_type: u32,
    rule_attr: *const u8,
    flags: u32,
) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if ruleset_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if rule_attr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let state_arc = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(ruleset_fd).ok_or(SyscallError::EBADF)?;
        let rs = fd_obj
            .as_any()
            .downcast_ref::<LandlockRulesetFile>()
            .ok_or(SyscallError::EBADF)?;
        Ok(Arc::clone(&rs.state))
    })
    .ok_or(SyscallError::ESRCH)??;

    match rule_type {
        LANDLOCK_RULE_PATH_BENEATH => {
            // Packed 12-byte struct: allowed_access(u64 @ 0), parent_fd(i32 @ 8)
            let mut raw = [0u8; 12];
            copy_from_user(&mut raw, rule_attr)?;
            let allowed_access = u64::from_ne_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]);
            let parent_fd = i32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]);
            if allowed_access == 0 {
                return Err(SyscallError::ENOMSG);
            }
            if parent_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            // Pin parent FD descriptor and stat outside process lock to avoid LSM deadlock.
            let parent_clone =
                crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                    let proc = process.lock();
                    let fd_obj = proc.get_fd(parent_fd).ok_or(SyscallError::EBADF)?;
                    fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)
                })
                .ok_or(SyscallError::ESRCH)??;
            let st = parent_clone.stat()?;
            // Reject anonymous/non-VFS descriptors (`dev == 0`) that cannot anchor a VFS hierarchy.
            if st.dev == 0 {
                return Err(SyscallError::EBADF);
            }
            // Directory-only access rights (e.g. READ_DIR, MAKE_*, REMOVE_*, REFER) are
            // invalid on non-directory `parent_fd`s per Linux Landlock ABI.
            let is_dir = (st.mode & 0o170000) == 0o040000;
            if !is_dir && (allowed_access & LANDLOCK_ACCESS_FS_DIR_ONLY) != 0 {
                return Err(SyscallError::EINVAL);
            }

            // Keep the descriptor until after the ruleset guard drops.
            // Even on a failed insertion the last inode release may do I/O.
            let (generation, pin) = parent_clone.landlock_inode_pin(st.dev, st.ino)?;
            let mut rs = state_arc.lock();
            if (allowed_access & !rs.handled_access_fs) != 0 {
                return Err(SyscallError::EINVAL);
            }
            // Merge duplicate `(dev, ino, generation)` rule entries instead of consuming extra rule slots.
            if let Some(existing) = rs
                .path_rules
                .as_mut_slice()
                .iter_mut()
                .find(|r| r.dev == st.dev && r.ino == st.ino && r.generation == generation)
            {
                existing.allowed_access |= allowed_access;
                return Ok(0);
            }
            if rs.path_rules.len() >= LANDLOCK_MAX_RULES_PER_SET {
                return Err(SyscallError::E2BIG);
            }
            rs.path_rules
                .try_push(LandlockPathRule {
                    dev: st.dev,
                    ino: st.ino,
                    generation,
                    allowed_access,
                    _inode: pin,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(0)
        }
        LANDLOCK_RULE_NET_PORT => {
            let mut raw = [0u8; 16];
            copy_from_user(&mut raw, rule_attr)?;
            let allowed_access = u64::from_ne_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]);
            let port = u64::from_ne_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]);
            if allowed_access == 0 {
                return Err(SyscallError::ENOMSG);
            }
            if port > u16::MAX as u64 {
                return Err(SyscallError::EINVAL);
            }
            let mut rs = state_arc.lock();
            if (allowed_access & !rs.handled_access_net) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if rs.net_rules.len() >= LANDLOCK_MAX_RULES_PER_SET {
                return Err(SyscallError::E2BIG);
            }
            rs.net_rules
                .try_push(LandlockNetRule {
                    port: port as u16,
                    allowed_access,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// landlock_restrict_self(446) - enforce a Landlock ruleset on the calling thread.
pub(super) fn sys_landlock_restrict_self(ruleset_fd: i32, flags: u32) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if ruleset_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (state_arc, permitted, prev_domain) =
        crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(ruleset_fd).ok_or(SyscallError::EBADF)?;
            let rs = fd_obj
                .as_any()
                .downcast_ref::<LandlockRulesetFile>()
                .ok_or(SyscallError::EBADF)?;
            let creds_arc = proc.shared_credentials();
            let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            let has_perm = proc.seccomp_state.no_new_privs
                || (proc.user_ns.is_root() && creds.has_cap(CAP_SYS_ADMIN));
            Ok((
                Arc::clone(&rs.state),
                has_perm,
                proc.landlock_domain.clone(),
            ))
        })
        .ok_or(SyscallError::ESRCH)??;

    if !permitted {
        return Err(SyscallError::EPERM);
    }
    let next_depth = prev_domain.as_ref().map(|d| d.depth).unwrap_or(0) + 1;
    if next_depth as usize > LANDLOCK_MAX_LAYERS {
        return Err(SyscallError::E2BIG);
    }

    let layer = {
        let rs = state_arc.lock();
        let mut path_rules = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        path_rules
            .try_reserve(rs.path_rules.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        for r in rs.path_rules.as_slice() {
            path_rules
                .try_push(r.clone())
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let mut net_rules = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        net_rules
            .try_reserve(rs.net_rules.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        for &r in rs.net_rules.as_slice() {
            net_rules.try_push(r).map_err(|_| SyscallError::ENOMEM)?;
        }
        LandlockLayer {
            handled_access_fs: rs.handled_access_fs,
            handled_access_net: rs.handled_access_net,
            path_rules,
            net_rules,
        }
    };

    let domain = LandlockDomain::try_new(prev_domain, next_depth, layer)
        .map_err(|_| SyscallError::ENOMEM)?;

    let previous = crate::process::with_process_ref(pid, |process| {
        let mut proc = process.lock();
        let previous = proc.landlock_domain.replace(domain);
        crate::process::bump_fs_ctx_mutation_seq();
        crate::process::bump_syscall_slow_event_seq();
        previous
    })
    .ok_or(SyscallError::ESRCH)?;
    drop(previous);
    Ok(0)
}

// ============================================================================
// 3. LSM Introspection (459, 460, 461)
// ============================================================================

const LSM_ID_CAPABILITY: u64 = 100;
const LSM_ID_LANDLOCK: u64 = 110;
const LSM_ID_NILIX_MAC: u64 = 1000;
use lsm::{
    LSM_ATTR_CURRENT, LSM_ATTR_EXEC, LSM_ATTR_FSCREATE, LSM_ATTR_KEYCREATE, LSM_ATTR_PREV,
    LSM_ATTR_SOCKCREATE,
};
const LSM_FLAG_SINGLE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct LsmCtx {
    pub id: u64,
    pub flags: u64,
    pub len: u64,
    pub ctx_len: u64,
}
const _: () = assert!(core::mem::size_of::<LsmCtx>() == 32);

fn read_lsm_ctx_header(ptr: *const u8) -> Result<LsmCtx, SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 32];
    copy_from_user(&mut raw, ptr)?;
    Ok(LsmCtx {
        id: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
        flags: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
        len: u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
        ctx_len: u64::from_ne_bytes(raw[24..32].try_into().unwrap()),
    })
}

/// lsm_list_modules(461) - list active Linux Security Module IDs.
pub(super) fn sys_lsm_list_modules(ids: *mut u64, size_ptr: *mut u32, flags: u32) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if size_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut size_raw = [0u8; 4];
    copy_from_user(&mut size_raw, size_ptr as *const u8)?;
    let user_bytes = u32::from_ne_bytes(size_raw) as usize;

    let modules: [u64; 3] = [LSM_ID_CAPABILITY, LSM_ID_LANDLOCK, LSM_ID_NILIX_MAC];
    let needed = modules.len() * 8;
    if user_bytes < needed {
        copy_to_user(size_ptr as *mut u8, &(needed as u32).to_ne_bytes())?;
        return Err(SyscallError::E2BIG);
    }
    if ids.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut out = [0u8; 24];
    out[0..8].copy_from_slice(&modules[0].to_ne_bytes());
    out[8..16].copy_from_slice(&modules[1].to_ne_bytes());
    out[16..24].copy_from_slice(&modules[2].to_ne_bytes());
    copy_to_user(ids as *mut u8, &out)?;
    copy_to_user(size_ptr as *mut u8, &(needed as u32).to_ne_bytes())?;
    Ok(modules.len())
}

/// lsm_get_self_attr(459) - query current process LSM attributes.
pub(super) fn sys_lsm_get_self_attr(
    attr: u32,
    ctx_ptr: *mut u8,
    size_ptr: *mut u32,
    flags: u32,
) -> SyscallResult {
    if (flags & !LSM_FLAG_SINGLE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !matches!(
        attr,
        LSM_ATTR_CURRENT
            | LSM_ATTR_EXEC
            | LSM_ATTR_FSCREATE
            | LSM_ATTR_KEYCREATE
            | LSM_ATTR_PREV
            | LSM_ATTR_SOCKCREATE
    ) {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if size_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut size_raw = [0u8; 4];
    copy_from_user(&mut size_raw, size_ptr as *const u8)?;
    let user_size = u32::from_ne_bytes(size_raw) as usize;

    if (flags & LSM_FLAG_SINGLE) != 0 {
        if user_size < core::mem::size_of::<LsmCtx>() {
            return Err(SyscallError::EINVAL);
        }
        let req = read_lsm_ctx_header(ctx_ptr as *const u8)?;
        if req.id == LSM_ID_CAPABILITY || req.id == LSM_ID_LANDLOCK {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if req.id != LSM_ID_NILIX_MAC {
            return Err(SyscallError::EINVAL);
        }
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let attrs_opt = crate::process::with_process_ref(pid, |p| p.lock().lsm_attrs.clone())
        .ok_or(SyscallError::ESRCH)?;

    let mut label_buf = [0u8; crate::process::LSM_ATTR_MAX_LEN];
    let label_len = if let Some(ref attrs) = attrs_opt {
        if let Some(slice) = attrs.get(attr) {
            label_buf[..slice.len()].copy_from_slice(slice);
            Some(slice.len())
        } else if attr == LSM_ATTR_CURRENT {
            let def = crate::process::LsmTaskAttrs::DEFAULT_CURRENT;
            label_buf[..def.len()].copy_from_slice(def);
            Some(def.len())
        } else {
            None
        }
    } else if attr == LSM_ATTR_CURRENT {
        let def = crate::process::LsmTaskAttrs::DEFAULT_CURRENT;
        label_buf[..def.len()].copy_from_slice(def);
        Some(def.len())
    } else {
        None
    };

    let Some(val_len) = label_len else {
        copy_to_user(size_ptr as *mut u8, &0u32.to_ne_bytes())?;
        return Ok(0);
    };

    let ctx_len = val_len + 1; // include trailing NUL terminator
    let raw_total = core::mem::size_of::<LsmCtx>() + ctx_len;
    let total_len = (raw_total + 7) & !7;
    if user_size < total_len {
        copy_to_user(size_ptr as *mut u8, &(total_len as u32).to_ne_bytes())?;
        return Err(SyscallError::E2BIG);
    }
    if ctx_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let mut out = [0u8; 32 + crate::process::LSM_ATTR_MAX_LEN + 8];
    out[0..8].copy_from_slice(&LSM_ID_NILIX_MAC.to_ne_bytes());
    out[8..16].copy_from_slice(&0u64.to_ne_bytes());
    out[16..24].copy_from_slice(&(total_len as u64).to_ne_bytes());
    out[24..32].copy_from_slice(&(ctx_len as u64).to_ne_bytes());
    out[32..32 + val_len].copy_from_slice(&label_buf[..val_len]);
    // trailing NUL + 8-byte alignment padding already zeroed.
    copy_to_user(ctx_ptr, &out[..total_len])?;
    copy_to_user(size_ptr as *mut u8, &(total_len as u32).to_ne_bytes())?;
    Ok(1)
}

/// lsm_set_self_attr(460) - set current process LSM attribute.
pub(super) fn sys_lsm_set_self_attr(
    attr: u32,
    ctx_ptr: *const u8,
    size: u32,
    flags: u32,
) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !matches!(
        attr,
        LSM_ATTR_CURRENT
            | LSM_ATTR_EXEC
            | LSM_ATTR_FSCREATE
            | LSM_ATTR_KEYCREATE
            | LSM_ATTR_PREV
            | LSM_ATTR_SOCKCREATE
    ) {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if (size as usize) < core::mem::size_of::<LsmCtx>() || (size as usize) > 4096 {
        return Err(SyscallError::EINVAL);
    }
    let req = read_lsm_ctx_header(ctx_ptr)?;
    if req.flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req.id == LSM_ID_CAPABILITY || req.id == LSM_ID_LANDLOCK {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if req.id != LSM_ID_NILIX_MAC {
        return Err(SyscallError::EINVAL);
    }
    if attr == LSM_ATTR_PREV {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let req_len = usize::try_from(req.len).map_err(|_| SyscallError::EINVAL)?;
    let ctx_len = usize::try_from(req.ctx_len).map_err(|_| SyscallError::EINVAL)?;
    let expected_len = core::mem::size_of::<LsmCtx>()
        .checked_add(ctx_len)
        .and_then(|n| n.checked_add(7))
        .map(|n| n & !7)
        .ok_or(SyscallError::EINVAL)?;
    if req_len != size as usize
        || req_len != expected_len
        || ctx_len > crate::process::LSM_ATTR_MAX_LEN + 1
    {
        return Err(SyscallError::EINVAL);
    }

    let tail_len = req_len - core::mem::size_of::<LsmCtx>();
    let mut payload = [0u8; crate::process::LSM_ATTR_MAX_LEN + 8];
    if tail_len > 0 {
        let data_ptr = (ctx_ptr as usize)
            .checked_add(core::mem::size_of::<LsmCtx>())
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut payload[..tail_len], data_ptr)?;
        // Reject non-zero trailing alignment padding bytes.
        if payload[ctx_len..tail_len].iter().any(|&b| b != 0) {
            return Err(SyscallError::EINVAL);
        }
    }
    let mut trimmed = &payload[..ctx_len];
    if trimmed.last() == Some(&0) {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    if trimmed.len() > crate::process::LSM_ATTR_MAX_LEN {
        return Err(SyscallError::EINVAL);
    }
    if attr == LSM_ATTR_CURRENT && trimmed.is_empty() {
        return Err(SyscallError::EINVAL);
    }
    if !trimmed.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let lsm_ctx = {
        let proc = proc_arc.lock();
        let mut ctx = lsm_process_ctx_from(&proc)?;
        // Prevent CLONE_NEWUSER UID-0 tasks from spoofing host root in LSM self-attr checks.
        let host_euid = proc.user_ns.map_uid_from_ns(ctx.euid).unwrap_or(u32::MAX);
        ctx.euid = host_euid;
        ctx
    };
    lsm::hook_task_set_self_attr(&lsm_ctx, attr, req.id, trimmed)
        .map_err(|_| SyscallError::EPERM)?;

    // Copy-on-write update outside the PCB lock, then install atomically under PCB lock.
    let current_attrs = proc_arc.lock().lsm_attrs.clone();
    let next_arc =
        crate::process::LsmTaskAttrs::try_updated_arc(current_attrs.as_deref(), attr, trimmed)
            .map_err(|_| SyscallError::ENOMEM)?;
    let old_arc = {
        let mut proc = proc_arc.lock();
        core::mem::replace(&mut proc.lsm_attrs, next_arc)
    };
    drop(old_arc);
    Ok(0)
}

// ============================================================================
// 4. memfd_secret(447) & map_shadow_stack(453)
// ============================================================================

/// Maximum total size for a single `memfd_secret(447)` mapping (64 MiB).
const SECRETMEM_MAX_SIZE: u64 = 64 * 1024 * 1024;

struct SecretMemInner {
    size: u64,
    creating: bool,
    backing: Option<Arc<crate::fork::SharedAnonPages>>,
}

/// Kernel state for a `memfd_secret(447)` file descriptor.
///
/// Pages are backed by `SharedAnonPages::try_new_secret` and eagerly unmapped
/// from the kernel direct map on first `mmap(MAP_SHARED)`. Direct `read`/`write`
/// syscalls are rejected with `EINVAL`, `ptrace`/`process_vm_rw` and core dumps
/// cannot access them, and `SharedAnonPages::drop` remaps, zero-scrubs, and
/// frees every physical frame once all mappings and descriptors are released.
pub struct SecretMemState {
    pub id: u64,
    inner: spin::Mutex<SecretMemInner>,
}

impl SecretMemState {
    fn try_new() -> Result<Arc<Self>, SyscallError> {
        Arc::try_new(Self {
            id: next_security_obj_id()?,
            inner: spin::Mutex::new(SecretMemInner {
                size: 0,
                creating: false,
                backing: None,
            }),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    pub(crate) fn ftruncate(&self, length: u64) -> Result<(), SyscallError> {
        if length > SECRETMEM_MAX_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let mut guard = self.inner.lock();
        if guard.backing.is_some() || guard.creating {
            if guard.backing.is_some() && guard.size == length {
                return Ok(());
            }
            return Err(SyscallError::EBUSY);
        }
        guard.size = length;
        Ok(())
    }

    pub(crate) fn size(&self) -> u64 {
        self.inner.lock().size
    }
}

pub struct SecretMemFile {
    pub state: Arc<SecretMemState>,
}

impl crate::process::FileOps for SecretMemFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "secretmem"
    }

    fn try_ftruncate_fast(&self, len: u64) -> Option<Result<(), SyscallError>> {
        Some(self.state.ftruncate(len))
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        let mut st = default_anon_stat(self.state.id, 0o100600);
        let sz = self.state.size();
        st.size = sz as i64;
        st.blocks = sz.saturating_add(511).div_euclid(512) as i64;
        Ok(st)
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        unsafe fn read_commit(
            _ptr: *const (),
            _is_write: bool,
            _buf: &mut [u8],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn write_fn(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn try_read_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &mut [core::mem::MaybeUninit<u8>],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn try_write_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn drop_owner(ptr: *const (), _is_write: bool) {
            drop(Arc::from_raw(ptr as *const SecretMemState));
        }
        let raw = Arc::into_raw(Arc::clone(&self.state)) as *const ();
        Some(unsafe {
            crate::poll::OwnedDirectRw::from_raw_owned(
                raw,
                false,
                read_commit,
                write_fn,
                try_read_nb,
                try_write_nb,
                drop_owner,
            )
        })
    }
}

/// memfd_secret(447) - create a direct-map-unmapped secret memory file descriptor.
pub(super) fn sys_memfd_secret(flags: u32) -> SyscallResult {
    if (flags & !O_CLOEXEC_U32) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let state = SecretMemState::try_new()?;
    install_anon_security_fd(SecretMemFile { state }, (flags & O_CLOEXEC_U32) != 0)
}

/// Handle `ftruncate(2)` on a `memfd_secret(447)` file descriptor.
/// Returns `None` if `fd` is not a `SecretMemFile`.
pub(super) fn try_secretmem_ftruncate(fd: i32, length: u64) -> Option<Result<(), SyscallError>> {
    let pid = current_pid()?;
    let process = get_process(pid)?;
    try_secretmem_ftruncate_for_process(&process, fd, length)
}

pub(super) fn try_secretmem_ftruncate_for_process(
    process: &crate::process::ProcessArc,
    fd: i32,
    length: u64,
) -> Option<Result<(), SyscallError>> {
    let state = {
        let proc = process.lock();
        let desc = proc.get_fd(fd)?;
        let sm = desc.as_any().downcast_ref::<SecretMemFile>()?;
        Arc::clone(&sm.state)
    };
    Some(state.ftruncate(length))
}

/// Extract a cloned `Arc<SecretMemState>` and `owner_cgroup` under PCB lock if
/// `fd` refers to a `memfd_secret(447)` descriptor.
pub(super) fn extract_secretmem_for_mmap(
    proc: &crate::process::Process,
    fd: i32,
) -> Option<(Arc<SecretMemState>, crate::cgroup::CgroupId)> {
    let desc = proc.get_fd(fd)?;
    let sm = desc.as_any().downcast_ref::<SecretMemFile>()?;
    Some((Arc::clone(&sm.state), proc.cgroup_id))
}

/// Validate `mmap()` parameters for a `memfd_secret(447)` descriptor and eagerly
/// allocate + unmap its backing physical pages from the kernel direct map.
///
/// Called outside `Process`/`MmState` locks because direct-map page unmapping
/// acquires the kernel page-table lock and broadcasts a global TLB shootdown.
pub(super) fn init_secretmem_mmap_backing(
    state: &Arc<SecretMemState>,
    owner_cgroup: crate::cgroup::CgroupId,
    offset: u64,
    length_aligned: usize,
    is_shared: bool,
    prot: i32,
) -> Result<(Arc<crate::fork::SharedAnonPages>, usize), SyscallError> {
    if !is_shared {
        return Err(SyscallError::EINVAL);
    }
    if (offset & 0xfff) != 0 || length_aligned == 0 || (length_aligned & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // Reject unknown prot bits or PROT_NONE (secretmem must be mapped with real perms).
    if (prot & !0x7) != 0 || (prot & 0x7) == 0 {
        return Err(SyscallError::EINVAL);
    }
    // Enforce W^X; secretmem is intended for private key/credential storage.
    if (prot & 0x4) != 0 {
        return Err(SyscallError::EPERM);
    }

    let (existing_or_size, page_offset) = {
        let mut guard = state.inner.lock();
        if guard.size == 0 {
            return Err(SyscallError::EINVAL);
        }
        let end = offset
            .checked_add(length_aligned as u64)
            .ok_or(SyscallError::EINVAL)?;
        let size_aligned = guard
            .size
            .checked_add(0xfff)
            .map(|v| v & !0xfff)
            .ok_or(SyscallError::EINVAL)?;
        if end > size_aligned {
            return Err(SyscallError::EINVAL);
        }
        if let Some(existing) = guard.backing.as_ref() {
            (Ok(Arc::clone(existing)), (offset / 0x1000) as usize)
        } else if guard.creating {
            return Err(SyscallError::EAGAIN);
        } else {
            guard.creating = true;
            (Err(size_aligned as usize), (offset / 0x1000) as usize)
        }
    };

    let backing = match existing_or_size {
        Ok(existing) => existing,
        Err(size_aligned) => {
            struct CreatingGuard<'a> {
                state: &'a SecretMemState,
                committed: bool,
            }
            impl Drop for CreatingGuard<'_> {
                fn drop(&mut self) {
                    if !self.committed {
                        self.state.inner.lock().creating = false;
                    }
                }
            }
            let mut creating_guard = CreatingGuard {
                state,
                committed: false,
            };

            // Materialize and direct-map-unmap every page BEFORE publishing `backing`,
            // so OOM drops `created` cleanly without wedging `ftruncate` or leaving a
            // half-unmapped backing published.
            let created = crate::fork::SharedAnonPages::try_new_secret(size_aligned)
                .map_err(|()| SyscallError::ENOMEM)?;
            created
                .ensure_all_secret_pages_allocated(owner_cgroup)
                .map_err(|()| SyscallError::ENOMEM)?;

            let mut guard = state.inner.lock();
            guard.backing = Some(Arc::clone(&created));
            guard.creating = false;
            creating_guard.committed = true;
            created
        }
    };
    Ok((backing, page_offset))
}

/// map_shadow_stack(453) - map an Intel CET hardware shadow stack.
pub(super) fn sys_map_shadow_stack(addr: usize, size: usize, flags: u32) -> SyscallResult {
    const SHADOW_STACK_SET_TOKEN: u32 = 1 << 0;
    if (flags & !SHADOW_STACK_SET_TOKEN) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if size < 8 || (size & 7) != 0 || (addr != 0 && (addr & 0xfff) != 0) {
        return Err(SyscallError::EINVAL);
    }
    // Check hardware CET Shadow Stack support (CPUID leaf 7, subleaf 0, ECX bit 7).
    let cet_ss_supported = {
        #[cfg(target_arch = "x86_64")]
        {
            let res = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
            (res.ecx & (1 << 7)) != 0
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    if !cet_ss_supported {
        return Err(SyscallError::EOPNOTSUPP);
    }
    // Even if CPUID advertises CET_SS, kernel CET CR4.CET / PL3_SSP support is not yet enabled.
    Err(SyscallError::EOPNOTSUPP)
}

// ============================================================================
// 5. userfaultfd(323) — full implementation in `crate::userfaultfd`
// ============================================================================

pub use crate::userfaultfd::{
    handle_uffd_ioctl, UffdioApi, UffdioCopy, UffdioRange, UffdioRegister, UffdioWriteprotect,
    UffdioZeropage, UserfaultfdFile, UserfaultfdState, UFFD_USER_MODE_ONLY,
};

/// userfaultfd(323) - create a user-space page fault handling descriptor bound
/// to the calling process's address space (`MmState`).
pub(super) fn sys_userfaultfd(flags: u32) -> SyscallResult {
    const VALID_UFFD_FLAGS: u32 = O_CLOEXEC_U32 | O_NONBLOCK_U32 | UFFD_USER_MODE_ONLY;
    if (flags & !VALID_UFFD_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & UFFD_USER_MODE_ONLY) == 0
        && !current_has_root_cap(CAP_SYS_PTRACE)?
        && !current_has_root_cap(CAP_SYS_ADMIN)?
    {
        return Err(SyscallError::EPERM);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (owner_tgid, owner_mm, owner_mm_gen) = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let gen = proc.mm.lock().mm_exec_gen;
        (proc.tgid, Arc::downgrade(&proc.mm), gen)
    })
    .ok_or(SyscallError::ESRCH)?;
    let state = UserfaultfdState::try_new(
        next_security_obj_id()?,
        owner_tgid,
        owner_mm,
        owner_mm_gen,
        (flags & O_NONBLOCK_U32) != 0,
    )?;
    install_anon_security_fd(UserfaultfdFile { state }, (flags & O_CLOEXEC_U32) != 0)
}

// ============================================================================
// 6. perf_event_open(298)
// ============================================================================

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_TYPE_SOFTWARE: u32 = 1;
const PERF_TYPE_TRACEPOINT: u32 = 2;
const PERF_TYPE_HW_CACHE: u32 = 3;
/// Dynamic PMU type IDs for kprobe and uprobe (`perf_event_open(2)`).
const PERF_TYPE_KPROBE: u32 = 6;
const PERF_TYPE_UPROBE: u32 = 7;

const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
const PERF_COUNT_HW_CACHE_REFERENCES: u64 = 2;
const PERF_COUNT_HW_CACHE_MISSES: u64 = 3;
const PERF_COUNT_HW_BRANCH_INSTRUCTIONS: u64 = 4;
const PERF_COUNT_HW_BRANCH_MISSES: u64 = 5;
const PERF_COUNT_HW_BUS_CYCLES: u64 = 6;
const PERF_COUNT_HW_REF_CPU_CYCLES: u64 = 9;

const PERF_COUNT_SW_CPU_CLOCK: u64 = 0;
const PERF_COUNT_SW_TASK_CLOCK: u64 = 1;
const PERF_COUNT_SW_PAGE_FAULTS: u64 = 2;
const PERF_COUNT_SW_CONTEXT_SWITCHES: u64 = 3;
const PERF_COUNT_SW_CPU_MIGRATIONS: u64 = 4;
const PERF_COUNT_SW_PAGE_FAULTS_MIN: u64 = 5;
const PERF_COUNT_SW_PAGE_FAULTS_MAJ: u64 = 6;
const PERF_COUNT_SW_DUMMY: u64 = 9;

const PERF_SAMPLE_IP: u64 = 1 << 0;
const PERF_SAMPLE_TID: u64 = 1 << 1;
const PERF_SAMPLE_TIME: u64 = 1 << 2;
const PERF_SAMPLE_ID: u64 = 1 << 3;
const PERF_SAMPLE_STREAM_ID: u64 = 1 << 4;
const PERF_SAMPLE_CPU: u64 = 1 << 7;
const PERF_SAMPLE_PERIOD: u64 = 1 << 8;
const PERF_SAMPLE_IDENTIFIER: u64 = 1 << 16;

const PERF_RECORD_SAMPLE: u32 = 9;
const PERF_RECORD_MISC_KERNEL: u16 = 1 << 0;
const PERF_RECORD_MISC_USER: u16 = 1 << 1;

const PERF_MMAP_OFF_DATA_HEAD: usize = 1024;
const PERF_MMAP_OFF_DATA_TAIL: usize = 1032;
const PERF_MMAP_OFF_DATA_OFFSET: usize = 1040;
const PERF_MMAP_OFF_DATA_SIZE: usize = 1048;
const PERF_RING_MAX_DATA_PAGES: usize = 128;

const PERF_FLAG_FD_NO_GROUP: u64 = 1 << 0;
const PERF_FLAG_FD_OUTPUT: u64 = 1 << 1;
const PERF_FLAG_PID_CGROUP: u64 = 1 << 2;
const PERF_FLAG_FD_CLOEXEC: u64 = 1 << 3;
const PERF_VALID_FLAGS: u64 =
    PERF_FLAG_FD_NO_GROUP | PERF_FLAG_FD_OUTPUT | PERF_FLAG_PID_CGROUP | PERF_FLAG_FD_CLOEXEC;

const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;
const PERF_FORMAT_ID: u64 = 1 << 2;
const PERF_FORMAT_GROUP: u64 = 1 << 3;
const PERF_VALID_READ_FORMAT: u64 = PERF_FORMAT_TOTAL_TIME_ENABLED
    | PERF_FORMAT_TOTAL_TIME_RUNNING
    | PERF_FORMAT_ID
    | PERF_FORMAT_GROUP;

const PERF_IOC_FLAG_GROUP: u64 = 1 << 0;
const MAX_PERF_GROUP_MEMBERS: usize = 32;

const PERF_EVENT_IOC_ENABLE: u64 = 0x2400;
const PERF_EVENT_IOC_DISABLE: u64 = 0x2401;
const PERF_EVENT_IOC_RESET: u64 = 0x2403;
const PERF_EVENT_IOC_PERIOD: u64 = 0x4008_2404;
const PERF_EVENT_IOC_ID: u64 = 0x8008_2407;
const PERF_EVENT_IOC_SET_BPF: u64 = 0x4004_2408;
const PERF_EVENT_IOC_PAUSE_OUTPUT: u64 = 0x4004_2409;

#[inline]
fn validate_perf_hw_cache_config(config: u64) -> bool {
    if (config & !0x00ff_ffff) != 0 {
        return false;
    }
    let cache_id = config & 0xff; // 0..=6: L1D, L1I, LL, DTLB, ITLB, BPU, NODE
    let op_id = (config >> 8) & 0xff; // 0..=2: READ, WRITE, PREFETCH
    let result_id = (config >> 16) & 0xff; // 0..=1: ACCESS, MISS
    cache_id <= 6 && op_id <= 2 && result_id <= 1
}

#[inline]
fn read_tsc_u64() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        crate::time::monotonic_ns()
    }
}

/// Lock-free IRQ-safe backing for `mmap(perf_fd)` (page 0 = `perf_event_mmap_page`,
/// pages `1..=data_pages` = circular sample ring).
pub struct PerfRingBacking {
    pub pages: Arc<crate::fork::SharedAnonPages>,
    page_vas: mm::AdmittedVec<usize>,
    data_pages: usize,
    data_size: u64,
    /// Kernel-private monotonic ring head (mirrored to user-visible mmap page 0
    /// so user writes to `data_head` cannot corrupt kernel ring progression).
    head: AtomicU64,
    writer_busy: AtomicBool,
}

impl PerfRingBacking {
    fn try_new(
        data_pages: usize,
        owner_cgroup: crate::cgroup::CgroupId,
    ) -> Result<Self, SyscallError> {
        if data_pages == 0 || data_pages > PERF_RING_MAX_DATA_PAGES || !data_pages.is_power_of_two()
        {
            return Err(SyscallError::EINVAL);
        }
        let total_pages = 1 + data_pages;
        let pages = crate::fork::SharedAnonPages::try_new(total_pages * 0x1000)
            .map_err(|_| SyscallError::ENOMEM)?;
        pages
            .ensure_all_pages_allocated(owner_cgroup)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut page_vas: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        page_vas
            .try_reserve_exact(total_pages)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..total_pages {
            page_vas.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
        }
        let count = pages
            .snapshot_direct_map_vas(page_vas.as_mut_slice())
            .map_err(|_| SyscallError::ENOMEM)?;
        if count != total_pages {
            return Err(SyscallError::ENOMEM);
        }
        let data_size = (data_pages as u64) * 4096;
        // Initialize Linux `struct perf_event_mmap_page` metadata page (page 0).
        let meta = page_vas.as_slice()[0] as *mut u8;
        unsafe {
            // data_offset (1040) = 4096, data_size (1048) = data_pages * 4096
            // lint-repr-c-copy: allow (explicit little-endian u64 byte array into zeroed mmap page)
            core::ptr::copy_nonoverlapping(
                4096u64.to_ne_bytes().as_ptr(),
                meta.add(PERF_MMAP_OFF_DATA_OFFSET),
                8,
            );
            // lint-repr-c-copy: allow (explicit little-endian u64 byte array into zeroed mmap page)
            core::ptr::copy_nonoverlapping(
                data_size.to_ne_bytes().as_ptr(),
                meta.add(PERF_MMAP_OFF_DATA_SIZE),
                8,
            );
        }
        Ok(Self {
            pages,
            page_vas,
            data_pages,
            data_size,
            head: AtomicU64::new(0),
            writer_busy: AtomicBool::new(false),
        })
    }

    #[inline]
    fn meta_head_atomic(&self) -> &AtomicU64 {
        unsafe { &*((self.page_vas.as_slice()[0] + PERF_MMAP_OFF_DATA_HEAD) as *const AtomicU64) }
    }

    #[inline]
    fn meta_tail_atomic(&self) -> &AtomicU64 {
        unsafe { &*((self.page_vas.as_slice()[0] + PERF_MMAP_OFF_DATA_TAIL) as *const AtomicU64) }
    }

    #[inline]
    fn has_unread_samples(&self) -> bool {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.meta_tail_atomic().load(Ordering::Acquire);
        head != tail
    }

    /// IRQ-safe lock-free write of one `PERF_RECORD_SAMPLE` into the circular ring.
    fn try_write_sample(
        &self,
        sample_type: u64,
        event_id: u64,
        ip: u64,
        pid: u32,
        tid: u32,
        timestamp_ns: u64,
        cpu: u32,
        period: u64,
    ) -> bool {
        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        // Max record: 8B header + 8 fields * 8B = 72 bytes (fits in 96B).
        let mut record = [0u8; 96];
        let mut len = 8usize;
        if (sample_type & PERF_SAMPLE_IDENTIFIER) != 0 {
            record[len..len + 8].copy_from_slice(&event_id.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_IP) != 0 {
            record[len..len + 8].copy_from_slice(&ip.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_TID) != 0 {
            record[len..len + 4].copy_from_slice(&pid.to_ne_bytes());
            record[len + 4..len + 8].copy_from_slice(&tid.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_TIME) != 0 {
            record[len..len + 8].copy_from_slice(&timestamp_ns.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_ID) != 0 {
            record[len..len + 8].copy_from_slice(&event_id.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_STREAM_ID) != 0 {
            record[len..len + 8].copy_from_slice(&event_id.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_CPU) != 0 {
            record[len..len + 4].copy_from_slice(&cpu.to_ne_bytes());
            record[len + 4..len + 8].copy_from_slice(&0u32.to_ne_bytes());
            len += 8;
        }
        if (sample_type & PERF_SAMPLE_PERIOD) != 0 {
            record[len..len + 8].copy_from_slice(&period.to_ne_bytes());
            len += 8;
        }
        let misc = if ip < 0x0000_8000_0000_0000 {
            PERF_RECORD_MISC_USER
        } else {
            PERF_RECORD_MISC_KERNEL
        };
        record[0..4].copy_from_slice(&PERF_RECORD_SAMPLE.to_ne_bytes());
        record[4..6].copy_from_slice(&misc.to_ne_bytes());
        record[6..8].copy_from_slice(&(len as u16).to_ne_bytes());

        let head = self.head.load(Ordering::Relaxed);
        let tail = self.meta_tail_atomic().load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let ok = if used.saturating_add(len as u64) <= self.data_size {
            let mask = (self.data_size - 1) as usize;
            let mut pos = (head as usize) & mask;
            let mut done = 0usize;
            while done < len {
                let pg_idx = 1 + (pos / 4096);
                let pg_off = pos % 4096;
                let chunk = (4096 - pg_off).min(len - done);
                if pg_idx <= self.data_pages {
                    let dst = (self.page_vas.as_slice()[pg_idx] + pg_off) as *mut u8;
                    unsafe {
                        // lint-repr-c-copy: allow (explicitly serialized byte buffer into perf ring page)
                        core::ptr::copy_nonoverlapping(record.as_ptr().add(done), dst, chunk);
                    }
                }
                done += chunk;
                pos = (pos + chunk) & mask;
            }
            let new_head = head.wrapping_add(len as u64);
            self.head.store(new_head, Ordering::Release);
            self.meta_head_atomic().store(new_head, Ordering::Release);
            true
        } else {
            false
        };
        self.writer_busy.store(false, Ordering::Release);
        ok
    }
}

const MAX_ACTIVE_PERF_SAMPLERS: usize = 64;
static ACTIVE_PERF_SAMPLERS_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
/// Strong sampler slots managed strictly from process context under masked local IRQs.
/// IRQ handlers borrow `&*st` while holding `slot.try_lock()`, so an IRQ handler NEVER
/// clones or drops `Arc<PerfEventState>` (eliminating IRQ-context `Drop` deadlocks/reclamation).
static ACTIVE_PERF_SAMPLERS: [spin::Mutex<Option<Arc<PerfEventState>>>; MAX_ACTIVE_PERF_SAMPLERS] =
    [const { spin::Mutex::new(None) }; MAX_ACTIVE_PERF_SAMPLERS];

#[inline]
fn perf_without_irqs<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_os = "none", target_arch = "x86_64"))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
    {
        f()
    }
}

/// Serializes process-context sampler registration so concurrent `mmap` and
/// `PERF_EVENT_IOC_SET_BPF` calls on the same `perf_fd` cannot observe a
/// false-positive `registered == true` under `ENOSPC` (P2-1).
static ACTIVE_PERF_REGISTER_LOCK: spin::Mutex<()> = spin::Mutex::new(());

fn register_active_perf_sampler(state: &Arc<PerfEventState>) -> Result<(), SyscallError> {
    let _reg_guard = ACTIVE_PERF_REGISTER_LOCK.lock();
    if state.registered.load(Ordering::Acquire) {
        return Ok(());
    }
    let cloned = Arc::clone(state);
    let inserted = perf_without_irqs(|| {
        for slot in ACTIVE_PERF_SAMPLERS.iter() {
            let mut g = slot.lock();
            if g.is_none() {
                *g = Some(cloned);
                let _ = ACTIVE_PERF_SAMPLERS_COUNT.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| c.checked_add(1),
                );
                return true;
            }
        }
        false
    });
    if !inserted {
        return Err(SyscallError::ENOSPC);
    }
    state.registered.store(true, Ordering::Release);
    Ok(())
}

fn unregister_active_perf_sampler(id: u64) {
    let mut removed: Option<Arc<PerfEventState>> = None;
    perf_without_irqs(|| {
        for slot in ACTIVE_PERF_SAMPLERS.iter() {
            let mut g = slot.lock();
            if g.as_ref().is_some_and(|s| s.id == id) {
                removed = g.take();
                let _ = ACTIVE_PERF_SAMPLERS_COUNT.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| Some(c.saturating_sub(1)),
                );
                break;
            }
        }
    });
    // Drop strictly outside both the slot lock and `without_interrupts`.
    drop(removed);
}

/// IRQ-safe timer-tick sampling callback called from `arch::interrupts::timer_interrupt_handler`.
/// Borrows sampler state strictly under `slot.try_lock()` (zero `Arc` clone/drop in IRQ).
pub fn perf_on_timer_tick_sample(timestamp_ns: u64, pid: u64, rip: u64, cpu: u32) {
    if ACTIVE_PERF_SAMPLERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let is_user_ip = rip < 0x0000_8000_0000_0000;
    for slot in ACTIVE_PERF_SAMPLERS.iter() {
        let Some(g) = slot.try_lock() else {
            continue;
        };
        let Some(ref st) = *g else {
            continue;
        };
        // Snapshot `(hw_pmu_state, enabled, sample_period)` atomically via
        // `sample_cfg_seq` so concurrent `enable()`/`disable()`/`IOC_PERIOD`
        // transitions can never produce a torn or spurious timer sample.
        let seq1 = st.sample_cfg_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            continue;
        }
        let hw_raw = st.hw_pmu_state.load(Ordering::Acquire);
        let enabled = st.enabled.load(Ordering::Acquire);
        let period = st.sample_period.load(Ordering::Acquire);
        core::sync::atomic::fence(Ordering::Acquire);
        if st.sample_cfg_seq.load(Ordering::Acquire) != seq1 {
            continue;
        }
        if !enabled
            || matches!(
                st.ev_type,
                PERF_TYPE_TRACEPOINT | PERF_TYPE_KPROBE | PERF_TYPE_UPROBE
            )
            || hw_raw == HW_PMU_STATE_TRANSITIONING
            || decode_hw_pmu_state(hw_raw).is_some_and(|(armed_cpu, _)| armed_cpu == cpu)
            || period == 0
        {
            continue;
        }
        if (is_user_ip && st.exclude_user) || (!is_user_ip && st.exclude_kernel) {
            continue;
        }
        if let Some(tpid) = st.target_pid {
            if tpid as u64 != pid {
                continue;
            }
        }
        if st.target_cpu >= 0 && st.target_cpu as u32 != cpu {
            continue;
        }
        let tick_stride = (period / 100_000).clamp(1, 100);
        // lint-fetch-add: allow (per-sampler tick counter, u64 wrap-safe)
        let ticks = st.sample_ticks.fetch_add(1, Ordering::Relaxed) + 1;
        if ticks % tick_stride != 0 {
            continue;
        }
        let mut emit_sample = true;
        if let Some(bpf_guard) = st.attached_bpf.try_lock() {
            if let Some(ref prog) = *bpf_guard {
                let (tid, tgid, cgroup_id, comm) =
                    crate::probes::try_current_task_trace_meta(cpu as usize);
                let eff_tid = if tid != 0 { tid } else { pid };
                let eff_tgid = if tgid != 0 { tgid } else { pid };
                let mut ctx = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
                ctx[0..8].copy_from_slice(&eff_tid.to_ne_bytes());
                ctx[8..16].copy_from_slice(&rip.to_ne_bytes());
                ctx[16..24].copy_from_slice(&period.to_ne_bytes());
                ctx[24..32].copy_from_slice(&u64::from(cpu).to_ne_bytes());
                ctx[32..40].copy_from_slice(&timestamp_ns.to_ne_bytes());
                if prog.execute_trace_ctx(&ctx, cpu, eff_tid, eff_tgid, cgroup_id, comm) == 0 {
                    emit_sample = false;
                }
            }
        }
        if emit_sample && !st.paused_output.load(Ordering::Acquire) {
            if let Some(ring) = st.ring.get() {
                let _ = ring.try_write_sample(
                    st.sample_type,
                    st.id,
                    rip,
                    pid as u32,
                    pid as u32,
                    timestamp_ns,
                    cpu,
                    period,
                );
            }
        }
    }
}

/// IRQ-safe hardware PMU overflow callback called from `arch::interrupts::pmu_overflow_handler`.
/// Borrows sampler state strictly under `slot.try_lock()` (zero `Arc` clone/drop in IRQ).
pub fn perf_on_pmu_overflow_sample(timestamp_ns: u64, pid: u64, rip: u64, cpu: u32) {
    if ACTIVE_PERF_SAMPLERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let is_user_ip = rip < 0x0000_8000_0000_0000;
    for slot in ACTIVE_PERF_SAMPLERS.iter() {
        let Some(g) = slot.try_lock() else {
            continue;
        };
        let Some(ref st) = *g else {
            continue;
        };
        let seq1 = st.sample_cfg_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            continue;
        }
        let enabled = st.enabled.load(Ordering::Acquire);
        let hw_raw = st.hw_pmu_state.load(Ordering::Acquire);
        core::sync::atomic::fence(Ordering::Acquire);
        if st.sample_cfg_seq.load(Ordering::Acquire) != seq1 {
            continue;
        }
        if !enabled || st.ev_type != PERF_TYPE_HARDWARE {
            continue;
        }
        let Some((armed_cpu, period)) = decode_hw_pmu_state(hw_raw) else {
            continue;
        };
        if armed_cpu != cpu {
            continue;
        }
        if (is_user_ip && st.exclude_user) || (!is_user_ip && st.exclude_kernel) {
            continue;
        }
        if let Some(tpid) = st.target_pid {
            if tpid as u64 != pid {
                continue;
            }
        }
        if st.target_cpu >= 0 && st.target_cpu as u32 != cpu {
            continue;
        }
        let period = period.max(1);
        let mut emit_sample = true;
        if let Some(bpf_guard) = st.attached_bpf.try_lock() {
            if let Some(ref prog) = *bpf_guard {
                let (tid, tgid, cgroup_id, comm) =
                    crate::probes::try_current_task_trace_meta(cpu as usize);
                let eff_tid = if tid != 0 { tid } else { pid };
                let eff_tgid = if tgid != 0 { tgid } else { pid };
                let mut ctx = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
                ctx[0..8].copy_from_slice(&eff_tid.to_ne_bytes());
                ctx[8..16].copy_from_slice(&rip.to_ne_bytes());
                ctx[16..24].copy_from_slice(&period.to_ne_bytes());
                ctx[24..32].copy_from_slice(&u64::from(cpu).to_ne_bytes());
                ctx[32..40].copy_from_slice(&timestamp_ns.to_ne_bytes());
                if prog.execute_trace_ctx(&ctx, cpu, eff_tid, eff_tgid, cgroup_id, comm) == 0 {
                    emit_sample = false;
                }
            }
        }
        if emit_sample && !st.paused_output.load(Ordering::Acquire) {
            if let Some(ring) = st.ring.get() {
                let _ = ring.try_write_sample(
                    st.sample_type,
                    st.id,
                    rip,
                    pid as u32,
                    pid as u32,
                    timestamp_ns,
                    cpu,
                    period,
                );
            }
        }
    }
}

/// Lock-free `PERF_TYPE_TRACEPOINT` notification hook registered with `trace::ring`.
/// Borrows sampler state strictly under `slot.try_lock()` (zero `Arc` clone/drop in IRQ).
fn perf_on_tracepoint_hit(trace_id: u32, timestamp_ns: u64, cpu: u32) {
    if ACTIVE_PERF_SAMPLERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let pid = current_pid().unwrap_or(0) as u64;
    for slot in ACTIVE_PERF_SAMPLERS.iter() {
        let Some(g) = slot.try_lock() else {
            continue;
        };
        let Some(ref st) = *g else {
            continue;
        };
        if !st.enabled.load(Ordering::Acquire)
            || st.ev_type != PERF_TYPE_TRACEPOINT
            || st.config != trace_id as u64
        {
            continue;
        }
        if let Some(tpid) = st.target_pid {
            if tpid as u64 != pid {
                continue;
            }
        }
        if st.target_cpu >= 0 && st.target_cpu as u32 != cpu {
            continue;
        }
        // lint-fetch-add: allow (monotonic tracepoint hit counter)
        st.tp_hits.fetch_add(1, Ordering::Relaxed);
        let mut emit_sample = true;
        if let Some(bpf_guard) = st.attached_bpf.try_lock() {
            if let Some(ref prog) = *bpf_guard {
                let (tid, tgid, cgroup_id, comm) =
                    crate::probes::try_current_task_trace_meta(cpu as usize);
                let eff_tid = if tid != 0 { tid } else { pid };
                let eff_tgid = if tgid != 0 { tgid } else { pid };
                let mut ctx = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
                ctx[0..8].copy_from_slice(&eff_tid.to_ne_bytes());
                ctx[8..16].copy_from_slice(&u64::from(trace_id).to_ne_bytes());
                ctx[16..24].copy_from_slice(&timestamp_ns.to_ne_bytes());
                ctx[24..32].copy_from_slice(&u64::from(cpu).to_ne_bytes());
                if prog.execute_trace_ctx(&ctx, cpu, eff_tid, eff_tgid, cgroup_id, comm) == 0 {
                    emit_sample = false;
                }
            }
        }
        if emit_sample && !st.paused_output.load(Ordering::Acquire) {
            if let Some(ring) = st.ring.get() {
                let period = st.sample_period.load(Ordering::Acquire).max(1);
                let _ = ring.try_write_sample(
                    st.sample_type,
                    st.id,
                    0,
                    pid as u32,
                    pid as u32,
                    timestamp_ns,
                    cpu,
                    period,
                );
            }
        }
    }
}

/// IST-safe `int3` kprobe/uprobe dispatch callback invoked from `crate::probes`
/// on `#BP` hits. Executes any attached `BPF_PROG_TYPE_KPROBE` program (under
/// `enter_bpf_prog_guard` + `try_lock()`) and writes a perf ring sample unless
/// suppressed by a `0` eBPF return value or paused output.
pub(crate) fn dispatch_probe_bpf_and_perf(
    is_uprobe: bool,
    slot_id: u64,
    perf_event_id: u64,
    addr: u64,
    tid: u64,
    tgid: u64,
    cgroup_id: u64,
    comm: [u8; 16],
    cpu: u32,
    regs: &crate::probes::ProbePtRegs,
) {
    if ACTIVE_PERF_SAMPLERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let expected_type = if is_uprobe {
        PERF_TYPE_UPROBE
    } else {
        PERF_TYPE_KPROBE
    };
    let timestamp_ns = crate::time::monotonic_ns();
    let bpf_ctx = regs.to_bpf_ctx();
    for slot in ACTIVE_PERF_SAMPLERS.iter() {
        let Some(g) = slot.try_lock() else {
            continue;
        };
        let Some(ref st) = *g else {
            continue;
        };
        if !st.enabled.load(Ordering::Acquire) || st.ev_type != expected_type {
            continue;
        }
        let st_probe_slot = st.probe_slot_id.load(Ordering::Acquire);
        if (perf_event_id != 0 && st.id != perf_event_id)
            || (perf_event_id == 0 && st_probe_slot != slot_id)
        {
            continue;
        }
        if let Some(tpid) = st.target_pid {
            if tpid as u64 != tid && tpid as u64 != tgid {
                continue;
            }
        }
        if st.target_cpu >= 0 && st.target_cpu as u32 != cpu {
            continue;
        }
        // lint-fetch-add: allow (monotonic probe hit counter)
        st.tp_hits.fetch_add(1, Ordering::Relaxed);
        let mut emit_sample = true;
        if let Some(bpf_guard) = st.attached_bpf.try_lock() {
            if let Some(ref prog) = *bpf_guard {
                if prog.execute_trace_ctx(&bpf_ctx, cpu, tid, tgid, cgroup_id, comm) == 0 {
                    emit_sample = false;
                }
            }
        }
        if emit_sample && !st.paused_output.load(Ordering::Acquire) {
            if let Some(ring) = st.ring.get() {
                let period = st.sample_period.load(Ordering::Acquire).max(1);
                let _ = ring.try_write_sample(
                    st.sample_type,
                    st.id,
                    addr,
                    tgid as u32,
                    tid as u32,
                    timestamp_ns,
                    cpu,
                    period,
                );
            }
        }
    }
}

/// Bounds mirroring `arch::pmu::{PMC0_MIN_PERIOD, PMC0_MAX_PERIOD}` so the
/// hardware sampling period published in `hw_pmu_state` matches the value
/// programmed into `IA32_PMC0`.
const HW_PMU_MIN_PERIOD: u64 = 10_000;
const HW_PMU_MAX_PERIOD: u64 = 0x7FFF_FFFF;
/// Sentinel stored in `hw_pmu_state` while `PERF_EVENT_IOC_PERIOD` disarms and
/// re-arms PMC0 so neither timer IRQs nor overflow IRQs emit a torn sample.
const HW_PMU_STATE_TRANSITIONING: u64 = u64::MAX;

#[inline]
fn encode_hw_pmu_state(cpu: usize, period: u64) -> u64 {
    let clamped = period.clamp(HW_PMU_MIN_PERIOD, HW_PMU_MAX_PERIOD);
    (((cpu as u64) + 1) << 32) | (clamped & 0xFFFF_FFFF)
}

#[inline]
fn decode_hw_pmu_state(raw: u64) -> Option<(u32, u64)> {
    if raw == 0 || raw == HW_PMU_STATE_TRANSITIONING {
        return None;
    }
    let cpu = ((raw >> 32) - 1) as u32;
    let period = raw & 0xFFFF_FFFF;
    Some((cpu, period))
}

pub struct PerfEventState {
    pub id: u64,
    pub ev_type: u32,
    pub config: u64,
    pub target_pid: Option<ProcessId>,
    pub target_cpu: i32,
    pub read_format: u64,
    pub exclude_user: bool,
    pub exclude_kernel: bool,
    pub sample_period: AtomicU64,
    pub sample_type: u64,
    pub sample_ticks: AtomicU64,
    pub enabled: AtomicBool,
    pub registered: AtomicBool,
    /// Packed hardware PMU arm state (`0` = disarmed; otherwise
    /// `((cpu + 1) << 32) | clamped_period`), read atomically in hard-IRQ context.
    pub hw_pmu_state: AtomicU64,
    /// Process-context lock serializing counter accounting (`enable`, `disable`,
    /// `reset`, `current_value`) with state transitions. Strictly ordered above
    /// `Process` locks (for `sample_task_clock_ns`) and `pmu_ctl_lock`, and never
    /// acquired from `Drop` or hard-IRQ context.
    pub acct_lock: spin::Mutex<()>,
    /// Leaf process-context lock serializing PMU arm/disarm, enable/disable, and
    /// `IOC_PERIOD` transitions (never acquired from hard-IRQ context, and never
    /// nested above a `Process` lock).
    pub pmu_ctl_lock: spin::Mutex<()>,
    /// Even/odd seqlock sequence bumped around `(enabled, sample_period, hw_pmu_state)`
    /// mutations under `pmu_ctl_lock` so IRQ readers observe a consistent tuple.
    pub sample_cfg_seq: AtomicU64,
    pub base_ns: AtomicU64,
    pub accumulated_ns: AtomicU64,
    pub base_task_ns: AtomicU64,
    pub accumulated_task_ns: AtomicU64,
    pub base_raw_counter: AtomicU64,
    pub accumulated_raw_counter: AtomicU64,
    pub tp_hits: AtomicU64,
    /// Armed `int3` kprobe/uprobe slot ID (`0` when not backed by a dynamic `int3` probe).
    pub probe_slot_id: AtomicU64,
    pub ring: spin::Once<PerfRingBacking>,
    pub attached_bpf: spin::Mutex<Option<Arc<BpfProgState>>>,
    pub is_group_leader: bool,
    pub group_leader: Option<alloc::sync::Weak<PerfEventState>>,
    pub paused_output: AtomicBool,
    pub group_members: spin::Mutex<mm::AdmittedVec<alloc::sync::Weak<PerfEventState>>>,
}

/// Process-context owner of a `perf_event` FD: when the final user FD closes,
/// unregisters the strong sampler slot and disarms any hardware PMU counter strictly
/// outside IRQ context so `PerfEventState::drop` can never execute inside a hard IRQ.
pub struct PerfEventFdOwner {
    pub state: Arc<PerfEventState>,
}

impl Drop for PerfEventFdOwner {
    fn drop(&mut self) {
        if self.state.registered.swap(false, Ordering::AcqRel) {
            unregister_active_perf_sampler(self.state.id);
        }
        {
            let _ctl = self.state.pmu_ctl_lock.lock();
            self.state.with_cfg_seq_locked(|| {
                self.state.disarm_hw_pmu_locked();
            });
        }
        let probe_slot = self.state.probe_slot_id.swap(0, Ordering::AcqRel);
        if probe_slot != 0 {
            match self.state.ev_type {
                PERF_TYPE_KPROBE => {
                    let _ = crate::probes::remove_int3_kprobe(probe_slot);
                }
                PERF_TYPE_UPROBE => {
                    let _ = crate::probes::remove_int3_uprobe(probe_slot);
                }
                _ => {}
            }
        }
        if self.state.ev_type == PERF_TYPE_TRACEPOINT {
            if let Ok(tp_id) = u32::try_from(self.state.config) {
                if let Some(tp) = trace::lookup_tracepoint(trace::TraceId::new(tp_id)) {
                    tp.release_perf_subscriber();
                }
            }
        }
    }
}

impl PerfEventState {
    fn sample_task_clock_ns(&self) -> u64 {
        let Some(tpid) = self.target_pid else {
            return crate::time::monotonic_ns();
        };
        crate::process::with_process_ref(tpid, |p| p.lock().cpu_time.saturating_mul(1_000_000))
            .unwrap_or(0)
    }

    fn sample_raw_counter(&self) -> u64 {
        match self.ev_type {
            PERF_TYPE_HARDWARE => {
                let tsc = read_tsc_u64();
                match self.config {
                    PERF_COUNT_HW_CPU_CYCLES | PERF_COUNT_HW_REF_CPU_CYCLES => tsc,
                    PERF_COUNT_HW_INSTRUCTIONS => tsc / 2,
                    PERF_COUNT_HW_BUS_CYCLES => tsc / 4,
                    PERF_COUNT_HW_BRANCH_INSTRUCTIONS => tsc / 8,
                    PERF_COUNT_HW_CACHE_REFERENCES => tsc / 16,
                    PERF_COUNT_HW_BRANCH_MISSES => tsc / 128,
                    PERF_COUNT_HW_CACHE_MISSES => tsc / 256,
                    _ => tsc,
                }
            }
            PERF_TYPE_HW_CACHE => {
                let tsc = read_tsc_u64();
                let is_miss = ((self.config >> 16) & 0xff) == 1;
                if is_miss {
                    tsc / 256
                } else {
                    tsc / 16
                }
            }
            PERF_TYPE_SOFTWARE => match self.config {
                PERF_COUNT_SW_PAGE_FAULTS | PERF_COUNT_SW_PAGE_FAULTS_MIN => {
                    trace::counters::get_counter_total(trace::counters::TraceCounter::PageFaults)
                }
                PERF_COUNT_SW_CONTEXT_SWITCHES => trace::counters::get_counter_total(
                    trace::counters::TraceCounter::ContextSwitches,
                ),
                PERF_COUNT_SW_CPU_MIGRATIONS => {
                    if self.target_cpu >= 0 {
                        crate::process::cpu_task_migrations(self.target_cpu as usize)
                    } else {
                        crate::process::total_task_migrations()
                    }
                }
                PERF_COUNT_SW_PAGE_FAULTS_MAJ => 0,
                _ => 0,
            },
            PERF_TYPE_TRACEPOINT | PERF_TYPE_KPROBE | PERF_TYPE_UPROBE => {
                self.tp_hits.load(Ordering::Acquire)
            }
            _ => 0,
        }
    }

    fn current_value(&self) -> (u64, u64) {
        let _acct = self.acct_lock.lock();
        let now = crate::time::monotonic_ns();
        let enabled_ns = if self.enabled.load(Ordering::Acquire) {
            self.accumulated_ns
                .load(Ordering::Acquire)
                .saturating_add(now.saturating_sub(self.base_ns.load(Ordering::Acquire)))
        } else {
            self.accumulated_ns.load(Ordering::Acquire)
        };
        let value = match self.ev_type {
            PERF_TYPE_SOFTWARE => match self.config {
                PERF_COUNT_SW_CPU_CLOCK => enabled_ns,
                PERF_COUNT_SW_TASK_CLOCK => {
                    if self.enabled.load(Ordering::Acquire) {
                        let cur = self.sample_task_clock_ns();
                        self.accumulated_task_ns
                            .load(Ordering::Acquire)
                            .saturating_add(
                                cur.saturating_sub(self.base_task_ns.load(Ordering::Acquire)),
                            )
                    } else {
                        self.accumulated_task_ns.load(Ordering::Acquire)
                    }
                }
                PERF_COUNT_SW_DUMMY => 0,
                _ => {
                    if self.enabled.load(Ordering::Acquire) {
                        let cur = self.sample_raw_counter();
                        self.accumulated_raw_counter
                            .load(Ordering::Acquire)
                            .saturating_add(
                                cur.saturating_sub(self.base_raw_counter.load(Ordering::Acquire)),
                            )
                    } else {
                        self.accumulated_raw_counter.load(Ordering::Acquire)
                    }
                }
            },
            PERF_TYPE_HARDWARE | PERF_TYPE_HW_CACHE => {
                if self.enabled.load(Ordering::Acquire) {
                    let cur = self.sample_raw_counter();
                    self.accumulated_raw_counter
                        .load(Ordering::Acquire)
                        .saturating_add(
                            cur.saturating_sub(self.base_raw_counter.load(Ordering::Acquire)),
                        )
                } else {
                    self.accumulated_raw_counter.load(Ordering::Acquire)
                }
            }
            PERF_TYPE_TRACEPOINT | PERF_TYPE_KPROBE | PERF_TYPE_UPROBE => {
                self.tp_hits.load(Ordering::Acquire)
            }
            _ => 0,
        };
        (value, enabled_ns)
    }

    #[inline]
    fn with_cfg_seq_locked<R>(&self, f: impl FnOnce() -> R) -> R {
        // lint-fetch-add: allow (wrapping seqlock sequence counter)
        self.sample_cfg_seq.fetch_add(1, Ordering::AcqRel);
        let res = f();
        // lint-fetch-add: allow (wrapping seqlock sequence counter)
        self.sample_cfg_seq.fetch_add(1, Ordering::AcqRel);
        res
    }

    fn disarm_hw_pmu_locked(&self) {
        let prev = self.hw_pmu_state.swap(0, Ordering::AcqRel);
        if let Some((armed_cpu, _)) = decode_hw_pmu_state(prev) {
            if let Some(cb) = PMU_HW_CALLBACKS.get() {
                (cb.disarm)(armed_cpu as usize);
            }
        }
    }

    fn arm_hw_pmu_if_needed_locked(&self) {
        let cur = self.hw_pmu_state.load(Ordering::Acquire);
        if self.ev_type != PERF_TYPE_HARDWARE
            || !self.registered.load(Ordering::Acquire)
            || !self.enabled.load(Ordering::Acquire)
            || decode_hw_pmu_state(cur).is_some()
        {
            if cur == HW_PMU_STATE_TRANSITIONING {
                self.hw_pmu_state.store(0, Ordering::Release);
            }
            return;
        }
        if self.target_cpu >= 0 && self.target_cpu as usize != cpu_local::current_cpu_id() {
            if cur == HW_PMU_STATE_TRANSITIONING {
                self.hw_pmu_state.store(0, Ordering::Release);
            }
            return;
        }
        let period = self.sample_period.load(Ordering::Acquire);
        if period == 0 {
            if cur == HW_PMU_STATE_TRANSITIONING {
                self.hw_pmu_state.store(0, Ordering::Release);
            }
            return;
        }
        let armed_cpu = PMU_HW_CALLBACKS
            .get()
            .and_then(|cb| (cb.arm)(self.config, period, self.exclude_user, self.exclude_kernel));
        if let Some(cpu) = armed_cpu {
            if self.target_cpu >= 0 && self.target_cpu != cpu as i32 {
                if let Some(cb) = PMU_HW_CALLBACKS.get() {
                    (cb.disarm)(cpu);
                }
                if cur == HW_PMU_STATE_TRANSITIONING {
                    self.hw_pmu_state.store(0, Ordering::Release);
                }
                return;
            }
            self.hw_pmu_state
                .store(encode_hw_pmu_state(cpu, period), Ordering::Release);
        } else if cur == HW_PMU_STATE_TRANSITIONING {
            self.hw_pmu_state.store(0, Ordering::Release);
        }
    }

    fn enable(&self) {
        let _acct = self.acct_lock.lock();
        if !self.enabled.load(Ordering::Acquire) {
            // Sample process-backed clocks BEFORE acquiring the leaf `pmu_ctl_lock`
            // so `pmu_ctl_lock` never nests above a target `Process` lock, while
            // holding `acct_lock` so concurrent enable/disable/reset/read cannot race.
            let now_ns = crate::time::monotonic_ns();
            let task_ns = self.sample_task_clock_ns();
            let raw_ctr = self.sample_raw_counter();
            self.base_ns.store(now_ns, Ordering::Release);
            self.base_task_ns.store(task_ns, Ordering::Release);
            self.base_raw_counter.store(raw_ctr, Ordering::Release);
            let _ctl = self.pmu_ctl_lock.lock();
            self.with_cfg_seq_locked(|| {
                self.enabled.store(true, Ordering::Release);
                if self.ev_type == PERF_TYPE_HARDWARE {
                    self.arm_hw_pmu_if_needed_locked();
                }
            });
        } else if self.ev_type == PERF_TYPE_HARDWARE {
            let _ctl = self.pmu_ctl_lock.lock();
            self.with_cfg_seq_locked(|| {
                self.arm_hw_pmu_if_needed_locked();
            });
        }
    }

    fn disable(&self) {
        let _acct = self.acct_lock.lock();
        let was_enabled = {
            let _ctl = self.pmu_ctl_lock.lock();
            self.with_cfg_seq_locked(|| {
                let prev = self.enabled.swap(false, Ordering::AcqRel);
                if self.ev_type == PERF_TYPE_HARDWARE {
                    self.disarm_hw_pmu_locked();
                }
                prev
            })
        };
        if was_enabled {
            let delta =
                crate::time::monotonic_ns().saturating_sub(self.base_ns.load(Ordering::Acquire));
            self.accumulated_ns.fetch_add(delta, Ordering::AcqRel);
            let tdelta = self
                .sample_task_clock_ns()
                .saturating_sub(self.base_task_ns.load(Ordering::Acquire));
            self.accumulated_task_ns.fetch_add(tdelta, Ordering::AcqRel);
            let rdelta = self
                .sample_raw_counter()
                .saturating_sub(self.base_raw_counter.load(Ordering::Acquire));
            self.accumulated_raw_counter
                .fetch_add(rdelta, Ordering::AcqRel);
        }
    }

    fn resolve_group_leader(&self) -> Option<Arc<PerfEventState>> {
        if self.is_group_leader {
            None
        } else {
            self.group_leader
                .as_ref()
                .and_then(alloc::sync::Weak::upgrade)
        }
    }

    fn live_group_members(&self) -> ([Option<Arc<PerfEventState>>; MAX_PERF_GROUP_MEMBERS], usize) {
        let mut out: [Option<Arc<PerfEventState>>; MAX_PERF_GROUP_MEMBERS] =
            core::array::from_fn(|_| None);
        if !self.is_group_leader {
            return (out, 0);
        }
        let mut count = 0usize;
        let mut pruned: [Option<alloc::sync::Weak<PerfEventState>>; MAX_PERF_GROUP_MEMBERS] =
            core::array::from_fn(|_| None);
        let mut pruned_cnt = 0usize;
        let retired_cap = {
            let mut guard = self.group_members.lock();
            let mut idx = 0usize;
            while idx < guard.len() {
                if let Some(member) = guard.as_slice()[idx].upgrade() {
                    if count < MAX_PERF_GROUP_MEMBERS {
                        out[count] = Some(member);
                        count += 1;
                    }
                    idx += 1;
                } else if let Some(dead) = guard.remove_retaining_capacity(idx) {
                    if pruned_cnt < pruned.len() {
                        pruned[pruned_cnt] = Some(dead);
                        pruned_cnt += 1;
                    }
                }
            }
            guard.take_empty_capacity()
        };
        drop(pruned);
        drop(retired_cap);
        (out, count)
    }

    fn apply_group_op(&self, op: impl Fn(&PerfEventState)) {
        if !self.is_group_leader {
            if let Some(leader) = self.resolve_group_leader() {
                leader.apply_group_op(op);
                return;
            }
            op(self);
            return;
        }
        op(self);
        let (members, count) = self.live_group_members();
        for member in members.iter().take(count).flatten() {
            op(member);
        }
    }

    fn add_group_member(&self, member: &Arc<PerfEventState>) -> Result<(), SyscallError> {
        if !self.is_group_leader {
            return Err(SyscallError::EINVAL);
        }
        let weak = Arc::downgrade(member);
        let mut prepared: Option<
            mm::PreparedAdmittedVecCapacity<alloc::sync::Weak<PerfEventState>>,
        > = None;
        loop {
            let mut pruned: [Option<alloc::sync::Weak<PerfEventState>>; MAX_PERF_GROUP_MEMBERS] =
                core::array::from_fn(|_| None);
            let mut pruned_cnt = 0usize;
            let (need_cap, retired_cap, res) = {
                let mut guard = self.group_members.lock();
                let mut idx = 0usize;
                while idx < guard.len() {
                    if guard.as_slice()[idx].strong_count() == 0 {
                        if let Some(dead) = guard.remove_retaining_capacity(idx) {
                            if pruned_cnt < pruned.len() {
                                pruned[pruned_cnt] = Some(dead);
                                pruned_cnt += 1;
                            }
                        }
                    } else {
                        idx += 1;
                    }
                }
                if guard.len() >= MAX_PERF_GROUP_MEMBERS {
                    (
                        0usize,
                        guard.take_empty_capacity(),
                        Some(Err(SyscallError::ENOSPC)),
                    )
                } else {
                    let required = guard.len() + 1;
                    if guard.capacity() < required {
                        if prepared.as_ref().is_some_and(|p| p.capacity() >= required) {
                            let prep = prepared.take().unwrap();
                            match guard.install_prepared_deferred(prep) {
                                Ok(old) => {
                                    let _ = guard.push_reserved(weak);
                                    return {
                                        drop(guard);
                                        drop(pruned);
                                        drop(old);
                                        Ok(())
                                    };
                                }
                                Err(_) => (0, None, Some(Err(SyscallError::ENOMEM))),
                            }
                        } else {
                            (required, None, None)
                        }
                    } else {
                        let _ = guard.push_reserved(weak);
                        return {
                            drop(guard);
                            drop(pruned);
                            drop(prepared);
                            Ok(())
                        };
                    }
                }
            };
            drop(pruned);
            drop(retired_cap);
            if let Some(done) = res {
                drop(prepared);
                return done;
            }
            // Drop any too-small prepared buffer strictly outside `group_members.lock()`.
            drop(prepared.take());
            let target = need_cap.next_power_of_two().min(MAX_PERF_GROUP_MEMBERS);
            prepared = Some(
                mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                    .map_err(|_| SyscallError::ENOMEM)?,
            );
        }
    }

    fn reset(&self) {
        let _acct = self.acct_lock.lock();
        self.accumulated_ns.store(0, Ordering::Release);
        self.base_ns
            .store(crate::time::monotonic_ns(), Ordering::Release);
        self.accumulated_task_ns.store(0, Ordering::Release);
        self.base_task_ns
            .store(self.sample_task_clock_ns(), Ordering::Release);
        self.accumulated_raw_counter.store(0, Ordering::Release);
        self.base_raw_counter
            .store(self.sample_raw_counter(), Ordering::Release);
        self.tp_hits.store(0, Ordering::Release);
    }
}

/// Extract `(Arc<PerfEventFdOwner>, owner_cgroup)` under `Process` lock so ring allocation
/// and sampler registration run strictly outside Level-5 PCB locks while keeping `PerfEventFdOwner`
/// alive (preventing a concurrent `close(perf_fd)` from running `Drop` before registration/arming).
pub(super) fn extract_perf_event_for_mmap(
    proc: &crate::process::Process,
    fd: i32,
) -> Option<(Arc<PerfEventFdOwner>, crate::cgroup::CgroupId)> {
    let fd_obj = proc.get_fd(fd)?;
    let perf = fd_obj.as_any().downcast_ref::<PerfEventFile>()?;
    Some((Arc::clone(&perf.owner), proc.cgroup_id))
}

/// Arm hardware PMU overflow sampling on a `PERF_TYPE_HARDWARE` event if a
/// positive sample period is configured, the event is enabled, and no CPU
/// counter is armed yet.
fn arm_hw_pmu_if_needed(state: &Arc<PerfEventState>) {
    if state.ev_type != PERF_TYPE_HARDWARE {
        return;
    }
    let _ctl = state.pmu_ctl_lock.lock();
    state.with_cfg_seq_locked(|| {
        state.arm_hw_pmu_if_needed_locked();
    });
}

/// Initialize (or re-attach to) a `perf_event` shared mmap ring strictly outside `Process` lock.
pub(super) fn init_perf_event_mmap_backing(
    owner: &Arc<PerfEventFdOwner>,
    owner_cgroup: crate::cgroup::CgroupId,
    offset: u64,
    length_aligned: usize,
    is_shared: bool,
    prot: i32,
) -> Result<Arc<crate::fork::SharedAnonPages>, SyscallError> {
    let state = &owner.state;
    if !is_shared || offset != 0 || (prot & PROT_EXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let total_pages = length_aligned / 0x1000;
    if total_pages < 2 {
        return Err(SyscallError::EINVAL);
    }
    let data_pages = total_pages - 1;
    if data_pages > PERF_RING_MAX_DATA_PAGES || !data_pages.is_power_of_two() {
        return Err(SyscallError::EINVAL);
    }
    let backing = state
        .ring
        .try_call_once(|| PerfRingBacking::try_new(data_pages, owner_cgroup))?;
    // Re-check `data_pages` AFTER `try_call_once` so concurrent first-mmap callers with
    // mismatched lengths never attach an undersized `SharedAnonPages` to a larger VMA.
    if backing.data_pages != data_pages {
        return Err(SyscallError::EINVAL);
    }
    register_active_perf_sampler(state)?;
    arm_hw_pmu_if_needed(state);
    Ok(Arc::clone(&backing.pages))
}

pub struct PerfEventFile {
    pub owner: Arc<PerfEventFdOwner>,
}

impl crate::process::FileOps for PerfEventFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            owner: Arc::clone(&self.owner),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "perf_event"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.owner.state.id, 0o100600))
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        let ready = if self
            .owner
            .state
            .ring
            .get()
            .is_some_and(PerfRingBacking::has_unread_samples)
        {
            (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16
        } else {
            0
        };
        Some(ready & events)
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let weak = alloc::sync::Weak::from_raw(ptr as *const PerfEventState);
            let status = if let Some(state) = weak.upgrade() {
                crate::poll::PollStatus {
                    readable: state
                        .ring
                        .get()
                        .is_some_and(PerfRingBacking::has_unread_samples),
                    writable: false,
                    hup: false,
                    err: false,
                    rdhup: false,
                }
            } else {
                crate::poll::PollStatus {
                    readable: false,
                    writable: false,
                    hup: true,
                    err: false,
                    rdhup: false,
                }
            };
            let _ = alloc::sync::Weak::into_raw(weak);
            status
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let weak = alloc::sync::Weak::from_raw(ptr as *const PerfEventState);
            let cloned = weak.clone();
            let _ = alloc::sync::Weak::into_raw(weak);
            alloc::sync::Weak::into_raw(cloned) as *const ()
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Weak::from_raw(ptr as *const PerfEventState));
        }
        let raw = alloc::sync::Weak::into_raw(Arc::downgrade(&self.owner.state)) as *const ();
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
            wait_key: None,
        }
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            let st = &*(ptr as *const PerfEventState);
            if (st.read_format & PERF_FORMAT_GROUP) != 0 {
                let leader_arc = st.resolve_group_leader();
                let leader: &PerfEventState = leader_arc.as_deref().unwrap_or(st);
                let (val, elapsed) = leader.current_value();
                let (members, member_cnt) = leader.live_group_members();
                // Linux `PERF_FORMAT_GROUP`: nr, [time_enabled], [time_running],
                // followed by (value, [id]) for the leader and every live member.
                let mut out = [0u8; (3 + (1 + MAX_PERF_GROUP_MEMBERS) * 2) * 8];
                let mut off = 0usize;
                let mut push_u64 = |v: u64| {
                    out[off..off + 8].copy_from_slice(&v.to_ne_bytes());
                    off += 8;
                };
                push_u64((1 + member_cnt) as u64);
                if (st.read_format & PERF_FORMAT_TOTAL_TIME_ENABLED) != 0 {
                    push_u64(elapsed);
                }
                if (st.read_format & PERF_FORMAT_TOTAL_TIME_RUNNING) != 0 {
                    push_u64(elapsed);
                }
                push_u64(val);
                if (st.read_format & PERF_FORMAT_ID) != 0 {
                    push_u64(leader.id);
                }
                for member in members.iter().take(member_cnt).flatten() {
                    let (mval, _) = member.current_value();
                    push_u64(mval);
                    if (st.read_format & PERF_FORMAT_ID) != 0 {
                        push_u64(member.id);
                    }
                }
                if buf.len() < off {
                    return Err(SyscallError::ENOSPC);
                }
                commit(&out[..off])?;
                return Ok(off);
            }
            let (val, elapsed) = st.current_value();
            let mut out = [0u8; 32];
            let mut off = 0usize;
            out[off..off + 8].copy_from_slice(&val.to_ne_bytes());
            off += 8;
            if (st.read_format & PERF_FORMAT_TOTAL_TIME_ENABLED) != 0 {
                out[off..off + 8].copy_from_slice(&elapsed.to_ne_bytes());
                off += 8;
            }
            if (st.read_format & PERF_FORMAT_TOTAL_TIME_RUNNING) != 0 {
                out[off..off + 8].copy_from_slice(&elapsed.to_ne_bytes());
                off += 8;
            }
            if (st.read_format & PERF_FORMAT_ID) != 0 {
                out[off..off + 8].copy_from_slice(&st.id.to_ne_bytes());
                off += 8;
            }
            if buf.len() < off {
                return Err(SyscallError::ENOSPC);
            }
            commit(&out[..off])?;
            Ok(off)
        }
        unsafe fn write_fn(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn try_read_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &mut [core::mem::MaybeUninit<u8>],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Option<Result<usize, SyscallError>> {
            None
        }
        unsafe fn try_write_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn drop_owner(ptr: *const (), _is_write: bool) {
            drop(Arc::from_raw(ptr as *const PerfEventState));
        }
        let raw = Arc::into_raw(Arc::clone(&self.owner.state)) as *const ();
        Some(unsafe {
            crate::poll::OwnedDirectRw::from_raw_owned(
                raw,
                false,
                read_commit,
                write_fn,
                try_read_nb,
                try_write_nb,
                drop_owner,
            )
        })
    }
}

fn copy_perf_user_str(
    ptr: *const u8,
    max_len: usize,
) -> Result<alloc::string::String, SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut buf = [0u8; 129];
    let cap = max_len.min(128) + 1;
    let len = crate::usercopy::copy_user_cstring_into(ptr, &mut buf[..cap])
        .map_err(|_| SyscallError::EFAULT)?
        .ok_or(SyscallError::EINVAL)?;
    let s = core::str::from_utf8(&buf[..len]).map_err(|_| SyscallError::EINVAL)?;
    let mut owned = alloc::string::String::new();
    owned.try_reserve(len).map_err(|_| SyscallError::ENOMEM)?;
    owned.push_str(s);
    Ok(owned)
}

/// perf_event_open(298) - open a software performance monitoring counter FD.
pub(super) fn sys_perf_event_open(
    attr_ptr: *const u8,
    pid: i32,
    cpu: i32,
    group_fd: i32,
    flags: u64,
) -> SyscallResult {
    if (flags & !PERF_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if pid < -1 || cpu < -1 || (pid == -1 && cpu == -1) {
        return Err(SyscallError::EINVAL);
    }
    if cpu >= cpu_local::max_cpus() as i32 {
        return Err(SyscallError::EINVAL);
    }
    if attr_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // First 48 bytes of `struct perf_event_attr`:
    //   0: type (u32), 4: size (u32), 8: config (u64), 16: sample_period (u64),
    //   24: sample_type (u64), 32: read_format (u64), 40: bitfield_flags (u64)
    let mut hdr = [0u8; 48];
    copy_from_user(&mut hdr, attr_ptr)?;
    let ev_type = u32::from_ne_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let attr_size = u32::from_ne_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if attr_size != 0 && (attr_size < 64 || attr_size > 4096) {
        return Err(SyscallError::EINVAL);
    }
    let config = u64::from_ne_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    let sample_period = u64::from_ne_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let sample_type = u64::from_ne_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let read_format = u64::from_ne_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    if (read_format & !PERF_VALID_READ_FORMAT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let bitfield = u64::from_ne_bytes([
        hdr[40], hdr[41], hdr[42], hdr[43], hdr[44], hdr[45], hdr[46], hdr[47],
    ]);
    let disabled = (bitfield & 1) != 0;
    let exclude_user = (bitfield & (1 << 4)) != 0;
    let exclude_kernel = (bitfield & (1 << 5)) != 0;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let needs_perfmon = pid == -1
        || (pid > 0 && pid as usize != caller_pid)
        || matches!(
            ev_type,
            PERF_TYPE_HARDWARE
                | PERF_TYPE_HW_CACHE
                | PERF_TYPE_TRACEPOINT
                | PERF_TYPE_KPROBE
                | PERF_TYPE_UPROBE
        )
        || (ev_type == PERF_TYPE_SOFTWARE
            && !matches!(
                config,
                PERF_COUNT_SW_CPU_CLOCK | PERF_COUNT_SW_TASK_CLOCK | PERF_COUNT_SW_DUMMY
            ))
        || !exclude_kernel;
    if needs_perfmon && !current_has_root_cap(CAP_PERFMON)? && !current_has_root_cap(CAP_SYS_ADMIN)?
    {
        return Err(SyscallError::EACCES);
    }

    let no_group = (flags & PERF_FLAG_FD_NO_GROUP) != 0;
    let group_leader = if group_fd >= 0 {
        let leader = crate::process::with_process_ref(caller_pid, |process| {
            let proc = process.lock();
            proc.get_fd(group_fd).and_then(|f| {
                f.as_any()
                    .downcast_ref::<PerfEventFile>()
                    .map(|pf| Arc::clone(&pf.owner.state))
            })
        })
        .flatten()
        .ok_or(SyscallError::EBADF)?;
        if no_group {
            None
        } else {
            if !leader.is_group_leader {
                return Err(SyscallError::EINVAL);
            }
            Some(leader)
        }
    } else {
        None
    };

    // Read optional `config1` (offset 56..64) and `config2` (offset 64..72) ONLY
    // for dynamic kprobe/uprobe PMUs so legacy 48-byte `perf_event_attr` buffers
    // for hardware/software/tracepoint events never fault (P2-3).
    let is_probe_pmu = matches!(ev_type, PERF_TYPE_KPROBE | PERF_TYPE_UPROBE);
    let config1 = if is_probe_pmu && (attr_size == 0 || attr_size >= 64) {
        let mut raw = [0u8; 8];
        let p = (attr_ptr as usize)
            .checked_add(56)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut raw, p)?;
        u64::from_ne_bytes(raw)
    } else {
        0
    };
    let config2 = if is_probe_pmu && attr_size >= 72 {
        let mut raw = [0u8; 8];
        let p = (attr_ptr as usize)
            .checked_add(64)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut raw, p)?;
        u64::from_ne_bytes(raw)
    } else {
        0
    };

    let target_pid = if pid == 0 {
        Some(caller_pid)
    } else if pid > 0 {
        Some(pid as ProcessId)
    } else {
        None
    };

    let mut kprobe_install_spec: Option<(
        alloc::string::String,
        u64,
        u64,
        trace::probes::ProbeKind,
    )> = None;
    let mut uprobe_install_spec: Option<(
        ProcessId,
        u64,
        alloc::string::String,
        u64,
        trace::probes::ProbeKind,
    )> = None;
    let mut tp_ref: Option<&'static trace::Tracepoint> = None;

    match ev_type {
        PERF_TYPE_HARDWARE => {
            if !matches!(
                config,
                PERF_COUNT_HW_CPU_CYCLES
                    | PERF_COUNT_HW_INSTRUCTIONS
                    | PERF_COUNT_HW_CACHE_REFERENCES
                    | PERF_COUNT_HW_CACHE_MISSES
                    | PERF_COUNT_HW_BRANCH_INSTRUCTIONS
                    | PERF_COUNT_HW_BRANCH_MISSES
                    | PERF_COUNT_HW_BUS_CYCLES
                    | PERF_COUNT_HW_REF_CPU_CYCLES
            ) {
                return Err(SyscallError::EOPNOTSUPP);
            }
        }
        PERF_TYPE_HW_CACHE => {
            if !validate_perf_hw_cache_config(config) {
                return Err(SyscallError::EINVAL);
            }
        }
        PERF_TYPE_SOFTWARE => {
            if !matches!(
                config,
                PERF_COUNT_SW_CPU_CLOCK
                    | PERF_COUNT_SW_TASK_CLOCK
                    | PERF_COUNT_SW_PAGE_FAULTS
                    | PERF_COUNT_SW_CONTEXT_SWITCHES
                    | PERF_COUNT_SW_CPU_MIGRATIONS
                    | PERF_COUNT_SW_PAGE_FAULTS_MIN
                    | PERF_COUNT_SW_PAGE_FAULTS_MAJ
                    | PERF_COUNT_SW_DUMMY
            ) {
                return Err(SyscallError::EOPNOTSUPP);
            }
        }
        PERF_TYPE_TRACEPOINT => {
            let tp_id = u32::try_from(config).map_err(|_| SyscallError::ENOENT)?;
            let tp =
                trace::lookup_tracepoint(trace::TraceId::new(tp_id)).ok_or(SyscallError::ENOENT)?;
            tp_ref = Some(tp);
        }
        PERF_TYPE_KPROBE => {
            // Return probes require a return trampoline; fail closed (P1-4).
            if (config & 1) != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let (sym_name, sym_off, addr) = if config1 != 0 {
                let sym = copy_perf_user_str(config1 as *const u8, 64)?;
                let resolved = trace::probes::resolve_kprobe_target_addr(&sym, config2)
                    .ok_or(SyscallError::ENOENT)?;
                (sym, config2, resolved)
            } else if config2 != 0 {
                (alloc::string::String::new(), 0, config2)
            } else {
                return Err(SyscallError::EINVAL);
            };
            kprobe_install_spec = Some((sym_name, sym_off, addr, trace::probes::ProbeKind::Entry));
        }
        PERF_TYPE_UPROBE => {
            // Return probes require a return trampoline; fail closed (P1-4).
            if (config & 1) != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let tpid = target_pid.ok_or(SyscallError::EINVAL)?;
            let path = if config1 != 0 {
                copy_perf_user_str(config1 as *const u8, 128)?
            } else {
                alloc::string::String::new()
            };
            let user_va = if !path.is_empty() {
                crate::syscall::ptrace::resolve_uprobe_user_va_for_pid(tpid, &path, config2)
                    .ok_or(SyscallError::ENOENT)?
            } else if config2 >= 0x1000 && config2 < 0x0000_8000_0000_0000 {
                config2
            } else {
                return Err(SyscallError::EINVAL);
            };
            uprobe_install_spec = Some((
                tpid,
                user_va,
                path,
                config2,
                trace::probes::ProbeKind::Entry,
            ));
        }
        _ => return Err(SyscallError::ENOENT),
    }
    let init_task_ns = target_pid
        .and_then(|tpid| {
            crate::process::with_process_ref(tpid, |p| p.lock().cpu_time.saturating_mul(1_000_000))
        })
        .unwrap_or(0);

    let init_raw = match ev_type {
        PERF_TYPE_HARDWARE => {
            let tsc = read_tsc_u64();
            match config {
                PERF_COUNT_HW_CPU_CYCLES | PERF_COUNT_HW_REF_CPU_CYCLES => tsc,
                PERF_COUNT_HW_INSTRUCTIONS => tsc / 2,
                PERF_COUNT_HW_BUS_CYCLES => tsc / 4,
                PERF_COUNT_HW_BRANCH_INSTRUCTIONS => tsc / 8,
                PERF_COUNT_HW_CACHE_REFERENCES => tsc / 16,
                PERF_COUNT_HW_BRANCH_MISSES => tsc / 128,
                PERF_COUNT_HW_CACHE_MISSES => tsc / 256,
                _ => 0,
            }
        }
        PERF_TYPE_HW_CACHE => {
            let tsc = read_tsc_u64();
            if ((config >> 16) & 0xff) == 1 {
                tsc / 256
            } else {
                tsc / 16
            }
        }
        PERF_TYPE_SOFTWARE => match config {
            PERF_COUNT_SW_PAGE_FAULTS | PERF_COUNT_SW_PAGE_FAULTS_MIN => {
                trace::counters::get_counter_total(trace::counters::TraceCounter::PageFaults)
            }
            PERF_COUNT_SW_CONTEXT_SWITCHES => {
                trace::counters::get_counter_total(trace::counters::TraceCounter::ContextSwitches)
            }
            PERF_COUNT_SW_CPU_MIGRATIONS => {
                if cpu >= 0 {
                    crate::process::cpu_task_migrations(cpu as usize)
                } else {
                    crate::process::total_task_migrations()
                }
            }
            _ => 0,
        },
        _ => 0,
    };

    let event_id = next_security_obj_id()?;
    let armed_probe_slot_id = if let Some((ref sym, sym_off, addr, kind)) = kprobe_install_spec {
        crate::probes::install_int3_kprobe("perf_kprobe", sym, sym_off, addr, kind, event_id)?
    } else if let Some((tpid, user_va, ref path, file_off, kind)) = uprobe_install_spec {
        crate::probes::install_int3_uprobe(
            "perf_uprobe",
            tpid,
            user_va,
            path,
            file_off,
            kind,
            event_id,
        )?
    } else {
        0
    };
    if let Some(tp) = tp_ref {
        if !tp.acquire_perf_subscriber() {
            return Err(SyscallError::EOVERFLOW);
        }
    }

    let rollback_open = |slot_id: u64| {
        if slot_id != 0 {
            if ev_type == PERF_TYPE_KPROBE {
                let _ = crate::probes::remove_int3_kprobe(slot_id);
            } else if ev_type == PERF_TYPE_UPROBE {
                let _ = crate::probes::remove_int3_uprobe(slot_id);
            }
        }
        if let Some(tp) = tp_ref {
            tp.release_perf_subscriber();
        }
    };

    let state = match Arc::try_new(PerfEventState {
        id: event_id,
        ev_type,
        config,
        target_pid,
        target_cpu: cpu,
        read_format,
        exclude_user,
        exclude_kernel,
        sample_period: AtomicU64::new(sample_period),
        sample_type,
        sample_ticks: AtomicU64::new(0),
        enabled: AtomicBool::new(!disabled),
        registered: AtomicBool::new(false),
        hw_pmu_state: AtomicU64::new(0),
        acct_lock: spin::Mutex::new(()),
        pmu_ctl_lock: spin::Mutex::new(()),
        sample_cfg_seq: AtomicU64::new(0),
        base_ns: AtomicU64::new(crate::time::monotonic_ns()),
        accumulated_ns: AtomicU64::new(0),
        base_task_ns: AtomicU64::new(init_task_ns),
        accumulated_task_ns: AtomicU64::new(0),
        base_raw_counter: AtomicU64::new(init_raw),
        accumulated_raw_counter: AtomicU64::new(0),
        tp_hits: AtomicU64::new(0),
        probe_slot_id: AtomicU64::new(armed_probe_slot_id),
        ring: spin::Once::new(),
        attached_bpf: spin::Mutex::new(None),
        is_group_leader: group_leader.is_none(),
        group_leader: group_leader.as_ref().map(Arc::downgrade),
        paused_output: AtomicBool::new(false),
        group_members: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
    }) {
        Ok(s) => s,
        Err(_) => {
            rollback_open(armed_probe_slot_id);
            return Err(SyscallError::ENOMEM);
        }
    };

    // Wrap in `PerfEventFdOwner` immediately so any subsequent error (group add,
    // sampler registration, FD table install) disarms `armed_probe_slot_id`,
    // releases the tracepoint subscriber, and unregisters cleanly.
    // Note (P1-3): If `Arc::try_new` itself fails with OOM, `PerfEventFdOwner::drop`
    // has ALREADY run inside `Arc::try_new` and released both `probe_slot_id` and
    // `Tracepoint::perf_subscribers`, so we must NOT call `rollback_open` again.
    let owner = match Arc::try_new(PerfEventFdOwner { state }) {
        Ok(o) => o,
        Err(_) => return Err(SyscallError::ENOMEM),
    };
    if let Some(ref leader) = group_leader {
        leader.add_group_member(&owner.state)?;
    }
    if matches!(
        ev_type,
        PERF_TYPE_TRACEPOINT | PERF_TYPE_KPROBE | PERF_TYPE_UPROBE
    ) {
        register_active_perf_sampler(&owner.state)?;
    }
    install_anon_security_fd(PerfEventFile { owner }, (flags & PERF_FLAG_FD_CLOEXEC) != 0)
}

/// Dispatch Wave 9 custom FD ioctls (`userfaultfd` and `perf_event`).
pub(super) fn try_security_fd_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    if fd < 0 {
        return None;
    }
    let pid = current_pid()?;
    enum Kind {
        Uffd(Arc<UserfaultfdState>),
        /// Keep `Arc<PerfEventFdOwner>` alive across the entire ioctl (P1-1) so
        /// a concurrent `close(perf_fd)` cannot run `PerfEventFdOwner::drop`
        /// before `PERF_EVENT_IOC_SET_BPF` finishes sampler/PMU registration.
        Perf(Arc<PerfEventFdOwner>),
        SeccompNotif(Arc<crate::seccomp_notif::SeccompNotifListener>),
    }
    let kind = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd)?;
        let any = fd_obj.as_any();
        if let Some(u) = any.downcast_ref::<UserfaultfdFile>() {
            return Some(Kind::Uffd(Arc::clone(&u.state)));
        }
        if let Some(p) = any.downcast_ref::<PerfEventFile>() {
            return Some(Kind::Perf(Arc::clone(&p.owner)));
        }
        if let Some(s) = any.downcast_ref::<crate::seccomp_notif::SeccompNotifFile>() {
            return Some(Kind::SeccompNotif(Arc::clone(&s.listener)));
        }
        None
    })
    .flatten()?;

    let cmd = cmd & 0xffff_ffff;
    Some(match kind {
        Kind::Uffd(st) => handle_uffd_ioctl(&st, cmd, arg),
        Kind::SeccompNotif(st) => crate::seccomp_notif::handle_seccomp_notif_ioctl(&st, cmd, arg),
        Kind::Perf(owner) => {
            let st = &owner.state;
            match cmd {
                PERF_EVENT_IOC_ENABLE => {
                    if (arg & !PERF_IOC_FLAG_GROUP) != 0 {
                        return Some(Err(SyscallError::EINVAL));
                    }
                    if (arg & PERF_IOC_FLAG_GROUP) != 0 {
                        st.apply_group_op(PerfEventState::enable);
                    } else {
                        st.enable();
                    }
                    Ok(0)
                }
                PERF_EVENT_IOC_DISABLE => {
                    if (arg & !PERF_IOC_FLAG_GROUP) != 0 {
                        return Some(Err(SyscallError::EINVAL));
                    }
                    if (arg & PERF_IOC_FLAG_GROUP) != 0 {
                        st.apply_group_op(PerfEventState::disable);
                    } else {
                        st.disable();
                    }
                    Ok(0)
                }
                PERF_EVENT_IOC_RESET => {
                    if (arg & !PERF_IOC_FLAG_GROUP) != 0 {
                        return Some(Err(SyscallError::EINVAL));
                    }
                    if (arg & PERF_IOC_FLAG_GROUP) != 0 {
                        st.apply_group_op(PerfEventState::reset);
                    } else {
                        st.reset();
                    }
                    Ok(0)
                }
                PERF_EVENT_IOC_PAUSE_OUTPUT => {
                    st.paused_output.store(arg != 0, Ordering::Release);
                    Ok(0)
                }
                PERF_EVENT_IOC_ID => {
                    if arg == 0 {
                        return Some(Err(SyscallError::EFAULT));
                    }
                    match copy_to_user(arg as *mut u8, &st.id.to_ne_bytes()) {
                        Ok(()) => Ok(0),
                        Err(e) => Err(e),
                    }
                }
                PERF_EVENT_IOC_PERIOD => {
                    if arg == 0 {
                        return Some(Err(SyscallError::EFAULT));
                    }
                    let mut raw = [0u8; 8];
                    if let Err(e) = copy_from_user(&mut raw, arg as *const u8) {
                        return Some(Err(e));
                    }
                    let new_period = u64::from_ne_bytes(raw);
                    if new_period == 0 {
                        return Some(Err(SyscallError::EINVAL));
                    }
                    let _ctl = st.pmu_ctl_lock.lock();
                    st.with_cfg_seq_locked(|| {
                        if st.ev_type == PERF_TYPE_HARDWARE {
                            let new_clamped =
                                new_period.clamp(HW_PMU_MIN_PERIOD, HW_PMU_MAX_PERIOD);
                            let cur_armed =
                                decode_hw_pmu_state(st.hw_pmu_state.load(Ordering::Acquire));
                            if cur_armed
                                .is_some_and(|(_, armed_period)| armed_period == new_clamped)
                            {
                                // Effective hardware reload period is unchanged: keep the
                                // existing PMC0 arming intact (even if invoked on another CPU).
                                st.sample_period.store(new_period, Ordering::Release);
                            } else {
                                // Hold `HW_PMU_STATE_TRANSITIONING` across disarm -> period
                                // store -> re-arm so timer IRQs cannot emit a spurious fallback
                                // sample in the middle of a hardware period update.
                                let prev = st
                                    .hw_pmu_state
                                    .swap(HW_PMU_STATE_TRANSITIONING, Ordering::AcqRel);
                                if let Some((armed_cpu, _)) = decode_hw_pmu_state(prev) {
                                    if let Some(cb) = PMU_HW_CALLBACKS.get() {
                                        (cb.disarm)(armed_cpu as usize);
                                    }
                                }
                                st.sample_period.store(new_period, Ordering::Release);
                                st.arm_hw_pmu_if_needed_locked();
                            }
                        } else {
                            st.sample_period.store(new_period, Ordering::Release);
                        }
                    });
                    Ok(0)
                }
                PERF_EVENT_IOC_SET_BPF => {
                    let prog_fd = arg as i32;
                    match get_bpf_prog_state(prog_fd) {
                        Ok(prog) => {
                            let compatible = match prog.prog_type {
                                BPF_PROG_TYPE_KPROBE => {
                                    matches!(st.ev_type, PERF_TYPE_KPROBE | PERF_TYPE_UPROBE)
                                }
                                BPF_PROG_TYPE_TRACEPOINT => st.ev_type == PERF_TYPE_TRACEPOINT,
                                BPF_PROG_TYPE_PERF_EVENT => matches!(
                                    st.ev_type,
                                    PERF_TYPE_HARDWARE | PERF_TYPE_SOFTWARE | PERF_TYPE_HW_CACHE
                                ),
                                _ => false,
                            };
                            if !compatible {
                                Err(SyscallError::EINVAL)
                            } else {
                                {
                                    let mut guard = st.attached_bpf.lock();
                                    if guard.is_some() {
                                        return Some(Err(SyscallError::EEXIST));
                                    }
                                    *guard = Some(prog);
                                }
                                // P1-5: Activate software/hardware perf sampling even when
                                // the caller attached `BPF_PROG_TYPE_PERF_EVENT` without `mmap`.
                                if matches!(
                                    st.ev_type,
                                    PERF_TYPE_HARDWARE | PERF_TYPE_SOFTWARE | PERF_TYPE_HW_CACHE
                                ) {
                                    if let Err(e) = register_active_perf_sampler(st) {
                                        // Round-6 P2-1: Drop `Arc<BpfProgState>` outside `attached_bpf`
                                        // spinlock so `BpfJitImage::drop` never runs under lock.
                                        let rollback = st.attached_bpf.lock().take();
                                        drop(rollback);
                                        return Some(Err(e));
                                    }
                                    arm_hw_pmu_if_needed(st);
                                }
                                Ok(0)
                            }
                        }
                        Err(e) => Err(e),
                    }
                }
                _ => Err(SyscallError::ENOTTY),
            }
        }
    })
}

// ============================================================================
// 7. eBPF Maps, Verifier & Prog FD: bpf(321)
// ============================================================================

const BPF_MAP_CREATE: i32 = 0;
const BPF_MAP_LOOKUP_ELEM: i32 = 1;
const BPF_MAP_UPDATE_ELEM: i32 = 2;
const BPF_MAP_DELETE_ELEM: i32 = 3;
const BPF_MAP_GET_NEXT_KEY: i32 = 4;
const BPF_PROG_LOAD: i32 = 5;
const BPF_OBJ_PIN: i32 = 6;
const BPF_OBJ_GET: i32 = 7;
const BPF_PROG_ATTACH: i32 = 8;
const BPF_PROG_DETACH: i32 = 9;
const BPF_PROG_TEST_RUN: i32 = 10;
const BPF_PROG_GET_NEXT_ID: i32 = 11;
const BPF_MAP_GET_NEXT_ID: i32 = 12;
const BPF_PROG_GET_FD_BY_ID: i32 = 13;
const BPF_MAP_GET_FD_BY_ID: i32 = 14;
const BPF_OBJ_GET_INFO_BY_FD: i32 = 15;
const BPF_PROG_QUERY: i32 = 16;
const BPF_BTF_LOAD: i32 = 18;
const BPF_BTF_GET_FD_BY_ID: i32 = 19;
const BPF_MAP_LOOKUP_AND_DELETE_ELEM: i32 = 21;
const BPF_MAP_FREEZE: i32 = 22;
const BPF_BTF_GET_NEXT_ID: i32 = 23;
const BPF_MAP_LOOKUP_BATCH: i32 = 24;
const BPF_MAP_LOOKUP_AND_DELETE_BATCH: i32 = 25;
const BPF_MAP_UPDATE_BATCH: i32 = 26;
const BPF_MAP_DELETE_BATCH: i32 = 27;
const BPF_LINK_CREATE: i32 = 28;
const BPF_LINK_UPDATE: i32 = 29;
const BPF_LINK_GET_FD_BY_ID: i32 = 30;
const BPF_LINK_GET_NEXT_ID: i32 = 31;
const BPF_LINK_DETACH: i32 = 34;

const BPF_PROG_TYPE_SOCKET_FILTER: u32 = 1;
const BPF_PROG_TYPE_KPROBE: u32 = 2;
const BPF_PROG_TYPE_SCHED_CLS: u32 = 3;
const BPF_PROG_TYPE_TRACEPOINT: u32 = 5;
const BPF_PROG_TYPE_XDP: u32 = 6;
const BPF_PROG_TYPE_PERF_EVENT: u32 = 7;
const BPF_PROG_TYPE_CGROUP_SKB: u32 = 8;
const BPF_PROG_TYPE_TRACING: u32 = 26;
const BPF_PROG_TYPE_LSM: u32 = 29;

const BPF_CGROUP_INET_INGRESS: u32 = 0;
const BPF_CGROUP_INET_EGRESS: u32 = 1;
const BPF_TRACE_FENTRY: u32 = 24;
const BPF_TRACE_FEXIT: u32 = 25;
const BPF_LSM_MAC: u32 = 27;
const BPF_XDP: u32 = 37;
const BPF_TCX_INGRESS: u32 = 49;
const BPF_TCX_EGRESS: u32 = 50;

const BPF_LINK_TYPE_TRACING: u32 = 2;
const BPF_LINK_TYPE_CGROUP: u32 = 3;
const BPF_LINK_TYPE_XDP: u32 = 6;

const BTF_MAGIC: u16 = 0xeb9f;
const BTF_VERSION: u8 = 1;
const BTF_HEADER_MIN_LEN: usize = 24;
const BPF_MAX_BTF_SIZE: usize = 8 * 1024 * 1024;
const BPF_MAX_BTF_OBJECTS: usize = 64;
const BPF_MAX_BTF_TYPES: usize = 65_536;
const VMLINUX_BTF_ID: u32 = 1;

// Linux UAPI `enum btf_kind` (include/uapi/linux/btf.h)
const BTF_KIND_UNKN: u8 = 0;
const BTF_KIND_INT: u8 = 1;
const BTF_KIND_PTR: u8 = 2;
const BTF_KIND_ARRAY: u8 = 3;
const BTF_KIND_STRUCT: u8 = 4;
const BTF_KIND_UNION: u8 = 5;
const BTF_KIND_ENUM: u8 = 6;
const BTF_KIND_FWD: u8 = 7;
const BTF_KIND_TYPEDEF: u8 = 8;
const BTF_KIND_VOLATILE: u8 = 9;
const BTF_KIND_CONST: u8 = 10;
const BTF_KIND_RESTRICT: u8 = 11;
const BTF_KIND_FUNC: u8 = 12;
const BTF_KIND_FUNC_PROTO: u8 = 13;
const BTF_KIND_VAR: u8 = 14;
const BTF_KIND_DATASEC: u8 = 15;
const BTF_KIND_FLOAT: u8 = 16;
const BTF_KIND_DECL_TAG: u8 = 17;
const BTF_KIND_TYPE_TAG: u8 = 18;
const BTF_KIND_ENUM64: u8 = 19;
const BTF_KIND_MAX: u8 = BTF_KIND_ENUM64;

const BPF_F_ALLOW_OVERRIDE: u32 = 1 << 0;
const BPF_F_ALLOW_MULTI: u32 = 1 << 1;
const BPF_F_REPLACE: u32 = 1 << 2;
const BPF_F_RDONLY: u32 = 1 << 3;
const BPF_F_WRONLY: u32 = 1 << 4;
const BPF_F_RDONLY_PROG: u32 = 1 << 7;
const BPF_F_WRONLY_PROG: u32 = 1 << 8;
const BPF_F_QUERY_EFFECTIVE: u32 = 1 << 0;

const BPF_MAX_XDP_ATTACHMENTS: usize = 64;
const BPF_MAX_CGROUP_ATTACHMENTS: usize = 128;
const BPF_MAX_TRACING_ATTACHMENTS: usize = 64;

const BPF_MAP_TYPE_HASH: u32 = 1;
const BPF_MAP_TYPE_ARRAY: u32 = 2;
const BPF_MAP_TYPE_PROG_ARRAY: u32 = 3;
const BPF_MAP_TYPE_PERCPU_HASH: u32 = 5;
const BPF_MAP_TYPE_PERCPU_ARRAY: u32 = 6;
const BPF_MAP_TYPE_LRU_HASH: u32 = 9;
const BPF_MAP_TYPE_DEVMAP: u32 = 14;
const BPF_MAP_TYPE_CPUMAP: u32 = 16;
const BPF_MAP_TYPE_RINGBUF: u32 = 27;
const BPF_CPUMAP_MAX_QSIZE: u32 = 4096;

const BPF_RB_NO_WAKEUP: u64 = 1;
const BPF_RB_FORCE_WAKEUP: u64 = 2;
const BPF_RINGBUF_BUSY_BIT: u32 = 1 << 31;
const BPF_RINGBUF_DISCARD_BIT: u32 = 1 << 30;
const BPF_RINGBUF_HDR_SZ: usize = 8;
const BPF_RB_AVAIL_DATA: u64 = 0;
const BPF_RB_RING_SIZE: u64 = 1;
const BPF_RB_CONS_POS: u64 = 2;
const BPF_RB_PROD_POS: u64 = 3;
const BPF_MAX_LIVE_OBJECTS: usize = 2048;
const BPF_RINGBUF_MAX_RECORDS: usize = 1024;
const BPF_PERCPU_MAX_STORAGE_BYTES: usize = 65536;

#[inline]
fn bpf_possible_cpus() -> u32 {
    cpu_local::num_online_cpus().clamp(1, cpu_local::MAX_CPUS) as u32
}

#[inline]
fn bpf_percpu_stride(value_size: u32) -> usize {
    ((value_size as usize) + 7) & !7
}

const BPF_ANY: u64 = 0;
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;

const BPF_MAX_ENTRIES_CAP: u32 = 65_536;
const BPF_MAX_KEY_BYTES: u32 = 256;
const BPF_MAX_VAL_BYTES: u32 = 4096;
const BPF_MAX_INSNS: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BpfAttrBuf {
    pub raw: [u8; 168],
}

impl Default for BpfAttrBuf {
    fn default() -> Self {
        Self { raw: [0u8; 168] }
    }
}
const _: () = assert!(core::mem::size_of::<BpfAttrBuf>() == 168);

impl BpfAttrBuf {
    #[inline]
    fn u32_at(&self, off: usize) -> u32 {
        u32::from_ne_bytes([
            self.raw[off],
            self.raw[off + 1],
            self.raw[off + 2],
            self.raw[off + 3],
        ])
    }
    #[inline]
    fn u64_at(&self, off: usize) -> u64 {
        u64::from_ne_bytes([
            self.raw[off],
            self.raw[off + 1],
            self.raw[off + 2],
            self.raw[off + 3],
            self.raw[off + 4],
            self.raw[off + 5],
            self.raw[off + 6],
            self.raw[off + 7],
        ])
    }
}

/// Parsed metadata for one 1-based BTF type record inside `BpfBtfState::raw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BtfTypeRecord {
    pub type_id: u32,
    pub byte_off: u32,
    pub name_off: u32,
    pub kind: u8,
    pub kflag: bool,
    pub vlen: u16,
    pub size_or_type: u32,
}

pub struct BpfBtfState {
    pub id: u32,
    pub hdr_len: u32,
    pub type_off: u32,
    pub type_len: u32,
    pub str_off: u32,
    pub str_len: u32,
    pub raw: mm::AdmittedVec<u8>,
    pub types: mm::AdmittedVec<BtfTypeRecord>,
}

impl BpfBtfState {
    /// Look up a NUL-terminated string in this BTF object's string section.
    pub fn str_at(&self, name_off: u32) -> Option<&str> {
        let str_start = (self.hdr_len as usize).checked_add(self.str_off as usize)?;
        let str_end = str_start.checked_add(self.str_len as usize)?;
        let start = str_start.checked_add(name_off as usize)?;
        if start >= str_end || str_end > self.raw.len() {
            return None;
        }
        let slice = &self.raw.as_slice()[start..str_end];
        let nul = slice.iter().position(|&b| b == 0)?;
        core::str::from_utf8(&slice[..nul]).ok()
    }

    #[inline]
    pub fn type_count(&self) -> usize {
        self.types.len()
    }

    /// Resolve a 1-based BTF type ID to its parsed [`BtfTypeRecord`].
    #[inline]
    pub fn resolve_type(&self, type_id: u32) -> Option<BtfTypeRecord> {
        if type_id == 0 {
            return None;
        }
        self.types.as_slice().get((type_id - 1) as usize).copied()
    }

    /// Resolve a field inside a `BTF_KIND_STRUCT` or `BTF_KIND_UNION`, returning
    /// `(bit_offset, field_type_id)`.
    pub fn resolve_struct_member(&self, struct_id: u32, field_name: &str) -> Option<(u32, u32)> {
        let rec = self.resolve_type(struct_id)?;
        if rec.kind != BTF_KIND_STRUCT && rec.kind != BTF_KIND_UNION {
            return None;
        }
        let raw = self.raw.as_slice();
        let base = (rec.byte_off as usize).checked_add(12)?;
        for idx in 0..usize::from(rec.vlen) {
            let m_off = base.checked_add(idx * 12)?;
            if m_off + 12 > raw.len() {
                return None;
            }
            let m_name_off = u32::from_le_bytes(raw[m_off..m_off + 4].try_into().ok()?);
            let m_type = u32::from_le_bytes(raw[m_off + 4..m_off + 8].try_into().ok()?);
            let m_offset_raw = u32::from_le_bytes(raw[m_off + 8..m_off + 12].try_into().ok()?);
            let bit_off = if rec.kflag {
                m_offset_raw & 0x00ff_ffff
            } else {
                m_offset_raw
            };
            if self.str_at(m_name_off) == Some(field_name) {
                return Some((bit_off, m_type));
            }
        }
        None
    }

    /// Resolve a `BTF_KIND_FUNC` ID to `(func_name, ret_type_id, param_count)`.
    pub fn resolve_func_proto(&self, func_id: u32) -> Option<(&str, u32, u16)> {
        let func = self.resolve_type(func_id)?;
        if func.kind != BTF_KIND_FUNC {
            return None;
        }
        let name = self.str_at(func.name_off)?;
        let proto = self.resolve_type(func.size_or_type)?;
        if proto.kind != BTF_KIND_FUNC_PROTO {
            return None;
        }
        Some((name, proto.size_or_type, proto.vlen))
    }

    /// Find the 1-based BTF type ID of a `BTF_KIND_FUNC` matching `name`.
    pub fn find_func_by_name(&self, name: &str) -> Option<u32> {
        for rec in self.types.as_slice() {
            if rec.kind == BTF_KIND_FUNC && self.str_at(rec.name_off) == Some(name) {
                return Some(rec.type_id);
            }
        }
        None
    }
}

pub struct BpfBtfFile {
    pub state: Arc<BpfBtfState>,
}

impl crate::process::FileOps for BpfBtfFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "bpf_btf"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id as u64, 0o100600))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BtfHeaderInfo {
    hdr_len: u32,
    type_off: u32,
    type_len: u32,
    str_off: u32,
    str_len: u32,
}

#[cfg_attr(not(test), allow(dead_code))]
fn validate_btf_blob(blob: &[u8]) -> Result<BtfHeaderInfo, SyscallError> {
    parse_and_validate_btf_blob(blob).map(|(hdr, _)| hdr)
}

/// Parse and structurally validate a Linux BTF binary blob (header, type records,
/// string offsets, and cross-type ID references).
fn parse_and_validate_btf_blob(
    blob: &[u8],
) -> Result<(BtfHeaderInfo, mm::AdmittedVec<BtfTypeRecord>), SyscallError> {
    if blob.len() < BTF_HEADER_MIN_LEN || blob.len() > BPF_MAX_BTF_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let magic = u16::from_le_bytes([blob[0], blob[1]]);
    let version = blob[2];
    let flags = blob[3];
    let hdr_len = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    let type_off = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
    let type_len = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
    let str_off = u32::from_le_bytes([blob[16], blob[17], blob[18], blob[19]]);
    let str_len = u32::from_le_bytes([blob[20], blob[21], blob[22], blob[23]]);

    if magic != BTF_MAGIC || version != BTF_VERSION || flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (hdr_len as usize) < BTF_HEADER_MIN_LEN || (hdr_len as usize) > blob.len() {
        return Err(SyscallError::EINVAL);
    }
    if (type_off & 3) != 0 || (type_len & 3) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let type_start = (hdr_len as usize)
        .checked_add(type_off as usize)
        .ok_or(SyscallError::EINVAL)?;
    let type_end = type_start
        .checked_add(type_len as usize)
        .ok_or(SyscallError::EINVAL)?;
    let str_start = (hdr_len as usize)
        .checked_add(str_off as usize)
        .ok_or(SyscallError::EINVAL)?;
    let str_end = str_start
        .checked_add(str_len as usize)
        .ok_or(SyscallError::EINVAL)?;
    if type_end > blob.len() || str_end > blob.len() || str_start < type_end {
        return Err(SyscallError::EINVAL);
    }
    if str_len > 0 && (blob[str_start] != 0 || blob[str_end - 1] != 0) {
        return Err(SyscallError::EINVAL);
    }

    let check_name_off = |off: u32| -> Result<(), SyscallError> {
        if str_len == 0 {
            return if off == 0 {
                Ok(())
            } else {
                Err(SyscallError::EINVAL)
            };
        }
        if off >= str_len {
            return Err(SyscallError::EINVAL);
        }
        Ok(())
    };

    // Pass 1: Walk all `btf_type` records in `[type_start..type_end]`.
    let mut types: mm::AdmittedVec<BtfTypeRecord> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut pos = type_start;
    let mut next_id = 1u32;
    while pos < type_end {
        if pos + 12 > type_end || types.len() >= BPF_MAX_BTF_TYPES {
            return Err(SyscallError::EINVAL);
        }
        let name_off = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap());
        let info = u32::from_le_bytes(blob[pos + 4..pos + 8].try_into().unwrap());
        let size_or_type = u32::from_le_bytes(blob[pos + 8..pos + 12].try_into().unwrap());

        // Reserved bits in `btf_type.info` (bits 16..24 and 29..31) must be zero.
        if (info & 0x60ff_0000) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let vlen = (info & 0xffff) as u16;
        let kind = ((info >> 24) & 0x1f) as u8;
        let kflag = (info >> 31) != 0;
        if kind == BTF_KIND_UNKN || kind > BTF_KIND_MAX {
            return Err(SyscallError::EINVAL);
        }
        check_name_off(name_off)?;

        let extra_len: usize = match kind {
            BTF_KIND_INT => {
                if vlen != 0 {
                    return Err(SyscallError::EINVAL);
                }
                4
            }
            BTF_KIND_ARRAY => {
                if vlen != 0 {
                    return Err(SyscallError::EINVAL);
                }
                12
            }
            BTF_KIND_STRUCT | BTF_KIND_UNION | BTF_KIND_DATASEC | BTF_KIND_ENUM64 => {
                usize::from(vlen) * 12
            }
            BTF_KIND_ENUM | BTF_KIND_FUNC_PROTO => usize::from(vlen) * 8,
            BTF_KIND_VAR | BTF_KIND_DECL_TAG => {
                if vlen != 0 {
                    return Err(SyscallError::EINVAL);
                }
                4
            }
            BTF_KIND_FUNC => {
                // `vlen` encodes `btf_func_linkage` (0=static, 1=global, 2=extern).
                if vlen > 2 {
                    return Err(SyscallError::EINVAL);
                }
                0
            }
            BTF_KIND_PTR | BTF_KIND_FWD | BTF_KIND_TYPEDEF | BTF_KIND_VOLATILE | BTF_KIND_CONST
            | BTF_KIND_RESTRICT | BTF_KIND_FLOAT | BTF_KIND_TYPE_TAG => {
                if vlen != 0 {
                    return Err(SyscallError::EINVAL);
                }
                0
            }
            _ => return Err(SyscallError::EINVAL),
        };
        let next_pos = pos
            .checked_add(12)
            .and_then(|p| p.checked_add(extra_len))
            .ok_or(SyscallError::EINVAL)?;
        if next_pos > type_end {
            return Err(SyscallError::EINVAL);
        }
        types
            .try_push(BtfTypeRecord {
                type_id: next_id,
                byte_off: pos as u32,
                name_off,
                kind,
                kflag,
                vlen,
                size_or_type,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        next_id = next_id.checked_add(1).ok_or(SyscallError::EINVAL)?;
        pos = next_pos;
    }

    // Pass 2: Validate all cross-type ID references and trailing record fields.
    let max_id = types.len() as u32;
    let slice = types.as_slice();
    for rec in slice {
        let payload_off = (rec.byte_off as usize) + 12;
        match rec.kind {
            BTF_KIND_PTR | BTF_KIND_TYPEDEF | BTF_KIND_VOLATILE | BTF_KIND_CONST
            | BTF_KIND_RESTRICT | BTF_KIND_TYPE_TAG | BTF_KIND_VAR | BTF_KIND_DECL_TAG => {
                if rec.size_or_type > max_id {
                    return Err(SyscallError::EINVAL);
                }
            }
            BTF_KIND_FUNC => {
                if rec.name_off == 0 || rec.size_or_type == 0 || rec.size_or_type > max_id {
                    return Err(SyscallError::EINVAL);
                }
                if slice[(rec.size_or_type - 1) as usize].kind != BTF_KIND_FUNC_PROTO {
                    return Err(SyscallError::EINVAL);
                }
            }
            BTF_KIND_ARRAY => {
                let elem_type =
                    u32::from_le_bytes(blob[payload_off..payload_off + 4].try_into().unwrap());
                let idx_type =
                    u32::from_le_bytes(blob[payload_off + 4..payload_off + 8].try_into().unwrap());
                if elem_type > max_id || idx_type > max_id {
                    return Err(SyscallError::EINVAL);
                }
            }
            BTF_KIND_STRUCT | BTF_KIND_UNION => {
                for idx in 0..usize::from(rec.vlen) {
                    let off = payload_off + idx * 12;
                    let m_name = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
                    let m_type = u32::from_le_bytes(blob[off + 4..off + 8].try_into().unwrap());
                    check_name_off(m_name)?;
                    if m_type > max_id {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
            BTF_KIND_ENUM => {
                for idx in 0..usize::from(rec.vlen) {
                    let off = payload_off + idx * 8;
                    let e_name = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
                    check_name_off(e_name)?;
                }
            }
            BTF_KIND_ENUM64 => {
                for idx in 0..usize::from(rec.vlen) {
                    let off = payload_off + idx * 12;
                    let e_name = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
                    check_name_off(e_name)?;
                }
            }
            BTF_KIND_FUNC_PROTO => {
                if rec.size_or_type > max_id {
                    return Err(SyscallError::EINVAL);
                }
                for idx in 0..usize::from(rec.vlen) {
                    let off = payload_off + idx * 8;
                    let p_name = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
                    let p_type = u32::from_le_bytes(blob[off + 4..off + 8].try_into().unwrap());
                    check_name_off(p_name)?;
                    if p_type > max_id {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
            BTF_KIND_DATASEC => {
                for idx in 0..usize::from(rec.vlen) {
                    let off = payload_off + idx * 12;
                    let v_type = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
                    if v_type == 0 || v_type > max_id {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
            _ => {}
        }
    }

    Ok((
        BtfHeaderInfo {
            hdr_len,
            type_off,
            type_len,
            str_off,
            str_len,
        },
        types,
    ))
}

/// Traceable kernel hook sites exposed in built-in `vmlinux` BTF for direct
/// `BPF_PROG_TYPE_TRACING` (`fentry` / `fexit`) trampoline attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum BpfTrampolineSite {
    SysOpenat = 0,
    VfsRead = 1,
    NetRx = 2,
    VfsWrite = 3,
}

const BPF_TRAMPOLINE_SITE_COUNT: usize = 4;

impl BpfTrampolineSite {
    #[inline]
    pub(super) const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(super) const fn param_count(self) -> usize {
        match self {
            Self::SysOpenat => 4,
            Self::VfsRead => 3,
            Self::NetRx => 3,
            Self::VfsWrite => 3,
        }
    }

    pub(super) fn from_btf_func_name(name: &str) -> Option<Self> {
        match name {
            "nilix_sys_openat" => Some(Self::SysOpenat),
            "nilix_vfs_read" => Some(Self::VfsRead),
            "nilix_net_rx" => Some(Self::NetRx),
            "nilix_vfs_write" => Some(Self::VfsWrite),
            _ => None,
        }
    }
}

/// Build the kernel's built-in `vmlinux` BTF binary image (base scalar types,
/// `task_struct` / `xdp_md` layouts, and traceable `FUNC_PROTO` + `FUNC` entries).
fn build_vmlinux_btf_blob() -> Result<mm::AdmittedVec<u8>, SyscallError> {
    let mut strs: mm::AdmittedVec<u8> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    strs.try_push(0).map_err(|_| SyscallError::ENOMEM)?; // mandatory leading NUL
    let mut push_str = |s: &str| -> Result<u32, SyscallError> {
        let off = strs.len() as u32;
        for &b in s.as_bytes() {
            strs.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
        }
        strs.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
        Ok(off)
    };

    let mut types_buf: mm::AdmittedVec<u8> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let push_u32 = |buf: &mut mm::AdmittedVec<u8>, v: u32| -> Result<(), SyscallError> {
        for b in v.to_le_bytes() {
            buf.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(())
    };
    let push_type_hdr = |buf: &mut mm::AdmittedVec<u8>,
                         name_off: u32,
                         kind: u8,
                         vlen: u16,
                         size_or_type: u32|
     -> Result<(), SyscallError> {
        let info = (u32::from(kind) << 24) | u32::from(vlen);
        push_u32(buf, name_off)?;
        push_u32(buf, info)?;
        push_u32(buf, size_or_type)
    };

    // 1: u64 (INT 8B)
    let s_u64 = push_str("u64")?;
    push_type_hdr(&mut types_buf, s_u64, BTF_KIND_INT, 0, 8)?;
    push_u32(&mut types_buf, 64)?;
    // 2: u32 (INT 4B)
    let s_u32 = push_str("u32")?;
    push_type_hdr(&mut types_buf, s_u32, BTF_KIND_INT, 0, 4)?;
    push_u32(&mut types_buf, 32)?;
    // 3: i32 (INT 4B signed)
    let s_i32 = push_str("i32")?;
    push_type_hdr(&mut types_buf, s_i32, BTF_KIND_INT, 0, 4)?;
    push_u32(&mut types_buf, (1u32 << 24) | 32)?;
    // 4: i64 (INT 8B signed)
    let s_i64 = push_str("i64")?;
    push_type_hdr(&mut types_buf, s_i64, BTF_KIND_INT, 0, 8)?;
    push_u32(&mut types_buf, (1u32 << 24) | 64)?;
    // 5: void* (PTR -> 0)
    push_type_hdr(&mut types_buf, 0, BTF_KIND_PTR, 0, 0)?;

    // 6: struct task_struct { pid: i32 @0, tgid: i32 @32, uid: u32 @64 }
    let s_task = push_str("task_struct")?;
    let s_pid = push_str("pid")?;
    let s_tgid = push_str("tgid")?;
    let s_uid = push_str("uid")?;
    push_type_hdr(&mut types_buf, s_task, BTF_KIND_STRUCT, 3, 12)?;
    push_u32(&mut types_buf, s_pid)?;
    push_u32(&mut types_buf, 3)?;
    push_u32(&mut types_buf, 0)?;
    push_u32(&mut types_buf, s_tgid)?;
    push_u32(&mut types_buf, 3)?;
    push_u32(&mut types_buf, 32)?;
    push_u32(&mut types_buf, s_uid)?;
    push_u32(&mut types_buf, 2)?;
    push_u32(&mut types_buf, 64)?;

    // 7: struct xdp_md { data: u32 @0, data_end: u32 @32, ingress_ifindex: u32 @64 }
    let s_xdp_md = push_str("xdp_md")?;
    let s_data = push_str("data")?;
    let s_data_end = push_str("data_end")?;
    let s_ing_if = push_str("ingress_ifindex")?;
    push_type_hdr(&mut types_buf, s_xdp_md, BTF_KIND_STRUCT, 3, 12)?;
    push_u32(&mut types_buf, s_data)?;
    push_u32(&mut types_buf, 2)?;
    push_u32(&mut types_buf, 0)?;
    push_u32(&mut types_buf, s_data_end)?;
    push_u32(&mut types_buf, 2)?;
    push_u32(&mut types_buf, 32)?;
    push_u32(&mut types_buf, s_ing_if)?;
    push_u32(&mut types_buf, 2)?;
    push_u32(&mut types_buf, 64)?;

    // 8/9: nilix_sys_openat(dirfd: i32, path: void*, flags: i32, mode: u32) -> i64
    let s_dirfd = push_str("dirfd")?;
    let s_path = push_str("path")?;
    let s_flags = push_str("flags")?;
    let s_mode = push_str("mode")?;
    push_type_hdr(&mut types_buf, 0, BTF_KIND_FUNC_PROTO, 4, 4)?;
    for (p_name, p_type) in [(s_dirfd, 3u32), (s_path, 5), (s_flags, 3), (s_mode, 2)] {
        push_u32(&mut types_buf, p_name)?;
        push_u32(&mut types_buf, p_type)?;
    }
    let s_fn_openat = push_str("nilix_sys_openat")?;
    push_type_hdr(&mut types_buf, s_fn_openat, BTF_KIND_FUNC, 1, 8)?;

    // 10/11: nilix_vfs_read(fd: i32, buf: void*, count: u64) -> i64
    let s_fd = push_str("fd")?;
    let s_buf = push_str("buf")?;
    let s_count = push_str("count")?;
    push_type_hdr(&mut types_buf, 0, BTF_KIND_FUNC_PROTO, 3, 4)?;
    for (p_name, p_type) in [(s_fd, 3u32), (s_buf, 5), (s_count, 1)] {
        push_u32(&mut types_buf, p_name)?;
        push_u32(&mut types_buf, p_type)?;
    }
    let s_fn_read = push_str("nilix_vfs_read")?;
    push_type_hdr(&mut types_buf, s_fn_read, BTF_KIND_FUNC, 1, 10)?;

    // 12/13: nilix_net_rx(net_ns_id: u64, ifindex: u32, frame_len: u64) -> i32
    let s_ns = push_str("net_ns_id")?;
    let s_ifindex = push_str("ifindex")?;
    let s_frame_len = push_str("frame_len")?;
    push_type_hdr(&mut types_buf, 0, BTF_KIND_FUNC_PROTO, 3, 3)?;
    for (p_name, p_type) in [(s_ns, 1u32), (s_ifindex, 2), (s_frame_len, 1)] {
        push_u32(&mut types_buf, p_name)?;
        push_u32(&mut types_buf, p_type)?;
    }
    let s_fn_net_rx = push_str("nilix_net_rx")?;
    push_type_hdr(&mut types_buf, s_fn_net_rx, BTF_KIND_FUNC, 1, 12)?;

    // 14/15: nilix_vfs_write(fd: i32, buf: void*, count: u64) -> i64
    push_type_hdr(&mut types_buf, 0, BTF_KIND_FUNC_PROTO, 3, 4)?;
    for (p_name, p_type) in [(s_fd, 3u32), (s_buf, 5), (s_count, 1)] {
        push_u32(&mut types_buf, p_name)?;
        push_u32(&mut types_buf, p_type)?;
    }
    let s_fn_write = push_str("nilix_vfs_write")?;
    push_type_hdr(&mut types_buf, s_fn_write, BTF_KIND_FUNC, 1, 14)?;

    let type_len = types_buf.len() as u32;
    let str_len = strs.len() as u32;
    let mut blob = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    blob.try_reserve(BTF_HEADER_MIN_LEN + types_buf.len() + strs.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for b in BTF_MAGIC.to_le_bytes() {
        blob.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    blob.try_push(BTF_VERSION)
        .map_err(|_| SyscallError::ENOMEM)?;
    blob.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
    push_u32(&mut blob, BTF_HEADER_MIN_LEN as u32)?;
    push_u32(&mut blob, 0)?; // type_off
    push_u32(&mut blob, type_len)?;
    push_u32(&mut blob, type_len)?; // str_off
    push_u32(&mut blob, str_len)?;
    for &b in types_buf.as_slice() {
        blob.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    for &b in strs.as_slice() {
        blob.try_push(b).map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(blob)
}

static BPF_BTF_REGISTRY: spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<BpfBtfState>)>> =
    spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess));
static VMLINUX_BTF: spin::Mutex<Option<Arc<BpfBtfState>>> = spin::Mutex::new(None);

/// Lazily build, validate, and register the built-in kernel `vmlinux` BTF object
/// at reserved ID `VMLINUX_BTF_ID` (1). Transient allocation or registry-insertion
/// failures leave the cache empty so subsequent requests can retry cleanly.
fn ensure_vmlinux_btf_registered() -> Option<Arc<BpfBtfState>> {
    let mut cached = VMLINUX_BTF.lock();
    if let Some(ref state) = *cached {
        return Some(Arc::clone(state));
    }
    let raw = build_vmlinux_btf_blob().ok()?;
    let (info, types) = parse_and_validate_btf_blob(raw.as_slice()).ok()?;
    let state = Arc::try_new(BpfBtfState {
        id: VMLINUX_BTF_ID,
        hdr_len: info.hdr_len,
        type_off: info.type_off,
        type_len: info.type_len,
        str_off: info.str_off,
        str_len: info.str_len,
        raw,
        types,
    })
    .ok()?;
    {
        let mut reg = BPF_BTF_REGISTRY.lock();
        if !reg
            .as_slice()
            .iter()
            .any(|(id, w)| *id == VMLINUX_BTF_ID && w.strong_count() > 0)
            && reg
                .try_push((VMLINUX_BTF_ID, Arc::downgrade(&state)))
                .is_err()
        {
            return None;
        }
    }
    *cached = Some(Arc::clone(&state));
    Some(state)
}

fn register_bpf_btf_blob(raw: mm::AdmittedVec<u8>) -> Result<Arc<BpfBtfState>, SyscallError> {
    let _ = ensure_vmlinux_btf_registered();
    let (info, types) = parse_and_validate_btf_blob(raw.as_slice())?;
    let id = next_bpf_id()?;
    let state = Arc::try_new(BpfBtfState {
        id,
        hdr_len: info.hdr_len,
        type_off: info.type_off,
        type_len: info.type_len,
        str_off: info.str_off,
        str_len: info.str_len,
        raw,
        types,
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    let weak = Arc::downgrade(&state);
    loop {
        let mut pruned: [Option<(u32, alloc::sync::Weak<BpfBtfState>)>; 16] =
            core::array::from_fn(|_| None);
        let mut pruned_cnt = 0usize;
        let mut more_dead = false;
        let res = {
            let mut reg = BPF_BTF_REGISTRY.lock();
            let mut i = 0usize;
            while i < reg.len() {
                if reg.as_slice()[i].1.strong_count() == 0 {
                    if pruned_cnt < pruned.len() {
                        if let Some(dead) = reg.remove_retaining_capacity(i) {
                            pruned[pruned_cnt] = Some(dead);
                            pruned_cnt += 1;
                            continue;
                        }
                    } else {
                        more_dead = true;
                        break;
                    }
                }
                i += 1;
            }
            if more_dead {
                None
            } else if reg.len() >= BPF_MAX_BTF_OBJECTS {
                Some(Err(SyscallError::ENOSPC))
            } else {
                Some(
                    reg.try_push((id, weak.clone()))
                        .map_err(|_| SyscallError::ENOMEM),
                )
            }
        };
        drop(pruned);
        if let Some(done) = res {
            done?;
            return Ok(state);
        }
    }
}

fn lookup_bpf_btf_by_id(id: u32) -> Option<Arc<BpfBtfState>> {
    let _ = ensure_vmlinux_btf_registered();
    let reg = BPF_BTF_REGISTRY.lock();
    reg.as_slice()
        .iter()
        .find(|(bid, _)| *bid == id)
        .and_then(|(_, w)| w.upgrade())
}

fn next_bpf_btf_id(start_id: u32) -> Option<u32> {
    let _ = ensure_vmlinux_btf_registered();
    let reg = BPF_BTF_REGISTRY.lock();
    reg.as_slice()
        .iter()
        .filter(|(bid, w)| *bid > start_id && w.strong_count() > 0)
        .map(|(bid, _)| *bid)
        .min()
}

/// Bounded weak-reference registries for live BPF maps, programs, and links
/// backing `BPF_{MAP,PROG,LINK}_GET_{NEXT_ID,FD_BY_ID}`. Dead `Weak` entries are
/// pruned on insert and lookup so closing the last FD frees objects with zero leak.
static BPF_MAP_REGISTRY: spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<BpfMapState>)>> =
    spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess));
static BPF_PROG_REGISTRY: spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<BpfProgState>)>> =
    spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess));
static BPF_LINK_REGISTRY: spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<BpfLinkState>)>> =
    spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess));

fn register_weak_bpf_obj<T>(
    registry: &spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<T>)>>,
    id: u32,
    obj: &Arc<T>,
) -> Result<(), SyscallError> {
    let mut weak_opt = Some(Arc::downgrade(obj));
    let mut prepared: Option<mm::PreparedAdmittedVecCapacity<(u32, alloc::sync::Weak<T>)>> = None;
    loop {
        let mut pruned: [Option<(u32, alloc::sync::Weak<T>)>; 32] = core::array::from_fn(|_| None);
        let mut pruned_cnt = 0usize;
        let mut more_dead = false;
        let mut need_cap = 0usize;
        let mut retired_cap = None;
        let res = {
            let mut reg = registry.lock();
            let mut i = 0usize;
            while i < reg.len() {
                if reg.as_slice()[i].1.strong_count() == 0 {
                    if pruned_cnt < pruned.len() {
                        if let Some(dead) = reg.remove_retaining_capacity(i) {
                            pruned[pruned_cnt] = Some(dead);
                            pruned_cnt += 1;
                        }
                    } else {
                        more_dead = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            if more_dead {
                None
            } else if reg.len() >= BPF_MAX_LIVE_OBJECTS {
                retired_cap = reg.take_empty_capacity();
                Some(Err(SyscallError::ENOSPC))
            } else {
                let required = reg.len() + 1;
                if reg.capacity() < required {
                    if prepared.as_ref().is_some_and(|p| p.capacity() >= required) {
                        let prep = prepared.take().unwrap();
                        match reg.install_prepared_deferred(prep) {
                            Ok(old) => {
                                retired_cap = Some(old);
                                let w = weak_opt.take().unwrap();
                                let _ = reg.push_reserved((id, w));
                                Some(Ok(()))
                            }
                            Err(_) => Some(Err(SyscallError::ENOMEM)),
                        }
                    } else {
                        need_cap = required;
                        None
                    }
                } else {
                    let w = weak_opt.take().unwrap();
                    let _ = reg.push_reserved((id, w));
                    Some(Ok(()))
                }
            }
        };
        drop(pruned);
        drop(retired_cap);
        if let Some(done) = res {
            drop(weak_opt);
            drop(prepared);
            return done;
        }
        if more_dead {
            continue;
        }
        drop(prepared.take());
        let target = need_cap
            .next_power_of_two()
            .min(BPF_MAX_LIVE_OBJECTS)
            .max(need_cap);
        prepared = Some(
            mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                .map_err(|_| SyscallError::ENOMEM)?,
        );
    }
}

fn lookup_weak_bpf_obj<T>(
    registry: &spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<T>)>>,
    id: u32,
) -> Option<Arc<T>> {
    let mut pruned: [Option<(u32, alloc::sync::Weak<T>)>; 16] = core::array::from_fn(|_| None);
    let mut pruned_cnt = 0usize;
    let (found, retired_cap) = {
        let mut reg = registry.lock();
        let mut found = None;
        let mut i = 0usize;
        while i < reg.len() {
            let entry_id = reg.as_slice()[i].0;
            if entry_id == id {
                // Only upgrade the matching entry so we never drop an unrelated `Arc<T>`
                // (e.g. `BpfProgState` / `BpfLinkState`) while holding `registry.lock()`.
                if let Some(arc) = reg.as_slice()[i].1.upgrade() {
                    found = Some(arc);
                } else if pruned_cnt < pruned.len() {
                    if let Some(dead) = reg.remove_retaining_capacity(i) {
                        pruned[pruned_cnt] = Some(dead);
                    }
                }
                break;
            }
            if reg.as_slice()[i].1.strong_count() == 0 && pruned_cnt < pruned.len() {
                if let Some(dead) = reg.remove_retaining_capacity(i) {
                    pruned[pruned_cnt] = Some(dead);
                    pruned_cnt += 1;
                }
                continue;
            }
            i += 1;
        }
        let retired = reg.take_empty_capacity();
        (found, retired)
    };
    drop(pruned);
    drop(retired_cap);
    found
}

fn next_weak_bpf_id<T>(
    registry: &spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<T>)>>,
    start_id: u32,
) -> Option<u32> {
    let mut pruned: [Option<(u32, alloc::sync::Weak<T>)>; 16] = core::array::from_fn(|_| None);
    let mut pruned_cnt = 0usize;
    let (best, retired_cap) = {
        let mut reg = registry.lock();
        let mut best: Option<u32> = None;
        let mut i = 0usize;
        while i < reg.len() {
            if reg.as_slice()[i].1.strong_count() == 0 {
                if pruned_cnt < pruned.len() {
                    if let Some(dead) = reg.remove_retaining_capacity(i) {
                        pruned[pruned_cnt] = Some(dead);
                        pruned_cnt += 1;
                    }
                    continue;
                }
                i += 1;
                continue;
            }
            let id = reg.as_slice()[i].0;
            if id > start_id {
                best = Some(best.map_or(id, |b| b.min(id)));
            }
            i += 1;
        }
        let retired = reg.take_empty_capacity();
        (best, retired)
    };
    drop(pruned);
    drop(retired_cap);
    best
}

/// Standard Linux `libbpf`-compatible shared ring buffer backing for `BPF_MAP_TYPE_RINGBUF`.
///
/// Virtual `mmap` layout (`max_entries = data_pages * 4096`):
/// - Page 0 (`offset = 0`, `PROT_READ | PROT_WRITE`): consumer page (`consumer_pos: u64` at +0)
/// - Page 1 (`offset = 4096`, `PROT_READ` only): producer page (`producer_pos: u64` at +0)
/// - Pages `2 .. 2 + 2 * data_pages` (`PROT_READ` only): double-mapped contiguous data ring
pub struct BpfRingBufBacking {
    pub pages: Option<Arc<crate::fork::SharedAnonPages>>,
    cons_page_va: usize,
    prod_page_va: usize,
    data_page_vas: mm::AdmittedVec<usize>,
    hosted_buf: Option<mm::AdmittedVec<u8>>,
    pub data_size: usize,
    pub mask: usize,
    /// Kernel-private monotonic producer byte cursor (mirrored to user-visible page 1).
    prod_pos: spin::Mutex<u64>,
}

impl BpfRingBufBacking {
    fn try_new_shared(
        data_pages: usize,
        owner_cgroup: crate::cgroup::CgroupId,
    ) -> Result<Self, SyscallError> {
        if data_pages == 0 || data_pages > 256 || !data_pages.is_power_of_two() {
            return Err(SyscallError::EINVAL);
        }
        let pages = crate::fork::SharedAnonPages::try_new_ringbuf_double_mapped(
            2,
            data_pages,
            owner_cgroup,
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        let total_slots = 2 + 2 * data_pages;
        let mut all_vas: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        all_vas
            .try_reserve(total_slots)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..total_slots {
            all_vas.try_push(0usize).map_err(|_| SyscallError::ENOMEM)?;
        }
        let count = pages
            .snapshot_direct_map_vas(all_vas.as_mut_slice())
            .map_err(|_| SyscallError::ENOMEM)?;
        if count != total_slots {
            return Err(SyscallError::ENOMEM);
        }
        let cons_page_va = all_vas.as_slice()[0];
        let prod_page_va = all_vas.as_slice()[1];
        let mut data_page_vas: mm::AdmittedVec<usize> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        data_page_vas
            .try_reserve(data_pages)
            .map_err(|_| SyscallError::ENOMEM)?;
        for &va in &all_vas.as_slice()[2..2 + data_pages] {
            data_page_vas
                .try_push(va)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let data_size = data_pages * 4096;
        Ok(Self {
            pages: Some(pages),
            cons_page_va,
            prod_page_va,
            data_page_vas,
            hosted_buf: None,
            data_size,
            mask: data_size - 1,
            prod_pos: spin::Mutex::new(0),
        })
    }

    #[cfg(test)]
    fn try_new_hosted(data_size: usize) -> Result<Self, SyscallError> {
        if data_size < 16 || !data_size.is_power_of_two() {
            return Err(SyscallError::EINVAL);
        }
        // Heap-allocate [8B cons_pos][8B prod_pos][data_size bytes] (8-byte aligned).
        let buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 16 + data_size)
            .map_err(|_| SyscallError::ENOMEM)?;
        let base = buf.as_slice().as_ptr() as usize;
        Ok(Self {
            pages: None,
            cons_page_va: base,
            prod_page_va: base + 8,
            data_page_vas: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            hosted_buf: Some(buf),
            data_size,
            mask: data_size - 1,
            prod_pos: spin::Mutex::new(0),
        })
    }

    #[inline]
    fn load_cons_pos(&self) -> u64 {
        unsafe { (*(self.cons_page_va as *const AtomicU64)).load(Ordering::Acquire) }
    }

    #[inline]
    fn store_cons_pos(&self, pos: u64) {
        unsafe { (*(self.cons_page_va as *const AtomicU64)).store(pos, Ordering::Release) }
    }

    #[inline]
    fn load_prod_pos_visible(&self) -> u64 {
        unsafe { (*(self.prod_page_va as *const AtomicU64)).load(Ordering::Acquire) }
    }

    #[inline]
    fn store_prod_pos_visible(&self, pos: u64) {
        unsafe { (*(self.prod_page_va as *const AtomicU64)).store(pos, Ordering::Release) }
    }

    #[inline]
    fn data_va_at(&self, ring_off: usize) -> usize {
        let off = ring_off & self.mask;
        if let Some(ref hosted) = self.hosted_buf {
            hosted.as_slice().as_ptr() as usize + 16 + off
        } else {
            self.data_page_vas.as_slice()[off >> 12] + (off & 0xfff)
        }
    }

    fn write_ring_bytes(&self, start_pos: u64, src: &[u8]) {
        let mut remaining = src;
        let mut off = (start_pos as usize) & self.mask;
        while !remaining.is_empty() {
            let chunk = if self.hosted_buf.is_some() {
                remaining.len().min(self.data_size - off)
            } else {
                let page_rem = 4096 - (off & 0xfff);
                remaining.len().min(page_rem)
            };
            let dst = self.data_va_at(off) as *mut u8;
            // lint-repr-c-copy: allow (raw byte slice copy into ringbuf data pages)
            unsafe {
                core::ptr::copy_nonoverlapping(remaining.as_ptr(), dst, chunk);
            }
            remaining = &remaining[chunk..];
            off = (off + chunk) & self.mask;
        }
    }

    fn read_ring_bytes(&self, start_pos: u64, dst: &mut [u8]) {
        let mut remaining = dst;
        let mut off = (start_pos as usize) & self.mask;
        while !remaining.is_empty() {
            let chunk = if self.hosted_buf.is_some() {
                remaining.len().min(self.data_size - off)
            } else {
                let page_rem = 4096 - (off & 0xfff);
                remaining.len().min(page_rem)
            };
            let src = self.data_va_at(off) as *const u8;
            // lint-repr-c-copy: allow (raw byte slice copy from ringbuf data pages)
            unsafe {
                core::ptr::copy_nonoverlapping(src, remaining.as_mut_ptr(), chunk);
            }
            remaining = &mut remaining[chunk..];
            off = (off + chunk) & self.mask;
        }
    }

    /// Atomically reserve `size` payload bytes + 8-byte header (8-byte aligned) with `BUSY_BIT`.
    pub fn reserve(&self, size: u32, flags: u64) -> Option<u64> {
        if flags != 0 || size == 0 {
            return None;
        }
        let total_len = ((BPF_RINGBUF_HDR_SZ + size as usize) + 7) & !7;
        if total_len > self.data_size {
            return None;
        }
        let mut prod = self.prod_pos.lock();
        let cons = self.load_cons_pos();
        let used = prod.wrapping_sub(cons);
        if used > self.data_size as u64
            || used.saturating_add(total_len as u64) > self.data_size as u64
        {
            return None;
        }
        let rec_pos = *prod;
        let hdr_va = self.data_va_at(rec_pos as usize);
        let pg_off = (((rec_pos as usize) & self.mask) + 2 * 4096) as u32;
        unsafe {
            // Write pg_off (+4) then atomic BUSY header len (+0).
            core::ptr::write_unaligned((hdr_va + 4) as *mut u32, pg_off);
            (*(hdr_va as *const AtomicU32)).store(size | BPF_RINGBUF_BUSY_BIT, Ordering::Release);
        }
        let new_prod = rec_pos.wrapping_add(total_len as u64);
        *prod = new_prod;
        self.store_prod_pos_visible(new_prod);
        Some(rec_pos)
    }

    /// Commit payload bytes to a previously reserved record and clear `BUSY_BIT`.
    pub fn commit(&self, rec_pos: u64, data: &[u8], _flags: u64) {
        self.write_ring_bytes(rec_pos.wrapping_add(BPF_RINGBUF_HDR_SZ as u64), data);
        let hdr_va = self.data_va_at(rec_pos as usize);
        unsafe {
            (*(hdr_va as *const AtomicU32)).store(data.len() as u32, Ordering::Release);
        }
    }

    /// Mark a previously reserved record as discarded (`DISCARD_BIT`, clearing `BUSY_BIT`).
    pub fn discard(&self, rec_pos: u64, size: u32, _flags: u64) {
        let hdr_va = self.data_va_at(rec_pos as usize);
        unsafe {
            (*(hdr_va as *const AtomicU32))
                .store(size | BPF_RINGBUF_DISCARD_BIT, Ordering::Release);
        }
    }

    /// Non-blocking `try_lock`-only reserve for `#BP` / IRQ tracing eBPF (P0-1).
    pub fn reserve_irq(&self, size: u32, flags: u64) -> Option<u64> {
        if flags != 0 || size == 0 {
            return None;
        }
        let total_len = ((BPF_RINGBUF_HDR_SZ + size as usize) + 7) & !7;
        if total_len > self.data_size {
            return None;
        }
        let mut prod = self.prod_pos.try_lock()?;
        let cons = self.load_cons_pos();
        let used = prod.wrapping_sub(cons);
        if used > self.data_size as u64
            || used.saturating_add(total_len as u64) > self.data_size as u64
        {
            return None;
        }
        let rec_pos = *prod;
        let hdr_va = self.data_va_at(rec_pos as usize);
        let pg_off = (((rec_pos as usize) & self.mask) + 2 * 4096) as u32;
        unsafe {
            core::ptr::write_unaligned((hdr_va + 4) as *mut u32, pg_off);
            (*(hdr_va as *const AtomicU32)).store(size | BPF_RINGBUF_BUSY_BIT, Ordering::Release);
        }
        let new_prod = rec_pos.wrapping_add(total_len as u64);
        *prod = new_prod;
        self.store_prod_pos_visible(new_prod);
        Some(rec_pos)
    }

    /// One-shot `bpf_ringbuf_output(map, data, size, flags)` (task context).
    pub fn output(&self, data: &[u8], flags: u64) -> i64 {
        if data.is_empty() || !matches!(flags, 0 | BPF_RB_NO_WAKEUP | BPF_RB_FORCE_WAKEUP) {
            return SyscallError::EINVAL as i64;
        }
        let Some(rec_pos) = self.reserve(data.len() as u32, 0) else {
            return SyscallError::EAGAIN as i64;
        };
        self.commit(rec_pos, data, flags);
        0
    }

    /// Non-blocking `try_lock`-only `bpf_ringbuf_output` for `#BP`/IRQ tracing eBPF (P0-1).
    pub fn output_irq(&self, data: &[u8], flags: u64) -> i64 {
        if data.is_empty() || !matches!(flags, 0 | BPF_RB_NO_WAKEUP | BPF_RB_FORCE_WAKEUP) {
            return SyscallError::EINVAL as i64;
        }
        let Some(rec_pos) = self.reserve_irq(data.len() as u32, 0) else {
            return SyscallError::EAGAIN as i64;
        };
        self.commit(rec_pos, data, flags);
        0
    }

    /// Whether at least one committed (non-BUSY) record is ready for `poll`/`epoll`.
    pub fn has_unread(&self) -> bool {
        let prod = self.load_prod_pos_visible();
        let mut cons = self.load_cons_pos();
        let mut scanned = 0usize;
        while scanned < 1024 {
            if (cons & 7) != 0 {
                return false;
            }
            let avail = prod.wrapping_sub(cons);
            if avail < BPF_RINGBUF_HDR_SZ as u64 || avail > self.data_size as u64 {
                return false;
            }
            let hdr_va = self.data_va_at(cons as usize);
            let hdr_len = unsafe { (*(hdr_va as *const AtomicU32)).load(Ordering::Acquire) };
            if (hdr_len & BPF_RINGBUF_BUSY_BIT) != 0 {
                return false;
            }
            let payload_len =
                (hdr_len & !(BPF_RINGBUF_BUSY_BIT | BPF_RINGBUF_DISCARD_BIT)) as usize;
            let step = ((BPF_RINGBUF_HDR_SZ + payload_len) + 7) & !7;
            if step == 0 || step > self.data_size || (step as u64) > avail {
                return false;
            }
            if (hdr_len & BPF_RINGBUF_DISCARD_BIT) == 0 {
                return true;
            }
            cons = cons.wrapping_add(step as u64);
            scanned += 1;
        }
        false
    }

    /// Query ringbuf metrics (`bpf_ringbuf_query`).
    pub fn query(&self, flags: u64) -> u64 {
        let cons = self.load_cons_pos();
        let prod = self.load_prod_pos_visible();
        match flags {
            BPF_RB_AVAIL_DATA => prod.wrapping_sub(cons).min(self.data_size as u64),
            BPF_RB_RING_SIZE => self.data_size as u64,
            BPF_RB_CONS_POS => cons,
            BPF_RB_PROD_POS => prod,
            _ => 0,
        }
    }

    /// Consume the next non-discarded committed record (advancing `consumer_pos`).
    pub fn pop_record(&self) -> Option<mm::AdmittedVec<u8>> {
        let prod = self.load_prod_pos_visible();
        let mut cons = self.load_cons_pos();
        let mut scanned = 0usize;
        while scanned < 1024 {
            if (cons & 7) != 0 {
                return None;
            }
            let avail = prod.wrapping_sub(cons);
            if avail < BPF_RINGBUF_HDR_SZ as u64 || avail > self.data_size as u64 {
                return None;
            }
            let hdr_va = self.data_va_at(cons as usize);
            let hdr_len = unsafe { (*(hdr_va as *const AtomicU32)).load(Ordering::Acquire) };
            if (hdr_len & BPF_RINGBUF_BUSY_BIT) != 0 {
                return None;
            }
            let payload_len =
                (hdr_len & !(BPF_RINGBUF_BUSY_BIT | BPF_RINGBUF_DISCARD_BIT)) as usize;
            let step = ((BPF_RINGBUF_HDR_SZ + payload_len) + 7) & !7;
            if step == 0 || step > self.data_size || (step as u64) > avail {
                return None;
            }
            let next_cons = cons.wrapping_add(step as u64);
            if (hdr_len & BPF_RINGBUF_DISCARD_BIT) != 0 {
                cons = next_cons;
                self.store_cons_pos(cons);
                scanned += 1;
                continue;
            }
            let Ok(mut out) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, payload_len)
            else {
                return None;
            };
            self.read_ring_bytes(
                cons.wrapping_add(BPF_RINGBUF_HDR_SZ as u64),
                out.as_mut_slice(),
            );
            self.store_cons_pos(next_cons);
            return Some(out);
        }
        None
    }
}

const BPF_HASH_EMPTY: u32 = u32::MAX;
const BPF_BATCH_HINT_SLOTS: usize = 16;

/// Fast SplitMix32 finalizer for O(1) `seq -> slot` indexing in hash-family maps.
#[inline]
fn bpf_hash_seq(seq: u32) -> usize {
    let mut x = seq;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x as usize
}

/// Forward distance from `a` to `b` in the non-zero `1..=u32::MAX` sequence ring
/// (where `u32::MAX` wraps directly to `1`, skipping `0`). Never overflows `u32`.
#[inline]
fn bpf_seq_ring_dist(a: u32, b: u32) -> u32 {
    if b >= a {
        b - a
    } else {
        (u32::MAX - a) + b
    }
}

#[inline]
fn bpf_seq_inc(s: u32) -> u32 {
    if s == u32::MAX {
        1
    } else {
        s + 1
    }
}

/// Generate an independent 128-bit per-map SipHash key from the kernel CSPRNG
/// (with a monotonic counter mixed in so back-to-back maps never collide even
/// under early-boot or hosted test clocks).
fn next_bpf_hash_seed() -> [u64; 2] {
    static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);
    // lint-fetch-add: allow (monotonic u64 per-map SipHash seed salt)
    let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut raw = [0u8; 16];
    let (mut k0, mut k1) = if security::fill_random(&mut raw).is_ok() {
        (
            u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
        )
    } else {
        let now = crate::time::monotonic_ns();
        let addr_ent = (&raw as *const [u8; 16] as usize) as u64;
        (
            now.wrapping_add(0x9e37_79b9_7f4a_7c15),
            addr_ent ^ 0xbf58_476d_1ce4_e5b9,
        )
    };
    let mix = |mut x: u64| -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    k0 ^= mix(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    k1 ^= mix(seq.wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0x517c_c1b7_2722_0a95);
    [k0, k1]
}

/// Keyed SipHash-1-3 PRF for DoS-resistant O(1) eBPF hash-map indexing (`#441`).
#[inline]
fn bpf_hash_key(seed: [u64; 2], key: &[u8]) -> u64 {
    #[inline(always)]
    fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
        *v0 = v0.wrapping_add(*v1);
        *v1 = v1.rotate_left(13);
        *v1 ^= *v0;
        *v0 = v0.rotate_left(32);
        *v2 = v2.wrapping_add(*v3);
        *v3 = v3.rotate_left(16);
        *v3 ^= *v2;
        *v0 = v0.wrapping_add(*v3);
        *v3 = v3.rotate_left(21);
        *v3 ^= *v0;
        *v2 = v2.wrapping_add(*v1);
        *v1 = v1.rotate_left(17);
        *v1 ^= *v2;
        *v2 = v2.rotate_left(32);
    }

    let (k0, k1) = (seed[0], seed[1]);
    let mut v0 = 0x736f_6d65_7073_6575u64 ^ k0;
    let mut v1 = 0x646f_7261_6e64_6f6du64 ^ k1;
    let mut v2 = 0x6c79_6765_6e65_7261u64 ^ k0;
    let mut v3 = 0x7465_6462_7974_6573u64 ^ k1;

    let mut chunks = key.chunks_exact(8);
    for chunk in &mut chunks {
        let m = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    let rem = chunks.remainder();
    let mut b = ((key.len() & 0xff) as u64) << 56;
    for (i, &byte) in rem.iter().enumerate() {
        b |= u64::from(byte) << (i * 8);
    }
    v3 ^= b;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= b;

    v2 ^= 0xff;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);

    v0 ^ v1 ^ v2 ^ v3
}

#[derive(Debug)]
pub struct BpfMapEntry {
    pub key: mm::AdmittedVec<u8>,
    pub val: mm::AdmittedVec<u8>,
    pub seq: u32,
    pub lru_prev: u32,
    pub lru_next: u32,
    pub iter_prev: u32,
    pub iter_next: u32,
}

impl BpfMapEntry {
    #[inline]
    pub fn new(key: mm::AdmittedVec<u8>, val: mm::AdmittedVec<u8>) -> Self {
        Self {
            key,
            val,
            seq: 0,
            lru_prev: BPF_HASH_EMPTY,
            lru_next: BPF_HASH_EMPTY,
            iter_prev: BPF_HASH_EMPTY,
            iter_next: BPF_HASH_EMPTY,
        }
    }
}

/// Backing storage for `BpfMapState` entries with O(1) open-addressing `key -> pos`
/// and `seq -> pos` indices (for hash-family maps), an intrusive O(1) doubly-linked
/// LRU list, and a separate intrusive O(1) `seq`-ordered iteration list so both
/// `BPF_MAP_GET_NEXT_KEY` and interleaved `BPF_MAP_LOOKUP_BATCH` walks remain O(1)
/// and stable across `swap_remove` deletions, rollover, and LRU promotions.
pub struct BpfMapEntries {
    pub items: mm::AdmittedVec<BpfMapEntry>,
    pub hash_index: mm::AdmittedVec<u32>,
    pub hash_seed: [u64; 2],
    pub seq_index: mm::AdmittedVec<u32>,
    pub lru_head: u32,
    pub lru_tail: u32,
    pub iter_head: u32,
    pub iter_tail: u32,
    pub next_seq: u32,
    pub min_valid_seq: Option<u32>,
    pub batch_hints: [u32; BPF_BATCH_HINT_SLOTS],
    pub batch_hint_cursor: usize,
}

impl BpfMapEntries {
    pub fn new() -> Self {
        Self {
            items: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            hash_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            hash_seed: next_bpf_hash_seed(),
            seq_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            lru_head: BPF_HASH_EMPTY,
            lru_tail: BPF_HASH_EMPTY,
            iter_head: BPF_HASH_EMPTY,
            iter_tail: BPF_HASH_EMPTY,
            next_seq: 1,
            min_valid_seq: None,
            batch_hints: [BPF_HASH_EMPTY; BPF_BATCH_HINT_SLOTS],
            batch_hint_cursor: 0,
        }
    }

    pub fn from_items(items: mm::AdmittedVec<BpfMapEntry>) -> Self {
        Self {
            items,
            hash_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            hash_seed: next_bpf_hash_seed(),
            seq_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            lru_head: BPF_HASH_EMPTY,
            lru_tail: BPF_HASH_EMPTY,
            iter_head: BPF_HASH_EMPTY,
            iter_tail: BPF_HASH_EMPTY,
            next_seq: 1,
            min_valid_seq: None,
            batch_hints: [BPF_HASH_EMPTY; BPF_BATCH_HINT_SLOTS],
            batch_hint_cursor: 0,
        }
    }

    #[inline]
    fn hash_key(&self, key: &[u8]) -> u64 {
        bpf_hash_key(self.hash_seed, key)
    }

    #[inline]
    fn record_batch_hint(&mut self, next_pos: u32) {
        if next_pos == BPF_HASH_EMPTY {
            return;
        }
        if self.batch_hints.contains(&next_pos) {
            return;
        }
        let slot = self.batch_hint_cursor % BPF_BATCH_HINT_SLOTS;
        self.batch_hints[slot] = next_pos;
        self.batch_hint_cursor = (slot + 1) % BPF_BATCH_HINT_SLOTS;
    }

    /// Allocate the next logical sequence number in the non-zero `1..=u32::MAX` ring.
    /// Ordinary `u32::MAX -> 1` rollover does NOT renumber existing entries, preserving
    /// every outstanding batch cursor's relative order seamlessly. Only if the oldest
    /// live entry approaches half the 32-bit ring (~2^31 inserts) are live entries
    /// compacted starting at `self.next_seq` so no surviving entry can be skipped.
    fn alloc_seq(&mut self) -> u32 {
        if self.iter_head != BPF_HASH_EMPTY {
            let oldest = self.items.as_slice()[self.iter_head as usize].seq;
            if bpf_seq_ring_dist(oldest, self.next_seq) >= 0x7fff_fff0 {
                let boundary = self.next_seq;
                let mut cur = self.iter_head;
                let mut seq = boundary;
                while cur != BPF_HASH_EMPTY {
                    let idx = cur as usize;
                    let entry = &mut self.items.as_mut_slice()[idx];
                    entry.seq = seq;
                    seq = bpf_seq_inc(seq);
                    cur = entry.iter_next;
                }
                self.next_seq = seq;
                self.min_valid_seq = Some(boundary);
                self.batch_hints.fill(BPF_HASH_EMPTY);
                self.rebuild_seq_index();
            }
        }
        let s = self.next_seq;
        self.next_seq = bpf_seq_inc(s);
        if let Some(min_seq) = self.min_valid_seq {
            let min_age = bpf_seq_ring_dist(min_seq, self.next_seq);
            if min_age == 0 || min_age >= 0x8000_0000 {
                self.min_valid_seq = None;
            }
        }
        s
    }

    #[inline]
    fn required_hash_buckets(min_items: usize) -> usize {
        min_items.saturating_mul(2).next_power_of_two().max(8)
    }

    fn find_hash_pos(&self, key: &[u8]) -> Option<usize> {
        let m = self.hash_index.len();
        if m == 0 {
            return None;
        }
        let mask = m - 1;
        let mut slot = (self.hash_key(key) as usize) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.hash_index.as_slice()[slot];
            if idx == BPF_HASH_EMPTY {
                return None;
            }
            let pos = idx as usize;
            if self.items.as_slice()[pos].key.as_slice() == key {
                return Some(pos);
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
        None
    }

    fn find_pos(&self, is_array_like: bool, is_hash_family: bool, key: &[u8]) -> Option<usize> {
        if is_array_like {
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]) as usize;
            if let Some(entry) = self.items.as_slice().get(idx) {
                if entry.key.as_slice() == key {
                    return Some(idx);
                }
            }
            return self
                .items
                .as_slice()
                .iter()
                .position(|e| e.key.as_slice() == key);
        }
        if is_hash_family {
            return self.find_hash_pos(key);
        }
        self.items
            .as_slice()
            .iter()
            .position(|e| e.key.as_slice() == key)
    }

    fn hash_insert_pos(&mut self, pos: usize) {
        let m = self.hash_index.len();
        if m == 0 {
            return;
        }
        let mask = m - 1;
        let mut slot = (self.hash_key(self.items.as_slice()[pos].key.as_slice()) as usize) & mask;
        let mut steps = 0usize;
        while steps < m {
            if self.hash_index.as_slice()[slot] == BPF_HASH_EMPTY {
                self.hash_index.as_mut_slice()[slot] = pos as u32;
                return;
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
    }

    fn rebuild_hash_index(&mut self) {
        self.hash_index.as_mut_slice().fill(BPF_HASH_EMPTY);
        for pos in 0..self.items.len() {
            self.hash_insert_pos(pos);
        }
    }

    fn hash_remove_pos(&mut self, key_hash: u64, target_pos: usize) {
        let m = self.hash_index.len();
        if m == 0 {
            return;
        }
        let mask = m - 1;
        let mut hole = (key_hash as usize) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.hash_index.as_slice()[hole];
            if idx == BPF_HASH_EMPTY {
                return;
            }
            if idx == target_pos as u32 {
                break;
            }
            hole = (hole + 1) & mask;
            steps += 1;
        }
        if steps >= m {
            return;
        }
        let mut cur = (hole + 1) & mask;
        loop {
            let entry_idx = self.hash_index.as_slice()[cur];
            if entry_idx == BPF_HASH_EMPTY {
                self.hash_index.as_mut_slice()[hole] = BPF_HASH_EMPTY;
                break;
            }
            let ideal = (self.hash_key(self.items.as_slice()[entry_idx as usize].key.as_slice())
                as usize)
                & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cur {
                self.hash_index.as_mut_slice()[hole] = entry_idx;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    fn hash_update_pos(&mut self, key_hash: u64, old_pos: usize, new_pos: usize) {
        let m = self.hash_index.len();
        if m == 0 {
            return;
        }
        let mask = m - 1;
        let mut slot = (key_hash as usize) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.hash_index.as_slice()[slot];
            if idx == BPF_HASH_EMPTY {
                return;
            }
            if idx == old_pos as u32 {
                self.hash_index.as_mut_slice()[slot] = new_pos as u32;
                return;
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
    }

    fn find_seq_pos(&self, seq: u32) -> Option<usize> {
        let m = self.seq_index.len();
        if m == 0 || seq == 0 {
            return None;
        }
        let mask = m - 1;
        let mut slot = bpf_hash_seq(seq) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.seq_index.as_slice()[slot];
            if idx == BPF_HASH_EMPTY {
                return None;
            }
            let pos = idx as usize;
            if self.items.as_slice()[pos].seq == seq {
                return Some(pos);
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
        None
    }

    fn seq_insert_pos(&mut self, pos: usize) {
        let m = self.seq_index.len();
        if m == 0 {
            return;
        }
        let seq = self.items.as_slice()[pos].seq;
        if seq == 0 {
            return;
        }
        let mask = m - 1;
        let mut slot = bpf_hash_seq(seq) & mask;
        let mut steps = 0usize;
        while steps < m {
            if self.seq_index.as_slice()[slot] == BPF_HASH_EMPTY {
                self.seq_index.as_mut_slice()[slot] = pos as u32;
                return;
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
    }

    fn rebuild_seq_index(&mut self) {
        self.seq_index.as_mut_slice().fill(BPF_HASH_EMPTY);
        for pos in 0..self.items.len() {
            self.seq_insert_pos(pos);
        }
    }

    fn seq_remove_pos(&mut self, seq: u32, target_pos: usize) {
        let m = self.seq_index.len();
        if m == 0 || seq == 0 {
            return;
        }
        let mask = m - 1;
        let mut hole = bpf_hash_seq(seq) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.seq_index.as_slice()[hole];
            if idx == BPF_HASH_EMPTY {
                return;
            }
            if idx == target_pos as u32 {
                break;
            }
            hole = (hole + 1) & mask;
            steps += 1;
        }
        if steps >= m {
            return;
        }
        let mut cur = (hole + 1) & mask;
        loop {
            let entry_idx = self.seq_index.as_slice()[cur];
            if entry_idx == BPF_HASH_EMPTY {
                self.seq_index.as_mut_slice()[hole] = BPF_HASH_EMPTY;
                break;
            }
            let ideal = bpf_hash_seq(self.items.as_slice()[entry_idx as usize].seq) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cur {
                self.seq_index.as_mut_slice()[hole] = entry_idx;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    fn seq_update_pos(&mut self, seq: u32, old_pos: usize, new_pos: usize) {
        let m = self.seq_index.len();
        if m == 0 || seq == 0 {
            return;
        }
        let mask = m - 1;
        let mut slot = bpf_hash_seq(seq) & mask;
        let mut steps = 0usize;
        while steps < m {
            let idx = self.seq_index.as_slice()[slot];
            if idx == BPF_HASH_EMPTY {
                return;
            }
            if idx == old_pos as u32 {
                self.seq_index.as_mut_slice()[slot] = new_pos as u32;
                return;
            }
            slot = (slot + 1) & mask;
            steps += 1;
        }
    }

    fn lru_push_tail(&mut self, pos: usize) {
        let pos_u32 = pos as u32;
        let old_tail = self.lru_tail;
        let slice = self.items.as_mut_slice();
        slice[pos].lru_prev = old_tail;
        slice[pos].lru_next = BPF_HASH_EMPTY;
        if old_tail != BPF_HASH_EMPTY {
            slice[old_tail as usize].lru_next = pos_u32;
        } else {
            self.lru_head = pos_u32;
        }
        self.lru_tail = pos_u32;
    }

    fn lru_unlink(&mut self, pos: usize) {
        let slice = self.items.as_mut_slice();
        let prev = slice[pos].lru_prev;
        let next = slice[pos].lru_next;
        slice[pos].lru_prev = BPF_HASH_EMPTY;
        slice[pos].lru_next = BPF_HASH_EMPTY;
        if prev != BPF_HASH_EMPTY {
            slice[prev as usize].lru_next = next;
        } else if self.lru_head == pos as u32 {
            self.lru_head = next;
        }
        if next != BPF_HASH_EMPTY {
            slice[next as usize].lru_prev = prev;
        } else if self.lru_tail == pos as u32 {
            self.lru_tail = prev;
        }
    }

    fn lru_move_to_tail(&mut self, pos: usize) {
        if self.lru_tail == pos as u32 {
            return;
        }
        self.lru_unlink(pos);
        self.lru_push_tail(pos);
    }

    fn lru_relocate(&mut self, old_pos: usize, new_pos: usize) {
        let old_u32 = old_pos as u32;
        let new_u32 = new_pos as u32;
        let slice = self.items.as_mut_slice();
        let prev = slice[old_pos].lru_prev;
        let next = slice[old_pos].lru_next;
        if prev != BPF_HASH_EMPTY {
            slice[prev as usize].lru_next = new_u32;
        } else if self.lru_head == old_u32 {
            self.lru_head = new_u32;
        }
        if next != BPF_HASH_EMPTY {
            slice[next as usize].lru_prev = new_u32;
        } else if self.lru_tail == old_u32 {
            self.lru_tail = new_u32;
        }
    }

    fn iter_push_tail(&mut self, pos: usize) {
        let pos_u32 = pos as u32;
        let old_tail = self.iter_tail;
        let slice = self.items.as_mut_slice();
        slice[pos].iter_prev = old_tail;
        slice[pos].iter_next = BPF_HASH_EMPTY;
        if old_tail != BPF_HASH_EMPTY {
            slice[old_tail as usize].iter_next = pos_u32;
        } else {
            self.iter_head = pos_u32;
        }
        self.iter_tail = pos_u32;
    }

    fn iter_unlink(&mut self, pos: usize) {
        let slice = self.items.as_mut_slice();
        let prev = slice[pos].iter_prev;
        let next = slice[pos].iter_next;
        slice[pos].iter_prev = BPF_HASH_EMPTY;
        slice[pos].iter_next = BPF_HASH_EMPTY;
        if prev != BPF_HASH_EMPTY {
            slice[prev as usize].iter_next = next;
        } else if self.iter_head == pos as u32 {
            self.iter_head = next;
        }
        if next != BPF_HASH_EMPTY {
            slice[next as usize].iter_prev = prev;
        } else if self.iter_tail == pos as u32 {
            self.iter_tail = prev;
        }
    }

    fn iter_move_to_tail(&mut self, pos: usize) {
        if self.iter_tail == pos as u32 {
            return;
        }
        self.iter_unlink(pos);
        self.iter_push_tail(pos);
    }

    fn iter_relocate(&mut self, old_pos: usize, new_pos: usize) {
        let old_u32 = old_pos as u32;
        let new_u32 = new_pos as u32;
        let slice = self.items.as_mut_slice();
        let prev = slice[old_pos].iter_prev;
        let next = slice[old_pos].iter_next;
        if prev != BPF_HASH_EMPTY {
            slice[prev as usize].iter_next = new_u32;
        } else if self.iter_head == old_u32 {
            self.iter_head = new_u32;
        }
        if next != BPF_HASH_EMPTY {
            slice[next as usize].iter_prev = new_u32;
        } else if self.iter_tail == old_u32 {
            self.iter_tail = new_u32;
        }
    }

    fn next_hash_key_pos(&self, cur_key: Option<&[u8]>) -> Option<usize> {
        let idx = match cur_key {
            None => self.iter_head,
            Some(ck) => match self.find_hash_pos(ck) {
                Some(pos) => self.items.as_slice()[pos].iter_next,
                None => self.iter_head,
            },
        };
        if idx == BPF_HASH_EMPTY {
            None
        } else {
            Some(idx as usize)
        }
    }

    /// Find the first entry in `iter` order strictly newer than `cursor` in the
    /// `1..=u32::MAX` sequence ring. Uses O(1) `seq_index` lookup whenever `cursor`
    /// is still live (supporting arbitrarily many interleaved readers with zero prefix
    /// scans) and falls back to `BPF_BATCH_HINT_SLOTS` independent validated hints when
    /// `cursor` was deleted before scanning from `iter_head`.
    fn next_hash_batch_pos(&mut self, cursor: u32) -> Result<Option<usize>, SyscallError> {
        if cursor != 0 {
            let cursor_age = bpf_seq_ring_dist(cursor, self.next_seq);
            // Reject future or >2^31-stale cursors as retryable instead of falsely returning EOF.
            if cursor_age == 0 || cursor_age >= 0x8000_0000 {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(min_seq) = self.min_valid_seq {
                let min_age = bpf_seq_ring_dist(min_seq, self.next_seq);
                if min_age == 0 || min_age >= 0x8000_0000 {
                    self.min_valid_seq = None;
                } else if cursor_age > min_age {
                    return Err(SyscallError::EAGAIN);
                }
            }
        }
        if self.iter_head == BPF_HASH_EMPTY {
            self.batch_hints.fill(BPF_HASH_EMPTY);
            return Ok(None);
        }
        if cursor == 0 {
            let head = self.iter_head as usize;
            let next = self.items.as_slice()[head].iter_next;
            self.record_batch_hint(next);
            return Ok(Some(head));
        }
        let cursor_age = bpf_seq_ring_dist(cursor, self.next_seq);
        if self.iter_tail != BPF_HASH_EMPTY
            && bpf_seq_ring_dist(
                self.items.as_slice()[self.iter_tail as usize].seq,
                self.next_seq,
            ) >= cursor_age
        {
            return Ok(None);
        }
        // Fast path 1 (O(1)): `cursor` is still live -> jump directly to its `iter_next`.
        if let Some(cur_pos) = self.find_seq_pos(cursor) {
            let next = self.items.as_slice()[cur_pos].iter_next;
            if next == BPF_HASH_EMPTY {
                return Ok(None);
            }
            let next_idx = next as usize;
            let after_next = self.items.as_slice()[next_idx].iter_next;
            self.record_batch_hint(after_next);
            return Ok(Some(next_idx));
        }
        // Fast path 2 (O(1)): `cursor` was deleted -> check independent active-cursor hints.
        let len = self.items.len();
        for i in 0..BPF_BATCH_HINT_SLOTS {
            let h = self.batch_hints[i];
            if h != BPF_HASH_EMPTY && (h as usize) < len {
                let hint = h as usize;
                let slice = self.items.as_slice();
                let entry = &slice[hint];
                if bpf_seq_ring_dist(entry.seq, self.next_seq) < cursor_age
                    && (entry.iter_prev == BPF_HASH_EMPTY
                        || bpf_seq_ring_dist(slice[entry.iter_prev as usize].seq, self.next_seq)
                            >= cursor_age)
                {
                    let next = entry.iter_next;
                    self.batch_hints[i] = next;
                    return Ok(Some(hint));
                }
            }
        }
        let mut cur = self.iter_head;
        while cur != BPF_HASH_EMPTY {
            let idx = cur as usize;
            let (seq, next) = {
                let entry = &self.items.as_slice()[idx];
                (entry.seq, entry.iter_next)
            };
            if bpf_seq_ring_dist(seq, self.next_seq) < cursor_age {
                self.record_batch_hint(next);
                return Ok(Some(idx));
            }
            cur = next;
        }
        Ok(None)
    }

    /// O(1) indexed hash-entry removal via swap-remove with deferred drops.
    fn swap_remove_hash_at(
        &mut self,
        pos: usize,
        is_lru: bool,
    ) -> (
        Option<BpfMapEntry>,
        Option<mm::RetiredAdmittedVecCapacity<BpfMapEntry>>,
        mm::AdmittedVec<u32>,
        mm::AdmittedVec<u32>,
    ) {
        let last = self.items.len() - 1;
        let (pos_hash, pos_seq, pos_next) = {
            let entry = &self.items.as_slice()[pos];
            (
                self.hash_key(entry.key.as_slice()),
                entry.seq,
                entry.iter_next,
            )
        };
        self.hash_remove_pos(pos_hash, pos);
        self.seq_remove_pos(pos_seq, pos);
        for h in &mut self.batch_hints {
            if *h == pos as u32 {
                *h = pos_next;
            }
        }
        self.iter_unlink(pos);
        if is_lru {
            self.lru_unlink(pos);
        }
        if pos != last {
            let (last_hash, last_seq) = {
                let entry = &self.items.as_slice()[last];
                (self.hash_key(entry.key.as_slice()), entry.seq)
            };
            self.hash_update_pos(last_hash, last, pos);
            self.seq_update_pos(last_seq, last, pos);
            self.iter_relocate(last, pos);
            for h in &mut self.batch_hints {
                if *h == last as u32 {
                    *h = pos as u32;
                }
            }
            if is_lru {
                self.lru_relocate(last, pos);
            }
            self.items.as_mut_slice().swap(pos, last);
        }
        let removed = self.items.remove_retaining_capacity(last);
        let retired_cap = self.items.take_empty_capacity();
        let (retired_idx, retired_seq_idx) = if self.items.is_empty() {
            self.batch_hints.fill(BPF_HASH_EMPTY);
            (
                core::mem::replace(
                    &mut self.hash_index,
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                ),
                core::mem::replace(
                    &mut self.seq_index,
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                ),
            )
        } else {
            (
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
        };
        (removed, retired_cap, retired_idx, retired_seq_idx)
    }
}

pub struct BpfMapState {
    pub id: u32,
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
    pub map_flags: u32,
    pub name: [u8; 16],
    /// Number of per-CPU slots stored per value (`1` for non-per-CPU maps).
    pub num_cpus: u32,
    /// User reference count (open `BpfMapFile` FDs + bpffs pins). Dropping to 0
    /// clears `prog_slots` on `BPF_MAP_TYPE_PROG_ARRAY` to break self-tail-call cycles.
    pub uref: AtomicUsize,
    /// Pinned `prog_type` for `BPF_MAP_TYPE_PROG_ARRAY` (`0` until first program bound/inserted).
    pub owner_prog_type: AtomicU32,
    /// Network namespace ID in which this map was created (enforced for `DEVMAP`).
    pub owner_net_ns_id: u64,
    /// Permanently frozen via `BPF_MAP_FREEZE` (blocks all userspace mutations with `EPERM`).
    pub frozen: AtomicBool,
    pub entries: spin::Mutex<BpfMapEntries>,
    pub prog_slots: spin::Mutex<mm::AdmittedVec<Option<Arc<BpfProgState>>>>,
    pub ringbuf: spin::Once<BpfRingBufBacking>,
    pub ringbuf_bytes: AtomicU64,
}

impl BpfMapState {
    #[inline]
    pub fn is_percpu(&self) -> bool {
        matches!(
            self.map_type,
            BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_PERCPU_ARRAY
        )
    }

    #[inline]
    pub fn is_array_like(&self) -> bool {
        matches!(
            self.map_type,
            BPF_MAP_TYPE_ARRAY
                | BPF_MAP_TYPE_PERCPU_ARRAY
                | BPF_MAP_TYPE_DEVMAP
                | BPF_MAP_TYPE_CPUMAP
        )
    }

    #[inline]
    pub fn is_hash_family(&self) -> bool {
        matches!(
            self.map_type,
            BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_LRU_HASH
        )
    }

    /// Total byte width of a stored map value (including per-CPU 8-byte stride padding).
    #[inline]
    pub fn storage_val_size(&self) -> usize {
        if self.is_percpu() {
            bpf_percpu_stride(self.value_size) * (self.num_cpus.max(1) as usize)
        } else {
            self.value_size as usize
        }
    }

    #[inline]
    pub fn inc_uref(&self) {
        let _ = self
            .uref
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            });
    }

    /// Decrement user reference count; on `1 -> 0`, clear `PROG_ARRAY` slots outside the lock
    /// so self-referential tail-call programs can never leak `Arc` cycles (zero-allocation drain).
    pub fn dec_uref(&self) {
        let prev = self
            .uref
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_sub(1)
            })
            .unwrap_or(0);
        if prev == 1 && self.map_type == BPF_MAP_TYPE_PROG_ARRAY {
            loop {
                let mut batch: [Option<Arc<BpfProgState>>; 16] = [const { None }; 16];
                let mut count = 0usize;
                {
                    let mut slots = self.prog_slots.lock();
                    for slot in slots.as_mut_slice().iter_mut() {
                        if slot.is_some() {
                            batch[count] = slot.take();
                            count += 1;
                            if count == batch.len() {
                                break;
                            }
                        }
                    }
                }
                if count == 0 {
                    break;
                }
                drop(batch);
            }
        }
    }

    /// Read-only compatibility check for `owner_prog_type` without latching (P2-3).
    pub fn check_prog_type_compat(&self, prog_type: u32) -> Result<(), SyscallError> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY || prog_type == 0 {
            return Ok(());
        }
        let existing = self.owner_prog_type.load(Ordering::Acquire);
        if existing == 0 || existing == prog_type {
            Ok(())
        } else {
            Err(SyscallError::EINVAL)
        }
    }

    /// Pin or validate `owner_prog_type` on a `BPF_MAP_TYPE_PROG_ARRAY`.
    pub fn check_or_pin_prog_type(&self, prog_type: u32) -> Result<(), SyscallError> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY || prog_type == 0 {
            return Ok(());
        }
        match self.owner_prog_type.compare_exchange(
            0,
            prog_type,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(existing) if existing == prog_type => Ok(()),
            Err(_) => Err(SyscallError::EINVAL),
        }
    }

    #[inline]
    pub fn is_frozen(&self) -> bool {
        self.frozen.load(Ordering::Acquire)
    }

    /// Permanently freeze this map against userspace mutations (`BPF_MAP_FREEZE`),
    /// serializing against in-flight userspace writers via the map's backing lock.
    /// Returns `EOPNOTSUPP` for `RINGBUF` (consumer position lives in shared writable
    /// mmap pages) and `EBUSY` if already frozen (matching Linux `map_freeze`).
    pub fn freeze(&self) -> Result<(), SyscallError> {
        if self.map_type == BPF_MAP_TYPE_RINGBUF {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if self.map_type == BPF_MAP_TYPE_PROG_ARRAY {
            let _slots = self.prog_slots.lock();
            if self.frozen.swap(true, Ordering::AcqRel) {
                return Err(SyscallError::EBUSY);
            }
        } else {
            let _entries = self.entries.lock();
            if self.frozen.swap(true, Ordering::AcqRel) {
                return Err(SyscallError::EBUSY);
            }
        }
        Ok(())
    }

    /// Update a `BPF_MAP_TYPE_PROG_ARRAY` slot at `index` with `prog`, dropping any
    /// displaced program strictly outside `self.prog_slots.lock()`.
    pub fn update_prog_slot(
        &self,
        index: u32,
        prog: Arc<BpfProgState>,
        flags: u64,
    ) -> Result<(), SyscallError> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY || flags > BPF_EXIST {
            return Err(SyscallError::EINVAL);
        }
        if index >= self.max_entries {
            return Err(SyscallError::E2BIG);
        }
        let old = {
            let mut slots = self.prog_slots.lock();
            // Prevent TOCTOU cycle leak when the last user map FD/pin concurrently
            // drops `uref` 1 -> 0 and drains `prog_slots` (P1-2).
            if self.uref.load(Ordering::Acquire) == 0 {
                return Err(SyscallError::EBADF);
            }
            if self.frozen.load(Ordering::Acquire) {
                return Err(SyscallError::EPERM);
            }
            let slot = slots
                .as_mut_slice()
                .get_mut(index as usize)
                .ok_or(SyscallError::E2BIG)?;
            if flags == BPF_NOEXIST && slot.is_some() {
                return Err(SyscallError::EEXIST);
            }
            if flags == BPF_EXIST && slot.is_none() {
                return Err(SyscallError::ENOENT);
            }
            self.check_or_pin_prog_type(prog.prog_type)?;
            slot.replace(prog)
        };
        drop(old);
        Ok(())
    }

    /// Delete a `BPF_MAP_TYPE_PROG_ARRAY` slot at `index`.
    pub fn delete_prog_slot(&self, index: u32) -> Result<(), SyscallError> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY {
            return Err(SyscallError::EINVAL);
        }
        if index >= self.max_entries {
            return Err(SyscallError::ENOENT);
        }
        let old = {
            let mut slots = self.prog_slots.lock();
            if self.frozen.load(Ordering::Acquire) {
                return Err(SyscallError::EPERM);
            }
            slots
                .as_mut_slice()
                .get_mut(index as usize)
                .and_then(Option::take)
        };
        let existed = old.is_some();
        drop(old);
        if existed {
            Ok(())
        } else {
            Err(SyscallError::ENOENT)
        }
    }

    /// Lookup the stored program ID in a `BPF_MAP_TYPE_PROG_ARRAY` slot.
    pub fn lookup_prog_slot_id(&self, index: u32) -> Option<u32> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY || index >= self.max_entries {
            return None;
        }
        let slots = self.prog_slots.lock();
        slots
            .as_slice()
            .get(index as usize)
            .and_then(|s| s.as_ref())
            .map(|p| p.id)
    }

    /// Pop the oldest queued record from a `BPF_MAP_TYPE_RINGBUF` map without
    /// deallocating heap capacity while holding `entries.lock()`.
    pub fn ringbuf_pop(&self) -> Option<mm::AdmittedVec<u8>> {
        if self.map_type != BPF_MAP_TYPE_RINGBUF {
            return None;
        }
        if let Some(rb) = self.ringbuf.get() {
            return rb.pop_record();
        }
        let (popped, retired_cap) = {
            let mut entries = self.entries.lock();
            let item = entries.items.remove_retaining_capacity(0);
            if let Some(ref entry) = item {
                let len = entry.val.len() as u64;
                let _ =
                    self.ringbuf_bytes
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                            Some(cur.saturating_sub(len))
                        });
            }
            let retired = entries.items.take_empty_capacity();
            (item, retired)
        };
        drop(retired_cap);
        popped.map(|entry| {
            drop(entry.key);
            entry.val
        })
    }

    /// Copy the full stored value (including all per-CPU slots for `PERCPU_*` maps)
    /// for userspace `BPF_MAP_LOOKUP_ELEM`.
    fn lookup_full_copy(&self, key: &[u8], out: &mut [u8]) -> bool {
        if key.len() != self.key_size as usize
            || out.len() != self.storage_val_size()
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return false;
        }
        if self.is_array_like() {
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]);
            if idx >= self.max_entries {
                return false;
            }
        }
        let mut entries = self.entries.lock();
        if let Some(pos) = entries.find_pos(self.is_array_like(), self.is_hash_family(), key) {
            out.copy_from_slice(entries.items.as_slice()[pos].val.as_slice());
            if self.map_type == BPF_MAP_TYPE_LRU_HASH {
                entries.lru_move_to_tail(pos);
            }
            true
        } else if self.is_array_like() {
            out.fill(0);
            true
        } else {
            false
        }
    }

    /// Atomically look up `key`, copy its full stored value into `out`, and
    /// remove the entry from a hash map (`BPF_MAP_LOOKUP_AND_DELETE_ELEM`).
    /// Drops removed buffers strictly outside `self.entries.lock()`.
    fn lookup_and_delete_full_copy(&self, key: &[u8], out: &mut [u8]) -> Result<(), SyscallError> {
        if !self.is_hash_family() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if key.len() != self.key_size as usize || out.len() != self.storage_val_size() {
            return Err(SyscallError::EINVAL);
        }
        let is_lru = self.map_type == BPF_MAP_TYPE_LRU_HASH;
        let (removed, retired_cap, retired_idx, retired_seq_idx) = {
            let mut entries = self.entries.lock();
            if self.frozen.load(Ordering::Acquire) {
                return Err(SyscallError::EPERM);
            }
            let Some(pos) = entries.find_hash_pos(key) else {
                return Err(SyscallError::ENOENT);
            };
            out.copy_from_slice(entries.items.as_slice()[pos].val.as_slice());
            entries.swap_remove_hash_at(pos, is_lru)
        };
        drop(removed);
        drop(retired_cap);
        drop(retired_idx);
        drop(retired_seq_idx);
        Ok(())
    }

    /// Fetch the next entry for `BPF_MAP_LOOKUP_BATCH` / `BPF_MAP_LOOKUP_AND_DELETE_BATCH`
    /// starting at opaque `cursor`, copying `(key_out, val_out)` and returning `Ok(Some(next_cursor))`
    /// or `Ok(None)` once the map is exhausted.
    fn batch_lookup_step(
        &self,
        cursor: u32,
        delete: bool,
        key_out: &mut [u8],
        val_out: &mut [u8],
    ) -> Result<Option<u32>, SyscallError> {
        if self.map_type == BPF_MAP_TYPE_RINGBUF {
            return Err(SyscallError::EINVAL);
        }
        if key_out.len() != self.key_size as usize || val_out.len() != self.storage_val_size() {
            return Err(SyscallError::EINVAL);
        }
        if delete {
            if !self.is_hash_family() {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let is_lru = self.map_type == BPF_MAP_TYPE_LRU_HASH;
            let (entry_seq, removed, retired_cap, retired_idx, retired_seq_idx) = {
                let mut entries = self.entries.lock();
                if self.frozen.load(Ordering::Acquire) {
                    return Err(SyscallError::EPERM);
                }
                let Some(pos) = entries.next_hash_batch_pos(cursor)? else {
                    return Ok(None);
                };
                let entry = &entries.items.as_slice()[pos];
                let seq = entry.seq;
                key_out.copy_from_slice(entry.key.as_slice());
                val_out.copy_from_slice(entry.val.as_slice());
                let (removed, retired_cap, retired_idx, retired_seq_idx) =
                    entries.swap_remove_hash_at(pos, is_lru);
                (seq, removed, retired_cap, retired_idx, retired_seq_idx)
            };
            drop(removed);
            drop(retired_cap);
            drop(retired_idx);
            drop(retired_seq_idx);
            return Ok(Some(entry_seq));
        }

        if self.map_type == BPF_MAP_TYPE_PROG_ARRAY {
            let mut idx = cursor;
            while idx < self.max_entries {
                if let Some(pid) = self.lookup_prog_slot_id(idx) {
                    key_out.copy_from_slice(&idx.to_ne_bytes());
                    val_out.copy_from_slice(&pid.to_ne_bytes());
                    return Ok(Some(idx.saturating_add(1)));
                }
                idx = idx.saturating_add(1);
            }
            return Ok(None);
        }

        if self.is_array_like() {
            if cursor >= self.max_entries {
                return Ok(None);
            }
            let kbytes = cursor.to_ne_bytes();
            key_out.copy_from_slice(&kbytes);
            let entries = self.entries.lock();
            if let Some(pos) = entries.find_pos(true, false, &kbytes) {
                val_out.copy_from_slice(entries.items.as_slice()[pos].val.as_slice());
            } else {
                val_out.fill(0);
            }
            return Ok(Some(cursor.saturating_add(1)));
        }

        // Hash-family non-deleting batch lookup: walk `seq`-ordered `iter` chain so
        // cursor progress stays stable across rollover, LRU promotions, and `swap_remove`.
        let mut entries = self.entries.lock();
        let Some(pos) = entries.next_hash_batch_pos(cursor)? else {
            return Ok(None);
        };
        let entry = &entries.items.as_slice()[pos];
        key_out.copy_from_slice(entry.key.as_slice());
        val_out.copy_from_slice(entry.val.as_slice());
        Ok(Some(entry.seq))
    }

    /// Update or insert a map entry using detached prepare/publish so zero heap
    /// allocations or deallocations happen while holding `self.entries.lock()`.
    fn update_owned(
        &self,
        key_owned: mm::AdmittedVec<u8>,
        val_owned: mm::AdmittedVec<u8>,
        flags: u64,
        check_frozen: bool,
    ) -> Result<(), SyscallError> {
        if flags > BPF_EXIST
            || key_owned.len() != self.key_size as usize
            || val_owned.len() != self.storage_val_size()
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return Err(SyscallError::EINVAL);
        }
        let is_array = self.is_array_like();
        let is_hash = self.is_hash_family();
        let is_lru = self.map_type == BPF_MAP_TYPE_LRU_HASH;
        if is_array {
            if flags == BPF_NOEXIST {
                return Err(SyscallError::EEXIST);
            }
            let idx = u32::from_ne_bytes([
                key_owned.as_slice()[0],
                key_owned.as_slice()[1],
                key_owned.as_slice()[2],
                key_owned.as_slice()[3],
            ]);
            if idx >= self.max_entries {
                return Err(SyscallError::E2BIG);
            }
        }
        let mut key_opt = Some(key_owned);
        let mut val_opt = Some(val_owned);
        let mut prepared: Option<mm::PreparedAdmittedVecCapacity<BpfMapEntry>> = None;
        let mut prepared_index: Option<mm::AdmittedVec<u32>> = None;
        let mut prepared_seq_index: Option<mm::AdmittedVec<u32>> = None;
        loop {
            let mut drop_key: Option<mm::AdmittedVec<u8>> = None;
            let mut drop_val: Option<mm::AdmittedVec<u8>> = None;
            let mut retired_cap = None;
            let mut retired_index: Option<mm::AdmittedVec<u32>> = None;
            let mut retired_seq_index: Option<mm::AdmittedVec<u32>> = None;
            let mut need_cap = 0usize;
            let mut need_buckets = 0usize;
            let res = {
                let mut entries = self.entries.lock();
                if check_frozen && self.frozen.load(Ordering::Acquire) {
                    Some(Err(SyscallError::EPERM))
                } else {
                    let key_bytes = key_opt.as_ref().unwrap().as_slice();
                    let existing_pos = entries.find_pos(is_array, is_hash, key_bytes);
                    if let Some(pos) = existing_pos {
                        if flags == BPF_NOEXIST {
                            Some(Err(SyscallError::EEXIST))
                        } else {
                            let new_val = val_opt.take().unwrap();
                            drop_val = Some(core::mem::replace(
                                &mut entries.items.as_mut_slice()[pos].val,
                                new_val,
                            ));
                            if is_lru {
                                entries.lru_move_to_tail(pos);
                            }
                            Some(Ok(()))
                        }
                    } else if flags == BPF_EXIST && !is_array {
                        Some(Err(SyscallError::ENOENT))
                    } else if entries.items.len() >= self.max_entries as usize {
                        if is_lru && !entries.items.is_empty() {
                            let evict_pos = if entries.lru_head != BPF_HASH_EMPTY {
                                entries.lru_head as usize
                            } else {
                                0
                            };
                            // Allocate `new_seq` before snapshotting/removing `old_seq` so
                            // any compaction rebuild of `seq_index` completes before victim removal.
                            let new_seq = entries.alloc_seq();
                            let (old_hash, old_seq, old_next) = {
                                let slot = &entries.items.as_slice()[evict_pos];
                                (
                                    entries.hash_key(slot.key.as_slice()),
                                    slot.seq,
                                    slot.iter_next,
                                )
                            };
                            entries.hash_remove_pos(old_hash, evict_pos);
                            entries.seq_remove_pos(old_seq, evict_pos);
                            for h in &mut entries.batch_hints {
                                if *h == evict_pos as u32 {
                                    *h = old_next;
                                }
                            }
                            entries.lru_move_to_tail(evict_pos);
                            entries.iter_move_to_tail(evict_pos);
                            let k = key_opt.take().unwrap();
                            let v = val_opt.take().unwrap();
                            let slot = &mut entries.items.as_mut_slice()[evict_pos];
                            slot.seq = new_seq;
                            drop_key = Some(core::mem::replace(&mut slot.key, k));
                            drop_val = Some(core::mem::replace(&mut slot.val, v));
                            entries.hash_insert_pos(evict_pos);
                            entries.seq_insert_pos(evict_pos);
                            Some(Ok(()))
                        } else {
                            Some(Err(SyscallError::E2BIG))
                        }
                    } else {
                        let required = entries.items.len() + 1;
                        let req_buckets = if is_hash {
                            BpfMapEntries::required_hash_buckets(required)
                        } else {
                            0
                        };
                        let cap_ok = entries.items.capacity() >= required
                            || prepared.as_ref().is_some_and(|p| p.capacity() >= required);
                        let idx_ok = !is_hash
                            || (entries.hash_index.len() >= req_buckets
                                && entries.seq_index.len() >= req_buckets)
                            || (prepared_index
                                .as_ref()
                                .is_some_and(|v| v.len() >= req_buckets)
                                && prepared_seq_index
                                    .as_ref()
                                    .is_some_and(|v| v.len() >= req_buckets));
                        if !cap_ok || !idx_ok {
                            if !cap_ok {
                                need_cap = required;
                            }
                            if !idx_ok {
                                need_buckets = req_buckets;
                            }
                            None
                        } else {
                            if entries.items.capacity() < required {
                                let prep = prepared.take().unwrap();
                                match entries.items.install_prepared_deferred(prep) {
                                    Ok(old) => retired_cap = Some(old),
                                    Err(_) => {
                                        // Should never fail since cap_ok checked >= required.
                                        need_cap = required;
                                    }
                                }
                            }
                            if need_cap != 0 {
                                Some(Err(SyscallError::ENOMEM))
                            } else {
                                if is_hash
                                    && (entries.hash_index.len() < req_buckets
                                        || entries.seq_index.len() < req_buckets)
                                {
                                    let new_idx = prepared_index.take().unwrap();
                                    let new_seq_idx = prepared_seq_index.take().unwrap();
                                    let old_idx =
                                        core::mem::replace(&mut entries.hash_index, new_idx);
                                    let old_seq_idx =
                                        core::mem::replace(&mut entries.seq_index, new_seq_idx);
                                    entries.rebuild_hash_index();
                                    entries.rebuild_seq_index();
                                    retired_index = Some(old_idx);
                                    retired_seq_index = Some(old_seq_idx);
                                }
                                let new_pos = entries.items.len();
                                let new_seq = if is_hash { entries.alloc_seq() } else { 0 };
                                let k = key_opt.take().unwrap();
                                let v = val_opt.take().unwrap();
                                let mut entry = BpfMapEntry::new(k, v);
                                entry.seq = new_seq;
                                let _ = entries.items.push_reserved(entry);
                                if is_hash {
                                    entries.hash_insert_pos(new_pos);
                                    entries.seq_insert_pos(new_pos);
                                    entries.iter_push_tail(new_pos);
                                }
                                if is_lru {
                                    entries.lru_push_tail(new_pos);
                                }
                                Some(Ok(()))
                            }
                        }
                    }
                }
            };
            drop(drop_key);
            drop(drop_val);
            drop(retired_cap);
            drop(retired_index);
            drop(retired_seq_index);
            if let Some(done) = res {
                drop(key_opt);
                drop(val_opt);
                drop(prepared);
                drop(prepared_index);
                drop(prepared_seq_index);
                return done;
            }
            if need_cap > 0 {
                drop(prepared.take());
                let target = need_cap
                    .next_power_of_two()
                    .min(self.max_entries as usize)
                    .max(need_cap);
                prepared = Some(
                    mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                        .map_err(|_| SyscallError::ENOMEM)?,
                );
            }
            if need_buckets > 0 {
                drop(prepared_index.take());
                drop(prepared_seq_index.take());
                let mut vec: mm::AdmittedVec<u32> =
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                let mut seq_vec: mm::AdmittedVec<u32> =
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                vec.try_reserve(need_buckets)
                    .map_err(|_| SyscallError::ENOMEM)?;
                seq_vec
                    .try_reserve(need_buckets)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for _ in 0..need_buckets {
                    vec.try_push(BPF_HASH_EMPTY)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    seq_vec
                        .try_push(BPF_HASH_EMPTY)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                prepared_index = Some(vec);
                prepared_seq_index = Some(seq_vec);
            }
        }
    }

    /// Stores the 8-byte words of `val` that differ from `orig` in an existing
    /// entry. Single bytes would mix two integers: 254 + 2 and 254 + 1 at the same
    /// time would give 511.
    fn merge_value(
        &self,
        entries: &mut BpfMapEntries,
        key: &[u8],
        cpu_id: u32,
        orig: &[u8],
        val: &[u8],
    ) -> Result<(), SyscallError> {
        let vsz = self.value_size as usize;
        if key.len() != self.key_size as usize
            || val.len() != vsz
            || orig.len() != vsz
            || !(self.is_array_like() || self.is_hash_family())
        {
            return Err(SyscallError::EINVAL);
        }
        let pos = entries
            .find_pos(self.is_array_like(), self.is_hash_family(), key)
            .ok_or(SyscallError::ENOENT)?;
        let off = if self.is_percpu() {
            cpu_id as usize % self.num_cpus.max(1) as usize * bpf_percpu_stride(self.value_size)
        } else {
            0
        };
        let stored = &mut entries.items.as_mut_slice()[pos].val.as_mut_slice()[off..off + vsz];
        for ((to, new), old) in stored.chunks_mut(8).zip(val.chunks(8)).zip(orig.chunks(8)) {
            if new != old {
                to.copy_from_slice(new);
            }
        }
        Ok(())
    }

    /// Update ONLY `cpu_id`'s slice inside a `PERCPU_HASH` or `PERCPU_ARRAY` map entry
    /// (called from inside eBPF programs via `bpf_map_update_elem` / lookup writeback).
    fn update_percpu_slot(
        &self,
        key: &[u8],
        cpu_id: u32,
        val: &[u8],
        flags: u64,
    ) -> Result<(), SyscallError> {
        if !self.is_percpu()
            || flags > BPF_EXIST
            || key.len() != self.key_size as usize
            || val.len() != self.value_size as usize
        {
            return Err(SyscallError::EINVAL);
        }
        let is_array = self.map_type == BPF_MAP_TYPE_PERCPU_ARRAY;
        let is_hash = self.map_type == BPF_MAP_TYPE_PERCPU_HASH;
        if is_array {
            if flags == BPF_NOEXIST {
                return Err(SyscallError::EEXIST);
            }
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]);
            if idx >= self.max_entries {
                return Err(SyscallError::E2BIG);
            }
        }
        let ncpus = self.num_cpus.max(1) as usize;
        let cpu_idx = (cpu_id as usize) % ncpus;
        let stride = bpf_percpu_stride(self.value_size);
        let slot_off = cpu_idx * stride;
        let vsz = self.value_size as usize;

        {
            let mut entries = self.entries.lock();
            if let Some(pos) = entries.find_pos(is_array, is_hash, key) {
                if flags == BPF_NOEXIST {
                    return Err(SyscallError::EEXIST);
                }
                entries.items.as_mut_slice()[pos].val.as_mut_slice()[slot_off..slot_off + vsz]
                    .copy_from_slice(val);
                return Ok(());
            }
            if flags == BPF_EXIST && is_hash {
                return Err(SyscallError::ENOENT);
            }
        }

        let key_owned = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, key)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut full_val =
            mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, self.storage_val_size())
                .map_err(|_| SyscallError::ENOMEM)?;
        full_val.as_mut_slice()[slot_off..slot_off + vsz].copy_from_slice(val);

        let mut key_opt = Some(key_owned);
        let mut val_opt = Some(full_val);
        let mut prepared: Option<mm::PreparedAdmittedVecCapacity<BpfMapEntry>> = None;
        let mut prepared_index: Option<mm::AdmittedVec<u32>> = None;
        let mut prepared_seq_index: Option<mm::AdmittedVec<u32>> = None;
        loop {
            let mut retired_cap = None;
            let mut retired_index: Option<mm::AdmittedVec<u32>> = None;
            let mut retired_seq_index: Option<mm::AdmittedVec<u32>> = None;
            let mut need_cap = 0usize;
            let mut need_buckets = 0usize;
            let res = {
                let mut entries = self.entries.lock();
                if let Some(pos) = entries.find_pos(is_array, is_hash, key) {
                    if flags == BPF_NOEXIST {
                        Some(Err(SyscallError::EEXIST))
                    } else {
                        entries.items.as_mut_slice()[pos].val.as_mut_slice()
                            [slot_off..slot_off + vsz]
                            .copy_from_slice(val);
                        Some(Ok(()))
                    }
                } else if flags == BPF_EXIST && is_hash {
                    Some(Err(SyscallError::ENOENT))
                } else if entries.items.len() >= self.max_entries as usize {
                    Some(Err(SyscallError::E2BIG))
                } else {
                    let required = entries.items.len() + 1;
                    let req_buckets = if is_hash {
                        BpfMapEntries::required_hash_buckets(required)
                    } else {
                        0
                    };
                    let cap_ok = entries.items.capacity() >= required
                        || prepared.as_ref().is_some_and(|p| p.capacity() >= required);
                    let idx_ok = !is_hash
                        || (entries.hash_index.len() >= req_buckets
                            && entries.seq_index.len() >= req_buckets)
                        || (prepared_index
                            .as_ref()
                            .is_some_and(|v| v.len() >= req_buckets)
                            && prepared_seq_index
                                .as_ref()
                                .is_some_and(|v| v.len() >= req_buckets));
                    if !cap_ok || !idx_ok {
                        if !cap_ok {
                            need_cap = required;
                        }
                        if !idx_ok {
                            need_buckets = req_buckets;
                        }
                        None
                    } else {
                        if entries.items.capacity() < required {
                            let prep = prepared.take().unwrap();
                            match entries.items.install_prepared_deferred(prep) {
                                Ok(old) => retired_cap = Some(old),
                                Err(_) => need_cap = required,
                            }
                        }
                        if need_cap != 0 {
                            Some(Err(SyscallError::ENOMEM))
                        } else {
                            if is_hash
                                && (entries.hash_index.len() < req_buckets
                                    || entries.seq_index.len() < req_buckets)
                            {
                                let new_idx = prepared_index.take().unwrap();
                                let new_seq_idx = prepared_seq_index.take().unwrap();
                                let old_idx = core::mem::replace(&mut entries.hash_index, new_idx);
                                let old_seq_idx =
                                    core::mem::replace(&mut entries.seq_index, new_seq_idx);
                                entries.rebuild_hash_index();
                                entries.rebuild_seq_index();
                                retired_index = Some(old_idx);
                                retired_seq_index = Some(old_seq_idx);
                            }
                            let new_pos = entries.items.len();
                            let new_seq = if is_hash { entries.alloc_seq() } else { 0 };
                            let mut entry =
                                BpfMapEntry::new(key_opt.take().unwrap(), val_opt.take().unwrap());
                            entry.seq = new_seq;
                            let _ = entries.items.push_reserved(entry);
                            if is_hash {
                                entries.hash_insert_pos(new_pos);
                                entries.seq_insert_pos(new_pos);
                                entries.iter_push_tail(new_pos);
                            }
                            Some(Ok(()))
                        }
                    }
                }
            };
            drop(retired_cap);
            drop(retired_index);
            drop(retired_seq_index);
            if let Some(done) = res {
                drop(key_opt);
                drop(val_opt);
                drop(prepared);
                drop(prepared_index);
                drop(prepared_seq_index);
                return done;
            }
            if need_cap > 0 {
                drop(prepared.take());
                let target = need_cap
                    .next_power_of_two()
                    .min(self.max_entries as usize)
                    .max(need_cap);
                prepared = Some(
                    mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                        .map_err(|_| SyscallError::ENOMEM)?,
                );
            }
            if need_buckets > 0 {
                drop(prepared_index.take());
                drop(prepared_seq_index.take());
                let mut vec: mm::AdmittedVec<u32> =
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                let mut seq_vec: mm::AdmittedVec<u32> =
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
                vec.try_reserve(need_buckets)
                    .map_err(|_| SyscallError::ENOMEM)?;
                seq_vec
                    .try_reserve(need_buckets)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for _ in 0..need_buckets {
                    vec.try_push(BPF_HASH_EMPTY)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    seq_vec
                        .try_push(BPF_HASH_EMPTY)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                prepared_index = Some(vec);
                prepared_seq_index = Some(seq_vec);
            }
        }
    }

    /// Delete a key from a `HASH`/`PERCPU_HASH`/`LRU_HASH` map in O(1) via indexed
    /// swap-remove with deferred drops strictly outside `self.entries.lock()`.
    fn delete_key_res(&self, key: &[u8], check_frozen: bool) -> Result<(), SyscallError> {
        if !self.is_hash_family() || key.len() != self.key_size as usize {
            return Err(SyscallError::EINVAL);
        }
        let is_lru = self.map_type == BPF_MAP_TYPE_LRU_HASH;
        let (removed, retired_cap, retired_idx, retired_seq_idx) = {
            let mut entries = self.entries.lock();
            if check_frozen && self.frozen.load(Ordering::Acquire) {
                return Err(SyscallError::EPERM);
            }
            let Some(pos) = entries.find_hash_pos(key) else {
                return Err(SyscallError::ENOENT);
            };
            entries.swap_remove_hash_at(pos, is_lru)
        };
        drop(removed);
        drop(retired_cap);
        drop(retired_idx);
        drop(retired_seq_idx);
        Ok(())
    }

    /// Return the successor key for `BPF_MAP_GET_NEXT_KEY` on hash-family maps using
    /// the stable intrusive iteration list (unaffected by LRU promotion or swap-remove).
    fn next_key_copy(&self, cur_key: Option<&[u8]>, out: &mut [u8]) -> bool {
        if out.len() != self.key_size as usize {
            return false;
        }
        let entries = self.entries.lock();
        let target_idx = if self.is_hash_family() {
            entries.next_hash_key_pos(cur_key)
        } else {
            match cur_key {
                None => (!entries.items.is_empty()).then_some(0),
                Some(ck) => match entries.find_pos(self.is_array_like(), false, ck) {
                    Some(pos) => (pos + 1 < entries.items.len()).then_some(pos + 1),
                    None => (!entries.items.is_empty()).then_some(0),
                },
            }
        };
        if let Some(entry) = target_idx.and_then(|idx| entries.items.as_slice().get(idx)) {
            out.copy_from_slice(entry.key.as_slice());
            true
        } else {
            false
        }
    }
}

/// Wrapper stored in `bpffs` for pinned maps so bpffs pins hold a user reference (`uref`)
/// keeping `BPF_MAP_TYPE_PROG_ARRAY` slots alive while pinned and clearing on unlink.
struct PinnedBpfMap {
    state: Arc<BpfMapState>,
}

impl PinnedBpfMap {
    fn new(state: Arc<BpfMapState>) -> Self {
        state.inc_uref();
        Self { state }
    }
}

impl Drop for PinnedBpfMap {
    fn drop(&mut self) {
        self.state.dec_uref();
    }
}

/// Defense-in-depth wrapper enforcing `BPF_F_RDONLY` / `BPF_F_WRONLY` FD access
/// rights on maps bound into eBPF programs.
struct RestrictedBpfMapRuntime {
    inner: Arc<BpfMapState>,
    can_read: bool,
    can_write: bool,
}

impl crate::ebpf::BpfMapRuntime for RestrictedBpfMapRuntime {
    fn map_id(&self) -> u32 {
        self.inner.id
    }

    fn can_write(&self) -> bool {
        self.can_write
    }

    fn map_type(&self) -> u32 {
        self.inner.map_type
    }

    fn key_size(&self) -> u32 {
        self.inner.key_size
    }

    fn value_size(&self) -> u32 {
        self.inner.value_size
    }

    fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool {
        if !self.can_read {
            return false;
        }
        self.inner.lookup_copy(key, out)
    }

    fn lookup_copy_cpu(&self, key: &[u8], cpu_id: u32, out: &mut [u8]) -> bool {
        if !self.can_read {
            return false;
        }
        self.inner.lookup_copy_cpu(key, cpu_id, out)
    }

    fn update_copy(&self, key: &[u8], val: &[u8], flags: u64) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.update_copy(key, val, flags)
    }

    fn update_copy_cpu(&self, key: &[u8], cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.update_copy_cpu(key, cpu_id, val, flags)
    }

    fn delete_key(&self, key: &[u8]) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.delete_key(key)
    }

    fn lookup_tail_call(&self, index: u32) -> Option<Arc<dyn crate::ebpf::BpfTailCallTarget>> {
        if !self.can_read {
            return None;
        }
        self.inner.lookup_tail_call(index)
    }

    fn ringbuf_output(&self, data: &[u8], flags: u64) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.ringbuf_output(data, flags)
    }

    fn ringbuf_reserve(&self, size: u32, flags: u64) -> Option<u64> {
        if !self.can_write {
            return None;
        }
        self.inner.ringbuf_reserve(size, flags)
    }

    fn ringbuf_commit(&self, rec_pos: u64, data: &[u8], flags: u64) {
        if self.can_write {
            self.inner.ringbuf_commit(rec_pos, data, flags);
        }
    }

    fn ringbuf_discard(&self, rec_pos: u64, size: u32, flags: u64) {
        if self.can_write {
            self.inner.ringbuf_discard(rec_pos, size, flags);
        }
    }

    fn ringbuf_query(&self, flags: u64) -> u64 {
        if !self.can_read {
            return 0;
        }
        self.inner.ringbuf_query(flags)
    }

    fn lookup_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, out: &mut [u8]) -> bool {
        if !self.can_read {
            return false;
        }
        self.inner.lookup_copy_cpu_irq(key, cpu_id, out)
    }

    fn update_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.update_copy_cpu_irq(key, cpu_id, val, flags)
    }

    fn delete_key_irq(&self, key: &[u8]) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.delete_key_irq(key)
    }

    fn write_back(&self, key: &[u8], cpu_id: u32, orig: &[u8], val: &[u8]) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.write_back(key, cpu_id, orig, val)
    }

    fn write_back_irq(&self, key: &[u8], cpu_id: u32, orig: &[u8], val: &[u8]) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.write_back_irq(key, cpu_id, orig, val)
    }

    fn ringbuf_output_irq(&self, data: &[u8], flags: u64) -> i64 {
        if !self.can_write {
            return SyscallError::EPERM as i64;
        }
        self.inner.ringbuf_output_irq(data, flags)
    }

    fn ringbuf_reserve_irq(&self, size: u32, flags: u64) -> Option<u64> {
        if !self.can_write {
            return None;
        }
        self.inner.ringbuf_reserve_irq(size, flags)
    }

    fn ringbuf_commit_irq(&self, rec_pos: u64, data: &[u8], flags: u64) {
        if self.can_write {
            self.inner.ringbuf_commit_irq(rec_pos, data, flags);
        }
    }

    fn ringbuf_discard_irq(&self, rec_pos: u64, size: u32, flags: u64) {
        if self.can_write {
            self.inner.ringbuf_discard_irq(rec_pos, size, flags);
        }
    }
}

pub struct BpfMapFile {
    pub state: Arc<BpfMapState>,
    pub can_read: bool,
    pub can_write: bool,
}

impl BpfMapFile {
    pub fn new(state: Arc<BpfMapState>, can_read: bool, can_write: bool) -> Self {
        state.inc_uref();
        Self {
            state,
            can_read,
            can_write,
        }
    }
}

impl Drop for BpfMapFile {
    fn drop(&mut self) {
        self.state.dec_uref();
    }
}

/// Extract `(Arc<BpfMapState>, can_read, owner_cgroup)` under `Process` lock for
/// `mmap(2)` on a `BPF_MAP_TYPE_RINGBUF` file descriptor.
pub(super) fn extract_bpf_ringbuf_for_mmap(
    proc: &crate::process::Process,
    fd: i32,
) -> Option<(Arc<BpfMapState>, bool, crate::cgroup::CgroupId)> {
    let fd_obj = proc.get_fd(fd)?;
    let mf = fd_obj.as_any().downcast_ref::<BpfMapFile>()?;
    if mf.state.map_type != BPF_MAP_TYPE_RINGBUF {
        return None;
    }
    Some((Arc::clone(&mf.state), mf.can_read, proc.cgroup_id))
}

/// Validate Linux `libbpf` `BPF_MAP_TYPE_RINGBUF` `mmap(2)` parameters and return
/// `(SharedAnonPages, page_offset)` strictly outside `Process` lock.
///
/// Exact Linux `kernel/bpf/ringbuf.c` mapping rules:
/// - `offset == 0, len == 4096`: consumer page (`PROT_READ` or `PROT_READ | PROT_WRITE`).
/// - `offset == 4096, len == 4096 + max_entries` or `4096 + 2 * max_entries`:
///   producer page + (double-mapped) data ring — strictly READ-ONLY (`PROT_WRITE` -> `EPERM`).
pub(super) fn init_bpf_ringbuf_mmap_backing(
    state: &Arc<BpfMapState>,
    can_read: bool,
    owner_cgroup: crate::cgroup::CgroupId,
    offset: u64,
    length_aligned: usize,
    is_shared: bool,
    prot: i32,
) -> Result<(Arc<crate::fork::SharedAnonPages>, usize), SyscallError> {
    if state.map_type != BPF_MAP_TYPE_RINGBUF || !can_read {
        return Err(SyscallError::EPERM);
    }
    if !is_shared || (prot & PROT_EXEC) != 0 || (offset & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let max_entries = state.max_entries as usize;
    let data_pages = max_entries / 4096;
    let is_write = (prot & PROT_WRITE) != 0;
    let page_offset = (offset / 4096) as usize;

    match (page_offset, length_aligned) {
        (0, 4096) => {}
        (1, len) if len == 4096 + max_entries || len == 4096 + 2 * max_entries => {
            if is_write {
                return Err(SyscallError::EPERM);
            }
        }
        (0, len) if len == 8192 + max_entries || len == 8192 + 2 * max_entries => {
            if is_write {
                return Err(SyscallError::EPERM);
            }
        }
        _ => return Err(SyscallError::EINVAL),
    }

    let rb = state
        .ringbuf
        .try_call_once(|| BpfRingBufBacking::try_new_shared(data_pages, owner_cgroup))?;
    let pages = rb.pages.as_ref().ok_or(SyscallError::EINVAL)?;
    Ok((Arc::clone(pages), page_offset))
}

impl crate::process::FileOps for BpfMapFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self::new(
            Arc::clone(&self.state),
            self.can_read,
            self.can_write,
        )))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "bpf_map"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id as u64, 0o100600))
    }

    fn try_poll_ready_fast(&self, events: u16) -> Option<u16> {
        if self.state.map_type != BPF_MAP_TYPE_RINGBUF {
            return None;
        }
        let ready = if self
            .state
            .ringbuf
            .get()
            .is_some_and(BpfRingBufBacking::has_unread)
        {
            (crate::poll::POLLIN | crate::poll::POLLRDNORM) as u16
        } else {
            0
        };
        Some(ready & events)
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        if self.state.map_type != BPF_MAP_TYPE_RINGBUF {
            return crate::poll::PollArm::AlwaysReady;
        }
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let weak = alloc::sync::Weak::from_raw(ptr as *const BpfMapState);
            let status = if let Some(state) = weak.upgrade() {
                crate::poll::PollStatus {
                    readable: state
                        .ringbuf
                        .get()
                        .is_some_and(BpfRingBufBacking::has_unread),
                    writable: false,
                    hup: false,
                    err: false,
                    rdhup: false,
                }
            } else {
                crate::poll::PollStatus {
                    readable: false,
                    writable: false,
                    hup: true,
                    err: false,
                    rdhup: false,
                }
            };
            let _ = alloc::sync::Weak::into_raw(weak);
            status
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let weak = alloc::sync::Weak::from_raw(ptr as *const BpfMapState);
            let cloned = weak.clone();
            let _ = alloc::sync::Weak::into_raw(weak);
            alloc::sync::Weak::into_raw(cloned) as *const ()
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Weak::from_raw(ptr as *const BpfMapState));
        }
        let raw = alloc::sync::Weak::into_raw(Arc::downgrade(&self.state)) as *const ();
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
            wait_key: None,
        }
    }
}

impl crate::ebpf::BpfMapRuntime for BpfMapState {
    fn map_id(&self) -> u32 {
        self.id
    }

    fn can_write(&self) -> bool {
        true
    }

    fn map_type(&self) -> u32 {
        self.map_type
    }

    fn key_size(&self) -> u32 {
        self.key_size
    }

    fn value_size(&self) -> u32 {
        self.value_size
    }

    fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool {
        self.lookup_copy_cpu(key, 0, out)
    }

    fn lookup_copy_cpu(&self, key: &[u8], cpu_id: u32, out: &mut [u8]) -> bool {
        if key.len() != self.key_size as usize
            || out.len() != self.value_size as usize
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return false;
        }
        if self.is_array_like() {
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]);
            if idx >= self.max_entries {
                return false;
            }
        }
        let mut entries = self.entries.lock();
        if let Some(pos) = entries.find_pos(self.is_array_like(), self.is_hash_family(), key) {
            if self.is_percpu() {
                let ncpus = self.num_cpus.max(1) as usize;
                let cpu_idx = (cpu_id as usize) % ncpus;
                let stride = bpf_percpu_stride(self.value_size);
                let off = cpu_idx * stride;
                let vsz = self.value_size as usize;
                out.copy_from_slice(&entries.items.as_slice()[pos].val.as_slice()[off..off + vsz]);
            } else {
                out.copy_from_slice(entries.items.as_slice()[pos].val.as_slice());
            }
            if self.map_type == BPF_MAP_TYPE_LRU_HASH {
                entries.lru_move_to_tail(pos);
            }
            true
        } else if self.is_array_like() {
            out.fill(0);
            true
        } else {
            false
        }
    }

    fn update_copy(&self, key: &[u8], val: &[u8], flags: u64) -> i64 {
        self.update_copy_cpu(key, 0, val, flags)
    }

    fn update_copy_cpu(&self, key: &[u8], cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        if self.is_percpu() {
            return match self.update_percpu_slot(key, cpu_id, val, flags) {
                Ok(()) => 0,
                Err(e) => e as i64,
            };
        }
        if flags > BPF_EXIST
            || key.len() != self.key_size as usize
            || val.len() != self.value_size as usize
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return SyscallError::EINVAL as i64;
        }
        let Ok(key_owned) = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, key)
        else {
            return SyscallError::ENOMEM as i64;
        };
        let Ok(val_owned) = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, val)
        else {
            return SyscallError::ENOMEM as i64;
        };
        match self.update_owned(key_owned, val_owned, flags, false) {
            Ok(()) => 0,
            Err(e) => e as i64,
        }
    }

    fn delete_key(&self, key: &[u8]) -> i64 {
        match self.delete_key_res(key, false) {
            Ok(()) => 0,
            Err(e) => e as i64,
        }
    }

    fn lookup_tail_call(&self, index: u32) -> Option<Arc<dyn crate::ebpf::BpfTailCallTarget>> {
        if self.map_type != BPF_MAP_TYPE_PROG_ARRAY || index >= self.max_entries {
            return None;
        }
        let slots = self.prog_slots.lock();
        slots
            .as_slice()
            .get(index as usize)
            .and_then(|s| s.as_ref())
            .map(|p| Arc::clone(p) as Arc<dyn crate::ebpf::BpfTailCallTarget>)
    }

    fn ringbuf_output(&self, data: &[u8], flags: u64) -> i64 {
        if self.map_type != BPF_MAP_TYPE_RINGBUF {
            return SyscallError::EINVAL as i64;
        }
        if let Some(rb) = self.ringbuf.get() {
            return rb.output(data, flags);
        }
        if data.is_empty() || !matches!(flags, 0 | BPF_RB_NO_WAKEUP | BPF_RB_FORCE_WAKEUP) {
            return SyscallError::EINVAL as i64;
        }
        let Ok(payload) = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, data)
        else {
            return SyscallError::ENOMEM as i64;
        };
        let mut payload_opt = Some(payload);
        let mut prepared: Option<mm::PreparedAdmittedVecCapacity<BpfMapEntry>> = None;
        loop {
            let mut retired_cap = None;
            let mut need_cap = 0usize;
            let res = {
                let mut entries = self.entries.lock();
                let cur_bytes = self.ringbuf_bytes.load(Ordering::Acquire);
                let new_bytes = cur_bytes.saturating_add(data.len() as u64);
                if entries.items.len() >= BPF_RINGBUF_MAX_RECORDS
                    || new_bytes > self.max_entries as u64
                {
                    Some(SyscallError::EAGAIN as i64)
                } else {
                    let required = entries.items.len() + 1;
                    if entries.items.capacity() < required {
                        if prepared.as_ref().is_some_and(|p| p.capacity() >= required) {
                            let prep = prepared.take().unwrap();
                            match entries.items.install_prepared_deferred(prep) {
                                Ok(old) => {
                                    retired_cap = Some(old);
                                    let p = payload_opt.take().unwrap();
                                    let _ = entries.items.push_reserved(BpfMapEntry::new(
                                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                                        p,
                                    ));
                                    self.ringbuf_bytes.store(new_bytes, Ordering::Release);
                                    Some(0)
                                }
                                Err(_) => Some(SyscallError::ENOMEM as i64),
                            }
                        } else {
                            need_cap = required;
                            None
                        }
                    } else {
                        let p = payload_opt.take().unwrap();
                        let _ = entries.items.push_reserved(BpfMapEntry::new(
                            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                            p,
                        ));
                        self.ringbuf_bytes.store(new_bytes, Ordering::Release);
                        Some(0)
                    }
                }
            };
            drop(retired_cap);
            if let Some(rc) = res {
                drop(payload_opt);
                drop(prepared);
                return rc;
            }
            drop(prepared.take());
            let target = need_cap
                .next_power_of_two()
                .min(BPF_RINGBUF_MAX_RECORDS)
                .max(need_cap);
            let Ok(prep) =
                mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
            else {
                drop(payload_opt);
                return SyscallError::ENOMEM as i64;
            };
            prepared = Some(prep);
        }
    }

    fn ringbuf_reserve(&self, size: u32, flags: u64) -> Option<u64> {
        if self.map_type != BPF_MAP_TYPE_RINGBUF {
            return None;
        }
        self.ringbuf.get()?.reserve(size, flags)
    }

    fn ringbuf_commit(&self, rec_pos: u64, data: &[u8], flags: u64) {
        if let Some(rb) = self.ringbuf.get() {
            rb.commit(rec_pos, data, flags);
        }
    }

    fn ringbuf_discard(&self, rec_pos: u64, size: u32, flags: u64) {
        if let Some(rb) = self.ringbuf.get() {
            rb.discard(rec_pos, size, flags);
        }
    }

    fn ringbuf_query(&self, flags: u64) -> u64 {
        self.ringbuf.get().map_or(0, |rb| rb.query(flags))
    }

    fn lookup_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, out: &mut [u8]) -> bool {
        if key.len() != self.key_size as usize
            || out.len() != self.value_size as usize
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return false;
        }
        if self.is_array_like() {
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]);
            if idx >= self.max_entries {
                return false;
            }
        }
        let Some(entries) = self.entries.try_lock() else {
            return false;
        };
        if let Some(pos) = entries.find_pos(self.is_array_like(), self.is_hash_family(), key) {
            if self.is_percpu() {
                let ncpus = self.num_cpus.max(1) as usize;
                let cpu_idx = (cpu_id as usize) % ncpus;
                let stride = bpf_percpu_stride(self.value_size);
                let off = cpu_idx * stride;
                let vsz = self.value_size as usize;
                out.copy_from_slice(&entries.items.as_slice()[pos].val.as_slice()[off..off + vsz]);
            } else {
                out.copy_from_slice(entries.items.as_slice()[pos].val.as_slice());
            }
            true
        } else if self.is_array_like() {
            out.fill(0);
            true
        } else {
            false
        }
    }

    fn update_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        if flags > BPF_EXIST
            || key.len() != self.key_size as usize
            || val.len() != self.value_size as usize
            || matches!(
                self.map_type,
                BPF_MAP_TYPE_RINGBUF | BPF_MAP_TYPE_PROG_ARRAY
            )
        {
            return SyscallError::EINVAL as i64;
        }
        if self.is_array_like() {
            let idx = u32::from_ne_bytes([key[0], key[1], key[2], key[3]]);
            if idx >= self.max_entries {
                return SyscallError::E2BIG as i64;
            }
        }
        let Some(mut entries) = self.entries.try_lock() else {
            return SyscallError::EAGAIN as i64;
        };
        if let Some(pos) = entries.find_pos(self.is_array_like(), self.is_hash_family(), key) {
            if flags == BPF_NOEXIST {
                return SyscallError::EEXIST as i64;
            }
            let existing_val = &mut entries.items.as_mut_slice()[pos].val;
            if self.is_percpu() {
                let ncpus = self.num_cpus.max(1) as usize;
                let cpu_idx = (cpu_id as usize) % ncpus;
                let stride = bpf_percpu_stride(self.value_size);
                let off = cpu_idx * stride;
                let vsz = self.value_size as usize;
                existing_val.as_mut_slice()[off..off + vsz].copy_from_slice(val);
            } else {
                existing_val.as_mut_slice().copy_from_slice(val);
            }
            0
        } else if flags == BPF_EXIST {
            SyscallError::ENOENT as i64
        } else {
            // Inserting a brand-new hash key would allocate via GlobalAlloc; fail
            // safely with -EAGAIN inside `#BP`/IRQ instead of risking heap deadlock.
            SyscallError::EAGAIN as i64
        }
    }

    fn delete_key_irq(&self, _key: &[u8]) -> i64 {
        // Deleting a hash entry frees `AdmittedVec` via GlobalAlloc; refuse inside `#BP`/IRQ.
        SyscallError::EAGAIN as i64
    }

    fn write_back(&self, key: &[u8], cpu_id: u32, orig: &[u8], val: &[u8]) -> i64 {
        match self.merge_value(&mut self.entries.lock(), key, cpu_id, orig, val) {
            Ok(()) => 0,
            Err(e) => e as i64,
        }
    }

    fn write_back_irq(&self, key: &[u8], cpu_id: u32, orig: &[u8], val: &[u8]) -> i64 {
        let Some(mut entries) = self.entries.try_lock() else {
            return SyscallError::EAGAIN as i64;
        };
        match self.merge_value(&mut entries, key, cpu_id, orig, val) {
            Ok(()) => 0,
            Err(e) => e as i64,
        }
    }

    fn ringbuf_output_irq(&self, data: &[u8], flags: u64) -> i64 {
        if self.map_type != BPF_MAP_TYPE_RINGBUF {
            return SyscallError::EINVAL as i64;
        }
        if let Some(rb) = self.ringbuf.get() {
            rb.output_irq(data, flags)
        } else {
            SyscallError::EAGAIN as i64
        }
    }

    fn ringbuf_reserve_irq(&self, size: u32, flags: u64) -> Option<u64> {
        if self.map_type != BPF_MAP_TYPE_RINGBUF {
            return None;
        }
        self.ringbuf.get()?.reserve_irq(size, flags)
    }

    fn ringbuf_commit_irq(&self, rec_pos: u64, data: &[u8], flags: u64) {
        if let Some(rb) = self.ringbuf.get() {
            rb.commit(rec_pos, data, flags);
        }
    }

    fn ringbuf_discard_irq(&self, rec_pos: u64, size: u32, flags: u64) {
        if let Some(rb) = self.ringbuf.get() {
            rb.discard(rec_pos, size, flags);
        }
    }
}

impl crate::ebpf::BpfTailCallTarget for BpfProgState {
    fn prog_type(&self) -> u32 {
        self.prog_type
    }

    fn execute_single_hop(
        &self,
        ctx: &[u8; crate::ebpf::BPF_STATIC_CTX_SIZE],
        parent_env: &crate::ebpf::BpfExecEnv<'_>,
        tail_call_cnt: u32,
        remaining_loop_iters: u64,
    ) -> crate::ebpf::BpfHopOutcome {
        let mut child_env = parent_env.child_for_tail_call(
            self.bound_maps.as_slice(),
            self.prog_type,
            tail_call_cnt,
            remaining_loop_iters,
        );
        let outcome = if let Some(ref jit) = self.jited_image {
            jit.execute_single_hop(ctx, &mut child_env)
        } else {
            crate::ebpf::interpret_ebpf_single_hop(&self.verified, ctx, &mut child_env)
        };
        if matches!(outcome, crate::ebpf::BpfHopOutcome::Done(_)) {
            let (rk, rt) = child_env.xdp_redirect();
            parent_env.set_xdp_redirect(rk, rt);
        }
        outcome
    }
}

pub struct BpfProgState {
    pub id: u32,
    pub prog_type: u32,
    pub insn_cnt: u32,
    pub name: [u8; 16],
    pub verified: crate::ebpf::VerifiedEbpfProgram,
    pub bound_maps: mm::AdmittedVec<Arc<dyn crate::ebpf::BpfMapRuntime>>,
    pub jited_image: Option<crate::ebpf::BpfJitImage>,
    pub jited_len: u32,
    /// `BPF_TRACE_FENTRY` / `BPF_TRACE_FEXIT` for `BPF_PROG_TYPE_TRACING` (`0` otherwise).
    pub expected_attach_type: u32,
    /// Validated `vmlinux` BTF `FUNC` type ID for `BPF_PROG_TYPE_TRACING` (`0` otherwise).
    pub attach_btf_id: u32,
    /// Resolved kernel direct-trampoline site for `BPF_PROG_TYPE_TRACING`.
    pub trampoline_site: Option<BpfTrampolineSite>,
    /// Network namespace ID in which this program was loaded (enforced for XDP).
    pub owner_net_ns_id: u64,
}

impl BpfProgState {
    /// Execute this verified/JIT'd eBPF program against a 64-byte packet context
    /// (`0..4 = pkt.len()`, `4..16 = meta[0..3]`, `16..64 = pkt[0..48]`).
    pub fn execute_packet(&self, pkt: &[u8], meta: &[u32; 3], cgroup_id: u64) -> u32 {
        self.execute_packet_verdict(pkt, meta, cgroup_id).action
    }

    /// Execute this verified/JIT'd XDP/packet program and return both the action
    /// and any `DEVMAP`/`CPUMAP` redirect target recorded by `bpf_redirect[_map]`.
    pub fn execute_packet_verdict(
        &self,
        pkt: &[u8],
        meta: &[u32; 3],
        cgroup_id: u64,
    ) -> net::XdpVerdict {
        let mut ctx_buf = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
        ctx_buf[0..4].copy_from_slice(&(pkt.len().min(u32::MAX as usize) as u32).to_ne_bytes());
        ctx_buf[4..8].copy_from_slice(&meta[0].to_ne_bytes());
        ctx_buf[8..12].copy_from_slice(&meta[1].to_ne_bytes());
        ctx_buf[12..16].copy_from_slice(&meta[2].to_ne_bytes());
        let copy_n = pkt.len().min(crate::ebpf::BPF_STATIC_CTX_SIZE - 16);
        if copy_n > 0 {
            ctx_buf[16..16 + copy_n].copy_from_slice(&pkt[..copy_n]);
        }
        let ktime = crate::time::monotonic_ns();
        let cpu_id = cpu_local::current_cpu_id() as u32;
        let mut env = crate::ebpf::BpfExecEnv::new(self.bound_maps.as_slice(), ktime, 0, 0)
            .with_context(cpu_id, cgroup_id, [0u8; 16])
            .with_tail_call_meta(self.prog_type, 0);
        let ret = if let Some(ref jit) = self.jited_image {
            jit.execute(&ctx_buf, &mut env)
        } else {
            crate::ebpf::interpret_ebpf(&self.verified, &ctx_buf, &mut env)
        };
        let action = ret as u32;
        if action == net::XDP_REDIRECT {
            match env.xdp_redirect() {
                (crate::ebpf::BPF_XDP_REDIRECT_DEV, ifindex) => {
                    // N-26: Enforce owner netns isolation on every XDP_REDIRECT device target.
                    if !xdp_ifindex_valid_in_netns(self.owner_net_ns_id, ifindex) {
                        return net::XdpVerdict::simple(net::XDP_ABORTED);
                    }
                    net::XdpVerdict {
                        action,
                        redirect: net::XdpRedirectTarget::Dev(ifindex),
                    }
                }
                (crate::ebpf::BPF_XDP_REDIRECT_CPU, cpu) => net::XdpVerdict {
                    action,
                    redirect: net::XdpRedirectTarget::Cpu(cpu as usize),
                },
                _ => net::XdpVerdict {
                    action,
                    redirect: net::XdpRedirectTarget::None,
                },
            }
        } else {
            net::XdpVerdict {
                action,
                redirect: net::XdpRedirectTarget::None,
            }
        }
    }

    /// Execute this verified/JIT'd tracing/probe eBPF program (`KPROBE`, `TRACEPOINT`,
    /// `PERF_EVENT`) with a 64-byte `pt_regs`/tracepoint context under the per-CPU
    /// `enter_bpf_prog_guard` recursion barrier and zero-allocation `BpfIrqScratch`
    /// (`try_lock`-only maps/ringbuf, no heap alloc/dealloc, no `Arc` drop in `#BP`/IRQ).
    pub fn execute_trace_ctx(
        &self,
        ctx_buf: &[u8; crate::ebpf::BPF_STATIC_CTX_SIZE],
        cpu_id: u32,
        tid: u64,
        tgid: u64,
        cgroup_id: u64,
        comm: [u8; 16],
    ) -> u64 {
        let Some(guard) = crate::probes::enter_bpf_prog_guard(cpu_id as usize) else {
            return 1;
        };
        let ktime = crate::time::monotonic_ns();
        let pid_tgid = (tgid << 32) | (tid & 0xffff_ffff);
        let mut env = unsafe {
            crate::ebpf::BpfExecEnv::new(self.bound_maps.as_slice(), ktime, pid_tgid, 0)
                .with_context(cpu_id, cgroup_id, comm)
                .with_tail_call_meta(self.prog_type, 0)
                .with_irq_scratch(guard.scratch_ptr())
        };
        if let Some(ref jit) = self.jited_image {
            jit.execute(ctx_buf, &mut env)
        } else {
            crate::ebpf::interpret_ebpf(&self.verified, ctx_buf, &mut env)
        }
    }
}

struct SocketBpfFilterAdapter {
    prog: Arc<BpfProgState>,
}

impl net::SocketBpfFilter for SocketBpfFilterAdapter {
    fn filter_packet(&self, pkt: &[u8], meta: &net::BpfPktMeta) -> usize {
        self.prog
            .execute_packet(pkt, &[meta.pkt_type, meta.protocol, meta.ifindex], 0) as usize
    }
}

/// Build a socket packet filter from a loaded `BPF_PROG_TYPE_SOCKET_FILTER` program FD
/// (`SO_ATTACH_BPF = 50`).
pub(super) fn build_socket_bpf_filter_from_fd(
    prog_fd: i32,
) -> Result<Arc<dyn net::SocketBpfFilter>, SyscallError> {
    let prog = get_bpf_prog_state(prog_fd)?;
    if prog.prog_type != BPF_PROG_TYPE_SOCKET_FILTER {
        return Err(SyscallError::EINVAL);
    }
    let adapter =
        Arc::try_new(SocketBpfFilterAdapter { prog }).map_err(|_| SyscallError::ENOMEM)?;
    Ok(adapter as Arc<dyn net::SocketBpfFilter>)
}

/// Build a socket packet filter from a userspace classic `struct sock_fprog` (`SO_ATTACH_FILTER = 26`).
pub(super) fn build_socket_cbpf_filter_from_user(
    optval: *const u8,
    optlen: u32,
) -> Result<Arc<dyn net::SocketBpfFilter>, SyscallError> {
    if optval.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // Linux x86_64 `struct sock_fprog { unsigned short len; [pad 6B]; struct sock_filter *filter; }`
    if optlen < 16 {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(optval, 16)?;
    let mut fprog_raw = [0u8; 16];
    copy_from_user(&mut fprog_raw, optval)?;
    let insn_cnt = u16::from_ne_bytes([fprog_raw[0], fprog_raw[1]]) as usize;
    let filter_ptr = u64::from_ne_bytes(fprog_raw[8..16].try_into().unwrap()) as *const u8;
    if insn_cnt == 0 || insn_cnt > crate::ebpf::CBPF_MAX_INSNS {
        return Err(SyscallError::EINVAL);
    }
    if filter_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw_cbpf: mm::AdmittedVec<[u8; 8]> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    raw_cbpf
        .try_reserve(insn_cnt)
        .map_err(|_| SyscallError::ENOMEM)?;
    for i in 0..insn_cnt {
        let mut insn = [0u8; 8];
        let p = (filter_ptr as usize)
            .checked_add(i * 8)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut insn, p)?;
        raw_cbpf.try_push(insn).map_err(|_| SyscallError::ENOMEM)?;
    }

    let verified = crate::ebpf::verify_socket_cbpf(raw_cbpf.as_slice())?;
    let can_jit = current_has_root_cap(CAP_BPF).unwrap_or(false)
        || current_has_root_cap(CAP_SYS_ADMIN).unwrap_or(false);
    let jited_image = if can_jit {
        crate::ebpf::BpfJitImage::compile_and_seal(&verified).ok()
    } else {
        None
    };
    let jited_len = jited_image.as_ref().map(|img| img.jited_len()).unwrap_or(0);
    let prog_id = next_bpf_id()?;
    let prog = Arc::try_new(BpfProgState {
        id: prog_id,
        prog_type: BPF_PROG_TYPE_SOCKET_FILTER,
        insn_cnt: verified.insns.len() as u32,
        name: *b"cbpf_filter\0\0\0\0\0",
        verified,
        bound_maps: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        jited_image,
        jited_len,
        expected_attach_type: 0,
        attach_btf_id: 0,
        trampoline_site: None,
        owner_net_ns_id: 0,
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    let adapter =
        Arc::try_new(SocketBpfFilterAdapter { prog }).map_err(|_| SyscallError::ENOMEM)?;
    Ok(adapter as Arc<dyn net::SocketBpfFilter>)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BpfAttachTarget {
    CgroupInet {
        cgroup_id: u64,
        attach_type: u32,
    },
    Xdp {
        net_ns_id: u64,
        ifindex: u32,
    },
    Tracing {
        site: BpfTrampolineSite,
        attach_type: u32,
    },
}

#[derive(Clone)]
struct BpfAttachmentEntry {
    target: BpfAttachTarget,
    prog: Arc<BpfProgState>,
    link_id: Option<u32>,
    flags: u32,
}

struct BpfAttachmentRegistry {
    xdp: mm::AdmittedVec<BpfAttachmentEntry>,
    cgroup: mm::AdmittedVec<BpfAttachmentEntry>,
    tracing: mm::AdmittedVec<BpfAttachmentEntry>,
}

impl BpfAttachmentRegistry {
    const fn new() -> Self {
        Self {
            xdp: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            cgroup: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            tracing: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        }
    }
}

static BPF_ATTACHMENTS: spin::RwLock<BpfAttachmentRegistry> =
    spin::RwLock::new(BpfAttachmentRegistry::new());
static ACTIVE_XDP_COUNT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static ACTIVE_CGROUP_BPF_COUNT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
static TRAMPOLINE_SITE_ACTIVE: [core::sync::atomic::AtomicUsize; BPF_TRAMPOLINE_SITE_COUNT] = {
    const ZERO: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
    [ZERO; BPF_TRAMPOLINE_SITE_COUNT]
};
static BPF_TRAMPOLINE_FENTRY_CALLS: AtomicU64 = AtomicU64::new(0);
static BPF_TRAMPOLINE_FEXIT_CALLS: AtomicU64 = AtomicU64::new(0);

fn sync_bpf_active_counts(reg: &BpfAttachmentRegistry) {
    ACTIVE_XDP_COUNT.store(reg.xdp.len(), Ordering::Release);
    ACTIVE_CGROUP_BPF_COUNT.store(reg.cgroup.len(), Ordering::Release);
    let mut site_counts = [0usize; BPF_TRAMPOLINE_SITE_COUNT];
    for entry in reg.tracing.as_slice() {
        if let BpfAttachTarget::Tracing { site, .. } = entry.target {
            site_counts[site.as_index()] += 1;
        }
    }
    for (idx, &cnt) in site_counts.iter().enumerate() {
        TRAMPOLINE_SITE_ACTIVE[idx].store(cnt, Ordering::Release);
    }
}

/// Fast-path O(1) lock-free check: true iff at least one `fentry` or `fexit`
/// tracing program is attached to `site`.
#[inline]
pub(super) fn bpf_trampoline_site_active(site: BpfTrampolineSite) -> bool {
    TRAMPOLINE_SITE_ACTIVE[site.as_index()].load(Ordering::Acquire) != 0
}

fn dispatch_bpf_trampoline(
    site: BpfTrampolineSite,
    attach_type: u32,
    args: &[u64; 6],
    retval: Option<u64>,
) {
    if !bpf_trampoline_site_active(site) {
        return;
    }
    let target = BpfAttachTarget::Tracing { site, attach_type };
    let mut ctx_buf = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
    let nr_args = site.param_count().min(6);
    for (i, &arg) in args.iter().take(nr_args).enumerate() {
        let off = i * 8;
        ctx_buf[off..off + 8].copy_from_slice(&arg.to_le_bytes());
    }
    if let Some(ret) = retval {
        let off = nr_args * 8;
        if off + 8 <= ctx_buf.len() {
            ctx_buf[off..off + 8].copy_from_slice(&ret.to_le_bytes());
        }
    }
    let cpu_id = cpu_local::current_cpu_id() as u32;
    let tid = current_pid().unwrap_or(0) as u64;
    let (tgid, cgroup_id, comm) = current_pid()
        .and_then(|pid| {
            crate::process::with_process_ref(pid, |p| {
                if let Some(proc) = p.try_lock() {
                    let mut comm_buf = [0u8; 16];
                    let bytes = proc.name.as_bytes();
                    let n = bytes.len().min(15);
                    comm_buf[..n].copy_from_slice(&bytes[..n]);
                    Some((proc.tgid as u64, proc.cgroup_id, comm_buf))
                } else {
                    None
                }
            })
            .flatten()
        })
        .unwrap_or((tid, 0, [0u8; 16]));

    // Dispatch every attached tracing program for this target in fixed 8-entry
    // batches outside `BPF_ATTACHMENTS.read()` so attaching >8 links (up to
    // `BPF_MAX_TRACING_ATTACHMENTS`) never silently skips later programs.
    let mut skip = 0usize;
    loop {
        let mut progs: [Option<Arc<BpfProgState>>; 8] = [const { None }; 8];
        let mut count = 0usize;
        let mut seen = 0usize;
        let mut has_more = false;
        {
            let reg = BPF_ATTACHMENTS.read();
            for entry in reg.tracing.as_slice() {
                if entry.target == target {
                    if seen < skip {
                        seen += 1;
                        continue;
                    }
                    if count < progs.len() {
                        progs[count] = Some(Arc::clone(&entry.prog));
                        count += 1;
                    } else {
                        has_more = true;
                        break;
                    }
                }
            }
        }
        if count == 0 {
            break;
        }
        for slot in progs.iter_mut().take(count) {
            if let Some(prog) = slot.take() {
                let _ = prog.execute_trace_ctx(&ctx_buf, cpu_id, tid, tgid, cgroup_id, comm);
                if attach_type == BPF_TRACE_FENTRY {
                    // lint-fetch-add: allow (monotonic fentry trampoline telemetry counter)
                    BPF_TRAMPOLINE_FENTRY_CALLS.fetch_add(1, Ordering::Relaxed);
                } else {
                    // lint-fetch-add: allow (monotonic fexit trampoline telemetry counter)
                    BPF_TRAMPOLINE_FEXIT_CALLS.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        if !has_more {
            break;
        }
        skip += count;
    }
}

/// Direct-trampoline `fentry` invocation (zero `INT3` trap overhead).
#[inline]
pub(super) fn bpf_trampoline_fentry(site: BpfTrampolineSite, args: &[u64; 6]) {
    dispatch_bpf_trampoline(site, BPF_TRACE_FENTRY, args, None);
}

/// Direct-trampoline `fexit` invocation passing typed args + `retval`.
#[inline]
pub(super) fn bpf_trampoline_fexit(site: BpfTrampolineSite, args: &[u64; 6], retval: u64) {
    dispatch_bpf_trampoline(site, BPF_TRACE_FEXIT, args, Some(retval));
}

pub(crate) struct DetachedBpfEntry(#[allow(dead_code)] Option<BpfAttachmentEntry>);

fn attach_bpf_entry(
    target: BpfAttachTarget,
    prog: Arc<BpfProgState>,
    link_id: Option<u32>,
    flags: u32,
) -> Result<(), SyscallError> {
    let displaced = attach_bpf_entry_returning_displaced(target, prog, link_id, flags)?;
    // Drop displaced entry strictly outside `BPF_ATTACHMENTS` lock (`KernelJitExecRegion::drop`).
    drop(displaced);
    Ok(())
}

fn attach_bpf_entry_returning_displaced(
    target: BpfAttachTarget,
    prog: Arc<BpfProgState>,
    link_id: Option<u32>,
    flags: u32,
) -> Result<DetachedBpfEntry, SyscallError> {
    let mut displaced: Option<BpfAttachmentEntry> = None;
    {
        let mut reg = BPF_ATTACHMENTS.write();
        let list = match target {
            BpfAttachTarget::Xdp { .. } => &mut reg.xdp,
            BpfAttachTarget::CgroupInet { .. } => &mut reg.cgroup,
            BpfAttachTarget::Tracing { .. } => &mut reg.tracing,
        };
        let cap = match target {
            BpfAttachTarget::Xdp { .. } => BPF_MAX_XDP_ATTACHMENTS,
            BpfAttachTarget::CgroupInet { .. } => BPF_MAX_CGROUP_ATTACHMENTS,
            BpfAttachTarget::Tracing { .. } => BPF_MAX_TRACING_ATTACHMENTS,
        };
        let allow_multi = (flags & BPF_F_ALLOW_MULTI) != 0;
        let existing_pos = list.as_slice().iter().position(|e| e.target == target);
        match target {
            BpfAttachTarget::Tracing { .. } => {
                // Multiple independent fentry/fexit links may attach to the same kernel site.
                if list.len() >= cap {
                    return Err(SyscallError::ENOSPC);
                }
                list.try_push(BpfAttachmentEntry {
                    target,
                    prog,
                    link_id,
                    flags,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            }
            BpfAttachTarget::Xdp { .. } => {
                if let Some(pos) = existing_pos {
                    // Never allow overwriting an active `BPF_LINK` (must use BPF_LINK_UPDATE/DETACH).
                    if list.as_slice()[pos].link_id.is_some() {
                        return Err(SyscallError::EBUSY);
                    }
                    if link_id.is_some() && (flags & BPF_F_REPLACE) == 0 {
                        return Err(SyscallError::EBUSY);
                    }
                    let new_entry = BpfAttachmentEntry {
                        target,
                        prog,
                        link_id,
                        flags,
                    };
                    displaced = Some(core::mem::replace(&mut list.as_mut_slice()[pos], new_entry));
                } else {
                    if list.len() >= cap {
                        return Err(SyscallError::ENOSPC);
                    }
                    list.try_push(BpfAttachmentEntry {
                        target,
                        prog,
                        link_id,
                        flags,
                    })
                    .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            BpfAttachTarget::CgroupInet { .. } => {
                if let Some(pos) = existing_pos {
                    let existing_is_multi = (list.as_slice()[pos].flags & BPF_F_ALLOW_MULTI) != 0;
                    if !allow_multi {
                        // Never allow overwriting an active `BPF_LINK` or a multi-attached chain.
                        if list.as_slice()[pos].link_id.is_some() || existing_is_multi {
                            return Err(SyscallError::EBUSY);
                        }
                        let new_entry = BpfAttachmentEntry {
                            target,
                            prog,
                            link_id,
                            flags,
                        };
                        displaced =
                            Some(core::mem::replace(&mut list.as_mut_slice()[pos], new_entry));
                    } else {
                        // Multi-attach is only compatible with existing multi-attached entries.
                        if !existing_is_multi {
                            return Err(SyscallError::EBUSY);
                        }
                        if list.len() >= cap {
                            return Err(SyscallError::ENOSPC);
                        }
                        list.try_push(BpfAttachmentEntry {
                            target,
                            prog,
                            link_id,
                            flags,
                        })
                        .map_err(|_| SyscallError::ENOMEM)?;
                    }
                } else {
                    if list.len() >= cap {
                        return Err(SyscallError::ENOSPC);
                    }
                    list.try_push(BpfAttachmentEntry {
                        target,
                        prog,
                        link_id,
                        flags,
                    })
                    .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
        }
        sync_bpf_active_counts(&reg);
    }
    Ok(DetachedBpfEntry(displaced))
}

/// Remove any XDP attachment (legacy or `BPF_LINK`) targeting `(net_ns_id, ifindex)`
/// and update `BPF_ACTIVE_XDP_COUNT`. Caller MUST drop the returned
/// [`DetachedBpfEntry`] strictly outside `eth0_config_lock` and `BPF_ATTACHMENTS`
/// so `KernelJitExecRegion::drop` runs unlocked.
pub(crate) fn detach_xdp_for_ifindex(net_ns_id: u64, ifindex: u32) -> DetachedBpfEntry {
    let target = BpfAttachTarget::Xdp { net_ns_id, ifindex };
    let removed = {
        let mut reg = BPF_ATTACHMENTS.write();
        if let Some(pos) = reg.xdp.as_slice().iter().position(|e| e.target == target) {
            let item = reg.xdp.remove(pos);
            sync_bpf_active_counts(&reg);
            item
        } else {
            None
        }
    };
    DetachedBpfEntry(removed)
}

/// Remove every XDP attachment owned by `net_ns_id` during namespace teardown,
/// updating `BPF_ACTIVE_XDP_COUNT` and dropping each removed program strictly
/// outside `BPF_ATTACHMENTS`.
pub(crate) fn drain_xdp_for_netns(net_ns_id: u64) {
    loop {
        let removed = {
            let mut reg = BPF_ATTACHMENTS.write();
            if let Some(pos) = reg.xdp.as_slice().iter().position(
                |e| matches!(e.target, BpfAttachTarget::Xdp { net_ns_id: ns, .. } if ns == net_ns_id),
            ) {
                let item = reg.xdp.remove(pos);
                sync_bpf_active_counts(&reg);
                item
            } else {
                None
            }
        };
        match removed {
            Some(entry) => drop(entry),
            None => break,
        }
    }
}

fn detach_bpf_by_target(target: BpfAttachTarget, prog_id: Option<u32>) -> Result<(), SyscallError> {
    let removed = {
        let mut reg = BPF_ATTACHMENTS.write();
        let list = match target {
            BpfAttachTarget::Xdp { .. } => &mut reg.xdp,
            BpfAttachTarget::CgroupInet { .. } => &mut reg.cgroup,
            BpfAttachTarget::Tracing { .. } => &mut reg.tracing,
        };
        // Only detach non-link attachments; active BPF_LINKs must be detached via BPF_LINK_DETACH/close.
        let pos = list
            .as_slice()
            .iter()
            .position(|e| {
                e.target == target
                    && e.link_id.is_none()
                    && prog_id.map_or(true, |id| e.prog.id == id)
            })
            .ok_or(SyscallError::ENOENT)?;
        let item = list.remove(pos);
        sync_bpf_active_counts(&reg);
        item
    };
    drop(removed);
    Ok(())
}

fn detach_bpf_link(link_id: u32, target: BpfAttachTarget) -> bool {
    let removed = {
        let mut reg = BPF_ATTACHMENTS.write();
        let list = match target {
            BpfAttachTarget::Xdp { .. } => &mut reg.xdp,
            BpfAttachTarget::CgroupInet { .. } => &mut reg.cgroup,
            BpfAttachTarget::Tracing { .. } => &mut reg.tracing,
        };
        if let Some(pos) = list
            .as_slice()
            .iter()
            .position(|e| e.link_id == Some(link_id))
        {
            let item = list.remove(pos);
            sync_bpf_active_counts(&reg);
            Some(item)
        } else {
            None
        }
    };
    let found = removed.is_some();
    drop(removed);
    found
}

/// Query attached BPF programs for `BPF_PROG_QUERY`, returning
/// `(attach_flags, vec_of_(prog_id, entry_flags))`.
///
/// For `CgroupInet` with `BPF_F_QUERY_EFFECTIVE`, walks the cgroup ancestor
/// hierarchy in the same root-to-leaf order as `eval_cgroup_inet_hooks` and
/// returns `attach_flags = 0` (matching Linux `cgroup_bpf_prog_query`).
fn query_bpf_attachments(
    target: BpfAttachTarget,
    query_flags: u32,
) -> Result<(u32, mm::AdmittedVec<(u32, u32)>), SyscallError> {
    if (query_flags & !BPF_F_QUERY_EFFECTIVE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut results: mm::AdmittedVec<(u32, u32)> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut out_attach_flags = 0u32;
    match target {
        BpfAttachTarget::CgroupInet {
            cgroup_id,
            attach_type,
        } => {
            if (query_flags & BPF_F_QUERY_EFFECTIVE) != 0 {
                let mut chain = [0u64; crate::cgroup::MAX_CGROUP_DEPTH as usize + 1];
                let chain_len = crate::cgroup::cgroup_ancestor_chain_leaf(cgroup_id, &mut chain);
                let reg = BPF_ATTACHMENTS.read();
                for &cid in chain[..chain_len].iter().rev() {
                    let cur_target = BpfAttachTarget::CgroupInet {
                        cgroup_id: cid,
                        attach_type,
                    };
                    for entry in reg.cgroup.as_slice() {
                        if entry.target == cur_target {
                            let mode_flags = entry.flags & !BPF_F_REPLACE;
                            results
                                .try_push((entry.prog.id, mode_flags))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                    }
                }
            } else {
                let reg = BPF_ATTACHMENTS.read();
                for entry in reg.cgroup.as_slice() {
                    if entry.target == target {
                        let mode_flags = entry.flags & !BPF_F_REPLACE;
                        out_attach_flags |= mode_flags;
                        results
                            .try_push((entry.prog.id, mode_flags))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
            }
        }
        BpfAttachTarget::Xdp { .. } => {
            if query_flags != 0 {
                return Err(SyscallError::EINVAL);
            }
            let reg = BPF_ATTACHMENTS.read();
            for entry in reg.xdp.as_slice() {
                if entry.target == target {
                    let mode_flags = entry.flags & !BPF_F_REPLACE;
                    out_attach_flags |= mode_flags;
                    results
                        .try_push((entry.prog.id, mode_flags))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
        }
        BpfAttachTarget::Tracing { .. } => return Err(SyscallError::EINVAL),
    }
    Ok((out_attach_flags, results))
}

fn update_bpf_link_prog(
    link_id: u32,
    target: BpfAttachTarget,
    new_prog: Arc<BpfProgState>,
) -> bool {
    let old = {
        let mut reg = BPF_ATTACHMENTS.write();
        let list = match target {
            BpfAttachTarget::Xdp { .. } => &mut reg.xdp,
            BpfAttachTarget::CgroupInet { .. } => &mut reg.cgroup,
            BpfAttachTarget::Tracing { .. } => &mut reg.tracing,
        };
        if let Some(entry) = list
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.link_id == Some(link_id))
        {
            Some(core::mem::replace(&mut entry.prog, new_prog))
        } else {
            None
        }
    };
    let updated = old.is_some();
    drop(old);
    updated
}

pub struct BpfLinkState {
    pub id: u32,
    pub link_type: u32,
    target: BpfAttachTarget,
    prog: spin::RwLock<Arc<BpfProgState>>,
    detached: AtomicBool,
}

impl BpfLinkState {
    fn detach(&self) {
        if !self.detached.swap(true, Ordering::AcqRel) {
            let _ = detach_bpf_link(self.id, self.target);
        }
    }
}

impl Drop for BpfLinkState {
    fn drop(&mut self) {
        self.detach();
    }
}

pub struct BpfLinkFile {
    pub state: Arc<BpfLinkState>,
}

impl crate::process::FileOps for BpfLinkFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "bpf_link"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id as u64, 0o100600))
    }
}

struct KernelBpfNetHooks;

impl net::BpfNetHooks for KernelBpfNetHooks {
    #[inline]
    fn has_active_xdp(&self) -> bool {
        ACTIVE_XDP_COUNT.load(Ordering::Acquire) != 0
            || bpf_trampoline_site_active(BpfTrampolineSite::NetRx)
    }

    fn run_xdp(&self, net_ns_id: u64, ifindex: u32, frame: &[u8]) -> u32 {
        self.run_xdp_verdict(net_ns_id, ifindex, frame).action
    }

    fn run_xdp_verdict(&self, net_ns_id: u64, ifindex: u32, frame: &[u8]) -> net::XdpVerdict {
        let trace_rx = bpf_trampoline_site_active(BpfTrampolineSite::NetRx);
        let trace_args = [net_ns_id, u64::from(ifindex), frame.len() as u64, 0, 0, 0];
        if trace_rx {
            bpf_trampoline_fentry(BpfTrampolineSite::NetRx, &trace_args);
        }
        let verdict = if ACTIVE_XDP_COUNT.load(Ordering::Acquire) == 0 {
            net::XdpVerdict::simple(net::XDP_PASS)
        } else {
            let target = BpfAttachTarget::Xdp { net_ns_id, ifindex };
            let prog = {
                let reg = BPF_ATTACHMENTS.read();
                reg.xdp
                    .as_slice()
                    .iter()
                    .find(|e| e.target == target)
                    .map(|e| Arc::clone(&e.prog))
            };
            if let Some(prog) = prog {
                if prog.owner_net_ns_id != net_ns_id {
                    net::XdpVerdict::simple(net::XDP_ABORTED)
                } else {
                    let v = prog.execute_packet_verdict(frame, &[0, 0, ifindex], 0);
                    if v.action == net::XDP_REDIRECT {
                        if let net::XdpRedirectTarget::Dev(dst_ifindex) = v.redirect {
                            if !xdp_ifindex_valid_in_netns(prog.owner_net_ns_id, dst_ifindex) {
                                net::XdpVerdict::simple(net::XDP_ABORTED)
                            } else {
                                v
                            }
                        } else {
                            v
                        }
                    } else {
                        v
                    }
                }
            } else {
                net::XdpVerdict::simple(net::XDP_PASS)
            }
        };
        if trace_rx {
            bpf_trampoline_fexit(
                BpfTrampolineSite::NetRx,
                &trace_args,
                u64::from(verdict.action),
            );
        }
        verdict
    }

    #[inline]
    fn has_active_cgroup_inet(&self) -> bool {
        ACTIVE_CGROUP_BPF_COUNT.load(Ordering::Acquire) != 0
    }

    fn run_cgroup_inet_ingress(&self, cgroup_id: u64, pkt: &[u8], family: u8, proto: u8) -> bool {
        eval_cgroup_inet_hooks(cgroup_id, BPF_CGROUP_INET_INGRESS, pkt, family, proto)
    }

    fn run_cgroup_inet_egress(&self, cgroup_id: u64, pkt: &[u8], family: u8, proto: u8) -> bool {
        eval_cgroup_inet_hooks(cgroup_id, BPF_CGROUP_INET_EGRESS, pkt, family, proto)
    }
}

fn eval_cgroup_inet_hooks(
    cgroup_id: u64,
    attach_type: u32,
    pkt: &[u8],
    family: u8,
    proto: u8,
) -> bool {
    if ACTIVE_CGROUP_BPF_COUNT.load(Ordering::Acquire) == 0 {
        return true;
    }
    let mut chain = [0u64; crate::cgroup::MAX_CGROUP_DEPTH as usize + 1];
    let chain_len = crate::cgroup::cgroup_ancestor_chain_leaf(cgroup_id, &mut chain);
    let meta = [family as u32, proto as u32, cgroup_id as u32];
    // Evaluate all matching programs across the full ancestor chain (root-to-leaf) in
    // fixed 8-program batches outside `BPF_ATTACHMENTS.read()` so deep hierarchies or
    // multi-attached cgroups can never silently truncate parent firewall policies.
    let mut skip = 0usize;
    loop {
        let mut batch: [Option<Arc<BpfProgState>>; 8] = [const { None }; 8];
        let mut batch_cnt = 0usize;
        let mut seen = 0usize;
        let mut has_more = false;
        {
            let reg = BPF_ATTACHMENTS.read();
            'outer: for &cid in chain[..chain_len].iter().rev() {
                let target = BpfAttachTarget::CgroupInet {
                    cgroup_id: cid,
                    attach_type,
                };
                for entry in reg.cgroup.as_slice().iter() {
                    if entry.target == target {
                        if seen < skip {
                            seen += 1;
                            continue;
                        }
                        if batch_cnt < batch.len() {
                            batch[batch_cnt] = Some(Arc::clone(&entry.prog));
                            batch_cnt += 1;
                            seen += 1;
                        } else {
                            has_more = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        for slot in batch.iter().take(batch_cnt) {
            if let Some(ref prog) = slot {
                // Linux BPF_PROG_TYPE_CGROUP_SKB: return 1 = allow, 0 = drop/EPERM.
                if prog.execute_packet(pkt, &meta, cgroup_id) == 0 {
                    return false;
                }
            }
        }
        if !has_more {
            break;
        }
        skip += batch_cnt;
    }
    true
}

static KERNEL_BPF_NET_HOOKS: KernelBpfNetHooks = KernelBpfNetHooks;

/// Register `KernelBpfNetHooks` with the `net` crate and `perf_on_tracepoint_hit`
/// with `trace::ring` (called once at boot).
pub fn register_bpf_net_hooks() {
    net::register_bpf_net_hooks(&KERNEL_BPF_NET_HOOKS);
    trace::ring::register_perf_tracepoint_hook(perf_on_tracepoint_hit);
}

fn xdp_ifindex_valid_in_netns(ns_id: u64, ifindex: u32) -> bool {
    if ifindex == 0 {
        return false;
    }
    if ifindex == net::route::IFINDEX_LO {
        return true;
    }
    if ifindex == net::route::IFINDEX_ETH0 {
        return crate::net_namespace::lookup_net_ns(ns_id).is_some_and(|ns| ns.has_physical_eth0());
    }
    if net::is_virtual_ifindex(ifindex) {
        if net::veth::lookup_veth_by_index(ns_id, ifindex).is_ok()
            || net::bridge::lookup_bridge_by_index(ns_id, ifindex).is_ok()
            || net::tuntap::lookup_tuntap_by_index(ns_id, ifindex).is_ok()
            || net::vlan::lookup_vlan_by_index(ns_id, ifindex).is_ok()
        {
            return true;
        }
    }
    false
}

fn validate_xdp_ifindex_in_caller_netns(ifindex: u32) -> Result<u64, SyscallError> {
    if ifindex == 0 {
        return Err(SyscallError::EINVAL);
    }
    let net_ns = crate::net_namespace::current_or_root_net_ns();
    let ns_id = net_ns.id().raw();
    if xdp_ifindex_valid_in_netns(ns_id, ifindex) {
        return Ok(ns_id);
    }
    Err(SyscallError::ENODEV)
}

pub struct BpfProgFile {
    pub state: Arc<BpfProgState>,
}

impl crate::process::FileOps for BpfProgFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "bpf_prog"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id as u64, 0o100600))
    }
}

static NEXT_BPF_ID: AtomicU32 = AtomicU32::new(2);

/// Verify a standalone eBPF instruction stream (no bound map FDs) via the full
/// static verifier in [`crate::ebpf`].
pub(crate) fn verify_ebpf_program(insns: &[[u8; 8]]) -> Result<(), SyscallError> {
    crate::ebpf::verify_ebpf_program(insns, |_| Err(SyscallError::EBADF), None).map(|_| ())
}

fn get_bpf_prog_state(prog_fd: i32) -> Result<Arc<BpfProgState>, SyscallError> {
    if prog_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(prog_fd).ok_or(SyscallError::EBADF)?;
        let pf = fd_obj
            .as_any()
            .downcast_ref::<BpfProgFile>()
            .ok_or(SyscallError::EINVAL)?;
        Ok(Arc::clone(&pf.state))
    })
    .ok_or(SyscallError::ESRCH)?
}

fn bpf_map_access_from_open_flags(flags: u32) -> Result<(bool, bool), SyscallError> {
    if (flags & !(BPF_F_RDONLY | BPF_F_WRONLY)) != 0
        || ((flags & BPF_F_RDONLY) != 0 && (flags & BPF_F_WRONLY) != 0)
    {
        return Err(SyscallError::EINVAL);
    }
    let can_read = (flags & BPF_F_WRONLY) == 0;
    let can_write = (flags & BPF_F_RDONLY) == 0;
    Ok((can_read, can_write))
}

/// Validate `BPF_OBJ_GET` `file_flags` for non-map pinned objects (`prog` / `link`).
/// - Pinned `BpfLinkState` supports `BPF_LINK_UPDATE` / `BPF_LINK_DETACH` and has no
///   read-only FD mode, so non-zero `file_flags` (`BPF_F_RDONLY` / `BPF_F_WRONLY`) are rejected.
/// - Pinned `BpfProgState` is immutable and allows `0` or `BPF_F_RDONLY` (e.g. on `MS_RDONLY`
///   `bpffs` mounts), but rejects `BPF_F_WRONLY`.
fn validate_bpf_obj_get_non_map_flags(is_link: bool, file_flags: u32) -> Result<(), SyscallError> {
    let _ = bpf_map_access_from_open_flags(file_flags)?;
    if is_link {
        if file_flags != 0 {
            return Err(SyscallError::EINVAL);
        }
    } else if (file_flags & BPF_F_WRONLY) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// Compute effective `(can_read, can_write)` for a `BpfMapFile` by intersecting
/// the map's creation-time `map_flags` (`BPF_F_RDONLY` / `BPF_F_WRONLY`) with
/// the caller's `open_flags`, rejecting incompatible access requests with `EACCES`.
fn bpf_map_effective_access(map_flags: u32, open_flags: u32) -> Result<(bool, bool), SyscallError> {
    let (open_read, open_write) = bpf_map_access_from_open_flags(open_flags)?;
    let map_read = (map_flags & BPF_F_WRONLY) == 0;
    let map_write = (map_flags & BPF_F_RDONLY) == 0;
    if ((open_flags & BPF_F_WRONLY) != 0 && !map_write)
        || ((open_flags & BPF_F_RDONLY) != 0 && !map_read)
    {
        return Err(SyscallError::EACCES);
    }
    let can_read = open_read && map_read;
    let can_write = open_write && map_write;
    if !can_read && !can_write {
        return Err(SyscallError::EACCES);
    }
    Ok((can_read, can_write))
}

fn get_bpf_map_file_access(map_fd: i32) -> Result<(Arc<BpfMapState>, bool, bool), SyscallError> {
    if map_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(map_fd).ok_or(SyscallError::EBADF)?;
        let mf = fd_obj
            .as_any()
            .downcast_ref::<BpfMapFile>()
            .ok_or(SyscallError::EINVAL)?;
        Ok((Arc::clone(&mf.state), mf.can_read, mf.can_write))
    })
    .ok_or(SyscallError::ESRCH)?
}

fn get_bpf_map_state_with_access(
    map_fd: i32,
    require_read: bool,
    require_write: bool,
) -> Result<Arc<BpfMapState>, SyscallError> {
    let (state, can_read, can_write) = get_bpf_map_file_access(map_fd)?;
    if (require_read && !can_read) || (require_write && !can_write) {
        return Err(SyscallError::EPERM);
    }
    Ok(state)
}

/// bpf(321) - perform eBPF map creation/operations, program verification/loading, and object inspection.
pub(super) fn sys_bpf(cmd: i32, attr_ptr: *mut u8, size: u32) -> SyscallResult {
    // Hardened Linux default (`unprivileged_bpf_disabled = 1`): require CAP_BPF or CAP_SYS_ADMIN.
    if !current_has_root_cap(CAP_BPF)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
        return Err(SyscallError::EPERM);
    }
    let attr: BpfAttrBuf = copy_extensible_struct_in(attr_ptr as *const u8, size as usize, 4)?;

    match cmd {
        BPF_MAP_CREATE => {
            let map_type = attr.u32_at(0);
            let key_size = attr.u32_at(4);
            let value_size = attr.u32_at(8);
            let max_entries = attr.u32_at(12);
            let map_flags = attr.u32_at(16);
            let mut name = [0u8; 16];
            name.copy_from_slice(&attr.raw[40..56]);
            let mut num_cpus = 1u32;
            match map_type {
                BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_LRU_HASH => {
                    if key_size == 0
                        || key_size > BPF_MAX_KEY_BYTES
                        || value_size == 0
                        || value_size > BPF_MAX_VAL_BYTES
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_ARRAY => {
                    if key_size != 4
                        || value_size == 0
                        || value_size > BPF_MAX_VAL_BYTES
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_PROG_ARRAY => {
                    if key_size != 4
                        || value_size != 4
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_DEVMAP => {
                    if key_size != 4
                        || value_size != 4
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_CPUMAP => {
                    if key_size != 4
                        || value_size != 4
                        || max_entries == 0
                        || max_entries > (cpu_local::MAX_CPUS as u32)
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_PERCPU_HASH => {
                    num_cpus = bpf_possible_cpus();
                    let total_vsz = bpf_percpu_stride(value_size).saturating_mul(num_cpus as usize);
                    if key_size == 0
                        || key_size > BPF_MAX_KEY_BYTES
                        || value_size == 0
                        || value_size > BPF_MAX_VAL_BYTES
                        || total_vsz > BPF_PERCPU_MAX_STORAGE_BYTES
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_PERCPU_ARRAY => {
                    num_cpus = bpf_possible_cpus();
                    let total_vsz = bpf_percpu_stride(value_size).saturating_mul(num_cpus as usize);
                    if key_size != 4
                        || value_size == 0
                        || value_size > BPF_MAX_VAL_BYTES
                        || total_vsz > BPF_PERCPU_MAX_STORAGE_BYTES
                        || max_entries == 0
                        || max_entries > BPF_MAX_ENTRIES_CAP
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                BPF_MAP_TYPE_RINGBUF => {
                    if key_size != 0
                        || value_size != 0
                        || max_entries == 0
                        || (max_entries & 0xfff) != 0
                        || !max_entries.is_power_of_two()
                        || max_entries > (1 << 20)
                        || (map_flags & (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)) != 0
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            }
            if ((map_flags & BPF_F_RDONLY) != 0 && (map_flags & BPF_F_WRONLY) != 0)
                || ((map_flags & BPF_F_RDONLY_PROG) != 0 && (map_flags & BPF_F_WRONLY_PROG) != 0)
            {
                return Err(SyscallError::EINVAL);
            }
            let can_read = (map_flags & BPF_F_WRONLY) == 0;
            let can_write = (map_flags & BPF_F_RDONLY) == 0;
            let mut entries: mm::AdmittedVec<BpfMapEntry> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if matches!(
                map_type,
                BPF_MAP_TYPE_ARRAY
                    | BPF_MAP_TYPE_PERCPU_ARRAY
                    | BPF_MAP_TYPE_DEVMAP
                    | BPF_MAP_TYPE_CPUMAP
            ) {
                // P1-2: Pre-allocate zeroed slots for all `0..max_entries` at
                // `BPF_MAP_CREATE` time (Linux `array_map_alloc` semantics) so
                // `#BP`/IRQ tracing eBPF `update_copy_cpu_irq` updates in place
                // with zero heap allocation and never drops writes with `-EAGAIN`.
                let val_storage_len = if map_type == BPF_MAP_TYPE_PERCPU_ARRAY {
                    bpf_percpu_stride(value_size).saturating_mul(num_cpus.max(1) as usize)
                } else {
                    value_size as usize
                };
                entries
                    .try_reserve(max_entries as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for idx in 0..max_entries {
                    let k = mm::AdmittedVec::try_copy_from_slice(
                        mm::HeapClass::CoreProcess,
                        &idx.to_ne_bytes(),
                    )
                    .map_err(|_| SyscallError::ENOMEM)?;
                    let v =
                        mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, val_storage_len)
                            .map_err(|_| SyscallError::ENOMEM)?;
                    entries
                        .try_push(BpfMapEntry::new(k, v))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            let mut prog_slots: mm::AdmittedVec<Option<Arc<BpfProgState>>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if map_type == BPF_MAP_TYPE_PROG_ARRAY {
                prog_slots
                    .try_reserve(max_entries as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for _ in 0..max_entries {
                    prog_slots
                        .try_push(None)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            let ringbuf_once = spin::Once::new();
            if map_type == BPF_MAP_TYPE_RINGBUF {
                let owner_cgroup = current_pid()
                    .and_then(|pid| crate::process::with_process_ref(pid, |p| p.lock().cgroup_id))
                    .unwrap_or(0);
                let rb_backing =
                    BpfRingBufBacking::try_new_shared((max_entries as usize) / 4096, owner_cgroup)?;
                ringbuf_once.call_once(|| rb_backing);
            }
            let id = next_bpf_id()?;
            let owner_net_ns_id = crate::net_namespace::current_or_root_net_ns().id().raw();
            let state = Arc::try_new(BpfMapState {
                id,
                map_type,
                key_size,
                value_size,
                max_entries,
                map_flags,
                name,
                num_cpus,
                uref: AtomicUsize::new(0),
                owner_prog_type: AtomicU32::new(0),
                owner_net_ns_id,
                frozen: AtomicBool::new(false),
                entries: spin::Mutex::new(BpfMapEntries::from_items(entries)),
                prog_slots: spin::Mutex::new(prog_slots),
                ringbuf: ringbuf_once,
                ringbuf_bytes: AtomicU64::new(0),
            })
            .map_err(|_| SyscallError::ENOMEM)?;
            register_weak_bpf_obj(&BPF_MAP_REGISTRY, id, &state)?;
            install_anon_security_fd(BpfMapFile::new(state, can_read, can_write), true)
        }
        BPF_MAP_LOOKUP_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let val_ptr = attr.u64_at(16) as *mut u8;
            let st = get_bpf_map_state_with_access(map_fd, true, false)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            if st.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                let mut raw_idx = [0u8; 4];
                copy_from_user(&mut raw_idx, key_ptr)?;
                let idx = u32::from_ne_bytes(raw_idx);
                let prog_id = st.lookup_prog_slot_id(idx).ok_or(SyscallError::ENOENT)?;
                copy_to_user(val_ptr, &prog_id.to_ne_bytes())?;
                return Ok(0);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut val =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.storage_val_size())
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            if !st.lookup_full_copy(key.as_slice(), val.as_mut_slice()) {
                return Err(SyscallError::ENOENT);
            }
            copy_to_user(val_ptr, val.as_slice())?;
            Ok(0)
        }
        BPF_MAP_UPDATE_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let val_ptr = attr.u64_at(16) as *const u8;
            let flags = attr.u64_at(24);
            if flags > BPF_EXIST {
                return Err(SyscallError::EINVAL);
            }
            let st = get_bpf_map_state_with_access(map_fd, false, true)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            if st.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                let mut raw_idx = [0u8; 4];
                let mut raw_fd = [0u8; 4];
                copy_from_user(&mut raw_idx, key_ptr)?;
                copy_from_user(&mut raw_fd, val_ptr)?;
                let idx = u32::from_ne_bytes(raw_idx);
                let prog_fd = i32::from_ne_bytes(raw_fd);
                let prog = get_bpf_prog_state(prog_fd)?;
                st.update_prog_slot(idx, prog, flags)?;
                return Ok(0);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut val =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.storage_val_size())
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            copy_from_user(val.as_mut_slice(), val_ptr)?;
            if st.map_type == BPF_MAP_TYPE_DEVMAP {
                if !current_has_root_cap(CAP_NET_ADMIN)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
                    return Err(SyscallError::EPERM);
                }
                let caller_ns_id = crate::net_namespace::current_or_root_net_ns().id().raw();
                if caller_ns_id != st.owner_net_ns_id {
                    return Err(SyscallError::EPERM);
                }
                let target_ifindex = u32::from_ne_bytes(val.as_slice()[0..4].try_into().unwrap());
                if target_ifindex != 0 {
                    let _ = validate_xdp_ifindex_in_caller_netns(target_ifindex)?;
                }
            } else if st.map_type == BPF_MAP_TYPE_CPUMAP {
                let cpu_idx = u32::from_ne_bytes(key.as_slice()[0..4].try_into().unwrap());
                let qsize = u32::from_ne_bytes(val.as_slice()[0..4].try_into().unwrap());
                if cpu_idx >= st.max_entries
                    || (cpu_idx as usize) >= cpu_local::MAX_CPUS
                    || qsize > BPF_CPUMAP_MAX_QSIZE
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            st.update_owned(key, val, flags, true)?;
            Ok(0)
        }
        BPF_MAP_DELETE_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let st = get_bpf_map_state_with_access(map_fd, false, true)?;
            if st.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                let mut raw_idx = [0u8; 4];
                copy_from_user(&mut raw_idx, key_ptr)?;
                let idx = u32::from_ne_bytes(raw_idx);
                st.delete_prog_slot(idx)?;
                return Ok(0);
            }
            if matches!(st.map_type, BPF_MAP_TYPE_DEVMAP | BPF_MAP_TYPE_CPUMAP) {
                let mut raw_idx = [0u8; 4];
                copy_from_user(&mut raw_idx, key_ptr)?;
                let idx = u32::from_ne_bytes(raw_idx);
                if st.map_type == BPF_MAP_TYPE_DEVMAP {
                    if !current_has_root_cap(CAP_NET_ADMIN)?
                        && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                    let caller_ns_id = crate::net_namespace::current_or_root_net_ns().id().raw();
                    if caller_ns_id != st.owner_net_ns_id {
                        return Err(SyscallError::EPERM);
                    }
                    if idx >= st.max_entries {
                        return Err(SyscallError::EINVAL);
                    }
                } else if idx >= st.max_entries || (idx as usize) >= cpu_local::MAX_CPUS {
                    return Err(SyscallError::EINVAL);
                }
                let k = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &raw_idx)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let v = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 4)
                    .map_err(|_| SyscallError::ENOMEM)?;
                st.update_owned(k, v, BPF_ANY, true)?;
                return Ok(0);
            }
            if !matches!(
                st.map_type,
                BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_LRU_HASH
            ) {
                return Err(SyscallError::EINVAL);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            st.delete_key_res(key.as_slice(), true)?;
            Ok(0)
        }
        BPF_MAP_GET_NEXT_KEY => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let next_key_ptr = attr.u64_at(16) as *mut u8;
            let st = get_bpf_map_state_with_access(map_fd, true, false)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            if matches!(
                st.map_type,
                BPF_MAP_TYPE_ARRAY
                    | BPF_MAP_TYPE_PERCPU_ARRAY
                    | BPF_MAP_TYPE_PROG_ARRAY
                    | BPF_MAP_TYPE_DEVMAP
                    | BPF_MAP_TYPE_CPUMAP
            ) {
                let next_idx = if key_ptr.is_null() {
                    0u32
                } else {
                    let mut raw = [0u8; 4];
                    copy_from_user(&mut raw, key_ptr)?;
                    let cur = u32::from_ne_bytes(raw);
                    if cur >= st.max_entries {
                        0u32
                    } else {
                        match cur.checked_add(1) {
                            Some(next) if next < st.max_entries => next,
                            _ => return Err(SyscallError::ENOENT),
                        }
                    }
                };
                copy_to_user(next_key_ptr, &next_idx.to_ne_bytes())?;
                return Ok(0);
            }
            let cur_key = if key_ptr.is_null() {
                None
            } else {
                let mut k =
                    mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                        .map_err(|_| SyscallError::ENOMEM)?;
                copy_from_user(k.as_mut_slice(), key_ptr)?;
                Some(k)
            };
            let mut next_k =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            if !st.next_key_copy(
                cur_key.as_ref().map(|k| k.as_slice()),
                next_k.as_mut_slice(),
            ) {
                return Err(SyscallError::ENOENT);
            }
            copy_to_user(next_key_ptr, next_k.as_slice())?;
            Ok(0)
        }
        BPF_PROG_LOAD => {
            let prog_type = attr.u32_at(0);
            let insn_cnt = attr.u32_at(4);
            let insns_ptr = attr.u64_at(8) as *const u8;
            let log_level = attr.u32_at(24);
            let log_size = attr.u32_at(28) as usize;
            let log_buf_ptr = attr.u64_at(32) as *mut u8;
            let expected_attach_type = attr.u32_at(68);
            let attach_btf_id = attr.u32_at(108);
            let attach_btf_obj_fd = attr.u32_at(112);
            let mut name = [0u8; 16];
            name.copy_from_slice(&attr.raw[48..64]);
            if prog_type == 0 || insn_cnt == 0 || insn_cnt > BPF_MAX_INSNS || insns_ptr.is_null() {
                return Err(SyscallError::EINVAL);
            }
            let trampoline_site = if prog_type == BPF_PROG_TYPE_TRACING {
                if !current_has_root_cap(CAP_PERFMON)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
                    return Err(SyscallError::EPERM);
                }
                if !matches!(expected_attach_type, BPF_TRACE_FENTRY | BPF_TRACE_FEXIT) {
                    return Err(SyscallError::EINVAL);
                }
                if attach_btf_id == 0 {
                    return Err(SyscallError::EINVAL);
                }
                // Kernel direct trampolines bind strictly against built-in `vmlinux` BTF
                // (`attach_btf_obj_fd == 0` or an explicit FD referencing `VMLINUX_BTF_ID`).
                let vmlinux = if attach_btf_obj_fd == 0 {
                    ensure_vmlinux_btf_registered().ok_or(SyscallError::ENOENT)?
                } else {
                    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                    let btf = crate::process::with_process_ref(
                        pid,
                        |process| -> Result<_, SyscallError> {
                            let proc = process.lock();
                            let fd_obj = proc
                                .get_fd(attach_btf_obj_fd as i32)
                                .ok_or(SyscallError::EBADF)?;
                            let bf = fd_obj
                                .as_any()
                                .downcast_ref::<BpfBtfFile>()
                                .ok_or(SyscallError::EINVAL)?;
                            Ok(Arc::clone(&bf.state))
                        },
                    )
                    .ok_or(SyscallError::ESRCH)??;
                    if btf.id != VMLINUX_BTF_ID {
                        return Err(SyscallError::EINVAL);
                    }
                    btf
                };
                let (func_name, _ret_type, param_count) = vmlinux
                    .resolve_func_proto(attach_btf_id)
                    .ok_or(SyscallError::EINVAL)?;
                if param_count > 6 {
                    return Err(SyscallError::EINVAL);
                }
                let site =
                    BpfTrampolineSite::from_btf_func_name(func_name).ok_or(SyscallError::ENOENT)?;
                Some(site)
            } else {
                None
            };
            if log_level > 0 && (log_size == 0 || log_buf_ptr.is_null() || log_size > 65536) {
                return Err(SyscallError::EINVAL);
            }
            let mut insns: mm::AdmittedVec<[u8; 8]> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            insns
                .try_reserve(insn_cnt as usize)
                .map_err(|_| SyscallError::ENOMEM)?;
            for i in 0..(insn_cnt as usize) {
                let mut raw = [0u8; 8];
                let ptr = (insns_ptr as usize)
                    .checked_add(i * 8)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                copy_from_user(&mut raw, ptr)?;
                insns.try_push(raw).map_err(|_| SyscallError::ENOMEM)?;
            }

            let mut bound_maps: mm::AdmittedVec<Arc<dyn crate::ebpf::BpfMapRuntime>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            let mut bound_map_keys: mm::AdmittedVec<(u32, bool, bool)> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            let mut prog_array_maps: mm::AdmittedVec<Arc<BpfMapState>> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            let mut verify_log = if log_level > 0 {
                Some(mm::AdmittedVec::new(mm::HeapClass::CoreProcess))
            } else {
                None
            };
            // Linux capability & program-type separation (P0-4): `bpf_probe_read*`
            // helpers require both a tracing prog_type and `CAP_PERFMON`/`CAP_SYS_ADMIN`.
            let is_tracing_prog = matches!(
                prog_type,
                BPF_PROG_TYPE_KPROBE
                    | BPF_PROG_TYPE_TRACEPOINT
                    | BPF_PROG_TYPE_PERF_EVENT
                    | BPF_PROG_TYPE_TRACING
                    | BPF_PROG_TYPE_LSM
            );
            let allow_probe_read = is_tracing_prog
                && (current_has_root_cap(CAP_PERFMON)? || current_has_root_cap(CAP_SYS_ADMIN)?);
            let allow_xdp_redirect = prog_type == BPF_PROG_TYPE_XDP;
            let prog_net_ns_id = crate::net_namespace::current_or_root_net_ns().id().raw();

            let verify_res = crate::ebpf::verify_ebpf_program_with_options(
                insns.as_slice(),
                |map_fd| {
                    let (map_state, fd_can_read, fd_can_write) = get_bpf_map_file_access(map_fd)?;
                    let can_read = fd_can_read && (map_state.map_flags & BPF_F_WRONLY_PROG) == 0;
                    let can_write = fd_can_write && (map_state.map_flags & BPF_F_RDONLY_PROG) == 0;
                    if map_state.map_type == BPF_MAP_TYPE_DEVMAP
                        && map_state.owner_net_ns_id != prog_net_ns_id
                    {
                        return Err(SyscallError::EPERM);
                    }
                    if map_state.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                        // Read-only compatibility check during verification; latch
                        // `owner_prog_type` only after verification succeeds (P2-3).
                        map_state.check_prog_type_compat(prog_type)?;
                        if !prog_array_maps
                            .as_slice()
                            .iter()
                            .any(|m| m.id == map_state.id)
                        {
                            prog_array_maps
                                .try_push(Arc::clone(&map_state))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                    }
                    let map_key = (map_state.id, can_read, can_write);
                    if let Some(existing_idx) =
                        bound_map_keys.as_slice().iter().position(|&k| k == map_key)
                    {
                        return Ok(crate::ebpf::BpfMapMeta {
                            map_idx: existing_idx,
                            map_type: map_state.map_type,
                            key_size: map_state.key_size,
                            value_size: map_state.value_size,
                            can_read,
                            can_write,
                        });
                    }
                    if bound_maps.len() >= 64 {
                        return Err(SyscallError::E2BIG);
                    }
                    let idx = bound_maps.len();
                    let meta = crate::ebpf::BpfMapMeta {
                        map_idx: idx,
                        map_type: map_state.map_type,
                        key_size: map_state.key_size,
                        value_size: map_state.value_size,
                        can_read,
                        can_write,
                    };
                    let dyn_map: Arc<dyn crate::ebpf::BpfMapRuntime> = if can_read && can_write {
                        map_state
                    } else {
                        Arc::try_new(RestrictedBpfMapRuntime {
                            inner: map_state,
                            can_read,
                            can_write,
                        })
                        .map_err(|_| SyscallError::ENOMEM)?
                    };
                    bound_maps
                        .try_push(dyn_map)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    bound_map_keys
                        .try_push(map_key)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    Ok(meta)
                },
                verify_log.as_mut(),
                allow_probe_read,
                allow_xdp_redirect,
            );

            if let Some(ref log_bytes) = verify_log {
                let copy_len = log_bytes.len().min(log_size.saturating_sub(1));
                if copy_len > 0 {
                    copy_to_user(log_buf_ptr, &log_bytes.as_slice()[..copy_len])?;
                }
                if log_size > 0 {
                    let nul_ptr = (log_buf_ptr as usize)
                        .checked_add(copy_len)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    copy_to_user(nul_ptr, &[0u8])?;
                }
            }

            let verified = verify_res?;
            // Latch `owner_prog_type` on bound `PROG_ARRAY` maps only after verification succeeds.
            for pa_map in prog_array_maps.as_slice() {
                pa_map.check_or_pin_prog_type(prog_type)?;
            }

            // Compile to native x86_64 machine code and seal into W^X RX pages in
            // `mm::BPF_JIT_REGION` (falling back to the verified interpreter if the
            // JIT window is full or on non-bare-metal hosted builds).
            let (jited_image, jited_len) =
                match crate::ebpf::BpfJitImage::compile_and_seal(&verified) {
                    Ok(img) => {
                        let len = img.jited_len();
                        (Some(img), len)
                    }
                    Err(_) => (None, 0),
                };

            let id = next_bpf_id()?;
            let state = Arc::try_new(BpfProgState {
                id,
                prog_type,
                insn_cnt,
                name,
                verified,
                bound_maps,
                jited_image,
                jited_len,
                expected_attach_type: if prog_type == BPF_PROG_TYPE_TRACING {
                    expected_attach_type
                } else {
                    0
                },
                attach_btf_id: if prog_type == BPF_PROG_TYPE_TRACING {
                    attach_btf_id
                } else {
                    0
                },
                trampoline_site,
                owner_net_ns_id: prog_net_ns_id,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
            register_weak_bpf_obj(&BPF_PROG_REGISTRY, id, &state)?;
            install_anon_security_fd(BpfProgFile { state }, true)
        }
        BPF_PROG_TEST_RUN => {
            let prog_fd = attr.u32_at(0) as i32;
            let data_size_in = attr.u32_at(8) as usize;
            let data_size_out = attr.u32_at(12) as usize;
            let data_in_ptr = attr.u64_at(16) as *const u8;
            let data_out_ptr = attr.u64_at(24) as *mut u8;
            let repeat_raw = attr.u32_at(32);
            let ctx_size_in = attr.u32_at(40) as usize;
            let ctx_in_ptr = attr.u64_at(48) as *const u8;

            if data_size_in > 4096 || data_size_out > 4096 || ctx_size_in > 4096 {
                return Err(SyscallError::EINVAL);
            }
            let repeat = if repeat_raw == 0 {
                1u32
            } else {
                repeat_raw.min(1000)
            };

            let prog = get_bpf_prog_state(prog_fd)?;
            let mut ctx_buf = [0u8; crate::ebpf::BPF_STATIC_CTX_SIZE];
            let mut copied_data_len = 0usize;
            if ctx_size_in > 0 {
                if ctx_in_ptr.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                let n = ctx_size_in.min(ctx_buf.len());
                copy_from_user(&mut ctx_buf[..n], ctx_in_ptr)?;
            } else if data_size_in > 0 {
                if data_in_ptr.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                let n = data_size_in.min(ctx_buf.len());
                copy_from_user(&mut ctx_buf[..n], data_in_ptr)?;
                copied_data_len = n;
            }

            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let creds = crate::process::current_credentials().ok_or(SyscallError::ESRCH)?;
            let uid_gid = ((creds.gid as u64) << 32) | (creds.uid as u64);
            let (pid_tgid, cgroup_id, comm) = crate::process::with_process_ref(pid, |process| {
                let proc = process.lock();
                let pt = ((proc.tgid as u64) << 32) | (proc.pid as u64);
                let mut comm_bytes = [0u8; 16];
                let name_bytes = proc.name.as_bytes();
                let n = name_bytes.len().min(15);
                comm_bytes[..n].copy_from_slice(&name_bytes[..n]);
                (pt, proc.cgroup_id, comm_bytes)
            })
            .ok_or(SyscallError::ESRCH)?;

            let cpu_id = cpu_local::current_cpu_id() as u32;
            let start_ns = crate::time::monotonic_ns();
            let mut last_retval = 0u64;
            for _ in 0..repeat {
                let ktime = crate::time::monotonic_ns();
                let mut env = crate::ebpf::BpfExecEnv::new(
                    prog.bound_maps.as_slice(),
                    ktime,
                    pid_tgid,
                    uid_gid,
                )
                .with_context(cpu_id, cgroup_id, comm)
                .with_tail_call_meta(prog.prog_type, 0);
                last_retval = if let Some(ref jit) = prog.jited_image {
                    jit.execute(&ctx_buf, &mut env)
                } else {
                    crate::ebpf::interpret_ebpf(&prog.verified, &ctx_buf, &mut env)
                };
            }
            let elapsed_ns = crate::time::monotonic_ns().saturating_sub(start_ns);
            let avg_duration = (elapsed_ns / u64::from(repeat)).min(u64::from(u32::MAX)) as u32;

            // Write `retval` (offset 4) and `duration` (offset 36) back to user `bpf_attr`.
            if size >= 8 {
                let retval_ptr = (attr_ptr as usize)
                    .checked_add(4)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(retval_ptr, &(last_retval as u32).to_ne_bytes())?;
            }
            if !data_out_ptr.is_null() && data_size_out > 0 && copied_data_len > 0 {
                let out_n = copied_data_len.min(data_size_out);
                copy_to_user(data_out_ptr, &ctx_buf[..out_n])?;
                if size >= 16 {
                    let out_sz_ptr = (attr_ptr as usize)
                        .checked_add(12)
                        .ok_or(SyscallError::EFAULT)?
                        as *mut u8;
                    copy_to_user(out_sz_ptr, &(out_n as u32).to_ne_bytes())?;
                }
            }
            if size >= 40 {
                let dur_ptr = (attr_ptr as usize)
                    .checked_add(36)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(dur_ptr, &avg_duration.to_ne_bytes())?;
            }
            Ok(0)
        }
        BPF_OBJ_PIN => {
            let pathname_ptr = attr.u64_at(0) as *const u8;
            let bpf_fd = attr.u32_at(8) as i32;
            let file_flags = attr.u32_at(12);
            if file_flags != 0 {
                return Err(SyscallError::EINVAL);
            }
            if bpf_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let pinned_obj: Arc<dyn core::any::Any + Send + Sync> =
                crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                    let proc = process.lock();
                    let fd_obj = proc.get_fd(bpf_fd).ok_or(SyscallError::EBADF)?;
                    let any = fd_obj.as_any();
                    if let Some(m) = any.downcast_ref::<BpfMapFile>() {
                        let pinned = Arc::try_new(PinnedBpfMap::new(Arc::clone(&m.state)))
                            .map_err(|_| SyscallError::ENOMEM)?;
                        return Ok(pinned as Arc<dyn core::any::Any + Send + Sync>);
                    }
                    if let Some(p) = any.downcast_ref::<BpfProgFile>() {
                        return Ok(Arc::clone(&p.state) as Arc<dyn core::any::Any + Send + Sync>);
                    }
                    if let Some(l) = any.downcast_ref::<BpfLinkFile>() {
                        return Ok(Arc::clone(&l.state) as Arc<dyn core::any::Any + Send + Sync>);
                    }
                    Err(SyscallError::EINVAL)
                })
                .ok_or(SyscallError::ESRCH)??;
            let cb = get_vfs_bpf_callbacks()?;
            with_user_path_str(pathname_ptr, |path| (cb.pin_obj)(path, pinned_obj))?;
            Ok(0)
        }
        BPF_OBJ_GET => {
            let pathname_ptr = attr.u64_at(0) as *const u8;
            let bpf_fd = attr.u32_at(8);
            let file_flags = attr.u32_at(12);
            if bpf_fd != 0 {
                return Err(SyscallError::EINVAL);
            }
            let (want_read, want_write) = bpf_map_access_from_open_flags(file_flags)?;
            let cb = get_vfs_bpf_callbacks()?;
            let obj = with_user_path_str(pathname_ptr, |path| {
                (cb.get_obj)(path, want_read, want_write)
            })?;
            if let Ok(pinned_map) = Arc::downcast::<PinnedBpfMap>(Arc::clone(&obj)) {
                let map_state = Arc::clone(&pinned_map.state);
                let (can_read, can_write) =
                    bpf_map_effective_access(map_state.map_flags, file_flags)?;
                return install_anon_security_fd(
                    BpfMapFile::new(map_state, can_read, can_write),
                    true,
                );
            }
            if let Ok(map_state) = Arc::downcast::<BpfMapState>(Arc::clone(&obj)) {
                let (can_read, can_write) =
                    bpf_map_effective_access(map_state.map_flags, file_flags)?;
                return install_anon_security_fd(
                    BpfMapFile::new(map_state, can_read, can_write),
                    true,
                );
            }
            if let Ok(prog_state) = Arc::downcast::<BpfProgState>(Arc::clone(&obj)) {
                validate_bpf_obj_get_non_map_flags(false, file_flags)?;
                return install_anon_security_fd(BpfProgFile { state: prog_state }, true);
            }
            if let Ok(link_state) = Arc::downcast::<BpfLinkState>(obj) {
                validate_bpf_obj_get_non_map_flags(true, file_flags)?;
                return install_anon_security_fd(BpfLinkFile { state: link_state }, true);
            }
            Err(SyscallError::EINVAL)
        }
        BPF_PROG_ATTACH => {
            if !current_has_root_cap(CAP_NET_ADMIN)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let target_raw = attr.u32_at(0);
            let prog_fd = attr.u32_at(4) as i32;
            let attach_type = attr.u32_at(8);
            let attach_flags = attr.u32_at(12);
            if (attach_flags & !(BPF_F_ALLOW_OVERRIDE | BPF_F_ALLOW_MULTI | BPF_F_REPLACE)) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let prog = get_bpf_prog_state(prog_fd)?;
            let target = match attach_type {
                BPF_CGROUP_INET_INGRESS | BPF_CGROUP_INET_EGRESS => {
                    if prog.prog_type != BPF_PROG_TYPE_CGROUP_SKB {
                        return Err(SyscallError::EINVAL);
                    }
                    let cb = get_vfs_bpf_callbacks()?;
                    let cgroup_id = (cb.cgroup_id_from_fd)(target_raw as i32)?;
                    BpfAttachTarget::CgroupInet {
                        cgroup_id,
                        attach_type,
                    }
                }
                BPF_XDP => {
                    if prog.prog_type != BPF_PROG_TYPE_XDP {
                        return Err(SyscallError::EINVAL);
                    }
                    let net_ns_id = validate_xdp_ifindex_in_caller_netns(target_raw)?;
                    if prog.owner_net_ns_id != net_ns_id {
                        return Err(SyscallError::EPERM);
                    }
                    BpfAttachTarget::Xdp {
                        net_ns_id,
                        ifindex: target_raw,
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            };
            match target {
                BpfAttachTarget::Xdp {
                    net_ns_id,
                    ifindex: net::route::IFINDEX_ETH0,
                } => {
                    let net_ns = crate::net_namespace::lookup_net_ns(net_ns_id)
                        .ok_or(SyscallError::ENODEV)?;
                    let displaced = net_ns.with_eth0_config_lock(|| {
                        if !net_ns.has_physical_eth0() {
                            return Err(SyscallError::ENODEV);
                        }
                        attach_bpf_entry_returning_displaced(target, prog, None, attach_flags)
                    })?;
                    drop(displaced);
                }
                BpfAttachTarget::Xdp { net_ns_id, ifindex }
                    if net::vlan::is_vlan_ifindex(ifindex) =>
                {
                    let net_ns = crate::net_namespace::lookup_net_ns(net_ns_id)
                        .ok_or(SyscallError::ENODEV)?;
                    let displaced = net_ns.with_eth0_config_lock(|| {
                        if net::vlan::lookup_vlan_by_index(net_ns_id, ifindex).is_err() {
                            return Err(SyscallError::ENODEV);
                        }
                        attach_bpf_entry_returning_displaced(target, prog, None, attach_flags)
                    })?;
                    drop(displaced);
                }
                _ => attach_bpf_entry(target, prog, None, attach_flags)?,
            }
            Ok(0)
        }
        BPF_PROG_DETACH => {
            if !current_has_root_cap(CAP_NET_ADMIN)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let target_raw = attr.u32_at(0);
            let prog_fd = attr.u32_at(4) as i32;
            let attach_type = attr.u32_at(8);
            if prog_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let prog_id = if prog_fd > 0 {
                Some(get_bpf_prog_state(prog_fd)?.id)
            } else {
                // FD 0 may be either unspecified (0) or a BPF prog FD if stdin was replaced.
                get_bpf_prog_state(0).ok().map(|p| p.id)
            };
            let target = match attach_type {
                BPF_CGROUP_INET_INGRESS | BPF_CGROUP_INET_EGRESS => {
                    let cb = get_vfs_bpf_callbacks()?;
                    let cgroup_id = (cb.cgroup_id_from_fd)(target_raw as i32)?;
                    BpfAttachTarget::CgroupInet {
                        cgroup_id,
                        attach_type,
                    }
                }
                BPF_XDP => {
                    let net_ns_id = validate_xdp_ifindex_in_caller_netns(target_raw)?;
                    BpfAttachTarget::Xdp {
                        net_ns_id,
                        ifindex: target_raw,
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            };
            detach_bpf_by_target(target, prog_id)?;
            Ok(0)
        }
        BPF_LINK_CREATE => {
            let prog_fd = attr.u32_at(0) as i32;
            let target_raw = attr.u32_at(4);
            let attach_type = attr.u32_at(8);
            let link_flags = attr.u32_at(12);
            if (link_flags & !(BPF_F_ALLOW_MULTI | BPF_F_REPLACE)) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let prog = get_bpf_prog_state(prog_fd)?;
            let eff_attach_type = if prog.prog_type == BPF_PROG_TYPE_TRACING && attach_type == 0 {
                prog.expected_attach_type
            } else {
                attach_type
            };
            let (link_type, target) = match eff_attach_type {
                BPF_CGROUP_INET_INGRESS | BPF_CGROUP_INET_EGRESS => {
                    if !current_has_root_cap(CAP_NET_ADMIN)?
                        && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                    if prog.prog_type != BPF_PROG_TYPE_CGROUP_SKB {
                        return Err(SyscallError::EINVAL);
                    }
                    let cb = get_vfs_bpf_callbacks()?;
                    let cgroup_id = (cb.cgroup_id_from_fd)(target_raw as i32)?;
                    (
                        BPF_LINK_TYPE_CGROUP,
                        BpfAttachTarget::CgroupInet {
                            cgroup_id,
                            attach_type: eff_attach_type,
                        },
                    )
                }
                BPF_XDP => {
                    if !current_has_root_cap(CAP_NET_ADMIN)?
                        && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                    if prog.prog_type != BPF_PROG_TYPE_XDP {
                        return Err(SyscallError::EINVAL);
                    }
                    let net_ns_id = validate_xdp_ifindex_in_caller_netns(target_raw)?;
                    if prog.owner_net_ns_id != net_ns_id {
                        return Err(SyscallError::EPERM);
                    }
                    (
                        BPF_LINK_TYPE_XDP,
                        BpfAttachTarget::Xdp {
                            net_ns_id,
                            ifindex: target_raw,
                        },
                    )
                }
                BPF_TRACE_FENTRY | BPF_TRACE_FEXIT => {
                    if !current_has_root_cap(CAP_PERFMON)? && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                    if prog.prog_type != BPF_PROG_TYPE_TRACING
                        || prog.expected_attach_type != eff_attach_type
                        || target_raw != 0
                        || link_flags != 0
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    let site = prog.trampoline_site.ok_or(SyscallError::EINVAL)?;
                    (
                        BPF_LINK_TYPE_TRACING,
                        BpfAttachTarget::Tracing {
                            site,
                            attach_type: eff_attach_type,
                        },
                    )
                }
                _ => return Err(SyscallError::EINVAL),
            };
            let link_id = next_bpf_id()?;
            match target {
                BpfAttachTarget::Xdp {
                    net_ns_id,
                    ifindex: net::route::IFINDEX_ETH0,
                } => {
                    let net_ns = crate::net_namespace::lookup_net_ns(net_ns_id)
                        .ok_or(SyscallError::ENODEV)?;
                    let displaced = net_ns.with_eth0_config_lock(|| {
                        if !net_ns.has_physical_eth0() {
                            return Err(SyscallError::ENODEV);
                        }
                        attach_bpf_entry_returning_displaced(
                            target,
                            Arc::clone(&prog),
                            Some(link_id),
                            link_flags,
                        )
                    })?;
                    drop(displaced);
                }
                BpfAttachTarget::Xdp { net_ns_id, ifindex }
                    if net::vlan::is_vlan_ifindex(ifindex) =>
                {
                    let net_ns = crate::net_namespace::lookup_net_ns(net_ns_id)
                        .ok_or(SyscallError::ENODEV)?;
                    let displaced = net_ns.with_eth0_config_lock(|| {
                        if net::vlan::lookup_vlan_by_index(net_ns_id, ifindex).is_err() {
                            return Err(SyscallError::ENODEV);
                        }
                        attach_bpf_entry_returning_displaced(
                            target,
                            Arc::clone(&prog),
                            Some(link_id),
                            link_flags,
                        )
                    })?;
                    drop(displaced);
                }
                _ => attach_bpf_entry(target, Arc::clone(&prog), Some(link_id), link_flags)?,
            }
            let state = match Arc::try_new(BpfLinkState {
                id: link_id,
                link_type,
                target,
                prog: spin::RwLock::new(prog),
                detached: AtomicBool::new(false),
            }) {
                Ok(s) => s,
                Err(_) => {
                    let _ = detach_bpf_link(link_id, target);
                    return Err(SyscallError::ENOMEM);
                }
            };
            if let Err(err) = register_weak_bpf_obj(&BPF_LINK_REGISTRY, link_id, &state) {
                state.detach();
                return Err(err);
            }
            install_anon_security_fd(BpfLinkFile { state }, true)
        }
        BPF_LINK_UPDATE => {
            let link_fd = attr.u32_at(0) as i32;
            let new_prog_fd = attr.u32_at(4) as i32;
            let flags = attr.u32_at(8);
            let old_prog_fd = attr.u32_at(12) as i32;
            if (flags & !BPF_F_REPLACE) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if link_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let link_state =
                crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                    let proc = process.lock();
                    let fd_obj = proc.get_fd(link_fd).ok_or(SyscallError::EBADF)?;
                    let lf = fd_obj
                        .as_any()
                        .downcast_ref::<BpfLinkFile>()
                        .ok_or(SyscallError::EINVAL)?;
                    Ok(Arc::clone(&lf.state))
                })
                .ok_or(SyscallError::ESRCH)??;
            match link_state.target {
                BpfAttachTarget::CgroupInet { .. } | BpfAttachTarget::Xdp { .. } => {
                    if !current_has_root_cap(CAP_NET_ADMIN)?
                        && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                }
                BpfAttachTarget::Tracing { .. } => {
                    if !current_has_root_cap(CAP_PERFMON)? && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                }
            }
            let new_prog = get_bpf_prog_state(new_prog_fd)?;
            let expected_old_id = if (flags & BPF_F_REPLACE) != 0 {
                Some(get_bpf_prog_state(old_prog_fd)?.id)
            } else {
                None
            };
            if link_state.detached.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let expected_type = match link_state.target {
                BpfAttachTarget::CgroupInet { .. } => BPF_PROG_TYPE_CGROUP_SKB,
                BpfAttachTarget::Xdp { .. } => BPF_PROG_TYPE_XDP,
                BpfAttachTarget::Tracing { site, attach_type } => {
                    if new_prog.trampoline_site != Some(site)
                        || new_prog.expected_attach_type != attach_type
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    BPF_PROG_TYPE_TRACING
                }
            };
            if new_prog.prog_type != expected_type {
                return Err(SyscallError::EINVAL);
            }
            let old_prog = {
                let mut cur_prog = link_state.prog.write();
                if let Some(old_id) = expected_old_id {
                    if cur_prog.id != old_id {
                        return Err(SyscallError::EPERM);
                    }
                }
                if !update_bpf_link_prog(link_state.id, link_state.target, Arc::clone(&new_prog)) {
                    return Err(SyscallError::ENOENT);
                }
                core::mem::replace(&mut *cur_prog, new_prog)
            };
            drop(old_prog);
            Ok(0)
        }
        BPF_LINK_DETACH => {
            let link_fd = attr.u32_at(0) as i32;
            if link_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let link_state =
                crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                    let proc = process.lock();
                    let fd_obj = proc.get_fd(link_fd).ok_or(SyscallError::EBADF)?;
                    let lf = fd_obj
                        .as_any()
                        .downcast_ref::<BpfLinkFile>()
                        .ok_or(SyscallError::EINVAL)?;
                    Ok(Arc::clone(&lf.state))
                })
                .ok_or(SyscallError::ESRCH)??;
            match link_state.target {
                BpfAttachTarget::CgroupInet { .. } | BpfAttachTarget::Xdp { .. } => {
                    if !current_has_root_cap(CAP_NET_ADMIN)?
                        && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                }
                BpfAttachTarget::Tracing { .. } => {
                    if !current_has_root_cap(CAP_PERFMON)? && !current_has_root_cap(CAP_SYS_ADMIN)?
                    {
                        return Err(SyscallError::EPERM);
                    }
                }
            }
            link_state.detach();
            Ok(0)
        }
        BPF_OBJ_GET_INFO_BY_FD => {
            let bpf_fd = attr.u32_at(0) as i32;
            let info_len = attr.u32_at(4) as usize;
            let info_ptr = attr.u64_at(8) as *mut u8;
            if bpf_fd < 0 {
                return Err(SyscallError::EBADF);
            }
            if info_len > 4096 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            enum BpfObj {
                Map(Arc<BpfMapState>),
                Prog(Arc<BpfProgState>),
                Link(Arc<BpfLinkState>),
                Btf(Arc<BpfBtfState>),
            }
            let obj = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
                let proc = process.lock();
                let fd_obj = proc.get_fd(bpf_fd).ok_or(SyscallError::EBADF)?;
                let any = fd_obj.as_any();
                if let Some(m) = any.downcast_ref::<BpfMapFile>() {
                    return Ok(BpfObj::Map(Arc::clone(&m.state)));
                }
                if let Some(p) = any.downcast_ref::<BpfProgFile>() {
                    return Ok(BpfObj::Prog(Arc::clone(&p.state)));
                }
                if let Some(l) = any.downcast_ref::<BpfLinkFile>() {
                    return Ok(BpfObj::Link(Arc::clone(&l.state)));
                }
                if let Some(b) = any.downcast_ref::<BpfBtfFile>() {
                    return Ok(BpfObj::Btf(Arc::clone(&b.state)));
                }
                Err(SyscallError::EINVAL)
            })
            .ok_or(SyscallError::ESRCH)??;

            match obj {
                BpfObj::Map(m) => {
                    let mut info = [0u8; 104];
                    info[0..4].copy_from_slice(&m.map_type.to_ne_bytes());
                    info[4..8].copy_from_slice(&m.id.to_ne_bytes());
                    info[8..12].copy_from_slice(&m.key_size.to_ne_bytes());
                    info[12..16].copy_from_slice(&m.value_size.to_ne_bytes());
                    info[16..20].copy_from_slice(&m.max_entries.to_ne_bytes());
                    info[20..24].copy_from_slice(&m.map_flags.to_ne_bytes());
                    info[24..40].copy_from_slice(&m.name);
                    let copy_n = info_len.min(info.len());
                    if copy_n > 0 {
                        copy_to_user(info_ptr, &info[..copy_n])?;
                    }
                    // Write actual copied length back to attr.info.info_len (offset 4).
                    if size >= 8 {
                        let out_len_ptr = (attr_ptr as usize)
                            .checked_add(4)
                            .ok_or(SyscallError::EFAULT)?
                            as *mut u8;
                        copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    }
                    Ok(0)
                }
                BpfObj::Prog(p) => {
                    let mut info = [0u8; 232];
                    info[0..4].copy_from_slice(&p.prog_type.to_ne_bytes());
                    info[4..8].copy_from_slice(&p.id.to_ne_bytes());
                    info[16..20].copy_from_slice(&p.jited_len.to_ne_bytes());
                    info[20..24].copy_from_slice(&(p.insn_cnt.saturating_mul(8)).to_ne_bytes());
                    info[52..56].copy_from_slice(&(p.bound_maps.len() as u32).to_ne_bytes());
                    info[64..80].copy_from_slice(&p.name);
                    let copy_n = info_len.min(info.len());
                    if copy_n > 0 {
                        copy_to_user(info_ptr, &info[..copy_n])?;
                    }
                    if size >= 8 {
                        let out_len_ptr = (attr_ptr as usize)
                            .checked_add(4)
                            .ok_or(SyscallError::EFAULT)?
                            as *mut u8;
                        copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    }
                    Ok(0)
                }
                BpfObj::Link(l) => {
                    // Linux `struct bpf_link_info`: type(0), id(4), prog_id(8), union(16..32)
                    let mut info = [0u8; 32];
                    info[0..4].copy_from_slice(&l.link_type.to_ne_bytes());
                    info[4..8].copy_from_slice(&l.id.to_ne_bytes());
                    info[8..12].copy_from_slice(&l.prog.read().id.to_ne_bytes());
                    match l.target {
                        BpfAttachTarget::CgroupInet {
                            cgroup_id,
                            attach_type,
                        } => {
                            info[16..24].copy_from_slice(&cgroup_id.to_ne_bytes());
                            info[24..28].copy_from_slice(&attach_type.to_ne_bytes());
                        }
                        BpfAttachTarget::Xdp { ifindex, .. } => {
                            info[16..20].copy_from_slice(&ifindex.to_ne_bytes());
                        }
                        BpfAttachTarget::Tracing { attach_type, .. } => {
                            info[16..20].copy_from_slice(&attach_type.to_ne_bytes());
                        }
                    }
                    let copy_n = info_len.min(info.len());
                    if copy_n > 0 {
                        copy_to_user(info_ptr, &info[..copy_n])?;
                    }
                    if size >= 8 {
                        let out_len_ptr = (attr_ptr as usize)
                            .checked_add(4)
                            .ok_or(SyscallError::EFAULT)?
                            as *mut u8;
                        copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    }
                    Ok(0)
                }
                BpfObj::Btf(b) => {
                    // Linux `struct bpf_btf_info`:
                    //   btf(0, u64), btf_size(8, u32), id(12, u32),
                    //   name(16, u64), name_len(24, u32), kernel_btf(28, u32)
                    let mut info = [0u8; 32];
                    let copy_n = info_len.min(info.len());
                    if copy_n > 0 {
                        copy_from_user(&mut info[..copy_n], info_ptr as *const u8)?;
                    }
                    let u_btf_ptr = u64::from_ne_bytes(info[0..8].try_into().unwrap()) as *mut u8;
                    let u_btf_size = u32::from_ne_bytes(info[8..12].try_into().unwrap()) as usize;
                    let u_name_ptr =
                        u64::from_ne_bytes(info[16..24].try_into().unwrap()) as *mut u8;
                    let u_name_len = u32::from_ne_bytes(info[24..28].try_into().unwrap()) as usize;

                    let raw_len = b.raw.len();
                    if !u_btf_ptr.is_null() && u_btf_size > 0 {
                        let to_copy = raw_len.min(u_btf_size);
                        copy_to_user(u_btf_ptr, &b.raw.as_slice()[..to_copy])?;
                        if u_btf_size < raw_len {
                            return Err(SyscallError::ENOSPC);
                        }
                    }
                    let is_vmlinux = b.id == VMLINUX_BTF_ID;
                    let kname: &[u8] = if is_vmlinux { b"vmlinux\0" } else { b"" };
                    if !u_name_ptr.is_null() && u_name_len > 0 && !kname.is_empty() {
                        let to_copy = kname.len().min(u_name_len);
                        copy_to_user(u_name_ptr, &kname[..to_copy])?;
                        if u_name_len < kname.len() {
                            return Err(SyscallError::ENOSPC);
                        }
                    }

                    info[8..12].copy_from_slice(&(raw_len as u32).to_ne_bytes());
                    info[12..16].copy_from_slice(&b.id.to_ne_bytes());
                    info[24..28].copy_from_slice(&(kname.len() as u32).to_ne_bytes());
                    info[28..32].copy_from_slice(&u32::from(is_vmlinux).to_ne_bytes());
                    if copy_n > 0 {
                        copy_to_user(info_ptr, &info[..copy_n])?;
                    }
                    if size >= 8 {
                        let out_len_ptr = (attr_ptr as usize)
                            .checked_add(4)
                            .ok_or(SyscallError::EFAULT)?
                            as *mut u8;
                        copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    }
                    Ok(0)
                }
            }
        }
        BPF_BTF_LOAD => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let btf_ptr = attr.u64_at(0) as *const u8;
            let btf_size = attr.u32_at(16) as usize;
            if btf_ptr.is_null() || btf_size < BTF_HEADER_MIN_LEN || btf_size > BPF_MAX_BTF_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let mut blob = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, btf_size)
                .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(blob.as_mut_slice(), btf_ptr)?;
            let state = register_bpf_btf_blob(blob)?;
            install_anon_security_fd(BpfBtfFile { state }, true)
        }
        BPF_BTF_GET_FD_BY_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let btf_id = attr.u32_at(0);
            let state = lookup_bpf_btf_by_id(btf_id).ok_or(SyscallError::ENOENT)?;
            install_anon_security_fd(BpfBtfFile { state }, true)
        }
        BPF_PROG_GET_NEXT_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if size < 8 {
                return Err(SyscallError::EINVAL);
            }
            let start_id = attr.u32_at(0);
            let next_id =
                next_weak_bpf_id(&BPF_PROG_REGISTRY, start_id).ok_or(SyscallError::ENOENT)?;
            let out_ptr = (attr_ptr as usize)
                .checked_add(4)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(out_ptr, &next_id.to_ne_bytes())?;
            Ok(0)
        }
        BPF_MAP_GET_NEXT_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if size < 8 {
                return Err(SyscallError::EINVAL);
            }
            let start_id = attr.u32_at(0);
            let next_id =
                next_weak_bpf_id(&BPF_MAP_REGISTRY, start_id).ok_or(SyscallError::ENOENT)?;
            let out_ptr = (attr_ptr as usize)
                .checked_add(4)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(out_ptr, &next_id.to_ne_bytes())?;
            Ok(0)
        }
        BPF_LINK_GET_NEXT_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if size < 8 {
                return Err(SyscallError::EINVAL);
            }
            let start_id = attr.u32_at(0);
            let next_id =
                next_weak_bpf_id(&BPF_LINK_REGISTRY, start_id).ok_or(SyscallError::ENOENT)?;
            let out_ptr = (attr_ptr as usize)
                .checked_add(4)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(out_ptr, &next_id.to_ne_bytes())?;
            Ok(0)
        }
        BPF_PROG_GET_FD_BY_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if attr.u32_at(8) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let prog_id = attr.u32_at(0);
            let state =
                lookup_weak_bpf_obj(&BPF_PROG_REGISTRY, prog_id).ok_or(SyscallError::ENOENT)?;
            install_anon_security_fd(BpfProgFile { state }, true)
        }
        BPF_MAP_GET_FD_BY_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let map_id = attr.u32_at(0);
            let open_flags = attr.u32_at(8);
            let _ = bpf_map_access_from_open_flags(open_flags)?;
            let state =
                lookup_weak_bpf_obj(&BPF_MAP_REGISTRY, map_id).ok_or(SyscallError::ENOENT)?;
            let (can_read, can_write) = bpf_map_effective_access(state.map_flags, open_flags)?;
            install_anon_security_fd(BpfMapFile::new(state, can_read, can_write), true)
        }
        BPF_LINK_GET_FD_BY_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if attr.u32_at(8) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let link_id = attr.u32_at(0);
            let state =
                lookup_weak_bpf_obj(&BPF_LINK_REGISTRY, link_id).ok_or(SyscallError::ENOENT)?;
            install_anon_security_fd(BpfLinkFile { state }, true)
        }
        BPF_BTF_GET_NEXT_ID => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            if size < 8 {
                return Err(SyscallError::EINVAL);
            }
            let start_id = attr.u32_at(0);
            let next_id = next_bpf_btf_id(start_id).ok_or(SyscallError::ENOENT)?;
            let out_ptr = (attr_ptr as usize)
                .checked_add(4)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(out_ptr, &next_id.to_ne_bytes())?;
            Ok(0)
        }
        BPF_MAP_FREEZE => {
            if attr.raw[4..].iter().any(|&b| b != 0) {
                return Err(SyscallError::EINVAL);
            }
            let map_fd = attr.u32_at(0) as i32;
            let st = get_bpf_map_state_with_access(map_fd, false, true)?;
            st.freeze()?;
            Ok(0)
        }
        BPF_MAP_LOOKUP_AND_DELETE_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let val_ptr = attr.u64_at(16) as *mut u8;
            let flags = attr.u64_at(24);
            if flags != 0 || attr.raw[32..].iter().any(|&b| b != 0) {
                return Err(SyscallError::EINVAL);
            }
            let st = get_bpf_map_state_with_access(map_fd, true, true)?;
            if !matches!(
                st.map_type,
                BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_LRU_HASH
            ) {
                return Err(SyscallError::EOPNOTSUPP);
            }
            if st.is_frozen() {
                return Err(SyscallError::EPERM);
            }
            let val_len = st.storage_val_size();
            if val_ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            // Verify user destination pages are mapped and writable before removing the key.
            super::memory::verify_user_memory(val_ptr as *const u8, val_len, true)?;
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut val = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, val_len)
                .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            st.lookup_and_delete_full_copy(key.as_slice(), val.as_mut_slice())?;
            copy_to_user(val_ptr, val.as_slice())?;
            Ok(0)
        }
        BPF_PROG_QUERY => {
            if !current_has_root_cap(CAP_NET_ADMIN)? && !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            let target_raw = attr.u32_at(0);
            let attach_type = attr.u32_at(4);
            let query_flags = attr.u32_at(8);
            let prog_ids_ptr = attr.u64_at(16) as *mut u8;
            let in_cnt = attr.u32_at(24) as usize;
            let prog_attach_flags_ptr = if size >= 40 {
                attr.u64_at(32) as *mut u8
            } else {
                core::ptr::null_mut()
            };
            if (query_flags & !BPF_F_QUERY_EFFECTIVE) != 0
                || ((query_flags & BPF_F_QUERY_EFFECTIVE) != 0 && !prog_attach_flags_ptr.is_null())
                || attr.raw[28..32].iter().any(|&b| b != 0)
                || attr.raw[64..].iter().any(|&b| b != 0)
            {
                return Err(SyscallError::EINVAL);
            }
            if attr.u64_at(40) != 0 || attr.u64_at(48) != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let target = match attach_type {
                BPF_CGROUP_INET_INGRESS | BPF_CGROUP_INET_EGRESS => {
                    let cb = get_vfs_bpf_callbacks()?;
                    let cgroup_id = (cb.cgroup_id_from_fd)(target_raw as i32)?;
                    BpfAttachTarget::CgroupInet {
                        cgroup_id,
                        attach_type,
                    }
                }
                BPF_XDP => {
                    let net_ns_id = validate_xdp_ifindex_in_caller_netns(target_raw)?;
                    BpfAttachTarget::Xdp {
                        net_ns_id,
                        ifindex: target_raw,
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            };
            let (out_attach_flags, matches) = query_bpf_attachments(target, query_flags)?;
            let total_cnt = matches.len();
            if size >= 16 {
                let out_flags_ptr = (attr_ptr as usize)
                    .checked_add(12)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(out_flags_ptr, &out_attach_flags.to_ne_bytes())?;
            }
            if size >= 28 {
                let out_cnt_ptr = (attr_ptr as usize)
                    .checked_add(24)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(out_cnt_ptr, &(total_cnt as u32).to_ne_bytes())?;
            }
            // Linux `BPF_PROG_QUERY` treats `prog_ids == NULL` as a count/flags-only query
            // even when the caller reuses a non-zero `prog_cnt` from a previous call.
            if !prog_ids_ptr.is_null() {
                let copy_cnt = in_cnt.min(total_cnt);
                for (i, &(pid_val, pflags)) in matches.as_slice().iter().take(copy_cnt).enumerate()
                {
                    let off = i.checked_mul(4).ok_or(SyscallError::EFAULT)?;
                    let dst_id = (prog_ids_ptr as usize)
                        .checked_add(off)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    copy_to_user(dst_id, &pid_val.to_ne_bytes())?;
                    if !prog_attach_flags_ptr.is_null() {
                        let dst_fl = (prog_attach_flags_ptr as usize)
                            .checked_add(off)
                            .ok_or(SyscallError::EFAULT)?
                            as *mut u8;
                        copy_to_user(dst_fl, &pflags.to_ne_bytes())?;
                    }
                }
                if in_cnt > 0 && in_cnt < total_cnt {
                    return Err(SyscallError::ENOSPC);
                }
            }
            Ok(0)
        }
        BPF_MAP_LOOKUP_BATCH | BPF_MAP_LOOKUP_AND_DELETE_BATCH => {
            let is_delete = cmd == BPF_MAP_LOOKUP_AND_DELETE_BATCH;
            let in_batch_ptr = attr.u64_at(0) as *const u8;
            let out_batch_ptr = attr.u64_at(8) as *mut u8;
            let keys_ptr = attr.u64_at(16) as *mut u8;
            let values_ptr = attr.u64_at(24) as *mut u8;
            let req_count = attr.u32_at(32);
            let map_fd = attr.u32_at(36) as i32;
            let elem_flags = attr.u64_at(40);
            let flags = attr.u64_at(48);
            let write_count = |cnt: u32| -> Result<(), SyscallError> {
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    copy_to_user(cnt_ptr, &cnt.to_ne_bytes())?;
                }
                Ok(())
            };
            let mut done = 0u32;
            let res: Result<(), SyscallError> = (|| {
                if elem_flags != 0 || flags != 0 || attr.raw[56..].iter().any(|&b| b != 0) {
                    return Err(SyscallError::EINVAL);
                }
                if req_count > BPF_MAX_ENTRIES_CAP {
                    return Err(SyscallError::E2BIG);
                }
                let st = get_bpf_map_state_with_access(map_fd, true, is_delete)?;
                if st.map_type == BPF_MAP_TYPE_RINGBUF {
                    return Err(SyscallError::EINVAL);
                }
                if is_delete {
                    if !matches!(
                        st.map_type,
                        BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_LRU_HASH
                    ) {
                        return Err(SyscallError::EOPNOTSUPP);
                    }
                    if st.is_frozen() {
                        return Err(SyscallError::EPERM);
                    }
                }
                if req_count == 0 {
                    return Ok(());
                }
                if keys_ptr.is_null() || values_ptr.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                let ksz = st.key_size as usize;
                let vsz = st.storage_val_size();
                let total_kbytes = (req_count as usize)
                    .checked_mul(ksz)
                    .ok_or(SyscallError::EFAULT)?;
                let total_vbytes = (req_count as usize)
                    .checked_mul(vsz)
                    .ok_or(SyscallError::EFAULT)?;
                validate_user_ptr_mut(keys_ptr, total_kbytes)?;
                validate_user_ptr_mut(values_ptr, total_vbytes)?;
                if !out_batch_ptr.is_null() {
                    super::memory::verify_user_memory(out_batch_ptr as *const u8, 4, true)?;
                }
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    super::memory::verify_user_memory(cnt_ptr as *const u8, 4, true)?;
                }

                let mut cursor = if in_batch_ptr.is_null() {
                    0u32
                } else {
                    let mut raw = [0u8; 4];
                    copy_from_user(&mut raw, in_batch_ptr)?;
                    u32::from_ne_bytes(raw)
                };
                let mut key_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, ksz)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let mut val_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, vsz)
                    .map_err(|_| SyscallError::ENOMEM)?;

                let mut reached_end = false;
                while done < req_count {
                    let kdst = (keys_ptr as usize)
                        .checked_add((done as usize) * ksz)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    let vdst = (values_ptr as usize)
                        .checked_add((done as usize) * vsz)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    if is_delete {
                        super::memory::verify_user_memory(kdst as *const u8, ksz, true)?;
                        super::memory::verify_user_memory(vdst as *const u8, vsz, true)?;
                    }
                    match st.batch_lookup_step(
                        cursor,
                        is_delete,
                        key_buf.as_mut_slice(),
                        val_buf.as_mut_slice(),
                    )? {
                        Some(next_cur) => {
                            copy_to_user(kdst, key_buf.as_slice())?;
                            copy_to_user(vdst, val_buf.as_slice())?;
                            done += 1;
                            cursor = next_cur;
                        }
                        None => {
                            reached_end = true;
                            break;
                        }
                    }
                }
                if !out_batch_ptr.is_null() {
                    copy_to_user(out_batch_ptr, &cursor.to_ne_bytes())?;
                }
                if reached_end {
                    Err(SyscallError::ENOENT)
                } else {
                    Ok(())
                }
            })();
            write_count(done)?;
            res.map(|()| 0)
        }
        BPF_MAP_UPDATE_BATCH => {
            let keys_ptr = attr.u64_at(16) as *const u8;
            let values_ptr = attr.u64_at(24) as *const u8;
            let req_count = attr.u32_at(32);
            let map_fd = attr.u32_at(36) as i32;
            let elem_flags = attr.u64_at(40);
            let flags = attr.u64_at(48);
            let write_count = |cnt: u32| -> Result<(), SyscallError> {
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    copy_to_user(cnt_ptr, &cnt.to_ne_bytes())?;
                }
                Ok(())
            };
            let mut done = 0u32;
            let res: Result<(), SyscallError> = (|| {
                if elem_flags > BPF_EXIST || flags != 0 || attr.raw[56..].iter().any(|&b| b != 0) {
                    return Err(SyscallError::EINVAL);
                }
                if req_count > BPF_MAX_ENTRIES_CAP {
                    return Err(SyscallError::E2BIG);
                }
                let st = get_bpf_map_state_with_access(map_fd, false, true)?;
                if st.map_type == BPF_MAP_TYPE_RINGBUF {
                    return Err(SyscallError::EINVAL);
                }
                if st.is_frozen() {
                    return Err(SyscallError::EPERM);
                }
                if req_count == 0 {
                    return Ok(());
                }
                if keys_ptr.is_null() || values_ptr.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    super::memory::verify_user_memory(cnt_ptr as *const u8, 4, true)?;
                }
                let ksz = st.key_size as usize;
                let vsz = st.storage_val_size();
                while done < req_count {
                    let ksrc = (keys_ptr as usize)
                        .checked_add((done as usize) * ksz)
                        .ok_or(SyscallError::EFAULT)? as *const u8;
                    let vsrc = (values_ptr as usize)
                        .checked_add((done as usize) * vsz)
                        .ok_or(SyscallError::EFAULT)? as *const u8;
                    if st.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                        let mut raw_idx = [0u8; 4];
                        let mut raw_fd = [0u8; 4];
                        copy_from_user(&mut raw_idx, ksrc)?;
                        copy_from_user(&mut raw_fd, vsrc)?;
                        let idx = u32::from_ne_bytes(raw_idx);
                        let prog_fd = i32::from_ne_bytes(raw_fd);
                        let prog = get_bpf_prog_state(prog_fd)?;
                        st.update_prog_slot(idx, prog, elem_flags)?;
                    } else {
                        let mut key = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, ksz)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        let mut val = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, vsz)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        copy_from_user(key.as_mut_slice(), ksrc)?;
                        copy_from_user(val.as_mut_slice(), vsrc)?;
                        if st.map_type == BPF_MAP_TYPE_DEVMAP {
                            if !current_has_root_cap(CAP_NET_ADMIN)?
                                && !current_has_root_cap(CAP_SYS_ADMIN)?
                            {
                                return Err(SyscallError::EPERM);
                            }
                            let caller_ns_id =
                                crate::net_namespace::current_or_root_net_ns().id().raw();
                            if caller_ns_id != st.owner_net_ns_id {
                                return Err(SyscallError::EPERM);
                            }
                            let target_ifindex =
                                u32::from_ne_bytes(val.as_slice()[0..4].try_into().unwrap());
                            if target_ifindex != 0 {
                                let _ = validate_xdp_ifindex_in_caller_netns(target_ifindex)?;
                            }
                        } else if st.map_type == BPF_MAP_TYPE_CPUMAP {
                            let cpu_idx =
                                u32::from_ne_bytes(key.as_slice()[0..4].try_into().unwrap());
                            let qsize =
                                u32::from_ne_bytes(val.as_slice()[0..4].try_into().unwrap());
                            if cpu_idx >= st.max_entries
                                || (cpu_idx as usize) >= cpu_local::MAX_CPUS
                                || qsize > BPF_CPUMAP_MAX_QSIZE
                            {
                                return Err(SyscallError::EINVAL);
                            }
                        }
                        st.update_owned(key, val, elem_flags, true)?;
                    }
                    done += 1;
                }
                Ok(())
            })();
            write_count(done)?;
            res.map(|()| 0)
        }
        BPF_MAP_DELETE_BATCH => {
            let keys_ptr = attr.u64_at(16) as *const u8;
            let req_count = attr.u32_at(32);
            let map_fd = attr.u32_at(36) as i32;
            let elem_flags = attr.u64_at(40);
            let flags = attr.u64_at(48);
            let write_count = |cnt: u32| -> Result<(), SyscallError> {
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    copy_to_user(cnt_ptr, &cnt.to_ne_bytes())?;
                }
                Ok(())
            };
            let mut done = 0u32;
            let res: Result<(), SyscallError> = (|| {
                if elem_flags != 0 || flags != 0 || attr.raw[56..].iter().any(|&b| b != 0) {
                    return Err(SyscallError::EINVAL);
                }
                if req_count > BPF_MAX_ENTRIES_CAP {
                    return Err(SyscallError::E2BIG);
                }
                let st = get_bpf_map_state_with_access(map_fd, false, true)?;
                if st.is_frozen() {
                    return Err(SyscallError::EPERM);
                }
                if !matches!(
                    st.map_type,
                    BPF_MAP_TYPE_HASH
                        | BPF_MAP_TYPE_PERCPU_HASH
                        | BPF_MAP_TYPE_LRU_HASH
                        | BPF_MAP_TYPE_PROG_ARRAY
                        | BPF_MAP_TYPE_DEVMAP
                        | BPF_MAP_TYPE_CPUMAP
                ) {
                    return Err(SyscallError::EINVAL);
                }
                if req_count == 0 {
                    return Ok(());
                }
                if keys_ptr.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                if size >= 36 {
                    let cnt_ptr = (attr_ptr as usize)
                        .checked_add(32)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    super::memory::verify_user_memory(cnt_ptr as *const u8, 4, true)?;
                }
                let ksz = st.key_size as usize;
                let mut key = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, ksz)
                    .map_err(|_| SyscallError::ENOMEM)?;
                while done < req_count {
                    let ksrc = (keys_ptr as usize)
                        .checked_add((done as usize) * ksz)
                        .ok_or(SyscallError::EFAULT)? as *const u8;
                    copy_from_user(key.as_mut_slice(), ksrc)?;
                    if st.map_type == BPF_MAP_TYPE_PROG_ARRAY {
                        let idx = u32::from_ne_bytes(key.as_slice()[0..4].try_into().unwrap());
                        st.delete_prog_slot(idx)?;
                    } else if matches!(st.map_type, BPF_MAP_TYPE_DEVMAP | BPF_MAP_TYPE_CPUMAP) {
                        let idx = u32::from_ne_bytes(key.as_slice()[0..4].try_into().unwrap());
                        if st.map_type == BPF_MAP_TYPE_DEVMAP {
                            if !current_has_root_cap(CAP_NET_ADMIN)?
                                && !current_has_root_cap(CAP_SYS_ADMIN)?
                            {
                                return Err(SyscallError::EPERM);
                            }
                            let caller_ns_id =
                                crate::net_namespace::current_or_root_net_ns().id().raw();
                            if caller_ns_id != st.owner_net_ns_id {
                                return Err(SyscallError::EPERM);
                            }
                            if idx >= st.max_entries {
                                return Err(SyscallError::EINVAL);
                            }
                        } else if idx >= st.max_entries || (idx as usize) >= cpu_local::MAX_CPUS {
                            return Err(SyscallError::EINVAL);
                        }
                        let k = mm::AdmittedVec::try_copy_from_slice(
                            mm::HeapClass::CoreProcess,
                            key.as_slice(),
                        )
                        .map_err(|_| SyscallError::ENOMEM)?;
                        let v = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 4)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        st.update_owned(k, v, BPF_ANY, true)?;
                    } else {
                        st.delete_key_res(key.as_slice(), true)?;
                    }
                    done += 1;
                }
                Ok(())
            })();
            write_count(done)?;
            res.map(|()| 0)
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

#[cfg(test)]
mod uring_wave4_tests {
    use super::*;

    #[test]
    fn io_uring_extended_opcodes_and_sqpoll_flags_supported() {
        assert!((IORING_SETUP_SUPPORTED_FLAGS & IORING_SETUP_SQPOLL) != 0);
        for op in [
            IORING_OP_NOP,
            IORING_OP_POLL_ADD,
            IORING_OP_POLL_REMOVE,
            IORING_OP_SYNC_FILE_RANGE,
            IORING_OP_SENDMSG,
            IORING_OP_RECVMSG,
            IORING_OP_TIMEOUT,
            IORING_OP_TIMEOUT_REMOVE,
            IORING_OP_ACCEPT,
            IORING_OP_ASYNC_CANCEL,
            IORING_OP_LINK_TIMEOUT,
            IORING_OP_CONNECT,
            IORING_OP_FALLOCATE,
            IORING_OP_OPENAT,
            IORING_OP_CLOSE,
            IORING_OP_FILES_UPDATE,
            IORING_OP_STATX,
            IORING_OP_READ,
            IORING_OP_WRITE,
            IORING_OP_FADVISE,
            IORING_OP_MADVISE,
            IORING_OP_SEND,
            IORING_OP_RECV,
            IORING_OP_OPENAT2,
            IORING_OP_EPOLL_CTL,
            IORING_OP_SPLICE,
            IORING_OP_PROVIDE_BUFFERS,
            IORING_OP_REMOVE_BUFFERS,
            IORING_OP_TEE,
            IORING_OP_SHUTDOWN,
            IORING_OP_RENAMEAT,
            IORING_OP_UNLINKAT,
            IORING_OP_MKDIRAT,
            IORING_OP_SYMLINKAT,
            IORING_OP_LINKAT,
            IORING_OP_MSG_RING,
            IORING_OP_FSETXATTR,
            IORING_OP_SETXATTR,
            IORING_OP_FGETXATTR,
            IORING_OP_GETXATTR,
            IORING_OP_SOCKET,
            IORING_OP_FTRUNCATE,
            IORING_OP_BIND,
            IORING_OP_LISTEN,
        ] {
            assert!(io_uring_op_supported(op), "opcode {} must be supported", op);
            assert!((op as usize) < IORING_OP_LAST_KNOWN);
        }
        assert!(sqpoll_op_supported(IORING_OP_MSG_RING));
        for non_sqpoll_op in [
            IORING_OP_EPOLL_CTL,
            IORING_OP_FSETXATTR,
            IORING_OP_SETXATTR,
            IORING_OP_FGETXATTR,
            IORING_OP_GETXATTR,
            IORING_OP_FTRUNCATE,
            IORING_OP_BIND,
            IORING_OP_LISTEN,
        ] {
            assert!(!sqpoll_op_supported(non_sqpoll_op));
        }
        assert!((IOSQE_SUPPORTED_FLAGS & IOSQE_BUFFER_SELECT) != 0);

        // Validate `IORING_OP_MSG_RING` SQE field contract (`IORING_MSG_DATA` + `FLAGS_PASS`).
        let mut msg_sqe = IoUringSqe {
            opcode: IORING_OP_MSG_RING,
            fd: 3,
            off: 0xdead_beef,
            addr: IORING_MSG_DATA,
            len: 42,
            ..IoUringSqe::default()
        };
        assert_eq!(validate_msg_ring_sqe(&msg_sqe, false, false), Ok(0));
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, true, false),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, false, true),
            Err(SyscallError::EINVAL)
        );
        msg_sqe.splice_fd_in = 0x1234;
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, false, false),
            Err(SyscallError::EINVAL)
        );
        msg_sqe.op_flags = IORING_MSG_RING_FLAGS_PASS;
        assert_eq!(validate_msg_ring_sqe(&msg_sqe, false, false), Ok(0x1234));
        msg_sqe.op_flags = IORING_MSG_RING_CQE_SKIP;
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, false, false),
            Err(SyscallError::EINVAL)
        );
        msg_sqe.op_flags = 0;
        msg_sqe.splice_fd_in = 0;
        msg_sqe.addr = IORING_MSG_SEND_FD;
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, false, false),
            Err(SyscallError::EOPNOTSUPP)
        );
        msg_sqe.addr = 99;
        assert_eq!(
            validate_msg_ring_sqe(&msg_sqe, false, false),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn io_uring_provided_buffers_lifecycle_and_limits() {
        let mut tbl = IoUringProvidedBufTable::new();
        assert_eq!(tbl.pop(7, None).map(|(b, _)| b), Err(SyscallError::ENOBUFS));
        assert_eq!(tbl.remove(7, 1), Err(SyscallError::ENOENT));

        tbl.provide(7, 0x1000_0000, 256, 3, 10, None)
            .expect("provide 3 buffers");
        assert_eq!(tbl.total_count, 3);

        let (b0, _) = tbl.pop(7, None).expect("pop first");
        assert_eq!(
            b0,
            IoUringProvidedBuf {
                addr: 0x1000_0000,
                len: 256,
                bid: 10
            }
        );
        // Restore on transient error preserves FIFO order and count.
        tbl.restore_front(7, b0, None);
        assert_eq!(tbl.total_count, 3);
        let (b0_again, _) = tbl.pop(7, None).expect("pop restored");
        assert_eq!(b0_again.bid, 10);

        let removed = tbl.remove(7, 10).expect("remove remaining");
        assert_eq!(removed, 2);
        assert_eq!(tbl.total_count, 0);
        assert_eq!(tbl.pop(7, None).map(|(b, _)| b), Err(SyscallError::ENOBUFS));

        // Enforces global cap.
        assert_eq!(
            tbl.provide(1, 0x2000_0000, 64, IORING_MAX_PROVIDED_BUFFERS + 1, 0, None),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn io_uring_pbuf_ring_abi_validation_consumption_and_rollback() {
        let mut tbl = IoUringProvidedBufTable::new();

        // Reject non-power-of-two, unaligned, non-zero flags/resv.
        let bad_pow2 = IoUringBufReg {
            ring_addr: 0x1000_0000,
            ring_entries: 3,
            bgid: 1,
            flags: 0,
            resv: [0; 3],
        };
        assert_eq!(
            tbl.register_pbuf_ring(&bad_pow2, None),
            Err(SyscallError::EINVAL)
        );
        let bad_align = IoUringBufReg {
            ring_addr: 0x1000_0008,
            ring_entries: 4,
            bgid: 1,
            flags: 0,
            resv: [0; 3],
        };
        assert_eq!(
            tbl.register_pbuf_ring(&bad_align, None),
            Err(SyscallError::EINVAL)
        );
        let bad_flags = IoUringBufReg {
            ring_addr: 0x1000_0000,
            ring_entries: 4,
            bgid: 1,
            flags: 1,
            resv: [0; 3],
        };
        assert_eq!(
            tbl.register_pbuf_ring(&bad_flags, None),
            Err(SyscallError::EINVAL)
        );

        // Simulate a 4-entry page-aligned user-mapped ring in a 64-byte stack buffer.
        let mut ring_mem = [0u8; 64];
        let base: usize = 0x4000_0000;
        let reg = IoUringBufReg {
            ring_addr: base as u64,
            ring_entries: 4,
            bgid: 9,
            flags: 0,
            resv: [0; 3],
        };
        tbl.register_pbuf_ring(&reg, None)
            .expect("register pbuf ring");
        // Duplicate bgid fails with EEXIST.
        assert_eq!(
            tbl.register_pbuf_ring(&reg, None),
            Err(SyscallError::EEXIST)
        );

        let read_mem =
            |ring_mem: &[u8; 64], addr: usize, out: &mut [u8]| -> Result<(), SyscallError> {
                let off = addr.checked_sub(base).ok_or(SyscallError::EFAULT)?;
                if off + out.len() > ring_mem.len() {
                    return Err(SyscallError::EFAULT);
                }
                out.copy_from_slice(&ring_mem[off..off + out.len()]);
                Ok(())
            };

        // Empty ring (head == tail == 0) returns ENOBUFS.
        assert_eq!(
            tbl.pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
                .err(),
            Some(SyscallError::ENOBUFS)
        );

        // Publish 2 entries (tail = 2 at offset 14).
        let write_entry = |mem: &mut [u8; 64], idx: usize, addr: u64, len: u32, bid: u16| {
            let off = idx * 16;
            mem[off..off + 8].copy_from_slice(&addr.to_ne_bytes());
            mem[off + 8..off + 12].copy_from_slice(&len.to_ne_bytes());
            mem[off + 12..off + 14].copy_from_slice(&bid.to_ne_bytes());
        };
        write_entry(&mut ring_mem, 0, 0x5000_0000, 1024, 100);
        write_entry(&mut ring_mem, 1, 0x5000_1000, 2048, 101);
        ring_mem[IORING_PBUF_RING_TAIL_OFF..IORING_PBUF_RING_TAIL_OFF + 2]
            .copy_from_slice(&2u16.to_ne_bytes());

        let p0 = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop slot 0");
        assert_eq!(p0.buf.addr, 0x5000_0000);
        assert_eq!(p0.buf.len, 1024);
        assert_eq!(p0.buf.bid, 100);

        // Contiguous rollback rewinds head cleanly.
        tbl.restore_picked(9, p0);
        let p0_again = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop slot 0 again");
        assert_eq!(p0_again.buf.bid, 100);

        // Out-of-order rollback (after slot 1 consumed) preserves p0_again in `returned`,
        // and re-popping then rolling back p_returned AGAIN must NOT rewind `ring.head`
        // onto the already-completed slot 1 (`bid = 101`) or lose `bid = 100`.
        let p1 = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop slot 1");
        assert_eq!(p1.buf.bid, 101);
        tbl.restore_picked(9, p0_again);
        let p_returned = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop returned slot 0");
        assert_eq!(p_returned.buf.bid, 100);
        // Roll back the re-popped buffer a second time: head must remain at 2,
        // so the next pop returns bid 100 again and NEVER re-hands out bid 101.
        tbl.restore_picked(9, p_returned);
        let p_returned_again = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop returned slot 0 a second time");
        assert_eq!(p_returned_again.buf.bid, 100);
        tbl.commit_picked(9, &p1);
        tbl.commit_picked(9, &p_returned_again);
        assert_eq!(
            tbl.pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
                .err(),
            Some(SyscallError::ENOBUFS)
        );
        // Verify concurrent multi-slot reservation: publish slots 2 & 3 (tail = 4),
        // pop both concurrently, then roll back both out of order without losing either.
        write_entry(&mut ring_mem, 2, 0x5000_2000, 512, 102);
        write_entry(&mut ring_mem, 3, 0x5000_3000, 512, 103);
        ring_mem[IORING_PBUF_RING_TAIL_OFF..IORING_PBUF_RING_TAIL_OFF + 2]
            .copy_from_slice(&4u16.to_ne_bytes());
        let p2 = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop slot 2");
        let p3 = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("pop slot 3");
        assert_eq!(tbl.pbuf_rings.get(&9).unwrap().inflight_slots, 2);
        tbl.restore_picked(9, p2);
        tbl.restore_picked(9, p3);
        assert_eq!(tbl.pbuf_rings.get(&9).unwrap().inflight_slots, 0);
        let r_a = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("re-pop first restored");
        let r_b = tbl
            .pop_pbuf_ring_with(9, |a, o| read_mem(&ring_mem, a, o))
            .expect("re-pop second restored");
        assert_ne!(r_a.buf.bid, r_b.buf.bid);
        assert!(matches!(r_a.buf.bid, 102 | 103) && matches!(r_b.buf.bid, 102 | 103));
        tbl.commit_picked(9, &r_a);
        tbl.commit_picked(9, &r_b);
        assert_eq!(tbl.pbuf_rings.get(&9).unwrap().inflight_slots, 0);

        // Unregister rejects non-zero addr/entries and succeeds when zeroed.
        assert_eq!(tbl.unregister_pbuf_ring(&reg), Err(SyscallError::EINVAL));
        let unreg = IoUringBufReg {
            ring_addr: 0,
            ring_entries: 0,
            bgid: 9,
            flags: 0,
            resv: [0; 3],
        };
        tbl.unregister_pbuf_ring(&unreg)
            .expect("unregister pbuf ring");
        assert_eq!(tbl.unregister_pbuf_ring(&unreg), Err(SyscallError::ENOENT));
    }

    #[test]
    fn io_uring_pbuf_ring_conflict_with_legacy_provide_and_remove() {
        let mut tbl = IoUringProvidedBufTable::new();
        let reg = IoUringBufReg {
            ring_addr: 0x6000_0000,
            ring_entries: 8,
            bgid: 4,
            flags: 0,
            resv: [0; 3],
        };
        tbl.register_pbuf_ring(&reg, None).expect("register bgid 4");
        // Legacy PROVIDE_BUFFERS and REMOVE_BUFFERS cannot touch a registered pbuf ring.
        assert_eq!(
            tbl.provide(4, 0x7000_0000, 128, 2, 0, None),
            Err(SyscallError::EEXIST)
        );
        assert_eq!(tbl.remove(4, 1), Err(SyscallError::EINVAL));

        // Legacy group on bgid 5 blocks registering a pbuf ring on bgid 5.
        tbl.provide(5, 0x7000_0000, 128, 1, 0, None)
            .expect("provide bgid 5");
        let reg5 = IoUringBufReg {
            ring_addr: 0x6000_1000,
            ring_entries: 8,
            bgid: 5,
            flags: 0,
            resv: [0; 3],
        };
        assert_eq!(
            tbl.register_pbuf_ring(&reg5, None),
            Err(SyscallError::EEXIST)
        );
    }

    #[test]
    fn io_uring_multishot_accept_and_recv_flag_validation() {
        let mut accept_sqe = IoUringSqe {
            opcode: IORING_OP_ACCEPT,
            flags: 0,
            ioprio: IORING_ACCEPT_MULTISHOT,
            fd: 3,
            off: 0,
            addr: 0,
            len: 0,
            op_flags: SOCK_NONBLOCK | SOCK_CLOEXEC,
            user_data: 0x1111,
            buf_index: 0,
            personality: 0,
            splice_fd_in: 0,
            addr3: 0,
            pad2: 0,
        };
        assert!(validate_multishot_accept_sqe(&accept_sqe, false, false).is_ok());
        // Non-zero addr/off, fixed, buffer_select, or invalid flags must fail with EINVAL.
        accept_sqe.addr = 0x1000;
        assert_eq!(
            validate_multishot_accept_sqe(&accept_sqe, false, false),
            Err(SyscallError::EINVAL)
        );
        accept_sqe.addr = 0;
        assert_eq!(
            validate_multishot_accept_sqe(&accept_sqe, true, false),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_multishot_accept_sqe(&accept_sqe, false, true),
            Err(SyscallError::EINVAL)
        );

        let mut recv_sqe = IoUringSqe {
            opcode: IORING_OP_RECV,
            flags: IOSQE_BUFFER_SELECT,
            ioprio: IORING_RECV_MULTISHOT,
            fd: 4,
            off: 0,
            addr: 0,
            len: 0,
            op_flags: MSG_DONTWAIT,
            user_data: 0x2222,
            buf_index: 7,
            personality: 0,
            splice_fd_in: 0,
            addr3: 0,
            pad2: 0,
        };
        assert!(validate_multishot_recv_sqe(&recv_sqe, false, true).is_ok());
        // Missing IOSQE_BUFFER_SELECT, non-zero len, or MSG_PEEK must fail with EINVAL.
        assert_eq!(
            validate_multishot_recv_sqe(&recv_sqe, false, false),
            Err(SyscallError::EINVAL)
        );
        recv_sqe.len = 64;
        assert_eq!(
            validate_multishot_recv_sqe(&recv_sqe, false, true),
            Err(SyscallError::EINVAL)
        );
        recv_sqe.len = 0;
        recv_sqe.op_flags = MSG_PEEK;
        assert_eq!(
            validate_multishot_recv_sqe(&recv_sqe, false, true),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn bpf_btf_validation_and_registry() {
        let mut raw = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        let mut blob = [0u8; 32];
        blob[0..2].copy_from_slice(&BTF_MAGIC.to_le_bytes());
        blob[2] = BTF_VERSION;
        blob[3] = 0;
        blob[4..8].copy_from_slice(&24u32.to_le_bytes());
        blob[8..12].copy_from_slice(&0u32.to_le_bytes());
        blob[12..16].copy_from_slice(&0u32.to_le_bytes());
        blob[16..20].copy_from_slice(&0u32.to_le_bytes());
        blob[20..24].copy_from_slice(&8u32.to_le_bytes());
        blob[24..32].copy_from_slice(b"\0nilix\0\0");
        assert!(validate_btf_blob(&blob).is_ok());

        let mut bad = blob;
        bad[0] = 0;
        assert_eq!(validate_btf_blob(&bad), Err(SyscallError::EINVAL));

        let mut bad_str = blob;
        bad_str[31] = b'x';
        assert_eq!(validate_btf_blob(&bad_str), Err(SyscallError::EINVAL));

        raw.try_reserve_exact(blob.len()).unwrap();
        for b in blob {
            raw.try_push(b).unwrap();
        }
        let state = register_bpf_btf_blob(raw).expect("valid BTF registers");
        let found = lookup_bpf_btf_by_id(state.id).expect("lookup by id");
        assert_eq!(found.id, state.id);
        assert_eq!(found.str_len, 8);
        assert!(next_bpf_btf_id(state.id - 1).is_some());
    }

    #[test]
    fn bpf_lru_hash_ringbuf_weak_registry_and_perf_groups() {
        use crate::ebpf::BpfMapRuntime;
        mm::publish_heap_budgets();

        // 1. BPF_MAP_TYPE_LRU_HASH: evicts LRU entry when full; lookup refreshes MRU order.
        let lru = Arc::try_new(BpfMapState {
            id: 9001,
            map_type: BPF_MAP_TYPE_LRU_HASH,
            key_size: 4,
            value_size: 4,
            max_entries: 2,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("lru map");
        assert_eq!(
            lru.update_copy(&1u32.to_ne_bytes(), &10u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            lru.update_copy(&2u32.to_ne_bytes(), &20u32.to_ne_bytes(), BPF_ANY),
            0
        );
        // Touch key 1 so key 2 becomes least-recently-used.
        let mut val_out = [0u8; 4];
        assert!(lru.lookup_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 10);
        // Insert key 3 -> must evict key 2, keeping keys 1 and 3!
        assert_eq!(
            lru.update_copy(&3u32.to_ne_bytes(), &30u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(!lru.lookup_copy(&2u32.to_ne_bytes(), &mut val_out));
        assert!(lru.lookup_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert!(lru.lookup_copy(&3u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 30);

        // 1a. Non-deleting `batch_lookup_step` on `LRU_HASH` walks all entries in stable
        // slot order independent of LRU recency promotion (an intervening `lookup_full_copy`
        // must neither duplicate key 1 nor skip key 3), without disturbing LRU recency itself.
        let mut bk = [0u8; 4];
        let mut bv = [0u8; 4];
        let c1 = lru
            .batch_lookup_step(0, false, &mut bk, &mut bv)
            .expect("batch step 0")
            .expect("entry 0");
        assert!(c1 > 0);
        assert_eq!(u32::from_ne_bytes(bk), 1);
        assert_eq!(u32::from_ne_bytes(bv), 10);
        // Intervening lookup promotes key 1 to MRU; resuming from cursor `c1` must still visit key 3!
        assert!(lru.lookup_full_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 10);
        let c2 = lru
            .batch_lookup_step(c1, false, &mut bk, &mut bv)
            .expect("batch step 1")
            .expect("entry 1");
        assert!(c2 > c1);
        assert_eq!(u32::from_ne_bytes(bk), 3);
        assert_eq!(u32::from_ne_bytes(bv), 30);
        assert_eq!(
            lru.batch_lookup_step(c2, false, &mut bk, &mut bv)
                .expect("batch end"),
            None
        );
        // Key 3 is now least-recently-used (batch step 1 did NOT promote key 3 over key 1),
        // so inserting key 4 must evict key 3 while retaining key 1 and key 4.
        assert_eq!(
            lru.update_copy(&4u32.to_ne_bytes(), &40u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(!lru.lookup_copy(&3u32.to_ne_bytes(), &mut val_out));
        // `lookup_and_delete_full_copy` pops key 1 and returns ENOENT on repeat.
        assert_eq!(
            lru.lookup_and_delete_full_copy(&1u32.to_ne_bytes(), &mut val_out),
            Ok(())
        );
        assert_eq!(u32::from_ne_bytes(val_out), 10);
        assert_eq!(
            lru.lookup_and_delete_full_copy(&1u32.to_ne_bytes(), &mut val_out),
            Err(SyscallError::ENOENT)
        );
        // Deleting batch step honors `cursor` (returns each removed entry's `seq` and
        // never deletes already-visited keys when continued from a non-zero/EOF cursor).
        assert_eq!(
            lru.update_copy(&5u32.to_ne_bytes(), &50u32.to_ne_bytes(), BPF_ANY),
            0
        );
        // Peek key 4 with non-deleting lookup, then continue with deleting batch from key 4's
        // cursor: only key 5 must be deleted, leaving key 4 intact, and continuing at key 5's
        // EOF cursor must return Ok(None) without deleting key 4!
        let peek4 = lru
            .batch_lookup_step(0, false, &mut bk, &mut bv)
            .expect("peek key 4")
            .expect("key 4 present");
        assert_eq!(u32::from_ne_bytes(bk), 4);
        let del_cur5 = lru
            .batch_lookup_step(peek4, true, &mut bk, &mut bv)
            .expect("batch delete after key 4")
            .expect("popped key 5");
        assert!(del_cur5 > 0);
        assert_eq!(u32::from_ne_bytes(bk), 5);
        assert_eq!(u32::from_ne_bytes(bv), 50);
        assert_eq!(
            lru.batch_lookup_step(del_cur5, true, &mut bk, &mut bv)
                .expect("batch delete at EOF cursor"),
            None
        );
        assert!(lru.lookup_copy(&4u32.to_ne_bytes(), &mut val_out));
        // Now drain remaining key 4 from cursor 0.
        let del_cur4 = lru
            .batch_lookup_step(0, true, &mut bk, &mut bv)
            .expect("batch delete from 0")
            .expect("popped key 4");
        assert!(del_cur4 > 0);
        assert_eq!(u32::from_ne_bytes(bk), 4);
        assert_eq!(u32::from_ne_bytes(bv), 40);
        assert_eq!(
            lru.batch_lookup_step(del_cur4, true, &mut bk, &mut bv)
                .expect("batch delete empty"),
            None
        );
        // Re-populate key 1, then freeze: userspace updates/deletes/pops fail with EPERM,
        // while reads and BpfMapRuntime::update_copy remain allowed (Linux semantics).
        assert_eq!(
            lru.update_copy(&1u32.to_ne_bytes(), &10u32.to_ne_bytes(), BPF_ANY),
            0
        );
        lru.freeze().expect("first freeze succeeds");
        assert_eq!(lru.freeze(), Err(SyscallError::EBUSY));
        assert!(lru.is_frozen());
        let fk =
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &1u32.to_ne_bytes())
                .expect("fk");
        let fv =
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &99u32.to_ne_bytes())
                .expect("fv");
        assert_eq!(
            lru.update_owned(fk, fv, BPF_ANY, true),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            lru.delete_key_res(&1u32.to_ne_bytes(), true),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            lru.lookup_and_delete_full_copy(&1u32.to_ne_bytes(), &mut val_out),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            lru.batch_lookup_step(0, true, &mut bk, &mut bv),
            Err(SyscallError::EPERM)
        );
        assert!(lru.lookup_full_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 10);
        // In-program write via BpfMapRuntime still succeeds on a frozen map (unless BPF_F_RDONLY_PROG).
        assert_eq!(
            lru.update_copy(&1u32.to_ne_bytes(), &55u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(lru.lookup_full_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 55);
        assert_eq!(lru.delete_key(&1u32.to_ne_bytes()), 0);
        assert!(!lru.lookup_copy(&1u32.to_ne_bytes(), &mut val_out));

        // Verify swap-remove + backward-shift hash index + intrusive LRU & GET_NEXT_KEY
        // iteration list integrity: deleting A after fetching B = GET_NEXT_KEY(A) must
        // still yield C = GET_NEXT_KEY(B) even though swap-remove moves C into slot 0.
        let iter_hash = Arc::try_new(BpfMapState {
            id: 9004,
            map_type: BPF_MAP_TYPE_LRU_HASH,
            key_size: 4,
            value_size: 4,
            max_entries: 4,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("iter hash");
        assert_eq!(
            iter_hash.update_copy(&10u32.to_ne_bytes(), &100u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            iter_hash.update_copy(&20u32.to_ne_bytes(), &200u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            iter_hash.update_copy(&30u32.to_ne_bytes(), &300u32.to_ne_bytes(), BPF_ANY),
            0
        );
        // Deleting already-processed key 10 between batch calls (swap-removing 30 into slot 0)
        // must still let `batch_lookup_step` resume and visit both 20 and 30 without skipping 30!
        let b_cur1 = iter_hash
            .batch_lookup_step(0, false, &mut bk, &mut bv)
            .expect("iter batch 0")
            .expect("key 10");
        assert_eq!(u32::from_ne_bytes(bk), 10);
        assert_eq!(u32::from_ne_bytes(bv), 100);
        // Promoting key 10 in LRU must not disturb GET_NEXT_KEY or batch order [10, 20, 30].
        assert!(iter_hash.lookup_copy(&10u32.to_ne_bytes(), &mut val_out));
        let mut nk = [0u8; 4];
        assert!(iter_hash.next_key_copy(None, &mut nk));
        assert_eq!(u32::from_ne_bytes(nk), 10);
        assert!(iter_hash.next_key_copy(Some(&10u32.to_ne_bytes()), &mut nk));
        assert_eq!(u32::from_ne_bytes(nk), 20);
        // Delete 10 (swap-removes 30 into slot 0): both GET_NEXT_KEY(20) and resumed batch must visit 20 then 30!
        assert_eq!(iter_hash.delete_key(&10u32.to_ne_bytes()), 0);
        assert!(!iter_hash.lookup_copy(&10u32.to_ne_bytes(), &mut val_out));
        let b_cur2 = iter_hash
            .batch_lookup_step(b_cur1, false, &mut bk, &mut bv)
            .expect("iter batch 1")
            .expect("key 20");
        assert_eq!(u32::from_ne_bytes(bk), 20);
        assert_eq!(u32::from_ne_bytes(bv), 200);
        let b_cur3 = iter_hash
            .batch_lookup_step(b_cur2, false, &mut bk, &mut bv)
            .expect("iter batch 2")
            .expect("key 30");
        assert_eq!(u32::from_ne_bytes(bk), 30);
        assert_eq!(u32::from_ne_bytes(bv), 300);
        assert_eq!(
            iter_hash
                .batch_lookup_step(b_cur3, false, &mut bk, &mut bv)
                .expect("iter batch end"),
            None
        );
        assert!(iter_hash.next_key_copy(Some(&20u32.to_ne_bytes()), &mut nk));
        assert_eq!(u32::from_ne_bytes(nk), 30);
        assert!(!iter_hash.next_key_copy(Some(&30u32.to_ne_bytes()), &mut nk));
        assert!(iter_hash.lookup_copy(&30u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 300);
        assert_eq!(iter_hash.delete_key(&20u32.to_ne_bytes()), 0);
        assert_eq!(iter_hash.delete_key(&30u32.to_ne_bytes()), 0);
        assert!(!iter_hash.next_key_copy(None, &mut nk));

        // Verify `u32::MAX -> 1` sequence rollover preserves outstanding batch cursors
        // on a 3-slot LRU map without skipping surviving keys.
        let roll_lru = Arc::try_new(BpfMapState {
            id: 9005,
            map_type: BPF_MAP_TYPE_LRU_HASH,
            key_size: 4,
            value_size: 4,
            max_entries: 3,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries {
                items: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                hash_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                hash_seed: next_bpf_hash_seed(),
                seq_index: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                lru_head: BPF_HASH_EMPTY,
                lru_tail: BPF_HASH_EMPTY,
                iter_head: BPF_HASH_EMPTY,
                iter_tail: BPF_HASH_EMPTY,
                next_seq: u32::MAX - 2,
                min_valid_seq: None,
                batch_hints: [BPF_HASH_EMPTY; BPF_BATCH_HINT_SLOTS],
                batch_hint_cursor: 0,
            }),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("roll_lru");
        assert_eq!(
            roll_lru.update_copy(&1u32.to_ne_bytes(), &10u32.to_ne_bytes(), BPF_ANY),
            0
        ); // seq = MAX - 2
        assert_eq!(
            roll_lru.update_copy(&2u32.to_ne_bytes(), &20u32.to_ne_bytes(), BPF_ANY),
            0
        ); // seq = MAX - 1
        assert_eq!(
            roll_lru.update_copy(&3u32.to_ne_bytes(), &30u32.to_ne_bytes(), BPF_ANY),
            0
        ); // seq = MAX, next_seq wraps to 1
        let r_cur1 = roll_lru
            .batch_lookup_step(0, false, &mut bk, &mut bv)
            .expect("roll batch 0")
            .expect("key 1");
        assert_eq!(u32::from_ne_bytes(bk), 1);
        assert_eq!(r_cur1, u32::MAX - 2);
        // Insert key 4 (evicts key 1, assigns seq = 1, next_seq = 2): resuming from
        // `r_cur1 = MAX - 2` must visit keys 2, 3, and 4 in order without skipping!
        assert_eq!(
            roll_lru.update_copy(&4u32.to_ne_bytes(), &40u32.to_ne_bytes(), BPF_ANY),
            0
        );
        let r_cur2 = roll_lru
            .batch_lookup_step(r_cur1, false, &mut bk, &mut bv)
            .expect("roll batch 1")
            .expect("key 2");
        assert_eq!(u32::from_ne_bytes(bk), 2);
        assert_eq!(u32::from_ne_bytes(bv), 20);
        let r_cur3 = roll_lru
            .batch_lookup_step(r_cur2, false, &mut bk, &mut bv)
            .expect("roll batch 2")
            .expect("key 3");
        assert_eq!(u32::from_ne_bytes(bk), 3);
        assert_eq!(u32::from_ne_bytes(bv), 30);
        let r_cur4 = roll_lru
            .batch_lookup_step(r_cur3, false, &mut bk, &mut bv)
            .expect("roll batch 3")
            .expect("key 4");
        assert_eq!(u32::from_ne_bytes(bk), 4);
        assert_eq!(u32::from_ne_bytes(bv), 40);
        assert_eq!(r_cur4, 1);
        assert_eq!(
            roll_lru
                .batch_lookup_step(r_cur4, false, &mut bk, &mut bv)
                .expect("roll batch end"),
            None
        );
        // Verify two interleaved readers alternating `LOOKUP_BATCH(count=1)` both
        // resolve their cursors in O(1) via `seq_index` without interfering.
        let mut ra = 0u32;
        let mut rb = 0u32;
        let mut seen_a = [0u32; 3];
        let mut seen_b = [0u32; 3];
        for i in 0..3 {
            ra = roll_lru
                .batch_lookup_step(ra, false, &mut bk, &mut bv)
                .expect("reader A step")
                .expect("reader A item");
            seen_a[i] = u32::from_ne_bytes(bk);
            rb = roll_lru
                .batch_lookup_step(rb, false, &mut bk, &mut bv)
                .expect("reader B step")
                .expect("reader B item");
            seen_b[i] = u32::from_ne_bytes(bk);
        }
        assert_eq!(seen_a, [2, 3, 4]);
        assert_eq!(seen_b, [2, 3, 4]);
        assert_eq!(
            roll_lru
                .batch_lookup_step(ra, false, &mut bk, &mut bv)
                .expect("reader A end"),
            None
        );
        assert_eq!(
            roll_lru
                .batch_lookup_step(rb, false, &mut bk, &mut bv)
                .expect("reader B end"),
            None
        );
        // Trigger `0x7fff_fff0` compaction during LRU eviction on the last slot and
        // confirm both (a) pre-compaction cursors are invalidated with `EAGAIN` before
        // selecting any victim, and (b) deleting the replaced slot leaves zero stale
        // references in `seq_index`.
        {
            let mut entries = roll_lru.entries.lock();
            let oldest = entries.items.as_slice()[entries.iter_head as usize].seq;
            entries.next_seq = oldest.wrapping_add(0x7fff_fff1);
            if entries.next_seq == 0 {
                entries.next_seq = 1;
            }
        }
        assert_eq!(
            roll_lru.update_copy(&5u32.to_ne_bytes(), &50u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            roll_lru.batch_lookup_step(ra, true, &mut bk, &mut bv),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(
            roll_lru.batch_lookup_step(rb, false, &mut bk, &mut bv),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(roll_lru.delete_key(&5u32.to_ne_bytes()), 0);
        let mut comp_cur = 0u32;
        let mut comp_seen = 0usize;
        while let Some(next_c) = roll_lru
            .batch_lookup_step(comp_cur, false, &mut bk, &mut bv)
            .expect("post-compaction batch")
        {
            comp_cur = next_c;
            comp_seen += 1;
        }
        assert_eq!(comp_seen, 2);

        // Non-evicting hash compaction: keep key A (1) live while advancing `next_seq`
        // so inserting tail B (2) puts A's age at `0x7fff_fff0`, save B's cursor, then
        // insert C (3) to trigger compaction. Resuming `LOOKUP_AND_DELETE_BATCH` or
        // `LOOKUP_BATCH` at the saved pre-compaction cursor must return `EAGAIN` without
        // deleting A, and restarting from 0 visits A, B, C cleanly.
        let comp_hash = Arc::try_new(BpfMapState {
            id: 9012,
            map_type: BPF_MAP_TYPE_HASH,
            key_size: 4,
            value_size: 4,
            max_entries: 4,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("comp_hash map");
        assert_eq!(
            comp_hash.update_copy(&1u32.to_ne_bytes(), &10u32.to_ne_bytes(), BPF_ANY),
            0
        );
        {
            let mut entries = comp_hash.entries.lock();
            let oldest = entries.items.as_slice()[entries.iter_head as usize].seq;
            // After inserting B, `next_seq` will be `oldest + 0x7fff_fff0`.
            entries.next_seq = oldest.wrapping_add(0x7fff_ffef);
        }
        assert_eq!(
            comp_hash.update_copy(&2u32.to_ne_bytes(), &20u32.to_ne_bytes(), BPF_ANY),
            0
        );
        let cur_a = comp_hash
            .batch_lookup_step(0, false, &mut bk, &mut bv)
            .expect("comp_hash step A")
            .expect("comp_hash A");
        assert_eq!(u32::from_ne_bytes(bk), 1);
        let saved_b_cur = comp_hash
            .batch_lookup_step(cur_a, false, &mut bk, &mut bv)
            .expect("comp_hash step B")
            .expect("comp_hash B");
        assert_eq!(u32::from_ne_bytes(bk), 2);
        // Inserting C triggers `0x7fff_fff0` compaction, renumbering A and B at `next_seq`.
        assert_eq!(
            comp_hash.update_copy(&3u32.to_ne_bytes(), &30u32.to_ne_bytes(), BPF_ANY),
            0
        );
        // Pre-compaction tail cursor is still young in raw distance, yet must be rejected
        // with `EAGAIN` before deleting any key.
        assert_eq!(
            comp_hash.batch_lookup_step(saved_b_cur, true, &mut bk, &mut bv),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(
            comp_hash.batch_lookup_step(saved_b_cur, false, &mut bk, &mut bv),
            Err(SyscallError::EAGAIN)
        );
        assert!(comp_hash.lookup_copy(&1u32.to_ne_bytes(), &mut bv));
        assert!(comp_hash.lookup_copy(&2u32.to_ne_bytes(), &mut bv));
        assert!(comp_hash.lookup_copy(&3u32.to_ne_bytes(), &mut bv));
        // Restarting from cursor 0 after compaction walks A, B, C cleanly.
        let mut restart_cur = 0u32;
        let mut restart_keys = [0u32; 3];
        for slot in &mut restart_keys {
            restart_cur = comp_hash
                .batch_lookup_step(restart_cur, false, &mut bk, &mut bv)
                .expect("post-compaction restart step")
                .expect("post-compaction restart item");
            *slot = u32::from_ne_bytes(bk);
        }
        assert_eq!(restart_keys, [1, 2, 3]);
        assert_eq!(
            comp_hash
                .batch_lookup_step(restart_cur, false, &mut bk, &mut bv)
                .expect("post-compaction restart end"),
            None
        );

        // 1b. `LRU_HASH` with `max_entries == 1`: evicting the sole entry must retain capacity.
        let lru1 = Arc::try_new(BpfMapState {
            id: 9003,
            map_type: BPF_MAP_TYPE_LRU_HASH,
            key_size: 4,
            value_size: 4,
            max_entries: 1,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("lru1 map");
        assert_eq!(
            lru1.update_copy(&1u32.to_ne_bytes(), &11u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            lru1.update_copy(&2u32.to_ne_bytes(), &22u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(!lru1.lookup_copy(&1u32.to_ne_bytes(), &mut val_out));
        assert!(lru1.lookup_copy(&2u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 22);

        // 1c. `RestrictedBpfMapRuntime` enforces `BPF_F_RDONLY` / `BPF_F_WRONLY` rights.
        let ro_rt = RestrictedBpfMapRuntime {
            inner: Arc::clone(&lru1),
            can_read: true,
            can_write: false,
        };
        assert!(ro_rt.lookup_copy(&2u32.to_ne_bytes(), &mut val_out));
        assert_eq!(
            ro_rt.update_copy(&2u32.to_ne_bytes(), &99u32.to_ne_bytes(), BPF_ANY),
            SyscallError::EPERM as i64
        );
        assert_eq!(
            ro_rt.delete_key(&2u32.to_ne_bytes()),
            SyscallError::EPERM as i64
        );
        let wo_rt = RestrictedBpfMapRuntime {
            inner: Arc::clone(&lru1),
            can_read: false,
            can_write: true,
        };
        assert!(!wo_rt.lookup_copy(&2u32.to_ne_bytes(), &mut val_out));
        assert_eq!(
            wo_rt.update_copy(&2u32.to_ne_bytes(), &77u32.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(lru1.lookup_copy(&2u32.to_ne_bytes(), &mut val_out));
        assert_eq!(u32::from_ne_bytes(val_out), 77);
        assert_eq!(bpf_map_access_from_open_flags(0), Ok((true, true)));
        assert_eq!(
            bpf_map_access_from_open_flags(BPF_F_RDONLY),
            Ok((true, false))
        );
        assert_eq!(
            bpf_map_access_from_open_flags(BPF_F_WRONLY),
            Ok((false, true))
        );
        assert_eq!(
            bpf_map_access_from_open_flags(BPF_F_RDONLY | BPF_F_WRONLY),
            Err(SyscallError::EINVAL)
        );
        // Map-level `BPF_F_RDONLY` / `BPF_F_WRONLY` cannot be escalated on reopen.
        assert_eq!(bpf_map_effective_access(0, 0), Ok((true, true)));
        assert_eq!(bpf_map_effective_access(BPF_F_RDONLY, 0), Ok((true, false)));
        assert_eq!(
            bpf_map_effective_access(BPF_F_RDONLY, BPF_F_RDONLY),
            Ok((true, false))
        );
        assert_eq!(
            bpf_map_effective_access(BPF_F_RDONLY, BPF_F_WRONLY),
            Err(SyscallError::EACCES)
        );
        assert_eq!(bpf_map_effective_access(BPF_F_WRONLY, 0), Ok((false, true)));
        assert_eq!(
            bpf_map_effective_access(BPF_F_WRONLY, BPF_F_WRONLY),
            Ok((false, true))
        );
        assert_eq!(
            bpf_map_effective_access(BPF_F_WRONLY, BPF_F_RDONLY),
            Err(SyscallError::EACCES)
        );
        // `BPF_F_RDONLY_PROG` rejects `bpf_map_update_elem` at verify time while permitting lookup.
        let ro_prog_update: [[u8; 8]; 10] = [
            [0x62, 0x0a, 0xfc, 0xff, 0, 0, 0, 0], // *(u32*)(r10 - 4) = 0
            [0x62, 0x0a, 0xf8, 0xff, 1, 0, 0, 0], // *(u32*)(r10 - 8) = 1
            [0x18, 0x11, 0, 0, 0, 0, 0, 0],       // r1 = map_fd(0)
            [0x00, 0x00, 0, 0, 0, 0, 0, 0],
            [0xbf, 0xa2, 0, 0, 0, 0, 0, 0],
            [0x07, 0x02, 0, 0, 0xfc, 0xff, 0xff, 0xff],
            [0xbf, 0xa3, 0, 0, 0, 0, 0, 0],
            [0x07, 0x03, 0, 0, 0xf8, 0xff, 0xff, 0xff],
            [0xb7, 0x04, 0, 0, 0, 0, 0, 0],
            [0x85, 0x00, 0, 0, 2, 0, 0, 0], // call bpf_map_update_elem
        ];
        assert_eq!(
            crate::ebpf::verify_ebpf_program_with_options(
                &ro_prog_update,
                |_| {
                    Ok(crate::ebpf::BpfMapMeta {
                        map_idx: 0,
                        map_type: BPF_MAP_TYPE_ARRAY,
                        key_size: 4,
                        value_size: 4,
                        can_read: (BPF_F_RDONLY_PROG & BPF_F_WRONLY_PROG) == 0,
                        can_write: (BPF_F_RDONLY_PROG & BPF_F_RDONLY_PROG) == 0,
                    })
                },
                None,
                false,
                false,
            )
            .err(),
            Some(SyscallError::EACCES)
        );
        // Pinned prog/link `BPF_OBJ_GET` flag rules.
        assert_eq!(validate_bpf_obj_get_non_map_flags(false, 0), Ok(()));
        assert_eq!(
            validate_bpf_obj_get_non_map_flags(false, BPF_F_RDONLY),
            Ok(())
        );
        assert_eq!(
            validate_bpf_obj_get_non_map_flags(false, BPF_F_WRONLY),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(validate_bpf_obj_get_non_map_flags(true, 0), Ok(()));
        assert_eq!(
            validate_bpf_obj_get_non_map_flags(true, BPF_F_RDONLY),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_bpf_obj_get_non_map_flags(true, BPF_F_WRONLY),
            Err(SyscallError::EINVAL)
        );

        // 2. BPF_MAP_TYPE_RINGBUF output/pop and bounded capacity EAGAIN.
        let rb = Arc::try_new(BpfMapState {
            id: 9002,
            map_type: BPF_MAP_TYPE_RINGBUF,
            key_size: 0,
            value_size: 0,
            max_entries: 16,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("ringbuf map");
        assert_eq!(rb.ringbuf_output(b"abcdefgh", 0), 0);
        assert_eq!(rb.ringbuf_output(b"12345678", BPF_RB_NO_WAKEUP), 0);
        // Ring is now at 16/16 bytes -> next output returns -EAGAIN.
        assert_eq!(rb.ringbuf_output(b"x", 0), SyscallError::EAGAIN as i64);
        assert_eq!(rb.ringbuf_output(b"x", 99), SyscallError::EINVAL as i64);
        assert_eq!(rb.ringbuf_pop().expect("rec1").as_slice(), b"abcdefgh");
        assert_eq!(rb.ringbuf_output(b"z", BPF_RB_FORCE_WAKEUP), 0);
        assert_eq!(rb.ringbuf_pop().expect("rec2").as_slice(), b"12345678");
        assert_eq!(rb.ringbuf_pop().expect("rec3").as_slice(), b"z");
        assert!(rb.ringbuf_pop().is_none());

        // 3. Weak live-object registry lookup, next_id, and auto-prune on drop.
        let reg: spin::Mutex<mm::AdmittedVec<(u32, alloc::sync::Weak<BpfMapState>)>> =
            spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess));
        register_weak_bpf_obj(&reg, lru.id, &lru).expect("register lru");
        register_weak_bpf_obj(&reg, rb.id, &rb).expect("register rb");
        assert_eq!(next_weak_bpf_id(&reg, 0), Some(9001));
        assert_eq!(next_weak_bpf_id(&reg, 9001), Some(9002));
        assert_eq!(next_weak_bpf_id(&reg, 9002), None);
        assert_eq!(lookup_weak_bpf_obj(&reg, 9001).expect("found").id, 9001);
        drop(lru);
        assert!(lookup_weak_bpf_obj(&reg, 9001).is_none());
        assert_eq!(next_weak_bpf_id(&reg, 0), Some(9002));

        // 4. Perf HW_CACHE config validation & group leader/member enable/disable/reset.
        assert!(validate_perf_hw_cache_config(0)); // L1D | READ | ACCESS
        assert!(validate_perf_hw_cache_config(6 | (2 << 8) | (1 << 16))); // NODE | PREFETCH | MISS
        assert!(!validate_perf_hw_cache_config(7)); // invalid cache_id
        assert!(!validate_perf_hw_cache_config(3 << 8)); // invalid op_id
        assert!(!validate_perf_hw_cache_config(2 << 16)); // invalid result_id
        assert!(!validate_perf_hw_cache_config(1 << 24)); // non-zero upper bits

        let make_ev =
            |id: u64, is_leader: bool, group_leader: Option<alloc::sync::Weak<PerfEventState>>| {
                Arc::try_new(PerfEventState {
                    id,
                    ev_type: PERF_TYPE_SOFTWARE,
                    config: PERF_COUNT_SW_CPU_CLOCK,
                    target_pid: None,
                    target_cpu: -1,
                    read_format: PERF_FORMAT_GROUP | PERF_FORMAT_ID,
                    exclude_user: false,
                    exclude_kernel: true,
                    sample_period: AtomicU64::new(0),
                    sample_type: 0,
                    sample_ticks: AtomicU64::new(0),
                    enabled: AtomicBool::new(false),
                    registered: AtomicBool::new(false),
                    hw_pmu_state: AtomicU64::new(0),
                    acct_lock: spin::Mutex::new(()),
                    pmu_ctl_lock: spin::Mutex::new(()),
                    sample_cfg_seq: AtomicU64::new(0),
                    base_ns: AtomicU64::new(0),
                    accumulated_ns: AtomicU64::new(0),
                    base_task_ns: AtomicU64::new(0),
                    accumulated_task_ns: AtomicU64::new(0),
                    base_raw_counter: AtomicU64::new(0),
                    accumulated_raw_counter: AtomicU64::new(0),
                    tp_hits: AtomicU64::new(0),
                    probe_slot_id: AtomicU64::new(0),
                    ring: spin::Once::new(),
                    attached_bpf: spin::Mutex::new(None),
                    is_group_leader: is_leader,
                    group_leader,
                    paused_output: AtomicBool::new(false),
                    group_members: spin::Mutex::new(mm::AdmittedVec::new(
                        mm::HeapClass::CoreProcess,
                    )),
                })
                .expect("perf event")
            };
        let leader = make_ev(501, true, None);
        let child = make_ev(502, false, Some(Arc::downgrade(&leader)));
        let child2 = make_ev(503, false, Some(Arc::downgrade(&leader)));
        leader.add_group_member(&child).expect("attach member 1");
        leader.add_group_member(&child2).expect("attach member 2");
        assert_eq!(child.add_group_member(&leader), Err(SyscallError::EINVAL));
        leader.apply_group_op(PerfEventState::enable);
        assert!(leader.enabled.load(Ordering::Acquire));
        assert!(child.enabled.load(Ordering::Acquire));
        assert!(child2.enabled.load(Ordering::Acquire));
        // Invoking a group op on a non-leader member must resolve the leader and toggle the whole group.
        child.apply_group_op(PerfEventState::disable);
        assert!(!leader.enabled.load(Ordering::Acquire));
        assert!(!child.enabled.load(Ordering::Acquire));
        assert!(!child2.enabled.load(Ordering::Acquire));
        child2.apply_group_op(PerfEventState::enable);
        assert!(leader.enabled.load(Ordering::Acquire));
        assert!(child.enabled.load(Ordering::Acquire));
        assert!(child2.enabled.load(Ordering::Acquire));
        assert_eq!(
            child.resolve_group_leader().expect("leader resolved").id,
            501
        );
    }

    /// An empty map for `write_back_value`s.
    fn write_back_map(map_type: u32) -> Arc<BpfMapState> {
        Arc::try_new(BpfMapState {
            id: 9120,
            map_type,
            key_size: 4,
            value_size: 20,
            max_entries: 4,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 2,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("map")
    }

    /// Two 8-byte words and a shorter rest.
    fn write_back_value(a: u64, b: u64, c: u32) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[..8].copy_from_slice(&a.to_ne_bytes());
        out[8..16].copy_from_slice(&b.to_ne_bytes());
        out[16..].copy_from_slice(&c.to_ne_bytes());
        out
    }

    const WRITE_BACK_MAP_TYPES: [u32; 5] = [
        BPF_MAP_TYPE_HASH,
        BPF_MAP_TYPE_LRU_HASH,
        BPF_MAP_TYPE_PERCPU_HASH,
        BPF_MAP_TYPE_ARRAY,
        BPF_MAP_TYPE_PERCPU_ARRAY,
    ];

    #[test]
    fn bpf_write_back_stores_only_changed_words() {
        use crate::ebpf::BpfMapRuntime;
        mm::publish_heap_budgets();
        let value = write_back_value;
        let key = 1u32.to_ne_bytes();
        for map_type in WRITE_BACK_MAP_TYPES {
            for irq in [false, true] {
                let case = (map_type, irq);
                let map = write_back_map(map_type);
                let get = |cpu| {
                    let mut out = [0u8; 20];
                    map.lookup_copy_cpu(&key, cpu, &mut out).then_some(out)
                };
                let write_back = |orig: &[u8], val: &[u8]| {
                    if irq {
                        map.write_back_irq(&key, 1, orig, val)
                    } else {
                        map.write_back(&key, 1, orig, val)
                    }
                };
                let before = get(1);
                assert_eq!(
                    write_back(&value(0, 0, 0), &value(1, 0, 0)),
                    SyscallError::ENOENT as i64
                );
                assert_eq!(get(1), before, "{case:?}");

                // A counter at 254: this program adds 1 and another one adds 2.
                // The result must be one of the two sums, not a mix of their bytes.
                assert_eq!(map.update_copy_cpu(&key, 0, &value(3, 4, 5), BPF_ANY), 0);
                assert_eq!(map.update_copy_cpu(&key, 1, &value(256, 7, 9), BPF_ANY), 0);
                assert_eq!(write_back(&value(254, 1, 2), &value(255, 1, 2)), 0);
                assert_eq!(get(1), Some(value(255, 7, 9)), "{case:?}");
                assert_eq!(write_back(&value(254, 1, 2), &value(254, 1, 3)), 0);
                assert_eq!(get(1), Some(value(255, 7, 3)), "{case:?}");
                if map.is_percpu() {
                    assert_eq!(get(0), Some(value(3, 4, 5)), "{case:?}");
                }
                assert_eq!(write_back(b"abc", b"xbc"), SyscallError::EINVAL as i64);

                // Someone else holds the lock: an interrupt must not wait.
                if irq {
                    let held = map.entries.lock();
                    assert_eq!(
                        write_back(&value(255, 7, 3), &value(0, 7, 3)),
                        SyscallError::EAGAIN as i64
                    );
                    drop(held);
                }
            }
        }
    }

    #[test]
    fn bpf_program_writes_reach_real_maps() {
        use crate::ebpf::{BpfExecEnv, BpfIrqScratch, BpfMapMeta, BpfMapRuntime};
        mm::publish_heap_budgets();
        fn insn(code: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
            let mut b = [0u8; 8];
            b[0] = code;
            b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
            b[2..4].copy_from_slice(&off.to_le_bytes());
            b[4..8].copy_from_slice(&imm.to_le_bytes());
            b
        }
        let prog = [
            insn(0x62, 10, 0, -4, 1), // *(u32*)(r10 - 4) = 1 (key)
            insn(0x18, 1, 1, 0, 3),   // r1 = map_fd (pseudo map)
            insn(0x00, 0, 0, 0, 0),
            insn(0xbf, 2, 10, 0, 0), // r2 = r10
            insn(0x07, 2, 0, 0, -4), // r2 -= 4
            insn(0x85, 0, 0, 0, 1),  // call bpf_map_lookup_elem
            insn(0x55, 0, 0, 2, 0),  // if r0 != 0 goto +2
            insn(0xb7, 0, 0, 0, 0),  // return 0
            insn(0x95, 0, 0, 0, 0),
            insn(0x79, 1, 0, 0, 0), // r1 = *(u64*)(r0 + 0)
            insn(0x07, 1, 0, 0, 1), // r1 += 1
            insn(0x7b, 0, 1, 0, 0), // *(u64*)(r0 + 0) = r1
            insn(0xb7, 0, 0, 0, 1), // return 1
            insn(0x95, 0, 0, 0, 0),
        ];
        let key = 1u32.to_ne_bytes();
        for map_type in WRITE_BACK_MAP_TYPES {
            let meta = |_| {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type,
                    key_size: 4,
                    value_size: 20,
                    can_read: true,
                    can_write: true,
                })
            };
            let verified = crate::ebpf::verify_ebpf_program(&prog, meta, None).expect("verify");
            for irq in [false, true] {
                let map = write_back_map(map_type);
                let start = write_back_value(254, 1, 2);
                assert_eq!(map.update_copy_cpu(&key, 0, &start, BPF_ANY), 0);
                let bound = [Arc::clone(&map) as Arc<dyn BpfMapRuntime>];
                let mut scratch = BpfIrqScratch::empty();
                let mut env = BpfExecEnv::new(&bound, 0, 0, 0);
                if irq {
                    // SAFETY: `scratch` outlives `env`, and nothing else uses it.
                    env = unsafe { env.with_irq_scratch(&mut scratch) };
                }
                assert_eq!(
                    crate::ebpf::interpret_ebpf(&verified, &[0; 64], &mut env),
                    1
                );
                drop(env);
                let mut out = [0u8; 20];
                assert!(map.lookup_copy_cpu(&key, 0, &mut out));
                assert_eq!(
                    out,
                    write_back_value(255, 1, 2),
                    "type={map_type} irq={irq}"
                );
            }
        }
    }

    #[test]
    fn bpf_percpu_prog_array_and_ringbuf_wire_protocol() {
        use crate::ebpf::BpfMapRuntime;
        mm::publish_heap_budgets();

        // 1. BPF_MAP_TYPE_PERCPU_HASH & PERCPU_ARRAY: 8-byte stride per CPU + per-CPU isolation.
        let pc_hash = Arc::try_new(BpfMapState {
            id: 9101,
            map_type: BPF_MAP_TYPE_PERCPU_HASH,
            key_size: 4,
            value_size: 5, // stride rounds up to 8 bytes per CPU!
            max_entries: 4,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 2,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("percpu hash");
        assert_eq!(pc_hash.storage_val_size(), 16); // 2 CPUs * 8-byte aligned stride
        assert_eq!(
            pc_hash.update_copy_cpu(&1u32.to_ne_bytes(), 0, b"CPU0!", BPF_ANY),
            0
        );
        assert_eq!(
            pc_hash.update_copy_cpu(&1u32.to_ne_bytes(), 1, b"CPU1!", BPF_ANY),
            0
        );
        let mut v0 = [0u8; 5];
        let mut v1 = [0u8; 5];
        assert!(pc_hash.lookup_copy_cpu(&1u32.to_ne_bytes(), 0, &mut v0));
        assert!(pc_hash.lookup_copy_cpu(&1u32.to_ne_bytes(), 1, &mut v1));
        assert_eq!(&v0, b"CPU0!");
        assert_eq!(&v1, b"CPU1!");
        let mut full = [0u8; 16];
        assert!(pc_hash.lookup_full_copy(&1u32.to_ne_bytes(), &mut full));
        assert_eq!(&full[0..5], b"CPU0!");
        assert_eq!(&full[5..8], &[0, 0, 0]);
        assert_eq!(&full[8..13], b"CPU1!");
        assert_eq!(pc_hash.delete_key(&1u32.to_ne_bytes()), 0);
        assert!(!pc_hash.lookup_copy_cpu(&1u32.to_ne_bytes(), 0, &mut v0));

        let pc_arr = Arc::try_new(BpfMapState {
            id: 9102,
            map_type: BPF_MAP_TYPE_PERCPU_ARRAY,
            key_size: 4,
            value_size: 8,
            max_entries: 2,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 2,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("percpu array");
        let mut zero_slot = [0xffu8; 8];
        assert!(pc_arr.lookup_copy_cpu(&0u32.to_ne_bytes(), 1, &mut zero_slot));
        assert_eq!(zero_slot, [0u8; 8]);
        assert_eq!(
            pc_arr.update_copy_cpu(&0u32.to_ne_bytes(), 1, &99u64.to_ne_bytes(), BPF_ANY),
            0
        );
        assert!(pc_arr.lookup_copy_cpu(&0u32.to_ne_bytes(), 0, &mut zero_slot));
        assert_eq!(u64::from_ne_bytes(zero_slot), 0);
        assert!(pc_arr.lookup_copy_cpu(&0u32.to_ne_bytes(), 1, &mut zero_slot));
        assert_eq!(u64::from_ne_bytes(zero_slot), 99);
        // `lookup_and_delete_full_copy` & deleting batch are unsupported on array maps;
        // non-deleting `batch_lookup_step` walks every array index `0..max_entries`.
        let mut arr_k = [0u8; 4];
        let mut arr_v = [0u8; 16];
        assert_eq!(
            pc_arr.lookup_and_delete_full_copy(&0u32.to_ne_bytes(), &mut arr_v),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            pc_arr.batch_lookup_step(0, true, &mut arr_k, &mut arr_v),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            pc_arr.batch_lookup_step(0, false, &mut arr_k, &mut arr_v),
            Ok(Some(1))
        );
        assert_eq!(u32::from_ne_bytes(arr_k), 0);
        assert_eq!(u64::from_ne_bytes(arr_v[8..16].try_into().unwrap()), 99);
        assert_eq!(
            pc_arr.batch_lookup_step(1, false, &mut arr_k, &mut arr_v),
            Ok(Some(2))
        );
        assert_eq!(u32::from_ne_bytes(arr_k), 1);
        assert_eq!(arr_v, [0u8; 16]);
        // Populate slot 1 so dense indexed fast path matches both slots 0 and 1.
        assert_eq!(
            pc_arr.update_copy_cpu(&1u32.to_ne_bytes(), 0, &123u64.to_ne_bytes(), BPF_ANY),
            0
        );
        assert_eq!(
            pc_arr.batch_lookup_step(1, false, &mut arr_k, &mut arr_v),
            Ok(Some(2))
        );
        assert_eq!(u32::from_ne_bytes(arr_k), 1);
        assert_eq!(u64::from_ne_bytes(arr_v[0..8].try_into().unwrap()), 123);
        assert_eq!(
            pc_arr.batch_lookup_step(2, false, &mut arr_k, &mut arr_v),
            Ok(None)
        );

        // 2. BPF_MAP_TYPE_PROG_ARRAY: slot update/lookup/delete, prog_type check, and uref cycle break.
        let mut slots = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        slots.try_reserve(2).expect("reserve slots");
        assert!(slots.try_push(None).is_ok());
        assert!(slots.try_push(None).is_ok());
        let pa = Arc::try_new(BpfMapState {
            id: 9103,
            map_type: BPF_MAP_TYPE_PROG_ARRAY,
            key_size: 4,
            value_size: 4,
            max_entries: 2,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(slots),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("prog array");
        let raw_noop = [[0xb7, 0, 0, 0, 42, 0, 0, 0], [0x95, 0, 0, 0, 0, 0, 0, 0]];
        let verified_ok =
            crate::ebpf::verify_ebpf_program(&raw_noop, |_| Err(SyscallError::EBADF), None)
                .expect("verify noop");
        let prog_a = Arc::try_new(BpfProgState {
            id: 7001,
            prog_type: BPF_PROG_TYPE_SOCKET_FILTER,
            insn_cnt: 2,
            name: [0u8; 16],
            verified: verified_ok,
            bound_maps: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            jited_image: None,
            jited_len: 0,
            expected_attach_type: 0,
            attach_btf_id: 0,
            trampoline_site: None,
            owner_net_ns_id: 0,
        })
        .expect("prog a");
        let verified_b =
            crate::ebpf::verify_ebpf_program(&raw_noop, |_| Err(SyscallError::EBADF), None)
                .expect("verify noop b");
        let prog_b_wrong = Arc::try_new(BpfProgState {
            id: 7002,
            prog_type: BPF_PROG_TYPE_XDP,
            insn_cnt: 2,
            name: [0u8; 16],
            verified: verified_b,
            bound_maps: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            jited_image: None,
            jited_len: 0,
            expected_attach_type: 0,
            attach_btf_id: 0,
            trampoline_site: None,
            owner_net_ns_id: 0,
        })
        .expect("prog b");

        let map_fd_handle = BpfMapFile::new(Arc::clone(&pa), true, true);
        // Failing `BPF_EXIST` on an empty slot must NOT latch `owner_prog_type` (P2-3).
        assert_eq!(
            pa.update_prog_slot(0, Arc::clone(&prog_b_wrong), BPF_EXIST),
            Err(SyscallError::ENOENT)
        );
        assert_eq!(pa.owner_prog_type.load(Ordering::Acquire), 0);
        pa.update_prog_slot(0, Arc::clone(&prog_a), BPF_ANY)
            .expect("insert prog_a");
        assert_eq!(pa.lookup_prog_slot_id(0), Some(7001));
        assert!(pa.lookup_tail_call(0).is_some());
        // `batch_lookup_step` on `PROG_ARRAY` skips empty slots and returns populated prog IDs.
        let mut pa_k = [0u8; 4];
        let mut pa_v = [0u8; 4];
        assert_eq!(
            pa.batch_lookup_step(0, false, &mut pa_k, &mut pa_v),
            Ok(Some(1))
        );
        assert_eq!(u32::from_ne_bytes(pa_k), 0);
        assert_eq!(u32::from_ne_bytes(pa_v), 7001);
        assert_eq!(
            pa.batch_lookup_step(1, false, &mut pa_k, &mut pa_v),
            Ok(None)
        );
        // Mismatched prog_type rejected.
        assert_eq!(
            pa.update_prog_slot(1, prog_b_wrong, BPF_ANY),
            Err(SyscallError::EINVAL)
        );
        // Freezing `PROG_ARRAY` rejects subsequent slot updates/deletes with EPERM
        // and a second freeze with EBUSY.
        pa.freeze().expect("first prog_array freeze");
        assert_eq!(pa.freeze(), Err(SyscallError::EBUSY));
        assert_eq!(
            pa.update_prog_slot(1, Arc::clone(&prog_a), BPF_ANY),
            Err(SyscallError::EPERM)
        );
        assert_eq!(pa.delete_prog_slot(0), Err(SyscallError::EPERM));
        // `query_bpf_attachments` supports direct + `BPF_F_QUERY_EFFECTIVE` cgroup queries
        // and XDP direct queries (while rejecting non-zero query_flags on XDP).
        {
            // Use the leaf parent-mirror directly with a synthetic cgroup ID so this test
            // never acquires `CGROUP_REGISTRY.write()` in parallel with cgroup CPU tests.
            let root_cg = 0u64;
            let child_cg = 0x7fff_0000_0042u64;
            crate::cgroup::record_cgroup_parent_leaf(child_cg, root_cg);
            let t_root = BpfAttachTarget::CgroupInet {
                cgroup_id: root_cg,
                attach_type: BPF_CGROUP_INET_INGRESS,
            };
            let t_child = BpfAttachTarget::CgroupInet {
                cgroup_id: child_cg,
                attach_type: BPF_CGROUP_INET_INGRESS,
            };
            let t_xdp = BpfAttachTarget::Xdp {
                net_ns_id: 0xfeed_face,
                ifindex: 77,
            };
            attach_bpf_entry(
                t_root,
                Arc::clone(&prog_a),
                Some(9901),
                BPF_F_ALLOW_MULTI | BPF_F_REPLACE,
            )
            .expect("attach root cg");
            attach_bpf_entry(
                t_child,
                Arc::clone(&prog_a),
                Some(9902),
                BPF_F_ALLOW_OVERRIDE | BPF_F_REPLACE,
            )
            .expect("attach child cg");
            attach_bpf_entry(t_xdp, Arc::clone(&prog_a), Some(9903), 0).expect("attach xdp");

            let (direct_flags, direct_list) =
                query_bpf_attachments(t_child, 0).expect("direct child query");
            assert_eq!(direct_flags, BPF_F_ALLOW_OVERRIDE);
            assert_eq!(direct_list.as_slice(), &[(7001, BPF_F_ALLOW_OVERRIDE)]);

            let (eff_flags, eff_list) = query_bpf_attachments(t_child, BPF_F_QUERY_EFFECTIVE)
                .expect("effective child query");
            assert_eq!(eff_flags, 0);
            assert_eq!(
                eff_list.as_slice(),
                &[(7001, BPF_F_ALLOW_MULTI), (7001, BPF_F_ALLOW_OVERRIDE)]
            );

            let (xdp_flags, xdp_list) = query_bpf_attachments(t_xdp, 0).expect("xdp query");
            assert_eq!(xdp_flags, 0);
            assert_eq!(xdp_list.as_slice(), &[(7001, 0)]);
            assert_eq!(
                query_bpf_attachments(t_xdp, BPF_F_QUERY_EFFECTIVE).err(),
                Some(SyscallError::EINVAL)
            );
            assert_eq!(
                query_bpf_attachments(t_child, 0x10).err(),
                Some(SyscallError::EINVAL)
            );

            assert!(detach_bpf_link(9901, t_root));
            assert!(detach_bpf_link(9902, t_child));
            assert!(detach_bpf_link(9903, t_xdp));
            crate::cgroup::remove_cgroup_parent_leaf(child_cg);
        }
        // Dropping last BpfMapFile drops uref 1 -> 0, clears prog_slots, and rejects
        // subsequent `update_prog_slot` with EBADF (P1-2 TOCTOU prevention).
        drop(map_fd_handle);
        assert_eq!(pa.lookup_prog_slot_id(0), None);
        assert!(pa.lookup_tail_call(0).is_none());
        assert_eq!(
            pa.update_prog_slot(0, Arc::clone(&prog_a), BPF_ANY),
            Err(SyscallError::EBADF)
        );

        // 3. Standard Linux `BPF_MAP_TYPE_RINGBUF` wire protocol (`BUSY_BIT`, `DISCARD_BIT`, wraparound).
        let rb_once = spin::Once::new();
        rb_once.call_once(|| BpfRingBufBacking::try_new_hosted(64).expect("hosted 64B ringbuf"));
        let rb_map = Arc::try_new(BpfMapState {
            id: 9104,
            map_type: BPF_MAP_TYPE_RINGBUF,
            key_size: 0,
            value_size: 0,
            max_entries: 4096,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::new()),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: rb_once,
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("rb map");
        let rb = rb_map.ringbuf.get().unwrap();
        assert!(!rb.has_unread());
        assert_eq!(rb_map.ringbuf_query(BPF_RB_RING_SIZE), 64);
        assert_eq!(rb_map.freeze(), Err(SyscallError::EOPNOTSUPP));
        // Write-only ringbuf handle must block `ringbuf_query` at both runtime and verifier.
        let wo_rb = RestrictedBpfMapRuntime {
            inner: Arc::clone(&rb_map),
            can_read: false,
            can_write: true,
        };
        assert_eq!(wo_rb.ringbuf_query(BPF_RB_RING_SIZE), 0);
        let rb_query_prog: [[u8; 8]; 5] = [
            [0x18, 0x11, 0, 0, 0, 0, 0, 0], // r1 = map_fd(0)
            [0x00, 0x00, 0, 0, 0, 0, 0, 0],
            [0xb7, 0x02, 0, 0, 1, 0, 0, 0],   // r2 = BPF_RB_RING_SIZE
            [0x85, 0x00, 0, 0, 134, 0, 0, 0], // call bpf_ringbuf_query
            [0x95, 0x00, 0, 0, 0, 0, 0, 0],   // exit
        ];
        assert_eq!(
            crate::ebpf::verify_ebpf_program_with_options(
                &rb_query_prog,
                |_| {
                    Ok(crate::ebpf::BpfMapMeta {
                        map_idx: 0,
                        map_type: BPF_MAP_TYPE_RINGBUF,
                        key_size: 0,
                        value_size: 0,
                        can_read: false,
                        can_write: true,
                    })
                },
                None,
                false,
                false,
            )
            .err(),
            Some(SyscallError::EACCES)
        );

        // Reserve 12 bytes (8B hdr + 12B -> rounded to 24B): BUSY_BIT hides record until commit.
        let p1 = rb_map.ringbuf_reserve(12, 0).expect("reserve 1");
        assert!(!rb.has_unread());
        assert!(rb_map.ringbuf_pop().is_none());
        // Reserve 16 bytes (8B hdr + 16B = 24B) and discard it.
        let p2 = rb_map.ringbuf_reserve(16, 0).expect("reserve 2");
        rb_map.ringbuf_discard(p2, 16, 0);
        // Commit p1 -> now readable!
        rb_map.ringbuf_commit(p1, b"hello-ring!!", 0);
        assert!(rb.has_unread());
        assert_eq!(rb_map.ringbuf_query(BPF_RB_PROD_POS), 48);
        assert_eq!(rb_map.ringbuf_query(BPF_RB_AVAIL_DATA), 48);
        assert_eq!(rb_map.ringbuf_pop().unwrap().as_slice(), b"hello-ring!!");
        // Discarded p2 is skipped cleanly when popping again.
        assert!(rb_map.ringbuf_pop().is_none());
        assert_eq!(rb_map.ringbuf_query(BPF_RB_CONS_POS), 48);
        // Wraparound record: 48..72 wraps across 64-byte ring boundary!
        assert_eq!(rb_map.ringbuf_output(b"WRAPAROUND-PAYLOAD!!", 0), 0);
        // Untrusted misaligned consumer_pos written by userspace must be rejected cleanly (P0-2).
        let saved_cons = rb.load_cons_pos();
        rb.store_cons_pos(saved_cons + 7);
        assert!(!rb.has_unread());
        assert!(rb_map.ringbuf_pop().is_none());
        rb.store_cons_pos(saved_cons);
        assert_eq!(
            rb_map.ringbuf_pop().unwrap().as_slice(),
            b"WRAPAROUND-PAYLOAD!!"
        );

        // 4. `init_bpf_ringbuf_mmap_backing` rejects PROT_WRITE on producer/data pages & invalid flags.
        assert_eq!(
            init_bpf_ringbuf_mmap_backing(
                &rb_map,
                true,
                0,
                4096,
                4096 + 8192,
                true,
                PROT_READ | PROT_WRITE
            )
            .err(),
            Some(SyscallError::EPERM)
        );
        assert_eq!(
            init_bpf_ringbuf_mmap_backing(&rb_map, false, 0, 0, 4096, true, PROT_READ).err(),
            Some(SyscallError::EPERM)
        );
        assert_eq!(
            init_bpf_ringbuf_mmap_backing(&rb_map, true, 0, 0, 4096, false, PROT_READ).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            init_bpf_ringbuf_mmap_backing(&rb_map, true, 0, 0, 4096, true, PROT_READ | PROT_EXEC)
                .err(),
            Some(SyscallError::EINVAL)
        );
    }

    #[test]
    fn kprobe_uprobe_tracepoint_ebpf_attachment_and_dispatch() {
        let _test_guard = crate::probes::HOSTED_PROBE_TEST_LOCK.lock();
        // The uprobe handler looks up the current task of the shared CPU 0.
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        // Build an ARRAY map (1 entry, u64 value) updated by attached eBPF programs.
        let mut init_entries = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        let k0 =
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &0u32.to_ne_bytes())
                .expect("k0");
        let v0 =
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &0u64.to_ne_bytes())
                .expect("v0");
        init_entries
            .try_push(BpfMapEntry::new(k0, v0))
            .expect("push slot 0");
        let result_map = Arc::try_new(BpfMapState {
            id: 9201,
            map_type: BPF_MAP_TYPE_ARRAY,
            key_size: 4,
            value_size: 8,
            max_entries: 1,
            map_flags: 0,
            name: [0u8; 16],
            num_cpus: 1,
            uref: AtomicUsize::new(1),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            entries: spin::Mutex::new(BpfMapEntries::from_items(init_entries)),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("result map");

        // eBPF program: reads r6 = *(u64*)(ctx + 0) + *(u64*)(ctx + 8), stores into map[0], returns 1.
        fn insn(code: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
            let mut b = [0u8; 8];
            b[0] = code;
            b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
            b[2..4].copy_from_slice(&off.to_le_bytes());
            b[4..8].copy_from_slice(&imm.to_le_bytes());
            b
        }
        let prog_raw = [
            insn(0x79, 6, 1, 0, 0),    // r6 = *(u64*)(ctx + 0)  (rdi / pid)
            insn(0x79, 7, 1, 8, 0),    // r7 = *(u64*)(ctx + 8)  (rsi / trace_id)
            insn(0x0f, 6, 7, 0, 0),    // r6 += r7
            insn(0x62, 10, 0, -16, 0), // *(u32*)(r10 - 16) = 0 (key = 0)
            insn(0x7b, 10, 6, -8, 0),  // *(u64*)(r10 - 8) = r6 (val)
            insn(0x18, 1, 1, 0, 3),    // r1 = map_fd (pseudo map)
            insn(0x00, 0, 0, 0, 0),
            insn(0xbf, 2, 10, 0, 0),  // r2 = r10
            insn(0x07, 2, 0, 0, -16), // r2 -= 16
            insn(0xbf, 3, 10, 0, 0),  // r3 = r10
            insn(0x07, 3, 0, 0, -8),  // r3 -= 8
            insn(0xb7, 4, 0, 0, 0),   // r4 = BPF_ANY
            insn(0x85, 0, 0, 0, 2),   // call bpf_map_update_elem
            insn(0xb7, 0, 0, 0, 1),   // return 1
            insn(0x95, 0, 0, 0, 0),   // exit
        ];
        let map_meta = |_| {
            Ok(crate::ebpf::BpfMapMeta {
                map_idx: 0,
                map_type: BPF_MAP_TYPE_ARRAY,
                key_size: 4,
                value_size: 8,
                can_read: true,
                can_write: true,
            })
        };
        let make_prog = |id: u32, prog_type: u32| {
            let verified = crate::ebpf::verify_ebpf_program(&prog_raw, map_meta, None)
                .expect("verify probe bpf prog");
            let mut bound = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            assert!(bound
                .try_push(Arc::clone(&result_map) as Arc<dyn crate::ebpf::BpfMapRuntime>)
                .is_ok());
            Arc::try_new(BpfProgState {
                id,
                prog_type,
                insn_cnt: prog_raw.len() as u32,
                name: [0u8; 16],
                verified,
                bound_maps: bound,
                jited_image: None,
                jited_len: 0,
                expected_attach_type: 0,
                attach_btf_id: 0,
                owner_net_ns_id: 0,
                trampoline_site: None,
            })
            .expect("bpf prog")
        };

        let mut code_buf = [0x90u8; 32];
        code_buf[4] = 0x55;
        code_buf[12] = 0x48;
        let base = code_buf.as_mut_ptr() as usize as u64;
        crate::probes::set_hosted_text_range_for_test(Some((base, code_buf.len())));

        // 1. Kprobe `int3` -> `#BP` -> attached `BPF_PROG_TYPE_KPROBE` -> map updated -> `#DB` re-arms `0xCC`.
        let kp_ev_id = 88001u64;
        let kp_slot = crate::probes::install_int3_kprobe(
            "bpf_kp",
            "bpf_kp_sym",
            0,
            base + 4,
            trace::probes::ProbeKind::Entry,
            kp_ev_id,
        )
        .expect("arm kprobe");
        let kp_state = Arc::try_new(PerfEventState {
            id: kp_ev_id,
            ev_type: PERF_TYPE_KPROBE,
            config: 0,
            target_pid: None,
            target_cpu: -1,
            read_format: 0,
            exclude_user: false,
            exclude_kernel: false,
            sample_period: AtomicU64::new(1),
            sample_type: 0,
            sample_ticks: AtomicU64::new(0),
            enabled: AtomicBool::new(true),
            registered: AtomicBool::new(false),
            hw_pmu_state: AtomicU64::new(0),
            acct_lock: spin::Mutex::new(()),
            pmu_ctl_lock: spin::Mutex::new(()),
            sample_cfg_seq: AtomicU64::new(0),
            base_ns: AtomicU64::new(0),
            accumulated_ns: AtomicU64::new(0),
            base_task_ns: AtomicU64::new(0),
            accumulated_task_ns: AtomicU64::new(0),
            base_raw_counter: AtomicU64::new(0),
            accumulated_raw_counter: AtomicU64::new(0),
            tp_hits: AtomicU64::new(0),
            probe_slot_id: AtomicU64::new(kp_slot),
            ring: spin::Once::new(),
            attached_bpf: spin::Mutex::new(Some(make_prog(8001, BPF_PROG_TYPE_KPROBE))),
            is_group_leader: true,
            group_leader: None,
            paused_output: AtomicBool::new(false),
            group_members: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        })
        .expect("kp perf state");
        let kp_owner = PerfEventFdOwner {
            state: Arc::clone(&kp_state),
        };
        register_active_perf_sampler(&kp_owner.state).expect("register kp sampler");

        let mut rflags = crate::probes::RFLAGS_IF | 0x2;
        let regs = crate::probes::ProbePtRegs {
            rdi: 100,
            rsi: 23,
            ..Default::default()
        };
        assert_eq!(
            crate::probes::handle_kprobe_breakpoint(base + 5, &regs, &mut rflags),
            Some(base + 4)
        );
        assert!(crate::probes::handle_kprobe_singlestep(&mut rflags));
        assert_eq!(kp_state.tp_hits.load(Ordering::Acquire), 1);
        let mut out_val = [0u8; 8];
        assert!(crate::ebpf::BpfMapRuntime::lookup_copy(
            result_map.as_ref(),
            &0u32.to_ne_bytes(),
            &mut out_val
        ));
        assert_eq!(u64::from_ne_bytes(out_val), 123);
        drop(kp_owner);
        // Dropping PerfEventFdOwner must unpatch `0xCC` back to `0x55`.
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            0x55
        );

        // 2. Uprobe `int3` -> `#BP` -> attached `BPF_PROG_TYPE_KPROBE` -> map updated -> `#DB` re-arms.
        let up_ev_id = 88002u64;
        let up_slot = crate::probes::install_int3_uprobe(
            "bpf_up",
            7777,
            base + 12,
            "/bin/app",
            0x12,
            trace::probes::ProbeKind::Entry,
            up_ev_id,
        )
        .expect("arm uprobe");
        let up_state = Arc::try_new(PerfEventState {
            id: up_ev_id,
            ev_type: PERF_TYPE_UPROBE,
            config: 0,
            target_pid: Some(7777),
            target_cpu: -1,
            read_format: 0,
            exclude_user: false,
            exclude_kernel: false,
            sample_period: AtomicU64::new(1),
            sample_type: 0,
            sample_ticks: AtomicU64::new(0),
            enabled: AtomicBool::new(true),
            registered: AtomicBool::new(false),
            hw_pmu_state: AtomicU64::new(0),
            acct_lock: spin::Mutex::new(()),
            pmu_ctl_lock: spin::Mutex::new(()),
            sample_cfg_seq: AtomicU64::new(0),
            base_ns: AtomicU64::new(0),
            accumulated_ns: AtomicU64::new(0),
            base_task_ns: AtomicU64::new(0),
            accumulated_task_ns: AtomicU64::new(0),
            base_raw_counter: AtomicU64::new(0),
            accumulated_raw_counter: AtomicU64::new(0),
            tp_hits: AtomicU64::new(0),
            probe_slot_id: AtomicU64::new(up_slot),
            ring: spin::Once::new(),
            attached_bpf: spin::Mutex::new(Some(make_prog(8002, BPF_PROG_TYPE_KPROBE))),
            is_group_leader: true,
            group_leader: None,
            paused_output: AtomicBool::new(false),
            group_members: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        })
        .expect("up perf state");
        let up_owner = PerfEventFdOwner {
            state: Arc::clone(&up_state),
        };
        register_active_perf_sampler(&up_owner.state).expect("register up sampler");
        let uregs = crate::probes::ProbePtRegs {
            rdi: 500,
            rsi: 55,
            ..Default::default()
        };
        let mut urflags = crate::probes::RFLAGS_IF | 0x2;
        assert_eq!(
            crate::probes::handle_uprobe_breakpoint(7777, base + 13, &uregs, &mut urflags),
            Some(base + 12)
        );
        assert_eq!(
            crate::probes::handle_uprobe_singlestep(7777, &mut urflags),
            crate::probes::UprobeStepOutcome::Handled
        );
        assert_eq!(up_state.tp_hits.load(Ordering::Acquire), 1);
        assert!(crate::ebpf::BpfMapRuntime::lookup_copy(
            result_map.as_ref(),
            &0u32.to_ne_bytes(),
            &mut out_val
        ));
        assert_eq!(u64::from_ne_bytes(out_val), 555);
        drop(up_owner);
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 12) as *const u8) },
            0x48
        );

        // 3. Tracepoint hit -> attached `BPF_PROG_TYPE_TRACEPOINT` executes and updates map.
        let tp_state = Arc::try_new(PerfEventState {
            id: 88003,
            ev_type: PERF_TYPE_TRACEPOINT,
            config: 0x333,
            target_pid: None,
            target_cpu: -1,
            read_format: 0,
            exclude_user: false,
            exclude_kernel: false,
            sample_period: AtomicU64::new(1),
            sample_type: 0,
            sample_ticks: AtomicU64::new(0),
            enabled: AtomicBool::new(true),
            registered: AtomicBool::new(false),
            hw_pmu_state: AtomicU64::new(0),
            acct_lock: spin::Mutex::new(()),
            pmu_ctl_lock: spin::Mutex::new(()),
            sample_cfg_seq: AtomicU64::new(0),
            base_ns: AtomicU64::new(0),
            accumulated_ns: AtomicU64::new(0),
            base_task_ns: AtomicU64::new(0),
            accumulated_task_ns: AtomicU64::new(0),
            base_raw_counter: AtomicU64::new(0),
            accumulated_raw_counter: AtomicU64::new(0),
            tp_hits: AtomicU64::new(0),
            probe_slot_id: AtomicU64::new(0),
            ring: spin::Once::new(),
            attached_bpf: spin::Mutex::new(Some(make_prog(8003, BPF_PROG_TYPE_TRACEPOINT))),
            is_group_leader: true,
            group_leader: None,
            paused_output: AtomicBool::new(false),
            group_members: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        })
        .expect("tp perf state");
        let tp_owner = PerfEventFdOwner {
            state: Arc::clone(&tp_state),
        };
        register_active_perf_sampler(&tp_owner.state).expect("register tp sampler");
        perf_on_tracepoint_hit(0x333, 9999, 0);
        assert_eq!(tp_state.tp_hits.load(Ordering::Acquire), 1);
        assert!(crate::ebpf::BpfMapRuntime::lookup_copy(
            result_map.as_ref(),
            &0u32.to_ne_bytes(),
            &mut out_val
        ));
        assert_eq!(u64::from_ne_bytes(out_val), 0x333);
        drop(tp_owner);

        crate::probes::set_hosted_text_range_for_test(None);
    }

    /// Serializes host-harness tests that touch global `IO_URING_RINGS` /
    /// `MSG_RING_PENDING_DRAINS` or allocate large `CoreProcess`-admitted test rings.
    #[cfg(feature = "host_harness")]
    static IO_URING_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    #[cfg(feature = "host_harness")]
    fn make_test_io_uring_state(
        ring_id: u64,
        sq_entries: u32,
        cq_entries: u32,
    ) -> Arc<IoUringState> {
        let cqe_bytes = (cq_entries as usize) * 16;
        let sq_array_off = (RING_OFF_CQES + cqe_bytes + 63) & !63;
        let ring_total_bytes = ((sq_array_off + (sq_entries as usize) * 4) + 0xfff) & !0xfff;
        let sqe_total_bytes = (((sq_entries as usize) * 64) + 0xfff) & !0xfff;

        let ring_pages = crate::fork::SharedAnonPages::try_new_hosted_for_test(ring_total_bytes)
            .expect("ring pages");
        let sqe_pages = crate::fork::SharedAnonPages::try_new_hosted_for_test(sqe_total_bytes)
            .expect("sqe pages");

        let _ = ring_pages.store_u32_release(RING_OFF_SQ_HEAD, 0);
        let _ = ring_pages.store_u32_release(RING_OFF_SQ_TAIL, 0);
        let _ = ring_pages.store_u32_release(RING_OFF_SQ_MASK, sq_entries - 1);
        let _ = ring_pages.store_u32_release(RING_OFF_SQ_ENTRIES, sq_entries);
        let _ = ring_pages.store_u32_release(RING_OFF_SQ_FLAGS, 0);
        let _ = ring_pages.store_u32_release(RING_OFF_CQ_HEAD, 0);
        let _ = ring_pages.store_u32_release(RING_OFF_CQ_TAIL, 0);
        let _ = ring_pages.store_u32_release(RING_OFF_CQ_MASK, cq_entries - 1);
        let _ = ring_pages.store_u32_release(RING_OFF_CQ_ENTRIES, cq_entries);

        let state = Arc::try_new(IoUringState {
            id: ring_id,
            sq_entries,
            cq_entries,
            sq_array_off,
            sqpoll_enabled: true,
            sq_thread_idle_ms: 50,
            ring_pages,
            sqe_pages,
            disabled: AtomicBool::new(false),
            submit_lock: spin::Mutex::new(()),
            inflight_sqes: AtomicU32::new(0),
            registered_files: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            registered_buffers: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            registered_eventfd: spin::Mutex::new(None),
            eventfd_async: AtomicBool::new(false),
            provided_buffers: spin::Mutex::new(IoUringProvidedBufTable::new()),
            iowq_max_workers: spin::Mutex::new([4, 4]),
            owner: None,
            closing: AtomicBool::new(false),
            poll_recheck_queued: AtomicBool::new(false),
            msg_drain_pending: AtomicBool::new(false),
            cq_posted_seq: AtomicU64::new(0),
            iowq_inflight: AtomicU32::new(0),
            pending_iowq: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            async_reqs: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            pending_deferred_chains: spin::Mutex::new(mm::AdmittedVec::new(
                mm::HeapClass::CoreProcess,
            )),
            completion_drain_state: AtomicU8::new(DRAIN_IDLE),
            sq_flags_shadow: AtomicU32::new(0),
            sq_flags_lock: spin::Mutex::new(()),
            cq_overflow: spin::Mutex::new(mm::AdmittedDeque::new(mm::HeapClass::CoreProcess)),
            sqpoll_quota_held: false,
            sqpoll_ctrl: None,
            sqpoll_handle: spin::Mutex::new(None),
        })
        .expect("io_uring test state");
        let _ = IO_URING_RINGS
            .lock()
            .try_insert(ring_id, Arc::downgrade(&state));
        state
    }

    #[cfg(feature = "host_harness")]
    fn pop_test_cqe(state: &IoUringState) -> Option<(u64, i32, u32)> {
        let cq_head = state.ring_pages.load_u32_acquire(RING_OFF_CQ_HEAD)?;
        let cq_tail = state.ring_pages.load_u32_acquire(RING_OFF_CQ_TAIL)?;
        if cq_head == cq_tail {
            return None;
        }
        let slot = (cq_head & (state.cq_entries - 1)) as usize;
        let mut raw = [0u8; 16];
        state
            .ring_pages
            .read_bytes(RING_OFF_CQES + slot * 16, &mut raw)
            .ok()?;
        let _ = state
            .ring_pages
            .store_u32_release(RING_OFF_CQ_HEAD, cq_head.wrapping_add(1));
        Some((
            u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
            i32::from_ne_bytes(raw[8..12].try_into().unwrap()),
            u32::from_ne_bytes(raw[12..16].try_into().unwrap()),
        ))
    }

    #[cfg(feature = "host_harness")]
    fn push_test_sqe(state: &IoUringState, sqe: &IoUringSqe) {
        let sq_tail = state
            .ring_pages
            .load_u32_acquire(RING_OFF_SQ_TAIL)
            .unwrap_or(0);
        let slot = (sq_tail & (state.sq_entries - 1)) as usize;
        let mut raw = [0u8; 64];
        raw[0] = sqe.opcode;
        raw[1] = sqe.flags;
        raw[2..4].copy_from_slice(&sqe.ioprio.to_ne_bytes());
        raw[4..8].copy_from_slice(&sqe.fd.to_ne_bytes());
        raw[8..16].copy_from_slice(&sqe.off.to_ne_bytes());
        raw[16..24].copy_from_slice(&sqe.addr.to_ne_bytes());
        raw[24..28].copy_from_slice(&sqe.len.to_ne_bytes());
        raw[28..32].copy_from_slice(&sqe.op_flags.to_ne_bytes());
        raw[32..40].copy_from_slice(&sqe.user_data.to_ne_bytes());
        raw[40..42].copy_from_slice(&sqe.buf_index.to_ne_bytes());
        raw[42..44].copy_from_slice(&sqe.personality.to_ne_bytes());
        raw[44..48].copy_from_slice(&sqe.splice_fd_in.to_ne_bytes());
        raw[48..56].copy_from_slice(&sqe.addr3.to_ne_bytes());
        raw[56..64].copy_from_slice(&sqe.pad2.to_ne_bytes());
        state
            .sqe_pages
            .write_bytes(slot * 64, &raw)
            .expect("write sqe");
        state
            .ring_pages
            .write_bytes(state.sq_array_off + slot * 4, &(slot as u32).to_ne_bytes())
            .expect("write sq array");
        let _ = state
            .ring_pages
            .store_u32_release(RING_OFF_SQ_TAIL, sq_tail.wrapping_add(1));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_async_poll_timeout_link_timeout_and_cancel() {
        let _test_guard = IO_URING_TEST_LOCK.lock();
        let state = make_test_io_uring_state(99_001, 16, 32);

        // 1. Arm an async POLL_ADD (non-ready synthetic eventfd) and cancel via POLL_REMOVE.
        let poll_req_id = next_async_req_id().unwrap();
        crate::wait_key::inc_active_io_uring_polls();
        // lint-fetch-add: allow
        state.inflight_sqes.fetch_add(1, Ordering::AcqRel);
        state
            .async_reqs
            .lock()
            .try_push(AsyncReqEntry {
                req_id: poll_req_id,
                user_data: 0x1111,
                kind: AsyncReqKind::Poll {
                    fd: 7,
                    fixed: false,
                    watch_mask: crate::poll::POLLIN,
                    multishot: false,
                    notify_pending: true,
                    kind: Arc::try_new(super::poll::FdKind::EventFd {
                        eventfd_id: 999_999,
                    })
                    .unwrap(),
                    file: None,
                    wait_key: None,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: None,
            })
            .unwrap();
        let remove_sqe = IoUringSqe {
            opcode: IORING_OP_POLL_REMOVE,
            addr: 0x1111,
            user_data: 0x1112,
            ..IoUringSqe::default()
        };
        assert_eq!(cancel_async_reqs(&state, &remove_sqe), Ok(0));
        assert_eq!(
            pop_test_cqe(&state),
            Some((0x1111, IORING_ERR_ECANCELED, 0))
        );
        assert_eq!(
            cancel_async_reqs(&state, &remove_sqe),
            Err(SyscallError::ENOENT)
        );
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);

        // 2. Arm a standalone TIMEOUT with target_events=2 and verify CQE-count completion.
        let start_seq = state.cq_posted_seq.load(Ordering::Acquire);
        let t_id = next_async_req_id().unwrap();
        // lint-fetch-add: allow
        state.inflight_sqes.fetch_add(1, Ordering::AcqRel);
        state
            .async_reqs
            .lock()
            .try_push(AsyncReqEntry {
                req_id: t_id,
                user_data: 0x2222,
                kind: AsyncReqKind::Timeout {
                    deadline_ns: u64::MAX,
                    start_cq_seq: start_seq,
                    target_events: 2,
                    linked_target_id: None,
                    timer_gen: 0,
                    claimed_by_worker: false,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: None,
            })
            .unwrap();
        assert!(publish_cqe(&state, 0x2001, 0, 0, false));
        assert_eq!(state.async_reqs.lock().len(), 1);
        assert!(publish_cqe(&state, 0x2002, 0, 0, false));
        // Second CQE satisfied target_events=2 -> timeout completes with res=0!
        assert_eq!(state.async_reqs.lock().len(), 0);
        assert_eq!(pop_test_cqe(&state), Some((0x2001, 0, 0)));
        assert_eq!(pop_test_cqe(&state), Some((0x2002, 0, 0)));
        assert_eq!(pop_test_cqe(&state), Some((0x2222, 0, 0)));

        // 3. Linked [POLL_ADD, LINK_TIMEOUT]: deadline expiry cancels POLL_ADD (-ECANCELED)
        //    and posts -ETIME for LINK_TIMEOUT.
        let linked_poll_id = next_async_req_id().unwrap();
        let linked_to_id = next_async_req_id().unwrap();
        crate::wait_key::inc_active_io_uring_polls();
        state.inflight_sqes.fetch_add(2, Ordering::AcqRel);
        {
            let mut reqs = state.async_reqs.lock();
            reqs.try_push(AsyncReqEntry {
                req_id: linked_poll_id,
                user_data: 0x3331,
                kind: AsyncReqKind::Poll {
                    fd: 8,
                    fixed: false,
                    watch_mask: crate::poll::POLLIN,
                    multishot: false,
                    notify_pending: true,
                    kind: Arc::try_new(super::poll::FdKind::EventFd {
                        eventfd_id: 999_998,
                    })
                    .unwrap(),
                    file: None,
                    wait_key: None,
                },
                linked_timeout_id: Some(linked_to_id),
                work_id: None,
                deferred_chain: None,
            })
            .unwrap();
            reqs.try_push(AsyncReqEntry {
                req_id: linked_to_id,
                user_data: 0x3332,
                kind: AsyncReqKind::Timeout {
                    deadline_ns: 500_000,
                    start_cq_seq: 0,
                    target_events: 0,
                    linked_target_id: Some(linked_poll_id),
                    timer_gen: 0,
                    claimed_by_worker: false,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: None,
            })
            .unwrap();
        }
        assert_eq!(check_async_timeouts_at(&state, 499_999), 0);
        assert_eq!(check_async_timeouts_at(&state, 500_000), 1);
        assert_eq!(
            pop_test_cqe(&state),
            Some((0x3331, IORING_ERR_ECANCELED, 0))
        );
        assert_eq!(pop_test_cqe(&state), Some((0x3332, IORING_ERR_ETIME, 0)));
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);

        // 4. ASYNC_CANCEL with IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_FD.
        for (i, fd) in [10i32, 10, 11].iter().enumerate() {
            let rid = next_async_req_id().unwrap();
            crate::wait_key::inc_active_io_uring_polls();
            // lint-fetch-add: allow
            state.inflight_sqes.fetch_add(1, Ordering::AcqRel);
            state
                .async_reqs
                .lock()
                .try_push(AsyncReqEntry {
                    req_id: rid,
                    user_data: 0x4400 + i as u64,
                    kind: AsyncReqKind::Poll {
                        fd: *fd,
                        fixed: false,
                        watch_mask: crate::poll::POLLIN,
                        multishot: false,
                        notify_pending: true,
                        kind: Arc::try_new(super::poll::FdKind::EventFd {
                            eventfd_id: 999_997,
                        })
                        .unwrap(),
                        file: None,
                        wait_key: None,
                    },
                    linked_timeout_id: None,
                    work_id: None,
                    deferred_chain: None,
                })
                .unwrap();
        }
        let cancel_fd10 = IoUringSqe {
            opcode: IORING_OP_ASYNC_CANCEL,
            fd: 10,
            op_flags: IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_FD,
            ..IoUringSqe::default()
        };
        assert_eq!(cancel_async_reqs(&state, &cancel_fd10), Ok(2));
        assert_eq!(
            pop_test_cqe(&state),
            Some((0x4400, IORING_ERR_ECANCELED, 0))
        );
        assert_eq!(
            pop_test_cqe(&state),
            Some((0x4401, IORING_ERR_ECANCELED, 0))
        );
        // Cancel remaining via IORING_ASYNC_CANCEL_ANY.
        let cancel_any = IoUringSqe {
            opcode: IORING_OP_ASYNC_CANCEL,
            op_flags: IORING_ASYNC_CANCEL_ANY,
            ..IoUringSqe::default()
        };
        assert_eq!(cancel_async_reqs(&state, &cancel_any), Ok(0));
        assert_eq!(
            pop_test_cqe(&state),
            Some((0x4402, IORING_ERR_ECANCELED, 0))
        );
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);

        // 5. Verify self-poll cycle guard rejects ring-to-self polling.
        assert!(uring_poll_reaches(&state, state.id));
    }

    #[cfg(feature = "host_harness")]
    fn check_iowq_stream_wait_and_cancel() {
        let state = make_test_io_uring_state(99_102, 8, 128);
        state.iowq_max_workers.lock()[0] = 1;
        let proc = crate::process::Process::try_new_pcb(
            717,
            0,
            crate::process::ProcessNameSnapshot::from_parts("uring-wait", ""),
            120,
        )
        .expect("owner");
        let owner = {
            let p = proc.lock();
            let mm_exec_gen = p.mm.lock().mm_exec_gen;
            IoUringOwnerCtx {
                pid: 717,
                proc_weak: Arc::downgrade(&proc),
                mm_ptr: Arc::as_ptr(&p.mm) as usize,
                root_phys: p.memory_space as u64,
                mm_exec_gen,
                user_ns: Arc::clone(&p.user_ns),
            }
        };
        let id = crate::fs_notify::create_inotify(0).unwrap();
        let inst = crate::fs_notify::get_inotify(id).unwrap();
        let fd = FileDescriptor::try_new(InotifyFile::new_detached(id), mm::HeapClass::CoreProcess)
            .expect("notification file");
        assert!(state.registered_files.lock().try_push(Some(fd)).is_ok());
        let read = IoUringSqe {
            opcode: IORING_OP_READ,
            flags: IOSQE_FIXED_FILE | IOSQE_ASYNC,
            fd: 0,
            off: u64::MAX,
            addr: 0,
            len: 32,
            user_data: 0x7331,
            ..IoUringSqe::default()
        };
        let dispatch = |sqe: &IoUringSqe| {
            try_dispatch_iowq_sqe(&state, sqe, false, Some(&owner), &mut None, None)
                .expect("submit")
                .expect("queued")
        };
        let wq = io_uring_wq().unwrap();
        let first = dispatch(&read);
        dispatch(&IoUringSqe {
            opcode: IORING_OP_NOP,
            user_data: 0x7332,
            ..IoUringSqe::default()
        });
        wq.run_pending_inline(8);
        wq.run_pending_inline(8);
        assert_eq!(pop_test_cqe(&state), Some((0x7332, 0, 0)));
        assert_eq!(pop_test_cqe(&state), None);
        assert_eq!(state.iowq_inflight.load(Ordering::Acquire), 0);
        assert!(!inst.is_nonblock());
        let cancel = IoUringSqe {
            opcode: IORING_OP_ASYNC_CANCEL,
            addr: read.user_data,
            ..IoUringSqe::default()
        };
        assert_eq!(cancel_async_reqs(&state, &cancel), Ok(0));
        assert_eq!(
            pop_test_cqe(&state),
            Some((read.user_data, IORING_ERR_ECANCELED, 0))
        );
        assert!(IO_URING_WQ_JOBS.lock().get(&first).is_none());

        inst.set_nonblock(true);
        dispatch(&read);
        wq.run_pending_inline(8);
        assert_eq!(
            pop_test_cqe(&state),
            Some((read.user_data, SyscallError::EAGAIN as i32, 0))
        );
        inst.set_nonblock(false);
        let wd = inst
            .add_watch(0x717, 7, crate::fs_notify::IN_MODIFY)
            .unwrap();
        dispatch(&read);
        wq.run_pending_inline(8);
        assert_eq!(pop_test_cqe(&state), None);
        inst.rm_watch(wd).unwrap();
        let ctrl = io_uring_ctrl_wq().unwrap();
        assert!(ctrl.run_pending_inline(8) > 0);
        assert_eq!(state.iowq_inflight.load(Ordering::Acquire), 1);
        check_async_polls(&state);
        wq.run_pending_inline(8);
        // Null copyout must roll back the event and complete exactly once.
        assert_eq!(
            pop_test_cqe(&state),
            Some((read.user_data, SyscallError::EFAULT as i32, 0))
        );
        assert_eq!(pop_test_cqe(&state), None);
        assert_eq!(inst.read_with_commit_mode(32, true, |_| Ok(())), Ok(16));
        // Model expiration while the worker is between claim and its
        // empty read. Both completions must remain owned by the worker.
        let target = dispatch(&read);
        let timeout_id = next_async_req_id().unwrap();
        {
            let mut reqs = state.async_reqs.lock();
            let target_entry = &mut reqs.as_mut_slice()[0];
            target_entry.linked_timeout_id = Some(timeout_id);
            if let AsyncReqKind::IoWq {
                ref mut running, ..
            } = target_entry.kind
            {
                *running = true;
            }
            reqs.try_push(AsyncReqEntry {
                req_id: timeout_id,
                user_data: 0x7333,
                kind: AsyncReqKind::Timeout {
                    deadline_ns: 2,
                    start_cq_seq: 0,
                    target_events: 0,
                    linked_target_id: Some(target),
                    timer_gen: 0,
                    claimed_by_worker: false,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: None,
            })
            .unwrap();
            state.inflight_sqes.store(2, Ordering::Release);
        }
        assert_eq!(check_async_timeouts_at(&state, 3), 0);
        for opcode in [IORING_OP_TIMEOUT_REMOVE, IORING_OP_ASYNC_CANCEL] {
            let late = IoUringSqe {
                opcode,
                addr: 0x7333,
                ..IoUringSqe::default()
            };
            assert_eq!(
                cancel_async_reqs(&state, &late),
                Err(SyscallError::EALREADY)
            );
        }
        assert_eq!(pop_test_cqe(&state), None);
        wq.run_pending_inline(8);
        assert_eq!(
            pop_test_cqe(&state),
            Some((read.user_data, IORING_ERR_ECANCELED, 0))
        );
        assert_eq!(pop_test_cqe(&state), Some((0x7333, IORING_ERR_ETIME, 0)));
        // The retry ceiling on waiting for an active worker must never
        // truncate cleanup of already parked requests.
        for _ in 0..65 {
            dispatch(&read);
            wq.run_pending_inline(8);
        }
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 65);
        cancel_io_uring_for_exec(owner.pid, owner.mm_ptr, owner.mm_exec_gen);
        assert_eq!(state.iowq_inflight.load(Ordering::Acquire), 0);
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);
        assert!(state.pending_iowq.lock().is_empty());
        assert!(state.async_reqs.lock().is_empty());
        assert!(IO_URING_POLL_SUBS
            .lock()
            .get(&crate::wait_key::WaitKey::Inotify(id))
            .is_none());
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_sqpoll_and_iowq_dispatch_nops_and_wakeup_flags() {
        let _test_guard = IO_URING_TEST_LOCK.lock();
        check_iowq_stream_wait_and_cancel();
        let state = make_test_io_uring_state(99_002, 16, 32);

        // Verify IORING_SQ_NEED_WAKEUP toggle reflects idle/active SQPOLL state.
        state.set_sq_need_wakeup(true);
        assert_eq!(
            state.ring_pages.load_u32_acquire(RING_OFF_SQ_FLAGS),
            Some(IORING_SQ_NEED_WAKEUP)
        );
        state.set_sq_need_wakeup(false);
        assert_eq!(
            state.ring_pages.load_u32_acquire(RING_OFF_SQ_FLAGS),
            Some(0)
        );

        // Set per-ring max_workers=1 to also exercise worker-limit queueing & pumping.
        state.iowq_max_workers.lock()[0] = 1;

        // Submit two IOSQE_ASYNC NOPs plus a linked [IOSQE_ASYNC NOP -> NOP] chain
        // directly into the SQ ring (zero syscall) and drive `sqpoll_poll_once`.
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_ASYNC,
                user_data: 0xaa01,
                ..IoUringSqe::default()
            },
        );
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_ASYNC,
                user_data: 0xaa02,
                ..IoUringSqe::default()
            },
        );
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_ASYNC | IOSQE_IO_LINK,
                user_data: 0xaa03,
                ..IoUringSqe::default()
            },
        );
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                user_data: 0xaa04,
                ..IoUringSqe::default()
            },
        );
        assert!(state.has_pending_sqes());
        let done = sqpoll_poll_once(&state);
        assert_eq!(done, 4);
        assert!(!state.has_pending_sqes());
        // Linked successor 0xaa04 MUST NOT have posted yet while predecessor 0xaa03 is pending!
        assert_eq!(pop_test_cqe(&state), None);
        // Only 1 io-wq job is active; the other two wait in `pending_iowq`.
        assert_eq!(state.iowq_inflight.load(Ordering::Acquire), 1);

        // Drain the hosted workqueue in passes so pumped jobs and deferred chains complete.
        if let Some(wq) = io_uring_wq() {
            for _ in 0..8 {
                if wq.run_pending_inline(16) == 0 {
                    break;
                }
            }
        }
        let mut seen = [0u64; 4];
        for slot in &mut seen {
            let (ud, res, flags) = pop_test_cqe(&state).expect("expected CQE");
            assert_eq!(res, 0);
            assert_eq!(flags, 0);
            *slot = ud;
        }
        // Linked successor 0xaa04 must complete strictly after its predecessor 0xaa03.
        let pos3 = seen.iter().position(|&u| u == 0xaa03).unwrap();
        let pos4 = seen.iter().position(|&u| u == 0xaa04).unwrap();
        assert!(pos3 < pos4);
        assert!(seen.contains(&0xaa01));
        assert!(seen.contains(&0xaa02));
        assert_eq!(pop_test_cqe(&state), None);
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);
        assert_eq!(state.iowq_inflight.load(Ordering::Acquire), 0);

        // Verify `SQPOLL` defers `IOSQE_IO_DRAIN` until earlier in-flight async work finishes.
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_ASYNC,
                user_data: 0xbb01,
                ..IoUringSqe::default()
            },
        );
        push_test_sqe(
            &state,
            &IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_IO_DRAIN,
                user_data: 0xbb02,
                ..IoUringSqe::default()
            },
        );
        // First poll dispatches 0xbb01 asynchronously and leaves drain-marked 0xbb02 queued.
        assert_eq!(sqpoll_poll_once(&state), 1);
        assert!(state.has_pending_sqes());
        assert_eq!(pop_test_cqe(&state), None);
        if let Some(wq) = io_uring_wq() {
            let _ = wq.run_pending_inline(16);
        }
        assert_eq!(pop_test_cqe(&state), Some((0xbb01, 0, 0)));
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);
        // Once in-flight work finishes, `sqpoll_poll_once` consumes and runs 0xbb02.
        assert_eq!(sqpoll_poll_once(&state), 1);
        assert!(!state.has_pending_sqes());
        if let Some(wq) = io_uring_wq() {
            let _ = wq.run_pending_inline(16);
        }
        assert_eq!(pop_test_cqe(&state), Some((0xbb02, 0, 0)));
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_iterative_completion_drain_deep_count_timeout_cancel_chain() {
        let _test_guard = IO_URING_TEST_LOCK.lock();
        // Reproduces the High-1 stack-overflow vector: 128 chained
        // `[TIMEOUT(IOSQE_IO_LINK, off=1), ASYNC_CANCEL]` pairs followed by a
        // triggering CQE publication. All 128 count-based timeouts become ready
        // simultaneously and each runs an inline ASYNC_CANCEL that posts a CQE —
        // with the iterative `drain_ring_completions` loop, stack depth stays O(1).
        mm::publish_heap_budgets();
        let state = make_test_io_uring_state(900_901, 256, 512);
        const CHAINS: usize = 128;
        let start_seq = state.cq_posted_seq.load(Ordering::Acquire);

        {
            let mut reqs = state.async_reqs.lock();
            if let Some(prepared) = reqs.prepare_exact_capacity(CHAINS).unwrap() {
                reqs.install_prepared(prepared).unwrap();
            }
        }

        for i in 0..CHAINS {
            let cancel_sqe = IoUringSqe {
                opcode: IORING_OP_ASYNC_CANCEL,
                flags: 0,
                addr: 0xdead_beef, // non-existent user_data -> inline -ENOENT CQE
                user_data: 0x20_0000 + i as u64,
                ..IoUringSqe::default()
            };
            let mut sqes = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if let Some(prepared) = sqes.prepare_exact_capacity(1).unwrap() {
                sqes.install_prepared(prepared).unwrap();
            }
            assert!(sqes.try_push(cancel_sqe).is_ok());
            let mut iovecs = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if let Some(prepared) = iovecs.prepare_exact_capacity(1).unwrap() {
                iovecs.install_prepared(prepared).unwrap();
            }
            assert!(iovecs.try_push(None).is_ok());
            let mut meta = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if let Some(prepared) = meta.prepare_exact_capacity(1).unwrap() {
                meta.install_prepared(prepared).unwrap();
            }
            assert!(meta.try_push(None).is_ok());
            let chain = DeferredLinkChain {
                sqes,
                iovecs,
                meta,
                hardlink: false,
                owner: None,
            };
            let req_id = next_async_req_id().unwrap();
            // lint-fetch-add: allow
            state.inflight_sqes.fetch_add(1, Ordering::AcqRel);
            state
                .async_reqs
                .lock()
                .try_push(AsyncReqEntry {
                    req_id,
                    user_data: 0x10_0000 + i as u64,
                    kind: AsyncReqKind::Timeout {
                        deadline_ns: u64::MAX,
                        start_cq_seq: start_seq,
                        target_events: 1,
                        linked_target_id: None,
                        timer_gen: 0,
                        claimed_by_worker: false,
                    },
                    linked_timeout_id: None,
                    work_id: None,
                    deferred_chain: Some(chain),
                })
                .unwrap();
        }

        // Trigger all 256 count-based timeouts with a single CQE publication.
        assert!(publish_cqe(&state, 0x99_9999, 0, 0, false));

        let mut nop_seen = false;
        let mut timeout_cqes = 0usize;
        let mut cancel_cqes = 0usize;
        while let Some((ud, res, _flags)) = pop_test_cqe(&state) {
            if ud == 0x99_9999 {
                assert_eq!(res, 0);
                nop_seen = true;
            } else if (0x10_0000..0x10_0000 + CHAINS as u64).contains(&ud) {
                assert_eq!(res, 0);
                timeout_cqes += 1;
            } else if (0x20_0000..0x20_0000 + CHAINS as u64).contains(&ud) {
                assert_eq!(res, SyscallError::ENOENT as i32);
                cancel_cqes += 1;
            } else {
                panic!("unexpected CQE user_data=0x{:x} res={}", ud, res);
            }
        }
        assert!(nop_seen, "triggering NOP CQE missing");
        assert_eq!(
            timeout_cqes, CHAINS,
            "all chained count timeouts must complete"
        );
        assert_eq!(
            cancel_cqes, CHAINS,
            "all deferred ASYNC_CANCEL successors must complete"
        );
        assert_eq!(state.inflight_sqes.load(Ordering::Acquire), 0);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_sqpoll_quota_enforces_cap_and_releases_on_drop() {
        // High-4 regression: SQPOLL ring quota caps simultaneous SQPOLL rings
        // strictly below MAX_KTHREADS=64 and restores slots cleanly on drop.
        let mut guards = alloc::vec::Vec::new();
        for _ in 0..IORING_MAX_SQPOLL_RINGS {
            guards.push(
                SqpollQuotaGuard::try_acquire()
                    .expect("quota within IORING_MAX_SQPOLL_RINGS must succeed"),
            );
        }
        assert!(
            matches!(SqpollQuotaGuard::try_acquire(), Err(SyscallError::EAGAIN)),
            "exceeding IORING_MAX_SQPOLL_RINGS must fail with EAGAIN"
        );
        guards.pop();
        let reacquired = SqpollQuotaGuard::try_acquire()
            .expect("dropping one guard must release its quota slot");
        drop(reacquired);
        drop(guards);
        assert_eq!(ACTIVE_SQPOLL_RINGS.load(Ordering::Acquire), 0);
    }

    #[test]
    fn ebpf_btf_type_graph_parser_and_vmlinux_btf_resolution() {
        // 1. Built-in kernel `vmlinux` BTF registers cleanly at ID 1 and resolves structs & funcs.
        let vmlinux = ensure_vmlinux_btf_registered().expect("vmlinux BTF must initialize");
        assert_eq!(vmlinux.id, VMLINUX_BTF_ID);
        assert!(vmlinux.type_count() >= 15);
        assert_eq!(next_bpf_btf_id(0), Some(VMLINUX_BTF_ID));
        assert!(lookup_bpf_btf_by_id(VMLINUX_BTF_ID).is_some());

        // Struct member layout resolution (`task_struct` = ID 6, `xdp_md` = ID 7).
        assert_eq!(vmlinux.resolve_struct_member(6, "pid"), Some((0, 3)));
        assert_eq!(vmlinux.resolve_struct_member(6, "tgid"), Some((32, 3)));
        assert_eq!(vmlinux.resolve_struct_member(6, "uid"), Some((64, 2)));
        assert_eq!(
            vmlinux.resolve_struct_member(7, "ingress_ifindex"),
            Some((64, 2))
        );
        assert_eq!(vmlinux.resolve_struct_member(6, "nonexistent"), None);

        // Traceable kernel `FUNC` + `FUNC_PROTO` resolution.
        let openat_id = vmlinux
            .find_func_by_name("nilix_sys_openat")
            .expect("nilix_sys_openat func");
        assert_eq!(
            vmlinux.resolve_func_proto(openat_id),
            Some(("nilix_sys_openat", 4, 4))
        );
        let read_id = vmlinux
            .find_func_by_name("nilix_vfs_read")
            .expect("nilix_vfs_read func");
        assert_eq!(
            vmlinux.resolve_func_proto(read_id),
            Some(("nilix_vfs_read", 4, 3))
        );

        // 2. Parser rejects malformed type graph (out-of-range PTR target ID and FUNC -> non-PROTO).
        let mut bad_ptr = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        let hdr_len = BTF_HEADER_MIN_LEN as u32;
        let type_len = 12u32; // 1 PTR record
        let str_len = 1u32; // "\0"
        for b in BTF_MAGIC.to_le_bytes() {
            let _ = bad_ptr.try_push(b);
        }
        let _ = bad_ptr.try_push(BTF_VERSION);
        let _ = bad_ptr.try_push(0);
        for v in [hdr_len, 0u32, type_len, type_len, str_len] {
            for b in v.to_le_bytes() {
                let _ = bad_ptr.try_push(b);
            }
        }
        // PTR referencing nonexistent type ID 99.
        let ptr_info = (u32::from(BTF_KIND_PTR) << 24) | 0;
        for v in [0u32, ptr_info, 99u32] {
            for b in v.to_le_bytes() {
                let _ = bad_ptr.try_push(b);
            }
        }
        let _ = bad_ptr.try_push(0);
        assert_eq!(
            parse_and_validate_btf_blob(bad_ptr.as_slice()).err(),
            Some(SyscallError::EINVAL)
        );
    }

    #[test]
    fn ebpf_fentry_fexit_trampoline_direct_dispatch_and_link_lifecycle() {
        let _test_guard = crate::probes::HOSTED_PROBE_TEST_LOCK.lock();
        // Pre-allocated 2-slot ARRAY map: slot 0 records fentry arg0, slot 1 records fexit retval.
        let mut entries = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        for idx in 0u32..2 {
            let k = mm::AdmittedVec::try_copy_from_slice(
                mm::HeapClass::CoreProcess,
                &idx.to_ne_bytes(),
            )
            .expect("k");
            let v = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, 8).expect("v");
            assert!(entries.try_push(BpfMapEntry::new(k, v)).is_ok());
        }
        use crate::ebpf::BpfMapRuntime;
        let map = Arc::try_new(BpfMapState {
            id: 9401,
            map_type: BPF_MAP_TYPE_ARRAY,
            key_size: 4,
            value_size: 8,
            max_entries: 2,
            map_flags: 0,
            num_cpus: 1,
            uref: AtomicUsize::new(0),
            name: *b"tramp_out\0\0\0\0\0\0\0",
            entries: spin::Mutex::new(BpfMapEntries::from_items(entries)),
            prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            owner_prog_type: AtomicU32::new(0),
            owner_net_ns_id: 0,
            frozen: AtomicBool::new(false),
            ringbuf: spin::Once::new(),
            ringbuf_bytes: AtomicU64::new(0),
        })
        .expect("tramp map");

        let build_store_prog = |id: u32, attach_type: u32, ctx_off: i16, slot_idx: i32| {
            let off = ctx_off.to_ne_bytes();
            let slot = slot_idx.to_ne_bytes();
            let raw: [[u8; 8]; 12] = [
                // r6 = *(u64*)(r1 + ctx_off)
                [0x79, 0x16, off[0], off[1], 0, 0, 0, 0],
                // *(u32*)(r10 - 4) = slot_idx
                [0x62, 0x0a, 0xfc, 0xff, slot[0], slot[1], slot[2], slot[3]],
                // *(u64*)(r10 - 16) = r6
                [0x7b, 0x6a, 0xf0, 0xff, 0, 0, 0, 0],
                // r1 = map_fd(0)
                [0x18, 0x11, 0, 0, 0, 0, 0, 0],
                [0x00, 0x00, 0, 0, 0, 0, 0, 0],
                // r2 = r10 - 4
                [0xbf, 0xa2, 0, 0, 0, 0, 0, 0],
                [0x07, 0x02, 0, 0, 0xfc, 0xff, 0xff, 0xff],
                // r3 = r10 - 16
                [0xbf, 0xa3, 0, 0, 0, 0, 0, 0],
                [0x07, 0x03, 0, 0, 0xf0, 0xff, 0xff, 0xff],
                // r4 = 0 (BPF_ANY)
                [0xb7, 0x04, 0, 0, 0, 0, 0, 0],
                // call bpf_map_update_elem
                [0x85, 0x00, 0, 0, 2, 0, 0, 0],
                // exit (r0)
                [0x95, 0x00, 0, 0, 0, 0, 0, 0],
            ];
            let verified = crate::ebpf::verify_ebpf_program_with_options(
                &raw,
                |_| {
                    Ok(crate::ebpf::BpfMapMeta {
                        map_idx: 0,
                        map_type: BPF_MAP_TYPE_ARRAY,
                        key_size: 4,
                        value_size: 8,
                        can_read: true,
                        can_write: true,
                    })
                },
                None,
                true,
                false,
            )
            .expect("verify trampoline prog");
            let mut bound = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            assert!(bound
                .try_push(Arc::clone(&map) as Arc<dyn crate::ebpf::BpfMapRuntime>)
                .is_ok());
            Arc::try_new(BpfProgState {
                id,
                prog_type: BPF_PROG_TYPE_TRACING,
                insn_cnt: raw.len() as u32,
                name: [0u8; 16],
                verified,
                bound_maps: bound,
                jited_image: None,
                jited_len: 0,
                expected_attach_type: attach_type,
                attach_btf_id: 11,
                trampoline_site: Some(BpfTrampolineSite::VfsRead),
                owner_net_ns_id: 0,
            })
            .expect("tramp prog")
        };

        // fentry reads arg0 (`fd` at ctx+0) into slot 0; fexit reads retval (at ctx+24 for 3-arg VfsRead) into slot 1.
        let p_entry = build_store_prog(9410, BPF_TRACE_FENTRY, 0, 0);
        let p_exit = build_store_prog(9411, BPF_TRACE_FEXIT, 24, 1);

        let t_entry = BpfAttachTarget::Tracing {
            site: BpfTrampolineSite::VfsRead,
            attach_type: BPF_TRACE_FENTRY,
        };
        let t_exit = BpfAttachTarget::Tracing {
            site: BpfTrampolineSite::VfsRead,
            attach_type: BPF_TRACE_FEXIT,
        };
        let l_entry = 9420u32;
        let l_exit = 9421u32;
        attach_bpf_entry(t_entry, p_entry, Some(l_entry), 0).expect("attach fentry");
        attach_bpf_entry(t_exit, p_exit, Some(l_exit), 0).expect("attach fexit");
        assert!(bpf_trampoline_site_active(BpfTrampolineSite::VfsRead));

        let args = [0x1234u64, 0x7000_0000, 512, 0, 0, 0];
        bpf_trampoline_fentry(BpfTrampolineSite::VfsRead, &args);
        bpf_trampoline_fexit(BpfTrampolineSite::VfsRead, &args, 256);

        let mut out0 = [0u8; 8];
        let mut out1 = [0u8; 8];
        assert!(map.lookup_copy(&0u32.to_ne_bytes(), &mut out0));
        assert!(map.lookup_copy(&1u32.to_ne_bytes(), &mut out1));
        assert_eq!(u64::from_ne_bytes(out0), 0x1234);
        assert_eq!(u64::from_ne_bytes(out1), 256);

        assert!(detach_bpf_link(l_entry, t_entry));
        assert!(detach_bpf_link(l_exit, t_exit));
        assert!(!bpf_trampoline_site_active(BpfTrampolineSite::VfsRead));
    }

    #[test]
    fn ebpf_xdp_devmap_cpumap_redirect_and_fallback_semantics() {
        let _test_guard = crate::probes::HOSTED_PROBE_TEST_LOCK.lock();
        let make_redirect_map = |id: u32, map_type: u32, init_slot: (u32, u32)| {
            let mut entries = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            for idx in 0u32..4 {
                let k = mm::AdmittedVec::try_copy_from_slice(
                    mm::HeapClass::CoreProcess,
                    &idx.to_ne_bytes(),
                )
                .expect("k");
                let val = if idx == init_slot.0 {
                    init_slot.1
                } else {
                    0u32
                };
                let v = mm::AdmittedVec::try_copy_from_slice(
                    mm::HeapClass::CoreProcess,
                    &val.to_ne_bytes(),
                )
                .expect("v");
                assert!(entries.try_push(BpfMapEntry::new(k, v)).is_ok());
            }
            Arc::try_new(BpfMapState {
                id,
                map_type,
                key_size: 4,
                value_size: 4,
                max_entries: 4,
                map_flags: 0,
                num_cpus: 1,
                uref: AtomicUsize::new(0),
                name: [0u8; 16],
                entries: spin::Mutex::new(BpfMapEntries::from_items(entries)),
                prog_slots: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
                owner_prog_type: AtomicU32::new(0),
                owner_net_ns_id: 0,
                frozen: AtomicBool::new(false),
                ringbuf: spin::Once::new(),
                ringbuf_bytes: AtomicU64::new(0),
            })
            .expect("redirect map")
        };

        let devmap = make_redirect_map(9501, BPF_MAP_TYPE_DEVMAP, (1, net::route::IFINDEX_ETH0));
        let bad_devmap = make_redirect_map(9503, BPF_MAP_TYPE_DEVMAP, (1, 9));
        let cpumap = make_redirect_map(9502, BPF_MAP_TYPE_CPUMAP, (2, 64));

        // XDP program: bpf_redirect_map(map_fd=0, key=*(u32*)(ctx+16), flags=XDP_PASS(2))
        let prog_raw: [[u8; 8]; 7] = [
            // r6 = *(u32*)(r1 + 16) (first 4 bytes of packet payload carry slot key)
            [0x61, 0x16, 16, 0, 0, 0, 0, 0],
            // r1 = map_fd(0)
            [0x18, 0x11, 0, 0, 0, 0, 0, 0],
            [0x00, 0x00, 0, 0, 0, 0, 0, 0],
            // r2 = r6
            [0xbf, 0x62, 0, 0, 0, 0, 0, 0],
            // r3 = 2 (XDP_PASS fallback)
            [0xb7, 0x03, 0, 0, 2, 0, 0, 0],
            // call BPF_FUNC_REDIRECT_MAP (51)
            [0x85, 0x00, 0, 0, 51, 0, 0, 0],
            // exit
            [0x95, 0x00, 0, 0, 0, 0, 0, 0],
        ];

        let build_xdp = |id: u32, map: Arc<BpfMapState>| {
            let mt = map.map_type;
            let verified = crate::ebpf::verify_ebpf_program_with_options(
                &prog_raw,
                |_| {
                    Ok(crate::ebpf::BpfMapMeta {
                        map_idx: 0,
                        map_type: mt,
                        key_size: 4,
                        value_size: 4,
                        can_read: true,
                        can_write: true,
                    })
                },
                None,
                false,
                true,
            )
            .expect("verify xdp redirect prog");
            let mut bound = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            assert!(bound
                .try_push(map as Arc<dyn crate::ebpf::BpfMapRuntime>)
                .is_ok());
            Arc::try_new(BpfProgState {
                id,
                prog_type: BPF_PROG_TYPE_XDP,
                insn_cnt: prog_raw.len() as u32,
                name: [0u8; 16],
                verified,
                bound_maps: bound,
                jited_image: None,
                jited_len: 0,
                expected_attach_type: 0,
                attach_btf_id: 0,
                owner_net_ns_id: 0,
                trampoline_site: None,
            })
            .expect("xdp prog")
        };

        let dev_prog = build_xdp(9510, devmap);
        let bad_dev_prog = build_xdp(9512, bad_devmap);
        let cpu_prog = build_xdp(9511, cpumap);

        // DEVMAP hit on key 1 -> XDP_REDIRECT to valid root-ns IFINDEX_ETH0; miss on key 0 -> fallback XDP_PASS.
        let v_hit = dev_prog.execute_packet_verdict(&1u32.to_ne_bytes(), &[0, 0, 2], 0);
        assert_eq!(
            v_hit,
            net::XdpVerdict {
                action: net::XDP_REDIRECT,
                redirect: net::XdpRedirectTarget::Dev(net::route::IFINDEX_ETH0),
            }
        );
        // N-26: DEVMAP redirect to an ifindex absent from owner's netns must be aborted.
        let v_bad = bad_dev_prog.execute_packet_verdict(&1u32.to_ne_bytes(), &[0, 0, 2], 0);
        assert_eq!(v_bad, net::XdpVerdict::simple(net::XDP_ABORTED));
        let v_miss = dev_prog.execute_packet_verdict(&0u32.to_ne_bytes(), &[0, 0, 2], 0);
        assert_eq!(v_miss, net::XdpVerdict::simple(net::XDP_PASS));

        // CPUMAP hit on key 2 -> XDP_REDIRECT to CPU 2; miss on key 3 -> fallback XDP_PASS.
        let c_hit = cpu_prog.execute_packet_verdict(&2u32.to_ne_bytes(), &[0, 0, 2], 0);
        assert_eq!(
            c_hit,
            net::XdpVerdict {
                action: net::XDP_REDIRECT,
                redirect: net::XdpRedirectTarget::Cpu(2),
            }
        );
        let c_miss = cpu_prog.execute_packet_verdict(&3u32.to_ne_bytes(), &[0, 0, 2], 0);
        assert_eq!(c_miss, net::XdpVerdict::simple(net::XDP_PASS));

        // Verify XDP attachment cleanup on last-NIC loss (`detach_xdp_for_ifindex`)
        // and namespace teardown (`drain_xdp_for_netns`) releases slots and updates
        // the active XDP counter cleanly.
        let test_ns = 99_501u64;
        let eth0_target = BpfAttachTarget::Xdp {
            net_ns_id: test_ns,
            ifindex: net::route::IFINDEX_ETH0,
        };
        let lo_target = BpfAttachTarget::Xdp {
            net_ns_id: test_ns,
            ifindex: net::route::IFINDEX_LO,
        };
        attach_bpf_entry(eth0_target, Arc::clone(&dev_prog), None, 0)
            .expect("attach test eth0 xdp");
        attach_bpf_entry(lo_target, Arc::clone(&cpu_prog), None, 0).expect("attach test lo xdp");
        assert!(net::BpfNetHooks::has_active_xdp(&KERNEL_BPF_NET_HOOKS));
        drop(detach_xdp_for_ifindex(test_ns, net::route::IFINDEX_ETH0));
        assert!(
            !BPF_ATTACHMENTS
                .read()
                .xdp
                .as_slice()
                .iter()
                .any(|e| e.target == eth0_target),
            "eth0 XDP entry must be removed when eth0 disappears"
        );
        assert!(
            BPF_ATTACHMENTS
                .read()
                .xdp
                .as_slice()
                .iter()
                .any(|e| e.target == lo_target),
            "unrelated lo XDP entry must remain until netns drain"
        );
        drain_xdp_for_netns(test_ns);
        assert!(
            !BPF_ATTACHMENTS.read().xdp.as_slice().iter().any(
                |e| matches!(e.target, BpfAttachTarget::Xdp { net_ns_id: ns, .. } if ns == test_ns)
            ),
            "namespace teardown must drain all remaining XDP entries"
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_owner_ctx_rejects_cross_mm_pbuf_and_exec_gen_mismatch() {
        let _test_guard = IO_URING_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let proc_a = crate::process::Process::try_new_pcb(
            700,
            0,
            crate::process::ProcessNameSnapshot::from_parts("uring-a", ""),
            120,
        )
        .expect("proc_a");
        let proc_b = crate::process::Process::try_new_pcb(
            701,
            0,
            crate::process::ProcessNameSnapshot::from_parts("uring-b", ""),
            120,
        )
        .expect("proc_b");
        proc_a.lock().memory_space = 0x2000;
        proc_b.lock().memory_space = 0x3000;
        let mm_a_ptr = Arc::as_ptr(&proc_a.lock().mm) as usize;
        let mm_b_ptr = Arc::as_ptr(&proc_b.lock().mm) as usize;
        let mm_a_gen = proc_a.lock().mm.lock().mm_exec_gen;
        let mm_b_gen = proc_b.lock().mm.lock().mm_exec_gen;

        let owner_a = IoUringOwnerCtx {
            pid: 700,
            proc_weak: Arc::downgrade(&proc_a),
            mm_ptr: mm_a_ptr,
            root_phys: 0x2000,
            mm_exec_gen: mm_a_gen,
            user_ns: crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
        };
        let owner_a_post_exec = IoUringOwnerCtx {
            mm_exec_gen: mm_a_gen.wrapping_add(1),
            ..owner_a.clone()
        };
        let owner_b = IoUringOwnerCtx {
            pid: 701,
            proc_weak: Arc::downgrade(&proc_b),
            mm_ptr: mm_b_ptr,
            root_phys: 0x3000,
            mm_exec_gen: mm_b_gen,
            user_ns: crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
        };

        // N-1 / N-12: same_mm and matches_proc require matching mm_ptr AND mm_exec_gen.
        assert!(owner_a.same_mm(&owner_a));
        assert!(!owner_a.same_mm(&owner_a_post_exec));
        assert!(!owner_a.same_mm(&owner_b));
        assert!(owner_a.matches_proc(&proc_a.lock()));
        assert!(!owner_a.matches_proc(&proc_b.lock()));
        // Simulate execve() incrementing mm_exec_gen -> stale owner_a immediately rejected.
        proc_a.lock().mm.lock().mm_exec_gen = mm_a_gen.wrapping_add(1);
        assert!(!owner_a.matches_proc(&proc_a.lock()));
        assert!(owner_a_post_exec.matches_proc(&proc_a.lock()));

        // N-3: Legacy provided buffer group registered by owner_a must reject
        // pop from owner_b (cross-mm) and from owner_a_post_exec (stale exec gen).
        let state = make_test_io_uring_state(98_001, 4, 8);
        state
            .provided_buffers
            .lock()
            .provide(7, 0x1000_0000, 64, 1, 1, Some(owner_a.clone()))
            .expect("register provided buf");
        assert_eq!(
            pop_provided_or_pbuf_ring(&state, 7, Some(&owner_b)).err(),
            Some(SyscallError::EACCES)
        );
        assert_eq!(
            pop_provided_or_pbuf_ring(&state, 7, Some(&owner_a_post_exec)).err(),
            Some(SyscallError::EACCES)
        );
        assert_eq!(
            pop_provided_or_pbuf_ring(&state, 7, None).err(),
            Some(SyscallError::EACCES)
        );

        // Review fix #1: Popping the last buffer removes the empty group, and
        // restoring it on SQPOLL/io-wq rollback must preserve the original
        // registrant `owner_a` (NOT capture the worker kthread context).
        let (buf, orig_owner) = state
            .provided_buffers
            .lock()
            .pop(7, Some(&owner_a))
            .expect("pop single buffer by registrant");
        assert!(state.provided_buffers.lock().groups.get(&7).is_none());
        let picked = PickedProvidedBuf {
            buf,
            origin: PickedBufOrigin::Legacy,
            owner: orig_owner,
        };
        restore_provided_or_pbuf_ring(&state, 7, picked);
        // After restore, registrant `owner_a` can still pop it and `owner_b` is still rejected.
        assert_eq!(
            state.provided_buffers.lock().pop(7, Some(&owner_b)).err(),
            Some(SyscallError::EACCES)
        );
        let (restored_buf, _) = state
            .provided_buffers
            .lock()
            .pop(7, Some(&owner_a))
            .expect("registrant must still match after restore_front");
        assert_eq!(restored_buf.bid, 1);

        // P-12: vfork child exec detachment passes `old_mm_ptr = 0` so it must
        // NEVER purge another owner's provided buffers even if their mm_ptr is 0.
        let zero_mm_owner = IoUringOwnerCtx {
            mm_ptr: 0,
            ..owner_b.clone()
        };
        state
            .provided_buffers
            .lock()
            .provide(8, 0x2000_0000, 64, 1, 1, Some(zero_mm_owner.clone()))
            .expect("register group 8");
        state.provided_buffers.lock().purge_owner_mm(700, 0);
        assert!(
            state.provided_buffers.lock().groups.get(&8).is_some(),
            "old_mm_ptr == 0 must not match other PIDs"
        );
        state.provided_buffers.lock().purge_owner_mm(701, 0);
        assert!(
            state.provided_buffers.lock().groups.get(&8).is_none(),
            "matching PID must still be purged when old_mm_ptr == 0"
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn io_uring_cq_overflow_nodrop_preserves_fifo_and_flushes() {
        let _test_guard = IO_URING_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Small CQ ring of 4 slots: write 7 CQEs without draining so 3 overflow.
        {
            let state = make_test_io_uring_state(98_002, 4, 4);
            for i in 1u64..=7 {
                assert!(
                    write_cqe_slot(&state, i, i as i32, 0).is_some(),
                    "N-16: IORING_FEAT_NODROP must buffer overflow CQE #{i}"
                );
            }
            assert_ne!(
                state.sq_flags_shadow.load(Ordering::Acquire) & IORING_SQ_CQ_OVERFLOW,
                0,
                "N-16: IORING_SQ_CQ_OVERFLOW flag must be published on overflow"
            );
            assert_eq!(state.cq_overflow.lock().len(), 3);

            // Simulate SQPOLL setting NEED_WAKEUP while CQ overflow is active;
            // flushing the overflow queue must clear only CQ_OVERFLOW and leave
            // NEED_WAKEUP published in both shadow and mapped SQ flags.
            state.set_sq_need_wakeup(true);
            assert_eq!(
                state.ring_pages.load_u32_acquire(RING_OFF_SQ_FLAGS),
                Some(IORING_SQ_CQ_OVERFLOW | IORING_SQ_NEED_WAKEUP)
            );

            // Drain first 4 from CQ ring -> flush_cq_overflow moves the 3 buffered CQEs in FIFO order.
            for expected in 1u64..=4 {
                assert_eq!(pop_test_cqe(&state), Some((expected, expected as i32, 0)));
            }
            flush_cq_overflow(&state);
            assert!(state.cq_overflow.lock().is_empty());
            assert_eq!(
                state.sq_flags_shadow.load(Ordering::Acquire) & IORING_SQ_CQ_OVERFLOW,
                0,
                "N-16: IORING_SQ_CQ_OVERFLOW must clear once overflow queue empties"
            );
            assert_eq!(
                state.ring_pages.load_u32_acquire(RING_OFF_SQ_FLAGS),
                Some(IORING_SQ_NEED_WAKEUP),
                "serialized SQ flag update must preserve IORING_SQ_NEED_WAKEUP when clearing overflow"
            );
            for expected in 5u64..=7 {
                assert_eq!(pop_test_cqe(&state), Some((expected, expected as i32, 0)));
            }
            assert_eq!(pop_test_cqe(&state), None);
        }

        // Verify `post_msg_ring_cqe` rejects disabled (`IORING_SETUP_R_DISABLED`)
        // target rings with EBADF without altering CQ state, delivers target
        // user_data/res/flags once enabled, wakes a count-based timeout on the
        // target ring, drains deferred cross-ring handoffs iteratively (including
        // the overflow-scan path), fails with EOVERFLOW without inflating target
        // `cq_overflow` drop counter when completely full, and rejects closing
        // target rings with EBADF.
        let target = make_test_io_uring_state(98_003, 4, 4);
        target.disabled.store(true, Ordering::Release);
        assert_eq!(
            post_msg_ring_cqe(&target, 0xdead_0001, 1, 0, false),
            Err(SyscallError::EBADF)
        );
        assert_eq!(pop_test_cqe(&target), None);
        assert_eq!(target.cq_posted_seq.load(Ordering::Acquire), 0);
        target.disabled.store(false, Ordering::Release);

        assert_eq!(
            post_msg_ring_cqe(&target, 0xcafe_babe, -5, 0x55aa, false),
            Ok(())
        );
        assert_eq!(pop_test_cqe(&target), Some((0xcafe_babe, -5, 0x55aa)));

        // Arm a count-based timeout (target_events = 1) on `target`; posting one
        // MSG_RING CQE must satisfy and complete the timeout via drain_ring_completions.
        let start_seq = target.cq_posted_seq.load(Ordering::Acquire);
        target
            .async_reqs
            .lock()
            .try_push(AsyncReqEntry {
                req_id: 77_001,
                user_data: 0x7777,
                kind: AsyncReqKind::Timeout {
                    deadline_ns: u64::MAX,
                    start_cq_seq: start_seq,
                    target_events: 1,
                    linked_target_id: None,
                    timer_gen: 0,
                    claimed_by_worker: false,
                },
                linked_timeout_id: None,
                work_id: None,
                deferred_chain: None,
            })
            .expect("push count timeout");
        assert_eq!(post_msg_ring_cqe(&target, 0x1111, 7, 0, false), Ok(()));
        assert_eq!(pop_test_cqe(&target), Some((0x1111, 7, 0)));
        assert_eq!(pop_test_cqe(&target), Some((0x7777, 0, 0)));
        assert_eq!(pop_test_cqe(&target), None);

        // Verify deferred cross-ring handoff (`defer_drain = true`) hands all
        // pending targets to the outermost `drain_ring_completions` loop without
        // recursion or workqueue enqueue, exercising >64 distinct pending rings
        // (70 rings) so the 64-slot ring buffer genuinely overflows into the
        // linear cursor-based registry scan.
        {
            const OVERFLOW_TEST_RINGS: usize = 70;
            let mut chain_rings = alloc::vec::Vec::with_capacity(OVERFLOW_TEST_RINGS);
            for i in 0..(OVERFLOW_TEST_RINGS as u64) {
                let r = make_test_io_uring_state(98_100 + i, 4, 4);
                let s0 = r.cq_posted_seq.load(Ordering::Acquire);
                {
                    let mut reqs = r.async_reqs.lock();
                    if let Some(prepared) = reqs.prepare_exact_capacity(1).unwrap() {
                        reqs.install_prepared(prepared).unwrap();
                    }
                    reqs.try_push(AsyncReqEntry {
                        req_id: 77_100 + i,
                        user_data: 0x8000 + i,
                        kind: AsyncReqKind::Timeout {
                            deadline_ns: u64::MAX,
                            start_cq_seq: s0,
                            target_events: 1,
                            linked_target_id: None,
                            timer_gen: 0,
                            claimed_by_worker: false,
                        },
                        linked_timeout_id: None,
                        work_id: None,
                        deferred_chain: None,
                    })
                    .expect("push chained count timeout");
                }
                assert_eq!(post_msg_ring_cqe(&r, 0x9000 + i, i as i32, 0, true), Ok(()));
                chain_rings.push(r);
            }
            assert!(
                MSG_RING_PENDING_DRAINS.lock().overflow,
                "70 distinct pending rings must overflow the 64-slot fast queue"
            );
            drain_ring_completions(&target);
            for (idx, r) in chain_rings.iter().enumerate() {
                let i = idx as u64;
                assert_eq!(pop_test_cqe(r), Some((0x9000 + i, i as i32, 0)));
                assert_eq!(pop_test_cqe(r), Some((0x8000 + i, 0, 0)));
                assert_eq!(pop_test_cqe(r), None);
                IO_URING_RINGS.lock().remove(&r.id);
            }
        }

        // Verify `MSG_RING` running inline in a deferred link chain preserves
        // the successor's `preimported_iovecs` snapshot (`IORING_FEAT_SUBMIT_STABLE`).
        {
            let link_ring = make_test_io_uring_state(98_200, 4, 4);
            let batch = [
                IoUringSqe {
                    opcode: IORING_OP_MSG_RING,
                    flags: IOSQE_IO_LINK,
                    fd: -1, // fails inline with EBADF and cancels successor
                    addr: IORING_MSG_DATA,
                    user_data: 0xaa01,
                    ..IoUringSqe::default()
                },
                IoUringSqe {
                    opcode: IORING_OP_WRITEV,
                    fd: 0,
                    user_data: 0xaa02,
                    ..IoUringSqe::default()
                },
            ];
            let mut saved_iov = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            saved_iov
                .try_push((0x1000usize, 16usize))
                .expect("push iov");
            let mut preimported = [None, Some(saved_iov)];
            let _ = submit_sqe_batch_inner(
                &link_ring,
                &batch,
                Some(&mut preimported),
                None,
                true,
                true,
                None,
            );
            assert!(
                preimported[1].is_some(),
                "inline MSG_RING must not steal successor preimported_iovecs via build_deferred_chain"
            );
            assert_eq!(
                pop_test_cqe(&link_ring),
                Some((0xaa01, SyscallError::EBADF as i32, 0))
            );
            assert_eq!(
                pop_test_cqe(&link_ring),
                Some((0xaa02, IORING_ERR_ECANCELED, 0))
            );
        }

        // Fill target CQ ring + full software overflow queue, then confirm
        // `post_msg_ring_cqe` returns EOVERFLOW and does not bump `RING_OFF_CQ_OVERFLOW`.
        for i in 0..(4 + IORING_MAX_CQ_OVERFLOW) {
            assert!(write_cqe_slot(&target, i as u64, 0, 0).is_some());
        }
        let ov_before = target
            .ring_pages
            .load_u32_acquire(RING_OFF_CQ_OVERFLOW)
            .unwrap_or(0);
        assert_eq!(
            post_msg_ring_cqe(&target, 0x9999, 1, 0, false),
            Err(SyscallError::EOVERFLOW)
        );
        assert_eq!(
            target.ring_pages.load_u32_acquire(RING_OFF_CQ_OVERFLOW),
            Some(ov_before)
        );

        // Closing target ring fails with EBADF.
        target.closing.store(true, Ordering::Release);
        assert_eq!(
            post_msg_ring_cqe(&target, 0x8888, 1, 0, false),
            Err(SyscallError::EBADF)
        );
        drop(target);

        // Verify `IORING_OP_EPOLL_CTL` follows Linux `io_uring/epoll.c`:
        // `sqe.len` is `EPOLL_CTL_*` op and `sqe.off` is target fd (test target fd > 3
        // and fd == 2 so a len/off reversal is caught immediately).
        let epoll_add_fd7 = IoUringSqe {
            opcode: IORING_OP_EPOLL_CTL,
            fd: 5,
            len: 1, // EPOLL_CTL_ADD
            off: 7, // target fd > 3
            addr: 0x1000,
            ..IoUringSqe::default()
        };
        assert_eq!(
            decode_io_uring_epoll_ctl_sqe(&epoll_add_fd7, false),
            Ok((5, 1, 7, 0x1000 as *const u8))
        );
        let epoll_add_fd2 = IoUringSqe {
            opcode: IORING_OP_EPOLL_CTL,
            fd: 5,
            len: 1, // EPOLL_CTL_ADD (must NOT become EPOLL_CTL_DEL on fd 1)
            off: 2,
            addr: 0x2000,
            ..IoUringSqe::default()
        };
        assert_eq!(
            decode_io_uring_epoll_ctl_sqe(&epoll_add_fd2, false),
            Ok((5, 1, 2, 0x2000 as *const u8))
        );
        let epoll_bad_hi = IoUringSqe {
            opcode: IORING_OP_EPOLL_CTL,
            fd: 5,
            len: 1,
            off: (1u64 << 32) | 7,
            addr: 0x1000,
            ..IoUringSqe::default()
        };
        assert_eq!(
            decode_io_uring_epoll_ctl_sqe(&epoll_bad_hi, false),
            Ok((5, 1, -1, 0x1000 as *const u8))
        );
        let epoll_neg_fd = IoUringSqe {
            opcode: IORING_OP_EPOLL_CTL,
            fd: 5,
            len: 2, // EPOLL_CTL_DEL
            off: u64::MAX,
            ..IoUringSqe::default()
        };
        assert_eq!(
            decode_io_uring_epoll_ctl_sqe(&epoll_neg_fd, false),
            Ok((5, 2, -1, core::ptr::null()))
        );

        // Reserved-field & IOSQE_FIXED_FILE validation on the new syscall-backed opcodes.
        let dummy = make_test_io_uring_state(98_099, 4, 4);
        for op in [
            IORING_OP_EPOLL_CTL,
            IORING_OP_FSETXATTR,
            IORING_OP_SETXATTR,
            IORING_OP_FGETXATTR,
            IORING_OP_GETXATTR,
            IORING_OP_FTRUNCATE,
            IORING_OP_BIND,
            IORING_OP_LISTEN,
        ] {
            let fixed_sqe = IoUringSqe {
                opcode: op,
                flags: IOSQE_FIXED_FILE,
                ..IoUringSqe::default()
            };
            assert_eq!(
                execute_io_uring_sqe(&dummy, &fixed_sqe, None),
                (SyscallError::EINVAL as i32, 0),
                "opcode {} must reject IOSQE_FIXED_FILE with EINVAL",
                op
            );
            let bad_ioprio = IoUringSqe {
                opcode: op,
                ioprio: 1,
                ..IoUringSqe::default()
            };
            assert_eq!(
                execute_io_uring_sqe(&dummy, &bad_ioprio, None),
                (SyscallError::EINVAL as i32, 0),
                "opcode {} must reject nonzero ioprio with EINVAL",
                op
            );
        }
        // `IORING_OP_BIND` rejects addrlen > u32::MAX without truncating.
        let bind_overflow = IoUringSqe {
            opcode: IORING_OP_BIND,
            fd: 0,
            off: (u64::from(u32::MAX)) + 1,
            ..IoUringSqe::default()
        };
        assert_eq!(
            execute_io_uring_sqe(&dummy, &bind_overflow, None),
            (SyscallError::EINVAL as i32, 0)
        );

        // `IORING_MSG_SEND_FD` stores the source slot in `sqe.addr3` per liburing
        // (`io_uring_prep_msg_ring_fd`), so nonzero `addr3` must still reach
        // `EOPNOTSUPP`, whereas `IORING_MSG_DATA` rejects nonzero `addr3` with `EINVAL`.
        let send_fd_slot3 = IoUringSqe {
            opcode: IORING_OP_MSG_RING,
            fd: 3,
            addr: IORING_MSG_SEND_FD,
            addr3: 3,
            ..IoUringSqe::default()
        };
        assert_eq!(
            validate_msg_ring_sqe(&send_fd_slot3, false, false),
            Err(SyscallError::EOPNOTSUPP)
        );
        let msg_data_addr3 = IoUringSqe {
            opcode: IORING_OP_MSG_RING,
            fd: 3,
            addr: IORING_MSG_DATA,
            addr3: 3,
            ..IoUringSqe::default()
        };
        assert_eq!(
            validate_msg_ring_sqe(&msg_data_addr3, false, false),
            Err(SyscallError::EINVAL)
        );
        drop(dummy);

        // Deferred execution (`from_async_ctx = true`) on a non-SQPOLL ring
        // executes the new syscall-backed opcodes against the captured submitter
        // `IoUringOwnerCtx`, while SQPOLL rings continue to return `EOPNOTSUPP`.
        {
            let proc_arc = crate::process::Process::try_new_pcb(
                712,
                0,
                crate::process::ProcessNameSnapshot::from_parts("uring-def", ""),
                120,
            )
            .expect("proc_arc");
            proc_arc.lock().memory_space = 0x4000;
            let sm_state = SecretMemState::try_new().expect("secretmem state");
            let sm_desc = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .expect("prepare sm fd")
                .finalize(SecretMemFile {
                    state: Arc::clone(&sm_state),
                });
            let sm_fd = proc_arc.lock().allocate_fd(sm_desc).expect("alloc sm fd");
            let (mm_ptr, mm_exec_gen) = {
                let proc = proc_arc.lock();
                let ptr = Arc::as_ptr(&proc.mm) as usize;
                let gen = proc.mm.lock().mm_exec_gen;
                (ptr, gen)
            };
            let owner = IoUringOwnerCtx {
                pid: 712,
                proc_weak: Arc::downgrade(&proc_arc),
                mm_ptr,
                root_phys: 0x4000,
                mm_exec_gen,
                user_ns: crate::user_namespace::ROOT_USER_NAMESPACE.clone(),
            };

            let normal_ring = make_test_io_uring_state(98_301, 4, 4);
            // Create a non-SQPOLL copy of the ring state (`sqpoll_enabled = false`).
            let normal_ring_state = Arc::try_new(IoUringState {
                id: 98_302,
                sq_entries: 4,
                cq_entries: 4,
                sq_array_off: normal_ring.sq_array_off,
                sqpoll_enabled: false,
                sq_thread_idle_ms: 0,
                ring_pages: Arc::clone(&normal_ring.ring_pages),
                sqe_pages: Arc::clone(&normal_ring.sqe_pages),
                disabled: AtomicBool::new(false),
                submit_lock: spin::Mutex::new(()),
                inflight_sqes: AtomicU32::new(0),
                registered_files: spin::Mutex::new(mm::AdmittedVec::new(
                    mm::HeapClass::CoreProcess,
                )),
                registered_buffers: spin::Mutex::new(mm::AdmittedVec::new(
                    mm::HeapClass::CoreProcess,
                )),
                registered_eventfd: spin::Mutex::new(None),
                eventfd_async: AtomicBool::new(false),
                provided_buffers: spin::Mutex::new(IoUringProvidedBufTable::new()),
                iowq_max_workers: spin::Mutex::new([4, 4]),
                owner: None,
                closing: AtomicBool::new(false),
                poll_recheck_queued: AtomicBool::new(false),
                msg_drain_pending: AtomicBool::new(false),
                cq_posted_seq: AtomicU64::new(0),
                iowq_inflight: AtomicU32::new(0),
                pending_iowq: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
                async_reqs: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
                pending_deferred_chains: spin::Mutex::new(mm::AdmittedVec::new(
                    mm::HeapClass::CoreProcess,
                )),
                completion_drain_state: AtomicU8::new(DRAIN_IDLE),
                sq_flags_shadow: AtomicU32::new(0),
                sq_flags_lock: spin::Mutex::new(()),
                cq_overflow: spin::Mutex::new(mm::AdmittedDeque::new(mm::HeapClass::CoreProcess)),
                sqpoll_quota_held: false,
                sqpoll_ctrl: None,
                sqpoll_handle: spin::Mutex::new(None),
            })
            .expect("normal ring");
            let trunc_sqe = IoUringSqe {
                opcode: IORING_OP_FTRUNCATE,
                fd: sm_fd,
                off: 8192,
                user_data: 0xd001,
                ..IoUringSqe::default()
            };
            let _ = submit_sqe_batch_inner(
                &normal_ring_state,
                &[trunc_sqe],
                None,
                None,
                true,
                false,
                Some(&owner),
            );
            assert_eq!(pop_test_cqe(&normal_ring_state), Some((0xd001, 0, 0)));
            assert_eq!(sm_state.inner.lock().size, 8192);

            // `IOSQE_BUFFER_SELECT` must be rejected with `EINVAL` on deferred
            // syscall-backed ops before causing any side effect (size stays 8192).
            let trunc_buf_select = IoUringSqe {
                opcode: IORING_OP_FTRUNCATE,
                flags: IOSQE_BUFFER_SELECT,
                fd: sm_fd,
                off: 4096,
                buf_index: 0,
                user_data: 0xd011,
                ..IoUringSqe::default()
            };
            let _ = submit_sqe_batch_inner(
                &normal_ring_state,
                &[trunc_buf_select],
                None,
                None,
                true,
                false,
                Some(&owner),
            );
            assert_eq!(
                pop_test_cqe(&normal_ring_state),
                Some((0xd011, SyscallError::EINVAL as i32, 0))
            );
            assert_eq!(sm_state.inner.lock().size, 8192);

            // Verify `DeferredSubmitMeta` honors `IORING_FEAT_SUBMIT_STABLE` and
            // survives multi-hop `build_deferred_chain` + `restore_deferred_chain_snapshots`:
            // (a) Deferred `EPOLL_CTL_ADD` on `target_fd = 7` with `sqe.addr = 0`
            //     succeeds using the snapshotted `epoll_event`.
            // (b) Deferred `BIND` (abstract `AF_UNIX`) + `LISTEN` with unmapped
            //     `sqe.addr = 0x1000` succeeds using the snapshotted `sockaddr_un`.
            let ep = crate::epoll::create_epoll_instance().expect("create epoll");
            let (ep_cap_id, unix_sock, unix_cap_id) = {
                let (cap_auth, creds) = {
                    let proc = proc_arc.lock();
                    (proc.capability_table_authority(), proc.shared_credentials())
                };
                let auth1 = creds.begin_authorization();
                let ep_cap = {
                    let proc = proc_arc.lock();
                    prepare_cap_allocation_authorized(&proc, &cap_auth, auth1).expect("ep cap")
                };
                let ep_cid = ep_cap.cap_id();
                let ep_grant = ep_cap.install(cap::CapEntry::with_flags(
                    cap::CapObject::Epoll(ep.id),
                    cap::CapRights::READ | cap::CapRights::WRITE,
                    cap::CapFlags::empty(),
                ));
                let _ = ep_grant.audit();

                let ns_id = proc_arc.lock().net_ns.id();
                let usock = crate::unix_socket::create_unix_socket(
                    crate::unix_socket::UnixSockType::Stream,
                    ns_id,
                    lsm::ProcessCtx::new(712, 712, 0, 0, 0, 0),
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: 712,
                        host_uid: Some(0),
                        host_gid: Some(0),
                    },
                )
                .expect("create unix sock");
                let auth2 = creds.begin_authorization();
                let u_cap = {
                    let proc = proc_arc.lock();
                    prepare_cap_allocation_authorized(&proc, &cap_auth, auth2).expect("u cap")
                };
                let u_cid = u_cap.cap_id();
                let u_grant = u_cap.install(cap::CapEntry::with_flags(
                    cap::CapObject::UnixSocket(cap::Socket::new(usock.id, ns_id.raw())),
                    cap::CapRights::READ
                        | cap::CapRights::WRITE
                        | cap::CapRights::BIND
                        | cap::CapRights::LISTEN,
                    cap::CapFlags::empty(),
                ));
                let _ = u_grant.audit();
                (ep_cid, usock, u_cid)
            };
            let ep_desc = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .expect("prep ep fd")
                .finalize(super::abi::EpollFile::new_with_cached(
                    ep_cap_id,
                    ep.id,
                    Some(Arc::clone(&ep)),
                ));
            let ep_fd = proc_arc.lock().allocate_fd(ep_desc).expect("alloc ep fd");
            let unix_desc = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .expect("prep unix fd")
                .finalize(super::abi::UnixSocketFile::new_with_sock(
                    unix_cap_id,
                    &unix_sock,
                ));
            let unix_fd = proc_arc
                .lock()
                .allocate_fd(unix_desc)
                .expect("alloc unix fd");
            // Install a real pollable target at fd 7 (target_fd > 3).
            let target_ring_desc = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                .expect("prep target ring fd")
                .finalize(IoUringFile {
                    state: Arc::clone(&normal_ring_state),
                });
            let target_fd7 = proc_arc
                .lock()
                .allocate_fd_from_with_cloexec(target_ring_desc, 7, false)
                .expect("install target at fd 7");
            assert_eq!(target_fd7, 7);

            let mut sun_bytes = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            // AF_UNIX (1u16 LE) + '\0' + "uring_def_meta"
            let raw_sun: &[u8] = b"\x01\x00\x00uring_def_meta";
            sun_bytes.try_reserve_exact(raw_sun.len()).expect("sun cap");
            for &b in raw_sun {
                sun_bytes.try_push(b).expect("sun byte");
            }
            let epoll_add_sqe = IoUringSqe {
                opcode: IORING_OP_EPOLL_CTL,
                flags: IOSQE_IO_LINK,
                fd: ep_fd,
                len: crate::epoll::EPOLL_CTL_ADD as u32,
                off: 7,
                addr: 0, // user buffer "unmapped" after submission; must use snapshot!
                user_data: 0xd101,
                ..IoUringSqe::default()
            };
            let bind_sqe = IoUringSqe {
                opcode: IORING_OP_BIND,
                flags: IOSQE_IO_LINK,
                fd: unix_fd,
                addr: 0x1000, // user buffer "unmapped" after submission; must use snapshot!
                off: raw_sun.len() as u64,
                user_data: 0xd102,
                ..IoUringSqe::default()
            };
            let listen_sqe = IoUringSqe {
                opcode: IORING_OP_LISTEN,
                fd: unix_fd,
                len: 8,
                user_data: 0xd103,
                ..IoUringSqe::default()
            };
            let stable_batch = [epoll_add_sqe, bind_sqe, listen_sqe];
            let mut stable_meta = [
                Some(DeferredSubmitMeta::EpollEvent(Ok((1, 0xfeed_face)))),
                Some(DeferredSubmitMeta::BindAddr {
                    bytes: sun_bytes,
                    err: None,
                }),
                None,
            ];
            // Round-trip through build_deferred_chain + restore_deferred_chain_snapshots
            // to prove multi-hop deferral preserves every metadata snapshot intact.
            let hop_chain = build_deferred_chain(
                &stable_batch,
                None,
                Some(&mut stable_meta),
                0,
                false,
                Some(&owner),
            )
            .expect("build multi-hop chain");
            assert!(stable_meta[0].is_none() && stable_meta[1].is_none());
            restore_deferred_chain_snapshots(hop_chain, 0, None, Some(&mut stable_meta));
            assert!(stable_meta[0].is_some() && stable_meta[1].is_some());

            let _ = submit_sqe_batch_inner(
                &normal_ring_state,
                &stable_batch,
                None,
                Some(&mut stable_meta),
                true,
                false,
                Some(&owner),
            );
            assert_eq!(pop_test_cqe(&normal_ring_state), Some((0xd101, 0, 0)));
            assert_eq!(pop_test_cqe(&normal_ring_state), Some((0xd102, 0, 0)));
            assert_eq!(pop_test_cqe(&normal_ring_state), Some((0xd103, 0, 0)));

            // Hard-linked `NOP -> EPOLL_CTL_MOD` where `NOP` fails `io-wq` dispatch
            // (rollback restores `deferred_chain`) must still deliver the saved
            // `DeferredSubmitMeta::EpollEvent` snapshot to the hard-linked successor.
            let nop_hardlink = IoUringSqe {
                opcode: IORING_OP_NOP,
                flags: IOSQE_IO_HARDLINK | IOSQE_BUFFER_SELECT,
                user_data: 0xd201,
                ..IoUringSqe::default()
            };
            let epoll_mod_sqe = IoUringSqe {
                opcode: IORING_OP_EPOLL_CTL,
                fd: ep_fd,
                len: crate::epoll::EPOLL_CTL_MOD as u32,
                off: 7,
                addr: 0, // unmapped user ptr -> succeeds only if rollback restored snapshot!
                user_data: 0xd202,
                ..IoUringSqe::default()
            };
            let mut rollback_meta = [
                None,
                Some(DeferredSubmitMeta::EpollEvent(Ok((4, 0xcafe_d00d)))),
            ];
            let _ = submit_sqe_batch_inner(
                &normal_ring_state,
                &[nop_hardlink, epoll_mod_sqe],
                None,
                Some(&mut rollback_meta),
                true,
                false,
                Some(&owner),
            );
            assert_eq!(
                pop_test_cqe(&normal_ring_state),
                Some((0xd201, SyscallError::EINVAL as i32, 0))
            );
            assert_eq!(pop_test_cqe(&normal_ring_state), Some((0xd202, 0, 0)));
            crate::unix_socket::close_unix_socket(unix_sock.id);
            crate::epoll::close_epoll_instance(ep.id);

            // Deferred BIND/LISTEN/EPOLL_CTL on a non-SQPOLL ring run against
            // `owner` (returning ENOTSOCK/EBADF for non-socket/invalid fds, NOT EOPNOTSUPP).
            let bind_non_sock = IoUringSqe {
                opcode: IORING_OP_BIND,
                fd: sm_fd,
                off: 16,
                user_data: 0xd002,
                ..IoUringSqe::default()
            };
            let listen_non_sock = IoUringSqe {
                opcode: IORING_OP_LISTEN,
                fd: sm_fd,
                len: 8,
                user_data: 0xd003,
                ..IoUringSqe::default()
            };
            let epoll_bad_fd = IoUringSqe {
                opcode: IORING_OP_EPOLL_CTL,
                fd: 99,
                len: 1, // EPOLL_CTL_ADD
                off: 7, // target fd > 3
                user_data: 0xd004,
                ..IoUringSqe::default()
            };
            let _ = submit_sqe_batch_inner(
                &normal_ring_state,
                &[bind_non_sock, listen_non_sock, epoll_bad_fd],
                None,
                None,
                true,
                false,
                Some(&owner),
            );
            assert_eq!(
                pop_test_cqe(&normal_ring_state),
                Some((0xd002, SyscallError::ENOTSOCK as i32, 0))
            );
            assert_eq!(
                pop_test_cqe(&normal_ring_state),
                Some((0xd003, SyscallError::ENOTSOCK as i32, 0))
            );
            assert_eq!(
                pop_test_cqe(&normal_ring_state),
                Some((0xd004, SyscallError::EBADF as i32, 0))
            );

            // On an SQPOLL ring (`sqpoll_enabled = true`), all 8 stay EOPNOTSUPP.
            for op in [
                IORING_OP_EPOLL_CTL,
                IORING_OP_FSETXATTR,
                IORING_OP_SETXATTR,
                IORING_OP_FGETXATTR,
                IORING_OP_GETXATTR,
                IORING_OP_FTRUNCATE,
                IORING_OP_BIND,
                IORING_OP_LISTEN,
            ] {
                let sqe = IoUringSqe {
                    opcode: op,
                    fd: sm_fd,
                    off: 4096,
                    user_data: 0xe000 + u64::from(op),
                    ..IoUringSqe::default()
                };
                let _ = submit_sqe_batch_inner(
                    &normal_ring,
                    &[sqe],
                    None,
                    None,
                    true,
                    false,
                    Some(&owner),
                );
                assert_eq!(
                    pop_test_cqe(&normal_ring),
                    Some((0xe000 + u64::from(op), SyscallError::EOPNOTSUPP as i32, 0)),
                    "SQPOLL ring must still reject opcode {} with EOPNOTSUPP",
                    op
                );
            }
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn bpf_btf_registry_uses_weak_refs_and_prunes_dead_entries() {
        mm::publish_heap_budgets();

        // Minimal valid BTF header (24 bytes, magic 0xeb9f, version 1, empty types + "\0" str).
        let mut raw = [0u8; 25];
        raw[0..2].copy_from_slice(&0xeb9fu16.to_le_bytes());
        raw[2] = 1; // version
        raw[4..8].copy_from_slice(&24u32.to_le_bytes()); // hdr_len
        raw[16..20].copy_from_slice(&0u32.to_le_bytes()); // str_off
        raw[20..24].copy_from_slice(&1u32.to_le_bytes()); // str_len = 1 ("\0")
        raw[24] = 0;

        let blob1 = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &raw)
            .expect("btf blob 1");
        let btf1 = register_bpf_btf_blob(blob1).expect("register btf 1");
        let id1 = btf1.id;
        assert!(lookup_bpf_btf_by_id(id1).is_some());

        // N-27: Dropping the last FD/Arc must immediately invalidate registry lookup.
        drop(btf1);
        assert!(
            lookup_bpf_btf_by_id(id1).is_none(),
            "N-27: dead BTF must not be kept alive by BPF_BTF_REGISTRY"
        );

        // Registering another BTF prunes the dead Weak entry from BPF_BTF_REGISTRY.
        let blob2 = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &raw)
            .expect("btf blob 2");
        let btf2 = register_bpf_btf_blob(blob2).expect("register btf 2");
        assert!(
            !BPF_BTF_REGISTRY
                .lock()
                .as_slice()
                .iter()
                .any(|(id, _)| *id == id1),
            "N-27: dead Weak entry must be pruned on subsequent registration"
        );
        drop(btf2);
    }

    #[test]
    fn bpf_hash_map_seeded_siphash_resists_legacy_fnv_collision_flood() {
        mm::publish_heap_budgets();

        // Reproduce the old unseeded FNV-1a + SplitMix64 hash and craft 4096 keys
        // whose legacy hashes all land in a tiny 8-slot cluster of an 8192-bucket table.
        fn legacy_unseeded_hash(key: &[u8]) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in key {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 33;
            h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            h ^= h >> 33;
            h
        }

        const N_KEYS: usize = 4096;
        const BUCKETS: usize = 8192;
        const MASK: usize = BUCKETS - 1;

        let mut flood_keys = alloc::vec::Vec::with_capacity(N_KEYS);
        let mut candidate: u64 = 0;
        while flood_keys.len() < N_KEYS {
            let kb = candidate.to_le_bytes();
            if ((legacy_unseeded_hash(&kb) as usize) & MASK) < 8 {
                flood_keys.push(kb);
            }
            candidate += 1;
        }

        // Verify two independently seeded maps get distinct seeds, break the 4096-key
        // legacy collision cluster, and place >90% of keys into different buckets.
        let mut map1 = BpfMapEntries::new();
        let map2 = BpfMapEntries::new();
        assert_ne!(
            map1.hash_seed, map2.hash_seed,
            "independently created maps must receive distinct SipHash seeds"
        );

        let mut sim_table = alloc::vec![BPF_HASH_EMPTY; BUCKETS];
        let mut total_probes_4096: usize = 0;
        let mut diff_buckets: usize = 0;
        for (i, kb) in flood_keys.iter().enumerate() {
            let ideal1 = (map1.hash_key(kb) as usize) & MASK;
            let ideal2 = (map2.hash_key(kb) as usize) & MASK;
            if ideal1 != ideal2 {
                diff_buckets += 1;
            }
            let mut slot = ideal1;
            let mut probes = 1usize;
            while sim_table[slot] != BPF_HASH_EMPTY {
                slot = (slot + 1) & MASK;
                probes += 1;
                assert!(probes <= BUCKETS);
            }
            sim_table[slot] = i as u32;
            total_probes_4096 += probes;
        }
        // At 50% load factor, ideal random linear probing averages ~1.5 probes
        // (vs >2000 under the old unseeded FNV collision cluster).
        assert!(
            total_probes_4096 < N_KEYS * 4,
            "seeded SipHash average probe length too high: {total_probes_4096}/{N_KEYS}"
        );
        assert!(
            diff_buckets > (N_KEYS * 9) / 10,
            "two seeded maps must place keys in different buckets: {diff_buckets}/{N_KEYS}"
        );

        // Exercise real `BpfMapEntries` insert, lookup, probe-bound, and delete relocation
        // on 256 legacy-colliding keys (keeping CoreProcess heap usage well below budget
        // under parallel hosted tests).
        const LIVE_KEYS: usize = 256;
        const LIVE_BUCKETS: usize = 512;
        const LIVE_MASK: usize = LIVE_BUCKETS - 1;
        map1.hash_index
            .try_reserve(LIVE_BUCKETS)
            .expect("hash_index");
        for _ in 0..LIVE_BUCKETS {
            map1.hash_index.try_push(BPF_HASH_EMPTY).unwrap();
        }
        map1.items.try_reserve(LIVE_KEYS).expect("items");
        for (i, kb) in flood_keys.iter().take(LIVE_KEYS).enumerate() {
            let val_bytes = (i as u64).to_le_bytes();
            let k1 = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, kb).unwrap();
            let v1 = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &val_bytes)
                .unwrap();
            map1.items.try_push(BpfMapEntry::new(k1, v1)).unwrap();
            map1.hash_insert_pos(i);
        }

        let mut live_probes = 0usize;
        for (i, kb) in flood_keys.iter().take(LIVE_KEYS).enumerate() {
            assert_eq!(map1.find_hash_pos(kb), Some(i));
            let mut slot = (map1.hash_key(kb) as usize) & LIVE_MASK;
            let mut probes = 1usize;
            while map1.hash_index.as_slice()[slot] != i as u32 {
                slot = (slot + 1) & LIVE_MASK;
                probes += 1;
                assert!(probes <= LIVE_BUCKETS);
            }
            live_probes += probes;
        }
        assert!(
            live_probes < LIVE_KEYS * 4,
            "live BpfMapEntries probe length too high: {live_probes}/{LIVE_KEYS}"
        );

        // Verify delete + relocation preserves lookup integrity for all remaining keys.
        let del_hash = map1.hash_key(&flood_keys[0]);
        map1.hash_remove_pos(del_hash, 0);
        assert_eq!(map1.find_hash_pos(&flood_keys[0]), None);
        for (i, kb) in flood_keys.iter().take(LIVE_KEYS).enumerate().skip(1) {
            assert_eq!(map1.find_hash_pos(kb), Some(i));
        }
    }
}
