//! Remaining 14 Linux P2 syscalls (alongside `mseal(462)` in `memory.rs`,
//! completing 100% P0 + 100% P1 + 100% P2 -> 322/386):
//! - `io_uring` (3): `io_uring_setup(425)`, `io_uring_enter(426)`, `io_uring_register(427)`
//! - `landlock` (3): `landlock_create_ruleset(444)`, `landlock_add_rule(445)`,
//!   `landlock_restrict_self(446)`
//! - `lsm` (3): `lsm_get_self_attr(459)`, `lsm_set_self_attr(460)`, `lsm_list_modules(461)`
//! - Security / MM / Tracing (5): `memfd_secret(447)`, `map_shadow_stack(453)`,
//!   `userfaultfd(323)`, `perf_event_open(298)`, `bpf(321)`

use super::*;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

const CAP_SYS_PTRACE: u32 = 19;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_PERFMON: u32 = 38;
const CAP_BPF: u32 = 39;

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

const IORING_SETUP_CQSIZE: u32 = 1 << 3;
const IORING_SETUP_CLAMP: u32 = 1 << 4;
const IORING_SETUP_R_DISABLED: u32 = 1 << 6;
const IORING_SETUP_SUBMIT_ALL: u32 = 1 << 7;
const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
const IORING_SETUP_SUPPORTED_FLAGS: u32 = IORING_SETUP_CQSIZE
    | IORING_SETUP_CLAMP
    | IORING_SETUP_R_DISABLED
    | IORING_SETUP_SUBMIT_ALL
    | IORING_SETUP_COOP_TASKRUN
    | IORING_SETUP_SINGLE_ISSUER
    | IORING_SETUP_DEFER_TASKRUN;

const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_FEAT_NODROP: u32 = 1 << 1;
const IORING_FEAT_SUBMIT_STABLE: u32 = 1 << 2;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_EXT_ARG: u32 = 1 << 3;

const IORING_OP_NOP: u8 = 0;
const IORING_OP_READV: u8 = 1;
const IORING_OP_WRITEV: u8 = 2;
const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_OPENAT: u8 = 18;
const IORING_OP_CLOSE: u8 = 19;
const IORING_OP_STATX: u8 = 21;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;
const IORING_OP_LAST_KNOWN: usize = 24;

const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_UNREGISTER_FILES: u32 = 3;
const IORING_REGISTER_EVENTFD: u32 = 4;
const IORING_UNREGISTER_EVENTFD: u32 = 5;
const IORING_REGISTER_PROBE: u32 = 8;
const IORING_REGISTER_ENABLE_RINGS: u32 = 12;

const IO_URING_OP_SUPPORTED: u16 = 1;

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

pub struct IoUringState {
    pub id: u64,
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub sq_array_off: usize,
    pub ring_pages: Arc<crate::fork::SharedAnonPages>,
    pub sqe_pages: Arc<crate::fork::SharedAnonPages>,
    pub disabled: AtomicBool,
    pub submit_lock: spin::Mutex<()>,
    pub registered_files: spin::Mutex<mm::AdmittedVec<i32>>,
    pub registered_buffers: spin::Mutex<mm::AdmittedVec<(usize, usize)>>,
    pub registered_eventfd: spin::Mutex<Option<i32>>,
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
    let clamp = (params.flags & IORING_SETUP_CLAMP) != 0;
    if entries == 0 || (!clamp && entries > 4096) {
        return Err(SyscallError::EINVAL);
    }
    let sq_entries = round_up_pow2_clamped(entries, 4096)?;
    let cq_entries = if (params.flags & IORING_SETUP_CQSIZE) != 0 {
        if params.cq_entries < sq_entries || (!clamp && params.cq_entries > 8192) {
            return Err(SyscallError::EINVAL);
        }
        round_up_pow2_clamped(params.cq_entries, 8192)?
    } else {
        (sq_entries.saturating_mul(2)).min(8192)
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
    let cgroup_id =
        crate::process::with_process_ref(pid, |p| p.lock().cgroup_id).ok_or(SyscallError::ESRCH)?;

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
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_FLAGS, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_SQ_DROPPED, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_HEAD, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_TAIL, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_MASK, cq_mask);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_ENTRIES, cq_entries);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_OVERFLOW, 0);
    let _ = ring_pages.store_u32_release(RING_OFF_CQ_FLAGS, 0);

    params.sq_entries = sq_entries;
    params.cq_entries = cq_entries;
    params.features = IORING_FEAT_SINGLE_MMAP | IORING_FEAT_SUBMIT_STABLE;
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

    copy_struct_out(params_ptr, &params)?;

    let state = Arc::try_new(IoUringState {
        id: next_security_obj_id()?,
        sq_entries,
        cq_entries,
        sq_array_off,
        ring_pages,
        sqe_pages,
        disabled: AtomicBool::new((params.flags & IORING_SETUP_R_DISABLED) != 0),
        submit_lock: spin::Mutex::new(()),
        registered_files: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        registered_buffers: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
        registered_eventfd: spin::Mutex::new(None),
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    install_anon_security_fd(IoUringFile { state }, true)
}

fn execute_io_uring_sqe(sqe: &IoUringSqe) -> i32 {
    // Reject unsupported per-SQE flags (including IOSQE_FIXED_FILE = 1 << 0) so
    // a registered-file SQE never silently targets an unrelated process FD.
    if sqe.flags != 0 {
        return SyscallError::EOPNOTSUPP as i32;
    }
    let res: SyscallResult = match sqe.opcode {
        IORING_OP_NOP => Ok(0),
        IORING_OP_READ => {
            if sqe.off == u64::MAX {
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
            if sqe.off == u64::MAX {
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
        IORING_OP_READV => {
            if sqe.off == u64::MAX {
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
            if sqe.off == u64::MAX {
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
            if (sqe.op_flags & 1) != 0 {
                sys_fdatasync(sqe.fd, None)
            } else {
                sys_fsync(sqe.fd, None)
            }
        }
        IORING_OP_OPENAT => sys_openat(
            sqe.fd,
            sqe.addr as *const u8,
            sqe.op_flags as i32,
            sqe.len,
            None,
        ),
        IORING_OP_CLOSE => sys_close(sqe.fd, None),
        IORING_OP_STATX => sys_statx(
            sqe.fd,
            sqe.addr as *const u8,
            sqe.op_flags as i32,
            sqe.len,
            sqe.off as *mut u8,
        ),
        _ => Err(SyscallError::EOPNOTSUPP),
    };
    match res {
        Ok(v) => v as i32,
        // SyscallError discriminants are already negative Linux errnos (e.g. EBADF = -9).
        Err(e) => e as i32,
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
    const VALID_ENTER_FLAGS: u32 = IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG;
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

    let mut submitted = 0usize;
    let sq_mask = state.sq_entries - 1;
    let cq_mask = state.cq_entries - 1;

    for _ in 0..to_submit {
        // Snapshot the full 64-byte SQE BEFORE advancing `sq_head` so a producer
        // cannot overwrite the slot before the kernel finishes reading it.
        let sqe_opt = {
            let _guard = state.submit_lock.lock();
            let sq_head = state
                .ring_pages
                .load_u32_acquire(RING_OFF_SQ_HEAD)
                .ok_or(SyscallError::EFAULT)?;
            let sq_tail = state
                .ring_pages
                .load_u32_acquire(RING_OFF_SQ_TAIL)
                .ok_or(SyscallError::EFAULT)?;
            if sq_head == sq_tail {
                None
            } else {
                let slot = (sq_head & sq_mask) as usize;
                let mut idx_bytes = [0u8; 4];
                state
                    .ring_pages
                    .read_bytes(state.sq_array_off + slot * 4, &mut idx_bytes)
                    .map_err(|_| SyscallError::EFAULT)?;
                let sqe_idx = u32::from_ne_bytes(idx_bytes);
                if sqe_idx >= state.sq_entries {
                    let _ = state
                        .ring_pages
                        .store_u32_release(RING_OFF_SQ_HEAD, sq_head.wrapping_add(1));
                    let dropped = state
                        .ring_pages
                        .load_u32_acquire(RING_OFF_SQ_DROPPED)
                        .unwrap_or(0);
                    let _ = state
                        .ring_pages
                        .store_u32_release(RING_OFF_SQ_DROPPED, dropped.wrapping_add(1));
                    continue;
                }
                let mut sqe_raw = [0u8; 64];
                state
                    .sqe_pages
                    .read_bytes((sqe_idx as usize) * 64, &mut sqe_raw)
                    .map_err(|_| SyscallError::EFAULT)?;
                let _ = state
                    .ring_pages
                    .store_u32_release(RING_OFF_SQ_HEAD, sq_head.wrapping_add(1));
                let sqe = IoUringSqe {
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
                    op_flags: u32::from_ne_bytes([
                        sqe_raw[28],
                        sqe_raw[29],
                        sqe_raw[30],
                        sqe_raw[31],
                    ]),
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
                    splice_fd_in: i32::from_ne_bytes([
                        sqe_raw[44],
                        sqe_raw[45],
                        sqe_raw[46],
                        sqe_raw[47],
                    ]),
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
                };
                Some(sqe)
            }
        };

        let Some(sqe) = sqe_opt else {
            break;
        };
        let res = execute_io_uring_sqe(&sqe);
        submitted += 1;

        let _guard = state.submit_lock.lock();
        let cq_head = state
            .ring_pages
            .load_u32_acquire(RING_OFF_CQ_HEAD)
            .unwrap_or(0);
        let cq_tail = state
            .ring_pages
            .load_u32_acquire(RING_OFF_CQ_TAIL)
            .unwrap_or(0);
        if cq_tail.wrapping_sub(cq_head) >= state.cq_entries {
            let ov = state
                .ring_pages
                .load_u32_acquire(RING_OFF_CQ_OVERFLOW)
                .unwrap_or(0);
            let _ = state
                .ring_pages
                .store_u32_release(RING_OFF_CQ_OVERFLOW, ov.wrapping_add(1));
        } else {
            let cqe_slot = (cq_tail & cq_mask) as usize;
            let mut cqe_raw = [0u8; 16];
            cqe_raw[0..8].copy_from_slice(&sqe.user_data.to_ne_bytes());
            cqe_raw[8..12].copy_from_slice(&res.to_ne_bytes());
            cqe_raw[12..16].copy_from_slice(&0u32.to_ne_bytes());
            let _ = state
                .ring_pages
                .write_bytes(RING_OFF_CQES + cqe_slot * 16, &cqe_raw);
            let _ = state
                .ring_pages
                .store_u32_release(RING_OFF_CQ_TAIL, cq_tail.wrapping_add(1));
        }
    }

    // Honor `min_complete` when `IORING_ENTER_GETEVENTS` is requested.
    if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete > 0 {
        let target = min_complete.min(state.cq_entries);
        loop {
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
            if let Some(dl) = deadline_ns {
                if crate::time::monotonic_ns() >= dl {
                    return if submitted > 0 {
                        Ok(submitted)
                    } else {
                        Err(SyscallError::ETIMEDOUT)
                    };
                }
            }
            crate::scheduler_hook::force_reschedule();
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
    let valid = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd_i32) else {
                return Err(SyscallError::EBADF);
            };
            if fd_obj.as_any().downcast_ref::<IoUringFile>().is_none() {
                return Err(SyscallError::EOPNOTSUPP);
            }
            Ok(())
        })
    };
    if let Err(e) = valid {
        return Some(Err(e));
    }
    let ops_len = (nr_args as usize).min(IORING_OP_LAST_KNOWN);
    let total_bytes = 16 + (nr_args as usize) * 8;
    let mut stack = [0u8; 16 + 64 * 8];
    let slice = &mut stack[..total_bytes];
    slice[0] = (IORING_OP_LAST_KNOWN - 1) as u8;
    slice[1] = ops_len as u8;
    for op in 0..ops_len {
        let off = 16 + op * 8;
        slice[off] = op as u8;
        let supported = matches!(
            op as u8,
            IORING_OP_NOP
                | IORING_OP_READV
                | IORING_OP_WRITEV
                | IORING_OP_FSYNC
                | IORING_OP_OPENAT
                | IORING_OP_CLOSE
                | IORING_OP_STATX
                | IORING_OP_READ
                | IORING_OP_WRITE
        );
        let flags: u16 = if supported { IO_URING_OP_SUPPORTED } else { 0 };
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
                let supported = matches!(
                    op as u8,
                    IORING_OP_NOP
                        | IORING_OP_READV
                        | IORING_OP_WRITEV
                        | IORING_OP_FSYNC
                        | IORING_OP_OPENAT
                        | IORING_OP_CLOSE
                        | IORING_OP_STATX
                        | IORING_OP_READ
                        | IORING_OP_WRITE
                );
                let flags: u16 = if supported { IO_URING_OP_SUPPORTED } else { 0 };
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
        IORING_REGISTER_FILES
        | IORING_UNREGISTER_FILES
        | IORING_REGISTER_BUFFERS
        | IORING_UNREGISTER_BUFFERS
        | IORING_REGISTER_EVENTFD
        | IORING_UNREGISTER_EVENTFD => Err(SyscallError::EOPNOTSUPP),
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
const LANDLOCK_ACCESS_FS_SUPPORTED: u64 = (1u64 << 15) - 1;
const LANDLOCK_ACCESS_NET_SUPPORTED: u64 = 0x3;
const LANDLOCK_MAX_RULES_PER_SET: usize = 256;
const LANDLOCK_MAX_LAYERS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct LandlockRulesetAttr {
    pub handled_access_fs: u64,
    pub handled_access_net: u64,
    pub scoped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandlockPathRule {
    pub dev: u64,
    pub ino: u64,
    pub allowed_access: u64,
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

/// Process-attached immutable Landlock domain (stack of up to 16 layers, inherited on fork/clone/exec).
#[derive(Debug)]
pub struct LandlockDomain {
    pub parent: Option<Arc<LandlockDomain>>,
    pub depth: u8,
    pub layer: LandlockLayer,
}

impl LandlockDomain {
    /// Check whether TCP `port` access (`1 = BIND_TCP`, `2 = CONNECT_TCP`) is allowed by all layers.
    pub fn permits_net_port(&self, port: u16, access: u64) -> bool {
        let mut cur = Some(self);
        while let Some(dom) = cur {
            if (dom.layer.handled_access_net & access) != 0 {
                let allowed = dom
                    .layer
                    .net_rules
                    .as_slice()
                    .iter()
                    .any(|r| r.port == port && (r.allowed_access & access) == access);
                if !allowed {
                    return false;
                }
            }
            cur = dom.parent.as_deref();
        }
        true
    }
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
    if files_ptr == 0
        || cgroup_id != 0
        || attr_ptr.is_null()
        || size < 8
        || size > core::mem::size_of::<LandlockRulesetAttr>()
    {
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
    if handled_access_fs != 0 {
        return Some(Err(SyscallError::EOPNOTSUPP));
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
        handled_access_fs: 0,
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
    // Fail closed on filesystem access rights until VFS hierarchy enforcement is wired;
    // TCP network access rights (`BIND_TCP`, `CONNECT_TCP`) are enforced in `sys_bind`/`sys_connect`.
    if attr.handled_access_fs != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let state = Arc::try_new(spin::Mutex::new(LandlockRulesetState {
        id: next_security_obj_id()?,
        handled_access_fs: 0,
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
            drop(parent_clone);

            let mut rs = state_arc.lock();
            if (allowed_access & !rs.handled_access_fs) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if rs.path_rules.len() >= LANDLOCK_MAX_RULES_PER_SET {
                return Err(SyscallError::E2BIG);
            }
            rs.path_rules
                .try_push(LandlockPathRule {
                    dev: st.dev,
                    ino: st.ino,
                    allowed_access,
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
        for &r in rs.path_rules.as_slice() {
            path_rules.try_push(r).map_err(|_| SyscallError::ENOMEM)?;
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

    let domain = Arc::try_new(LandlockDomain {
        parent: prev_domain,
        depth: next_depth,
        layer,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    crate::process::with_process_ref(pid, |process| {
        let mut proc = process.lock();
        proc.landlock_domain = Some(domain);
    })
    .ok_or(SyscallError::ESRCH)?;
    Ok(0)
}

// ============================================================================
// 3. LSM Introspection (459, 460, 461)
// ============================================================================

const LSM_ID_CAPABILITY: u64 = 100;
const LSM_ID_LANDLOCK: u64 = 110;
const LSM_ATTR_CURRENT: u32 = 100;
const LSM_ATTR_EXEC: u32 = 101;
const LSM_ATTR_FSCREATE: u32 = 102;
const LSM_ATTR_KEYCREATE: u32 = 103;
const LSM_ATTR_PREV: u32 = 104;
const LSM_ATTR_SOCKCREATE: u32 = 105;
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

    let modules: [u64; 2] = [LSM_ID_CAPABILITY, LSM_ID_LANDLOCK];
    let needed = modules.len() * 8;
    if user_bytes < needed {
        copy_to_user(size_ptr as *mut u8, &(needed as u32).to_ne_bytes())?;
        return Err(SyscallError::E2BIG);
    }
    if ids.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&modules[0].to_ne_bytes());
    out[8..16].copy_from_slice(&modules[1].to_ne_bytes());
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
        let req: LsmCtx = copy_struct_in(ctx_ptr as *const u8)?;
        if req.id != LSM_ID_CAPABILITY && req.id != LSM_ID_LANDLOCK {
            return Err(SyscallError::EINVAL);
        }
        return Err(SyscallError::EOPNOTSUPP);
    }

    // Neither `capability` nor `landlock` exposes string security contexts.
    copy_to_user(size_ptr as *mut u8, &0u32.to_ne_bytes())?;
    Ok(0)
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
    if (size as usize) < core::mem::size_of::<LsmCtx>() {
        return Err(SyscallError::EINVAL);
    }
    let _req: LsmCtx = copy_struct_in(ctx_ptr)?;
    Err(SyscallError::EOPNOTSUPP)
}

// ============================================================================
// 4. memfd_secret(447) & map_shadow_stack(453)
// ============================================================================

/// memfd_secret(447) - create a direct-map-unmapped secret memory file descriptor.
///
/// Validates flags and fails closed with `EOPNOTSUPP` until kernel direct-map
/// page unmapping for secretmem backing is implemented (never downgrading to an
/// ordinary RAM-filesystem memfd).
pub(super) fn sys_memfd_secret(flags: u32) -> SyscallResult {
    if (flags & !O_CLOEXEC_U32) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Err(SyscallError::EOPNOTSUPP)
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
// 5. userfaultfd(323)
// ============================================================================

const UFFD_USER_MODE_ONLY: u32 = 1;
const UFFD_API_VERSION: u64 = 0xAA;
const UFFDIO_API: u64 = 0xc018_aa3f;
const UFFDIO_REGISTER: u64 = 0xc020_aa00;
const UFFDIO_UNREGISTER: u64 = 0x8010_aa01;
const UFFDIO_WAKE: u64 = 0x8010_aa02;
const UFFDIO_COPY: u64 = 0xc028_aa03;
const UFFDIO_ZEROPAGE: u64 = 0xc020_aa04;
const UFFDIO_REGISTER_MODE_MISSING: u64 = 1 << 0;
const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UffdioApi {
    pub api: u64,
    pub features: u64,
    pub ioctls: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioApi>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UffdioRange {
    pub start: u64,
    pub len: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioRange>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UffdioRegister {
    pub range: UffdioRange,
    pub mode: u64,
    pub ioctls: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioRegister>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UffdioCopy {
    pub dst: u64,
    pub src: u64,
    pub len: u64,
    pub mode: u64,
    pub copy: i64,
}
const _: () = assert!(core::mem::size_of::<UffdioCopy>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct UffdioZeropage {
    pub range: UffdioRange,
    pub mode: u64,
    pub zeropage: i64,
}
const _: () = assert!(core::mem::size_of::<UffdioZeropage>() == 32);

pub struct UserfaultfdState {
    pub id: u64,
    pub nonblock: AtomicBool,
    pub api_initialized: AtomicBool,
    pub ranges: spin::Mutex<mm::AdmittedVec<(u64, u64, u64)>>,
}

pub struct UserfaultfdFile {
    pub state: Arc<UserfaultfdState>,
}

impl crate::process::FileOps for UserfaultfdFile {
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
        "userfaultfd"
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.state.nonblock.load(Ordering::Acquire) {
            O_NONBLOCK_U32
        } else {
            0
        })
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        self.state
            .nonblock
            .store((flags & O_NONBLOCK_U32) != 0, Ordering::Release);
        Ok(())
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id, 0o100600))
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            let st = &*(ptr as *const UserfaultfdState);
            if buf.len() < 32 {
                return Err(SyscallError::EINVAL);
            }
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            Err(SyscallError::EAGAIN)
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
            drop(Arc::from_raw(ptr as *const UserfaultfdState));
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

/// userfaultfd(323) - create a user-space page fault handling descriptor.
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
    let state = Arc::try_new(UserfaultfdState {
        id: next_security_obj_id()?,
        nonblock: AtomicBool::new((flags & O_NONBLOCK_U32) != 0),
        api_initialized: AtomicBool::new(false),
        ranges: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    install_anon_security_fd(UserfaultfdFile { state }, (flags & O_CLOEXEC_U32) != 0)
}

fn handle_uffd_ioctl(st: &UserfaultfdState, cmd: u64, arg: u64) -> SyscallResult {
    match cmd {
        UFFDIO_API => {
            let mut api: UffdioApi = copy_struct_in(arg as *const u8)?;
            if api.api != UFFD_API_VERSION {
                return Err(SyscallError::EINVAL);
            }
            if st.api_initialized.swap(true, Ordering::AcqRel) {
                return Err(SyscallError::EINVAL);
            }
            api.features = 0;
            // Advertise only UFFDIO_API (bit 0x3f); missing/wp fault delivery is not yet wired.
            api.ioctls = 1u64 << 0x3f;
            copy_struct_out(arg as *mut u8, &api)?;
            Ok(0)
        }
        UFFDIO_REGISTER => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let reg: UffdioRegister = copy_struct_in(arg as *const u8)?;
            if reg.range.len == 0
                || (reg.range.start & 0xfff) != 0
                || (reg.range.len & 0xfff) != 0
                || reg.mode == 0
                || (reg.mode & !(UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP)) != 0
            {
                return Err(SyscallError::EINVAL);
            }
            // Fail closed until page-fault delivery into userfaultfd queues is wired.
            Err(SyscallError::EOPNOTSUPP)
        }
        UFFDIO_UNREGISTER => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let range: UffdioRange = copy_struct_in(arg as *const u8)?;
            if range.len == 0 || (range.start & 0xfff) != 0 || (range.len & 0xfff) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut ranges = st.ranges.lock();
            let mut idx = 0usize;
            while idx < ranges.len() {
                let (s, l, _) = ranges.as_slice()[idx];
                if s == range.start && l == range.len {
                    let _ = ranges.remove(idx);
                } else {
                    idx += 1;
                }
            }
            Ok(0)
        }
        UFFDIO_WAKE => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let range: UffdioRange = copy_struct_in(arg as *const u8)?;
            if range.len == 0 || (range.start & 0xfff) != 0 || (range.len & 0xfff) != 0 {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        UFFDIO_COPY => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let mut cp: UffdioCopy = copy_struct_in(arg as *const u8)?;
            if cp.len == 0 || (cp.dst & 0xfff) != 0 || (cp.len & 0xfff) != 0 || cp.len > 1024 * 1024
            {
                return Err(SyscallError::EINVAL);
            }
            let mut page_buf = [0u8; 4096];
            let mut done = 0usize;
            while done < cp.len as usize {
                let s = (cp.src as usize)
                    .checked_add(done)
                    .ok_or(SyscallError::EFAULT)? as *const u8;
                let d = (cp.dst as usize)
                    .checked_add(done)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_from_user(&mut page_buf, s)?;
                copy_to_user(d, &page_buf)?;
                done += 4096;
            }
            cp.copy = done as i64;
            copy_struct_out(arg as *mut u8, &cp)?;
            Ok(0)
        }
        UFFDIO_ZEROPAGE => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let mut zp: UffdioZeropage = copy_struct_in(arg as *const u8)?;
            if zp.range.len == 0
                || (zp.range.start & 0xfff) != 0
                || (zp.range.len & 0xfff) != 0
                || zp.range.len > 1024 * 1024
            {
                return Err(SyscallError::EINVAL);
            }
            let zeros = [0u8; 4096];
            let mut done = 0usize;
            while done < zp.range.len as usize {
                let d = (zp.range.start as usize)
                    .checked_add(done)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(d, &zeros)?;
                done += 4096;
            }
            zp.zeropage = done as i64;
            copy_struct_out(arg as *mut u8, &zp)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

// ============================================================================
// 6. perf_event_open(298)
// ============================================================================

const PERF_TYPE_SOFTWARE: u32 = 1;
const PERF_COUNT_SW_CPU_CLOCK: u64 = 0;
const PERF_COUNT_SW_TASK_CLOCK: u64 = 1;
const PERF_COUNT_SW_PAGE_FAULTS: u64 = 2;
const PERF_COUNT_SW_CONTEXT_SWITCHES: u64 = 3;
const PERF_COUNT_SW_CPU_MIGRATIONS: u64 = 4;
const PERF_COUNT_SW_PAGE_FAULTS_MIN: u64 = 5;
const PERF_COUNT_SW_PAGE_FAULTS_MAJ: u64 = 6;
const PERF_COUNT_SW_DUMMY: u64 = 9;

const PERF_FLAG_FD_NO_GROUP: u64 = 1 << 0;
const PERF_FLAG_FD_OUTPUT: u64 = 1 << 1;
const PERF_FLAG_PID_CGROUP: u64 = 1 << 2;
const PERF_FLAG_FD_CLOEXEC: u64 = 1 << 3;
const PERF_VALID_FLAGS: u64 =
    PERF_FLAG_FD_NO_GROUP | PERF_FLAG_FD_OUTPUT | PERF_FLAG_PID_CGROUP | PERF_FLAG_FD_CLOEXEC;

const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;
const PERF_FORMAT_ID: u64 = 1 << 2;

const PERF_EVENT_IOC_ENABLE: u64 = 0x2400;
const PERF_EVENT_IOC_DISABLE: u64 = 0x2401;
const PERF_EVENT_IOC_RESET: u64 = 0x2403;
const PERF_EVENT_IOC_ID: u64 = 0x8008_2407;

pub struct PerfEventState {
    pub id: u64,
    pub sw_config: u64,
    pub target_pid: Option<ProcessId>,
    pub read_format: u64,
    pub enabled: AtomicBool,
    pub base_ns: AtomicU64,
    pub accumulated_ns: AtomicU64,
    pub base_task_ns: AtomicU64,
    pub accumulated_task_ns: AtomicU64,
}

impl PerfEventState {
    fn sample_task_clock_ns(&self) -> u64 {
        let Some(tpid) = self.target_pid else {
            return crate::time::monotonic_ns();
        };
        crate::process::with_process_ref(tpid, |p| p.lock().cpu_time.saturating_mul(1_000_000))
            .unwrap_or(0)
    }

    fn current_value(&self) -> (u64, u64) {
        let now = crate::time::monotonic_ns();
        let enabled_ns = if self.enabled.load(Ordering::Acquire) {
            self.accumulated_ns
                .load(Ordering::Acquire)
                .saturating_add(now.saturating_sub(self.base_ns.load(Ordering::Acquire)))
        } else {
            self.accumulated_ns.load(Ordering::Acquire)
        };
        let value = match self.sw_config {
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
            _ => 0,
        };
        (value, enabled_ns)
    }

    fn enable(&self) {
        if !self.enabled.swap(true, Ordering::AcqRel) {
            self.base_ns
                .store(crate::time::monotonic_ns(), Ordering::Release);
            self.base_task_ns
                .store(self.sample_task_clock_ns(), Ordering::Release);
        }
    }

    fn disable(&self) {
        if self.enabled.swap(false, Ordering::AcqRel) {
            let delta =
                crate::time::monotonic_ns().saturating_sub(self.base_ns.load(Ordering::Acquire));
            self.accumulated_ns.fetch_add(delta, Ordering::AcqRel);
            let tdelta = self
                .sample_task_clock_ns()
                .saturating_sub(self.base_task_ns.load(Ordering::Acquire));
            self.accumulated_task_ns.fetch_add(tdelta, Ordering::AcqRel);
        }
    }

    fn reset(&self) {
        self.accumulated_ns.store(0, Ordering::Release);
        self.base_ns
            .store(crate::time::monotonic_ns(), Ordering::Release);
        self.accumulated_task_ns.store(0, Ordering::Release);
        self.base_task_ns
            .store(self.sample_task_clock_ns(), Ordering::Release);
    }
}

pub struct PerfEventFile {
    pub state: Arc<PerfEventState>,
}

impl crate::process::FileOps for PerfEventFile {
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
        "perf_event"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id, 0o100600))
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            let st = &*(ptr as *const PerfEventState);
            let (val, elapsed) = st.current_value();
            let mut words = [0u64; 4];
            let mut n = 1usize;
            words[0] = val;
            if (st.read_format & PERF_FORMAT_TOTAL_TIME_ENABLED) != 0 {
                words[n] = elapsed;
                n += 1;
            }
            if (st.read_format & PERF_FORMAT_TOTAL_TIME_RUNNING) != 0 {
                words[n] = elapsed;
                n += 1;
            }
            if (st.read_format & PERF_FORMAT_ID) != 0 {
                words[n] = st.id;
                n += 1;
            }
            let bytes_len = n * 8;
            if buf.len() < bytes_len {
                return Err(SyscallError::ENOSPC);
            }
            let mut out = [0u8; 32];
            for (i, &w) in words[..n].iter().enumerate() {
                out[i * 8..i * 8 + 8].copy_from_slice(&w.to_ne_bytes());
            }
            commit(&out[..bytes_len])?;
            Ok(bytes_len)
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
    if pid == -1 && cpu == -1 {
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
    let read_format = u64::from_ne_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let bitfield = u64::from_ne_bytes([
        hdr[40], hdr[41], hdr[42], hdr[43], hdr[44], hdr[45], hdr[46], hdr[47],
    ]);
    let disabled = (bitfield & 1) != 0;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if (pid == -1 || (pid > 0 && pid as usize != caller_pid))
        && !current_has_root_cap(CAP_PERFMON)?
        && !current_has_root_cap(CAP_SYS_ADMIN)?
    {
        return Err(SyscallError::EACCES);
    }

    if group_fd >= 0 {
        let valid_group = crate::process::with_process_ref(caller_pid, |process| {
            let proc = process.lock();
            proc.get_fd(group_fd)
                .is_some_and(|f| f.as_any().is::<PerfEventFile>())
        })
        .unwrap_or(false);
        if !valid_group {
            return Err(SyscallError::EBADF);
        }
    }

    if ev_type != PERF_TYPE_SOFTWARE {
        return Err(SyscallError::ENOENT);
    }
    if !matches!(
        config,
        PERF_COUNT_SW_CPU_CLOCK | PERF_COUNT_SW_TASK_CLOCK | PERF_COUNT_SW_DUMMY
    ) {
        return Err(SyscallError::EOPNOTSUPP);
    }

    let target_pid = if pid == 0 {
        Some(caller_pid)
    } else if pid > 0 {
        Some(pid as ProcessId)
    } else {
        None
    };
    let init_task_ns = target_pid
        .and_then(|tpid| {
            crate::process::with_process_ref(tpid, |p| p.lock().cpu_time.saturating_mul(1_000_000))
        })
        .unwrap_or(0);

    let state = Arc::try_new(PerfEventState {
        id: next_security_obj_id()?,
        sw_config: config,
        target_pid,
        read_format,
        enabled: AtomicBool::new(!disabled),
        base_ns: AtomicU64::new(crate::time::monotonic_ns()),
        accumulated_ns: AtomicU64::new(0),
        base_task_ns: AtomicU64::new(init_task_ns),
        accumulated_task_ns: AtomicU64::new(0),
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    install_anon_security_fd(PerfEventFile { state }, (flags & PERF_FLAG_FD_CLOEXEC) != 0)
}

/// Dispatch Wave 9 custom FD ioctls (`userfaultfd` and `perf_event`).
pub(super) fn try_security_fd_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    if fd < 0 {
        return None;
    }
    let pid = current_pid()?;
    enum Kind {
        Uffd(Arc<UserfaultfdState>),
        Perf(Arc<PerfEventState>),
    }
    let kind = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd)?;
        let any = fd_obj.as_any();
        if let Some(u) = any.downcast_ref::<UserfaultfdFile>() {
            return Some(Kind::Uffd(Arc::clone(&u.state)));
        }
        if let Some(p) = any.downcast_ref::<PerfEventFile>() {
            return Some(Kind::Perf(Arc::clone(&p.state)));
        }
        None
    })
    .flatten()?;

    Some(match kind {
        Kind::Uffd(st) => handle_uffd_ioctl(&st, cmd, arg),
        Kind::Perf(st) => match cmd {
            PERF_EVENT_IOC_ENABLE => {
                st.enable();
                Ok(0)
            }
            PERF_EVENT_IOC_DISABLE => {
                st.disable();
                Ok(0)
            }
            PERF_EVENT_IOC_RESET => {
                st.reset();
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
            _ => Err(SyscallError::ENOTTY),
        },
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
const BPF_OBJ_GET_INFO_BY_FD: i32 = 15;

const BPF_MAP_TYPE_HASH: u32 = 1;
const BPF_MAP_TYPE_ARRAY: u32 = 2;
const BPF_MAP_TYPE_RINGBUF: u32 = 27;

const BPF_ANY: u64 = 0;
const BPF_NOEXIST: u64 = 1;
const BPF_EXIST: u64 = 2;

const BPF_MAX_ENTRIES_CAP: u32 = 4096;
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

pub struct BpfMapState {
    pub id: u32,
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
    pub map_flags: u32,
    pub name: [u8; 16],
    pub entries: spin::Mutex<mm::AdmittedVec<(mm::AdmittedVec<u8>, mm::AdmittedVec<u8>)>>,
}

pub struct BpfMapFile {
    pub state: Arc<BpfMapState>,
}

impl crate::process::FileOps for BpfMapFile {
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
        "bpf_map"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(default_anon_stat(self.state.id as u64, 0o100600))
    }
}

pub struct BpfProgState {
    pub id: u32,
    pub prog_type: u32,
    pub insn_cnt: u32,
    pub name: [u8; 16],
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

static NEXT_BPF_ID: AtomicU32 = AtomicU32::new(1);

/// Verify a bounded eBPF instruction stream: valid register numbers (r0..=r10),
/// in-bounds branch targets, no backward jumps (DAG acyclicity), and terminates
/// with `BPF_JMP | BPF_EXIT` (`0x95`).
pub(crate) fn verify_ebpf_program(insns: &[[u8; 8]]) -> Result<(), SyscallError> {
    if insns.is_empty() || insns.len() > BPF_MAX_INSNS as usize {
        return Err(SyscallError::EINVAL);
    }
    let len = insns.len() as i64;
    let mut i = 0usize;
    while i < insns.len() {
        let insn = insns[i];
        let code = insn[0];
        let regs = insn[1];
        let dst_reg = regs & 0x0f;
        let src_reg = (regs >> 4) & 0x0f;
        let off = i16::from_ne_bytes([insn[2], insn[3]]);
        if dst_reg > 10 || src_reg > 10 {
            return Err(SyscallError::EACCES);
        }
        let class = code & 0x07;
        // Reject raw memory loads/stores to unverified arbitrary addresses unless frame-pointer r10.
        if (class == 0x01 || class == 0x02 || class == 0x03)
            && dst_reg != 10
            && src_reg != 10
            && code != 0x18
        {
            return Err(SyscallError::EACCES);
        }
        if class == 0x05 || class == 0x06 {
            let op = code & 0xf0;
            if op == 0x90 {
                // BPF_EXIT
            } else if op == 0x80 {
                // BPF_CALL: reject unknown helper calls
                return Err(SyscallError::EACCES);
            } else {
                // Jump instruction: target must stay strictly forward and inside program.
                let target = (i as i64) + 1 + (off as i64);
                if off < 0 || target < 0 || target >= len {
                    return Err(SyscallError::EACCES);
                }
            }
        }
        if code == 0x18 {
            // LD_IMM64 consumes two 8-byte instruction slots.
            if i + 1 >= insns.len() {
                return Err(SyscallError::EINVAL);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    // Last instruction must be BPF_EXIT (0x95).
    if insns[insns.len() - 1][0] != 0x95 {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

fn get_bpf_map_state(map_fd: i32) -> Result<Arc<BpfMapState>, SyscallError> {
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
        Ok(Arc::clone(&mf.state))
    })
    .ok_or(SyscallError::ESRCH)?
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
            match map_type {
                BPF_MAP_TYPE_HASH => {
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
                BPF_MAP_TYPE_RINGBUF => {
                    if key_size != 0
                        || value_size != 0
                        || max_entries == 0
                        || (max_entries & 0xfff) != 0
                        || !max_entries.is_power_of_two()
                        || max_entries > (1 << 20)
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            }
            let id = next_bpf_id()?;
            let state = Arc::try_new(BpfMapState {
                id,
                map_type,
                key_size,
                value_size,
                max_entries,
                map_flags,
                name,
                entries: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::CoreProcess)),
            })
            .map_err(|_| SyscallError::ENOMEM)?;
            install_anon_security_fd(BpfMapFile { state }, true)
        }
        BPF_MAP_LOOKUP_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let val_ptr = attr.u64_at(16) as *mut u8;
            let st = get_bpf_map_state(map_fd)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            if st.map_type == BPF_MAP_TYPE_ARRAY {
                let idx = u32::from_ne_bytes([
                    key.as_slice()[0],
                    key.as_slice()[1],
                    key.as_slice()[2],
                    key.as_slice()[3],
                ]);
                if idx >= st.max_entries {
                    return Err(SyscallError::ENOENT);
                }
            }
            let found_val = {
                let entries = st.entries.lock();
                match entries
                    .as_slice()
                    .iter()
                    .find(|(k, _)| k.as_slice() == key.as_slice())
                {
                    Some((_, v)) => Some(
                        mm::AdmittedVec::try_copy_from_slice(
                            mm::HeapClass::CoreProcess,
                            v.as_slice(),
                        )
                        .map_err(|_| SyscallError::ENOMEM)?,
                    ),
                    None if st.map_type == BPF_MAP_TYPE_ARRAY => Some(
                        mm::AdmittedVec::try_zeroed(
                            mm::HeapClass::CoreProcess,
                            st.value_size as usize,
                        )
                        .map_err(|_| SyscallError::ENOMEM)?,
                    ),
                    None => None,
                }
            };
            let Some(val) = found_val else {
                return Err(SyscallError::ENOENT);
            };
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
            let st = get_bpf_map_state(map_fd)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut val =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.value_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            copy_from_user(val.as_mut_slice(), val_ptr)?;

            if st.map_type == BPF_MAP_TYPE_ARRAY {
                if flags == BPF_NOEXIST {
                    return Err(SyscallError::EEXIST);
                }
                let idx = u32::from_ne_bytes([
                    key.as_slice()[0],
                    key.as_slice()[1],
                    key.as_slice()[2],
                    key.as_slice()[3],
                ]);
                if idx >= st.max_entries {
                    return Err(SyscallError::E2BIG);
                }
            }

            let mut entries = st.entries.lock();
            if let Some(pos) = entries
                .as_slice()
                .iter()
                .position(|(k, _)| k.as_slice() == key.as_slice())
            {
                if flags == BPF_NOEXIST {
                    return Err(SyscallError::EEXIST);
                }
                entries.as_mut_slice()[pos].1 = val;
                return Ok(0);
            }
            if flags == BPF_EXIST && st.map_type != BPF_MAP_TYPE_ARRAY {
                return Err(SyscallError::ENOENT);
            }
            if entries.len() >= st.max_entries as usize {
                return Err(SyscallError::E2BIG);
            }
            entries
                .try_push((key, val))
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(0)
        }
        BPF_MAP_DELETE_ELEM => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let st = get_bpf_map_state(map_fd)?;
            if st.map_type != BPF_MAP_TYPE_HASH {
                return Err(SyscallError::EINVAL);
            }
            let mut key =
                mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, st.key_size as usize)
                    .map_err(|_| SyscallError::ENOMEM)?;
            copy_from_user(key.as_mut_slice(), key_ptr)?;
            let mut entries = st.entries.lock();
            let Some(pos) = entries
                .as_slice()
                .iter()
                .position(|(k, _)| k.as_slice() == key.as_slice())
            else {
                return Err(SyscallError::ENOENT);
            };
            let _ = entries.remove(pos);
            Ok(0)
        }
        BPF_MAP_GET_NEXT_KEY => {
            let map_fd = attr.u32_at(0) as i32;
            let key_ptr = attr.u64_at(8) as *const u8;
            let next_key_ptr = attr.u64_at(16) as *mut u8;
            let st = get_bpf_map_state(map_fd)?;
            if st.map_type == BPF_MAP_TYPE_RINGBUF {
                return Err(SyscallError::EINVAL);
            }
            if st.map_type == BPF_MAP_TYPE_ARRAY {
                let next_idx = if key_ptr.is_null() {
                    0u32
                } else {
                    let mut raw = [0u8; 4];
                    copy_from_user(&mut raw, key_ptr)?;
                    let cur = u32::from_ne_bytes(raw);
                    if cur + 1 >= st.max_entries {
                        return Err(SyscallError::ENOENT);
                    }
                    cur + 1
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
            let next_k = {
                let entries = st.entries.lock();
                let target_idx = match cur_key {
                    None => 0,
                    Some(ref ck) => match entries
                        .as_slice()
                        .iter()
                        .position(|(k, _)| k.as_slice() == ck.as_slice())
                    {
                        Some(pos) => pos + 1,
                        None => 0,
                    },
                };
                entries
                    .as_slice()
                    .get(target_idx)
                    .map(|(k, _)| {
                        mm::AdmittedVec::try_copy_from_slice(
                            mm::HeapClass::CoreProcess,
                            k.as_slice(),
                        )
                        .map_err(|_| SyscallError::ENOMEM)
                    })
                    .transpose()?
            };
            let Some(nk) = next_k else {
                return Err(SyscallError::ENOENT);
            };
            copy_to_user(next_key_ptr, nk.as_slice())?;
            Ok(0)
        }
        BPF_PROG_LOAD => {
            let prog_type = attr.u32_at(0);
            let insn_cnt = attr.u32_at(4);
            let insns_ptr = attr.u64_at(8) as *const u8;
            let mut name = [0u8; 16];
            name.copy_from_slice(&attr.raw[56..72]);
            if prog_type == 0 || insn_cnt == 0 || insn_cnt > BPF_MAX_INSNS || insns_ptr.is_null() {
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
            verify_ebpf_program(insns.as_slice())?;
            let id = next_bpf_id()?;
            let state = Arc::try_new(BpfProgState {
                id,
                prog_type,
                insn_cnt,
                name,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
            install_anon_security_fd(BpfProgFile { state }, true)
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
                    let out_len_ptr = (attr_ptr as usize)
                        .checked_add(4)
                        .ok_or(SyscallError::EFAULT)?
                        as *mut u8;
                    copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    Ok(0)
                }
                BpfObj::Prog(p) => {
                    let mut info = [0u8; 232];
                    info[0..4].copy_from_slice(&p.prog_type.to_ne_bytes());
                    info[4..8].copy_from_slice(&p.id.to_ne_bytes());
                    info[84..100].copy_from_slice(&p.name);
                    let copy_n = info_len.min(info.len());
                    if copy_n > 0 {
                        copy_to_user(info_ptr, &info[..copy_n])?;
                    }
                    let out_len_ptr = (attr_ptr as usize)
                        .checked_add(4)
                        .ok_or(SyscallError::EFAULT)?
                        as *mut u8;
                    copy_to_user(out_len_ptr, &(copy_n as u32).to_ne_bytes())?;
                    Ok(0)
                }
            }
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}
