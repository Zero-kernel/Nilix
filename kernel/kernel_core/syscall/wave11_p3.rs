//! Wave 11: Final 31 Linux x86-64 P3 syscalls (`355/386 -> 386/386` = 100% parity!):
//! - Linux AIO (6): `io_setup(206)`, `io_destroy(207)`, `io_getevents(208)`,
//!   `io_submit(209)`, `io_cancel(210)`, `io_pgetevents(333)`
//! - LDT / 32-bit TLS (3): `modify_ldt(154)`, `set_thread_area(205)`, `get_thread_area(211)`
//! - Kernel Modules / Kexec / Quota / Probes / Obsolete Linux 2.x (22):
//!   `uselib(134)`, `_sysctl(156)`, `create_module(174)`, `init_module(175)`,
//!   `delete_module(176)`, `get_kernel_syms(177)`, `query_module(178)`, `quotactl(179)`,
//!   `nfsservctl(180)`, `getpmsg(181)`, `putpmsg(182)`, `afs_syscall(183)`,
//!   `tuxcall(184)`, `security(185)`, `lookup_dcookie(212)`, `vserver(236)`,
//!   `kexec_load(246)`, `finit_module(313)`, `kexec_file_load(320)`,
//!   `uretprobe(335)`, `uprobe(336)`, `quotactl_fd(443)`

use super::*;
use core::sync::atomic::{AtomicU64, Ordering};

const CAP_SYS_MODULE_W11: u32 = 16;
const CAP_SYS_ADMIN_W11: u32 = 21;
const CAP_SYS_BOOT_W11: u32 = 22;

fn current_has_root_cap_w11(cap_bit: u32) -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<bool, SyscallError> {
        let proc = process.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        Ok(proc.user_ns.is_root() && creds.has_cap(cap_bit))
    })
    .ok_or(SyscallError::ESRCH)?
}

// ============================================================================
// 1. Linux Asynchronous I/O (`io_setup`, `io_destroy`, `io_submit`,
//    `io_getevents`, `io_pgetevents`, `io_cancel`)
// ============================================================================

pub(super) const AIO_MAX_CONTEXTS_PER_MM: usize = 16;
pub(super) const AIO_MAX_EVENTS_PER_CTX: usize = 4096;
const AIO_MAX_SUBMIT_BATCH: usize = 1024;

const IOCB_CMD_PREAD: u16 = 0;
const IOCB_CMD_PWRITE: u16 = 1;
const IOCB_CMD_FSYNC: u16 = 2;
const IOCB_CMD_FDSYNC: u16 = 3;
const IOCB_CMD_NOOP: u16 = 6;
const IOCB_CMD_PREADV: u16 = 7;
const IOCB_CMD_PWRITEV: u16 = 8;

const IOCB_FLAG_RESFD: u32 = 1 << 0;
const IOCB_FLAG_IOPRIO: u32 = 1 << 1;
const IOCB_FLAG_VALID_MASK: u32 = IOCB_FLAG_RESFD | IOCB_FLAG_IOPRIO;

/// Linux x86-64 `struct iocb` (64 bytes, `<linux/aio_abi.h>`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct IoCb {
    pub aio_data: u64,
    pub aio_key: u32,
    pub aio_rw_flags: i32,
    pub aio_lio_opcode: u16,
    pub aio_reqprio: i16,
    pub aio_fildes: u32,
    pub aio_buf: u64,
    pub aio_nbytes: u64,
    pub aio_offset: i64,
    pub aio_reserved2: u64,
    pub aio_flags: u32,
    pub aio_resfd: u32,
}

/// Linux x86-64 `struct io_event` (32 bytes, `<linux/aio_abi.h>`).
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct IoEvent {
    pub data: u64,
    pub obj: u64,
    pub res: i64,
    pub res2: i64,
}

/// Per-context completion ring stored on `MmState::aio_contexts` (shared across
/// `CLONE_VM` threads, NOT inherited across `fork()`, torn down on `execve()`/exit).
#[derive(Debug)]
pub struct AioContext {
    pub(super) max_events: usize,
    pub(super) destroyed: bool,
    pub(super) events: mm::AdmittedVec<IoEvent>,
}

impl AioContext {
    pub(super) fn try_new(max_events: usize) -> Result<Self, SyscallError> {
        let mut events = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        events
            .try_reserve(max_events.min(64))
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self {
            max_events,
            destroyed: false,
            events,
        })
    }

    pub(super) fn try_push_event(&mut self, ev: IoEvent) -> Result<(), SyscallError> {
        if self.destroyed {
            return Err(SyscallError::EINVAL);
        }
        if self.events.len() >= self.max_events {
            return Err(SyscallError::EAGAIN);
        }
        self.events.try_push(ev).map_err(|_| SyscallError::ENOMEM)
    }

    pub(super) fn drain_up_to(
        &mut self,
        max_nr: usize,
    ) -> Result<mm::AdmittedVec<IoEvent>, SyscallError> {
        let take = self.events.len().min(max_nr);
        let mut out = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        out.try_reserve(take).map_err(|_| SyscallError::ENOMEM)?;
        for i in 0..take {
            out.try_push(self.events.as_slice()[i])
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        for _ in 0..take {
            let _ = self.events.remove(0);
        }
        Ok(out)
    }

    pub(super) fn prepend_events(&mut self, mut restore: mm::AdmittedVec<IoEvent>) {
        if restore.is_empty() {
            return;
        }
        let mut combined = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        if combined
            .try_reserve(restore.len().saturating_add(self.events.len()))
            .is_err()
        {
            return;
        }
        for &ev in restore.as_slice() {
            let _ = combined.try_push(ev);
        }
        for &ev in self.events.as_slice() {
            let _ = combined.try_push(ev);
        }
        restore.clear();
        self.events = combined;
    }
}

static NEXT_AIO_CTX_ID: AtomicU64 = AtomicU64::new(0x1000);

fn next_aio_ctx_id() -> Result<u64, SyscallError> {
    NEXT_AIO_CTX_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(0x1000)
        })
        .map_err(|_| SyscallError::EAGAIN)
}

fn lookup_aio_ctx(ctx_id: u64) -> Result<Arc<spin::Mutex<AioContext>>, SyscallError> {
    if ctx_id == 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let mm = proc.mm.lock();
        mm.aio_contexts
            .as_slice()
            .iter()
            .find(|(id, _)| *id == ctx_id)
            .map(|(_, ctx)| Arc::clone(ctx))
            .ok_or(SyscallError::EINVAL)
    })
    .ok_or(SyscallError::ESRCH)?
}

fn parse_iocb(raw: &[u8; 64]) -> IoCb {
    IoCb {
        aio_data: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
        aio_key: u32::from_ne_bytes(raw[8..12].try_into().unwrap()),
        aio_rw_flags: i32::from_ne_bytes(raw[12..16].try_into().unwrap()),
        aio_lio_opcode: u16::from_ne_bytes(raw[16..18].try_into().unwrap()),
        aio_reqprio: i16::from_ne_bytes(raw[18..20].try_into().unwrap()),
        aio_fildes: u32::from_ne_bytes(raw[20..24].try_into().unwrap()),
        aio_buf: u64::from_ne_bytes(raw[24..32].try_into().unwrap()),
        aio_nbytes: u64::from_ne_bytes(raw[32..40].try_into().unwrap()),
        aio_offset: i64::from_ne_bytes(raw[40..48].try_into().unwrap()),
        aio_reserved2: u64::from_ne_bytes(raw[48..56].try_into().unwrap()),
        aio_flags: u32::from_ne_bytes(raw[56..60].try_into().unwrap()),
        aio_resfd: u32::from_ne_bytes(raw[60..64].try_into().unwrap()),
    }
}

fn serialize_io_event(ev: &IoEvent) -> [u8; 32] {
    let mut raw = [0u8; 32];
    raw[0..8].copy_from_slice(&ev.data.to_ne_bytes());
    raw[8..16].copy_from_slice(&ev.obj.to_ne_bytes());
    raw[16..24].copy_from_slice(&ev.res.to_ne_bytes());
    raw[24..32].copy_from_slice(&ev.res2.to_ne_bytes());
    raw
}

fn resolve_resfd_eventfd(
    resfd: u32,
) -> Result<Arc<crate::event_fd::EventFdInstance>, SyscallError> {
    let fd_i32 = i32::try_from(resfd).map_err(|_| SyscallError::EINVAL)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let desc = proc.get_fd(fd_i32).ok_or(SyscallError::EBADF)?;
        let efd_file = desc
            .as_any()
            .downcast_ref::<EventFdFile>()
            .ok_or(SyscallError::EINVAL)?;
        efd_file.upgrade_cached().ok_or(SyscallError::EINVAL)
    })
    .ok_or(SyscallError::ESRCH)?
}

/// io_setup(206) - create an asynchronous I/O context for the current address space.
pub(super) fn sys_io_setup(nr_events: u32, ctx_idp: *mut u64) -> SyscallResult {
    if nr_events == 0 || (nr_events as usize) > AIO_MAX_EVENTS_PER_CTX {
        return Err(SyscallError::EINVAL);
    }
    if ctx_idp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut init_raw = [0u8; 8];
    copy_from_user(&mut init_raw, ctx_idp as *const u8)?;
    if u64::from_ne_bytes(init_raw) != 0 {
        // Linux io_setup(2): *ctx_idp MUST be initialized to 0 before calling.
        return Err(SyscallError::EINVAL);
    }

    let ctx = Arc::try_new(spin::Mutex::new(AioContext::try_new(nr_events as usize)?))
        .map_err(|_| SyscallError::ENOMEM)?;
    let ctx_id = next_aio_ctx_id()?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let inserted = crate::process::with_process_ref(pid, |process| -> Result<(), SyscallError> {
        let proc = process.lock();
        let mut mm = proc.mm.lock();
        if mm.aio_contexts.len() >= AIO_MAX_CONTEXTS_PER_MM {
            return Err(SyscallError::EAGAIN);
        }
        mm.aio_contexts
            .try_push((ctx_id, ctx))
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(())
    })
    .ok_or(SyscallError::ESRCH)?;
    inserted?;

    if let Err(e) = copy_to_user(ctx_idp as *mut u8, &ctx_id.to_ne_bytes()) {
        // Roll back the registered context on EFAULT.
        let _ = crate::process::with_process_ref(pid, |process| {
            let proc = process.lock();
            let mut mm = proc.mm.lock();
            if let Some(pos) = mm
                .aio_contexts
                .as_slice()
                .iter()
                .position(|(id, _)| *id == ctx_id)
            {
                let _ = mm.aio_contexts.remove(pos);
            }
        });
        return Err(e);
    }
    Ok(0)
}

/// io_destroy(207) - destroy an asynchronous I/O context.
pub(super) fn sys_io_destroy(ctx_id: u64) -> SyscallResult {
    if ctx_id == 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let removed = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let mut mm = proc.mm.lock();
        let pos = mm
            .aio_contexts
            .as_slice()
            .iter()
            .position(|(id, _)| *id == ctx_id)?;
        mm.aio_contexts.remove(pos).map(|(_, ctx)| ctx)
    })
    .ok_or(SyscallError::ESRCH)?
    .ok_or(SyscallError::EINVAL)?;

    removed.lock().destroyed = true;
    Ok(0)
}

/// io_submit(209) - submit asynchronous I/O blocks for execution.
pub(super) fn sys_io_submit(ctx_id: u64, nr: i64, iocbpp: *const usize) -> SyscallResult {
    if nr < 0 {
        return Err(SyscallError::EINVAL);
    }
    let ctx_arc = lookup_aio_ctx(ctx_id)?;
    if nr == 0 {
        return Ok(0);
    }
    if iocbpp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let count = usize::try_from(nr)
        .map_err(|_| SyscallError::EINVAL)?
        .min(AIO_MAX_SUBMIT_BATCH);

    let mut submitted = 0usize;
    for i in 0..count {
        let mut ptr_raw = [0u8; 8];
        let entry_ptr = match (iocbpp as usize).checked_add(i * 8) {
            Some(p) => p as *const u8,
            None => {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EFAULT)
                };
            }
        };
        if let Err(e) = copy_from_user(&mut ptr_raw, entry_ptr) {
            return if submitted > 0 { Ok(submitted) } else { Err(e) };
        }
        let iocb_ptr = usize::from_ne_bytes(ptr_raw);
        if iocb_ptr == 0 {
            return if submitted > 0 {
                Ok(submitted)
            } else {
                Err(SyscallError::EFAULT)
            };
        }
        let mut iocb_raw = [0u8; 64];
        if let Err(e) = copy_from_user(&mut iocb_raw, iocb_ptr as *const u8) {
            return if submitted > 0 { Ok(submitted) } else { Err(e) };
        }
        let iocb = parse_iocb(&iocb_raw);
        if iocb.aio_reserved2 != 0 || (iocb.aio_flags & !IOCB_FLAG_VALID_MASK) != 0 {
            return if submitted > 0 {
                Ok(submitted)
            } else {
                Err(SyscallError::EINVAL)
            };
        }
        if iocb.aio_rw_flags != 0 {
            if let Err(e) = validate_rwf_flags(iocb.aio_rw_flags as u32) {
                return if submitted > 0 { Ok(submitted) } else { Err(e) };
            }
        }
        let resfd_inst = if (iocb.aio_flags & IOCB_FLAG_RESFD) != 0 {
            match resolve_resfd_eventfd(iocb.aio_resfd) {
                Ok(inst) => Some(inst),
                Err(e) => return if submitted > 0 { Ok(submitted) } else { Err(e) },
            }
        } else {
            None
        };

        // Pre-check context liveness and queue room before issuing I/O.
        {
            let ctx = ctx_arc.lock();
            if ctx.destroyed {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EINVAL)
                };
            }
            if ctx.events.len() >= ctx.max_events {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EAGAIN)
                };
            }
        }

        let fd = iocb.aio_fildes as i32;
        if fd < 0 && iocb.aio_lio_opcode != IOCB_CMD_NOOP {
            return if submitted > 0 {
                Ok(submitted)
            } else {
                Err(SyscallError::EBADF)
            };
        }

        let io_res: Result<usize, SyscallError> = match iocb.aio_lio_opcode {
            IOCB_CMD_PREAD => sys_pread64(
                fd,
                iocb.aio_buf as *mut u8,
                iocb.aio_nbytes as usize,
                iocb.aio_offset,
            ),
            IOCB_CMD_PWRITE => sys_pwrite64(
                fd,
                iocb.aio_buf as *const u8,
                iocb.aio_nbytes as usize,
                iocb.aio_offset,
            ),
            IOCB_CMD_FSYNC => sys_fsync(fd, None),
            IOCB_CMD_FDSYNC => sys_fdatasync(fd, None),
            IOCB_CMD_NOOP => Ok(0),
            IOCB_CMD_PREADV => sys_preadv(
                fd,
                iocb.aio_buf as *const Iovec,
                iocb.aio_nbytes as usize,
                iocb.aio_offset as u64,
                0,
            ),
            IOCB_CMD_PWRITEV => sys_pwritev(
                fd,
                iocb.aio_buf as *const Iovec,
                iocb.aio_nbytes as usize,
                iocb.aio_offset as u64,
                0,
            ),
            _ => {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EINVAL)
                };
            }
        };

        // Bad fd / invalid opcode / EFAULT on submission fails synchronously per Linux io_submit(2).
        let completion_res: i64 = match io_res {
            Ok(n) => n as i64,
            Err(SyscallError::EBADF) => {
                return if submitted > 0 {
                    Ok(submitted)
                } else {
                    Err(SyscallError::EBADF)
                };
            }
            Err(e) => e as i32 as i64,
        };

        let ev = IoEvent {
            data: iocb.aio_data,
            obj: iocb_ptr as u64,
            res: completion_res,
            res2: 0,
        };
        if let Err(e) = ctx_arc.lock().try_push_event(ev) {
            return if submitted > 0 { Ok(submitted) } else { Err(e) };
        }
        if let Some(efd) = resfd_inst {
            let _ = efd.try_write_nonblock(&1u64.to_ne_bytes());
        }
        submitted += 1;
    }
    Ok(submitted)
}

/// io_getevents(208) - read asynchronous I/O completion events from a context.
pub(super) fn sys_io_getevents(
    ctx_id: u64,
    min_nr: i64,
    nr: i64,
    events_ptr: *mut u8,
    timeout_ptr: *const u8,
) -> SyscallResult {
    if min_nr < 0 || nr < 0 || min_nr > nr {
        return Err(SyscallError::EINVAL);
    }
    let ctx_arc = lookup_aio_ctx(ctx_id)?;
    let max_nr = usize::try_from(nr).map_err(|_| SyscallError::EINVAL)?;
    let min_want = usize::try_from(min_nr).map_err(|_| SyscallError::EINVAL)?;
    if max_nr > 0 && events_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let deadline_ns: Option<u64> = if timeout_ptr.is_null() {
        None
    } else {
        let mut ts_raw = [0u8; 16];
        copy_from_user(&mut ts_raw, timeout_ptr)?;
        let tv_sec = i64::from_ne_bytes(ts_raw[0..8].try_into().unwrap());
        let tv_nsec = i64::from_ne_bytes(ts_raw[8..16].try_into().unwrap());
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Err(SyscallError::EINVAL);
        }
        let dur_ns = (tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(tv_nsec as u64);
        Some(crate::time::monotonic_ns().saturating_add(dur_ns))
    };

    if max_nr == 0 {
        return Ok(0);
    }

    loop {
        let popped = {
            let mut ctx = ctx_arc.lock();
            if ctx.destroyed {
                return Err(SyscallError::EINVAL);
            }
            let avail = ctx.events.len();
            if avail >= min_want
                || (avail > 0 && deadline_ns.is_some_and(|d| crate::time::monotonic_ns() >= d))
            {
                Some(ctx.drain_up_to(max_nr)?)
            } else if min_want == 0 || deadline_ns.is_some_and(|d| crate::time::monotonic_ns() >= d)
            {
                Some(ctx.drain_up_to(max_nr)?)
            } else {
                None
            }
        };

        if let Some(batch) = popped {
            for (idx, ev) in batch.as_slice().iter().enumerate() {
                let dst = match (events_ptr as usize).checked_add(idx * 32) {
                    Some(p) => p as *mut u8,
                    None => {
                        ctx_arc.lock().prepend_events(batch);
                        return Err(SyscallError::EFAULT);
                    }
                };
                let raw = serialize_io_event(ev);
                if let Err(e) = copy_to_user(dst, &raw) {
                    ctx_arc.lock().prepend_events(batch);
                    return Err(e);
                }
            }
            return Ok(batch.len());
        }

        if has_pending_unblocked_signal() {
            return Err(SyscallError::EINTR);
        }
        crate::force_reschedule();
    }
}

/// io_pgetevents(333) - `io_getevents` with an atomic temporary signal mask.
pub(super) fn sys_io_pgetevents(
    ctx_id: u64,
    min_nr: i64,
    nr: i64,
    events_ptr: *mut u8,
    timeout_ptr: *const u8,
    usig_ptr: *const u8,
) -> SyscallResult {
    let saved_mask: Option<u64> = if usig_ptr.is_null() {
        None
    } else {
        // struct __aio_sigset { const sigset_t *sigmask; size_t sigsetsize; } (16 bytes)
        let mut raw = [0u8; 16];
        copy_from_user(&mut raw, usig_ptr)?;
        let mask_ptr = usize::from_ne_bytes(raw[0..8].try_into().unwrap()) as *const u8;
        let sigsetsize = usize::from_ne_bytes(raw[8..16].try_into().unwrap());
        if mask_ptr.is_null() {
            None
        } else {
            if sigsetsize != 8 {
                return Err(SyscallError::EINVAL);
            }
            let mut mraw = [0u8; 8];
            copy_from_user(&mut mraw, mask_ptr)?;
            let new_mask = u64::from_ne_bytes(mraw) & !((1u64 << 8) | (1u64 << 18));
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let (prev, retarget) = crate::process::with_process_ref(pid, |process| {
                let mut proc = process.lock();
                let old = proc.blocked;
                proc.blocked = new_mask;
                crate::process::bump_syscall_slow_event_seq();
                let rt = proc
                    .recalc_shared_signals(true)
                    .then(|| Arc::clone(&proc.thread_group));
                (old, rt)
            })
            .ok_or(SyscallError::ESRCH)?;
            if let Some(group) = retarget {
                crate::process::retarget_shared_signals(pid, &group);
            }
            Some(prev)
        }
    };

    let res = sys_io_getevents(ctx_id, min_nr, nr, events_ptr, timeout_ptr);

    if let Some(old_mask) = saved_mask {
        if let Some(pid) = current_pid() {
            let retarget = crate::process::with_process_ref(pid, |process| {
                let mut proc = process.lock();
                proc.blocked = old_mask;
                crate::process::bump_syscall_slow_event_seq();
                proc.recalc_shared_signals(true)
                    .then(|| Arc::clone(&proc.thread_group))
            })
            .flatten();
            if let Some(group) = retarget {
                crate::process::retarget_shared_signals(pid, &group);
            }
        }
    }
    res
}

/// io_cancel(210) - attempt to cancel an in-flight AIO operation.
pub(super) fn sys_io_cancel(
    ctx_id: u64,
    iocb_ptr: *const u8,
    result_ptr: *mut u8,
) -> SyscallResult {
    let _ctx = lookup_aio_ctx(ctx_id)?;
    if iocb_ptr.is_null() || result_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut probe = [0u8; 64];
    copy_from_user(&mut probe, iocb_ptr)?;
    // Submitted AIO operations complete synchronously into the completion ring, so
    // no in-flight operation matches cancellation (`EAGAIN` per Linux `io_cancel(2)`).
    Err(SyscallError::EAGAIN)
}

fn has_pending_unblocked_signal() -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    crate::signal::has_deliverable_signal(pid)
}

// ============================================================================
// 2. LDT & Legacy 32-bit TLS Syscalls (`modify_ldt`, `set_thread_area`, `get_thread_area`)
// ============================================================================

/// modify_ldt(154) - get or set a per-process Local Descriptor Table.
pub(super) fn sys_modify_ldt(func: i32, ptr: *mut u8, bytecount: usize) -> SyscallResult {
    match func {
        0 | 2 => {
            // Read current / default LDT: pure 64-bit long mode has an empty LDT (0 bytes).
            if bytecount > 0 && ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        1 | 0x11 => {
            // Write LDT entry: validate `struct user_desc` (16 bytes), fail closed in pure 64-bit mode.
            if bytecount != 16 {
                return Err(SyscallError::EINVAL);
            }
            if ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut desc = [0u8; 16];
            copy_from_user(&mut desc, ptr as *const u8)?;
            Err(SyscallError::EOPNOTSUPP)
        }
        _ => Err(SyscallError::ENOSYS),
    }
}

/// set_thread_area(205) - 32-bit x86 GDT TLS syscall (returns `ENOSYS` on native x86-64 Linux).
pub(super) fn sys_set_thread_area(_u_info: *mut u8) -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

/// get_thread_area(211) - 32-bit x86 GDT TLS syscall (returns `ENOSYS` on native x86-64 Linux).
pub(super) fn sys_get_thread_area(_u_info: *mut u8) -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

// ============================================================================
// 3. Kernel Modules, Kexec, Disk Quotas, Uprobes & Obsolete Linux 2.x Syscalls
// ============================================================================

/// init_module(175) - load a kernel module (monolithic kernel without `.ko` support).
pub(super) fn sys_init_module(
    module_image: *const u8,
    len: usize,
    param_values: *const u8,
) -> SyscallResult {
    if !current_has_root_cap_w11(CAP_SYS_MODULE_W11)? {
        return Err(SyscallError::EPERM);
    }
    if len == 0 {
        return Err(SyscallError::EINVAL);
    }
    if module_image.is_null() || param_values.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let _ = with_user_path_str(param_values, |_| Ok(()))?;
    Err(SyscallError::EOPNOTSUPP)
}

/// finit_module(313) - load a kernel module from file descriptor.
pub(super) fn sys_finit_module(fd: i32, param_values: *const u8, flags: i32) -> SyscallResult {
    const VALID_FLAGS: i32 = 0x1 | 0x2 | 0x4;
    if !current_has_root_cap_w11(CAP_SYS_MODULE_W11)? {
        return Err(SyscallError::EPERM);
    }
    if (flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let fd_exists = crate::process::with_process_ref(pid, |p| p.lock().get_fd(fd).is_some())
        .ok_or(SyscallError::ESRCH)?;
    if !fd_exists {
        return Err(SyscallError::EBADF);
    }
    if param_values.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let _ = with_user_path_str(param_values, |_| Ok(()))?;
    Err(SyscallError::EOPNOTSUPP)
}

/// delete_module(176) - unload a kernel module.
pub(super) fn sys_delete_module(name_user: *const u8, flags: u32) -> SyscallResult {
    const O_NONBLOCK_U32: u32 = 0x800;
    const O_TRUNC_U32: u32 = 0x200;
    if !current_has_root_cap_w11(CAP_SYS_MODULE_W11)? {
        return Err(SyscallError::EPERM);
    }
    let _ = flags & (O_NONBLOCK_U32 | O_TRUNC_U32);
    with_user_path_str(name_user, |name| {
        if name.is_empty() {
            return Err(SyscallError::EINVAL);
        }
        Err(SyscallError::ENOENT)
    })
}

/// kexec_load(246) - load a new kernel for kexec reboot.
pub(super) fn sys_kexec_load(
    _entry: usize,
    nr_segments: usize,
    segments: *const u8,
    _flags: usize,
) -> SyscallResult {
    const KEXEC_SEGMENT_MAX: usize = 16;
    if !current_has_root_cap_w11(CAP_SYS_BOOT_W11)? {
        return Err(SyscallError::EPERM);
    }
    if nr_segments > KEXEC_SEGMENT_MAX {
        return Err(SyscallError::EINVAL);
    }
    if nr_segments > 0 && segments.is_null() {
        return Err(SyscallError::EFAULT);
    }
    Err(SyscallError::EOPNOTSUPP)
}

/// kexec_file_load(320) - load a new kernel image by file descriptor.
pub(super) fn sys_kexec_file_load(
    kernel_fd: i32,
    _initrd_fd: i32,
    cmdline_len: usize,
    cmdline: *const u8,
    flags: usize,
) -> SyscallResult {
    const KEXEC_FILE_VALID: usize = 0x1 | 0x2 | 0x4;
    if !current_has_root_cap_w11(CAP_SYS_BOOT_W11)? {
        return Err(SyscallError::EPERM);
    }
    if (flags & !KEXEC_FILE_VALID) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let fd_exists = crate::process::with_process_ref(pid, |p| p.lock().get_fd(kernel_fd).is_some())
        .ok_or(SyscallError::ESRCH)?;
    if !fd_exists {
        return Err(SyscallError::EBADF);
    }
    if cmdline_len > 0 && cmdline.is_null() {
        return Err(SyscallError::EFAULT);
    }
    Err(SyscallError::EOPNOTSUPP)
}

/// quotactl(179) - manipulate disk quotas (`ENOSYS` when `CONFIG_QUOTA` is disabled).
pub(super) fn sys_quotactl(
    cmd: u32,
    special: *const u8,
    _id: u32,
    _addr: *mut u8,
) -> SyscallResult {
    let subcmd = cmd >> 8;
    const Q_QUOTAON: u32 = 0x800002;
    const Q_QUOTAOFF: u32 = 0x800003;
    const Q_SETINFO: u32 = 0x800006;
    const Q_SETQUOTA: u32 = 0x800008;
    if matches!(subcmd, Q_QUOTAON | Q_QUOTAOFF | Q_SETINFO | Q_SETQUOTA)
        && !current_has_root_cap_w11(CAP_SYS_ADMIN_W11)?
    {
        return Err(SyscallError::EPERM);
    }
    if !special.is_null() {
        let _ = with_user_path_str(special, |_| Ok(()))?;
    }
    Err(SyscallError::ENOSYS)
}

/// quotactl_fd(443) - manipulate disk quotas via filesystem file descriptor.
pub(super) fn sys_quotactl_fd(fd: u32, cmd: u32, _id: u32, _addr: *mut u8) -> SyscallResult {
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let fd_exists = crate::process::with_process_ref(pid, |p| p.lock().get_fd(fd_i32).is_some())
        .ok_or(SyscallError::ESRCH)?;
    if !fd_exists {
        return Err(SyscallError::EBADF);
    }
    let subcmd = cmd >> 8;
    const Q_QUOTAON: u32 = 0x800002;
    const Q_QUOTAOFF: u32 = 0x800003;
    const Q_SETINFO: u32 = 0x800006;
    const Q_SETQUOTA: u32 = 0x800008;
    if matches!(subcmd, Q_QUOTAON | Q_QUOTAOFF | Q_SETINFO | Q_SETQUOTA)
        && !current_has_root_cap_w11(CAP_SYS_ADMIN_W11)?
    {
        return Err(SyscallError::EPERM);
    }
    Err(SyscallError::ENOSYS)
}

/// uretprobe(335) / uprobe(336) - internal kernel uprobe trampoline syscalls (not user-callable).
pub(super) fn sys_uretprobe() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_uprobe() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

// Upstream Linux x86-64 `sys_ni_syscall` (obsolete / removed / unimplemented on Linux x86-64).
pub(super) fn sys_uselib() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_sysctl() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_create_module() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_get_kernel_syms() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_query_module() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_nfsservctl() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_getpmsg() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_putpmsg() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_afs_syscall() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_tuxcall() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_security() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_lookup_dcookie() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

pub(super) fn sys_vserver() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}
