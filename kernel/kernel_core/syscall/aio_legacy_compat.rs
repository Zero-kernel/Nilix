//! Final 31 Linux x86-64 P3 syscalls (`355/386 -> 386/386` = 100% parity!):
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

const CAP_SYS_MODULE: u32 = 16;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_SYS_BOOT: u32 = 22;

fn current_has_root_cap(cap_bit: u32) -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| -> Result<bool, SyscallError> {
        let proc = process.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let ok = proc.user_ns.is_root() && creds.has_cap(cap_bit);
        if ok {
            proc.thread_group.mark_acct_su();
        }
        Ok(ok)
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

struct AioContextInner {
    buf: mm::AdmittedVec<IoEvent>,
    head: usize,
    len: usize,
    inflight: usize,
    // Removed from the FIFO, but the unlocked usercopy may still roll back.
    claimed_out: usize,
    destroyed: bool,
}

/// Per-context completion ring stored on `MmState::aio_contexts` (shared across
/// `CLONE_VM` threads, NOT inherited across `fork()`, torn down on `execve()`/exit).
///
/// Pre-allocates the exact `max_events` ring buffer at `io_setup` time so:
/// - `try_reserve_slot` atomically reserves ring + in-flight capacity before I/O;
/// - completion push and `EFAULT` rollback (`push_front_infallible`) are O(1) and allocation-free;
/// - `io_getevents` blocks on `wait_q` instead of spinning;
/// - `io_destroy` drains all `inflight` submissions via `destroy_wait_q` before returning.
pub struct AioContext {
    inner: spin::Mutex<AioContextInner>,
    wait_q: net::WaitQueue,
    destroy_wait_q: net::WaitQueue,
}

impl core::fmt::Debug for AioContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AioContext").finish_non_exhaustive()
    }
}

impl AioContext {
    pub(super) fn try_new(max_events: usize) -> Result<Self, SyscallError> {
        let mut buf = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        buf.try_reserve(max_events)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..max_events {
            buf.try_push(IoEvent::default())
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        Ok(Self {
            inner: spin::Mutex::new(AioContextInner {
                buf,
                head: 0,
                len: 0,
                inflight: 0,
                claimed_out: 0,
                destroyed: false,
            }),
            wait_q: net::WaitQueue::new(mm::HeapClass::CoreProcess),
            destroy_wait_q: net::WaitQueue::new(mm::HeapClass::CoreProcess),
        })
    }

    /// Reserve an in-flight + completion slot BEFORE dispatching I/O.
    pub(super) fn try_reserve_slot(&self) -> Result<(), SyscallError> {
        let mut g = self.inner.lock();
        if g.destroyed {
            return Err(SyscallError::EINVAL);
        }
        let cap = g.buf.len();
        if g.len + g.inflight + g.claimed_out >= cap {
            return Err(SyscallError::EAGAIN);
        }
        g.inflight += 1;
        Ok(())
    }

    /// Complete a previously reserved slot with an optional event (`None` on synchronous abort).
    pub(super) fn complete_slot(&self, ev: Option<IoEvent>) {
        let (wake_waiters, wake_destroy) = {
            let mut g = self.inner.lock();
            g.inflight -= 1;
            let mut pushed = false;
            if let Some(event) = ev {
                if !g.destroyed {
                    let cap = g.buf.len();
                    debug_assert!(g.len < cap);
                    let tail = (g.head + g.len) % cap;
                    g.buf.as_mut_slice()[tail] = event;
                    g.len += 1;
                    pushed = true;
                }
            }
            (pushed, g.destroyed && g.inflight == 0)
        };
        if wake_waiters {
            // RF20261229-3 FIX: publish the epoch even before a reader registers.
            // The scheduler checks for active waiters after wake_all advances it.
            self.wait_q.wake_all();
        }
        if wake_destroy && self.destroy_wait_q.has_waiters() {
            self.destroy_wait_q.wake_all();
        }
    }

    /// Direct push helper for unit tests (reserves + immediately completes one slot).
    #[cfg(test)]
    pub(super) fn try_push_event(&self, ev: IoEvent) -> Result<(), SyscallError> {
        self.try_reserve_slot()?;
        self.complete_slot(Some(ev));
        Ok(())
    }

    /// Claim a completion until either commit or rollback. The slot stays reserved.
    pub(super) fn pop_front(&self) -> Option<IoEvent> {
        let mut g = self.inner.lock();
        if g.len == 0 {
            return None;
        }
        let cap = g.buf.len();
        let ev = g.buf.as_slice()[g.head];
        g.head = (g.head + 1) % cap;
        g.len -= 1;
        g.claimed_out += 1;
        Some(ev)
    }

    pub(super) fn commit_popped(&self) {
        self.inner.lock().claimed_out -= 1;
    }

    /// Allocation-free, infallible rollback of a popped event back to the front of the ring
    /// when `copy_to_user` faults.
    pub(super) fn push_front_infallible(&self, ev: IoEvent) {
        {
            let mut g = self.inner.lock();
            g.claimed_out -= 1;
            if g.destroyed {
                return;
            }
            let cap = g.buf.len();
            debug_assert!(g.len < cap);
            let new_head = (g.head + cap - 1) % cap;
            g.head = new_head;
            g.buf.as_mut_slice()[new_head] = ev;
            g.len += 1;
        }
        self.wait_q.wake_all();
    }

    pub(super) fn mark_destroyed(&self) {
        {
            let mut g = self.inner.lock();
            g.destroyed = true;
        }
        self.wait_q.close();
        // close() rejects new waits. Publish teardown to readers already arming or parked.
        self.wait_q.wake_all();
    }

    pub(super) fn wait_inflight_drained(&self) {
        loop {
            if self.inner.lock().inflight == 0 {
                return;
            }
            let _ = self.destroy_wait_q.wait_with_timeout(Some(10_000_000));
        }
    }

    pub(super) fn is_destroyed(&self) -> bool {
        self.inner.lock().destroyed
    }
}

struct AioSlotGuard<'a> {
    ctx: &'a AioContext,
    armed: bool,
}

impl<'a> AioSlotGuard<'a> {
    fn new(ctx: &'a AioContext) -> Self {
        Self { ctx, armed: true }
    }

    fn finish(mut self, ev: IoEvent) {
        self.armed = false;
        self.ctx.complete_slot(Some(ev));
    }
}

impl Drop for AioSlotGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.ctx.complete_slot(None);
        }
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

fn lookup_aio_ctx_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ctx_id: u64,
) -> Option<Result<Arc<AioContext>, SyscallError>> {
    if ctx_id == 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mm = proc.mm.lock();
        mm.aio_contexts
            .as_slice()
            .iter()
            .find(|(id, _)| *id == ctx_id)
            .map(|(_, ctx)| Arc::clone(ctx))
            .ok_or(SyscallError::EINVAL)
    })
}

fn lookup_aio_ctx(ctx_id: u64) -> Result<Arc<AioContext>, SyscallError> {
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

// Shared by both submission paths. In particular, -1 must never select
// preadv2/pwritev2's stream (current file position) mode for a positioned IOCB.
fn validate_iocb_header(iocb: &IoCb) -> Result<(), SyscallError> {
    if iocb.aio_key != 0
        || iocb.aio_reserved2 != 0
        || iocb.aio_flags & !IOCB_FLAG_VALID_MASK != 0
        || (iocb.aio_reqprio < 0 && iocb.aio_flags & IOCB_FLAG_IOPRIO == 0)
        || (iocb.aio_offset < 0
            && matches!(
                iocb.aio_lio_opcode,
                IOCB_CMD_PREAD | IOCB_CMD_PWRITE | IOCB_CMD_PREADV | IOCB_CMD_PWRITEV
            ))
    {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

fn resolve_resfd_eventfd(
    resfd: u32,
) -> Result<Arc<crate::event_fd::EventFdInstance>, SyscallError> {
    let fd = resfd as i32;
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let efd_file = desc
            .as_any()
            .downcast_ref::<EventFdFile>()
            .ok_or(SyscallError::EINVAL)?;
        let entry = proc
            .capability_lookup(efd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_file.eventfd_id) {
            return Err(SyscallError::EBADF);
        }
        if !entry.rights.contains(cap::CapRights::WRITE) {
            return Err(SyscallError::EACCES);
        }
        // Transferred descriptors have no cached Arc.
        efd_file
            .upgrade_cached()
            .or_else(|| crate::event_fd::get_eventfd(efd_file.eventfd_id))
            .ok_or(SyscallError::EBADF)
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

    let ctx =
        Arc::try_new(AioContext::try_new(nr_events as usize)?).map_err(|_| SyscallError::ENOMEM)?;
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

/// io_destroy(207) - destroy an asynchronous I/O context after draining in-flight ops.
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

    // Reject new submissions, wake any io_getevents waiters, and wait until all
    // already-admitted I/O operations have finished touching user buffers.
    removed.mark_destroyed();
    removed.wait_inflight_drained();
    Ok(0)
}

/// Fast-leaf `io_submit(209)` for single non-eventfd `PREAD`/`PWRITE`/`NOOP` requests
/// on leaf-safe files (zero `PROCESS_TABLE`, uses `sys_pread64_fast_on_cpu`/`sys_pwrite64_fast_on_cpu`).
#[inline(never)]
pub(super) fn sys_io_submit_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    ctx_id: u64,
    nr: i64,
    iocbpp: *const usize,
) -> Option<SyscallResult> {
    if nr != 1 || iocbpp.is_null() || files_ptr == 0 {
        return None;
    }
    let ctx_arc = match lookup_aio_ctx_on_cpu(cpu, pid, ctx_id)? {
        Ok(c) => c,
        Err(e) => return Some(Err(e)),
    };
    let mut ptr_raw = [0u8; 8];
    if let Err(e) = copy_from_user(&mut ptr_raw, iocbpp as *const u8) {
        return Some(Err(e));
    }
    let iocb_ptr = usize::from_ne_bytes(ptr_raw);
    if iocb_ptr == 0 {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut iocb_raw = [0u8; 64];
    if let Err(e) = copy_from_user(&mut iocb_raw, iocb_ptr as *const u8) {
        return Some(Err(e));
    }
    let iocb = parse_iocb(&iocb_raw);
    if let Err(e) = validate_iocb_header(&iocb) {
        return Some(Err(e));
    }
    if iocb.aio_flags != 0
        || iocb.aio_rw_flags != 0
        || !matches!(
            iocb.aio_lio_opcode,
            IOCB_CMD_PREAD | IOCB_CMD_PWRITE | IOCB_CMD_NOOP
        )
    {
        return None;
    }
    let fd = iocb.aio_fildes as i32;
    if fd < 0 && iocb.aio_lio_opcode != IOCB_CMD_NOOP {
        return Some(Err(SyscallError::EBADF));
    }
    if let Err(e) = ctx_arc.try_reserve_slot() {
        return Some(Err(e));
    }
    let slot_guard = AioSlotGuard::new(&ctx_arc);
    let io_res: Result<usize, SyscallError> = match iocb.aio_lio_opcode {
        IOCB_CMD_PREAD => match sys_pread64_fast_on_cpu(
            cpu,
            pid,
            files_ptr,
            fd,
            iocb.aio_buf as *mut u8,
            iocb.aio_nbytes as usize,
            iocb.aio_offset,
        ) {
            Some(r) => r,
            None => sys_pread64(
                fd,
                iocb.aio_buf as *mut u8,
                iocb.aio_nbytes as usize,
                iocb.aio_offset,
            ),
        },
        IOCB_CMD_PWRITE => match sys_pwrite64_fast_on_cpu(
            cpu,
            pid,
            files_ptr,
            fd,
            iocb.aio_buf as *const u8,
            iocb.aio_nbytes as usize,
            iocb.aio_offset,
        ) {
            Some(r) => r,
            None => sys_pwrite64(
                fd,
                iocb.aio_buf as *const u8,
                iocb.aio_nbytes as usize,
                iocb.aio_offset,
            ),
        },
        IOCB_CMD_NOOP => Ok(0),
        _ => unreachable!(),
    };
    let completion_res: i64 = match io_res {
        Ok(n) => n as i64,
        Err(SyscallError::EBADF) => {
            drop(slot_guard);
            return Some(Err(SyscallError::EBADF));
        }
        Err(e) => e as i32 as i64,
    };
    slot_guard.finish(IoEvent {
        data: iocb.aio_data,
        obj: iocb_ptr as u64,
        res: completion_res,
        res2: 0,
    });
    Some(Ok(1))
}

/// io_submit(209) - submit asynchronous I/O blocks for execution.
#[inline(never)]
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
        if let Err(e) = validate_iocb_header(&iocb) {
            return if submitted > 0 { Ok(submitted) } else { Err(e) };
        }
        // Validate / enforce per-request `aio_rw_flags` before reserving or dispatching.
        let rw_flags = iocb.aio_rw_flags as u32;
        if rw_flags != 0 {
            if let Err(e) = validate_rwf_flags(rw_flags) {
                return if submitted > 0 { Ok(submitted) } else { Err(e) };
            }
            match iocb.aio_lio_opcode {
                IOCB_CMD_PREADV | IOCB_CMD_PWRITEV => {}
                IOCB_CMD_PREAD | IOCB_CMD_PWRITE => {
                    // Scalar pread64/pwrite64 paths do not take RWF_* flags; fail closed.
                    return if submitted > 0 {
                        Ok(submitted)
                    } else {
                        Err(SyscallError::EOPNOTSUPP)
                    };
                }
                _ => {
                    return if submitted > 0 {
                        Ok(submitted)
                    } else {
                        Err(SyscallError::EINVAL)
                    };
                }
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

        let fd = iocb.aio_fildes as i32;
        if fd < 0 && iocb.aio_lio_opcode != IOCB_CMD_NOOP {
            return if submitted > 0 {
                Ok(submitted)
            } else {
                Err(SyscallError::EBADF)
            };
        }
        if !matches!(
            iocb.aio_lio_opcode,
            IOCB_CMD_PREAD
                | IOCB_CMD_PWRITE
                | IOCB_CMD_FSYNC
                | IOCB_CMD_FDSYNC
                | IOCB_CMD_NOOP
                | IOCB_CMD_PREADV
                | IOCB_CMD_PWRITEV
        ) {
            return if submitted > 0 {
                Ok(submitted)
            } else {
                Err(SyscallError::EINVAL)
            };
        }

        // Atomically reserve completion ring slot + in-flight reference BEFORE issuing I/O.
        if let Err(e) = ctx_arc.try_reserve_slot() {
            return if submitted > 0 { Ok(submitted) } else { Err(e) };
        }
        let slot_guard = AioSlotGuard::new(&ctx_arc);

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
            IOCB_CMD_PREADV => sys_preadv2(
                fd,
                iocb.aio_buf as *const Iovec,
                iocb.aio_nbytes as usize,
                iocb.aio_offset as u64,
                0,
                rw_flags,
            ),
            IOCB_CMD_PWRITEV => sys_pwritev2(
                fd,
                iocb.aio_buf as *const Iovec,
                iocb.aio_nbytes as usize,
                iocb.aio_offset as u64,
                0,
                rw_flags,
            ),
            _ => unreachable!(),
        };

        // Bad fd fails submission synchronously (dropping slot_guard releases the reserved slot).
        let completion_res: i64 = match io_res {
            Ok(n) => n as i64,
            Err(SyscallError::EBADF) => {
                drop(slot_guard);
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
        slot_guard.finish(ev);
        if let Some(efd) = resfd_inst {
            let _ = efd.try_write_nonblock(&1u64.to_ne_bytes());
        }
        submitted += 1;
    }
    Ok(submitted)
}

/// Non-blocking fast path for `io_getevents(208)` / `io_pgetevents(333)`.
/// Returning `None` leaves every completion available to the full syscall path.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_io_getevents_nonblock_fast(
    cpu: usize,
    pid: ProcessId,
    ctx_id: u64,
    min_nr: i64,
    nr: i64,
    events_ptr: *mut u8,
    timeout_ptr: *const u8,
) -> Option<SyscallResult> {
    if min_nr < 0 || nr < 0 || min_nr > nr {
        return Some(Err(SyscallError::EINVAL));
    }
    let ctx_arc = match lookup_aio_ctx_on_cpu(cpu, pid, ctx_id)? {
        Ok(c) => c,
        Err(e) => return Some(Err(e)),
    };
    let max_nr = match usize::try_from(nr) {
        Ok(v) => v,
        Err(_) => return Some(Err(SyscallError::EINVAL)),
    };
    let min_want = match usize::try_from(min_nr) {
        Ok(v) => v,
        Err(_) => return Some(Err(SyscallError::EINVAL)),
    };
    if max_nr > 0 && events_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut is_zero_timeout = false;
    if !timeout_ptr.is_null() {
        let mut ts_raw = [0u8; 16];
        if copy_from_user(&mut ts_raw, timeout_ptr).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let tv_sec = i64::from_ne_bytes(ts_raw[0..8].try_into().unwrap());
        let tv_nsec = i64::from_ne_bytes(ts_raw[8..16].try_into().unwrap());
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Some(Err(SyscallError::EINVAL));
        }
        is_zero_timeout = tv_sec == 0 && tv_nsec == 0;
    }
    try_getevents_now(&ctx_arc, min_want, max_nr, is_zero_timeout, |index, ev| {
        copy_io_event_to_user(events_ptr, index, ev)
    })
}

fn copy_io_event_to_user(
    events_ptr: *mut u8,
    index: usize,
    ev: &IoEvent,
) -> Result<(), SyscallError> {
    let dst = (events_ptr as usize)
        .checked_add(index * 32)
        .ok_or(SyscallError::EFAULT)?;
    copy_to_user(dst as *mut u8, &serialize_io_event(ev))
}

fn try_getevents_now(
    ctx: &AioContext,
    min_want: usize,
    max_nr: usize,
    is_zero_timeout: bool,
    mut copy_event: impl FnMut(usize, &IoEvent) -> Result<(), SyscallError>,
) -> Option<SyscallResult> {
    // Other readers can drain the ring between pops, even if its current
    // length meets the minimum. Let the wait loop own all partial progress.
    if min_want > 1 && !is_zero_timeout {
        return None;
    }
    let mut copied = 0usize;
    while copied < max_nr {
        let Some(ev) = ctx.pop_front() else {
            break;
        };
        if let Err(e) = copy_event(copied, &ev) {
            ctx.push_front_infallible(ev);
            return Some(if copied > 0 { Ok(copied) } else { Err(e) });
        }
        ctx.commit_popped();
        copied += 1;
    }
    (copied >= min_want || is_zero_timeout).then_some(Ok(copied))
}

#[cfg(test)]
#[test]
fn aio_getevents_multi_event_wait_defers_before_consuming() {
    let events = [1, 2].map(|data| IoEvent {
        data,
        ..IoEvent::default()
    });
    for ready in 0..=2 {
        let ctx = AioContext::try_new(2).unwrap();
        for &ev in &events[..ready] {
            ctx.try_push_event(ev).unwrap();
        }
        // A positive or absent timeout allows blocking. Fallback must leave
        // both the caller's buffer and the FIFO untouched.
        assert_eq!(
            try_getevents_now(&ctx, 2, 2, false, |_, _| panic!("copied before fallback")),
            None
        );
        let mut output = [IoEvent::default(); 2];
        assert_eq!(
            try_getevents_now(&ctx, 2, 2, true, |index, ev| {
                output[index] = *ev;
                Ok(())
            }),
            Some(Ok(ready))
        );
        assert_eq!(output[..ready], events[..ready]);
        assert_eq!(ctx.pop_front(), None);
    }
}

#[cfg(test)]
#[test]
fn aio_getevents_poll_and_single_event_fast_paths() {
    let ctx = AioContext::try_new(1).unwrap();
    assert_eq!(
        try_getevents_now(&ctx, 0, 1, false, |_, _| Ok(())),
        Some(Ok(0))
    );
    assert_eq!(try_getevents_now(&ctx, 1, 1, false, |_, _| Ok(())), None);
    let ev = IoEvent::default();
    ctx.try_push_event(ev).unwrap();
    assert_eq!(
        try_getevents_now(&ctx, 1, 1, false, |_, _| Err(SyscallError::EFAULT)),
        Some(Err(SyscallError::EFAULT))
    );
    assert_eq!(
        try_getevents_now(&ctx, 1, 1, false, |_, _| Ok(())),
        Some(Ok(1))
    );
    assert_eq!(ctx.pop_front(), None);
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

    wait_for_io_events(
        &ctx_arc,
        min_want,
        max_nr,
        deadline_ns,
        |index, ev| copy_io_event_to_user(events_ptr, index, ev),
        crate::time::monotonic_ns,
        net::WaitQueue::wait_since,
    )
}

// Keep partial progress in one loop across scheduler waits. The clock, wait
// and copy operations can be driven deterministically in hosted tests.
fn wait_for_io_events(
    ctx: &AioContext,
    min_want: usize,
    max_nr: usize,
    deadline_ns: Option<u64>,
    mut copy_event: impl FnMut(usize, &IoEvent) -> Result<(), SyscallError>,
    now_ns: impl Fn() -> u64,
    mut wait: impl FnMut(&net::WaitQueue, u64, Option<u64>) -> net::WaitOutcome,
) -> SyscallResult {
    let mut copied = 0usize;
    let mut final_drain = false;
    loop {
        // Snapshot before checking the ring. wait_since rechecks this same
        // epoch after registration, even for waits without a deadline.
        let epoch = ctx.wait_q.wake_epoch();
        // Incrementally drain available completions so queue slots free up immediately
        // even when `min_nr > max_events` (single-slot producer/consumer progress).
        while copied < max_nr {
            let Some(ev) = ctx.pop_front() else {
                break;
            };
            if let Err(e) = copy_event(copied, &ev) {
                ctx.push_front_infallible(ev);
                return if copied > 0 { Ok(copied) } else { Err(e) };
            }
            ctx.commit_popped();
            copied += 1;
        }

        if copied >= min_want || final_drain {
            return Ok(copied);
        }
        if ctx.is_destroyed() {
            return if copied > 0 {
                Ok(copied)
            } else {
                Err(SyscallError::EINVAL)
            };
        }
        let remaining_ns = if let Some(deadline) = deadline_ns {
            let now = now_ns();
            if now >= deadline {
                // A completion can arrive between the empty pop and the clock
                // read. Make one final bounded drain without waiting again.
                final_drain = true;
                continue;
            }
            Some(deadline.saturating_sub(now))
        } else {
            None
        };

        if let Some(pid) = current_pid() {
            if crate::syscall::should_interrupt_blocking_wait(pid) {
                return if copied > 0 {
                    Ok(copied)
                } else {
                    Err(SyscallError::EINTR)
                };
            }
        }

        match wait(&ctx.wait_q, epoch, remaining_ns) {
            net::WaitOutcome::Woken => continue,
            net::WaitOutcome::TimedOut => {
                // The timer may win a race with an already queued completion.
                final_drain = deadline_ns.is_some_and(|d| now_ns() >= d);
            }
            net::WaitOutcome::Interrupted => {
                return if copied > 0 {
                    Ok(copied)
                } else {
                    Err(SyscallError::EINTR)
                };
            }
            net::WaitOutcome::Closed => {
                return if copied > 0 {
                    Ok(copied)
                } else {
                    Err(SyscallError::EINVAL)
                };
            }
            net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
        }
    }
}

#[cfg(test)]
#[test]
fn aio_getevents_waits_for_second_completion_or_returns_partial_at_deadline() {
    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let [first, second] = [1, 2].map(|data| IoEvent {
        data,
        ..IoEvent::default()
    });
    for (deliver_second, outcome) in [
        (true, net::WaitOutcome::Woken),
        (true, net::WaitOutcome::TimedOut),
        (false, net::WaitOutcome::TimedOut),
    ] {
        // A single slot forces the waiter to drain the first event before
        // the producer can publish the second.
        let ctx = AioContext::try_new(1).unwrap();
        ctx.try_push_event(first).unwrap();
        let now = core::cell::Cell::new(10);
        let mut waits = 0;
        let mut output = [IoEvent::default(); 2];
        let result = try_getevents_now(&ctx, 2, 2, false, |_, _| panic!("early copy"))
            .unwrap_or_else(|| {
                wait_for_io_events(
                    &ctx,
                    2,
                    2,
                    Some(100),
                    |index, ev| {
                        output[index] = *ev;
                        Ok(())
                    },
                    || now.get(),
                    |queue, _, remaining| {
                        assert!(core::ptr::eq(queue, &ctx.wait_q));
                        assert_eq!(remaining, Some(90));
                        waits += 1;
                        assert_eq!(waits, 1);
                        if deliver_second {
                            now.set(99);
                            ctx.try_push_event(second).unwrap();
                        }
                        if outcome == net::WaitOutcome::TimedOut {
                            now.set(100);
                        }
                        outcome
                    },
                )
            });
        assert_eq!(waits, 1);
        if deliver_second {
            assert_eq!(result, Ok(2));
            assert_eq!(output, [first, second]);
        } else {
            assert_eq!(result, Ok(1));
            assert_eq!(output, [first, IoEvent::default()]);
        }
        assert_eq!(ctx.pop_front(), None);
    }
}

#[cfg(test)]
#[test]
fn aio_getevents_observes_completion_before_wait_registration() {
    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let [first, second] = [1, 2].map(|data| IoEvent {
        data,
        ..IoEvent::default()
    });
    for deadline in [Some(100), None] {
        let ctx = AioContext::try_new(1).unwrap();
        ctx.try_push_event(first).unwrap();
        let mut output = [IoEvent::default(); 2];
        let mut waits = 0;
        let result = wait_for_io_events(
            &ctx,
            2,
            2,
            deadline,
            |index, ev| {
                output[index] = *ev;
                Ok(())
            },
            || 10,
            |queue, epoch, remaining| {
                waits += 1;
                assert_eq!(waits, 1);
                assert_eq!(remaining, deadline.map(|d| d - 10));
                assert!(!queue.has_waiters());
                assert_eq!(queue.wake_epoch(), epoch);
                ctx.try_push_event(second).unwrap();
                assert_ne!(queue.wake_epoch(), epoch);
                // A sibling can consume a legacy wake token. The reader's
                // own epoch must still make the real wait return immediately.
                queue.drain_wakeups();
                let outcome = queue.wait_since(epoch, remaining);
                assert_eq!(outcome, net::WaitOutcome::Woken);
                outcome
            },
        );
        assert_eq!(waits, 1);
        assert_eq!(result, Ok(2));
        assert_eq!(output, [first, second]);
        assert_eq!(ctx.pop_front(), None);
    }
}

#[cfg(test)]
#[test]
fn aio_getevents_teardown_publishes_to_arming_readers() {
    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    for ready in [false, true] {
        let ctx = AioContext::try_new(1).unwrap();
        if ready {
            ctx.try_push_event(IoEvent::default()).unwrap();
        }
        let result = wait_for_io_events(
            &ctx,
            2,
            2,
            None,
            |_, _| Ok(()),
            || panic!("no deadline"),
            |queue, epoch, remaining| {
                ctx.mark_destroyed();
                assert_ne!(queue.wake_epoch(), epoch);
                queue.wait_since(epoch, remaining)
            },
        );
        let expected = if ready {
            Ok(1)
        } else {
            Err(SyscallError::EINVAL)
        };
        assert_eq!(result, expected);
        assert_eq!(ctx.pop_front(), None);
    }
}

#[cfg(test)]
#[test]
fn issue_906_aio_fault_keeps_slot_during_concurrent_submit() {
    extern crate std;
    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let [first, second] = [1, 2].map(|data| IoEvent {
        data,
        ..IoEvent::default()
    });
    for fast in [true, false] {
        for finish_before_rollback in [true, false] {
            let ctx = AioContext::try_new(2).unwrap();
            ctx.try_push_event(first).unwrap();
            let fault = |_: usize, event: &IoEvent| {
                assert_eq!(*event, first);
                // A second producer can use the free slot, never the claimed one.
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        ctx.try_reserve_slot().unwrap();
                        if finish_before_rollback {
                            ctx.complete_slot(Some(second));
                        }
                        assert_eq!(ctx.try_reserve_slot(), Err(SyscallError::EAGAIN));
                    });
                });
                Err(SyscallError::EFAULT)
            };
            let result = if fast {
                try_getevents_now(&ctx, 1, 1, false, fault).unwrap()
            } else {
                wait_for_io_events(&ctx, 1, 1, None, fault, || 0, |_, _, _| unreachable!())
            };
            assert_eq!(result, Err(SyscallError::EFAULT));
            if !finish_before_rollback {
                ctx.complete_slot(Some(second));
            }
            let mut events = [IoEvent::default(); 2];
            assert_eq!(
                try_getevents_now(&ctx, 0, 2, false, |i, ev| {
                    events[i] = *ev;
                    Ok(())
                }),
                Some(Ok(2))
            );
            assert_eq!(events, [first, second]);
            ctx.try_push_event(first).unwrap();
            ctx.try_push_event(second).unwrap();
        }
    }
}

#[cfg(test)]
#[test]
fn aio_getevents_deadline_rechecks_ring_and_rolls_back_copy_fault() {
    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let ctx = AioContext::try_new(1).unwrap();
    let [first, second] = [1, 2].map(|data| IoEvent {
        data,
        ..IoEvent::default()
    });
    ctx.try_push_event(first).unwrap();
    let mut attempts = 0;
    let result = wait_for_io_events(
        &ctx,
        2,
        2,
        Some(100),
        |index, ev| {
            assert_eq!(index, attempts);
            attempts += 1;
            if index == 0 {
                assert_eq!(*ev, first);
                Ok(())
            } else {
                assert_eq!(*ev, second);
                Err(SyscallError::EFAULT)
            }
        },
        || {
            // The ring was empty at the last pop, just before expiry.
            ctx.try_push_event(second).unwrap();
            100
        },
        |_, _, _| panic!("waited past deadline"),
    );
    assert_eq!(attempts, 2);
    assert_eq!(result, Ok(1));
    assert_eq!(ctx.pop_front(), Some(second));
    ctx.commit_popped();
    assert_eq!(ctx.pop_front(), None);
}

/// io_pgetevents(333) - `io_getevents` with an atomic temporary signal mask.
#[inline(never)]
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
                proc.bump_task_slow_event_seq();
                let released = proc.recalc_shared_signals_mask(true);
                let rt = (released != 0).then(|| (Arc::clone(&proc.thread_group), released));
                (old, rt)
            })
            .ok_or(SyscallError::ESRCH)?;
            if let Some((group, released)) = retarget {
                crate::process::retarget_shared_signals_mask(pid, &group, released);
            }
            Some(prev)
        }
    };

    let res = sys_io_getevents(ctx_id, min_nr, nr, events_ptr, timeout_ptr);

    if let Some(old_mask) = saved_mask {
        if let Some(pid) = current_pid() {
            let retarget = crate::process::with_process_ref(pid, |process| {
                let mut p = process.lock();
                if matches!(res, Err(SyscallError::EINTR))
                    && crate::signal::has_deliverable_signal_locked(&p)
                {
                    // Defer mask restoration until syscall-exit signal delivery invokes
                    // the handler for the signal that interrupted the wait.
                    p.poll_restore_blocked = Some(old_mask);
                    p.bump_task_slow_event_seq();
                    None
                } else {
                    p.blocked = old_mask;
                    p.bump_task_slow_event_seq();
                    if p.thread_group.members() > 1 {
                        let released = p.recalc_shared_signals_mask(false);
                        (released != 0).then(|| (Arc::clone(&p.thread_group), released))
                    } else {
                        None
                    }
                }
            })
            .flatten();
            if let Some((group, released)) = retarget {
                crate::process::retarget_shared_signals_mask(pid, &group, released);
            }
        }
    }
    res
}

/// io_cancel(210) - attempt to cancel an in-flight AIO operation.
pub(super) fn sys_io_cancel_on_cpu(
    cpu: usize,
    pid: ProcessId,
    ctx_id: u64,
    iocb_ptr: *const u8,
    result_ptr: *mut u8,
) -> SyscallResult {
    if ctx_id == 0 {
        return Err(SyscallError::EINVAL);
    }
    let found = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mm = proc.mm.lock();
        mm.aio_contexts
            .as_slice()
            .iter()
            .any(|(id, _)| *id == ctx_id)
    });
    match found {
        Some(true) => {}
        Some(false) => return Err(SyscallError::EINVAL),
        None => {
            let _ctx = lookup_aio_ctx(ctx_id)?;
        }
    }
    if iocb_ptr.is_null() || result_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut probe = [0u8; 64];
    crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut probe, iocb_ptr)
        .map_err(|_| SyscallError::EFAULT)?;
    Err(SyscallError::EAGAIN)
}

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

// ============================================================================
// 2. LDT & Legacy 32-bit TLS Syscalls (`modify_ldt`, `set_thread_area`, `get_thread_area`)
// ============================================================================

/// modify_ldt(154) - get or set a per-process Local Descriptor Table.
#[inline(never)]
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
    if !current_has_root_cap(CAP_SYS_MODULE)? {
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
    if !current_has_root_cap(CAP_SYS_MODULE)? {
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
    if !current_has_root_cap(CAP_SYS_MODULE)? {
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

/// kexec_load(246) - load or unload a new kernel for kexec reboot.
pub(super) fn sys_kexec_load(
    entry: usize,
    nr_segments: usize,
    segments: *const u8,
    flags: usize,
) -> SyscallResult {
    use crate::kexec::{self, KexecSegment, StagedKexecImage, StagedSegment, KEXEC_SEGMENT_MAX};

    if !current_has_root_cap(CAP_SYS_BOOT)? {
        return Err(SyscallError::EPERM);
    }
    let (on_crash, preserve_context) = kexec::validate_kexec_load_flags(flags)?;
    if nr_segments > KEXEC_SEGMENT_MAX {
        return Err(SyscallError::EINVAL);
    }
    if nr_segments == 0 {
        kexec::unload_image(on_crash);
        return Ok(0);
    }
    if segments.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let desc_bytes = nr_segments
        .checked_mul(core::mem::size_of::<KexecSegment>())
        .ok_or(SyscallError::EINVAL)?;
    let mut raw_descs = Vec::new();
    raw_descs
        .try_reserve_exact(desc_bytes)
        .map_err(|_| SyscallError::ENOMEM)?;
    raw_descs.resize(desc_bytes, 0);
    copy_from_user(&mut raw_descs, segments)?;

    let mut seg_descs = Vec::new();
    seg_descs
        .try_reserve_exact(nr_segments)
        .map_err(|_| SyscallError::ENOMEM)?;
    for chunk in raw_descs.chunks_exact(core::mem::size_of::<KexecSegment>()) {
        let buf = usize::from_ne_bytes(chunk[0..8].try_into().unwrap());
        let bufsz = usize::from_ne_bytes(chunk[8..16].try_into().unwrap());
        let mem = usize::from_ne_bytes(chunk[16..24].try_into().unwrap());
        let memsz = usize::from_ne_bytes(chunk[24..32].try_into().unwrap());
        seg_descs.push(KexecSegment {
            buf,
            bufsz,
            mem,
            memsz,
        });
    }
    kexec::validate_segments(&seg_descs)?;

    let mut staged = Vec::new();
    staged
        .try_reserve_exact(nr_segments)
        .map_err(|_| SyscallError::ENOMEM)?;
    for desc in seg_descs {
        let mut data = Vec::new();
        if desc.bufsz > 0 {
            data.try_reserve_exact(desc.bufsz)
                .map_err(|_| SyscallError::ENOMEM)?;
            data.resize(desc.bufsz, 0);
            copy_from_user(&mut data, desc.buf as *const u8)?;
        }
        staged.push(StagedSegment {
            mem: desc.mem,
            memsz: desc.memsz,
            data,
        });
    }

    kexec::install_image_checked(StagedKexecImage {
        entry,
        boot_params_phys: 0,
        on_crash,
        preserve_context,
        segments: staged,
        cmdline: alloc::string::String::new(),
        initrd_bytes: 0,
    })?;
    Ok(0)
}

/// kexec_file_load(320) - load or unload a new kernel image by file descriptor.
pub(super) fn sys_kexec_file_load(
    kernel_fd: i32,
    initrd_fd: i32,
    cmdline_len: usize,
    cmdline: *const u8,
    flags: usize,
) -> SyscallResult {
    use crate::kexec::{
        self, StagedKexecImage, KEXEC_FILE_NO_INITRAMFS, KEXEC_FILE_ON_CRASH, KEXEC_FILE_UNLOAD,
        KEXEC_FILE_VALID_FLAGS, KEXEC_MAX_CMDLINE_LEN, KEXEC_MAX_IMAGE_BYTES,
    };

    if !current_has_root_cap(CAP_SYS_BOOT)? {
        return Err(SyscallError::EPERM);
    }
    if (flags & !KEXEC_FILE_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let on_crash = (flags & KEXEC_FILE_ON_CRASH) != 0;
    if (flags & KEXEC_FILE_UNLOAD) != 0 {
        kexec::unload_image(on_crash);
        return Ok(0);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let has_initrd = (flags & KEXEC_FILE_NO_INITRAMFS) == 0 && initrd_fd >= 0;
    let (kfd_ok, ifd_ok) = crate::process::with_process_ref(pid, |p| {
        let proc = p.lock();
        let res = (
            proc.get_fd(kernel_fd).is_some(),
            !has_initrd || proc.get_fd(initrd_fd).is_some(),
        );
        res
    })
    .ok_or(SyscallError::ESRCH)?;
    if !kfd_ok || !ifd_ok {
        return Err(SyscallError::EBADF);
    }
    if cmdline_len > KEXEC_MAX_CMDLINE_LEN {
        return Err(SyscallError::EINVAL);
    }
    let cmdline_str = if cmdline_len > 0 {
        if cmdline.is_null() {
            return Err(SyscallError::EFAULT);
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(cmdline_len)
            .map_err(|_| SyscallError::ENOMEM)?;
        raw.resize(cmdline_len, 0);
        copy_from_user(&mut raw, cmdline)?;
        if raw.last() != Some(&0) {
            return Err(SyscallError::EINVAL);
        }
        let trimmed = &raw[..raw.len().saturating_sub(1)];
        if trimmed.contains(&0) {
            return Err(SyscallError::EINVAL);
        }
        let s = core::str::from_utf8(trimmed).map_err(|_| SyscallError::EINVAL)?;
        let mut out = alloc::string::String::new();
        out.try_reserve(s.len()).map_err(|_| SyscallError::ENOMEM)?;
        out.push_str(s);
        out
    } else {
        alloc::string::String::new()
    };

    let pread_fn = super::get_vfs_pread_callback().ok_or(SyscallError::ENOSYS)?;
    let read_fd_bounded = |fd: i32, max_bytes: usize| -> Result<Vec<u8>, SyscallError> {
        let mut out = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut offset = 0u64;
        loop {
            let n = pread_fn(fd, &mut chunk, offset)?;
            if n == 0 {
                break;
            }
            let new_len = out.len().checked_add(n).ok_or(SyscallError::ENOMEM)?;
            if new_len > max_bytes {
                return Err(SyscallError::ENOMEM);
            }
            out.try_reserve(n).map_err(|_| SyscallError::ENOMEM)?;
            out.extend_from_slice(&chunk[..n]);
            offset = offset.saturating_add(n as u64);
        }
        Ok(out)
    };

    let kernel_bytes = read_fd_bounded(kernel_fd, KEXEC_MAX_IMAGE_BYTES)?;
    if kexec::is_bzimage_header(&kernel_bytes) {
        let initrd_bytes = if has_initrd {
            read_fd_bounded(initrd_fd, KEXEC_MAX_IMAGE_BYTES)?
        } else {
            Vec::new()
        };
        let parsed =
            kexec::parse_bzimage_load_segments(&kernel_bytes, &initrd_bytes, &cmdline_str)?;
        kexec::install_image_checked(StagedKexecImage {
            entry: parsed.entry,
            boot_params_phys: parsed.boot_params_phys,
            on_crash,
            preserve_context: false,
            segments: parsed.segments,
            cmdline: cmdline_str,
            initrd_bytes: initrd_bytes.len(),
        })?;
        return Ok(0);
    }

    // Direct identity-mapped 64-bit ELF64 handoff does not define an initrd or
    // boot-params cmdline protocol; reject non-empty boot arguments explicitly
    // rather than silently discarding them at load time.
    if has_initrd || !cmdline_str.is_empty() {
        return Err(SyscallError::EOPNOTSUPP);
    }

    let (entry, staged) = kexec::parse_elf64_load_segments(&kernel_bytes)?;

    kexec::install_image_checked(StagedKexecImage {
        entry,
        boot_params_phys: 0,
        on_crash,
        preserve_context: false,
        segments: staged,
        cmdline: cmdline_str,
        initrd_bytes: 0,
    })?;
    Ok(0)
}

fn dispatch_quotactl(cmd: u32, _id: u32, _addr: *mut u8) -> SyscallResult {
    use crate::quota::{
        self, Q_GETFMT, Q_GETINFO, Q_GETNEXTQUOTA, Q_GETQUOTA, Q_QUOTAOFF, Q_QUOTAON, Q_SETINFO,
        Q_SETQUOTA, Q_SYNC,
    };

    let subcmd = cmd >> 8;
    let qtype = cmd & 0xff;
    quota::validate_qtype(qtype)?;

    match subcmd {
        // No mounted filesystem has active disk quotas, so syncing quotas is a
        // no-op (matching Linux `quota_sync_all` when no superblock has quotas).
        // Never invoke the VFS shutdown hook here.
        Q_SYNC => Ok(0),
        // Privileged mutating subcommands check CAP_SYS_ADMIN first and then
        // fail closed with EOPNOTSUPP because no filesystem enforces or accounts
        // disk quotas yet. Both `quotactl(2)` and `quotactl_fd(2)` share this
        // single fail-closed path so they always report consistent state.
        Q_QUOTAON | Q_QUOTAOFF | Q_SETINFO | Q_SETQUOTA => {
            if !current_has_root_cap(CAP_SYS_ADMIN)? {
                return Err(SyscallError::EPERM);
            }
            Err(SyscallError::EOPNOTSUPP)
        }
        Q_GETFMT | Q_GETINFO | Q_GETQUOTA | Q_GETNEXTQUOTA => Err(SyscallError::EOPNOTSUPP),
        _ => Err(SyscallError::EINVAL),
    }
}

#[cfg(test)]
#[test]
fn quota_sync_never_uses_the_shutdown_hook() {
    use crate::quota::{PRJQUOTA, Q_SYNC, USRQUOTA};
    use core::sync::atomic::{AtomicBool, Ordering};
    static CALLED: AtomicBool = AtomicBool::new(false);
    super::register_vfs_shutdown_sync_callback(|| CALLED.store(true, Ordering::Release));
    super::invoke_vfs_shutdown_sync();
    assert!(
        CALLED.swap(false, Ordering::AcqRel),
        "shutdown hook was not installed"
    );
    for ty in USRQUOTA..=PRJQUOTA {
        let cmd = (Q_SYNC << 8) | ty;
        assert_eq!(
            sys_quotactl(cmd, core::ptr::null(), 0, core::ptr::null_mut()),
            Ok(0)
        );
        assert_eq!(dispatch_quotactl(cmd, 0, core::ptr::null_mut()), Ok(0));
    }
    assert!(!CALLED.load(Ordering::Acquire));
    assert_eq!(
        dispatch_quotactl((Q_SYNC << 8) | 255, 0, core::ptr::null_mut()),
        Err(SyscallError::EINVAL)
    );
}

#[cfg(test)]
#[test]
fn audit_444_quotactl_and_quotactl_fd_fail_closed_consistently() {
    use crate::process::{FileDescriptor, FileOps, Process, ProcessNameSnapshot};
    use crate::quota::{
        Q_GETFMT, Q_GETINFO, Q_GETNEXTQUOTA, Q_GETQUOTA, Q_QUOTAOFF, Q_QUOTAON, Q_SETINFO,
        Q_SETQUOTA, Q_SYNC, USRQUOTA,
    };

    let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    struct DummyQuotaFd;
    impl FileOps for DummyQuotaFd {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            FileDescriptor::try_new(Self, mm::HeapClass::Vfs).map_err(|_| ())
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
        fn type_name(&self) -> &'static str {
            "DummyQuotaFd"
        }
        fn try_stat_fast(&self) -> Option<Result<crate::VfsStat, SyscallError>> {
            Some(Ok(crate::VfsStat {
                dev: 42,
                ino: 1,
                nlink: 1,
                mode: 0o100644,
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
            }))
        }
    }

    let [pid] = crate::process::reserve_test_pids::<1>();
    let proc_arc = Process::try_new_pcb(
        pid,
        1,
        ProcessNameSnapshot::from_parts("quota-test", ""),
        120,
    )
    .unwrap();
    let fd = proc_arc
        .lock()
        .allocate_fd(FileDescriptor::try_new(DummyQuotaFd, mm::HeapClass::Vfs).unwrap())
        .unwrap();
    let prev_pid = crate::process::current_pid();
    crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
    struct RestorePid {
        prev: Option<crate::process::ProcessId>,
        pid: crate::process::ProcessId,
        proc_arc: crate::process::ProcessArc,
    }
    impl Drop for RestorePid {
        fn drop(&mut self) {
            crate::process::set_current_pid(self.prev);
            crate::process::remove_process_for_test(self.pid, &self.proc_arc);
        }
    }
    crate::process::set_current_pid(Some(pid));
    let _restore = RestorePid {
        prev: prev_pid,
        pid,
        proc_arc: Arc::clone(&proc_arc),
    };

    // Grant root + CAP_SYS_ADMIN explicitly for the privileged quotactl checks.
    {
        let creds = proc_arc.lock().shared_credentials();
        creds
            .mutate(|c| {
                c.uid = 0;
                c.euid = 0;
                c.fsuid = 0;
                c.cap_effective = 1u64 << CAP_SYS_ADMIN;
                c.cap_permitted = 1u64 << CAP_SYS_ADMIN;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("grant CAP_SYS_ADMIN for privileged quotactl check");
    }

    // Root with CAP_SYS_ADMIN: Q_QUOTAON, Q_SETQUOTA, and all other quota ops
    // must fail closed with EOPNOTSUPP identically via both quotactl and quotactl_fd.
    // Pass `special = null` in hosted unit tests (no active user CR3); non-null
    // invalid user pointers are checked separately below.
    for subcmd in [
        Q_QUOTAON,
        Q_QUOTAOFF,
        Q_SETINFO,
        Q_SETQUOTA,
        Q_GETFMT,
        Q_GETINFO,
        Q_GETQUOTA,
        Q_GETNEXTQUOTA,
    ] {
        let cmd = (subcmd << 8) | USRQUOTA;
        assert_eq!(
            sys_quotactl(cmd, core::ptr::null(), 1000, core::ptr::null_mut()),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            sys_quotactl_fd(fd as u32, cmd, 1000, core::ptr::null_mut()),
            Err(SyscallError::EOPNOTSUPP)
        );
    }
    // Non-null bad user pointer in `special` still fails with EFAULT.
    assert_eq!(
        sys_quotactl(
            (Q_QUOTAON << 8) | USRQUOTA,
            0x100usize as *const u8,
            1000,
            core::ptr::null_mut()
        ),
        Err(SyscallError::EFAULT)
    );
    // Q_SYNC remains a no-op Ok(0) on both paths.
    assert_eq!(
        sys_quotactl(
            (Q_SYNC << 8) | USRQUOTA,
            core::ptr::null(),
            0,
            core::ptr::null_mut()
        ),
        Ok(0)
    );
    assert_eq!(
        sys_quotactl_fd(
            fd as u32,
            (Q_SYNC << 8) | USRQUOTA,
            0,
            core::ptr::null_mut()
        ),
        Ok(0)
    );
    // Invalid fd and unknown subcmd still fail with EBADF / EINVAL.
    assert_eq!(
        sys_quotactl_fd(999, (Q_QUOTAON << 8) | USRQUOTA, 0, core::ptr::null_mut()),
        Err(SyscallError::EBADF)
    );
    assert_eq!(
        sys_quotactl_fd(
            fd as u32,
            (0x8000 << 8) | USRQUOTA,
            0,
            core::ptr::null_mut()
        ),
        Err(SyscallError::EINVAL)
    );

    // Unprivileged caller without CAP_SYS_ADMIN gets EPERM on mutating subcommands.
    {
        let creds = proc_arc.lock().shared_credentials();
        creds
            .mutate(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.fsuid = 1000;
                c.cap_effective = 0;
                c.cap_permitted = 0;
                Ok(crate::process::CredentialMutation::Changed(()))
            })
            .expect("drop caps for unprivileged quotactl check");
    }
    for subcmd in [Q_QUOTAON, Q_QUOTAOFF, Q_SETINFO, Q_SETQUOTA] {
        let cmd = (subcmd << 8) | USRQUOTA;
        assert_eq!(
            sys_quotactl(cmd, core::ptr::null(), 1000, core::ptr::null_mut()),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            sys_quotactl_fd(fd as u32, cmd, 1000, core::ptr::null_mut()),
            Err(SyscallError::EPERM)
        );
    }
}

/// quotactl(179) - manipulate disk quotas.
pub(super) fn sys_quotactl(cmd: u32, special: *const u8, id: u32, addr: *mut u8) -> SyscallResult {
    if !special.is_null() {
        with_user_path_str(special, |_| Ok(()))?;
    }
    dispatch_quotactl(cmd, id, addr)
}

/// quotactl_fd(443) - manipulate disk quotas via filesystem file descriptor.
pub(super) fn sys_quotactl_fd(fd: u32, cmd: u32, id: u32, addr: *mut u8) -> SyscallResult {
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |p| -> Result<(), SyscallError> {
        let proc = p.lock();
        proc.get_fd(fd_i32).ok_or(SyscallError::EBADF)?;
        Ok(())
    })
    .ok_or(SyscallError::ESRCH)??;
    dispatch_quotactl(cmd, id, addr)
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
