//! Syscall family module: `modern` (`membarrier(2)` and `rseq(2)`, N4.4).
//!
//! Implements Linux x86-64 modern concurrency primitives:
//! - `membarrier(324)`: per-MM expedited/sync-core registration and cross-CPU
//!   serializing IPI memory barriers via `mm::tlb_shootdown`.
//! - `rseq(334)`: per-thread restartable sequence registration, CPU-ID updates,
//!   and critical-section IP abort fixup on signal delivery and CPU migration.

use super::*;
use core::sync::atomic::{fence, AtomicBool, Ordering};

/// Global fast-path latch set once any task registers an `rseq(2)` area.
/// Keeps IRQ-return overhead strictly zero (single Relaxed load) for workloads
/// that never invoke `rseq(2)`.
static ANY_RSEQ_REGISTERED: AtomicBool = AtomicBool::new(false);

// ============================================================================
// membarrier(2) — Linux x86-64 syscall 324
// ============================================================================

pub(super) const MEMBARRIER_CMD_QUERY: i32 = 0;
pub(super) const MEMBARRIER_CMD_GLOBAL: i32 = 1 << 0;
pub(super) const MEMBARRIER_CMD_GLOBAL_EXPEDITED: i32 = 1 << 1;
pub(super) const MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED: i32 = 1 << 2;
pub(super) const MEMBARRIER_CMD_PRIVATE_EXPEDITED: i32 = 1 << 3;
pub(super) const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: i32 = 1 << 4;
pub(super) const MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE: i32 = 1 << 5;
pub(super) const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: i32 = 1 << 6;

/// Supported command bitmask returned by `membarrier(MEMBARRIER_CMD_QUERY, 0)`.
pub(super) const MEMBARRIER_SUPPORTED_CMDS: u32 = (MEMBARRIER_CMD_GLOBAL
    | MEMBARRIER_CMD_GLOBAL_EXPEDITED
    | MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED
    | MEMBARRIER_CMD_PRIVATE_EXPEDITED
    | MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED
    | MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE
    | MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE)
    as u32;

const MEMBARRIER_STATE_PRIVATE_EXPEDITED_READY: u8 = 1 << 0;
const MEMBARRIER_STATE_PRIVATE_EXPEDITED_SYNC_CORE_READY: u8 = 1 << 1;
const MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY: u8 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MembarrierAction {
    Query(u32),
    Registered,
    BarrierPrivate,
    BarrierGlobal,
}

/// Pure state-transition validator for `membarrier(2)` (unit-tested on host).
fn validate_and_apply_membarrier(
    cmd: i32,
    flags: u32,
    mm_state: &mut u8,
) -> Result<MembarrierAction, SyscallError> {
    // None of our supported commands accept non-zero flags (MEMBARRIER_CMD_FLAG_CPU
    // is only valid for the RSEQ command variants which we do not advertise).
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    match cmd {
        MEMBARRIER_CMD_QUERY => Ok(MembarrierAction::Query(MEMBARRIER_SUPPORTED_CMDS)),
        MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED => {
            *mm_state |= MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY;
            Ok(MembarrierAction::Registered)
        }
        MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED => {
            *mm_state |= MEMBARRIER_STATE_PRIVATE_EXPEDITED_READY;
            Ok(MembarrierAction::Registered)
        }
        MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE => {
            *mm_state |= MEMBARRIER_STATE_PRIVATE_EXPEDITED_SYNC_CORE_READY;
            Ok(MembarrierAction::Registered)
        }
        MEMBARRIER_CMD_PRIVATE_EXPEDITED => {
            if (*mm_state & MEMBARRIER_STATE_PRIVATE_EXPEDITED_READY) == 0 {
                return Err(SyscallError::EPERM);
            }
            Ok(MembarrierAction::BarrierPrivate)
        }
        MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE => {
            if (*mm_state & MEMBARRIER_STATE_PRIVATE_EXPEDITED_SYNC_CORE_READY) == 0 {
                return Err(SyscallError::EPERM);
            }
            Ok(MembarrierAction::BarrierPrivate)
        }
        MEMBARRIER_CMD_GLOBAL | MEMBARRIER_CMD_GLOBAL_EXPEDITED => {
            Ok(MembarrierAction::BarrierGlobal)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// `membarrier(2)` (Linux x86-64 syscall 324) — issue cross-thread /
/// cross-CPU memory and core-serializing barriers.
pub(super) fn sys_membarrier(cmd: i32, flags: u32, _cpu_id: i32) -> SyscallResult {
    // Fast path for QUERY without locking PCB/MM.
    if cmd == MEMBARRIER_CMD_QUERY {
        if flags != 0 {
            return Err(SyscallError::EINVAL);
        }
        return Ok(MEMBARRIER_SUPPORTED_CMDS as usize);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let mm_arc = {
        let proc = proc_arc.lock();
        Arc::clone(&proc.mm)
    };

    let action = {
        let mut mm = mm_arc.lock();
        validate_and_apply_membarrier(cmd, flags, &mut mm.membarrier_state)?
    };
    // We hold one temporary clone in `mm_arc` alongside `proc.mm`, so > 2
    // indicates another thread/task genuinely shares this address space.
    let has_other_holders = Arc::strong_count(&mm_arc) > 2;
    drop(mm_arc);

    match action {
        MembarrierAction::Query(mask) => Ok(mask as usize),
        MembarrierAction::Registered => {
            // Ensure registration and core-serialization boundaries are globally
            // visible to any already-running sibling thread sharing this MM.
            fence(Ordering::SeqCst);
            if has_other_holders
                && matches!(
                    cmd,
                    MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED
                        | MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE
                )
            {
                #[cfg(not(any(test, feature = "host_harness")))]
                mm::tlb_shootdown::flush_current_as_all();
            }
            fence(Ordering::SeqCst);
            Ok(0)
        }
        MembarrierAction::BarrierPrivate => {
            fence(Ordering::SeqCst);
            if has_other_holders {
                #[cfg(not(any(test, feature = "host_harness")))]
                mm::tlb_shootdown::flush_current_as_all();
            }
            fence(Ordering::SeqCst);
            Ok(0)
        }
        MembarrierAction::BarrierGlobal => {
            fence(Ordering::SeqCst);
            #[cfg(not(any(test, feature = "host_harness")))]
            mm::tlb_shootdown::flush_all_address_spaces();
            fence(Ordering::SeqCst);
            Ok(0)
        }
    }
}

// ============================================================================
// rseq(2) — Linux x86-64 syscall 334
// ============================================================================

pub(super) const RSEQ_FLAG_UNREGISTER: i32 = 1;
pub(super) const ORIG_RSEQ_SIZE: u32 = 32;
const MAX_RSEQ_SIZE: u32 = 4096;

#[inline]
fn current_rseq_cpu_id() -> u32 {
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        cpu_local::current_cpu_id() as u32
    }
    #[cfg(any(test, feature = "host_harness"))]
    {
        0
    }
}

/// Validate `rseq(2)` registration pointer alignment and length.
fn validate_rseq_params(rseq_ptr: u64, rseq_len: u32) -> Result<(), SyscallError> {
    if rseq_ptr == 0 || (rseq_ptr & 31) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if rseq_len < ORIG_RSEQ_SIZE || rseq_len > MAX_RSEQ_SIZE || (rseq_len & 7) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let end = rseq_ptr
        .checked_add(rseq_len as u64)
        .ok_or(SyscallError::EFAULT)?;
    if !crate::signal_frame::is_canonical_user_addr(rseq_ptr)
        || !crate::signal_frame::is_canonical_user_addr(end - 1)
    {
        return Err(SyscallError::EFAULT);
    }
    Ok(())
}

/// Pure `rseq_cs` descriptor validation & critical-section range test (unit-tested).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RseqCsDecision {
    /// Current RIP is outside `[start_ip, start_ip + post_commit_offset)`.
    Outside,
    /// Current RIP is inside the critical section; caller must verify the 4-byte
    /// signature immediately preceding `abort_ip` and redirect RIP to `abort_ip`.
    AbortTo(u64),
}

pub(super) fn evaluate_rseq_cs(cs: &RseqCs, user_rip: u64) -> Result<RseqCsDecision, ()> {
    if cs.version != 0 || cs.flags != 0 {
        return Err(());
    }
    let end_ip = cs.start_ip.checked_add(cs.post_commit_offset).ok_or(())?;
    if !crate::signal_frame::is_canonical_user_addr(cs.start_ip) {
        return Err(());
    }
    if cs.post_commit_offset > 0 && !crate::signal_frame::is_canonical_user_addr(end_ip - 1) {
        return Err(());
    }
    if cs.abort_ip < 4
        || !crate::signal_frame::is_canonical_user_addr(cs.abort_ip - 4)
        || !crate::signal_frame::is_canonical_user_addr(cs.abort_ip)
    {
        return Err(());
    }
    if user_rip >= cs.start_ip && user_rip < end_ip {
        Ok(RseqCsDecision::AbortTo(cs.abort_ip))
    } else {
        Ok(RseqCsDecision::Outside)
    }
}

/// Write `cpu_id_start`, `cpu_id`, `node_id`, and `mm_cid` into the registered
/// `struct rseq` user buffer. Must be called with NO spinlocks held.
fn write_rseq_cpu_fields(rseq_addr: u64, cur_cpu: u32) -> Result<(), SyscallError> {
    let mut cpu_pair = [0u8; 8];
    cpu_pair[0..4].copy_from_slice(&cur_cpu.to_ne_bytes());
    cpu_pair[4..8].copy_from_slice(&cur_cpu.to_ne_bytes());
    crate::usercopy::copy_to_user_safe(rseq_addr as *mut u8, &cpu_pair)
        .map_err(|_| SyscallError::EFAULT)?;
    // Offsets 20 (`node_id`) and 24 (`mm_cid`) fit inside every valid `rseq_len >= 32`.
    let mut node_cid = [0u8; 8];
    node_cid[0..4].copy_from_slice(&0u32.to_ne_bytes());
    node_cid[4..8].copy_from_slice(&cur_cpu.to_ne_bytes());
    crate::usercopy::copy_to_user_safe((rseq_addr + 20) as *mut u8, &node_cid)
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(())
}

/// `rseq(2)` (Linux x86-64 syscall 334) — register or unregister the
/// calling thread's restartable sequence structure.
pub(super) fn sys_rseq(rseq_ptr: u64, rseq_len: u32, flags: i32, sig: u32) -> SyscallResult {
    if (flags & !RSEQ_FLAG_UNREGISTER) != 0 {
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    if (flags & RSEQ_FLAG_UNREGISTER) != 0 {
        let mut proc = proc_arc.lock();
        if proc.rseq_addr == 0
            || proc.rseq_addr != rseq_ptr
            || u32::from(proc.rseq_len) != rseq_len
            || proc.rseq_sig != sig
        {
            return Err(SyscallError::EINVAL);
        }
        proc.rseq_addr = 0;
        proc.rseq_len = 0;
        proc.rseq_sig = 0;
        proc.rseq_last_cpu = u32::MAX;
        return Ok(0);
    }

    // Registration path: check existing registration first (EBUSY vs EINVAL).
    {
        let proc = proc_arc.lock();
        if proc.rseq_addr != 0 {
            if proc.rseq_addr == rseq_ptr
                && u32::from(proc.rseq_len) == rseq_len
                && proc.rseq_sig == sig
            {
                return Err(SyscallError::EBUSY);
            }
            return Err(SyscallError::EINVAL);
        }
    }

    validate_rseq_params(rseq_ptr, rseq_len)?;

    // Perform initial faultable write OUTSIDE the PCB lock so EFAULT leaves the
    // thread cleanly unregistered.
    let cur_cpu = current_rseq_cpu_id();
    write_rseq_cpu_fields(rseq_ptr, cur_cpu)?;

    let mut proc = proc_arc.lock();
    proc.rseq_addr = rseq_ptr;
    proc.rseq_len = rseq_len as u16;
    proc.rseq_sig = sig;
    proc.rseq_last_cpu = cur_cpu;
    ANY_RSEQ_REGISTERED.store(true, Ordering::Release);
    crate::process::bump_syscall_slow_event_seq();
    Ok(0)
}

/// Update `rseq` CPU-ID fields and perform critical-section IP abort fixup on
/// signal delivery or CPU migration.
///
/// Must be invoked with NO spinlocks held (performs faultable usercopy).
/// Returns `Ok(true)` if `*user_rip` was redirected to `abort_ip`, `Ok(false)`
/// if no redirect was needed, or `Err(())` if user memory/descriptor/signature
/// validation failed (caller should deliver `SIGSEGV`).
pub(super) fn rseq_fixup_user_ip(
    rseq_addr: u64,
    rseq_sig: u32,
    cur_cpu: u32,
    user_rip: &mut u64,
) -> Result<bool, ()> {
    write_rseq_cpu_fields(rseq_addr, cur_cpu).map_err(|_| ())?;

    // Check `rseq.flags` (offset 16): Linux 6.x rejects deprecated/unknown flags.
    let mut rseq_flags_bytes = [0u8; 4];
    crate::usercopy::copy_from_user_safe(&mut rseq_flags_bytes, (rseq_addr + 16) as *const u8)?;
    if u32::from_ne_bytes(rseq_flags_bytes) != 0 {
        return Err(());
    }

    let mut cs_ptr_bytes = [0u8; 8];
    crate::usercopy::copy_from_user_safe(&mut cs_ptr_bytes, (rseq_addr + 8) as *const u8)?;
    let cs_ptr = u64::from_ne_bytes(cs_ptr_bytes);
    if cs_ptr == 0 {
        return Ok(false);
    }

    if (cs_ptr & 31) != 0 {
        return Err(());
    }
    let cs_end = cs_ptr
        .checked_add(core::mem::size_of::<RseqCs>() as u64)
        .ok_or(())?;
    if !crate::signal_frame::is_canonical_user_addr(cs_ptr)
        || !crate::signal_frame::is_canonical_user_addr(cs_end - 1)
    {
        return Err(());
    }

    let mut cs_raw = [0u8; core::mem::size_of::<RseqCs>()];
    crate::usercopy::copy_from_user_safe(&mut cs_raw, cs_ptr as *const u8)?;
    let cs = RseqCs {
        version: u32::from_ne_bytes([cs_raw[0], cs_raw[1], cs_raw[2], cs_raw[3]]),
        flags: u32::from_ne_bytes([cs_raw[4], cs_raw[5], cs_raw[6], cs_raw[7]]),
        start_ip: u64::from_ne_bytes([
            cs_raw[8], cs_raw[9], cs_raw[10], cs_raw[11], cs_raw[12], cs_raw[13], cs_raw[14],
            cs_raw[15],
        ]),
        post_commit_offset: u64::from_ne_bytes([
            cs_raw[16], cs_raw[17], cs_raw[18], cs_raw[19], cs_raw[20], cs_raw[21], cs_raw[22],
            cs_raw[23],
        ]),
        abort_ip: u64::from_ne_bytes([
            cs_raw[24], cs_raw[25], cs_raw[26], cs_raw[27], cs_raw[28], cs_raw[29], cs_raw[30],
            cs_raw[31],
        ]),
    };

    let decision = evaluate_rseq_cs(&cs, *user_rip)?;

    // Always clear `rseq.rseq_cs = 0` on resume/preemption/signal (Linux `clear_rseq_cs`).
    let zero = [0u8; 8];
    crate::usercopy::copy_to_user_safe((rseq_addr + 8) as *mut u8, &zero)?;

    match decision {
        RseqCsDecision::Outside => Ok(false),
        RseqCsDecision::AbortTo(abort_ip) => {
            let mut sig_bytes = [0u8; 4];
            crate::usercopy::copy_from_user_safe(&mut sig_bytes, (abort_ip - 4) as *const u8)?;
            let found_sig = u32::from_ne_bytes(sig_bytes);
            if found_sig != rseq_sig {
                return Err(());
            }
            *user_rip = abort_ip;
            Ok(true)
        }
    }
}

/// Refresh a thread's `rseq` state at syscall return when the thread migrated
/// to a different CPU during `reschedule_if_needed()`.
///
/// Cold helper: only called when `rseq_addr != 0` was observed during the
/// Phase-1 syscall return lock.
#[cold]
pub(super) fn rseq_on_syscall_return(pid: ProcessId) {
    rseq_on_syscall_return_with_frame(pid, 0);
}

/// Refresh the current thread's `rseq` state after a late mandatory reschedule
/// at the architecture syscall-return boundary (R7-1 / R7-03).
///
/// Uses `fallback_frame_ptr` (the task-owned `SyscallFrame` captured on the
/// kernel stack at syscall entry) whenever `proc.saved_frame_ptr` was not
/// bound (e.g. fast clean-tail syscalls) and no `ptrace_irq_rip_rflags`
/// overlay is present. Fast-returns immediately when `rseq_addr == 0` or the
/// thread did not migrate CPUs.
///
/// # Safety
///
/// `fallback_frame_ptr` must be either `0` or a valid, properly aligned pointer
/// to the current task's live kernel-stack [`SyscallFrame`] that remains valid
/// and exclusively owned by this task's syscall return for the duration of the
/// call.
#[cold]
pub unsafe fn refresh_current_rseq_after_syscall_resched(fallback_frame_ptr: u64) {
    if let Some(pid) = current_pid() {
        rseq_on_syscall_return_with_frame(pid, fallback_frame_ptr);
    }
}

fn rseq_on_syscall_return_with_frame(pid: ProcessId, fallback_frame_ptr: u64) {
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let cur_cpu = current_rseq_cpu_id();
    let (rseq_addr, rseq_sig) = {
        let proc = proc_arc.lock();
        if proc.rseq_addr == 0 || proc.rseq_last_cpu == cur_cpu {
            return;
        }
        (proc.rseq_addr, proc.rseq_sig)
    };

    let overlay_rip = proc_arc
        .lock()
        .ptrace_irq_rip_rflags
        .rip_rflags()
        .map(|(r, _)| r);
    let Some(mut user_rip) = overlay_rip
        .or_else(|| with_current_syscall_frame_mut(pid, |frame, _| frame.rcx))
        .or_else(|| {
            if fallback_frame_ptr != 0 {
                // SAFETY: `fallback_frame_ptr` is this task's live kernel-stack
                // `SyscallFrame`, captured at syscall entry and valid until
                // `SYSRETQ`/`IRETQ`.
                Some(unsafe { (*(fallback_frame_ptr as *const SyscallFrame)).rcx })
            } else {
                None
            }
        })
    else {
        return;
    };

    match rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, &mut user_rip) {
        Ok(aborted) => {
            if aborted {
                let mut proc = proc_arc.lock();
                if let Some((ov_rip, _)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
                    *ov_rip = user_rip;
                } else {
                    drop(proc);
                    let updated = with_current_syscall_frame_mut(pid, |frame, _| {
                        frame.rcx = user_rip;
                    })
                    .is_some();
                    if !updated && fallback_frame_ptr != 0 {
                        // SAFETY: `fallback_frame_ptr` is this task's live
                        // kernel-stack `SyscallFrame`.
                        unsafe {
                            (*(fallback_frame_ptr as *mut SyscallFrame)).rcx = user_rip;
                        }
                    }
                    proc_arc.lock().rseq_last_cpu = cur_cpu;
                    return;
                }
                proc.rseq_last_cpu = cur_cpu;
                return;
            }
            proc_arc.lock().rseq_last_cpu = cur_cpu;
        }
        Err(()) => {
            drop(proc_arc);
            terminate_self_and_halt(pid, 128 + 11);
        }
    }
}

/// A deferred SIGSEGV for the task returning from an IRQ. Carry only the
/// task ID so both the PCB and the address space are released on error
/// before the IRQ-enabled return path may terminate the current task.
#[derive(Debug)]
pub struct IrqRseqFault(pub(super) ProcessId);

impl IrqRseqFault {
    /// Consume the fault before any scheduling in the IRQ-enabled exit path.
    pub fn into_current_target(self, current: Option<ProcessId>) -> Option<ProcessId> {
        current.filter(|&pid| pid == self.0)
    }
}

/// Detailed outcome of a non-blocking IRQ-return `rseq(2)` reconciliation
/// under `IF=0` (R8-02 / R9-01).
#[derive(Debug)]
pub enum IrqRseqOutcome {
    /// No `rseq` registration, no migration, or CPU-ID updated & `rseq_last_cpu`
    /// committed.
    NoAction,
    /// Active critical section aborted on cross-CPU migration AND
    /// `rseq_last_cpu` committed; redirect RIP.
    Aborted(u64),
    /// `PROCESS_TABLE` or PCB lock was transiently contended while `IF=0`
    /// BEFORE user-memory fixup ran; caller should briefly unmask IRQs and
    /// retry (rechecking mandatory scheduling obligations).
    Contended,
    /// User-memory `rseq_fixup_user_ip` ALREADY updated userspace to
    /// `committed_cpu` (and optionally computed `aborted_rip`, clearing
    /// `rseq_cs`), but committing `proc.rseq_last_cpu = committed_cpu` hit
    /// transient PCB lock contention (R9-01).
    ///
    /// Caller MUST immediately apply `aborted_rip` (if `Some`) so the abort
    /// decision is preserved across retries, briefly unmask IRQs, commit
    /// `rseq_last_cpu` via [`try_commit_rseq_last_cpu`], and re-verify `rseq`
    /// + mandatory scheduling obligations with `IF=0`.
    CommitPending {
        pid: ProcessId,
        committed_cpu: u32,
        aborted_rip: Option<u64>,
    },
    /// Invalid or corrupt user `rseq` area; caller must unmask IRQs and deliver
    /// thread-directed `SIGSEGV`.
    Fault(IrqRseqFault),
}

/// Lock-free fast check for whether ANY thread in the system has registered
/// `rseq(2)` (single relaxed atomic load — R9-02).
#[inline(always)]
pub fn any_rseq_registered_fast() -> bool {
    ANY_RSEQ_REGISTERED.load(Ordering::Relaxed)
}

/// Non-blocking commit of `proc.rseq_last_cpu = committed_cpu` after
/// [`IrqRseqOutcome::CommitPending`] (R9-01).
///
/// Safe under `IF=0`: uses `try_get_process` + `try_lock`. Returns `Ok(())`
/// when `rseq_last_cpu` is committed (or the process/registration no longer
/// exists), or `Err(())` on transient lock contention.
pub fn try_commit_rseq_last_cpu(pid: ProcessId, committed_cpu: u32) -> Result<(), ()> {
    let proc_arc = match crate::process::try_get_process(pid) {
        Some(Some(arc)) => arc,
        Some(None) => return Ok(()),
        None => return Err(()),
    };
    let Some(mut proc) = proc_arc.try_lock() else {
        return Err(());
    };
    if proc.rseq_addr != 0 {
        proc.rseq_last_cpu = committed_cpu;
    }
    Ok(())
}

/// Non-blocking IRQ-return `rseq(2)` hook distinguishing pre-fixup contention,
/// post-fixup `rseq_last_cpu` commit contention, abort, and fault (R8-02 / R9-01).
///
/// Uses an all-`try_lock` call graph (safe under `IF=0`) and short-circuits
/// with a single relaxed atomic load when no thread has registered `rseq`.
pub fn try_rseq_on_irq_return_detailed(pid: ProcessId, mut user_rip: u64) -> IrqRseqOutcome {
    if !ANY_RSEQ_REGISTERED.load(Ordering::Relaxed) {
        return IrqRseqOutcome::NoAction;
    }
    let proc_arc = match crate::process::try_get_process(pid) {
        Some(Some(arc)) => arc,
        Some(None) => return IrqRseqOutcome::NoAction,
        None => return IrqRseqOutcome::Contended,
    };
    let cur_cpu = current_rseq_cpu_id();
    let (rseq_addr, rseq_sig) = {
        let Some(proc) = proc_arc.try_lock() else {
            return IrqRseqOutcome::Contended;
        };
        if proc.rseq_addr == 0
            || proc.rseq_last_cpu == cur_cpu
            || proc.exec_in_progress
            || proc.pending_kill.load(Ordering::Acquire)
        {
            return IrqRseqOutcome::NoAction;
        }
        (proc.rseq_addr, proc.rseq_sig)
    };
    let aborted = match rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, &mut user_rip) {
        Ok(aborted) => aborted,
        Err(()) => return IrqRseqOutcome::Fault(IrqRseqFault(pid)),
    };
    let outcome = if let Some(mut proc) = proc_arc.try_lock() {
        proc.rseq_last_cpu = cur_cpu;
        if aborted {
            IrqRseqOutcome::Aborted(user_rip)
        } else {
            IrqRseqOutcome::NoAction
        }
    } else {
        IrqRseqOutcome::CommitPending {
            pid,
            committed_cpu: cur_cpu,
            aborted_rip: aborted.then_some(user_rip),
        }
    };
    outcome
}

/// Non-blocking IRQ-return `rseq(2)` hook for pure Ring-3 threads that
/// migrated CPUs on timer preemption without issuing a syscall or receiving a
/// signal.
///
/// Uses an all-`try_lock` call graph (safe in IRQ context) and short-circuits
/// with a single relaxed atomic load when no thread has registered `rseq`.
/// Returns `Ok(Some(new_rip))` if an active critical section was aborted.
/// An invalid rseq area requires SIGSEGV once the caller restores IRQs.
pub fn try_rseq_on_irq_return(pid: ProcessId, user_rip: u64) -> Result<Option<u64>, IrqRseqFault> {
    match try_rseq_on_irq_return_detailed(pid, user_rip) {
        IrqRseqOutcome::NoAction | IrqRseqOutcome::Contended => Ok(None),
        IrqRseqOutcome::Aborted(new_rip) => Ok(Some(new_rip)),
        IrqRseqOutcome::CommitPending { aborted_rip, .. } => Ok(aborted_rip),
        IrqRseqOutcome::Fault(fault) => Err(fault),
    }
}

#[cfg(test)]
mod modern_syscall_tests {
    use super::*;

    #[test]
    fn membarrier_state_machine_and_registration_contract() {
        let mut state = 0u8;
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_QUERY, 0, &mut state),
            Ok(MembarrierAction::Query(MEMBARRIER_SUPPORTED_CMDS))
        );
        // Non-zero flags rejected on every supported command.
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_QUERY, 1, &mut state),
            Err(SyscallError::EINVAL)
        );
        // Private expedited requires explicit prior registration.
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, &mut state),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            validate_and_apply_membarrier(
                MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE,
                0,
                &mut state
            ),
            Err(SyscallError::EPERM)
        );
        // Registering SYNC_CORE does NOT implicitly register PRIVATE_EXPEDITED (matches Linux).
        assert_eq!(
            validate_and_apply_membarrier(
                MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE,
                0,
                &mut state
            ),
            Ok(MembarrierAction::Registered)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, &mut state),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            validate_and_apply_membarrier(
                MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE,
                0,
                &mut state
            ),
            Ok(MembarrierAction::BarrierPrivate)
        );
        // Register PRIVATE_EXPEDITED and verify it now succeeds.
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::Registered)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::BarrierPrivate)
        );
        // GLOBAL and GLOBAL_EXPEDITED work without prior registration; explicit
        // registration sets bit 2 and all 3 registration bits coexist in `u8`.
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_GLOBAL, 0, &mut state),
            Ok(MembarrierAction::BarrierGlobal)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::BarrierGlobal)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::Registered)
        );
        assert_eq!(state, 0b111u8);
        // Repeated registrations are idempotent and preserve the combined bitmask.
        for cmd in [
            MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED,
            MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE,
            MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED,
        ] {
            assert_eq!(
                validate_and_apply_membarrier(cmd, 0, &mut state),
                Ok(MembarrierAction::Registered)
            );
        }
        assert_eq!(state, 0b111u8);
        // Unknown command fails EINVAL.
        assert_eq!(
            validate_and_apply_membarrier(1 << 20, 0, &mut state),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn irq_rseq_fault_targets_only_the_interrupted_task() {
        assert!(!core::mem::needs_drop::<IrqRseqFault>());
        assert_eq!(IrqRseqFault(7).into_current_target(Some(7)), Some(7));
        assert_eq!(IrqRseqFault(7).into_current_target(Some(8)), None);
        assert_eq!(IrqRseqFault(7).into_current_target(None), None);
    }

    #[test]
    fn rseq_param_and_cs_fixup_validation() {
        assert_eq!(validate_rseq_params(0, 32), Err(SyscallError::EINVAL));
        assert_eq!(
            validate_rseq_params(0x4000_0010, 32),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_rseq_params(0x4000_0000, 16),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_rseq_params(0x4000_0000, 33),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_rseq_params(0xFFFF_8000_0000_0000, 32),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(validate_rseq_params(0x4000_0000, 32), Ok(()));
        assert_eq!(validate_rseq_params(0x4000_0000, 64), Ok(()));

        let cs = RseqCs {
            version: 0,
            flags: 0,
            start_ip: 0x40_1000,
            post_commit_offset: 0x20,
            abort_ip: 0x40_1040,
        };
        assert_eq!(
            evaluate_rseq_cs(&cs, 0x40_0fff),
            Ok(RseqCsDecision::Outside)
        );
        assert_eq!(
            evaluate_rseq_cs(&cs, 0x40_1000),
            Ok(RseqCsDecision::AbortTo(0x40_1040))
        );
        assert_eq!(
            evaluate_rseq_cs(&cs, 0x40_101f),
            Ok(RseqCsDecision::AbortTo(0x40_1040))
        );
        assert_eq!(
            evaluate_rseq_cs(&cs, 0x40_1020),
            Ok(RseqCsDecision::Outside)
        );

        let mut bad_ver = cs;
        bad_ver.version = 1;
        assert_eq!(evaluate_rseq_cs(&bad_ver, 0x40_1004), Err(()));

        let mut bad_abort = cs;
        bad_abort.abort_ip = 0xFFFF_8000_0000_1000;
        assert_eq!(evaluate_rseq_cs(&bad_abort, 0x40_1004), Err(()));
    }
}
