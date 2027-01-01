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
const MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY: u8 =
    crate::process::MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MembarrierAction {
    Query(u32),
    Registered,
    BarrierPrivate,
    BarrierGlobal,
    BarrierGlobalExpedited,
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
        MEMBARRIER_CMD_GLOBAL => Ok(MembarrierAction::BarrierGlobal),
        MEMBARRIER_CMD_GLOBAL_EXPEDITED => {
            if (*mm_state & MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY) == 0 {
                return Err(SyscallError::EPERM);
            }
            Ok(MembarrierAction::BarrierGlobalExpedited)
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
            // visible to any already-running sibling thread sharing this MM
            // using a dedicated barrier-only IPI (no TLB flush / CR3 reload).
            fence(Ordering::SeqCst);
            let ok = if cmd == MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED {
                mm::tlb_shootdown::note_current_mm_membarrier_global_registered(has_other_holders)
            } else if has_other_holders
                && matches!(
                    cmd,
                    MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED
                        | MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE
                )
            {
                let sync_core = cmd == MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE;
                mm::tlb_shootdown::membarrier_current_as_with_sync_core(sync_core)
            } else {
                true
            };
            fence(Ordering::SeqCst);
            if !ok {
                return Err(SyscallError::EAGAIN);
            }
            Ok(0)
        }
        MembarrierAction::BarrierPrivate => {
            let sync_core = cmd == MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE;
            fence(Ordering::SeqCst);
            let ok = if has_other_holders || sync_core {
                mm::tlb_shootdown::membarrier_current_as_with_sync_core(sync_core)
            } else {
                true
            };
            fence(Ordering::SeqCst);
            if !ok {
                return Err(SyscallError::EAGAIN);
            }
            Ok(0)
        }
        MembarrierAction::BarrierGlobal => {
            fence(Ordering::SeqCst);
            let ok = mm::tlb_shootdown::membarrier_global();
            fence(Ordering::SeqCst);
            if !ok {
                return Err(SyscallError::EAGAIN);
            }
            Ok(0)
        }
        MembarrierAction::BarrierGlobalExpedited => {
            fence(Ordering::SeqCst);
            let ok = mm::tlb_shootdown::membarrier_global_expedited();
            fence(Ordering::SeqCst);
            if !ok {
                return Err(SyscallError::EAGAIN);
            }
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
    let node = u32::from(mm::numa::node_for_cpu(cur_cpu as usize));
    node_cid[0..4].copy_from_slice(&node.to_ne_bytes());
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
        // Linux reports a bad signature only after matching the registered area.
        if proc.rseq_addr == 0 || proc.rseq_addr != rseq_ptr || u32::from(proc.rseq_len) != rseq_len
        {
            return Err(SyscallError::EINVAL);
        }
        if proc.rseq_sig != sig {
            return Err(SyscallError::EPERM);
        }
        proc.rseq_addr = 0;
        proc.rseq_len = 0;
        proc.rseq_sig = 0;
        proc.rseq_last_cpu = u32::MAX;
        proc.rseq_preempt_seq = 0;
        proc.rseq_handled_preempt_seq = 0;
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
    proc.rseq_handled_preempt_seq = proc.rseq_preempt_seq;
    ANY_RSEQ_REGISTERED.store(true, Ordering::Release);
    crate::process::bump_syscall_slow_event_seq();
    Ok(0)
}

/// Failure classification for [`rseq_fixup_user_ip`], distinguishing
/// potentially recoverable user-memory residency faults (when invoked under
/// `IF=0` where demand-paging/swap-in is disabled) from permanent ABI errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RseqFixupError {
    /// User-space copy faulted (may succeed when retried in process context
    /// with interrupts enabled so demand-paging/swap-in can run).
    UserAccessFault,
    /// Invalid or corrupt rseq ABI descriptor, flags, alignment, or signature.
    InvalidAbi,
}

/// Core `rseq` critical-section fixup logic parameterized by user-memory
/// `read_user` and `write_user` closures so unit tests can deterministically
/// inject residency faults at every step (including the abort-signature read)
/// and verify that `rseq.rseq_cs` is NEVER cleared before all descriptor and
/// signature reads and validations succeed (B2-01 / C-B1).
fn rseq_fixup_user_ip_with_io<R, W>(
    rseq_addr: u64,
    rseq_sig: u32,
    cur_cpu: u32,
    user_rip: &mut u64,
    mut read_user: R,
    mut write_user: W,
) -> Result<bool, RseqFixupError>
where
    R: FnMut(u64, &mut [u8]) -> Result<(), ()>,
    W: FnMut(u64, &[u8]) -> Result<(), ()>,
{
    let mut cpu_pair = [0u8; 8];
    cpu_pair[0..4].copy_from_slice(&cur_cpu.to_ne_bytes());
    cpu_pair[4..8].copy_from_slice(&cur_cpu.to_ne_bytes());
    write_user(rseq_addr, &cpu_pair).map_err(|()| RseqFixupError::UserAccessFault)?;
    // Offsets 20 (`node_id`) and 24 (`mm_cid`) fit inside every valid `rseq_len >= 32`.
    let mut node_cid = [0u8; 8];
    node_cid[0..4].copy_from_slice(&0u32.to_ne_bytes());
    node_cid[4..8].copy_from_slice(&cur_cpu.to_ne_bytes());
    write_user(rseq_addr + 20, &node_cid).map_err(|()| RseqFixupError::UserAccessFault)?;

    // Check `rseq.flags` (offset 16): Linux 6.x rejects deprecated/unknown flags.
    let mut rseq_flags_bytes = [0u8; 4];
    read_user(rseq_addr + 16, &mut rseq_flags_bytes)
        .map_err(|()| RseqFixupError::UserAccessFault)?;
    if u32::from_ne_bytes(rseq_flags_bytes) != 0 {
        return Err(RseqFixupError::InvalidAbi);
    }

    let mut cs_ptr_bytes = [0u8; 8];
    read_user(rseq_addr + 8, &mut cs_ptr_bytes).map_err(|()| RseqFixupError::UserAccessFault)?;
    let cs_ptr = u64::from_ne_bytes(cs_ptr_bytes);
    if cs_ptr == 0 {
        return Ok(false);
    }

    if (cs_ptr & 31) != 0 {
        return Err(RseqFixupError::InvalidAbi);
    }
    let cs_end = cs_ptr
        .checked_add(core::mem::size_of::<RseqCs>() as u64)
        .ok_or(RseqFixupError::InvalidAbi)?;
    if !crate::signal_frame::is_canonical_user_addr(cs_ptr)
        || !crate::signal_frame::is_canonical_user_addr(cs_end - 1)
    {
        return Err(RseqFixupError::InvalidAbi);
    }

    let mut cs_raw = [0u8; core::mem::size_of::<RseqCs>()];
    read_user(cs_ptr, &mut cs_raw).map_err(|()| RseqFixupError::UserAccessFault)?;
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

    let decision = evaluate_rseq_cs(&cs, *user_rip).map_err(|()| RseqFixupError::InvalidAbi)?;

    // Validate the abort signature BEFORE clearing `rseq.rseq_cs = 0` so a
    // recoverable IF=0 residency fault on `abort_ip - 4` leaves `rseq_cs`
    // intact for the IF=1 process-context retry (B2-01 / C-B1).
    if let RseqCsDecision::AbortTo(abort_ip) = decision {
        let mut sig_bytes = [0u8; 4];
        read_user(abort_ip - 4, &mut sig_bytes).map_err(|()| RseqFixupError::UserAccessFault)?;
        let found_sig = u32::from_ne_bytes(sig_bytes);
        if found_sig != rseq_sig {
            return Err(RseqFixupError::InvalidAbi);
        }
    }

    // Final fallible user operation: clear `rseq.rseq_cs = 0` (Linux `clear_rseq_cs`).
    // Once this succeeds, RIP redirection below is infallible.
    let zero = [0u8; 8];
    write_user(rseq_addr + 8, &zero).map_err(|()| RseqFixupError::UserAccessFault)?;

    match decision {
        RseqCsDecision::Outside => Ok(false),
        RseqCsDecision::AbortTo(abort_ip) => {
            *user_rip = abort_ip;
            Ok(true)
        }
    }
}

/// Update `rseq` CPU-ID fields and perform critical-section IP abort fixup on
/// signal delivery or CPU migration / preemption.
///
/// Must be invoked with NO spinlocks held (performs faultable usercopy).
/// Returns `Ok(true)` if `*user_rip` was redirected to `abort_ip`, `Ok(false)`
/// if no redirect was needed, or `Err(RseqFixupError)` on user-memory fault or
/// ABI validation failure.
pub(super) fn rseq_fixup_user_ip(
    rseq_addr: u64,
    rseq_sig: u32,
    cur_cpu: u32,
    user_rip: &mut u64,
) -> Result<bool, RseqFixupError> {
    rseq_fixup_user_ip_with_io(
        rseq_addr,
        rseq_sig,
        cur_cpu,
        user_rip,
        |addr, dst| crate::usercopy::copy_from_user_safe(dst, addr as *const u8),
        |addr, src| crate::usercopy::copy_to_user_safe(addr as *mut u8, src),
    )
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
    let (rseq_addr, rseq_sig, snap_preempt_seq) = {
        let proc = proc_arc.lock();
        if proc.rseq_addr == 0
            || (proc.rseq_last_cpu == cur_cpu
                && proc.rseq_preempt_seq == proc.rseq_handled_preempt_seq)
        {
            return;
        }
        (proc.rseq_addr, proc.rseq_sig, proc.rseq_preempt_seq)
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
                    let mut proc = proc_arc.lock();
                    proc.rseq_last_cpu = cur_cpu;
                    proc.rseq_handled_preempt_seq = snap_preempt_seq;
                    return;
                }
                proc.rseq_last_cpu = cur_cpu;
                proc.rseq_handled_preempt_seq = snap_preempt_seq;
                return;
            }
            let mut proc = proc_arc.lock();
            proc.rseq_last_cpu = cur_cpu;
            proc.rseq_handled_preempt_seq = snap_preempt_seq;
        }
        Err(_) => {
            drop(proc_arc);
            crate::process::terminate_group_with_signal_and_halt(pid, 11);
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
        preempt_seq: u16,
        aborted_rip: Option<u64>,
    },
    /// User-space rseq memory access faulted under `IF=0` where demand-paging /
    /// swap-in is disabled; caller must unmask IRQs and retry in process
    /// context via [`try_rseq_fixup_process_ctx`] before treating as fatal.
    ResidencyRetry,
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

/// Non-blocking commit of `proc.rseq_last_cpu = committed_cpu` and
/// `proc.rseq_handled_preempt_seq = preempt_seq` after
/// [`IrqRseqOutcome::CommitPending`] (R9-01).
///
/// Safe under `IF=0`: borrows `&ProcessArc` via `try_with_process_ref` (zero
/// `ProcessArc` clone/drop) + `try_lock`. Returns `Ok(())` when committed (or
/// the process/registration no longer exists), or `Err(())` on transient lock
/// contention.
pub fn try_commit_rseq_last_cpu(
    pid: ProcessId,
    committed_cpu: u32,
    preempt_seq: u16,
) -> Result<(), ()> {
    match crate::process::try_with_process_ref(pid, |proc_arc| {
        let mut proc = proc_arc.try_lock().ok_or(())?;
        if proc.rseq_addr != 0 {
            proc.rseq_last_cpu = committed_cpu;
            proc.rseq_handled_preempt_seq = preempt_seq;
        }
        Ok(())
    }) {
        Some(Some(res)) => res,
        Some(None) => Ok(()),
        None => Err(()),
    }
}

/// Process-context (`IF=1`) `rseq(2)` reconciliation used when
/// [`try_rseq_on_irq_return_detailed`] observed a usercopy fault under `IF=0`
/// (e.g., a swapped-out or demand-paged `rseq` page that can be resolved with
/// interrupts enabled).
///
/// Returns `Ok(Some(new_rip))` if an active critical section was aborted,
/// `Ok(None)` if CPU-ID / preemption state was reconciled without an abort,
/// or `Err(IrqRseqFault)` if user access or ABI validation still failed with
/// interrupts enabled.
pub fn try_rseq_fixup_process_ctx(
    pid: ProcessId,
    user_rip: u64,
) -> Result<Option<u64>, IrqRseqFault> {
    try_rseq_fixup_process_ctx_forced(pid, user_rip, false)
}

/// Process-context (`IF=1`) `rseq(2)` reconciliation with optional forced
/// execution regardless of `(rseq_last_cpu, rseq_preempt_seq)` equality.
///
/// `force_reconcile == true` is required when IRQ-return signal delivery hit a
/// recoverable `UserAccessFault` on a task that stayed on the same CPU with no
/// intervening context switch (B2-02 / C-M6).
pub fn try_rseq_fixup_process_ctx_forced(
    pid: ProcessId,
    mut user_rip: u64,
    force_reconcile: bool,
) -> Result<Option<u64>, IrqRseqFault> {
    if !ANY_RSEQ_REGISTERED.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let Some(proc_arc) = get_process(pid) else {
        return Ok(None);
    };
    let cur_cpu = current_rseq_cpu_id();
    let (rseq_addr, rseq_sig, snap_preempt_seq) = {
        let proc = proc_arc.lock();
        if proc.rseq_addr == 0
            || (!force_reconcile
                && proc.rseq_last_cpu == cur_cpu
                && proc.rseq_preempt_seq == proc.rseq_handled_preempt_seq)
            || proc.exec_in_progress
            || proc.pending_kill.load(Ordering::Acquire)
        {
            return Ok(None);
        }
        (proc.rseq_addr, proc.rseq_sig, proc.rseq_preempt_seq)
    };
    let aborted = match rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, &mut user_rip) {
        Ok(aborted) => aborted,
        Err(_) => return Err(IrqRseqFault(pid)),
    };
    let mut proc = proc_arc.lock();
    if proc.rseq_addr != 0 {
        proc.rseq_last_cpu = cur_cpu;
        proc.rseq_handled_preempt_seq = snap_preempt_seq;
    }
    Ok(aborted.then_some(user_rip))
}

/// Non-blocking IRQ-return `rseq(2)` hook distinguishing pre-fixup contention,
/// post-fixup `rseq_last_cpu` commit contention, recoverable residency fault,
/// abort, and permanent ABI fault (R8-02 / R9-01 / B-06 / B-07).
///
/// Uses an all-`try_lock` call graph (safe under `IF=0`) and short-circuits
/// with a single relaxed atomic load when no thread has registered `rseq`.
pub fn try_rseq_on_irq_return_detailed(pid: ProcessId, mut user_rip: u64) -> IrqRseqOutcome {
    if !ANY_RSEQ_REGISTERED.load(Ordering::Relaxed) {
        return IrqRseqOutcome::NoAction;
    }
    let cur_cpu = current_rseq_cpu_id();
    let (rseq_addr, rseq_sig, snap_preempt_seq) =
        match crate::process::try_with_process_ref(pid, |proc_arc| {
            let Some(proc) = proc_arc.try_lock() else {
                return Err(());
            };
            if proc.rseq_addr == 0
                || (proc.rseq_last_cpu == cur_cpu
                    && proc.rseq_preempt_seq == proc.rseq_handled_preempt_seq)
                || proc.exec_in_progress
                || proc.pending_kill.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            Ok(Some((proc.rseq_addr, proc.rseq_sig, proc.rseq_preempt_seq)))
        }) {
            None => return IrqRseqOutcome::Contended,
            Some(None) => return IrqRseqOutcome::NoAction,
            Some(Some(Err(()))) => return IrqRseqOutcome::Contended,
            Some(Some(Ok(None))) => return IrqRseqOutcome::NoAction,
            Some(Some(Ok(Some(info)))) => info,
        };
    let aborted = match rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, &mut user_rip) {
        Ok(aborted) => aborted,
        Err(RseqFixupError::UserAccessFault) => return IrqRseqOutcome::ResidencyRetry,
        Err(RseqFixupError::InvalidAbi) => return IrqRseqOutcome::Fault(IrqRseqFault(pid)),
    };
    if try_commit_rseq_last_cpu(pid, cur_cpu, snap_preempt_seq).is_ok() {
        if aborted {
            IrqRseqOutcome::Aborted(user_rip)
        } else {
            IrqRseqOutcome::NoAction
        }
    } else {
        IrqRseqOutcome::CommitPending {
            pid,
            committed_cpu: cur_cpu,
            preempt_seq: snap_preempt_seq,
            aborted_rip: aborted.then_some(user_rip),
        }
    }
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
        IrqRseqOutcome::NoAction | IrqRseqOutcome::Contended | IrqRseqOutcome::ResidencyRetry => {
            Ok(None)
        }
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
        // GLOBAL works without prior registration; GLOBAL_EXPEDITED requires
        // explicit prior REGISTER_GLOBAL_EXPEDITED (#450 kc-syscall-core-3).
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_GLOBAL, 0, &mut state),
            Ok(MembarrierAction::BarrierGlobal)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, &mut state),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::Registered)
        );
        assert_eq!(
            validate_and_apply_membarrier(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, &mut state),
            Ok(MembarrierAction::BarrierGlobalExpedited)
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
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn rseq_unregister_errno_precedence_and_state() {
        use crate::process::{self, Process, ProcessNameSnapshot};
        use SyscallError::{EBUSY, EINVAL, EPERM};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("rseq-test", "");
        let pcb = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, pcb.clone());
        let _restore = RestorePid(pid, current_pid(), pcb.clone());
        process::set_current_pid(Some(pid));

        let state = || {
            let p = pcb.lock();
            (p.rseq_addr, p.rseq_len, p.rseq_sig, p.rseq_last_cpu)
        };
        let empty = (0, 0, 0, u32::MAX);
        let addr = 0x4000_0000;
        let len = ORIG_RSEQ_SIZE;
        let unregister = RSEQ_FLAG_UNREGISTER;
        let signature = 0x5305_3053;

        // Even a request matching the empty address and length has no registration.
        for sig in [0, signature] {
            assert_eq!(sys_rseq(0, 0, unregister, sig), Err(EINVAL));
            assert_eq!(state(), empty);
        }

        for (sig, wrong) in [
            (signature, 0),
            (0, signature),
            (signature, signature ^ (1 << 31)),
        ] {
            // Seed the PCB directly because initial registration needs a user address space.
            {
                let mut p = pcb.lock();
                p.rseq_addr = addr;
                p.rseq_len = len as u16;
                p.rseq_sig = sig;
                p.rseq_last_cpu = 7;
            }
            let registered = state();
            for (ptr, size, flags, supplied, error) in [
                (addr + 32, len, unregister, sig, EINVAL),
                (addr + 32, len, unregister, wrong, EINVAL),
                (addr, len + 8, unregister, sig, EINVAL),
                (addr, len + 8, unregister, wrong, EINVAL),
                (addr, len + 0x1_0000, unregister, wrong, EINVAL),
                (addr, len, unregister | 2, wrong, EINVAL),
                (addr, len, unregister | 2, sig, EINVAL),
                (addr, len, 0, wrong, EINVAL),
                (addr, len, 0, sig, EBUSY),
                (addr, len, unregister, wrong, EPERM),
            ] {
                assert_eq!(
                    sys_rseq(ptr, size, flags, supplied),
                    Err(error),
                    "ptr={ptr:#x}, len={size}, flags={flags}, sig={sig:#x}, supplied={supplied:#x}"
                );
                assert_eq!(state(), registered);
            }

            assert_eq!(sys_rseq(addr, len, unregister, sig), Ok(0));
            assert_eq!(state(), empty);
            assert_eq!(sys_rseq(addr, len, unregister, sig), Err(EINVAL));
            assert_eq!(state(), empty);
        }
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

    #[test]
    fn same_cpu_rseq_preemption_triggers_reconciliation_and_commit_tracks_seq() {
        extern crate std;
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

        struct RseqFixture {
            pid: Option<ProcessId>,
            saved_any: bool,
        }
        impl Drop for RseqFixture {
            fn drop(&mut self) {
                let removed = self.pid.and_then(|pid| {
                    let mut table = PROCESS_TABLE.lock();
                    if pid < table.len() {
                        table[pid].take()
                    } else {
                        None
                    }
                });
                drop(removed);
                ANY_RSEQ_REGISTERED.store(self.saved_any, Ordering::Release);
            }
        }

        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let saved_any = ANY_RSEQ_REGISTERED.swap(true, Ordering::AcqRel);
        // Install RAII guard IMMEDIATELY after mutating global state so any
        // fallible slot reservation or PCB allocation panic still restores
        // `ANY_RSEQ_REGISTERED` (C-m2).
        let mut fixture = RseqFixture {
            pid: None,
            saved_any,
        };

        let [pid] = crate::process::reserve_test_pids::<1>();
        fixture.pid = Some(pid);
        let pcb = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("rseq_samecpu", ""),
            120,
        )
        .expect("rseq test pcb");
        {
            let mut proc = pcb.lock();
            proc.rseq_addr = 0x4000_0000;
            proc.rseq_len = 32;
            proc.rseq_sig = 0x5305_3053;
            // Same CPU (0 == current_rseq_cpu_id() in host_harness), no preemption yet.
            proc.rseq_last_cpu = current_rseq_cpu_id();
            proc.rseq_preempt_seq = 1;
            proc.rseq_handled_preempt_seq = 1;
        }
        let prev_placeholder = {
            let mut table = PROCESS_TABLE.lock();
            table[pid].replace(pcb)
        };
        drop(prev_placeholder);

        let run_uncontended = |rip: u64| {
            crate::retry_hosted_contention(|| match try_rseq_on_irq_return_detailed(pid, rip) {
                IrqRseqOutcome::Contended => None,
                other => Some(other),
            })
        };

        // 1. Same CPU with matching handled_preempt_seq -> NoAction.
        assert!(matches!(
            run_uncontended(0x40_1004),
            IrqRseqOutcome::NoAction
        ));

        // 2. Forced process-context reconciliation (used by signal-time residency
        //    retry, B2-02 / C-M6) MUST NOT skip even when CPU and seq match!
        //    In host_harness usercopy fails on unmapped 0x4000_0000 -> Err(IrqRseqFault(pid)),
        //    whereas unforced returns Ok(None).
        assert!(matches!(
            try_rseq_fixup_process_ctx(pid, 0x40_1004),
            Ok(None)
        ));
        assert!(matches!(
            try_rseq_fixup_process_ctx_forced(pid, 0x40_1004, true),
            Err(IrqRseqFault(p)) if p == pid
        ));

        // 3. Same-CPU context switch-out bumps rseq_preempt_seq -> MUST NOT skip!
        //    In host_harness usercopy faults on unmapped 0x4000_0000, classifying
        //    under IF=0 as `ResidencyRetry` (B-06) rather than immediate ABI fault.
        {
            let pcb = crate::process::get_process(pid).expect("pcb present");
            pcb.lock().rseq_preempt_seq = 2;
        }
        assert!(matches!(
            run_uncontended(0x40_1004),
            IrqRseqOutcome::ResidencyRetry
        ));

        // 4. Committing seq 2 updates rseq_handled_preempt_seq and restores NoAction.
        crate::retry_hosted_contention(|| {
            try_commit_rseq_last_cpu(pid, current_rseq_cpu_id(), 2).ok()
        });
        assert!(matches!(
            run_uncontended(0x40_1004),
            IrqRseqOutcome::NoAction
        ));
    }

    #[test]
    fn rseq_signature_residency_fault_preserves_rseq_cs_for_retry_and_rejects_bad_sig() {
        // B2-01 / C-B1 regression: a recoverable UserAccessFault reading the
        // abort signature at `abort_ip - 4` MUST leave `rseq.rseq_cs` intact
        // so the subsequent IF=1 process-context retry observes `rseq_cs != 0`,
        // validates the signature, clears `rseq_cs = 0`, and redirects `rip`.
        const RSEQ_ADDR: u64 = 0x4000_1000;
        const CS_ADDR: u64 = 0x4000_2000; // 32-byte aligned
        const START_IP: u64 = 0x4000_3000;
        const ABORT_IP: u64 = 0x4000_3100;
        const SIG: u32 = 0x5305_3053;

        let rseq_mem = core::cell::RefCell::new([0u8; 32]);
        {
            let mut m = rseq_mem.borrow_mut();
            m[0..4].copy_from_slice(&0x1111_1111u32.to_ne_bytes());
            m[4..8].copy_from_slice(&0x2222_2222u32.to_ne_bytes());
            m[8..16].copy_from_slice(&CS_ADDR.to_ne_bytes());
            m[20..24].copy_from_slice(&0xDEAD_BEEFu32.to_ne_bytes());
            m[24..28].copy_from_slice(&99u32.to_ne_bytes());
        }

        let mut cs_mem = [0u8; 32];
        cs_mem[8..16].copy_from_slice(&START_IP.to_ne_bytes());
        cs_mem[16..24].copy_from_slice(&0x40u64.to_ne_bytes());
        cs_mem[24..32].copy_from_slice(&ABORT_IP.to_ne_bytes());

        let mut sig_mem = SIG.to_ne_bytes();

        // Phase 1 (IF=0): signature page nonresident -> UserAccessFault;
        // `rseq.rseq_cs` MUST NOT have been cleared!
        let mut rip = START_IP + 0x10;
        let res1 = rseq_fixup_user_ip_with_io(
            RSEQ_ADDR,
            SIG,
            2,
            &mut rip,
            |addr, dst| {
                if addr >= RSEQ_ADDR && addr + dst.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    dst.copy_from_slice(&rseq_mem.borrow()[off..off + dst.len()]);
                    Ok(())
                } else if addr == CS_ADDR && dst.len() == 32 {
                    dst.copy_from_slice(&cs_mem);
                    Ok(())
                } else if addr == ABORT_IP - 4 {
                    // Simulated nonresident abort-signature page under IF=0!
                    Err(())
                } else {
                    Err(())
                }
            },
            |addr, src| {
                if addr >= RSEQ_ADDR && addr + src.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    rseq_mem.borrow_mut()[off..off + src.len()].copy_from_slice(src);
                    Ok(())
                } else {
                    Err(())
                }
            },
        );
        assert_eq!(res1, Err(RseqFixupError::UserAccessFault));
        assert_eq!(
            rip,
            START_IP + 0x10,
            "RIP must be unchanged on residency fault"
        );
        assert_eq!(
            u64::from_ne_bytes(rseq_mem.borrow()[8..16].try_into().unwrap()),
            CS_ADDR,
            "rseq.rseq_cs MUST stay intact when signature read faults"
        );

        // Phase 2 (IF=1 retry): signature page now resident -> aborts cleanly
        // to `ABORT_IP` and clears `rseq.rseq_cs = 0`.
        let res2 = rseq_fixup_user_ip_with_io(
            RSEQ_ADDR,
            SIG,
            2,
            &mut rip,
            |addr, dst| {
                if addr >= RSEQ_ADDR && addr + dst.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    dst.copy_from_slice(&rseq_mem.borrow()[off..off + dst.len()]);
                    Ok(())
                } else if addr == CS_ADDR && dst.len() == 32 {
                    dst.copy_from_slice(&cs_mem);
                    Ok(())
                } else if addr == ABORT_IP - 4 && dst.len() == 4 {
                    dst.copy_from_slice(&sig_mem);
                    Ok(())
                } else {
                    Err(())
                }
            },
            |addr, src| {
                if addr >= RSEQ_ADDR && addr + src.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    rseq_mem.borrow_mut()[off..off + src.len()].copy_from_slice(src);
                    Ok(())
                } else {
                    Err(())
                }
            },
        );
        assert_eq!(res2, Ok(true));
        assert_eq!(rip, ABORT_IP);
        {
            let m = rseq_mem.borrow();
            assert_eq!(
                u32::from_ne_bytes(m[0..4].try_into().unwrap()),
                2,
                "cpu_id_start"
            );
            assert_eq!(u32::from_ne_bytes(m[4..8].try_into().unwrap()), 2, "cpu_id");
            assert_eq!(
                u64::from_ne_bytes(m[8..16].try_into().unwrap()),
                0,
                "rseq_cs cleared"
            );
            assert_eq!(
                u32::from_ne_bytes(m[20..24].try_into().unwrap()),
                0,
                "node_id"
            );
            assert_eq!(
                u32::from_ne_bytes(m[24..28].try_into().unwrap()),
                2,
                "mm_cid"
            );
        }

        // Phase 3: permanently wrong signature -> `InvalidAbi` (fatal SIGSEGV)
        // without clearing `rseq_cs` or mutating `rip`.
        rseq_mem.borrow_mut()[8..16].copy_from_slice(&CS_ADDR.to_ne_bytes());
        sig_mem = (SIG ^ 0xDEAD).to_ne_bytes();
        let mut rip3 = START_IP + 0x10;
        let res3 = rseq_fixup_user_ip_with_io(
            RSEQ_ADDR,
            SIG,
            2,
            &mut rip3,
            |addr, dst| {
                if addr >= RSEQ_ADDR && addr + dst.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    dst.copy_from_slice(&rseq_mem.borrow()[off..off + dst.len()]);
                    Ok(())
                } else if addr == CS_ADDR && dst.len() == 32 {
                    dst.copy_from_slice(&cs_mem);
                    Ok(())
                } else if addr == ABORT_IP - 4 && dst.len() == 4 {
                    dst.copy_from_slice(&sig_mem);
                    Ok(())
                } else {
                    Err(())
                }
            },
            |addr, src| {
                if addr >= RSEQ_ADDR && addr + src.len() as u64 <= RSEQ_ADDR + 32 {
                    let off = (addr - RSEQ_ADDR) as usize;
                    rseq_mem.borrow_mut()[off..off + src.len()].copy_from_slice(src);
                    Ok(())
                } else {
                    Err(())
                }
            },
        );
        assert_eq!(res3, Err(RseqFixupError::InvalidAbi));
        assert_eq!(rip3, START_IP + 0x10);
    }

    #[test]
    fn kc_syscall_core_3_membarrier_barrier_only_ipi_and_global_expedited_registration() {
        use crate::process::{Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let pid = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let slot = (980..1024)
                .find(|&p| table.get(p).is_none_or(Option::is_none))
                .expect("unused pid slot");
            if table.len() <= slot {
                let missing = slot + 1 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() <= slot {
                    table.push_reserved(None).unwrap();
                }
            }
            let proc_arc = Process::try_new_pcb(
                slot,
                0,
                ProcessNameSnapshot::from_parts("membarrier-test", ""),
                120,
            )
            .expect("pcb");
            table[slot] = Some(proc_arc);
            slot
        };

        struct Cleanup {
            prev_pid: Option<ProcessId>,
            pid: ProcessId,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev_pid);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = None;
                }
            }
        }
        let _cleanup = Cleanup {
            prev_pid: current_pid(),
            pid,
        };
        crate::process::set_current_pid(Some(pid));

        let flushes_before = mm::tlb_shootdown::get_stats().full_flushes;
        let (barriers_before, _) = mm::tlb_shootdown::membarrier_stats();

        // GLOBAL succeeds without prior registration and never increments STATS_FULL_FLUSHES.
        assert_eq!(sys_membarrier(MEMBARRIER_CMD_GLOBAL, 0, 0), Ok(0));

        // GLOBAL_EXPEDITED MUST fail with EPERM before REGISTER_GLOBAL_EXPEDITED.
        assert_eq!(
            sys_membarrier(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, 0),
            Err(SyscallError::EPERM)
        );

        // Register GLOBAL_EXPEDITED, then GLOBAL_EXPEDITED MUST succeed.
        let epoch_before = mm::tlb_shootdown::membarrier_global_reg_epoch();
        assert_eq!(
            sys_membarrier(MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED, 0, 0),
            Ok(0)
        );
        assert_ne!(
            mm::tlb_shootdown::membarrier_global_reg_epoch(),
            epoch_before
        );
        assert_eq!(sys_membarrier(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, 0), Ok(0));

        // Register PRIVATE_EXPEDITED and execute it (simulate shared mm via extra Arc clone).
        assert_eq!(
            sys_membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0),
            Ok(0)
        );
        let pinned_mm = Arc::clone(&get_process(pid).unwrap().lock().mm);
        assert_eq!(
            sys_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0),
            Ok(0)
        );
        drop(pinned_mm);

        // None of GLOBAL, GLOBAL_EXPEDITED, or PRIVATE_EXPEDITED may cause a TLB full flush.
        assert_eq!(
            mm::tlb_shootdown::get_stats().full_flushes,
            flushes_before,
            "membarrier must use barrier-only IPI and never increment STATS_FULL_FLUSHES"
        );
        let (barriers_after, _) = mm::tlb_shootdown::membarrier_stats();
        assert!(
            barriers_after >= barriers_before + 3,
            "membarrier must execute via dedicated barrier path"
        );
    }
}
