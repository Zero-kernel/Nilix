//! Syscall family module: `signal` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

/// Bad frame termination is a signal outcome, not `_exit(139)`. Preserve that
/// distinction for wait4/waitid, including a faulting non-leader whose parent
/// waits on the retained group leader. Never hold two PCB locks or retain an
/// Arc on the abandoned syscall stack across the no-return teardown.
fn terminate_bad_signal_frame(pid: ProcessId) -> ! {
    if let Some(current) = get_process(pid) {
        let (leader_pid, group) = {
            let mut process = current.lock();
            process.term_sig = crate::signal::Signal::SIGSEGV.as_u8();
            (process.tgid, Arc::clone(&process.thread_group))
        };
        drop(current);
        if leader_pid != pid {
            if let Some(leader) = get_process(leader_pid) {
                let mut process = leader.lock();
                // Numeric PIDs alone are not authority after exit/reuse.
                if Arc::ptr_eq(&process.thread_group, &group) {
                    process.term_sig = crate::signal::Signal::SIGSEGV.as_u8();
                }
            }
        }
        drop(group);
    }
    crate::process::terminate_group_self_and_halt(pid, 139)
}

/// sys_kill - 发送信号给进程
///
/// # Arguments
///
/// * `pid` - 目标进程 ID (namespace-local PID as seen by caller)
/// * `sig` - 信号编号（1-64）
///
/// # Returns
///
/// 成功返回 0，失败返回错误码
///
/// # Permission Model (Z-9 fix: POSIX-compliant UID/EUID checks)
///
/// POSIX permission rules for kill():
/// - CAP_KILL and namespace ADMIN grants are scoped to the target user namespace.
/// - 进程可以向自己发送任意信号
/// - sender.uid == target.uid
/// - sender.euid == target.uid
/// - PID 1 (init) 受保护，只有自己能向自己发信号
///
/// PID Namespace: The pid parameter is interpreted as a namespace-local PID.
/// It is translated to a global PID using the caller's owning namespace.
/// How a kill-family syscall addresses its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KillTarget {
    /// kill(2): process-directed; a thread group picks the receiving member.
    Process,
    /// tkill(2): exactly the named thread.
    Thread,
    /// tgkill(2): exactly the named thread, which must belong to this
    /// thread group (namespace-local id).
    ThreadInGroup(ProcessId),
}

/// Zero-PCB-lock fast path for `kill(self, blocked_sig)` when the caller holds
/// a validated `FastLeafSlot` with `all_sigactions_dfl`, `tg_ptr != 0`, and
/// `(blocked & signal.bit()) != 0`. Directly enqueues into `ThreadGroup` with
/// zero `Process.lock()` and zero `credentials` lock.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_kill_self_blocked_direct(
    tg_ptr: usize,
    _visible_pid: u64,
    _sender_uid: u32,
    sig: i32,
    blocked: u64,
) -> Option<(SyscallResult, bool)> {
    use crate::signal::{uncatchable_mask, Signal};
    if sig <= 0 || tg_ptr == 0 || !lsm::is_permissive_noop() {
        return None;
    }
    let signal = match Signal::from_raw(sig) {
        Ok(s) => s,
        Err(e) => return Some((Err(e.into()), true)),
    };
    if signal.is_realtime()
        || (uncatchable_mask() & signal.bit()) != 0
        || signal.is_stop()
        || signal.is_continue()
        || matches!(signal.as_u8(), 17 | 18 | 23 | 28)
        || (blocked & signal.bit()) == 0
    {
        return None;
    }
    let tg = unsafe { &*(tg_ptr as *const crate::process::ThreadGroup) };
    // Zero-PCB-lock fast path handles already-pending coalesced standard signals
    // (which consume zero additional `RLIMIT_SIGPENDING` quota); fresh enqueues
    // fall through to `sys_kill_self_blocked_fast_on_cpu` for exact UID rlimit
    // accounting.
    if (tg.shared_pending() & signal.bit()) == 0 {
        return None;
    }
    if crate::event_fd::has_active_signalfd_waiters() {
        crate::event_fd::notify_signalfds_for_signal(signal);
    }
    Some((Ok(0), true))
}

/// Fast path for `kill(self, unblocked_sig)` when the signal has a custom
/// persistent user handler on a clean single-threaded non-traced task.
/// Bypasses `PROCESS_TABLE.read()`, `Arc::clone`/`drop`, `rt_sigqueue` push/pop,
/// and `syscall_dispatcher_full`, using `CURRENT_TASK_PROC_CACHE` for 2 PCB
/// locks + 1 `sigactions` lock total.
#[inline(never)]
pub(super) fn try_dispatch_kill_self_handler_fast(
    cpu: usize,
    pid: ProcessId,
    args: &[u64; 6],
) -> Option<i64> {
    use crate::signal::{
        resolve_disposition, uncatchable_mask, Disposition, SigInfo, Signal, SI_USER,
    };
    let target_pid = args[0] as i32;
    let sig = args[1] as i32;
    if target_pid <= 0 || sig <= 0 || !lsm::is_permissive_noop() {
        return None;
    }
    let signal = Signal::from_raw(sig).ok()?;
    if (uncatchable_mask() & signal.bit()) != 0 || signal.is_stop() || signal.is_continue() {
        return None;
    }
    set_syscall_frame_owner(pid);
    let (entry_fp, entry_owner) = current_syscall_frame_binding();
    if !is_valid_frame_binding(entry_fp, entry_owner, pid) {
        return None;
    }

    // Lock #1: validate clean single-threaded task + resolve handler disposition.
    let snap = crate::process::try_with_current_task_proc_locked_on_cpu(cpu, pid, |proc| {
        if !proc.signal_frames.is_empty() {
            let user_rsp = unsafe { (*(entry_fp as *const SyscallFrame)).rsp };
            if proc.signal_frames.retire_unwound(user_rsp) > 0 {
                crate::probes::sync_uprobe_steps_sig_depth(
                    proc.pid,
                    proc.signal_frames.depth(),
                    None,
                );
            }
        }
        if proc.pending_kill.load(AtomicOrdering::Acquire)
            || proc.exec_handoff.is_some()
            || proc.exec_in_progress
            || proc.tracer_pid.is_some()
            || proc.ptrace_restart_deadline.is_some()
            || proc.ptrace_interrupt_restart
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.has_seccomp_or_pledge.load(AtomicOrdering::Acquire)
            || proc.thread_group.members() > 1
            || proc.tgid != pid
            || !proc.signal_frames.is_empty()
            || proc.rseq_addr != 0
            || proc.poll_restore_blocked.is_some()
            || proc.pending_bits() != 0
            || proc.ptrace_pending_bits() != 0
            || (proc.blocked & signal.bit()) != 0
        {
            return None;
        }
        let ns_tid =
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(pid);
        if target_pid as ProcessId != ns_tid {
            return None;
        }
        let (handler, sa_flags, sa_mask, restorer) = {
            let actions = proc.sigactions.lock();
            match resolve_disposition(&actions, signal) {
                Disposition::Handler {
                    handler,
                    flags,
                    mask,
                } if (flags & crate::signal::SA_RESETHAND) == 0 => (
                    handler,
                    flags,
                    mask,
                    actions[(signal.as_u8() - 1) as usize].restorer,
                ),
                _ => return None,
            }
        };
        let creds = proc.try_credentials_read()?;
        let uid = creds.uid;
        let (audit_uid, audit_gid, audit_user_ns_id) =
            crate::process::host_audit_ids_from_creds(&creds, &proc.user_ns);
        drop(creds);
        proc.saved_frame_ptr = entry_fp;
        proc.saved_frame_owner = entry_owner;
        let visible_pid = if proc.ns_tgid != 0 {
            proc.ns_tgid
        } else {
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(proc.tgid)
        };
        let stack_floor_committed = proc
            .mm
            .try_lock()
            .map(|m| m.stack_floor_committed as u64)
            .unwrap_or_else(crate::elf_loader::user_stack_mapped_floor);
        Some((
            handler,
            sa_flags,
            sa_mask,
            restorer,
            uid,
            audit_uid,
            audit_gid,
            audit_user_ns_id,
            proc.tgid,
            visible_pid,
            proc.sigaltstack,
            proc.blocked,
            proc.ptrace_irq_rip_rflags.rip_rflags(),
            stack_floor_committed,
            !proc.signal_frames.has_heap_state(),
        ))
    })??;

    let (
        handler,
        sa_flags,
        sa_mask,
        restorer,
        uid,
        audit_uid,
        audit_gid,
        audit_user_ns_id,
        tgid,
        visible_pid,
        altstack,
        old_blocked,
        syscall_overlay,
        stack_floor_committed,
        needs_frame_state,
    ) = snap;

    // Unlocked Phase 2: stage context + in-place xsave64 into 64B-aligned sigframe.
    let mut staged = crate::signal_frame::AlignedSigframe::uninit();
    let ctx = unsafe {
        let frame = &*(entry_fp as *const SyscallFrame);
        let (interrupted_rip, interrupted_rflags) =
            syscall_overlay.unwrap_or((frame.rcx, frame.r11));
        let fp_dst = crate::signal_frame::AlignedSigframe::fpstate_ptr_uninit(&mut staged);
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        {
            crate::fpu::save_fpu_state_syscall(fp_dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
        {
            let fx_src = (entry_fp as usize + helpers::SYSCALL_FRAME_BYTES) as *const u8;
            // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
            core::ptr::copy_nonoverlapping(fx_src, fp_dst, crate::signal_frame::FXSAVE_SIZE);
        }
        crate::signal_frame::sanitize_fxsave_for_export(
            &mut *(fp_dst as *mut [u8; crate::signal_frame::FXSAVE_SIZE]),
        );
        crate::signal_frame::SavedUserContext {
            rax: 0, // kill(self, sig) returns 0 to the interrupted context
            rbx: frame.rbx,
            rcx: frame.rcx,
            rdx: frame.rdx,
            rsi: frame.rsi,
            rdi: frame.rdi,
            rbp: frame.rbp,
            rsp: frame.rsp,
            r8: frame.r8,
            r9: frame.r9,
            r10: frame.r10,
            r11: frame.r11,
            r12: frame.r12,
            r13: frame.r13,
            r14: frame.r14,
            r15: frame.r15,
            rip: interrupted_rip,
            rflags: interrupted_rflags,
        }
    };

    let (target_rsp, skip_red_zone, stack) =
        if let Some(alt) = choose_altstack_target(ctx.rsp, sa_flags, altstack) {
            alt
        } else {
            let main = main_sigframe_stack(ctx.rsp)?;
            (ctx.rsp, true, main)
        };
    let layout = match crate::signal_frame::compute_sigframe_layout_with_redzone(
        target_rsp,
        stack.layout_floor(target_rsp),
        skip_red_zone,
    ) {
        Ok(l) => l,
        Err(_) => terminate_bad_signal_frame(pid),
    };
    if stack.needs_main_stack_backing(layout.frame_base, stack_floor_committed) {
        return None;
    }
    let siginfo = SigInfo::from_sender(signal, SI_USER, visible_pid as i32, uid);
    let buf: &mut [u8; crate::signal_frame::SIGFRAME_SIZE] =
        unsafe { &mut *(core::ptr::addr_of_mut!((*staged.as_mut_ptr()).bytes)) };
    if crate::signal_frame::assemble_sigframe_header_with_inplace_fp(
        &layout,
        &ctx,
        &siginfo,
        altstack.as_stack_t_fields(ctx.rsp),
        old_blocked,
        handler,
        restorer,
        buf,
    )
    .is_err()
    {
        terminate_bad_signal_frame(pid);
    }
    if copy_to_user(layout.frame_base as *mut u8, buf).is_err() {
        terminate_bad_signal_frame(pid);
    }

    let mut staged_frame_state = needs_frame_state
        .then(crate::signal_frame::try_alloc_signal_frame_state)
        .flatten();
    let mut unused_frame_state = None;

    // Lock #2: single-lock commit with race re-validation.
    let committed = crate::process::with_current_process_locked(pid, |proc| {
        if proc.saved_frame_ptr != entry_fp
            || proc.saved_frame_owner != pid as u64
            || !proc.signal_frames.is_empty()
            || proc.pending_kill.load(AtomicOrdering::Acquire)
            || proc.exec_handoff.is_some()
            || proc.exec_in_progress
            || proc.tracer_pid.is_some()
            || proc.thread_group.members() > 1
            || proc.blocked != old_blocked
            || proc.pending_bits() != 0
            || proc.ptrace_pending_bits() != 0
        {
            return false;
        }
        unsafe {
            let frame = &mut *(entry_fp as *mut SyscallFrame);
            frame.rcx = handler;
            frame.rsp = layout.frame_base;
            frame.rdi = signal.as_u8() as u64;
            frame.rsi = layout.siginfo_va;
            frame.rdx = layout.uc_va;
            frame.r11 = crate::signal_frame::sanitize_user_rflags(ctx.rflags);
            reset_syscall_handler_fpu_locked(proc, entry_fp);
        }
        proc.ptrace_irq_rip_rflags.clear();
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        let mut newmask = old_blocked | sa_mask;
        if sa_flags & crate::signal::SA_NODEFER == 0 {
            newmask |= signal.bit();
        }
        let frame_rec = build_signal_frame_record_locked(
            ctx.rsp,
            layout.frame_base,
            target_rsp,
            skip_red_zone,
            stack,
            proc,
            true,
        );
        proc.blocked = newmask & !uncatchable_mask();
        if proc.sigaltstack.is_autodisarm() {
            proc.sigaltstack = crate::signal::SigAltStack::disabled();
        }
        if let Some(boxed) = staged_frame_state.take() {
            unused_frame_state = proc.signal_frames.install_heap_state(boxed);
        }
        let (sig_depth_before, sig_depth_after) = proc.signal_frames.push(ctx.rsp, frame_rec);
        crate::probes::on_signal_frame_push(proc.pid, sig_depth_before, sig_depth_after);
        proc.bump_task_slow_event_seq();
        true
    })?;
    drop(unused_frame_state);
    drop(staged_frame_state);
    if !committed {
        return None;
    }

    let clean_args = super::mask_audited_syscall_args(62, *args);
    let _ = audit::emit_syscall_fast_in_user_ns(
        62,
        &clean_args,
        false,
        AuditOutcome::Success,
        0,
        tgid as u32,
        audit_uid,
        audit_gid,
        audit_user_ns_id,
        crate::time::get_ticks(),
    );
    if !crate::scheduler_hook::syscall_return_is_idle_gs_fast() {
        crate::scheduler_hook::reschedule_if_needed_syscall_return();
    }
    trace::increment_syscall_entry_and_exit_on_cpu(current_cpu_id());
    Some(0)
}

/// Fast path for `rt_sigreturn(15)` on a clean single-threaded non-traced task
/// currently inside a signal handler. Uses `CURRENT_TASK_PROC_CACHE` (zero
/// `PROCESS_TABLE.read()`, zero `Arc::clone`/`drop`, 2 PCB locks total).
#[inline(never)]
pub(super) fn try_dispatch_rt_sigreturn_fast(
    cpu: usize,
    pid: ProcessId,
) -> Option<(i64, Option<u64>)> {
    if !lsm::is_permissive_noop() {
        return None;
    }
    set_syscall_frame_owner(pid);
    let (entry_fp, entry_owner) = current_syscall_frame_binding();
    if !is_valid_frame_binding(entry_fp, entry_owner, pid) {
        return None;
    }

    // Lock #1: verify clean single-threaded handler-active task and bind frame.
    let ok = crate::process::try_with_current_task_proc_locked_on_cpu(cpu, pid, |proc| {
        if !proc.signal_frames.is_empty() {
            let user_rsp = unsafe { (*(entry_fp as *const SyscallFrame)).rsp };
            if proc.signal_frames.retire_unwound(user_rsp) > 0 {
                crate::probes::sync_uprobe_steps_sig_depth(
                    proc.pid,
                    proc.signal_frames.depth(),
                    None,
                );
            }
        }
        if proc.signal_frames.is_empty()
            || proc.pending_kill.load(AtomicOrdering::Acquire)
            || proc.exec_handoff.is_some()
            || proc.exec_in_progress
            || proc.tracer_pid.is_some()
            || proc.ptrace_restart_deadline.is_some()
            || proc.ptrace_interrupt_restart
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.has_seccomp_or_pledge.load(AtomicOrdering::Acquire)
            || proc.thread_group.members() > 1
            || proc.rseq_addr != 0
            || proc.poll_restore_blocked.is_some()
        {
            return false;
        }
        proc.saved_frame_ptr = entry_fp;
        proc.saved_frame_owner = entry_owner;
        true
    })?;
    if !ok {
        return None;
    }

    // Unlocked Phase 2: identical SROP-validated restore as `sys_rt_sigreturn`.
    static CACHED_FAST_MXCSR_MASK: core::sync::atomic::AtomicU32 =
        core::sync::atomic::AtomicU32::new(u32::MAX);
    let cached_mask = CACHED_FAST_MXCSR_MASK.load(AtomicOrdering::Relaxed);
    let (uc_va, cpu_mxcsr_mask) = unsafe {
        let frame = &*(entry_fp as *const SyscallFrame);
        let rsp = frame.rsp;
        if cached_mask != u32::MAX {
            (rsp, cached_mask)
        } else {
            let fx_ptr = (entry_fp as usize + helpers::SYSCALL_FRAME_BYTES) as *mut u8;
            #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
            crate::fpu::save_fpu_state_syscall(fx_ptr);
            let fx = &*(fx_ptr as *const [u8; crate::fpu::FPU_STATE_SIZE]);
            let mask = u32::from_ne_bytes([fx[28], fx[29], fx[30], fx[31]]);
            if mask != u32::MAX {
                CACHED_FAST_MXCSR_MASK.store(mask, AtomicOrdering::Relaxed);
            }
            (rsp, mask)
        }
    };

    let mc_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_MCONTEXT_FROM_UC)
        .unwrap_or(0);
    let mut mc_uninit =
        [core::mem::MaybeUninit::<u8>::uninit(); crate::signal_frame::MCONTEXT_SIZE];
    if crate::usercopy::copy_from_user_uninit(&mut mc_uninit, mc_va as *const u8).is_err() {
        terminate_bad_signal_frame(pid);
    }
    let mc: &[u8; crate::signal_frame::MCONTEXT_SIZE] =
        unsafe { &*(mc_uninit.as_ptr() as *const [u8; crate::signal_frame::MCONTEXT_SIZE]) };
    let restored = match crate::signal_frame::parse_and_validate_mcontext(mc) {
        Ok(r) => r,
        Err(()) => terminate_bad_signal_frame(pid),
    };

    let uc_stack_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_UC_STACK_FROM_UC)
        .unwrap_or(0);
    let mut uc_stack_uninit =
        [core::mem::MaybeUninit::<u8>::uninit(); crate::signal_frame::UC_STACK_SIZE];
    if crate::usercopy::copy_from_user_uninit(&mut uc_stack_uninit, uc_stack_va as *const u8)
        .is_err()
    {
        terminate_bad_signal_frame(pid);
    }
    let uc_stack_bytes: &[u8; crate::signal_frame::UC_STACK_SIZE] =
        unsafe { &*(uc_stack_uninit.as_ptr() as *const [u8; crate::signal_frame::UC_STACK_SIZE]) };
    let restored_uc_stack = parse_uc_stack_bytes(uc_stack_bytes);

    let sigmask_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_SIGMASK_FROM_UC)
        .unwrap_or(0);
    let mut sigmask_uninit = [core::mem::MaybeUninit::<u8>::uninit(); 8];
    if crate::usercopy::copy_from_user_uninit(&mut sigmask_uninit, sigmask_va as *const u8).is_err()
    {
        terminate_bad_signal_frame(pid);
    }
    let sigmask_bytes: &[u8; 8] = unsafe { &*(sigmask_uninit.as_ptr() as *const [u8; 8]) };
    let restored_sigmask = u64::from_ne_bytes(*sigmask_bytes);

    let fp_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_FPSTATE_FROM_UC)
        .unwrap_or(0);
    let fx_ptr = (entry_fp as usize + helpers::SYSCALL_FRAME_BYTES) as *mut u8;
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let fx_uninit: &mut [core::mem::MaybeUninit<u8>] = unsafe {
        core::slice::from_raw_parts_mut(
            fx_ptr.cast::<core::mem::MaybeUninit<u8>>(),
            crate::signal_frame::FXSAVE_SIZE,
        )
    };
    if crate::usercopy::copy_from_user_uninit(fx_uninit, fp_va as *const u8).is_err() {
        terminate_bad_signal_frame(pid);
    }
    let fx_live: &mut [u8; crate::signal_frame::FXSAVE_SIZE] =
        unsafe { &mut *(fx_ptr as *mut [u8; crate::signal_frame::FXSAVE_SIZE]) };
    crate::signal_frame::sanitize_inbound_fxsave(fx_live, cpu_mxcsr_mask);

    const RFLAGS_TF: u64 = 1 << 8;
    let divergent_rcx_r11 = restored.rcx != restored.rip
        || restored.r11 != restored.rflags
        || (restored.rflags & RFLAGS_TF) != 0;
    unsafe {
        let frame = &mut *(entry_fp as *mut SyscallFrame);
        frame.rax = restored.rax;
        frame.rbx = restored.rbx;
        frame.rcx = if divergent_rcx_r11 {
            restored.rcx
        } else {
            restored.rip
        };
        frame.rdx = restored.rdx;
        frame.rsi = restored.rsi;
        frame.rdi = restored.rdi;
        frame.rbp = restored.rbp;
        frame.rsp = restored.rsp;
        frame.r8 = restored.r8;
        frame.r9 = restored.r9;
        frame.r10 = restored.r10;
        frame.r11 = if divergent_rcx_r11 {
            restored.r11
        } else {
            restored.rflags
        };
        frame.r12 = restored.r12;
        frame.r13 = restored.r13;
        frame.r14 = restored.r14;
        frame.r15 = restored.r15;
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        crate::fpu::restore_fpu_state(fx_ptr);
    }

    // Lock #2: restore blocked mask + clear handler-live state.
    let clean_post_seq = crate::process::with_current_process_locked(pid, |proc| {
        if divergent_rcx_r11 {
            proc.ptrace_irq_rip_rflags
                .set_syscall(restored.rip, restored.rflags, entry_fp);
        } else {
            proc.ptrace_irq_rip_rflags.clear();
        }
        cpu_local::current_cpu().set_syscall_iretq_pending(divergent_rcx_r11);
        proc.blocked = restored_sigmask & !crate::signal::uncatchable_mask();
        restore_uc_stack_locked(&mut proc.sigaltstack, restored.rsp, restored_uc_stack);
        let _ = proc.signal_frames.pop_on_sigreturn();
        crate::probes::sync_uprobe_steps_sig_depth(
            proc.pid,
            proc.signal_frames.depth(),
            Some(restored.rip),
        );
        proc.bump_task_slow_event_seq();
        let is_clean = !divergent_rcx_r11
            && proc.pending_bits() == 0
            && proc.ptrace_pending_bits() == 0
            && !proc.pending_kill.load(AtomicOrdering::Acquire)
            && proc.exec_handoff.is_none()
            && proc.tracer_pid.is_none()
            && proc.rseq_addr == 0
            && proc.poll_restore_blocked.is_none()
            && !proc.ptrace_interrupt_restart
            && proc.thread_group.members() == 1;
        is_clean.then(crate::process::syscall_slow_event_seq)
    })
    .flatten();

    Some((restored.rax as i64, clean_post_seq))
}

/// Single-lock fast path for `kill(self, blocked_sig)` on a cached single-threaded
/// non-traced task (e.g. `signalfd` producers). Returns `Some((Ok(0), true))` when
/// the signal is strictly blocked so the caller can keep `fast_clean_tail = true`
/// and avoid invalidating `SYSCALL_SLOW_EVENT_SEQ`. Returns `None` for any other
/// case (remote target, multi-threaded, unblocked/deliverable, traced, LSM active,
/// `SIGKILL`/`SIGSTOP`/`SIGCONT`/stop, or ignored disposition).
#[inline(never)]
pub(super) fn sys_kill_self_blocked_fast_on_cpu(
    cpu: usize,
    self_pid: ProcessId,
    pid: i32,
    sig: i32,
    all_sigactions_dfl: bool,
) -> Option<(SyscallResult, bool)> {
    use crate::signal::{
        resolve_disposition, uncatchable_mask, Disposition, SigInfo, Signal, SI_USER,
    };
    if pid <= 0 || sig <= 0 || !lsm::is_permissive_noop() {
        return None;
    }
    let signal = match Signal::from_raw(sig) {
        Ok(s) => s,
        Err(e) => return Some((Err(e.into()), true)),
    };
    if (uncatchable_mask() & signal.bit()) != 0 || signal.is_stop() || signal.is_continue() {
        return None;
    }
    let queued = crate::process::with_current_process_locked_on_cpu(cpu, self_pid, |proc| {
        if proc.tgid != self_pid
            || proc.thread_group.members() > 1
            || proc.tracer_pid.is_some()
            || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        {
            return None;
        }
        let ns_tid =
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(self_pid);
        if pid as ProcessId != ns_tid {
            return None;
        }
        if (proc.blocked & signal.bit()) == 0 {
            return None;
        }
        let sender_uid = match proc.try_credentials_read() {
            Some(c) => c.uid,
            None => return Some(Err(SyscallError::EAGAIN)),
        };
        // SIGCHLD(17), SIGCONT(18), SIGURG(23), SIGWINCH(28) have inert defaults.
        if !(all_sigactions_dfl && !matches!(signal.as_u8(), 17 | 18 | 23 | 28)) {
            let disp = {
                let sa = proc.sigactions.lock();
                resolve_disposition(&sa, signal)
            };
            if matches!(disp, Disposition::Ignored) {
                return None;
            }
        }
        let visible_pid = if proc.ns_tgid != 0 {
            proc.ns_tgid
        } else {
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(proc.tgid)
        };
        let si = SigInfo::from_sender(signal, SI_USER, visible_pid as i32, sender_uid);
        let host_uid = proc.sigpending_host_uid();
        let rlim_cur = proc.sigpending_rlim_cur();
        if let Err(err) = proc.thread_group.queue_shared_info_for_blocked_charged(
            signal,
            Some(si),
            host_uid,
            rlim_cur,
            false,
            false,
        ) {
            return Some(Err(err.into()));
        }
        proc.shared_chosen |= signal.bit();
        Some(Ok(()))
    })??;
    match queued {
        Ok(()) => {
            if crate::event_fd::has_active_signalfds() {
                crate::event_fd::notify_signalfds_for_signal(signal);
            }
            Some((Ok(0), true))
        }
        Err(e) => Some((Err(e), true)),
    }
}

pub(super) fn sys_kill(pid: i32, sig: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    // Validate signal early for group/broadcast kill so invalid signals fail
    // with EINVAL even if no target process exists.
    if sig != 0 {
        crate::signal::Signal::from_raw(sig)?;
    }
    if pid > 0 {
        return kill_common(pid as ProcessId, sig, KillTarget::Process, None, entry_proc);
    }

    sys_kill_group_or_broadcast(pid, sig)
}

#[inline(never)]
fn sys_kill_group_or_broadcast(pid: i32, sig: i32) -> SyscallResult {
    // POSIX process-group and broadcast kill(2):
    // - pid == 0  -> every process in caller's process group
    // - pid < -1  -> every process in process group `-pid`
    // - pid == -1 -> every permissible process except PID 1 and caller
    let self_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (self_tgid, self_pgid, owning_ns) = {
        let self_proc = get_process(self_pid).ok_or(SyscallError::ESRCH)?;
        let p = self_proc.lock();
        (
            p.tgid,
            p.thread_group.pgid(),
            crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
        )
    };

    let target_pgid: Option<ProcessId> = if pid == 0 {
        Some(self_pgid)
    } else if pid < -1 {
        let local_pgid = (-(pid as i64)) as ProcessId;
        let resolved = match &owning_ns {
            Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(ns, local_pgid)
                .ok_or(SyscallError::ESRCH)?,
            None => local_pgid,
        };
        Some(resolved)
    } else {
        None // pid == -1 broadcast
    };

    // Scan matching thread-group leaders in bounded, allocation-free stack
    // batches under `PROCESS_TABLE.read()`, deferring self-delivery strictly
    // by global `slot_pid == self_tgid` so namespace-PID collisions and
    // non-leader callers never misclassify or drop targets (#448).
    let mut self_target: Option<(ProcessId, ProcessId)> = None;
    let mut found_any = false;
    let mut delivered = 0usize;
    let mut last_err: Option<SyscallError> = None;

    if let Some(ref ns) = owning_ns.as_ref().filter(|ns| !ns.is_root()) {
        let mut next_ns_pid = 1usize;
        loop {
            let mut candidates = [(0usize, 0usize); 32];
            let mut cand_count = 0usize;
            while cand_count < candidates.len() {
                let Some((ns_pid, global_pid)) = ns.next_member_from(next_ns_pid) else {
                    break;
                };
                next_ns_pid = ns_pid.saturating_add(1);
                if target_pgid.is_none()
                    && (ns_pid == 1 || global_pid == 1 || global_pid == self_tgid)
                {
                    continue;
                }
                candidates[cand_count] = (global_pid, ns_pid);
                cand_count += 1;
            }
            if cand_count == 0 {
                break;
            }
            let mut targets = [(0usize, 0usize); 32];
            let mut count = 0usize;
            {
                let table = crate::process::PROCESS_TABLE.read();
                for &(slot_pid, view_pid) in &candidates[..cand_count] {
                    let Some(arc) = table.get(slot_pid).and_then(Option::as_ref) else {
                        continue;
                    };
                    let p = arc.lock();
                    if p.tgid != slot_pid
                        || p.is_unpublished()
                        || matches!(p.state, ProcessState::Zombie | ProcessState::Terminated)
                    {
                        continue;
                    }
                    let matched = match target_pgid {
                        Some(pg) => p.thread_group.pgid() == pg,
                        None => p.tgid != 1 && p.tgid != self_tgid && view_pid != 1,
                    };
                    if !matched {
                        continue;
                    }
                    if slot_pid == self_tgid {
                        self_target = Some((slot_pid, view_pid));
                    } else {
                        targets[count] = (slot_pid, view_pid);
                        count += 1;
                    }
                }
            }
            for &(target_global, target_view) in &targets[..count] {
                found_any = true;
                match kill_global_target(
                    target_global,
                    target_view,
                    sig,
                    KillTarget::Process,
                    None,
                    None,
                ) {
                    Ok(_) => delivered += 1,
                    Err(e) => last_err = Some(e),
                }
            }
        }
    } else {
        let mut next_slot = 0usize;
        loop {
            let mut targets = [(0usize, 0usize); 32];
            let mut count = 0usize;
            let done;
            {
                let table = crate::process::PROCESS_TABLE.read();
                let table_len = table.len();
                while next_slot < table_len {
                    let slot_pid = next_slot;
                    next_slot += 1;
                    if target_pgid.is_none() && (slot_pid <= 1 || slot_pid == self_tgid) {
                        continue;
                    }
                    let Some(arc) = &table[slot_pid] else {
                        continue;
                    };
                    let p = arc.lock();
                    if p.tgid != slot_pid
                        || p.is_unpublished()
                        || matches!(p.state, ProcessState::Zombie | ProcessState::Terminated)
                    {
                        continue;
                    }
                    let matched = match target_pgid {
                        Some(pg) => p.thread_group.pgid() == pg,
                        None => p.tgid != 1 && p.tgid != self_tgid,
                    };
                    if !matched {
                        continue;
                    }
                    if slot_pid == self_tgid {
                        self_target = Some((slot_pid, slot_pid));
                    } else {
                        targets[count] = (slot_pid, slot_pid);
                        count += 1;
                        if count == targets.len() {
                            break;
                        }
                    }
                }
                done = next_slot >= table_len;
            }
            for &(target_global, target_view) in &targets[..count] {
                found_any = true;
                match kill_global_target(
                    target_global,
                    target_view,
                    sig,
                    KillTarget::Process,
                    None,
                    None,
                ) {
                    Ok(_) => delivered += 1,
                    Err(e) => last_err = Some(e),
                }
            }
            if done {
                break;
            }
        }
    }
    drop(owning_ns);

    if let Some((self_global, self_view)) = self_target {
        found_any = true;
        match kill_global_target(self_global, self_view, sig, KillTarget::Process, None, None) {
            Ok(_) => delivered += 1,
            Err(e) => last_err = Some(e),
        }
    }

    if !found_any {
        return Err(SyscallError::ESRCH);
    }

    if delivered > 0 {
        Ok(0)
    } else {
        Err(last_err.unwrap_or(SyscallError::ESRCH))
    }
}

/// tkill(2). musl's raise() uses it with the caller's own tid.
pub(super) fn sys_tkill(tid: i32, sig: i32) -> SyscallResult {
    if tid <= 0 {
        return Err(SyscallError::EINVAL);
    }
    kill_common(tid as ProcessId, sig, KillTarget::Thread, None, None)
}

/// tgkill(2).
pub(super) fn sys_tgkill(tgid: i32, tid: i32, sig: i32) -> SyscallResult {
    if tgid <= 0 || tid <= 0 {
        return Err(SyscallError::EINVAL);
    }
    kill_common(
        tid as ProcessId,
        sig,
        KillTarget::ThreadInGroup(tgid as ProcessId),
        None,
        None,
    )
}

/// rt_sigqueueinfo(2) — queue a signal + siginfo_t payload to a thread group (129).
pub(super) fn sys_rt_sigqueueinfo(tgid: i32, sig: i32, uinfo: *const u8) -> SyscallResult {
    if uinfo.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 128];
    copy_from_user(&mut raw, uinfo)?;
    if tgid <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let info = crate::signal::SigInfo::from_wire_bytes(sig, &raw);
    kill_common(
        tgid as ProcessId,
        sig,
        KillTarget::Process,
        Some(info),
        None,
    )
}

/// rt_tgsigqueueinfo(2) — queue a signal + siginfo_t payload to a specific thread (297).
pub(super) fn sys_rt_tgsigqueueinfo(
    tgid: i32,
    tid: i32,
    sig: i32,
    uinfo: *const u8,
) -> SyscallResult {
    if uinfo.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 128];
    copy_from_user(&mut raw, uinfo)?;
    if tgid <= 0 || tid <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let info = crate::signal::SigInfo::from_wire_bytes(sig, &raw);
    kill_common(
        tid as ProcessId,
        sig,
        KillTarget::ThreadInGroup(tgid as ProcessId),
        Some(info),
        None,
    )
}

/// Shared authorization and delivery for kill, tkill, tgkill, rt_sigqueueinfo,
/// and rt_tgsigqueueinfo. Every check below (namespace translation, init
/// protection, POSIX/user-namespace permission, LSM) applies uniformly.
pub(super) fn kill_common(
    pid: ProcessId,
    sig: i32,
    mode: KillTarget,
    explicit_info: Option<crate::signal::SigInfo>,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    use crate::signal::{send_signal_self_fast, signal_name, Signal, SignalScope};

    let self_global_pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // Single-lookup self-signal fast path: avoids 6-10 redundant
    // `PROCESS_TABLE.read()` / `Process.lock()` / DAC / init passes when a
    // process signals itself (`kill(self, sig)`, `tkill(self, sig)`, `tgkill`).
    let self_proc = match entry_proc {
        Some(arc) => Arc::clone(arc),
        None => get_process(self_global_pid).ok_or(SyscallError::ESRCH)?,
    };
    let (owning_ns, self_ns_tid, self_ns_tgid, self_tgid, single_thread) = {
        let proc = self_proc.lock();
        let owning_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain);
        let ns_tid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
            .unwrap_or(self_global_pid);
        let ns_tgid = if proc.tgid == self_global_pid {
            ns_tid
        } else {
            proc.ns_tgid
        };
        (
            owning_ns,
            ns_tid,
            ns_tgid,
            proc.tgid,
            proc.thread_group.members() == 1,
        )
    };

    let is_self_target = match mode {
        KillTarget::Process => pid == self_ns_tgid && self_tgid == self_global_pid,
        KillTarget::Thread => pid == self_ns_tid,
        KillTarget::ThreadInGroup(tgid) => pid == self_ns_tid && tgid == self_ns_tgid,
    };
    if is_self_target {
        drop(owning_ns);
        if !lsm::is_permissive_noop() {
            let task_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
            let sig_ctx = lsm::SignalCtx {
                target_pid: self_global_pid,
                sig,
                cap: None,
            };
            if let Err(err) = lsm::hook_signal_send(&task_ctx, &sig_ctx) {
                return Err(lsm_error_to_syscall(err));
            }
        }
        if sig == 0 {
            let _ = self_proc
                .lock()
                .try_credentials_read()
                .ok_or(SyscallError::EAGAIN)?;
            return Ok(0);
        }
        let signal = Signal::from_raw(sig)?;
        let scope = match mode {
            KillTarget::Process => SignalScope::Process,
            KillTarget::Thread | KillTarget::ThreadInGroup(_) => SignalScope::Thread,
        };
        let fail_on_queue_full = explicit_info.is_some()
            || (matches!(scope, SignalScope::Thread) && signal.is_realtime());
        let _action = send_signal_self_fast(
            self_global_pid,
            self_proc,
            signal,
            scope,
            explicit_info,
            fail_on_queue_full,
            None,
            single_thread,
        )?;
        kprintln!(
            "sys_kill: sent {} to PID {} (action: {:?})",
            signal_name(signal),
            pid,
            _action
        );
        return Ok(0);
    }
    drop(self_proc);

    let to_global = |local: ProcessId| -> Result<ProcessId, SyscallError> {
        match &owning_ns {
            // Translate using caller's namespace
            Some(ns) => {
                crate::pid_namespace::resolve_pid_in_namespace(ns, local).ok_or(SyscallError::ESRCH)
            }
            // No namespace (root or early boot) - use PID directly
            None => Ok(local),
        }
    };
    let target_global_pid = to_global(pid)?;

    // tgkill names the group too; a tid outside it is ESRCH
    // (it may have been recycled into another process).
    if let KillTarget::ThreadInGroup(tgid) = mode {
        let global_tgid = to_global(tgid)?;
        let target = get_process(target_global_pid).ok_or(SyscallError::ESRCH)?;
        if target.lock().tgid != global_tgid {
            return Err(SyscallError::ESRCH);
        }
    }
    // Release `owning_ns` before signal delivery so a fatal self-signal does
    // not pin the namespace Arc on the abandoned syscall stack.
    drop(owning_ns);

    kill_global_target(target_global_pid, pid, sig, mode, explicit_info, None)
}

/// Shared authorization and delivery for a resolved global target PID
/// (used by `kill`/`tkill`/`tgkill`/`rt_*sigqueueinfo` and `pidfd_send_signal`).
///
/// When `expected_group` is `Some`, every target lookup and final delivery is
/// bound to that exact `Arc<ThreadGroup>` (eliminating PID-recycling TOCTOU).
pub(super) fn kill_global_target(
    target_global_pid: ProcessId,
    log_pid: ProcessId,
    sig: i32,
    mode: KillTarget,
    explicit_info: Option<crate::signal::SigInfo>,
    expected_group: Option<&Arc<crate::process::ThreadGroup>>,
) -> SyscallResult {
    use crate::signal::{
        send_signal, send_signal_queueinfo, send_signal_queueinfo_to_group,
        send_signal_tgsigqueueinfo, send_signal_thread, send_signal_to_group, signal_name, Signal,
    };

    let self_global_pid = current_pid().ok_or(SyscallError::ESRCH)?;

    let target_arc = get_process(target_global_pid).ok_or(SyscallError::ESRCH)?;
    let target_is_kthread = {
        let t = target_arc.lock();
        // Includes kill(pid, 0), which never reaches signal queueing.
        if t.is_unpublished() {
            return Err(SyscallError::ESRCH);
        }
        if let Some(exp_group) = expected_group {
            if !Arc::ptr_eq(&t.thread_group, exp_group) {
                return Err(SyscallError::ESRCH);
            }
        }
        t.is_kthread
    };
    crate::signal::authorize_user_signal(&target_arc, false)?;
    drop(target_arc);

    // Linux rt_sigqueueinfo(2) / rt_tgsigqueueinfo(2) anti-spoofing rule (N-11):
    // compare actual sending thread TID against target TID, not TGID.
    if let Some(info) = explicit_info {
        if self_global_pid != target_global_pid
            && (info.code >= 0 || info.code == crate::signal::SI_TKILL)
        {
            return Err(SyscallError::EPERM);
        }
    }

    // + R162-1-1 FIX: Invoke LSM hook_signal_send BEFORE sig==0
    // check so MAC policy can deny process existence probes across security
    // domains (matching Linux SELinux/AppArmor behavior).
    // A missing subject fails closed, never skips.
    let task_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
    let sig_ctx = lsm::SignalCtx {
        target_pid: target_global_pid,
        sig,
        cap: None,
    };
    if let Err(err) = lsm::hook_signal_send(&task_ctx, &sig_ctx) {
        return Err(lsm_error_to_syscall(err));
    }

    // POSIX kill(pid, 0) — permission check without delivery.
    // Signal 0 is used to test if a process exists and the caller has permission.
    // Placed after LSM check so MAC policy can deny existence probes.
    if sig == 0 {
        return Ok(0);
    }

    // Linux PF_KTHREAD (SIGNAL_UNKILLABLE) semantics: kernel threads ignore
    // all userspace-delivered signals after DAC/LSM validation.
    if target_is_kthread {
        let _ = Signal::from_raw(sig)?;
        return Ok(0);
    }

    // 验证信号编号
    let signal = Signal::from_raw(sig)?;

    // 发送信号 (using global PID; pinned to expected_group when invoked via pidfd)
    let _action = match (mode, explicit_info, expected_group) {
        (KillTarget::Process, None, Some(group)) => {
            send_signal_to_group(target_global_pid, signal, group)?
        }
        (KillTarget::Process, Some(info), Some(group)) => {
            send_signal_queueinfo_to_group(target_global_pid, signal, info, group)?
        }
        (KillTarget::Process, None, None) => send_signal(target_global_pid, signal)?,
        (KillTarget::Process, Some(info), None) => {
            send_signal_queueinfo(target_global_pid, signal, info)?
        }
        (KillTarget::Thread | KillTarget::ThreadInGroup(_), None, _) => {
            send_signal_thread(target_global_pid, signal)?
        }
        (KillTarget::Thread | KillTarget::ThreadInGroup(_), Some(info), _) => {
            send_signal_tgsigqueueinfo(target_global_pid, signal, info)?
        }
    };

    // Gate signal dispatch debug print behind debug_assertions.
    // Remove target_global_pid from output to preserve PID namespace
    // isolation even in debug builds.
    kprintln!(
        "sys_kill: sent {} to PID {} (action: {:?})",
        signal_name(signal),
        log_pid,
        _action
    );

    Ok(0)
}

// ============================================================================
// 信号掩码 (Signal mask) — Linux x86_64 ABI
// ============================================================================

/// `how` argument values for rt_sigprocmask (Linux ABI).
pub(super) const SIG_BLOCK: i32 = 0;
pub(super) const SIG_UNBLOCK: i32 = 1;
pub(super) const SIG_SETMASK: i32 = 2;

/// The kernel `sigset_t` is a fixed 64-bit mask on x86_64 (`_NSIG / 8 == 8`).
/// rt_sigprocmask requires the caller's `sigsetsize` to equal this exactly.
pub(super) const LINUX_KERNEL_SIGSET_SIZE: usize = core::mem::size_of::<u64>();

/// Pure validator for rt_sigprocmask arguments, factored out for self-testing.
///
/// Linux semantics: `sigsetsize` is checked unconditionally; `how` is validated
/// ONLY when a new mask is supplied (`set != NULL`). A NULL `set` is a pure
/// query of the old mask and ignores `how` entirely (so even a bogus `how` is
/// accepted there) — matching `kernel/signal.c` where `how` is only consulted
/// inside the `if (nset)` branch.
pub(super) fn validate_rt_sigprocmask_args(
    how: i32,
    set_is_null: bool,
    sigsetsize: usize,
) -> Result<(), SyscallError> {
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if !set_is_null {
        match how {
            SIG_BLOCK | SIG_UNBLOCK | SIG_SETMASK => {}
            _ => return Err(SyscallError::EINVAL),
        }
    }
    Ok(())
}

/// sys_rt_sigprocmask - examine/change the per-task blocked-signal mask (syscall 14).
///
/// REAL since M0 item 5 (no longer an M0 stub): the per-task `blocked` mask is load-bearing.
/// Signal delivery masks against it — `maybe_deliver_signal` selects from `pending & !blocked`,
/// and `signal_is_deliverable` (the shared EINTR-wake / wait-epilogue predicate) gates on
/// `pending & !blocked & !uncatchable_mask()`. Semantics: validates `how`/`sigsetsize`,
/// fault-reads `set` and preflights `oldset` BEFORE mutating, then under the proc lock applies
/// SIG_BLOCK (old|set) / SIG_UNBLOCK (old & !set) / SIG_SETMASK (set) and copies the PREVIOUS
/// mask to `oldset`. SIGKILL/SIGSTOP are force-stripped, so they can never be blocked (POSIX).
/// A born-clean process starts `blocked == 0`, so musl's startup query still observes an
/// all-zero `oldset`.
pub(super) fn sys_rt_sigprocmask(
    how: i32,
    set: *const u8,
    oldset: *mut u8,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    // M0 item 5 (sub-slice 1a): upgraded from the M0-2 zeroed stub to a REAL per-task
    // blocked mask. SIGKILL/SIGSTOP are force-stripped from any stored mask (POSIX:
    // they can never be blocked). A born-clean process starts with blocked == 0, so
    // the musl crt's startup mask query still observes an all-zero oldset.
    validate_rt_sigprocmask_args(how, set.is_null(), sigsetsize)?;

    // Zero-lock fast path for pure query `rt_sigprocmask(_, NULL, oldset, 8)`
    // when validated against the per-CPU syscall entry cache.
    if set.is_null() {
        if let Some(cache) = fast_cache {
            if !oldset.is_null() {
                copy_to_user(oldset, &cache.blocked.to_ne_bytes())?;
            }
            return Ok(0);
        }
    }

    // Read the new mask (if any) BEFORE mutating (fault-before-mutation).
    let new_set: Option<u64> = if !set.is_null() {
        let mut b = [0u8; LINUX_KERNEL_SIGSET_SIZE];
        copy_from_user(&mut b, set)?;
        Some(u64::from_ne_bytes(b))
    } else {
        None
    };

    let fallback;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            fallback = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &fallback
        }
    };

    // Write `oldset` BEFORE mutating `proc.blocked`: only this task ever mutates
    // its own blocked mask, so writing `old` directly preserves exact
    // fault-before-mutation semantics without a redundant `verify_user_memory`
    // (`lock cmpxchg`) preflight pass on every `rt_sigprocmask` call.
    if !oldset.is_null() {
        let old = proc_arc.lock().blocked;
        copy_to_user(oldset, &old.to_ne_bytes())?;
    }

    if let Some(s) = new_set {
        let (pid, retarget) = {
            let mut proc = proc_arc.lock();
            let old = proc.blocked;
            let next = crate::signal::apply_sigprocmask(old, how, s);
            proc.blocked = next;
            // Nested signal delivery is gated solely by `proc.blocked` (matching
            // Linux), so `siglongjmp()` restoring the pre-signal mask immediately
            // re-enables subsequent signals and synchronous fault probes without
            // mutating `signal_handler_depth` (preserving normal `rt_sigreturn`
            // for handlers that adjust their mask before returning).
            if next != old {
                proc.bump_task_slow_event_seq();
            }
            // G7 (review D3): group signals this task now blocks are left
            // to another member, which is woken if it waits. Always invoke
            // `recalc_shared_signals(true)` first so `shared_chosen` / returned
            // claims stay updated even for single-member groups, and only wake
            // siblings when `members() > 1`.
            let released = proc.recalc_shared_signals_mask(true);
            let retarget = (released != 0 && proc.thread_group.members() > 1)
                .then(|| (Arc::clone(&proc.thread_group), released));
            (proc.pid, retarget)
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
    }

    Ok(0)
}

/// sys_rt_sigaction - install / query a per-task signal disposition (syscall 13).
///
/// M0 item 5 (sub-slice 1a). Rejects SIGKILL/SIGSTOP, unknown `sa_flags`, and a real
/// handler without SA_RESTORER or with a non-canonical / high-half handler/restorer
/// VA (validated AT INSTALL, mirroring the SYSRET checks). `sa_mask` is stripped of
/// SIGKILL/SIGSTOP. Installs the action then copies out the previous one (Linux
/// window, documented). Refreshes the lock-free `has_handlers` delivery hint.
/// Fast-leaf `rt_sigaction(signum, NULL, oldact, sigsetsize)` query supporting
/// both untouched default tables (zero-lock) and mutated tables (single-lock
/// via per-CPU PCB pointer without `PROCESS_TABLE.read()`).
#[inline]
pub(super) fn sys_rt_sigaction_query_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    signum: i32,
    oldact: *mut u8,
    sigsetsize: usize,
    all_sigactions_dfl: bool,
) -> SyscallResult {
    use crate::signal::Signal;
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let sig = Signal::from_raw(signum).map_err(|_| SyscallError::EINVAL)?;
    if sig.is_uncatchable() {
        return Err(SyscallError::EINVAL);
    }
    const SIGACTION_BYTES: usize = 32;
    if all_sigactions_dfl {
        if !oldact.is_null() {
            let zeros = [0u8; SIGACTION_BYTES];
            copy_to_user(oldact, &zeros)?;
        }
        return Ok(0);
    }
    let idx = (sig.as_u8() - 1) as usize;
    let old = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.sigactions.lock()[idx]
    })
    .ok_or(SyscallError::ESRCH)?;
    if !oldact.is_null() {
        let mut b = [0u8; SIGACTION_BYTES];
        b[0..8].copy_from_slice(&old.handler.to_ne_bytes());
        b[8..16].copy_from_slice(&old.flags.to_ne_bytes());
        b[16..24].copy_from_slice(&old.restorer.to_ne_bytes());
        b[24..32].copy_from_slice(&old.mask.to_ne_bytes());
        copy_to_user(oldact, &b)?;
    }
    Ok(0)
}

/// Normalize userspace `rt_sigaction` `sa_flags` to supported Linux x86-64 bits.
///
/// Clears upper sign-extension bits produced when 32-bit `int` `SA_RESETHAND`
/// (`0x8000_0000`) is widened to `u64` (`0xffff_ffff_8000_0000`, as in musl)
/// as well as unsupported probe flags (`SA_UNSUPPORTED`, `SA_EXPOSE_TAGBITS`),
/// matching Linux `do_sigaction` semantics.
#[inline]
pub(crate) const fn normalize_sigaction_flags(raw_flags: u64) -> u64 {
    raw_flags & crate::signal::SA_SUPPORTED_FLAGS
}

pub(super) fn sys_rt_sigaction(
    signum: i32,
    act: *const u8,
    oldact: *mut u8,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    use crate::signal::{SigAction, Signal, SA_RESTORER, SIG_DFL, SIG_IGN};
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let sig = Signal::from_raw(signum).map_err(|_| SyscallError::EINVAL)?;
    // SIGKILL/SIGSTOP dispositions cannot be changed (POSIX).
    if sig.is_uncatchable() {
        return Err(SyscallError::EINVAL);
    }

    const SIGACTION_BYTES: usize = 32;
    // Zero-lock / zero-Arc-clone fast path for pure query `rt_sigaction(sig, NULL, oldact, 8)`.
    let idx = (sig.as_u8() - 1) as usize;
    if act.is_null() {
        if let Some(cache) = fast_cache {
            if cache.all_sigactions_dfl {
                if !oldact.is_null() {
                    let zeros = [0u8; SIGACTION_BYTES];
                    copy_to_user(oldact, &zeros)?;
                }
                return Ok(0);
            }
        }
        let read_old = |proc_arc: &ProcessArc| -> SigAction {
            let proc = proc_arc.lock();
            let act = proc.sigactions.lock()[idx];
            act
        };
        let old = if let Some(proc_arc) = entry_proc {
            read_old(proc_arc)
        } else {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, read_old).ok_or(SyscallError::ESRCH)?
        };
        if !oldact.is_null() {
            let mut b = [0u8; SIGACTION_BYTES];
            b[0..8].copy_from_slice(&old.handler.to_ne_bytes());
            b[8..16].copy_from_slice(&old.flags.to_ne_bytes());
            b[16..24].copy_from_slice(&old.restorer.to_ne_bytes());
            b[24..32].copy_from_slice(&old.mask.to_ne_bytes());
            copy_to_user(oldact, &b)?;
        }
        return Ok(0);
    }

    let fallback;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            fallback = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &fallback
        }
    };

    // Parse + validate the new action BEFORE any mutation.
    let new_act: Option<SigAction> = if !act.is_null() {
        let mut b = [0u8; SIGACTION_BYTES];
        copy_from_user(&mut b, act)?;
        let rd = |o: usize| -> u64 {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[o..o + 8]);
            u64::from_ne_bytes(a)
        };
        let handler = rd(0);
        let flags = rd(8);
        let restorer = rd(16);
        let mask = rd(24);
        // Normalize `sa_flags` to the Linux x86-64 ABI contract:
        // 1. musl's `sigaction()` assigns `int sa_flags | SA_RESTORER` to a
        //    64-bit `unsigned long` kernel field, sign-extending bit 31
        //    (`SA_RESETHAND = 0x8000_0000`) to `0xffff_ffff_8000_0000`.
        // 2. Linux `do_sigaction` never fails with `EINVAL` on unknown/probed
        //    bits (e.g., `SA_UNSUPPORTED` / `SA_EXPOSE_TAGBITS`); clearing
        //    unsupported bits lets callers detect support via `oldact`.
        let flags = normalize_sigaction_flags(flags);
        if handler != SIG_DFL && handler != SIG_IGN {
            // A real handler REQUIRES SA_RESTORER (x86-64 Linux) and canonical low-half
            // handler + restorer VAs.
            if flags & SA_RESTORER == 0 {
                return Err(SyscallError::EINVAL);
            }
            if !crate::signal_frame::is_canonical_user_addr(handler) {
                return Err(SyscallError::EINVAL);
            }
            if restorer == 0 || !crate::signal_frame::is_canonical_user_addr(restorer) {
                return Err(SyscallError::EINVAL);
            }
        }
        // SIGKILL/SIGSTOP can never be auto-blocked via sa_mask.
        let mask = mask & !crate::signal::uncatchable_mask();
        Some(SigAction {
            handler,
            flags,
            restorer,
            mask,
        })
    } else {
        None
    };

    // Preflight `oldact` only when mutating (`new_act.is_some()`): pure queries
    // cannot mutate state before `copy_to_user` faults via the exception table.
    if new_act.is_some() && !oldact.is_null() {
        verify_user_memory(oldact as *const u8, SIGACTION_BYTES, true)?;
    }

    // Lazily pre-allocate the per-task signal-frame tracker state outside PCB
    // locks when installing a custom handler so future deliveries (including
    // IRQ-return deliveries) can record full stack bounds with zero allocation.
    let prefetched_frame_state = if new_act.is_some_and(|na| na.is_handler()) {
        let needs_state = !proc_arc.lock().signal_frames.has_heap_state();
        needs_state
            .then(crate::signal_frame::try_alloc_signal_frame_state)
            .flatten()
    } else {
        None
    };

    // Install + capture the old disposition. If a real handler is installed, trip the
    // monotonic global delivery hint so the syscall-return hook starts scanning.
    // POSIX / Linux `do_sigaction`: setting `SIG_IGN` (or `SIG_DFL` for a signal
    // whose default action is `Ignore`, excluding `SIGCONT`) immediately discards
    // all pending queued instances across the thread group and releases their
    // `RLIMIT_SIGPENDING` charges.
    let should_discard_pending = new_act.is_some_and(|na| {
        na.handler == SIG_IGN
            || (na.handler == SIG_DFL
                && crate::signal::default_action(sig) == crate::signal::SignalAction::Ignore)
    });
    let (old, unused_frame_state, discard_siblings) = {
        // The table may be shared by a CLONE_SIGHAND group; the table
        // lock (PCB -> SignalTable leaf) makes read-old/write-new atomic.
        let mut proc = proc_arc.lock();
        let old = match new_act {
            Some(na) => proc.sigactions.replace(idx, na),
            None => proc.sigactions.get(idx),
        };
        let unused = if let Some(na) = new_act {
            if na.is_handler() {
                crate::signal::note_handler_installed();
                prefetched_frame_state.and_then(|s| proc.signal_frames.install_heap_state(s))
            } else {
                prefetched_frame_state
            }
        } else {
            prefetched_frame_state
        };
        let siblings = if should_discard_pending {
            proc.discard_pending(sig);
            (proc.thread_group.members() > 1).then(|| (proc.pid, Arc::clone(&proc.thread_group)))
        } else {
            None
        };
        (old, unused, siblings)
    };
    drop(unused_frame_state);
    if let Some((self_pid, group)) = discard_siblings {
        crate::process::discard_signal_in_group_siblings(self_pid, &group, sig);
    }

    if !oldact.is_null() {
        let mut b = [0u8; SIGACTION_BYTES];
        b[0..8].copy_from_slice(&old.handler.to_ne_bytes());
        b[8..16].copy_from_slice(&old.flags.to_ne_bytes());
        b[16..24].copy_from_slice(&old.restorer.to_ne_bytes());
        b[24..32].copy_from_slice(&old.mask.to_ne_bytes());
        copy_to_user(oldact, &b)?;
    }
    Ok(0)
}

// ============================================================================
// Extended POSIX / Linux RT signal syscalls
// (`rt_sigpending`, `rt_sigsuspend`, `rt_sigtimedwait`, `sigaltstack`, `SA_RESTART`)
// ============================================================================

/// sys_rt_sigpending - examine pending signals for the calling thread/process (127).
pub(super) fn sys_rt_sigpending(
    set: *mut u8,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if set.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // Every `SyscallEntryFastCache` entry is populated only when both private
    // and shared pending signal bitmasks are zero, and any signal enqueue bumps
    // `SYSCALL_SLOW_EVENT_SEQ`. Pure read-only copy_to_user relies on the
    // exception table without a redundant page-table walk.
    if fast_cache.is_some() {
        copy_to_user(set, &0u64.to_ne_bytes())?;
        return Ok(0);
    }

    let fallback;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            fallback = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &fallback
        }
    };
    let pending = {
        let p = proc_arc.lock();
        p.pending_bits() | p.ptrace_pending_bits()
    };
    copy_to_user(set, &pending.to_ne_bytes())?;
    Ok(0)
}

/// Keep the state check and the wait transition under one IRQ-masked
/// acquisition. On contention restore IRQs before retrying so the waiter
/// can acknowledge a TLB shootdown needed by the PCB owner.
#[inline]
fn try_signal_wait_step<T, R>(
    lock: &crate::owner_lock::OwnerCpuMutex<T>,
    step: impl FnOnce(&mut T) -> R,
) -> Option<R> {
    let attempt = || lock.try_lock().map(|mut guard| step(&mut guard));
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(attempt)
    }
    #[cfg(not(target_os = "none"))]
    {
        attempt()
    }
}

#[inline]
fn signal_wait_step<R>(
    proc_arc: &ProcessArc,
    mut step: impl FnMut(&mut crate::process::Process) -> R,
) -> R {
    loop {
        if let Some(value) = try_signal_wait_step(proc_arc.as_ref(), &mut step) {
            return value;
        }
        crate::owner_lock::spin_wait_for_owner();
    }
}

/// Block the current task until a deliverable signal, fatal abort, or ptrace
/// stop event arrives.
///
/// Truly transitions the task into `ProcessState::Blocked`, yields to other
/// runnable tasks via `force_reschedule()`, and uses Dekker-ordered
/// `wait_kick::halt_blocked_wait` when this CPU is idle so
/// `send_signal_inner_with_arc()` wakes the target immediately via a targeted
/// cross-CPU kick IPI rather than waiting for the next timer tick.
fn block_until_signal(pid: ProcessId, entry_proc: Option<&ProcessArc>) {
    let owned_proc;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            let Some(arc) = get_process(pid) else {
                return;
            };
            owned_proc = arc;
            &owned_proc
        }
    };

    loop {
        // Phase 1: Atomically check abort/ptrace/deliverable-signal and commit
        // `Blocked` under IRQs-off + PCB lock in ONE lock acquisition (closing
        // the lost-wakeup window against concurrent `send_signal`).
        enum PreBlock {
            Armed,
            Done,
            Traced,
        }
        let pre = signal_wait_step(proc_arc, |proc| {
            if proc.tracer_pid.is_some() {
                return PreBlock::Traced;
            }
            if crate::signal::should_abort_pending_block(proc) {
                return PreBlock::Done;
            }
            proc.enter_blocked_at(crate::get_ticks());
            PreBlock::Armed
        });
        match pre {
            PreBlock::Done => break,
            PreBlock::Armed => {}
            PreBlock::Traced => {
                if wait_should_abort(pid) {
                    break;
                }
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::None => {}
                    super::ptrace::WaitPtraceAction::ContinueWait => continue,
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => break,
                }
                let armed = signal_wait_step(proc_arc, |proc| {
                    if crate::signal::should_abort_pending_block(proc) {
                        return false;
                    }
                    proc.enter_blocked_at(crate::get_ticks());
                    true
                });
                if !armed {
                    continue;
                }
            }
        }

        // Phase 2 + 3: Service process-context deferred work and reschedule
        // while still `Blocked`, then snapshot `wait_kick` and recheck under
        // IRQs-off before halting. On wake, immediately recheck state BEFORE
        // running another reschedule pass so signal wakeups return promptly.
        enum WaitStep {
            Halt(crate::wait_kick::WaitSnapshot),
            Done,
            RecheckOuter,
        }
        enum PostHalt {
            Done,
            RecheckOuter,
            Resched,
        }
        loop {
            debug_assert!(
                x86_64::instructions::interrupts::are_enabled(),
                "block_until_signal must drain and reschedule with IRQs enabled"
            );
            crate::drain_and_force_reschedule();
            let snapshot = crate::wait_kick::snapshot();
            let step = signal_wait_step(proc_arc, |proc| {
                if crate::signal::should_abort_pending_block(proc) {
                    if proc.state == ProcessState::Blocked {
                        proc.enter_ready_at(crate::get_ticks());
                    }
                    return if proc.tracer_pid.is_some() {
                        WaitStep::RecheckOuter
                    } else {
                        WaitStep::Done
                    };
                }
                if proc.state == ProcessState::Blocked {
                    WaitStep::Halt(snapshot)
                } else {
                    WaitStep::RecheckOuter
                }
            });
            match step {
                WaitStep::Done => return,
                WaitStep::RecheckOuter => break,
                WaitStep::Halt(snap) => {
                    crate::wait_kick::halt_blocked_wait(snap);
                    // After halt/haltpoll wake, recheck `proc` immediately:
                    // if a signal already woke us, skip an extra
                    // `drain_and_force_reschedule()` round-trip; if another
                    // task became runnable while we are still `Blocked`,
                    // loop to reschedule it.
                    let post = signal_wait_step(proc_arc, |proc| {
                        if crate::signal::should_abort_pending_block(proc) {
                            if proc.state == ProcessState::Blocked {
                                proc.enter_ready_at(crate::get_ticks());
                            }
                            return if proc.tracer_pid.is_some() {
                                PostHalt::RecheckOuter
                            } else {
                                PostHalt::Done
                            };
                        }
                        if proc.state == ProcessState::Blocked {
                            PostHalt::Resched
                        } else {
                            PostHalt::RecheckOuter
                        }
                    });
                    match post {
                        PostHalt::Done => return,
                        PostHalt::RecheckOuter => break,
                        PostHalt::Resched => continue,
                    }
                }
            }
        }
    }
}

/// sys_rt_sigsuspend - atomically replace the signal mask and sleep until a
/// deliverable signal arrives (syscall 130).
///
/// The temporary mask stays active while blocked and across the syscall-return
/// safe point so the interrupting handler is delivered under it while
/// `uc_sigmask` records the caller's original mask (restored by
/// `rt_sigreturn`). Always returns `EINTR` and is never restarted by
/// `SA_RESTART`.
pub(super) fn sys_rt_sigsuspend(
    unewset: *const u8,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if unewset.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut b = [0u8; LINUX_KERNEL_SIGSET_SIZE];
    copy_from_user(&mut b, unewset)?;
    let temp_mask = u64::from_ne_bytes(b);

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let owned_proc;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            owned_proc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &owned_proc
        }
    };
    let (old_mask, retarget, immediate_deliverable) = {
        let mut p = proc_arc.lock();
        let old = p.blocked;
        p.blocked = crate::signal::apply_sigprocmask(old, SIG_SETMASK, temp_mask);
        p.bump_task_slow_event_seq();
        let released = p.recalc_shared_signals_mask(true);
        let retarget = (released != 0).then(|| (Arc::clone(&p.thread_group), released));
        // Fast path: when a deliverable signal is already pending (and no
        // tracer stop or fatal kill needs the wait loop), arm
        // `poll_restore_blocked` in this same lock and return `EINTR` directly.
        let immediate = p.tracer_pid.is_none()
            && !p.pending_kill.load(core::sync::atomic::Ordering::Acquire)
            && crate::signal::has_deliverable_signal_locked(&p);
        if immediate {
            p.poll_restore_blocked = Some(old);
        }
        (old, retarget, immediate)
    };
    if let Some((group, released)) = retarget {
        crate::process::retarget_shared_signals_mask(pid, &group, released);
    }
    if immediate_deliverable {
        return Err(SyscallError::EINTR);
    }

    block_until_signal(pid, Some(proc_arc));

    let retarget_after = {
        let mut p = proc_arc.lock();
        if crate::signal::has_deliverable_signal_locked(&p) {
            p.poll_restore_blocked = Some(old_mask);
            p.bump_task_slow_event_seq();
            None
        } else {
            p.blocked = old_mask & !crate::signal::uncatchable_mask();
            p.bump_task_slow_event_seq();
            let released = p.recalc_shared_signals_mask(false);
            (released != 0).then(|| (Arc::clone(&p.thread_group), released))
        }
    };
    if let Some((group, released)) = retarget_after {
        crate::process::retarget_shared_signals_mask(pid, &group, released);
    }

    Err(SyscallError::EINTR)
}

/// sys_pause - sleep until a signal is delivered (syscall 34).
///
/// Always returns `EINTR` once a deliverable signal or kill arrives (never
/// restarted by `SA_RESTART`, matching Linux).
pub(super) fn sys_pause(entry_proc: Option<&ProcessArc>) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    block_until_signal(pid, entry_proc);
    Err(SyscallError::EINTR)
}

/// sys_rt_sigtimedwait - synchronously wait for and consume a queued signal (128).
///
/// Consumes any pending signal matching `*uthese` (even if blocked), writes its
/// Tier-1 zero-timeout non-blocking poll fast path for `rt_sigtimedwait(128)`.
#[inline(never)]
pub(super) fn sys_rt_sigtimedwait_poll_fast(
    pid: ProcessId,
    uthese: *const u8,
    uinfo: *mut u8,
    sigsetsize: usize,
) -> Option<SyscallResult> {
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Some(Err(SyscallError::EINVAL));
    }
    if uthese.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if !uinfo.is_null() {
        if let Err(e) = validate_user_ptr_mut(uinfo, 128) {
            return Some(Err(e));
        }
    }
    let mut mask_bytes = [0u8; LINUX_KERNEL_SIGSET_SIZE];
    if let Err(e) = copy_from_user(&mut mask_bytes, uthese) {
        return Some(Err(e));
    }
    let these = u64::from_ne_bytes(mask_bytes) & !crate::signal::uncatchable_mask();
    let taken = crate::process::with_process_ref(pid, |proc_arc| {
        let mut proc = proc_arc.lock();
        proc.take_pending_for_sigwait(these)
    })?;
    match taken {
        None => Some(Err(SyscallError::EAGAIN)),
        Some((sig, info)) => {
            if !uinfo.is_null() {
                let mut raw = [0u8; 128];
                info.write_wire_bytes(&mut raw);
                if let Err(e) = copy_to_user(uinfo, &raw) {
                    return Some(Err(e));
                }
            }
            Some(Ok(sig.as_i32() as usize))
        }
    }
}

/// 128-byte `siginfo_t` to `uinfo` when non-null, and returns the signal number.
/// Never restarted by `SA_RESTART`.
pub(super) fn sys_rt_sigtimedwait(
    uthese: *const u8,
    uinfo: *mut u8,
    uts: *const u8,
    sigsetsize: usize,
) -> SyscallResult {
    if sigsetsize != LINUX_KERNEL_SIGSET_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if uthese.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut mask_bytes = [0u8; LINUX_KERNEL_SIGSET_SIZE];
    copy_from_user(&mut mask_bytes, uthese)?;
    // Linux do_sigtimedwait strips SIGKILL and SIGSTOP from the wait set.
    let these = u64::from_ne_bytes(mask_bytes) & !crate::signal::uncatchable_mask();

    if !uinfo.is_null() {
        verify_user_memory(uinfo as *const u8, 128, true)?;
    }

    const NS_PER_MS: u64 = 1_000_000;
    let timeout_ms: Option<u64> = if !uts.is_null() {
        let mut ts = TimeSpec::default();
        // lint-repr-c-copy: allow (no-padding: TimeSpec {i64,i64} = 16 bytes; user→kernel)
        let ts_bytes = unsafe {
            core::slice::from_raw_parts_mut(
                &mut ts as *mut TimeSpec as *mut u8,
                core::mem::size_of::<TimeSpec>(),
            )
        };
        crate::usercopy::copy_from_user_safe(ts_bytes, uts).map_err(|_| SyscallError::EFAULT)?;
        if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
            return Err(SyscallError::EINVAL);
        }
        let total_ns = (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64);
        let ms = if total_ns == 0 {
            0
        } else {
            (total_ns / NS_PER_MS)
                .saturating_add(if total_ns % NS_PER_MS != 0 { 1 } else { 0 })
                .max(1)
        };
        Some(ms)
    } else {
        None
    };

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let start = crate::time::get_ticks();
    let deadline_tick: Option<u64> = timeout_ms.map(|t| {
        if t == 0 {
            0
        } else {
            let fresh = start.saturating_add(t);
            super::ptrace::take_ptrace_restart_deadline(pid, 128)
                .map_or(fresh, |saved| saved.min(fresh))
        }
    });

    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // RAII guard clearing `sigwait_mask` and `sleep_until_tick` on every exit path,
    // and retargeting any blocked group-shared signals that were directed to this
    // thread solely because of `sigwait_mask`.
    struct SigtimedwaitGuard<'a> {
        pid: ProcessId,
        proc_arc: &'a ProcessArc,
    }
    impl Drop for SigtimedwaitGuard<'_> {
        fn drop(&mut self) {
            let is_current = current_pid() == Some(self.pid);
            let retarget = {
                let mut proc = self.proc_arc.lock();
                proc.sigwait_mask = 0;
                proc.sleep_until_tick
                    .store(0, core::sync::atomic::Ordering::Release);
                if proc.state == ProcessState::Blocked {
                    proc.enter_ready_at(crate::get_ticks());
                }
                if is_current
                    && proc.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                    && !proc.is_sleep_armed()
                    && matches!(proc.state, ProcessState::Running | ProcessState::Ready)
                    && !proc.eevdf.is_exec_active()
                {
                    proc.arm_exec_clock_now();
                }
                let released = proc.recalc_shared_signals_mask(false);
                (released != 0).then(|| (Arc::clone(&proc.thread_group), released))
            };
            if let Some((group, released)) = retarget {
                crate::process::retarget_shared_signals_mask(self.pid, &group, released);
            }
        }
    }
    let _guard = SigtimedwaitGuard {
        pid,
        proc_arc: &proc_arc,
    };

    loop {
        // Phase 1: Atomically check pending target signals, other deliverable
        // signals, abort/ptrace state, deadline expiry, and arm `sigwait_mask` +
        // `Blocked` (infinite wait) or `sleep_until_tick` (timed wait) under
        // IRQs-off + PCB lock to close any lost-wakeup window against `send_signal`.
        enum SigwaitStep {
            Taken((crate::signal::Signal, crate::signal::SigInfo)),
            OtherDeliverable,
            Abort,
            Traced,
            TimedOut,
            ArmedBlocked,
            ArmedTimed(u64),
        }
        let step = signal_wait_step(&proc_arc, |proc| {
            if let Some(pair) = proc.take_pending_for_sigwait(these) {
                proc.sigwait_mask = 0;
                proc.sleep_until_tick
                    .store(0, core::sync::atomic::Ordering::Release);
                return SigwaitStep::Taken(pair);
            }
            if proc
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
                || proc.exec_handoff.is_some()
            {
                return SigwaitStep::Abort;
            }
            if proc.tracer_pid.is_some()
                && (proc.ptrace_request_stop_sig != 0
                    || crate::signal::has_ptrace_stop_signal_locked(proc))
            {
                return SigwaitStep::Traced;
            }
            let actions = proc.sigactions.lock();
            let ptrace_bit = proc.ptrace_pending_bits();
            let other_deliverable = crate::signal::select_for_delivery(
                (proc.wait_pending_bits() | ptrace_bit)
                    & !these
                    & !crate::signal::uncatchable_mask(),
                proc.blocked,
                &actions,
                crate::signal::DeliveryMode::AnyActionable,
            )
            .is_some();
            drop(actions);
            if other_deliverable {
                return SigwaitStep::OtherDeliverable;
            }
            let now = crate::time::get_ticks();
            match deadline_tick {
                Some(0) => return SigwaitStep::TimedOut,
                Some(dl) if now >= dl => return SigwaitStep::TimedOut,
                Some(dl) => {
                    proc.sigwait_mask = these;
                    proc.sleep_until_tick
                        .store(dl, core::sync::atomic::Ordering::Release);
                    SigwaitStep::ArmedTimed(dl)
                }
                None => {
                    proc.sigwait_mask = these;
                    proc.enter_blocked_at(now);
                    SigwaitStep::ArmedBlocked
                }
            }
        });

        match step {
            SigwaitStep::Taken((sig, info)) => {
                if !uinfo.is_null() {
                    let mut wire = [0u8; 128];
                    info.write_wire_bytes(&mut wire);
                    copy_to_user(uinfo, &wire)?;
                }
                return Ok(sig.as_u8() as usize);
            }
            SigwaitStep::Abort | SigwaitStep::OtherDeliverable => {
                return Err(SyscallError::EINTR);
            }
            SigwaitStep::TimedOut => {
                return Err(SyscallError::EAGAIN);
            }
            SigwaitStep::Traced => {
                if wait_should_abort(pid) {
                    return Err(SyscallError::EINTR);
                }
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::None => {
                        if let Some(dl) = deadline_tick {
                            if dl == 0 || crate::time::get_ticks() >= dl {
                                return Err(SyscallError::EAGAIN);
                            }
                        }
                        crate::drain_and_force_reschedule();
                    }
                    super::ptrace::WaitPtraceAction::ContinueWait => {}
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                        if let Some(dl) = deadline_tick.filter(|&d| d > 0) {
                            super::ptrace::save_ptrace_restart_deadline(pid, 128, dl);
                        }
                        return Err(SyscallError::EINTR);
                    }
                }
                continue;
            }
            SigwaitStep::ArmedTimed(dl) => {
                crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), dl);
                crate::drain_and_force_reschedule();
                let snap = crate::wait_kick::snapshot();
                let should_halt = signal_wait_step(&proc_arc, |proc| {
                    let now = crate::time::get_ticks();
                    now < dl
                        && proc
                            .sleep_until_tick
                            .load(core::sync::atomic::Ordering::Acquire)
                            != 0
                        && !proc
                            .pending_kill
                            .load(core::sync::atomic::Ordering::Acquire)
                        && proc.exec_handoff.is_none()
                        && proc.ptrace_request_stop_sig == 0
                        && (proc.wait_pending_bits() & (!proc.blocked | these)) == 0
                        && (proc.ptrace_pending_bits() & these) == 0
                });
                if should_halt {
                    crate::wait_kick::halt_blocked_wait(snap);
                }
            }
            SigwaitStep::ArmedBlocked => loop {
                crate::drain_and_force_reschedule();
                let snap = crate::wait_kick::snapshot();
                let still_blocked = signal_wait_step(&proc_arc, |proc| {
                    if proc
                        .pending_kill
                        .load(core::sync::atomic::Ordering::Acquire)
                        || proc.exec_handoff.is_some()
                        || proc.ptrace_request_stop_sig != 0
                        || (proc.wait_pending_bits() & (!proc.blocked | these)) != 0
                        || (proc.ptrace_pending_bits() & these) != 0
                    {
                        if proc.state == ProcessState::Blocked {
                            proc.enter_ready_at(crate::get_ticks());
                        }
                        return false;
                    }
                    proc.state == ProcessState::Blocked
                });
                if !still_blocked {
                    break;
                }
                crate::wait_kick::halt_blocked_wait(snap);
                let woke = signal_wait_step(&proc_arc, |proc| {
                    if proc
                        .pending_kill
                        .load(core::sync::atomic::Ordering::Acquire)
                        || proc.exec_handoff.is_some()
                        || proc.ptrace_request_stop_sig != 0
                        || (proc.wait_pending_bits() & (!proc.blocked | these)) != 0
                        || (proc.ptrace_pending_bits() & these) != 0
                    {
                        if proc.state == ProcessState::Blocked {
                            proc.enter_ready_at(crate::get_ticks());
                        }
                        return true;
                    }
                    proc.state != ProcessState::Blocked
                });
                if woke {
                    break;
                }
            },
        }
    }
}

/// Decode a raw 24-byte `ucontext.uc_stack` (`stack_t`) snapshot copied from
/// user memory during `rt_sigreturn(2)`.
#[inline]
pub(super) fn parse_uc_stack_bytes(bytes: &[u8; crate::signal_frame::UC_STACK_SIZE]) -> StackT {
    let ss_sp = u64::from_ne_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let ss_flags = i32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let ss_size = u64::from_ne_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]) as usize;
    StackT {
        ss_sp,
        ss_flags,
        _pad: 0,
        ss_size,
    }
}

/// Apply Linux `restore_altstack(&uc->uc_stack)` semantics during `rt_sigreturn(2)`:
/// strips `SS_ONSTACK`, evaluates against the restored user RSP (not the handler RSP),
/// and ignores non-EFAULT validation errors (e.g. returning onto an active altstack
/// or a synthetic user ucontext) just like Linux `kernel/signal.c`.
#[inline]
pub(super) fn restore_uc_stack_locked(
    current: &mut crate::signal::SigAltStack,
    restored_rsp: u64,
    mut uc_stack: StackT,
) {
    uc_stack.ss_flags &= !(crate::signal::SS_ONSTACK as i32);
    if let Ok((next, _)) = apply_sigaltstack_update(*current, restored_rsp, Some(uc_stack)) {
        *current = next;
    }
}

/// Pure validator/updater for `sigaltstack(2)` (unit-testable without a live PCB).
pub(super) fn apply_sigaltstack_update(
    current: crate::signal::SigAltStack,
    user_rsp: u64,
    new_req: Option<StackT>,
) -> Result<(crate::signal::SigAltStack, StackT), SyscallError> {
    use crate::signal::{SigAltStack, MINSIGSTKSZ, SS_AUTODISARM, SS_DISABLE};

    let on_stack = current.on_stack(user_rsp);
    let (old_sp, old_flags, old_size) = current.as_stack_t_fields(user_rsp);
    let old_stack = StackT {
        ss_sp: old_sp,
        ss_flags: old_flags as i32,
        _pad: 0,
        ss_size: old_size as usize,
    };

    let next = match new_req {
        None => current,
        Some(req) => {
            if on_stack {
                return Err(SyscallError::EPERM);
            }
            let raw_flags = req.ss_flags as u32;
            let mode = raw_flags & !SS_AUTODISARM;
            let autodisarm = raw_flags & SS_AUTODISARM;
            if mode != 0 && mode != SS_DISABLE {
                return Err(SyscallError::EINVAL);
            }
            if mode == SS_DISABLE {
                if autodisarm != 0 {
                    return Err(SyscallError::EINVAL);
                }
                SigAltStack::disabled()
            } else {
                if req.ss_size < MINSIGSTKSZ {
                    return Err(SyscallError::ENOMEM);
                }
                let end = req
                    .ss_sp
                    .checked_add(req.ss_size as u64)
                    .ok_or(SyscallError::EINVAL)?;
                if req.ss_sp == 0
                    || !crate::signal_frame::is_canonical_user_addr(req.ss_sp)
                    || !crate::signal_frame::is_canonical_user_addr(end - 1)
                {
                    return Err(SyscallError::EINVAL);
                }
                SigAltStack {
                    sp: req.ss_sp,
                    size: req.ss_size as u64,
                    flags: autodisarm,
                }
            }
        }
    };

    Ok((next, old_stack))
}

/// sys_sigaltstack - set and/or get alternate signal stack context (131).
pub(super) fn sys_sigaltstack(
    ss: *const u8,
    old_ss: *mut u8,
    entry_proc: Option<&ProcessArc>,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    // Zero-lock fast path for pure query `sigaltstack(NULL, old_ss)`.
    if ss.is_null() {
        if let Some(cache) = fast_cache {
            if !old_ss.is_null() {
                let current = crate::signal::SigAltStack {
                    sp: cache.altstack_sp,
                    size: cache.altstack_size,
                    flags: cache.altstack_flags,
                };
                let user_rsp = with_current_syscall_frame(|f| f.rsp).unwrap_or(0);
                let (_, old_stack) = apply_sigaltstack_update(current, user_rsp, None)?;
                // lint-repr-c-copy: allow (StackT is 24-byte #[repr(C)] with explicit _pad; kernel→user)
                let bytes = unsafe {
                    core::slice::from_raw_parts(
                        &old_stack as *const StackT as *const u8,
                        core::mem::size_of::<StackT>(),
                    )
                };
                copy_to_user(old_ss, bytes)?;
            }
            return Ok(0);
        }
    }

    let new_req: Option<StackT> = if !ss.is_null() {
        let mut req = StackT::default();
        // lint-repr-c-copy: allow (StackT is 24-byte #[repr(C)] with explicit _pad; user→kernel)
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                &mut req as *mut StackT as *mut u8,
                core::mem::size_of::<StackT>(),
            )
        };
        copy_from_user(bytes, ss)?;
        Some(req)
    } else {
        None
    };

    if new_req.is_some() && !old_ss.is_null() {
        verify_user_memory(old_ss as *const u8, core::mem::size_of::<StackT>(), true)?;
    }

    let fallback;
    let proc_arc = match entry_proc {
        Some(arc) => arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            fallback = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &fallback
        }
    };
    let user_rsp = with_current_syscall_frame(|f| f.rsp).unwrap_or(0);

    let old_stack = {
        let mut proc = proc_arc.lock();
        let (next, old_stack) = apply_sigaltstack_update(proc.sigaltstack, user_rsp, new_req)?;
        if new_req.is_some() && next != proc.sigaltstack {
            proc.sigaltstack = next;
            proc.bump_task_slow_event_seq();
        }
        old_stack
    };

    if !old_ss.is_null() {
        // lint-repr-c-copy: allow (StackT is 24-byte #[repr(C)] with explicit _pad; kernel→user)
        let bytes = unsafe {
            core::slice::from_raw_parts(
                &old_stack as *const StackT as *const u8,
                core::mem::size_of::<StackT>(),
            )
        };
        copy_to_user(old_ss, bytes)?;
    }
    Ok(0)
}

/// Pure Linux `signal(7)` restartability predicate for `SA_RESTART`.
///
/// Only blocking I/O, wait, socket accept/send/recv (when no `SO_RCVTIMEO` /
/// `SO_SNDTIMEO` is armed — checked by [`should_restart_syscall`]), `flock`,
/// blocking `ioctl`, blocking FIFO `open`/`openat`, POSIX message-queue waits
/// without timeout, `fcntl(F_*SETLKW)`, and timeout-less
/// `FUTEX_WAIT`/`FUTEX_WAIT_BITSET` restart when returning `EINTR` into an
/// `SA_RESTART` handler. Time-bounded waits (`nanosleep`, `poll`, `ppoll`,
/// `select`, `pselect6`, `rt_sigsuspend`, `rt_sigtimedwait`, `recvmmsg`),
/// System V IPC (`semop`, `msgsnd`, `msgrcv`), and `connect` NEVER restart.
#[inline]
pub(super) fn is_restartable_syscall(syscall_num: u64, args: &[u64; 6]) -> bool {
    use seccomp::syscall_table as st;
    match syscall_num {
        st::SYS_READ
        | st::SYS_WRITE
        | st::SYS_READV
        | st::SYS_WRITEV
        | st::SYS_OPEN
        | st::SYS_OPENAT
        | st::SYS_IOCTL
        | st::SYS_FLOCK
        | st::SYS_WAIT4
        | st::SYS_WAITID
        | st::SYS_ACCEPT
        | st::SYS_ACCEPT4
        | st::SYS_SENDTO
        | st::SYS_RECVFROM
        | st::SYS_SENDMSG
        | st::SYS_RECVMSG
        | st::SYS_SENDMMSG => true,
        st::SYS_MQ_TIMEDSEND | st::SYS_MQ_TIMEDRECEIVE => {
            // Restartable only when abs_timeout (arg4) is NULL.
            args[4] == 0
        }
        st::SYS_FUTEX => {
            let op = (args[1] as u32) & 0x7f;
            let timeout_ptr = args[3];
            // FUTEX_WAIT (0) or FUTEX_WAIT_BITSET (9) with NULL timeout only.
            (op == 0 || op == 9) && timeout_ptr == 0
        }
        st::SYS_FCNTL => {
            // F_SETLKW (7) and F_OFD_SETLKW (38) are SA_RESTART-restartable per Linux signal(7).
            matches!(args[1] as i32, 7 | 38)
        }
        _ => false,
    }
}

/// Check whether `fd` in the current process is a socket with an active
/// `SO_RCVTIMEO` (`is_send == false`) or `SO_SNDTIMEO` (`is_send == true`).
/// Per Linux `signal(7)`, socket I/O syscalls on sockets with a timeout set
/// must NOT be restarted under `SA_RESTART`.
fn fd_has_socket_timeout(fd: i32, is_send: bool) -> bool {
    enum SockLookup {
        Inet(u64),
        Unix(u64, Option<Arc<crate::unix_socket::UnixSocketState>>),
        Packet(Option<Arc<crate::packet_sock::PacketSocketState>>),
    }
    let Some(pid) = current_pid() else {
        return false;
    };
    let lookup = crate::process::with_process_ref(pid, |p| {
        let proc = p.lock();
        let desc = proc.get_fd(fd)?;
        let any = desc.as_any();
        if let Some(sf) = any.downcast_ref::<SocketFile>() {
            Some(SockLookup::Inet(sf.socket_id))
        } else if let Some(usf) = any.downcast_ref::<UnixSocketFile>() {
            Some(SockLookup::Unix(usf.unix_id, usf.cached_sock_upgrade()))
        } else if !is_send {
            any.downcast_ref::<PacketSocketFile>()
                .map(|pkt| SockLookup::Packet(pkt.cached_sock_upgrade()))
        } else {
            None
        }
    })
    .flatten();
    match lookup {
        Some(SockLookup::Inet(socket_id)) => {
            net::socket_table().get(socket_id).is_some_and(|sock| {
                if is_send {
                    sock.sndtimeo_us() > 0
                } else {
                    sock.rcvtimeo_us() > 0
                }
            })
        }
        Some(SockLookup::Unix(unix_id, cached)) => cached
            .or_else(|| crate::unix_socket::get_unix_socket(unix_id))
            .is_some_and(|sock| {
                if is_send {
                    sock.sndtimeo_us() > 0
                } else {
                    sock.rcvtimeo_us() > 0
                }
            }),
        Some(SockLookup::Packet(Some(sock))) => sock.rcvtimeo_us() > 0,
        _ => false,
    }
}

/// Full Linux `signal(7)` `SA_RESTART` check, excluding socket I/O calls whose
/// target FD has `SO_RCVTIMEO` or `SO_SNDTIMEO` configured.
#[inline]
pub(super) fn should_restart_syscall(syscall_num: u64, args: &[u64; 6]) -> bool {
    if !is_restartable_syscall(syscall_num, args) {
        return false;
    }
    use seccomp::syscall_table as st;
    match syscall_num {
        st::SYS_READ
        | st::SYS_READV
        | st::SYS_RECVFROM
        | st::SYS_RECVMSG
        | st::SYS_ACCEPT
        | st::SYS_ACCEPT4 => !fd_has_socket_timeout(args[0] as i32, false),
        st::SYS_WRITE | st::SYS_WRITEV | st::SYS_SENDTO | st::SYS_SENDMSG | st::SYS_SENDMMSG => {
            !fd_has_socket_timeout(args[0] as i32, true)
        }
        _ => true,
    }
}

/// Choose the target stack top, red-zone policy, and `SigframeStack` provenance
/// for signal delivery, honoring `SA_ONSTACK` + `sigaltstack(2)`.
///
/// Matches Linux `get_sigframe()`: if `interrupted_rsp` is ALREADY on the
/// enabled alternate signal stack, keep nested signal frames bounded inside
/// `[altstack.sp, interrupted_rsp)` (preserving the red zone) even when the
/// inner handler did NOT set `SA_ONSTACK`. Only require `SA_ONSTACK` when
/// switching onto the alternate stack from a different stack.
#[inline]
pub(super) fn choose_altstack_target(
    interrupted_rsp: u64,
    sa_flags: u64,
    altstack: crate::signal::SigAltStack,
) -> Option<(u64, bool, crate::signal_frame::SigframeStack)> {
    if !altstack.is_enabled() {
        return None;
    }
    let top = altstack.top()?;
    let on_main = main_sigframe_stack(altstack.sp).is_some();
    let stack = crate::signal_frame::SigframeStack::AltStack {
        floor: altstack.sp,
        ceiling: top,
        on_main_stack: on_main,
    };
    if altstack.on_stack(interrupted_rsp) {
        // Already running on the alternate signal stack: continue downward from
        // the current RSP within `[altstack.sp, top)` (keep red zone).
        return Some((interrupted_rsp, true, stack));
    }
    if (sa_flags & crate::signal::SA_ONSTACK) == 0 {
        return None;
    }
    // Switch onto the top of the alternate signal stack (no red zone above top).
    Some((top, false, stack))
}

#[inline]
fn active_sigframe_stack_for_rsp(
    rsp: u64,
    signal_frames: &crate::signal_frame::SignalFrameTracker,
) -> Option<crate::signal_frame::SigframeStack> {
    let (floor, ceiling) = signal_frames.active_stack_bounds_for_rsp(rsp)?;
    Some(crate::signal_frame::SigframeStack::AltStack {
        floor,
        ceiling,
        on_main_stack: main_sigframe_stack(floor).is_some(),
    })
}

/// Resolve stack provenance for a non-switching signal delivery while holding
/// the task's PCB lock, falling back to active tracked signal-frame stack
/// bounds when `SS_AUTODISARM` (or a replacement `sigaltstack(2)`) disarmed a
/// `.bss` or heap alternate signal stack while an outer handler still runs on it.
#[inline]
fn resolve_sigframe_stack_locked(
    rsp: u64,
    proc: &crate::process::Process,
) -> crate::signal_frame::SigframeStack {
    if let Some(main) = main_sigframe_stack(rsp) {
        return main;
    }
    let vma = {
        let mm = proc.mm.lock();
        locate_sigframe_vma(rsp, &mm.mmap_regions)
    };
    if let Some(active) = active_sigframe_stack_for_rsp(rsp, &proc.signal_frames) {
        match vma {
            crate::signal_frame::SigframeStack::Unlocatable => return active,
            crate::signal_frame::SigframeStack::Mmap {
                floor: vf,
                ceiling: vc,
            } => {
                if active.layout_floor(rsp) >= vf && active.layout_ceiling(rsp) <= vc {
                    return active;
                }
            }
            _ => {}
        }
    }
    vma
}

#[inline]
fn build_signal_frame_record_locked(
    interrupted_rsp: u64,
    frame_base: u64,
    target_rsp: u64,
    skip_red_zone: bool,
    stack: crate::signal_frame::SigframeStack,
    proc: &crate::process::Process,
    irq_context: bool,
) -> crate::signal_frame::SignalFrameRecord {
    let switched_from = if !skip_red_zone {
        let caller_stack = if irq_context {
            resolve_sigframe_stack_irq(interrupted_rsp, proc)
        } else {
            resolve_sigframe_stack_locked(interrupted_rsp, proc)
        };
        match caller_stack {
            crate::signal_frame::SigframeStack::Unlocatable => None,
            s => Some((interrupted_rsp, s.layout_ceiling(interrupted_rsp))),
        }
    } else {
        None
    };
    crate::signal_frame::SignalFrameRecord::new(
        frame_base,
        stack.layout_floor(target_rsp),
        stack.layout_ceiling(target_rsp),
        switched_from,
    )
}

/// sys_rt_sigreturn - restore the interrupted context after a handler returns (15).
///
/// M0 item 5 (sub-slice 1a). SROP-DEFENDED: validates the restored RIP/RSP (canonical,
/// low-half), sanitizes RFLAGS, IGNORES the user CS/SS (SYSRET reloads the fixed user
/// selectors), re-derives the fpstate at a FIXED offset (never trusting the in-frame
/// pointer) and masks MXCSR so the exit-path `fxrstor64` cannot #GP. Restores the
/// pre-handler blocked mask from the PCB (never from `uc_sigmask`). ANY failure
/// terminates with SIGSEGV (139) — a forged context never resumes.
pub(super) fn sys_rt_sigreturn(
    entry_proc: Option<&ProcessArc>,
    fast_clean_tail_out: &mut bool,
    entry_event_seq_out: &mut u64,
) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = match entry_proc {
        Some(arc) => Arc::clone(arc),
        None => get_process(pid).ok_or(SyscallError::ESRCH)?,
    };

    // Single PCB lock: verify live handler frame AND capture validated `saved_frame_ptr`.
    let frame_ptr = {
        let mut proc = proc_arc.lock();
        if proc.saved_frame_ptr == 0 || proc.saved_frame_owner != pid as u64 {
            drop(proc);
            drop(proc_arc);
            terminate_bad_signal_frame(pid);
        }
        let user_rsp = unsafe { (*(proc.saved_frame_ptr as *const SyscallFrame)).rsp };
        if proc.signal_frames.retire_unwound(user_rsp) > 0 {
            crate::probes::sync_uprobe_steps_sig_depth(proc.pid, proc.signal_frames.depth(), None);
        }
        if proc.signal_frames.is_empty() {
            drop(proc);
            drop(proc_arc);
            terminate_bad_signal_frame(pid);
        }
        proc.saved_frame_ptr
    };

    // Cache the hardware MXCSR mask once so repeated rt_sigreturn calls avoid
    // an extra `xsave64` just to read `fx[28..32]`.
    static CACHED_CPU_MXCSR_MASK: core::sync::atomic::AtomicU32 =
        core::sync::atomic::AtomicU32::new(u32::MAX);
    let cached_mask = CACHED_CPU_MXCSR_MASK.load(AtomicOrdering::Relaxed);
    let (uc_va, cpu_mxcsr_mask) = unsafe {
        let frame = &*(frame_ptr as *const SyscallFrame);
        let rsp = frame.rsp;
        if cached_mask != u32::MAX {
            (rsp, cached_mask)
        } else {
            let fx_ptr = (frame_ptr as usize + helpers::SYSCALL_FRAME_BYTES) as *mut u8;
            #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
            crate::fpu::save_fpu_state_syscall(fx_ptr);
            let fx = &*(fx_ptr as *const [u8; crate::fpu::FPU_STATE_SIZE]);
            let mask = u32::from_ne_bytes([fx[28], fx[29], fx[30], fx[31]]);
            if mask != u32::MAX {
                CACHED_CPU_MXCSR_MASK.store(mask, AtomicOrdering::Relaxed);
            }
            (rsp, mask)
        }
    };

    // Copy mcontext into uninitialized stack buffer (zero redundant 192B fill); SROP-validate.
    let mc_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_MCONTEXT_FROM_UC)
        .unwrap_or(0);
    let mut mc_uninit =
        [core::mem::MaybeUninit::<u8>::uninit(); crate::signal_frame::MCONTEXT_SIZE];
    if crate::usercopy::copy_from_user_uninit(&mut mc_uninit, mc_va as *const u8).is_err() {
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }
    // SAFETY: `copy_from_user_uninit` initialized all `MCONTEXT_SIZE` bytes.
    let mc: &[u8; crate::signal_frame::MCONTEXT_SIZE] =
        unsafe { &*(mc_uninit.as_ptr() as *const [u8; crate::signal_frame::MCONTEXT_SIZE]) };
    let restored = match crate::signal_frame::parse_and_validate_mcontext(mc) {
        Ok(r) => r,
        Err(()) => {
            drop(proc_arc);
            terminate_bad_signal_frame(pid);
        }
    };

    // Copy uc_stack from user ucontext so `rt_sigreturn(2)` re-arms
    // `SS_AUTODISARM` or restores an alternate signal stack modified before return.
    let uc_stack_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_UC_STACK_FROM_UC)
        .unwrap_or(0);
    let mut uc_stack_uninit =
        [core::mem::MaybeUninit::<u8>::uninit(); crate::signal_frame::UC_STACK_SIZE];
    if crate::usercopy::copy_from_user_uninit(&mut uc_stack_uninit, uc_stack_va as *const u8)
        .is_err()
    {
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }
    let uc_stack_bytes: &[u8; crate::signal_frame::UC_STACK_SIZE] =
        unsafe { &*(uc_stack_uninit.as_ptr() as *const [u8; crate::signal_frame::UC_STACK_SIZE]) };
    let restored_uc_stack = parse_uc_stack_bytes(uc_stack_bytes);

    // Copy uc_sigmask from user ucontext so handlers that modify uc_sigmask
    // (such as musl's SIGCANCEL handler during pthread_cancel) have their
    // updated signal mask installed atomically on return (SIGKILL/SIGSTOP stripped).
    let sigmask_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_SIGMASK_FROM_UC)
        .unwrap_or(0);
    let mut sigmask_uninit = [core::mem::MaybeUninit::<u8>::uninit(); 8];
    if crate::usercopy::copy_from_user_uninit(&mut sigmask_uninit, sigmask_va as *const u8).is_err()
    {
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }
    let sigmask_bytes: &[u8; 8] = unsafe { &*(sigmask_uninit.as_ptr() as *const [u8; 8]) };
    let restored_sigmask = u64::from_ne_bytes(*sigmask_bytes);

    // Copy fpstate directly into the live kernel syscall-stack FPU slot
    // (on fault we terminate with SIGSEGV and never return, so direct staging
    // eliminates both an 832B stack zero-fill and an 832B memcpy).
    let fp_va = uc_va
        .checked_add(crate::signal_frame::SIGRETURN_FPSTATE_FROM_UC)
        .unwrap_or(0);
    let fx_ptr = (frame_ptr as usize + helpers::SYSCALL_FRAME_BYTES) as *mut u8;
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let fx_uninit: &mut [core::mem::MaybeUninit<u8>] = unsafe {
        core::slice::from_raw_parts_mut(
            fx_ptr.cast::<core::mem::MaybeUninit<u8>>(),
            crate::signal_frame::FXSAVE_SIZE,
        )
    };
    if crate::usercopy::copy_from_user_uninit(fx_uninit, fp_va as *const u8).is_err() {
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }
    let fx_live: &mut [u8; crate::signal_frame::FXSAVE_SIZE] =
        unsafe { &mut *(fx_ptr as *mut [u8; crate::signal_frame::FXSAVE_SIZE]) };
    crate::signal_frame::sanitize_inbound_fxsave(fx_live, cpu_mxcsr_mask);

    // Restore the interrupted register state into the live frame and commit
    // hardware FPU state directly (no extra PCB lock; we never blocked).
    const RFLAGS_TF: u64 = 1 << 8;
    let divergent_rcx_r11 = restored.rcx != restored.rip
        || restored.r11 != restored.rflags
        || (restored.rflags & RFLAGS_TF) != 0;
    unsafe {
        let frame = &mut *(frame_ptr as *mut SyscallFrame);
        frame.rax = restored.rax;
        frame.rbx = restored.rbx;
        frame.rcx = if divergent_rcx_r11 {
            restored.rcx
        } else {
            restored.rip
        };
        frame.rdx = restored.rdx;
        frame.rsi = restored.rsi;
        frame.rdi = restored.rdi;
        frame.rbp = restored.rbp;
        frame.rsp = restored.rsp;
        frame.r8 = restored.r8;
        frame.r9 = restored.r9;
        frame.r10 = restored.r10;
        frame.r11 = if divergent_rcx_r11 {
            restored.r11
        } else {
            restored.rflags
        };
        frame.r12 = restored.r12;
        frame.r13 = restored.r13;
        frame.r14 = restored.r14;
        frame.r15 = restored.r15;
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        crate::fpu::restore_fpu_state(fx_ptr);
    }

    // Restore the pre-handler blocked mask + clear handler-live state, and
    // snapshot whether the return tail is clean to avoid a redundant 3rd PCB lock.
    let clean_post_seq = {
        let mut proc = proc_arc.lock();
        if divergent_rcx_r11 {
            proc.ptrace_irq_rip_rflags
                .set_syscall(restored.rip, restored.rflags, frame_ptr);
        } else {
            proc.ptrace_irq_rip_rflags.clear();
        }
        cpu_local::current_cpu().set_syscall_iretq_pending(divergent_rcx_r11);
        proc.blocked = restored_sigmask & !crate::signal::uncatchable_mask();
        restore_uc_stack_locked(&mut proc.sigaltstack, restored.rsp, restored_uc_stack);
        let _ = proc.signal_frames.pop_on_sigreturn();
        crate::probes::sync_uprobe_steps_sig_depth(
            proc.pid,
            proc.signal_frames.depth(),
            Some(restored.rip),
        );
        proc.bump_task_slow_event_seq();
        // Sample the post-mutation epoch BEFORE inspecting pending signals and
        // restrict the clean-tail optimization to single-member thread groups
        // (matching fast sigreturn) so a sibling thread publishing a shared
        // signal cannot slip past the return-tail epoch check.
        let post_seq = crate::process::syscall_slow_event_seq();
        let is_clean = !divergent_rcx_r11
            && proc.pending_bits() == 0
            && proc.ptrace_pending_bits() == 0
            && !proc.pending_kill.load(AtomicOrdering::Acquire)
            && proc.exec_handoff.is_none()
            && proc.tracer_pid.is_none()
            && proc.rseq_addr == 0
            && proc.poll_restore_blocked.is_none()
            && !proc.ptrace_interrupt_restart
            && proc.thread_group.members() == 1;
        is_clean.then_some(post_seq)
    };

    // Return the interrupted syscall's saved RAX (the exit asm does NOT reload RAX
    // from the frame — the dispatcher return value becomes RAX).
    if let Some(post_seq) = clean_post_seq {
        *fast_clean_tail_out = true;
        *entry_event_seq_out = post_seq;
    }
    Ok(restored.rax as usize)
}

/// Apply a DEFAULT-disposition signal at the syscall-return safe point (the current
/// task IS `pid`). Reached from `maybe_deliver_signal` when a pending bit's CURRENT
/// disposition is SIG_DFL — e.g. a handler-disposition signal was queued, then reset
/// to default by `rt_sigaction`/`exec` before the safe point drained it. Mirrors
/// `send_signal_inner`'s send-time default executor.
pub(super) fn apply_default_at_safepoint(
    pid: ProcessId,
    sig: crate::signal::Signal,
    from_ptrace_inject: bool,
) {
    use crate::signal::{
        pending_default_action, resolve_disposition, signal_exit_code, SignalAction,
    };
    let Some(arc) = get_process(pid) else { return };
    let mut stop_seq = None;
    let mut exit_code = None;
    let generation;
    {
        let mut proc = arc.lock();
        generation = proc.generation;
        let action = if from_ptrace_inject {
            if proc.ptrace_injected_sig != Some(sig) {
                return;
            }
            if (proc.blocked & !crate::signal::uncatchable_mask()) & sig.bit() != 0 {
                return;
            }
            let disp = resolve_disposition(&proc.sigactions.lock(), sig);
            match disp {
                crate::signal::Disposition::Default(act) => {
                    proc.consume_ptrace_injected();
                    act
                }
                _ => return,
            }
        } else {
            let Some(act) = pending_default_action(
                proc.pending_bits(),
                proc.blocked,
                &proc.sigactions.lock(),
                sig,
            ) else {
                return;
            };
            // G7: consume one instance, own set first, else the group's.
            if !proc.claim_pending(sig) {
                return;
            }
            proc.consume_own_pending(sig);
            act
        };
        match action {
            SignalAction::Terminate => {
                // Self-termination immediately follows after releasing all PCB owners.
                if proc.term_sig == 0 {
                    proc.term_sig = sig.as_u8();
                }
                proc.thread_group
                    .record_term_sig_if_unset(sig.as_u8() as u32);
                let _ = crate::process::request_process_exit_locked(
                    &mut proc,
                    signal_exit_code(sig),
                    crate::get_ticks(),
                );
                exit_code = Some(
                    proc.pending_exit_code
                        .load(core::sync::atomic::Ordering::Acquire),
                );
            }
            SignalAction::Stop => {
                if crate::process::try_mark_job_control_stopped_locked(&mut proc) {
                    let seq = proc.thread_group.record_stop_event(sig.as_u8());
                    crate::process::queue_seized_group_stop_locked(&mut proc, sig.as_u8());
                    stop_seq = Some(seq);
                }
            }
            SignalAction::Continue | SignalAction::Ignore => {}
        }
    }
    drop(arc);
    if let Some(code) = exit_code {
        crate::process::terminate_group_self_and_halt(pid, code);
    }
    if let Some(seq) = stop_seq {
        // G7 (review D2): a stop stops the whole group, as at send time.
        let _ = crate::process::propagate_group_job_control(pid, false, Some(seq));
        crate::process::notify_parent_of_job_control_event(pid, true, sig.as_u8());
        crate::process::wait_for_job_control_resume(pid, generation);
    }
}

/// M0 item 5 (sub-slice 1a): deliver ONE pending handler signal at the syscall-return
/// safe point. `result` is the about-to-be-returned syscall value — saved into the
/// sigframe so `rt_sigreturn` restores the interrupted context's RAX (the EINTR /
/// partial-op short-count contract). May not return (fatal SIGSEGV / racing SIGKILL).
///
/// Sub-slice 1a delivers only when the mutable frame accessor yields a live frame
/// (a non-blocking syscall return); a syscall that blocked-and-resumed has a zeroed
/// `frame_ptr`, so delivery is SAFELY DEFERRED to the task's next non-blocking return
/// (waking a blocked-in-syscall target is 1b). No blocked-waiter wake here.
/// On exec, every installed user
/// handler resets to SIG_DFL (SIG_IGN is PRESERVED, per POSIX); the blocked mask and pending
/// set are untouched. The SOLE handler-reset path, so a self-test exercising THIS fn is a
/// true witness of the production reset (dev-v29: not a constant mirror).
pub(crate) fn reset_sigactions_for_exec(
    sigactions: &mut [crate::signal::SigAction; crate::signal::NSIG],
) {
    for sa in sigactions.iter_mut() {
        if sa.is_handler() {
            *sa = crate::signal::SigAction::default_action();
        }
    }
}

/// Pin EXEC-SIGNAL-SAFEPOINT-CONJUNCTION leg (b) by exercising the PRODUCTION
/// `reset_sigactions_for_exec`. The runtime `exec_in_progress` tripwire in
/// `maybe_deliver_signal` (legs a/c enforcement) needs a live process to lock, so it is
/// covered by the boot / SMP exec paths, not this pure test.
pub fn run_exec_signal_safepoint_self_test() {
    use crate::signal::{SigAction, NSIG, SIG_IGN};
    let mut t: [SigAction; NSIG] = [SigAction::default_action(); NSIG];
    t[0].handler = 0x4000_1000; // a real user handler at index 0
    t[1].handler = SIG_IGN; // SIG_IGN at index 1
    reset_sigactions_for_exec(&mut t);
    assert!(
        !t[0].is_handler(),
        "leg-b: exec must reset a real handler to SIG_DFL"
    );
    assert_eq!(t[1].handler, SIG_IGN, "leg-b: exec must PRESERVE SIG_IGN");
    assert!(
        t.iter().all(|s| !s.is_handler()),
        "leg-b: no real handler survives exec"
    );
}

/// Classify the architectural main stack without taking a lock.
/// The window is deliberately half-open; an RSP exactly at `USER_STACK_TOP`
/// does not acquire main-stack growth authority.
#[inline]
pub(super) fn main_sigframe_stack(rsp: u64) -> Option<crate::signal_frame::SigframeStack> {
    let (start, end) = crate::elf_loader::user_stack_window();
    if (start as u64) <= rsp && rsp < end as u64 {
        Some(crate::signal_frame::SigframeStack::Main {
            floor: crate::elf_loader::user_stack_usable_floor(),
            ceiling: end as u64,
        })
    } else {
        None
    }
}

/// allocation-free, fail-closed VMA provenance lookup shared by
/// syscall-return and IRQ-return signal delivery.
///
/// The greatest base `<= rsp` is the only candidate. This is load-bearing at
/// adjacent mappings: a mapping beginning exactly at RSP wins over a lower VMA
/// whose exclusive top is RSP. If that upper candidate is invalid, we do not
/// fall back and grant the lower mapping authority over the frame write.
pub(super) fn locate_sigframe_vma<M>(rsp: u64, regions: &M) -> crate::signal_frame::SigframeStack
where
    M: MmapRegions,
{
    use crate::signal_frame::SigframeStack;

    let Ok(rsp_key) = usize::try_from(rsp) else {
        return SigframeStack::Unlocatable;
    };
    let Some((&base, &entry)) = regions.range(..=rsp_key).next_back() else {
        return SigframeStack::Unlocatable;
    };
    let len = entry.len();
    let Some(end) = base.checked_add(len) else {
        return SigframeStack::Unlocatable;
    };
    if len == 0
        || entry.is_prot_none()
        || entry.has_transient()
        || !entry.prot_write()
        || rsp_key < base
        || rsp_key > end
    {
        return SigframeStack::Unlocatable;
    }

    // `rsp == end` is the exact-top case: [frame_base, rsp) remains inside the
    // candidate. `rsp == base` is accepted as provenance too, but the layout
    // floor then rejects the downward frame rather than borrowing a lower VMA.
    SigframeStack::Mmap {
        floor: base as u64,
        ceiling: end as u64,
    }
}

/// Shared lookup for the production VMA map and the self-test map.
pub(super) trait MmapRegions {
    fn range(
        &self,
        range: impl core::ops::RangeBounds<usize>,
    ) -> impl DoubleEndedIterator<Item = (&usize, &MmapEntry)>;
}

impl MmapRegions for crate::fallible_map::FallibleOrderedMap<usize, MmapEntry> {
    fn range(
        &self,
        range: impl core::ops::RangeBounds<usize>,
    ) -> impl DoubleEndedIterator<Item = (&usize, &MmapEntry)> {
        self.range(range)
    }
}

impl MmapRegions for mm::admitted::BatchedRemovalMap<usize, MmapEntry> {
    fn range(
        &self,
        range: impl core::ops::RangeBounds<usize>,
    ) -> impl DoubleEndedIterator<Item = (&usize, &MmapEntry)> {
        self.range(range)
    }
}

/// Pure RF178-34 regression coverage for the shared VMA locator and the
/// half-open main-stack classifier. Map construction may allocate; the
/// production locator itself only performs a binary range lookup.
pub fn run_sigframe_stack_locator_self_test() {
    use crate::fallible_map::FallibleOrderedMap;
    use crate::signal_frame::SigframeStack;

    let (main_start, main_end) = crate::elf_loader::user_stack_window();
    let main_floor = crate::elf_loader::user_stack_usable_floor();
    assert_eq!(
        main_sigframe_stack(main_start as u64),
        Some(SigframeStack::Main {
            floor: main_floor,
            ceiling: main_end as u64,
        })
    );
    assert_eq!(
        main_sigframe_stack(main_end as u64 - 1),
        Some(SigframeStack::Main {
            floor: main_floor,
            ceiling: main_end as u64,
        })
    );
    assert_eq!(
        main_sigframe_stack(main_end as u64),
        None,
        "the main-stack window must remain half-open"
    );

    let write = MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE;
    let mut regions: FallibleOrderedMap<usize, MmapEntry> = FallibleOrderedMap::new();
    regions
        .try_insert(0x1000, MmapEntry::from_len_flags(0x1000, write))
        .expect("insert lower VMA");
    assert_eq!(
        locate_sigframe_vma(0x1800, &regions),
        SigframeStack::Mmap {
            floor: 0x1000,
            ceiling: 0x2000,
        },
        "an RSP inside a writable VMA must use its base"
    );
    assert_eq!(
        locate_sigframe_vma(0x2000, &regions),
        SigframeStack::Mmap {
            floor: 0x1000,
            ceiling: 0x2000,
        },
        "an exact-top RSP must use the VMA below it"
    );

    regions
        .try_insert(0x2000, MmapEntry::from_len_flags(0x1000, write))
        .expect("insert adjacent upper VMA");
    assert_eq!(
        locate_sigframe_vma(0x2000, &regions),
        SigframeStack::Mmap {
            floor: 0x2000,
            ceiling: 0x3000,
        },
        "at adjacency, the upper base==RSP mapping must win"
    );
    regions
        .try_insert(
            0x2000,
            MmapEntry::from_len_flags(0x1000, MMAP_REGION_FLAG_PROT_READ),
        )
        .expect("replace upper VMA as read-only");
    assert_eq!(
        locate_sigframe_vma(0x2000, &regions),
        SigframeStack::Unlocatable,
        "an invalid upper adjacency candidate must not fall back to the lower VMA"
    );

    let invalid = [
        MmapEntry::from_len_flags(0, write),
        MmapEntry::prot_none(0x1000),
        MmapEntry::from_len_flags(0x1000, write | MMAP_REGION_FLAG_PENDING_MAP),
        MmapEntry::from_len_flags(0x1000, MMAP_REGION_FLAG_PROT_READ),
    ];
    for entry in invalid {
        let mut one = FallibleOrderedMap::new();
        one.try_insert(0x4000usize, entry)
            .expect("insert invalid locator fixture");
        assert_eq!(
            locate_sigframe_vma(0x4000, &one),
            SigframeStack::Unlocatable,
            "zero-length, PROT_NONE, transient, and non-writable VMAs must fail closed"
        );
    }

    let overflow_base = usize::MAX & !(PAGE_SIZE - 1);
    let mut overflow = FallibleOrderedMap::new();
    overflow
        .try_insert(overflow_base, MmapEntry::from_len_flags(PAGE_SIZE, write))
        .expect("insert overflowing locator fixture");
    assert_eq!(
        locate_sigframe_vma(overflow_base as u64, &overflow),
        SigframeStack::Unlocatable,
        "base+len overflow must fail closed"
    );
}

#[inline]
pub(super) fn restore_poll_blocked_locked(proc: &mut crate::process::Process) {
    if let Some(old) = proc.poll_restore_blocked.take() {
        proc.blocked = old & !crate::signal::uncatchable_mask();
        proc.bump_task_slow_event_seq();
    }
}

pub(super) enum SignalTailStep {
    /// Fast path or early exit: `poll_restore_blocked` already restored under lock.
    Done,
    /// Posted fatal exit consumed at safe point; terminate with this exit code.
    Exit(i32),
    /// Pending exec handoff must run before signal delivery.
    ExecHandoff,
    /// Pending kill discovered after retargeting shared signals.
    PendingKill,
    /// Default signal action must run outside the PCB lock, then restore poll mask.
    Default {
        sig: crate::signal::Signal,
        from_ptrace_inject: bool,
    },
    /// Traced thread intercepted an unblocked non-SIGKILL signal before
    /// applying its disposition; park for ptrace signal-delivery-stop.
    PtraceSignalStop {
        sig: crate::signal::Signal,
        siginfo: crate::signal::SigInfo,
    },
    /// Handler frame delivery (Phase 2/3) outside the PCB lock.
    Handler {
        sig: crate::signal::Signal,
        siginfo: crate::signal::SigInfo,
        altstack: crate::signal::SigAltStack,
        handler: u64,
        restorer: u64,
        sa_mask: u64,
        sa_flags: u64,
        old_blocked: u64,
        uc_sigmask: u64,
        delivered_action: crate::signal::SigAction,
        from_ptrace_inject: bool,
        consume_pending: bool,
        syscall_overlay: Option<(u64, u64)>,
        rseq_info: Option<(u64, u32)>,
        saved_frame_ptr: u64,
        needs_frame_state: bool,
    },
}

/// Phase 1 of signal delivery + `poll_restore_blocked` restore, starting from
/// an already-acquired PCB lock (from `finish_syscall_tail`).
pub(super) fn maybe_deliver_pending_signal<'a>(
    pid: ProcessId,
    proc_arc: &'a crate::process::ProcessArc,
    mut proc: crate::owner_lock::OwnerCpuMutexGuard<'a, crate::process::Process>,
) -> SignalTailStep {
    // EXEC-SIGNAL-SAFEPOINT-CONJUNCTION (leg enforcement, the single delivery
    // choke point). Delivery here writes a sigframe against the INTERRUPTED user RSP
    // (ctx.rsp). After an exec that just swapped CR3 to the new image, that RSP is valid
    // ONLY because exec (a) refused a shared / multithreaded AS [EBUSY tgid/share_count,
    // EAGAIN migration] and (b) reset every handler + cleared the frame binding under the
    // commit lock [reset_sigactions_for_exec] BEFORE control could reach this safe point
    // [exec clears exec_in_progress via ExecInProgressGuard at scope exit, AFTER the
    // commit and BEFORE the unified syscall-return safe point], and (c) never blocks
    // mid-exec. On the legitimate post-exec path this guard is a TAUTOLOGY (never fires);
    // it fires ONLY if a future edit re-exposes this safe point while an exec is genuinely
    // mid-flight — exactly the sigframe-against-stale-RSP-on-the-new-AS corruption class it
    // pins. Fail CLOSED in release (DROP the delivery, leave the pending bit set for a
    // later post-exec attempt) rather than execute the corrupting copy_to_user. Cost: one
    // bool read on the held PCB lock before signal processing.
    if proc.exec_in_progress {
        klog_force!(
            "FATAL-INVARIANT: maybe_deliver_signal reached with exec_in_progress set \
             (pid={}) — EXEC-SIGNAL-SAFEPOINT-CONJUNCTION violated; a sigframe write would \
             target a stale pre-exec RSP on the new AS",
            pid
        );
        debug_assert!(
            !proc.exec_in_progress,
            "EXEC-SIGNAL-SAFEPOINT-CONJUNCTION: signal delivery in the live exec window"
        );
        restore_poll_blocked_locked(&mut proc);
        return SignalTailStep::Done;
    }
    // G7 (review D3): a mask change since the last return (sigreturn,
    // a handler's mask, a ppoll mask) may block group signals this task was
    // chosen for; another member takes them over.
    let released = proc.recalc_shared_signals_mask(false);
    if released != 0 {
        let group = Arc::clone(&proc.thread_group);
        drop(proc);
        crate::process::retarget_shared_signals_mask(pid, &group, released);
        proc = proc_arc.lock();
    }
    // G7 (review D3): a task with a posted fatal exit never takes a
    // group signal; a live member gets it. Checked unconditionally (including
    // after ExecHandoff where `run_exec_handoff` ran unlocked).
    if proc.pending_kill.load(AtomicOrdering::Acquire) {
        return SignalTailStep::PendingKill;
    }
    // Fast path: when neither per-task nor shared signals are pending,
    // skip `discard_inert_pending`, `proc.sigactions.lock()`, and the 2 KiB
    // `[SigAction; 64]` stack copy, and restore any ppoll/pselect6 temporary
    // sigmask right under this same held PCB lock.
    if proc.pending_bits() == 0 && proc.ptrace_pending_bits() == 0 {
        restore_poll_blocked_locked(&mut proc);
        return SignalTailStep::Done;
    }
    if proc.ptrace_injected_sig.is_none() {
        proc.drain_ptrace_deferred_signal();
    }
    // Check any tracer-approved/injected signal FIRST — independently
    // of `tracer_pid` (so `PTRACE_DETACH(sig)` preserves its siginfo too) and
    // separately from `pending_signals`/`RtSigQueue` (so additional queued RT
    // signal instances are never double-consumed). Honor `proc.blocked`.
    // Borrow `proc.sigactions` under its lock instead of copying the 2 KiB
    // `[SigAction; 64]` table onto the stack; clone only the single 32B entry.
    let (sig, injected_siginfo, from_ptrace_inject, disposition, delivered_action) =
        if let Some(approved) = super::ptrace::deliverable_injection(&proc) {
            let (disp, act) = {
                let actions = proc.sigactions.lock();
                (
                    crate::signal::resolve_disposition(&actions, approved),
                    actions[(approved.as_u8() - 1) as usize],
                )
            };
            let si = proc
                .ptrace_injected_siginfo
                .unwrap_or_else(|| crate::signal::SigInfo::default_for(approved));
            (approved, Some(si), true, disp, act)
        } else {
            let is_traced = proc.tracer_pid.is_some();
            let delivery_mode = if is_traced {
                crate::signal::DeliveryMode::AnyUnblocked
            } else {
                crate::signal::DeliveryMode::AnyActionable
            };
            let mut inert_mask = 0u64;
            let selected = {
                let actions = proc.sigactions.lock();
                let mut pending = proc.pending_bits();
                if !is_traced {
                    let mut cands = pending & !proc.blocked;
                    while let Some(s) = crate::signal::select_lowest_deliverable(cands) {
                        cands &= !s.bit();
                        if matches!(
                            crate::signal::resolve_disposition(&actions, s),
                            crate::signal::Disposition::Ignored
                                | crate::signal::Disposition::Default(
                                    crate::signal::SignalAction::Ignore
                                        | crate::signal::SignalAction::Continue
                                )
                        ) {
                            inert_mask |= s.bit();
                        }
                    }
                    pending &= !inert_mask;
                }
                crate::signal::select_for_delivery(pending, proc.blocked, &actions, delivery_mode)
                    .map(|signal| {
                        (
                            signal,
                            crate::signal::resolve_disposition(&actions, signal),
                            actions[(signal.as_u8() - 1) as usize],
                        )
                    })
            };
            while let Some(s) = crate::signal::select_lowest_deliverable(inert_mask) {
                inert_mask &= !s.bit();
                proc.discard_pending(s);
            }
            let Some((sig, disp, act)) = selected else {
                restore_poll_blocked_locked(&mut proc);
                return SignalTailStep::Done;
            };
            // G7: a group-wide signal moves into this task's own set before
            // the frame is built and committed, so no other member delivers it too.
            if !proc.claim_pending(sig) {
                restore_poll_blocked_locked(&mut proc);
                return SignalTailStep::Done;
            }
            // For traced threads, stop for ptrace signal-delivery-stop BEFORE
            // applying the signal's disposition (Handler/Default/Ignored).
            if is_traced && sig != crate::signal::Signal::SIGKILL {
                let siginfo = proc.peek_own_siginfo(sig);
                proc.consume_own_pending(sig);
                return SignalTailStep::PtraceSignalStop { sig, siginfo };
            }
            (sig, None, false, disp, act)
        };
    match disposition {
        crate::signal::Disposition::Handler {
            handler,
            flags,
            mask,
        } => {
            // Tasks entering via Tier-0/Tier-1/FastLeafSlot do not pre-write
            // `proc.saved_frame_ptr` at entry when they have not context-switched
            // out; snapshot the live per-CPU binding first (always owner-bound
            // by scheduler switch-in), falling back to the context-switch-saved
            // PCB binding when the syscall blocked/preempted (`live_fp == 0`).
            let (live_fp, live_owner) = current_syscall_frame_binding();
            if is_valid_frame_binding(live_fp, live_owner, pid) {
                proc.saved_frame_ptr = live_fp;
                proc.saved_frame_owner = live_owner;
            }
            let valid_fp =
                is_valid_frame_binding(proc.saved_frame_ptr, proc.saved_frame_owner, pid);
            if valid_fp {
                publish_syscall_frame_binding(proc.saved_frame_ptr, proc.saved_frame_owner);
            }
            let saved_frame_ptr = if valid_fp { proc.saved_frame_ptr } else { 0 };
            let restorer = delivered_action.restorer;
            let siginfo = injected_siginfo.unwrap_or_else(|| proc.peek_own_siginfo(sig));
            let altstack = proc.sigaltstack;
            let uc_sigmask = proc.poll_restore_blocked.unwrap_or(proc.blocked);
            let syscall_overlay = proc.ptrace_irq_rip_rflags.rip_rflags();
            let rseq_info = (proc.rseq_addr != 0).then_some((proc.rseq_addr, proc.rseq_sig));
            SignalTailStep::Handler {
                sig,
                siginfo,
                altstack,
                handler,
                restorer,
                sa_mask: mask,
                sa_flags: flags,
                old_blocked: proc.blocked,
                uc_sigmask,
                delivered_action,
                from_ptrace_inject,
                consume_pending: true,
                syscall_overlay,
                rseq_info,
                saved_frame_ptr,
                needs_frame_state: !proc.signal_frames.has_heap_state(),
            }
        }
        crate::signal::Disposition::Ignored
        | crate::signal::Disposition::Default(
            crate::signal::SignalAction::Ignore | crate::signal::SignalAction::Continue,
        ) => {
            // Ignored or inert default (after any ptrace signal-delivery stop).
            if from_ptrace_inject {
                proc.consume_ptrace_injected();
            } else {
                proc.consume_own_pending(sig);
            }
            restore_poll_blocked_locked(&mut proc);
            SignalTailStep::Done
        }
        crate::signal::Disposition::Default(_) => {
            // (race: reset to SIG_DFL after queueing.) Re-resolve at delivery and
            // apply the default — NEVER build a frame with a handler of 0.
            SignalTailStep::Default {
                sig,
                from_ptrace_inject,
            }
        }
    }
}

/// Rewind the current task's live `SyscallFrame` RIP by 2 bytes (`syscall`
/// instruction length) and reload `syscall_num` into `ret_val` when a
/// kernel-internal `ERESTARTNOINTR` unwind did not install a signal handler.
pub(super) fn commit_unconditional_syscall_restart(
    pid: ProcessId,
    syscall_num: u64,
    ret_val: &mut i64,
) {
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let mut proc = proc_arc.lock();
    if proc.saved_frame_ptr == 0
        || proc.saved_frame_owner != pid as u64
        || proc.pending_kill.load(AtomicOrdering::Acquire)
    {
        return;
    }
    if let Some((ov_rip, _)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
        let rip = *ov_rip;
        if rip >= 2 && crate::signal_frame::is_canonical_user_addr(rip - 2) {
            *ov_rip = rip - 2;
            *ret_val = syscall_num as i64;
        }
    } else {
        let fp = proc.saved_frame_ptr as *mut SyscallFrame;
        // SAFETY: current task's own live syscall frame under PCB lock.
        unsafe {
            let rip = (*fp).rcx;
            if rip >= 2 && crate::signal_frame::is_canonical_user_addr(rip - 2) {
                (*fp).rcx = rip - 2;
                *ret_val = syscall_num as i64;
            }
        }
    }
}

/// Complete any unlocked Phase 2/3 signal delivery or pending-kill/default step
/// returned by [`maybe_deliver_pending_signal`].
#[cold]
pub(super) fn finish_signal_tail_step(
    pid: ProcessId,
    result: &mut i64,
    restart_nr: &mut Option<(u64, bool)>,
    mut proc_arc: crate::process::ProcessArc,
    mut step: SignalTailStep,
) -> bool {
    // A resumed tracee may select another signal-delivery stop. Never
    // retain a kernel frame (or a PCB reference) across successive stops.
    loop {
        match step {
            SignalTailStep::Done | SignalTailStep::ExecHandoff => return false,
            SignalTailStep::Exit(exit_code) => {
                drop(proc_arc);
                crate::process::terminate_pending_exit_and_halt(pid, exit_code);
            }
            SignalTailStep::PendingKill => {
                // The PCB reference must not outlive the abandoned stack.
                drop(proc_arc);
                if let Some(code) = crate::process::take_pending_process_exit(pid) {
                    crate::process::terminate_pending_exit_and_halt(pid, code);
                }
                poll_restore_sigmask_tail(pid);
                return false;
            }
            SignalTailStep::Default {
                sig,
                from_ptrace_inject,
            } => {
                drop(proc_arc);
                apply_default_at_safepoint(pid, sig, from_ptrace_inject); // may not return
                poll_restore_sigmask_tail(pid);
                return false;
            }
            SignalTailStep::PtraceSignalStop { sig, siginfo } => {
                drop(proc_arc);
                // Publish the live syscall return value into the saved frame BEFORE
                // parking at the signal-delivery stop so `PTRACE_GETREGS` sees it
                // and any `PTRACE_SETREGS` RAX/RIP edits survive on both suppress
                // and reinjected-handler delivery.
                let pre_overlay_rip = get_process(pid)
                    .and_then(|p| p.lock().ptrace_irq_rip_rflags.rip_rflags().map(|(r, _)| r));
                let pre_rax = *result;
                let pre_rip = with_current_syscall_frame_mut(pid, |frame, _| {
                    frame.rax = pre_rax as u64;
                    pre_overlay_rip.unwrap_or(frame.rcx)
                });
                let decision = super::ptrace::deliver_ptrace_signal_stop(pid, sig, siginfo);
                let post_overlay_rip = get_process(pid)
                    .and_then(|p| p.lock().ptrace_irq_rip_rflags.rip_rflags().map(|(r, _)| r));
                if let Some((post_rax, post_rip)) =
                    with_current_syscall_frame_mut(pid, |frame, _| {
                        (frame.rax as i64, post_overlay_rip.unwrap_or(frame.rcx))
                    })
                {
                    *result = post_rax;
                    let was_uncond = restart_nr.is_some_and(|(_, uncond)| uncond);
                    let expected_rax = if was_uncond {
                        SyscallError::ERESTARTNOINTR.as_i64()
                    } else {
                        SyscallError::EINTR.as_i64()
                    };
                    if post_rax != pre_rax
                        || pre_rip.is_some_and(|r| post_rip != r)
                        || post_rax != expected_rax
                    {
                        *restart_nr = None;
                        if was_uncond && post_rax == SyscallError::ERESTARTNOINTR.as_i64() {
                            // Tracer edited RIP without replacing internal `-513`:
                            // translate to `-EINTR` before saving any signal frame or returning.
                            *result = SyscallError::EINTR.as_i64();
                            let _ = with_current_syscall_frame_mut(pid, |frame, _| {
                                frame.rax = *result as u64;
                            });
                        }
                    }
                    if post_rax != pre_rax || pre_rip.is_some_and(|r| post_rip != r) {
                        if let Some(re_arc) = get_process(pid) {
                            let mut proc = re_arc.lock();
                            if proc.ptrace_interrupt_restart {
                                proc.ptrace_interrupt_restart = false;
                                if proc.ptrace_restart_deadline.take().is_some() {
                                    crate::process::dec_active_ptrace_restart_deadlines();
                                }
                            }
                        }
                    }
                }
                match decision {
                    super::ptrace::PtraceSignalDecision::Suppress => {
                        poll_restore_sigmask_tail(pid);
                        return false;
                    }
                    super::ptrace::PtraceSignalDecision::Fatal(exit_code) => {
                        crate::process::terminate_pending_exit_and_halt(pid, exit_code);
                    }
                    super::ptrace::PtraceSignalDecision::Deliver(_deliver_sig) => {
                        // Apply the tracer-selected signal on THIS exact thread
                        // (re-entering Phase 1 with `ptrace_injected_sig` already set).
                        if let Some(re_arc) = get_process(pid) {
                            let next_step = {
                                let proc = re_arc.lock();
                                maybe_deliver_pending_signal(pid, &re_arc, proc)
                            };
                            proc_arc = re_arc;
                            step = next_step;
                            continue;
                        }
                        return false;
                    }
                }
            }
            SignalTailStep::Handler { .. } => {
                return finish_signal_handler(pid, result, restart_nr, proc_arc, step);
            }
        }
    }
}

// Keep the large aligned XSAVE staging area off the stop/park path.
#[inline(never)]
fn finish_signal_handler(
    pid: ProcessId,
    result: &mut i64,
    restart_nr: &mut Option<(u64, bool)>,
    proc_arc: crate::process::ProcessArc,
    step: SignalTailStep,
) -> bool {
    let SignalTailStep::Handler {
        sig,
        siginfo,
        altstack,
        handler,
        restorer,
        sa_mask,
        sa_flags,
        old_blocked,
        uc_sigmask,
        delivered_action,
        from_ptrace_inject,
        consume_pending,
        syscall_overlay,
        rseq_info,
        saved_frame_ptr,
        needs_frame_state,
    } = step
    else {
        unreachable!("only handler steps build a signal frame")
    };

    // Phase 2 (NO lock held — faultable copy_to_user; heap-free in-place 64B-aligned
    // staging): snapshot the interrupted GPRs directly from the validated `saved_frame_ptr`
    // and execute `xsave64` directly into the 64B-aligned `fpstate` slot of `AlignedSigframe`,
    // eliminating the extra PCB lock, two 832B copies, and duplicate 1272B zero-fills.
    if saved_frame_ptr == 0 {
        restore_poll_blocked_locked(&mut proc_arc.lock());
        return false;
    }
    let mut staged = crate::signal_frame::AlignedSigframe::uninit();
    let mut ctx = unsafe {
        let frame = &*(saved_frame_ptr as *const SyscallFrame);
        let (interrupted_rip, interrupted_rflags) =
            syscall_overlay.unwrap_or((frame.rcx, frame.r11));
        let should_restart = restart_nr
            .filter(|&(_, uncond)| uncond || (sa_flags & crate::signal::SA_RESTART) != 0)
            .filter(|_| {
                interrupted_rip >= 2
                    && crate::signal_frame::is_canonical_user_addr(interrupted_rip - 2)
            });
        let (saved_rax, saved_rip) = match should_restart {
            Some((nr, _)) => (nr, interrupted_rip - 2),
            None => (*result as u64, interrupted_rip),
        };
        let fp_dst = crate::signal_frame::AlignedSigframe::fpstate_ptr_uninit(&mut staged);
        #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
        {
            crate::fpu::save_fpu_state_syscall(fp_dst);
        }
        #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
        {
            let fx_src = (saved_frame_ptr as usize + helpers::SYSCALL_FRAME_BYTES) as *const u8;
            // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
            core::ptr::copy_nonoverlapping(fx_src, fp_dst, crate::signal_frame::FXSAVE_SIZE);
        }
        crate::signal_frame::sanitize_fxsave_for_export(
            &mut *(fp_dst as *mut [u8; crate::signal_frame::FXSAVE_SIZE]),
        );
        crate::signal_frame::SavedUserContext {
            rax: saved_rax,
            rbx: frame.rbx,
            rcx: frame.rcx,
            rdx: frame.rdx,
            rsi: frame.rsi,
            rdi: frame.rdi,
            rbp: frame.rbp,
            rsp: frame.rsp,
            r8: frame.r8,
            r9: frame.r9,
            r10: frame.r10,
            r11: frame.r11,
            r12: frame.r12,
            r13: frame.r13,
            r14: frame.r14,
            r15: frame.r15,
            rip: saved_rip,
            rflags: interrupted_rflags,
        }
    };
    // Linux `rseq_signal_deliver()` — update rseq CPU-ID fields and abort any
    // active rseq critical section BEFORE saving `ctx.rip` into the signal frame.
    if let Some((rseq_addr, rseq_sig)) = rseq_info {
        #[cfg(not(any(test, feature = "host_harness")))]
        let cur_cpu = cpu_local::current_cpu_id() as u32;
        #[cfg(any(test, feature = "host_harness"))]
        let cur_cpu = 0u32;
        let snap_preempt_seq = proc_arc.lock().rseq_preempt_seq;
        match super::modern::rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, &mut ctx.rip) {
            Ok(_) => {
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

    // SA_ONSTACK + RF178-34 FIX: honor sigaltstack when SA_ONSTACK is set;
    // otherwise carry normal stack provenance through layout and backing.
    let (target_rsp, skip_red_zone, stack) =
        if let Some(alt) = choose_altstack_target(ctx.rsp, sa_flags, altstack) {
            alt
        } else {
            let s = match main_sigframe_stack(ctx.rsp) {
                Some(main) => main,
                None => {
                    let proc = proc_arc.lock();
                    resolve_sigframe_stack_locked(ctx.rsp, &proc)
                }
            };
            (ctx.rsp, true, s)
        };
    let layout = match crate::signal_frame::compute_sigframe_layout_with_redzone(
        target_rsp,
        stack.layout_floor(target_rsp),
        skip_red_zone,
    ) {
        Ok(l) => l,
        // No room for the frame on the user stack: fatal SIGSEGV (Linux force_sigsegv).
        // review: no PCB reference may outlive the abandoned stack.
        Err(_) => {
            drop(proc_arc);
            terminate_bad_signal_frame(pid)
        }
    };
    // SAFETY: `fpstate` (`bytes[440..]`) was written and sanitized above;
    // `assemble_sigframe_header_with_inplace_fp` zero-fills and initializes `bytes[..440]`.
    let buf: &mut [u8; crate::signal_frame::SIGFRAME_SIZE] =
        unsafe { &mut *(core::ptr::addr_of_mut!((*staged.as_mut_ptr()).bytes)) };
    if crate::signal_frame::assemble_sigframe_header_with_inplace_fp(
        &layout,
        &ctx,
        &siginfo,
        altstack.as_stack_t_fields(ctx.rsp),
        uc_sigmask,
        handler,
        restorer,
        buf,
    )
    .is_err()
    {
        // Corrupt layout (len mismatch) — same fatal disposition as a failed layout.
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }
    // PRE-GROW the user stack to back the sigframe write
    // (Ring-0 writer #1 of 3). The sigframe writes to [frame_base, rsp), which may
    // land in the lazy region. Pre-grow ensures the pages are mapped BEFORE the
    // copy_to_user. If pre-grow fails (OOM / over-limit), kill with SIGSEGV.
    if stack.needs_main_stack_backing(
        layout.frame_base,
        crate::elf_loader::user_stack_mapped_floor(),
    ) {
        if ensure_stack_backed(pid, layout.frame_base as usize).is_err() {
            drop(proc_arc);
            terminate_bad_signal_frame(pid);
        }
    }
    // A copy_to_user fault (unmapped / over-grown stack) is fatal SIGSEGV — NEVER
    // EFAULT back into the interrupted context, and NEVER a catchable SIGSEGV here
    // (that would recurse). The pending bit is still set; we do not return.
    if copy_to_user(layout.frame_base as *mut u8, buf).is_err() {
        drop(proc_arc);
        terminate_bad_signal_frame(pid);
    }

    let staged_frame_state = needs_frame_state
        .then(crate::signal_frame::try_alloc_signal_frame_state)
        .flatten();

    // Phase 3: SINGLE-LOCK COMMIT — validate `saved_frame_ptr`, redirect the live
    // frame to the handler, and mutate PCB state atomically under one PCB lock.
    let commit = {
        let mut proc = proc_arc.lock();
        if proc.saved_frame_ptr != saved_frame_ptr || proc.saved_frame_owner != pid as u64 {
            restore_poll_blocked_locked(&mut proc);
            None
        } else {
            unsafe {
                let frame = &mut *(saved_frame_ptr as *mut SyscallFrame);
                frame.rcx = handler; // user RIP (SYSRET reads RCX)
                frame.rsp = layout.frame_base; // handler entry RSP (%16 == 8)
                frame.rdi = sig.as_u8() as u64; // arg0 = signum
                frame.rsi = layout.siginfo_va; // arg1 = &siginfo
                frame.rdx = layout.uc_va; // arg2 = &ucontext
                frame.r11 = crate::signal_frame::sanitize_user_rflags(ctx.rflags);
                reset_syscall_handler_fpu_locked(&mut proc, saved_frame_ptr);
            }
            proc.ptrace_irq_rip_rflags.clear();
            cpu_local::current_cpu().set_syscall_iretq_pending(false);
            if consume_pending {
                if from_ptrace_inject {
                    if proc.ptrace_injected_sig == Some(sig) {
                        proc.consume_ptrace_injected();
                    }
                } else {
                    proc.consume_own_pending(sig);
                }
            }
            // poll/select: consume any stashed original mask now that `uc_sigmask`
            // carried it into the delivered signal frame.
            let _ = proc.poll_restore_blocked.take();
            let mut newmask = old_blocked | sa_mask;
            if sa_flags & crate::signal::SA_NODEFER == 0 {
                newmask |= sig.bit();
            }
            proc.blocked = newmask & !crate::signal::uncatchable_mask();
            if proc.sigaltstack.is_autodisarm() {
                proc.sigaltstack = crate::signal::SigAltStack::disabled();
            }
            proc.bump_task_slow_event_seq();
            let frame_rec = build_signal_frame_record_locked(
                ctx.rsp,
                layout.frame_base,
                target_rsp,
                skip_red_zone,
                stack,
                &proc,
                false,
            );
            let unused_frame_state =
                staged_frame_state.and_then(|s| proc.signal_frames.install_heap_state(s));
            // INVARIANT FOR FUTURE EDITS (M0-7 SLICE 3b FIX B): The IRQ-return delivery
            // hook in arch/interrupts.rs (timer_interrupt_body) relies on this entire
            // Phase 2/3 signal-frame build completing at Ring-0 with no SYSRET-to-user
            // before signal_frames and blocked are committed. If any
            // blocking/rescheduling operation is added between Phase 2 start and this
            // commit, the IRQ hook would need an additional interlock (e.g. an atomic
            // flag) to prevent double-delivery.
            let (sig_depth_before, sig_depth_after) = proc.signal_frames.push(ctx.rsp, frame_rec);
            crate::probes::on_signal_frame_push(proc.pid, sig_depth_before, sig_depth_after);
            // SA_RESETHAND (Codex review): a one-shot handler resets to SIG_DFL after
            // this single delivery; the next occurrence takes the default action.
            // Reset only the disposition this delivery used; a sibling's
            // rt_sigaction installed during the unlocked Phase 2 must survive.
            if sa_flags & crate::signal::SA_RESETHAND != 0 {
                proc.sigactions
                    .reset_if_unchanged((sig.as_u8() - 1) as usize, delivered_action);
            }
            // G7 (review D3): the handler's mask may block group signals
            // this task was chosen for; another member takes them over.
            let released = proc.recalc_shared_signals_mask(false);
            let retarget = (released != 0).then(|| (Arc::clone(&proc.thread_group), released));
            let has_pending_kill = proc.pending_kill.load(AtomicOrdering::Acquire);
            Some((retarget, has_pending_kill, unused_frame_state))
        }
    };
    let Some((retarget, has_pending_kill, unused_frame_state)) = commit else {
        return false;
    };
    drop(unused_frame_state);
    if let Some((group, released)) = retarget {
        crate::process::retarget_shared_signals_mask(pid, &group, released);
    }

    // smp-toctou: a SIGKILL could have raced in during the interrupt-enabled build
    // window. Re-check the pending-kill flag AFTER commit — SIGKILL still wins.
    drop(proc_arc);
    if has_pending_kill {
        if let Some(code) = crate::process::take_pending_process_exit(pid) {
            crate::process::terminate_pending_exit_and_halt(pid, code);
        }
    }
    true
}

/// Synchronously deliver Linux `SECCOMP_RET_TRAP` `SIGSYS` on syscall return.
///
/// Matches Linux `kernel/seccomp.c` (`__seccomp_filter` + `seccomp_send_sigsys`
/// + `force_sig_seccomp`):
/// - Rolls back `ucontext.gregs[REG_RAX]` to `syscall_num` so a user trap
///   handler (e.g. Firefox's seccomp-BPF syscall broker) sees the trapped
///   syscall number and args and can write the emulated return value into
///   `REG_RAX` before `rt_sigreturn`.
/// - Populates `_sifields._sigsys` (`si_code = SYS_SECCOMP`, `si_errno =
///   SECCOMP_RET_DATA`, `si_call_addr = post-syscall RIP`, `si_syscall`,
///   `si_arch = AUDIT_ARCH_X86_64`).
/// - Fails closed (kills the thread group with `SIGSYS` + optional coredump)
///   when `SIGSYS` is `SIG_DFL`, `SIG_IGN`, blocked, or nested inside an active
///   signal handler, preventing any seccomp bypass.
#[cold]
pub(super) fn deliver_seccomp_trap_signal(
    pid: ProcessId,
    entry_proc: Option<crate::process::ProcessArc>,
    trap_data: u16,
    syscall_num: u64,
) -> i64 {
    let Some(proc_arc) = entry_proc.or_else(|| get_process(pid)) else {
        crate::process::terminate_group_with_signal_and_halt(pid, 31);
    };

    let mut is_traced = false;
    let step = {
        let mut proc = proc_arc.lock();
        if proc.pending_kill.load(AtomicOrdering::Acquire) {
            drop(proc);
            drop(proc_arc);
            if let Some(code) = crate::process::take_pending_process_exit(pid) {
                crate::process::terminate_pending_exit_and_halt(pid, code);
            }
            crate::process::terminate_group_with_signal_and_halt(pid, 31);
        }
        if proc.exec_in_progress {
            drop(proc);
            drop(proc_arc);
            crate::process::terminate_group_with_signal_and_halt(pid, 31);
        }

        let (live_fp, live_owner) = current_syscall_frame_binding();
        if is_valid_frame_binding(live_fp, live_owner, pid) {
            proc.saved_frame_ptr = live_fp;
            proc.saved_frame_owner = live_owner;
        }
        if !is_valid_frame_binding(proc.saved_frame_ptr, proc.saved_frame_owner, pid) {
            drop(proc);
            drop(proc_arc);
            crate::process::terminate_group_with_signal_and_halt(pid, 31);
        }
        publish_syscall_frame_binding(proc.saved_frame_ptr, proc.saved_frame_owner);
        let saved_frame_ptr = proc.saved_frame_ptr;

        let syscall_overlay = proc.ptrace_irq_rip_rflags.rip_rflags();
        let call_addr = syscall_overlay
            .map(|(rip, _)| rip)
            .unwrap_or_else(|| unsafe { (*(saved_frame_ptr as *const SyscallFrame)).rcx });
        let siginfo = crate::signal::SigInfo::for_seccomp(
            trap_data as i32,
            call_addr,
            syscall_num as i32,
            seccomp::AUDIT_ARCH_X86_64,
        );

        if proc.tracer_pid.is_some() {
            is_traced = true;
            SignalTailStep::PtraceSignalStop {
                sig: crate::signal::Signal::SIGSYS,
                siginfo,
            }
        } else {
            let blocked_sigsys = (proc.blocked & crate::signal::Signal::SIGSYS.bit()) != 0;
            let (disp, delivered_action) = {
                let actions = proc.sigactions.lock();
                (
                    crate::signal::resolve_disposition(&actions, crate::signal::Signal::SIGSYS),
                    actions[(crate::signal::Signal::SIGSYS.as_u8() - 1) as usize],
                )
            };
            match disp {
                crate::signal::Disposition::Handler {
                    handler,
                    flags,
                    mask,
                } if !blocked_sigsys => {
                    let restorer = delivered_action.restorer;
                    let altstack = proc.sigaltstack;
                    let uc_sigmask = proc.poll_restore_blocked.unwrap_or(proc.blocked);
                    let rseq_info =
                        (proc.rseq_addr != 0).then_some((proc.rseq_addr, proc.rseq_sig));
                    SignalTailStep::Handler {
                        sig: crate::signal::Signal::SIGSYS,
                        siginfo,
                        altstack,
                        handler,
                        restorer,
                        sa_mask: mask,
                        sa_flags: flags,
                        old_blocked: proc.blocked,
                        uc_sigmask,
                        delivered_action,
                        from_ptrace_inject: false,
                        consume_pending: false,
                        syscall_overlay,
                        rseq_info,
                        saved_frame_ptr,
                        needs_frame_state: !proc.signal_frames.has_heap_state(),
                    }
                }
                _ => {
                    // Linux force_sig_seccomp(): SIG_DFL, SIG_IGN, or blocked SIGSYS
                    // terminates the process with SIGSYS (never bypassing seccomp).
                    drop(proc);
                    drop(proc_arc);
                    crate::process::terminate_group_with_signal_and_halt(pid, 31);
                }
            }
        }
    };

    // Linux `syscall_rollback()`: expose `orig_ax` (`syscall_num`) in `REG_RAX`
    // inside the `SIGSYS` handler's `ucontext_t`.
    let mut result = syscall_num as i64;
    let mut no_restart = None;
    let installed = finish_signal_tail_step(pid, &mut result, &mut no_restart, proc_arc, step);
    if !installed && !is_traced {
        crate::process::terminate_group_with_signal_and_halt(pid, 31);
    }

    if !crate::scheduler_hook::syscall_return_is_idle_gs_fast() {
        crate::scheduler_hook::reschedule_if_needed_syscall_return();
    }
    increment_counter(TraceCounter::SyscallExit, 1);
    result
}

// ────────────────────────────────────────────────────────────────────────────────
// IRQ-context preemptive signal delivery
// ────────────────────────────────────────────────────────────────────────────────

/// Resolve stack provenance on IRQ return without blocking. Lock contention is
/// unlocatable/fail-closed; the shared locator performs no allocation.
pub(super) fn resolve_sigframe_stack_irq(
    rsp: u64,
    proc: &crate::process::Process,
) -> crate::signal_frame::SigframeStack {
    if let Some(main) = main_sigframe_stack(rsp) {
        return main;
    }
    let vma = match proc.mm.try_lock() {
        Some(mm) => locate_sigframe_vma(rsp, &mm.mmap_regions),
        None => return crate::signal_frame::SigframeStack::Unlocatable,
    };
    if let Some(active) = active_sigframe_stack_for_rsp(rsp, &proc.signal_frames) {
        match vma {
            crate::signal_frame::SigframeStack::Unlocatable => return active,
            crate::signal_frame::SigframeStack::Mmap {
                floor: vf,
                ceiling: vc,
            } => {
                if active.layout_floor(rsp) >= vf && active.layout_ceiling(rsp) <= vc {
                    return active;
                }
            }
            _ => {}
        }
    }
    vma
}

/// Commit a clean x87/SSE/AVX environment only after saving the interrupted
/// image in the user frame and revalidating delivery. This is shared by the
/// syscall, hard IRQ and synchronous exception paths. The PCB guard is
/// already held, so no second lock or interrupt-enabled retry is needed.
fn reset_handler_fpu_locked(proc: &mut crate::process::Process) {
    proc.context.fx.data = crate::fpu::default_fpu_state();
    proc.fpu_used = true;
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    x86_64::instructions::interrupts::without_interrupts(|| {
        use x86_64::registers::control::{Cr0, Cr0Flags};
        let cr0 = Cr0::read();
        // SAFETY: the current task owns this aligned, initialized image.
        // Never overwrite a different lazy owner's live hardware state.
        unsafe {
            if cpu_local::current_cpu().get_fpu_owner() == proc.pid {
                if cr0.contains(Cr0Flags::TASK_SWITCHED) {
                    Cr0::write(cr0 & !Cr0Flags::TASK_SWITCHED);
                }
                crate::fpu::restore_fpu_state(proc.context.fx.data.as_ptr());
            } else if !cr0.contains(Cr0Flags::TASK_SWITCHED) {
                // The first user FPU instruction will load our clean PCB via #NM.
                Cr0::write(cr0 | Cr0Flags::TASK_SWITCHED);
            }
        }
    });
}

/// # Safety
/// `frame_ptr` must name the current task's validated syscall frame and
/// adjoining writable XSAVE area. Its previous contents may be uninitialized.
unsafe fn reset_syscall_handler_fpu_locked(proc: &mut crate::process::Process, frame_ptr: u64) {
    reset_handler_fpu_locked(proc);
    let fx = (frame_ptr as usize + helpers::SYSCALL_FRAME_BYTES)
        as *mut [u8; crate::fpu::FPU_STATE_SIZE];
    fx.write(proc.context.fx.data);
}

/// SLICE 3b + N3.5: FPU/XSAVE state helpers for IRQ signal delivery.
pub fn default_fxsave_area() -> [u8; crate::fpu::FPU_STATE_SIZE] {
    crate::fpu::default_fpu_state()
}

pub fn sanitize_fxsave_for_export(area: &mut [u8; crate::fpu::FPU_STATE_SIZE]) {
    crate::signal_frame::sanitize_fxsave_for_export(area);
}

// Keep the IRQ-return handler-entry flags on the same sanitizer
// as the syscall-return path.  The second predicate is intentionally separate
// defense-in-depth: if a future edit weakens `sanitize_user_rflags`, the IRQ
// path fails closed instead of redirecting Ring 3 with TF/DF still set.
#[inline]
pub(super) fn sanitize_irq_handler_rflags(raw: u64) -> Option<u64> {
    let sanitized = crate::signal_frame::sanitize_user_rflags(raw);
    crate::signal_frame::is_safe_handler_entry_rflags(sanitized).then_some(sanitized)
}

/// regression guard for the IRQ-return signal-entry contract.
///
/// This test exercises the exact helper used by the timer-IRQ redirect,
/// rather than only testing the lower-level sanitizer.  A dirty interrupted
/// context must enter the handler with IF set and IOPL/TF/DF cleared; an unsafe
/// post-sanitization value must be rejected by the fail-closed predicate.
pub fn run_irq_signal_delivery_self_test() {
    #[cfg(all(target_os = "none", feature = "syscall_test"))]
    {
        use x86_64::instructions::interrupts;
        let initial_if = interrupts::are_enabled();
        let lock = crate::owner_lock::OwnerCpuMutex::new(());
        let held = lock.lock();
        assert_eq!(try_signal_wait_step(&lock, |_| ()), None);
        assert_eq!(interrupts::are_enabled(), initial_if);
        drop(held);
        let during = try_signal_wait_step(&lock, |_| interrupts::are_enabled());
        assert_eq!(during, Some(false));
        assert_eq!(interrupts::are_enabled(), initial_if);
    }
    const CF: u64 = 1u64 << 0;
    const TF: u64 = 1u64 << 8;
    const DF: u64 = 1u64 << 10;
    const IF: u64 = 1u64 << 9;
    const IOPL: u64 = 3u64 << 12;

    let dirty = CF | TF | DF | IOPL;
    let clean = sanitize_irq_handler_rflags(dirty)
        .expect("R188-U09-1: shared IRQ handler RFLAGS sanitizer rejected clean output");
    assert_eq!(clean, crate::signal_frame::sanitize_user_rflags(dirty));
    assert_eq!(clean & IF, IF, "R188-U09-1: handler entry must force IF");
    assert_eq!(
        clean & (TF | DF | IOPL),
        0,
        "R188-U09-1: handler entry must clear TF/DF/IOPL"
    );
    assert_eq!(
        clean & CF,
        CF,
        "R188-U09-1: ordinary user flags stay intact"
    );
    assert!(
        crate::signal_frame::is_safe_handler_entry_rflags(clean),
        "R188-U09-1: sanitized IRQ handler flags must pass the safety predicate"
    );
    assert!(
        !crate::signal_frame::is_safe_handler_entry_rflags(IF | TF | DF),
        "R188-U09-1: TF/DF in a redirect target must fail closed"
    );
    assert!(
        !crate::signal_frame::is_safe_handler_entry_rflags(0),
        "R188-U09-1: a redirect target without IF must fail closed"
    );
    assert!(
        !crate::signal_frame::is_safe_handler_entry_rflags(IF | IOPL),
        "R188-U09-1: privileged IOPL bits must fail closed"
    );
}

/// Redirect target and x86-64 ABI argument registers for IRQ/exception-return
/// signal handler entry (`rdi = signum`, `rsi = &siginfo_t`, `rdx = &ucontext_t`).
#[derive(Debug, Clone, Copy)]
pub struct IrqSignalRedirect {
    pub handler_rip: u64,
    pub handler_rsp: u64,
    pub new_rflags: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    /// True when the task belongs to a multi-threaded group and the newly
    /// installed handler mask may now block a group-shared signal that must be
    /// recalculated and handed off to an eligible sibling in the IRQ-enabled
    /// exit section before returning to Ring 3.
    pub retarget_shared: bool,
    /// Present when this IRQ-context delivery pushed the outermost frame inline
    /// without a heap-backed tracker state; promoted into `frames[0]` in the
    /// IRQ-enabled exit section before entering the handler.
    pub promote_frame: Option<crate::signal_frame::SignalFrameRecord>,
}

/// Error outcome returned by [`try_deliver_signal_on_irq_return`] when
/// signal-time `rseq(2)` reconciliation fails under `IF=0`.
#[derive(Debug)]
pub enum IrqSignalDeliveryError {
    /// Permanent rseq ABI fault requiring fatal thread-directed `SIGSEGV`.
    RseqFault(IrqRseqFault),
    /// Recoverable `IF=0` usercopy fault on a registered `rseq` page: the
    /// architecture IRQ-return path MUST run forced `IF=1` process-context
    /// rseq reconciliation (even if CPU and preemption sequence match) and
    /// retry signal delivery while preserving any abort RIP (B2-02 / C-M6).
    RseqResidencyRetry,
}

/// Borrow the PCB for one IRQ signal transaction. Release both guards
/// before touching user memory since a fault can consult PROCESS_TABLE.
fn with_irq_signal_process<R>(
    pid: ProcessId,
    f: impl FnOnce(&mut crate::process::Process) -> Option<R>,
) -> Option<R> {
    match crate::process::try_with_process_ref_irq(pid, |arc| {
        let mut proc = arc.try_lock()?;
        Some(f(&mut proc))
    }) {
        Some(Some(Some(result))) => result,
        Some(None) => None,
        _ => {
            crate::request_resched_from_irq();
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_deliver_signal_on_irq_return_inner(
    pid: u64,
    interrupted_rip: &mut u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
    forced_trap: Option<(crate::signal::Signal, crate::signal::SigInfo)>,
    pending_rseq_commit: &mut Option<(ProcessId, u32, u16)>,
) -> Result<Option<IrqSignalRedirect>, IrqSignalDeliveryError> {
    let Some((
        sig,
        siginfo,
        altstack,
        sa,
        old_blocked,
        start_depth,
        generation,
        target_rsp,
        skip_red_zone,
        stack,
        mm,
        rseq_info,
        from_ptrace_inject,
    )) = with_irq_signal_process(pid as ProcessId, |proc_guard| {
        if proc_guard
            .pending_kill
            .load(core::sync::atomic::Ordering::Acquire)
        {
            return None;
        }
        if proc_guard.pid as u64 != pid {
            return None; // Stale table/PCB identity — fail closed.
        }
        if matches!(
            proc_guard.state,
            ProcessState::Zombie | ProcessState::Terminated
        ) {
            return None; // Lifecycle teardown wins over signal-frame construction.
        }
        if proc_guard.exec_in_progress {
            return None; // Exec in flight — defer.
        }

        // IRQ context never spins on the (possibly shared) disposition
        // table; a sibling holding it in process context defers delivery.
        let Some(actions) = proc_guard.sigactions.try_snapshot() else {
            crate::request_resched_from_irq();
            return None;
        };
        let (sig, siginfo, from_ptrace_inject) = if let Some((trap_sig, trap_si)) = forced_trap {
            // Untraced synchronous Ring-3 trap (`#BP`): dispatch only if a user
            // handler is installed and the signal is not blocked.
            if (proc_guard.blocked & !crate::signal::uncatchable_mask()) & trap_sig.bit() != 0 {
                return None;
            }
            let idx = (trap_sig.as_u8() - 1) as usize;
            if !actions[idx].is_handler() {
                return None;
            }
            (trap_sig, trap_si, false)
        } else if let Some(approved) = proc_guard
            .ptrace_injected_sig
            .filter(|&s| (proc_guard.blocked & !crate::signal::uncatchable_mask()) & s.bit() == 0)
        {
            // Tracer-approved signal (including after PTRACE_DETACH) is
            // tracked independently from `pending_signals`/`RtSigQueue` so extra
            // queued RT instances are never double-consumed.
            let idx = (approved.as_u8() - 1) as usize;
            if !actions[idx].is_handler() {
                return None;
            }
            let si = proc_guard
                .ptrace_injected_siginfo
                .unwrap_or_else(|| crate::signal::SigInfo::default_for(approved));
            (approved, si, true)
        } else {
            // For traced tasks, never steal an unapproved caught signal into its
            // user handler before `handle_ptrace_irq_stop` lets the debugger
            // observe, edit, or suppress it.
            if proc_guard.tracer_pid.is_some() {
                return None;
            }
            let sig = match crate::signal::select_for_delivery(
                proc_guard.pending_bits() & !crate::signal::uncatchable_mask(),
                proc_guard.blocked,
                &actions,
                crate::signal::DeliveryMode::HandlerOnly,
            ) {
                Some(signal) => signal,
                None => return None,
            };
            let idx = (sig.as_u8() - 1) as usize;
            if !actions[idx].is_handler() {
                return None;
            }
            if !proc_guard.try_claim_pending_irq(sig) {
                return None;
            }
            let si = proc_guard.peek_own_siginfo(sig);
            (sig, si, false)
        };
        let index = (sig.as_u8() - 1) as usize;
        let sa = actions[index];
        let altstack = proc_guard.sigaltstack;
        let (target_rsp, skip_red_zone, stack) =
            if let Some(alt) = choose_altstack_target(interrupted_rsp, sa.flags, altstack) {
                alt
            } else {
                (
                    interrupted_rsp,
                    true,
                    resolve_sigframe_stack_irq(interrupted_rsp, proc_guard),
                )
            };
        let mm = Arc::clone(&proc_guard.mm);
        let rseq_info = (proc_guard.rseq_addr != 0).then_some((
            proc_guard.rseq_addr,
            proc_guard.rseq_sig,
            proc_guard.rseq_preempt_seq,
        ));
        Some((
            sig,
            siginfo,
            altstack,
            sa,
            proc_guard.blocked,
            proc_guard.signal_frames.depth(),
            proc_guard.generation,
            target_rsp,
            skip_red_zone,
            stack,
            mm,
            rseq_info,
            from_ptrace_inject,
        ))
    })
    else {
        return Ok(None);
    };
    // Linux `rseq_signal_deliver()` on IRQ-return signal delivery.
    // Updates `*interrupted_rip` in place so any computed abort RIP survives
    // even if subsequent signal-frame commit encounters contention and defers
    // (R10-02), and records `*pending_rseq_commit` if post-fixup `try_lock()`
    // contends so the final IRQ gate commits `rseq_last_cpu` (R10-03).
    if let Some((rseq_addr, rseq_sig, snap_preempt_seq)) = rseq_info {
        #[cfg(not(any(test, feature = "host_harness")))]
        let cur_cpu = cpu_local::current_cpu_id() as u32;
        #[cfg(any(test, feature = "host_harness"))]
        let cur_cpu = 0u32;
        // Return permanent ABI faults to the architecture exit path, and
        // propagate an explicit `RseqResidencyRetry` on IF=0 user-access faults
        // so the IRQ exit path forces IF=1 process-context recovery even when
        // CPU and preemption sequence are unchanged (B2-02 / C-M6).
        match super::modern::rseq_fixup_user_ip(rseq_addr, rseq_sig, cur_cpu, interrupted_rip) {
            Ok(_) => {}
            Err(super::modern::RseqFixupError::UserAccessFault) => {
                return Err(IrqSignalDeliveryError::RseqResidencyRetry);
            }
            Err(super::modern::RseqFixupError::InvalidAbi) => {
                return Err(IrqSignalDeliveryError::RseqFault(IrqRseqFault(
                    pid as ProcessId,
                )));
            }
        }
        if super::modern::try_commit_rseq_last_cpu(pid as ProcessId, cur_cpu, snap_preempt_seq)
            .is_err()
        {
            *pending_rseq_commit = Some((pid as ProcessId, cur_cpu, snap_preempt_seq));
        }
    }
    let handler = sa.handler;
    let sa_flags = sa.flags;
    let sa_mask = sa.mask;
    let restorer = sa.restorer;

    // Construct SavedUserContext from the interrupted GPRs/ISF.
    // rax = interrupted user RAX (NOT a syscall result).
    let interrupted_ctx = crate::signal_frame::SavedUserContext {
        rax: interrupted_rax,
        rbx: interrupted_rbx,
        rcx: interrupted_rcx,
        rdx: interrupted_rdx,
        rsi: interrupted_rsi,
        rdi: interrupted_rdi,
        rbp: interrupted_rbp,
        rsp: interrupted_rsp,
        r8: interrupted_r8,
        r9: interrupted_r9,
        r10: interrupted_r10,
        r11: interrupted_r11,
        r12: interrupted_r12,
        r13: interrupted_r13,
        r14: interrupted_r14,
        r15: interrupted_r15,
        rip: *interrupted_rip,
        rflags: interrupted_rflags,
    };

    // Both signal-entry paths use the canonical sanitizer.  Keep
    // the safety check before any user-visible state mutation so a future
    // sanitizer regression defers this attempt rather than committing a bad
    // handler frame.
    let new_rflags = match sanitize_irq_handler_rflags(interrupted_rflags) {
        Some(flags) => flags,
        None => {
            crate::request_resched_from_irq();
            return Ok(None);
        }
    };

    // Compute the layout (honoring SA_ONSTACK + sigaltstack when active).
    let layout = match crate::signal_frame::compute_sigframe_layout_with_redzone(
        target_rsp,
        stack.layout_floor(target_rsp),
        skip_red_zone,
    ) {
        Ok(l) => l,
        Err(_) => return Ok(None), // Layout computation failed — defer.
    };

    // Build the signal frame.
    // D1RES-R1: heap-free in-place staging — also removes the former fallible heap
    // alloc performed while HOLDING the proc_arc try_lock guard (FIX A graph),
    // restoring the no-alloc-under-spinlock rule on this path.
    let mut frame_bytes = [0u8; crate::signal_frame::SIGFRAME_SIZE];
    if crate::signal_frame::assemble_sigframe_full(
        &layout,
        &interrupted_ctx,
        fpu_state,
        &siginfo,
        altstack.as_stack_t_fields(interrupted_rsp),
        old_blocked,
        handler,
        restorer,
        &mut frame_bytes,
    )
    .is_err()
    {
        return Ok(None); // Corrupt layout — defer (disposition unchanged).
    }

    let frame_base = layout.frame_base;

    // PRE-GROW the user stack to back the IRQ sigframe write
    // (Ring-0 writer #3 of 3). If frame_base is in the lazy region, grow it first.
    // Use try_lock variant since we're in IRQ context.
    if stack.needs_main_stack_backing(frame_base, crate::elf_loader::user_stack_mapped_floor()) {
        // Try to grow the stack to cover the frame
        let target_floor = (frame_base as usize) & !(PAGE_SIZE - 1);

        // Check if we need to grow (R173-01 FIX: try_lock for IRQ safety).
        // `mm` is the Arc snapshot taken before the PCB guard was released;
        // no Process lock is held while probing it.
        let need_grow = {
            let mm = match mm.try_lock() {
                Some(mm) => mm,
                None => return Ok(None), // mm lock contended - defer signal delivery
            };
            target_floor < mm.stack_floor_committed
        };

        if need_grow {
            // Can't call try_grow_user_stack from IRQ context with locks held
            // Defer the signal delivery — it will retry on next tick
            return Ok(None);
        }
    }

    // Write the frame to user memory only after the PCB guard
    // has been dropped above. `copy_to_user_addr` is faultable and its SMAP
    // guard owns the IRQ-state window; never move it back under `proc_arc.lock`.
    // Err → DEFER (NOT terminate).
    if crate::usercopy::copy_to_user_addr(
        crate::usercopy::UserAddr::new(frame_base as usize),
        &frame_bytes,
    )
    .is_err()
    {
        return Ok(None); // Fault on write — defer.
    }

    // Reacquire and revalidate the generation before consuming the signal.
    // A contended commit leaves the pending signal intact for the next tick.
    Ok(with_irq_signal_process(pid as ProcessId, |proc| {
        let index = (sig.as_u8() - 1) as usize;
        let stack_still_matches = if let Some((_, _, alt_s)) =
            choose_altstack_target(interrupted_rsp, sa_flags, proc.sigaltstack)
        {
            proc.sigaltstack == altstack && alt_s == stack
        } else {
            proc.sigaltstack == altstack
                && resolve_sigframe_stack_irq(interrupted_rsp, proc) == stack
        };
        // Hold the table (try-locked; IRQ context) across the recheck and
        // the SA_RESETHAND commit so a sibling's rt_sigaction cannot interleave.
        let sigactions = Arc::clone(&proc.sigactions);
        let Some(mut actions) = sigactions.try_lock() else {
            crate::request_resched_from_irq();
            return None;
        };
        let pending_valid = if forced_trap.is_some() {
            true
        } else if from_ptrace_inject {
            proc.ptrace_injected_sig == Some(sig)
        } else {
            proc.pending_signals.is_pending(sig) && proc.tracer_pid.is_none()
        };
        let snapshot_still_valid = proc.pid as u64 == pid
            && proc.generation == generation
            && !matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            && !proc
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
            && proc.signal_frames.depth() == start_depth
            && !proc.exec_in_progress
            && pending_valid
            && proc.blocked == old_blocked
            && actions[index] == sa
            && stack_still_matches;
        if !snapshot_still_valid {
            drop(actions);
            crate::request_resched_from_irq();
            return None;
        }
        if forced_trap.is_some() {
            // Forced synchronous trap signal (e.g. untraced Ring-3 #BP) is not
            // queued in `pending_signals`.
        } else if from_ptrace_inject {
            proc.consume_ptrace_injected();
        } else {
            proc.consume_own_pending(sig);
        }
        let mut newmask = old_blocked | sa_mask;
        if sa_flags & crate::signal::SA_NODEFER == 0 {
            newmask |= sig.bit();
        }
        proc.blocked = newmask & !crate::signal::uncatchable_mask();
        if proc.sigaltstack.is_autodisarm() {
            proc.sigaltstack = crate::signal::SigAltStack::disabled();
        }
        proc.bump_task_slow_event_seq();
        if sa_flags & crate::signal::SA_RESETHAND != 0 {
            sigactions.clear_action_locked(&mut actions, index);
        }
        drop(actions);
        let frame_rec = build_signal_frame_record_locked(
            interrupted_rsp,
            frame_base,
            target_rsp,
            skip_red_zone,
            stack,
            proc,
            true,
        );
        reset_handler_fpu_locked(proc);
        let promote_frame = (!proc.signal_frames.has_heap_state()).then_some(frame_rec);
        let (sig_depth_before, sig_depth_after) =
            proc.signal_frames.push(interrupted_rsp, frame_rec);
        crate::probes::on_signal_frame_push(proc.pid, sig_depth_before, sig_depth_after);
        let retarget_shared = proc.thread_group.members() > 1;
        // The PCB still owns a reference, so this is never the final drop.
        drop(sigactions);

        Some(IrqSignalRedirect {
            handler_rip: handler,
            handler_rsp: frame_base,
            new_rflags,
            rdi: sig.as_u8() as u64,
            rsi: layout.siginfo_va,
            rdx: layout.uc_va,
            retarget_shared,
            promote_frame,
        })
    }))
}

/// Complete IRQ-enabled post-delivery bookkeeping before returning to Ring 3
/// after `try_deliver_signal_on_irq_return` redirected the interrupted context:
/// 1. Lazily promote an inline outermost frame into heap-backed tracker storage
///    so `siglongjmp()` from an IRQ-delivered handler (e.g. inherited across
///    `fork`) can retire it cleanly.
/// 2. Recalculate and hand off any group-shared signals newly masked by the
///    handler's `sa_mask` to an unmasked sibling thread.
///
/// Must be called with interrupts enabled, `irq_count == 0`, and no PCB locks
/// held (the CPL3 soft-progress exit section in `arch/interrupts.rs`).
pub fn finish_irq_signal_delivery(
    pid: ProcessId,
    retarget_shared: bool,
    promote_frame: Option<crate::signal_frame::SignalFrameRecord>,
) {
    if !retarget_shared && promote_frame.is_none() {
        return;
    }
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let staged_frame_state =
        promote_frame.and_then(|_| crate::signal_frame::try_alloc_signal_frame_state());
    let (retarget, unused_frame_state) = {
        let mut proc = proc_arc.lock();
        let unused = match (promote_frame, staged_frame_state) {
            (Some(rec), Some(boxed)) => proc
                .signal_frames
                .install_heap_state_with_inline_record(boxed, rec),
            (_, staged) => staged,
        };
        let retarget = retarget_shared
            .then(|| {
                let released = proc.recalc_shared_signals_mask(false);
                (released != 0).then(|| (Arc::clone(&proc.thread_group), released))
            })
            .flatten();
        (retarget, unused)
    };
    drop(unused_frame_state);
    if let Some((group, released)) = retarget {
        crate::process::retarget_shared_signals_mask(pid, &group, released);
    }
}

/// Attempt handler delivery with IRQs masked. Contention defers delivery
/// with `Ok(None)`. A failed rseq fixup must be signalled after restoring
/// IRQs, without attempting another rseq fixup on the same return.
/// Non-blocking IRQ-context pre-check for whether `pid` currently has any
/// unblocked deliverable signal (or tracer-approved injected signal).
///
/// Returns:
/// - `Some(true)`: at least one unblocked signal may be deliverable (caller
///   should capture FPU state and invoke [`try_deliver_signal_on_irq_return`]).
/// - `Some(false)`: definitely no deliverable signal right now (caller can
///   skip FPU `XSAVE`/capture on this tick).
/// - `None`: `PROCESS_TABLE` or the PCB lock was contended (caller should
///   defer delivery and request reschedule rather than fabricating state).
pub fn try_has_deliverable_irq_signal(pid: u64) -> Option<bool> {
    crate::process::try_with_process_ref_irq(pid as ProcessId, |proc_arc| {
        let Some(proc_guard) = proc_arc.try_lock() else {
            return None;
        };
        if proc_guard
            .pending_kill
            .load(core::sync::atomic::Ordering::Acquire)
            || proc_guard.pid as u64 != pid
            || matches!(
                proc_guard.state,
                ProcessState::Zombie | ProcessState::Terminated
            )
            || proc_guard.exec_in_progress
        {
            return Some(false);
        }
        let blocked = proc_guard.blocked & !crate::signal::uncatchable_mask();
        if let Some(approved) = proc_guard.ptrace_injected_sig {
            if blocked & approved.bit() == 0 {
                return Some(true);
            }
        }
        if proc_guard.tracer_pid.is_some() {
            return Some(false);
        }
        let pending = proc_guard.pending_bits() & !crate::signal::uncatchable_mask();
        Some((pending & !blocked) != 0)
    })?
    .unwrap_or(Some(false))
}

#[allow(clippy::too_many_arguments)]
pub fn try_deliver_signal_on_irq_return(
    pid: u64,
    interrupted_rip: &mut u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
    pending_rseq_commit: &mut Option<(ProcessId, u32, u16)>,
) -> Result<Option<IrqSignalRedirect>, IrqSignalDeliveryError> {
    try_deliver_signal_on_irq_return_inner(
        pid,
        interrupted_rip,
        interrupted_rsp,
        interrupted_rflags,
        interrupted_rax,
        interrupted_rbx,
        interrupted_rcx,
        interrupted_rdx,
        interrupted_rsi,
        interrupted_rdi,
        interrupted_rbp,
        interrupted_r8,
        interrupted_r9,
        interrupted_r10,
        interrupted_r11,
        interrupted_r12,
        interrupted_r13,
        interrupted_r14,
        interrupted_r15,
        fpu_state,
        None,
        pending_rseq_commit,
    )
}

/// Outcome of synchronous Ring-3 exception (`#DB` / `#BP`) signal delivery
/// executed in task context with IRQs enabled (blocking locks + lazy stack
/// growth permitted, so transient contention never spuriously kills a handler
/// or allows the next user instruction to run).
pub enum ExceptionSignalOutcome {
    /// Signal frame built on user stack (growing the stack if needed) and PCB
    /// state committed; caller redirects the exception return frame to the handler.
    Redirected(IrqSignalRedirect),
    /// Confirmed fatal disposition (unhandled/blocked forced trap, default
    /// Terminate, or unrecoverable stack/frame failure -> SIGSEGV).
    Fatal(i32),
    /// Nothing deliverable (e.g., pending kill, ignored/stopped, or nested handler).
    NotDeliverable,
}

/// Blocking, stack-growing signal-delivery helper for synchronous Ring-3
/// exception handlers (`#DB` and `#BP`) running in task context with IRQs
/// enabled. Retries cleanly if a sibling concurrently mutates `sigactions` or
/// `sigaltstack` between frame preparation and commit.
#[allow(clippy::too_many_arguments)]
fn deliver_exception_signal_on_return_inner(
    pid: u64,
    mut interrupted_rip: u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
    forced_trap: Option<(crate::signal::Signal, crate::signal::SigInfo)>,
    fault_meta: Option<(u64, u64, u64)>,
) -> ExceptionSignalOutcome {
    let Some(proc_arc) = get_process(pid as ProcessId) else {
        return ExceptionSignalOutcome::NotDeliverable;
    };

    loop {
        let (
            sig,
            siginfo,
            altstack,
            sa,
            old_blocked,
            start_depth,
            generation,
            target_rsp,
            skip_red_zone,
            stack,
            rseq_info,
            from_ptrace_inject,
            needs_frame_state,
        ) = {
            let mut proc_guard = proc_arc.lock();
            if proc_guard
                .pending_kill
                .load(core::sync::atomic::Ordering::Acquire)
                || proc_guard.pid as u64 != pid
                || matches!(
                    proc_guard.state,
                    ProcessState::Zombie | ProcessState::Terminated
                )
                || proc_guard.exec_in_progress
            {
                return ExceptionSignalOutcome::NotDeliverable;
            }
            let actions = *proc_guard.sigactions.lock();
            let (sig, siginfo, from_ptrace_inject) = if let Some((trap_sig, trap_si)) = forced_trap
            {
                let idx = (trap_sig.as_u8() - 1) as usize;
                let is_blocked =
                    (proc_guard.blocked & !crate::signal::uncatchable_mask()) & trap_sig.bit() != 0;
                if is_blocked || !actions[idx].is_handler() {
                    proc_guard.group_fatal = true;
                    proc_guard.term_sig = trap_sig.as_u8();
                    return ExceptionSignalOutcome::Fatal(crate::signal::signal_exit_code(
                        trap_sig,
                    ));
                }
                (trap_sig, trap_si, false)
            } else {
                let Some(approved) = proc_guard.ptrace_injected_sig else {
                    return ExceptionSignalOutcome::NotDeliverable;
                };
                let si = proc_guard
                    .ptrace_injected_siginfo
                    .unwrap_or_else(|| crate::signal::SigInfo::default_for(approved));
                if (proc_guard.blocked & !crate::signal::uncatchable_mask()) & approved.bit() != 0 {
                    if proc_guard.requeue_ptrace_blocked_signal(approved, si) {
                        proc_guard.consume_ptrace_injected();
                    }
                    return ExceptionSignalOutcome::NotDeliverable;
                }
                match crate::signal::resolve_disposition(&actions, approved) {
                    crate::signal::Disposition::Handler { .. } => (approved, si, true),
                    crate::signal::Disposition::Default(crate::signal::SignalAction::Terminate) => {
                        proc_guard.consume_ptrace_injected();
                        proc_guard.group_fatal = true;
                        proc_guard.term_sig = approved.as_u8();
                        return ExceptionSignalOutcome::Fatal(crate::signal::signal_exit_code(
                            approved,
                        ));
                    }
                    crate::signal::Disposition::Default(crate::signal::SignalAction::Stop) => {
                        proc_guard.consume_ptrace_injected();
                        let stop_seq =
                            if crate::process::try_mark_job_control_stopped_locked(&mut proc_guard)
                            {
                                let seq =
                                    proc_guard.thread_group.record_stop_event(approved.as_u8());
                                crate::process::queue_seized_group_stop_locked(
                                    &mut proc_guard,
                                    approved.as_u8(),
                                );
                                Some(seq)
                            } else {
                                None
                            };
                        let stop_gen = proc_guard.generation;
                        drop(proc_guard);
                        // Drop `proc_arc` before parking so a fatal interruption inside
                        // `wait_for_job_control_resume` cannot leak an `Arc<Process>` ref.
                        drop(proc_arc);
                        if let Some(seq) = stop_seq {
                            let _ = crate::process::propagate_group_job_control(
                                pid as ProcessId,
                                false,
                                Some(seq),
                            );
                            crate::process::notify_parent_of_job_control_event(
                                pid as ProcessId,
                                true,
                                approved.as_u8(),
                            );
                            crate::process::wait_for_job_control_resume(pid as ProcessId, stop_gen);
                        }
                        return ExceptionSignalOutcome::NotDeliverable;
                    }
                    crate::signal::Disposition::Ignored
                    | crate::signal::Disposition::Default(
                        crate::signal::SignalAction::Ignore | crate::signal::SignalAction::Continue,
                    ) => {
                        proc_guard.consume_ptrace_injected();
                        return ExceptionSignalOutcome::NotDeliverable;
                    }
                }
            };
            let index = (sig.as_u8() - 1) as usize;
            let sa = actions[index];
            let altstack = proc_guard.sigaltstack;
            let (target_rsp, skip_red_zone, stack) =
                if let Some(alt) = choose_altstack_target(interrupted_rsp, sa.flags, altstack) {
                    alt
                } else {
                    (
                        interrupted_rsp,
                        true,
                        resolve_sigframe_stack_locked(interrupted_rsp, &proc_guard),
                    )
                };
            let rseq_info =
                (proc_guard.rseq_addr != 0).then_some((proc_guard.rseq_addr, proc_guard.rseq_sig));
            (
                sig,
                siginfo,
                altstack,
                sa,
                proc_guard.blocked,
                proc_guard.signal_frames.depth(),
                proc_guard.generation,
                target_rsp,
                skip_red_zone,
                stack,
                rseq_info,
                from_ptrace_inject,
                !proc_guard.signal_frames.has_heap_state(),
            )
        };

        let fatal_sigsegv = || -> ExceptionSignalOutcome {
            crate::signal::force_rseq_sigsegv_disposition_with_arc(&proc_arc);
            ExceptionSignalOutcome::Fatal(128 + 11)
        };

        if let Some((rseq_addr, rseq_sig)) = rseq_info {
            #[cfg(not(any(test, feature = "host_harness")))]
            let cur_cpu = cpu_local::current_cpu_id() as u32;
            #[cfg(any(test, feature = "host_harness"))]
            let cur_cpu = 0u32;
            let snap_preempt_seq = proc_arc.lock().rseq_preempt_seq;
            match super::modern::rseq_fixup_user_ip(
                rseq_addr,
                rseq_sig,
                cur_cpu,
                &mut interrupted_rip,
            ) {
                Ok(_) => {
                    let mut p = proc_arc.lock();
                    p.rseq_last_cpu = cur_cpu;
                    p.rseq_handled_preempt_seq = snap_preempt_seq;
                }
                Err(_) => {
                    return fatal_sigsegv();
                }
            }
        }

        let Some(new_rflags) = sanitize_irq_handler_rflags(interrupted_rflags) else {
            return fatal_sigsegv();
        };

        let interrupted_ctx = crate::signal_frame::SavedUserContext {
            rax: interrupted_rax,
            rbx: interrupted_rbx,
            rcx: interrupted_rcx,
            rdx: interrupted_rdx,
            rsi: interrupted_rsi,
            rdi: interrupted_rdi,
            rbp: interrupted_rbp,
            rsp: interrupted_rsp,
            r8: interrupted_r8,
            r9: interrupted_r9,
            r10: interrupted_r10,
            r11: interrupted_r11,
            r12: interrupted_r12,
            r13: interrupted_r13,
            r14: interrupted_r14,
            r15: interrupted_r15,
            rip: interrupted_rip,
            rflags: interrupted_rflags,
        };

        let Ok(layout) = crate::signal_frame::compute_sigframe_layout_with_redzone(
            target_rsp,
            stack.layout_floor(target_rsp),
            skip_red_zone,
        ) else {
            return fatal_sigsegv();
        };

        let mut frame_bytes = [0u8; crate::signal_frame::SIGFRAME_SIZE];
        if crate::signal_frame::assemble_sigframe_full_with_fault(
            &layout,
            &interrupted_ctx,
            fpu_state,
            &siginfo,
            fault_meta,
            altstack.as_stack_t_fields(interrupted_rsp),
            old_blocked,
            sa.handler,
            sa.restorer,
            &mut frame_bytes,
        )
        .is_err()
        {
            return fatal_sigsegv();
        }

        let frame_base = layout.frame_base;
        if stack.needs_main_stack_backing(frame_base, crate::elf_loader::user_stack_mapped_floor())
        {
            if ensure_stack_backed(pid as ProcessId, frame_base as usize).is_err() {
                return fatal_sigsegv();
            }
        }

        if copy_to_user(frame_base as *mut u8, &frame_bytes).is_err() {
            return fatal_sigsegv();
        }

        let mut staged_frame_state = needs_frame_state
            .then(crate::signal_frame::try_alloc_signal_frame_state)
            .flatten();

        let commit_res = {
            let mut proc = proc_arc.lock();
            if proc.pid as u64 != pid
                || proc.generation != generation
                || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc
                    .pending_kill
                    .load(core::sync::atomic::Ordering::Acquire)
            {
                drop(proc);
                drop(staged_frame_state);
                return ExceptionSignalOutcome::NotDeliverable;
            }
            let index = (sig.as_u8() - 1) as usize;
            let stack_still_matches = if let Some((_, _, alt_s)) =
                choose_altstack_target(interrupted_rsp, sa.flags, proc.sigaltstack)
            {
                proc.sigaltstack == altstack && alt_s == stack
            } else {
                proc.sigaltstack == altstack
                    && resolve_sigframe_stack_locked(interrupted_rsp, &proc) == stack
            };
            let sigactions = Arc::clone(&proc.sigactions);
            let mut actions = sigactions.lock();
            let pending_valid = if forced_trap.is_some() {
                true
            } else if from_ptrace_inject {
                proc.ptrace_injected_sig == Some(sig)
            } else {
                false
            };
            let still_valid = proc.signal_frames.depth() == start_depth
                && !proc.exec_in_progress
                && pending_valid
                && proc.blocked == old_blocked
                && actions[index] == sa
                && stack_still_matches;
            if !still_valid {
                drop(actions);
                drop(proc);
                drop(sigactions);
                drop(staged_frame_state);
                None
            } else {
                if from_ptrace_inject {
                    proc.consume_ptrace_injected();
                }
                let mut newmask = old_blocked | sa.mask;
                if sa.flags & crate::signal::SA_NODEFER == 0 {
                    newmask |= sig.bit();
                }
                proc.blocked = newmask & !crate::signal::uncatchable_mask();
                if proc.sigaltstack.is_autodisarm() {
                    proc.sigaltstack = crate::signal::SigAltStack::disabled();
                }
                proc.bump_task_slow_event_seq();
                if sa.flags & crate::signal::SA_RESETHAND != 0 {
                    sigactions.clear_action_locked(&mut actions, index);
                }
                drop(actions);
                let frame_rec = build_signal_frame_record_locked(
                    interrupted_rsp,
                    frame_base,
                    target_rsp,
                    skip_red_zone,
                    stack,
                    &proc,
                    false,
                );
                let unused_frame_state = staged_frame_state
                    .take()
                    .and_then(|s| proc.signal_frames.install_heap_state(s));
                reset_handler_fpu_locked(&mut proc);
                let (sig_depth_before, sig_depth_after) =
                    proc.signal_frames.push(interrupted_rsp, frame_rec);
                crate::probes::on_signal_frame_push(proc.pid, sig_depth_before, sig_depth_after);
                let released = proc.recalc_shared_signals_mask(false);
                let retarget = (released != 0).then(|| (Arc::clone(&proc.thread_group), released));
                drop(proc);
                drop(sigactions);
                drop(unused_frame_state);
                Some(retarget)
            }
        };

        if let Some(retarget) = commit_res {
            if let Some((group, released)) = retarget {
                crate::process::retarget_shared_signals_mask(pid as ProcessId, &group, released);
            }
            return ExceptionSignalOutcome::Redirected(IrqSignalRedirect {
                handler_rip: sa.handler,
                handler_rsp: frame_base,
                new_rflags,
                rdi: sig.as_u8() as u64,
                rsi: layout.siginfo_va,
                rdx: layout.uc_va,
                retarget_shared: false,
                promote_frame: None,
            });
        }
        // Sibling concurrently mutated sigactions/sigaltstack before commit; retry.
    }
}

/// Deliver a tracer-approved caught signal on return from a synchronous Ring-3
/// `#DB` or `#BP` exception (blocking locks + lazy stack growth permitted).
#[allow(clippy::too_many_arguments)]
pub fn deliver_ptrace_handler_on_exception_return(
    pid: u64,
    interrupted_rip: u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
    fault_ctx: Option<(u64, u64, u64)>,
) -> ExceptionSignalOutcome {
    deliver_exception_signal_on_return_inner(
        pid,
        interrupted_rip,
        interrupted_rsp,
        interrupted_rflags,
        interrupted_rax,
        interrupted_rbx,
        interrupted_rcx,
        interrupted_rdx,
        interrupted_rsi,
        interrupted_rdi,
        interrupted_rbp,
        interrupted_r8,
        interrupted_r9,
        interrupted_r10,
        interrupted_r11,
        interrupted_r12,
        interrupted_r13,
        interrupted_r14,
        interrupted_r15,
        fpu_state,
        None,
        fault_ctx,
    )
}

/// Deliver a forced synchronous Ring-3 `SIGTRAP` (`TRAP_BRKPT`) with `si_addr =
/// interrupted_rip` when an untraced process executes `int3` (blocking locks +
/// lazy stack growth permitted; returns `Fatal(133)` only when no unblocked
/// handler is installed, or `Fatal(139)` on unrecoverable stack/frame failure).
#[allow(clippy::too_many_arguments)]
pub fn deliver_forced_sigtrap_on_exception_return(
    pid: u64,
    interrupted_rip: u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
) -> ExceptionSignalOutcome {
    // Linux x86-64 `exc_int3` -> `do_trap(X86_TRAP_BP)` -> `force_sig(SIGTRAP)`:
    // `si_code = SI_KERNEL` with zero payload, preserving post-`int3` RIP in the frame.
    let siginfo = crate::signal::SigInfo::from_sender(
        crate::signal::Signal::SIGTRAP,
        crate::signal::SI_KERNEL,
        0,
        0,
    );
    deliver_exception_signal_on_return_inner(
        pid,
        interrupted_rip,
        interrupted_rsp,
        interrupted_rflags,
        interrupted_rax,
        interrupted_rbx,
        interrupted_rcx,
        interrupted_rdx,
        interrupted_rsi,
        interrupted_rdi,
        interrupted_rbp,
        interrupted_r8,
        interrupted_r9,
        interrupted_r10,
        interrupted_r11,
        interrupted_r12,
        interrupted_r13,
        interrupted_r14,
        interrupted_r15,
        fpu_state,
        Some((crate::signal::Signal::SIGTRAP, siginfo)),
        None,
    )
}

/// Deliver a synchronous Ring-3 `#PF` fault (`SIGSEGV` or `SIGBUS`) to a
/// user-installed signal handler with Linux x86-64 `siginfo_t` (`si_addr = CR2`,
/// `si_code = SEGV_MAPERR / SEGV_ACCERR / BUS_ADRERR`) and `ucontext_t`
/// (`REG_ERR`, `REG_TRAPNO = 14`, `REG_CR2 = CR2`).
///
/// Mirrors Linux `arch/x86/mm/fault.c` -> `force_sig_fault()`:
/// - If the task has an unblocked user handler installed, builds the full
///   `rt_sigframe` (honoring `SA_ONSTACK` altstack and lazy main-stack growth)
///   and returns `ExceptionSignalOutcome::Redirected(redir)`.
/// - Otherwise returns `ExceptionSignalOutcome::Fatal(139 or 135)` so the
///   caller terminates the thread group cleanly.
#[allow(clippy::too_many_arguments)]
pub fn deliver_forced_page_fault_on_exception_return(
    pid: u64,
    is_sigbus: bool,
    fault_addr: u64,
    raw_error_code: u64,
    interrupted_rip: u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
) -> ExceptionSignalOutcome {
    const X86_TRAP_PF: u64 = 14;
    let (sig, si_code) = if is_sigbus {
        (crate::signal::Signal::SIGBUS, crate::signal::BUS_ADRERR)
    } else if (raw_error_code & 1) != 0 {
        (crate::signal::Signal::SIGSEGV, crate::signal::SEGV_ACCERR)
    } else {
        // Non-present PTE fault (`P == 0`) inside an existing VMA (notably
        // `PROT_NONE` guard/safepoint pages or read-only lazy VMAs) reports
        // `SEGV_ACCERR`, matching Linux `arch/x86/mm/fault.c`.
        let fa = fault_addr as usize;
        let in_vma = crate::process::with_process_ref(pid as usize, |proc_arc| {
            let proc = proc_arc.lock();
            let mm = proc.mm.lock();
            let in_mmap = mm
                .mmap_regions
                .range(..=fa)
                .next_back()
                .is_some_and(|(&base, &entry)| fa < base.saturating_add(entry.len()));
            let in_elf = mm
                .elf_segments
                .as_deref()
                .is_some_and(|segs| segs.iter().any(|&(s, e)| fa >= s && fa < e));
            in_mmap || in_elf
        })
        .unwrap_or(false);
        let code = if in_vma {
            crate::signal::SEGV_ACCERR
        } else {
            crate::signal::SEGV_MAPERR
        };
        (crate::signal::Signal::SIGSEGV, code)
    };
    let siginfo = crate::signal::SigInfo::for_fault(sig, si_code, fault_addr);
    deliver_exception_signal_on_return_inner(
        pid,
        interrupted_rip,
        interrupted_rsp,
        interrupted_rflags,
        interrupted_rax,
        interrupted_rbx,
        interrupted_rcx,
        interrupted_rdx,
        interrupted_rsi,
        interrupted_rdi,
        interrupted_rbp,
        interrupted_r8,
        interrupted_r9,
        interrupted_r10,
        interrupted_r11,
        interrupted_r12,
        interrupted_r13,
        interrupted_r14,
        interrupted_r15,
        fpu_state,
        Some((sig, siginfo)),
        Some((raw_error_code, X86_TRAP_PF, fault_addr)),
    )
}

/// Deliver a synchronous Ring-3 CPU exception (`#UD` -> `SIGILL`, `#DE` -> `SIGFPE`)
/// to a user-installed signal handler with Linux x86-64 `siginfo_t` (`si_addr = RIP`,
/// `si_code = ILL_ILLOPC / FPE_INTDIV`) and `ucontext_t` (`REG_TRAPNO`).
///
/// Mirrors Linux `force_sig_fault()` so userspace runtime ISA probes (`stress-ng`,
/// OpenSSL, OpenJDK, LLVM) using `SIGILL` + `sigsetjmp`/`siglongjmp` recover cleanly
/// instead of being unconditionally terminated.
#[allow(clippy::too_many_arguments)]
pub fn deliver_forced_trap_signal_on_exception_return(
    pid: u64,
    sig: crate::signal::Signal,
    si_code: i32,
    trap_nr: u64,
    error_code: u64,
    fault_addr: u64,
    interrupted_rip: u64,
    interrupted_rsp: u64,
    interrupted_rflags: u64,
    interrupted_rax: u64,
    interrupted_rbx: u64,
    interrupted_rcx: u64,
    interrupted_rdx: u64,
    interrupted_rsi: u64,
    interrupted_rdi: u64,
    interrupted_rbp: u64,
    interrupted_r8: u64,
    interrupted_r9: u64,
    interrupted_r10: u64,
    interrupted_r11: u64,
    interrupted_r12: u64,
    interrupted_r13: u64,
    interrupted_r14: u64,
    interrupted_r15: u64,
    fpu_state: &[u8; crate::fpu::FPU_STATE_SIZE],
) -> ExceptionSignalOutcome {
    let siginfo = crate::signal::SigInfo::for_fault(sig, si_code, fault_addr);
    deliver_exception_signal_on_return_inner(
        pid,
        interrupted_rip,
        interrupted_rsp,
        interrupted_rflags,
        interrupted_rax,
        interrupted_rbx,
        interrupted_rcx,
        interrupted_rdx,
        interrupted_rsi,
        interrupted_rdi,
        interrupted_rbp,
        interrupted_r8,
        interrupted_r9,
        interrupted_r10,
        interrupted_r11,
        interrupted_r12,
        interrupted_r13,
        interrupted_r14,
        interrupted_r15,
        fpu_state,
        Some((sig, siginfo)),
        Some((error_code, trap_nr, 0)),
    )
}

#[cfg(test)]
mod signal_tests {
    use super::*;
    use crate::signal::{
        RtSigQueue, SigAltStack, SigInfo, Signal, MAX_QUEUED_RT_SIGNALS, MINSIGSTKSZ, SA_ONSTACK,
        SI_QUEUE, SI_USER, SS_DISABLE, SS_ONSTACK,
    };

    #[test]
    fn signal_wait_defers_arming_a_busy_pcb() {
        let lock = crate::owner_lock::OwnerCpuMutex::new(false);
        let held = lock.lock();
        let mut calls = 0;
        let mut arm = |blocked: &mut bool| {
            calls += 1;
            *blocked = true;
        };
        assert_eq!(try_signal_wait_step(&lock, &mut arm), None);
        assert!(!*held);
        drop(held);
        assert_eq!(try_signal_wait_step(&lock, &mut arm), Some(()));
        assert_eq!(calls, 1);
        assert!(*lock.try_lock().unwrap());
    }

    #[test]
    fn rt_sigqueue_fifo_and_bounded_capacity() {
        mm::publish_heap_budgets();
        let sig34 = Signal::from_raw(34).unwrap();
        let sig35 = Signal::from_raw(35).unwrap();
        assert!(sig34.is_realtime());
        assert!(!Signal::SIGUSR1.is_realtime());

        let mut q = RtSigQueue::new();
        for i in 0..MAX_QUEUED_RT_SIGNALS {
            let sig = if i % 2 == 0 { sig34 } else { sig35 };
            let info = SigInfo {
                signo: sig.as_i32(),
                errno: 0,
                code: SI_QUEUE,
                pid: 42,
                uid: 1000,
                value: i as u64,
                addr: 0,
            };
            assert!(q.push(info).is_ok(), "slot {i} must fit");
        }
        // Bounded capacity: next push fails with Err(()) -> EAGAIN.
        assert!(q.push(SigInfo::default_for(sig34)).is_err());

        // Popping sig34 drains all even values in strict FIFO order without
        // disturbing sig35 entries.
        for expected in (0..MAX_QUEUED_RT_SIGNALS).step_by(2) {
            assert_eq!(q.peek(sig34).map(|s| s.value), Some(expected as u64));
            let popped = q.pop(sig34).expect("sig34 entry");
            assert_eq!(popped.value, expected as u64);
            assert_eq!(popped.code, SI_QUEUE);
        }
        assert!(!q.has_signal(sig34));
        assert!(q.has_signal(sig35));

        // remove_all clears all remaining sig35 entries.
        q.remove_all(sig35);
        assert!(q.is_empty());
    }

    #[test]
    fn siginfo_wire_roundtrip_and_zero_padding() {
        let info = SigInfo {
            signo: 36,
            errno: 7,
            code: SI_QUEUE,
            pid: 1234,
            uid: 5678,
            value: 0xDEAD_BEEF_CAFE_BABE,
            addr: 0,
        };
        let mut wire = [0xA5u8; 128];
        info.write_wire_bytes(&mut wire);
        assert_eq!(&wire[12..16], &[0, 0, 0, 0], "x86_64 pad0 must be zero");
        assert!(wire[32..].iter().all(|&b| b == 0), "tail must be zero");

        let parsed = SigInfo::from_wire_bytes(36, &wire);
        assert_eq!(parsed, info);
        // signo argument overrides wire si_signo (Linux rt_sigqueueinfo contract).
        let overridden = SigInfo::from_wire_bytes(40, &wire);
        assert_eq!(overridden.signo, 40);
        assert_eq!(overridden.value, info.value);
    }

    #[test]
    fn sigaltstack_validation_and_on_stack_eperm() {
        let mut cur = SigAltStack::disabled();
        let main_rsp = 0x7FFF_0000u64;

        // Query disabled state.
        let (next, old) = apply_sigaltstack_update(cur, main_rsp, None).unwrap();
        assert_eq!(next, cur);
        assert_eq!(old.ss_flags, SS_DISABLE as i32);
        assert_eq!(old.ss_sp, 0);
        assert_eq!(old.ss_size, 0);

        // Reject too-small stack (< MINSIGSTKSZ) with ENOMEM.
        assert_eq!(
            apply_sigaltstack_update(
                cur,
                main_rsp,
                Some(StackT {
                    ss_sp: 0x20_0000,
                    ss_flags: 0,
                    _pad: 0,
                    ss_size: MINSIGSTKSZ - 1,
                })
            ),
            Err(SyscallError::ENOMEM)
        );

        // Reject SS_ONSTACK as an input flag with EINVAL.
        assert_eq!(
            apply_sigaltstack_update(
                cur,
                main_rsp,
                Some(StackT {
                    ss_sp: 0x20_0000,
                    ss_flags: SS_ONSTACK as i32,
                    _pad: 0,
                    ss_size: MINSIGSTKSZ,
                })
            ),
            Err(SyscallError::EINVAL)
        );

        // Reject kernel/non-canonical address with EINVAL.
        assert_eq!(
            apply_sigaltstack_update(
                cur,
                main_rsp,
                Some(StackT {
                    ss_sp: 0xFFFF_8000_0000_0000,
                    ss_flags: 0,
                    _pad: 0,
                    ss_size: MINSIGSTKSZ,
                })
            ),
            Err(SyscallError::EINVAL)
        );

        // Install valid alternate stack.
        let (installed, _) = apply_sigaltstack_update(
            cur,
            main_rsp,
            Some(StackT {
                ss_sp: 0x30_0000,
                ss_flags: 0,
                _pad: 0,
                ss_size: MINSIGSTKSZ * 2,
            }),
        )
        .unwrap();
        cur = installed;
        assert!(cur.is_enabled());
        assert!(!cur.on_stack(main_rsp));

        // While executing inside the altstack, query reports SS_ONSTACK and
        // any modification fails with EPERM.
        let alt_rsp = 0x30_0000 + MINSIGSTKSZ as u64;
        assert!(cur.on_stack(alt_rsp));
        let (_, queried) = apply_sigaltstack_update(cur, alt_rsp, None).unwrap();
        assert_eq!(queried.ss_flags, SS_ONSTACK as i32);
        assert_eq!(queried.ss_sp, 0x30_0000);
        assert_eq!(
            apply_sigaltstack_update(
                cur,
                alt_rsp,
                Some(StackT {
                    ss_sp: 0,
                    ss_flags: SS_DISABLE as i32,
                    _pad: 0,
                    ss_size: 0,
                })
            ),
            Err(SyscallError::EPERM)
        );

        // Off-stack disable succeeds and returns prior active stack.
        let (disabled, prev) = apply_sigaltstack_update(
            cur,
            main_rsp,
            Some(StackT {
                ss_sp: 0,
                ss_flags: SS_DISABLE as i32,
                _pad: 0,
                ss_size: 0,
            }),
        )
        .unwrap();
        assert!(!disabled.is_enabled());
        assert_eq!(prev.ss_sp, 0x30_0000);
        assert_eq!(prev.ss_flags, 0);
    }

    #[test]
    fn sa_onstack_layout_and_sigframe_full_fields() {
        let alt = SigAltStack {
            sp: 0x50_0000,
            size: MINSIGSTKSZ as u64,
            flags: 0,
        };
        let main_rsp = 0x7FFF_1000u64;

        // Without SA_ONSTACK, altstack is not selected.
        assert!(choose_altstack_target(main_rsp, 0, alt).is_none());

        // With SA_ONSTACK from main stack, switches to altstack top without red zone.
        let (target_rsp, skip_rz, stack) =
            choose_altstack_target(main_rsp, SA_ONSTACK, alt).expect("altstack selected");
        assert_eq!(target_rsp, 0x50_0000 + MINSIGSTKSZ as u64);
        assert!(!skip_rz);
        assert_eq!(stack.layout_floor(target_rsp), 0x50_0000);

        let layout = crate::signal_frame::compute_sigframe_layout_with_redzone(
            target_rsp,
            stack.layout_floor(target_rsp),
            skip_rz,
        )
        .expect("MINSIGSTKSZ altstack must fit full sigframe");
        assert_eq!(layout.frame_base & 0xF, 8);
        assert!(layout.frame_base >= alt.sp);
        assert!(layout.frame_base + crate::signal_frame::SIGFRAME_SIZE as u64 <= target_rsp);

        // Already running on altstack keeps current RSP and red zone even when
        // the nested handler does NOT request SA_ONSTACK (prevents SIGSEGV on
        // `.bss` altstacks and prevents underflowing `ss_sp` inside larger VMAs).
        let nested_rsp = alt.sp + 1600;
        let (nested_top, nested_rz, nested_stack) =
            choose_altstack_target(nested_rsp, SA_ONSTACK, alt).expect("nested altstack");
        assert_eq!(nested_top, nested_rsp);
        assert!(nested_rz);
        assert_eq!(nested_stack.layout_floor(nested_rsp), alt.sp);
        assert_eq!(nested_stack.layout_ceiling(nested_rsp), alt.sp + alt.size);

        let (nested_no_flag_top, nested_no_flag_rz, nested_no_flag_stack) =
            choose_altstack_target(nested_rsp, 0, alt)
                .expect("nested signal without SA_ONSTACK must remain bounded by active altstack");
        assert_eq!(nested_no_flag_top, nested_rsp);
        assert!(nested_no_flag_rz);
        assert_eq!(nested_no_flag_stack.layout_floor(nested_rsp), alt.sp);
        assert_eq!(
            nested_no_flag_stack.layout_ceiling(nested_rsp),
            alt.sp + alt.size
        );

        // Full sigframe assembly writes siginfo + uc_stack + uc_sigmask accurately.
        let mut ctx = crate::signal_frame::SavedUserContext::default();
        ctx.rip = 0x40_1000;
        ctx.rsp = main_rsp;
        ctx.rflags = 0x202;
        let fx = [0u8; crate::signal_frame::FXSAVE_SIZE];
        let info = SigInfo {
            signo: 35,
            errno: 0,
            code: SI_QUEUE,
            pid: 77,
            uid: 1000,
            value: 0x1122_3344_5566_7788,
            addr: 0,
        };
        let mut buf = [0u8; crate::signal_frame::SIGFRAME_SIZE];
        crate::signal_frame::assemble_sigframe_full(
            &layout,
            &ctx,
            &fx,
            &info,
            alt.as_stack_t_fields(main_rsp),
            0x0000_0000_0000_0200,
            0x40_2000,
            0x40_3000,
            &mut buf,
        )
        .expect("assemble full sigframe");
        // uc_stack at uc+16 (frame+24): ss_sp, ss_flags, ss_size
        assert_eq!(
            u64::from_ne_bytes(buf[24..32].try_into().unwrap()),
            0x50_0000
        );
        assert_eq!(u32::from_ne_bytes(buf[32..36].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_ne_bytes(buf[40..48].try_into().unwrap()),
            MINSIGSTKSZ as u64
        );
        // uc_sigmask at frame+304
        assert_eq!(
            u64::from_ne_bytes(buf[304..312].try_into().unwrap()),
            0x0200
        );
        // siginfo at frame+312
        assert_eq!(i32::from_ne_bytes(buf[312..316].try_into().unwrap()), 35);
        assert_eq!(
            i32::from_ne_bytes(buf[320..324].try_into().unwrap()),
            SI_QUEUE
        );
        assert_eq!(i32::from_ne_bytes(buf[328..332].try_into().unwrap()), 77);
        assert_eq!(u32::from_ne_bytes(buf[332..336].try_into().unwrap()), 1000);
        assert_eq!(
            u64::from_ne_bytes(buf[336..344].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
    }

    #[test]
    fn sa_restart_syscall_classification() {
        use seccomp::syscall_table as st;
        let z = [0u64; 6];
        for nr in [
            st::SYS_READ,
            st::SYS_WRITE,
            st::SYS_READV,
            st::SYS_WRITEV,
            st::SYS_WAIT4,
            st::SYS_WAITID,
            st::SYS_ACCEPT,
            st::SYS_ACCEPT4,
            st::SYS_SENDTO,
            st::SYS_RECVFROM,
            st::SYS_SENDMSG,
            st::SYS_RECVMSG,
        ] {
            assert!(
                is_restartable_syscall(nr, &z),
                "syscall {nr} must be restartable under SA_RESTART"
            );
        }
        // FUTEX_WAIT / FUTEX_WAIT_BITSET with NULL timeout are restartable; with
        // non-null timeout or FUTEX_WAKE are not.
        assert!(is_restartable_syscall(st::SYS_FUTEX, &[0, 0, 0, 0, 0, 0]));
        assert!(is_restartable_syscall(st::SYS_FUTEX, &[0, 128, 0, 0, 0, 0])); // PRIVATE|WAIT
        assert!(is_restartable_syscall(st::SYS_FUTEX, &[0, 9, 0, 0, 0, 0]));
        assert!(!is_restartable_syscall(
            st::SYS_FUTEX,
            &[0, 0, 0, 0x1000, 0, 0]
        ));
        assert!(!is_restartable_syscall(st::SYS_FUTEX, &[0, 1, 0, 0, 0, 0])); // WAKE

        // Never-restartable syscalls per Linux signal(7).
        for nr in [
            st::SYS_NANOSLEEP,
            st::SYS_POLL,
            st::SYS_PPOLL,
            st::SYS_SELECT,
            st::SYS_PSELECT6,
            st::SYS_RT_SIGSUSPEND,
            st::SYS_RT_SIGTIMEDWAIT,
            st::SYS_CONNECT,
        ] {
            assert!(
                !is_restartable_syscall(nr, &z),
                "syscall {nr} must NEVER restart under SA_RESTART"
            );
        }
    }

    #[test]
    fn process_group_rt_queue_and_sigwait_fifo() {
        let proc_arc = Arc::new(crate::owner_lock::OwnerCpuMutex::new(
            crate::process::Process::new(901, 1, alloc::string::String::from("rt-test"), 10),
        ));
        let sig34 = Signal::from_raw(34).unwrap();
        let sigusr1 = Signal::SIGUSR1;

        {
            let p = proc_arc.lock();
            for val in [100u64, 200, 300] {
                p.thread_group
                    .queue_shared_info(
                        sig34,
                        Some(SigInfo {
                            signo: 34,
                            errno: 0,
                            code: SI_QUEUE,
                            pid: 11,
                            uid: 0,
                            value: val,
                            addr: 0,
                        }),
                        true,
                    )
                    .expect("queue rt signal");
            }
            // Standard signal coalesces to first payload.
            p.thread_group
                .queue_shared_info(
                    sigusr1,
                    Some(SigInfo::from_sender(sigusr1, SI_USER, 11, 0)),
                    false,
                )
                .unwrap();
            p.thread_group
                .queue_shared_info(
                    sigusr1,
                    Some(SigInfo::from_sender(sigusr1, SI_USER, 99, 0)),
                    false,
                )
                .unwrap();
        }

        // Dequeue all 3 RT instances in FIFO order via take_pending_for_sigwait.
        let mut p = proc_arc.lock();
        let (s1, i1) = p.take_pending_for_sigwait(sig34.bit()).expect("1st rt");
        assert_eq!((s1, i1.value), (sig34, 100));
        assert_ne!(
            p.pending_bits() & sig34.bit(),
            0,
            "2 instances still remain"
        );

        let (s2, i2) = p.take_pending_for_sigwait(sig34.bit()).expect("2nd rt");
        assert_eq!((s2, i2.value), (sig34, 200));
        assert_ne!(
            p.pending_bits() & sig34.bit(),
            0,
            "1 instance still remains"
        );

        let (s3, i3) = p.take_pending_for_sigwait(sig34.bit()).expect("3rd rt");
        assert_eq!((s3, i3.value), (sig34, 300));
        assert_eq!(p.pending_bits() & sig34.bit(), 0, "queue drained");
        assert!(p.take_pending_for_sigwait(sig34.bit()).is_none());

        // Standard signal delivers once with first sender pid (11).
        let (su, iu) = p.take_pending_for_sigwait(sigusr1.bit()).expect("usr1");
        assert_eq!((su, iu.pid), (sigusr1, 11));
        assert!(p.take_pending_for_sigwait(sigusr1.bit()).is_none());
    }

    #[test]
    fn rt_sigaction_normalizes_musl_resethand_sign_extension_and_unknown_bits() {
        use crate::signal::{
            SA_NOCLDSTOP, SA_NOCLDWAIT, SA_NODEFER, SA_ONSTACK, SA_RESETHAND, SA_RESTART,
            SA_RESTORER, SA_SIGINFO, SA_SUPPORTED_FLAGS,
        };
        // musl widens `int sa_flags = SA_RESETHAND | SA_SIGINFO | SA_RESTART`
        // (bit 31 set -> negative i32) into 64-bit `unsigned long` with upper
        // 32 bits all 1s (`0xffff_ffff_9400_0004`).
        let musl_i32_flags: i32 = (SA_RESETHAND | SA_RESTORER | SA_SIGINFO | SA_RESTART) as i32;
        let musl_u64_flags: u64 = musl_i32_flags as i64 as u64;
        assert_eq!(musl_u64_flags >> 32, 0xffff_ffff);
        assert_eq!(
            normalize_sigaction_flags(musl_u64_flags),
            SA_RESETHAND | SA_RESTORER | SA_SIGINFO | SA_RESTART
        );

        // Linux 5.11+ SA_UNSUPPORTED (0x400) and SA_EXPOSE_TAGBITS (0x800) are
        // cleared without failing, while all supported flags pass through intact.
        let sa_unsupported: u64 = 0x0000_0400;
        let sa_expose_tagbits: u64 = 0x0000_0800;
        let all_supported = SA_NOCLDSTOP
            | SA_NOCLDWAIT
            | SA_SIGINFO
            | SA_RESTORER
            | SA_ONSTACK
            | SA_RESTART
            | SA_NODEFER
            | SA_RESETHAND;
        assert_eq!(all_supported, SA_SUPPORTED_FLAGS);
        assert_eq!(
            normalize_sigaction_flags(all_supported | sa_unsupported | sa_expose_tagbits),
            SA_SUPPORTED_FLAGS
        );
        // Zero and missing SA_RESTORER remain cleanly visible to caller validation.
        assert_eq!(normalize_sigaction_flags(0), 0);
        assert_eq!(normalize_sigaction_flags(SA_SIGINFO), SA_SIGINFO);
    }

    #[test]
    fn nested_sigsuspend_resume_is_deliverable_and_selects_handler_step() {
        use crate::signal::{SigAction, SA_RESTORER, SA_SIGINFO};

        mm::publish_heap_budgets();
        let proc_arc = crate::process::Process::try_new_pcb(
            912,
            1,
            crate::process::ProcessNameSnapshot::from_parts("jsc-suspend", ""),
            10,
        )
        .expect("jsc-suspend pcb");
        let sigpwr = Signal::from_raw(30).unwrap();
        let handler_va = 0x0000_0000_0040_2000u64;
        let restorer_va = 0x0000_0000_0040_3000u64;

        // Install a SIGPWR (30) handler without SA_NODEFER (matching WebKit/JSC
        // WTF::ThreadingPOSIX suspend/resume used by Bun / Claude Code).
        {
            let p = proc_arc.lock();
            let mut actions = p.sigactions.lock();
            actions[(sigpwr.as_u8() - 1) as usize] = SigAction {
                handler: handler_va,
                flags: SA_SIGINFO | SA_RESTORER,
                restorer: restorer_va,
                mask: 0,
            };
        }

        // Simulate outer SIGPWR handler active (depth = 1, SIGPWR blocked).
        let outer_blocked = sigpwr.bit();
        let temp_mask = !sigpwr.bit() & !crate::signal::uncatchable_mask();
        {
            let mut p = proc_arc.lock();
            p.signal_frames.push(
                0x7fff_f000,
                crate::signal_frame::SignalFrameRecord::new(
                    0x7fff_e808,
                    0x7fff_0000,
                    0x8000_0000,
                    None,
                ),
            );
            p.blocked = outer_blocked;
            p.pending_signals.set(sigpwr);
            // While SIGPWR is blocked by the outer handler, it must stay deferred.
            assert!(
                !crate::signal::has_deliverable_signal_locked(&p),
                "blocked SIGPWR stays pending inside outer handler"
            );
            assert!(
                !crate::signal::should_abort_pending_block(&p),
                "blocked SIGPWR must not abort wait"
            );

            // Outer handler enters rt_sigsuspend(temp_mask) unmasking SIGPWR:
            // resume SIGPWR must immediately become deliverable even at depth 1.
            p.blocked = temp_mask;
            p.poll_restore_blocked = Some(outer_blocked);
            assert!(
                crate::signal::has_deliverable_signal_locked(&p),
                "rt_sigsuspend unmasking SIGPWR must make nested handler deliverable"
            );
            assert!(
                crate::signal::should_abort_pending_block(&p),
                "rt_sigsuspend unmasking SIGPWR must wake blocked wait"
            );
        }

        // Syscall-return Phase 1 must emit a nested Handler step preserving
        // outer_blocked as uc_sigmask (so inner rt_sigreturn restores outer's mask)
        // and temp_mask as old_blocked (so inner handler blocks SIGPWR again).
        let step = {
            let p = proc_arc.lock();
            maybe_deliver_pending_signal(912, &proc_arc, p)
        };
        match step {
            SignalTailStep::Handler {
                sig,
                handler,
                restorer,
                old_blocked,
                uc_sigmask,
                ..
            } => {
                assert_eq!(sig, sigpwr);
                assert_eq!(handler, handler_va);
                assert_eq!(restorer, restorer_va);
                assert_eq!(old_blocked, temp_mask);
                assert_eq!(uc_sigmask, outer_blocked);
            }
            _ => panic!("expected nested SignalTailStep::Handler for SIGPWR resume"),
        }
    }

    #[test]
    fn nested_signal_wakes_sleep_deadline_only_when_unblocked() {
        let mut proc =
            crate::process::Process::new(913, 1, alloc::string::String::from("nested-sleep"), 10);
        let sigusr1 = Signal::SIGUSR1;
        proc.signal_frames.push(
            0x7fff_f000,
            crate::signal_frame::SignalFrameRecord::new(
                0x7fff_e808,
                0x7fff_0000,
                0x8000_0000,
                None,
            ),
        );
        proc.sleep_until_tick
            .store(1000, core::sync::atomic::Ordering::Release);
        proc.pending_signals.set(sigusr1);

        // Blocked signal inside handler keeps sleep active.
        proc.blocked = sigusr1.bit();
        assert_eq!(proc.active_sleep_deadline(100), Some(1000));

        // Unblocked signal inside handler interrupts sleep immediately.
        proc.blocked = 0;
        assert_eq!(proc.active_sleep_deadline(100), None);
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn fork_in_handler_rt_sigreturn_restores_interrupted_fpu_and_exec_clears_frames() {
        use crate::process::{self, HostedTasks};
        use crate::signal_frame::SignalFrameTracker;

        let mut tasks = HostedTasks::new();
        tasks.enable_usercopy();
        let [parent, child] = &tasks.tasks;
        let [pid, child_pid] = tasks.pids;
        process::set_current_pid(Some(pid));
        // Exercise the real signal-tail commit and sigreturn usercopies with
        // a host-backed alternate stack and the syscall stub's exact layout.
        #[repr(C, align(64))]
        struct Entry {
            regs: SyscallFrame,
            fx: [u8; crate::fpu::FPU_STATE_SIZE],
        }
        let mut stack = [0u8; 8192];
        let altstack = SigAltStack {
            sp: stack.as_mut_ptr() as u64,
            size: stack.len() as u64,
            flags: 0,
        };
        let mut interrupted = crate::fpu::default_fpu_state();
        interrupted[..2].copy_from_slice(&0x077fu16.to_le_bytes());
        interrupted[2..4].copy_from_slice(&0x2801u16.to_le_bytes());
        interrupted[4] = 0x20;
        interrupted[24..28].copy_from_slice(&0x3f81u32.to_le_bytes());
        interrupted[32] = 0x42;
        interrupted[160] = 0x99;
        // SAFETY: the syscall frame contains only integer registers.
        let mut entry = Entry {
            regs: unsafe { core::mem::zeroed() },
            fx: interrupted,
        };
        entry.regs.rsp = 0x7000_0000;
        entry.regs.rcx = 0x401000;
        entry.regs.r11 = 0x202;
        let ptr = core::ptr::addr_of_mut!(entry) as u64;
        {
            let mut p = parent.lock();
            p.saved_frame_ptr = ptr;
            p.saved_frame_owner = pid as u64;
            p.sigaltstack = altstack;
            p.context.fx.data = interrupted;
        }
        let step = SignalTailStep::Handler {
            sig: Signal::SIGUSR1,
            siginfo: SigInfo::default_for(Signal::SIGUSR1),
            altstack,
            handler: 0x402000,
            restorer: 0x403000,
            sa_mask: 0,
            sa_flags: SA_ONSTACK,
            old_blocked: 0,
            uc_sigmask: 0,
            delivered_action: crate::signal::SigAction::default_action(),
            from_ptrace_inject: false,
            consume_pending: false,
            syscall_overlay: None,
            rseq_info: None,
            saved_frame_ptr: ptr,
            needs_frame_state: true,
        };
        assert!(finish_signal_tail_step(
            pid,
            &mut 77,
            &mut None,
            Arc::clone(parent),
            step
        ));
        assert_eq!(entry.regs.rcx, 0x402000);
        assert_eq!(&entry.fx[..5], &[0x7f, 0x03, 0, 0, 0]);
        assert_eq!(&entry.fx[24..28], &0x1f80u32.to_le_bytes());
        assert!(entry.fx[32..].iter().all(|&byte| byte == 0));
        assert_eq!(parent.lock().context.fx.data, entry.fx);

        let fresh = SignalFrameTracker::try_clone(parent, 0x6000_0000).unwrap();
        assert!(fresh.is_empty() && !fresh.has_heap_state());
        let inherited = SignalFrameTracker::try_clone(parent, 0).unwrap();
        assert_eq!(inherited.depth(), 1);
        assert!(inherited
            .active_stack_bounds_for_rsp(entry.regs.rsp)
            .is_some());
        // The trampoline pops pretcode. The child has its own kernel frame.
        let mut child_entry = Entry {
            regs: entry.regs,
            fx: entry.fx,
        };
        child_entry.regs.rsp += 8;
        {
            let mut p = child.lock();
            p.saved_frame_ptr = core::ptr::addr_of_mut!(child_entry) as u64;
            p.saved_frame_owner = child_pid as u64;
            p.signal_frames = inherited;
        }
        process::set_current_pid(Some(child_pid));
        assert_eq!(sys_rt_sigreturn(Some(child), &mut false, &mut 0), Ok(77));
        assert_eq!(child_entry.regs.rcx, 0x401000);
        assert_eq!(child_entry.regs.rsp, 0x7000_0000);
        assert_eq!(child_entry.fx, interrupted);
        assert!(child.lock().signal_frames.is_empty());
        assert_eq!(parent.lock().signal_frames.depth(), 1);
        // execve detaches the old image's tracker and refunds it after unlock.
        let old = parent.lock().signal_frames.take_heap_state_and_clear();
        assert!(old.is_some());
        assert!(parent.lock().signal_frames.is_empty());
    }

    #[test]
    fn signal_frame_tracker_retires_siglongjmp_and_preserves_live_nested_frames() {
        use crate::signal_frame::{
            try_alloc_signal_frame_state, SignalFrameRecord, SignalFrameTracker, SIGFRAME_SIZE,
        };

        mm::publish_heap_budgets();
        let mut tracker = SignalFrameTracker::new();
        assert!(tracker.is_empty());
        assert!(!tracker.has_heap_state());
        assert!(!tracker.pop_on_sigreturn());

        let main_floor = 0x7fff_0000u64;
        let main_ceiling = 0x8000_0000u64;
        let caller_rsp = 0x7fff_f000u64;
        let frame1_base = caller_rsp - 128 - SIGFRAME_SIZE as u64;
        let frame1 = SignalFrameRecord::new(frame1_base, main_floor, main_ceiling, None);

        // Zero-allocation inline fallback (e.g. IRQ delivery before heap state
        // is attached): tracks nesting depth and pops on rt_sigreturn.
        tracker.push(caller_rsp, frame1);
        assert_eq!(tracker.depth(), 1);
        assert!(tracker.pop_on_sigreturn());
        assert!(tracker.is_empty());

        // First IRQ delivery on a task with inherited handlers (no heap state yet):
        // promoting the inline outermost frame before Ring-3 return lets a
        // subsequent siglongjmp() retire it cleanly back to depth 0.
        tracker.push(caller_rsp, frame1);
        assert_eq!(tracker.depth(), 1);
        assert!(!tracker.has_heap_state());
        let state = try_alloc_signal_frame_state().expect("alloc SignalFrameState");
        assert!(tracker
            .install_heap_state_with_inline_record(state, frame1)
            .is_none());
        assert!(tracker.has_heap_state());
        assert_eq!(tracker.depth(), 1);
        assert_eq!(tracker.retire_unwound(caller_rsp), 1);
        assert!(tracker.is_empty());

        // Deliver outer frame; syscalls inside handler (e.g. rt_sigprocmask) and
        // its rt_sigreturn trampoline (rsp == frame_base + 8) must keep it live.
        tracker.push(caller_rsp, frame1);
        assert_eq!(tracker.depth(), 1);
        assert_eq!(tracker.retire_unwound(frame1_base - 0x40), 0);
        assert_eq!(tracker.retire_unwound(frame1_base + 8), 0);
        assert_eq!(tracker.depth(), 1);

        // siglongjmp() back to caller_rsp retires the abandoned frame immediately.
        assert_eq!(tracker.retire_unwound(caller_rsp), 1);
        assert!(tracker.is_empty());
        assert!(!tracker.pop_on_sigreturn());

        // Repeated SIGILL + siglongjmp() probes never leak depth.
        for _ in 0..32 {
            tracker.push(caller_rsp, frame1);
            assert_eq!(tracker.depth(), 1);
        }
        assert_eq!(tracker.retire_unwound(caller_rsp), 1);
        assert!(tracker.is_empty());

        // Switched onto altstack -> nested frame on same altstack -> siglongjmp
        // directly back to main stack retires both frames, while jumping back
        // to the outer altstack handler retires only the inner frame.
        let alt_floor = 0x0040_0000u64;
        let alt_ceiling = 0x0040_4000u64;
        let alt_f1_base = alt_ceiling - SIGFRAME_SIZE as u64;
        let alt_outer_rsp = alt_f1_base - 0x80;
        let alt_f2_base = alt_outer_rsp - 128 - SIGFRAME_SIZE as u64;

        tracker.push(
            caller_rsp,
            SignalFrameRecord::new(
                alt_f1_base,
                alt_floor,
                alt_ceiling,
                Some((caller_rsp, main_ceiling)),
            ),
        );
        tracker.push(
            alt_outer_rsp,
            SignalFrameRecord::new(alt_f2_base, alt_floor, alt_ceiling, None),
        );
        assert_eq!(tracker.depth(), 2);
        // Still inside nested altstack handler -> keep both.
        assert_eq!(tracker.retire_unwound(alt_f2_base - 0x20), 0);
        assert_eq!(tracker.depth(), 2);
        // Unwind inner only (back to outer altstack handler).
        assert_eq!(tracker.retire_unwound(alt_outer_rsp), 1);
        assert_eq!(tracker.depth(), 1);
        // Re-push inner and siglongjmp all the way back to main stack.
        tracker.push(
            alt_outer_rsp,
            SignalFrameRecord::new(alt_f2_base, alt_floor, alt_ceiling, None),
        );
        assert_eq!(tracker.depth(), 2);
        assert_eq!(tracker.retire_unwound(caller_rsp), 2);
        assert!(tracker.is_empty());

        // Overflow recovery: SA_NODEFER reaching depth 17 (> inline cap) and
        // siglongjmp() back to main stack must clear overflow AND all stored frames.
        let mut cur_rsp = caller_rsp;
        let mut depth1_rsp = 0u64;
        for d in 0..17u64 {
            let fb = cur_rsp - 128 - SIGFRAME_SIZE as u64;
            tracker.push(
                cur_rsp,
                SignalFrameRecord::new(fb, main_floor, main_ceiling, None),
            );
            cur_rsp = fb - 0x40;
            if d == 0 {
                depth1_rsp = cur_rsp;
            }
        }
        assert_eq!(tracker.depth(), 17);
        // While still inside depth 17 handler, nothing is retired.
        assert_eq!(tracker.retire_unwound(cur_rsp), 0);
        assert_eq!(tracker.depth(), 17);
        // Unwinding back to depth-1 handler retires depth 2..=17 (16 frames) and keeps depth 1.
        assert_eq!(tracker.retire_unwound(depth1_rsp), 16);
        assert_eq!(tracker.depth(), 1);
        // Re-overflow to depth 17 and unwind past all handlers to caller_rsp.
        cur_rsp = depth1_rsp;
        for _ in 1..17u64 {
            let fb = cur_rsp - 128 - SIGFRAME_SIZE as u64;
            tracker.push(
                cur_rsp,
                SignalFrameRecord::new(fb, main_floor, main_ceiling, None),
            );
            cur_rsp = fb - 0x40;
        }
        assert_eq!(tracker.depth(), 17);
        assert_eq!(tracker.retire_unwound(caller_rsp), 17);
        assert!(tracker.is_empty());
    }

    #[test]
    fn self_process_signal_coalesces_with_group_pending_instead_of_duplicating() {
        use crate::signal::{SigAction, SA_RESTORER, SA_SIGINFO};

        mm::publish_heap_budgets();
        let proc_arc = crate::process::Process::try_new_pcb(
            914,
            1,
            crate::process::ProcessNameSnapshot::from_parts("coalesce-self", ""),
            10,
        )
        .expect("coalesce-self pcb");
        let sigusr2 = Signal::SIGUSR2;
        {
            let p = proc_arc.lock();
            let mut actions = p.sigactions.lock();
            actions[(sigusr2.as_u8() - 1) as usize] = SigAction {
                handler: 0x0000_0000_0040_2000,
                flags: SA_SIGINFO | SA_RESTORER,
                restorer: 0x0000_0000_0040_3000,
                mask: 0,
            };
            // Pre-queue a group-shared SIGUSR2 (e.g. queued while blocked before
            // entering another signal handler).
            p.thread_group
                .queue_shared_info(
                    sigusr2,
                    Some(SigInfo::from_sender(sigusr2, SI_USER, 10, 0)),
                    false,
                )
                .expect("queue initial shared SIGUSR2");
        }

        // Now send another process-directed SIGUSR2 to self with SIGUSR2 unblocked:
        // direct_self_handler must NOT place a duplicate copy into proc.pending_signals.
        crate::signal::send_signal_with_info_for_test_arc(
            &proc_arc,
            sigusr2,
            Some(SigInfo::from_sender(sigusr2, SI_USER, 914, 0)),
        );
        {
            let mut p = proc_arc.lock();
            assert!(
                !p.pending_signals.is_pending(sigusr2),
                "second process-directed SIGUSR2 must coalesce in group queue, not duplicate into private pending"
            );
            assert_ne!(p.thread_group.shared_pending() & sigusr2.bit(), 0);
            // Claiming and consuming once drains SIGUSR2 completely (no double delivery).
            assert!(p.claim_pending(sigusr2));
            p.consume_own_pending(sigusr2);
            assert_eq!(p.pending_bits() & sigusr2.bit(), 0);

            // Thread-directed SIGUSR2 pending in private queue + process-directed
            // kill(self, SIGUSR2) must stay separate (group queue retains the
            // process-directed occurrence instead of being dropped into private).
            p.pending_signals.set(sigusr2);
        }
        crate::signal::send_signal_with_info_for_test_arc(
            &proc_arc,
            sigusr2,
            Some(SigInfo::from_sender(sigusr2, SI_USER, 914, 0)),
        );
        let mut p = proc_arc.lock();
        assert!(p.pending_signals.is_pending(sigusr2));
        assert_ne!(
            p.thread_group.shared_pending() & sigusr2.bit(),
            0,
            "process-directed kill(self) must use group queue when private pending bit is set"
        );
        p.consume_own_pending(sigusr2);
        assert!(p.claim_pending(sigusr2));
        p.consume_own_pending(sigusr2);
        assert_eq!(p.pending_bits() & sigusr2.bit(), 0);
    }

    #[test]
    fn sigaltstack_supports_ss_autodisarm_and_rt_sigreturn_restores_uc_stack() {
        use crate::signal::SS_AUTODISARM;

        let req = StackT {
            ss_sp: 0x30_0000,
            ss_flags: SS_AUTODISARM as i32,
            _pad: 0,
            ss_size: 0x4000,
        };
        let (armed, old) =
            apply_sigaltstack_update(SigAltStack::disabled(), 0x7fff_0000, Some(req))
                .expect("SS_AUTODISARM must be accepted");
        assert_eq!(old.ss_flags, SS_DISABLE as i32);
        assert!(armed.is_enabled());
        assert!(armed.is_autodisarm());
        assert_eq!(armed.flags, SS_AUTODISARM);

        // SS_DISABLE | SS_AUTODISARM must be rejected with EINVAL.
        let bad = StackT {
            ss_sp: 0,
            ss_flags: (SS_DISABLE | SS_AUTODISARM) as i32,
            _pad: 0,
            ss_size: 0,
        };
        assert_eq!(
            apply_sigaltstack_update(armed, 0x7fff_0000, Some(bad)),
            Err(SyscallError::EINVAL)
        );

        // Simulate handler entry disarming SS_AUTODISARM after saving uc_stack.
        let saved_fields = armed.as_stack_t_fields(0x7fff_0000);
        let mut uc_bytes = [0u8; crate::signal_frame::UC_STACK_SIZE];
        uc_bytes[0..8].copy_from_slice(&saved_fields.0.to_ne_bytes());
        uc_bytes[8..12].copy_from_slice(&saved_fields.1.to_ne_bytes());
        uc_bytes[16..24].copy_from_slice(&saved_fields.2.to_ne_bytes());

        let mut live = SigAltStack::disabled();
        restore_uc_stack_locked(&mut live, 0x7fff_0000, parse_uc_stack_bytes(&uc_bytes));
        assert_eq!(
            live, armed,
            "rt_sigreturn must re-arm SS_AUTODISARM from uc_stack"
        );
    }

    #[test]
    fn nested_signal_on_disarmed_bss_altstack_stays_bounded_and_deliverable() {
        use crate::signal::{SigAltStack, SA_ONSTACK, SS_AUTODISARM};

        mm::publish_heap_budgets();
        let bss_floor = 0x0040_8000u64;
        let bss_size = 0x8000u64;
        let bss_top = bss_floor + bss_size;
        let req = StackT {
            ss_sp: bss_floor,
            ss_flags: SS_AUTODISARM as i32,
            _pad: 0,
            ss_size: bss_size as usize,
        };
        let (armed, _) = apply_sigaltstack_update(
            SigAltStack::disabled(),
            crate::elf_loader::USER_STACK_TOP as u64 - 0x400,
            Some(req),
        )
        .expect("valid .bss SS_AUTODISARM altstack");

        // Outer SA_ONSTACK delivery switches onto the .bss altstack.
        let main_rsp = crate::elf_loader::USER_STACK_TOP as u64 - 0x400;
        let (outer_rsp, outer_rz, outer_stack) =
            choose_altstack_target(main_rsp, SA_ONSTACK, armed).expect("outer altstack");
        assert_eq!(outer_rsp, bss_top);
        assert!(!outer_rz);
        let outer_layout = crate::signal_frame::compute_sigframe_layout_with_redzone(
            outer_rsp,
            outer_stack.layout_floor(outer_rsp),
            outer_rz,
        )
        .expect("outer layout");

        let mut tracker = crate::signal_frame::SignalFrameTracker::new();
        let state = crate::signal_frame::try_alloc_signal_frame_state().expect("tracker state");
        assert!(tracker.install_heap_state(state).is_none());
        let outer_rec = crate::signal_frame::SignalFrameRecord::new(
            outer_layout.frame_base,
            bss_floor,
            bss_top,
            Some((main_rsp, crate::elf_loader::USER_STACK_TOP as u64)),
        );
        tracker.push(main_rsp, outer_rec);

        // SS_AUTODISARM clears proc.sigaltstack upon outer handler entry.
        let disarmed = SigAltStack::disabled();
        let nested_rsp = outer_layout.frame_base - 0x80;
        assert!(choose_altstack_target(nested_rsp, SA_ONSTACK, disarmed).is_none());
        assert!(main_sigframe_stack(nested_rsp).is_none());

        // Fallback stack resolution recovers the active .bss altstack bounds
        // instead of failing closed as Unlocatable -> SIGSEGV.
        let nested_stack = active_sigframe_stack_for_rsp(nested_rsp, &tracker)
            .expect("nested delivery on disarmed .bss altstack must recover active bounds");
        assert_eq!(
            nested_stack,
            crate::signal_frame::SigframeStack::AltStack {
                floor: bss_floor,
                ceiling: bss_top,
                on_main_stack: false,
            }
        );
        let nested_layout = crate::signal_frame::compute_sigframe_layout_with_redzone(
            nested_rsp,
            nested_stack.layout_floor(nested_rsp),
            true,
        )
        .expect("nested layout must fit inside .bss altstack while preserving red zone");
        assert!(nested_layout.frame_base >= bss_floor);
        assert!(nested_layout.frame_base + nested_layout.len as u64 <= nested_rsp - 128);
    }

    #[test]
    fn sa_restart_includes_flock_ioctl_fifo_open_and_ipc_without_timeout() {
        use seccomp::syscall_table as st;
        let z = [0u64; 6];
        for nr in [st::SYS_FLOCK, st::SYS_IOCTL, st::SYS_OPEN, st::SYS_OPENAT] {
            assert!(
                is_restartable_syscall(nr, &z),
                "syscall {nr} must be restartable under SA_RESTART"
            );
        }
        // Per Linux signal(7), System V IPC waits are never restarted even with SA_RESTART.
        for nr in [st::SYS_SEMOP, st::SYS_MSGSND, st::SYS_MSGRCV] {
            assert!(
                !is_restartable_syscall(nr, &z),
                "SysV IPC syscall {nr} must never be restarted under SA_RESTART"
            );
        }
        assert!(is_restartable_syscall(
            st::SYS_MQ_TIMEDSEND,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(!is_restartable_syscall(
            st::SYS_MQ_TIMEDSEND,
            &[0, 0, 0, 0, 0x1000, 0]
        ));
        assert!(is_restartable_syscall(
            st::SYS_MQ_TIMEDRECEIVE,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(!is_restartable_syscall(
            st::SYS_MQ_TIMEDRECEIVE,
            &[0, 0, 0, 0, 0x1000, 0]
        ));
    }

    /// Regression test for #448 (`kc-signal-ptrace-9` & `kc-signal-ptrace-11`):
    /// group `kill(0, sig)` inside a child PID namespace must use shared
    /// `PROCESS_TABLE.read()` without locking unrelated out-of-namespace PCBs,
    /// and must deliver to every peer even when a peer's namespace PID collides
    /// with the caller's global TGID.
    #[test]
    fn group_kill_in_child_pidns_skips_foreign_pcbs_and_handles_pid_collision() {
        let _cpu_ctx = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        lsm::register_context_provider(
            crate::lsm_get_pid,
            crate::lsm_get_credentials,
            crate::lsm_get_ticks,
        );
        lsm::register_tgid_provider(crate::lsm_get_tgid);
        lsm::register_subject_provider(crate::lsm_get_subject);

        let root_pid_ns = crate::pid_namespace::ROOT_PID_NAMESPACE.clone();
        let child_pid_ns = crate::pid_namespace::PidNamespace::new_child(Arc::clone(&root_pid_ns))
            .expect("child pid_ns");

        let foreign = crate::process::Process::try_new_pcb(
            9983,
            1,
            crate::process::ProcessNameSnapshot::from_parts("foreign", ""),
            120,
        )
        .expect("foreign pcb");
        let caller = crate::process::Process::try_new_pcb(
            9984,
            1,
            crate::process::ProcessNameSnapshot::from_parts("kill-caller", ""),
            120,
        )
        .expect("caller pcb");
        let peer = crate::process::Process::try_new_pcb(
            9985,
            1,
            crate::process::ProcessNameSnapshot::from_parts("kill-peer", ""),
            120,
        )
        .expect("peer pcb");

        let (foreign_pid, caller_pid, peer_pid) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            while table.len() < 3 {
                table.try_push(None).expect("reserve low pid slots");
            }
            let mut claim_slot = |pcb: &crate::process::ProcessArc| -> usize {
                if let Some((idx, slot)) = table
                    .iter_mut()
                    .enumerate()
                    .skip(3)
                    .find(|(_, slot)| slot.is_none())
                {
                    *slot = Some(Arc::clone(pcb));
                    idx
                } else {
                    let idx = table.len();
                    table
                        .try_push(Some(Arc::clone(pcb)))
                        .expect("push test pcb");
                    idx
                }
            };
            let f_pid = claim_slot(&foreign);
            let c_pid = claim_slot(&caller);
            let p_pid = claim_slot(&peer);

            {
                let mut f = foreign.lock();
                f.pid = f_pid;
                f.tgid = f_pid;
                f.state = ProcessState::Ready;
            }
            {
                let mut c = caller.lock();
                c.pid = c_pid;
                c.tgid = c_pid;
                c.state = ProcessState::Ready;
                c.thread_group.set_pgid(c_pid);
                c.blocked = crate::signal::Signal::SIGUSR1.bit();
            }
            {
                let mut p = peer.lock();
                p.pid = p_pid;
                p.tgid = p_pid;
                p.procfs_unpublished = true;
                p.thread_group.set_pgid(c_pid);
                p.blocked = crate::signal::Signal::SIGUSR1.bit();
            }
            (f_pid, c_pid, p_pid)
        };

        // Attach caller as ns_pid=2 and peer with colliding ns_pid=caller_pid
        // inside `child_pid_ns`; foreign stays strictly outside `child_pid_ns`.
        let dummy_init_global = usize::MAX - 1;
        let init_ns_pid = child_pid_ns
            .alloc_pid(dummy_init_global)
            .expect("alloc init ns_pid");
        assert_eq!(init_ns_pid, 1);
        child_pid_ns
            .set_init(dummy_init_global)
            .expect("set child init");
        let caller_ns_pid = child_pid_ns
            .alloc_pid(caller_pid)
            .expect("alloc caller ns_pid");
        assert_eq!(caller_ns_pid, 2);
        // Advance `next_pid` to `caller_pid` without retaining dummy map entries
        // so `CoreProcess` heap admission never grows with `PROCESS_TABLE.len()`.
        let mut next_ns = 3usize;
        let mut dummy = usize::MAX - 2;
        while next_ns < caller_pid {
            let allocated = child_pid_ns.alloc_pid(dummy).expect("pad ns_pid");
            child_pid_ns.remove_pid(dummy);
            next_ns = allocated + 1;
            dummy -= 1;
        }
        let peer_ns_pid = child_pid_ns
            .alloc_pid(peer_pid)
            .expect("alloc colliding peer ns_pid");
        assert_eq!(peer_ns_pid, caller_pid);
        {
            let mut c = caller.lock();
            c.pid_ns_chain.clear();
            c.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&root_pid_ns),
                    pid: caller_pid,
                })
                .expect("push root ns membership");
            c.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&child_pid_ns),
                    pid: caller_ns_pid,
                })
                .expect("push child ns membership");
            c.ns_tgid = caller_ns_pid;
        }
        {
            let mut p = peer.lock();
            p.pid_ns_chain.clear();
            p.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&root_pid_ns),
                    pid: peer_pid,
                })
                .expect("push root ns membership");
            p.pid_ns_chain
                .try_push(crate::pid_namespace::PidNamespaceMembership {
                    ns: Arc::clone(&child_pid_ns),
                    pid: peer_ns_pid,
                })
                .expect("push child ns membership");
            p.ns_tgid = peer_ns_pid;
        }

        struct Cleanup(usize, usize, usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(None);
                let mut table = crate::process::PROCESS_TABLE.lock();
                for pid in [self.0, self.1, self.2] {
                    if let Some(s) = table.get_mut(pid) {
                        *s = None;
                    }
                }
            }
        }
        let _cleanup = Cleanup(foreign_pid, caller_pid, peer_pid);
        crate::process::set_current_pid(Some(caller_pid));

        // The PID namespace already resolves this child. Even a signal-zero
        // probe must see ESRCH until the scheduler publishes it.
        let local = peer_ns_pid as i32;
        assert_eq!(sys_kill(local, 0, None), Err(SyscallError::ESRCH));
        assert_eq!(
            sys_tgkill(local, local, crate::signal::Signal::SIGUSR1.as_i32()),
            Err(SyscallError::ESRCH)
        );
        assert_eq!(peer.lock().pending_bits(), 0);
        peer.lock().publish_ready_at(1);
        assert_eq!(sys_kill(local, 0, None), Ok(0));

        // Hold an out-of-namespace PCB lock across `sys_kill(0, SIGUSR1)`:
        // any full-table PCB scan would deadlock.
        {
            let _foreign_guard = foreign.lock();
            assert_eq!(
                sys_kill(0, crate::signal::Signal::SIGUSR1.as_i32(), None),
                Ok(0)
            );
        }

        // Both peer (despite colliding ns_pid == caller_pid) and caller must
        // receive SIGUSR1.
        let sig_bit = crate::signal::Signal::SIGUSR1.bit();
        assert_ne!(
            peer.lock().thread_group.shared_pending() & sig_bit,
            0,
            "peer with colliding ns_pid must still receive group signal"
        );
        assert_ne!(
            caller.lock().thread_group.shared_pending() & sig_bit,
            0,
            "caller must receive group signal after peer"
        );
    }
}
