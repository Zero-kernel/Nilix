//! Syscall family module: `exec` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

/// Post-exec effective/saved UID/GID transition computed before stack build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExecSetidTransition {
    pub(super) new_euid: Option<u32>,
    pub(super) new_egid: Option<u32>,
}

/// Called with the current PCB locked after the group drain. CLONE_FS can
/// outlive a thread group and is independent of file table sharing. Treat
/// even a temporary extra reference as shared, as in unshare and setns.
pub(super) fn suppress_exec_setid(
    fs: &Arc<crate::fs_context::FsContextHandle>,
    no_new_privs: bool,
    unprivileged_tracer: bool,
) -> bool {
    no_new_privs || unprivileged_tracer || Arc::strong_count(fs) > 1
}

/// Returns `true` when an `execve` must clear `mm.dumpable` (`dumpable = false`)
/// and revoke unprivileged perf observers: either a credential/setid transition
/// set `AT_SECURE`, or the executed binary / any shebang hop / `PT_INTERP`
/// loader was non-readable by the caller (`ExecSetid::non_readable`).
#[inline]
pub(super) fn exec_nondumpable_for_images(
    at_secure: bool,
    elf_setid: crate::elf_loader::ExecSetid,
    interp_setid: Option<crate::elf_loader::ExecSetid>,
) -> bool {
    at_secure || elf_setid.non_readable || interp_setid.is_some_and(|interp| interp.non_readable)
}

/// Pure POSIX/Linux setuid/setgid exec transition policy.
///
/// Honors suppression of both S_ISUID and S_ISGID changes, computes
/// post-exec `StackCreds` (setting `AT_SECURE = 1` whenever effective IDs change
/// or differ from real IDs), and returns `Some(ExecSetidTransition)` whenever
/// the exec must mutate the process's `SharedCredentials` at commit time.
pub(super) fn compute_exec_setid_transition(
    uid: u32,
    euid: u32,
    gid: u32,
    egid: u32,
    mapped_setuid: Option<u32>,
    mapped_setgid: Option<u32>,
    suppress_setid: bool,
) -> (crate::user_stack::StackCreds, Option<ExecSetidTransition>) {
    let new_euid = if suppress_setid {
        euid
    } else {
        mapped_setuid.unwrap_or(euid)
    };
    let new_egid = if suppress_setid {
        egid
    } else {
        mapped_setgid.unwrap_or(egid)
    };
    let changed = new_euid != euid || new_egid != egid;
    let at_secure = changed || new_euid != uid || new_egid != gid;
    // Substitution belongs only at the ABI boundary. A mapped 65534
    // and an unrepresentable inherited ID are distinct for the transition.
    let visible = |id| if id == u32::MAX { 65534 } else { id };
    let stack_creds = crate::user_stack::StackCreds {
        uid: visible(uid),
        euid: visible(new_euid),
        gid: visible(gid),
        egid: visible(new_egid),
        at_secure,
    };
    let transition = changed.then_some(ExecSetidTransition {
        new_euid: (new_euid != euid).then_some(new_euid),
        new_egid: (new_egid != egid).then_some(new_egid),
    });
    (stack_creds, transition)
}

/// Keeps a thread group closed to new threads from the exec drain until
/// `exec_from_bytes` returns, on success and on every rollback.
pub(super) struct ExecDrainGuard(Arc<crate::process::ThreadGroup>);

impl Drop for ExecDrainGuard {
    fn drop(&mut self) {
        self.0.end_exec_drain();
    }
}

impl ExecDrainGuard {
    /// exec step 2: pass the claim to the leader's exec, whose own guard
    /// releases it, without releasing it here.
    fn hand_over(self) {
        let guard = core::mem::ManuallyDrop::new(self);
        // SAFETY: `guard` is never used or dropped again, so the group handle
        // is moved out exactly once.
        drop(unsafe { core::ptr::read(&guard.0) });
    }
}

/// slice 4, exec step 1 (leader exec): end every other member of the
/// caller's thread group before exec replaces its image, as Linux `de_thread`
/// does. A lone task returns `Ok(None)`. Otherwise:
/// - a non-leader gets `EBUSY` (it would have to take over the group's PID);
/// - a task outside the group that shares the address space (a `CLONE_VM`
///   child that is not a thread) gets `EBUSY` before anyone is ended;
/// - in a group that is already exiting, or when a fatal exit is posted to
///   the caller while it waits, the caller waits for its own posted exit and
///   gets `EINTR`; the syscall epilogue then ends it.
///
/// The wait holds no lock and is interrupted only by a fatal exit, like
/// Linux's killable wait. It ends once the caller is the only member, owns the
/// fd table alone, and no reaped sibling is still in its Phase-2 cleanup,
/// which releases the fd table and reads the shared `MmState` that exec then
/// rewrites. Siblings ran their clear-tid writes and robust-list walks before
/// their reap, while the old address space was still live.
///
/// The leader adopts a non-leader's claim before preflight. Carry it through
/// the drain even if the group is already down to this task.
pub(super) fn drain_thread_group_for_exec(
    process: &crate::process::ProcessArc,
    pid: ProcessId,
    handoff_guard: Option<ExecDrainGuard>,
) -> Result<
    (
        Option<ExecDrainGuard>,
        Option<crate::process::ExecNprocFreezeGuard>,
    ),
    SyscallError,
> {
    use crate::process::{
        address_space_foreign_sharers, request_exit_group_atomic, tgid_reap_in_flight,
    };

    let (tgid, memory_space, group, files) = {
        let proc = process.lock();
        (
            proc.tgid,
            proc.memory_space,
            Arc::clone(&proc.thread_group),
            Arc::clone(&proc.files),
        )
    };
    let guard = if let Some(guard) = handoff_guard {
        guard
    } else {
        if group.members() <= 1 {
            // Single-threaded exec: validate & freeze NPROC accounting before
            // replacing user state so no concurrent transition can intervene.
            crate::process::check_and_freeze_exec_nproc(process, &group)?;
            return Ok((None, Some(crate::process::ExecNprocFreezeGuard::new(group))));
        }
        if tgid != pid {
            // Non-leaders hand their exec to the leader before reaching here.
            return Err(SyscallError::EBUSY);
        }
        wait_for_posted_group_exit(&group, pid)?;
        let guard = claim_exec_drain(&group, pid)?;
        // Authoritative synchronized NPROC check + freeze BEFORE terminating
        // any sibling thread. On EAGAIN, dropping `guard` releases `exec_drain`
        // with zero sibling side effects.
        crate::process::check_and_freeze_exec_nproc(process, &group)?;
        guard
    };
    wait_for_posted_group_exit(&group, pid)?;

    // Claimed before this scan: a non-thread CLONE_VM clone checks the claim
    // under the child lock that publishes the child's address space, so either
    // the scan sees that child or the clone sees the claim and aborts.
    if address_space_foreign_sharers(memory_space, &group) > 0 {
        return Err(SyscallError::EBUSY);
    }

    // The drain flag is published before this scan takes PROCESS_TABLE, and
    // clone checks it at publication under the same lock: a thread published
    // earlier is a member this scan ends, a later one aborts its clone.
    let _ = request_exit_group_atomic(
        pid,
        &group,
        crate::signal::signal_exit_code(crate::signal::Signal::SIGKILL),
    );

    loop {
        crate::process::run_blocked_wait_drains();
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        if group.members() == 1 && files.lock().owners() == 1 && !tgid_reap_in_flight(tgid) {
            return Ok((Some(guard), None));
        }
        yield_and_halt();
    }
}

/// exit_group and a group-fatal exit publish `exiting` before they post the
/// exit to this task; wait for that post rather than return EINTR to user
/// mode first (the syscall epilogue then ends the task).
pub(super) fn wait_for_posted_group_exit(
    group: &crate::process::ThreadGroup,
    pid: ProcessId,
) -> Result<(), SyscallError> {
    if !group.exiting.load(core::sync::atomic::Ordering::Acquire) {
        return Ok(());
    }
    loop {
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        yield_and_halt();
    }
}

/// Take the group's exec drain claim. While another exec holds it, wait
/// (killably) until it is released: that exec either ends this task or fails
/// and lets this one proceed. A leader whose wait ends for a handoff returns
/// `EINTR`, and its syscall return runs the handed-over exec instead.
pub(super) fn claim_exec_drain(
    group: &Arc<crate::process::ThreadGroup>,
    pid: ProcessId,
) -> Result<ExecDrainGuard, SyscallError> {
    loop {
        if group.try_begin_exec_drain() {
            return Ok(ExecDrainGuard(Arc::clone(group)));
        }
        // TSYNC may still be validating sibling state. Refuse this attempt
        // before publishing a snapshot or requesting any sibling exits.
        if group.is_seccomp_installing() {
            return Err(SyscallError::EBUSY);
        }
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        yield_and_halt();
    }
}

/// exec step 2: the trampoline a leader with a pending handoff is sent
/// to from a timer interrupt: `mov eax, 39; syscall; ud2`. Any syscall entry
/// takes the handoff, so the `getpid` never runs; the `ud2` is reached only if
/// the handoff vanished, which no path does without a fatal exit.
pub(super) const EXEC_STUB_CODE: [u8; 9] = [0xB8, 0x27, 0x00, 0x00, 0x00, 0x0F, 0x05, 0x0F, 0x0B];

/// The page just above the main stack. Its page table always exists (the
/// eager stack pages share it), the KPTI user root shares it, and `mmap` and
/// `mremap` never place a user mapping there (`user_mapping_reserved_window`),
/// so a present page there is a stub left by an earlier, abandoned handoff.
pub(super) const EXEC_STUB_VA: u64 = crate::elf_loader::USER_STACK_TOP;

/// Make sure the stub is mapped read-only and executable at `EXEC_STUB_VA` in
/// the current (shared) address space. A newly mapped frame is an ordinary
/// untracked user page: teardown and exec free it, fork copies it like any
/// read-only page. Fails without side effects.
pub(super) fn ensure_exec_stub() -> Result<(), SyscallError> {
    use x86_64::structures::paging::{FrameAllocator, Page, PhysFrame, Size4KiB};

    // The page table exists, so a map that needs a table frame is refused.
    struct NoTableFrames;
    // SAFETY: never hands out a frame.
    unsafe impl FrameAllocator<Size4KiB> for NoTableFrames {
        fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
            None
        }
    }

    let frame = mm::memory::FrameAllocator::new()
        .allocate_frame()
        .ok_or(SyscallError::ENOMEM)?;
    // SAFETY: a fresh frame owned by this function, reached through the
    // direct map.
    unsafe {
        let page = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
        core::ptr::write_bytes(page, 0, 0x1000);
        // lint-repr-c-copy: allow (a byte array of code, no struct padding)
        core::ptr::copy_nonoverlapping(EXEC_STUB_CODE.as_ptr(), page, EXEC_STUB_CODE.len());
    }
    let page: Page<Size4KiB> = Page::containing_address(VirtAddr::new(EXEC_STUB_VA));
    let flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    // SAFETY: PT_LOCK-guarded walk and edit of the current address space; the
    // page is not mapped, and a not-present entry has no TLB entry to flush on
    // other CPUs.
    let mapped = unsafe {
        mm::page_table::with_current_manager(VirtAddr::new(0), |mgr| {
            if mgr.translate_addr(page.start_address()).is_some() {
                return Ok(false);
            }
            // Stack ASLR: the eager stack lies within the top 2 MiB PT
            // ([0x7FFF_FFE0_0000, 0x8000_0000_0000)) sharing `EXEC_STUB_VA`, even
            // when `EXEC_STUB_VA - 0x1000` itself is left unmapped by stack ASLR.
            // `NoTableFrames` guarantees this succeeds iff that leaf PT exists.
            mgr.map_page(page, frame, flags, &mut NoTableFrames)
                .map(|()| true)
                .map_err(|_| SyscallError::EBUSY)
        })
    };
    if mapped != Ok(true) {
        mm::memory::FrameAllocator::new().deallocate_frame(frame);
    }
    mapped.map(|_| ())
}

/// RAII lease tying a host-wide `mm::TransientPeakGuard` to its owning
/// `Process`'s `exec_peak_held` flag so cgroup `cpu.max` throttling and
/// `cgroup.freeze` cannot park the holder mid-exec and starve unrelated
/// `execve` callers across the host.
pub(super) struct ExecPeakLease {
    guard: Option<mm::TransientPeakGuard>,
    owner: crate::process::ProcessArc,
}

impl ExecPeakLease {
    fn new(owner: crate::process::ProcessArc, guard: mm::TransientPeakGuard) -> Self {
        owner
            .lock()
            .exec_peak_held
            .store(true, core::sync::atomic::Ordering::Release);
        Self {
            guard: Some(guard),
            owner,
        }
    }

    fn as_guard_mut(&mut self) -> &mut mm::TransientPeakGuard {
        self.guard.as_mut().expect("ExecPeakLease guard live")
    }

    fn ensure_at_least(&mut self, bytes: usize) -> Result<(), mm::HeapAdmissionError> {
        self.as_guard_mut().ensure_at_least(bytes)
    }

    fn into_raw(mut self) -> mm::TransientPeakGuard {
        let guard = self.guard.take().expect("ExecPeakLease guard live");
        self.owner
            .lock()
            .exec_peak_held
            .store(false, core::sync::atomic::Ordering::Release);
        guard
    }
}

impl Drop for ExecPeakLease {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            drop(guard);
            self.owner
                .lock()
                .exec_peak_held
                .store(false, core::sync::atomic::Ordering::Release);
        }
    }
}

/// RAII guard to rollback a newly created exec address space on error.
///
/// After switching CR3, any error must restore the old address space and free
/// the new one (including KPTI user PML4 frames and any cgroup charge recorded
/// by `load_elf`), while clearing `exec_loading_space` before restoring CR3.
struct ExecSpaceGuard {
    /// Process handle for clearing `exec_loading_space` / `exec_pending_bytes`
    /// and re-reading `cgroup_id` on rollback (migration may have moved the
    /// charge to a different cgroup).
    process: crate::process::ProcessArc,
    old_space: usize,
    old_user_space: usize,
    new_space: usize,
    new_user_space: usize,
    /// Cgroup to uncharge on rollback (may be overridden by re-read in Drop
    /// if migration occurred).
    cgroup_id: cgroup::CgroupId,
    /// Total bytes charged by load_elf() (segments + stack).
    charged_bytes: u64,
    /// N4: True when `exec_pending_bytes` is tracked in `process.mm` (false
    /// when detaching a `CLONE_VFORK | CLONE_VM` child from its parent's mm).
    pending_in_mm: bool,
    committed: bool,
}

impl ExecSpaceGuard {
    fn new(
        process: crate::process::ProcessArc,
        old_space: usize,
        old_user_space: usize,
        new_space: usize,
        pending_in_mm: bool,
    ) -> Self {
        Self {
            process,
            old_space,
            old_user_space,
            new_space,
            new_user_space: 0,
            cgroup_id: 0,
            charged_bytes: 0,
            pending_in_mm,
            committed: false,
        }
    }

    /// Track KPTI user PML4 for rollback cleanup.
    fn set_new_user_space(&mut self, user_space: usize) {
        self.new_user_space = user_space;
    }

    /// Record cgroup charges made by load_elf() so that
    /// drop() can uncharge them if exec fails after load_elf() succeeds.
    fn set_cgroup_charge(&mut self, cgroup_id: cgroup::CgroupId, charged_bytes: u64) {
        self.cgroup_id = cgroup_id;
        self.charged_bytes = charged_bytes;
    }

    /// Mark the exec as successful, preventing rollback on drop.
    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ExecSpaceGuard {
    fn drop(&mut self) {
        if !self.committed {
            // Clear exec_loading_space BEFORE restoring the old CR3 so any
            // subsequent reschedule resumes on `self.old_space`.
            let mb_hint = {
                let proc = self.process.lock();
                proc.clear_exec_loading_space();
                if self.charged_bytes > 0 {
                    if self.pending_in_mm {
                        proc.mm.lock().exec_pending_bytes = 0;
                    }
                    self.cgroup_id = proc.cgroup_id;
                }
                proc.membarrier_global_registered_hint()
            };

            // Rollback: restore old address space (including per-CPU
            // GLOBAL_EXPEDITED membarrier targeting) and free new one when an
            // actual hardware root was allocated (`new_space != 0`).
            if self.new_space != 0 {
                crate::process::activate_memory_space_with_membarrier(
                    self.old_space,
                    Some(self.old_user_space),
                    false,
                    Some(mb_hint),
                );
                if self.new_user_space != 0 {
                    crate::fork::free_kpti_user_pml4(self.new_user_space);
                }
                crate::process::free_address_space(self.new_space);
            }
            if self.charged_bytes > 0 {
                cgroup::uncharge_memory(self.cgroup_id, self.charged_bytes);
            }
        }
    }
}

/// How `exec_from_bytes` was entered.
pub(super) enum ExecEntry {
    /// `execve`/`spawn_image` by the calling task, with the front-end's staging
    /// admission (held until the exec returns, or handed to the leader).
    Caller(ExecPeakLease),
    /// The group leader running an exec a non-leader handed it.
    Handoff {
        interp_data: Option<crate::elf_loader::ExecImage>,
        former_tid: ProcessId,
        former_tid_in_tracer_ns: Option<ProcessId>,
    },
}

/// exec step 2, the exec'ing non-leader T (design: "Non-leader exec
/// design"). Claims the drain, maps the trampoline, hands the image, its
/// staging admission and T's own state to the leader, ends the other members
/// and waits until the leader has taken the handoff. Past the point of no
/// return it posts its own exit and returns `EINTR`, so the syscall return
/// path ends it after every caller has unwound; `EBUSY` if the leader died
/// before taking the handoff.
#[allow(clippy::too_many_arguments)]
pub(super) fn begin_exec_handoff(
    process: &crate::process::ProcessArc,
    pid: ProcessId,
    elf_data: crate::elf_loader::ExecImage,
    interp_data: Option<crate::elf_loader::ExecImage>,
    argv_vec: Vec<Vec<u8>>,
    envp_vec: Vec<Vec<u8>>,
    execfn: Vec<u8>,
    exe_path: Option<crate::process::PreparedExePath>,
    pending_scripts: Vec<crate::process::PendingAppraisedScript>,
    peak: ExecPeakLease,
) -> SyscallResult {
    use crate::process::{
        address_space_foreign_sharers, discard_exec_handoff, poll_exec_handoff,
        publish_exec_handoff, ExecHandoff, HandoffPoll, HandoffRefusal, HandoffThreadState,
    };
    use crate::signal::{signal_exit_code, Signal};

    let (tgid, memory_space, group) = {
        let proc = process.lock();
        (proc.tgid, proc.memory_space, Arc::clone(&proc.thread_group))
    };
    wait_for_posted_group_exit(&group, pid)?;
    let claim = claim_exec_drain(&group, pid)?;
    // Authoritative NPROC eligibility check + accounting freeze BEFORE
    // snapshotting `HandoffThreadState` or publishing the irreversible handoff
    // to the leader. On EAGAIN, dropping `claim` releases `exec_drain` cleanly.
    crate::process::check_and_freeze_exec_nproc(process, &group)?;
    if address_space_foreign_sharers(memory_space, &group) > 0 {
        return Err(SyscallError::EBUSY);
    }
    // A zombie or exiting leader cannot take the exec (a deviation: Linux
    // would take over its PID). The publish re-checks under the lock.
    let leader = get_process(tgid).ok_or(SyscallError::EBUSY)?;
    let (leader_files, leader_fs) = {
        let leader = leader.lock();
        if !Arc::ptr_eq(&leader.thread_group, &group)
            || !leader.group_live
            || matches!(
                leader.state,
                ProcessState::Zombie | ProcessState::Terminated
            )
        {
            return Err(SyscallError::EBUSY);
        }
        (Arc::clone(&leader.files), Arc::clone(&leader.fs))
    };
    // Mapped before the point of no return; a stub left in place by a failed
    // attempt is harmless (only this code maps that page) and is reused.
    ensure_exec_stub()?;
    let thread = {
        let mut proc = process.lock();
        // G7 (review D3): group signals this task claimed but has not
        // delivered stay with the group (the leader takes them after the
        // exec); only its own thread-directed signals travel in the handoff,
        // so its exit cannot return them a second time.
        let _ = proc.return_claimed_signals(u64::MAX);
        let seccomp_state = proc
            .seccomp_state
            .try_clone()
            .map_err(|_| SyscallError::ENOMEM)?;
        let files = (!Arc::ptr_eq(&proc.files, &leader_files)).then(|| {
            // The handoff's own owner count (see HandoffThreadState::files).
            proc.files.lock().add_owner();
            Arc::clone(&proc.files)
        });
        // Capture and move the exec'ing non-leader's ptrace relationship into
        // the handoff so the leader reports `PTRACE_EVENT_EXEC` to the same
        // tracer and this thread's silent teardown does not detach or double-count.
        let ptrace_transfer = if let Some(tpid) = proc.tracer_pid {
            let transfer = crate::process::PtraceExecTransfer {
                tracee_generation: proc.generation,
                tracer_pid: tpid,
                tracer_generation: proc.tracer_generation,
                privileged_attach: proc.ptrace_privileged_attach,
                seized: proc.ptrace_seized,
                options: proc.ptrace_options,
                syscall_stop: proc.ptrace_syscall_stop,
                request_stop_sig: proc.ptrace_request_stop_sig,
                stop_event_code: proc.ptrace_stop_event_code,
                interrupt_pending: proc.ptrace_interrupt_pending,
                siginfo: proc.ptrace_siginfo,
                siginfo_valid: proc.ptrace_siginfo_valid,
                siginfo_uid_pending: proc.ptrace_siginfo_uid_pending,
            };
            proc.tracer_pid = None;
            proc.tracer_generation = 0;
            proc.ptrace_privileged_attach = false;
            proc.ptrace_seized = false;
            proc.ptrace_options = 0;
            proc.ptrace_syscall_stop = false;
            proc.ptrace_single_step = false;
            proc.ptrace_forced_tf = false;
            proc.ptrace_request_stop_sig = 0;
            proc.ptrace_stop_event_code = 0;
            proc.ptrace_stop_pending = false;
            proc.ptrace_stop_sig = 0;
            proc.ptrace_in_group_stop = false;
            proc.ptrace_in_signal_stop = false;
            proc.ptrace_listening = false;
            proc.ptrace_interrupt_pending = false;
            proc.ptrace_group_stop_sig = 0;
            proc.ptrace_siginfo_valid = false;
            proc.ptrace_siginfo_uid_pending = false;
            proc.ptrace_event_flags = 0;
            Some(transfer)
        } else {
            None
        };
        HandoffThreadState {
            blocked: proc.blocked,
            pending: 0,
            rt_sigqueue: crate::signal::RtSigQueue::new(),
            rlimits: proc.effective_rlimits(),
            nproc_observed_epoch: proc.nproc_observed_epoch(),
            nproc_exceeded: proc.nproc_exceeded(),
            allowed_cpus: proc.allowed_cpus,
            seccomp_state,
            seccomp_generation: proc.seccomp_generation,
            pledge_state: proc.pledge_state.clone(),
            landlock_domain: proc.landlock_domain.clone(),
            lsm_attrs: proc.lsm_attrs.clone(),
            spec_ctrl_flags: proc
                .spec_ctrl_flags
                .load(core::sync::atomic::Ordering::Acquire),
            pid_ns_for_children: proc.pid_ns_for_children.clone(),
            files,
            fs: (!Arc::ptr_eq(&proc.fs, &leader_fs)).then(|| Arc::clone(&proc.fs)),
            exec_former_tid: pid,
            exec_former_tid_in_tracer_ns: None,
            ptrace_transfer,
        }
    };
    drop(leader_files);
    drop(leader_fs);
    // Translate our TID into the surviving tracer's PID namespace while we are
    // still live (before `begin_exec_handoff` exits and detaches our PID mapping).
    let mut thread = thread;
    let effective_tracer = thread
        .ptrace_transfer
        .map(|tr| (tr.tracer_pid, tr.tracer_generation))
        .or_else(|| {
            get_process(tgid).and_then(|larc| {
                let l = larc.lock();
                l.tracer_pid.map(|tpid| (tpid, l.tracer_generation))
            })
        });
    if let Some((tpid, tgen)) = effective_tracer {
        thread.exec_former_tid_in_tracer_ns = get_process(tpid).and_then(|tarc| {
            let t = tarc.lock();
            if t.generation != tgen {
                return None;
            }
            let ns = crate::pid_namespace::owning_namespace(&t.pid_ns_chain)?;
            crate::pid_namespace::pid_in_namespace(&ns, pid)
        });
    }
    let owned_files = thread.files.clone();
    let rollback_transfer = thread.ptrace_transfer;
    let raw_peak = peak.into_raw();
    let mut handoff = match ExecHandoff::try_new(
        elf_data,
        interp_data,
        argv_vec,
        envp_vec,
        execfn,
        exe_path,
        pending_scripts,
        thread,
        Some(raw_peak),
        EXEC_STUB_VA,
    ) {
        Ok(handoff) => handoff,
        Err(_) => {
            // The owner count taken above goes back with the table handle.
            if let Some(files) = owned_files {
                crate::process::give_back_files_owner(process, &files);
            }
            if let Some(transfer) = rollback_transfer {
                crate::process::restore_or_release_ptrace_transfer(pid, transfer);
            }
            return Err(SyscallError::ENOMEM);
        }
    };
    drop(owned_files);

    // Move T's thread-private pending RT signals (and their `RLIMIT_SIGPENDING`
    // charges) into the handoff only after `ExecHandoff::try_new` succeeds so
    // an allocation failure never drops pending signals. Any group-claimed
    // signals return to the shared group queue first.
    {
        let mut proc = process.lock();
        let _ = proc.return_claimed_signals(u64::MAX);
        handoff.thread.pending = proc.pending_signals.bits();
        handoff.thread.rt_sigqueue = core::mem::take(&mut proc.rt_sigqueue);
        proc.pending_signals.clear_all();
    }

    // Point of no return: the leader holds the handoff and every other member
    // has a posted fatal exit.
    let leader = match publish_exec_handoff(
        pid,
        tgid,
        &group,
        handoff,
        signal_exit_code(Signal::SIGKILL),
    ) {
        Ok(leader) => leader,
        Err((handoff, refusal)) => {
            discard_exec_handoff(process, handoff);
            drop(claim);
            if refusal == HandoffRefusal::GroupExiting {
                wait_for_posted_group_exit(&group, pid)?;
            }
            return Err(SyscallError::EBUSY);
        }
    };
    // Wait until the leader has taken the handoff, or this task is killed.
    loop {
        match poll_exec_handoff(&leader) {
            HandoffPoll::Taken => break,
            HandoffPoll::Abandoned(handoff) => {
                // The leader exited first. The other members stay ended.
                if let Some(handoff) = handoff {
                    discard_exec_handoff(process, handoff);
                }
                drop(claim);
                return Err(SyscallError::EBUSY);
            }
            HandoffPoll::Pending => {}
        }
        if wait_should_abort(pid) {
            break;
        }
        yield_and_halt();
    }
    // The leader's exec owns the claim now; its guard releases it.
    claim.hand_over();
    // Exit through the syscall return safe point rather than from here, so the
    // callers' frames unwind first (this task's PCB handle and anything else a
    // front-end holds). A fatal exit posted meanwhile keeps its own code.
    let _ = crate::process::request_process_exit_if_unposted(process, 0);
    Err(SyscallError::EINTR)
}

/// exec step 2, the leader: run the exec a non-leader handed over, on
/// this syscall's frame (bound at entry), under the exec'ing thread's staging
/// admission. It is audited as an `execve`. A failure after the point of no
/// return ends the group: a posted fatal exit wins with its own code,
/// otherwise `SIGSEGV`, as Linux `force_fatal_sig` does past `de_thread`.
pub(super) fn run_exec_handoff() -> SyscallResult {
    use crate::signal::{signal_exit_code, Signal};

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    // Only this task takes its handoff, and the publisher reclaims it only
    // from a dead leader, so the gate's report still holds. Stay defensive:
    // without it the skipped call simply reports EINTR.
    let Some(taken) = crate::process::take_exec_handoff(&process) else {
        return Err(SyscallError::EINTR);
    };
    let invoking_subject = get_audit_subject();
    let peak = taken
        .peak
        .map(|guard| ExecPeakLease::new(Arc::clone(&process), guard));
    let result = exec_from_bytes(
        process,
        taken.elf_data,
        taken.argv,
        taken.envp,
        taken.execfn,
        taken.exe_path,
        taken.pending_scripts,
        ExecEntry::Handoff {
            interp_data: taken.interp_data,
            former_tid: taken.exec_former_tid,
            former_tid_in_tracer_ns: taken.exec_former_tid_in_tracer_ns,
        },
    );
    drop(peak);
    let (outcome, errno) = match &result {
        Ok(_) => (AuditOutcome::Success, 0),
        Err(e) => (AuditOutcome::Error, e.as_i64() as i32),
    };
    let _ = audit::emit(
        AuditKind::Syscall,
        outcome,
        invoking_subject,
        AuditObject::None,
        &[59, 0, 0, 0, 0, 0, 0],
        errno,
        crate::time::get_ticks(),
    );
    if let Some(exit_code) = crate::process::take_pending_process_exit(pid) {
        crate::process::terminate_pending_exit_and_halt(pid, exit_code);
    }
    if result.is_err() {
        crate::process::terminate_group_with_signal_and_halt(pid, Signal::SIGSEGV.as_u8());
    }
    result
}

/// One step of a killable kernel-side wait: yield, then halt until the next
/// interrupt (the `nanosleep` pattern).
pub(super) fn yield_and_halt() {
    yield_with_deferred_work();
    if cfg!(target_os = "none") && x86_64::instructions::interrupts::are_enabled() {
        crate::process::halt_in_place_parked_process_ctx(|| {
            x86_64::instructions::hlt();
        });
    } else {
        core::hint::spin_loop();
    }
}

/// sys_exec - 执行新程序
///
/// 将当前进程的地址空间替换为新的 ELF 可执行映像
///
/// # Arguments
///
/// * `image` - 指向用户态 ELF 映像的指针
/// * `image_len` - ELF 映像长度（字节数）
/// * `argv` - 命令行参数数组（NULL 结尾）
/// * `envp` - 环境变量数组（NULL 结尾）
///
/// # Safety
///
/// 用户指针在切换 CR3 前必须先复制到内核堆，否则地址失效
/// exec_from_bytes — the shared address-space-replacement core for `execve`(59)
/// and `sys_spawn_image`(517) (M0-4 exec disambiguation).
///
/// Receives the FINAL ELF image bytes + kernel-owned argv/envp + the AT_EXECFN
/// bytes; the two front-ends differ only in how they obtain those (a VFS path
/// read + shebang resolution for execve; a raw user-image copy for spawn_image).
/// The front-half user-pointer copy is therefore NOT performed here.
///
/// CONTRACT (current-task-only): this REPLACES THE CURRENT TASK's address space —
/// it switches the running CPU's CR3 (`activate_memory_space`) and reads the
/// current LSM context (`lsm_current_process_ctx`). `process` MUST be the `Arc`
/// of the running task; a non-current process would corrupt the live CR3.
///
/// The two front-ends differ in OBJECT-NESS — execve(59) has a FILE (so the
/// file-object DAC/MAC live in `read_file_for_exec`, manager.rs), spawn_image(517) has NONE
/// (anonymous caller-owned bytes). The `hook_task_exec(bin_hash)` call below is the SINGLE
/// shared content-keyed exec-deny seam covering BOTH paths. A future W^X-anonymous-exec /
/// no-anon-exec LSM policy MUST key off that existing content hook (it already receives the
/// anon bytes' hash) — never fabricate a file-object check on the spawn_image path, and
/// never add a divergent second exec-deny seam. If a dedicated discriminator is ever
/// required, the correct shape is an EXPLICIT default-ALLOW anon-exec policy seam, NOT a
/// fail-open VFS file-gate.
/// Stream the complete executable image through SHA-256 and appraise it against
/// the IMA/EVM reference registry keyed by its canonical VFS path identity.
/// Zero-overhead no-op when `ImaMode::Disabled`; fails closed on I/O error or
/// missing/mismatched digest in `ImaMode::Enforce`.
fn appraise_exec_image_ima(
    image: &crate::elf_loader::ExecImage,
    canonical_path: &str,
) -> Result<(), SyscallError> {
    if lsm::ima_mode() == lsm::ImaMode::Disabled {
        return Ok(());
    }
    let pid = crate::process::current_pid();
    let full_digest = image.ima_sha256_with_yield(|| {
        crate::scheduler_hook::cond_resched();
        if pid.is_some_and(crate::signal::has_pending_sigkill) {
            return Err(SyscallError::EINTR);
        }
        Ok(())
    })?;
    let ima_id = lsm::hash_ima_path(canonical_path);
    if lsm::ima_measure_and_appraise_digest(ima_id, full_digest, None).is_err() {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

/// Rollback guard for sealed anonymous memfds holding IMA-appraised script or
/// `binfmt_misc` images passed to interpreters via `/dev/fd/<N>`.
///
/// Any pre-commit failure closes the temporary descriptors automatically so
/// failed `execve`/`execveat` calls never leak file descriptors.
struct AppraisedScriptFdGuard {
    process: crate::process::ProcessArc,
    fds: Vec<i32>,
    committed: bool,
}

impl AppraisedScriptFdGuard {
    fn new(process: crate::process::ProcessArc) -> Self {
        Self {
            process,
            fds: Vec::new(),
            committed: false,
        }
    }

    fn record(&mut self, fd: i32) -> Result<(), SyscallError> {
        self.fds.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        self.fds.push(fd);
        Ok(())
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for AppraisedScriptFdGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for &fd in &self.fds {
            if let Some(&close_cb) = super::helpers::FD_CLOSE_CALLBACK.get() {
                let _ = close_cb(fd, Some(&self.process));
            } else {
                let removed = self.process.lock().remove_fd(fd);
                drop(removed);
            }
        }
    }
}

/// Prepare a private, pre-populated, permanently write-sealed read-only anonymous
/// memfd holding the exact IMA-appraised `image` bytes without touching any FD
/// table yet. Returns a fixed-width placeholder argv token that `exec_from_bytes`
/// replaces with `/dev/fd/<N>` once sibling access to the FD table has ended.
fn stage_appraised_script_memfd(
    process: &crate::process::ProcessArc,
    image: &crate::elf_loader::ExecImage,
    pending_scripts: &mut Vec<crate::process::PendingAppraisedScript>,
) -> Result<Vec<u8>, SyscallError> {
    let vfs_cb = super::helpers::get_vfs_extended_callbacks()?;
    let credentials = process.lock().shared_credentials();
    let credential_authorization = credentials.begin_authorization();
    let prepared = (vfs_cb.create_sealed_script_memfd)(image, &credential_authorization)?;
    drop(credential_authorization);

    let idx = pending_scripts.len();
    let mut placeholder_str = alloc::string::String::new();
    placeholder_str
        .try_reserve(24)
        .map_err(|_| SyscallError::ENOMEM)?;
    // 20-byte placeholder guarantees `required_initial_stack_bytes` >= any `/dev/fd/<i32>`.
    // Only the exact synthetic argv slot tracked by `argv_index` is rewritten in
    // `exec_from_bytes`; caller-supplied literal arguments survive verbatim.
    let _ = core::fmt::write(
        &mut placeholder_str,
        format_args!("/dev/fd/__ima_{:04}__", idx),
    );
    let ret_arg = placeholder_str.into_bytes();
    pending_scripts
        .try_reserve(1)
        .map_err(|_| SyscallError::ENOMEM)?;
    pending_scripts.push(crate::process::PendingAppraisedScript {
        argv_index: None,
        prepared,
    });
    Ok(ret_arg)
}

/// Update tracked synthetic argv slot indices across one shebang or `binfmt_misc`
/// interpreter expansion (`reconstruct_argv_with_preserve`).
fn update_pending_script_indices(
    pending: &mut [crate::process::PendingAppraisedScript],
    staged_new: bool,
    has_optarg: bool,
    preserve_argv0: bool,
) {
    let new_script_slot = if has_optarg { 2 } else { 1 };
    let skip_count = if preserve_argv0 { 0 } else { 1 };
    let prev_len = if staged_new {
        pending.len().saturating_sub(1)
    } else {
        pending.len()
    };
    for item in &mut pending[..prev_len] {
        item.argv_index = item.argv_index.and_then(|old| {
            (old >= skip_count).then_some(new_script_slot + 1 + (old - skip_count))
        });
    }
    if staged_new {
        if let Some(last) = pending.last_mut() {
            last.argv_index = Some(new_script_slot);
        }
    }
}

/// Appraise a script or `binfmt_misc` image with IMA and, when IMA is active,
/// stage a private sealed memfd so `exec_from_bytes` publishes it strictly after
/// sibling access to the descriptor table has ended. Returns `(arg_bytes, staged_new)`.
fn appraise_and_bind_script_arg(
    image: &crate::elf_loader::ExecImage,
    ima_path: &str,
    default_script_arg: Vec<u8>,
    stage_ctx: Option<(
        &crate::process::ProcessArc,
        &mut Vec<crate::process::PendingAppraisedScript>,
    )>,
) -> Result<(Vec<u8>, bool), SyscallError> {
    appraise_exec_image_ima(image, ima_path)?;
    let mode = lsm::ima_mode();
    if mode == lsm::ImaMode::Disabled {
        return Ok((default_script_arg, false));
    }
    if image.setid().non_readable {
        // Never stage a user-readable `/dev/fd/<memfd>` copy of a non-readable
        // (`0711`) script under IMA, which would expose its contents to an
        // unprivileged interpreter. Fail closed with `EACCES` in Enforce mode.
        return if mode == lsm::ImaMode::Enforce {
            Err(SyscallError::EACCES)
        } else {
            Ok((default_script_arg, false))
        };
    }
    if let Some((process, pending_scripts)) = stage_ctx {
        let arg = stage_appraised_script_memfd(process, image, pending_scripts)?;
        Ok((arg, true))
    } else if mode == lsm::ImaMode::Enforce {
        Err(SyscallError::EACCES)
    } else {
        Ok((default_script_arg, false))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exec_from_bytes(
    process: crate::process::ProcessArc,
    elf_data: crate::elf_loader::ExecImage,
    mut argv_vec: Vec<Vec<u8>>,
    envp_vec: Vec<Vec<u8>>,
    execfn: Vec<u8>,
    prepared_exe_path: Option<crate::process::PreparedExePath>,
    pending_scripts: Vec<crate::process::PendingAppraisedScript>,
    entry: ExecEntry,
) -> SyscallResult {
    use crate::elf_loader::load_elf_image_with_interp_and_stack_bytes;
    use crate::fork::create_fresh_address_space;
    use crate::process::{address_space_share_count, current_pid, thread_group_size, ProcessState};

    // (Codex Fix A): enforce the current-task-only contract. The body below
    // switches the running CPU's CR3 and uses lsm_current_process_ctx(); a caller
    // passing a non-running process would corrupt the live address space.
    // A taken handoff transfers the claim before any fallible preflight.
    // Every early return must reopen the group to seccomp installation.
    let via_handoff = matches!(entry, ExecEntry::Handoff { .. });
    let (process_pid, handoff_guard) = {
        let proc = process.lock();
        (
            proc.pid,
            via_handoff.then(|| ExecDrainGuard(Arc::clone(&proc.thread_group))),
        )
    };
    let is_current = current_pid() == Some(process_pid);
    debug_assert!(is_current, "exec_from_bytes must run on the current task");
    if !is_current {
        // This core switches the live CR3 and therefore cannot
        // safely operate on an arbitrary PCB supplied by a future caller.
        return Err(SyscallError::ESRCH);
    }

    // The live return frame is on this task's kernel stack, which survives exec
    // and migration. Reject missing ownership before replacing any user state.
    if with_current_syscall_frame_mut(process_pid, |_, _| ()).is_none() {
        return Err(SyscallError::EINVAL);
    }

    // Enforce Linux `PF_NPROC_EXCEEDED`: for direct callers (not a non-leader
    // handoff already validated & frozen before point of no return), reject
    // early with `EAGAIN` before LSM checks, ELF validation, or sibling drain.
    if !via_handoff {
        crate::process::check_execve_nproc_exceeded(&process)?;
    }

    // LSM hook uses SHA-256 of ELF content instead of argv[0]
    //
    // SECURITY: Previously used argv[0] (user-controlled) for policy checks,
    // allowing attackers to bypass MAC by setting argv[0] to an allowed program.
    // Now we hash the actual binary content to ensure policy is checked against
    // what will actually be executed.
    //
    // leader exec: this and the two checks below run before the thread
    // group drain, so an LSM denial, a name allocation failure or a header
    // pre-flight failure ends no sibling. Segment checks (range, filesz/memsz,
    // stack overlap) run in load_elf, after the drain.
    let bin_hash = elf_data.cached_prefix_hash().unwrap_or_else(|| {
        audit::hash_binary_prefix(elf_data.prefix_slice(EXEC_HASH_WINDOW), EXEC_HASH_WINDOW)
    });

    // exec step 2 (review F4): a handed-over exec was already checked
    // by the exec'ing thread for this image and the group's shared
    // credentials; the hook runs once per exec, as on Linux.
    if !via_handoff {
        // A missing subject fails closed, never skips.
        let exec_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        // Run IMA/EVM measurement & appraisal BEFORE `hook_task_exec` so
        // `ImaPolicy::task_exec` observes the synchronous appraisal result
        // under the same canonical path-hash domain (zero-overhead when Disabled).
        let ima_path = prepared_exe_path
            .as_ref()
            .map(|p| p.as_str())
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| core::str::from_utf8(&execfn).unwrap_or(""));
        appraise_exec_image_ima(&elf_data, ima_path)?;
        let exec_hash = if lsm::ima_mode() != lsm::ImaMode::Disabled {
            lsm::hash_ima_path(ima_path)
        } else {
            bin_hash
        };
        if let Err(err) = lsm::hook_task_exec(&exec_ctx, exec_hash) {
            return Err(lsm_error_to_syscall(err));
        }
    }

    // (gap g1, Codex Fix): build the comm-style process name HERE — BEFORE
    // the point of no return — so its fallible allocation can fail cleanly
    // (ENOMEM) rather than panic in the post-CR3 "no fallible ops" commit window.
    // It is moved (no allocation) into proc.name during the commit.
    let comm_name = crate::process::PreparedProcessName::try_new(exec_comm_name(&execfn))
        .map_err(|_| SyscallError::ENOMEM)?;

    // The loader's pure header and program-header pre-flight (load_elf_image repeats it).
    crate::elf_loader::validate_exec_image(&elf_data).map_err(|_| SyscallError::ENOEXEC)?;

    // N4: Enforce the combined `MAX_ARG_TOTAL` (256 KiB) budget across final
    // `argv` + `envp` (including NUL terminators) after any shebang expansion,
    // and compute the minimum eager initial stack size before PONR.
    check_combined_arg_env_budget(&argv_vec, &envp_vec)?;
    let min_initial_stack_bytes =
        crate::user_stack::required_initial_stack_bytes(&argv_vec, &envp_vec, &execfn)?;

    // Resolve optional `PT_INTERP` dynamic linker BEFORE draining threads
    // or mutating the address space so missing/unreadable/invalid interpreters
    // return ENOENT/EACCES/ENOEXEC with the caller's image intact.
    // On handoff, reuse the exact pre-measured interpreter image carried from
    // the exec'ing thread so the leader cannot load different bytes (zero TOCTOU).
    let (interp_data, entry_rest) = match entry {
        ExecEntry::Handoff {
            interp_data: carried_interp,
            former_tid,
            former_tid_in_tracer_ns,
        } => (
            carried_interp,
            ExecEntry::Handoff {
                interp_data: None,
                former_tid,
                former_tid_in_tracer_ns,
            },
        ),
        caller_entry => {
            let resolved_interp = match crate::elf_loader::parse_elf_interp(&elf_data) {
                Ok(None) => None,
                Ok(Some(interp_path)) => {
                    let ExecReadResult {
                        image: interp_img,
                        canonical_path: interp_canonical,
                        ..
                    } = exec_read_file(&interp_path)?;
                    let interp_hash = interp_img.cached_prefix_hash().unwrap_or_else(|| {
                        audit::hash_binary_prefix(
                            interp_img.prefix_slice(EXEC_HASH_WINDOW),
                            EXEC_HASH_WINDOW,
                        )
                    });
                    let exec_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
                    let interp_ima_path = interp_canonical
                        .as_deref()
                        .filter(|p| !p.is_empty())
                        .unwrap_or(interp_path.as_str());
                    appraise_exec_image_ima(&interp_img, interp_ima_path)?;
                    let interp_exec_hash = if lsm::ima_mode() != lsm::ImaMode::Disabled {
                        lsm::hash_ima_path(interp_ima_path)
                    } else {
                        interp_hash
                    };
                    if let Err(err) = lsm::hook_task_exec(&exec_ctx, interp_exec_hash) {
                        return Err(lsm_error_to_syscall(err));
                    }
                    crate::elf_loader::validate_exec_image(&interp_img)
                        .map_err(|_| SyscallError::ENOEXEC)?;
                    // Reject nested PT_INTERP inside the interpreter itself (Linux fs/binfmt_elf.c).
                    match crate::elf_loader::parse_elf_interp(&interp_img) {
                        Ok(None) => {}
                        Ok(Some(_)) | Err(_) => return Err(SyscallError::ENOEXEC),
                    }
                    Some(interp_img)
                }
                Err(_) => return Err(SyscallError::ENOEXEC),
            };
            (resolved_interp, caller_entry)
        }
    };

    // exec step 2: a non-leader hands the exec to its group leader, which
    // runs it under the group's PID (`ExecEntry::Handoff`).
    let (_peak, handoff_former_tid) = match entry_rest {
        ExecEntry::Caller(peak) if process.lock().tgid != process_pid => {
            drop(comm_name);
            return begin_exec_handoff(
                &process,
                process_pid,
                elf_data,
                interp_data,
                argv_vec,
                envp_vec,
                execfn,
                prepared_exe_path,
                pending_scripts,
                peak,
            );
        }
        ExecEntry::Caller(peak) => (Some(peak), None),
        ExecEntry::Handoff {
            former_tid,
            former_tid_in_tracer_ns,
            ..
        } => (None, Some((former_tid, former_tid_in_tracer_ns))),
    };

    // (exec step 1): a group leader ends every other member first,
    // as Linux de_thread does. The guard keeps the group closed to new threads
    // (and keeps NPROC accounting frozen) until this function returns.
    let (_exec_drain, _exec_nproc_freeze) =
        drain_thread_group_for_exec(&process, process_pid, handoff_guard)?;

    // Refuse exec while other threads share this address space.
    // Calling exec in a multithreaded process would free the page tables while
    // sibling threads are still executing, causing UAF/memory corruption.
    // The drain above already ended a leader's siblings; these gates refuse a
    // non-drained share (a non-leader's group or a racing CLONE_VM child).
    let (
        tgid,
        current_memory_space,
        files_owners,
        vfork_parent_opt,
        is_shared_mm,
        tracer_pid_opt,
        tracer_gen,
    ) = {
        let proc = process.lock();
        let files_owners = proc.files.lock().owners();
        (
            proc.tgid,
            proc.memory_space,
            files_owners,
            proc.vfork_parent,
            Arc::strong_count(&proc.mm) > 1,
            proc.tracer_pid,
            proc.tracer_generation,
        )
    };
    let exec_event_tid: ProcessId = match handoff_former_tid {
        Some((former_tid, Some(ns_tid))) => ns_tid,
        Some((former_tid, None)) => former_tid,
        None => tracer_pid_opt
            .and_then(|tpid| {
                let tarc = get_process(tpid)?;
                let t = tarc.lock();
                if t.generation != tracer_gen {
                    return None;
                }
                let ns = crate::pid_namespace::owning_namespace(&t.pid_ns_chain)?;
                crate::pid_namespace::pid_in_namespace(&ns, process_pid)
            })
            .unwrap_or(process_pid),
    };
    // Exec drains close-on-exec descriptors from the fd table;
    // a table another task still holds must not change under it. Linux would
    // unshare it; until that copy exists, refuse like the thread case below.
    if files_owners > 1 {
        return Err(SyscallError::EBUSY);
    }
    let thread_count = thread_group_size(tgid);
    if thread_count > 1 {
        kprintln!(
            "exec_from_bytes: refusing exec in multithreaded process (tgid={}, threads={})",
            tgid,
            thread_count
        );
        return Err(SyscallError::EBUSY);
    }

    // Publish any IMA-appraised, permanently write-sealed read-only script memfds
    // ONLY NOW, after `_exec_drain` has ended all siblings and `files_owners == 1`
    // has proven exclusive ownership of this process's FD table. Pin each descriptor
    // in `FilesTable::appraised_script_fds` so `/dev/fd/<fd>` resolves directly to
    // the sealed kernel file object across mount-namespace changes and devfs-less chroots.
    let mut installed_scripts = AppraisedScriptFdGuard::new(process.clone());
    if !pending_scripts.is_empty() {
        for item in pending_scripts {
            let Some(slot_idx) = item.argv_index else {
                continue;
            };
            if slot_idx >= argv_vec.len() {
                return Err(SyscallError::EINVAL);
            }
            let credentials = process.lock().shared_credentials();
            let credential_authorization = credentials.begin_authorization();
            let cred_gen_before = credentials.generation();
            let fd_reservation =
                super::fs::FdPublicationReservation::try_new(process.clone(), false)?;
            let fd_usize = super::fs::publish_prepared_open(
                &process,
                0, // O_RDONLY, non-CLOEXEC
                item.prepared,
                fd_reservation,
                credential_authorization,
                cred_gen_before,
            )?;
            let fd = fd_usize as i32;
            if let Err(e) = installed_scripts.record(fd) {
                if let Some(&close_cb) = super::helpers::FD_CLOSE_CALLBACK.get() {
                    let _ = close_cb(fd, Some(&process));
                } else {
                    let removed = process.lock().remove_fd(fd);
                    drop(removed);
                }
                return Err(e);
            }
            let pin_ok = {
                let proc_guard = process.lock();
                let res = proc_guard.files.lock().set_appraised_script_fd(fd, true);
                res.is_ok()
            };
            if !pin_ok {
                // Fail closed on OOM: `installed_scripts` owns `fd` and closes it on Drop.
                return Err(SyscallError::ENOMEM);
            }
            let mut real_path = alloc::string::String::new();
            real_path
                .try_reserve(24)
                .map_err(|_| SyscallError::ENOMEM)?;
            let _ = core::fmt::write(&mut real_path, format_args!("/dev/fd/{}", fd));
            argv_vec[slot_idx] = real_path.into_bytes();
        }
    }

    // N4: A single-threaded `CLONE_VFORK | CLONE_VM` child (used by glibc
    // `posix_spawn`) legitimately shares `memory_space` and `mm` with its
    // suspended parent. Detach it onto a newly admitted private `MmState`
    // and fresh address space without touching or freeing the parent's VM,
    // then wake the vfork parent once the replacement is committed.
    let detaching_vfork_vm = vfork_parent_opt.is_some() && is_shared_mm;
    let prepared_detached_mm = if detaching_vfork_vm {
        let mm_bytes =
            mm::arc_charge_bytes::<crate::process::MmLock>().map_err(|_| SyscallError::ENOMEM)?;
        let mm_res = mm::try_reserve_heap(mm::HeapClass::CoreProcess, mm_bytes)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut detached_mm = crate::process::MmState::new(security::randomized_mmap_base(
            crate::process::DEFAULT_MMAP_BASE,
        ));
        detached_mm.mdwe_flags =
            crate::process::inherit_mdwe_flags(u64::from(process.lock().mm.lock().mdwe_flags))
                as u8;
        let new_mm = Arc::try_new(crate::process::MmLock::new(detached_mm))
            .map_err(|_| SyscallError::ENOMEM)?;
        Some((new_mm, mm_res))
    } else {
        None
    };

    let share_count = address_space_share_count(current_memory_space);
    if !detaching_vfork_vm && share_count > 1 {
        kprintln!(
            "exec_from_bytes: refusing exec with {} CLONE_VM sibling(s) sharing address space (cr3=0x{:x})",
            share_count - 1,
            current_memory_space
        );
        return Err(SyscallError::EBUSY);
    }

    // `elf_data` / `argv_vec` / `envp_vec` arrive as parameters. The
    // front-half user-pointer validation + copy now lives in the per-syscall
    // front-ends (sys_spawn_image copies a raw user image; sys_execve reads the
    // file via VFS + resolves `#!` shebangs), so the confused-deputy where
    // arg0 could be EITHER a path or an image is gone — arg0's type is fixed per
    // syscall number.

    // KPTI: User PML4 creation is deferred until AFTER load_elf() and stack
    // setup populate user-space page table entries. create_kpti_user_pml4() snapshots
    // PML4[0..255], so it must run after all user mappings (code, data, BSS, stack
    // at PML4[255]) are established. See the "Phase 4: KPTI" block below.

    // 保存旧地址空间以便失败时恢复或成功时释放
    // Capture cgroup_id under process lock once. This single
    // snapshot is used for both load_elf() charging and ExecSpaceGuard
    // rollback, eliminating the TOCTOU where concurrent cgroup migration
    // could cause the guard to uncharge a different cgroup than was charged.
    // A RAII guard that clears `exec_in_progress` on EVERY
    // exit from sys_exec after the snapshot below (success commit OR any rollback).
    // Declared BEFORE `ExecSpaceGuard` so it drops AFTER the guard's rollback
    // uncharge — i.e. migration stays blocked through the entire exec window
    // including the rollback path. Clears under the Process lock (the only mutator).
    struct ExecInProgressGuard {
        process: crate::process::ProcessArc,
    }
    impl Drop for ExecInProgressGuard {
        fn drop(&mut self) {
            self.process.lock().exec_in_progress = false;
        }
    }

    // Arm exec_in_progress FIRST under the Process lock, then re-validate
    // sole ownership. Order matters:
    //   1. Arm under Process lock → concurrent CLONE_VM recheck sees the flag
    //      and EBUSYs (cannot publish child.memory_space against this AS).
    //   2. Drop Process, call address_space_share_count (needs PROCESS_TABLE;
    //      Level-5 ordering forbids holding Process across that scan).
    //   3. If a sibling already published before the arm, share_count > 1 →
    //      EBUSY (guard Drop clears the flag).
    //   4. Re-lock and confirm memory_space is still the counted one.
    //   5. ONLY THEN allocate the new address space (no free-on-EBUSY path).
    // The previous ordering (unlocked share_count → long work → arm) left a
    // window where clone could attach mid-exec and observe a rewritten MmState
    // or a freed CR3.
    let (old_memory_space, old_user_memory_space, exec_cgroup_id) = {
        let mut proc = process.lock();
        let ms = proc.memory_space;
        let ums = proc.user_memory_space;
        let cg = proc.cgroup_id;
        if ms == 0 {
            return Err(SyscallError::ENOMEM);
        }
        // Arm the migration block under the Process lock,
        // BEFORE the lock is dropped for load_elf's lock-dropped charge window.
        // This arm is also the mutual-exclusion edge against concurrent
        // sys_clone(CLONE_VM) attach (clone rechecks exec_in_progress).
        proc.exec_in_progress = true;
        proc.bump_task_slow_event_seq();
        if !detaching_vfork_vm {
            proc.mm.lock().exec_pending_bytes = 0; // Clear any stale value
        }
        (ms, ums, cg)
    };
    // Armed: from here every sys_exec exit clears the flag.
    let _exec_progress_guard = ExecInProgressGuard {
        process: process.clone(),
    };

    // Re-check sole ownership after arming. Any CLONE_VM that published before
    // the arm is visible to the count; any that races after the arm fails its
    // recheck on exec_in_progress.
    if !detaching_vfork_vm && address_space_share_count(old_memory_space) > 1 {
        kprintln!(
            "exec_from_bytes: refusing exec — CLONE_VM sibling appeared before arm (cr3=0x{:x})",
            old_memory_space
        );
        return Err(SyscallError::EBUSY);
    }
    // Defensive: memory_space must not have changed under us (exec is single-
    // threaded per task, but keep the R156-1 style re-verify).
    {
        let proc = process.lock();
        if proc.memory_space != old_memory_space {
            return Err(SyscallError::EAGAIN);
        }
    }

    // 创建新的地址空间 — only after the P1-D arm+recheck so a mid-window
    // EBUSY cannot leak a freshly allocated PML4.
    let (_new_pml4_frame, new_memory_space) =
        create_fresh_address_space().map_err(|_| SyscallError::ENOMEM)?;

    // Create the guard before switching CR3
    let mut space_guard = ExecSpaceGuard::new(
        process.clone(),
        old_memory_space,
        old_user_memory_space,
        new_memory_space,
        !detaching_vfork_vm,
    );

    // Record the in-flight loading root BEFORE switching CR3 so any
    // reschedule during ELF load / tmpfs swap-in resumes on `new_memory_space`
    // rather than the pre-exec `old_memory_space`. Cleared atomically in
    // `commit_exec_memory_space_swap` or in `ExecSpaceGuard::drop` on rollback.
    process.lock().set_exec_loading_space(new_memory_space);

    // 切换到新地址空间 (KPTI user PML4 not yet created — pass 0; private new AS is single_mm)
    crate::process::activate_memory_space_exclusive(new_memory_space, Some(0), true);

    // 加载 ELF 映像
    // Let the guard handle rollback on error
    // Pass exec_cgroup_id captured under lock, not re-read.
    // Capture any S_ISUID / S_ISGID host IDs carried by the leaf ELF
    // before dropping `elf_data` (scripts have already been resolved to the
    // leaf ELF interpreter, so `#!` scripts never carry setuid/setgid bits).
    let exec_setid = elf_data.setid();

    let load_result = load_elf_image_with_interp_and_stack_bytes(
        &elf_data,
        interp_data.as_ref(),
        exec_cgroup_id,
        min_initial_stack_bytes,
    )
    .map_err(|e| {
        klog_ratelimited!(Error, "exec_from_bytes: ELF load failed: {:?}", e);
        match e {
            crate::elf_loader::ElfLoadError::OutOfMemory
            | crate::elf_loader::ElfLoadError::CgroupLimitExceeded => SyscallError::ENOMEM,
            _ => SyscallError::ENOEXEC,
        }
    })?;
    let elf_setid = elf_data.setid();
    let interp_setid = interp_data.as_ref().map(|i| i.setid());
    // load_elf has consumed every byte it needs. Release the image
    // allocations before building argv/envp/auxv staging so the admitted peak is
    // a conservative bound rather than an unnecessarily simultaneous footprint.
    drop(interp_data);
    drop(elf_data);

    // Record cgroup charges from load_elf() in the guard.  If
    // any subsequent step (copy_to_user, KPTI PML4 creation, etc.) fails,
    // ExecSpaceGuard::drop() will uncharge these bytes, preventing permanent
    // inflation of cgroup memory_current on exec rollback.
    // Use the same exec_cgroup_id for guard (not re-read).
    // Also set exec_pending_bytes so compute_cgroup_charged_bytes() includes
    // these in-flight charges during any concurrent migration.
    if !detaching_vfork_vm {
        let proc = process.lock();
        proc.mm.lock().exec_pending_bytes = load_result.charged_bytes;
    }
    space_guard.set_cgroup_charge(exec_cgroup_id, load_result.charged_bytes);

    // =========================================================================
    // M0 #1 (auxv + SysV entry stack): build the System V AMD64 initial user
    // stack — argc/argv/envp + a full auxiliary vector (auxv) — and copy it into
    // the freshly-mapped, already-charged user stack. This replaces the old
    // hand-rolled argv/envp-only layout (which also had the inverted RSP%16==8
    // alignment bug) with the shared `crate::user_stack::build_initial_user_stack`
    // builder, used identically by the boot Ring-3 diagnostic (usermode_test).
    //
    // PRECONDITION: we are on the NEW process CR3 (activate_memory_space above)
    // and hold NO Process / page-table / COW lock here — the builder does
    // copy_to_user (faultable) + security::fill_random (RNG lock); a fault while
    // holding the Process lock would invert the lock order against the page-fault
    // handler. The credential snapshot below takes a SCOPED lock that DROPS before
    // the builder call.
    // =========================================================================

    // Resolve any setuid/setgid transition (honoring `no_new_privs`,
    // shared fs state, ptrace attachment serialized via `exec_in_progress`, and
    // user-namespace ID mapping) and snapshot post-exec credentials for
    // AT_UID/EUID/GID/EGID/SECURE under a scoped lock released before stack build.
    let (stack_creds, pending_exec_creds) = {
        let proc = process.lock();
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let suppress_setid = suppress_exec_setid(
            &proc.fs,
            proc.seccomp_state.no_new_privs,
            proc.tracer_pid.is_some() && !proc.ptrace_privileged_attach,
        );
        let mapped_suid = if suppress_setid {
            None
        } else {
            exec_setid
                .setuid
                .and_then(|host_uid| proc.user_ns.map_uid_to_ns(host_uid))
        };
        let mapped_sgid = if suppress_setid {
            None
        } else {
            exec_setid
                .setgid
                .and_then(|host_gid| proc.user_ns.map_gid_to_ns(host_gid))
        };
        let [uid, euid, _, _] = creds.local_uids(&proc.user_ns);
        let [gid, egid, _, _] = creds.local_gids(&proc.user_ns);
        let (mut sc, transition) = compute_exec_setid_transition(
            uid,
            euid,
            gid,
            egid,
            mapped_suid,
            mapped_sgid,
            suppress_setid,
        );
        // Two distinct inherited IDs can both lack a local representation.
        if uid == u32::MAX || gid == u32::MAX {
            sc.at_secure |=
                creds.host_real_ids(&proc.user_ns) != creds.host_effective_ids(&proc.user_ns);
        }
        let creds_arc = transition.map(|t| (proc.shared_credentials(), proc.user_ns.clone(), t));
        (sc, creds_arc)
    };

    // AT_EXECFN is the caller-supplied `execfn` (the ORIGINAL execve
    // pathname, or argv[0]/"/exec" for a raw-image spawn) — threaded UNCHANGED
    // into the builder, which treats it as an opaque, NUL-free byte sink. The
    // builder contract is unchanged (shared with the boot Ring-3 / musl gate).
    let execfn_ref: &[u8] = &execfn;

    // Build bounded NUL-separated `/proc/<pid>/environ` and `/proc/<pid>/cmdline`
    // snapshots (<= 16 KiB each) before the point of no return so commit under the
    // Process lock is a pure move.
    const MAX_PROC_ENVIRON_BYTES: usize = 16 * 1024;
    let mut prepared_environ = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    {
        let mut total = 0usize;
        for entry in envp_vec.iter() {
            let need = entry.len().saturating_add(1);
            if total.saturating_add(need) > MAX_PROC_ENVIRON_BYTES {
                break;
            }
            total += need;
        }
        if total > 0 && prepared_environ.try_reserve(total).is_ok() {
            let mut written = 0usize;
            for entry in envp_vec.iter() {
                let need = entry.len().saturating_add(1);
                if written.saturating_add(need) > total {
                    break;
                }
                if prepared_environ.try_extend_from_slice(entry).is_err()
                    || prepared_environ.try_push(0).is_err()
                {
                    break;
                }
                written += need;
            }
        }
    }
    const MAX_PROC_CMDLINE_BYTES: usize = 16 * 1024;
    let mut prepared_cmdline = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    {
        let mut total = 0usize;
        for entry in argv_vec.iter() {
            let need = entry.len().saturating_add(1);
            if total.saturating_add(need) > MAX_PROC_CMDLINE_BYTES {
                break;
            }
            total += need;
        }
        if total > 0 && prepared_cmdline.try_reserve(total).is_ok() {
            let mut written = 0usize;
            for entry in argv_vec.iter() {
                let need = entry.len().saturating_add(1);
                if written.saturating_add(need) > total {
                    break;
                }
                if prepared_cmdline.try_extend_from_slice(entry).is_err()
                    || prepared_cmdline.try_push(0).is_err()
                {
                    break;
                }
                written += need;
            }
        }
    }

    let stack_layout = crate::user_stack::build_initial_user_stack(
        &load_result,
        &argv_vec,
        &envp_vec,
        &stack_creds,
        execfn_ref,
    )?;

    // ── Phase 4: KPTI user PML4 creation ──
    //
    // Now that load_elf() and stack setup have populated all user-space page table
    // entries (code/data at PML4[0], stack at PML4[255], etc.), snapshot the kernel
    // PML4's user half into the KPTI user PML4. create_kpti_user_pml4() copies
    // PML4[0..255] by value; entries created after the dual activation reach the
    // user root through `mm::page_table`'s mirror (LEAD-KPTI-PML4-1), and nothing
    // maps between this snapshot and that activation.
    let new_user_memory_space = if security::is_kpti_enabled() {
        let (_user_frame, user_phys) = crate::fork::create_kpti_user_pml4(new_memory_space)
            .map_err(|_| SyscallError::ENOMEM)?;
        user_phys
    } else {
        0
    };
    // Register user PML4 with guard so rollback frees it.
    space_guard.set_new_user_space(new_user_memory_space);

    // Entry RSP points at argc (lowest address of the on-stack control block),
    // 16-byte aligned (SysV AMD64: RSP%16==0 at _start). Delivered by the builder.
    let initial_rip = load_result.initial_rip();
    let final_rsp = stack_layout.rsp;

    // + N4: Complete ALL fallible commit-time allocations BEFORE
    // swapping `proc.memory_space` under `PROCESS_TABLE.lock()` (point of no
    // return). Because `files_owners == 1` was verified above, no other task
    // can insert into `cloexec_fds` before the commit block drains them.
    let mut cloexec_removed: Vec<crate::process::FileDescriptor> = Vec::new();
    {
        let cloexec_count = process.lock().files.lock().cloexec_fds.len();
        if cloexec_removed.try_reserve(cloexec_count).is_err() {
            return Err(SyscallError::ENOMEM);
        }
    }
    let new_elf_unfaulted_pages = load_result.demand_virtual_pages();
    let new_elf_segments = if load_result.loaded_segments.is_empty() {
        None
    } else {
        Some(Arc::try_new(load_result.loaded_segments).map_err(|_| SyscallError::ENOMEM)?)
    };
    let new_elf_demand_segments = if load_result.demand_segments.is_empty() {
        None
    } else {
        Some(Arc::try_new(load_result.demand_segments).map_err(|_| SyscallError::ENOMEM)?)
    };

    // N4: Pre-populate the detached private `MmState` before publishing it under
    // `PROCESS_TABLE.lock()` so the table-locked swap is allocation-free and leaf-pure.
    // Apply BOTH `dumpable` (`!exec_nondumpable`) and `user_ns` here so a
    // secure or unreadable (`0711`) exec gets its own nondumpable state while
    // preserving a vfork parent's state.
    let exec_nondumpable =
        exec_nondumpable_for_images(stack_creds.at_secure, elf_setid, interp_setid);
    let detached_mm_to_publish = if let Some((new_mm, new_mm_res)) = prepared_detached_mm {
        let exec_user_ns = Arc::clone(&process.lock().user_ns);
        {
            let mut mm = new_mm.lock();
            mm.pt_ledger_authoritative = true;
            mm.apply_exec_access(exec_nondumpable, &exec_user_ns);
            mm.elf_charged_bytes = load_result.charged_bytes;
            mm.elf_unfaulted_pages = new_elf_unfaulted_pages;
            let _ = mm.sample_hiwater_rss();
            mm.elf_segments = new_elf_segments.clone();
            mm.elf_demand_segments = new_elf_demand_segments.clone();
            mm.saved_auxv = stack_layout.saved_auxv.clone();
            mm.stack_floor_committed = load_result.stack_floor as usize;
            mm.stack_top = load_result.stack_top as usize;
            mm.vvar_va = load_result.vvar_va;
            mm.vdso_va = load_result.vdso_va;
            mm.brk_start = load_result.brk_start;
            mm.brk = load_result.brk_start;
        }
        Some((new_mm, new_mm_res))
    } else {
        None
    };

    // Pre-build promoted post-exec LSM attributes before the point of no return
    // (no heap allocation inside the commit PCB lock).
    let prepared_lsm_attrs: Option<Option<Arc<crate::process::LsmTaskAttrs>>> = {
        let cur = process.lock().lsm_attrs.clone();
        if let Some(attrs) = cur {
            let promoted = attrs
                .try_promoted_for_exec_arc()
                .map_err(|_| SyscallError::ENOMEM)?;
            Some(promoted)
        } else {
            None
        }
    };

    // N4: Linearize `memory_space` / `user_memory_space` (and optional vfork
    // `mm`) replacement against `cleanup_zombie()` and `detach_vfork_child_shared_vm()`
    // under `PROCESS_TABLE.lock()` (`PROCESS_TABLE -> PCB` canonical order),
    // establishing an exact single-owner decision `owns_old_space` for releasing
    // `old_space` / `old_user_space`. No fallible operations follow this point.
    debug_assert!(
        pending_exec_creds.is_none() || stack_creds.at_secure,
        "setuid/setgid exec transition must always set AT_SECURE"
    );
    let (
        old_space,
        old_user_space,
        owns_old_space,
        owned_old_mm,
        retired_exec_gen,
        mut exec_perf_detach,
    ) = crate::process::commit_exec_memory_space_swap(
        process_pid,
        &process,
        new_memory_space,
        new_user_memory_space,
        exec_nondumpable,
        detached_mm_to_publish,
    );

    // 更新进程 PCB
    let (
        cloexec_cgroup_id,
        cloexec_closed,
        old_shared_regions,
        old_file_regions,
        old_elf_demand_segments,
        old_uffd_ranges,
        exec_tgid,
        exec_group_id,
        displaced_exe_path,
        displaced_environ,
        displaced_cmdline,
        displaced_lsm_attrs,
        displaced_signal_frames,
        non_setid_creds_arc,
        vfork_parent_to_wake,
        old_mm_ptr_for_uring,
        old_mm_exec_gen_for_uring,
        exec_pid_gen,
    ) = {
        let mut proc = process.lock();
        debug_assert_eq!(proc.memory_space, new_memory_space);
        debug_assert_eq!(proc.user_memory_space, new_user_memory_space);
        let old_shared_regions;
        let old_file_regions;
        let old_elf_demand_segments;
        let old_uffd_ranges;
        let old_mm_ptr_for_uring;
        let old_mm_exec_gen_for_uring;
        let exec_pid_gen = proc.generation;

        // M0 #1: store the actual entry stack pointer (matches the CLONE-with-stack
        // convention at sys_clone, and what procfs reports), not the loader's top.
        proc.user_stack = Some(VirtAddr::new(final_rsp));

        // 设置上下文
        proc.context.rip = initial_rip;
        proc.context.rsp = final_rsp;
        proc.context.rbp = final_rsp;

        // Correct user CS/SS selectors (Ring 3)
        // USER_CS = 0x23, USER_SS = 0x1B (previously swapped)
        proc.context.cs = 0x23;
        proc.context.ss = 0x1B;
        proc.context.rflags = 0x202;

        // M0 #1: argc/argv/envp/auxv are delivered ON THE STACK at RSP (SysV AMD64),
        // not in registers. Drop the legacy RDI=argc / RSI=argv handoff — a real libc
        // crt1 (musl/glibc) reads argc from [RSP] and ignores these. The native
        // userspace `_start()` takes no args, so it is unaffected.
        proc.context.rdi = 0;
        proc.context.rsi = 0;

        // 清零其他寄存器
        proc.context.rax = 0;
        proc.context.rbx = 0;
        proc.context.rcx = 0;
        proc.context.rdx = 0;
        proc.context.r8 = 0;
        proc.context.r9 = 0;
        proc.context.r10 = 0;
        proc.context.r11 = 0;
        proc.context.r12 = 0;
        proc.context.r13 = 0;
        proc.context.r14 = 0;
        proc.context.r15 = 0;

        // Uncharge the old image's cgroup memory before clearing
        // mmap_regions. exec() replaces the entire userspace image; the old
        // regions' cgroup charges must be released or memory_current leaks
        // monotonically across every execve(), eventually blocking all
        // allocations in the cgroup (container DoS).
        //
        // Skip PROT_NONE reservations: never allocated frames or charged
        // memory (R123-1 invariant INV-MM-PROT-NONE).
        //
        // + N4: When detaching a `CLONE_VFORK | CLONE_VM` child
        // from its suspended parent's shared `MmState`, charge the newly admitted
        // private `MmState`'s PT frames without mutating the parent's `MmState`
        // (unless the parent was already reaped before our swap and we became the
        // sole final owner `owned_old_mm.is_some()`, in which case we uncharge
        // the orphaned `old_mm` here and drop its region pins after PT teardown).
        if detaching_vfork_vm {
            let cgroup_id = proc.cgroup_id;
            {
                let mut mm = proc.mm.lock();
                let new_pt_bytes = (load_result.pt_frames.len() as u64).saturating_mul(0x1000);
                if new_pt_bytes > 0 {
                    cgroup::charge_memory_forced(cgroup_id, new_pt_bytes);
                    mm.record_pt_charge(&load_result.pt_frames);
                }
            }
            if let Some(ref old_mm_arc) = owned_old_mm {
                let mut old_mm = old_mm_arc.lock();
                for (&_base, &len_with_flags) in old_mm.mmap_regions.iter() {
                    if len_with_flags.is_prot_none() || len_with_flags.is_shared() {
                        continue;
                    }
                    let len = mmap_region_len(len_with_flags) as u64;
                    if len > 0 {
                        cgroup::uncharge_memory(cgroup_id, len);
                    }
                }
                let heap_bytes = page_align_up(old_mm.brk)
                    .saturating_sub(page_align_up(old_mm.brk_start))
                    as u64;
                if heap_bytes > 0 {
                    cgroup::uncharge_memory(cgroup_id, heap_bytes);
                }
                if old_mm.elf_charged_bytes > 0 {
                    cgroup::uncharge_memory(cgroup_id, old_mm.elf_charged_bytes);
                    old_mm.elf_charged_bytes = 0;
                }
                old_mm.elf_unfaulted_pages = 0;
                if old_mm.pt_charged_bytes > 0 {
                    cgroup::uncharge_memory(cgroup_id, old_mm.pt_charged_bytes);
                    old_mm.pt_charged_bytes = 0;
                }
                old_mm.pt_charged_frames.clear();
                old_mm.shared_fault_pt_frames.clear();
                old_mm.pt_inherited_bytes = 0;
                old_mm.mmap_regions.clear();
                old_mm.madv_flags.clear();
                old_mm.huge_ranges.clear();
                old_mm.thp_huge_pages_count = 0;
                old_mm.sealed_ranges.clear();
                old_mm.reset_lazy_anon_cache_empty();
                old_shared_regions = core::mem::replace(
                    &mut old_mm.shared_regions,
                    mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
                );
                old_file_regions = core::mem::replace(
                    &mut old_mm.file_regions,
                    mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
                );
                old_elf_demand_segments = old_mm.elf_demand_segments.take();
                old_uffd_ranges = core::mem::replace(
                    &mut old_mm.uffd_ranges,
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                );
                old_mm_ptr_for_uring = Arc::as_ptr(old_mm_arc) as usize;
                old_mm_exec_gen_for_uring = old_mm.mm_exec_gen;
                old_mm.mm_exec_gen = crate::process::next_mm_exec_gen();
            } else {
                // P-12: parent still owns the shared MmState; only cancel
                // io_uring state belonging to this child PID, never match the
                // child's newly allocated `proc.mm` pointer or parent's mm.
                old_mm_ptr_for_uring = 0;
                old_mm_exec_gen_for_uring = 0;
                old_shared_regions = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
                old_file_regions = mm::AdmittedMap::new(mm::HeapClass::CoreProcess);
                old_elf_demand_segments = None;
                old_uffd_ranges = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            }
        } else {
            let cgroup_id = proc.cgroup_id;
            let mut mm = proc.mm.lock();
            for (&_base, &len_with_flags) in mm.mmap_regions.iter() {
                if len_with_flags.is_prot_none() || len_with_flags.is_shared() {
                    continue;
                }
                let len = mmap_region_len(len_with_flags) as u64;
                if len > 0 {
                    cgroup::uncharge_memory(cgroup_id, len);
                }
            }

            // Uncharge brk heap from the old image before resetting
            // brk_start/brk. Without this, the old image's heap charges remain
            // permanently in the cgroup, leaking memory_current across every exec.
            let heap_bytes =
                page_align_up(mm.brk).saturating_sub(page_align_up(mm.brk_start)) as u64;
            if heap_bytes > 0 {
                cgroup::uncharge_memory(cgroup_id, heap_bytes);
            }

            // Uncharge the old image's ELF loader charges (PT_LOAD
            // segments + user stack). These bytes were charged by load_elf() and
            // are not represented in mmap_regions or brk bookkeeping.
            let elf_bytes = mm.elf_charged_bytes;
            // Fold pre-exec resident peak into the thread group before tearing
            // down the old image's mappings (Linux `exec_mmap` -> `maxrss`).
            let pre_exec_peak = mm.sample_hiwater_rss();
            proc.thread_group.record_exit_maxrss_kb(pre_exec_peak);
            mm.hiwater_rss_kb = 0;

            if elf_bytes > 0 {
                cgroup::uncharge_memory(cgroup_id, elf_bytes);
            }

            // Uncharge the old image's page-table-frame kmem.
            let pt_bytes = mm.pt_charged_bytes;
            if pt_bytes > 0 {
                cgroup::uncharge_memory(cgroup_id, pt_bytes);
            }
            mm.pt_charged_bytes = 0;
            mm.pt_charged_frames.clear();
            mm.shared_fault_pt_frames.clear();
            mm.pt_inherited_bytes = 0;
            mm.pt_ledger_authoritative = true;
            let new_pt_bytes = (load_result.pt_frames.len() as u64).saturating_mul(0x1000);
            if new_pt_bytes > 0 {
                cgroup::charge_memory_forced(cgroup_id, new_pt_bytes);
                mm.record_pt_charge(&load_result.pt_frames);
            }

            mm.vm_charged_bytes = 0;
            mm.lazy_anon_resident_bytes = 0;
            mm.private_file_resident_pages = 0;
            mm.shared_fault_resident_pages = 0;
            mm.locked_vm_bytes = 0;
            mm.mlockall_flags = 0;
            mm.membarrier_state = 0;
            mm.mdwe_flags = crate::process::inherit_mdwe_flags(u64::from(mm.mdwe_flags)) as u8;
            mm.brk_pending_growth = 0;
            mm.brk_in_progress = false;
            mm.fork_in_progress = false;
            mm.fork_inhibit = 0;
            mm.fork_waiters = 0;
            mm.uffd_inhibit = 0;
            mm.brk_grow_resv_lo = 0;
            mm.brk_grow_resv_hi = 0;
            mm.stack_grow_pending_bytes = 0;
            mm.stack_grow_in_progress = false;
            mm.mprotect_pending_bytes = 0;
            mm.mremap_uncharged_reserve_bytes = 0;
            mm.mremap_lazy_uncharged_reserve_bytes = 0;
            mm.exec_pending_bytes = 0;
            mm.elf_charged_bytes = load_result.charged_bytes;
            mm.elf_unfaulted_pages = new_elf_unfaulted_pages;
            mm.elf_segments = new_elf_segments;
            old_elf_demand_segments =
                core::mem::replace(&mut mm.elf_demand_segments, new_elf_demand_segments);
            mm.saved_auxv = stack_layout.saved_auxv.clone();
            mm.stack_floor_committed = load_result.stack_floor as usize;
            mm.stack_top = load_result.stack_top as usize;
            mm.vvar_va = load_result.vvar_va;
            mm.vdso_va = load_result.vdso_va;
            old_shared_regions = core::mem::replace(
                &mut mm.shared_regions,
                mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            );
            old_file_regions = core::mem::replace(
                &mut mm.file_regions,
                mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            );
            old_uffd_ranges = core::mem::replace(
                &mut mm.uffd_ranges,
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            );
            old_mm_ptr_for_uring = Arc::as_ptr(&proc.mm) as usize;
            old_mm_exec_gen_for_uring = retired_exec_gen;
            mm.mmap_regions.clear();
            mm.madv_flags.clear();
            mm.mbind_policies.clear();
            mm.huge_ranges.clear();
            mm.thp_huge_pages_count = 0;
            mm.sealed_ranges.clear();
            mm.reset_lazy_anon_cache_empty();
            let new_mmap_base = security::randomized_mmap_base(crate::process::DEFAULT_MMAP_BASE);
            mm.mmap_base = new_mmap_base;
            mm.next_mmap_addr = new_mmap_base;
            mm.brk_start = load_result.brk_start;
            mm.brk = load_result.brk_start;
            let post_exec_peak = mm.sample_hiwater_rss();
            proc.thread_group.record_exit_maxrss_kb(post_exec_peak);
        }

        // 重置 TLS 状态（新程序需要重新设置）
        proc.fs_base = 0;
        proc.gs_base = 0;
        // Clear any ptrace hardware breakpoints/watchpoints across execve (Linux semantics).
        proc.debug_regs = None;
        sync_current_debug_regs(None);

        // W4: exec must reset the SYSRET-epilogue staged pair AND the LIVE MSRs to
        // 0 as well — not just the PCB. The dispatcher tail runs reschedule_if_needed, so:
        // (a) on the no-switch return, the epilogue would otherwise commit the STALE
        // switch-in pending pair (the pre-exec FS/GS); and (b) on a pre-SYSRET switch, the
        // unconditional switch-out save would read the STALE live MSRs back into the PCB,
        // resurrecting the pre-exec TLS. Writing all three (PCB above + pending + live MSR)
        // closes both. Runs in the exec'ing task's own syscall context (its own CPU).
        if !stage_pending_tls_bases(0, 0) {
            unsafe {
                use x86_64::registers::model_specific::Msr;
                Msr::new(0xC000_0100u32).write(0); // IA32_FS_BASE
                Msr::new(0xC000_0102u32).write(0); // IA32_KERNEL_GS_BASE (user GS via SWAPGS)
            }
        }

        // OpenBSD Pledge 语义：exec 后应用 exec_promises
        // 如果进程设置了 exec_promises，则在 exec 成功后将其替换为当前 promises
        // 这允许进程在 exec 前声明一组更宽松的权限（用于加载程序），
        // exec 后自动收紧到更严格的权限集
        if let Some(ref mut pledge) = proc.pledge_state {
            if let Some(exec_promises) = pledge.exec_promises.take() {
                pledge.promises = exec_promises;
            }
        }
        proc.sync_seccomp_or_pledge_flag();

        // Seccomp 过滤器在 exec 后保持不变（Linux 语义）
        // no_new_privs 仍然有效，防止特权提升
        // Clear stale seccomp_installing flag on exec.
        proc.seccomp_installing = false;

        // 应用 CLOEXEC 能力：撤销带有 CLOEXEC 标志的能力条目
        //
        // 新加载的程序不应继承标记为 CLOEXEC 的能力，这与文件描述符
        // 的 CLOEXEC 语义一致。apply_cloexec() 会将这些条目撤销并
        // 返回到空闲列表，同时递增生成计数器防止旧 CapId 被复用。
        proc.apply_capability_cloexec();

        // 应用 FD_CLOEXEC：关闭带有 close-on-exec 标志的文件描述符
        //
        // POSIX 语义：exec 成功后，所有标记为 O_CLOEXEC/FD_CLOEXEC 的文件描述符
        // 必须被关闭。这防止敏感句柄（如特权设备、安全令牌）泄漏到新程序。
        //
        // 典型攻击场景：
        // 1. 父进程以 root 权限打开 /dev/vda 但忘记设置 CLOEXEC
        // 2. exec 不可信程序后，该程序意外获得块设备访问权限
        //
        // 注意：此操作必须在 commit 之前执行，确保 exec 回滚时 fd 不变
        //
        // Drain the removed CLOEXEC descriptors into the
        // pre-reserved buffer (no inline drop) and capture the closed count +
        // owning cgroup, but DEFER the actual FileDescriptor drops and the L5
        // per-cgroup FD-budget uncharge to OUTSIDE this block (below the `};`).
        let cloexec_cgroup_id = proc.fd_charge_cgroup();
        let cloexec_closed = proc.take_cloexec_fds_into(&mut cloexec_removed);

        proc.enter_ready_at(crate::get_ticks());

        // M0 item 5: POSIX exec signal semantics. Caught signals (a real handler)
        // reset to SIG_DFL; SIG_IGN dispositions are PRESERVED; the blocked mask and
        // the pending set are PRESERVED. The handler scratch state (`signal_frames`)
        // is cleared — a live handler frame can never survive the address-space
        // replacement. (The monotonic global any-handler hint is intentionally not
        // reset; a stale-true hint only costs a redundant pending scan, never
        // incorrect delivery.)
        // EXEC-SIGNAL-SAFEPOINT-CONJUNCTION leg (b) — the SOLE handler-reset path,
        // extracted to `reset_sigactions_for_exec` so its self-test is a TRUE witness of the
        // production reset, and the maybe_deliver_signal `exec_in_progress` tripwire (legs a/c
        // enforcement) can rely on it. See `reset_sigactions_for_exec`.
        // CLONE_SIGHAND implies CLONE_VM, and exec already refused any
        // other task (zombies included) sharing this address space, so no live
        // task shares the disposition table here. After the leader-exec drain
        // a reaped sibling's PCB may still hold the table during its final
        // drop; it never reads it again, so the table is reset in place.
        debug_assert_eq!(proc.thread_group.members(), 1);
        {
            let mut actions = proc.sigactions.lock();
            reset_sigactions_for_exec(&mut actions);
            proc.sigactions.finish_exec_reset_locked(&actions);
        }
        // Linux `de_thread` / `flush_old_exec`: a successful exec resets the
        // thread-group leader's exit signal to SIGCHLD (preserving the original
        // value on failed exec).
        proc.exit_signal = crate::signal::Signal::SIGCHLD.as_u8();
        let displaced_signal_frames = proc.signal_frames.take_heap_state_and_clear();
        // Keep the active task-owned kernel-stack frame. Exec replaces user
        // memory, but SYSRET and return-time signal delivery still consume it.
        // Clear stale ptrace stop latch across image replacement, and if
        // this process is traced (`PTRACE_TRACEME` or attached), schedule the
        // mandatory post-exec stop (`PTRACE_EVENT_EXEC` if `PTRACE_O_TRACEEXEC`,
        // otherwise legacy `SIGTRAP`) before returning to the new Ring-3 image.
        proc.ptrace_stop_pending = false;
        proc.ptrace_stop_sig = 0;
        proc.ptrace_single_step = false;
        proc.ptrace_forced_tf = false;
        proc.ptrace_irq_rip_rflags.clear();
        cpu_local::current_cpu().set_syscall_iretq_pending(false);
        if proc.tracer_pid.is_some() {
            let trace_exec = (proc.ptrace_options as u64 & super::ptrace::PTRACE_O_TRACEEXEC) != 0;
            // Queue PTRACE_EVENT_EXEC on the explicit request-stop path
            // (independent of the signal mask). For legacy TRACEME/ATTACH
            // without PTRACE_O_TRACEEXEC, enqueue SIGTRAP via normal signal
            // delivery so a blocked SIGTRAP remains pending until unblocked
            // (matching Linux `fs/exec.c` `send_sig(SIGTRAP, current, 0)`).
            if trace_exec {
                proc.ptrace_request_stop_sig = crate::signal::Signal::SIGTRAP.as_u8();
                proc.ptrace_stop_event_code = super::ptrace::PTRACE_EVENT_EXEC;
                proc.ptrace_eventmsg = exec_event_tid as u64;
                let self_ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                    .unwrap_or(proc.pid);
                let exec_si_code = ((super::ptrace::PTRACE_EVENT_EXEC as i32) << 8)
                    | (crate::signal::Signal::SIGTRAP.as_u8() as i32);
                proc.ptrace_siginfo = super::ptrace::make_ptrace_siginfo_with_code(
                    crate::signal::Signal::SIGTRAP.as_u8(),
                    exec_si_code,
                    self_ns_pid,
                    stack_creds.uid,
                );
                proc.ptrace_siginfo_valid = true;
                proc.ptrace_siginfo_uid_pending = false;
            } else if !proc.ptrace_seized {
                let trap = crate::signal::Signal::SIGTRAP;
                let self_ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                    .unwrap_or(proc.pid);
                let si = crate::signal::SigInfo {
                    signo: trap.as_u8() as i32,
                    errno: 0,
                    code: 0x80, // SI_KERNEL
                    pid: self_ns_pid as i32,
                    uid: stack_creds.uid,
                    value: 0,
                    addr: 0,
                };
                if !proc.rt_sigqueue.has_signal(trap) {
                    let _ = proc.rt_sigqueue.push(si);
                }
                proc.pending_signals.set(trap);
                proc.bump_task_slow_event_seq();
            }
            // Otherwise (e.g. seized tracee without PTRACE_O_TRACEEXEC), leave
            // any outstanding PTRACE_INTERRUPT / request stop intact so the
            // syscall-exit hook still delivers it.
        } else {
            proc.ptrace_request_stop_sig = 0;
            proc.ptrace_stop_event_code = 0;
            proc.ptrace_siginfo_valid = false;
            proc.ptrace_siginfo_uid_pending = false;
        }
        // poll/select: a live ppoll/pselect6 mask stash cannot survive the
        // address-space replacement (the syscall that set it is being replaced).
        proc.poll_restore_blocked = None;
        proc.sigwait_mask = 0;
        if proc.ptrace_restart_deadline.take().is_some() {
            crate::process::dec_active_ptrace_restart_deadlines();
        }
        // POSIX/Linux execve(2) disables any established alternate signal stack.
        proc.sigaltstack = crate::signal::SigAltStack::disabled();
        proc.bump_task_slow_event_seq();
        // Mark process as having executed a new image (POSIX setpgid EACCES rule).
        proc.thread_group.mark_execed();
        let exec_tgid = proc.tgid;
        // Robust-list registration is address-space-local. Clear the old
        // image's pointer before publishing the replacement so exit cleanup
        // cannot dereference stale or newly-reused virtual memory.
        proc.robust_list_head = 0;
        proc.robust_list_len = 0;
        proc.rseq_addr = 0;
        proc.rseq_len = 0;
        proc.rseq_sig = 0;
        proc.rseq_last_cpu = u32::MAX;
        proc.rseq_preempt_seq = 0;
        proc.rseq_handled_preempt_seq = 0;
        // The set_tid_address word is address-space-local too (Linux clears
        // it in exec_mm_release). Without this, an exit after an exec that did
        // not re-register zeroes and futex-wakes an address in the new image.
        proc.clear_child_tid = 0;

        // (gap g1): refresh the process name to the exec'd program's
        // basename (Linux `comm` semantics, <=15 chars). The pre-M0-4 exec path
        // never updated this, so /proc would report the pre-exec name forever.
        // The name was built fallibly BEFORE the point of no return; this is a
        // pure move (no allocation) under this same already-held Process lock.
        proc.commit_prepared_name(comm_name);
        let displaced_exe_path = proc.commit_prepared_exe_path(prepared_exe_path);
        let displaced_environ = core::mem::replace(&mut proc.environ, prepared_environ);
        let displaced_cmdline = core::mem::replace(&mut proc.cmdline, prepared_cmdline);
        let displaced_lsm_attrs = if let Some(next_attrs) = prepared_lsm_attrs {
            core::mem::replace(&mut proc.lsm_attrs, next_attrs)
        } else {
            None
        };
        if pending_exec_creds.is_some() || stack_creds.at_secure {
            // Linux `begin_new_exec` clears pdeathsig whenever AT_SECURE is set
            // (including existing uid != euid / gid != egid) or a setuid/setgid
            // transition occurred, so an unprivileged parent cannot signal a
            // nondumpable child upon parent exit.
            proc.pdeathsig = 0;
        }
        let non_setid_creds_arc = if pending_exec_creds.is_none() {
            proc.try_credentials_read().and_then(|c| {
                let euid = c.local_uids(&proc.user_ns)[1];
                let needs_update = c.keepcaps
                    || c.needs_exec_id_reset()
                    || (euid == 0
                        && (c.cap_permitted & !c.cap_bounding != 0
                            || c.cap_effective & !c.cap_bounding != 0))
                    || (euid != 0
                        && (c.cap_permitted != 0 || c.cap_effective != 0 || c.cap_ambient != 0));
                needs_update.then(|| (proc.shared_credentials(), proc.user_ns.clone()))
            })
        } else {
            None
        };
        let vfork_parent_to_wake = proc.vfork_parent.take();
        let exec_group_id = proc.thread_group.id();

        (
            cloexec_cgroup_id,
            cloexec_closed,
            old_shared_regions,
            old_file_regions,
            old_elf_demand_segments,
            old_uffd_ranges,
            exec_tgid,
            exec_group_id,
            displaced_exe_path,
            displaced_environ,
            displaced_cmdline,
            displaced_lsm_attrs,
            displaced_signal_frames,
            non_setid_creds_arc,
            vfork_parent_to_wake,
            old_mm_ptr_for_uring,
            old_mm_exec_gen_for_uring,
            exec_pid_gen,
        )
    };
    drop(displaced_exe_path);
    drop(displaced_environ);
    drop(displaced_cmdline);
    drop(displaced_lsm_attrs);
    drop(displaced_signal_frames);

    // N-1 / N-12: Cancel all pre-exec io_uring async requests, multishot ops,
    // deferred chains, provided buffers, and SQPOLL/ring state owned by this
    // process before applying post-exec credentials or returning to the new image.
    super::uring_security::cancel_io_uring_for_exec(
        process_pid,
        exec_pid_gen,
        old_mm_ptr_for_uring,
        old_mm_exec_gen_for_uring,
    );
    // Detach any unprivileged perf_event samplers/counters targeting this task
    // before committing post-exec credentials on a setuid/setgid or AT_SECURE
    // image transition. The target generation, revocation generation, and
    // pre-exec CPU-time cutoff were captured atomically inside
    // `commit_exec_memory_space_swap`, and the task perf ledger is drained here
    // outside `PROCESS_TABLE` / `Process` locks.
    super::uring_security::detach_unpriv_perf_events_for_exec(&mut exec_perf_detach);
    // P-1: Disarm any POSIX mq_notify registrations owned by this process
    // before committing post-exec credentials so an unprivileged pre-exec
    // registration cannot deliver signals across a setuid/execve boundary.
    crate::ipc_sysv::cleanup_mq_notify_for_process(exec_tgid, exec_group_id);

    // Commit post-exec saved/effective setuid/setgid credentials outside
    // the Process lock (past the point of no return, so failed execs never
    // leak escalated credentials).
    if let Some((creds_arc, ns, transition)) = pending_exec_creds {
        let _ = creds_arc.mutate(|creds| {
            let old = creds.local_uids(&ns);
            apply_exec_ids(creds, transition.new_euid, transition.new_egid);
            let new = creds.local_uids(&ns);
            creds.keepcaps = false;
            // Every pending transition changes at least one effective ID.
            creds.cap_ambient = 0;
            if new[1] == 0 {
                creds.cap_permitted = creds.cap_bounding & crate::process::CAP_VALID_MASK;
                creds.cap_effective = creds.cap_permitted;
                creds.cap_ambient = 0;
            } else {
                creds.apply_uid_caps(old, new);
                let amb = creds.cap_ambient & creds.cap_bounding & creds.cap_inheritable;
                creds.cap_ambient = amb;
                creds.cap_permitted = amb;
                creds.cap_effective = amb;
            }
            Ok(crate::process::CredentialMutation::Changed(()))
        });
    } else if let Some((creds_arc, ns)) = non_setid_creds_arc {
        // Non-setuid execve: always clear keepcaps, enforce cap_bounding for root,
        // and apply ambient capability inheritance for non-root tasks.
        let _ = creds_arc.mutate(|creds| {
            apply_post_exec_caps_locked(creds, &ns);
            Ok(crate::process::CredentialMutation::Changed(()))
        });
    }

    // POSIX execve(2) deletes POSIX timer_create timers while preserving
    // ITIMER_REAL / alarm. Run outside the Process lock.
    crate::time::cleanup_posix_timers_for_exec(exec_tgid);
    // Disarm any process-scoped `int3` uprobes tied to the old address space
    // and clear per-thread single-step state before entering the new image.
    // When `!owns_old_space` (`CLONE_VFORK | CLONE_VM`), restore `orig_byte`
    // in the still-live parent address space before detaching (Round-4 P0-1).
    if let Some(tid) = crate::process::current_pid() {
        crate::probes::cleanup_pending_uprobe_step_for_tid(tid);
    }
    crate::probes::cleanup_uprobes_for_exec(exec_tgid, old_space as u64, !owns_old_space);
    // Retire all image-bound uprobe perf_event descriptors using the generation
    // and cutoff metadata captured at image commit now that old-AS `int3`
    // instructions have been disarmed (and restored in a surviving vfork parent
    // AS when `!owns_old_space`).
    super::uring_security::detach_uprobe_perf_events_for_exec(exec_perf_detach);

    // Drop the closed CLOEXEC
    // FileDescriptors and uncharge the per-cgroup FD budget OUTSIDE the Process
    // lock. SocketFile::Drop → socket close → wake_all (re-locks PROCESS_TABLE +
    // a foreign Process::inner) and uncharge_fds → CGROUP_REGISTRY (L5); running
    // either under the Process lock is a lock inversion and an
    // L5-under-Process-lock acquire.
    if cloexec_closed > 0 {
        crate::cgroup::uncharge_fds(cloexec_cgroup_id, cloexec_closed);
    }
    // Detach any epoll watches whose last local FD in this process was
    // closed by O_CLOEXEC during execve (strictly outside Process lock).
    if !cloexec_removed.is_empty() && crate::epoll::has_active_instances() {
        for desc in &cloexec_removed {
            let arm = desc.poll_arm();
            if let Some(wk) = arm.wait_key() {
                let write_end = arm.is_write_end();
                let still_open = {
                    let proc = process.lock();
                    proc.has_fd_with_wait_key(wk, write_end)
                };
                if !still_open {
                    crate::epoll::detach_watches_for_closed_fd(exec_tgid, wk, write_end);
                }
            }
        }
    }
    // Release any POSIX byte-range advisory locks for descriptors closed by O_CLOEXEC.
    if !cloexec_removed.is_empty() && crate::syscall::has_active_posix_locks() {
        for desc in &cloexec_removed {
            crate::syscall::release_posix_locks_for_closed_fd(exec_tgid, desc);
        }
    }
    drop(cloexec_removed);

    // Commit the exec - prevent guard from rolling back
    // This must be called after all error-prone operations are complete.
    space_guard.commit();
    installed_scripts.commit();

    // Update per-CPU KPTI CR3 pair now that the user PML4 exists.
    //
    // The initial activate_memory_space() ran before Phase 4 and installed a
    // single-root context (user PML4 wasn't created yet).  Now that the user
    // PML4 is committed to the PCB, re-invoke with the correct user_memory_space
    // to install the dual-root KPTI context.  This replaces the previous
    // sync_kpti_cr3() call that scanned PROCESS_TABLE.
    crate::process::activate_memory_space_exclusive(
        new_memory_space,
        Some(new_user_memory_space),
        true,
    );

    // The new image and address space are committed and all staged ELF
    // buffers have already been dropped. Release the single-holder global
    // `TransientPeakGuard` BEFORE tearing down the old address space so
    // concurrent `execve` callers in shell pipelines never hit transient ENOMEM
    // if `free_address_space_with_kpti_preemptible` yields via `cond_resched()`.
    drop(_peak);

    // 释放旧地址空间
    // KPTI + N4: Release old page tables if and only if
    // `commit_exec_memory_space_swap` (linearized under `PROCESS_TABLE.lock()`
    // against `cleanup_zombie` and `detach_vfork_child_shared_vm`) granted us
    // exclusive final ownership (`owns_old_space == true`).
    if owns_old_space {
        if old_space != 0 {
            for (&base, fr) in old_file_regions.iter() {
                if fr.shared {
                    if let Some(ref sfp) = fr.shared_pages {
                        sfp.harvest_dirty_ptes_for_root(
                            old_space as u64,
                            base,
                            fr.file_offset,
                            base,
                            base.saturating_add(fr.len),
                            false,
                        );
                    }
                }
            }
        }
        if !via_handoff {
            crate::process::free_address_space_with_kpti_preemptible(old_space, old_user_space);
        } else {
            crate::process::free_address_space_with_kpti(old_space, old_user_space);
        }
    }
    // Shared-region pins and first-toucher charges outlive the old page-table
    // walk and are released only after every leaf has been detached. Stage
    // harvested dirty shared-file pages while strong references remain.
    drop(old_shared_regions);
    for fr in old_file_regions.values() {
        fr.stage_dirty_shared_pages();
    }
    drop(old_file_regions);
    drop(old_elf_demand_segments);
    for r in old_uffd_ranges.as_slice() {
        r.uffd.wake_range(r.start, r.end.saturating_sub(r.start));
    }
    drop(old_uffd_ranges);
    drop(owned_old_mm);

    // N4: Wake a parent suspended in `sys_clone(CLONE_VFORK)` now that this
    // child has detached from the parent's address space and activated its own.
    if let Some(vp) = vfork_parent_to_wake {
        crate::process::wake_vfork_parent(vp, process_pid);
    }

    // futex parity (review F7): the old image's futex buckets go with it.
    let futex_space = Arc::as_ptr(&process.lock().mm) as usize;
    crate::process::notify_futex_exec(futex_space);

    // Gate exec entry/rsp/argc debug print behind debug_assertions.
    // These leak user entry point and stack pointer addresses.
    kprintln!(
        "exec_from_bytes: entry=0x{:x}, rip=0x{:x}, interp_base=0x{:x}, rsp=0x{:x}, argc={}",
        load_result.entry,
        initial_rip,
        load_result.interp_base,
        final_rsp,
        stack_layout.argc
    );

    // The syscall stub restores this frame, not proc.context. Returning through
    // the old RCX/RSP would resume the previous image on the replacement stack.
    let redirected = with_current_syscall_frame_mut(process_pid, |frame, fx| {
        *frame = SyscallFrame {
            rax: 0,
            rcx: initial_rip,
            rdx: 0,
            rbx: 0,
            rsp: final_rsp,
            rbp: 0,
            rsi: 0,
            rdi: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0x202,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
        };
        *fx = default_fxsave_area();
    });
    assert!(
        redirected.is_some(),
        "exec lost its prevalidated return frame"
    );

    // Exec replaces the current task's trust domain without a
    // scheduler context switch, so explicitly flush predictor and RSB state
    // after the new image is committed and the old address space is gone.
    security::spectre::exec_barrier();

    Ok(0)
}

// Preserve the original source for each unchanged effective ID. Saved
// and filesystem IDs always follow the resulting effective identity.
pub(super) fn apply_exec_ids(
    creds: &mut crate::process::Credentials,
    uid: Option<u32>,
    gid: Option<u32>,
) {
    if let Some(id) = uid {
        creds.euid = id;
    }
    if let Some(id) = gid {
        creds.egid = id;
    }
    creds.suid = creds.euid;
    creds.fsuid = creds.euid;
    creds.sgid = creds.egid;
    creds.fsgid = creds.egid;
    creds
        .dac_origins
        .assign_uid(false, uid.is_some(), crate::process::SavedId::Effective);
    creds
        .dac_origins
        .assign_gid(false, gid.is_some(), crate::process::SavedId::Effective);
}

/// Apply Linux post-`execve` credential and capability transitions for a
/// non-setid execution: synchronize `suid`/`fsuid` to `euid` and `sgid`/`fsgid`
/// to `egid` (POSIX `execve(2)`), always clear `keepcaps`, clamp root
/// capabilities by `cap_bounding`, and reset non-root `cap_permitted` /
/// `cap_effective` strictly to `cap_ambient` (no file caps).
pub(super) fn apply_post_exec_caps_locked(
    creds: &mut crate::process::Credentials,
    ns: &crate::UserNamespace,
) {
    apply_exec_ids(creds, None, None);
    creds.keepcaps = false;
    if creds.local_uids(ns)[1] == 0 {
        let bound = creds.cap_bounding & crate::process::CAP_VALID_MASK;
        creds.cap_permitted &= bound;
        creds.cap_effective &= creds.cap_permitted;
    } else {
        let amb = creds.cap_ambient & creds.cap_bounding & creds.cap_inheritable;
        creds.cap_ambient = amb;
        creds.cap_permitted = amb;
        creds.cap_effective = amb;
    }
}

// ============================================================================
// Exec front-ends + pure helpers (exec disambiguation)
// ============================================================================

/// Fallibly clone bytes (no infallible `to_vec`/`clone`, per the kernel's
/// OOM-no-panic policy — the global alloc_error_handler panics).
pub(super) fn try_clone_bytes(src: &[u8]) -> Result<Vec<u8>, SyscallError> {
    let mut v = Vec::new();
    v.try_reserve(src.len()).map_err(|_| SyscallError::ENOMEM)?;
    v.extend_from_slice(src);
    Ok(v)
}

/// Derive a Linux-`comm`-style process name (basename, <=15 bytes) from
/// the AT_EXECFN bytes. Fully FALLIBLE (try_reserve) and panic-free: any byte that
/// is not printable ASCII is replaced with '?', so the result is always valid
/// UTF-8 with no infallible lossy allocation and no char-boundary hazard.
pub(super) fn exec_comm_name(execfn: &[u8]) -> crate::process::ProcessNameSnapshot {
    let base = match execfn.iter().rposition(|&b| b == b'/') {
        Some(i) => &execfn[i + 1..],
        None => execfn,
    };
    // Linux comm is 16 bytes including the NUL terminator => 15 usable.
    let cap = core::cmp::min(base.len(), 15);
    crate::process::ProcessNameSnapshot::from_sanitized_ascii(&base[..cap])
}

/// Validate NUL-free bytes (from `copy_user_cstring`) as a UTF-8 path and
/// fallibly copy them into an owned String. Non-UTF-8 => EINVAL; allocation
/// failure => ENOMEM. Never panics.
pub(super) fn utf8_path(b: &[u8]) -> Result<alloc::string::String, SyscallError> {
    let s = core::str::from_utf8(b).map_err(|_| SyscallError::EINVAL)?;
    let mut out = alloc::string::String::new();
    out.try_reserve(s.len()).map_err(|_| SyscallError::ENOMEM)?;
    out.push_str(s);
    Ok(out)
}

/// read an entire file by path for exec, via the registered VFS callback.
/// The callback resolves once, enforces +x/DAC/LSM, and bounds the read to
/// MAX_EXEC_IMAGE_SIZE. MUST be called with NO Process/PT/COW lock held.
pub(super) fn exec_read_file(path: &str) -> Result<ExecReadResult, SyscallError> {
    if path.is_empty() {
        return Err(SyscallError::ENOENT);
    }
    if path.len() > MAX_EXEC_PATH_LEN {
        return Err(SyscallError::EINVAL);
    }
    // The callback fn pointer is `Copy`: dereference it and DROP the table lock
    // BEFORE the call, so the faultable, lock-taking callback never runs under
    // the callback-table spinlock.
    let cb = get_vfs_read_file_callback().ok_or(SyscallError::ENOSYS)?;
    cb(path, MAX_EXEC_IMAGE_SIZE)
}

/// read an executable file relative to `dirfd` (`execveat(322)`).
pub(super) fn exec_read_file_at(
    dirfd: i32,
    path: &str,
    follow: bool,
    empty_path: bool,
) -> Result<ExecReadResult, SyscallError> {
    if path.is_empty() && !empty_path {
        return Err(SyscallError::ENOENT);
    }
    if path.len() > MAX_EXEC_PATH_LEN {
        return Err(SyscallError::EINVAL);
    }
    let cb = get_vfs_read_file_at_callback().ok_or(SyscallError::ENOSYS)?;
    cb(dirfd, path, follow, empty_path, MAX_EXEC_IMAGE_SIZE)
}

/// Strip leading spaces/tabs.
pub(super) fn strip_leading_blanks(s: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < s.len() && (s[i] == b' ' || s[i] == b'\t') {
        i += 1;
    }
    &s[i..]
}

/// Strip trailing spaces/tabs.
pub(super) fn strip_trailing_blanks(s: &[u8]) -> &[u8] {
    let mut j = s.len();
    while j > 0 && (s[j - 1] == b' ' || s[j - 1] == b'\t') {
        j -= 1;
    }
    &s[..j]
}

/// Parse a `#!` interpreter line (Linux fs/binfmt_script.c semantics).
///
/// Only the first `MAX_SHEBANG_LINE` bytes are scanned. Returns
/// (interpreter, optional single argument): the interpreter is the first
/// blank-delimited token after `#!`; the remainder (blanks stripped on both
/// ends) is ONE argument with internal spaces preserved, or None if empty.
/// ENOEXEC if not `#!`, no newline within the scan window, or empty interpreter.
pub(super) fn parse_shebang_line(bytes: &[u8]) -> Result<(Vec<u8>, Option<Vec<u8>>), SyscallError> {
    let window = &bytes[..core::cmp::min(bytes.len(), MAX_SHEBANG_LINE)];
    if !window.starts_with(b"#!") {
        return Err(SyscallError::ENOEXEC);
    }
    // Require a newline within the scanned window (else the line is too long /
    // truncated — reject rather than guess).
    let nl = window
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(SyscallError::ENOEXEC)?;
    let line = strip_leading_blanks(&window[2..nl]);
    let interp_end = line
        .iter()
        .position(|&b| b == b' ' || b == b'\t')
        .unwrap_or(line.len());
    let interp = &line[..interp_end];
    if interp.is_empty() {
        return Err(SyscallError::ENOEXEC);
    }
    let rest = strip_trailing_blanks(strip_leading_blanks(&line[interp_end..]));
    let optarg = if rest.is_empty() {
        None
    } else {
        let mut v = Vec::new();
        v.try_reserve(rest.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        v.extend_from_slice(rest);
        Some(v)
    };
    let mut iv = Vec::new();
    iv.try_reserve(interp.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    iv.extend_from_slice(interp);
    Ok((iv, optarg))
}

/// Rebuild argv for one shebang hop:
///   [interp, optarg?, script_path] ++ orig[1..]
/// The original argv[0] is dropped (Linux); an EMPTY `orig` adds no tail.
/// Re-enforces MAX_ARG_COUNT / MAX_ARG_TOTAL / MAX_ARG_STRLEN (Codex Fix B) — this
/// path BYPASSES `copy_user_str_array`'s caps — and rejects any embedded NUL
/// (gap g6: an on-stack NUL would silently truncate an argv entry).
pub(super) fn reconstruct_argv(
    interp: &[u8],
    optarg: Option<&[u8]>,
    script_path: &[u8],
    orig: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>, SyscallError> {
    reconstruct_argv_with_preserve(interp, optarg, script_path, orig, false)
}

pub(super) fn reconstruct_argv_with_preserve(
    interp: &[u8],
    optarg: Option<&[u8]>,
    script_path: &[u8],
    orig: &[Vec<u8>],
    preserve_argv0: bool,
) -> Result<Vec<Vec<u8>>, SyscallError> {
    fn push_entry(out: &mut Vec<Vec<u8>>, total: &mut usize, e: &[u8]) -> Result<(), SyscallError> {
        if e.len() > MAX_ARG_STRLEN {
            return Err(SyscallError::E2BIG); // Codex Fix B: per-string cap
        }
        if e.contains(&0) {
            return Err(SyscallError::EINVAL); // gap g6: embedded NUL
        }
        if out.len() + 1 > runtime_max_arg_count() {
            return Err(SyscallError::E2BIG);
        }
        *total = total.checked_add(e.len() + 1).ok_or(SyscallError::E2BIG)?;
        if *total > runtime_max_arg_total() {
            return Err(SyscallError::E2BIG);
        }
        out.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        let mut v = Vec::new();
        v.try_reserve(e.len()).map_err(|_| SyscallError::ENOMEM)?;
        v.extend_from_slice(e);
        out.push(v);
        Ok(())
    }
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut total = 0usize;
    push_entry(&mut out, &mut total, interp)?;
    if let Some(a) = optarg {
        push_entry(&mut out, &mut total, a)?;
    }
    push_entry(&mut out, &mut total, script_path)?;
    let skip_count = if preserve_argv0 { 0 } else { 1 };
    for e in orig.iter().skip(skip_count) {
        push_entry(&mut out, &mut total, e)?;
    }
    Ok(out)
}

/// sys_spawn_image (syscall 517) — Zero-OS-private native raw in-memory-image
/// spawn (the pre-M0-4 `execve` behavior). For native code that legitimately
/// passes an in-memory ELF image; a real path-based program uses `execve`(59).
/// `arg0` is ALWAYS an image pointer here (never a path) — the confused-deputy
/// is gone because the type is fixed per syscall number.
///
/// SECURITY INVARIANT — ANONYMOUS self-exec: 517 copies the CALLER's OWN bytes
/// into the CALLER's OWN address space under the CALLER's OWN creds. There is NO file, no
/// inode, no DAC object, no pathname, and NO privilege boundary crossed. The VFS exec gate
/// `read_file_for_exec` (manager.rs — hook_file_open inode/mode/path-hash MAC + DAC
/// need_exec) does NOT and MUST NOT apply: there is no object to check, and a path lookup on
/// fabricated bytes is meaningless. DO NOT "fix" this asymmetry by routing spawn_image
/// through a VFS file-gate — that would either fail-closed (bricking the musl-check /
/// usermode_test boot path) or require a fabricated fake inode (a worse, fail-open design).
/// The exec coverage that DOES apply here: the content-keyed exec MAC `hook_task_exec`
/// (bin_hash, inside `exec_from_bytes`) + the unbypassable EBUSY multithread / CLONE_VM
/// share-count gates. A future W^X-anonymous-exec / no-anon-exec LSM policy MUST key off
/// that existing content hook, NOT a fabricated file check.
/// Acquire the global `TransientPeakGuard` cooperatively when another
/// live `execve()` holds it (e.g. concurrent shell pipeline stages loading a
/// 1 MiB dynamic linker), while failing closed immediately with `ENOMEM` on
/// genuine heap exhaustion (`transient_peak_holders() == 0`).
fn acquire_exec_peak_blocking(
    pid: crate::process::ProcessId,
) -> Result<mm::TransientPeakGuard, SyscallError> {
    const MAX_WAIT_YIELDS: u32 = 500_000;
    let mut yields = 0u32;
    loop {
        match mm::TransientPeakGuard::try_acquire_detailed() {
            Ok(guard) => return Ok(guard),
            Err(
                mm::HeapAdmissionError::ClassLimit
                | mm::HeapAdmissionError::UidClassLimit
                | mm::HeapAdmissionError::OwnerClassLimit,
            ) => {
                // Contended with another live execve() holding the Exec class slot.
            }
            Err(_) => {
                // Only wait on total-budget refusal (GlobalLimit/UidLimit) if
                // another live execve() is currently holding the 1 MiB peak.
                let exec_snap = mm::heap_class_snapshot(mm::HeapClass::Exec);
                let exec_busy = mm::transient_peak_holders() > 0
                    || exec_snap.reserved_bytes > 0
                    || exec_snap.committed_bytes > 0;
                if !exec_busy {
                    return Err(SyscallError::ENOMEM);
                }
            }
        }
        if crate::signal::has_pending_signals(pid) {
            return Err(SyscallError::EINTR);
        }
        yields = yields.saturating_add(1);
        if yields > MAX_WAIT_YIELDS {
            return Err(SyscallError::ENOMEM);
        }
        super::yield_with_deferred_work();
    }
}

/// N4: Enforce `runtime_max_arg_total()` (256 KiB at 1x, scaling up to Linux
/// 2 MiB `ARG_MAX` on multi-GiB guests) across `argv` and `envp` combined,
/// counting every string plus its NUL terminator (`s.len() + 1`).
pub(super) fn check_combined_arg_env_budget(
    argv: &[Vec<u8>],
    envp: &[Vec<u8>],
) -> Result<usize, SyscallError> {
    let limit = runtime_max_arg_total();
    let mut total = 0usize;
    for s in argv.iter().chain(envp.iter()) {
        total = total
            .checked_add(s.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(SyscallError::E2BIG)?;
        if total > limit {
            return Err(SyscallError::E2BIG);
        }
    }
    Ok(total)
}

pub(super) fn sys_spawn_image(
    image: *const u8,
    image_len: usize,
    argv: *const *const u8,
    envp: *const *const u8,
) -> SyscallResult {
    use crate::process::{current_pid, get_process};
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Raw-image validation (the verbatim pre-M0-4 sys_exec front-half).
    if image.is_null() || image_len == 0 {
        return Err(SyscallError::EINVAL);
    }
    if image_len > MAX_EXEC_IMAGE_SIZE {
        kprintln!(
            "sys_spawn_image: ELF size {} exceeds limit {}",
            image_len,
            MAX_EXEC_IMAGE_SIZE
        );
        return Err(SyscallError::E2BIG);
    }
    // single-holder transient-peak admission — serialize concurrent
    // exec transactions cooperatively instead of failing pipelines with ENOMEM.
    let mut peak = ExecPeakLease::new(Arc::clone(&process), acquire_exec_peak_blocking(pid)?);
    // Stage directly into frame-backed ExecImage above 64 KiB so images
    // up to 16 MiB never exhaust the 2 MiB kernel heap.
    let elf_data = crate::elf_loader::ExecImage::try_from_reader(
        image_len,
        MAX_EXEC_IMAGE_SIZE,
        |off, dst| {
            // SAFETY: `off + dst.len() <= image_len`; `copy_from_user` validates
            // the user range before every chunk copy.
            let src = (image as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(dst, src)
        },
    )?;

    let mut arg_env_bytes = 0usize;
    let mut arg_env_entries = 0usize;
    let argv_vec = copy_user_str_array_budgeted(
        argv,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;
    let envp_vec = copy_user_str_array_budgeted(
        envp,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;

    // execfn = argv[0] when present, else "/exec" (no pathname for a raw image).
    // Fallibly cloned (no infallible `cloned()`/`to_vec()`).
    let execfn: Vec<u8> = match argv_vec.get(0) {
        Some(a0) => try_clone_bytes(a0)?,
        None => try_clone_bytes(b"/exec")?,
    };

    // The EBUSY multithread/CLONE_VM gate runs INSIDE exec_from_bytes (first work),
    // so it is unbypassable on every entry path. Peak guard lives until this
    // function returns (staging buffer moved into exec_from_bytes and dropped
    // after load, or on error).
    exec_from_bytes(
        process,
        elf_data,
        argv_vec,
        envp_vec,
        execfn,
        None,
        Vec::new(),
        ExecEntry::Caller(peak),
    )
}

/// sys_execve (syscall 59) — real path-based `execve(pathname, argv, envp)`.
///
/// Reads the file via VFS (single-resolution, +x/DAC/LSM-gated), resolves `#!`
/// shebang interpreters ITERATIVELY (depth cap `MAX_SHEBANG_DEPTH`), then
/// replaces the address space EXACTLY ONCE at the resolved ELF leaf. This kills
/// the confused-deputy where the old `execve(59)` treated `arg0` as a raw ELF
/// image instead of a path. AT_EXECFN is the ORIGINAL pathname.
pub(super) fn sys_execve(
    pathname: *const u8,
    argv: *const *const u8,
    envp: *const *const u8,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1080); // sys_execve entry
    }

    use crate::process::{current_pid, get_process};
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Preserve EFAULT precedence without allocating, then reserve the complete
    // transaction BEFORE pathname, argv, or envp can allocate. The guard spans
    // shebang resolution and the post-load stack/commit work.
    if pathname.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(pathname, 1)?;
    let mut peak = ExecPeakLease::new(Arc::clone(&process), acquire_exec_peak_blocking(pid)?);

    // FRONT-HALF user copy — runs EXACTLY ONCE; after this, kernel buffers only.
    // Acquire and validate pathname BEFORE checking `PF_NPROC_EXCEEDED` so
    // Linux pathname-error precedence (`EFAULT`/`ENOENT`/`EINVAL` before
    // `EAGAIN`, `do_execveat_common`) is preserved.
    let path_bytes = copy_user_cstring(pathname)?; // NULL ptr => EFAULT
    let orig_path = utf8_path(&path_bytes)?; // non-UTF-8 => EINVAL
    if orig_path.is_empty() {
        return Err(SyscallError::ENOENT);
    }
    if orig_path.len() > MAX_EXEC_PATH_LEN {
        return Err(SyscallError::EINVAL);
    }
    crate::process::check_execve_nproc_exceeded(&process)?;
    // Preserve relative bytes: VFS resolves them through the process's owned
    // cwd/root handles, and exec retains those bindings after image replacement.
    let mut arg_env_bytes = 0usize;
    let mut arg_env_entries = 0usize;
    let argv_vec = copy_user_str_array_budgeted(
        argv,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;
    let envp_vec = copy_user_str_array_budgeted(
        envp,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;
    // AT_EXECFN = the ORIGINAL pathname, threaded UNCHANGED through any shebang.
    let execfn: Vec<u8> = path_bytes;

    // Resolve the entire shebang chain to the FINAL ELF bytes BEFORE touching the
    // address space, so a mid-chain error (ENOENT/EACCES/ELOOP/parse) returns to
    // the caller with its image INTACT (Linux semantics). exec_from_bytes — the
    // point of no return — is reached EXACTLY ONCE, at the leaf.
    // Resolve the shebang chain via the extracted, boot-testable helper. The
    // point of no return (exec_from_bytes) stays the caller's job here, reached EXACTLY ONCE
    // at the leaf — so the PONR-once-at-leaf discipline is unchanged.
    let mut pending_scripts = Vec::new();
    let (elf_bytes, cur_argv, leaf_canonical_path, leaf_file_handle) = resolve_exec_chain_at_depth(
        orig_path,
        argv_vec,
        0,
        exec_read_file,
        Some((&process, &mut pending_scripts)),
    )?;
    let total_after_shebang = check_combined_arg_env_budget(&cur_argv, &envp_vec)?;
    let post_shebang_peak =
        required_exec_arg_peak_bytes(total_after_shebang, cur_argv.len() + envp_vec.len())?;
    peak.ensure_at_least(post_shebang_peak)
        .map_err(|_| SyscallError::ENOMEM)?;
    let prepared_exe_path = match (leaf_canonical_path.as_deref(), leaf_file_handle) {
        (Some(abs_path), handle) if !abs_path.is_empty() || handle.is_some() => Some(
            crate::process::PreparedExePath::try_new(abs_path, handle)
                .map_err(|_| SyscallError::ENOMEM)?,
        ),
        (None, Some(handle)) => Some(
            crate::process::PreparedExePath::try_new("", Some(handle))
                .map_err(|_| SyscallError::ENOMEM)?,
        ),
        _ => None,
    };
    drop(leaf_canonical_path);

    exec_from_bytes(
        process,
        elf_bytes,
        cur_argv,
        envp_vec,
        execfn,
        prepared_exe_path,
        pending_scripts,
        ExecEntry::Caller(peak),
    )
}

/// `execveat(dirfd, pathname, argv, envp, flags)` (Linux x86_64 syscall 322).
///
/// Executes a program relative to `dirfd` (supporting `AT_EMPTY_PATH` to execute
/// directly from an open regular file / memfd descriptor and `AT_SYMLINK_NOFOLLOW`).
pub(super) fn sys_execveat(
    dirfd: i32,
    pathname: *const u8,
    argv: *const *const u8,
    envp: *const *const u8,
    flags: i32,
) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: u32 = 0x0100;
    const AT_EMPTY_PATH: u32 = 0x1000;
    const AT_EXECVEAT_VALID: u32 = AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH;

    let raw_flags = flags as u32;
    if (raw_flags & !AT_EXECVEAT_VALID) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let follow = (raw_flags & AT_SYMLINK_NOFOLLOW) == 0;
    let empty_path = (raw_flags & AT_EMPTY_PATH) != 0;

    use crate::process::{current_pid, get_process};
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    if pathname.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(pathname, 1)?;
    let mut peak = ExecPeakLease::new(Arc::clone(&process), acquire_exec_peak_blocking(pid)?);

    // Acquire and validate pathname BEFORE checking `PF_NPROC_EXCEEDED` so
    // Linux pathname-error precedence (`EFAULT`/`ENOENT`/`EINVAL` before
    // `EAGAIN`, `do_execveat_common`) is preserved.
    let path_bytes = copy_user_cstring(pathname)?;
    let orig_path = utf8_path(&path_bytes)?;
    if orig_path.is_empty() && !empty_path {
        return Err(SyscallError::ENOENT);
    }
    if orig_path.len() > MAX_EXEC_PATH_LEN {
        return Err(SyscallError::EINVAL);
    }
    crate::process::check_execve_nproc_exceeded(&process)?;

    let mut arg_env_bytes = 0usize;
    let mut arg_env_entries = 0usize;
    let argv_vec = copy_user_str_array_budgeted(
        argv,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;
    let envp_vec = copy_user_str_array_budgeted(
        envp,
        &mut arg_env_bytes,
        &mut arg_env_entries,
        peak.as_guard_mut(),
    )?;

    let execfn: Vec<u8> = if !path_bytes.is_empty() {
        path_bytes
    } else {
        let mut s = alloc::string::String::new();
        s.try_reserve(24).map_err(|_| SyscallError::ENOMEM)?;
        let _ = core::fmt::write(&mut s, format_args!("/dev/fd/{}", dirfd));
        s.into_bytes()
    };

    // First hop resolves via `exec_read_file_at(dirfd, orig_path, follow, empty_path)`.
    // Any subsequent `#!` interpreter hops resolve via standard `exec_read_file`
    // (Linux semantics: shebang interpreter paths are never relative to `dirfd`).
    // For relative `orig_path` with `dirfd != AT_FDCWD`, if hop 0 is a `#!`
    // script, pass the resolved canonical path (never the raw CWD-relative name) to
    // the interpreter to prevent CWD confused-deputy execution.
    const AT_FDCWD: i32 = -100;
    let is_dirfd_relative =
        dirfd != AT_FDCWD && !orig_path.is_empty() && !orig_path.starts_with('/');
    let dirfd_cloexec = if orig_path.is_empty() {
        process.lock().is_fd_cloexec(dirfd)
    } else {
        false
    };

    let mut pending_scripts = Vec::new();
    let ExecReadResult {
        image: first_image,
        canonical_path: first_canonical,
        file_handle: first_file_handle,
    } = exec_read_file_at(dirfd, &orig_path, follow, empty_path)?;
    let first_non_readable = first_image.setid().non_readable;
    let (mut elf_bytes, cur_argv, leaf_canonical_path, leaf_file_handle) = {
        let binfmt_path = if orig_path.is_empty() {
            first_canonical.as_deref().unwrap_or("")
        } else {
            orig_path.as_str()
        };
        let binfmt_hit = if crate::binfmt_misc::has_active_entries() {
            crate::binfmt_misc::match_binary(
                binfmt_path,
                first_image.prefix_slice(crate::binfmt_misc::BINFMT_MISC_PREFIX_WINDOW),
            )
        } else {
            None
        };
        let first_prefix = first_image.prefix_slice(MAX_SHEBANG_LINE);
        if let Some(matched) = binfmt_hit {
            if orig_path.is_empty() && dirfd_cloexec {
                return Err(SyscallError::ENOENT);
            }
            if matched.interpreter.is_empty() || matched.interpreter.len() > MAX_EXEC_PATH_LEN {
                return Err(SyscallError::EINVAL);
            }
            // Appraise the initial binfmt_misc target image and stage a private
            // sealed memfd published only after exec owns the FD table exclusively.
            let first_ima_path = first_canonical
                .as_deref()
                .filter(|p| !p.is_empty())
                .unwrap_or(orig_path.as_str());
            let default_arg_bytes: Vec<u8> = if orig_path.is_empty() {
                let mut s = alloc::string::String::new();
                s.try_reserve(24).map_err(|_| SyscallError::ENOMEM)?;
                let _ = core::fmt::write(&mut s, format_args!("/dev/fd/{}", dirfd));
                s.into_bytes()
            } else if is_dirfd_relative {
                let canon = first_canonical
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .ok_or(SyscallError::ENOENT)?;
                let mut v = Vec::new();
                v.try_reserve(canon.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                v.extend_from_slice(canon.as_bytes());
                v
            } else {
                let mut v = Vec::new();
                v.try_reserve(orig_path.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                v.extend_from_slice(orig_path.as_bytes());
                v
            };
            let (script_arg_bytes, staged_new) = appraise_and_bind_script_arg(
                &first_image,
                first_ima_path,
                default_arg_bytes,
                Some((&process, &mut pending_scripts)),
            )?;
            drop(first_image);
            drop(first_file_handle);
            let next_argv = reconstruct_argv_with_preserve(
                matched.interpreter.as_bytes(),
                None,
                &script_arg_bytes,
                &argv_vec,
                matched.preserve_argv0,
            )?;
            update_pending_script_indices(
                &mut pending_scripts,
                staged_new,
                false,
                matched.preserve_argv0,
            );
            resolve_exec_chain_at_depth(
                matched.interpreter,
                next_argv,
                1,
                exec_read_file,
                Some((&process, &mut pending_scripts)),
            )?
        } else if first_prefix.starts_with(b"\x7FELF") || !first_prefix.starts_with(b"#!") {
            (first_image, argv_vec, first_canonical, first_file_handle)
        } else {
            // Linux execveat(2): executing a `#!` script via AT_EMPTY_PATH on an
            // O_CLOEXEC fd fails with ENOENT because the interpreter cannot open it.
            if orig_path.is_empty() && dirfd_cloexec {
                return Err(SyscallError::ENOENT);
            }
            let (interp, optarg) = parse_shebang_line(first_prefix)?;
            let interp_path = utf8_path(&interp)?;
            if interp_path.is_empty() || interp_path.len() > MAX_EXEC_PATH_LEN {
                return Err(SyscallError::EINVAL);
            }
            // Appraise the initial shebang script image and stage a private
            // sealed memfd published only after exec owns the FD table exclusively.
            let first_ima_path = first_canonical
                .as_deref()
                .filter(|p| !p.is_empty())
                .unwrap_or(orig_path.as_str());
            let default_arg_bytes: Vec<u8> = if orig_path.is_empty() {
                let mut s = alloc::string::String::new();
                s.try_reserve(24).map_err(|_| SyscallError::ENOMEM)?;
                let _ = core::fmt::write(&mut s, format_args!("/dev/fd/{}", dirfd));
                s.into_bytes()
            } else if is_dirfd_relative {
                // Fail closed if canonical path cannot be rendered (never fall back to CWD).
                let canon = first_canonical
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .ok_or(SyscallError::ENOENT)?;
                let mut v = Vec::new();
                v.try_reserve(canon.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                v.extend_from_slice(canon.as_bytes());
                v
            } else {
                let mut v = Vec::new();
                v.try_reserve(orig_path.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                v.extend_from_slice(orig_path.as_bytes());
                v
            };
            let (script_arg_bytes, staged_new) = appraise_and_bind_script_arg(
                &first_image,
                first_ima_path,
                default_arg_bytes,
                Some((&process, &mut pending_scripts)),
            )?;
            drop(first_image);
            drop(first_file_handle);
            let next_argv =
                reconstruct_argv(&interp, optarg.as_deref(), &script_arg_bytes, &argv_vec)?;
            update_pending_script_indices(
                &mut pending_scripts,
                staged_new,
                optarg.is_some(),
                false,
            );
            // Remaining shebang hops (starting at depth 1) resolve via standard `exec_read_file`.
            resolve_exec_chain_at_depth(
                interp_path,
                next_argv,
                1,
                exec_read_file,
                Some((&process, &mut pending_scripts)),
            )?
        }
    };
    if first_non_readable && !elf_bytes.setid().non_readable {
        let mut s = elf_bytes.setid();
        s.non_readable = true;
        elf_bytes.set_setid(s);
    }

    let total_after_shebang = check_combined_arg_env_budget(&cur_argv, &envp_vec)?;
    let post_shebang_peak =
        required_exec_arg_peak_bytes(total_after_shebang, cur_argv.len() + envp_vec.len())?;
    peak.ensure_at_least(post_shebang_peak)
        .map_err(|_| SyscallError::ENOMEM)?;
    let prepared_exe_path = match (leaf_canonical_path.as_deref(), leaf_file_handle) {
        (Some(abs_path), handle) if !abs_path.is_empty() || handle.is_some() => Some(
            crate::process::PreparedExePath::try_new(abs_path, handle)
                .map_err(|_| SyscallError::ENOMEM)?,
        ),
        (None, Some(handle)) => Some(
            crate::process::PreparedExePath::try_new("", Some(handle))
                .map_err(|_| SyscallError::ENOMEM)?,
        ),
        _ => None,
    };
    drop(leaf_canonical_path);

    exec_from_bytes(
        process,
        elf_bytes,
        cur_argv,
        envp_vec,
        execfn,
        prepared_exe_path,
        pending_scripts,
        ExecEntry::Caller(peak),
    )
}

#[allow(clippy::type_complexity)]
pub(super) fn resolve_exec_chain<F: FnMut(&str) -> Result<ExecReadResult, SyscallError>>(
    orig_path: alloc::string::String,
    orig_argv: Vec<Vec<u8>>,
    read: F,
) -> Result<
    (
        crate::elf_loader::ExecImage,
        Vec<Vec<u8>>,
        Option<alloc::string::String>,
        Option<alloc::sync::Arc<dyn crate::fs_context::FsExecFileHandle>>,
    ),
    SyscallError,
> {
    resolve_exec_chain_at_depth(orig_path, orig_argv, 0, read, None)
}

#[allow(clippy::type_complexity)]
fn resolve_exec_chain_at_depth<F: FnMut(&str) -> Result<ExecReadResult, SyscallError>>(
    orig_path: alloc::string::String,
    orig_argv: Vec<Vec<u8>>,
    initial_depth: usize,
    mut read: F,
    mut stage_ctx: Option<(
        &crate::process::ProcessArc,
        &mut Vec<crate::process::PendingAppraisedScript>,
    )>,
) -> Result<
    (
        crate::elf_loader::ExecImage,
        Vec<Vec<u8>>,
        Option<alloc::string::String>,
        Option<alloc::sync::Arc<dyn crate::fs_context::FsExecFileHandle>>,
    ),
    SyscallError,
> {
    let mut cur_path = orig_path;
    let mut cur_argv = orig_argv;
    let mut depth: usize = initial_depth;
    let mut any_non_readable = false;
    let (mut elf_bytes, leaf_canonical_path, leaf_file_handle) = loop {
        let ExecReadResult {
            image: bytes,
            canonical_path,
            file_handle,
        } = read(&cur_path)?;
        any_non_readable |= bytes.setid().non_readable;
        if crate::binfmt_misc::has_active_entries() {
            let match_path = canonical_path.as_deref().unwrap_or(cur_path.as_str());
            if let Some(matched) = crate::binfmt_misc::match_binary(
                match_path,
                bytes.prefix_slice(crate::binfmt_misc::BINFMT_MISC_PREFIX_WINDOW),
            ) {
                depth += 1;
                if depth > MAX_SHEBANG_DEPTH {
                    return Err(SyscallError::ELOOP);
                }
                if matched.interpreter.is_empty() || matched.interpreter.len() > MAX_EXEC_PATH_LEN {
                    return Err(SyscallError::EINVAL);
                }
                // Appraise each binfmt_misc target image and stage a private sealed memfd.
                let mut default_arg = Vec::new();
                default_arg
                    .try_reserve(cur_path.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
                default_arg.extend_from_slice(cur_path.as_bytes());
                let (bound_arg, staged_new) = appraise_and_bind_script_arg(
                    &bytes,
                    match_path,
                    default_arg,
                    stage_ctx.as_mut().map(|(p, v)| (*p, &mut **v)),
                )?;
                cur_argv = reconstruct_argv_with_preserve(
                    matched.interpreter.as_bytes(),
                    None,
                    &bound_arg,
                    &cur_argv,
                    matched.preserve_argv0,
                )?;
                if let Some((_, ref mut pending)) = stage_ctx {
                    update_pending_script_indices(
                        pending,
                        staged_new,
                        false,
                        matched.preserve_argv0,
                    );
                }
                cur_path = matched.interpreter;
                continue;
            }
        }
        let prefix = bytes.prefix_slice(MAX_SHEBANG_LINE);
        if prefix.starts_with(b"\x7FELF") {
            break (bytes, canonical_path, file_handle); // ELF leaf
        }
        if !prefix.starts_with(b"#!") {
            // Not a shebang and not ELF — let load_elf_image reject it (ENOEXEC) inside the core,
            // after a single clean entry.
            break (bytes, canonical_path, file_handle);
        }
        depth += 1;
        if depth > MAX_SHEBANG_DEPTH {
            return Err(SyscallError::ELOOP);
        }
        let (interp, optarg) = parse_shebang_line(prefix)?;
        let interp_path = utf8_path(&interp)?;
        if interp_path.is_empty() || interp_path.len() > MAX_EXEC_PATH_LEN {
            return Err(SyscallError::EINVAL);
        }
        // Appraise each shebang script image and stage a private sealed memfd.
        let script_ima_path = canonical_path
            .as_deref()
            .filter(|p| !p.is_empty())
            .unwrap_or(cur_path.as_str());
        let mut default_arg = Vec::new();
        default_arg
            .try_reserve(cur_path.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        default_arg.extend_from_slice(cur_path.as_bytes());
        let (bound_arg, staged_new) = appraise_and_bind_script_arg(
            &bytes,
            script_ima_path,
            default_arg,
            stage_ctx.as_mut().map(|(p, v)| (*p, &mut **v)),
        )?;
        // argv = [interp, optarg?, bound_arg] ++ cur_argv[1..]; drop cur_argv[0].
        cur_argv = reconstruct_argv(&interp, optarg.as_deref(), &bound_arg, &cur_argv)?;
        if let Some((_, ref mut pending)) = stage_ctx {
            update_pending_script_indices(pending, staged_new, optarg.is_some(), false);
        }
        cur_path = interp_path; // next hop reads the interpreter file
                                // `bytes` drops here => at most one MAX_EXEC_IMAGE_SIZE buffer is live.
    };
    if any_non_readable && !elf_bytes.setid().non_readable {
        let mut s = elf_bytes.setid();
        s.non_readable = true;
        elf_bytes.set_setid(s);
    }
    Ok((elf_bytes, cur_argv, leaf_canonical_path, leaf_file_handle))
}

/// Pure self-test for the exec-disambiguation helpers. Covers the logic a
/// green boot cannot exercise: the `#!` shebang parser, argv reconstruction (the
/// re-enforced MAX_ARG_* caps + embedded-NUL rejection), the UTF-8 path
/// validator, and the comm-name basename truncation. A failure panics the boot
/// (caught by the serial "Test Summary" gate, not the make-test exit code).
pub fn run_exec_disambiguation_self_test() {
    // --- parse_shebang_line (Linux fs/binfmt_script.c semantics) ---
    let (i, a) = parse_shebang_line(b"#!/bin/sh\n").expect("shebang: simple");
    assert_eq!(i, b"/bin/sh".to_vec());
    assert_eq!(a, None);

    let (i, a) = parse_shebang_line(b"#!/bin/sh -x\n").expect("shebang: one arg");
    assert_eq!(i, b"/bin/sh".to_vec());
    assert_eq!(a, Some(b"-x".to_vec()));

    let (i, a) = parse_shebang_line(b"#!  /usr/bin/env python3\n").expect("shebang: env");
    assert_eq!(i, b"/usr/bin/env".to_vec());
    assert_eq!(a, Some(b"python3".to_vec()));

    // single argument keeps internal spaces, strips trailing blanks.
    let (i, a) = parse_shebang_line(b"#!/x  a b   \n").expect("shebang: internal space");
    assert_eq!(i, b"/x".to_vec());
    assert_eq!(a, Some(b"a b".to_vec()));

    assert!(parse_shebang_line(b"#!\n").is_err()); // empty interpreter
    assert!(parse_shebang_line(b"#!   \n").is_err()); // blanks-only interpreter
    assert!(parse_shebang_line(b"#!/bin/sh").is_err()); // no newline in window
    assert!(parse_shebang_line(b"#x\n").is_err()); // not a shebang
    assert!(parse_shebang_line(b"\x7FELF").is_err()); // ELF magic, not a shebang

    // --- reconstruct_argv ---
    let orig = alloc::vec![b"prog".to_vec(), b"a1".to_vec(), b"a2".to_vec()];
    let out = reconstruct_argv(b"/bin/sh", None, b"/script", &orig).expect("rebuild: basic");
    assert_eq!(
        out,
        alloc::vec![
            b"/bin/sh".to_vec(),
            b"/script".to_vec(),
            b"a1".to_vec(),
            b"a2".to_vec()
        ]
    );

    let out =
        reconstruct_argv(b"/bin/sh", Some(b"-x"), b"/script", &orig).expect("rebuild: optarg");
    assert_eq!(
        out,
        alloc::vec![
            b"/bin/sh".to_vec(),
            b"-x".to_vec(),
            b"/script".to_vec(),
            b"a1".to_vec(),
            b"a2".to_vec()
        ]
    );

    // empty original argv => no argv[0] drop, no tail (gap g9).
    let out = reconstruct_argv(b"/bin/sh", None, b"/script", &[]).expect("rebuild: empty orig");
    assert_eq!(out, alloc::vec![b"/bin/sh".to_vec(), b"/script".to_vec()]);

    // embedded NUL => EINVAL (gap g6).
    assert!(reconstruct_argv(b"/bin/sh", None, b"/scr\0ipt", &[]).is_err());
    // per-string cap (Codex Fix B) => E2BIG.
    let big = alloc::vec![b'a'; MAX_ARG_STRLEN + 1];
    assert!(reconstruct_argv(&big, None, b"/script", &[]).is_err());

    // --- utf8_path ---
    assert_eq!(utf8_path(b"/bin/sh").expect("utf8: ok"), "/bin/sh");
    assert!(utf8_path(&[0xff, 0xfe]).is_err());

    // --- exec_comm_name (basename, <=15 bytes, ASCII-sanitized) ---
    assert_eq!(exec_comm_name(b"/usr/bin/python3").as_str(), "python3");
    assert_eq!(exec_comm_name(b"noslash").as_str(), "noslash");
    assert_eq!(
        exec_comm_name(b"/a/abcdefghijklmnopqrstuvwxyz")
            .as_str()
            .len(),
        15
    );
    // non-printable / non-ASCII byte => '?' (never a lossy alloc or a panic).
    assert_eq!(exec_comm_name(&[b'/', 0xff, b'a']).as_str(), "?a");

    // --- R172-P6-F5: resolve_exec_chain (the shebang LOOP + ELOOP depth cap, mock-read) ---
    // The loop a green boot cannot exercise; driven by a fixed path->bytes mock (no VFS).
    let elf = || {
        crate::elf_loader::ExecImage::from_vec(alloc::vec![0x7Fu8, b'E', b'L', b'F', 0, 0, 0, 0])
    };
    let mk = |image: crate::elf_loader::ExecImage, canon: &str| ExecReadResult {
        image,
        canonical_path: Some(String::from(canon)),
        file_handle: None,
    };
    // (i) ELF leaf at hop 0 => bytes returned, argv untouched, canonical path preserved.
    {
        let argv = alloc::vec![b"prog".to_vec()];
        let (bytes, out, leaf, _handle) =
            resolve_exec_chain(String::from("/bin/elf"), argv.clone(), |_p| {
                Ok(mk(elf(), "/mnt/real/bin/elf"))
            })
            .expect("ELF leaf at hop 0");
        assert!(bytes.prefix_slice(8).starts_with(b"\x7FELF"));
        assert_eq!(out, argv, "ELF leaf must leave argv untouched");
        assert_eq!(leaf.as_deref(), Some("/mnt/real/bin/elf"));
    }
    // (ii) 4-deep #! chain terminating in ELF => Ok (depth == MAX_SHEBANG_DEPTH succeeds).
    {
        let read = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/s" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i1\n".to_vec()),
                    "/s",
                )),
                "/i1" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i2\n".to_vec()),
                    "/i1",
                )),
                "/i2" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i3\n".to_vec()),
                    "/i2",
                )),
                "/i3" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/elf\n".to_vec()),
                    "/i3",
                )),
                "/elf" => Ok(mk(elf(), "/real/elf")),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (_b, _a, leaf, _h) =
            resolve_exec_chain(String::from("/s"), alloc::vec![b"s".to_vec()], read)
                .expect("4-deep shebang chain (== MAX_SHEBANG_DEPTH) must succeed");
        assert_eq!(leaf.as_deref(), Some("/real/elf"));
    }
    // (iii) 5-deep #! chain exceeds the cap => ELOOP.
    {
        let read = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/s" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i1\n".to_vec()),
                    "/s",
                )),
                "/i1" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i2\n".to_vec()),
                    "/i1",
                )),
                "/i2" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i3\n".to_vec()),
                    "/i2",
                )),
                "/i3" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i4\n".to_vec()),
                    "/i3",
                )),
                "/i4" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/elf\n".to_vec()),
                    "/i4",
                )),
                "/elf" => Ok(mk(elf(), "/elf")),
                _ => Err(SyscallError::ENOENT),
            }
        };
        assert!(
            matches!(
                resolve_exec_chain(String::from("/s"), alloc::vec![b"s".to_vec()], read),
                Err(SyscallError::ELOOP)
            ),
            "5-deep shebang chain must ELOOP (depth > MAX_SHEBANG_DEPTH)"
        );
    }
    // (iv) a non-ELF, non-#! leaf returns its bytes (load_elf_image rejects later — must NOT loop).
    {
        let (bytes, _argv, leaf, _h) =
            resolve_exec_chain(String::from("/data"), alloc::vec![b"d".to_vec()], |_p| {
                Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"plain data".to_vec()),
                    "/data",
                ))
            })
            .expect("non-ELF non-#! leaf returns bytes");
        assert_eq!(bytes.prefix_slice(16), b"plain data");
        assert_eq!(leaf.as_deref(), Some("/data"));
    }
    // (v) argv reconstruction across one hop: /s (#!/i -a) with argv [s,x] => [/i,-a,/s,x].
    {
        let read = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/s" => Ok(mk(
                    crate::elf_loader::ExecImage::from_vec(b"#!/i -a\n".to_vec()),
                    "/s",
                )),
                "/i" => Ok(mk(elf(), "/mnt/bin/real-i")),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (_b, argv, leaf, _h) = resolve_exec_chain(
            String::from("/s"),
            alloc::vec![b"s".to_vec(), b"x".to_vec()],
            read,
        )
        .expect("one-hop argv reconstruction");
        assert_eq!(leaf.as_deref(), Some("/mnt/bin/real-i"));
        assert_eq!(
            argv,
            alloc::vec![
                b"/i".to_vec(),
                b"-a".to_vec(),
                b"/s".to_vec(),
                b"x".to_vec()
            ]
        );
    }
}

#[cfg(test)]
mod exec_exe_path_tests {
    use super::{check_combined_arg_env_budget, resolve_exec_chain};
    use crate::elf_loader::ExecImage;
    use crate::syscall::{ExecReadResult, SyscallError, MAX_ARG_TOTAL};
    use alloc::string::String;
    use alloc::vec::Vec;

    #[test]
    fn resolve_exec_chain_carries_canonical_vfs_leaf_path_across_shebangs() {
        let _serial = crate::HOSTED_IMA_MODE_TEST_LOCK.lock();
        let read = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/usr/bin/script" => Ok(ExecReadResult {
                    image: ExecImage::from_vec(b"#!/usr/bin/sh\n".to_vec()),
                    canonical_path: Some(String::from("/mnt/test/usr/bin/script")),
                    file_handle: None,
                }),
                "/usr/bin/sh" => Ok(ExecReadResult {
                    image: ExecImage::from_vec(alloc::vec![0x7Fu8, b'E', b'L', b'F', 0, 0, 0, 0]),
                    canonical_path: Some(String::from("/mnt/test/bin/busybox")),
                    file_handle: None,
                }),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (_img, argv, leaf, _handle) = resolve_exec_chain(
            String::from("/usr/bin/script"),
            alloc::vec![b"script".to_vec(), b"arg1".to_vec()],
            read,
        )
        .expect("shebang chain resolves to canonical leaf");
        assert_eq!(leaf.as_deref(), Some("/mnt/test/bin/busybox"));
        assert_eq!(
            argv,
            alloc::vec![
                b"/usr/bin/sh".to_vec(),
                b"/usr/bin/script".to_vec(),
                b"arg1".to_vec()
            ]
        );
    }

    #[test]
    fn combined_argv_and_envp_budget_enforces_256k_boundary_with_nuls() {
        // 160 KiB argv + 160 KiB envp (> 256 KiB combined) must fail with E2BIG.
        let half_over = alloc::vec![alloc::vec![b'a'; 16 * 1024 - 1]; 10]; // 10 * 16 KiB incl NULs = 160 KiB
        assert_eq!(
            check_combined_arg_env_budget(&half_over, &half_over),
            Err(SyscallError::E2BIG)
        );

        // Exact 256 KiB combined including NUL terminators: 16 * 8 KiB argv + 16 * 8 KiB envp.
        let chunk = alloc::vec![b'x'; 8 * 1024 - 1]; // 8191 + 1 NUL = 8192 B
        let argv: Vec<Vec<u8>> = alloc::vec![chunk.clone(); 16]; // 128 KiB
        let mut envp: Vec<Vec<u8>> = alloc::vec![chunk; 16]; // 128 KiB
        assert_eq!(
            check_combined_arg_env_budget(&argv, &envp),
            Ok(MAX_ARG_TOTAL)
        );

        // Adding a single extra empty string (+1 byte NUL) crosses 256 KiB -> E2BIG.
        envp.push(Vec::new());
        assert_eq!(
            check_combined_arg_env_budget(&argv, &envp),
            Err(SyscallError::E2BIG)
        );
    }

    /// Regression test for #443 / PR #853: `ExecPeakLease` sets `exec_peak_held`
    /// on creation and clears it on both `Drop` and `into_raw()`, and
    /// `ExecSpaceGuard::drop` clears `exec_loading_space` on rollback while
    /// preserving it when committed.
    #[test]
    fn exec_peak_lease_and_space_guard_lifecycle() {
        use super::{ExecPeakLease, ExecSpaceGuard};
        use alloc::sync::Arc;
        use core::sync::atomic::Ordering;

        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let proc = crate::process::Process::try_new_pcb(
            85301,
            1,
            crate::process::ProcessNameSnapshot::from_parts("exec-lease", ""),
            120,
        )
        .expect("exec lease pcb");
        assert!(!proc.lock().exec_peak_held.load(Ordering::Acquire));
        assert!(!proc.lock().is_cgroup_throttle_exempt());

        // 1. ExecPeakLease sets exec_peak_held on new() and clears on Drop.
        let peak1 = mm::TransientPeakGuard::try_acquire_detailed().expect("peak guard 1");
        let lease1 = ExecPeakLease::new(Arc::clone(&proc), peak1);
        assert!(proc.lock().exec_peak_held.load(Ordering::Acquire));
        assert!(proc.lock().is_cgroup_throttle_exempt());
        drop(lease1);
        assert!(!proc.lock().exec_peak_held.load(Ordering::Acquire));
        assert!(!proc.lock().is_cgroup_throttle_exempt());

        // 2. ExecPeakLease::into_raw() clears exec_peak_held while returning the guard.
        let peak2 = mm::TransientPeakGuard::try_acquire_detailed().expect("peak guard 2");
        let lease2 = ExecPeakLease::new(Arc::clone(&proc), peak2);
        assert!(proc.lock().exec_peak_held.load(Ordering::Acquire));
        let raw_guard = lease2.into_raw();
        assert!(
            !proc.lock().exec_peak_held.load(Ordering::Acquire),
            "into_raw() must clear exec_peak_held when transferring guard out of caller"
        );
        drop(raw_guard);

        // 3. Uncommitted ExecSpaceGuard::drop clears exec_loading_space and exec_pending_bytes
        //    and uncharges the staged cgroup memory charge.
        let cg_id = {
            let p = proc.lock();
            p.set_exec_loading_space(0x2000_0000);
            p.mm.lock().exec_pending_bytes = 8192;
            p.cgroup_id
        };
        assert_eq!(proc.lock().exec_loading_space(), 0x2000_0000);
        crate::cgroup::try_charge_memory(cg_id, 8192).expect("stage exec cgroup charge");
        {
            let mut rollback = ExecSpaceGuard::new(Arc::clone(&proc), 0, 0, 0, true);
            rollback.set_cgroup_charge(cg_id, 8192);
        }
        assert_eq!(
            proc.lock().exec_loading_space(),
            0,
            "uncommitted ExecSpaceGuard::drop must clear exec_loading_space"
        );
        assert_eq!(
            proc.lock().mm.lock().exec_pending_bytes,
            0,
            "uncommitted ExecSpaceGuard::drop must clear exec_pending_bytes"
        );

        // 4. Committed ExecSpaceGuard::drop leaves exec_loading_space untouched.
        proc.lock().set_exec_loading_space(0x3000_0000);
        {
            let mut committed = ExecSpaceGuard::new(Arc::clone(&proc), 0, 0, 0, true);
            committed.commit();
        }
        assert_eq!(proc.lock().exec_loading_space(), 0x3000_0000);
        proc.lock().clear_exec_loading_space();
    }

    /// Regression test for PR #524: `claim_exec_drain` returns `EBUSY` immediately
    /// while `ThreadGroup::is_seccomp_installing()`, and `exec_from_bytes` on
    /// `ExecEntry::Handoff` early error drops `ExecDrainGuard` so `EXEC_DRAIN`
    /// is never leaked.
    #[test]
    fn claim_exec_drain_returns_ebusy_while_seccomp_installing_and_handoff_early_return_drops_guard(
    ) {
        use super::{claim_exec_drain, exec_from_bytes, ExecEntry};
        use alloc::sync::Arc;

        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = crate::process::reserve_test_pids::<1>();
        struct Cleanup {
            pid: crate::process::ProcessId,
            saved_pid: Option<crate::process::ProcessId>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                let taken = {
                    let mut table = crate::process::PROCESS_TABLE.lock();
                    table.get_mut(self.pid).and_then(Option::take)
                };
                drop(taken);
            }
        }
        let saved_pid = crate::process::current_pid();
        let _cleanup = Cleanup { pid, saved_pid };

        let proc = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("exec-drain", ""),
            120,
        )
        .expect("exec drain pcb");
        let group = Arc::clone(&proc.lock().thread_group);
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let prev = table[pid].replace(Arc::clone(&proc));
            drop(prev);
        }
        crate::process::set_current_pid(Some(pid));

        // 1. While seccomp TSYNC install holds the gate, `claim_exec_drain` fails fast with EBUSY.
        assert!(group.try_begin_seccomp_install());
        assert!(group.is_seccomp_installing());
        assert_eq!(
            claim_exec_drain(&group, pid).err(),
            Some(SyscallError::EBUSY)
        );
        group.end_seccomp_install();
        assert!(!group.is_seccomp_installing());

        // Once seccomp install finishes, `claim_exec_drain` acquires the guard,
        // blocks seccomp install while live, and releases on Drop.
        let guard = claim_exec_drain(&group, pid).expect("claim_exec_drain succeeds");
        assert!(group.exec_draining());
        assert!(!group.try_begin_seccomp_install());
        drop(guard);
        assert!(!group.exec_draining());
        assert!(group.try_begin_seccomp_install());
        group.end_seccomp_install();

        // 2. `exec_from_bytes` with `ExecEntry::Handoff` owns the caller's
        //    pre-acquired `EXEC_DRAIN` claim and MUST release it via
        //    `ExecDrainGuard` on any early error (missing syscall frame -> EINVAL).
        assert!(group.try_begin_exec_drain());
        assert!(group.exec_draining());
        let res = exec_from_bytes(
            Arc::clone(&proc),
            ExecImage::from_vec(Vec::new()),
            Vec::new(),
            Vec::new(),
            b"/bin/handoff-test".to_vec(),
            None,
            Vec::new(),
            ExecEntry::Handoff {
                interp_data: None,
                former_tid: pid,
                former_tid_in_tracer_ns: None,
            },
        );
        assert_eq!(res, Err(SyscallError::EINVAL));
        assert!(
            !group.exec_draining(),
            "exec_from_bytes Handoff early return must drop ExecDrainGuard"
        );
        assert!(
            group.try_begin_seccomp_install(),
            "thread group must reopen for seccomp install after Handoff early error"
        );
        group.end_seccomp_install();
    }

    /// Regression test for `vfs-core-19` (`audit-464`): `ExecSetid::non_readable`
    /// propagates across `#!` shebang / interpreter hops and causes
    /// `apply_exec_access` + `commit_exec_memory_space_swap` to mark the
    /// post-exec process non-dumpable (`dumpable == false`) even when there is
    /// no setuid/setgid transition (`AT_SECURE == false`).
    #[test]
    fn exec_non_readable_propagates_across_shebang_and_marks_mm_nondumpable() {
        use super::{compute_exec_setid_transition, exec_nondumpable_for_images};
        use crate::elf_loader::ExecSetid;
        use crate::process::{
            commit_exec_memory_space_swap, insert_process_for_test, remove_process_for_test,
            reserve_test_pids, MmLock, MmState, Process, ProcessArc, ProcessId,
            ProcessNameSnapshot, DEFAULT_MMAP_BASE,
        };
        use alloc::sync::Arc;

        let _ima_serial = crate::HOSTED_IMA_MODE_TEST_LOCK.lock();
        let _cpu_serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let make_image = |bytes: &[u8], non_readable: bool| {
            let mut img = ExecImage::from_vec(bytes.to_vec());
            img.set_setid(ExecSetid {
                setuid: None,
                setgid: None,
                non_readable,
            });
            img
        };

        // 1. Single-hop `#!` script with `non_readable == true` (e.g. mode 0711)
        //    invoking a world-readable ELF interpreter propagates `non_readable`
        //    onto the resolved ELF image.
        let read_nonreadable_script = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/usr/bin/secret.sh" => Ok(ExecReadResult {
                    image: make_image(b"#!/usr/bin/sh\n", true),
                    canonical_path: Some(String::from("/usr/bin/secret.sh")),
                    file_handle: None,
                }),
                "/usr/bin/sh" => Ok(ExecReadResult {
                    image: make_image(b"\x7FELF\x02\x01\x01\x00", false),
                    canonical_path: Some(String::from("/usr/bin/sh")),
                    file_handle: None,
                }),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (resolved_from_script, _, _, _) = resolve_exec_chain(
            String::from("/usr/bin/secret.sh"),
            alloc::vec![b"secret.sh".to_vec()],
            read_nonreadable_script,
        )
        .expect("shebang chain with non-readable script resolves");
        assert!(
            resolved_from_script.setid().non_readable,
            "non_readable must propagate from 0711 shebang script to resolved ELF interpreter"
        );

        // 2. Multi-hop `#!` chain with a non-readable intermediate hop also
        //    propagates `non_readable == true` to the final readable ELF leaf.
        let read_multi_hop = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/s0" => Ok(ExecReadResult {
                    image: make_image(b"#!/s1\n", false),
                    canonical_path: Some(String::from("/s0")),
                    file_handle: None,
                }),
                "/s1" => Ok(ExecReadResult {
                    image: make_image(b"#!/elf\n", true),
                    canonical_path: Some(String::from("/s1")),
                    file_handle: None,
                }),
                "/elf" => Ok(ExecReadResult {
                    image: make_image(b"\x7FELF\x02\x01\x01\x00", false),
                    canonical_path: Some(String::from("/elf")),
                    file_handle: None,
                }),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (resolved_multi, _, _, _) = resolve_exec_chain(
            String::from("/s0"),
            alloc::vec![b"s0".to_vec()],
            read_multi_hop,
        )
        .expect("multi-hop shebang chain resolves");
        assert!(
            resolved_multi.setid().non_readable,
            "non_readable must propagate across intermediate shebang hops"
        );

        // 3. Control: all-readable shebang chain keeps `non_readable == false`.
        let read_all_readable = |p: &str| -> Result<ExecReadResult, SyscallError> {
            match p {
                "/pub.sh" => Ok(ExecReadResult {
                    image: make_image(b"#!/usr/bin/sh\n", false),
                    canonical_path: Some(String::from("/pub.sh")),
                    file_handle: None,
                }),
                "/usr/bin/sh" => Ok(ExecReadResult {
                    image: make_image(b"\x7FELF\x02\x01\x01\x00", false),
                    canonical_path: Some(String::from("/usr/bin/sh")),
                    file_handle: None,
                }),
                _ => Err(SyscallError::ENOENT),
            }
        };
        let (resolved_readable, _, _, _) = resolve_exec_chain(
            String::from("/pub.sh"),
            alloc::vec![b"pub.sh".to_vec()],
            read_all_readable,
        )
        .expect("all-readable shebang chain resolves");
        assert!(!resolved_readable.setid().non_readable);

        // 4. Non-setid exec (`at_secure == false`): `exec_nondumpable_for_images`
        //    must return `true` when either the resolved ELF (including propagated
        //    shebang `non_readable`) or its `PT_INTERP` dynamic linker is
        //    non-readable, and `false` when both are readable.
        let (stack_creds, pending_creds) =
            compute_exec_setid_transition(1000, 1000, 1000, 1000, None, None, false);
        assert!(!stack_creds.at_secure);
        assert!(pending_creds.is_none());

        let nondumpable_from_shebang =
            exec_nondumpable_for_images(stack_creds.at_secure, resolved_from_script.setid(), None);
        assert!(nondumpable_from_shebang);

        let nonreadable_pt_interp = ExecSetid {
            setuid: None,
            setgid: None,
            non_readable: true,
        };
        assert!(
            exec_nondumpable_for_images(
                stack_creds.at_secure,
                resolved_readable.setid(),
                Some(nonreadable_pt_interp),
            ),
            "non-readable PT_INTERP must also mark exec non-dumpable"
        );
        assert!(!exec_nondumpable_for_images(
            stack_creds.at_secure,
            resolved_readable.setid(),
            Some(ExecSetid::default()),
        ));

        // 5. Commit through `commit_exec_memory_space_swap` (standalone path)
        //    and `MmState::apply_exec_access` + `commit_exec_memory_space_swap`
        //    (detached vfork path), verifying `dumpable == false`.
        let [pid] = reserve_test_pids::<1>();
        let proc_arc =
            Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("exec-nr", ""), 10)
                .expect("test PCB");
        insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Cleanup(ProcessId, ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                remove_process_for_test(self.0, &self.1);
            }
        }
        let _cleanup = Cleanup(pid, Arc::clone(&proc_arc));

        assert!(
            proc_arc.lock().mm.lock().dumpable,
            "fresh PCB must start dumpable"
        );
        let rev_before = proc_arc.lock().thread_group.perf_exec_revocation_gen();

        // 5a. Standalone exec commit with `nondumpable_from_shebang == true`.
        let (_, _, _, _, _, perf_detach) = commit_exec_memory_space_swap(
            pid,
            &proc_arc,
            0x0000_0000_0010_0000,
            0,
            nondumpable_from_shebang,
            None,
        );
        assert!(
            !proc_arc.lock().mm.lock().dumpable,
            "standalone exec commit with ExecSetid::non_readable must clear mm.dumpable"
        );
        assert!(perf_detach.revoked_unpriv);
        assert!(proc_arc.lock().thread_group.perf_exec_revocation_gen() > rev_before);

        // 5b. Control: subsequent readable exec restores `dumpable == true`.
        let readable_nondumpable =
            exec_nondumpable_for_images(stack_creds.at_secure, resolved_readable.setid(), None);
        assert!(!readable_nondumpable);
        let (_, _, _, _, _, perf_detach_readable) = commit_exec_memory_space_swap(
            pid,
            &proc_arc,
            0x0000_0000_0020_0000,
            0,
            readable_nondumpable,
            None,
        );
        assert!(
            proc_arc.lock().mm.lock().dumpable,
            "readable non-setid exec must restore mm.dumpable == true"
        );
        assert!(!perf_detach_readable.revoked_unpriv);

        // 5c. Detached vfork path: `apply_exec_access` on the detached private
        //     `MmState` marks the child non-dumpable while preserving the
        //     shared vfork parent `MmState` as dumpable.
        let parent_mm = Arc::clone(&proc_arc.lock().mm);
        assert!(parent_mm.lock().dumpable);
        let mm_bytes = mm::arc_charge_bytes::<MmLock>().expect("arc charge bytes");
        let mm_res =
            mm::try_reserve_heap(mm::HeapClass::CoreProcess, mm_bytes).expect("reserve mm");
        let new_mm = Arc::try_new(MmLock::new(MmState::new(DEFAULT_MMAP_BASE))).expect("new mm");
        {
            let exec_user_ns = Arc::clone(&proc_arc.lock().user_ns);
            new_mm
                .lock()
                .apply_exec_access(nondumpable_from_shebang, &exec_user_ns);
        }
        let (_, _, _, owned_old_mm, _, perf_detach_vfork) = commit_exec_memory_space_swap(
            pid,
            &proc_arc,
            0x0000_0000_0030_0000,
            0,
            nondumpable_from_shebang,
            Some((new_mm, mm_res)),
        );
        drop(owned_old_mm);
        assert!(
            !proc_arc.lock().mm.lock().dumpable,
            "vfork-detached exec with ExecSetid::non_readable must mark child mm non-dumpable"
        );
        assert!(
            parent_mm.lock().dumpable,
            "vfork parent mm must remain dumpable after child non-readable exec"
        );
        assert!(perf_detach_vfork.revoked_unpriv);
    }
}
