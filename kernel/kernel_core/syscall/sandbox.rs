//! Syscall family module: `seccomp` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// Seccomp/Prctl 系统调用
// ============================================================================

// Helper functions to manage seccomp installation state
//
// These functions set/clear the `seccomp_installing` flag to prevent TOCTOU
// race conditions between seccomp filter installation and thread creation.
// The flag must be manually cleared after installation completes or on error.

/// Convert seccomp error to syscall error
pub(super) fn seccomp_error_to_syscall(err: seccomp::SeccompError) -> SyscallError {
    match err {
        seccomp::SeccompError::Fault => SyscallError::EFAULT,
        seccomp::SeccompError::NotPermitted => SyscallError::EPERM,
        seccomp::SeccompError::ProgramTooLong => SyscallError::E2BIG,
        seccomp::SeccompError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::EINVAL,
    }
}

/// Decode user-space action code to SeccompAction
pub(super) fn decode_user_action(
    code: u32,
    aux: u64,
) -> Result<seccomp::SeccompAction, SyscallError> {
    match code {
        SECCOMP_USER_ACTION_ALLOW => Ok(seccomp::SeccompAction::Allow),
        SECCOMP_USER_ACTION_LOG => Ok(seccomp::SeccompAction::Log),
        SECCOMP_USER_ACTION_ERRNO => {
            const MAX_ERRNO: u64 = 4095;
            if aux == 0 || aux > MAX_ERRNO {
                return Err(SyscallError::EINVAL);
            }
            Ok(seccomp::SeccompAction::Errno(aux as i32))
        }
        SECCOMP_USER_ACTION_TRAP => Ok(seccomp::SeccompAction::Trap(aux as u16)),
        SECCOMP_USER_ACTION_KILL => Ok(seccomp::SeccompAction::Kill),
        _ => Err(SyscallError::EINVAL),
    }
}

/// Convert u64 to u8 with bounds check
#[inline]
pub(super) fn to_u8_checked(val: u64) -> Result<u8, SyscallError> {
    if val > u8::MAX as u64 {
        return Err(SyscallError::EINVAL);
    }
    Ok(val as u8)
}

// Validate shift amounts at translation time to prevent
// arithmetic overflow in overflow-checked kernel builds. Shr(64..=255)
// would panic in debug/checked builds when executing `acc >>= shift` with
// a 64-bit accumulator. The semantic constraint is 0..=63, not just u8 range.
/// Convert u64 to shift amount (0..=63) with semantic validation
#[inline]
pub(super) fn to_shift_amount_checked(val: u64) -> Result<u8, SyscallError> {
    if val > 63 {
        return Err(SyscallError::EINVAL);
    }
    Ok(val as u8)
}

/// Translate user-space instruction to kernel SeccompInsn
pub(super) fn translate_user_insn(
    insn: &UserSeccompInsn,
) -> Result<seccomp::SeccompInsn, SyscallError> {
    match insn.op {
        SECCOMP_USER_OP_LD_NR => Ok(seccomp::SeccompInsn::LdSyscallNr),
        SECCOMP_USER_OP_LD_ARG => {
            let idx = to_u8_checked(insn.arg0)?;
            if idx >= 6 {
                return Err(SyscallError::EINVAL);
            }
            Ok(seccomp::SeccompInsn::LdArg(idx))
        }
        SECCOMP_USER_OP_LD_CONST => Ok(seccomp::SeccompInsn::LdConst(insn.arg0)),
        SECCOMP_USER_OP_AND => Ok(seccomp::SeccompInsn::And(insn.arg0)),
        SECCOMP_USER_OP_OR => Ok(seccomp::SeccompInsn::Or(insn.arg0)),
        SECCOMP_USER_OP_SHR => Ok(seccomp::SeccompInsn::Shr(to_shift_amount_checked(
            insn.arg0,
        )?)),
        SECCOMP_USER_OP_JMP_EQ => Ok(seccomp::SeccompInsn::JmpEq(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP_NE => Ok(seccomp::SeccompInsn::JmpNe(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP_LT => Ok(seccomp::SeccompInsn::JmpLt(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP_LE => Ok(seccomp::SeccompInsn::JmpLe(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP_GT => Ok(seccomp::SeccompInsn::JmpGt(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP_GE => Ok(seccomp::SeccompInsn::JmpGe(
            insn.arg0,
            to_u8_checked(insn.arg1)?,
            to_u8_checked(insn.arg2)?,
        )),
        SECCOMP_USER_OP_JMP => Ok(seccomp::SeccompInsn::Jmp(to_u8_checked(insn.arg0)?)),
        SECCOMP_USER_OP_RET => {
            let code = u32::try_from(insn.arg0).map_err(|_| SyscallError::EINVAL)?;
            let action = decode_user_action(code, insn.arg1)?;
            Ok(seccomp::SeccompInsn::Ret(action))
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Load a standard Linux `struct sock_fprog` cBPF filter from a 16-byte user header.
///
/// Reserves `HeapClass::CoreProcess` capacity up front via
/// [`seccomp::SeccompFilter::new_linux_cbpf_from_reader`] and copies directly into
/// the single admitted backing buffer (zero uncharged heap, zero duplicate 32 KiB copy).
fn try_load_linux_cbpf_filter(
    raw_hdr: &[u8; 16],
    filter_flags: seccomp::SeccompFlags,
) -> Result<seccomp::SeccompFilter, SyscallError> {
    let len = u16::from_ne_bytes([raw_hdr[0], raw_hdr[1]]) as usize;
    let insn_ptr = u64::from_ne_bytes([
        raw_hdr[8],
        raw_hdr[9],
        raw_hdr[10],
        raw_hdr[11],
        raw_hdr[12],
        raw_hdr[13],
        raw_hdr[14],
        raw_hdr[15],
    ]) as *const seccomp::LinuxSockFilter;
    if len == 0 || len > seccomp::LINUX_BPF_MAXINSNS {
        return Err(SyscallError::EINVAL);
    }
    if insn_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let insn_size = mem::size_of::<seccomp::LinuxSockFilter>();
    let total = insn_size.checked_mul(len).ok_or(SyscallError::EFAULT)?;
    validate_user_ptr(insn_ptr as *const u8, total)?;

    seccomp::SeccompFilter::new_linux_cbpf_from_reader(len, filter_flags, |dst| {
        // lint-repr-c-copy: allow (no-padding: LinuxSockFilter {u16,u8,u8,u32} = 8 bytes; user→kernel)
        let dst_bytes =
            unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, total) };
        copy_from_user(dst_bytes, insn_ptr as *const u8).map_err(|_| seccomp::SeccompError::Fault)
    })
    .map_err(seccomp_error_to_syscall)
}

/// Try to load a legacy Nilix `UserSeccompProg` (32-byte `UserSeccompInsn` entries).
///
/// Enforces strict structural checks (`_padding == [0; 7]` on every instruction,
/// valid `op <= SECCOMP_USER_OP_RET`, valid final `RET`) so random Linux cBPF
/// bytecode cannot accidentally validate as a legacy Nilix program.
fn try_load_legacy_nilix_filter(
    prog: &UserSeccompProg,
    filter_flags: seccomp::SeccompFlags,
) -> Result<seccomp::SeccompFilter, SyscallError> {
    let len = prog.len as usize;
    if len == 0 || len > seccomp::MAX_INSNS {
        return Err(SyscallError::EINVAL);
    }
    let insn_ptr = prog.filter as *const UserSeccompInsn;
    if insn_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let insn_size = mem::size_of::<UserSeccompInsn>();
    let total = insn_size.checked_mul(len).ok_or(SyscallError::EFAULT)?;
    validate_user_ptr(insn_ptr as *const u8, total)?;

    let mut raw_insns = [UserSeccompInsn::default(); seccomp::MAX_INSNS];
    // lint-repr-c-copy: allow (explicit [u8; 7] padding in UserSeccompInsn = 32 bytes; user→kernel)
    let raw_bytes =
        unsafe { core::slice::from_raw_parts_mut(raw_insns.as_mut_ptr() as *mut u8, total) };
    copy_from_user(raw_bytes, insn_ptr as *const u8)?;

    for insn in &raw_insns[..len] {
        if insn._padding != [0u8; 7] {
            return Err(SyscallError::EINVAL);
        }
    }

    let default_action = decode_user_action(prog.default_action, 0)?;

    let mut program = [seccomp::SeccompInsn::Ret(seccomp::SeccompAction::Kill); seccomp::MAX_INSNS];
    for (slot, insn) in program[..len].iter_mut().zip(raw_insns[..len].iter()) {
        *slot = translate_user_insn(insn)?;
    }

    seccomp::SeccompFilter::new_from_slice(&program[..len], default_action, filter_flags)
        .map_err(seccomp_error_to_syscall)
}

/// Load and validate a seccomp filter from userspace (supports both standard Linux
/// `struct sock_fprog` cBPF bytecode and Nilix legacy `UserSeccompProg`).
pub(super) fn load_user_seccomp_filter(
    flags: u32,
    args: u64,
) -> Result<seccomp::SeccompFilter, SyscallError> {
    let filter_flags = seccomp::SeccompFlags::from_bits(flags).ok_or(SyscallError::EINVAL)?;
    // Linux `kernel/seccomp.c:seccomp_set_mode_filter` flag combination rules:
    // - TSYNC_ESRCH requires TSYNC.
    // - NEW_LISTENER + TSYNC requires TSYNC_ESRCH (avoids ambiguous positive FD vs TID return).
    // - WAIT_KILLABLE_RECV requires NEW_LISTENER.
    if filter_flags.contains(seccomp::SeccompFlags::TSYNC_ESRCH)
        && !filter_flags.contains(seccomp::SeccompFlags::TSYNC)
    {
        return Err(SyscallError::EINVAL);
    }
    if filter_flags.contains(seccomp::SeccompFlags::NEW_LISTENER)
        && filter_flags.contains(seccomp::SeccompFlags::TSYNC)
        && !filter_flags.contains(seccomp::SeccompFlags::TSYNC_ESRCH)
    {
        return Err(SyscallError::EINVAL);
    }
    if filter_flags.contains(seccomp::SeccompFlags::WAIT_KILLABLE_RECV)
        && !filter_flags.contains(seccomp::SeccompFlags::NEW_LISTENER)
    {
        return Err(SyscallError::EINVAL);
    }

    // Read 16-byte program header from userspace (shared size by UserSeccompProg & Linux sock_fprog).
    let mut raw_hdr = [0u8; 16];
    copy_from_user(&mut raw_hdr, args as *const u8)?;

    let mut prog = UserSeccompProg::default();
    // lint-repr-c-copy: allow (no-padding: UserSeccompProg {u32,u32,u64} = 16 bytes; user→kernel)
    let prog_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut prog as *mut _ as *mut u8,
            mem::size_of::<UserSeccompProg>(),
        )
    };
    prog_bytes.copy_from_slice(&raw_hdr);

    // Note: in Linux `struct sock_fprog { u16 len; pad[6]; struct sock_filter *filter; }`,
    // bytes 2..8 are uninitialized stack padding and `len` can be up to BPF_MAXINSNS (4096).
    // If the header cannot be a valid Nilix UserSeccompProg (len > 64 or default_action > 4),
    // parse strictly as Linux `struct sock_fprog` and return its exact error.
    let could_be_legacy_nilix = prog.len > 0
        && prog.len <= seccomp::MAX_INSNS as u32
        && prog.default_action <= SECCOMP_USER_ACTION_KILL;
    if !could_be_legacy_nilix {
        return try_load_linux_cbpf_filter(&raw_hdr, filter_flags);
    }

    // Header fits both formats (`1 <= len <= 64`, `default_action <= 4`).
    // Try strictly-validated legacy `UserSeccompProg` first (requires `_padding == [0; 7]`
    // on all `len` 32-byte entries, valid `op <= 13`, and final `RET`), so 5-insn legacy
    // `[LD_NR, JMP_EQ, ...]` filters with `default_action == ALLOW (0)` are never
    // misparsed as 4x `LD_IMM(0)` + `RET_K(0)`. On any failure (including short buffers
    // or Linux cBPF opcodes like `0x20 > 13`), fall through to standard Linux cBPF so
    // Linux callers always observe the exact cBPF error (`EINVAL`/`EFAULT`/`ENOMEM`).
    if let Ok(filter) = try_load_legacy_nilix_filter(&prog, filter_flags) {
        return Ok(filter);
    }
    try_load_linux_cbpf_filter(&raw_hdr, filter_flags)
}

/// Get current seccomp mode for PR_GET_SECCOMP
// Cache strict_filter ID to avoid heap allocation on every
// PR_GET_SECCOMP call. Computed once on first use.
pub(super) fn current_seccomp_mode(state: &seccomp::SeccompState) -> usize {
    if state.filter_count() == 0 {
        return SECCOMP_MODE_DISABLED;
    }

    let strict_id = seccomp::strict_filter_id();
    if state.single_filter_id() == Some(strict_id) {
        return SECCOMP_MODE_STRICT;
    }

    SECCOMP_MODE_FILTER
}

/// sys_seccomp - Install seccomp filter or strict mode
///
/// # Arguments
/// * `op` - Operation (SECCOMP_SET_MODE_STRICT or SECCOMP_SET_MODE_FILTER)
/// * `flags` - Filter flags (SeccompFlags bits)
/// * `args` - For FILTER mode, pointer to UserSeccompProg
///
/// # Security
/// - Filters can only be added, never removed (one-way sandboxing)
/// - Installing a filter automatically sets no_new_privs
/// - Filters are inherited across fork/clone
pub(super) fn sys_seccomp(op: u32, flags: u32, args: u64) -> SyscallResult {
    match op {
        SECCOMP_SET_MODE_STRICT => {
            // Strict mode requires no flags or args
            if flags != 0 || args != 0 {
                return Err(SyscallError::EINVAL);
            }

            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

            // Reject STRICT mode in multi-threaded processes or when
            // CLONE_VM siblings exist. Without this, only the calling thread is
            // sandboxed while other threads sharing the address space retain full
            // syscall access — defeating the purpose of strict sandboxing.
            //
            // Lock ordering: read tgid/memory_space under process lock, drop it,
            // then call thread_group_size/non_thread_group_vm_share_count (which
            // Acquire exclusive thread-group seccomp installation ownership BEFORE
            // counting threads/siblings so no sibling can race `clone(CLONE_THREAD|CLONE_VM)`
            // across the snapshot->install window.
            struct ThreadGroupSeccompGuard(Arc<crate::process::ThreadGroup>);
            impl Drop for ThreadGroupSeccompGuard {
                fn drop(&mut self) {
                    self.0.end_seccomp_install();
                }
            }

            // Read tgid/memory_space/thread_group under process lock, then drop
            // before calling thread_group_size/non_thread_group_vm_share_count (which
            // acquire PROCESS_TABLE lock). PROCESS_TABLE → Process ordering preserved.
            let (tgid, memory_space, thread_group) = {
                let proc = proc_arc.lock();
                // Check if another thread is already installing
                if proc.seccomp_installing {
                    return Err(SyscallError::EBUSY);
                }
                (proc.tgid, proc.memory_space, Arc::clone(&proc.thread_group))
            }; // Process lock dropped

            if !thread_group.try_begin_seccomp_install() {
                return Err(SyscallError::EBUSY);
            }
            let _tg_seccomp_guard = ThreadGroupSeccompGuard(thread_group);

            let thread_count = crate::process::thread_group_size(tgid);
            if thread_count > 1 {
                klog_ratelimited!(
                    Warn,
                    "[sys_seccomp] PID={} STRICT mode REJECTED: threads={} (multi-threaded)",
                    pid,
                    thread_count
                );
                return Err(SyscallError::EPERM);
            }

            let pure_vm_siblings =
                crate::process::non_thread_group_vm_share_count(memory_space, tgid);
            if pure_vm_siblings > 0 {
                klog_ratelimited!(
                    Warn,
                    "[sys_seccomp] PID={} STRICT mode REJECTED: {} CLONE_VM siblings",
                    pid,
                    pure_vm_siblings
                );
                return Err(SyscallError::EPERM);
            }

            let filter = seccomp::try_strict_filter().map_err(seccomp_error_to_syscall)?;
            let prepared_filter = seccomp::PreparedSeccompFilter::try_new(filter)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut proc = {
                let mut attempts = 0usize;
                loop {
                    let guard = proc_arc.lock();
                    if guard.seccomp_installing {
                        return Err(SyscallError::EBUSY);
                    }
                    match crate::process::try_seccomp_isolation_recount_holding(
                        pid,
                        guard.tgid,
                        guard.memory_space,
                    ) {
                        Some((threads, vm_siblings)) if threads <= 1 && vm_siblings == 0 => {
                            break guard;
                        }
                        Some(_) => return Err(SyscallError::EPERM),
                        None => {
                            drop(guard);
                            attempts += 1;
                            if attempts >= 32 {
                                return Err(SyscallError::EBUSY);
                            }
                            crate::scheduler_hook::force_reschedule();
                        }
                    }
                }
            };

            if proc.seccomp_generation == u64::MAX {
                return Err(SyscallError::EOVERFLOW);
            }

            // Mark installation in progress
            proc.seccomp_installing = true;

            // failure-atomic install — run try_add_prepared FIRST and drop any
            // rejected PreparedSeccompFilter or previous chain snapshot strictly
            // OUTSIDE `proc` lock.
            let prev_chain = match proc.seccomp_state.try_add_prepared(prepared_filter) {
                Ok(prev) => prev,
                Err(rejected) => {
                    proc.seccomp_installing = false;
                    drop(proc);
                    drop(rejected);
                    return Err(SyscallError::ENOMEM);
                }
            };

            // Installing any filter sets no_new_privs (sticky, one-way)
            proc.seccomp_state.no_new_privs = true;
            // Issue #109 §4.1: publish active seccomp flag (Release) AFTER the
            // filter is installed and BEFORE releasing the PCB lock.
            proc.sync_seccomp_or_pledge_flag();

            // Publish the new committed filter revision before the
            // installing flag is cleared.
            proc.seccomp_generation += 1;

            // Mark installation complete
            proc.seccomp_installing = false;
            drop(proc);
            drop(prev_chain);

            klog!(Info, "[sys_seccomp] PID={} installed STRICT mode", pid);
            Ok(0)
        }
        SECCOMP_SET_MODE_FILTER => {
            // Load and validate the filter from userspace
            let mut filter = load_user_seccomp_filter(flags, args)?;
            let new_listener = filter.flags().contains(seccomp::SeccompFlags::NEW_LISTENER);
            let tsync_requested = filter.flags().contains(seccomp::SeccompFlags::TSYNC);
            let tsync_esrch = filter.flags().contains(seccomp::SeccompFlags::TSYNC_ESRCH);
            let wait_killable_recv = filter
                .flags()
                .contains(seccomp::SeccompFlags::WAIT_KILLABLE_RECV);

            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;

            // Acquire exclusive thread-group seccomp installation ownership BEFORE
            // counting threads or snapshotting `tsync_siblings` and hold it until
            // ALL sibling threads are synchronized (or rolled back) and any listener
            // FD is published. Linearizes with `sys_clone`'s `PROCESS_TABLE` and
            // `parent_arc` gates so no sibling thread can spawn an unfiltered child.
            struct ThreadGroupSeccompGuard(Arc<crate::process::ThreadGroup>);
            impl Drop for ThreadGroupSeccompGuard {
                fn drop(&mut self) {
                    self.0.end_seccomp_install();
                }
            }

            // Read tgid/memory_space/thread_group under process lock, then drop
            // before calling thread_group_size/non_thread_group_vm_share_count
            // (which acquire PROCESS_TABLE lock). Holding process lock while
            // calling those helpers is a latent self-deadlock: the helpers
            // iterate PROCESS_TABLE and lock each Process entry, including
            // the caller's own entry → spin forever.
            let (tgid, memory_space, caller_has_listener, thread_group) = {
                let proc = proc_arc.lock();
                // Check if another thread is already installing
                if proc.seccomp_installing {
                    return Err(SyscallError::EBUSY);
                }
                let has_listener = new_listener
                    && proc
                        .seccomp_state
                        .has_live_listener(crate::seccomp_notif::is_listener_live);
                (
                    proc.tgid,
                    proc.memory_space,
                    has_listener,
                    Arc::clone(&proc.thread_group),
                )
            }; // Process lock dropped

            if caller_has_listener {
                return Err(SyscallError::EBUSY);
            }

            if !thread_group.try_begin_seccomp_install() {
                return Err(SyscallError::EBUSY);
            }
            let _tg_seccomp_guard = ThreadGroupSeccompGuard(thread_group);

            // Reject seccomp in multi-threaded processes without TSYNC
            // Correctly distinguish CLONE_THREAD vs pure CLONE_VM siblings.
            // - CLONE_THREAD siblings (same tgid) can be synchronized with TSYNC
            // - Pure CLONE_VM siblings (different tgid) cannot be synchronized with TSYNC
            let thread_count = crate::process::thread_group_size(tgid);
            let pure_vm_siblings =
                crate::process::non_thread_group_vm_share_count(memory_space, tgid);

            // Reject if multi-threaded without TSYNC (partial sandboxing)
            if thread_count > 1 && !tsync_requested {
                klog_ratelimited!(
                    Warn,
                    "[sys_seccomp] PID={} REJECTED: threads={} without TSYNC",
                    pid,
                    thread_count
                );
                return Err(SyscallError::EPERM);
            }

            // If pure CLONE_VM siblings exist, reject regardless of TSYNC.
            // TSYNC only synchronizes CLONE_THREAD siblings (same tgid), not CLONE_VM processes.
            if pure_vm_siblings > 0 {
                klog_ratelimited!(Warn,
                    "[sys_seccomp] PID={} REJECTED: {} CLONE_VM siblings (different tgid) present; \
                    seccomp cannot secure shared address space",
                    pid, pure_vm_siblings
                );
                return Err(SyscallError::EBUSY);
            }

            // Collect live sibling thread arcs BEFORE acquiring caller PCB lock
            // (preserving PROCESS_TABLE -> Process lock order, never nesting two PCB locks).
            let tsync_siblings = if tsync_requested {
                Some(
                    crate::process::collect_thread_group_siblings(tgid, pid)
                        .map_err(|_| SyscallError::ENOMEM)?,
                )
            } else {
                None
            };

            // If TSYNC is requested, snapshot caller's current filter chain and pre-check
            // every sibling individually (zero nested PCB locks).
            if let Some(ref siblings) = tsync_siblings {
                let caller_pre = {
                    let proc = proc_arc.lock();
                    if proc.seccomp_installing {
                        return Err(SyscallError::EBUSY);
                    }
                    proc.seccomp_state
                        .try_clone()
                        .map_err(|_| SyscallError::ENOMEM)?
                };
                for sib_arc in siblings.as_slice() {
                    let sib = sib_arc.lock();
                    if sib.seccomp_installing {
                        return Err(SyscallError::EBUSY);
                    }
                    if new_listener
                        && sib
                            .seccomp_state
                            .has_live_listener(crate::seccomp_notif::is_listener_live)
                    {
                        return Err(SyscallError::EBUSY);
                    }
                    if !sib.seccomp_state.is_ancestor_of(&caller_pre) {
                        if tsync_esrch {
                            return Err(SyscallError::ESRCH);
                        }
                        return Ok(sib.pid);
                    }
                }
            }

            // Pre-reserve the O_CLOEXEC listener FD & listener object BEFORE mutating
            // `seccomp_state` so EMFILE/ENOMEM leaves zero seccomp state drift.
            let listener_staging = if new_listener {
                let prepared =
                    crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
                        .map_err(|_| SyscallError::ENOMEM)?;
                let fd_res = FdPublicationReservation::try_new(Arc::clone(&proc_arc), true)?;
                let (listener_id, notif_file) =
                    crate::seccomp_notif::create_listener(wait_killable_recv)?;
                filter.set_notif_id(listener_id);
                Some((prepared, fd_res, notif_file))
            } else {
                None
            };

            // Wrap `SeccompFilter` into its admitted Arc OUTSIDE `proc` lock so
            // neither Arc allocation nor `SeccompFilter::drop` (which invokes the
            // user-notif drop hook) can ever run under `Process::inner`.
            let wants_log = filter.flags().contains(seccomp::SeccompFlags::LOG);
            let prepared_filter = seccomp::PreparedSeccompFilter::try_new(filter)
                .map_err(|_| SyscallError::ENOMEM)?;

            // Pre-reserve TSYNC sibling rollback storage BEFORE locking the
            // caller or publishing any filter / sticky speculation flags, so an
            // OOM here fails cleanly with zero caller side effects.
            let mut synced_prev: mm::AdmittedVec<(
                usize,
                Option<seccomp::SeccompChainSnapshot>,
                bool,
                bool,
            )> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if let Some(ref siblings) = tsync_siblings {
                synced_prev
                    .try_reserve_exact(siblings.len())
                    .map_err(|_| SyscallError::ENOMEM)?;
            }

            let mut proc = {
                let mut attempts = 0usize;
                loop {
                    let guard = proc_arc.lock();
                    if guard.seccomp_installing {
                        return Err(SyscallError::EBUSY);
                    }
                    if new_listener
                        && guard
                            .seccomp_state
                            .has_live_listener(crate::seccomp_notif::is_listener_live)
                    {
                        return Err(SyscallError::EBUSY);
                    }
                    match crate::process::try_seccomp_isolation_recount_holding(
                        pid,
                        guard.tgid,
                        guard.memory_space,
                    ) {
                        Some((threads, vm_siblings)) => {
                            if threads > 1 && !tsync_requested {
                                return Err(SyscallError::EPERM);
                            }
                            if vm_siblings > 0 {
                                return Err(SyscallError::EBUSY);
                            }
                            break guard;
                        }
                        None => {
                            drop(guard);
                            attempts += 1;
                            if attempts >= 32 {
                                return Err(SyscallError::EBUSY);
                            }
                            crate::scheduler_hook::force_reschedule();
                        }
                    }
                }
            };

            if proc.seccomp_generation == u64::MAX {
                return Err(SyscallError::EOVERFLOW);
            }

            // Mark installation in progress
            proc.seccomp_installing = true;

            // Capture pre-install flags so rollback on tsync_post / FD install failure
            // restores exact pre-call seccomp state with zero drift.
            let prev_no_new_privs = proc.seccomp_state.no_new_privs;
            let prev_log_violations = proc.seccomp_state.log_violations;

            let prev_chain = match proc.seccomp_state.try_add_prepared(prepared_filter) {
                Ok(prev) => prev,
                Err(rejected) => {
                    proc.seccomp_installing = false;
                    drop(proc);
                    drop(rejected);
                    return Err(SyscallError::ENOMEM);
                }
            };

            // Installing a filter sets no_new_privs (sticky, one-way).
            proc.seccomp_state.no_new_privs = true;
            if wants_log {
                proc.seccomp_state.log_violations = true;
            }

            // Snapshot post-install seccomp chain for TSYNC before committing FD /
            // publishing generation; roll back cleanly on OOM.
            let tsync_post = if tsync_siblings.is_some() {
                match proc.seccomp_state.try_clone() {
                    Ok(snap) => Some(snap),
                    Err(_) => {
                        let rolled_back = proc.seccomp_state.restore_snapshot(
                            prev_chain,
                            prev_no_new_privs,
                            prev_log_violations,
                        );
                        proc.seccomp_installing = false;
                        drop(proc);
                        drop(rolled_back);
                        return Err(SyscallError::ENOMEM);
                    }
                }
            } else {
                None
            };

            // When TSYNC is NOT requested, publish the pre-reserved listener FD
            // atomically under the same `proc` lock. When TSYNC IS requested, keep
            // `listener_staging` reserved (invisible to sibling threads) until all
            // siblings synchronize so a TSYNC failure can roll back cleanly without
            // exposing or hijacking a live FD in the shared `FilesTable`.
            let (installed_listener_fd, deferred_listener_staging) = if tsync_siblings.is_some() {
                (None, listener_staging)
            } else if let Some((prepared, fd_res, notif_file)) = listener_staging {
                let desc = prepared.finalize(notif_file);
                match fd_res.install_with_guard(&mut proc, desc) {
                    Ok(fd) => (Some(fd), None),
                    Err(desc) => {
                        let rolled_back = proc.seccomp_state.restore_snapshot(
                            prev_chain,
                            prev_no_new_privs,
                            prev_log_violations,
                        );
                        proc.seccomp_installing = false;
                        drop(proc);
                        drop(rolled_back);
                        drop(desc);
                        return Err(SyscallError::EMFILE);
                    }
                }
            } else {
                (None, None)
            };

            // Issue #109 §4.1: publish active seccomp flag (Release) AFTER the
            // filter is installed and BEFORE releasing the PCB lock.
            proc.sync_seccomp_or_pledge_flag();

            // Publish the new committed filter revision before the
            // installing flag is cleared.
            proc.seccomp_generation += 1;

            // Mark installation complete
            proc.seccomp_installing = false;

            let total_filters = proc.seccomp_state.filter_count();
            drop(proc);

            // Synchronize sibling threads outside caller PCB lock (zero nested PCB locks).
            if let (Some(siblings), Some(ref post_state)) = (tsync_siblings, tsync_post) {
                let mut tsync_err: Option<Result<usize, SyscallError>> = None;
                for (sib_idx, sib_arc) in siblings.as_slice().iter().enumerate() {
                    let mut sib = sib_arc.lock();
                    if sib.state != crate::process::ProcessState::Zombie
                        && sib.state != crate::process::ProcessState::Terminated
                    {
                        if !sib.seccomp_state.is_ancestor_of(post_state) {
                            let sib_pid = sib.pid;
                            drop(sib);
                            tsync_err = Some(if tsync_esrch {
                                Err(SyscallError::ESRCH)
                            } else {
                                Ok(sib_pid)
                            });
                            break;
                        }
                        let prev_sib_nnp = sib.seccomp_state.no_new_privs;
                        let prev_sib_log = sib.seccomp_state.log_violations;
                        let prev_sib_chain = match sib.seccomp_state.sync_from(post_state) {
                            Ok(prev) => prev,
                            Err(()) => {
                                drop(sib);
                                tsync_err = Some(Err(SyscallError::ENOMEM));
                                break;
                            }
                        };
                        sib.sync_seccomp_or_pledge_flag();
                        sib.seccomp_generation = sib.seccomp_generation.saturating_add(1);
                        drop(sib);
                        if synced_prev
                            .push_reserved((sib_idx, prev_sib_chain, prev_sib_nnp, prev_sib_log))
                            .is_err()
                        {
                            unreachable!("synced_prev reserved for siblings.len()");
                        }
                    }
                }
                if let Some(err_outcome) = tsync_err {
                    // Roll back every synced sibling and the caller to their exact
                    // prior immutable chain snapshots and flags, dropping replaced
                    // snapshots strictly outside PCB locks.
                    while let Some((sib_idx, prev_sib_chain, prev_sib_nnp, prev_sib_log)) =
                        synced_prev.pop()
                    {
                        let sib_arc = &siblings.as_slice()[sib_idx];
                        let replaced = {
                            let mut sib = sib_arc.lock();
                            let r = sib.seccomp_state.restore_snapshot(
                                prev_sib_chain,
                                prev_sib_nnp,
                                prev_sib_log,
                            );
                            sib.sync_seccomp_or_pledge_flag();
                            r
                        };
                        drop(replaced);
                    }
                    let caller_rolled = {
                        let mut p = proc_arc.lock();
                        let r = p.seccomp_state.restore_snapshot(
                            prev_chain,
                            prev_no_new_privs,
                            prev_log_violations,
                        );
                        p.sync_seccomp_or_pledge_flag();
                        r
                    };
                    drop(caller_rolled);
                    drop(deferred_listener_staging);
                    return err_outcome;
                }
                drop(synced_prev);
            }
            drop(prev_chain);

            let final_listener_fd = if let Some(fd) = installed_listener_fd {
                Some(fd)
            } else if let Some((prepared, fd_res, notif_file)) = deferred_listener_staging {
                let desc = prepared.finalize(notif_file);
                match fd_res.install(desc) {
                    Ok(fd) => Some(fd),
                    Err(desc) => {
                        drop(desc);
                        return Err(SyscallError::EMFILE);
                    }
                }
            } else {
                None
            };

            klog!(
                Info,
                "[sys_seccomp] PID={} installed FILTER mode (total filters: {})",
                pid,
                total_filters
            );

            if let Some(listener_fd) = final_listener_fd {
                return Ok(listener_fd as usize);
            }
            Ok(0)
        }
        SECCOMP_GET_ACTION_AVAIL => {
            // SECCOMP_GET_ACTION_AVAIL (Linux ABI: op=2, flags=0, args=*const u32)
            if flags != 0 {
                return Err(SyscallError::EINVAL);
            }
            if args == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, args as *const u8)?;
            let action = u32::from_ne_bytes(raw);
            if matches!(
                action,
                seccomp::SECCOMP_RET_KILL_PROCESS
                    | seccomp::SECCOMP_RET_KILL_THREAD
                    | seccomp::SECCOMP_RET_TRAP
                    | seccomp::SECCOMP_RET_ERRNO
                    | seccomp::SECCOMP_RET_USER_NOTIF
                    | seccomp::SECCOMP_RET_TRACE
                    | seccomp::SECCOMP_RET_LOG
                    | seccomp::SECCOMP_RET_ALLOW
            ) {
                Ok(0)
            } else {
                Err(SyscallError::EOPNOTSUPP)
            }
        }
        3 => {
            // SECCOMP_GET_NOTIF_SIZES (Linux ABI: op=3, flags=0, args=*mut seccomp_notif_sizes)
            if flags != 0 {
                return Err(SyscallError::EINVAL);
            }
            if args == 0 {
                return Err(SyscallError::EFAULT);
            }
            // Linux x86_64: { seccomp_notif: 80, seccomp_notif_resp: 24, seccomp_data: 64 }
            let sizes: [u16; 3] = [80, 24, 64];
            let mut out = [0u8; 6];
            out[0..2].copy_from_slice(&sizes[0].to_le_bytes());
            out[2..4].copy_from_slice(&sizes[1].to_le_bytes());
            out[4..6].copy_from_slice(&sizes[2].to_le_bytes());
            copy_to_user(args as *mut u8, &out)?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// sys_prctl - Process control operations
///
/// Implements seccomp and no_new_privs related prctl operations:
/// - PR_SET_NO_NEW_PRIVS: Set the sticky no_new_privs flag
/// - PR_GET_NO_NEW_PRIVS: Check if no_new_privs is set
/// - PR_GET_SECCOMP: Get current seccomp mode
/// - PR_SET_SECCOMP: Set seccomp mode (alternative to sys_seccomp)
///
/// # Arguments
/// * `option` - prctl operation code
/// * `arg2-arg5` - Operation-specific arguments
pub(super) fn sys_prctl(
    option: i32,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // Invoke the dedicated task-level LSM hook for prctl. It was
    // defined (lsm::hook_task_prctl) but never called from this syscall, so an
    // LSM policy could not mediate security-relevant prctl options (NO_NEW_PRIVS,
    // SET_SECCOMP, …). Evaluate up front, before any state change; deny -> EPERM.
    // pattern: build the ctx from the locked proc and drop it before
    // calling the hook to avoid Process-mutex re-entrancy.
    if !lsm::is_permissive_noop() {
        let ctx = if let Some(proc_arc) = entry_proc {
            let proc = proc_arc.lock();
            lsm_process_ctx_from(&proc)?
        } else {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, |proc_arc| -> Result<_, SyscallError> {
                let proc = proc_arc.lock();
                Ok(lsm_process_ctx_from(&proc)?)
            })
            .ok_or(SyscallError::ESRCH)??
        };
        if lsm::hook_task_prctl(&ctx, option, arg2).is_err() {
            return Err(SyscallError::EPERM);
        }
    }
    match option {
        #[cfg(feature = "syscall_test")]
        crate::fork::cow_test::PR_COW_TEST => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let root = process.lock().memory_space;
            crate::fork::cow_test::command(arg2, arg3, pid, root)
                .map(|value| value as usize)
                .map_err(|()| SyscallError::EINVAL)
        }
        #[cfg(feature = "syscall_test")]
        crate::fork::shared_fault_test::PR_SHARED_FAULT_TEST => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (root, generation) = {
                let proc = process.lock();
                (proc.memory_space, proc.generation)
            };
            let result = if arg2 == 10 {
                let proc = process.lock();
                let mm = proc.mm.lock();
                let region = mm
                    .shared_regions
                    .get(&(arg3 as usize))
                    .ok_or(SyscallError::EINVAL)?;
                crate::fork::shared_release_test::arm(region, pid, generation, root)
            } else if (11..=16).contains(&arg2) {
                crate::fork::shared_release_test::command(arg2, arg3, arg4, pid, generation, root)
            } else {
                crate::fork::shared_fault_test::command(arg2, arg3, arg4, pid, root)
            };
            result
                .map(|value| value as usize)
                .map_err(|()| SyscallError::EINVAL)
        }
        // The dedicated reentry probe image only.
        #[cfg(feature = "shared_fault_reentry_probe")]
        crate::shared_fault_reentry_probe::PR_SHARED_FAULT_REENTRY_PROBE => {
            crate::shared_fault_reentry_probe::run(arg2, arg3)
        }
        // The guest oracle marks its own pid for one LSM arm.
        #[cfg(feature = "syscall_test")]
        lsm::syscall_test::PR_SYSCALL_TEST_LSM_MARK => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            lsm::syscall_test::mark(arg2, pid).map_err(|()| SyscallError::EINVAL)?;
            Ok(0)
        }
        PR_SET_PDEATHSIG => {
            if arg2 > 64 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, |proc_arc| {
                proc_arc.lock().pdeathsig = arg2 as u8;
            })
            .ok_or(SyscallError::ESRCH)?;
            Ok(0)
        }
        PR_GET_PDEATHSIG => {
            let dst = arg2 as *mut u8;
            validate_user_ptr_mut(dst, core::mem::size_of::<i32>())?;
            let sig: i32 = if let Some(proc_arc) = entry_proc {
                proc_arc.lock().pdeathsig as i32
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| proc_arc.lock().pdeathsig as i32)
                    .ok_or(SyscallError::ESRCH)?
            };
            crate::usercopy::copy_to_user_safe(dst, &sig.to_ne_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        PR_GET_KEEPCAPS => {
            if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let creds = proc_arc.lock().shared_credentials();
            let guard = creds.try_read().ok_or(SyscallError::EAGAIN)?;
            Ok(usize::from(guard.keepcaps))
        }
        PR_SET_KEEPCAPS => {
            if arg2 > 1 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let creds = proc_arc.lock().shared_credentials();
            let enable = arg2 != 0;
            creds
                .mutate(|c| {
                    if c.keepcaps == enable {
                        Ok(crate::process::CredentialMutation::Unchanged(()))
                    } else {
                        c.keepcaps = enable;
                        Ok(crate::process::CredentialMutation::Changed(()))
                    }
                })
                .map_err(|_| SyscallError::EPERM)?;
            Ok(0)
        }
        PR_CAPBSET_READ => {
            if arg2 > crate::process::CAP_LAST_CAP as u64 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let creds = proc_arc.lock().shared_credentials();
            let bit = 1u64 << (arg2 as u32);
            let guard = creds.try_read().ok_or(SyscallError::EAGAIN)?;
            Ok(usize::from((guard.cap_bounding & bit) != 0))
        }
        PR_CAPBSET_DROP => {
            if arg2 > crate::process::CAP_LAST_CAP as u64 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let creds = proc_arc.lock().shared_credentials();
            let cap = arg2 as u32;
            let mut inner_err = None;
            creds
                .mutate(|c| match apply_capbset_drop_locked(c, cap) {
                    Ok(true) => Ok(crate::process::CredentialMutation::Changed(())),
                    Ok(false) => Ok(crate::process::CredentialMutation::Unchanged(())),
                    Err(e) => {
                        inner_err = Some(e);
                        Ok(crate::process::CredentialMutation::Unchanged(()))
                    }
                })
                .map_err(|_| SyscallError::EPERM)?;
            if let Some(e) = inner_err {
                return Err(e);
            }
            // `SharedCredentials::mutate()` already calls `publish_mutation()`
            // when credentials actually changed.
            Ok(0)
        }
        PR_SET_CHILD_SUBREAPER => {
            let enable = arg2 != 0;
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, |proc_arc| {
                let mut proc = proc_arc.lock();
                proc.is_child_subreaper = enable;
                if enable {
                    proc.has_child_subreaper = true;
                }
            })
            .ok_or(SyscallError::ESRCH)?;
            Ok(0)
        }
        PR_GET_CHILD_SUBREAPER => {
            let dst = arg2 as *mut u8;
            validate_user_ptr_mut(dst, core::mem::size_of::<i32>())?;
            let val: i32 = if let Some(proc_arc) = entry_proc {
                i32::from(proc_arc.lock().is_child_subreaper)
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| {
                    i32::from(proc_arc.lock().is_child_subreaper)
                })
                .ok_or(SyscallError::ESRCH)?
            };
            crate::usercopy::copy_to_user_safe(dst, &val.to_ne_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        PR_CAP_AMBIENT => {
            if arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let creds = proc_arc.lock().shared_credentials();
            match arg2 {
                PR_CAP_AMBIENT_IS_SET => {
                    if arg3 > crate::process::CAP_LAST_CAP as u64 {
                        return Err(SyscallError::EINVAL);
                    }
                    let bit = 1u64 << (arg3 as u32);
                    let guard = creds.try_read().ok_or(SyscallError::EAGAIN)?;
                    Ok(usize::from((guard.cap_ambient & bit) != 0))
                }
                PR_CAP_AMBIENT_RAISE | PR_CAP_AMBIENT_LOWER | PR_CAP_AMBIENT_CLEAR_ALL => {
                    let mut inner_err = None;
                    creds
                        .mutate(|c| match apply_cap_ambient_locked(c, arg2, arg3) {
                            Ok(true) => Ok(crate::process::CredentialMutation::Changed(())),
                            Ok(false) => Ok(crate::process::CredentialMutation::Unchanged(())),
                            Err(e) => {
                                inner_err = Some(e);
                                Ok(crate::process::CredentialMutation::Unchanged(()))
                            }
                        })
                        .map_err(|_| SyscallError::EPERM)?;
                    if let Some(e) = inner_err {
                        return Err(e);
                    }
                    // `SharedCredentials::mutate()` already calls `publish_mutation()`
                    // when credentials actually changed.
                    Ok(0)
                }
                _ => Err(SyscallError::EINVAL),
            }
        }
        PR_SET_VMA => {
            if arg2 != PR_SET_VMA_ANON_NAME {
                return Err(SyscallError::EINVAL);
            }
            // Validate page alignment, non-zero length, and user address bounds.
            if (arg3 & 0xfff) != 0 || arg4 == 0 {
                return Err(SyscallError::EINVAL);
            }
            let end = arg3.checked_add(arg4).ok_or(SyscallError::EINVAL)?;
            if end > USER_SPACE_TOP as u64 {
                return Err(SyscallError::EINVAL);
            }
            // If a name pointer is supplied, validate user pointer and Linux anon-VMA name rules.
            if arg5 != 0 {
                let name = crate::usercopy::copy_user_cstring(arg5 as *const u8)
                    .map_err(|_| SyscallError::EFAULT)?;
                if name.len() >= 80
                    || name.iter().any(|&b| {
                        !(0x20..=0x7e).contains(&b)
                            || matches!(b, b'\\' | b'`' | b'$' | b'[' | b']')
                    })
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            Ok(0)
        }
        PR_GET_DUMPABLE => {
            if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            let mm = proc.mm.lock();
            Ok(usize::from(mm.dumpable))
        }
        PR_SET_DUMPABLE => {
            if arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let next = match arg2 {
                0 => false,
                1 => true,
                _ => return Err(SyscallError::EINVAL),
            };
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            let mut mm = proc.mm.lock();
            mm.dumpable = next;
            Ok(0)
        }
        PR_SET_NAME => {
            // Linux TASK_COMM_LEN = 16 (max 15 bytes + NUL terminator; longer
            // names are silently truncated at 15 bytes).
            const TASK_COMM_MAX: usize = 15;
            let mut raw = [0u8; TASK_COMM_MAX];
            let len = match crate::usercopy::copy_user_cstring_into(arg2 as *const u8, &mut raw) {
                Ok(Some(n)) => n,
                Ok(None) => TASK_COMM_MAX,
                Err(()) => return Err(SyscallError::EFAULT),
            };
            let new_name = match core::str::from_utf8(&raw[..len]) {
                Ok(s) => try_str_to_string(s)?,
                Err(_) => {
                    // Preserve ASCII prefix and replace invalid UTF-8 bytes without
                    // infallible allocation.
                    let mut s = alloc::string::String::new();
                    s.try_reserve(len).map_err(|_| SyscallError::ENOMEM)?;
                    for &b in &raw[..len] {
                        s.push(if b.is_ascii() { b as char } else { '?' });
                    }
                    s
                }
            };
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, |proc_arc| {
                let mut proc = proc_arc.lock();
                proc.name = new_name;
                proc.bump_task_slow_event_seq();
            })
            .ok_or(SyscallError::ESRCH)?;
            Ok(0)
        }
        PR_GET_NAME => {
            // Linux TASK_COMM_LEN = 16: copy current thread name (<= 15 bytes)
            // plus trailing NUL padding into the caller's 16-byte buffer.
            const TASK_COMM_LEN: usize = 16;
            let dst = arg2 as *mut u8;
            validate_user_ptr_mut(dst, TASK_COMM_LEN)?;
            let read_comm = |proc_arc: &ProcessArc| -> [u8; TASK_COMM_LEN] {
                let proc = proc_arc.lock();
                let mut buf = [0u8; TASK_COMM_LEN];
                let bytes = proc.name.as_bytes();
                let n = bytes.len().min(TASK_COMM_LEN - 1);
                buf[..n].copy_from_slice(&bytes[..n]);
                buf
            };
            let comm = if let Some(proc_arc) = entry_proc {
                read_comm(proc_arc)
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, read_comm).ok_or(SyscallError::ESRCH)?
            };
            crate::usercopy::copy_to_user_safe(dst, &comm).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        PR_SET_NO_NEW_PRIVS => {
            // arg2 must be 1 to set (0 is invalid; can't unset), and arg3..arg5 must be 0.
            if arg2 != 1 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }

            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let mut proc = proc_arc.lock();
            proc.seccomp_state.no_new_privs = true;

            klog!(Info, "[sys_prctl] PID={} set NO_NEW_PRIVS", pid);
            Ok(0)
        }
        PR_GET_NO_NEW_PRIVS => {
            if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            if let Some(proc_arc) = entry_proc {
                Ok(proc_arc.lock().seccomp_state.no_new_privs as usize)
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| {
                    proc_arc.lock().seccomp_state.no_new_privs as usize
                })
                .ok_or(SyscallError::ESRCH)
            }
        }
        PR_GET_SECCOMP => {
            if let Some(proc_arc) = entry_proc {
                Ok(current_seccomp_mode(&proc_arc.lock().seccomp_state))
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| {
                    current_seccomp_mode(&proc_arc.lock().seccomp_state)
                })
                .ok_or(SyscallError::ESRCH)
            }
        }
        PR_SET_SECCOMP => {
            // Linux `prctl(PR_SET_SECCOMP, mode, filter_ptr)` (`kernel/sys.c`):
            // variadic 2- or 3-argument C call, so arg4/arg5 may contain arbitrary
            // register values and MUST NOT be rejected. Modes are `SECCOMP_MODE_STRICT` (1)
            // and `SECCOMP_MODE_FILTER` (2) — distinct from `sys_seccomp` ops (0 and 1).
            let mode = arg2 as usize;
            match mode {
                SECCOMP_MODE_STRICT => sys_seccomp(SECCOMP_SET_MODE_STRICT, 0, 0),
                SECCOMP_MODE_FILTER => sys_seccomp(SECCOMP_SET_MODE_FILTER, 0, arg3),
                _ => Err(SyscallError::EINVAL),
            }
        }
        PR_GET_SPECULATION_CTRL => {
            if arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let flags = crate::process::with_process_ref(pid, |proc_arc| {
                proc_arc
                    .lock()
                    .spec_ctrl_flags
                    .load(core::sync::atomic::Ordering::Acquire)
            })
            .ok_or(SyscallError::ESRCH)?;
            let caps = crate::process::query_spec_ctrl_caps();
            let policy_on = (caps & crate::process::SPEC_CAP_POLICY_ENABLED) != 0;
            let ssbd_supported = (caps & crate::process::SPEC_CAP_SSBD_SUPPORTED) != 0;
            let ssb_no = (caps & crate::process::SPEC_CAP_SSB_NO) != 0;
            let ssbd_global = (caps & crate::process::SPEC_CAP_SSBD_GLOBAL) != 0;
            let stibp_supported = (caps & crate::process::SPEC_CAP_STIBP_SUPPORTED) != 0;
            let ibpb_supported = (caps & crate::process::SPEC_CAP_IBPB_SUPPORTED) != 0;
            let ib_global = (caps & crate::process::SPEC_CAP_IB_GLOBAL) != 0;
            match arg2 {
                PR_SPEC_STORE_BYPASS => {
                    if ssb_no {
                        Ok(PR_SPEC_NOT_AFFECTED)
                    } else if !policy_on || !ssbd_supported {
                        // Vulnerable without active hardware/policy SSBD control.
                        Ok(PR_SPEC_ENABLE)
                    } else if ssbd_global {
                        // Globally forced on by boot policy; not controllable per-task.
                        Ok(PR_SPEC_DISABLE)
                    } else {
                        let state = if (flags & crate::process::SPEC_FLAG_SSBD_FORCE) != 0 {
                            PR_SPEC_FORCE_DISABLE
                        } else if (flags & crate::process::SPEC_FLAG_SSBD) != 0 {
                            PR_SPEC_DISABLE
                        } else {
                            PR_SPEC_ENABLE
                        };
                        Ok(PR_SPEC_PRCTL | state)
                    }
                }
                PR_SPEC_INDIRECT_BRANCH => {
                    if !policy_on || (!ibpb_supported && !stibp_supported) {
                        // No active hardware/policy indirect-branch control.
                        Ok(PR_SPEC_ENABLE)
                    } else if ib_global {
                        // Globally forced on by legacy boot policy; not controllable per-task.
                        Ok(PR_SPEC_DISABLE)
                    } else {
                        let state = if (flags & crate::process::SPEC_FLAG_IB_FORCE) != 0 {
                            PR_SPEC_FORCE_DISABLE
                        } else if (flags & crate::process::SPEC_FLAG_IB) != 0 {
                            PR_SPEC_DISABLE
                        } else {
                            PR_SPEC_ENABLE
                        };
                        Ok(PR_SPEC_PRCTL | state)
                    }
                }
                _ => Err(SyscallError::ENODEV),
            }
        }
        PR_SET_SPECULATION_CTRL => {
            if arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let caps = crate::process::query_spec_ctrl_caps();
            let policy_on = (caps & crate::process::SPEC_CAP_POLICY_ENABLED) != 0;
            let ssbd_supported = (caps & crate::process::SPEC_CAP_SSBD_SUPPORTED) != 0;
            let ssb_no = (caps & crate::process::SPEC_CAP_SSB_NO) != 0;
            let ssbd_global = (caps & crate::process::SPEC_CAP_SSBD_GLOBAL) != 0;
            let stibp_supported = (caps & crate::process::SPEC_CAP_STIBP_SUPPORTED) != 0;
            let ibpb_supported = (caps & crate::process::SPEC_CAP_IBPB_SUPPORTED) != 0;
            let ib_global = (caps & crate::process::SPEC_CAP_IB_GLOBAL) != 0;
            let val = arg3 as usize;
            let new_flags = crate::process::with_process_ref(pid, |proc_arc| {
                let proc = proc_arc.lock();
                let mut f = proc
                    .spec_ctrl_flags
                    .load(core::sync::atomic::Ordering::Acquire);
                match arg2 {
                    PR_SPEC_STORE_BYPASS => {
                        if ssb_no || !policy_on || !ssbd_supported || ssbd_global {
                            return Err(SyscallError::ENXIO);
                        }
                        match val {
                            PR_SPEC_ENABLE => {
                                if (f & crate::process::SPEC_FLAG_SSBD_FORCE) != 0 {
                                    return Err(SyscallError::EPERM);
                                }
                                f &= !crate::process::SPEC_FLAG_SSBD;
                            }
                            PR_SPEC_DISABLE => {
                                f |= crate::process::SPEC_FLAG_SSBD;
                            }
                            PR_SPEC_FORCE_DISABLE => {
                                f |= crate::process::SPEC_FLAG_SSBD
                                    | crate::process::SPEC_FLAG_SSBD_FORCE;
                            }
                            _ => return Err(SyscallError::ERANGE),
                        }
                    }
                    PR_SPEC_INDIRECT_BRANCH => {
                        if !policy_on || (!ibpb_supported && !stibp_supported) || ib_global {
                            return Err(SyscallError::ENXIO);
                        }
                        match val {
                            PR_SPEC_ENABLE => {
                                if (f & crate::process::SPEC_FLAG_IB_FORCE) != 0 {
                                    return Err(SyscallError::EPERM);
                                }
                                f &= !crate::process::SPEC_FLAG_IB;
                            }
                            PR_SPEC_DISABLE => {
                                f |= crate::process::SPEC_FLAG_IB;
                            }
                            PR_SPEC_FORCE_DISABLE => {
                                f |= crate::process::SPEC_FLAG_IB
                                    | crate::process::SPEC_FLAG_IB_FORCE;
                            }
                            _ => return Err(SyscallError::ERANGE),
                        }
                    }
                    _ => return Err(SyscallError::ENODEV),
                }
                proc.spec_ctrl_flags
                    .store(f, core::sync::atomic::Ordering::Release);
                Ok(f)
            })
            .ok_or(SyscallError::ESRCH)??;
            crate::process::apply_current_task_spec_ctrl(new_flags);
            Ok(0)
        }
        PR_SET_MDWE => {
            // Linux 6.3+/6.6+ prctl(PR_SET_MDWE, flags, 0, 0, 0)
            if arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = proc_arc.lock();
            let mut mm = proc.mm.lock();
            mm.mdwe_flags = apply_mdwe_flags(u64::from(mm.mdwe_flags), arg2)? as u8;
            Ok(0)
        }
        PR_GET_MDWE => {
            // Linux 6.3+/6.6+ prctl(PR_GET_MDWE, 0, 0, 0, 0)
            if arg2 != 0 || arg3 != 0 || arg4 != 0 || arg5 != 0 {
                return Err(SyscallError::EINVAL);
            }
            if let Some(proc_arc) = entry_proc {
                let proc = proc_arc.lock();
                let flags = proc.mm.lock().mdwe_flags;
                Ok(flags as usize)
            } else {
                let pid = current_pid().ok_or(SyscallError::ESRCH)?;
                crate::process::with_process_ref(pid, |proc_arc| {
                    let proc = proc_arc.lock();
                    let flags = proc.mm.lock().mdwe_flags;
                    flags as usize
                })
                .ok_or(SyscallError::ESRCH)
            }
        }
        _ => {
            // Other prctl options not implemented
            Err(SyscallError::EINVAL)
        }
    }
}

// ============================================================================
// 架构相关系统调用
// ============================================================================

/// arch_prctl 操作码
pub(super) const ARCH_SET_GS: i32 = 0x1001;
pub(super) const ARCH_SET_FS: i32 = 0x1002;
pub(super) const ARCH_GET_FS: i32 = 0x1003;
pub(super) const ARCH_GET_GS: i32 = 0x1004;

/// 检查地址是否为 canonical 形式（x86_64）
///
/// 在 x86_64 中，虚拟地址必须是 48 位有效，高 16 位必须等于第 47 位的符号扩展。
/// 即：地址的高 17 位要么全为 0，要么全为 1。
#[inline]
pub(super) fn is_canonical(addr: u64) -> bool {
    // 有效用户空间：0x0000_0000_0000_0000 - 0x0000_7FFF_FFFF_FFFF
    // 有效内核空间：0xFFFF_8000_0000_0000 - 0xFFFF_FFFF_FFFF_FFFF
    // 非 canonical 区域：0x0000_8000_0000_0000 - 0xFFFF_7FFF_FFFF_FFFF
    let sign_extended = ((addr as i64) >> 47) as u64;
    sign_extended == 0 || sign_extended == 0x1FFFF
}

/// Validate a user FS/GS base for `arch_prctl(ARCH_SET_FS/GS)`.
///
/// Canonical form alone admitted the kernel half: an unprivileged caller could
/// load a kernel address into FS/GS base, gaining a fault-versus-no-fault probe
/// of kernel mappings and, were CR4.FSGSBASE ever enabled, a kernel pointer
/// readable by `rdfsbase`. Like Linux `do_arch_prctl_64` (`>= TASK_SIZE_MAX`),
/// every base outside the user half fails with EPERM. Non-canonical values are
/// all at or above `USER_SPACE_TOP`, so they fail here too.
#[inline]
pub(super) fn validate_user_segment_base(addr: u64) -> Result<(), SyscallError> {
    if addr >= USER_SPACE_TOP as u64 {
        Err(SyscallError::EPERM)
    } else {
        Ok(())
    }
}

/// sys_arch_prctl - 设置/获取架构相关的线程状态
///
/// 主要用于 TLS (Thread Local Storage) 支持，设置 FS/GS segment base。
///
/// # Arguments
///
/// * `code` - 操作码 (ARCH_SET_FS, ARCH_GET_FS, ARCH_SET_GS, ARCH_GET_GS)
/// * `addr` - SET: 要设置的 base 地址；GET: 存储结果的用户空间指针
///
/// # Returns
///
/// 成功返回 0，失败返回错误码
/// Fast `on_cpu` path for `arch_prctl(ARCH_GET_FS | ARCH_GET_GS)` avoiding
/// global `PROCESS_TABLE` RwLock acquisition.
pub(super) fn sys_arch_prctl_get_on_cpu(
    cpu: usize,
    pid: ProcessId,
    code: i32,
    addr: u64,
) -> SyscallResult {
    if addr == 0 || addr >= USER_SPACE_TOP as u64 {
        return Err(SyscallError::EFAULT);
    }
    let base = crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
        if code == ARCH_GET_FS {
            p.fs_base
        } else {
            p.gs_base
        }
    })
    .or_else(|| {
        crate::process::with_process_ref(pid, |p| {
            let proc = p.lock();
            if code == ARCH_GET_FS {
                proc.fs_base
            } else {
                proc.gs_base
            }
        })
    })
    .ok_or(SyscallError::ESRCH)?;
    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, addr as *mut u8, &base.to_ne_bytes())
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

pub(super) fn sys_arch_prctl(code: i32, addr: u64) -> SyscallResult {
    use x86_64::registers::model_specific::Msr;

    // MSR 寄存器常量
    const MSR_FS_BASE: u32 = 0xC000_0100;
    // 系统调用入口已执行 SWAPGS，此时：
    //   IA32_GS_BASE (0xC0000101) = 内核 per-CPU 指针（不可触碰）
    //   IA32_KERNEL_GS_BASE (0xC0000102) = 用户态 GS 基址
    // 因此 ARCH_SET_GS / ARCH_GET_GS 必须操作 0xC0000102
    const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;

    // 获取当前进程
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    if code == ARCH_GET_FS {
        if addr == 0 || addr >= USER_SPACE_TOP as u64 {
            return Err(SyscallError::EFAULT);
        }
        let fs_base = crate::process::with_process_ref(pid, |p| p.lock().fs_base)
            .ok_or(SyscallError::ESRCH)?;
        crate::usercopy::copy_to_user_safe(addr as *mut u8, &fs_base.to_ne_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }
    if code == ARCH_GET_GS {
        if addr == 0 || addr >= USER_SPACE_TOP as u64 {
            return Err(SyscallError::EFAULT);
        }
        let gs_base = crate::process::with_process_ref(pid, |p| p.lock().gs_base)
            .ok_or(SyscallError::ESRCH)?;
        crate::usercopy::copy_to_user_safe(addr as *mut u8, &gs_base.to_ne_bytes())
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }

    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    match code {
        ARCH_SET_FS => {
            validate_user_segment_base(addr)?;

            // Gate TLS base address log behind debug_assertions.
            // Leaks userspace TLS base which aids exploitation.
            kprintln!("[arch_prctl] PID={} ARCH_SET_FS addr=0x{:x}", pid, addr);

            // 更新进程 PCB 中的 fs_base
            let gs_base = {
                let mut proc = process.lock();
                proc.fs_base = addr;
                proc.gs_base
            };

            // W3: commit live MSR + keep staged/committed coherent atomically.
            if !stage_pending_tls_bases(addr, gs_base) {
                unsafe {
                    let mut msr = Msr::new(MSR_FS_BASE);
                    msr.write(addr);
                }
            }

            Ok(0)
        }

        ARCH_GET_FS => {
            // 验证用户空间指针
            if addr == 0 || addr >= USER_SPACE_TOP as u64 {
                return Err(SyscallError::EFAULT);
            }

            // 从 PCB 获取 fs_base
            let fs_base = {
                let proc = process.lock();
                proc.fs_base
            };

            // 写回用户空间
            let result = copy_to_user(addr as *mut u8, &fs_base.to_ne_bytes());
            if result.is_err() {
                return Err(SyscallError::EFAULT);
            }

            Ok(0)
        }

        ARCH_SET_GS => {
            validate_user_segment_base(addr)?;

            // 更新进程 PCB 中的 gs_base
            let fs_base = {
                let mut proc = process.lock();
                proc.gs_base = addr;
                proc.fs_base
            };

            // W3: commit live MSR + keep staged/committed coherent atomically.
            if !stage_pending_tls_bases(fs_base, addr) {
                unsafe {
                    let mut msr = Msr::new(MSR_KERNEL_GS_BASE);
                    msr.write(addr);
                }
            }

            Ok(0)
        }

        ARCH_GET_GS => {
            // 验证用户空间指针
            if addr == 0 || addr >= USER_SPACE_TOP as u64 {
                return Err(SyscallError::EFAULT);
            }

            // 直接从 IA32_KERNEL_GS_BASE 读取用户态 GS 基址。
            // 用户态可能通过 wrgsbase 指令修改了 GS，PCB 中的缓存值可能过期。
            let gs_base = unsafe { Msr::new(MSR_KERNEL_GS_BASE).read() };

            // 同步到 PCB 以保持一致性
            {
                let mut proc = process.lock();
                proc.gs_base = gs_base;
            }

            // 写回用户空间
            let result = copy_to_user(addr as *mut u8, &gs_base.to_ne_bytes());
            if result.is_err() {
                return Err(SyscallError::EFAULT);
            }

            Ok(0)
        }

        _ => Err(SyscallError::EINVAL),
    }
}

/// Pure Linux `prctl(PR_CAPBSET_DROP)` validator and mutator.
pub(super) fn apply_capbset_drop_locked(
    creds: &mut crate::process::Credentials,
    cap: u32,
) -> Result<bool, SyscallError> {
    if cap > crate::process::CAP_LAST_CAP {
        return Err(SyscallError::EINVAL);
    }
    if !creds.has_cap(crate::process::CAP_SETPCAP) {
        return Err(SyscallError::EPERM);
    }
    let bit = 1u64 << cap;
    let changed = (creds.cap_bounding & bit) != 0;
    creds.cap_bounding &= !bit;
    Ok(changed)
}

/// Pure Linux `prctl(PR_CAP_AMBIENT, op, cap)` validator and mutator.
pub(super) fn apply_cap_ambient_locked(
    creds: &mut crate::process::Credentials,
    op: u64,
    cap: u64,
) -> Result<bool, SyscallError> {
    match op {
        PR_CAP_AMBIENT_CLEAR_ALL => {
            if cap != 0 {
                return Err(SyscallError::EINVAL);
            }
            let changed = creds.cap_ambient != 0;
            creds.cap_ambient = 0;
            Ok(changed)
        }
        PR_CAP_AMBIENT_RAISE => {
            if cap > crate::process::CAP_LAST_CAP as u64 {
                return Err(SyscallError::EINVAL);
            }
            let bit = 1u64 << (cap as u32);
            if (creds.cap_permitted & bit) == 0 || (creds.cap_inheritable & bit) == 0 {
                return Err(SyscallError::EPERM);
            }
            let changed = (creds.cap_ambient & bit) == 0;
            creds.cap_ambient |= bit;
            Ok(changed)
        }
        PR_CAP_AMBIENT_LOWER => {
            if cap > crate::process::CAP_LAST_CAP as u64 {
                return Err(SyscallError::EINVAL);
            }
            let bit = 1u64 << (cap as u32);
            let changed = (creds.cap_ambient & bit) != 0;
            creds.cap_ambient &= !bit;
            Ok(changed)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Pure Linux 6.3+/6.6+ `prctl(PR_SET_MDWE)` validator and state transition.
///
/// Mirrors `prctl_set_mdwe()` in Linux `kernel/sys.c`:
/// - Rejects unknown flag bits with `EINVAL`.
/// - Rejects `PR_MDWE_NO_INHERIT` without `PR_MDWE_REFUSE_EXEC_GAIN` with `EINVAL`.
/// - Immutable once set: once `current != 0`, any change (including adding
///   `PR_MDWE_NO_INHERIT` to strip inheritance) fails with `EPERM`.
#[inline]
pub(super) fn apply_mdwe_flags(current: u64, requested: u64) -> Result<u64, SyscallError> {
    if (requested & !PR_MDWE_KNOWN_MASK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (requested & PR_MDWE_NO_INHERIT) != 0 && (requested & PR_MDWE_REFUSE_EXEC_GAIN) == 0 {
        return Err(SyscallError::EINVAL);
    }
    if current != 0 && current != requested {
        return Err(SyscallError::EPERM);
    }
    Ok(requested)
}

#[cfg(test)]
mod seccomp_abi_tests {
    use super::*;
    use seccomp::{SeccompAction, SeccompFilter, SeccompFlags};

    #[test]
    fn legacy_errno_and_return_code_must_fit_the_abi() {
        for aux in [0, 4096, i32::MAX as u64, u64::MAX] {
            assert_eq!(
                decode_user_action(SECCOMP_USER_ACTION_ERRNO, aux),
                Err(SyscallError::EINVAL)
            );
        }
        for aux in [1, 4095] {
            assert_eq!(
                decode_user_action(SECCOMP_USER_ACTION_ERRNO, aux),
                Ok(SeccompAction::Errno(aux as i32))
            );
        }
        let invalid = UserSeccompInsn {
            op: SECCOMP_USER_OP_RET,
            arg0: (1 << 32) | u64::from(SECCOMP_USER_ACTION_ALLOW),
            ..Default::default()
        };
        assert_eq!(translate_user_insn(&invalid), Err(SyscallError::EINVAL));
    }

    #[test]
    fn legacy_filter_distinguishes_arg0_high_bits() {
        mm::publish_heap_budgets();
        let value = 0x1234_5678_0000_0042;
        let insn = |op, arg0, arg2| {
            translate_user_insn(&UserSeccompInsn {
                op,
                arg0,
                arg2,
                ..Default::default()
            })
            .unwrap()
        };
        let program = [
            insn(SECCOMP_USER_OP_LD_ARG, 0, 0),
            insn(SECCOMP_USER_OP_JMP_EQ, value, 1),
            insn(SECCOMP_USER_OP_RET, SECCOMP_USER_ACTION_ALLOW.into(), 0),
            insn(SECCOMP_USER_OP_RET, SECCOMP_USER_ACTION_KILL.into(), 0),
        ];
        let filter =
            SeccompFilter::new_from_slice(&program, SeccompAction::Kill, SeccompFlags::empty())
                .unwrap();
        let eval = |arg0| filter.evaluate(1, &[arg0, 0, 0, 0, 0, 0]);
        assert_eq!(eval(value), SeccompAction::Allow);
        assert_eq!(eval(0x42), SeccompAction::Kill);
    }
}

#[cfg(test)]
mod segment_base_tests {
    use super::*;

    #[test]
    fn prctl_capbset_and_ambient_and_keepcaps_semantics() {
        let mut c = crate::process::Credentials::with_ids(0, 0, 0, 0);
        // CAP_NET_BIND_SERVICE = 10
        assert_eq!(apply_capbset_drop_locked(&mut c, 10), Ok(true));
        assert_eq!(apply_capbset_drop_locked(&mut c, 10), Ok(false));
        assert_eq!(c.cap_bounding & (1u64 << 10), 0);
        assert_eq!(
            apply_capbset_drop_locked(&mut c, crate::process::CAP_LAST_CAP + 1),
            Err(SyscallError::EINVAL)
        );

        // Ambient raise requires BOTH permitted and inheritable.
        assert_eq!(
            apply_cap_ambient_locked(&mut c, PR_CAP_AMBIENT_RAISE, 10),
            Err(SyscallError::EPERM)
        );
        c.cap_inheritable |= 1u64 << 10;
        assert_eq!(
            apply_cap_ambient_locked(&mut c, PR_CAP_AMBIENT_RAISE, 10),
            Ok(true)
        );
        assert_eq!(c.cap_ambient & (1u64 << 10), 1u64 << 10);
        assert_eq!(
            apply_cap_ambient_locked(&mut c, PR_CAP_AMBIENT_LOWER, 10),
            Ok(true)
        );
        assert_eq!(c.cap_ambient, 0);

        // PR_SET_KEEPCAPS retains cap_permitted across root -> non-root UID drop.
        c.keepcaps = true;
        c.uid = 1000;
        c.euid = 1000;
        c.suid = 1000;
        c.apply_uid_cap_transition(0, 0, 0);
        assert_ne!(c.cap_permitted, 0);
        assert_eq!(c.cap_effective, 0);
        assert_eq!(c.cap_ambient, 0);

        // Without CAP_SETPCAP effective, PR_CAPBSET_DROP must fail with EPERM.
        assert_eq!(
            apply_capbset_drop_locked(&mut c, 12),
            Err(SyscallError::EPERM)
        );

        // Non-root execve must clear non-ambient permitted/effective caps and keepcaps,
        // retaining ONLY ambient capabilities (intersected with bounding & inheritable).
        c.cap_effective = c.cap_permitted;
        c.cap_inheritable = 1u64 << 12; // CAP_NET_ADMIN
        assert_eq!(
            apply_cap_ambient_locked(&mut c, PR_CAP_AMBIENT_RAISE, 12),
            Ok(true)
        );
        super::exec::apply_post_exec_caps_locked(&mut c, &crate::ROOT_USER_NAMESPACE);
        assert!(!c.keepcaps);
        assert_eq!(c.cap_ambient, 1u64 << 12);
        assert_eq!(c.cap_permitted, 1u64 << 12);
        assert_eq!(c.cap_effective, 1u64 << 12);

        // With empty ambient set, non-root execve clears all permitted/effective caps.
        c.cap_ambient = 0;
        c.cap_permitted = 1u64 << 21; // CAP_SYS_ADMIN
        c.cap_effective = 1u64 << 21;
        super::exec::apply_post_exec_caps_locked(&mut c, &crate::ROOT_USER_NAMESPACE);
        assert_eq!(c.cap_permitted, 0);
        assert_eq!(c.cap_effective, 0);
    }

    #[test]
    fn segment_base_must_stay_in_user_half() {
        assert_eq!(validate_user_segment_base(0), Ok(()));
        assert_eq!(validate_user_segment_base(0x7fff_ffff_f000), Ok(()));
        assert_eq!(
            validate_user_segment_base((USER_SPACE_TOP - 1) as u64),
            Ok(())
        );
        for kernel_or_noncanonical in [
            USER_SPACE_TOP as u64,
            0x0000_8000_0000_1000,
            0xffff_8000_0000_0000,
            0xffff_ffff_8000_0000,
            u64::MAX,
        ] {
            assert_eq!(
                validate_user_segment_base(kernel_or_noncanonical),
                Err(SyscallError::EPERM),
                "base {:#x} must be rejected",
                kernel_or_noncanonical
            );
        }
    }

    #[test]
    fn prctl_mdwe_validation_latch_and_inheritance() {
        // Unknown bits and NO_INHERIT without REFUSE_EXEC_GAIN fail EINVAL.
        assert_eq!(apply_mdwe_flags(0, 1 << 2), Err(SyscallError::EINVAL));
        assert_eq!(
            apply_mdwe_flags(0, PR_MDWE_NO_INHERIT),
            Err(SyscallError::EINVAL)
        );
        // Setting 0 when 0 is a no-op.
        assert_eq!(apply_mdwe_flags(0, 0), Ok(0));

        // Latching PR_MDWE_REFUSE_EXEC_GAIN succeeds and cannot be cleared.
        let s1 = apply_mdwe_flags(0, PR_MDWE_REFUSE_EXEC_GAIN).unwrap();
        assert_eq!(s1, PR_MDWE_REFUSE_EXEC_GAIN);
        assert_eq!(apply_mdwe_flags(s1, 0), Err(SyscallError::EPERM));
        assert_eq!(apply_mdwe_flags(s1, PR_MDWE_REFUSE_EXEC_GAIN), Ok(s1));
        assert_eq!(
            crate::process::inherit_mdwe_flags(s1),
            PR_MDWE_REFUSE_EXEC_GAIN
        );

        // Once inheritable REFUSE_EXEC_GAIN is latched, adding PR_MDWE_NO_INHERIT
        // must fail EPERM so a sandboxed process cannot strip inheritance via fork/exec.
        let both = PR_MDWE_REFUSE_EXEC_GAIN | PR_MDWE_NO_INHERIT;
        assert_eq!(apply_mdwe_flags(s1, both), Err(SyscallError::EPERM));

        // Latching REFUSE_EXEC_GAIN | NO_INHERIT directly from 0 succeeds, is
        // immutable afterward, and drops MDWE on fork/exec inheritance.
        let s2 = apply_mdwe_flags(0, both).unwrap();
        assert_eq!(s2, both);
        assert_eq!(apply_mdwe_flags(s2, both), Ok(both));
        assert_eq!(
            apply_mdwe_flags(s2, PR_MDWE_REFUSE_EXEC_GAIN),
            Err(SyscallError::EPERM)
        );
        assert_eq!(apply_mdwe_flags(s2, 0), Err(SyscallError::EPERM));
        assert_eq!(crate::process::inherit_mdwe_flags(s2), 0);
    }
}
