//! 33 Linux P3 compatibility syscalls (`322/386 -> 355/386`):
//! - Classic POSIX / Linux compat (17): `getdents(78)`, `personality(135)`, `ustat(136)`,
//!   `sysfs(139)`, `vhangup(153)`, `adjtimex(159)`, `clock_adjtime(305)`, `acct(163)`,
//!   `swapon(167)`, `swapoff(168)`, `iopl(172)`, `ioperm(173)`, `ioprio_set(251)`,
//!   `ioprio_get(252)`, `kcmp(312)`, `restart_syscall(219)`, `name_to_handle_at(303)`,
//!   `open_by_handle_at(304)`, `remap_file_pages(216)`, `epoll_ctl_old(214)`,
//!   `epoll_wait_old(215)`
//! - Protection Keys & NUMA policy (9): `pkey_mprotect(329)`, `pkey_alloc(330)`,
//!   `pkey_free(331)`, `mbind(237)`, `set_mempolicy(238)`, `get_mempolicy(239)`,
//!   `migrate_pages(256)`, `move_pages(279)`, `set_mempolicy_home_node(450)`
//! - Kernel Key Retention Service (3): `add_key(248)`, `request_key(249)`, `keyctl(250)`

use super::*;
use core::sync::atomic::{AtomicI32, Ordering};

const CAP_DAC_READ_SEARCH: u32 = 2;
const CAP_SYS_RAWIO: u32 = 17;
const CAP_SYS_PTRACE: u32 = 19;
const CAP_SYS_PACCT: u32 = 20;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_SYS_NICE: u32 = 23;
const CAP_SYS_TIME: u32 = 25;
const CAP_SYS_TTY_CONFIG: u32 = 26;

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

fn caller_pid_namespace(
    caller_pid: ProcessId,
) -> Result<Option<crate::pid_namespace::PidNamespaceArc>, SyscallError> {
    crate::process::with_process_ref(caller_pid, |process| {
        let p = process.lock();
        crate::pid_namespace::owning_namespace(&p.pid_ns_chain)
    })
    .ok_or(SyscallError::ESRCH)
}

fn resolve_user_pid_in_caller_ns(
    caller_pid: ProcessId,
    raw_pid: i32,
    zero_is_self: bool,
) -> Result<ProcessId, SyscallError> {
    if raw_pid == 0 {
        return if zero_is_self {
            Ok(caller_pid)
        } else {
            Err(SyscallError::ESRCH)
        };
    }
    if raw_pid < 0 {
        return Err(SyscallError::ESRCH);
    }
    let ns = caller_pid_namespace(caller_pid)?;
    match ns {
        Some(ref pid_ns) => {
            crate::pid_namespace::resolve_pid_in_namespace(pid_ns, raw_pid as ProcessId)
                .ok_or(SyscallError::ESRCH)
        }
        None => Ok(raw_pid as ProcessId),
    }
}

/// Full Linux `ptrace_may_access(PTRACE_MODE_READ_REALCREDS)` DAC check
/// (dumpability, user_ns mapping, real/eff/saved UID+GID, permitted cap cover).
/// Returns `Ok(Some((caller_ctx, target_ctx)))` for cross-group targets so the
/// caller invokes `lsm::hook_ptrace(...)` directly (keeping LSM census parity).
fn authorize_ptrace_read_dac(
    caller_pid: ProcessId,
    target_pid: ProcessId,
    target_arc: &ProcessArc,
) -> Result<Option<(lsm::ProcessCtx, lsm::ProcessCtx)>, SyscallError> {
    if target_pid == caller_pid {
        return Ok(None);
    }
    let (
        caller_group,
        caller_user_ns,
        caller_ruid,
        caller_rgid,
        caller_cap_perm,
        caller_has_ptrace,
        caller_ctx,
        caller_domain,
    ) = crate::process::with_process_ref(caller_pid, |process| -> Result<_, SyscallError> {
        let p = process.lock();
        let c_arc = p.shared_credentials();
        let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let lsm_ctx = lsm_process_ctx_from(&p)?;
        Ok((
            Arc::clone(&p.thread_group),
            Arc::clone(&p.user_ns),
            p.user_ns.map_uid_from_ns(c.uid),
            p.user_ns.map_gid_from_ns(c.gid),
            c.cap_permitted,
            c.has_cap(CAP_SYS_PTRACE),
            lsm_ctx,
            p.landlock_domain.clone(),
        ))
    })
    .ok_or(SyscallError::ESRCH)??;

    let (same_group, dac_ok, target_ctx) = {
        let t = target_arc.lock();
        if matches!(t.state, ProcessState::Zombie | ProcessState::Terminated) {
            return Err(SyscallError::ESRCH);
        }
        if !LandlockDomain::is_same_or_ancestor(caller_domain.as_ref(), t.landlock_domain.as_ref())
        {
            return Err(SyscallError::EPERM);
        }
        if Arc::ptr_eq(&t.thread_group, &caller_group) {
            (true, true, lsm_process_ctx_from(&t)?)
        } else {
            let (uid, euid, suid, gid, egid, sgid, cap_permitted) = {
                let tc_arc = t.shared_credentials();
                let c = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                (
                    c.uid,
                    c.euid,
                    c.suid,
                    c.gid,
                    c.egid,
                    c.sgid,
                    c.cap_permitted,
                )
            };
            let target_ctx = lsm_process_ctx_from(&t)?;
            let (mm_dumpable, mm_user_ns) = {
                let mm = t.mm.lock();
                (mm.dumpable, Arc::clone(&mm.user_ns))
            };
            let same_user_ns = Arc::ptr_eq(&caller_user_ns, &t.user_ns)
                && Arc::ptr_eq(&caller_user_ns, &mm_user_ns);
            let ns_ok = (Arc::ptr_eq(&caller_user_ns, &t.user_ns)
                || crate::signal::user_namespace_is_strict_ancestor(&caller_user_ns, &t.user_ns))
                && (Arc::ptr_eq(&caller_user_ns, &mm_user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        &caller_user_ns,
                        &mm_user_ns,
                    ));
            // N-22: Cross-process ptrace read DAC requires CAP_SYS_PTRACE only
            // (never CAP_SYS_NICE), matching Linux `ptrace_may_access(READ_REALCREDS)`.
            let (permitted, _) = super::ptrace::ptrace_dac_permits(
                caller_has_ptrace,
                ns_ok,
                same_user_ns,
                mm_dumpable,
                caller_ruid,
                caller_rgid,
                caller_cap_perm,
                t.user_ns.map_uid_from_ns(uid),
                t.user_ns.map_uid_from_ns(euid),
                t.user_ns.map_uid_from_ns(suid),
                t.user_ns.map_gid_from_ns(gid),
                t.user_ns.map_gid_from_ns(egid),
                t.user_ns.map_gid_from_ns(sgid),
                cap_permitted,
            );
            (false, permitted, target_ctx)
        }
    };

    if same_group {
        return Ok(None);
    }
    if !dac_ok {
        return Err(SyscallError::EPERM);
    }
    Ok(Some((caller_ctx, target_ctx)))
}

// ============================================================================
// 1. Classic POSIX / Linux Compat Syscalls
// ============================================================================

/// getdents(78) - legacy 64-bit `struct linux_dirent` directory reader.
pub(super) fn sys_getdents(fd: u32, dirp: *mut u8, count: u32) -> SyscallResult {
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    if dirp.is_null() || count == 0 {
        return Err(SyscallError::EINVAL);
    }
    let cb = get_vfs_modern_mount_callbacks()?;
    (cb.readdir_legacy)(fd_i32, count as usize, dirp)
}

/// Fast-leaf `personality(persona)` (135) using `with_current_process_locked_on_cpu`.
#[inline(never)]
pub(super) fn sys_personality_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    persona: u64,
) -> Option<SyscallResult> {
    let (prev, changed) = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let old = proc.personality;
        let mut mutated = false;
        if (persona as u32) != u32::MAX && old != persona as u32 {
            proc.personality = persona as u32;
            mutated = true;
        }
        (old, mutated)
    })?;
    if changed {
        crate::process::bump_current_task_slow_event_seq();
    }
    Some(Ok(prev as usize))
}

/// personality(135) - get or set the process execution domain.
pub(super) fn sys_personality(persona: u64) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (prev, changed) = crate::process::with_process_ref(pid, |process| {
        let mut proc = process.lock();
        let old = proc.personality;
        let mut mutated = false;
        if (persona as u32) != u32::MAX && old != persona as u32 {
            proc.personality = persona as u32;
            mutated = true;
        }
        (old, mutated)
    })
    .ok_or(SyscallError::ESRCH)?;
    if changed {
        crate::process::bump_current_task_slow_event_seq();
    }
    Ok(prev as usize)
}

/// ustat(136) - obsolete filesystem statistics query.
pub(super) fn sys_ustat(dev: u32, ubuf: *mut u8) -> SyscallResult {
    if ubuf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // Linux x86-64 `struct ustat` (32 bytes):
    //   0..4: f_tfree (i32), 4..8: pad, 8..16: f_tinode (u64),
    //   16..22: f_fname ([u8; 6]), 22..28: f_fpack ([u8; 6]), 28..32: pad
    if dev != 0 && dev != 1 {
        return Err(SyscallError::EINVAL);
    }
    let ext = get_vfs_extended_callbacks()?;
    let st = (ext.statfs)("/")?;
    let mut raw = [0u8; 32];
    let free_blocks = (st.f_bfree.min(i32::MAX as u64)) as i32;
    raw[0..4].copy_from_slice(&free_blocks.to_ne_bytes());
    raw[8..16].copy_from_slice(&st.f_ffree.to_ne_bytes());
    copy_to_user(ubuf, &raw)?;
    Ok(0)
}

const REGISTERED_FS_NAMES: [&str; 12] = [
    "ramfs", "tmpfs", "proc", "devfs", "devpts", "sysfs", "ext2", "ext4", "cgroup2", "overlay",
    "squashfs", "iso9660",
];

/// sysfs(139) - query registered kernel filesystem types.
pub(super) fn sys_sysfs(option: i32, arg1: usize, arg2: usize) -> SyscallResult {
    match option {
        1 => {
            let ptr = arg1 as *const u8;
            with_user_path_str(ptr, |name| {
                REGISTERED_FS_NAMES
                    .iter()
                    .position(|&fs| fs == name)
                    .ok_or(SyscallError::EINVAL)
            })
        }
        2 => {
            let idx = arg1;
            let dst = arg2 as *mut u8;
            if dst.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let &fs = REGISTERED_FS_NAMES.get(idx).ok_or(SyscallError::EINVAL)?;
            let bytes = fs.as_bytes();
            let mut buf = [0u8; 32];
            buf[..bytes.len()].copy_from_slice(bytes);
            buf[bytes.len()] = 0;
            copy_to_user(dst, &buf[..bytes.len() + 1])?;
            Ok(0)
        }
        3 => Ok(REGISTERED_FS_NAMES.len()),
        _ => Err(SyscallError::EINVAL),
    }
}

/// vhangup(153) - simulate hangup on the caller's controlling terminal.
pub(super) fn sys_vhangup() -> SyscallResult {
    if !current_has_root_cap(CAP_SYS_TTY_CONFIG)? {
        return Err(SyscallError::EPERM);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let job = crate::process::with_process_ref(pid, |p| p.lock().thread_group.job())
        .ok_or(SyscallError::ESRCH)?;
    let _ = crate::pty::vhangup_session_ctty(job);
    if let Some((old_fg, drained_bits)) =
        crate::process::console_tty_release_session_for_hangup(job)
    {
        crate::syscall::helpers::wake_all_stdin_waiters_on_handoff();
        crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGHUP);
        crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGCONT);
        crate::tty::deliver_latched_signals_after_hangup(old_fg, drained_bits);
    }
    Ok(0)
}

/// adjtimex(159) - read or tune kernel clock parameters (`struct timex`, 208B).
pub(super) fn sys_adjtimex(txc_ptr: *mut u8) -> SyscallResult {
    sys_clock_adjtime(0, txc_ptr)
}

/// clock_adjtime(305) - POSIX clock tuning/query (`struct timex`, 208B).
pub(super) fn sys_clock_adjtime(clk_id: i32, txc_ptr: *mut u8) -> SyscallResult {
    const CLOCK_REALTIME_ID: i32 = 0;
    const CLOCK_TAI_ID: i32 = 11;
    const ADJ_OFFSET_SS_READ: u32 = 0xa001;
    const STA_UNSYNC: i32 = 0x0040;
    const TIME_ERROR_STATE: usize = 5;

    if clk_id != CLOCK_REALTIME_ID && clk_id != CLOCK_TAI_ID {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if txc_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 208];
    copy_from_user(&mut raw, txc_ptr as *const u8)?;
    let modes = u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if modes != 0 && modes != ADJ_OFFSET_SS_READ {
        if !current_has_root_cap(CAP_SYS_TIME)? {
            return Err(SyscallError::EPERM);
        }
        return Err(SyscallError::EOPNOTSUPP);
    }

    let now_ns = crate::time::realtime_ns();
    let tv_sec = (now_ns / 1_000_000_000) as i64;
    let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;
    // Populate read-only fields: maxerror@24, esterror@32, status@40, precision@56,
    // tolerance@64, time@72..88, tick@88..96.
    raw[24..32].copy_from_slice(&(16_000_000i64).to_ne_bytes());
    raw[32..40].copy_from_slice(&(16_000_000i64).to_ne_bytes());
    raw[40..44].copy_from_slice(&STA_UNSYNC.to_ne_bytes());
    raw[56..64].copy_from_slice(&(1i64).to_ne_bytes());
    raw[64..72].copy_from_slice(&(32_768_000i64).to_ne_bytes());
    raw[72..80].copy_from_slice(&tv_sec.to_ne_bytes());
    raw[80..88].copy_from_slice(&tv_usec.to_ne_bytes());
    raw[88..96].copy_from_slice(&(10_000i64).to_ne_bytes());
    copy_to_user(txc_ptr, &raw)?;
    Ok(TIME_ERROR_STATE)
}

/// acct(163) - enable or disable BSD process accounting.
///
/// Scoped to the initial user and PID namespaces (per-child-PID-namespace
/// accounting sessions are not yet implemented; callers inside a non-initial
/// PID namespace receive `EPERM` so they cannot perturb host accounting).
/// Pathnames follow the kernel-wide UTF-8 `with_user_path_str` contract
/// (`EINVAL` on non-UTF-8 byte sequences).
pub(super) fn sys_acct(filename: *const u8) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (in_root_ns, creds_arc, thread_group) = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let in_root_pid_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
            .is_none_or(|ns| ns.is_root());
        let in_root = proc.user_ns.is_root() && in_root_pid_ns;
        (
            in_root,
            proc.shared_credentials(),
            Arc::clone(&proc.thread_group),
        )
    })
    .ok_or(SyscallError::ESRCH)?;
    if !in_root_ns {
        return Err(SyscallError::EPERM);
    }
    let allowed = creds_arc
        .begin_authorization()
        .read()
        .has_cap(CAP_SYS_PACCT);
    if !allowed {
        return Err(SyscallError::EPERM);
    }
    thread_group.mark_acct_su();
    if filename.is_null() {
        crate::acct::disable_acct();
        return Ok(0);
    }
    with_user_path_str(filename, |p| {
        crate::acct::enable_acct(p)?;
        Ok(0)
    })
}

/// swapon(167) - start swapping to file/device.
pub(super) fn sys_swapon(path: *const u8, swapflags: i32) -> SyscallResult {
    if !current_has_root_cap(CAP_SYS_ADMIN)? {
        return Err(SyscallError::EPERM);
    }
    if (swapflags & !crate::swap::SWAP_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    with_user_path_str(path, |p| {
        crate::swap::swapon_path(p, swapflags)?;
        Ok(0)
    })
}

/// swapoff(168) - stop swapping to file/device.
pub(super) fn sys_swapoff(path: *const u8) -> SyscallResult {
    if !current_has_root_cap(CAP_SYS_ADMIN)? {
        return Err(SyscallError::EPERM);
    }
    with_user_path_str(path, |p| {
        crate::swap::swapoff_path(p)?;
        Ok(0)
    })
}

/// iopl(172) - change I/O privilege level (Ring-3 I/O ports isolated).
pub(super) fn sys_iopl(level: u32) -> SyscallResult {
    if level > 3 {
        return Err(SyscallError::EINVAL);
    }
    if level > 0 && !current_has_root_cap(CAP_SYS_RAWIO)? {
        return Err(SyscallError::EPERM);
    }
    if level == 0 {
        return Ok(0);
    }
    Err(SyscallError::EOPNOTSUPP)
}

/// ioperm(173) - set port I/O permissions (Ring-3 I/O ports isolated).
pub(super) fn sys_ioperm(from: usize, num: usize, turn_on: i32) -> SyscallResult {
    if from.checked_add(num).is_none_or(|e| e > 0x10000) {
        return Err(SyscallError::EINVAL);
    }
    if turn_on != 0 && !current_has_root_cap(CAP_SYS_RAWIO)? {
        return Err(SyscallError::EPERM);
    }
    if turn_on == 0 {
        return Ok(0);
    }
    Err(SyscallError::EOPNOTSUPP)
}

/// Fast-leaf `ioprio_set(IOPRIO_WHO_PROCESS, 0, ioprio)` (251) for non-RT classes.
#[inline(never)]
pub(super) fn sys_ioprio_set_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    which: i32,
    who: i32,
    ioprio: i32,
) -> Option<SyscallResult> {
    const IOPRIO_WHO_PROCESS: i32 = 1;
    const IOPRIO_CLASS_RT: i32 = 1;
    const IOPRIO_CLASS_IDLE: i32 = 3;
    if which != IOPRIO_WHO_PROCESS || who != 0 {
        return None;
    }
    let class = (ioprio >> 13) & 0x7;
    let data = ioprio & 0x1fff;
    if !(0..=IOPRIO_CLASS_IDLE).contains(&class) || (class != 0 && data > 7) {
        return Some(Err(SyscallError::EINVAL));
    }
    if class == IOPRIO_CLASS_RT {
        return None;
    }
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.ioprio = ioprio as u16;
    })?;
    Some(Ok(0))
}

/// ioprio_set(251) - set I/O scheduling class and priority.
pub(super) fn sys_ioprio_set(which: i32, who: i32, ioprio: i32) -> SyscallResult {
    const IOPRIO_WHO_PROCESS: i32 = 1;
    const IOPRIO_WHO_PGRP: i32 = 2;
    const IOPRIO_WHO_USER: i32 = 3;
    const IOPRIO_CLASS_RT: i32 = 1;
    const IOPRIO_CLASS_IDLE: i32 = 3;

    let class = (ioprio >> 13) & 0x7;
    let data = ioprio & 0x1fff;
    if !(0..=IOPRIO_CLASS_IDLE).contains(&class) || (class != 0 && data > 7) {
        return Err(SyscallError::EINVAL);
    }
    if class == IOPRIO_CLASS_RT
        && !current_has_root_cap(CAP_SYS_NICE)?
        && !current_has_root_cap(CAP_SYS_ADMIN)?
    {
        return Err(SyscallError::EPERM);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (caller_uid, caller_euid, caller_pgid, caller_user_ns_id, caller_pid_ns, is_nice_admin) =
        crate::process::with_process_ref(caller_pid, |process| -> Result<_, SyscallError> {
            let p = process.lock();
            let c_arc = p.shared_credentials();
            let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            Ok((
                c.uid,
                c.euid,
                p.thread_group.pgid(),
                p.user_ns.id().raw(),
                crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                p.user_ns.is_root() && (c.has_cap(CAP_SYS_NICE) || c.has_cap(CAP_SYS_ADMIN)),
            ))
        })
        .ok_or(SyscallError::ESRCH)??;

    match which {
        IOPRIO_WHO_PROCESS => {
            let target_pid = resolve_user_pid_in_caller_ns(caller_pid, who, true)?;
            let target = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
            let mut used_priv = false;
            {
                let mut tp = target.lock();
                if target_pid != caller_pid {
                    let owned_by_caller = {
                        let tc_arc = tp.shared_credentials();
                        let same_owner = match tc_arc.try_read() {
                            Some(tc) => {
                                tp.user_ns.id().raw() == caller_user_ns_id
                                    && (tc.uid == caller_euid || tc.euid == caller_euid)
                            }
                            // Preserve baseline privileged authorization under target
                            // credential contention rather than introducing EAGAIN.
                            None if is_nice_admin => false,
                            None => return Err(SyscallError::EAGAIN),
                        };
                        same_owner
                    };
                    if !owned_by_caller {
                        if !is_nice_admin {
                            return Err(SyscallError::EPERM);
                        }
                        used_priv = true;
                    }
                }
                tp.ioprio = ioprio as u16;
            }
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            Ok(0)
        }
        IOPRIO_WHO_PGRP => {
            if who < 0 {
                return Err(SyscallError::ESRCH);
            }
            let target_pgid = if who == 0 {
                caller_pgid
            } else {
                match &caller_pid_ns {
                    Some(ns) => {
                        crate::pid_namespace::resolve_pid_in_namespace(ns, who as ProcessId)
                            .ok_or(SyscallError::ESRCH)?
                    }
                    None => who as ProcessId,
                }
            };
            let mut used_priv = false;
            {
                let table = crate::process::PROCESS_TABLE.lock();
                let mut matched = 0usize;
                for slot in table.iter() {
                    let Some(proc_arc) = slot else { continue };
                    let p = proc_arc.lock();
                    if let Some(ref ns) = caller_pid_ns {
                        if ns.lookup_ns_pid(p.pid).is_none() {
                            continue;
                        }
                    }
                    if p.thread_group.pgid() != target_pgid {
                        continue;
                    }
                    matched += 1;
                    if p.pid != caller_pid {
                        let owned_by_caller = {
                            let tc_arc = p.shared_credentials();
                            let same_owner = match tc_arc.try_read() {
                                Some(tc) => {
                                    p.user_ns.id().raw() == caller_user_ns_id
                                        && (tc.uid == caller_euid || tc.euid == caller_euid)
                                }
                                None if is_nice_admin => false,
                                None => return Err(SyscallError::EAGAIN),
                            };
                            same_owner
                        };
                        if !owned_by_caller {
                            if !is_nice_admin {
                                return Err(SyscallError::EPERM);
                            }
                            used_priv = true;
                        }
                    }
                }
                if matched == 0 {
                    return Err(SyscallError::ESRCH);
                }
                for slot in table.iter() {
                    let Some(proc_arc) = slot else { continue };
                    let mut p = proc_arc.lock();
                    if let Some(ref ns) = caller_pid_ns {
                        if ns.lookup_ns_pid(p.pid).is_none() {
                            continue;
                        }
                    }
                    if p.thread_group.pgid() == target_pgid {
                        p.ioprio = ioprio as u16;
                    }
                }
            }
            if used_priv {
                crate::process::mark_current_acct_su();
            }
            Ok(0)
        }
        IOPRIO_WHO_USER => {
            if who < 0 {
                return Err(SyscallError::ESRCH);
            }
            let target_uid = if who == 0 { caller_uid } else { who as u32 };
            let cross_user = target_uid != caller_euid && target_uid != caller_uid;
            if cross_user && !is_nice_admin {
                return Err(SyscallError::EPERM);
            }
            {
                let table = crate::process::PROCESS_TABLE.lock();
                let mut matched = 0usize;
                for slot in table.iter() {
                    let Some(proc_arc) = slot else { continue };
                    let p = proc_arc.lock();
                    if let Some(ref ns) = caller_pid_ns {
                        if ns.lookup_ns_pid(p.pid).is_none() {
                            continue;
                        }
                    }
                    if p.user_ns.id().raw() != caller_user_ns_id {
                        continue;
                    }
                    let tc_arc = p.shared_credentials();
                    let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    if tc.uid == target_uid {
                        matched += 1;
                    }
                }
                if matched == 0 {
                    return Err(SyscallError::ESRCH);
                }
                for slot in table.iter() {
                    let Some(proc_arc) = slot else { continue };
                    let mut p = proc_arc.lock();
                    if let Some(ref ns) = caller_pid_ns {
                        if ns.lookup_ns_pid(p.pid).is_none() {
                            continue;
                        }
                    }
                    if p.user_ns.id().raw() != caller_user_ns_id {
                        continue;
                    }
                    let matches_uid = {
                        let tc_arc = p.shared_credentials();
                        let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                        tc.uid == target_uid
                    };
                    if matches_uid {
                        p.ioprio = ioprio as u16;
                    }
                }
            }
            if cross_user {
                crate::process::mark_current_acct_su();
            }
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Fast-leaf `ioprio_get(IOPRIO_WHO_PROCESS, 0)` (252) avoiding credential/namespace locks.
#[inline(never)]
pub(super) fn sys_ioprio_get_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    which: i32,
    who: i32,
) -> Option<SyscallResult> {
    const IOPRIO_WHO_PROCESS: i32 = 1;
    if which != IOPRIO_WHO_PROCESS || who != 0 {
        return None;
    }
    let val = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| proc.ioprio)?;
    Some(Ok(val as usize))
}

/// ioprio_get(252) - query I/O scheduling class and priority.
pub(super) fn sys_ioprio_get(which: i32, who: i32) -> SyscallResult {
    const IOPRIO_WHO_PROCESS: i32 = 1;
    const IOPRIO_WHO_PGRP: i32 = 2;
    const IOPRIO_WHO_USER: i32 = 3;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (caller_uid, caller_pgid, caller_user_ns_id, caller_pid_ns) =
        crate::process::with_process_ref(caller_pid, |process| -> Result<_, SyscallError> {
            let p = process.lock();
            let c_arc = p.shared_credentials();
            let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
            Ok((
                c.uid,
                p.thread_group.pgid(),
                p.user_ns.id().raw(),
                crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
            ))
        })
        .ok_or(SyscallError::ESRCH)??;

    let best_ioprio = |a: u16, b: u16| -> u16 {
        // Linux ioprio_best: higher priority = lower class (RT=1 < BE=2 < IDLE=3; NONE=0 treated as BE/4).
        let rank = |v: u16| -> (u16, u16) {
            let c = (v >> 13) & 0x7;
            let d = v & 0x1fff;
            if c == 0 {
                (2, 4)
            } else {
                (c, d)
            }
        };
        if rank(b) < rank(a) {
            b
        } else {
            a
        }
    };

    match which {
        IOPRIO_WHO_PROCESS => {
            let target_pid = resolve_user_pid_in_caller_ns(caller_pid, who, true)?;
            let target = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
            let prio = target.lock().ioprio;
            Ok(prio as usize)
        }
        IOPRIO_WHO_PGRP => {
            if who < 0 {
                return Err(SyscallError::ESRCH);
            }
            let target_pgid = if who == 0 {
                caller_pgid
            } else {
                match &caller_pid_ns {
                    Some(ns) => {
                        crate::pid_namespace::resolve_pid_in_namespace(ns, who as ProcessId)
                            .ok_or(SyscallError::ESRCH)?
                    }
                    None => who as ProcessId,
                }
            };
            let table = crate::process::PROCESS_TABLE.lock();
            let mut best: Option<u16> = None;
            for slot in table.iter() {
                let Some(proc_arc) = slot else { continue };
                let p = proc_arc.lock();
                if let Some(ref ns) = caller_pid_ns {
                    if ns.lookup_ns_pid(p.pid).is_none() {
                        continue;
                    }
                }
                if p.thread_group.pgid() == target_pgid {
                    best = Some(match best {
                        None => p.ioprio,
                        Some(cur) => best_ioprio(cur, p.ioprio),
                    });
                }
            }
            best.map(|v| v as usize).ok_or(SyscallError::ESRCH)
        }
        IOPRIO_WHO_USER => {
            if who < 0 {
                return Err(SyscallError::ESRCH);
            }
            let target_uid = if who == 0 { caller_uid } else { who as u32 };
            let table = crate::process::PROCESS_TABLE.lock();
            let mut best: Option<u16> = None;
            for slot in table.iter() {
                let Some(proc_arc) = slot else { continue };
                let p = proc_arc.lock();
                if let Some(ref ns) = caller_pid_ns {
                    if ns.lookup_ns_pid(p.pid).is_none() {
                        continue;
                    }
                }
                if p.user_ns.id().raw() != caller_user_ns_id {
                    continue;
                }
                let tc_arc = p.shared_credentials();
                let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                if tc.uid == target_uid {
                    best = Some(match best {
                        None => p.ioprio,
                        Some(cur) => best_ioprio(cur, p.ioprio),
                    });
                }
            }
            best.map(|v| v as usize).ok_or(SyscallError::ESRCH)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Per-boot CSPRNG-seeded bijective key pair `(xor_key, odd_multiplier)` for
/// `kcmp(2)` pointer ordering (`kc-memory-syscalls-11`).
static KCMP_OBFUSCATION_KEYS: spin::Once<(u64, u64)> = spin::Once::new();

#[inline]
fn kcmp_keys() -> (u64, u64) {
    *KCMP_OBFUSCATION_KEYS.call_once(|| {
        let mut raw = [0u8; 16];
        if security::fill_random(&mut raw).is_ok() {
            let k0 = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let k1 = u64::from_le_bytes(raw[8..16].try_into().unwrap()) | 1;
            return (k0, k1);
        }
        // Fallback for early boot / hosted unit tests when the CSPRNG is not
        // yet initialized: mix stack address + monotonic clock so the keys are
        // never a compile-time constant literal.
        let mut seed = (&raw as *const _ as u64)
            ^ crate::time::monotonic_ns().wrapping_mul(0x9e37_79b9_7f4a_7c15);
        seed ^= seed >> 33;
        let k0 = seed.wrapping_mul(0xff51_afd7_ed55_8ccd);
        let k1 = (k0.rotate_left(29) ^ 0xc4ce_b9fe_1a85_ec53) | 1;
        (k0, k1)
    })
}

#[inline]
fn kcmp_obfuscate(ptr_val: usize) -> u64 {
    let (k0, k1) = kcmp_keys();
    // Every step (XOR, right-xorshift, multiplication by an odd 64-bit integer)
    // is a bijection on `u64`, preserving collision-free strict total ordering.
    let mut x = (ptr_val as u64) ^ k0;
    x ^= x >> 33;
    x = x.wrapping_mul(k1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

#[inline]
pub(super) fn kcmp_order(a: usize, b: usize) -> usize {
    if a == b {
        0
    } else if kcmp_obfuscate(a) < kcmp_obfuscate(b) {
        1
    } else {
        2
    }
}

/// Fast-leaf self-comparison for `kcmp(pid, pid, type, 0, 0)` (312).
#[inline(never)]
pub(super) fn sys_kcmp_self_fast(
    pid1: i32,
    pid2: i32,
    ktype: i32,
    self_ns_tgid: u64,
) -> Option<SyscallResult> {
    if pid1 <= 0 || pid1 != pid2 || pid1 as u64 != self_ns_tgid {
        return None;
    }
    if matches!(ktype, 1..=6) {
        return Some(Ok(0));
    }
    None
}

/// kcmp(312) - compare whether two processes share a kernel resource.
pub(super) fn sys_kcmp(
    pid1: i32,
    pid2: i32,
    ktype: i32,
    idx1: usize,
    idx2: usize,
) -> SyscallResult {
    const KCMP_FILE: i32 = 0;
    const KCMP_VM: i32 = 1;
    const KCMP_FILES: i32 = 2;
    const KCMP_FS: i32 = 3;
    const KCMP_SIGHAND: i32 = 4;
    const KCMP_IO: i32 = 5;
    const KCMP_SYSVSEM: i32 = 6;
    const KCMP_EPOLL_TFD: i32 = 7;

    if pid1 <= 0 || pid2 <= 0 {
        return Err(SyscallError::ESRCH);
    }
    if !(KCMP_FILE..=KCMP_EPOLL_TFD).contains(&ktype) {
        return Err(SyscallError::EINVAL);
    }
    if ktype == KCMP_EPOLL_TFD {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let gpid1 = resolve_user_pid_in_caller_ns(caller_pid, pid1, false)?;
    let gpid2 = resolve_user_pid_in_caller_ns(caller_pid, pid2, false)?;
    let proc1 = get_process(gpid1).ok_or(SyscallError::ESRCH)?;
    let proc2 = get_process(gpid2).ok_or(SyscallError::ESRCH)?;

    // Authorize ptrace read access on BOTH targets BEFORE inspecting any target
    // descriptor or kernel object (prevents EBADF oracle and enforces dumpability,
    // user-namespace, permitted-capability, and `lsm::hook_ptrace` checks).
    if let Some((caller_ctx, target_ctx)) = authorize_ptrace_read_dac(caller_pid, gpid1, &proc1)? {
        lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(lsm_error_to_syscall)?;
    }
    if let Some((caller_ctx, target_ctx)) = authorize_ptrace_read_dac(caller_pid, gpid2, &proc2)? {
        lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(lsm_error_to_syscall)?;
    }

    let extract_id = |proc_arc: &ProcessArc, fd_idx: usize| -> Result<usize, SyscallError> {
        let p = proc_arc.lock();
        match ktype {
            KCMP_FILE => {
                if fd_idx > i32::MAX as usize {
                    return Err(SyscallError::EBADF);
                }
                let fd_obj = p.get_fd(fd_idx as i32).ok_or(SyscallError::EBADF)?;
                Ok(fd_obj.open_file_identity())
            }
            KCMP_VM => Ok(Arc::as_ptr(&p.mm) as usize),
            KCMP_FILES => Ok(Arc::as_ptr(&p.files) as usize),
            KCMP_FS => Ok(Arc::as_ptr(&p.fs) as usize),
            KCMP_SIGHAND => Ok(Arc::as_ptr(&p.sigactions) as usize),
            KCMP_IO => Ok(p.tgid),
            KCMP_SYSVSEM => Ok(p.ipc_ns.id().raw() as usize),
            _ => Err(SyscallError::EINVAL),
        }
    };

    let k1 = extract_id(&proc1, idx1)?;
    let k2 = extract_id(&proc2, idx2)?;
    Ok(kcmp_order(k1, k2))
}

/// restart_syscall(219) - restart an interrupted syscall block.
pub(super) fn sys_restart_syscall() -> SyscallResult {
    Err(SyscallError::EINTR)
}

/// name_to_handle_at(303) - obtain an opaque file handle (`(fs_id, ino)`) for a path.
pub(super) fn sys_name_to_handle_at(
    dfd: i32,
    name: *const u8,
    handle_ptr: *mut u8,
    mnt_id_ptr: *mut i32,
    flags: i32,
) -> SyscallResult {
    const AT_EMPTY_PATH_I32: i32 = 0x1000;
    const AT_SYMLINK_FOLLOW_I32: i32 = 0x400;
    const VALID_FLAGS: i32 = AT_EMPTY_PATH_I32 | AT_SYMLINK_FOLLOW_I32;
    const HANDLE_TYPE_FS_INO: i32 = 1;
    const HANDLE_PAYLOAD_BYTES: u32 = 24;

    if (flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if handle_ptr.is_null() || mnt_id_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut hdr = [0u8; 8];
    copy_from_user(&mut hdr, handle_ptr as *const u8)?;
    let user_bytes = u32::from_ne_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);

    let follow = (flags & AT_SYMLINK_FOLLOW_I32) != 0;
    let empty_path = (flags & AT_EMPTY_PATH_I32) != 0;
    let register = user_bytes >= HANDLE_PAYLOAD_BYTES;
    let cb = get_vfs_lease_handle_callbacks()?;
    let (fs_id, ino, handle_gen, mnt_id) = if name.is_null() {
        if !empty_path {
            return Err(SyscallError::EFAULT);
        }
        (cb.name_to_handle)(dfd, None, follow, true, register)?
    } else {
        with_user_path_str(name, |p| {
            (cb.name_to_handle)(dfd, Some(p), follow, empty_path && p.is_empty(), register)
        })?
    };

    if user_bytes < HANDLE_PAYLOAD_BYTES {
        // Linux name_to_handle_at(2): report required handle_bytes back and return EOVERFLOW.
        copy_to_user(handle_ptr, &HANDLE_PAYLOAD_BYTES.to_ne_bytes())?;
        return Err(SyscallError::EOVERFLOW);
    }

    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&HANDLE_PAYLOAD_BYTES.to_ne_bytes());
    out[4..8].copy_from_slice(&HANDLE_TYPE_FS_INO.to_ne_bytes());
    out[8..16].copy_from_slice(&fs_id.to_ne_bytes());
    out[16..24].copy_from_slice(&ino.to_ne_bytes());
    out[24..32].copy_from_slice(&handle_gen.to_ne_bytes());
    copy_to_user(handle_ptr, &out)?;
    copy_to_user(mnt_id_ptr as *mut u8, &mnt_id.to_ne_bytes())?;
    Ok(0)
}

/// open_by_handle_at(304) - open a file by opaque handle (requires CAP_DAC_READ_SEARCH).
pub(super) fn sys_open_by_handle_at(
    mount_fd: i32,
    handle_ptr: *const u8,
    flags: i32,
) -> SyscallResult {
    const HANDLE_TYPE_FS_INO: i32 = 1;
    const HANDLE_PAYLOAD_BYTES: u32 = 24;

    if !current_has_root_cap(CAP_DAC_READ_SEARCH)? {
        return Err(SyscallError::EPERM);
    }
    if mount_fd < 0 && mount_fd != AT_FDCWD {
        return Err(SyscallError::EBADF);
    }
    if handle_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut hdr = [0u8; 8];
    copy_from_user(&mut hdr, handle_ptr)?;
    let handle_bytes = u32::from_ne_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let handle_type = i32::from_ne_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if handle_bytes == 0 || handle_bytes > 128 {
        return Err(SyscallError::EINVAL);
    }
    if handle_type != HANDLE_TYPE_FS_INO || handle_bytes != HANDLE_PAYLOAD_BYTES {
        return Err(SyscallError::ESTALE);
    }
    let mut payload = [0u8; 24];
    let payload_ptr = (handle_ptr as usize)
        .checked_add(8)
        .ok_or(SyscallError::EFAULT)? as *const u8;
    copy_from_user(&mut payload, payload_ptr)?;
    let fs_id = u64::from_ne_bytes(payload[0..8].try_into().unwrap());
    let ino = u64::from_ne_bytes(payload[8..16].try_into().unwrap());
    let handle_gen = u64::from_ne_bytes(payload[16..24].try_into().unwrap());

    const O_CLOEXEC_U32: u32 = 0o2000000;
    let cloexec = (flags as u32 & O_CLOEXEC_U32) != 0;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let credentials = process.lock().shared_credentials();
    let credential_authorization = credentials.begin_authorization();
    let cred_gen_before = credentials.generation();
    // Reserve the descriptor slot before preparing/truncating the file so EMFILE
    // never mutates the target inode.
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let cb = get_vfs_lease_handle_callbacks()?;
    let prepared = (cb.open_by_handle)(
        mount_fd,
        fs_id,
        ino,
        handle_gen,
        flags as u32,
        &credential_authorization,
    )?;
    publish_prepared_open(
        &process,
        flags as u32,
        prepared,
        fd_reservation,
        credential_authorization,
        cred_gen_before,
    )
}

/// remap_file_pages(216) - deprecated nonlinear file mapping syscall.
pub(super) fn sys_remap_file_pages(
    addr: usize,
    size: usize,
    prot: usize,
    _pgoff: usize,
    _flags: usize,
) -> SyscallResult {
    if prot != 0 || (addr & 0xfff) != 0 || (size & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Err(SyscallError::EOPNOTSUPP)
}

/// epoll_ctl_old(214) - obsolete Linux 2.5 pre-ABI syscall.
pub(super) fn sys_epoll_ctl_old() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

/// epoll_wait_old(215) - obsolete Linux 2.5 pre-ABI syscall.
pub(super) fn sys_epoll_wait_old() -> SyscallResult {
    Err(SyscallError::ENOSYS)
}

// ============================================================================
// 2. Memory Protection Keys (329-331) & Multi-Node NUMA Policy/Migration (237-239, 256, 279, 450)
// ============================================================================

/// pkey_alloc(330) - allocate a memory protection key (requires hardware PKU).
pub(super) fn sys_pkey_alloc(flags: u32, access_rights: u32) -> SyscallResult {
    if flags != 0 || (access_rights & !0x3) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // CR4.PKE / PKRU hardware protection keys are not enabled -> ENOSPC per Linux pkey_alloc(2).
    Err(SyscallError::ENOSPC)
}

/// pkey_free(331) - free a previously allocated protection key.
pub(super) fn sys_pkey_free(_pkey: i32) -> SyscallResult {
    Err(SyscallError::EINVAL)
}

/// pkey_mprotect(329) - set protection on memory region with optional protection key.
pub(super) fn sys_pkey_mprotect(addr: usize, len: usize, prot: i32, pkey: i32) -> SyscallResult {
    if pkey == -1 {
        return sys_mprotect(addr, len, prot);
    }
    Err(SyscallError::EINVAL)
}

/// Parse and validate a user NUMA nodemask against the active online node mask.
///
/// Follows Linux `get_nodes()` ABI (`maxnode` is `max_node_id + 1`, with compatibility
/// for callers passing `maxnode == 1` for single-node bit 0). Any set bit outside
/// `mm::numa::online_nodes_mask()` is rejected with `EINVAL`.
fn parse_numa_nodemask(nodemask: *const u64, maxnode: usize) -> Result<u64, SyscallError> {
    if nodemask.is_null() || maxnode == 0 {
        return Ok(0);
    }
    if maxnode > 1024 {
        return Err(SyscallError::EINVAL);
    }
    let valid_bits = if maxnode == 1 { 1 } else { maxnode - 1 };
    let words = valid_bits.div_ceil(64).max(1);
    let online_nodes = mm::numa::online_nodes_mask();
    let mut result_mask = 0u64;
    for i in 0..words {
        let mut raw = [0u8; 8];
        let ptr = (nodemask as usize)
            .checked_add(i * 8)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut raw, ptr)?;
        let bits_before = i * 64;
        let rem_bits = valid_bits.saturating_sub(bits_before);
        let word_mask = if rem_bits >= 64 {
            u64::MAX
        } else if rem_bits == 0 {
            0
        } else {
            (1u64 << rem_bits) - 1
        };
        let word = u64::from_ne_bytes(raw) & word_mask;
        if i == 0 {
            if (word & !online_nodes) != 0 {
                return Err(SyscallError::EINVAL);
            }
            result_mask = word;
        } else if word != 0 {
            return Err(SyscallError::EINVAL);
        }
    }
    Ok(result_mask)
}

/// Normalize and validate `(pure_mode, raw_nodemask)` per Linux `mbind`/`set_mempolicy` rules.
pub(super) fn normalize_policy_nodemask(mode: u32, raw_mask: u64) -> Result<u64, SyscallError> {
    match mode {
        mm::numa::MPOL_DEFAULT | mm::numa::MPOL_LOCAL => Ok(0),
        mm::numa::MPOL_PREFERRED => {
            if raw_mask == 0 {
                Ok(0)
            } else {
                Ok(1u64 << raw_mask.trailing_zeros())
            }
        }
        mm::numa::MPOL_BIND | mm::numa::MPOL_INTERLEAVE => {
            if raw_mask == 0 {
                Err(SyscallError::EINVAL)
            } else {
                Ok(raw_mask)
            }
        }
        _ => Err(SyscallError::EINVAL),
    }
}

pub(super) fn validate_mpol_mode(mode: i32) -> Result<u32, SyscallError> {
    const MPOL_LOCAL: i32 = 4;
    let base = mode & 0xffff;
    let flags = (mode as u32) & !0xffff;
    // Allow MPOL_F_STATIC_NODES (1<<15) / MPOL_F_RELATIVE_NODES (1<<14) in low 16 bits.
    let pure_mode = base & 0x3fff;
    if flags != 0 || !(0..=MPOL_LOCAL).contains(&pure_mode) {
        return Err(SyscallError::EINVAL);
    }
    Ok(pure_mode as u32)
}

/// Update `mm.mbind_policies` over `[addr, end)` with `new_entry`, splitting any overlapping
/// ranges cleanly while enforcing `MAX_MBIND_RANGES`.
fn apply_mbind_policy_range(
    policies: &mut mm::AdmittedVec<crate::process::MbindPolicyRange>,
    new_entry: crate::process::MbindPolicyRange,
) -> Result<(), SyscallError> {
    const MAX_MBIND_RANGES: usize = 64;
    let addr = new_entry.start;
    let end = new_entry.end;
    // `MPOL_DEFAULT` removes any VMA-specific policy override over `[addr, end)` so
    // the range reverts to inheriting the calling thread's current policy.
    let clear_override = new_entry.mode == mm::numa::MPOL_DEFAULT
        && new_entry.home_node == mm::numa::MPOL_HOME_NODE_UNSET;

    let mut exact_idx = None;
    let mut any_overlap = false;
    for (idx, r) in policies.as_slice().iter().enumerate() {
        if r.start == addr && r.end == end && !any_overlap {
            exact_idx = Some(idx);
            any_overlap = true;
        } else if !(r.end <= addr || r.start >= end) {
            exact_idx = None;
            any_overlap = true;
            break;
        }
    }
    if let Some(idx) = exact_idx {
        if clear_override {
            let _ = policies.remove(idx);
        } else {
            policies.as_mut_slice()[idx] = new_entry;
        }
        return Ok(());
    }
    if !any_overlap {
        if clear_override {
            return Ok(());
        }
        if policies.len() >= MAX_MBIND_RANGES {
            return Err(SyscallError::ENOMEM);
        }
        policies
            .try_push(new_entry)
            .map_err(|_| SyscallError::ENOMEM)?;
        return Ok(());
    }

    let mut updated = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    for &r in policies.as_slice() {
        if r.end <= addr || r.start >= end {
            updated.try_push(r).map_err(|_| SyscallError::ENOMEM)?;
        } else {
            if r.start < addr {
                updated
                    .try_push(crate::process::MbindPolicyRange { end: addr, ..r })
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            if r.end > end {
                updated
                    .try_push(crate::process::MbindPolicyRange { start: end, ..r })
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
    }
    if !clear_override {
        if updated.len() >= MAX_MBIND_RANGES {
            return Err(SyscallError::ENOMEM);
        }
        updated
            .try_push(new_entry)
            .map_err(|_| SyscallError::ENOMEM)?;
    } else if updated.len() > MAX_MBIND_RANGES {
        return Err(SyscallError::ENOMEM);
    }
    *policies = updated;
    Ok(())
}

/// Fast-leaf `set_mempolicy(238)` without `PROCESS_TABLE` lookup.
#[inline(never)]
pub(super) fn sys_set_mempolicy_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    mode: i32,
    nodemask: *const u64,
    maxnode: usize,
) -> Option<SyscallResult> {
    let pure = match validate_mpol_mode(mode) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let raw_mask = match parse_numa_nodemask(nodemask, maxnode) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let eff_mask = match normalize_policy_nodemask(pure, raw_mask) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let changed = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let prev_mode = proc.numa_mempolicy;
        let prev_mask = proc.numa_nodemask;
        let prev_home = proc.numa_home_node;
        proc.numa_mempolicy = pure;
        proc.numa_nodemask = eff_mask;
        proc.numa_home_node = mm::numa::MPOL_HOME_NODE_UNSET;
        prev_mode != pure || prev_mask != eff_mask || prev_home != mm::numa::MPOL_HOME_NODE_UNSET
    })?;
    if changed {
        crate::process::bump_current_task_slow_event_seq();
    }
    Some(Ok(0))
}

/// set_mempolicy(238) - set default NUMA memory allocation policy for calling thread.
#[inline(never)]
pub(super) fn sys_set_mempolicy(mode: i32, nodemask: *const u64, maxnode: usize) -> SyscallResult {
    let pure = validate_mpol_mode(mode)?;
    let raw_mask = parse_numa_nodemask(nodemask, maxnode)?;
    let eff_mask = normalize_policy_nodemask(pure, raw_mask)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| {
        let mut proc = process.lock();
        proc.numa_mempolicy = pure;
        proc.numa_nodemask = eff_mask;
        proc.numa_home_node = mm::numa::MPOL_HOME_NODE_UNSET;
        proc.bump_task_slow_event_seq();
    })
    .ok_or(SyscallError::ESRCH)?;
    Ok(0)
}

/// Fast-leaf `get_mempolicy(239)` without `PROCESS_TABLE` lookup (single-node fast path
/// when querying only the cached process mode without `MPOL_F_ADDR`/`MPOL_F_NODE`/nodemask).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_get_mempolicy_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    cached_policy: u32,
    mode_ptr: *mut i32,
    nodemask_ptr: *mut u64,
    maxnode: usize,
    addr: usize,
    flags: u64,
) -> Option<SyscallResult> {
    const MPOL_F_NODE: u64 = 1 << 0;
    const MPOL_F_ADDR: u64 = 1 << 1;
    const MPOL_F_MEMS_ALLOWED: u64 = 1 << 2;
    const VALID_FLAGS: u64 = MPOL_F_NODE | MPOL_F_ADDR | MPOL_F_MEMS_ALLOWED;

    if (flags & !VALID_FLAGS) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (flags & MPOL_F_MEMS_ALLOWED) != 0 && (flags & (MPOL_F_ADDR | MPOL_F_NODE)) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (flags & MPOL_F_ADDR) == 0 && addr != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    // Multi-node topologies, explicit nodemask queries, and address/node queries run
    // through `sys_get_mempolicy` so real physical node and nodemask state are returned.
    if mm::numa::online_nodes_mask() != 1
        || (flags & (MPOL_F_ADDR | MPOL_F_NODE | MPOL_F_MEMS_ALLOWED)) != 0
        || (!nodemask_ptr.is_null() && maxnode > 0)
    {
        return None;
    }
    if !mode_ptr.is_null() {
        let out_mode = cached_policy as i32;
        if crate::usercopy::copy_to_user_safe_on_cpu(
            cpu,
            pid,
            mode_ptr as *mut u8,
            &out_mode.to_ne_bytes(),
        )
        .is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
    }
    Some(Ok(0))
}

/// get_mempolicy(239) - query process, range, or resident page NUMA memory policy and node.
#[inline(never)]
pub(super) fn sys_get_mempolicy(
    mode_ptr: *mut i32,
    nodemask_ptr: *mut u64,
    maxnode: usize,
    addr: usize,
    flags: u64,
) -> SyscallResult {
    const MPOL_F_NODE: u64 = 1 << 0;
    const MPOL_F_ADDR: u64 = 1 << 1;
    const MPOL_F_MEMS_ALLOWED: u64 = 1 << 2;
    const VALID_FLAGS: u64 = MPOL_F_NODE | MPOL_F_ADDR | MPOL_F_MEMS_ALLOWED;

    if (flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MPOL_F_MEMS_ALLOWED) != 0 && (flags & (MPOL_F_ADDR | MPOL_F_NODE)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MPOL_F_ADDR) == 0 && addr != 0 {
        return Err(SyscallError::EINVAL);
    }

    if (flags & MPOL_F_MEMS_ALLOWED) != 0 {
        if !nodemask_ptr.is_null() && maxnode > 0 {
            let words = (maxnode - 1).div_ceil(64).clamp(1, 16);
            let online = mm::numa::online_nodes_mask();
            for i in 0..words {
                let val: u64 = if i == 0 { online } else { 0 };
                let dst = (nodemask_ptr as usize)
                    .checked_add(i * 8)
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(dst, &val.to_ne_bytes())?;
            }
        }
        return Ok(0);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (policy, pol_mask, pol_home, cursor, mut resident_node, addr_mapped) =
        crate::process::with_process_ref(pid, |p| {
            let proc = p.lock();
            let cursor = proc
                .numa_interleave_cursor
                .load(core::sync::atomic::Ordering::Relaxed);
            if (flags & MPOL_F_ADDR) != 0 {
                let mm = proc.mm.lock();
                let found = mm
                    .mmap_regions
                    .range(..=addr)
                    .next_back()
                    .is_some_and(|(&s, &e)| s.saturating_add(mmap_region_len(e)) > addr);
                let (rmode, rmask, rhome) = mm.numa_policy_for_addr(
                    addr,
                    proc.numa_mempolicy,
                    proc.numa_nodemask,
                    proc.numa_home_node,
                );
                let res_node = if found && (flags & MPOL_F_NODE) != 0 && addr < USER_SPACE_TOP {
                    let root_phys = proc.memory_space as u64;
                    if root_phys != 0 {
                        let virt = x86_64::VirtAddr::new((addr & !0xfff) as u64);
                        unsafe {
                            mm::page_table::with_user_root_manager(root_phys, |mgr| {
                                mgr.inspect_user_leaf(virt).map(|leaf| {
                                    let phys = match leaf {
                                        mm::page_table::UserLeafEntry::Leaf4K { frame, .. }
                                        | mm::page_table::UserLeafEntry::Huge2M { frame, .. } => {
                                            frame.start_address().as_u64()
                                        }
                                    };
                                    mm::numa::node_for_phys_addr(phys)
                                })
                            })
                        }
                        .flatten()
                    } else {
                        None
                    }
                } else {
                    None
                };
                (rmode, rmask, rhome, cursor, res_node, found)
            } else {
                (
                    proc.numa_mempolicy,
                    proc.numa_nodemask,
                    proc.numa_home_node,
                    cursor,
                    None,
                    true,
                )
            }
        })
        .ok_or(SyscallError::ESRCH)?;
    if !addr_mapped {
        return Err(SyscallError::EFAULT);
    }

    // Per Linux `get_mempolicy(2)`: when `MPOL_F_ADDR | MPOL_F_NODE` queries a
    // valid mapping whose page is not yet resident, perform a read-fault probe
    // outside locks so the page is actually allocated under the effective policy
    // and report the physical node of the installed translation.
    if (flags & (MPOL_F_ADDR | MPOL_F_NODE)) == (MPOL_F_ADDR | MPOL_F_NODE)
        && resident_node.is_none()
        && addr < USER_SPACE_TOP
    {
        let mut probe = [0u8; 1];
        copy_from_user(&mut probe, (addr & !0xfff) as *const u8)?;
        resident_node = crate::process::with_process_ref(pid, |p| {
            let proc = p.lock();
            let root_phys = proc.memory_space as u64;
            if root_phys == 0 {
                return None;
            }
            let virt = x86_64::VirtAddr::new((addr & !0xfff) as u64);
            unsafe {
                mm::page_table::with_user_root_manager(root_phys, |mgr| {
                    mgr.inspect_user_leaf(virt).map(|leaf| {
                        let phys = match leaf {
                            mm::page_table::UserLeafEntry::Leaf4K { frame, .. }
                            | mm::page_table::UserLeafEntry::Huge2M { frame, .. } => {
                                frame.start_address().as_u64()
                            }
                        };
                        mm::numa::node_for_phys_addr(phys)
                    })
                })
            }
            .flatten()
        })
        .flatten();
    }

    if !mode_ptr.is_null() {
        let out_mode = if (flags & MPOL_F_NODE) != 0 {
            if let Some(node) = resident_node {
                node as i32
            } else {
                let local_node = mm::numa::current_cpu_numa_node();
                if (flags & MPOL_F_ADDR) != 0 || policy == mm::numa::MPOL_INTERLEAVE {
                    let mut zl = [0u16; mm::numa::MAX_ACPI_NUMA_NODES];
                    let zlen = mm::numa::build_policy_zonelist(
                        policy, pol_mask, local_node, pol_home, cursor, &mut zl,
                    );
                    if zlen > 0 {
                        zl[0] as i32
                    } else {
                        local_node as i32
                    }
                } else {
                    local_node as i32
                }
            }
        } else {
            policy as i32
        };
        copy_to_user(mode_ptr as *mut u8, &out_mode.to_ne_bytes())?;
    }
    if !nodemask_ptr.is_null() && maxnode > 0 {
        let words = (maxnode - 1).div_ceil(64).clamp(1, 16);
        for i in 0..words {
            let val: u64 = if i == 0 { pol_mask } else { 0 };
            let dst = (nodemask_ptr as usize)
                .checked_add(i * 8)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(dst, &val.to_ne_bytes())?;
        }
    }
    Ok(0)
}

/// Fast-leaf `mbind(237)` with in-place exact-range policy update (zero heap alloc).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mbind_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
    len: usize,
    mode: u64,
    nodemask: *const u64,
    maxnode: usize,
    flags: u32,
) -> Option<SyscallResult> {
    const MPOL_MF_STRICT: u32 = 1 << 0;
    const MPOL_MF_MOVE: u32 = 1 << 1;
    const MPOL_MF_MOVE_ALL: u32 = 1 << 2;
    const VALID_FLAGS: u32 = MPOL_MF_STRICT | MPOL_MF_MOVE | MPOL_MF_MOVE_ALL;

    if (flags & !VALID_FLAGS) != 0 || (addr & 0xfff) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (flags & MPOL_MF_MOVE_ALL) != 0 {
        return None;
    }
    // Delegate multi-node verification/migration flags to `sys_mbind`.
    if (flags & (MPOL_MF_STRICT | MPOL_MF_MOVE)) != 0 && mm::numa::online_nodes_mask() != 1 {
        return None;
    }
    let pure = match validate_mpol_mode(mode as i32) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let raw_mask = match parse_numa_nodemask(nodemask, maxnode) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let eff_mask = match normalize_policy_nodemask(pure, raw_mask) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if len == 0 {
        return Some(Ok(0));
    }
    let len_aligned = match len.checked_add(0xfff) {
        Some(v) => v & !0xfff,
        None => return Some(Err(SyscallError::EINVAL)),
    };
    let end = match addr
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
    {
        Some(e) => e,
        None => return Some(Err(SyscallError::ENOMEM)),
    };

    let res = crate::process::with_current_process_locked_on_cpu(
        cpu,
        pid,
        |proc| -> Result<(), SyscallError> {
            let mut mm = proc.mm.lock();
            let mut cur = addr;
            while cur < end {
                let Some((&vma_start, &entry)) = mm.mmap_regions.range(..=cur).next_back() else {
                    return Err(SyscallError::ENOMEM);
                };
                let vma_end = vma_start.saturating_add(mmap_region_len(entry));
                if vma_end <= cur {
                    return Err(SyscallError::ENOMEM);
                }
                cur = vma_end;
            }
            apply_mbind_policy_range(
                &mut mm.mbind_policies,
                crate::process::MbindPolicyRange {
                    start: addr,
                    end,
                    mode: pure,
                    nodemask: eff_mask,
                    home_node: mm::numa::MPOL_HOME_NODE_UNSET,
                },
            )
        },
    )?;
    Some(res.map(|()| 0))
}

/// mbind(237) - set NUMA memory policy for a virtual address range and optionally migrate pages.
#[inline(never)]
pub(super) fn sys_mbind(
    addr: usize,
    len: usize,
    mode: u64,
    nodemask: *const u64,
    maxnode: usize,
    flags: u32,
) -> SyscallResult {
    const MPOL_MF_STRICT: u32 = 1 << 0;
    const MPOL_MF_MOVE: u32 = 1 << 1;
    const MPOL_MF_MOVE_ALL: u32 = 1 << 2;
    const VALID_FLAGS: u32 = MPOL_MF_STRICT | MPOL_MF_MOVE | MPOL_MF_MOVE_ALL;

    if (flags & !VALID_FLAGS) != 0 || (addr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MPOL_MF_MOVE_ALL) != 0 && !current_has_root_cap(CAP_SYS_NICE)? {
        return Err(SyscallError::EPERM);
    }
    let pure = validate_mpol_mode(mode as i32)?;
    let raw_mask = parse_numa_nodemask(nodemask, maxnode)?;
    let eff_mask = normalize_policy_nodemask(pure, raw_mask)?;
    if len == 0 {
        return Ok(0);
    }
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let end = addr
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
        .ok_or(SyscallError::ENOMEM)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let do_move = (flags & (MPOL_MF_MOVE | MPOL_MF_MOVE_ALL)) != 0;
    let is_strict = (flags & MPOL_MF_STRICT) != 0;
    let new_entry = crate::process::MbindPolicyRange {
        start: addr,
        end,
        mode: pure,
        nodemask: eff_mask,
        home_node: mm::numa::MPOL_HOME_NODE_UNSET,
    };

    let check_vma_coverage = |mm: &crate::process::MmState| -> Result<(), SyscallError> {
        let mut cur = addr;
        while cur < end {
            let Some((&vma_start, &entry)) = mm.mmap_regions.range(..=cur).next_back() else {
                return Err(SyscallError::ENOMEM);
            };
            let vma_end = vma_start.saturating_add(mmap_region_len(entry));
            if vma_end <= cur {
                return Err(SyscallError::ENOMEM);
            }
            cur = vma_end;
        }
        Ok(())
    };

    if is_strict && !do_move && eff_mask != 0 && mm::numa::online_nodes_mask() != 1 {
        // Strict-only verification (`MPOL_MF_STRICT` without `MPOL_MF_MOVE*`):
        // verify resident page placement BEFORE committing the new policy so a
        // failing check returns `EIO` without leaving a mutated range behind.
        // Track `(mm_exec_gen, lazy_anon_resident_bytes, root_phys)` across any
        // `cond_resched()` window and restart from `addr` if a sibling thread
        // faulted or altered mappings while locks were released.
        const MAX_STRICT_RESTARTS: usize = 8;
        let mut cursor_va = addr;
        let mut restarts = 0usize;
        let mut expected_snapshot: Option<(u64, u64, u64)> = None;
        let mut batch = [(0usize, 0u64, false); 64];
        loop {
            let mut finished_clean = false;
            {
                let proc = process.lock();
                let mut mm = proc.mm.lock();
                // Quiesce concurrent per-VMA fault readers and fold any pending
                // resident bytes BEFORE snapshotting and scanning this window so
                // no CLONE_VM sibling can fault a page onto a disallowed node
                // mid-verification.
                mm.quiesce_vma_readers();
                check_vma_coverage(&mm)?;
                let root_phys = proc.memory_space as u64;
                let cur_snap = (mm.mm_exec_gen, mm.lazy_anon_resident_bytes, root_phys);
                if let Some(prev) = expected_snapshot {
                    if prev != cur_snap {
                        restarts += 1;
                        if restarts > MAX_STRICT_RESTARTS {
                            return Err(SyscallError::EAGAIN);
                        }
                        cursor_va = addr;
                    }
                }
                expected_snapshot = Some(cur_snap);
                if root_phys == 0 {
                    apply_mbind_policy_range(&mut mm.mbind_policies, new_entry)?;
                    finished_clean = true;
                } else {
                    let mut batches_in_window = 0usize;
                    while cursor_va < end && batches_in_window < 16 {
                        let (count, next_va) = unsafe {
                            mm::page_table::with_user_root_manager(root_phys, |mgr| {
                                mgr.collect_present_user_leaves_in_range(cursor_va, end, &mut batch)
                            })
                        }
                        .unwrap_or((0, end));
                        for &(_va, phys, _is_huge) in &batch[..count] {
                            let cur_node = mm::numa::node_for_phys_addr(phys);
                            let in_mask =
                                (cur_node as usize) < 64 && (eff_mask & (1u64 << cur_node)) != 0;
                            if !in_mask {
                                return Err(SyscallError::EIO);
                            }
                        }
                        batches_in_window += 1;
                        if next_va <= cursor_va {
                            cursor_va = end;
                            break;
                        }
                        cursor_va = next_va;
                    }
                    if cursor_va >= end {
                        apply_mbind_policy_range(&mut mm.mbind_policies, new_entry)?;
                        finished_clean = true;
                    }
                }
            }
            if finished_clean {
                return Ok(0);
            }
            crate::scheduler_hook::cond_resched();
        }
    }

    {
        let proc = process.lock();
        let mut mm = proc.mm.lock();
        check_vma_coverage(&mm)?;
        apply_mbind_policy_range(&mut mm.mbind_policies, new_entry)?;
    }

    // Enforce `MPOL_MF_MOVE` / `MPOL_MF_MOVE_ALL` (and optional `MPOL_MF_STRICT`) on resident pages.
    if do_move && eff_mask != 0 && mm::numa::online_nodes_mask() != 1 {
        let local_node = mm::numa::current_cpu_numa_node();
        let mut cursor_va = addr;
        let mut page_seq = 0u64;
        let mut strict_failed = false;
        let mut batch = [(0usize, 0u64, false); 64];

        while cursor_va < end {
            let (count, next_va) = {
                let proc = process.lock();
                let root_phys = proc.memory_space as u64;
                if root_phys == 0 {
                    break;
                }
                unsafe {
                    mm::page_table::with_user_root_manager(root_phys, |mgr| {
                        mgr.collect_present_user_leaves_in_range(cursor_va, end, &mut batch)
                    })
                }
                .unwrap_or((0, end))
            };

            for &(va, phys, is_huge) in &batch[..count] {
                let cur_node = mm::numa::node_for_phys_addr(phys);
                let in_mask = (cur_node as usize) < 64 && (eff_mask & (1u64 << cur_node)) != 0;
                if !in_mask {
                    let dst_node = if pure == mm::numa::MPOL_INTERLEAVE {
                        mm::numa::select_policy_node(
                            mm::numa::MPOL_INTERLEAVE,
                            eff_mask,
                            local_node,
                            page_seq,
                        )
                    } else {
                        mm::numa::closest_node_in_mask(cur_node, eff_mask)
                            .unwrap_or(eff_mask.trailing_zeros() as u16)
                    };
                    if is_huge {
                        if is_strict {
                            strict_failed = true;
                        }
                    } else {
                        match crate::kcompactd::migrate_user_va_to_numa_node(&process, va, dst_node)
                        {
                            Ok(_) | Err(crate::kcompactd::NumaMigrateError::NotResident) => {}
                            Err(_) => {
                                if is_strict {
                                    strict_failed = true;
                                }
                            }
                        }
                    }
                }
                page_seq = page_seq.wrapping_add(1);
            }
            if next_va <= cursor_va {
                break;
            }
            cursor_va = next_va;
            crate::scheduler_hook::cond_resched();
        }
        if strict_failed {
            return Err(SyscallError::EIO);
        }
    }

    Ok(0)
}

/// migrate_pages(256) - migrate resident private anonymous pages of a process from
/// `old_nodes` to `new_nodes`, returning the number of pages that could not be moved.
pub(super) fn sys_migrate_pages(
    pid: i32,
    maxnode: usize,
    old_nodes: *const u64,
    new_nodes: *const u64,
) -> SyscallResult {
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_pid = resolve_user_pid_in_caller_ns(caller_pid, pid, true)?;
    let target = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
    if let Some((caller_ctx, target_ctx)) =
        authorize_ptrace_read_dac(caller_pid, target_pid, &target)?
    {
        lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(lsm_error_to_syscall)?;
    }
    let old_mask = parse_numa_nodemask(old_nodes, maxnode)?;
    let new_mask = parse_numa_nodemask(new_nodes, maxnode)?;
    let move_from = old_mask & !new_mask;
    if move_from == 0 || new_mask == 0 || mm::numa::online_nodes_mask() == 1 {
        return Ok(0);
    }

    let mut cursor_va = 0usize;
    let mut unmigrated = 0usize;
    let mut batch = [(0usize, 0u64, false); 64];

    while cursor_va < USER_SPACE_TOP {
        let (count, next_va) = {
            let proc = target.lock();
            if matches!(
                proc.state,
                crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
            ) {
                break;
            }
            let root_phys = proc.memory_space as u64;
            if root_phys == 0 {
                break;
            }
            unsafe {
                mm::page_table::with_user_root_manager(root_phys, |mgr| {
                    mgr.collect_present_user_leaves_in_range(cursor_va, USER_SPACE_TOP, &mut batch)
                })
            }
            .unwrap_or((0, USER_SPACE_TOP))
        };

        for &(va, phys, is_huge) in &batch[..count] {
            let cur_node = mm::numa::node_for_phys_addr(phys);
            let should_move = (cur_node as usize) < 64 && (move_from & (1u64 << cur_node)) != 0;
            if !should_move {
                continue;
            }
            if is_huge {
                unmigrated = unmigrated.saturating_add(1);
                continue;
            }
            let dst_node = mm::numa::closest_node_in_mask(cur_node, new_mask)
                .unwrap_or(new_mask.trailing_zeros() as u16);
            match crate::kcompactd::migrate_user_va_to_numa_node(&target, va, dst_node) {
                Ok(_) | Err(crate::kcompactd::NumaMigrateError::NotResident) => {}
                Err(_) => {
                    unmigrated = unmigrated.saturating_add(1);
                }
            }
        }
        if next_va <= cursor_va {
            break;
        }
        cursor_va = next_va;
        crate::scheduler_hook::cond_resched();
    }

    Ok(unmigrated)
}

/// Fast-leaf `move_pages(0, count <= 16, ...)` (279) with single lock and batched usercopy.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_move_pages_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    target_pid_raw: i32,
    count: usize,
    pages: *const usize,
    nodes: *const i32,
    status: *mut i32,
    flags: i32,
) -> Option<SyscallResult> {
    const MPOL_MF_MOVE: i32 = 1 << 1;
    const MPOL_MF_MOVE_ALL: i32 = 1 << 2;
    if target_pid_raw != 0 || (flags & MPOL_MF_MOVE_ALL) != 0 || count > 16 {
        return None;
    }
    if (flags & !(MPOL_MF_MOVE | MPOL_MF_MOVE_ALL)) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if count == 0 {
        return Some(Ok(0));
    }
    if pages.is_null() || status.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    // Multi-node moves execute through `sys_move_pages` so real migration runs outside locks.
    if !nodes.is_null() && mm::numa::online_nodes_mask() != 1 {
        return None;
    }
    let mut addrs = [0usize; 16];
    // lint-repr-c-copy: allow (dense [usize; 16] user page address array, zero padding)
    let addrs_bytes =
        unsafe { core::slice::from_raw_parts_mut(addrs.as_mut_ptr().cast::<u8>(), count * 8) };
    if let Err(e) = copy_from_user(addrs_bytes, pages as *const u8) {
        return Some(Err(e));
    }
    let mut req_nodes = [0i32; 16];
    if !nodes.is_null() {
        // lint-repr-c-copy: allow (dense [i32; 16] node ID array, zero padding)
        let nodes_bytes = unsafe {
            core::slice::from_raw_parts_mut(req_nodes.as_mut_ptr().cast::<u8>(), count * 4)
        };
        if let Err(e) = copy_from_user(nodes_bytes, nodes as *const u8) {
            return Some(Err(e));
        }
    }
    let mut out_status = [0i32; 16];
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let root_phys = proc.memory_space as u64;
        if root_phys == 0 {
            for s in out_status.iter_mut().take(count) {
                *s = SyscallError::ENOENT as i32;
            }
            return;
        }
        let walked = unsafe {
            mm::page_table::with_user_root_manager(root_phys, |mgr| {
                for i in 0..count {
                    let addr = addrs[i];
                    let res_node = if addr >= USER_SPACE_TOP {
                        None
                    } else {
                        let virt = x86_64::VirtAddr::new((addr & !0xfff) as u64);
                        mgr.inspect_user_leaf(virt).map(|leaf| {
                            let phys = match leaf {
                                mm::page_table::UserLeafEntry::Leaf4K { frame, .. }
                                | mm::page_table::UserLeafEntry::Huge2M { frame, .. } => {
                                    frame.start_address().as_u64()
                                }
                            };
                            mm::numa::node_for_phys_addr(phys) as i32
                        })
                    };
                    out_status[i] = match res_node {
                        None => SyscallError::ENOENT as i32,
                        Some(_) if !nodes.is_null() && req_nodes[i] != 0 => {
                            SyscallError::EINVAL as i32
                        }
                        Some(node) => node,
                    };
                }
            })
        };
        if walked.is_none() {
            for s in out_status.iter_mut().take(count) {
                *s = SyscallError::ENOENT as i32;
            }
        }
    })?;
    // lint-repr-c-copy: allow (dense [i32; 16] move_pages status array, zero padding)
    let status_bytes =
        unsafe { core::slice::from_raw_parts(out_status.as_ptr().cast::<u8>(), count * 4) };
    match copy_to_user(status as *mut u8, status_bytes) {
        Ok(()) => Some(Ok(0)),
        Err(e) => Some(Err(e)),
    }
}

/// move_pages(279) - query physical NUMA node or migrate individual pages of a process.
#[inline(never)]
pub(super) fn sys_move_pages(
    pid: i32,
    count: usize,
    pages: *const usize,
    nodes: *const i32,
    status: *mut i32,
    flags: i32,
) -> SyscallResult {
    const MPOL_MF_MOVE: i32 = 1 << 1;
    const MPOL_MF_MOVE_ALL: i32 = 1 << 2;
    if (flags & !(MPOL_MF_MOVE | MPOL_MF_MOVE_ALL)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MPOL_MF_MOVE_ALL) != 0 && !current_has_root_cap(CAP_SYS_NICE)? {
        return Err(SyscallError::EPERM);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_pid = resolve_user_pid_in_caller_ns(caller_pid, pid, true)?;
    let target = get_process(target_pid).ok_or(SyscallError::ESRCH)?;
    if let Some((caller_ctx, target_ctx)) =
        authorize_ptrace_read_dac(caller_pid, target_pid, &target)?
    {
        lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::READ)
            .map_err(lsm_error_to_syscall)?;
    }
    if count == 0 {
        return Ok(0);
    }
    if pages.is_null() || status.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if count > 4096 {
        return Err(SyscallError::EINVAL);
    }
    let online_nodes = mm::numa::online_nodes_mask();
    let mut unmigrated = 0usize;

    for i in 0..count {
        if i > 0 && (i & 63) == 0 {
            crate::scheduler_hook::cond_resched();
        }
        let mut pg_raw = [0u8; 8];
        let pg_ptr = (pages as usize)
            .checked_add(i * 8)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        copy_from_user(&mut pg_raw, pg_ptr)?;
        let addr = usize::from_ne_bytes(pg_raw);

        let st_val: i32 = if nodes.is_null() {
            // Query-only mode: report actual physical NUMA node (or -ENOENT if unmapped).
            let res_node = if addr >= USER_SPACE_TOP {
                None
            } else {
                let tp = target.lock();
                let root_phys = tp.memory_space as u64;
                if root_phys == 0 {
                    None
                } else {
                    let virt = x86_64::VirtAddr::new((addr & !0xfff) as u64);
                    unsafe {
                        mm::page_table::with_user_root_manager(root_phys, |mgr| {
                            mgr.inspect_user_leaf(virt).map(|leaf| {
                                let phys = match leaf {
                                    mm::page_table::UserLeafEntry::Leaf4K { frame, .. }
                                    | mm::page_table::UserLeafEntry::Huge2M { frame, .. } => {
                                        frame.start_address().as_u64()
                                    }
                                };
                                mm::numa::node_for_phys_addr(phys) as i32
                            })
                        })
                    }
                    .flatten()
                }
            };
            res_node.unwrap_or(SyscallError::ENOENT as i32)
        } else {
            let mut n_raw = [0u8; 4];
            let n_ptr = (nodes as usize)
                .checked_add(i * 4)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(&mut n_raw, n_ptr)?;
            let req_node = i32::from_ne_bytes(n_raw);
            let node_valid = req_node >= 0
                && (req_node as usize) < mm::numa::MAX_ACPI_NUMA_NODES
                && (online_nodes & (1u64 << req_node)) != 0;
            if !node_valid {
                SyscallError::EINVAL as i32
            } else {
                match crate::kcompactd::migrate_user_va_to_numa_node(&target, addr, req_node as u16)
                {
                    Ok(final_node) => final_node as i32,
                    Err(crate::kcompactd::NumaMigrateError::NotResident) => {
                        SyscallError::ENOENT as i32
                    }
                    Err(crate::kcompactd::NumaMigrateError::SharedNotAllowed) => {
                        unmigrated = unmigrated.saturating_add(1);
                        SyscallError::EACCES as i32
                    }
                    Err(crate::kcompactd::NumaMigrateError::NoMem) => {
                        unmigrated = unmigrated.saturating_add(1);
                        SyscallError::ENOMEM as i32
                    }
                    Err(crate::kcompactd::NumaMigrateError::Busy) => {
                        unmigrated = unmigrated.saturating_add(1);
                        SyscallError::EBUSY as i32
                    }
                }
            }
        };

        let st_ptr = (status as usize)
            .checked_add(i * 4)
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        copy_to_user(st_ptr, &st_val.to_ne_bytes())?;
    }
    Ok(unmigrated)
}

/// set_mempolicy_home_node(450) - set preferred home NUMA node for a mapped range.
pub(super) fn sys_set_mempolicy_home_node(
    start: usize,
    len: usize,
    home_node: usize,
    flags: usize,
) -> SyscallResult {
    let online_nodes = mm::numa::online_nodes_mask();
    if flags != 0
        || (start & 0xfff) != 0
        || home_node >= mm::numa::MAX_ACPI_NUMA_NODES
        || (online_nodes & (1u64 << home_node)) == 0
    {
        return Err(SyscallError::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let end = start
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
        .ok_or(SyscallError::ENOMEM)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let mut mm = proc.mm.lock();
    let mut cur = start;
    while cur < end {
        let Some((&vma_start, &entry)) = mm.mmap_regions.range(..=cur).next_back() else {
            return Err(SyscallError::ENOMEM);
        };
        let vma_end = vma_start.saturating_add(mmap_region_len(entry));
        if vma_end <= cur {
            return Err(SyscallError::ENOMEM);
        }
        cur = vma_end;
    }

    // Update `home_node` on any overlapping `mbind` ranges (splitting at `[start, end)`),
    // and attach default-policy ranges for any uncovered sub-ranges inside `[start, end)`.
    apply_home_node_range(
        &mut mm.mbind_policies,
        start,
        end,
        proc.numa_mempolicy,
        proc.numa_nodemask,
        home_node as i16,
    )?;
    Ok(0)
}

/// Apply `home_node` across `[start, end)` in `policies`, splitting any partially overlapping
/// ranges and filling uncovered sub-ranges with `(default_mode, default_mask, home_node)`.
fn apply_home_node_range(
    policies: &mut mm::AdmittedVec<crate::process::MbindPolicyRange>,
    start: usize,
    end: usize,
    default_mode: u32,
    default_mask: u64,
    home_node: i16,
) -> Result<(), SyscallError> {
    const MAX_MBIND_RANGES: usize = 64;
    // Fast path: if `[start, end)` is already covered by a single existing
    // policy range with the requested `home_node`, or matches an existing range
    // identically, update in place with zero heap allocation.
    for r in policies.as_mut_slice() {
        if r.start == start && r.end == end {
            r.home_node = home_node;
            return Ok(());
        }
        if r.start <= start && r.end >= end && r.home_node == home_node {
            return Ok(());
        }
    }
    let mut updated = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut covered_spans = [(0usize, 0usize); MAX_MBIND_RANGES];
    let mut covered_cnt = 0usize;

    for &r in policies.as_slice() {
        if r.end <= start || r.start >= end {
            updated.try_push(r).map_err(|_| SyscallError::ENOMEM)?;
        } else {
            if r.start < start {
                updated
                    .try_push(crate::process::MbindPolicyRange { end: start, ..r })
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            let ov_start = r.start.max(start);
            let ov_end = r.end.min(end);
            updated
                .try_push(crate::process::MbindPolicyRange {
                    start: ov_start,
                    end: ov_end,
                    home_node,
                    ..r
                })
                .map_err(|_| SyscallError::ENOMEM)?;
            if covered_cnt < MAX_MBIND_RANGES {
                covered_spans[covered_cnt] = (ov_start, ov_end);
                covered_cnt += 1;
            }
            if r.end > end {
                updated
                    .try_push(crate::process::MbindPolicyRange { start: end, ..r })
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
    }

    // Sort covered spans within `[start, end)` and fill any uncovered gaps.
    covered_spans[..covered_cnt].sort_unstable_by_key(|&(s, _)| s);
    let mut gap_cur = start;
    for &(cs, ce) in &covered_spans[..covered_cnt] {
        if cs > gap_cur {
            updated
                .try_push(crate::process::MbindPolicyRange {
                    start: gap_cur,
                    end: cs,
                    mode: default_mode,
                    nodemask: default_mask,
                    home_node,
                })
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        if ce > gap_cur {
            gap_cur = ce;
        }
    }
    if gap_cur < end {
        updated
            .try_push(crate::process::MbindPolicyRange {
                start: gap_cur,
                end,
                mode: default_mode,
                nodemask: default_mask,
                home_node,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    if updated.len() > MAX_MBIND_RANGES {
        return Err(SyscallError::ENOMEM);
    }
    *policies = updated;
    Ok(())
}

// ============================================================================
// 3. Linux Kernel Key Retention Service (248, 249, 250)
// ============================================================================

const KEY_SPEC_THREAD_KEYRING: i32 = -1;
const KEY_SPEC_PROCESS_KEYRING: i32 = -2;
const KEY_SPEC_SESSION_KEYRING: i32 = -3;
const KEY_SPEC_USER_KEYRING: i32 = -4;
const KEY_SPEC_USER_SESSION_KEYRING: i32 = -5;

const KEYCTL_GET_KEYRING_ID: i32 = 0;
const KEYCTL_JOIN_SESSION_KEYRING: i32 = 1;
const KEYCTL_UPDATE: i32 = 2;
const KEYCTL_REVOKE: i32 = 3;
const KEYCTL_CHOWN: i32 = 4;
const KEYCTL_SETPERM: i32 = 5;
const KEYCTL_DESCRIBE: i32 = 6;
const KEYCTL_CLEAR: i32 = 7;
const KEYCTL_LINK: i32 = 8;
const KEYCTL_UNLINK: i32 = 9;
const KEYCTL_SEARCH: i32 = 10;
const KEYCTL_READ: i32 = 11;
const KEYCTL_SET_TIMEOUT: i32 = 15;
const KEYCTL_INVALIDATE: i32 = 21;

/// Linux `key_perm_t` per-principal permission bits (shifted by 24/16/8/0 for
/// possessor/user/group/other).
const KEY_NEED_VIEW: u32 = 0x01;
const KEY_NEED_READ: u32 = 0x02;
const KEY_NEED_WRITE: u32 = 0x04;
const KEY_NEED_SEARCH: u32 = 0x08;
const KEY_NEED_LINK: u32 = 0x10;
const KEY_NEED_SETATTR: u32 = 0x20;
const KEY_PERM_BITS: u32 = 0x3f;
/// Default Linux permissions for newly created keyrings (`KEY_POS_ALL | KEY_USR_ALL`).
const KEY_DEFAULT_KEYRING_PERM: u32 = 0x3f3f_0000;
/// Default Linux permissions for newly created non-keyring keys (`KEY_POS_ALL | KEY_USR_VIEW`).
const KEY_DEFAULT_KEY_PERM: u32 = 0x3f01_0000;

use mm::resource_ledger::{
    LedgerError, LedgerGuard, QuotaPolicy, ResourceClass, ResourceLedger, ResourcePrincipal,
    TransferPolicy, UNMAPPED_HOST_UID,
};

const KEYRING_MAX_KEYS: usize = 2048;
const KEYRING_MAX_KEYS_PER_UID: usize = 128;
const KEYRING_MAX_PAYLOAD: usize = 32 * 1024;
const KEYRING_MAX_LINKS: usize = 128;

// Keep one full UID share available to initial-userns root. A tenant's
// entire user namespace subtree can use at most a quarter of the table.
// Per S7 contract, `global_with_root_reserve` exempts initial-userns host root
// from per-owner map tracking (preventing emergency root OOM while still
// enforcing the 2,048 global ceiling); nested-userns root and unmapped UIDs
// remain subject to the 128 per-UID cap, 512 tenant cap, and root-reserve
// exclusion.
const KEYRING_ROOT_RESERVE: usize = KEYRING_MAX_KEYS_PER_UID;
const KEYRING_MAX_KEYS_PER_TENANT: usize = KEYRING_MAX_KEYS / 4;
const KEY_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    KEYRING_MAX_KEYS as u64,
    KEYRING_ROOT_RESERVE as u64,
    KEYRING_MAX_KEYS_PER_UID as u64,
)
.with_transfer_policy(TransferPolicy::Transferable);

struct KeyQuotas {
    owners: ResourceLedger,
    tenants: ResourceLedger,
}

struct KeyCharge<'a> {
    owner: LedgerGuard<'a>,
    // CHOWN never moves a key out of its creating namespace.
    _tenant: Option<LedgerGuard<'a>>,
}

impl KeyQuotas {
    const fn new() -> Self {
        Self {
            owners: ResourceLedger::new(ResourceClass::Custom("keys"), mm::HeapClass::CoreProcess),
            tenants: ResourceLedger::new(
                ResourceClass::Custom("tenant_keys"),
                mm::HeapClass::CoreProcess,
            ),
        }
    }

    fn reserve(&self, caller: &KeyCaller) -> Result<KeyCharge<'_>, LedgerError> {
        let owner = self.owners.try_reserve(caller.principal, 1, KEY_POLICY)?;
        // Charge the top-level namespace's UID 0 bucket for *all* its
        // descendants and UIDs. Failure drops the provisional host charge.
        let tenant = caller
            .tenant_id
            .map(|id| {
                self.tenants.try_reserve(
                    ResourcePrincipal::user_ns_uid(id, 0, false),
                    1,
                    QuotaPolicy::per_owner_only(KEYRING_MAX_KEYS_PER_TENANT as u64, false),
                )
            })
            .transpose()?;
        Ok(KeyCharge {
            owner,
            _tenant: tenant,
        })
    }
}

static KEYRING_ANY_CREATED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyKind {
    User,
    Logon,
    Keyring,
    BigKey,
}

impl KeyKind {
    fn from_name(s: &str) -> Result<Self, SyscallError> {
        match s {
            "user" => Ok(Self::User),
            "logon" => Ok(Self::Logon),
            "keyring" => Ok(Self::Keyring),
            "big_key" => Ok(Self::BigKey),
            _ => Err(SyscallError::ENODEV),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Logon => "logon",
            Self::Keyring => "keyring",
            Self::BigKey => "big_key",
        }
    }
}

struct KernelKey<'a> {
    serial: i32,
    instance_id: u64,
    user_ns_id: u64,
    /// Separately admitted liveness token for a non-initial owning
    /// `UserNamespace` so GC can losslessly detect destroyed namespaces even if
    /// deferred retirement queues overflow under lock contention, without ever
    /// keeping `UserNamespace` or an uncharged `ArcInner` alive.
    owner_ns: Option<Arc<crate::user_namespace::UserNsKeyringLiveness>>,
    /// Canonical host effective UID (`UNMAPPED_HOST_UID` if unmapped).
    owner_uid: u32,
    /// Canonical host effective GID (`UNMAPPED_HOST_UID` if unmapped).
    owner_gid: u32,
    charge: KeyCharge<'a>,
    perm: u32,
    kind: KeyKind,
    description: mm::AdmittedString,
    payload: mm::AdmittedVec<u8>,
    links: mm::AdmittedVec<i32>,
    /// True for GC roots (special rings and active session keyrings).
    is_root: bool,
    revoked: bool,
    expiry_ns: Option<u64>,
}

// #446: a root or child enters the worklist at most once. The summary
// selects a nonempty word in O(1), without allocating or putting a
// KEYRING_MAX_KEYS-element stack of indices on the kernel stack.
const KEY_WORDS: usize = KEYRING_MAX_KEYS.div_ceil(64);
const _: () = assert!(KEY_WORDS <= 64);
#[derive(Default)]
struct KeyWorklist {
    reachable: [u64; KEY_WORDS],
    pending: [u64; KEY_WORDS],
    nonempty: u64,
}

impl KeyWorklist {
    fn mark(&mut self, index: usize) {
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        if self.reachable[word] & bit == 0 {
            self.reachable[word] |= bit;
            self.pending[word] |= bit;
            self.nonempty |= 1u64 << word;
        }
    }

    fn pop(&mut self) -> Option<usize> {
        if self.nonempty == 0 {
            return None;
        }
        let word = self.nonempty.trailing_zeros() as usize;
        let bit = self.pending[word].trailing_zeros() as usize;
        self.pending[word] &= self.pending[word] - 1;
        if self.pending[word] == 0 {
            self.nonempty &= !(1u64 << word);
        }
        Some(word * 64 + bit)
    }
}

struct KeyringStore<'a> {
    quotas: &'a KeyQuotas,
    is_global: bool,
    next_serial: AtomicI32,
    next_instance_id: u64,
    wrapped: bool,
    // Once serials recycle, exclude both active keys and inherited session
    // bindings in the cursor's current block. One bit per serial.
    occupied: [u64; KEY_WORDS],
    keys: mm::AdmittedVec<KernelKey<'a>>,
    /// Special per-owner keyring bindings: `(user_ns_id, spec, owner_key) -> serial`.
    special_rings: mm::AdmittedVec<(u64, i32, u64, i32)>,
}

impl<'a> KeyringStore<'a> {
    const fn new_global(quotas: &'a KeyQuotas) -> Self {
        Self {
            quotas,
            is_global: true,
            next_serial: AtomicI32::new(1),
            next_instance_id: 1,
            wrapped: false,
            occupied: [0; KEY_WORDS],
            keys: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            special_rings: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        }
    }

    #[cfg(test)]
    const fn new(quotas: &'a KeyQuotas) -> Self {
        Self {
            quotas,
            is_global: false,
            next_serial: AtomicI32::new(1),
            next_instance_id: 1,
            wrapped: false,
            occupied: [0; KEY_WORDS],
            keys: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            special_rings: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        }
    }

    // Insertion preserves serial order even after wrap. Both lookup and
    // the GC worklist rely on this invariant.
    fn index_of(&self, serial: i32) -> Option<usize> {
        self.keys
            .as_slice()
            .binary_search_by_key(&serial, |key| key.serial)
            .ok()
    }

    fn find_key(&self, serial: i32) -> Option<&KernelKey<'a>> {
        self.index_of(serial).map(|i| &self.keys.as_slice()[i])
    }

    fn find_key_mut(&mut self, serial: i32) -> Option<&mut KernelKey<'a>> {
        let i = self.index_of(serial)?;
        Some(&mut self.keys.as_mut_slice()[i])
    }

    fn is_expired_at(key: &KernelKey, now_ns: u64) -> bool {
        key.expiry_ns.is_some_and(|exp| now_ns >= exp)
    }

    fn is_expired(key: &KernelKey) -> bool {
        Self::is_expired_at(key, crate::time::monotonic_ns())
    }

    fn is_ns_destroyed(key: &KernelKey) -> bool {
        key.owner_ns
            .as_ref()
            .is_some_and(|liveness| liveness.is_destroyed())
    }

    fn is_dead_at(key: &KernelKey, now_ns: u64) -> bool {
        key.revoked || Self::is_expired_at(key, now_ns) || Self::is_ns_destroyed(key)
    }

    fn is_dead(key: &KernelKey) -> bool {
        Self::is_dead_at(key, crate::time::monotonic_ns())
    }

    /// Reclaim revoked, expired, destroyed-namespace, and unreferenced non-root
    /// keys and prune stale ring links / special-ring entries so repeated key
    /// rotation or process/namespace exit cannot exhaust per-UID or global quotas.
    fn gc_dead_keys(&mut self) {
        self.gc_dead_keys_at(crate::time::monotonic_ns(), &[]);
    }

    fn gc_dead_keys_at(&mut self, now_ns: u64, keep_serials: &[i32]) {
        if self.is_global {
            self.drain_deferred_retired_user_ns();
        }
        self.keys.retain(|k| !Self::is_dead_at(k, now_ns));
        let mut work = KeyWorklist::default();
        let keys = self.keys.as_slice();
        if keys.len() > KEYRING_MAX_KEYS {
            return;
        }
        for (index, key) in keys.iter().enumerate() {
            if key.is_root {
                work.mark(index);
            }
        }
        for &serial in keep_serials {
            if let Ok(index) = keys.binary_search_by_key(&serial, |k| k.serial) {
                work.mark(index);
            }
        }
        self.special_rings.retain(|&(_, _, _, serial)| {
            let Ok(index) = keys.binary_search_by_key(&serial, |k| k.serial) else {
                return false;
            };
            work.mark(index);
            true
        });

        // A marked key's live links are marked during the same pass that
        // discards dangling links. Unreachable rings are dropped wholesale.
        while let Some(index) = work.pop() {
            let mut links = core::mem::replace(
                &mut self.keys.as_mut_slice()[index].links,
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            );
            links.retain(|&serial| {
                let Some(child) = self.index_of(serial) else {
                    return false;
                };
                work.mark(child);
                true
            });
            self.keys.as_mut_slice()[index].links = links;
        }

        let mut index = 0;
        self.keys.retain(|_| {
            let keep = work.reachable[index / 64] & (1u64 << (index % 64)) != 0;
            index += 1;
            keep
        });
    }

    fn retire_process_special_rings(
        &mut self,
        pid: ProcessId,
        tgid: ProcessId,
        last_in_group: bool,
    ) -> bool {
        let before = self.special_rings.len();
        self.special_rings.retain(|&(_, sp, ok, _)| {
            let drop_thread = sp == KEY_SPEC_THREAD_KEYRING && ok == pid as u64;
            let drop_process = last_in_group && sp == KEY_SPEC_PROCESS_KEYRING && ok == tgid as u64;
            !(drop_thread || drop_process)
        });
        self.special_rings.len() != before
    }

    fn retire_user_ns(&mut self, user_ns_id: u64) -> bool {
        let mut dirty = false;
        let before = self.special_rings.len();
        self.special_rings.retain(|&(ns, _, _, _)| ns != user_ns_id);
        if self.special_rings.len() != before {
            dirty = true;
        }
        for key in self.keys.as_mut_slice() {
            if key.user_ns_id == user_ns_id && key.is_root {
                key.is_root = false;
                dirty = true;
            }
        }
        dirty
    }

    fn apply_retired_user_ns_batch(&mut self, batch: &[u64], overflow: bool) -> bool {
        let mut dirty = overflow;
        for &ns_id in batch {
            dirty |= self.retire_user_ns(ns_id);
        }
        dirty
    }

    fn drain_deferred_retired_user_ns(&mut self) -> bool {
        let (batch, count, overflow) = DEFERRED_RETIRED_USER_NS.lock().take_batch();
        self.apply_retired_user_ns_batch(&batch[..count], overflow)
    }

    fn ring_reaches_serial(&self, start_serial: i32, target_serial: i32) -> bool {
        if start_serial == target_serial {
            return true;
        }
        let Some(start_idx) = self.index_of(start_serial) else {
            return false;
        };
        let keys = self.keys.as_slice();
        if keys.len() > KEYRING_MAX_KEYS {
            return false;
        }
        let mut work = KeyWorklist::default();
        work.mark(start_idx);
        while let Some(idx) = work.pop() {
            for &cid in keys[idx].links.as_slice() {
                if cid == target_serial {
                    return true;
                }
                if let Some(child_idx) = self.index_of(cid) {
                    if keys[child_idx].kind == KeyKind::Keyring {
                        work.mark(child_idx);
                    }
                }
            }
        }
        false
    }

    fn reserve_key_at(
        &mut self,
        caller: &KeyCaller,
        now_ns: u64,
        keep_serials: &[i32],
    ) -> Result<KeyCharge<'a>, SyscallError> {
        let mut result = self.quotas.reserve(caller);
        if matches!(&result, Err(err) if err.is_quota()) {
            self.gc_dead_keys_at(now_ns, keep_serials);
            result = self.quotas.reserve(caller);
        }
        // Preserve the existing creation ABI. CHOWN distinguishes EDQUOT below.
        result.map_err(|_| SyscallError::ENOMEM)
    }

    fn reserve_key(&mut self, caller: &KeyCaller) -> Result<KeyCharge<'a>, SyscallError> {
        self.reserve_key_at(caller, crate::time::monotonic_ns(), &[])
    }

    #[cfg(test)]
    fn set_next_serial(&mut self, serial: i32) {
        assert!(serial > 0);
        *self.next_serial.get_mut() = serial;
        if self.wrapped {
            let offset = (serial as usize - 1) % KEYRING_MAX_KEYS;
            let block_first = serial - offset as i32;
            self.snapshot_serial_block(block_first);
        }
    }

    // Only needed after wrap. Snapshot each block instead of walking every
    // PCB for each collision. A free serial cannot acquire a new binding
    // ahead of the cursor: joins require a live key and fork only copies an
    // existing binding. Conservatively retain occupied bits until block end.
    fn snapshot_serial_block(&mut self, first: i32) {
        self.occupied.fill(0);
        let mut mark = |serial: i32| {
            let offset = serial.wrapping_sub(first) as usize;
            if offset < KEYRING_MAX_KEYS {
                self.occupied[offset / 64] |= 1 << (offset % 64);
            }
        };
        for key in self.keys.iter() {
            mark(key.serial);
        }
        // Same order as join/exit: KEYRING_STORE -> PROCESS_TABLE -> one PCB.
        // Keep publication frozen across both passes. A fork can copy from
        // a parent into an already scanned child just before the parent exits.
        // The second pass sees that child; it cannot publish a new child of
        // its own while the table is read-locked.
        let table = crate::process::PROCESS_TABLE.read();
        for _ in 0..2 {
            for process in table.iter().flatten() {
                mark(process.lock().session_keyring);
            }
        }
    }

    fn allocate_serial(&mut self) -> Result<(i32, usize), SyscallError> {
        // Allow one partially consumed (possibly stale) block plus every
        // active key and one distinct inherited binding per PID.
        let bound = KEYRING_MAX_KEYS + self.keys.len() + crate::process::PID_MAX;
        for _ in 0..=bound {
            let serial = *self.next_serial.get_mut();
            let offset = (serial as usize - 1) % KEYRING_MAX_KEYS;
            if self.wrapped && offset == 0 {
                self.snapshot_serial_block(serial);
            }
            let occupied = self.wrapped && self.occupied[offset / 64] & (1 << (offset % 64)) != 0;
            *self.next_serial.get_mut() = serial.checked_add(1).unwrap_or(1);
            self.wrapped |= serial == i32::MAX;
            if occupied {
                continue;
            }
            if let Err(pos) = self
                .keys
                .as_slice()
                .binary_search_by_key(&serial, |key| key.serial)
            {
                return Ok((serial, pos));
            }
        }
        Err(SyscallError::ENOSPC)
    }

    fn insert_key(
        &mut self,
        caller: &KeyCaller,
        charge: KeyCharge<'a>,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
        is_root: bool,
    ) -> Result<i32, SyscallError> {
        self.keys.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        let (serial, pos) = self.allocate_serial()?;
        let instance_id = self.next_instance_id;
        self.next_instance_id = self.next_instance_id.wrapping_add(1);
        self.keys
            .push_reserved(KernelKey {
                serial,
                instance_id,
                user_ns_id: caller.user_ns_id,
                owner_ns: caller.owner_ns.clone(),
                owner_uid: caller.uid,
                owner_gid: caller.gid,
                charge,
                perm: if kind == KeyKind::Keyring {
                    KEY_DEFAULT_KEYRING_PERM
                } else {
                    KEY_DEFAULT_KEY_PERM
                },
                kind,
                description,
                payload,
                links: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                is_root,
                revoked: false,
                expiry_ns: None,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        self.keys.as_mut_slice()[pos..].rotate_right(1);
        if self.is_global {
            KEYRING_ANY_CREATED.store(true, Ordering::Release);
        }
        Ok(serial)
    }

    fn find_matching_link_pos(&self, ring_serial: i32, kind: KeyKind, desc: &str) -> Option<usize> {
        let ring = self.find_key(ring_serial)?;
        ring.links.as_slice().iter().position(|&linked_serial| {
            self.find_key(linked_serial)
                .is_some_and(|k| k.kind == kind && k.description.as_str() == desc)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_linked_key_with_charge_at(
        &mut self,
        caller: &KeyCaller,
        charge: KeyCharge<'a>,
        ring_serial: i32,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
        now_ns: u64,
    ) -> Result<i32, SyscallError> {
        let ring_instance_id = {
            self.check_key_perm_at(ring_serial, caller, KEY_NEED_WRITE, now_ns)?;
            let ring = self.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            ring.instance_id
        };
        let mut replace_pos = self.find_matching_link_pos(ring_serial, kind, description.as_str());
        if replace_pos.is_none()
            && self
                .find_key(ring_serial)
                .is_some_and(|r| r.links.len() >= KEYRING_MAX_LINKS)
        {
            // Reclaim dead/expired links in this ring once before rejecting on
            // link capacity, keeping the destination ring alive across the pass.
            self.gc_dead_keys_at(now_ns, &[ring_serial]);
            {
                self.check_key_perm_at(ring_serial, caller, KEY_NEED_WRITE, now_ns)?;
                let ring = self.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
                if ring.instance_id != ring_instance_id {
                    return Err(SyscallError::ENOKEY);
                }
                if ring.kind != KeyKind::Keyring {
                    return Err(SyscallError::ENOTDIR);
                }
            }
            replace_pos = self.find_matching_link_pos(ring_serial, kind, description.as_str());
        }
        if replace_pos.is_none() {
            let ring = self.find_key_mut(ring_serial).ok_or(SyscallError::ENOKEY)?;
            if ring.links.len() >= KEYRING_MAX_LINKS {
                return Err(SyscallError::ENOMEM);
            }
            ring.links
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let serial = self.insert_key(caller, charge, kind, description, payload, false)?;
        // Insertion can move the parent, but cannot change its link capacity.
        let ring = self.find_key_mut(ring_serial).expect("parent ring locked");
        if let Some(pos) = replace_pos {
            ring.links.as_mut_slice()[pos] = serial;
            // Reclaim the displaced key if unreachable while keeping the
            // destination ring and newly linked child alive at `now_ns`.
            self.gc_dead_keys_at(now_ns, &[ring_serial]);
        } else {
            ring.links.push_reserved(serial).expect("reserved key link");
        }
        Ok(serial)
    }

    fn add_linked_key_at(
        &mut self,
        caller: &KeyCaller,
        ring_serial: i32,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
        now_ns: u64,
    ) -> Result<i32, SyscallError> {
        let charge = self.reserve_key_at(caller, now_ns, &[ring_serial])?;
        self.add_linked_key_with_charge_at(
            caller,
            charge,
            ring_serial,
            kind,
            description,
            payload,
            now_ns,
        )
    }

    #[cfg(test)]
    fn add_linked_key(
        &mut self,
        caller: &KeyCaller,
        ring_serial: i32,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
    ) -> Result<i32, SyscallError> {
        let now_ns = crate::time::monotonic_ns();
        self.add_linked_key_at(caller, ring_serial, kind, description, payload, now_ns)
    }

    /// Bounded, cycle-safe, shortest-path BFS traversal in exact link order over
    /// a keyring and any nested sub-keyrings (independent of serial numbers).
    ///
    /// Checks the starting keyring itself first, then inspects each BFS level's
    /// direct links in exact link order before enqueuing child keyrings in link
    /// order. Because `KEYRING_MAX_KEYS` bounds the total number of live keys,
    /// no arbitrary depth cutoff can suppress a valid shorter path.
    ///
    /// When `skip_expired` is `true` (`request_key` semantics), expired matching
    /// candidates are treated as absent rather than preserving `EKEYEXPIRED`.
    #[inline(never)]
    fn search_ring(
        &self,
        root_serial: i32,
        caller: &KeyCaller,
        kind: KeyKind,
        desc: &str,
        skip_expired: bool,
    ) -> Result<i32, SyscallError> {
        let now_ns = crate::time::monotonic_ns();
        let root_idx = self.index_of(root_serial).ok_or(SyscallError::ENOKEY)?;
        let keys = self.keys.as_slice();
        if keys.len() > KEYRING_MAX_KEYS {
            return Err(SyscallError::ENOKEY);
        }
        let root = &keys[root_idx];
        self.check_key_perm_at(root.serial, caller, KEY_NEED_SEARCH, now_ns)?;
        if root.kind != KeyKind::Keyring {
            return Err(SyscallError::ENOTDIR);
        }
        if root.kind == kind && root.description.as_str() == desc {
            return Ok(root.serial);
        }

        let mut visited = [0u64; KEY_WORDS];
        let mark_visited = |visited: &mut [u64; KEY_WORDS], idx: usize| -> bool {
            let word = idx / 64;
            let bit = 1u64 << (idx % 64);
            if visited[word] & bit != 0 {
                return false;
            }
            visited[word] |= bit;
            true
        };
        mark_visited(&mut visited, root_idx);

        let mut queue = [0u16; KEYRING_MAX_KEYS];
        queue[0] = root_idx as u16;
        let mut head = 0usize;
        let mut tail = 1usize;
        let mut saved_err: Option<SyscallError> = None;

        let mut record_err = |err: SyscallError| {
            if skip_expired && err == SyscallError::EKEYEXPIRED {
                return;
            }
            match (saved_err, err) {
                (None, e) => saved_err = Some(e),
                (
                    Some(SyscallError::EACCES),
                    SyscallError::EKEYEXPIRED | SyscallError::EKEYREVOKED,
                ) => {
                    saved_err = Some(err);
                }
                _ => {}
            }
        };

        while head < tail {
            let ring_idx = queue[head] as usize;
            head += 1;
            let links = keys[ring_idx].links.as_slice();
            // Pass 1: inspect direct links of this keyring in exact link order.
            for &cid in links {
                let Some(child_idx) = self.index_of(cid) else {
                    continue;
                };
                let child = &keys[child_idx];
                if child.user_ns_id != caller.user_ns_id {
                    continue;
                }
                if child.kind == kind && child.description.as_str() == desc {
                    match self.check_key_perm_at(child.serial, caller, KEY_NEED_SEARCH, now_ns) {
                        Ok(()) => return Ok(cid),
                        Err(err) => record_err(err),
                    }
                }
            }
            // Pass 2: enqueue accessible live child keyrings in exact link order.
            for &cid in links {
                let Some(child_idx) = self.index_of(cid) else {
                    continue;
                };
                let child = &keys[child_idx];
                if child.kind != KeyKind::Keyring
                    || self
                        .check_key_perm_at(child.serial, caller, KEY_NEED_SEARCH, now_ns)
                        .is_err()
                {
                    continue;
                }
                if mark_visited(&mut visited, child_idx) && tail < KEYRING_MAX_KEYS {
                    queue[tail] = child_idx as u16;
                    tail += 1;
                }
            }
        }

        Err(saved_err.unwrap_or(SyscallError::ENOKEY))
    }

    /// Check whether `target_serial` is possessed by `caller` (reachable from
    /// caller's thread, process, or session keyring through searchable rings).
    #[inline(never)]
    fn caller_possesses_key(&self, caller: &KeyCaller, target_serial: i32, now_ns: u64) -> bool {
        let keys = self.keys.as_slice();
        if keys.len() > KEYRING_MAX_KEYS {
            return false;
        }
        let mut roots = [0i32; 4];
        let mut root_len = 0usize;
        for &(ns, sp, ok, ser) in self.special_rings.as_slice() {
            if ns != caller.user_ns_id {
                continue;
            }
            let matches_thread = sp == KEY_SPEC_THREAD_KEYRING && ok == caller.pid as u64;
            let matches_process = sp == KEY_SPEC_PROCESS_KEYRING && ok == caller.tgid as u64;
            // Match `search_process_keyrings`: when no explicit session keyring is
            // attached (`session_keyring == 0`), the implicit user-session/user
            // keyrings are possessed (as in Linux where `@u` is linked into `@us`).
            let matches_default_ses = caller.session_keyring == 0
                && matches!(sp, KEY_SPEC_USER_SESSION_KEYRING | KEY_SPEC_USER_KEYRING)
                && caller.uid != UNMAPPED_HOST_UID
                && ok == caller.uid as u64;
            if (matches_thread || matches_process || matches_default_ses) && root_len < roots.len()
            {
                roots[root_len] = ser;
                root_len += 1;
            }
        }
        if caller.session_keyring > 0 && root_len < roots.len() {
            roots[root_len] = caller.session_keyring;
            root_len += 1;
        }
        if root_len == 0 {
            return false;
        }

        let mut visited = [0u64; KEY_WORDS];
        let mut queue = [0u16; KEYRING_MAX_KEYS];
        let mut head = 0usize;
        let mut tail = 0usize;

        let effective_with_pos = |k: &KernelKey| -> u32 {
            let mut m = (k.perm & KEY_PERM_BITS) | ((k.perm >> 24) & KEY_PERM_BITS);
            if caller.uid != UNMAPPED_HOST_UID && k.owner_uid == caller.uid {
                m |= (k.perm >> 16) & KEY_PERM_BITS;
            }
            if caller.gid != UNMAPPED_HOST_UID && k.owner_gid == caller.gid {
                m |= (k.perm >> 8) & KEY_PERM_BITS;
            }
            m
        };

        for &rs in &roots[..root_len] {
            let Some(idx) = self.index_of(rs) else {
                continue;
            };
            let k = &keys[idx];
            if k.user_ns_id != caller.user_ns_id
                || Self::is_ns_destroyed(k)
                || k.revoked
                || Self::is_expired_at(k, now_ns)
            {
                continue;
            }
            if k.serial == target_serial {
                return true;
            }
            if k.kind == KeyKind::Keyring && (effective_with_pos(k) & KEY_NEED_SEARCH) != 0 {
                let word = idx / 64;
                let bit = 1u64 << (idx % 64);
                if (visited[word] & bit) == 0 && tail < KEYRING_MAX_KEYS {
                    visited[word] |= bit;
                    queue[tail] = idx as u16;
                    tail += 1;
                }
            }
        }

        while head < tail {
            let ring_idx = queue[head] as usize;
            head += 1;
            for &cid in keys[ring_idx].links.as_slice() {
                let Some(child_idx) = self.index_of(cid) else {
                    continue;
                };
                let child = &keys[child_idx];
                if child.user_ns_id != caller.user_ns_id || Self::is_ns_destroyed(child) {
                    continue;
                }
                if cid == target_serial {
                    return true;
                }
                if child.kind == KeyKind::Keyring
                    && !child.revoked
                    && !Self::is_expired_at(child, now_ns)
                    && (effective_with_pos(child) & KEY_NEED_SEARCH) != 0
                {
                    let word = child_idx / 64;
                    let bit = 1u64 << (child_idx % 64);
                    if (visited[word] & bit) == 0 && tail < KEYRING_MAX_KEYS {
                        visited[word] |= bit;
                        queue[tail] = child_idx as u16;
                        tail += 1;
                    }
                }
            }
        }
        false
    }

    /// Evaluate Linux key permissions (`possessor | user | group | other`) for
    /// `serial`, requiring every bit in `need_all` (and, if `need_any != 0`, at
    /// least one bit in `need_any`).
    fn check_key_perm_mask_at(
        &self,
        serial: i32,
        caller: &KeyCaller,
        need_all: u32,
        need_any: u32,
        allow_root_admin_bypass: bool,
        now_ns: u64,
    ) -> Result<(), SyscallError> {
        let key = self.find_key(serial).ok_or(SyscallError::ENOKEY)?;
        if key.user_ns_id != caller.user_ns_id || Self::is_ns_destroyed(key) {
            return Err(SyscallError::ENOKEY);
        }
        if key.revoked {
            return Err(SyscallError::EKEYREVOKED);
        }
        if Self::is_expired_at(key, now_ns) {
            return Err(SyscallError::EKEYEXPIRED);
        }
        if allow_root_admin_bypass && caller.is_admin {
            return Ok(());
        }
        let mut kperm = key.perm & KEY_PERM_BITS;
        if caller.uid != UNMAPPED_HOST_UID && key.owner_uid == caller.uid {
            kperm |= (key.perm >> 16) & KEY_PERM_BITS;
        }
        if caller.gid != UNMAPPED_HOST_UID && key.owner_gid == caller.gid {
            kperm |= (key.perm >> 8) & KEY_PERM_BITS;
        }
        if self.caller_possesses_key(caller, key.serial, now_ns) {
            kperm |= (key.perm >> 24) & KEY_PERM_BITS;
        }
        if (kperm & need_all) != need_all {
            return Err(SyscallError::EACCES);
        }
        if need_any != 0 && (kperm & need_any) == 0 {
            return Err(SyscallError::EACCES);
        }
        Ok(())
    }

    fn check_key_perm_at(
        &self,
        serial: i32,
        caller: &KeyCaller,
        need: u32,
        now_ns: u64,
    ) -> Result<(), SyscallError> {
        self.check_key_perm_mask_at(serial, caller, need, 0, false, now_ns)
    }

    fn check_key_perm(
        &self,
        serial: i32,
        caller: &KeyCaller,
        need: u32,
    ) -> Result<(), SyscallError> {
        self.check_key_perm_at(serial, caller, need, crate::time::monotonic_ns())
    }

    fn chown_key(
        &mut self,
        serial: i32,
        caller: &KeyCaller,
        owner: Option<(u32, ResourcePrincipal)>,
        group: Option<u32>,
        ns_sys_admin: bool,
        in_target_group: bool,
    ) -> SyscallResult {
        let now_ns = crate::time::monotonic_ns();
        let (expected_id, changed_owner) = {
            self.check_key_perm_mask_at(serial, caller, KEY_NEED_SETATTR, 0, true, now_ns)?;
            let key = self.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            let changed_owner = owner.filter(|&(uid, _)| uid != key.owner_uid);
            if !ns_sys_admin
                && (changed_owner.is_some()
                    || (group.is_some_and(|gid| gid != key.owner_gid) && !in_target_group))
            {
                return Err(SyscallError::EACCES);
            }
            if changed_owner.is_none() {
                if let Some(gid) = group {
                    key.owner_gid = gid;
                }
                return Ok(0);
            }
            (key.instance_id, changed_owner)
        };

        let Some((host_uid, principal)) = changed_owner else {
            return Ok(0);
        };

        // Attempt ledger transfer; on quota exhaustion, reclaim dead/expired
        // destination keys once at `now_ns` (keeping `serial` pinned) and retry
        // after revalidating key identity.
        let mut transfer_res = self
            .find_key_mut(serial)
            .ok_or(SyscallError::ENOKEY)?
            .charge
            .owner
            .try_transfer(principal, KEY_POLICY);
        if matches!(&transfer_res, Err(err) if err.is_quota()) {
            self.gc_dead_keys_at(now_ns, &[serial]);
            self.check_key_perm_mask_at(serial, caller, KEY_NEED_SETATTR, 0, true, now_ns)?;
            let key = self.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            if key.instance_id != expected_id {
                return Err(SyscallError::ENOKEY);
            }
            transfer_res = key.charge.owner.try_transfer(principal, KEY_POLICY);
        }
        if let Err(err) = transfer_res {
            return match err {
                LedgerError::OutOfMemory => Err(SyscallError::ENOMEM),
                LedgerError::TransferNotAllowed => Err(SyscallError::EPERM),
                _ => Err(SyscallError::EDQUOT),
            };
        }
        // The tenant guard stays pinned. No fallible work remains after
        // the ledger transaction, so owner, group and charge change together.
        let key = self.find_key_mut(serial).expect("chown key locked");
        key.owner_uid = host_uid;
        if let Some(gid) = group {
            key.owner_gid = gid;
        }
        Ok(0)
    }

    fn create_keyring_at(
        &mut self,
        caller: &KeyCaller,
        name: &str,
        now_ns: u64,
        keep_serials: &[i32],
    ) -> Result<i32, SyscallError> {
        let charge = self.reserve_key_at(caller, now_ns, keep_serials)?;
        let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, name)
            .map_err(|_| SyscallError::ENOMEM)?;
        self.insert_key(
            caller,
            charge,
            KeyKind::Keyring,
            desc,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            true,
        )
    }

    #[cfg(test)]
    fn create_keyring(&mut self, caller: &KeyCaller, name: &str) -> Result<i32, SyscallError> {
        self.create_keyring_at(caller, name, crate::time::monotonic_ns(), &[])
    }

    fn ensure_special_ring_at(
        &mut self,
        caller: &KeyCaller,
        spec: i32,
        owner_key: u64,
        create: bool,
        now_ns: u64,
        keep_serials: &[i32],
    ) -> Result<i32, SyscallError> {
        let user_ns_id = caller.user_ns_id;
        if let Some(&(_, _, _, serial)) = self
            .special_rings
            .as_slice()
            .iter()
            .find(|&&(ns, sp, ok, _)| ns == user_ns_id && sp == spec && ok == owner_key)
        {
            if let Some(k) = self.find_key(serial) {
                if !Self::is_dead_at(k, now_ns) {
                    return Ok(serial);
                }
            }
        }
        if !create {
            return Err(SyscallError::ENOKEY);
        }
        let charge = self.reserve_key_at(caller, now_ns, keep_serials)?;
        let existing_pos = self
            .special_rings
            .as_slice()
            .iter()
            .position(|&(ns, sp, ok, _)| ns == user_ns_id && sp == spec && ok == owner_key);
        if existing_pos.is_none() {
            self.special_rings
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "_ring")
            .map_err(|_| SyscallError::ENOMEM)?;
        let persistent_root = matches!(spec, KEY_SPEC_USER_KEYRING | KEY_SPEC_USER_SESSION_KEYRING);
        let serial = self.insert_key(
            caller,
            charge,
            KeyKind::Keyring,
            desc,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            persistent_root,
        )?;
        // Replace any stale dead special-ring mapping for this key.
        if let Some(pos) = existing_pos {
            self.special_rings.as_mut_slice()[pos].3 = serial;
        } else {
            self.special_rings
                .push_reserved((user_ns_id, spec, owner_key, serial))
                .expect("reserved special keyring binding");
        }
        Ok(serial)
    }

    #[cfg(test)]
    fn ensure_special_ring(
        &mut self,
        caller: &KeyCaller,
        spec: i32,
        owner_key: u64,
        create: bool,
    ) -> Result<i32, SyscallError> {
        self.ensure_special_ring_at(
            caller,
            spec,
            owner_key,
            create,
            crate::time::monotonic_ns(),
            &[],
        )
    }
}

const DEFERRED_RETIRED_USER_NS_CAP: usize = 256;

struct DeferredRetiredUserNs {
    ids: [u64; DEFERRED_RETIRED_USER_NS_CAP],
    len: usize,
    overflow: bool,
}

impl DeferredRetiredUserNs {
    const fn new() -> Self {
        Self {
            ids: [0; DEFERRED_RETIRED_USER_NS_CAP],
            len: 0,
            overflow: false,
        }
    }

    fn push(&mut self, ns_id: u64) {
        if self.ids[..self.len].contains(&ns_id) {
            return;
        }
        if self.len < DEFERRED_RETIRED_USER_NS_CAP {
            self.ids[self.len] = ns_id;
            self.len += 1;
        } else {
            // Signal overflow so the next drain runs GC and losslessly sweeps
            // every key whose `owner_ns` liveness token is marked destroyed.
            self.overflow = true;
        }
    }

    fn take_batch(&mut self) -> ([u64; DEFERRED_RETIRED_USER_NS_CAP], usize, bool) {
        let mut batch = [0u64; DEFERRED_RETIRED_USER_NS_CAP];
        let n = self.len;
        batch[..n].copy_from_slice(&self.ids[..n]);
        self.len = 0;
        let overflow = core::mem::replace(&mut self.overflow, false);
        (batch, n, overflow)
    }
}

static DEFERRED_RETIRED_USER_NS: spin::Mutex<DeferredRetiredUserNs> =
    spin::Mutex::new(DeferredRetiredUserNs::new());

static KEY_QUOTAS: KeyQuotas = KeyQuotas::new();
static KEYRING_STORE: spin::Mutex<KeyringStore<'static>> =
    spin::Mutex::new(KeyringStore::new_global(&KEY_QUOTAS));

#[derive(Clone)]
struct KeyCaller {
    pid: ProcessId,
    tgid: ProcessId,
    user_ns_id: u64,
    owner_ns: Option<Arc<crate::user_namespace::UserNsKeyringLiveness>>,
    /// Canonical host effective UID (`UNMAPPED_HOST_UID` if unmapped).
    uid: u32,
    /// Canonical host effective GID (`UNMAPPED_HOST_UID` if unmapped).
    gid: u32,
    principal: ResourcePrincipal,
    tenant_id: Option<u64>,
    session_keyring: i32,
    is_admin: bool,
}

impl KeyCaller {
    fn snapshot_with_creds(
        pid: ProcessId,
        p: &crate::process::Process,
        c: &crate::process::Credentials,
        owner_ns: Option<Arc<crate::user_namespace::UserNsKeyringLiveness>>,
    ) -> Self {
        // As in resource_owner::resolve_real_host_principal, preserve inherited
        // UID/GID origins and fail closed for unmapped IDs. Ownership uses
        // canonical host effective IDs (translated to caller's user_ns on
        // presentation) while creation charges the real host UID.
        let (host_ruid, _) = c.host_real_ids(&p.user_ns);
        let (host_euid, host_egid) = c.host_effective_ids(&p.user_ns);
        Self {
            pid,
            tgid: p.tgid,
            user_ns_id: p.user_ns.id().raw(),
            owner_ns,
            uid: host_euid.unwrap_or(UNMAPPED_HOST_UID),
            gid: host_egid.unwrap_or(UNMAPPED_HOST_UID),
            principal: ResourcePrincipal::real_host_uid(
                host_ruid.unwrap_or(UNMAPPED_HOST_UID),
                p.user_ns.is_root(),
            ),
            tenant_id: p.user_ns.ancestor_at_level(1).map(|ns| ns.id().raw()),
            session_keyring: p.session_keyring,
            is_admin: p.user_ns.is_root() && c.has_cap(CAP_SYS_ADMIN),
        }
    }

    #[cfg(test)]
    fn snapshot(pid: ProcessId, p: &crate::process::Process) -> Option<Self> {
        let c = p.try_credentials_read()?;
        let owner_ns = p.user_ns.get_or_init_keyring_liveness().ok()?;
        Some(Self::snapshot_with_creds(pid, p, &c, owner_ns))
    }
}

fn current_key_caller(may_create: bool) -> Result<KeyCaller, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (mut caller, user_ns) = crate::process::with_process_ref(pid, |process| {
        let p = process.lock();
        let c = p.try_credentials_read()?;
        let caller = KeyCaller::snapshot_with_creds(pid, &p, &c, None);
        let user_ns = (may_create && !p.user_ns.is_root()).then(|| Arc::clone(&p.user_ns));
        Some((caller, user_ns))
    })
    .ok_or(SyscallError::ESRCH)?
    .ok_or(SyscallError::EAGAIN)?;
    if let Some(user_ns) = user_ns {
        caller.owner_ns = user_ns
            .get_or_init_keyring_liveness()
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(caller)
}

/// Retire all persistent and special keyring roots belonging to a destroyed
/// non-initial user namespace so its keys and owner/tenant ledger charges are
/// reclaimed without violating lock ordering. If `KEYRING_STORE` is contended
/// (`try_lock` fails), the namespace ID is queued in `DEFERRED_RETIRED_USER_NS`
/// (or raises its overflow flag so the next drain runs a full liveness-token GC
/// sweep) for lossless deferred reclamation.
pub(crate) fn retire_user_ns_keyrings(user_ns_id: u64) {
    if !KEYRING_ANY_CREATED.load(Ordering::Acquire) {
        return;
    }
    if let Some(mut store) = KEYRING_STORE.try_lock() {
        let mut dirty = store.drain_deferred_retired_user_ns();
        dirty |= store.retire_user_ns(user_ns_id);
        if dirty {
            store.gc_dead_keys();
        }
    } else {
        DEFERRED_RETIRED_USER_NS.lock().push(user_ns_id);
    }
}

/// N-8: Reclaim thread, process, and unshared session keyrings when a process
/// exits or leaves its user namespace.
pub(crate) fn cleanup_process_keyrings(
    pid: ProcessId,
    tgid: ProcessId,
    last_in_group: bool,
    _user_ns_id: u64,
    old_session_keyring: i32,
) {
    if !KEYRING_ANY_CREATED.load(Ordering::Acquire) {
        return;
    }
    let mut store = KEYRING_STORE.lock();
    let mut dirty = store.drain_deferred_retired_user_ns();

    // Release ALL thread-keyring root bindings for this PID (and process-keyring
    // root bindings for this TGID when the last thread in the group exits or a
    // single-threaded task switches user namespaces), across every namespace the
    // task ever occupied, without revoking the keys themselves: any key still
    // linked into a persistent keyring or joined as a session keyring remains
    // reachable and alive; otherwise `gc_dead_keys` reclaims it.
    if store.retire_process_special_rings(pid, tgid, last_in_group) {
        dirty = true;
    }

    // Check live session references WHILE holding KEYRING_STORE (lock order:
    // KEYRING_STORE -> PROCESS_TABLE -> PCB) so a concurrent
    // KEYCTL_JOIN_SESSION_KEYRING cannot join and publish `old_session_keyring`
    // between the scan and root release / GC.
    if old_session_keyring > 0
        && !crate::process::any_live_process_uses_session_keyring(old_session_keyring, pid)
    {
        if let Some(k) = store.find_key_mut(old_session_keyring) {
            k.is_root = false;
            dirty = true;
        }
    }

    if dirty {
        store.gc_dead_keys();
    }
}

fn set_caller_session_keyring(pid: ProcessId, serial: i32) {
    let _ = crate::process::with_process_ref(pid, |process| {
        process.lock().session_keyring = serial;
    });
}

fn swap_caller_session_keyring(pid: ProcessId, serial: i32) -> Option<i32> {
    crate::process::with_process_ref(pid, |process| {
        core::mem::replace(&mut process.lock().session_keyring, serial)
    })
}

fn release_displaced_session_keyring_at(
    store: &mut KeyringStore,
    caller_pid: ProcessId,
    prev_session: i32,
    new_session: i32,
    now_ns: u64,
    keep_serials: &[i32],
) {
    if prev_session > 0
        && prev_session != new_session
        && !crate::process::any_live_process_uses_session_keyring(prev_session, caller_pid)
    {
        if let Some(k) = store.find_key_mut(prev_session) {
            k.is_root = false;
        }
        store.gc_dead_keys_at(now_ns, keep_serials);
    }
}

fn join_session_keyring_at(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    req_name: Option<&str>,
    now_ns: u64,
) -> Result<i32, SyscallError> {
    let serial = if let Some(name) = req_name {
        // Join first accessible live named keyring in caller's user_ns at
        // `now_ns`; otherwise create a fresh named keyring.
        let existing = store
            .keys
            .as_slice()
            .iter()
            .find(|k| {
                k.kind == KeyKind::Keyring
                    && k.user_ns_id == caller.user_ns_id
                    && k.description.as_str() == name
                    && store
                        .check_key_perm_at(k.serial, caller, KEY_NEED_SEARCH, now_ns)
                        .is_ok()
            })
            .map(|k| k.serial);
        match existing {
            Some(s) => {
                if let Some(k) = store.find_key_mut(s) {
                    k.is_root = true;
                }
                s
            }
            None => store.create_keyring_at(caller, name, now_ns, &[])?,
        }
    } else {
        // NULL name: always create a fresh anonymous session keyring.
        store.create_keyring_at(caller, "_ses", now_ns, &[])?
    };
    let prev_hint = caller.session_keyring;
    caller.session_keyring = serial;
    // Publish `proc.session_keyring` AND release the displaced session keyring
    // atomically under KEYRING_STORE using the same `now_ns` snapshot so a
    // selected named keyring cannot expire between selection and GC.
    let prev_session = swap_caller_session_keyring(caller.pid, serial).unwrap_or(prev_hint);
    release_displaced_session_keyring_at(store, caller.pid, prev_session, serial, now_ns, &[]);
    Ok(serial)
}

fn resolve_ring_serial_at(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    id: i32,
    create: bool,
    now_ns: u64,
    keep_serials: &[i32],
) -> Result<i32, SyscallError> {
    match id {
        KEY_SPEC_THREAD_KEYRING => store.ensure_special_ring_at(
            caller,
            id,
            caller.pid as u64,
            create,
            now_ns,
            keep_serials,
        ),
        KEY_SPEC_PROCESS_KEYRING => store.ensure_special_ring_at(
            caller,
            id,
            caller.tgid as u64,
            create,
            now_ns,
            keep_serials,
        ),
        KEY_SPEC_SESSION_KEYRING => {
            if caller.session_keyring > 0
                && store.find_key(caller.session_keyring).is_some_and(|k| {
                    !KeyringStore::is_dead_at(k, now_ns) && k.user_ns_id == caller.user_ns_id
                })
            {
                return Ok(caller.session_keyring);
            }
            if !create {
                return Err(SyscallError::ENOKEY);
            }
            let serial = store.create_keyring_at(caller, "_ses", now_ns, keep_serials)?;
            let prev_hint = caller.session_keyring;
            caller.session_keyring = serial;
            // Publish under KEYRING_STORE and release any displaced session
            // binding at `now_ns` while preserving `keep_serials` so concurrent
            // exit/join scans observe this binding and validated link sources
            // cannot be swept mid-operation.
            let prev_session = swap_caller_session_keyring(caller.pid, serial).unwrap_or(prev_hint);
            release_displaced_session_keyring_at(
                store,
                caller.pid,
                prev_session,
                serial,
                now_ns,
                keep_serials,
            );
            Ok(serial)
        }
        KEY_SPEC_USER_KEYRING | KEY_SPEC_USER_SESSION_KEYRING => store.ensure_special_ring_at(
            caller,
            id,
            caller.uid as u64,
            create,
            now_ns,
            keep_serials,
        ),
        pos if pos > 0 => Ok(pos),
        _ => Err(SyscallError::EINVAL),
    }
}

fn resolve_ring_serial(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    id: i32,
    create: bool,
) -> Result<i32, SyscallError> {
    resolve_ring_serial_at(store, caller, id, create, crate::time::monotonic_ns(), &[])
}

fn check_key_owner(key: &KernelKey, caller: &KeyCaller) -> Result<(), SyscallError> {
    if key.user_ns_id != caller.user_ns_id || KeyringStore::is_ns_destroyed(key) {
        return Err(SyscallError::ENOKEY);
    }
    if !caller.is_admin && (caller.uid == UNMAPPED_HOST_UID || key.owner_uid != caller.uid) {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

fn check_key_access_at(
    key: &KernelKey,
    caller: &KeyCaller,
    now_ns: u64,
) -> Result<(), SyscallError> {
    if KeyringStore::is_ns_destroyed(key) {
        return Err(SyscallError::ENOKEY);
    }
    if key.revoked {
        return Err(SyscallError::EKEYREVOKED);
    }
    if KeyringStore::is_expired_at(key, now_ns) {
        return Err(SyscallError::EKEYEXPIRED);
    }
    check_key_owner(key, caller)
}

fn check_key_access(key: &KernelKey, caller: &KeyCaller) -> Result<(), SyscallError> {
    check_key_access_at(key, caller, crate::time::monotonic_ns())
}

/// Authorized link helper shared by `KEYCTL_LINK`, `request_key`, and `KEYCTL_SEARCH`.
fn link_key_into_ring(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    key_serial: i32,
    dest_ring_id: i32,
) -> Result<(), SyscallError> {
    let now_ns = crate::time::monotonic_ns();
    let expected_id = {
        store.check_key_perm_at(key_serial, caller, KEY_NEED_LINK, now_ns)?;
        let k = store.find_key(key_serial).ok_or(SyscallError::ENOKEY)?;
        k.instance_id
    };
    let rserial = resolve_ring_serial_at(store, caller, dest_ring_id, true, now_ns, &[key_serial])?;

    // Revalidate source key identity and destination ring, check for cycles,
    // and reclaim dead links once if the destination link table is full.
    // Reuse the single `now_ns` snapshot across access checks and GC so an
    // authorized key/ring cannot expire mid-mutation between check and GC.
    let mut gc_retried = false;
    let replace_pos = loop {
        let (ring_instance_id, replace_pos, is_full) = {
            store.check_key_perm_at(key_serial, caller, KEY_NEED_LINK, now_ns)?;
            store.check_key_perm_at(rserial, caller, KEY_NEED_WRITE, now_ns)?;
            let src = store.find_key(key_serial).ok_or(SyscallError::ENOKEY)?;
            if src.instance_id != expected_id {
                return Err(SyscallError::ENOKEY);
            }
            let ring = store.find_key(rserial).ok_or(SyscallError::ENOKEY)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            if ring.links.as_slice().contains(&key_serial) {
                return Ok(());
            }
            if src.kind == KeyKind::Keyring && store.ring_reaches_serial(key_serial, rserial) {
                return Err(SyscallError::EDEADLK);
            }
            let pos = store.find_matching_link_pos(rserial, src.kind, src.description.as_str());
            (ring.instance_id, pos, ring.links.len() >= KEYRING_MAX_LINKS)
        };
        if replace_pos.is_none() && is_full && !gc_retried {
            gc_retried = true;
            store.gc_dead_keys_at(now_ns, &[key_serial, rserial]);
            let Some(ring) = store.find_key(rserial) else {
                return Err(SyscallError::ENOKEY);
            };
            if ring.instance_id != ring_instance_id {
                return Err(SyscallError::ENOKEY);
            }
            continue;
        }
        break replace_pos;
    };

    let ring = store
        .find_key_mut(rserial)
        .expect("destination ring locked");
    if let Some(pos) = replace_pos {
        ring.links.as_mut_slice()[pos] = key_serial;
        store.gc_dead_keys_at(now_ns, &[rserial]);
    } else {
        if ring.links.len() >= KEYRING_MAX_LINKS {
            return Err(SyscallError::ENOMEM);
        }
        ring.links
            .try_push(key_serial)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn key_caller_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    euid: u32,
    egid: u32,
    cap_sys_admin: bool,
    may_create: bool,
) -> Option<KeyCaller> {
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
        let c = p.try_credentials_read()?;
        if p.tgid != tgid
            || c.euid != euid
            || c.egid != egid
            || c.has_cap(CAP_SYS_ADMIN) != cap_sys_admin
        {
            return None;
        }
        let owner_ns = if !may_create || p.user_ns.is_root() {
            None
        } else {
            // Fast path never allocates under the PCB lock; first key-creating
            // access in a child user namespace falls back to the slow path
            // which lazily initializes the separately admitted liveness token.
            Some(p.user_ns.try_keyring_liveness()?)
        };
        Some(KeyCaller::snapshot_with_creds(pid, p, &c, owner_ns))
    })?
}

/// Fast-leaf `add_key(248)` with zero heap allocations on in-place updates (`plen <= 512`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_add_key_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    euid: u32,
    egid: u32,
    cap_sys_admin: bool,
    type_ptr: *const u8,
    desc_ptr: *const u8,
    payload_ptr: *const u8,
    plen: usize,
    keyring_id: i32,
) -> Option<SyscallResult> {
    if plen > 512 {
        return None;
    }
    if plen > 0 && payload_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut caller = key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin, true)?;
    let kind = match with_user_path_str(type_ptr, KeyKind::from_name) {
        Ok(k) => k,
        Err(e) => return Some(Err(e)),
    };
    if kind == KeyKind::Keyring && plen != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let mut payload_stack = [0u8; 512];
    if plen > 0 {
        if let Err(e) = copy_from_user(&mut payload_stack[..plen], payload_ptr) {
            return Some(Err(e));
        }
    }
    let res = with_user_path_str(desc_ptr, |desc_str| {
        if desc_str.is_empty() || desc_str.len() > 256 {
            return Err(SyscallError::EINVAL);
        }
        let mut store = KEYRING_STORE.lock();
        let now_ns = crate::time::monotonic_ns();
        let ring_serial =
            resolve_ring_serial_at(&mut store, &mut caller, keyring_id, true, now_ns, &[])?;
        let mut links_stack = [0i32; KEYRING_MAX_LINKS];
        let links_len = {
            store.check_key_perm_at(ring_serial, &caller, KEY_NEED_WRITE, now_ns)?;
            let ring = store.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            let src = ring.links.as_slice();
            let n = src.len().min(KEYRING_MAX_LINKS);
            links_stack[..n].copy_from_slice(&src[..n]);
            n
        };

        if kind != KeyKind::Keyring {
            for &linked_serial in &links_stack[..links_len] {
                let matched = store.find_key(linked_serial).is_some_and(|existing| {
                    existing.kind == kind
                        && existing.description.as_str() == desc_str
                        && !KeyringStore::is_dead_at(existing, now_ns)
                });
                if matched {
                    // N-10 / kc-memory-syscalls-10: Verify caller has WRITE permission on the overwritten key.
                    store.check_key_perm_at(linked_serial, &caller, KEY_NEED_WRITE, now_ns)?;
                    let existing = store
                        .find_key_mut(linked_serial)
                        .ok_or(SyscallError::ENOKEY)?;
                    if existing.payload.len() == plen {
                        existing
                            .payload
                            .as_mut_slice()
                            .copy_from_slice(&payload_stack[..plen]);
                    } else {
                        existing.payload = mm::AdmittedVec::try_copy_from_slice(
                            mm::HeapClass::CoreProcess,
                            &payload_stack[..plen],
                        )
                        .map_err(|_| SyscallError::ENOMEM)?;
                    }
                    return Ok(existing.serial as usize);
                }
            }
        }

        // Reserve quota (and trigger GC on exhaustion while preserving
        // `ring_serial` at `now_ns`) BEFORE allocating heap buffers for the
        // new key's description and payload.
        let charge = store.reserve_key_at(&caller, now_ns, &[ring_serial])?;
        let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, desc_str)
            .map_err(|_| SyscallError::ENOMEM)?;
        let payload = mm::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::CoreProcess,
            &payload_stack[..plen],
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        let serial = store.add_linked_key_with_charge_at(
            &caller,
            charge,
            ring_serial,
            kind,
            desc,
            payload,
            now_ns,
        )?;
        Ok(serial as usize)
    });
    Some(res)
}

/// add_key(248) - create or update a key in the kernel keyring.
#[inline(never)]
pub(super) fn sys_add_key(
    type_ptr: *const u8,
    desc_ptr: *const u8,
    payload_ptr: *const u8,
    plen: usize,
    keyring_id: i32,
) -> SyscallResult {
    let mut caller = current_key_caller(true)?;
    if plen > KEYRING_MAX_PAYLOAD {
        return Err(SyscallError::EINVAL);
    }
    if plen > 0 && payload_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let kind = with_user_path_str(type_ptr, KeyKind::from_name)?;
    if kind == KeyKind::Keyring && plen != 0 {
        return Err(SyscallError::EINVAL);
    }
    let desc = with_user_path_str(desc_ptr, |d| {
        if d.is_empty() || d.len() > 256 {
            return Err(SyscallError::EINVAL);
        }
        mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, d)
            .map_err(|_| SyscallError::ENOMEM)
    })?;
    let mut payload = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, plen)
        .map_err(|_| SyscallError::ENOMEM)?;
    if plen > 0 {
        copy_from_user(payload.as_mut_slice(), payload_ptr)?;
    }

    let mut store = KEYRING_STORE.lock();
    let now_ns = crate::time::monotonic_ns();
    let ring_serial =
        resolve_ring_serial_at(&mut store, &mut caller, keyring_id, true, now_ns, &[])?;
    let mut links_stack = [0i32; KEYRING_MAX_LINKS];
    let links_len = {
        store.check_key_perm_at(ring_serial, &caller, KEY_NEED_WRITE, now_ns)?;
        let ring = store.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
        if ring.kind != KeyKind::Keyring {
            return Err(SyscallError::ENOTDIR);
        }
        let src = ring.links.as_slice();
        let n = src.len().min(KEYRING_MAX_LINKS);
        links_stack[..n].copy_from_slice(&src[..n]);
        n
    };

    // If a live non-keyring key with the same (kind, description) already exists
    // in this ring, update its payload in place.
    if kind != KeyKind::Keyring {
        for &linked_serial in &links_stack[..links_len] {
            let matched = store.find_key(linked_serial).is_some_and(|existing| {
                existing.kind == kind
                    && existing.description.as_str() == desc.as_str()
                    && !KeyringStore::is_dead_at(existing, now_ns)
            });
            if matched {
                // N-10 / kc-memory-syscalls-10: Verify caller has WRITE permission on the overwritten key.
                store.check_key_perm_at(linked_serial, &caller, KEY_NEED_WRITE, now_ns)?;
                let existing = store
                    .find_key_mut(linked_serial)
                    .ok_or(SyscallError::ENOKEY)?;
                existing.payload = payload;
                return Ok(existing.serial as usize);
            }
        }
    }

    let serial = store.add_linked_key_at(&caller, ring_serial, kind, desc, payload, now_ns)?;
    Ok(serial as usize)
}

/// Shared credential-keyring search used by `request_key` (fast and slow paths).
///
/// Follows Linux `search_process_keyrings` / `request_key_and_link` aggregation:
/// searches thread and process keyrings first, then the task's explicit session
/// keyring if present (or falls back to the user-session / user keyrings ONLY
/// when no explicit session keyring is attached). A live match wins first,
/// followed by a searchable miss (`ENOKEY`) over prior candidate errors
/// (`EKEYREVOKED` / `EACCES`), followed by a preserved candidate error only
/// when no searched keyring yielded a clean miss.
fn search_process_keyrings(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    kind: KeyKind,
    desc: &str,
) -> Result<i32, SyscallError> {
    let mut saw_searchable_miss = false;
    let mut saved_err: Option<SyscallError> = None;

    let merge_err = |slot: &mut Option<SyscallError>, err: SyscallError| match (*slot, err) {
        (None, e) => *slot = Some(e),
        (Some(SyscallError::EACCES), SyscallError::EKEYEXPIRED | SyscallError::EKEYREVOKED) => {
            *slot = Some(err);
        }
        _ => {}
    };

    let mut search_spec =
        |store: &mut KeyringStore, caller: &mut KeyCaller, spec: i32| -> Option<i32> {
            let Ok(ring_serial) = resolve_ring_serial(store, caller, spec, false) else {
                return None;
            };
            match store.search_ring(ring_serial, caller, kind, desc, true) {
                Ok(cid) => Some(cid),
                Err(SyscallError::ENOKEY) => {
                    saw_searchable_miss = true;
                    None
                }
                Err(SyscallError::ENOTDIR) => None,
                Err(err) => {
                    merge_err(&mut saved_err, err);
                    None
                }
            }
        };

    // 1. Thread and process keyrings are always searched first.
    for spec in [KEY_SPEC_THREAD_KEYRING, KEY_SPEC_PROCESS_KEYRING] {
        if let Some(cid) = search_spec(store, caller, spec) {
            return Ok(cid);
        }
    }

    // 2. Select the explicit session branch based on session attachment rather
    // than live resolvability: a revoked, expired, or collected attached session
    // keyring still suppresses fallback to user-session / user keyrings (matching
    // Linux `search_cred_keyrings_rcu`). Ignore only a stale serial belonging to
    // a different user namespace.
    let has_attached_session = caller.session_keyring > 0
        && !store
            .find_key(caller.session_keyring)
            .is_some_and(|k| k.user_ns_id != caller.user_ns_id);
    if has_attached_session {
        if let Some(cid) = search_spec(store, caller, KEY_SPEC_SESSION_KEYRING) {
            return Ok(cid);
        }
    } else {
        // Aggregate user-session and user keyrings as one fallback search tree
        // (matching Linux linking `user_keyring` beneath `user_session_keyring`)
        // before merging into credential-level aggregation, so an empty ring in
        // either slot cannot mask a revoked match in the other.
        let mut fb_searched_any = false;
        let mut fb_err: Option<SyscallError> = None;
        for spec in [KEY_SPEC_USER_SESSION_KEYRING, KEY_SPEC_USER_KEYRING] {
            let Ok(ring_serial) = resolve_ring_serial(store, caller, spec, false) else {
                continue;
            };
            match store.search_ring(ring_serial, caller, kind, desc, true) {
                Ok(cid) => return Ok(cid),
                Err(SyscallError::ENOKEY) => {
                    fb_searched_any = true;
                }
                Err(SyscallError::ENOTDIR) => {}
                Err(err) => {
                    fb_searched_any = true;
                    merge_err(&mut fb_err, err);
                }
            }
        }
        if let Some(err) = fb_err {
            merge_err(&mut saved_err, err);
        } else if fb_searched_any {
            saw_searchable_miss = true;
        }
    }

    if saw_searchable_miss {
        Err(SyscallError::ENOKEY)
    } else {
        Err(saved_err.unwrap_or(SyscallError::ENOKEY))
    }
}

/// Fast-leaf `request_key(249)` with zero heap allocations.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_request_key_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    euid: u32,
    egid: u32,
    cap_sys_admin: bool,
    type_ptr: *const u8,
    desc_ptr: *const u8,
    callout_info: *const u8,
    dest_keyring: i32,
) -> Option<SyscallResult> {
    let mut caller =
        key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin, dest_keyring != 0)?;
    let kind = match with_user_path_str(type_ptr, KeyKind::from_name) {
        Ok(k) => k,
        Err(e) => return Some(Err(e)),
    };
    if !callout_info.is_null() {
        if let Err(e) = with_user_path_str(callout_info, |_| Ok(())) {
            return Some(Err(e));
        }
    }
    let res = with_user_path_str(desc_ptr, |desc_str| {
        let mut store = KEYRING_STORE.lock();
        let serial = search_process_keyrings(&mut store, &mut caller, kind, desc_str)?;
        if dest_keyring != 0 {
            link_key_into_ring(&mut store, &mut caller, serial, dest_keyring)?;
        }
        Ok(serial as usize)
    });
    Some(res)
}

/// request_key(249) - search caller's keyrings for a matching key.
#[inline(never)]
pub(super) fn sys_request_key(
    type_ptr: *const u8,
    desc_ptr: *const u8,
    callout_info: *const u8,
    dest_keyring: i32,
) -> SyscallResult {
    let mut caller = current_key_caller(dest_keyring != 0)?;
    let kind = with_user_path_str(type_ptr, KeyKind::from_name)?;
    let desc = with_user_path_str(desc_ptr, |d| {
        mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, d)
            .map_err(|_| SyscallError::ENOMEM)
    })?;
    if !callout_info.is_null() {
        let _ = with_user_path_str(callout_info, |_| Ok(()))?;
    }

    let mut store = KEYRING_STORE.lock();
    let serial = search_process_keyrings(&mut store, &mut caller, kind, desc.as_str())?;
    if dest_keyring != 0 {
        link_key_into_ring(&mut store, &mut caller, serial, dest_keyring)?;
    }
    Ok(serial as usize)
}

#[inline]
fn decode_chown_args(arg3: usize, arg4: usize) -> (Option<u32>, Option<u32>) {
    let uid = arg3 as u32;
    let gid = arg4 as u32;
    (
        (uid != u32::MAX).then_some(uid),
        (gid != u32::MAX).then_some(gid),
    )
}

#[inline]
fn keyring_read_plan(
    link_len: usize,
    buf_is_null: bool,
    buflen: usize,
) -> Result<(usize, bool), SyscallError> {
    const PAGE_SIZE: usize = 4096;
    let total = link_len.saturating_mul(4);
    // Match Linux `keyctl_read_key` + `keyring_read`: for non-null buffers up
    // to `PAGE_SIZE`, `keyring_read` rejects unaligned lengths with `EINVAL`;
    // for larger buffers (`buflen > PAGE_SIZE`), Linux queries the aligned
    // keyring size first so unaligned large buffers succeed cleanly.
    if !buf_is_null && buflen > 0 && buflen <= PAGE_SIZE && (buflen % 4) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let should_copy = !buf_is_null && buflen >= total && total > 0;
    Ok((total, should_copy))
}

/// Fast-leaf `keyctl(KEYCTL_READ, ...)` (250) with zero heap allocation (`<= 512B`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_keyctl_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    euid: u32,
    egid: u32,
    cap_sys_admin: bool,
    option: i32,
    arg2: usize,
    arg3: usize,
    arg4: usize,
) -> Option<SyscallResult> {
    if option != KEYCTL_READ {
        return None;
    }
    let id = arg2 as i32;
    let buf_ptr = arg3 as *mut u8;
    let buflen = arg4;
    let mut caller = key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin, false)?;
    let mut stack = [0u8; 512];
    let total = {
        let mut store = KEYRING_STORE.lock();
        let serial = match resolve_ring_serial(&mut store, &mut caller, id, false) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        if let Err(e) = store.check_key_perm(serial, &caller, KEY_NEED_READ) {
            return Some(Err(e));
        }
        let Some(key) = store.find_key(serial) else {
            return Some(Err(SyscallError::ENOKEY));
        };
        if key.kind == KeyKind::Logon {
            return Some(Err(SyscallError::EACCES));
        }
        if key.kind == KeyKind::Keyring {
            return match keyring_read_plan(key.links.len(), buf_ptr.is_null(), buflen) {
                Ok((total, false)) => Some(Ok(total)),
                Ok((_, true)) => None,
                Err(e) => Some(Err(e)),
            };
        }
        let total = key.payload.len();
        if buf_ptr.is_null() || buflen < total || total == 0 {
            return Some(Ok(total));
        }
        if total > stack.len() {
            return None;
        }
        stack[..total].copy_from_slice(key.payload.as_slice());
        total
    };
    if let Err(e) = copy_to_user(buf_ptr, &stack[..total]) {
        return Some(Err(e));
    }
    Some(Ok(total))
}

struct DescribeLenCounter(usize);

impl core::fmt::Write for DescribeLenCounter {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0 = self.0.saturating_add(s.len());
        Ok(())
    }
}

fn write_key_description_with_ids<W: core::fmt::Write>(
    out: &mut W,
    key: &KernelKey,
    vis_uid: u32,
    vis_gid: u32,
) -> core::fmt::Result {
    write!(
        out,
        "{};{};{};{:08x};{}",
        key.kind.as_str(),
        vis_uid,
        vis_gid,
        key.perm,
        key.description.as_str()
    )
}

fn format_key_description(
    key: &KernelKey,
    user_ns: &crate::UserNamespace,
    buf_is_null: bool,
    buflen: usize,
) -> Result<(usize, Option<mm::AdmittedString>), SyscallError> {
    // Snapshot visible namespace IDs ONCE so counting and serialization
    // cannot diverge across concurrent uid_map/gid_map publication.
    let vis_uid = user_ns.map_uid_to_ns(key.owner_uid).unwrap_or(65534);
    let vis_gid = user_ns.map_gid_to_ns(key.owner_gid).unwrap_or(65534);
    let mut counter = DescribeLenCounter(0);
    let _ = write_key_description_with_ids(&mut counter, key, vis_uid, vis_gid);
    let total = counter.0.checked_add(1).ok_or(SyscallError::ENOMEM)?;
    if buf_is_null || buflen < total {
        Ok((total, None))
    } else {
        let mut s = mm::AdmittedString::new(mm::HeapClass::CoreProcess);
        write_key_description_with_ids(&mut s, key, vis_uid, vis_gid)
            .map_err(|_| SyscallError::ENOMEM)?;
        debug_assert_eq!(s.as_str().len() + 1, total);
        Ok((total, Some(s)))
    }
}

/// keyctl(250) - manipulate kernel keys and keyrings.
#[inline(never)]
pub(super) fn sys_keyctl(
    option: i32,
    arg2: usize,
    arg3: usize,
    arg4: usize,
    arg5: usize,
) -> SyscallResult {
    // Match Linux `keyctl_chown_key`: unchanged (-1, -1) succeeds immediately
    // before looking up the key or allocating any namespace liveness token.
    if option == KEYCTL_CHOWN && decode_chown_args(arg3, arg4) == (None, None) {
        return Ok(0);
    }
    let may_create = match option {
        KEYCTL_GET_KEYRING_ID => (arg3 as i32) != 0,
        KEYCTL_JOIN_SESSION_KEYRING | KEYCTL_LINK => true,
        KEYCTL_SEARCH => (arg5 as i32) != 0,
        _ => false,
    };
    let mut caller = current_key_caller(may_create)?;
    match option {
        KEYCTL_GET_KEYRING_ID => {
            let id = arg2 as i32;
            let create = (arg3 as i32) != 0;
            let mut store = KEYRING_STORE.lock();
            let now_ns = crate::time::monotonic_ns();
            let serial = resolve_ring_serial_at(&mut store, &mut caller, id, create, now_ns, &[])?;
            store.check_key_perm_at(serial, &caller, KEY_NEED_VIEW, now_ns)?;
            Ok(serial as usize)
        }
        KEYCTL_JOIN_SESSION_KEYRING => {
            let name_ptr = arg2 as *const u8;
            let req_name = if name_ptr.is_null() {
                None
            } else {
                Some(with_user_path_str(name_ptr, |n| {
                    if n.is_empty() || n.len() > 256 {
                        return Err(SyscallError::EINVAL);
                    }
                    if n.starts_with('.') {
                        return Err(SyscallError::EPERM);
                    }
                    mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, n)
                        .map_err(|_| SyscallError::ENOMEM)
                })?)
            };
            let serial = {
                let mut store = KEYRING_STORE.lock();
                let now_ns = crate::time::monotonic_ns();
                join_session_keyring_at(
                    &mut store,
                    &mut caller,
                    req_name.as_ref().map(|n| n.as_str()),
                    now_ns,
                )?
            };
            Ok(serial as usize)
        }
        KEYCTL_UPDATE => {
            let id = arg2 as i32;
            let payload_ptr = arg3 as *const u8;
            let plen = arg4;
            if plen > KEYRING_MAX_PAYLOAD {
                return Err(SyscallError::EINVAL);
            }
            if plen > 0 && payload_ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let mut payload = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, plen)
                .map_err(|_| SyscallError::ENOMEM)?;
            if plen > 0 {
                copy_from_user(payload.as_mut_slice(), payload_ptr)?;
            }
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            store.check_key_perm(serial, &caller, KEY_NEED_WRITE)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            if key.kind == KeyKind::Keyring {
                return Err(SyscallError::EOPNOTSUPP);
            }
            key.payload = payload;
            Ok(0)
        }
        KEYCTL_REVOKE => {
            let id = arg2 as i32;
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let now_ns = crate::time::monotonic_ns();
            store.check_key_perm_mask_at(
                serial,
                &caller,
                0,
                KEY_NEED_WRITE | KEY_NEED_SETATTR,
                true,
                now_ns,
            )?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            key.revoked = true;
            Ok(0)
        }
        KEYCTL_CHOWN => {
            let id = arg2 as i32;
            let (req_uid, req_gid) = decode_chown_args(arg3, arg4);
            if req_uid.is_none() && req_gid.is_none() {
                return Ok(0);
            }
            // Validate UID/GID mappings in caller's user namespace and snapshot
            // caller capabilities/groups BEFORE locking KEYRING_STORE.
            let (ns_sys_admin, in_target_group, owner, group) = crate::process::with_process_ref(
                caller.pid,
                |process| -> Result<_, SyscallError> {
                    let p = process.lock();
                    if p.user_ns.id().raw() != caller.user_ns_id {
                        return Err(SyscallError::EAGAIN);
                    }
                    let owner = if let Some(new_uid) = req_uid {
                        let host_uid = p
                            .user_ns
                            .map_uid_from_ns(new_uid)
                            .ok_or(SyscallError::EINVAL)?;
                        Some((
                            host_uid,
                            ResourcePrincipal::real_host_uid(host_uid, p.user_ns.is_root()),
                        ))
                    } else {
                        None
                    };
                    let group = if let Some(new_gid) = req_gid {
                        Some(
                            p.user_ns
                                .map_gid_from_ns(new_gid)
                                .ok_or(SyscallError::EINVAL)?,
                        )
                    } else {
                        None
                    };
                    let c_arc = p.shared_credentials();
                    let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    let (cur_host_euid, cur_host_egid) = c.host_effective_ids(&p.user_ns);
                    let ns_admin = c.has_cap(CAP_SYS_ADMIN);
                    if cur_host_euid.unwrap_or(UNMAPPED_HOST_UID) != caller.uid
                        || caller.is_admin != (p.user_ns.is_root() && ns_admin)
                    {
                        return Err(SyscallError::EAGAIN);
                    }
                    let in_grp = group.is_none_or(|target_host_gid| {
                        cur_host_egid == Some(target_host_gid)
                            || c.supplementary_groups
                                .as_slice()
                                .iter()
                                .any(|&g| c.host_group(&p.user_ns, g) == Some(target_host_gid))
                    });
                    Ok((ns_admin, in_grp, owner, group))
                },
            )
            .ok_or(SyscallError::ESRCH)??;
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            store.chown_key(serial, &caller, owner, group, ns_sys_admin, in_target_group)
        }
        KEYCTL_SETPERM => {
            const KEY_PERM_VALID_MASK: u32 = 0x3f3f_3f3f;
            let id = arg2 as i32;
            let perm = arg3 as u32;
            if (perm & !KEY_PERM_VALID_MASK) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let now_ns = crate::time::monotonic_ns();
            store.check_key_perm_mask_at(serial, &caller, KEY_NEED_SETATTR, 0, true, now_ns)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            check_key_owner(key, &caller)?;
            key.perm = perm;
            Ok(0)
        }
        KEYCTL_DESCRIBE => {
            let id = arg2 as i32;
            let buf_ptr = arg3 as *mut u8;
            let buflen = arg4 as u32 as usize;
            let user_ns = crate::process::with_process_ref(caller.pid, |process| {
                let p = process.lock();
                (p.user_ns.id().raw() == caller.user_ns_id).then(|| Arc::clone(&p.user_ns))
            })
            .ok_or(SyscallError::ESRCH)?
            .ok_or(SyscallError::EAGAIN)?;
            let (total, desc_buf) = {
                let mut store = KEYRING_STORE.lock();
                let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
                store.check_key_perm(serial, &caller, KEY_NEED_VIEW)?;
                let key = store.find_key(serial).ok_or(SyscallError::ENOKEY)?;
                format_key_description(key, &user_ns, buf_ptr.is_null(), buflen)?
            };
            if let Some(desc_buf) = desc_buf {
                let bytes = desc_buf.as_str().as_bytes();
                copy_to_user(buf_ptr, bytes)?;
                let nul_ptr = (buf_ptr as usize)
                    .checked_add(bytes.len())
                    .ok_or(SyscallError::EFAULT)? as *mut u8;
                copy_to_user(nul_ptr, &[0u8])?;
            }
            Ok(total)
        }
        KEYCTL_CLEAR => {
            let id = arg2 as i32;
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            store.check_key_perm(serial, &caller, KEY_NEED_WRITE)?;
            let ring = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            ring.links.clear();
            store.gc_dead_keys();
            Ok(0)
        }
        KEYCTL_LINK => {
            let key_id = arg2 as i32;
            let ring_id = arg3 as i32;
            let mut store = KEYRING_STORE.lock();
            let kserial = resolve_ring_serial(&mut store, &mut caller, key_id, false)?;
            link_key_into_ring(&mut store, &mut caller, kserial, ring_id)?;
            Ok(0)
        }
        KEYCTL_UNLINK => {
            let key_id = arg2 as i32;
            let ring_id = arg3 as i32;
            let mut store = KEYRING_STORE.lock();
            let kserial = resolve_ring_serial(&mut store, &mut caller, key_id, false)?;
            let rserial = resolve_ring_serial(&mut store, &mut caller, ring_id, false)?;
            if !store
                .find_key(kserial)
                .is_some_and(|k| k.user_ns_id == caller.user_ns_id)
            {
                return Err(SyscallError::ENOKEY);
            }
            store.check_key_perm(rserial, &caller, KEY_NEED_WRITE)?;
            let ring = store.find_key_mut(rserial).ok_or(SyscallError::ENOKEY)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            let Some(pos) = ring.links.as_slice().iter().position(|&s| s == kserial) else {
                return Err(SyscallError::ENOENT);
            };
            let _ = ring.links.remove(pos);
            store.gc_dead_keys();
            Ok(0)
        }
        KEYCTL_SEARCH => {
            let ring_id = arg2 as i32;
            let type_ptr = arg3 as *const u8;
            let desc_ptr = arg4 as *const u8;
            let dest_ring = arg5 as i32;
            let kind = with_user_path_str(type_ptr, KeyKind::from_name)?;
            let desc = with_user_path_str(desc_ptr, |d| {
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, d)
                    .map_err(|_| SyscallError::ENOMEM)
            })?;
            let mut store = KEYRING_STORE.lock();
            let rserial = resolve_ring_serial(&mut store, &mut caller, ring_id, false)?;
            {
                store.check_key_perm(rserial, &caller, KEY_NEED_SEARCH)?;
                let ring = store.find_key(rserial).ok_or(SyscallError::ENOKEY)?;
                if ring.kind != KeyKind::Keyring {
                    return Err(SyscallError::ENOTDIR);
                }
            }
            let serial = store.search_ring(rserial, &caller, kind, desc.as_str(), false)?;
            if dest_ring != 0 {
                link_key_into_ring(&mut store, &mut caller, serial, dest_ring)?;
            }
            Ok(serial as usize)
        }
        KEYCTL_READ => {
            let id = arg2 as i32;
            let buf_ptr = arg3 as *mut u8;
            let buflen = arg4;
            let (total, data) = {
                let mut store = KEYRING_STORE.lock();
                let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
                store.check_key_perm(serial, &caller, KEY_NEED_READ)?;
                let key = store.find_key(serial).ok_or(SyscallError::ENOKEY)?;
                if key.kind == KeyKind::Logon {
                    return Err(SyscallError::EACCES);
                }
                if key.kind == KeyKind::Keyring {
                    let (total, should_copy) =
                        keyring_read_plan(key.links.len(), buf_ptr.is_null(), buflen)?;
                    if !should_copy {
                        (total, None)
                    } else {
                        let mut raw =
                            mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, total)
                                .map_err(|_| SyscallError::ENOMEM)?;
                        for (i, &s) in key.links.as_slice().iter().enumerate() {
                            raw.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&s.to_ne_bytes());
                        }
                        (total, Some(raw))
                    }
                } else {
                    let total = key.payload.len();
                    if buf_ptr.is_null() || buflen < total || total == 0 {
                        (total, None)
                    } else {
                        let raw = mm::AdmittedVec::try_copy_from_slice(
                            mm::HeapClass::CoreProcess,
                            key.payload.as_slice(),
                        )
                        .map_err(|_| SyscallError::ENOMEM)?;
                        (total, Some(raw))
                    }
                }
            };
            if let Some(data) = data {
                copy_to_user(buf_ptr, data.as_slice())?;
            }
            Ok(total)
        }
        KEYCTL_SET_TIMEOUT => {
            let id = arg2 as i32;
            let timeout_sec = arg3 as u32 as u64;
            let mut store = KEYRING_STORE.lock();
            let serial = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let now_ns = crate::time::monotonic_ns();
            store.check_key_perm_mask_at(serial, &caller, KEY_NEED_SETATTR, 0, true, now_ns)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            key.expiry_ns = if timeout_sec == 0 {
                None
            } else {
                Some(now_ns.saturating_add(timeout_sec.saturating_mul(1_000_000_000)))
            };
            Ok(0)
        }
        KEYCTL_INVALIDATE => {
            let id = arg2 as i32;
            {
                let mut store = KEYRING_STORE.lock();
                let serial = if id == KEY_SPEC_SESSION_KEYRING {
                    if caller.session_keyring > 0 {
                        caller.session_keyring
                    } else {
                        return Err(SyscallError::ENOKEY);
                    }
                } else {
                    resolve_ring_serial(&mut store, &mut caller, id, false)?
                };
                let pos = store.index_of(serial).ok_or(SyscallError::ENOKEY)?;
                // Allow invalidating already-revoked or expired keys so quota can always be reclaimed.
                check_key_owner(&store.keys.as_slice()[pos], &caller)?;
                let _ = store.keys.remove(pos);
                for k in store.keys.as_mut_slice() {
                    if let Some(lp) = k.links.as_slice().iter().position(|&s| s == serial) {
                        let _ = k.links.remove(lp);
                    }
                }
                let mut j = 0usize;
                while j < store.special_rings.len() {
                    if store.special_rings.as_slice()[j].3 == serial {
                        let _ = store.special_rings.remove(j);
                    } else {
                        j += 1;
                    }
                }
                if serial == caller.session_keyring {
                    set_caller_session_keyring(caller.pid, 0);
                }
                store.gc_dead_keys();
            }
            Ok(0)
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

#[cfg(test)]
mod numa_policy_tests {
    use super::*;
    use crate::process::{MbindPolicyRange, MmState};

    #[test]
    fn numa_policy_nodemask_mbind_split_and_home_node_algebra() {
        // Policy nodemask normalization rules.
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_DEFAULT, 0b11),
            Ok(0)
        );
        assert_eq!(normalize_policy_nodemask(mm::numa::MPOL_LOCAL, 0b10), Ok(0));
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_PREFERRED, 0b110),
            Ok(0b010)
        );
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_PREFERRED, 0),
            Ok(0)
        );
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_BIND, 0),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_BIND, 0b101),
            Ok(0b101)
        );
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_INTERLEAVE, 0),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            normalize_policy_nodemask(mm::numa::MPOL_INTERLEAVE, 0b11),
            Ok(0b11)
        );

        // mbind interval splitting + home_node partial overlap & gap filling.
        let mut mm = MmState::new(0x1000_0000);
        apply_mbind_policy_range(
            &mut mm.mbind_policies,
            MbindPolicyRange {
                start: 0x1000,
                end: 0x5000,
                mode: mm::numa::MPOL_BIND,
                nodemask: 0b11,
                home_node: mm::numa::MPOL_HOME_NODE_UNSET,
            },
        )
        .expect("initial mbind");

        // Split interior [0x2000, 0x3000) to MPOL_INTERLEAVE on {1, 2}.
        apply_mbind_policy_range(
            &mut mm.mbind_policies,
            MbindPolicyRange {
                start: 0x2000,
                end: 0x3000,
                mode: mm::numa::MPOL_INTERLEAVE,
                nodemask: 0b110,
                home_node: mm::numa::MPOL_HOME_NODE_UNSET,
            },
        )
        .expect("interior split");

        assert_eq!(
            mm.numa_policy_for_addr(0x1000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, -1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x2000, 0, 0, -1),
            (mm::numa::MPOL_INTERLEAVE, 0b110, -1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x4000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, -1)
        );

        // Apply home_node = 1 over [0x4000, 0x7000) -> partially overlaps [0x3000, 0x5000)
        // and fills uncovered gap [0x5000, 0x7000) with process default policy.
        apply_home_node_range(
            &mut mm.mbind_policies,
            0x4000,
            0x7000,
            mm::numa::MPOL_BIND,
            0b101,
            1,
        )
        .expect("home node");

        assert_eq!(
            mm.numa_policy_for_addr(0x3000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, -1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x4000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, 1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x6000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b101, 1)
        );

        // MPOL_DEFAULT removes range override so covered addresses inherit thread policy (e.g. BIND node 1).
        apply_mbind_policy_range(
            &mut mm.mbind_policies,
            MbindPolicyRange {
                start: 0x2000,
                end: 0x4000,
                mode: mm::numa::MPOL_DEFAULT,
                nodemask: 0,
                home_node: mm::numa::MPOL_HOME_NODE_UNSET,
            },
        )
        .expect("clear range override with MPOL_DEFAULT");
        assert_eq!(
            mm.numa_policy_for_addr(0x2000, mm::numa::MPOL_BIND, 0b10, -1),
            (mm::numa::MPOL_BIND, 0b10, -1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x3000, mm::numa::MPOL_BIND, 0b10, -1),
            (mm::numa::MPOL_BIND, 0b10, -1)
        );
        // Outside pieces [0x1000, 0x2000) and [0x4000, 0x5000) remain intact.
        assert_eq!(
            mm.numa_policy_for_addr(0x1000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, -1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x4000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, 1)
        );

        // Relocate [0x4000, 0x7000) -> [0x2000_0000, 0x2000_4000) (mremap move + grow).
        mm.relocate_mbind_policies(0x4000, 0x3000, 0x2000_0000, 0x4000)
            .expect("relocate mbind policies");
        assert!(!mm.range_has_mbind_policy(0x4000, 0x7000));
        assert_eq!(
            mm.numa_policy_for_addr(0x2000_0000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b11, 1)
        );
        assert_eq!(
            mm.numa_policy_for_addr(0x2000_3000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b101, 1)
        );

        // Verify move+grow preserves all 64 slots by merging the growth tail in-place.
        let mut full_mm = MmState::new(0x1000_0000);
        for i in 0..64usize {
            let base = 0x10_0000 + i * 0x2000;
            apply_mbind_policy_range(
                &mut full_mm.mbind_policies,
                MbindPolicyRange {
                    start: base,
                    end: base + 0x1000,
                    mode: mm::numa::MPOL_BIND,
                    nodemask: 0b10,
                    home_node: -1,
                },
            )
            .expect("fill 64 mbind slots");
        }
        full_mm
            .relocate_mbind_policies(0x10_0000, 0x1000, 0x5000_0000, 0x3000)
            .expect("move+grow 64th slot merges tail in-place");
        assert_eq!(full_mm.mbind_policies.len(), 64);
        assert_eq!(
            full_mm.numa_policy_for_addr(0x5000_2000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b10, -1)
        );

        // Clear [0x2000_0000, 0x2000_2000) (munmap/MAP_FIXED).
        mm.clear_mbind_policies_range(0x2000_0000, 0x2000_2000);
        assert!(!mm.range_has_mbind_policy(0x2000_0000, 0x2000_2000));
        assert_eq!(
            mm.numa_policy_for_addr(0x2000_2000, 0, 0, -1),
            (mm::numa::MPOL_BIND, 0b101, 1)
        );
    }

    // Tests that publish a `session_keyring` into the global `PROCESS_TABLE` or
    // run `snapshot_serial_block()` (which scans all live PCBs' `session_keyring`
    // fields) serialize on this lock so sibling tests' low-numbered session
    // serials do not disturb exact wraparound serial assertions.
    static KEYRING_SESSION_TABLE_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    fn key_caller(ns: u64, uid: u32) -> KeyCaller {
        KeyCaller {
            pid: 500,
            tgid: 500,
            user_ns_id: ns,
            owner_ns: None,
            uid,
            gid: uid,
            principal: ResourcePrincipal::real_host_uid(uid, ns == 0),
            tenant_id: (ns != 0).then_some(ns),
            session_keyring: 0,
            is_admin: ns == 0 && uid == 0,
        }
    }

    #[test]
    fn keyring_chown_transfers_only_after_destination_admission() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let a = key_caller(7, 1000);
        let b = key_caller(7, 2000);
        let key = store.create_keyring(&a, "source").unwrap();
        for _ in 1..KEYRING_MAX_KEYS_PER_UID {
            store.create_keyring(&a, "a").unwrap();
        }
        assert_eq!(store.create_keyring(&a, "full"), Err(SyscallError::ENOMEM));
        // A different namespace does not grant the same host UID more keys.
        assert!(store
            .create_keyring(&key_caller(8, a.uid), "alias")
            .is_err());
        for _ in 0..KEYRING_MAX_KEYS_PER_UID {
            store.create_keyring(&b, "b").unwrap();
        }
        let limit = KEYRING_MAX_KEYS_PER_UID as u64;
        let target = Some((b.uid, b.principal));
        // A owns a full share. Requesting the existing owner is still a no-op.
        assert_eq!(
            store.chown_key(key, &a, Some((a.uid, a.principal)), None, false, false),
            Ok(0)
        );
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit);
        assert_eq!(
            store.find_key(key).unwrap().charge.owner.principal(),
            a.principal
        );
        let result = store.chown_key(key, &a, target, Some(b.gid), true, false);
        assert_eq!(result, Err(SyscallError::EDQUOT));
        let source = store.find_key(key).unwrap();
        assert_eq!((source.owner_uid, source.owner_gid), (a.uid, a.gid));
        assert_eq!(source.charge.owner.principal(), a.principal);
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit);
        assert_eq!(quotas.owners.owner_used(b.principal.owner), limit);
        assert_eq!(quotas.owners.global_used(), 2 * limit);
        assert_eq!(quotas.tenants.global_used(), 2 * limit);

        store.keys.pop().unwrap();
        assert_eq!(
            store.chown_key(key, &a, target, Some(b.gid), true, false),
            Ok(0)
        );
        let source = store.find_key(key).unwrap();
        assert_eq!((source.owner_uid, source.owner_gid), (b.uid, b.gid));
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit - 1);
        assert_eq!(quotas.owners.owner_used(b.principal.owner), limit);
        assert_eq!(quotas.tenants.global_used(), 2 * limit - 1);
        store.create_keyring(&a, "freed").unwrap();
        assert!(store.create_keyring(&b, "full").is_err());
        drop(store);
        assert_eq!(quotas.owners.global_used(), 0);
        assert_eq!(quotas.tenants.global_used(), 0);
    }

    #[test]
    fn keyring_tenant_share_and_initial_root_reserve() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        // Precharge the ledger in batches to avoid exhausting the hosted
        // CoreProcess heap while exercising the actual admission boundaries.
        let tenant = ResourcePrincipal::user_ns_uid(7, 0, false);
        let _used = quotas
            .tenants
            .try_reserve(
                tenant,
                KEYRING_MAX_KEYS_PER_TENANT as u64 - 1,
                QuotaPolicy::per_owner_only(KEYRING_MAX_KEYS_PER_TENANT as u64, false),
            )
            .unwrap();
        store.create_keyring(&key_caller(7, 101), "last").unwrap();
        let child = KeyCaller {
            tenant_id: Some(7),
            ..key_caller(9, 102)
        };
        assert!(store.create_keyring(&child, "descendant").is_err());
        assert_eq!(quotas.owners.owner_used(child.principal.owner), 0);
        assert_eq!(quotas.owners.global_used(), 1);
        store.create_keyring(&key_caller(8, 102), "other").unwrap();
        drop(store);
        drop(_used);

        let mut store = KeyringStore::new(&quotas);
        let mut charges = alloc::vec::Vec::new();
        for uid in 1..=((KEYRING_MAX_KEYS - KEYRING_ROOT_RESERVE) / KEYRING_MAX_KEYS_PER_UID) {
            charges.push(
                quotas
                    .owners
                    .try_reserve(
                        ResourcePrincipal::real_host_uid(uid as u32, false),
                        KEYRING_MAX_KEYS_PER_UID as u64,
                        KEY_POLICY,
                    )
                    .unwrap(),
            );
        }
        assert_eq!(
            quotas.owners.global_used(),
            (KEYRING_MAX_KEYS - KEYRING_ROOT_RESERVE) as u64
        );
        assert!(store
            .create_keyring(&key_caller(0, 1000), "ordinary")
            .is_err());
        assert!(store
            .create_keyring(&key_caller(7, 0), "nested root")
            .is_err());
        let unmapped = KeyCaller {
            principal: ResourcePrincipal::real_host_uid(UNMAPPED_HOST_UID, false),
            ..key_caller(7, 0)
        };
        assert!(!unmapped.principal.eligible_for_root_reserve());
        assert!(matches!(
            quotas.reserve(&unmapped),
            Err(LedgerError::RootReserveProtected)
        ));
        let root = key_caller(0, 0);
        for _ in 0..KEYRING_ROOT_RESERVE {
            store.create_keyring(&root, "root").unwrap();
        }
        assert_eq!(quotas.owners.global_used(), KEYRING_MAX_KEYS as u64);
        assert!(store.create_keyring(&root, "full").is_err());
    }

    #[test]
    fn keyring_unmapped_uids_share_a_bounded_host_quota() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let unmapped = ResourcePrincipal::real_host_uid(UNMAPPED_HOST_UID, false);
        let caller = KeyCaller {
            principal: unmapped,
            ..key_caller(7, 0)
        };
        for _ in 0..KEYRING_MAX_KEYS_PER_UID {
            store.create_keyring(&caller, "unmapped").unwrap();
        }
        let other = KeyCaller {
            principal: unmapped,
            ..key_caller(8, 1000)
        };
        assert!(matches!(
            quotas.reserve(&other),
            Err(LedgerError::OwnerQuotaExceeded)
        ));
        assert_eq!(
            quotas.owners.owner_used(unmapped.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );
        store.create_keyring(&key_caller(0, 0), "root").unwrap();
    }

    #[test]
    fn keyring_serial_wrap_skips_inherited_session_after_gc() {
        let _serial = KEYRING_SESSION_TABLE_TEST_LOCK.lock();
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

        struct ReservedPid(ProcessId);
        impl Drop for ReservedPid {
            fn drop(&mut self) {
                // Release the PCB only after dropping the process-table lock.
                let removed = PROCESS_TABLE.write().get_mut(self.0).and_then(Option::take);
                drop(removed);
            }
        }

        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let parent = key_caller(0, 0);
        for serial in 1..=8 {
            assert_eq!(store.create_keyring(&parent, "occupied"), Ok(serial));
        }
        let old = store.create_keyring(&parent, "session").unwrap();

        let [pid] = crate::process::reserve_test_pids();
        let slot = ReservedPid(pid);
        let child = Process::try_new_pcb(
            pid,
            parent.pid,
            ProcessNameSnapshot::from_parts("key-inherit", ""),
            120,
        )
        .unwrap();
        child.lock().session_keyring = old;
        PROCESS_TABLE.write()[pid] = Some(child.clone());

        // Revocation + GC removes the key while the child keeps its inherited
        // serial. Allocate as the same UID and namespace so DAC cannot mask an alias.
        store.find_key_mut(old).unwrap().revoked = true;
        store.gc_dead_keys();
        assert!(store.find_key(old).is_none());
        store.set_next_serial(i32::MAX);
        assert_eq!(store.create_keyring(&parent, "max"), Ok(i32::MAX));
        let replacement = store.create_keyring(&parent, "unrelated").unwrap();
        let mut inherited = KeyCaller::snapshot(pid, &child.lock()).unwrap();
        let resolved =
            resolve_ring_serial(&mut store, &mut inherited, KEY_SPEC_SESSION_KEYRING, false);
        assert!(crate::process::get_process(pid)
            .is_some_and(|pcb| alloc::sync::Arc::ptr_eq(&pcb, &child)));
        assert_eq!(inherited.session_keyring, old);
        assert_eq!(replacement, old + 1);
        assert_eq!(resolved, Err(SyscallError::ENOKEY));

        // After the holder exits the serial is available on the next cycle.
        drop(slot);
        store.set_next_serial(i32::MAX);
        assert_eq!(store.create_keyring(&parent, "reusable"), Ok(old));
    }

    #[test]
    fn keyring_serial_wrap_skips_live_keys_and_preserves_gc_order() {
        let _serial = KEYRING_SESSION_TABLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let caller = key_caller(0, 1000);
        assert_eq!(store.create_keyring(&caller, "live"), Ok(1));
        assert_eq!(store.create_keyring(&caller, "second"), Ok(2));
        assert_eq!(store.create_keyring(&caller, "third"), Ok(3));
        store.set_next_serial(i32::MAX - 1);
        assert_eq!(store.create_keyring(&caller, "high"), Ok(i32::MAX - 1));
        assert_eq!(store.create_keyring(&caller, "max"), Ok(i32::MAX));
        let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "wrapped").unwrap();
        let payload = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        assert_eq!(
            store.add_linked_key(&caller, i32::MAX, KeyKind::User, desc, payload),
            Ok(4)
        );
        assert_eq!(store.create_keyring(&caller, "next"), Ok(5));
        store.gc_dead_keys();
        for (serial, name) in [
            (1, "live"),
            (2, "second"),
            (3, "third"),
            (4, "wrapped"),
            (5, "next"),
            (i32::MAX - 1, "high"),
            (i32::MAX, "max"),
        ] {
            assert_eq!(store.find_key(serial).unwrap().description.as_str(), name);
        }
        assert_eq!(store.find_key(i32::MAX).unwrap().links.as_slice(), &[4]);
    }

    #[test]
    fn keyring_per_uid_quota_overwrite_perm_and_unreachable_gc() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let owner = key_caller(0, 1000);
        let other = key_caller(0, 2000);

        // Create a root user keyring and link keys up to KEYRING_MAX_KEYS_PER_UID.
        let root_ring = store
            .ensure_special_ring(&owner, KEY_SPEC_USER_KEYRING, u64::from(owner.uid), true)
            .expect("create user keyring");
        let mut last_serial = 0i32;
        for i in 1..KEYRING_MAX_KEYS_PER_UID {
            let name = alloc::format!("k{i}");
            let desc =
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, &name).expect("desc");
            let payload =
                mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, b"secret")
                    .expect("payload");
            last_serial = store
                .add_linked_key(&owner, root_ring, KeyKind::User, desc, payload)
                .expect("create linked key");
        }

        assert_eq!(
            store.create_keyring(&owner, "full"),
            Err(SyscallError::ENOMEM)
        );
        assert!(store.create_keyring(&other, "other").is_ok());

        // N-10: Non-owner cannot overwrite owner's key (`check_key_access` -> EACCES).
        let existing = store.find_key(last_serial).expect("last key exists");
        assert_eq!(
            check_key_access(existing, &other),
            Err(SyscallError::EACCES)
        );
        assert!(check_key_access(existing, &owner).is_ok());

        // N-8: Clearing the root ring and running gc_dead_keys reclaims all unlinked keys.
        store.find_key_mut(root_ring).unwrap().links.clear();
        store.gc_dead_keys();
        assert!(
            store.find_key(last_serial).is_none(),
            "N-8: unreachable unlinked keys must be reclaimed by gc_dead_keys"
        );
        // A reverse-ordered chain with a cycle is traversed only once.
        // Revoking its middle ring prunes the incoming link and releases
        // the newly unreachable tail without discarding the root.
        let mut rings = [0; 3];
        for serial in &mut rings {
            *serial = store.create_keyring(&owner, "chain").unwrap();
            store.find_key_mut(*serial).unwrap().is_root = false;
        }
        for (parent, child) in [
            (root_ring, rings[2]),
            (rings[2], rings[1]),
            (rings[1], rings[0]),
            (rings[0], rings[2]),
        ] {
            store
                .find_key_mut(parent)
                .unwrap()
                .links
                .try_push(child)
                .unwrap();
        }
        store.gc_dead_keys();
        assert!(rings.iter().all(|&s| store.find_key(s).is_some()));
        store.find_key_mut(rings[1]).unwrap().revoked = true;
        store.gc_dead_keys();
        assert!(store.find_key(rings[2]).unwrap().links.is_empty());
        assert!(store.find_key(rings[0]).is_none());
        assert!(store.find_key(rings[1]).is_none());

        // Host UID 1000 can allocate again after GC.
        assert!(store.reserve_key(&owner).is_ok());

        // Review fix #3: A process keyring linked into KEY_SPEC_USER_KEYRING must
        // survive when its creating process drops its special_rings binding, while
        // an unlinked process keyring IS reclaimed on GC.
        let linked_proc_ring = store
            .ensure_special_ring(&owner, KEY_SPEC_PROCESS_KEYRING, 9001, true)
            .expect("linked proc ring");
        let unlinked_proc_ring = store
            .ensure_special_ring(&owner, KEY_SPEC_PROCESS_KEYRING, 9002, true)
            .expect("unlinked proc ring");
        store
            .find_key_mut(root_ring)
            .unwrap()
            .links
            .try_push(linked_proc_ring)
            .expect("link proc ring into user ring");
        // Drop both process-ring special_rings bindings (simulating process exit).
        store
            .special_rings
            .retain(|&(_, sp, _, _)| sp != KEY_SPEC_PROCESS_KEYRING);
        store.gc_dead_keys();
        assert!(
            store.find_key(linked_proc_ring).is_some(),
            "process keyring linked into user keyring must survive creator exit"
        );
        assert!(
            store.find_key(unlinked_proc_ring).is_none(),
            "unlinked process keyring must be reclaimed on creator exit"
        );
        // Newly created session keyrings must be rooted so GC does not reap
        // them while attached to a live process, and must be reclaimed once
        // detached if unlinked.
        let sess_ring = store
            .create_keyring(&owner, "_ses")
            .expect("session keyring");
        store.gc_dead_keys();
        assert!(
            store.find_key(sess_ring).is_some(),
            "newly created session keyring must survive GC while rooted"
        );
        store.find_key_mut(sess_ring).unwrap().is_root = false;
        store.gc_dead_keys();
        assert!(
            store.find_key(sess_ring).is_none(),
            "detached unlinked session keyring must be reclaimed on GC"
        );
    }

    #[test]
    fn keyring_chown_reclaims_dead_destination_keys_and_enforces_expiry_and_reserve() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let a = key_caller(7, 1000);
        let b = key_caller(7, 2000);
        let key1 = store.create_keyring(&a, "src1").unwrap();
        let key2 = store.create_keyring(&a, "src2").unwrap();
        // Precharge B up to (limit - 2) in batches to avoid hosted CoreProcess
        // heap pressure under parallel test execution, then create 2 real keys
        // for B (one to revoke, one to expire).
        let precharge_count = (KEYRING_MAX_KEYS_PER_UID - 2) as u64;
        let _b_owner_pre = quotas
            .owners
            .try_reserve(b.principal, precharge_count, KEY_POLICY)
            .unwrap();
        let _b_tenant_pre = quotas
            .tenants
            .try_reserve(
                ResourcePrincipal::user_ns_uid(7, 0, false),
                precharge_count,
                QuotaPolicy::per_owner_only(KEYRING_MAX_KEYS_PER_TENANT as u64, false),
            )
            .unwrap();
        let b_rev = store.create_keyring(&b, "b_rev").unwrap();
        let b_exp = store.create_keyring(&b, "b_exp").unwrap();
        assert_eq!(
            quotas.owners.owner_used(b.principal.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );
        // Revoke one key owned by B: CHOWN from A -> B must reclaim it via GC and succeed.
        store.find_key_mut(b_rev).unwrap().revoked = true;
        assert_eq!(
            store.chown_key(
                key1,
                &a,
                Some((b.uid, b.principal)),
                Some(b.gid),
                true,
                false
            ),
            Ok(0)
        );
        assert!(store.find_key(b_rev).is_none());
        assert_eq!(
            quotas.owners.owner_used(b.principal.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );

        // Expire the other key owned by B: CHOWN from A -> B must reclaim it via GC and succeed.
        store.find_key_mut(b_exp).unwrap().expiry_ns = Some(0);
        assert_eq!(
            store.chown_key(
                key2,
                &a,
                Some((b.uid, b.principal)),
                Some(b.gid),
                true,
                false
            ),
            Ok(0)
        );
        assert!(store.find_key(b_exp).is_none());

        // Expired source key must report EKEYEXPIRED (not EKEYREVOKED); revoked reports EKEYREVOKED.
        let exp_src = store.create_keyring(&a, "exp_src").unwrap();
        store.find_key_mut(exp_src).unwrap().expiry_ns = Some(0);
        assert_eq!(
            store.chown_key(exp_src, &a, Some((b.uid, b.principal)), None, true, false),
            Err(SyscallError::EKEYEXPIRED)
        );
        let rev_src = store.create_keyring(&a, "rev_src").unwrap();
        store.find_key_mut(rev_src).unwrap().revoked = true;
        assert_eq!(
            store.chown_key(rev_src, &a, Some((b.uid, b.principal)), None, true, false),
            Err(SyscallError::EKEYREVOKED)
        );
        drop(store);
        drop((_b_owner_pre, _b_tenant_pre));

        // Root-reserve interaction during CHOWN when global usage exceeds unpriv_cap.
        let mut store = KeyringStore::new(&quotas);
        let root = key_caller(0, 0);
        let u1 = key_caller(0, 1001);
        let u2 = key_caller(0, 1002);
        let k_u1 = store.create_keyring(&u1, "u1").unwrap();
        let mut fillers = alloc::vec::Vec::new();
        // Fill remaining unpriv cap (1920 - 1 = 1919) using dummy UIDs.
        let mut remain = (KEYRING_MAX_KEYS - KEYRING_ROOT_RESERVE - 1) as u64;
        let mut filler_uid = 2000u32;
        while remain > 0 {
            let chunk = remain.min(KEYRING_MAX_KEYS_PER_UID as u64);
            fillers.push(
                quotas
                    .owners
                    .try_reserve(
                        ResourcePrincipal::real_host_uid(filler_uid, true),
                        chunk,
                        KEY_POLICY,
                    )
                    .unwrap(),
            );
            remain -= chunk;
            filler_uid += 1;
        }
        // Initial root draws into the root reserve (global = 1921 > 1920).
        let k_root = store.create_keyring(&root, "root_res").unwrap();
        assert_eq!(
            quotas.owners.global_used(),
            (KEYRING_MAX_KEYS - KEYRING_ROOT_RESERVE + 1) as u64
        );

        // Accounting-neutral ordinary -> ordinary CHOWN succeeds despite global > unpriv_cap.
        assert_eq!(
            store.chown_key(k_u1, &u1, Some((u2.uid, u2.principal)), None, true, false),
            Ok(0)
        );
        assert_eq!(quotas.owners.owner_used(u1.principal.owner), 0);
        assert_eq!(quotas.owners.owner_used(u2.principal.owner), 1);

        // Initial root -> ordinary CHOWN while above unpriv_cap must fail with EDQUOT
        // and leave root ownership intact.
        assert_eq!(
            store.chown_key(
                k_root,
                &root,
                Some((u2.uid, u2.principal)),
                Some(u2.gid),
                true,
                false
            ),
            Err(SyscallError::EDQUOT)
        );
        assert_eq!(store.find_key(k_root).unwrap().owner_uid, root.uid);
        assert_eq!(quotas.owners.owner_used(u2.principal.owner), 1);

        // Ordinary -> initial root CHOWN succeeds and frees u2's per-owner count.
        assert_eq!(
            store.chown_key(
                k_u1,
                &root,
                Some((root.uid, root.principal)),
                None,
                true,
                false
            ),
            Ok(0)
        );
        assert_eq!(quotas.owners.owner_used(u2.principal.owner), 0);
        drop(fillers);
    }

    #[test]
    fn keyring_initial_root_bypasses_per_uid_cap_while_nested_root_is_capped() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let init_root = key_caller(0, 0);
        let nested_root = key_caller(7, 0);

        // S7 contract: initial-userns root bypasses per-owner map tracking up to global cap.
        let _init_pre = quotas
            .owners
            .try_reserve(
                init_root.principal,
                KEYRING_MAX_KEYS_PER_UID as u64,
                KEY_POLICY,
            )
            .unwrap();
        store.create_keyring(&init_root, "init_root_129").unwrap();
        assert_eq!(quotas.owners.owner_used(init_root.principal.owner), 0);
        assert_eq!(
            quotas.owners.global_used(),
            (KEYRING_MAX_KEYS_PER_UID + 1) as u64
        );

        // Nested-userns root MUST still obey the 128 per-UID cap.
        let _nested_owner_pre = quotas
            .owners
            .try_reserve(
                nested_root.principal,
                (KEYRING_MAX_KEYS_PER_UID - 1) as u64,
                KEY_POLICY,
            )
            .unwrap();
        let _nested_tenant_pre = quotas
            .tenants
            .try_reserve(
                ResourcePrincipal::user_ns_uid(7, 0, false),
                (KEYRING_MAX_KEYS_PER_UID - 1) as u64,
                QuotaPolicy::per_owner_only(KEYRING_MAX_KEYS_PER_TENANT as u64, false),
            )
            .unwrap();
        store.create_keyring(&nested_root, "nested_128").unwrap();
        assert_eq!(
            store.create_keyring(&nested_root, "nested_over"),
            Err(SyscallError::ENOMEM)
        );
        assert_eq!(
            quotas.owners.owner_used(nested_root.principal.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );
    }

    #[test]
    fn keyring_snapshot_host_identity_and_describe_translation_across_user_ns() {
        use crate::process::{Process, ProcessNameSnapshot};
        use crate::user_namespace::{UidGidMapping, UserNamespace, ROOT_USER_NAMESPACE};

        mm::publish_heap_budgets();
        let root_ns = ROOT_USER_NAMESPACE.clone();
        let child_ns = UserNamespace::new_child(Arc::clone(&root_ns)).unwrap();
        child_ns
            .set_uid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 10,
                }],
                &root_ns,
                0,
                true,
                true,
            )
            .unwrap();
        child_ns
            .set_gid_map_from_parent(
                alloc::vec![UidGidMapping {
                    ns_id: 0,
                    host_id: 2000,
                    count: 10,
                }],
                &root_ns,
                0,
                true,
                true,
            )
            .unwrap();
        let sibling_ns = UserNamespace::new_child(Arc::clone(&root_ns)).unwrap();

        // Task 1: entered child_ns with inherited DAC origin (raw euid=1000, egid=2000 in root_ns).
        let p1 = Process::try_new_pcb(
            60_001,
            1,
            ProcessNameSnapshot::from_parts("key-ns1", ""),
            120,
        )
        .unwrap();
        {
            let mut proc = p1.lock();
            proc.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.gid = 2000;
                c.egid = 2000;
                c.inherit_dac_ids(&root_ns);
            });
            proc.user_ns = Arc::clone(&child_ns);
        }

        // Task 2: same user in child_ns with local credentials (raw euid=0, egid=0).
        let p2 = Process::try_new_pcb(
            60_002,
            1,
            ProcessNameSnapshot::from_parts("key-ns2", ""),
            120,
        )
        .unwrap();
        {
            let mut proc = p2.lock();
            proc.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.gid = 0;
                c.egid = 0;
            });
            proc.user_ns = Arc::clone(&child_ns);
        }

        let c1 = KeyCaller::snapshot(60_001, &p1.lock()).unwrap();
        let mut c2 = KeyCaller::snapshot(60_002, &p2.lock()).unwrap();
        assert_eq!((c1.uid, c1.gid), (1000, 2000));
        assert_eq!((c2.uid, c2.gid), (1000, 2000));
        assert_eq!(c1.principal, c2.principal);
        assert_eq!(c1.user_ns_id, child_ns.id().raw());
        assert_eq!(c1.tenant_id, Some(child_ns.id().raw()));

        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let ring = store.create_keyring(&c1, "nsring").unwrap();
        let k = store
            .add_linked_key(
                &c1,
                ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "secret").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        // Task 2 owns the key created by Task 1 despite different raw UID representations.
        assert_eq!(check_key_access(store.find_key(k).unwrap(), &c2), Ok(()));
        // CHOWN to local UID 0 (mapped to host 1000) is a same-owner no-op even without admin
        // when the caller possesses the key (so KEY_POS_SETATTR applies on default 0x3f01_0000).
        c2.session_keyring = ring;
        assert_eq!(
            store.chown_key(k, &c2, Some((1000, c2.principal)), None, false, false),
            Ok(0)
        );
        // DESCRIBE translates host (1000, 2000) -> local (0, 0) in child_ns and (65534, 65534) in unmapped ns.
        // Single-snapshot length counting and formatting always agree (including null-buf & short-buf queries).
        let key_ref = store.find_key(k).unwrap();
        let (child_total, child_none) =
            format_key_description(key_ref, &child_ns, true, 64).unwrap();
        assert!(child_none.is_none());
        let (child_short_total, child_short_none) =
            format_key_description(key_ref, &child_ns, false, child_total - 1).unwrap();
        assert_eq!(child_short_total, child_total);
        assert!(child_short_none.is_none());
        let (child_exact_total, child_str) =
            format_key_description(key_ref, &child_ns, false, child_total).unwrap();
        let child_str = child_str.unwrap();
        assert_eq!(child_str.as_str(), "user;0;0;3f010000;secret");
        assert_eq!(child_str.as_str().len() + 1, child_exact_total);
        assert_eq!(child_exact_total, child_total);

        let (unmapped_total, unmapped_str) =
            format_key_description(key_ref, &sibling_ns, false, 64).unwrap();
        let unmapped_str = unmapped_str.unwrap();
        assert_eq!(unmapped_str.as_str(), "user;65534;65534;3f010000;secret");
        assert_eq!(unmapped_str.as_str().len() + 1, unmapped_total);

        // CHOWN argument decoding accepts upper-range u32 IDs (> i32::MAX) and treats u32::MAX as unchanged.
        assert_eq!(
            decode_chown_args(u32::MAX as usize, u32::MAX as usize),
            (None, None)
        );
        assert_eq!(
            decode_chown_args(0x8000_0001, 0xffff_fffe),
            (Some(0x8000_0001), Some(0xffff_fffe))
        );
        assert_eq!(root_ns.map_uid_from_ns(0x8000_0001), Some(0x8000_0001));
        assert_eq!(root_ns.map_gid_from_ns(0xffff_fffe), Some(0xffff_fffe));

        // Keyring READ short-buffer, no-partial-copy, and 4-byte alignment rules
        // against a 2-entry ring (8 bytes) and an empty ring (0 bytes), including
        // Linux's `buflen > PAGE_SIZE` staging behavior.
        assert_eq!(keyring_read_plan(2, true, 8), Ok((8, false)));
        assert_eq!(keyring_read_plan(2, true, 3), Ok((8, false)));
        assert_eq!(keyring_read_plan(2, false, 0), Ok((8, false)));
        assert_eq!(keyring_read_plan(2, false, 3), Err(SyscallError::EINVAL));
        assert_eq!(keyring_read_plan(2, false, 4), Ok((8, false)));
        assert_eq!(keyring_read_plan(2, false, 7), Err(SyscallError::EINVAL));
        assert_eq!(keyring_read_plan(2, false, 8), Ok((8, true)));
        assert_eq!(keyring_read_plan(2, false, 12), Ok((8, true)));
        assert_eq!(keyring_read_plan(2, false, 4095), Err(SyscallError::EINVAL));
        assert_eq!(keyring_read_plan(2, false, 4096), Ok((8, true)));
        assert_eq!(keyring_read_plan(2, false, 4097), Ok((8, true)));
        assert_eq!(keyring_read_plan(0, false, 0), Ok((0, false)));
        assert_eq!(keyring_read_plan(0, false, 3), Err(SyscallError::EINVAL));
        assert_eq!(keyring_read_plan(0, false, 4097), Ok((0, false)));
    }

    #[test]
    fn keyring_serial_wrap_block_boundaries_word_64_2048_and_partial_tail() {
        let _serial = KEYRING_SESSION_TABLE_TEST_LOCK.lock();
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

        struct ReservedPid(ProcessId);
        impl Drop for ReservedPid {
            fn drop(&mut self) {
                let removed = PROCESS_TABLE.write().get_mut(self.0).and_then(Option::take);
                drop(removed);
            }
        }

        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        assert!(!store.is_global);
        let caller = key_caller(0, 1000);

        // Place live keys at 64, 2048, and i32::MAX - 1, and allocate+revoke+GC
        // inherited session serials at 65, 2049, and i32::MAX (which also triggers
        // wrap) so those three serials are absent from `store.keys` and exist ONLY
        // in live PCBs — ensuring binary search cannot mask bitmap snapshot bugs.
        for serial in [64, 65, 2048, 2049, i32::MAX - 1, i32::MAX] {
            store.set_next_serial(serial);
            assert_eq!(store.create_keyring(&caller, "pin"), Ok(serial));
        }
        assert!(store.wrapped);

        let [pid_w64, pid_b2048, pid_tail] = crate::process::reserve_test_pids();
        let _guards = (
            ReservedPid(pid_w64),
            ReservedPid(pid_b2048),
            ReservedPid(pid_tail),
        );
        for (pid, serial, name) in [
            (pid_w64, 65, "key-pcb65"),
            (pid_b2048, 2049, "key-pcb2049"),
            (pid_tail, i32::MAX, "key-pcbtail"),
        ] {
            let pcb = Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts(name, ""), 120)
                .unwrap();
            pcb.lock().session_keyring = serial;
            PROCESS_TABLE.write()[pid] = Some(pcb);
            store.find_key_mut(serial).unwrap().revoked = true;
        }
        store.gc_dead_keys();
        for pcb_only in [65, 2049, i32::MAX] {
            assert!(store.find_key(pcb_only).is_none());
        }

        // Word boundary 64/65: starting at 63 snapshots block 1..=2048; verify
        // both live serial 64 (word 0 bit 63) and PCB-only serial 65 (word 1 bit 0)
        // are set in `store.occupied`, so allocation skips 64 & 65 -> lands on 66.
        store.set_next_serial(63);
        assert_ne!(store.occupied[0] & (1u64 << 63), 0);
        assert_ne!(store.occupied[1] & (1u64 << 0), 0);
        assert_eq!(store.create_keyring(&caller, "w63"), Ok(63));
        assert_eq!(store.create_keyring(&caller, "w66"), Ok(66));

        // Block boundary 2048/2049: starting at 2047 verifies live 2048 is marked
        // in word 31 bit 63; next allocation rolls into block 2049..=4096, snapshots
        // PCB-only serial 2049 into word 0 bit 0, skips it, and lands on 2050.
        store.set_next_serial(2047);
        assert_ne!(store.occupied[31] & (1u64 << 63), 0);
        assert_eq!(store.create_keyring(&caller, "b2047"), Ok(2047));
        assert_eq!(store.create_keyring(&caller, "b2050"), Ok(2050));
        assert_ne!(store.occupied[0] & (1u64 << 0), 0);

        // Final partial block tail: starting at i32::MAX - 2 snapshots the final
        // partial block containing live i32::MAX - 1 and PCB-only i32::MAX.
        store.set_next_serial(i32::MAX - 2);
        let tail_off_live = ((i32::MAX - 1) as usize - 1) % KEYRING_MAX_KEYS;
        let tail_off_pcb = (i32::MAX as usize - 1) % KEYRING_MAX_KEYS;
        assert_ne!(
            store.occupied[tail_off_live / 64] & (1u64 << (tail_off_live % 64)),
            0
        );
        assert_ne!(
            store.occupied[tail_off_pcb / 64] & (1u64 << (tail_off_pcb % 64)),
            0
        );
        assert_eq!(store.create_keyring(&caller, "tail"), Ok(i32::MAX - 2));
        // Wrapping back to 1 allocates 1 and 2 cleanly.
        assert_eq!(store.create_keyring(&caller, "wrapped1"), Ok(1));
        assert_eq!(store.create_keyring(&caller, "wrapped2"), Ok(2));

        // Verify sorted order invariant still holds across all inserted serials.
        let keys = store.keys.as_slice();
        for w in keys.windows(2) {
            assert!(w[0].serial < w[1].serial);
        }
    }

    #[test]
    fn keyring_cross_ns_session_nested_search_and_link_replacement_gc() {
        let _serial = KEYRING_SESSION_TABLE_TEST_LOCK.lock();
        use crate::process::{Process, ProcessNameSnapshot, PROCESS_TABLE};

        struct ReservedPid(ProcessId);
        impl Drop for ReservedPid {
            fn drop(&mut self) {
                let removed = PROCESS_TABLE.write().get_mut(self.0).and_then(Option::take);
                drop(removed);
            }
        }

        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let ns1 = key_caller(10, 1000);
        let old_ses = store.create_keyring(&ns1, "_ses").unwrap();

        // Install a reserved PCB so `resolve_ring_serial` publishes to a real
        // isolated slot instead of touching an unreserved global PID.
        let [pid] = crate::process::reserve_test_pids();
        let _pid_guard = ReservedPid(pid);
        let pcb = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("key-cross-ns", ""),
            120,
        )
        .unwrap();
        pcb.lock().session_keyring = old_ses;
        PROCESS_TABLE.write()[pid] = Some(pcb.clone());

        // Caller moved into ns2 while retaining ns1's session_keyring serial.
        let mut ns2 = KeyCaller {
            pid,
            tgid: pid,
            session_keyring: old_ses,
            ..key_caller(11, 1000)
        };
        assert_eq!(
            resolve_ring_serial(&mut store, &mut ns2, KEY_SPEC_SESSION_KEYRING, false),
            Err(SyscallError::ENOKEY)
        );
        let new_ses =
            resolve_ring_serial(&mut store, &mut ns2, KEY_SPEC_SESSION_KEYRING, true).unwrap();
        assert_ne!(new_ses, old_ses);
        assert_eq!(ns2.session_keyring, new_ses);
        assert_eq!(pcb.lock().session_keyring, new_ses);
        // Old unshared session keyring was released and reclaimed by GC.
        assert!(store.find_key(old_ses).is_none());

        // Starting root keyring itself matches when searched directly.
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::Keyring, "_ses", false),
            Ok(new_ses)
        );

        // Nested keyring search: new_ses -> child_ring -> grand_ring -> leaf.
        let child_ring = store
            .add_linked_key(
                &ns2,
                new_ses,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "child").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let grand_ring = store
            .add_linked_key(
                &ns2,
                child_ring,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "grand").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let leaf = store
            .add_linked_key(
                &ns2,
                grand_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "needle").unwrap(),
                mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, b"v1").unwrap(),
            )
            .unwrap();

        // Cycle-creating links (self-link and ancestor link) must be rejected with EDEADLK.
        assert_eq!(
            link_key_into_ring(&mut store, &mut ns2, new_ses, new_ses),
            Err(SyscallError::EDEADLK)
        );
        assert_eq!(
            link_key_into_ring(&mut store, &mut ns2, new_ses, grand_ring),
            Err(SyscallError::EDEADLK)
        );

        // Synthetic cycle still terminates cleanly during search_ring.
        store
            .find_key_mut(grand_ring)
            .unwrap()
            .links
            .try_push(new_ses)
            .unwrap();
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", false),
            Ok(leaf)
        );
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "missing", false),
            Err(SyscallError::ENOKEY)
        );
        // Remove the synthetic cycle edge before testing link replacement.
        store.find_key_mut(grand_ring).unwrap().links.pop();

        // Search preserves EKEYEXPIRED for KEYCTL_SEARCH (skip_expired = false)
        // while request_key (skip_expired = true) skips expired matches -> ENOKEY.
        // Revoked matches still surface EKEYREVOKED in both modes.
        store.find_key_mut(leaf).unwrap().expiry_ns = Some(0);
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", false),
            Err(SyscallError::EKEYEXPIRED)
        );
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", true),
            Err(SyscallError::ENOKEY)
        );
        store.find_key_mut(leaf).unwrap().revoked = true;
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", false),
            Err(SyscallError::EKEYREVOKED)
        );
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", true),
            Err(SyscallError::EKEYREVOKED)
        );
        store.find_key_mut(leaf).unwrap().revoked = false;
        store.find_key_mut(leaf).unwrap().expiry_ns = None;

        // Search traversal obeys link order, not serial order:
        // Create `low_ring` (lower serial) and `high_ring` (higher serial), link `[high_ring, low_ring]`
        // into `order_root`, and verify `high_ring`'s match wins despite having the higher serial.
        let order_root = store.create_keyring(&ns2, "order_root").unwrap();
        let low_ring = store.create_keyring(&ns2, "low_ring").unwrap();
        let high_ring = store.create_keyring(&ns2, "high_ring").unwrap();
        assert!(low_ring < high_ring);
        let low_match = store
            .add_linked_key(
                &ns2,
                low_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "ordered").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let high_match = store
            .add_linked_key(
                &ns2,
                high_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "ordered").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        link_key_into_ring(&mut store, &mut ns2, high_ring, order_root).unwrap();
        link_key_into_ring(&mut store, &mut ns2, low_ring, order_root).unwrap();
        // Possess `order_root` so default `0x3f01_0000` leaf keys grant KEY_POS_SEARCH.
        ns2.session_keyring = order_root;
        assert_eq!(
            store.search_ring(order_root, &ns2, KeyKind::User, "ordered", false),
            Ok(high_match)
        );
        // Revoking `high_match` falls through to the live `low_match`.
        store.find_key_mut(high_match).unwrap().revoked = true;
        assert_eq!(
            store.search_ring(order_root, &ns2, KeyKind::User, "ordered", false),
            Ok(low_match)
        );

        // Linking a different key with the same (kind, description) replaces the existing link
        // in-place and reclaims the displaced unreachable key via GC.
        let temp_ring = store.create_keyring(&ns2, "tmp").unwrap();
        let replacement = store
            .add_linked_key(
                &ns2,
                temp_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "needle").unwrap(),
                mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, b"v2").unwrap(),
            )
            .unwrap();
        // Possess `temp_ring` while linking `replacement`, then switch back to `new_ses`.
        ns2.session_keyring = temp_ring;
        link_key_into_ring(&mut store, &mut ns2, replacement, grand_ring).unwrap();
        ns2.session_keyring = new_ses;
        assert!(store.find_key(leaf).is_none());
        assert_eq!(
            store.search_ring(new_ses, &ns2, KeyKind::User, "needle", false),
            Ok(replacement)
        );

        // Replacement GC in a detached (non-root) sub-ring must not discard the destination
        // ring or the newly inserted child before returning the new serial.
        let detached = store.create_keyring(&ns2, "detached").unwrap();
        let old_child = store
            .add_linked_key(
                &ns2,
                detached,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "slot").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        store.find_key_mut(detached).unwrap().is_root = false;
        let new_child = store
            .add_linked_key(
                &ns2,
                detached,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "slot").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert!(store.find_key(old_child).is_none());
        assert!(store.find_key(detached).is_some());
        assert!(store.find_key(new_child).is_some());

        // Single-timestamp GC expiration boundary: `gc_dead_keys_at(999, &[detached])`
        // keeps a ring expiring at 1000 alive, while `gc_dead_keys_at(1000, &[detached])`
        // sweeps both the expired detached ring and its unrooted child.
        store.find_key_mut(detached).unwrap().expiry_ns = Some(1000);
        store.gc_dead_keys_at(999, &[detached]);
        assert!(store.find_key(detached).is_some());
        assert!(store.find_key(new_child).is_some());
        store.gc_dead_keys_at(1000, &[detached]);
        assert!(store.find_key(detached).is_none());
        assert!(store.find_key(new_child).is_none());

        // BFS shortest-path search across >64 hops and shared subtrees:
        // `bfs_root` links a 65-hop chain first and a 2-hop shortcut second into
        // `shared_ring -> deep_leaf`. BFS finds `deep_leaf` cleanly without any
        // depth-64 cutoff suppressing the shorter path (and also traverses >64
        // hops directly when no shortcut exists).
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let mut bfs_caller = key_caller(0, 0);
        let bfs_root = store.create_keyring(&bfs_caller, "bfs_root").unwrap();
        bfs_caller.session_keyring = bfs_root;
        let mut prev = bfs_root;
        for i in 0..65usize {
            let name = alloc::format!("hop{i}");
            let hop = store
                .add_linked_key(
                    &bfs_caller,
                    prev,
                    KeyKind::Keyring,
                    mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, &name).unwrap(),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                )
                .unwrap();
            prev = hop;
        }
        let shared_ring = store
            .add_linked_key(
                &bfs_caller,
                prev,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "shared").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let deep_leaf = store
            .add_linked_key(
                &bfs_caller,
                shared_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "bfs_target").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        // Pure 66-hop path without shortcut succeeds.
        assert_eq!(
            store.search_ring(bfs_root, &bfs_caller, KeyKind::User, "bfs_target", false),
            Ok(deep_leaf)
        );
        // Add a 2-hop shortcut linked AFTER the 65-hop chain; BFS still finds `deep_leaf`.
        let shortcut = store
            .add_linked_key(
                &bfs_caller,
                bfs_root,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "shortcut").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        link_key_into_ring(&mut store, &mut bfs_caller, shared_ring, shortcut).unwrap();
        assert_eq!(
            store.search_ring(bfs_root, &bfs_caller, KeyKind::User, "bfs_target", false),
            Ok(deep_leaf)
        );
        // True BFS depth precedence: when a deeper branch (depth 3) is linked
        // BEFORE a shallower branch (depth 2) and both contain a matching key,
        // the shallower match wins.
        let deep_branch_1 = store
            .add_linked_key(
                &bfs_caller,
                bfs_root,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "db1").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let deep_branch_2 = store
            .add_linked_key(
                &bfs_caller,
                deep_branch_1,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "db2").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let _deep_match = store
            .add_linked_key(
                &bfs_caller,
                deep_branch_2,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "bfs_closest")
                    .unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let shallow_branch = store
            .add_linked_key(
                &bfs_caller,
                bfs_root,
                KeyKind::Keyring,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "sb1").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        let shallow_match = store
            .add_linked_key(
                &bfs_caller,
                shallow_branch,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "bfs_closest")
                    .unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert_eq!(
            store.search_ring(bfs_root, &bfs_caller, KeyKind::User, "bfs_closest", false),
            Ok(shallow_match)
        );

        // Session-join single-timestamp displacement (A15): displacing an
        // unshared old session at `now_ns = 999` keeps a selected named ring
        // expiring at `1000` alive and published, while `now_ns = 1000` treats
        // it as expired and creates a fresh named session keyring.
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let mut join_caller = KeyCaller {
            pid,
            tgid: pid,
            ..key_caller(12, 1000)
        };
        let old_disp = store.create_keyring(&join_caller, "_ses").unwrap();
        join_caller.session_keyring = old_disp;
        pcb.lock().session_keyring = old_disp;
        let expiring_named = store
            .create_keyring(&join_caller, "expiring_named")
            .unwrap();
        store.find_key_mut(expiring_named).unwrap().expiry_ns = Some(1000);
        store.find_key_mut(expiring_named).unwrap().is_root = false;
        assert_eq!(
            join_session_keyring_at(&mut store, &mut join_caller, Some("expiring_named"), 999),
            Ok(expiring_named)
        );
        assert!(store.find_key(old_disp).is_none());
        assert!(store.find_key(expiring_named).is_some());
        assert_eq!(pcb.lock().session_keyring, expiring_named);
        let fresh_named =
            join_session_keyring_at(&mut store, &mut join_caller, Some("expiring_named"), 1000)
                .unwrap();
        assert_ne!(fresh_named, expiring_named);
        assert!(store.find_key(expiring_named).is_none());
        assert!(store.find_key(fresh_named).is_some());
        assert_eq!(pcb.lock().session_keyring, fresh_named);

        // R4-B1 (Case 1 — stale/revoked session replacement during KEYCTL_LINK):
        // when a revoked session holds the sole link to a live user key `k_sole`,
        // `link_key_into_ring(k_sole, KEY_SPEC_SESSION_KEYRING)` creates a new
        // session and reclaims the revoked session WITHOUT sweeping `k_sole`.
        let k_sole = store
            .add_linked_key(
                &join_caller,
                fresh_named,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "sole_child").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        // Grant KEY_USR_LINK so the owner can rescue `k_sole` after revoking its sole parent ring.
        store.find_key_mut(k_sole).unwrap().perm = KEY_DEFAULT_KEYRING_PERM;
        store.find_key_mut(fresh_named).unwrap().revoked = true;
        assert_eq!(
            link_key_into_ring(
                &mut store,
                &mut join_caller,
                k_sole,
                KEY_SPEC_SESSION_KEYRING
            ),
            Ok(())
        );
        assert!(store.find_key(fresh_named).is_none());
        assert!(store.find_key(k_sole).is_some());
        let replaced_ses = join_caller.session_keyring;
        assert_ne!(replaced_ses, fresh_named);
        assert_eq!(pcb.lock().session_keyring, replaced_ses);
        assert!(store
            .find_key(replaced_ses)
            .unwrap()
            .links
            .as_slice()
            .contains(&k_sole));

        // R4-B1 (Case 2 — quota-triggered GC during special-ring creation in KEYCTL_LINK):
        // when a caller is at its per-UID quota and links a live key `k_q` whose sole
        // parent ring is revoked into a new `KEY_SPEC_THREAD_KEYRING`, quota-retry GC
        // reclaims the revoked parent ring while keeping `k_q` alive so linking succeeds.
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let mut qcaller = KeyCaller {
            pid,
            tgid: pid,
            ..key_caller(13, 3001)
        };
        let pre_q = (KEYRING_MAX_KEYS_PER_UID - 2) as u64;
        let _q_owner_pre = quotas
            .owners
            .try_reserve(qcaller.principal, pre_q, KEY_POLICY)
            .unwrap();
        let _q_tenant_pre = quotas
            .tenants
            .try_reserve(
                ResourcePrincipal::user_ns_uid(13, 0, false),
                pre_q,
                QuotaPolicy::per_owner_only(KEYRING_MAX_KEYS_PER_TENANT as u64, false),
            )
            .unwrap();
        let rev_parent = store.create_keyring(&qcaller, "rev_parent").unwrap();
        let k_q = store
            .add_linked_key(
                &qcaller,
                rev_parent,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "quota_src").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert_eq!(
            quotas.owners.owner_used(qcaller.principal.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );
        // Grant KEY_USR_LINK so the owner can rescue `k_q` after revoking its sole parent ring.
        store.find_key_mut(k_q).unwrap().perm = KEY_DEFAULT_KEYRING_PERM;
        store.find_key_mut(rev_parent).unwrap().revoked = true;
        assert_eq!(
            link_key_into_ring(&mut store, &mut qcaller, k_q, KEY_SPEC_THREAD_KEYRING),
            Ok(())
        );
        assert!(store.find_key(rev_parent).is_none());
        assert!(store.find_key(k_q).is_some());
        let thr_ring = store
            .ensure_special_ring(&qcaller, KEY_SPEC_THREAD_KEYRING, qcaller.pid as u64, false)
            .unwrap();
        assert!(store
            .find_key(thr_ring)
            .unwrap()
            .links
            .as_slice()
            .contains(&k_q));
        drop((_q_owner_pre, _q_tenant_pre));

        // R4-B2 (`request_key` credential-keyring aggregation):
        // - revoked match with NO other searchable ring -> EKEYREVOKED
        // - revoked match + empty searchable process ring -> ENOKEY (searchable miss wins)
        // - revoked match + live match in process ring -> Ok(live)
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let mut rk_caller = KeyCaller {
            pid,
            tgid: pid,
            ..key_caller(14, 4001)
        };
        let rk_thr = store
            .ensure_special_ring(
                &rk_caller,
                KEY_SPEC_THREAD_KEYRING,
                rk_caller.pid as u64,
                true,
            )
            .unwrap();
        let rk_rev = store
            .add_linked_key(
                &rk_caller,
                rk_thr,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "rk_target").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        store.find_key_mut(rk_rev).unwrap().revoked = true;
        assert_eq!(
            search_process_keyrings(&mut store, &mut rk_caller, KeyKind::User, "rk_target"),
            Err(SyscallError::EKEYREVOKED)
        );
        let rk_proc = store
            .ensure_special_ring(
                &rk_caller,
                KEY_SPEC_PROCESS_KEYRING,
                rk_caller.tgid as u64,
                true,
            )
            .unwrap();
        assert_eq!(
            search_process_keyrings(&mut store, &mut rk_caller, KeyKind::User, "rk_target"),
            Err(SyscallError::ENOKEY)
        );
        let rk_live = store
            .add_linked_key(
                &rk_caller,
                rk_proc,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "rk_target").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert_eq!(
            search_process_keyrings(&mut store, &mut rk_caller, KeyKind::User, "rk_target"),
            Ok(rk_live)
        );

        // R5-B1 (explicit session isolation from unrelated user keyring):
        // 1. With an explicit session containing a revoked key and an unrelated
        //    empty `KEY_SPEC_USER_KEYRING`, `search_process_keyrings` returns
        //    `EKEYREVOKED` (must NOT let the unrelated empty user ring turn it into ENOKEY).
        // 2. With an explicit session missing `"rk_user_only"` while an unrelated
        //    `KEY_SPEC_USER_KEYRING` holds a live `"rk_user_only"`, returns `ENOKEY`.
        // 3. When no explicit session is attached (`session_keyring = 0`), the
        //    fallback searches `KEY_SPEC_USER_KEYRING` and finds `"rk_user_only"`.
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let mut ses_caller = KeyCaller {
            pid,
            tgid: pid,
            ..key_caller(15, 4002)
        };
        let unrelated_user_ring = store
            .ensure_special_ring(
                &ses_caller,
                KEY_SPEC_USER_KEYRING,
                ses_caller.uid as u64,
                true,
            )
            .unwrap();
        let explicit_ses = store.create_keyring(&ses_caller, "explicit_ses").unwrap();
        ses_caller.session_keyring = explicit_ses;
        let ses_rev = store
            .add_linked_key(
                &ses_caller,
                explicit_ses,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "rk_ses_only")
                    .unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        store.find_key_mut(ses_rev).unwrap().revoked = true;
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_ses_only"),
            Err(SyscallError::EKEYREVOKED)
        );
        let user_only_key = store
            .add_linked_key(
                &ses_caller,
                unrelated_user_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "rk_user_only")
                    .unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Err(SyscallError::ENOKEY)
        );
        // R6-B1 / R6-1: An expired, revoked, or GC-collected attached session
        // keyring still suppresses fallback to the unrelated user keyring until
        // the session binding itself is cleared.
        store.find_key_mut(explicit_ses).unwrap().expiry_ns = Some(0);
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Err(SyscallError::ENOKEY)
        );
        store.find_key_mut(explicit_ses).unwrap().expiry_ns = None;
        store.find_key_mut(explicit_ses).unwrap().revoked = true;
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Err(SyscallError::ENOKEY)
        );
        store.gc_dead_keys();
        assert!(store.find_key(explicit_ses).is_none());
        assert_eq!(ses_caller.session_keyring, explicit_ses);
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Err(SyscallError::ENOKEY)
        );
        // Clearing the session binding re-enables user-session / user fallback.
        ses_caller.session_keyring = 0;
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Ok(user_only_key)
        );

        // R6-B2: Empty user-session + revoked user-ring match AND revoked
        // user-session match + empty user-ring both preserve `EKEYREVOKED`.
        let user_ses_ring = store
            .ensure_special_ring(
                &ses_caller,
                KEY_SPEC_USER_SESSION_KEYRING,
                ses_caller.uid as u64,
                true,
            )
            .unwrap();
        store.find_key_mut(user_only_key).unwrap().revoked = true;
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_user_only"),
            Err(SyscallError::EKEYREVOKED)
        );
        store
            .find_key_mut(unrelated_user_ring)
            .unwrap()
            .links
            .clear();
        let user_ses_rev = store
            .add_linked_key(
                &ses_caller,
                user_ses_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "rk_uses_rev")
                    .unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        store.find_key_mut(user_ses_rev).unwrap().revoked = true;
        assert_eq!(
            search_process_keyrings(&mut store, &mut ses_caller, KeyKind::User, "rk_uses_rev"),
            Err(SyscallError::EKEYREVOKED)
        );

        // Link-capacity reclamation: when a ring has KEYRING_MAX_LINKS entries including a
        // revoked child and owner quota has headroom (initial root), linking a new child
        // reclaims the dead link and succeeds.
        drop(store);
        let mut store = KeyringStore::new(&quotas);
        let root = key_caller(0, 0);
        let full_ring = store.create_keyring(&root, "full_links").unwrap();
        let mut first_child = 0i32;
        for i in 0..KEYRING_MAX_LINKS {
            let name = alloc::format!("lnk{i}");
            let s = store
                .add_linked_key(
                    &root,
                    full_ring,
                    KeyKind::User,
                    mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, &name).unwrap(),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                )
                .unwrap();
            if i == 0 {
                first_child = s;
            }
        }
        assert_eq!(
            store.add_linked_key(
                &root,
                full_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "overflow").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            ),
            Err(SyscallError::ENOMEM)
        );
        store.find_key_mut(first_child).unwrap().revoked = true;
        let reclaimed_ok = store
            .add_linked_key(
                &root,
                full_ring,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "after_gc").unwrap(),
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            )
            .unwrap();
        assert!(store.find_key(first_child).is_none());
        assert!(store.find_key(reclaimed_ok).is_some());
    }

    #[test]
    fn keyring_chown_oom_rollback_and_multi_ns_special_ring_cleanup() {
        use crate::user_namespace::{UserNamespace, ROOT_USER_NAMESPACE};

        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let root = key_caller(0, 0);
        let target = key_caller(0, 59_801);
        let k = store.create_keyring(&root, "oom_src").unwrap();

        // Serialize with hosted CPU-context / owner-exhaustion fixtures so CPU 0
        // stays in ordinary task context and combined filler demand stays bounded.
        {
            let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
            let owner = mm::heap_admission::HeapOwner::try_new_for_uid(59_801).unwrap();
            let _owner_guard = CurrentOwnerGuard;
            mm::heap_admission::set_current_owner(Some(Arc::clone(&owner)));
            let remaining = mm::heap_admission::runtime_owner_non_exec_bytes()
                .saturating_sub(owner.snapshot().used_bytes);
            let p_part = (remaining / 2).min(256 * 1024);
            let r_part = (remaining - p_part) / 2;
            let c_part = remaining - p_part - r_part;
            let _fillers = (
                mm::heap_admission::try_reserve_owned(
                    mm::HeapClass::Pipe,
                    p_part,
                    Some(Arc::clone(&owner)),
                )
                .unwrap(),
                mm::heap_admission::try_reserve_owned(
                    mm::HeapClass::RamFs,
                    r_part,
                    Some(Arc::clone(&owner)),
                )
                .unwrap(),
                mm::heap_admission::try_reserve_owned(
                    mm::HeapClass::Coverage,
                    c_part,
                    Some(Arc::clone(&owner)),
                )
                .unwrap(),
            );

            assert_eq!(
                store.chown_key(
                    k,
                    &root,
                    Some((target.uid, target.principal)),
                    Some(target.gid),
                    true,
                    false
                ),
                Err(SyscallError::ENOMEM)
            );
            let key_after = store.find_key(k).unwrap();
            assert_eq!(
                (key_after.owner_uid, key_after.owner_gid),
                (root.uid, root.gid)
            );
            assert_eq!(key_after.charge.owner.principal(), root.principal);
            assert_eq!(quotas.owners.owner_used(target.principal.owner), 0);
            assert_eq!(quotas.owners.global_used(), 1);
        }

        // Multi-namespace special-ring retirement via production `retire_process_special_rings`:
        // exercises distinct `pid != tgid`, both `last_in_group = false` and `last_in_group = true`,
        // and confirms unrelated thread AND unrelated process rings both survive.
        let ns_old = key_caller(20, 1000);
        let ns_new = key_caller(21, 1000);
        let t_old = store
            .ensure_special_ring(&ns_old, KEY_SPEC_THREAD_KEYRING, 77_011, true)
            .unwrap();
        let p_old = store
            .ensure_special_ring(&ns_old, KEY_SPEC_PROCESS_KEYRING, 77_001, true)
            .unwrap();
        let t_new = store
            .ensure_special_ring(&ns_new, KEY_SPEC_THREAD_KEYRING, 77_011, true)
            .unwrap();
        let other_thread = store
            .ensure_special_ring(&ns_old, KEY_SPEC_THREAD_KEYRING, 77_002, true)
            .unwrap();
        let other_proc = store
            .ensure_special_ring(&ns_old, KEY_SPEC_PROCESS_KEYRING, 77_002, true)
            .unwrap();
        assert!(store.retire_process_special_rings(77_011, 77_001, false));
        store.gc_dead_keys();
        assert!(store.find_key(t_old).is_none());
        assert!(store.find_key(t_new).is_none());
        assert!(store.find_key(p_old).is_some());
        assert!(store.find_key(other_thread).is_some());
        assert!(store.find_key(other_proc).is_some());

        assert!(store.retire_process_special_rings(77_011, 77_001, true));
        store.gc_dead_keys();
        assert!(store.find_key(p_old).is_none());
        assert!(store.find_key(other_thread).is_some());
        assert!(store.find_key(other_proc).is_some());

        // Namespace-destruction retirement via production `retire_user_ns`:
        // persistent user and user-session keyrings in a destroyed non-initial
        // namespace are unrooted and their owner/tenant charges are reclaimed.
        let u_ring = store
            .ensure_special_ring(&ns_old, KEY_SPEC_USER_KEYRING, 1000, true)
            .unwrap();
        let us_ring = store
            .ensure_special_ring(&ns_old, KEY_SPEC_USER_SESSION_KEYRING, 1000, true)
            .unwrap();
        let surviving = store
            .ensure_special_ring(&ns_new, KEY_SPEC_USER_KEYRING, 1000, true)
            .unwrap();
        assert!(store.retire_user_ns(ns_old.user_ns_id));
        store.gc_dead_keys();
        assert!(store.find_key(u_ring).is_none());
        assert!(store.find_key(us_ring).is_none());
        assert!(store.find_key(other_thread).is_none());
        assert!(store.find_key(other_proc).is_none());
        assert!(store.find_key(surviving).is_some());
        assert_eq!(
            quotas
                .tenants
                .owner_used(ResourcePrincipal::user_ns_uid(ns_old.user_ns_id, 0, false).owner),
            0
        );

        // Deferred retirement overflow (>256 destroyed namespaces while contended)
        // + exact heap admission lifetime (A14 / R4-1):
        // Isolate in a fresh store/quotas using two real `UserNamespace::new_child`
        // instances so their global `NEXT_USER_NS_ID` IDs can never collide with
        // synthetic fixture IDs regardless of test order or shuffle seed.
        // Verify that dropping the last `Arc<UserNamespace>` frees `UserNamespace`'s
        // heap admission immediately while `UserNsKeyringLiveness`'s separate charge
        // stays committed until GC sweeps the dead keys and drops the final handle.
        drop(store);
        {
            let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
            let heap_owner = mm::heap_admission::HeapOwner::try_new_for_uid(55_001).unwrap();
            let _owner_guard = CurrentOwnerGuard;
            mm::heap_admission::set_current_owner(Some(Arc::clone(&heap_owner)));

            let overflow_quotas = KeyQuotas::new();
            let mut overflow_store = KeyringStore::new(&overflow_quotas);
            let root_ns = ROOT_USER_NAMESPACE.clone();
            // Use explicit initial-root creator identity `(0, 0)` so the shared
            // global `NS_LEDGERS` owner map does not retain non-root backing
            // across parallel namespace tests while `heap_owner` still accounts
            // for every `UserNamespace`, `UserNsKeyringLiveness`, and key allocation.
            let surviving_ns =
                UserNamespace::new_child_with_owner(Arc::clone(&root_ns), Some((0, 0))).unwrap();
            let surviving_ns_id = surviving_ns.id().raw();
            let surviving_caller = KeyCaller {
                owner_ns: surviving_ns.get_or_init_keyring_liveness().unwrap(),
                ..key_caller(surviving_ns_id, 55_002)
            };
            let surviving_ring = overflow_store
                .ensure_special_ring(&surviving_caller, KEY_SPEC_USER_KEYRING, 55_002, true)
                .unwrap();

            let baseline_used = heap_owner.snapshot().used_bytes;
            let ns_arc_bytes = mm::arc_charge_bytes::<UserNamespace>().unwrap();
            let liveness_arc_bytes =
                mm::arc_charge_bytes::<crate::user_namespace::UserNsKeyringLiveness>().unwrap();

            let overflow_ns =
                UserNamespace::new_child_with_owner(Arc::clone(&root_ns), Some((0, 0))).unwrap();
            let overflow_ns_id = overflow_ns.id().raw();
            assert_ne!(overflow_ns_id, surviving_ns_id);
            assert_eq!(
                heap_owner.snapshot().used_bytes,
                baseline_used + ns_arc_bytes
            );

            // R5-B2: Under an exhausted heap owner, verify both that lazy
            // liveness-token allocation on `overflow_ns` fails with OOM and that
            // `sys_keyctl(KEYCTL_CHOWN, ..., -1, -1)` short-circuits to `Ok(0)`
            // before caller lookup or liveness allocation.
            {
                let rem = mm::heap_admission::runtime_owner_non_exec_bytes()
                    .saturating_sub(heap_owner.snapshot().used_bytes);
                let p_part = (rem / 2).min(256 * 1024);
                let r_part = (rem - p_part) / 2;
                let c_part = rem - p_part - r_part;
                let _exhaust = (
                    mm::heap_admission::try_reserve_owned(
                        mm::HeapClass::Pipe,
                        p_part,
                        Some(Arc::clone(&heap_owner)),
                    )
                    .unwrap(),
                    mm::heap_admission::try_reserve_owned(
                        mm::HeapClass::RamFs,
                        r_part,
                        Some(Arc::clone(&heap_owner)),
                    )
                    .unwrap(),
                    mm::heap_admission::try_reserve_owned(
                        mm::HeapClass::Coverage,
                        c_part,
                        Some(Arc::clone(&heap_owner)),
                    )
                    .unwrap(),
                );
                assert!(overflow_ns.try_keyring_liveness().is_none());
                assert!(overflow_ns.get_or_init_keyring_liveness().is_err());
                assert_eq!(
                    sys_keyctl(KEYCTL_CHOWN, 0, u32::MAX as usize, u32::MAX as usize, 0),
                    Ok(0)
                );
                assert!(overflow_ns.try_keyring_liveness().is_none());
            }

            let overflow_caller = KeyCaller {
                owner_ns: overflow_ns.get_or_init_keyring_liveness().unwrap(),
                ..key_caller(overflow_ns_id, 55_001)
            };
            let ov_u = overflow_store
                .ensure_special_ring(&overflow_caller, KEY_SPEC_USER_KEYRING, 55_001, true)
                .unwrap();
            let ov_us = overflow_store
                .ensure_special_ring(
                    &overflow_caller,
                    KEY_SPEC_USER_SESSION_KEYRING,
                    55_001,
                    true,
                )
                .unwrap();
            assert_eq!(
                overflow_quotas
                    .owners
                    .owner_used(overflow_caller.principal.owner),
                2
            );
            assert_eq!(
                overflow_quotas
                    .tenants
                    .owner_used(ResourcePrincipal::user_ns_uid(overflow_ns_id, 0, false).owner),
                2
            );
            let used_before_ns_drop = heap_owner.snapshot().used_bytes;
            assert!(used_before_ns_drop >= baseline_used + ns_arc_bytes + liveness_arc_bytes);

            let mut deferred = DeferredRetiredUserNs::new();
            for dummy_ns in 900_000u64..(900_000u64 + DEFERRED_RETIRED_USER_NS_CAP as u64) {
                deferred.push(dummy_ns);
            }
            assert!(!deferred.overflow);
            // 257th distinct namespace overflows the fixed array and raises `overflow`.
            deferred.push(overflow_ns_id);
            assert!(deferred.overflow);

            // Drop the real `UserNamespace` without calling `overflow_store.retire_user_ns(overflow_ns_id)`.
            // Its `ArcInner` and `_arc_heap_charge` drop immediately (zero `Weak<UserNamespace>`),
            // while `UserNsKeyringLiveness`'s charge remains committed until keys are swept.
            drop(overflow_ns);
            let used_after_ns_drop = heap_owner.snapshot().used_bytes;
            assert_eq!(used_after_ns_drop, used_before_ns_drop - ns_arc_bytes);
            assert!(used_after_ns_drop >= baseline_used + liveness_arc_bytes);

            assert_eq!(
                check_key_access(overflow_store.find_key(ov_u).unwrap(), &overflow_caller),
                Err(SyscallError::ENOKEY)
            );
            let (batch, count, overflow) = deferred.take_batch();
            assert_eq!(count, DEFERRED_RETIRED_USER_NS_CAP);
            assert!(overflow);
            assert!(overflow_store.apply_retired_user_ns_batch(&batch[..count], overflow));
            overflow_store.gc_dead_keys();

            assert!(overflow_store.find_key(ov_u).is_none());
            assert!(overflow_store.find_key(ov_us).is_none());
            assert!(!overflow_store
                .special_rings
                .as_slice()
                .iter()
                .any(|&(ns, _, _, _)| ns == overflow_ns_id));
            assert_eq!(
                overflow_quotas
                    .owners
                    .owner_used(overflow_caller.principal.owner),
                0
            );
            assert_eq!(
                overflow_quotas
                    .tenants
                    .owner_used(ResourcePrincipal::user_ns_uid(overflow_ns_id, 0, false).owner),
                0
            );
            assert!(overflow_store.find_key(surviving_ring).is_some());

            // Dropping the caller's final liveness clone returns committed bytes
            // for `overflow_ns` (including `UserNsKeyringLiveness`) cleanly to baseline.
            drop(overflow_caller);
            // After reclaiming the dead keys, committed heap usage drops below
            // `used_after_ns_drop` by at least the liveness token + key buffers
            // (backing Vec capacities may remain reserved in `overflow_store` until drop).
            assert!(heap_owner.snapshot().used_bytes <= used_after_ns_drop - liveness_arc_bytes);
            drop(overflow_store);
            drop(surviving_caller);
            drop(surviving_ns);
            assert_eq!(heap_owner.snapshot().used_bytes, 0);
        }
    }

    /// Regression test for #446 (`kc-memory-syscalls-11`): `kcmp_order` must
    /// use runtime-seeded bijective obfuscation keys (not the legacy compile-time
    /// literal) and preserve reflexive, antisymmetric, transitive total order.
    #[test]
    fn kcmp_obfuscation_uses_runtime_keys_and_preserves_total_order() {
        let (k0, k1) = kcmp_keys();
        assert_ne!(
            k0, 0x9e37_79b9_7f4a_7c15,
            "kcmp key must not stay at the legacy compile-time constant"
        );
        assert_eq!(k1 & 1, 1, "kcmp multiplier must be odd for bijectivity");

        let ptrs = [
            0x1000usize,
            0x2000,
            0x3000,
            0xffff_8000_0000_1000,
            usize::MAX,
        ];
        for &a in &ptrs {
            assert_eq!(kcmp_order(a, a), 0);
            for &b in &ptrs {
                if a == b {
                    continue;
                }
                let ab = kcmp_order(a, b);
                let ba = kcmp_order(b, a);
                assert!(ab == 1 || ab == 2);
                assert_eq!(
                    ab + ba,
                    3,
                    "kcmp_order must be antisymmetric for {a:#x}, {b:#x}"
                );
                for &c in &ptrs {
                    if a != c && b != c && ab == 1 && kcmp_order(b, c) == 1 {
                        assert_eq!(kcmp_order(a, c), 1, "kcmp_order must be transitive");
                    }
                }
            }
        }
    }

    /// Regression test for #446 (`kc-memory-syscalls-10`): `KEYCTL_SETPERM`
    /// permission masks must be enforced across possessor/user/group/other
    /// principals. A possessor-only mask (`0x3f00_0000`) allows the possessor
    /// to read/update/describe the key while denying an unrelated same-UID
    /// process with `EACCES`.
    #[test]
    fn keyctl_setperm_enforces_possessor_user_group_and_other_bits() {
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);

        let mut owner_possessor = key_caller(0, 1000);
        owner_possessor.pid = 70_001;
        owner_possessor.tgid = 70_001;
        owner_possessor.gid = 1000;

        let mut same_uid_non_possessor = key_caller(0, 1000);
        same_uid_non_possessor.pid = 70_002;
        same_uid_non_possessor.tgid = 70_002;
        same_uid_non_possessor.gid = 1000;

        let mut group_peer = key_caller(0, 1001);
        group_peer.pid = 70_003;
        group_peer.tgid = 70_003;
        group_peer.gid = 1000;

        let mut other_user = key_caller(0, 1002);
        other_user.pid = 70_004;
        other_user.tgid = 70_004;
        other_user.gid = 1002;

        // Owner creates a session keyring and links a user key into it.
        let ses = store.create_keyring(&owner_possessor, "_ses").unwrap();
        owner_possessor.session_keyring = ses;
        let key_serial = store
            .add_linked_key(
                &owner_possessor,
                ses,
                KeyKind::User,
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "secret").unwrap(),
                mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, b"token").unwrap(),
            )
            .unwrap();

        // Restrict to possessor-only (0x3f00_0000).
        store.find_key_mut(key_serial).unwrap().perm = 0x3f00_0000;

        // Possessor has full rights.
        assert_eq!(
            store.check_key_perm(key_serial, &owner_possessor, KEY_NEED_READ),
            Ok(())
        );
        assert_eq!(
            store.check_key_perm(key_serial, &owner_possessor, KEY_NEED_VIEW),
            Ok(())
        );
        assert_eq!(
            store.check_key_perm(key_serial, &owner_possessor, KEY_NEED_SETATTR),
            Ok(())
        );

        // Unrelated same-UID process (not possessing the session keyring) is denied.
        assert_eq!(
            store.check_key_perm(key_serial, &same_uid_non_possessor, KEY_NEED_READ),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            store.check_key_perm(key_serial, &same_uid_non_possessor, KEY_NEED_VIEW),
            Err(SyscallError::EACCES)
        );

        // Granting KEY_GRP_READ (0x0000_0200) allows same-GID peer to read,
        // while keeping WRITE denied and keeping unrelated other-GID user denied.
        store.find_key_mut(key_serial).unwrap().perm = 0x3f00_0200;
        assert_eq!(
            store.check_key_perm(key_serial, &group_peer, KEY_NEED_READ),
            Ok(())
        );
        assert_eq!(
            store.check_key_perm(key_serial, &group_peer, KEY_NEED_WRITE),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            store.check_key_perm(key_serial, &other_user, KEY_NEED_READ),
            Err(SyscallError::EACCES)
        );

        // Granting KEY_OTH_VIEW (0x0000_0001) allows other users to describe only.
        store.find_key_mut(key_serial).unwrap().perm = 0x3f00_0001;
        assert_eq!(
            store.check_key_perm(key_serial, &other_user, KEY_NEED_VIEW),
            Ok(())
        );
        assert_eq!(
            store.check_key_perm(key_serial, &other_user, KEY_NEED_READ),
            Err(SyscallError::EACCES)
        );
    }
}
