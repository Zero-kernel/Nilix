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
use core::sync::atomic::{AtomicI32, AtomicU64, Ordering};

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
        Ok(proc.user_ns.is_root() && creds.has_cap(cap_bit))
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
        crate::process::bump_syscall_slow_event_seq();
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
        crate::process::bump_syscall_slow_event_seq();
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
pub(super) fn sys_acct(filename: *const u8) -> SyscallResult {
    if !current_has_root_cap(CAP_SYS_PACCT)? {
        return Err(SyscallError::EPERM);
    }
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
            let mut tp = target.lock();
            if target_pid != caller_pid && !is_nice_admin {
                let tc_arc = tp.shared_credentials();
                let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                if tp.user_ns.id().raw() != caller_user_ns_id
                    || (tc.uid != caller_euid && tc.euid != caller_euid)
                {
                    return Err(SyscallError::EPERM);
                }
            }
            tp.ioprio = ioprio as u16;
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
                if p.pid != caller_pid && !is_nice_admin {
                    let tc_arc = p.shared_credentials();
                    let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    if p.user_ns.id().raw() != caller_user_ns_id
                        || (tc.uid != caller_euid && tc.euid != caller_euid)
                    {
                        return Err(SyscallError::EPERM);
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
            Ok(0)
        }
        IOPRIO_WHO_USER => {
            if who < 0 {
                return Err(SyscallError::ESRCH);
            }
            let target_uid = if who == 0 { caller_uid } else { who as u32 };
            if !is_nice_admin && target_uid != caller_euid && target_uid != caller_uid {
                return Err(SyscallError::EPERM);
            }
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

static KCMP_OBFUSCATION_KEY: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

#[inline]
fn kcmp_obfuscate(ptr_val: usize) -> u64 {
    let key = KCMP_OBFUSCATION_KEY.load(Ordering::Relaxed);
    let mut x = (ptr_val as u64) ^ key;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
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
        crate::process::bump_syscall_slow_event_seq();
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
    })
    .ok_or(SyscallError::ESRCH)?;
    crate::process::bump_syscall_slow_event_seq();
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

    fn reserve(&self, caller: KeyCaller) -> Result<KeyCharge<'_>, LedgerError> {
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
    user_ns_id: u64,
    owner_uid: u32,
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
    next_serial: AtomicI32,
    wrapped: bool,
    // Once serials recycle, exclude both active keys and inherited session
    // bindings in the cursor's current block. One bit per serial.
    occupied: [u64; KEY_WORDS],
    keys: mm::AdmittedVec<KernelKey<'a>>,
    /// Special per-owner keyring bindings: `(user_ns_id, spec, owner_key) -> serial`.
    special_rings: mm::AdmittedVec<(u64, i32, u64, i32)>,
}

impl<'a> KeyringStore<'a> {
    const fn new(quotas: &'a KeyQuotas) -> Self {
        Self {
            quotas,
            next_serial: AtomicI32::new(1),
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

    fn is_expired(key: &KernelKey) -> bool {
        key.expiry_ns
            .is_some_and(|exp| crate::time::monotonic_ns() >= exp)
    }

    fn is_dead(key: &KernelKey) -> bool {
        key.revoked || Self::is_expired(key)
    }

    /// Reclaim revoked, expired, and unreferenced non-root keys and prune stale
    /// ring links / special-ring entries so repeated key rotation or process exit
    /// cannot exhaust per-UID or global keyring quotas.
    fn gc_dead_keys(&mut self) {
        self.keys.retain(|k| !Self::is_dead(k));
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

    fn reserve_key(&mut self, caller: KeyCaller) -> Result<KeyCharge<'a>, SyscallError> {
        let mut result = self.quotas.reserve(caller);
        if matches!(&result, Err(err) if err.is_quota()) {
            self.gc_dead_keys();
            result = self.quotas.reserve(caller);
        }
        // Preserve the existing creation ABI. CHOWN distinguishes EDQUOT below.
        result.map_err(|_| SyscallError::ENOMEM)
    }

    #[cfg(test)]
    fn set_next_serial(&mut self, serial: i32) {
        assert!(serial > 0);
        *self.next_serial.get_mut() = serial;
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
        caller: KeyCaller,
        charge: KeyCharge<'a>,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
        is_root: bool,
    ) -> Result<i32, SyscallError> {
        self.keys.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        let (serial, pos) = self.allocate_serial()?;
        self.keys
            .push_reserved(KernelKey {
                serial,
                user_ns_id: caller.user_ns_id,
                owner_uid: caller.uid,
                owner_gid: caller.gid,
                charge,
                perm: 0x3f01_0000,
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
        KEYRING_ANY_CREATED.store(true, Ordering::Release);
        Ok(serial)
    }

    fn add_linked_key(
        &mut self,
        caller: KeyCaller,
        ring_serial: i32,
        kind: KeyKind,
        description: mm::AdmittedString,
        payload: mm::AdmittedVec<u8>,
    ) -> Result<i32, SyscallError> {
        let charge = self.reserve_key(caller)?;
        let ring = self.find_key_mut(ring_serial).ok_or(SyscallError::ENOKEY)?;
        if ring.links.len() >= KEYRING_MAX_LINKS {
            return Err(SyscallError::ENOMEM);
        }
        ring.links
            .try_reserve(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let serial = self.insert_key(caller, charge, kind, description, payload, false)?;
        // Insertion can move the parent, but cannot change its link capacity.
        self.find_key_mut(ring_serial)
            .expect("parent ring locked")
            .links
            .push_reserved(serial)
            .expect("reserved key link");
        Ok(serial)
    }

    fn create_keyring(&mut self, caller: KeyCaller, name: &str) -> Result<i32, SyscallError> {
        let charge = self.reserve_key(caller)?;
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

    fn ensure_special_ring(
        &mut self,
        caller: KeyCaller,
        spec: i32,
        owner_key: u64,
        create: bool,
    ) -> Result<i32, SyscallError> {
        let user_ns_id = caller.user_ns_id;
        if let Some(&(_, _, _, serial)) = self
            .special_rings
            .as_slice()
            .iter()
            .find(|&&(ns, sp, ok, _)| ns == user_ns_id && sp == spec && ok == owner_key)
        {
            if let Some(k) = self.find_key(serial) {
                if !Self::is_dead(k) {
                    return Ok(serial);
                }
            }
        }
        if !create {
            return Err(SyscallError::ENOKEY);
        }
        let charge = self.reserve_key(caller)?;
        self.special_rings
            .try_reserve(1)
            .map_err(|_| SyscallError::ENOMEM)?;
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
        if let Some(pos) = self
            .special_rings
            .as_slice()
            .iter()
            .position(|&(ns, sp, ok, _)| ns == user_ns_id && sp == spec && ok == owner_key)
        {
            self.special_rings.as_mut_slice()[pos].3 = serial;
        } else {
            self.special_rings
                .push_reserved((user_ns_id, spec, owner_key, serial))
                .expect("reserved special keyring binding");
        }
        Ok(serial)
    }
}

static KEY_QUOTAS: KeyQuotas = KeyQuotas::new();
static KEYRING_STORE: spin::Mutex<KeyringStore<'static>> =
    spin::Mutex::new(KeyringStore::new(&KEY_QUOTAS));

#[derive(Clone, Copy)]
struct KeyCaller {
    pid: ProcessId,
    tgid: ProcessId,
    user_ns_id: u64,
    uid: u32,
    gid: u32,
    principal: ResourcePrincipal,
    tenant_id: Option<u64>,
    session_keyring: i32,
    is_admin: bool,
}

impl KeyCaller {
    fn snapshot(pid: ProcessId, p: &crate::process::Process) -> Option<Self> {
        // As in resource_owner::resolve_real_host_principal, preserve inherited
        // UID origins and fail closed for unmapped IDs. Both syscall paths use
        // one credential snapshot for access and charging, before store lock.
        let c = p.try_credentials_read()?;
        let (host_uid, _) = c.host_real_ids(&p.user_ns);
        Some(Self {
            pid,
            tgid: p.tgid,
            user_ns_id: p.user_ns.id().raw(),
            uid: c.euid,
            gid: c.egid,
            principal: ResourcePrincipal::real_host_uid(
                host_uid.unwrap_or(UNMAPPED_HOST_UID),
                p.user_ns.is_root(),
            ),
            tenant_id: p.user_ns.ancestor_at_level(1).map(|ns| ns.id().raw()),
            session_keyring: p.session_keyring,
            is_admin: p.user_ns.is_root() && c.has_cap(CAP_SYS_ADMIN),
        })
    }
}

fn current_key_caller() -> Result<KeyCaller, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| KeyCaller::snapshot(pid, &process.lock()))
        .ok_or(SyscallError::ESRCH)?
        .ok_or(SyscallError::EAGAIN)
}

/// N-8: Reclaim thread, process, and unshared session keyrings when a process exits.
pub(crate) fn cleanup_process_keyrings(
    pid: ProcessId,
    tgid: ProcessId,
    last_in_group: bool,
    user_ns_id: u64,
    old_session_keyring: i32,
) {
    if !KEYRING_ANY_CREATED.load(Ordering::Acquire) {
        return;
    }
    let mut store = KEYRING_STORE.lock();
    let mut dirty = false;

    // Release the exiting thread's root binding on its thread keyring without
    // revoking it: if linked into a persistent keyring (e.g. KEY_SPEC_USER_KEYRING)
    // or joined as a session keyring it remains reachable and alive; otherwise
    // `gc_dead_keys` reclaims it.
    if let Some(pos) = store
        .special_rings
        .as_slice()
        .iter()
        .position(|&(ns, sp, ok, _)| {
            ns == user_ns_id && sp == KEY_SPEC_THREAD_KEYRING && ok == pid as u64
        })
    {
        let _ = store.special_rings.remove(pos);
        dirty = true;
    }

    // Release process keyring root binding when the last thread in the thread group exits.
    if last_in_group {
        if let Some(pos) = store
            .special_rings
            .as_slice()
            .iter()
            .position(|&(ns, sp, ok, _)| {
                ns == user_ns_id && sp == KEY_SPEC_PROCESS_KEYRING && ok == tgid as u64
            })
        {
            let _ = store.special_rings.remove(pos);
            dirty = true;
        }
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

fn resolve_ring_serial(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    id: i32,
    create: bool,
) -> Result<(i32, Option<i32>), SyscallError> {
    match id {
        KEY_SPEC_THREAD_KEYRING => Ok((
            store.ensure_special_ring(*caller, id, caller.pid as u64, create)?,
            None,
        )),
        KEY_SPEC_PROCESS_KEYRING => Ok((
            store.ensure_special_ring(*caller, id, caller.tgid as u64, create)?,
            None,
        )),
        KEY_SPEC_SESSION_KEYRING => {
            if caller.session_keyring > 0
                && store
                    .find_key(caller.session_keyring)
                    .is_some_and(|k| !KeyringStore::is_dead(k))
            {
                return Ok((caller.session_keyring, None));
            }
            if !create {
                return Err(SyscallError::ENOKEY);
            }
            let serial = store.create_keyring(*caller, "_ses")?;
            caller.session_keyring = serial;
            // Publish under KEYRING_STORE so concurrent exit/join scans always
            // observe this binding before the lock is released.
            set_caller_session_keyring(caller.pid, serial);
            Ok((serial, None))
        }
        KEY_SPEC_USER_KEYRING | KEY_SPEC_USER_SESSION_KEYRING => Ok((
            store.ensure_special_ring(*caller, id, caller.uid as u64, create)?,
            None,
        )),
        pos if pos > 0 => Ok((pos, None)),
        _ => Err(SyscallError::EINVAL),
    }
}

fn check_key_owner(key: &KernelKey, caller: KeyCaller) -> Result<(), SyscallError> {
    if key.user_ns_id != caller.user_ns_id {
        return Err(SyscallError::ENOKEY);
    }
    if !caller.is_admin && key.owner_uid != caller.uid {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

fn check_key_access(key: &KernelKey, caller: KeyCaller) -> Result<(), SyscallError> {
    if key.revoked {
        return Err(SyscallError::EKEYREVOKED);
    }
    if KeyringStore::is_expired(key) {
        return Err(SyscallError::EKEYEXPIRED);
    }
    check_key_owner(key, caller)
}

/// Authorized link helper shared by `KEYCTL_LINK`, `request_key`, and `KEYCTL_SEARCH`.
fn link_key_into_ring(
    store: &mut KeyringStore,
    caller: &mut KeyCaller,
    key_serial: i32,
    dest_ring_id: i32,
) -> Result<Option<i32>, SyscallError> {
    {
        let k = store.find_key(key_serial).ok_or(SyscallError::ENOKEY)?;
        check_key_access(k, *caller)?;
    }
    let (rserial, new_ses) = resolve_ring_serial(store, caller, dest_ring_id, true)?;
    let ring = store.find_key_mut(rserial).ok_or(SyscallError::ENOKEY)?;
    check_key_access(ring, *caller)?;
    if ring.kind != KeyKind::Keyring {
        return Err(SyscallError::ENOTDIR);
    }
    if !ring.links.as_slice().contains(&key_serial) {
        if ring.links.len() >= KEYRING_MAX_LINKS {
            return Err(SyscallError::ENOMEM);
        }
        ring.links
            .try_push(key_serial)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(new_ses)
}

fn key_caller_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    euid: u32,
    egid: u32,
    cap_sys_admin: bool,
) -> Option<KeyCaller> {
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
        let caller = KeyCaller::snapshot(pid, p)?;
        (caller.tgid == tgid
            && caller.uid == euid
            && caller.gid == egid
            && caller.is_admin == (p.user_ns.is_root() && cap_sys_admin))
            .then_some(caller)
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
    let mut caller = key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin)?;
    let kind = match with_user_path_str(type_ptr, KeyKind::from_name) {
        Ok(k) => k,
        Err(e) => return Some(Err(e)),
    };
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
        let (result, new_ses) = {
            let mut store = KEYRING_STORE.lock();
            let (ring_serial, new_ses) =
                resolve_ring_serial(&mut store, &mut caller, keyring_id, true)?;
            let mut links_stack = [0i32; KEYRING_MAX_LINKS];
            let links_len = {
                let ring = store.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
                check_key_access(ring, caller)?;
                if ring.kind != KeyKind::Keyring {
                    return Err(SyscallError::ENOTDIR);
                }
                let src = ring.links.as_slice();
                let n = src.len().min(KEYRING_MAX_LINKS);
                links_stack[..n].copy_from_slice(&src[..n]);
                n
            };

            for &linked_serial in &links_stack[..links_len] {
                if let Some(existing) = store.find_key_mut(linked_serial) {
                    if existing.kind == kind
                        && existing.description.as_str() == desc_str
                        && !KeyringStore::is_dead(existing)
                    {
                        // N-10: Verify caller owns/has access to the overwritten key.
                        check_key_access(existing, caller)?;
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
                        let s = existing.serial as usize;
                        drop(store);
                        if let Some(ses) = new_ses {
                            set_caller_session_keyring(caller.pid, ses);
                        }
                        return Ok(s);
                    }
                }
            }

            let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, desc_str)
                .map_err(|_| SyscallError::ENOMEM)?;
            let payload = mm::AdmittedVec::try_copy_from_slice(
                mm::HeapClass::CoreProcess,
                &payload_stack[..plen],
            )
            .map_err(|_| SyscallError::ENOMEM)?;
            let serial = store.add_linked_key(caller, ring_serial, kind, desc, payload)?;
            (serial as usize, new_ses)
        };
        if let Some(ses) = new_ses {
            set_caller_session_keyring(caller.pid, ses);
        }
        Ok(result)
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
    let mut caller = current_key_caller()?;
    if plen > KEYRING_MAX_PAYLOAD {
        return Err(SyscallError::EINVAL);
    }
    if plen > 0 && payload_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let kind = with_user_path_str(type_ptr, KeyKind::from_name)?;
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

    let (result, new_ses) = {
        let mut store = KEYRING_STORE.lock();
        let (ring_serial, new_ses) =
            resolve_ring_serial(&mut store, &mut caller, keyring_id, true)?;
        let ring_links = {
            let ring = store.find_key(ring_serial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(ring, caller)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, ring.links.as_slice())
                .map_err(|_| SyscallError::ENOMEM)?
        };

        // If a live key with the same (kind, description) already exists in this ring, update in place.
        for &linked_serial in ring_links.as_slice() {
            if let Some(existing) = store.find_key_mut(linked_serial) {
                if existing.kind == kind
                    && existing.description.as_str() == desc.as_str()
                    && !KeyringStore::is_dead(existing)
                {
                    // N-10: Verify caller owns/has access to the overwritten key.
                    check_key_access(existing, caller)?;
                    existing.payload = payload;
                    let s = existing.serial as usize;
                    drop(store);
                    if let Some(ses) = new_ses {
                        set_caller_session_keyring(caller.pid, ses);
                    }
                    return Ok(s);
                }
            }
        }

        let serial = store.add_linked_key(caller, ring_serial, kind, desc, payload)?;
        (serial as usize, new_ses)
    };
    if let Some(ses) = new_ses {
        set_caller_session_keyring(caller.pid, ses);
    }
    Ok(result)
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
    let mut caller = key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin)?;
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
        let (serial, new_ses) = {
            let mut store = KEYRING_STORE.lock();
            let specs = [
                KEY_SPEC_THREAD_KEYRING,
                KEY_SPEC_PROCESS_KEYRING,
                KEY_SPEC_SESSION_KEYRING,
                KEY_SPEC_USER_KEYRING,
                KEY_SPEC_USER_SESSION_KEYRING,
            ];
            let mut found_serial: Option<i32> = None;
            for &spec in &specs {
                let Ok((ring_serial, _)) =
                    resolve_ring_serial(&mut store, &mut caller, spec, false)
                else {
                    continue;
                };
                let Some(ring) = store.find_key(ring_serial) else {
                    continue;
                };
                if check_key_access(ring, caller).is_err() {
                    continue;
                }
                for &cid in ring.links.as_slice() {
                    if let Some(k) = store.find_key(cid) {
                        if k.kind == kind
                            && k.description.as_str() == desc_str
                            && check_key_access(k, caller).is_ok()
                        {
                            found_serial = Some(cid);
                            break;
                        }
                    }
                }
                if found_serial.is_some() {
                    break;
                }
            }
            let serial = found_serial.ok_or(SyscallError::ENOKEY)?;
            let new_ses = if dest_keyring != 0 {
                link_key_into_ring(&mut store, &mut caller, serial, dest_keyring)?
            } else {
                None
            };
            (serial, new_ses)
        };
        if let Some(ses) = new_ses {
            set_caller_session_keyring(caller.pid, ses);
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
    let mut caller = current_key_caller()?;
    let kind = with_user_path_str(type_ptr, KeyKind::from_name)?;
    let desc = with_user_path_str(desc_ptr, |d| {
        mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, d)
            .map_err(|_| SyscallError::ENOMEM)
    })?;
    if !callout_info.is_null() {
        let _ = with_user_path_str(callout_info, |_| Ok(()))?;
    }

    let (serial, new_ses) = {
        let mut store = KEYRING_STORE.lock();
        let specs = [
            KEY_SPEC_THREAD_KEYRING,
            KEY_SPEC_PROCESS_KEYRING,
            KEY_SPEC_SESSION_KEYRING,
            KEY_SPEC_USER_KEYRING,
            KEY_SPEC_USER_SESSION_KEYRING,
        ];
        let mut found_serial: Option<i32> = None;
        for &spec in &specs {
            let Ok((ring_serial, _)) = resolve_ring_serial(&mut store, &mut caller, spec, false)
            else {
                continue;
            };
            let Some(ring) = store.find_key(ring_serial) else {
                continue;
            };
            if check_key_access(ring, caller).is_err() {
                continue;
            }
            for &cid in ring.links.as_slice() {
                if let Some(k) = store.find_key(cid) {
                    if k.kind == kind
                        && k.description.as_str() == desc.as_str()
                        && check_key_access(k, caller).is_ok()
                    {
                        found_serial = Some(cid);
                        break;
                    }
                }
            }
            if found_serial.is_some() {
                break;
            }
        }
        let serial = found_serial.ok_or(SyscallError::ENOKEY)?;
        let new_ses = if dest_keyring != 0 {
            link_key_into_ring(&mut store, &mut caller, serial, dest_keyring)?
        } else {
            None
        };
        (serial, new_ses)
    };
    if let Some(ses) = new_ses {
        set_caller_session_keyring(caller.pid, ses);
    }
    Ok(serial as usize)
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
    if buflen > 0 && buf_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let mut caller = key_caller_fast_on_cpu(cpu, pid, tgid, euid, egid, cap_sys_admin)?;
    let mut stack = [0u8; 512];
    let copied = {
        let mut store = KEYRING_STORE.lock();
        let (serial, _) = match resolve_ring_serial(&mut store, &mut caller, id, false) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let Some(key) = store.find_key(serial) else {
            return Some(Err(SyscallError::ENOKEY));
        };
        if let Err(e) = check_key_access(key, caller) {
            return Some(Err(e));
        }
        if key.kind == KeyKind::Logon {
            return Some(Err(SyscallError::EACCES));
        }
        if key.kind == KeyKind::Keyring {
            return None;
        }
        let total = key.payload.len();
        if total > stack.len() {
            return None;
        }
        let n = if !buf_ptr.is_null() && buflen > 0 {
            buflen.min(total)
        } else {
            0
        };
        if n > 0 {
            stack[..n].copy_from_slice(&key.payload.as_slice()[..n]);
        }
        (total, n)
    };
    let (total, n) = copied;
    if n > 0 {
        if let Err(e) = copy_to_user(buf_ptr, &stack[..n]) {
            return Some(Err(e));
        }
    }
    Some(Ok(total))
}

impl KernelKey<'_> {
    fn chown(
        &mut self,
        caller: KeyCaller,
        owner: Option<(u32, ResourcePrincipal)>,
        group: Option<u32>,
        ns_sys_admin: bool,
        in_target_group: bool,
    ) -> SyscallResult {
        if KeyringStore::is_dead(self) {
            return Err(SyscallError::EKEYREVOKED);
        }
        check_key_owner(self, caller)?;
        let changed_owner = owner.filter(|&(uid, _)| uid != self.owner_uid);
        if !ns_sys_admin
            && (changed_owner.is_some()
                || (group.is_some_and(|gid| gid != self.owner_gid) && !in_target_group))
        {
            return Err(SyscallError::EACCES);
        }
        if let Some((uid, principal)) = changed_owner {
            // The tenant guard stays pinned. No fallible work remains after
            // the ledger transaction, so owner, group and charge change together.
            if let Err(err) = self.charge.owner.try_transfer(principal, KEY_POLICY) {
                return match err {
                    LedgerError::OutOfMemory => Err(SyscallError::ENOMEM),
                    LedgerError::TransferNotAllowed => Err(SyscallError::EPERM),
                    _ => Err(SyscallError::EDQUOT),
                };
            }
            self.owner_uid = uid;
        }
        if let Some(gid) = group {
            self.owner_gid = gid;
        }
        Ok(0)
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
    let mut caller = current_key_caller()?;
    match option {
        KEYCTL_GET_KEYRING_ID => {
            let id = arg2 as i32;
            let create = arg3 != 0;
            let (serial, new_ses) = {
                let mut store = KEYRING_STORE.lock();
                resolve_ring_serial(&mut store, &mut caller, id, create)?
            };
            if let Some(ses) = new_ses {
                set_caller_session_keyring(caller.pid, ses);
            }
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
                    mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, n)
                        .map_err(|_| SyscallError::ENOMEM)
                })?)
            };
            let serial = {
                let mut store = KEYRING_STORE.lock();
                let serial = if let Some(ref name) = req_name {
                    // Join existing accessible named keyring if present; otherwise create it.
                    let existing = store
                        .keys
                        .as_slice()
                        .iter()
                        .find(|k| {
                            k.kind == KeyKind::Keyring
                                && k.user_ns_id == caller.user_ns_id
                                && k.description.as_str() == name.as_str()
                                && !KeyringStore::is_dead(k)
                        })
                        .map(|k| (k.serial, check_key_access(k, caller)));
                    match existing {
                        Some((s, Ok(()))) => {
                            if let Some(k) = store.find_key_mut(s) {
                                k.is_root = true;
                            }
                            s
                        }
                        Some((_, Err(e))) => return Err(e),
                        None => store.create_keyring(caller, name.as_str())?,
                    }
                } else {
                    // NULL name: always create a fresh anonymous session keyring.
                    store.create_keyring(caller, "_ses")?
                };
                // Publish `proc.session_keyring` AND check/release the displaced
                // session keyring atomically under KEYRING_STORE (lock order:
                // KEYRING_STORE -> PROCESS_TABLE -> PCB) so a concurrent join
                // or exit cannot race with `gc_dead_keys`.
                let prev_session = swap_caller_session_keyring(caller.pid, serial)
                    .unwrap_or(caller.session_keyring);
                if prev_session > 0
                    && prev_session != serial
                    && !crate::process::any_live_process_uses_session_keyring(
                        prev_session,
                        caller.pid,
                    )
                {
                    if let Some(k) = store.find_key_mut(prev_session) {
                        k.is_root = false;
                    }
                    store.gc_dead_keys();
                }
                serial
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
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(key, caller)?;
            if key.kind == KeyKind::Keyring {
                return Err(SyscallError::EOPNOTSUPP);
            }
            key.payload = payload;
            Ok(0)
        }
        KEYCTL_REVOKE => {
            let id = arg2 as i32;
            let mut store = KEYRING_STORE.lock();
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(key, caller)?;
            key.revoked = true;
            Ok(0)
        }
        KEYCTL_CHOWN => {
            let id = arg2 as i32;
            let new_uid = arg3 as i32;
            let new_gid = arg4 as i32;
            if new_uid < -1 || new_gid < -1 {
                return Err(SyscallError::EINVAL);
            }
            // Validate UID/GID mappings in caller's user namespace and snapshot
            // caller capabilities/groups BEFORE locking KEYRING_STORE.
            let (ns_sys_admin, in_target_group, owner) = crate::process::with_process_ref(
                caller.pid,
                |process| -> Result<_, SyscallError> {
                    let p = process.lock();
                    if p.user_ns.id().raw() != caller.user_ns_id {
                        return Err(SyscallError::EAGAIN);
                    }
                    let owner = if new_uid != -1 {
                        let uid = new_uid as u32;
                        let host_uid =
                            p.user_ns.map_uid_from_ns(uid).ok_or(SyscallError::EINVAL)?;
                        Some((
                            uid,
                            ResourcePrincipal::real_host_uid(host_uid, p.user_ns.is_root()),
                        ))
                    } else {
                        None
                    };
                    if new_gid != -1 && p.user_ns.map_gid_from_ns(new_gid as u32).is_none() {
                        return Err(SyscallError::EINVAL);
                    }
                    let c_arc = p.shared_credentials();
                    let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                    let ns_admin = c.has_cap(CAP_SYS_ADMIN);
                    if c.euid != caller.uid || caller.is_admin != (p.user_ns.is_root() && ns_admin)
                    {
                        return Err(SyscallError::EAGAIN);
                    }
                    let in_grp = new_gid == -1
                        || (new_gid as u32) == c.egid
                        || c.supplementary_groups
                            .as_slice()
                            .contains(&(new_gid as u32));
                    Ok((ns_admin, in_grp, owner))
                },
            )
            .ok_or(SyscallError::ESRCH)??;
            let mut store = KEYRING_STORE.lock();
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            key.chown(
                caller,
                owner,
                (new_gid != -1).then_some(new_gid as u32),
                ns_sys_admin,
                in_target_group,
            )
        }
        KEYCTL_SETPERM => {
            const KEY_PERM_VALID_MASK: u32 = 0x3f3f_3f3f;
            let id = arg2 as i32;
            let perm = arg3 as u32;
            if (perm & !KEY_PERM_VALID_MASK) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut store = KEYRING_STORE.lock();
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            if KeyringStore::is_dead(key) {
                return Err(SyscallError::EKEYREVOKED);
            }
            check_key_owner(key, caller)?;
            key.perm = perm;
            Ok(0)
        }
        KEYCTL_DESCRIBE => {
            let id = arg2 as i32;
            let buf_ptr = arg3 as *mut u8;
            let buflen = arg4;
            if buflen > 0 && buf_ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let desc_buf = {
                let mut store = KEYRING_STORE.lock();
                let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
                let key = store.find_key(serial).ok_or(SyscallError::ENOKEY)?;
                check_key_access(key, caller)?;
                let mut s = mm::AdmittedString::new(mm::HeapClass::CoreProcess);
                let _ = s.try_push_str(key.kind.as_str());
                let _ = s.try_push_str(";");
                let formatted = alloc::format!(
                    "{};{};{:08x};{}",
                    key.owner_uid,
                    key.owner_gid,
                    key.perm,
                    key.description.as_str()
                );
                s.try_push_str(&formatted)
                    .map_err(|_| SyscallError::ENOMEM)?;
                s
            };
            let bytes = desc_buf.as_str().as_bytes();
            let total = bytes.len() + 1;
            if !buf_ptr.is_null() && buflen >= total {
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
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let ring = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(ring, caller)?;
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
            let new_ses = {
                let mut store = KEYRING_STORE.lock();
                let (kserial, _) = resolve_ring_serial(&mut store, &mut caller, key_id, false)?;
                link_key_into_ring(&mut store, &mut caller, kserial, ring_id)?
            };
            if let Some(ses) = new_ses {
                set_caller_session_keyring(caller.pid, ses);
            }
            Ok(0)
        }
        KEYCTL_UNLINK => {
            let key_id = arg2 as i32;
            let ring_id = arg3 as i32;
            let mut store = KEYRING_STORE.lock();
            let (kserial, _) = resolve_ring_serial(&mut store, &mut caller, key_id, false)?;
            let (rserial, _) = resolve_ring_serial(&mut store, &mut caller, ring_id, false)?;
            let ring = store.find_key_mut(rserial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(ring, caller)?;
            if ring.kind != KeyKind::Keyring {
                return Err(SyscallError::ENOTDIR);
            }
            let Some(pos) = ring.links.as_slice().iter().position(|&s| s == kserial) else {
                return Err(SyscallError::ENOKEY);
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
            let (serial, new_ses) = {
                let mut store = KEYRING_STORE.lock();
                let (rserial, _) = resolve_ring_serial(&mut store, &mut caller, ring_id, false)?;
                let links = {
                    let ring = store.find_key(rserial).ok_or(SyscallError::ENOKEY)?;
                    check_key_access(ring, caller)?;
                    if ring.kind != KeyKind::Keyring {
                        return Err(SyscallError::ENOTDIR);
                    }
                    mm::AdmittedVec::try_copy_from_slice(
                        mm::HeapClass::CoreProcess,
                        ring.links.as_slice(),
                    )
                    .map_err(|_| SyscallError::ENOMEM)?
                };
                let mut found = None;
                for &cid in links.as_slice() {
                    if let Some(k) = store.find_key(cid) {
                        if k.kind == kind
                            && k.description.as_str() == desc.as_str()
                            && check_key_access(k, caller).is_ok()
                        {
                            found = Some(cid);
                            break;
                        }
                    }
                }
                let serial = found.ok_or(SyscallError::ENOKEY)?;
                let new_ses = if dest_ring != 0 {
                    link_key_into_ring(&mut store, &mut caller, serial, dest_ring)?
                } else {
                    None
                };
                (serial, new_ses)
            };
            if let Some(ses) = new_ses {
                set_caller_session_keyring(caller.pid, ses);
            }
            Ok(serial as usize)
        }
        KEYCTL_READ => {
            let id = arg2 as i32;
            let buf_ptr = arg3 as *mut u8;
            let buflen = arg4;
            if buflen > 0 && buf_ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let data = {
                let mut store = KEYRING_STORE.lock();
                let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
                let key = store.find_key(serial).ok_or(SyscallError::ENOKEY)?;
                check_key_access(key, caller)?;
                if key.kind == KeyKind::Logon {
                    return Err(SyscallError::EACCES);
                }
                if key.kind == KeyKind::Keyring {
                    let mut raw = mm::AdmittedVec::try_zeroed(
                        mm::HeapClass::CoreProcess,
                        key.links.len() * 4,
                    )
                    .map_err(|_| SyscallError::ENOMEM)?;
                    for (i, &s) in key.links.as_slice().iter().enumerate() {
                        raw.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&s.to_ne_bytes());
                    }
                    raw
                } else {
                    mm::AdmittedVec::try_copy_from_slice(
                        mm::HeapClass::CoreProcess,
                        key.payload.as_slice(),
                    )
                    .map_err(|_| SyscallError::ENOMEM)?
                }
            };
            let total = data.len();
            if !buf_ptr.is_null() && buflen > 0 && total > 0 {
                let n = buflen.min(total);
                copy_to_user(buf_ptr, &data.as_slice()[..n])?;
            }
            Ok(total)
        }
        KEYCTL_SET_TIMEOUT => {
            let id = arg2 as i32;
            let timeout_sec = arg3 as u64;
            let mut store = KEYRING_STORE.lock();
            let (serial, _) = resolve_ring_serial(&mut store, &mut caller, id, false)?;
            let key = store.find_key_mut(serial).ok_or(SyscallError::ENOKEY)?;
            check_key_access(key, caller)?;
            key.expiry_ns = if timeout_sec == 0 {
                None
            } else {
                Some(
                    crate::time::monotonic_ns()
                        .saturating_add(timeout_sec.saturating_mul(1_000_000_000)),
                )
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
                    resolve_ring_serial(&mut store, &mut caller, id, false)?.0
                };
                let pos = store
                    .keys
                    .as_slice()
                    .iter()
                    .position(|k| k.serial == serial)
                    .ok_or(SyscallError::ENOKEY)?;
                // Allow invalidating already-revoked or expired keys so quota can always be reclaimed.
                check_key_owner(&store.keys.as_slice()[pos], caller)?;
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

    fn key_caller(ns: u64, uid: u32) -> KeyCaller {
        KeyCaller {
            pid: 500,
            tgid: 500,
            user_ns_id: ns,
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
        let key = store.create_keyring(a, "source").unwrap();
        for _ in 1..KEYRING_MAX_KEYS_PER_UID {
            store.create_keyring(a, "a").unwrap();
        }
        assert_eq!(store.create_keyring(a, "full"), Err(SyscallError::ENOMEM));
        // A different namespace does not grant the same host UID more keys.
        assert!(store.create_keyring(key_caller(8, a.uid), "alias").is_err());
        for _ in 0..KEYRING_MAX_KEYS_PER_UID {
            store.create_keyring(b, "b").unwrap();
        }
        let limit = KEYRING_MAX_KEYS_PER_UID as u64;
        let target = Some((b.uid, b.principal));
        let source = store.find_key_mut(key).unwrap();
        // A owns a full share. Requesting the existing owner is still a no-op.
        assert_eq!(
            source.chown(a, Some((a.uid, a.principal)), None, false, false),
            Ok(0)
        );
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit);
        assert_eq!(source.charge.owner.principal(), a.principal);
        let result = source.chown(a, target, Some(b.gid), true, false);
        assert_eq!(result, Err(SyscallError::EDQUOT));
        assert_eq!((source.owner_uid, source.owner_gid), (a.uid, a.gid));
        assert_eq!(source.charge.owner.principal(), a.principal);
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit);
        assert_eq!(quotas.owners.owner_used(b.principal.owner), limit);
        assert_eq!(quotas.owners.global_used(), 2 * limit);
        assert_eq!(quotas.tenants.global_used(), 2 * limit);

        store.keys.pop().unwrap();
        let source = store.find_key_mut(key).unwrap();
        assert_eq!(source.chown(a, target, Some(b.gid), true, false), Ok(0));
        assert_eq!((source.owner_uid, source.owner_gid), (b.uid, b.gid));
        assert_eq!(quotas.owners.owner_used(a.principal.owner), limit - 1);
        assert_eq!(quotas.owners.owner_used(b.principal.owner), limit);
        assert_eq!(quotas.tenants.global_used(), 2 * limit - 1);
        store.create_keyring(a, "freed").unwrap();
        assert!(store.create_keyring(b, "full").is_err());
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
        store.create_keyring(key_caller(7, 101), "last").unwrap();
        let child = KeyCaller {
            tenant_id: Some(7),
            ..key_caller(9, 102)
        };
        assert!(store.create_keyring(child, "descendant").is_err());
        assert_eq!(quotas.owners.owner_used(child.principal.owner), 0);
        assert_eq!(quotas.owners.global_used(), 1);
        store.create_keyring(key_caller(8, 102), "other").unwrap();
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
            .create_keyring(key_caller(0, 1000), "ordinary")
            .is_err());
        assert!(store
            .create_keyring(key_caller(7, 0), "nested root")
            .is_err());
        let unmapped = KeyCaller {
            principal: ResourcePrincipal::real_host_uid(UNMAPPED_HOST_UID, false),
            ..key_caller(7, 0)
        };
        assert!(!unmapped.principal.eligible_for_root_reserve());
        assert!(matches!(
            quotas.reserve(unmapped),
            Err(LedgerError::RootReserveProtected)
        ));
        let root = key_caller(0, 0);
        for _ in 0..KEYRING_ROOT_RESERVE {
            store.create_keyring(root, "root").unwrap();
        }
        assert_eq!(quotas.owners.global_used(), KEYRING_MAX_KEYS as u64);
        assert!(store.create_keyring(root, "full").is_err());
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
            store.create_keyring(caller, "unmapped").unwrap();
        }
        let other = KeyCaller {
            principal: unmapped,
            ..key_caller(8, 1000)
        };
        assert!(matches!(
            quotas.reserve(other),
            Err(LedgerError::OwnerQuotaExceeded)
        ));
        assert_eq!(
            quotas.owners.owner_used(unmapped.owner),
            KEYRING_MAX_KEYS_PER_UID as u64
        );
        store.create_keyring(key_caller(0, 0), "root").unwrap();
    }

    #[test]
    fn keyring_serial_wrap_skips_inherited_session_after_gc() {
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
            assert_eq!(store.create_keyring(parent, "occupied"), Ok(serial));
        }
        let old = store.create_keyring(parent, "session").unwrap();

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
        assert_eq!(store.create_keyring(parent, "max"), Ok(i32::MAX));
        let replacement = store.create_keyring(parent, "unrelated").unwrap();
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
        assert_eq!(store.create_keyring(parent, "reusable"), Ok(old));
    }

    #[test]
    fn keyring_serial_wrap_skips_live_keys_and_preserves_gc_order() {
        mm::publish_heap_budgets();
        let quotas = KeyQuotas::new();
        let mut store = KeyringStore::new(&quotas);
        let caller = key_caller(0, 1000);
        assert_eq!(store.create_keyring(caller, "live"), Ok(1));
        assert_eq!(store.create_keyring(caller, "second"), Ok(2));
        assert_eq!(store.create_keyring(caller, "third"), Ok(3));
        store.set_next_serial(i32::MAX - 1);
        assert_eq!(store.create_keyring(caller, "high"), Ok(i32::MAX - 1));
        assert_eq!(store.create_keyring(caller, "max"), Ok(i32::MAX));
        let desc = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, "wrapped").unwrap();
        let payload = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        assert_eq!(
            store.add_linked_key(caller, i32::MAX, KeyKind::User, desc, payload),
            Ok(4)
        );
        assert_eq!(store.create_keyring(caller, "next"), Ok(5));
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
            .ensure_special_ring(owner, KEY_SPEC_USER_KEYRING, u64::from(owner.uid), true)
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
                .add_linked_key(owner, root_ring, KeyKind::User, desc, payload)
                .expect("create linked key");
        }

        assert_eq!(
            store.create_keyring(owner, "full"),
            Err(SyscallError::ENOMEM)
        );
        assert!(store.create_keyring(other, "other").is_ok());

        // N-10: Non-owner cannot overwrite owner's key (`check_key_access` -> EACCES).
        let existing = store.find_key(last_serial).expect("last key exists");
        assert_eq!(check_key_access(existing, other), Err(SyscallError::EACCES));
        assert!(check_key_access(existing, owner).is_ok());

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
            *serial = store.create_keyring(owner, "chain").unwrap();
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
        assert!(store.reserve_key(owner).is_ok());

        // Review fix #3: A process keyring linked into KEY_SPEC_USER_KEYRING must
        // survive when its creating process drops its special_rings binding, while
        // an unlinked process keyring IS reclaimed on GC.
        let linked_proc_ring = store
            .ensure_special_ring(owner, KEY_SPEC_PROCESS_KEYRING, 9001, true)
            .expect("linked proc ring");
        let unlinked_proc_ring = store
            .ensure_special_ring(owner, KEY_SPEC_PROCESS_KEYRING, 9002, true)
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
            .create_keyring(owner, "_ses")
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
}
