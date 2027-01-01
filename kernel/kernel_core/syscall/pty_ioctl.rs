//! Syscall `ioctl(2)` dispatcher for pseudo-terminal (PTY) master and slave FDs.

use super::*;
use crate::pty::{
    self, WinSize, FIONREAD, TCFLSH, TCGETS, TCSBRK, TCSETS, TCSETSF, TCSETSW, TCXONC, TIOCGPGRP,
    TIOCGPTLCK, TIOCGPTN, TIOCGPTPEER, TIOCGSID, TIOCGWINSZ, TIOCNOTTY, TIOCOUTQ, TIOCSCTTY,
    TIOCSPGRP, TIOCSPTLCK, TIOCSWINSZ,
};

/// Resolve a PTY endpoint reference under ONE `Process` lock without cloning
/// any `Arc<PtyPair>`, returning `None` for non-PTY file descriptors.
fn lookup_pty_endpoint(fd: i32) -> Result<Option<pty::PtyEndpointRef>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process_arc| {
        let proc = process_arc.lock();
        let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        Ok(descriptor.pty_endpoint())
    })
    .ok_or(SyscallError::ESRCH)?
}

/// Dispatch PTY/TTY `ioctl(2)` commands on a PTY master or slave descriptor.
/// Returns `None` if `fd` is not a PTY descriptor (so `sys_ioctl` falls through
/// to console TTY / generic handling).
pub(super) fn try_pty_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    let ep = match lookup_pty_endpoint(fd) {
        Ok(Some(ep)) => ep,
        Ok(None) => return None,
        Err(err) => return Some(Err(err)),
    };

    Some(dispatch_pty_ioctl(ep, cmd, arg))
}

fn dispatch_pty_ioctl(ep: pty::PtyEndpointRef, cmd: u64, arg: u64) -> SyscallResult {
    // Linux `ioctl(2)` takes `unsigned int cmd`; musl's `int ioctl(int, int, ...)`
    // sign-extends `_IOR`/`_IOWR` commands (bit 31 set, e.g. `TIOCGPTN`).
    let cmd = (cmd as u32) as u64;
    let pair = pty::get_pty_by_generation(ep.generation).ok_or(SyscallError::EIO)?;
    // Fail revoked slaves before job control or usercopy. Mutations recheck
    // under the pair lock in case vhangup races the copy.
    pair.check_endpoint(ep)?;

    match cmd {
        TIOCGPTN => {
            if !ep.is_master {
                return Err(SyscallError::ENOTTY);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let ptn = pair.index();
            copy_to_user(arg as *mut u8, &ptn.to_ne_bytes())?;
            Ok(0)
        }
        TIOCSPTLCK => {
            if !ep.is_master {
                return Err(SyscallError::EINVAL);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, arg as *const u8)?;
            let locked = i32::from_ne_bytes(raw) != 0;
            pair.set_locked(locked);
            Ok(0)
        }
        TIOCGPTLCK => {
            if !ep.is_master {
                return Err(SyscallError::EINVAL);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let locked: i32 = if pair.is_locked() { 1 } else { 0 };
            copy_to_user(arg as *mut u8, &locked.to_ne_bytes())?;
            Ok(0)
        }
        TCGETS => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let termios = pair.get_termios_bytes();
            copy_to_user(arg as *mut u8, &termios)?;
            Ok(0)
        }
        TCSETS | TCSETSW | TCSETSF => {
            if !ep.is_master {
                pair.check_slave_job_control(false)?;
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut termios_buf = [0u8; crate::tty::TERMIOS_SIZE];
            copy_from_user(&mut termios_buf, arg as *const u8)?;
            pair.set_termios_bytes(ep, &termios_buf, cmd == TCSETSF)?;
            Ok(0)
        }
        crate::pty::TCGETS2 => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let termios2 = pair.get_termios2_bytes();
            copy_to_user(arg as *mut u8, &termios2)?;
            Ok(0)
        }
        crate::pty::TCSETS2 | crate::pty::TCSETSW2 | crate::pty::TCSETSF2 => {
            if !ep.is_master {
                pair.check_slave_job_control(false)?;
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut termios2_buf = [0u8; crate::tty::TERMIOS2_SIZE];
            copy_from_user(&mut termios2_buf, arg as *const u8)?;
            pair.set_termios2_bytes(ep, &termios2_buf, cmd == crate::pty::TCSETSF2)?;
            Ok(0)
        }
        TCSBRK => {
            if !ep.is_master {
                pair.check_slave_job_control(false)?;
            }
            pair.drain_output(ep)?;
            Ok(0)
        }
        TCXONC => {
            if !ep.is_master {
                pair.check_slave_job_control(false)?;
            }
            pair.flow_control(ep, arg)?;
            Ok(0)
        }
        TCFLSH => {
            if !ep.is_master {
                pair.check_slave_job_control(false)?;
            }
            pair.flush_queues(ep, arg)?;
            Ok(0)
        }
        TIOCOUTQ => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let queued = pair.output_queue_bytes(ep).min(i32::MAX as usize) as i32;
            copy_to_user(arg as *mut u8, &queued.to_ne_bytes())?;
            Ok(0)
        }
        TIOCGPTPEER => {
            if !ep.is_master {
                return Err(SyscallError::ENOTTY);
            }
            let (open_flags, cloexec) = pty::parse_peer_open_flags(arg)?;
            if pair.is_locked() {
                return Err(SyscallError::EIO);
            }
            const O_NOCTTY: u32 = 0o400;
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let fd_reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;
            let descriptor = pty::open_slave_peer_descriptor(
                pair.devpts_instance(),
                pair.index(),
                ep.generation,
                open_flags,
            )?;
            let slave_ep = descriptor.pty_endpoint();
            let new_fd = match fd_reservation.install(descriptor) {
                Ok(fd) => fd,
                Err(_) => return Err(SyscallError::EMFILE),
            };
            if let Some(slave_ref) = slave_ep {
                if (open_flags & O_NOCTTY) == 0 {
                    pty::maybe_auto_attach_ctty_by_ref(slave_ref);
                }
            }
            Ok(new_fd as usize)
        }
        TIOCGWINSZ => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let ws_bytes = pair.get_winsize().to_bytes();
            copy_to_user(arg as *mut u8, &ws_bytes)?;
            Ok(0)
        }
        TIOCSWINSZ => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut ws_buf = [0u8; 8];
            copy_from_user(&mut ws_buf, arg as *const u8)?;
            let next = WinSize::from_bytes(&ws_buf);
            pair.set_winsize(ep, next)?;
            Ok(0)
        }
        FIONREAD => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let avail = pair.readable_bytes(ep).min(i32::MAX as usize) as i32;
            copy_to_user(arg as *mut u8, &avail.to_ne_bytes())?;
            Ok(0)
        }
        TIOCSCTTY => {
            if ep.is_master {
                return Err(SyscallError::EPERM);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (tgid, sid, job, ctty_raw) = {
                let p = proc_arc.lock();
                (
                    p.tgid,
                    p.thread_group.sid(),
                    p.thread_group.job(),
                    p.thread_group.ctty_raw(),
                )
            };
            if tgid != sid {
                return Err(SyscallError::EPERM);
            }
            if ctty_raw == ep.generation && pair.session_sid() == Some(sid) {
                return Ok(0);
            }
            if ctty_raw != 0 {
                return Err(SyscallError::EPERM);
            }
            let steal = arg == 1;
            let privileged = super::ns::caller_has_root_ns_admin();
            let displaced_sid = pair.attach_session(ep, job, steal, privileged)?;
            // Clear displaced session's ctty before checking our own CAS so a steal
            // rollback never leaves the displaced session wedged with stale ctty.
            if let Some(old_sid) = displaced_sid {
                crate::process::clear_session_ctty(old_sid, ep.generation);
            }
            let claim = proc_arc
                .lock()
                .thread_group
                .try_claim_ctty_pty(ep.generation);
            match claim {
                Ok(()) => Ok(0),
                Err(existing) if existing == ep.generation => Ok(0),
                Err(_) => {
                    // Another thread in this session leader bound a DIFFERENT ctty concurrently.
                    let _ = pair.detach_session(ep, job);
                    Err(SyscallError::EPERM)
                }
            }
        }
        TIOCNOTTY => {
            if ep.is_master {
                return Err(SyscallError::ENOTTY);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (tgid, job, ctty_pty) = {
                let p = proc_arc.lock();
                (p.tgid, p.thread_group.job(), p.thread_group.ctty_pty_gen())
            };
            let sid = job.sid;
            if ctty_pty != Some(ep.generation) || pair.session_sid() != Some(sid) {
                return Err(SyscallError::ENOTTY);
            }
            proc_arc
                .lock()
                .thread_group
                .clear_ctty_if_matches(ep.generation);
            if tgid == sid {
                let old_fg = pair.detach_session(ep, job);
                crate::process::clear_session_ctty(sid, ep.generation);
                if let Some(old_fg) = old_fg {
                    crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGHUP);
                    crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGCONT);
                }
            }
            Ok(0)
        }
        TIOCGPGRP => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (sid, ctty_pty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.sid(),
                    p.thread_group.ctty_pty_gen(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            let (tty_sid, fg_global) = pair.fg_pgid();
            if ep.is_master {
                if tty_sid.is_none() {
                    return Err(SyscallError::ENOTTY);
                }
            } else if ctty_pty != Some(ep.generation) || tty_sid != Some(sid) {
                return Err(SyscallError::ENOTTY);
            }
            let fg_view = match owning_ns {
                Some(ns) if ns.is_root() => fg_global as i32,
                Some(ns) => ns.lookup_ns_pid(fg_global).unwrap_or(0) as i32,
                None => fg_global as i32,
            };
            copy_to_user(arg as *mut u8, &fg_view.to_ne_bytes())?;
            Ok(0)
        }
        TIOCSPGRP => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            if ep.is_master {
                return Err(SyscallError::ENOTTY);
            }
            pair.check_slave_job_control(false)?;
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, arg as *const u8)?;
            let req_pgid = i32::from_ne_bytes(raw);
            if req_pgid <= 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (caller, ctty_pty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.job(),
                    p.thread_group.ctty_pty_gen(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            if ctty_pty != Some(ep.generation) || pair.session_sid() != Some(caller.sid) {
                return Err(SyscallError::ENOTTY);
            }
            let target_global_pgid = match owning_ns {
                Some(ns) if ns.is_root() => req_pgid as ProcessId,
                Some(ns) => {
                    crate::pid_namespace::resolve_pid_in_namespace(&ns, req_pgid as ProcessId)
                        .ok_or(SyscallError::EPERM)?
                }
                None => req_pgid as ProcessId,
            };
            let target = crate::process::job_in_session(target_global_pgid, caller)
                .ok_or(SyscallError::EPERM)?;
            pair.set_fg_pgid(ep, caller, target)?;
            Ok(0)
        }
        TIOCGSID => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (sid, ctty_pty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.sid(),
                    p.thread_group.ctty_pty_gen(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            let tty_sid = pair.session_sid().ok_or(SyscallError::ENOTTY)?;
            if !ep.is_master && (ctty_pty != Some(ep.generation) || tty_sid != sid) {
                return Err(SyscallError::ENOTTY);
            }
            let view_sid = match owning_ns {
                Some(ns) if ns.is_root() => tty_sid as i32,
                Some(ns) => ns.lookup_ns_pid(tty_sid).unwrap_or(0) as i32,
                None => tty_sid as i32,
            };
            copy_to_user(arg as *mut u8, &view_sid.to_ne_bytes())?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiocgptpeer_validates_full_ioctl_word_before_narrowing() {
        for access in 0..=2 {
            for flags in [0, 0o400, 0o4000, 0o4400] {
                let status = access | flags;
                for cloexec in [false, true] {
                    let raw = u64::from(status) | if cloexec { 0o2000000 } else { 0 };
                    assert_eq!(pty::parse_peer_open_flags(raw), Ok((status, cloexec)));
                }
            }
        }
        let _serial = pty::PTY_TEST_SERIAL.lock();
        let master = pty::allocate_pty(0, 0).unwrap();
        let peer = |flags| dispatch_pty_ioctl(master.endpoint_ref(), TIOCGPTPEER, flags);
        // The locked pair produces EIO only after the full word passes validation.
        assert_eq!(peer(0), Err(SyscallError::EIO));
        for flags in [3, 0o2004403, 0o100, 0o1000, 1 << 31, 1 << 32, 1 << 63] {
            assert_eq!(peer(flags), Err(SyscallError::EINVAL));
        }
    }
}
