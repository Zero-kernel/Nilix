//! `inotify_*` (253, 254, 255, 294) and `fanotify_*` (300, 301) syscall handlers.

use super::*;
use crate::fs_notify::{
    self, FAN_CLOEXEC, FAN_MARK_DONT_FOLLOW, FAN_MARK_FLUSH, FAN_MARK_ONLYDIR,
    FAN_VALID_INIT_FLAGS, FAN_VALID_MARK_FLAGS, IN_CLOEXEC, IN_DONT_FOLLOW, IN_ONLYDIR,
    IN_VALID_INIT_FLAGS,
};

const CAP_SYS_ADMIN_NOTIFY: u32 = 21;

/// Fast-leaf `inotify_init1(flags)` (253 / 294) using single-lock `files_ptr`
/// FD installation when in the root cgroup.
#[inline(never)]
pub(super) fn sys_inotify_init1_fast_on_cpu(
    flags: i32,
    files_ptr: usize,
    rlim_nofile_cur: u32,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    let flags_u32 = flags as u32;
    if (flags_u32 & !IN_VALID_INIT_FLAGS) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0 || cgroup_id != 0 {
        return None;
    }
    let cloexec = (flags_u32 & IN_CLOEXEC) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let id = match fs_notify::create_inotify(flags_u32) {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    let desc = descriptor.finalize(InotifyFile::new_detached(id));
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let res = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.allocate_fd_no_cap_fast(desc, cloexec, limit)
        })
    };
    match res {
        Ok(fd) => Some(Ok(fd as usize)),
        Err(rejected) => {
            drop(rejected);
            Some(Err(SyscallError::EMFILE))
        }
    }
}

/// inotify_init(253) - create an inotify instance with default flags (0).
pub(super) fn sys_inotify_init() -> SyscallResult {
    sys_inotify_init1(0)
}

/// inotify_init1(294) - create an inotify instance with `IN_NONBLOCK | IN_CLOEXEC`.
pub(super) fn sys_inotify_init1(flags: i32) -> SyscallResult {
    let flags_u32 = flags as u32;
    if (flags_u32 & !IN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let cloexec = (flags_u32 & IN_CLOEXEC) != 0;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;
    let id = fs_notify::create_inotify(flags_u32)?;
    let desc = descriptor.finalize(InotifyFile::new_detached(id));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => {
            fs_notify::close_inotify(id);
            return Err(SyscallError::EMFILE);
        }
    };
    Ok(fd as usize)
}

/// inotify_add_watch(254) - add or modify a watch on an inotify instance.
pub(super) fn sys_inotify_add_watch(fd: i32, pathname: *const u8, mask: u32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let inotify_id =
        crate::process::with_process_ref(pid, |process| -> Result<u64, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let inotify_file = fd_obj
                .as_any()
                .downcast_ref::<InotifyFile>()
                .ok_or(SyscallError::EINVAL)?;
            Ok(inotify_file.inotify_id)
        })
        .ok_or(SyscallError::ESRCH)??;

    let inst = fs_notify::get_inotify(inotify_id).ok_or(SyscallError::EBADF)?;
    let follow = (mask & IN_DONT_FOLLOW) == 0;
    let onlydir = (mask & IN_ONLYDIR) != 0;
    let cb = get_vfs_xattr_notify_callbacks()?;
    let (fs_id, _mount_id, ino, is_dir) = with_user_path_str(pathname, |path_str| {
        (cb.resolve_watch_target)(AT_FDCWD, Some(path_str), follow, false)
    })?;
    if onlydir && !is_dir {
        return Err(SyscallError::ENOTDIR);
    }
    let wd = inst.add_watch(fs_id, ino, mask)?;
    Ok(wd as usize)
}

/// inotify_rm_watch(255) - remove a watch descriptor from an inotify instance.
pub(super) fn sys_inotify_rm_watch(fd: i32, wd: i32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let inotify_id =
        crate::process::with_process_ref(pid, |process| -> Result<u64, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let inotify_file = fd_obj
                .as_any()
                .downcast_ref::<InotifyFile>()
                .ok_or(SyscallError::EINVAL)?;
            Ok(inotify_file.inotify_id)
        })
        .ok_or(SyscallError::ESRCH)??;

    let inst = fs_notify::get_inotify(inotify_id).ok_or(SyscallError::EBADF)?;
    inst.rm_watch(wd)?;
    Ok(0)
}

/// fanotify_init(300) - create and initialize a fanotify group.
pub(super) fn sys_fanotify_init(flags: u32, event_f_flags: u32) -> SyscallResult {
    if (flags & !FAN_VALID_INIT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    // Linux 5.13+: FAN_CLASS_NOTIF | FAN_REPORT_FID may be created unprivileged;
    // all other fanotify modes require CAP_SYS_ADMIN in root user_ns.
    let (is_privileged, has_audit_write) = {
        let proc = proc_arc.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let root_ns = proc.user_ns.is_root();
        (
            root_ns && creds.has_cap(CAP_SYS_ADMIN_NOTIFY),
            root_ns && creds.has_cap(crate::process::CAP_AUDIT_WRITE),
        )
    };
    fs_notify::validate_fanotify_init_flags(flags, event_f_flags, !is_privileged)?;
    if (flags & fs_notify::FAN_ENABLE_AUDIT) != 0 && !has_audit_write {
        return Err(SyscallError::EPERM);
    }

    let cloexec = (flags & FAN_CLOEXEC) != 0;
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;
    let id = fs_notify::create_fanotify(flags, event_f_flags, !is_privileged)?;
    let desc = descriptor.finalize(FanotifyFile::new_detached(id));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => {
            fs_notify::close_fanotify(id);
            return Err(SyscallError::EMFILE);
        }
    };
    Ok(fd as usize)
}

/// fanotify_mark(301) - add, remove, or modify a fanotify mark on a filesystem object.
pub(super) fn sys_fanotify_mark(
    fd: i32,
    flags: u32,
    mask: u64,
    dirfd: i32,
    pathname: *const u8,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if (flags & !FAN_VALID_MARK_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let is_mount = (flags & fs_notify::FAN_MARK_MOUNT) != 0;
    let is_fs = (flags & fs_notify::FAN_MARK_FILESYSTEM) != 0;
    if is_mount && is_fs {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let fanotify_id =
        crate::process::with_process_ref(pid, |process| -> Result<u64, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let fan_file = fd_obj
                .as_any()
                .downcast_ref::<FanotifyFile>()
                .ok_or(SyscallError::EINVAL)?;
            Ok(fan_file.fanotify_id)
        })
        .ok_or(SyscallError::ESRCH)??;

    let inst = fs_notify::get_fanotify(fanotify_id).ok_or(SyscallError::EBADF)?;
    // Linux 5.13+: unprivileged fanotify groups may only place inode marks,
    // never mount-wide or filesystem-wide marks.
    if inst.unprivileged && (is_mount || is_fs) {
        return Err(SyscallError::EPERM);
    }
    if (flags & FAN_MARK_FLUSH) != 0 {
        inst.apply_mark(flags, mask, 0, 0, 0)?;
        return Ok(0);
    }

    let follow = (flags & FAN_MARK_DONT_FOLLOW) == 0;
    let onlydir = (flags & FAN_MARK_ONLYDIR) != 0;
    let cb = get_vfs_xattr_notify_callbacks()?;
    let (fs_id, mount_id, ino, is_dir) = if pathname.is_null() {
        (cb.resolve_watch_target)(dirfd, None, follow, true)?
    } else {
        with_user_path_str(pathname, |path_str| {
            (cb.resolve_watch_target)(dirfd, Some(path_str), follow, false)
        })?
    };
    if onlydir && !is_dir {
        return Err(SyscallError::ENOTDIR);
    }
    inst.apply_mark(flags, mask, fs_id, mount_id, ino)?;
    Ok(0)
}
