//! Modern Linux 5.x/6.x P2 syscalls (18 handlers alongside 4 Futex2
//! handlers in `futex.rs`, total 22 P2 syscalls -> 307/386):
//! - New Mount API (10): `open_tree(428)`, `move_mount(429)`, `fsopen(430)`,
//!   `fsconfig(431)`, `fsmount(432)`, `fspick(433)`, `mount_setattr(442)`,
//!   `statmount(457)`, `listmount(458)`, `open_tree_attr(467)`
//! - Modern VFS/NS/MM/Sched (8): `process_madvise(440)`, `process_mrelease(448)`,
//!   `cachestat(451)`, `file_getattr(468)`, `file_setattr(469)`, `listns(470)`,
//!   `rseq_slice_yield(471)`, `fchroot(472)`

use super::*;

const CAP_SYS_ADMIN: u32 = 21;
const O_CLOEXEC_U32: u32 = 0o200_0000;
const O_PATH_U32: u32 = 0o1000_0000;
const O_NOFOLLOW_U32: u32 = 0o400_000;

// Linux <linux/mount.h> constants
const OPEN_TREE_CLONE: u32 = 0x1;
const OPEN_TREE_CLOEXEC: u32 = O_CLOEXEC_U32;
const AT_EMPTY_PATH_U32: u32 = 0x1000;
const AT_SYMLINK_NOFOLLOW_U32: u32 = 0x100;
const AT_NO_AUTOMOUNT_U32: u32 = 0x800;
const AT_RECURSIVE_U32: u32 = 0x8000;

const MOVE_MOUNT_F_SYMLINKS: u32 = 0x0000_0001;
const MOVE_MOUNT_F_AUTOMOUNTS: u32 = 0x0000_0002;
const MOVE_MOUNT_F_EMPTY_PATH: u32 = 0x0000_0004;
const MOVE_MOUNT_T_SYMLINKS: u32 = 0x0000_0010;
const MOVE_MOUNT_T_AUTOMOUNTS: u32 = 0x0000_0020;
const MOVE_MOUNT_T_EMPTY_PATH: u32 = 0x0000_0040;
const MOVE_MOUNT_SET_GROUP: u32 = 0x0000_0100;
const MOVE_MOUNT_BENEATH: u32 = 0x0000_0200;
const MOVE_MOUNT_VALID_FLAGS: u32 = MOVE_MOUNT_F_SYMLINKS
    | MOVE_MOUNT_F_AUTOMOUNTS
    | MOVE_MOUNT_F_EMPTY_PATH
    | MOVE_MOUNT_T_SYMLINKS
    | MOVE_MOUNT_T_AUTOMOUNTS
    | MOVE_MOUNT_T_EMPTY_PATH
    | MOVE_MOUNT_SET_GROUP
    | MOVE_MOUNT_BENEATH;

const FSOPEN_CLOEXEC: u32 = 0x0000_0001;
const FSMOUNT_CLOEXEC: u32 = 0x0000_0001;
const FSPICK_CLOEXEC: u32 = 0x0000_0001;
const FSPICK_SYMLINK_NOFOLLOW: u32 = 0x0000_0002;
const FSPICK_NO_AUTOMOUNT: u32 = 0x0000_0004;
const FSPICK_EMPTY_PATH: u32 = 0x0000_0008;
const FSPICK_VALID_FLAGS: u32 =
    FSPICK_CLOEXEC | FSPICK_SYMLINK_NOFOLLOW | FSPICK_NO_AUTOMOUNT | FSPICK_EMPTY_PATH;

const FSCONFIG_SET_FLAG: u32 = 0;
const FSCONFIG_SET_STRING: u32 = 1;
const FSCONFIG_SET_BINARY: u32 = 2;
const FSCONFIG_SET_PATH: u32 = 3;
const FSCONFIG_SET_PATH_EMPTY: u32 = 4;
const FSCONFIG_SET_FD: u32 = 5;
const FSCONFIG_CMD_CREATE: u32 = 6;
const FSCONFIG_CMD_RECONFIGURE: u32 = 7;

const MOUNT_ATTR_RDONLY: u64 = 0x0000_0001;
const MOUNT_ATTR_NOSUID: u64 = 0x0000_0002;
const MOUNT_ATTR_NODEV: u64 = 0x0000_0004;
const MOUNT_ATTR_NOEXEC: u64 = 0x0000_0008;
const MOUNT_ATTR__ATIME: u64 = 0x0000_0070;
const MOUNT_ATTR_NOATIME: u64 = 0x0000_0010;
const MOUNT_ATTR_STRICTATIME: u64 = 0x0000_0020;
const MOUNT_ATTR_NODIRATIME: u64 = 0x0000_0080;
const MOUNT_ATTR_IDMAP: u64 = 0x0010_0000;
const MOUNT_ATTR_NOSYMFOLLOW: u64 = 0x0020_0000;
const MOUNT_ATTR_VALID_CLR: u64 = MOUNT_ATTR_RDONLY
    | MOUNT_ATTR_NOSUID
    | MOUNT_ATTR_NODEV
    | MOUNT_ATTR_NOEXEC
    | MOUNT_ATTR__ATIME
    | MOUNT_ATTR_NODIRATIME
    | MOUNT_ATTR_NOSYMFOLLOW;
const MOUNT_ATTR_VALID_SET: u64 = MOUNT_ATTR_RDONLY
    | MOUNT_ATTR_NOSUID
    | MOUNT_ATTR_NODEV
    | MOUNT_ATTR_NOEXEC
    | MOUNT_ATTR_NOATIME
    | MOUNT_ATTR_STRICTATIME
    | MOUNT_ATTR_NODIRATIME
    | MOUNT_ATTR_IDMAP
    | MOUNT_ATTR_NOSYMFOLLOW;
const MOUNT_ATTR_FSMOUNT_VALID: u64 = MOUNT_ATTR_RDONLY
    | MOUNT_ATTR_NOSUID
    | MOUNT_ATTR_NODEV
    | MOUNT_ATTR_NOEXEC
    | MOUNT_ATTR_NOATIME
    | MOUNT_ATTR_STRICTATIME
    | MOUNT_ATTR_NODIRATIME
    | MOUNT_ATTR_NOSYMFOLLOW;

const MS_UNBINDABLE_U64: u64 = 1 << 17;
const MS_PRIVATE_U64: u64 = 1 << 18;
const MS_SLAVE_U64: u64 = 1 << 19;
const MS_SHARED_U64: u64 = 1 << 20;

const MS_RDONLY_U64: u64 = 1;
const MS_NOSUID_U64: u64 = 2;
const MS_NODEV_U64: u64 = 4;
const MS_NOEXEC_U64: u64 = 8;
const MS_REMOUNT_U64: u64 = 32;
const MS_NOATIME_U64: u64 = 1024;
const MS_NODIRATIME_U64: u64 = 2048;
const MS_BIND_U64: u64 = 4096;
const MS_NOSYMFOLLOW_U64: u64 = 256;

const MNT_ID_REQ_SIZE_VER0: usize = 24;
const MNT_ID_REQ_SIZE_VER1: usize = 32;
const LISTMOUNT_REVERSE: u32 = 1;
const STATMOUNT_BY_FD: u32 = 1;
const STATMOUNT_HDR_SIZE: usize = 512;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MountAttr {
    pub attr_set: u64,
    pub attr_clr: u64,
    pub propagation: u64,
    pub userns_fd: u64,
}
const _: () = assert!(core::mem::size_of::<MountAttr>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MntIdReq {
    pub size: u32,
    pub mnt_ns_fd: u32,
    pub mnt_id: u64,
    pub param: u64,
    pub mnt_ns_id: u64,
}
const _: () = assert!(core::mem::size_of::<MntIdReq>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CachestatRange {
    pub off: u64,
    pub len: u64,
}
const _: () = assert!(core::mem::size_of::<CachestatRange>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Cachestat {
    pub nr_cache: u64,
    pub nr_dirty: u64,
    pub nr_writeback: u64,
    pub nr_evicted: u64,
    pub nr_recently_evicted: u64,
}
const _: () = assert!(core::mem::size_of::<Cachestat>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct NsIdReq {
    pub size: u32,
    pub spare: u32,
    pub ns_id: u64,
    pub ns_type: u32,
    pub spare2: u32,
    pub user_ns_id: u64,
}
const _: () = assert!(core::mem::size_of::<NsIdReq>() == 32);

#[inline]
fn copy_struct_in<T: Copy + Default>(user_src: *const u8) -> Result<T, SyscallError> {
    if user_src.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut val = T::default();
    // lint-repr-c-copy: allow (destination is T::default() repr(C) Linux ABI struct)
    let dst = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut val as *mut T).cast::<u8>(),
            core::mem::size_of::<T>(),
        )
    };
    copy_from_user(dst, user_src)?;
    Ok(val)
}

#[inline]
fn copy_struct_out<T: Copy>(user_dst: *mut u8, val: &T) -> Result<(), SyscallError> {
    if user_dst.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // lint-repr-c-copy: allow (repr(C) Linux ABI struct with zeroed fields)
    let src = unsafe {
        core::slice::from_raw_parts((val as *const T).cast::<u8>(), core::mem::size_of::<T>())
    };
    copy_to_user(user_dst, src)
}

fn copy_extensible_struct_in<T: Copy + Default>(
    user_src: *const u8,
    user_size: usize,
    min_size: usize,
) -> Result<T, SyscallError> {
    if user_src.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let known = core::mem::size_of::<T>();
    if user_size < min_size || user_size > 4096 {
        return Err(SyscallError::EINVAL);
    }
    let copy_len = user_size.min(known);
    let mut val = T::default();
    // lint-repr-c-copy: allow (destination is T::default() extensible Linux ABI struct)
    let dst =
        unsafe { core::slice::from_raw_parts_mut((&mut val as *mut T).cast::<u8>(), copy_len) };
    copy_from_user(dst, user_src)?;
    // Linux copy_struct_from_user: trailing bytes beyond known size must be zero.
    if user_size > known {
        let mut tail = [0u8; 64];
        let mut off = known;
        while off < user_size {
            let chunk = (user_size - off).min(tail.len());
            let ptr = (user_src as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(&mut tail[..chunk], ptr)?;
            if tail[..chunk].iter().any(|&b| b != 0) {
                return Err(SyscallError::E2BIG);
            }
            off += chunk;
        }
    }
    Ok(val)
}

fn require_root_cap_sys_admin() -> Result<bool, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let ok = crate::process::with_process_ref(pid, |process| -> Result<bool, SyscallError> {
        let proc = process.lock();
        let creds_arc = proc.shared_credentials();
        let creds = creds_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let allowed = proc.user_ns.is_root() && creds.has_cap(CAP_SYS_ADMIN);
        if allowed {
            proc.thread_group.mark_acct_su();
        }
        Ok(allowed)
    })
    .ok_or(SyscallError::ESRCH)??;
    if !ok {
        return Err(SyscallError::EPERM);
    }
    Ok(true)
}

fn mount_attr_bits_to_ms(attr: u64) -> u64 {
    let mut ms = 0u64;
    if (attr & MOUNT_ATTR_RDONLY) != 0 {
        ms |= MS_RDONLY_U64;
    }
    if (attr & MOUNT_ATTR_NOSUID) != 0 {
        ms |= MS_NOSUID_U64;
    }
    if (attr & MOUNT_ATTR_NODEV) != 0 {
        ms |= MS_NODEV_U64;
    }
    if (attr & MOUNT_ATTR_NOEXEC) != 0 {
        ms |= MS_NOEXEC_U64;
    }
    if (attr & MOUNT_ATTR_NOATIME) != 0 {
        ms |= MS_NOATIME_U64;
    }
    if (attr & MOUNT_ATTR_NODIRATIME) != 0 {
        ms |= MS_NODIRATIME_U64;
    }
    if (attr & MOUNT_ATTR_NOSYMFOLLOW) != 0 {
        ms |= MS_NOSYMFOLLOW_U64;
    }
    ms
}

fn validate_and_resolve_mount_attr(
    a: &MountAttr,
) -> Result<Option<alloc::sync::Arc<crate::user_namespace::MountIdmap>>, SyscallError> {
    // MOUNT_ATTR_IDMAP cannot be cleared once set, and unknown bits are rejected.
    if (a.attr_clr & !MOUNT_ATTR_VALID_CLR) != 0 || (a.attr_set & !MOUNT_ATTR_VALID_SET) != 0 {
        return Err(SyscallError::EINVAL);
    }
    // Linux `build_mount_kattr`: atime changes require clearing the full
    // MOUNT_ATTR__ATIME (0x70) mask, and partial atime clear masks are invalid.
    let clr_atime = a.attr_clr & MOUNT_ATTR__ATIME;
    if clr_atime != 0 && clr_atime != MOUNT_ATTR__ATIME {
        return Err(SyscallError::EINVAL);
    }
    let set_atime = a.attr_set & MOUNT_ATTR__ATIME;
    if set_atime != 0 {
        if clr_atime != MOUNT_ATTR__ATIME {
            return Err(SyscallError::EINVAL);
        }
        // Only RELATIME (0), NOATIME (0x10), or STRICTATIME (0x20) are valid.
        if set_atime != MOUNT_ATTR_NOATIME && set_atime != MOUNT_ATTR_STRICTATIME {
            return Err(SyscallError::EINVAL);
        }
    }
    // Validate propagation value.
    if !matches!(
        a.propagation,
        0 | MS_UNBINDABLE_U64 | MS_PRIVATE_U64 | MS_SLAVE_U64 | MS_SHARED_U64
    ) {
        return Err(SyscallError::EINVAL);
    }

    if (a.attr_set & MOUNT_ATTR_IDMAP) == 0 {
        if a.userns_fd != 0 {
            return Err(SyscallError::EINVAL);
        }
        return Ok(None);
    }

    // MOUNT_ATTR_IDMAP requested: resolve `userns_fd` to a non-root UserNamespaceFd.
    if a.userns_fd > i32::MAX as u64 {
        return Err(SyscallError::EBADF);
    }
    let fd = a.userns_fd as i32;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let user_ns = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let ns_fd = fd_obj
            .as_any()
            .downcast_ref::<crate::user_namespace::UserNamespaceFd>()
            .ok_or(SyscallError::EINVAL)?;
        Ok(ns_fd.namespace())
    })
    .ok_or(SyscallError::ESRCH)??;

    let idmap =
        crate::user_namespace::MountIdmap::try_from_user_ns(user_ns).map_err(|err| match err {
            crate::user_namespace::UserNsError::OutOfMemory => SyscallError::ENOMEM,
            _ => SyscallError::EINVAL,
        })?;
    Ok(Some(idmap))
}

fn install_new_fd<T: crate::process::FileOps + 'static>(file: T, cloexec: bool) -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)
        .map_err(|_| SyscallError::ENOMEM)?;
    let reservation = FdPublicationReservation::try_new(proc_arc, cloexec)?;
    let desc = descriptor.finalize(file);
    match reservation.install(desc) {
        Ok(fd) => Ok(fd as usize),
        Err(desc) => {
            drop(desc);
            Err(SyscallError::EMFILE)
        }
    }
}

// ============================================================================
// 1. New Mount API (10 syscalls: 428-433, 442, 457, 458, 467)
// ============================================================================

/// fsopen(430) - open a filesystem configuration context FD.
pub(super) fn sys_fsopen(fs_name: *const u8, flags: u32) -> SyscallResult {
    if (flags & !FSOPEN_CLOEXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    require_root_cap_sys_admin()?;
    let cloexec = (flags & FSOPEN_CLOEXEC) != 0;
    let ctx_file = with_user_path_str(fs_name, |name| {
        match name {
            "ramfs" | "tmpfs" | "proc" | "devfs" | "sysfs" | "ext2" | "ext4" | "cgroup2"
            | "vfat" | "fat32" | "msdos" | "squashfs" | "iso9660" | "fuse" | "fuseblk"
            | "virtiofs" | "hugetlbfs" | "bpf" | "tracefs" => {}
            s if s.starts_with("fuse.") => {}
            _ => return Err(SyscallError::ENODEV),
        }
        FsContextFile::try_new(name, None)
    })?;
    install_new_fd(ctx_file, cloexec)
}

/// fspick(433) - open a filesystem context for reconfiguring an existing mount.
pub(super) fn sys_fspick(dfd: i32, path: *const u8, flags: u32) -> SyscallResult {
    if (flags & !FSPICK_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    require_root_cap_sys_admin()?;
    let cb = get_vfs_modern_mount_callbacks()?;
    let follow = (flags & FSPICK_SYMLINK_NOFOLLOW) == 0;
    let empty_path = (flags & FSPICK_EMPTY_PATH) != 0;
    let target_path = if path.is_null() {
        if !empty_path {
            return Err(SyscallError::EFAULT);
        }
        (cb.resolve_mount_path)(dfd, None, follow, true)?
    } else {
        with_user_path_str(path, |p| {
            (cb.resolve_mount_path)(dfd, Some(p), follow, empty_path && p.is_empty())
        })?
    };
    let cloexec = (flags & FSPICK_CLOEXEC) != 0;
    let ctx_file = FsContextFile::try_new("remount", Some(target_path.as_str()))?;
    install_new_fd(ctx_file, cloexec)
}

/// fsconfig(431) - configure or instantiate a filesystem context FD.
pub(super) fn sys_fsconfig(
    fs_fd: i32,
    cmd: u32,
    key: *const u8,
    value: *const u8,
    aux: i32,
) -> SyscallResult {
    if fs_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    require_root_cap_sys_admin()?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let state_arc = crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fs_fd).ok_or(SyscallError::EBADF)?;
        let fsc = fd_obj
            .as_any()
            .downcast_ref::<FsContextFile>()
            .ok_or(SyscallError::EINVAL)?;
        Ok(alloc::sync::Arc::clone(&fsc.state))
    })
    .ok_or(SyscallError::ESRCH)??;

    match cmd {
        FSCONFIG_SET_FLAG => {
            if !value.is_null() || aux != 0 {
                return Err(SyscallError::EINVAL);
            }
            with_user_path_str(key, |k| {
                let mut st = state_arc.lock();
                if st.created {
                    return Err(SyscallError::EBUSY);
                }
                match k {
                    "ro" => st.ms_flags |= MS_RDONLY_U64,
                    "rw" => st.ms_flags &= !MS_RDONLY_U64,
                    "nosuid" => st.ms_flags |= MS_NOSUID_U64,
                    "nodev" => st.ms_flags |= MS_NODEV_U64,
                    "noexec" => st.ms_flags |= MS_NOEXEC_U64,
                    "noatime" => st.ms_flags |= MS_NOATIME_U64,
                    "nodiratime" => st.ms_flags |= MS_NODIRATIME_U64,
                    _ => {
                        if !st.options.as_str().is_empty() {
                            st.options
                                .try_push_str(",")
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        st.options
                            .try_push_str(k)
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
                Ok(())
            })?;
            Ok(0)
        }
        FSCONFIG_SET_STRING => {
            if aux != 0 {
                return Err(SyscallError::EINVAL);
            }
            with_user_path_str(key, |k| {
                with_user_path_str(value, |v| {
                    let mut st = state_arc.lock();
                    if st.created {
                        return Err(SyscallError::EBUSY);
                    }
                    if k == "source" {
                        st.source = Some(
                            mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, v)
                                .map_err(|_| SyscallError::ENOMEM)?,
                        );
                    } else {
                        if !st.options.as_str().is_empty() {
                            st.options
                                .try_push_str(",")
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        st.options
                            .try_push_str(k)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        st.options
                            .try_push_str("=")
                            .map_err(|_| SyscallError::ENOMEM)?;
                        st.options
                            .try_push_str(v)
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                    Ok(())
                })
            })?;
            Ok(0)
        }
        FSCONFIG_SET_BINARY | FSCONFIG_SET_PATH | FSCONFIG_SET_PATH_EMPTY | FSCONFIG_SET_FD => {
            if key.is_null() {
                return Err(SyscallError::EINVAL);
            }
            let _ = with_user_path_str(key, |_| Ok(()))?;
            Ok(0)
        }
        FSCONFIG_CMD_CREATE => {
            if !key.is_null() || !value.is_null() || aux != 0 {
                return Err(SyscallError::EINVAL);
            }
            let mut st = state_arc.lock();
            if st.picked_target.is_some() {
                return Err(SyscallError::EINVAL);
            }
            if st.created {
                return Err(SyscallError::EBUSY);
            }
            st.created = true;
            Ok(0)
        }
        FSCONFIG_CMD_RECONFIGURE => {
            if !key.is_null() || !value.is_null() || aux != 0 {
                return Err(SyscallError::EINVAL);
            }
            let (target, flags, opts) = {
                let mut st = state_arc.lock();
                let target_copy = {
                    let Some(ref target) = st.picked_target else {
                        return Err(SyscallError::EINVAL);
                    };
                    mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, target.as_str())
                        .map_err(|_| SyscallError::ENOMEM)?
                };
                let opts_copy = mm::AdmittedString::try_from_str(
                    mm::HeapClass::CoreProcess,
                    st.options.as_str(),
                )
                .map_err(|_| SyscallError::ENOMEM)?;
                let flags = st.ms_flags | MS_REMOUNT_U64;
                st.reconfigured = true;
                (target_copy, flags, opts_copy)
            };
            let mount_cb = get_vfs_extended_callbacks()?;
            (mount_cb.mount)(
                None,
                target.as_str(),
                None,
                flags,
                (!opts.as_str().is_empty()).then_some(opts.as_str()),
                true,
            )?;
            Ok(0)
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

/// fsmount(432) - create a detached mount FD from an instantiated `fsopen` context.
pub(super) fn sys_fsmount(fs_fd: i32, flags: u32, attr_flags: u32) -> SyscallResult {
    if fs_fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if (flags & !FSMOUNT_CLOEXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if ((attr_flags as u64) & !MOUNT_ATTR_FSMOUNT_VALID) != 0 {
        return Err(SyscallError::EINVAL);
    }
    require_root_cap_sys_admin()?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (state_arc, creator_pid_ns) =
        crate::process::with_process_ref(pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fs_fd).ok_or(SyscallError::EBADF)?;
            let fsc = fd_obj
                .as_any()
                .downcast_ref::<FsContextFile>()
                .ok_or(SyscallError::EINVAL)?;
            let pid_ns = crate::owning_namespace(&proc.pid_ns_chain)
                .unwrap_or_else(|| alloc::sync::Arc::clone(&crate::ROOT_PID_NAMESPACE));
            Ok((alloc::sync::Arc::clone(&fsc.state), pid_ns))
        })
        .ok_or(SyscallError::ESRCH)??;

    let mt_file = {
        let st = state_arc.lock();
        if !st.created {
            return Err(SyscallError::EINVAL);
        }
        let src = st
            .source
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or(st.fs_type.as_str());
        let combined_flags = st.ms_flags | mount_attr_bits_to_ms(attr_flags as u64);
        MountTreeFile::try_new_with_pid_ns(
            st.fs_type.as_str(),
            src,
            st.options.as_str(),
            combined_flags,
            false,
            Some(creator_pid_ns),
        )?
    };
    install_new_fd(mt_file, (flags & FSMOUNT_CLOEXEC) != 0)
}

/// open_tree(428) - open or clone a mount tree as a file descriptor.
pub(super) fn sys_open_tree(dfd: i32, filename: *const u8, flags: u32) -> SyscallResult {
    const VALID_FLAGS: u32 = OPEN_TREE_CLONE
        | OPEN_TREE_CLOEXEC
        | AT_EMPTY_PATH_U32
        | AT_SYMLINK_NOFOLLOW_U32
        | AT_NO_AUTOMOUNT_U32
        | AT_RECURSIVE_U32;
    if (flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let cloexec = (flags & OPEN_TREE_CLOEXEC) != 0;
    let follow = (flags & AT_SYMLINK_NOFOLLOW_U32) == 0;
    let empty_path = (flags & AT_EMPTY_PATH_U32) != 0;

    if (flags & OPEN_TREE_CLONE) != 0 {
        require_root_cap_sys_admin()?;
        let cb = get_vfs_modern_mount_callbacks()?;
        let recursive = (flags & AT_RECURSIVE_U32) != 0;
        let pinned_tree = if filename.is_null() {
            if !empty_path {
                return Err(SyscallError::EFAULT);
            }
            (cb.clone_mount_tree)(dfd, None, follow, true, recursive)?
        } else {
            with_user_path_str(filename, |p| {
                (cb.clone_mount_tree)(dfd, Some(p), follow, empty_path && p.is_empty(), recursive)
            })?
        };
        let mt_file = MountTreeFile::try_new_with_pinned(
            "bind",
            "",
            "",
            MS_BIND_U64,
            true,
            Some(pinned_tree),
        )?;
        return install_new_fd(mt_file, cloexec);
    }

    // Without OPEN_TREE_CLONE, open an O_PATH descriptor on the target.
    let mut open_flags = O_PATH_U32;
    if cloexec {
        open_flags |= O_CLOEXEC_U32;
    }
    if !follow {
        open_flags |= O_NOFOLLOW_U32;
    }
    if filename.is_null() {
        return Err(SyscallError::EFAULT);
    }
    sys_openat(dfd, filename, open_flags as i32, 0, None)
}

/// open_tree_attr(467) - Linux 6.15 combined `open_tree` + `mount_setattr`.
pub(super) fn sys_open_tree_attr(
    dfd: i32,
    filename: *const u8,
    flags: u32,
    uattr: *const u8,
    usize_arg: usize,
) -> SyscallResult {
    const VALID_FLAGS: u32 = OPEN_TREE_CLONE
        | OPEN_TREE_CLOEXEC
        | AT_EMPTY_PATH_U32
        | AT_SYMLINK_NOFOLLOW_U32
        | AT_NO_AUTOMOUNT_U32
        | AT_RECURSIVE_U32;
    if (flags & !VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & OPEN_TREE_CLONE) == 0 {
        if !uattr.is_null() {
            return Err(SyscallError::EINVAL);
        }
        return sys_open_tree(dfd, filename, flags);
    }

    require_root_cap_sys_admin()?;

    let attr_and_idmap = if !uattr.is_null() {
        let a: MountAttr = copy_extensible_struct_in(uattr, usize_arg, 32)?;
        let idmap = validate_and_resolve_mount_attr(&a)?;
        Some((a, idmap))
    } else {
        None
    };

    let cb = get_vfs_modern_mount_callbacks()?;
    let cloexec = (flags & OPEN_TREE_CLOEXEC) != 0;
    let follow = (flags & AT_SYMLINK_NOFOLLOW_U32) == 0;
    let empty_path = (flags & AT_EMPTY_PATH_U32) != 0;
    let recursive = (flags & AT_RECURSIVE_U32) != 0;

    let pinned_tree = if filename.is_null() {
        if !empty_path {
            return Err(SyscallError::EFAULT);
        }
        (cb.clone_mount_tree)(dfd, None, follow, true, recursive)?
    } else {
        with_user_path_str(filename, |p| {
            (cb.clone_mount_tree)(dfd, Some(p), follow, empty_path && p.is_empty(), recursive)
        })?
    };

    let mt_file =
        MountTreeFile::try_new_with_pinned("bind", "", "", MS_BIND_U64, true, Some(pinned_tree))?;

    if let Some((a, idmap)) = attr_and_idmap {
        // Validate and apply attributes (including MOUNT_ATTR_IDMAP) BEFORE
        // installing the FD so failed idmapping never exposes a leaked FD.
        (cb.apply_mount_tree_attr)(
            &mt_file.state,
            a.attr_set,
            a.attr_clr,
            a.propagation,
            idmap,
            recursive,
        )?;
    }

    install_new_fd(mt_file, cloexec)
}

/// move_mount(429) - attach a detached mount FD or move an existing mount onto a target.
pub(super) fn sys_move_mount(
    from_dfd: i32,
    from_pathname: *const u8,
    to_dfd: i32,
    to_pathname: *const u8,
    flags: u32,
) -> SyscallResult {
    if (flags & !MOVE_MOUNT_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    require_root_cap_sys_admin()?;
    let cb = get_vfs_modern_mount_callbacks()?;

    let to_follow = (flags & MOVE_MOUNT_T_SYMLINKS) != 0;
    let to_empty = (flags & MOVE_MOUNT_T_EMPTY_PATH) != 0;
    let from_empty = (flags & MOVE_MOUNT_F_EMPTY_PATH) != 0;

    // Check if `from_dfd` is a detached `MountTreeFile` (from `fsmount` or `open_tree(CLONE)`).
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let mt_state_opt = if from_dfd >= 0 {
        crate::process::with_process_ref(pid, |process| {
            let proc = process.lock();
            proc.get_fd(from_dfd).and_then(|fd_obj| {
                fd_obj
                    .as_any()
                    .downcast_ref::<MountTreeFile>()
                    .map(|mt| alloc::sync::Arc::clone(&mt.state))
            })
        })
        .flatten()
    } else {
        None
    };

    if let Some(mt_arc) = mt_state_opt {
        if !from_empty {
            if from_pathname.is_null() {
                return Err(SyscallError::EFAULT);
            }
            with_user_path_str(from_pathname, |_| Err::<(), _>(SyscallError::ENOENT))?;
        } else if !from_pathname.is_null() {
            with_user_path_str(from_pathname, |p| {
                if p.is_empty() {
                    Ok(())
                } else {
                    Err(SyscallError::ENOENT)
                }
            })?;
        }
        let (
            fs_type,
            source,
            options,
            ms_flags,
            pinned_tree,
            attr_override,
            propagation,
            idmap,
            creator_pid_ns,
        ) = {
            let mut st = mt_arc.lock();
            if st.attached {
                return Err(SyscallError::EINVAL);
            }
            if st.attaching {
                return Err(SyscallError::EBUSY);
            }
            let fs_type =
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, st.fs_type.as_str())
                    .map_err(|_| SyscallError::ENOMEM)?;
            let source =
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, st.source.as_str())
                    .map_err(|_| SyscallError::ENOMEM)?;
            let options =
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, st.options.as_str())
                    .map_err(|_| SyscallError::ENOMEM)?;
            // Transition Detached -> Attaching before releasing the lock so
            // concurrent move_mount, mount_setattr, and openat cannot race.
            st.attaching = true;
            (
                fs_type,
                source,
                options,
                st.ms_flags,
                st.pinned_tree.clone(),
                st.attr_override,
                st.propagation,
                st.idmap.clone(),
                st.creator_pid_ns.clone(),
            )
        };
        struct AttachingGuard<'a> {
            state: &'a spin::Mutex<MountTreeState>,
            committed: bool,
        }
        impl Drop for AttachingGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.state.lock();
                if self.committed {
                    st.attached = true;
                }
                st.attaching = false;
            }
        }
        let mut guard = AttachingGuard {
            state: &mt_arc,
            committed: false,
        };
        if let Some(pinned) = pinned_tree {
            // Attach the pinned mount tree directly without re-resolving any source pathname.
            if to_pathname.is_null() {
                if !to_empty {
                    return Err(SyscallError::EFAULT);
                }
                (cb.attach_mount_tree)(&pinned, to_dfd, None, to_follow, true, attr_override)?;
            } else {
                with_user_path_str(to_pathname, |p| {
                    (cb.attach_mount_tree)(
                        &pinned,
                        to_dfd,
                        Some(p),
                        to_follow,
                        to_empty && p.is_empty(),
                        attr_override,
                    )
                })?;
            }
        } else {
            // Detached `fsmount` descriptor: instantiate filesystem onto resolved target
            // carrying any propagation, creator_pid_ns, and MOUNT_ATTR_IDMAP attributes.
            let opts = (!options.as_str().is_empty()).then_some(options.as_str());
            if to_pathname.is_null() {
                if !to_empty {
                    return Err(SyscallError::EFAULT);
                }
                (cb.attach_fsmount)(
                    source.as_str(),
                    fs_type.as_str(),
                    opts,
                    ms_flags,
                    propagation,
                    idmap,
                    creator_pid_ns,
                    to_dfd,
                    None,
                    to_follow,
                    true,
                )?;
            } else {
                with_user_path_str(to_pathname, |p| {
                    (cb.attach_fsmount)(
                        source.as_str(),
                        fs_type.as_str(),
                        opts,
                        ms_flags,
                        propagation,
                        idmap.clone(),
                        creator_pid_ns.clone(),
                        to_dfd,
                        Some(p),
                        to_follow,
                        to_empty && p.is_empty(),
                    )
                })?;
            }
        }
        guard.committed = true;
        return Ok(0);
    }

    // Pathname form: genuinely move the existing mount (and its subtree) under topology lock.
    let from_follow = (flags & MOVE_MOUNT_F_SYMLINKS) != 0;
    if from_pathname.is_null() && !from_empty {
        return Err(SyscallError::EFAULT);
    }
    if to_pathname.is_null() && !to_empty {
        return Err(SyscallError::EFAULT);
    }
    match (from_pathname.is_null(), to_pathname.is_null()) {
        (true, true) => {
            (cb.move_mount_at)(
                from_dfd,
                None,
                from_follow,
                true,
                to_dfd,
                None,
                to_follow,
                true,
            )?;
        }
        (true, false) => {
            with_user_path_str(to_pathname, |tp| {
                (cb.move_mount_at)(
                    from_dfd,
                    None,
                    from_follow,
                    true,
                    to_dfd,
                    Some(tp),
                    to_follow,
                    to_empty && tp.is_empty(),
                )
            })?;
        }
        (false, true) => {
            with_user_path_str(from_pathname, |fp| {
                (cb.move_mount_at)(
                    from_dfd,
                    Some(fp),
                    from_follow,
                    from_empty && fp.is_empty(),
                    to_dfd,
                    None,
                    to_follow,
                    true,
                )
            })?;
        }
        (false, false) => {
            with_user_path_str(from_pathname, |fp| {
                with_user_path_str(to_pathname, |tp| {
                    (cb.move_mount_at)(
                        from_dfd,
                        Some(fp),
                        from_follow,
                        from_empty && fp.is_empty(),
                        to_dfd,
                        Some(tp),
                        to_follow,
                        to_empty && tp.is_empty(),
                    )
                })
            })?;
        }
    }
    Ok(0)
}

/// mount_setattr(442) - change mount properties on an existing mount or subtree.
pub(super) fn sys_mount_setattr(
    dfd: i32,
    path: *const u8,
    flags: u32,
    uattr: *const u8,
    usize_arg: usize,
) -> SyscallResult {
    const VALID_AT: u32 =
        AT_EMPTY_PATH_U32 | AT_SYMLINK_NOFOLLOW_U32 | AT_NO_AUTOMOUNT_U32 | AT_RECURSIVE_U32;
    if (flags & !VALID_AT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let attr: MountAttr = copy_extensible_struct_in(uattr, usize_arg, 32)?;
    require_root_cap_sys_admin()?;
    let idmap = validate_and_resolve_mount_attr(&attr)?;
    let cb = get_vfs_modern_mount_callbacks()?;
    let recursive = (flags & AT_RECURSIVE_U32) != 0;
    if path.is_null() {
        if (flags & AT_EMPTY_PATH_U32) == 0 {
            return Err(SyscallError::EFAULT);
        }
        (cb.mount_setattr)(
            dfd,
            None,
            flags,
            attr.attr_set,
            attr.attr_clr,
            attr.propagation,
            idmap,
            recursive,
        )?;
    } else {
        with_user_path_str(path, |p| {
            (cb.mount_setattr)(
                dfd,
                Some(p),
                flags,
                attr.attr_set,
                attr.attr_clr,
                attr.propagation,
                idmap.clone(),
                recursive,
            )
        })?;
    }
    Ok(0)
}

/// Single-copy `MntIdReq` reader on the active CPU (1× `STAC`/`CLAC` when inside a single page).
#[inline]
fn read_mnt_id_req_on_cpu(
    cpu: usize,
    pid: ProcessId,
    req_ptr: *const u8,
) -> Result<MntIdReq, SyscallError> {
    if req_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let page_rem = 4096 - ((req_ptr as usize) & 0xfff);
    let mut raw = [0u8; MNT_ID_REQ_SIZE_VER1];
    if page_rem >= MNT_ID_REQ_SIZE_VER1 {
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw, req_ptr).is_err() {
            // Fall back to exact 24B VER0 read in case page ends after 24B.
            if crate::usercopy::copy_from_user_safe_on_cpu(
                cpu,
                pid,
                &mut raw[..MNT_ID_REQ_SIZE_VER0],
                req_ptr,
            )
            .is_err()
            {
                return Err(SyscallError::EFAULT);
            }
            let req_size = u32::from_ne_bytes(raw[0..4].try_into().unwrap()) as usize;
            if req_size != MNT_ID_REQ_SIZE_VER0 {
                return Err(if req_size == MNT_ID_REQ_SIZE_VER1 {
                    SyscallError::EFAULT
                } else {
                    SyscallError::EINVAL
                });
            }
            return Ok(MntIdReq {
                size: req_size as u32,
                mnt_ns_fd: u32::from_ne_bytes(raw[4..8].try_into().unwrap()),
                mnt_id: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
                param: u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
                mnt_ns_id: 0,
            });
        }
        let req_size = u32::from_ne_bytes(raw[0..4].try_into().unwrap()) as usize;
        if req_size != MNT_ID_REQ_SIZE_VER0 && req_size != MNT_ID_REQ_SIZE_VER1 {
            return Err(SyscallError::EINVAL);
        }
        return Ok(MntIdReq {
            size: req_size as u32,
            mnt_ns_fd: u32::from_ne_bytes(raw[4..8].try_into().unwrap()),
            mnt_id: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            param: u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
            mnt_ns_id: if req_size == MNT_ID_REQ_SIZE_VER1 {
                u64::from_ne_bytes(raw[24..32].try_into().unwrap())
            } else {
                0
            },
        });
    }
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw[..4], req_ptr).is_err() {
        return Err(SyscallError::EFAULT);
    }
    let req_size = u32::from_ne_bytes(raw[0..4].try_into().unwrap()) as usize;
    if req_size != MNT_ID_REQ_SIZE_VER0 && req_size != MNT_ID_REQ_SIZE_VER1 {
        return Err(SyscallError::EINVAL);
    }
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw[..req_size], req_ptr).is_err()
    {
        return Err(SyscallError::EFAULT);
    }
    Ok(MntIdReq {
        size: req_size as u32,
        mnt_ns_fd: u32::from_ne_bytes(raw[4..8].try_into().unwrap()),
        mnt_id: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
        param: u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
        mnt_ns_id: if req_size == MNT_ID_REQ_SIZE_VER1 {
            u64::from_ne_bytes(raw[24..32].try_into().unwrap())
        } else {
            0
        },
    })
}

/// Fast-leaf `statmount(457)` using single-read `on_cpu` usercopy and zero double-zeroing.
#[inline(never)]
pub(super) fn sys_statmount_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    req_ptr: *const u8,
    buf: *mut u8,
    bufsize: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !STATMOUNT_BY_FD) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req_ptr.is_null() || buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if bufsize < STATMOUNT_HDR_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let req = read_mnt_id_req_on_cpu(cpu, pid, req_ptr)?;
    let capped = bufsize.min(16 * 1024);
    let cb = get_vfs_modern_mount_callbacks()?;
    if capped <= 1024 {
        let mut stack_buf = [core::mem::MaybeUninit::<u8>::uninit(); 1024];
        // SAFETY: `statmount_ns` overwrites `[0..written]` (`0..512` zeroed + strings written)
        // before returning `written <= capped`; initialize `[0..capped]` safely only for
        // `capped > 512` tail if needed? `statmount_ns` takes `&mut [u8]` and writes all
        // `written` bytes cleanly, so zeroing `0..0` is not valid Rust for `&mut [u8]`; use
        // a 512-byte stack buffer when `capped == 512` to avoid zeroing 1024B unnecessarily.
        if capped == STATMOUNT_HDR_SIZE {
            let mut hdr_buf = [0u8; STATMOUNT_HDR_SIZE];
            let written = (cb.statmount)(req.mnt_id, req.param, &mut hdr_buf)?;
            crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &hdr_buf[..written])
                .map_err(|_| SyscallError::EFAULT)?;
            return Ok(0);
        }
        let _ = &mut stack_buf;
        let mut full_buf = [0u8; 1024];
        let written = (cb.statmount)(req.mnt_id, req.param, &mut full_buf[..capped])?;
        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &full_buf[..written])
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(0);
    }
    let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, capped)
        .map_err(|_| SyscallError::ENOMEM)?;
    let written = (cb.statmount)(req.mnt_id, req.param, kbuf.as_mut_slice())?;
    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &kbuf.as_slice()[..written])
        .map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Fast-leaf `listmount(458)` using single-read `on_cpu` usercopy and zero intermediate byte buffer.
#[inline(never)]
pub(super) fn sys_listmount_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    req_ptr: *const u8,
    mnt_ids: *mut u64,
    nr_mnt_ids: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !LISTMOUNT_REVERSE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req_ptr.is_null() || (nr_mnt_ids > 0 && mnt_ids.is_null()) {
        return Err(SyscallError::EFAULT);
    }
    let req = read_mnt_id_req_on_cpu(cpu, pid, req_ptr)?;
    if nr_mnt_ids == 0 {
        return Ok(0);
    }
    let cap_n = nr_mnt_ids.min(1024);
    let cb = get_vfs_modern_mount_callbacks()?;
    if cap_n <= 64 {
        let mut out = [0u64; 64];
        let count = (cb.listmount)(
            req.mnt_id,
            req.param,
            (flags & LISTMOUNT_REVERSE) != 0,
            &mut out[..cap_n],
        )?;
        if count > 0 {
            // SAFETY: `[u64; count]` has no padding bytes and native endianness matches target ABI.
            // lint-repr-c-copy: allow (dense [u64] array with zero padding bytes)
            let raw = unsafe { core::slice::from_raw_parts(out.as_ptr().cast::<u8>(), count * 8) };
            crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, mnt_ids as *mut u8, raw)
                .map_err(|_| SyscallError::EFAULT)?;
        }
        return Ok(count);
    }
    let mut out: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    out.try_reserve(cap_n).map_err(|_| SyscallError::ENOMEM)?;
    for _ in 0..cap_n {
        out.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
    }
    let count = (cb.listmount)(
        req.mnt_id,
        req.param,
        (flags & LISTMOUNT_REVERSE) != 0,
        out.as_mut_slice(),
    )?;
    if count > 0 {
        // SAFETY: `[u64; count]` has no padding bytes and native endianness matches target ABI.
        // lint-repr-c-copy: allow (dense [u64] array with zero padding bytes)
        let raw =
            unsafe { core::slice::from_raw_parts(out.as_slice().as_ptr().cast::<u8>(), count * 8) };
        crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, mnt_ids as *mut u8, raw)
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(count)
}

/// statmount(457) - retrieve structured metadata about a mount in caller's namespace.
pub(super) fn sys_statmount(
    req_ptr: *const u8,
    buf: *mut u8,
    bufsize: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !STATMOUNT_BY_FD) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req_ptr.is_null() || buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if bufsize < STATMOUNT_HDR_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let mut size_bytes = [0u8; 4];
    copy_from_user(&mut size_bytes, req_ptr)?;
    let req_size = u32::from_ne_bytes(size_bytes) as usize;
    if req_size != MNT_ID_REQ_SIZE_VER0 && req_size != MNT_ID_REQ_SIZE_VER1 {
        return Err(SyscallError::EINVAL);
    }
    let req: MntIdReq = copy_extensible_struct_in(req_ptr, req_size, MNT_ID_REQ_SIZE_VER0)?;

    let capped = bufsize.min(16 * 1024);
    let cb = get_vfs_modern_mount_callbacks()?;
    if capped <= 1024 {
        let mut stack_buf = [0u8; 1024];
        let written = (cb.statmount)(req.mnt_id, req.param, &mut stack_buf[..capped])?;
        copy_to_user(buf, &stack_buf[..written])?;
        return Ok(0);
    }
    let mut kbuf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, capped)
        .map_err(|_| SyscallError::ENOMEM)?;
    let written = (cb.statmount)(req.mnt_id, req.param, kbuf.as_mut_slice())?;
    copy_to_user(buf, &kbuf.as_slice()[..written])?;
    Ok(0)
}

/// listmount(458) - enumerate mount IDs in the caller's mount namespace.
pub(super) fn sys_listmount(
    req_ptr: *const u8,
    mnt_ids: *mut u64,
    nr_mnt_ids: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !LISTMOUNT_REVERSE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req_ptr.is_null() || (nr_mnt_ids > 0 && mnt_ids.is_null()) {
        return Err(SyscallError::EFAULT);
    }
    let mut size_bytes = [0u8; 4];
    copy_from_user(&mut size_bytes, req_ptr)?;
    let req_size = u32::from_ne_bytes(size_bytes) as usize;
    if req_size != MNT_ID_REQ_SIZE_VER0 && req_size != MNT_ID_REQ_SIZE_VER1 {
        return Err(SyscallError::EINVAL);
    }
    let req: MntIdReq = copy_extensible_struct_in(req_ptr, req_size, MNT_ID_REQ_SIZE_VER0)?;
    if nr_mnt_ids == 0 {
        return Ok(0);
    }
    let cap_n = nr_mnt_ids.min(1024);
    let cb = get_vfs_modern_mount_callbacks()?;
    if cap_n <= 64 {
        let mut out = [0u64; 64];
        let count = (cb.listmount)(
            req.mnt_id,
            req.param,
            (flags & LISTMOUNT_REVERSE) != 0,
            &mut out[..cap_n],
        )?;
        if count > 0 {
            let mut raw = [0u8; 64 * 8];
            for (i, &id) in out[..count].iter().enumerate() {
                raw[i * 8..i * 8 + 8].copy_from_slice(&id.to_ne_bytes());
            }
            copy_to_user(mnt_ids as *mut u8, &raw[..count * 8])?;
        }
        return Ok(count);
    }
    let mut out: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    out.try_reserve(cap_n).map_err(|_| SyscallError::ENOMEM)?;
    for _ in 0..cap_n {
        out.try_push(0).map_err(|_| SyscallError::ENOMEM)?;
    }
    let count = (cb.listmount)(
        req.mnt_id,
        req.param,
        (flags & LISTMOUNT_REVERSE) != 0,
        out.as_mut_slice(),
    )?;
    if count > 0 {
        let mut raw = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, count * 8)
            .map_err(|_| SyscallError::ENOMEM)?;
        for (i, &id) in out.as_slice()[..count].iter().enumerate() {
            raw.as_mut_slice()[i * 8..i * 8 + 8].copy_from_slice(&id.to_ne_bytes());
        }
        copy_to_user(mnt_ids as *mut u8, raw.as_slice())?;
    }
    Ok(count)
}

// ============================================================================
// 2. Modern VFS / NS / MM / Sched 6.x (8 syscalls)
// ============================================================================

/// process_madvise(440) - advise kernel on memory usage of a process identified by `pidfd`.
pub(super) fn sys_process_madvise(
    pidfd: i32,
    vec: *const u8,
    vlen: usize,
    behavior: i32,
    flags: u32,
) -> SyscallResult {
    const MADV_WILLNEED: i32 = 3;
    const MADV_DONTNEED: i32 = 4;
    const MADV_COLD: i32 = 20;
    const MADV_PAGEOUT: i32 = 21;
    const MADV_POPULATE_READ: i32 = 22;
    const MADV_POPULATE_WRITE: i32 = 23;
    if flags != 0 || pidfd < 0 {
        return Err(if pidfd < 0 {
            SyscallError::EBADF
        } else {
            SyscallError::EINVAL
        });
    }
    if vlen > 1024 {
        return Err(SyscallError::EINVAL);
    }
    if !matches!(
        behavior,
        MADV_WILLNEED
            | MADV_DONTNEED
            | MADV_COLD
            | MADV_PAGEOUT
            | MADV_POPULATE_READ
            | MADV_POPULATE_WRITE
    ) {
        return Err(SyscallError::EINVAL);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (target_tgid, caller_ctx, caller_mm) =
        crate::process::with_process_ref(caller_pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(pidfd).ok_or(SyscallError::EBADF)?;
            let pfd = fd_obj
                .as_any()
                .downcast_ref::<PidFdFile>()
                .ok_or(SyscallError::EBADF)?;
            let lsm_ctx = lsm_process_ctx_from(&proc)?;
            Ok((pfd.target_tgid, lsm_ctx, alloc::sync::Arc::clone(&proc.mm)))
        })
        .ok_or(SyscallError::ESRCH)??;

    let target_proc = get_process(target_tgid).ok_or(SyscallError::ESRCH)?;
    let (
        target_ctx,
        target_mm,
        target_user_ns,
        target_mm_user_ns,
        target_dumpable,
        target_ids,
        target_cap_permitted,
    ) = {
        let tproc = target_proc.lock();
        if matches!(
            tproc.state,
            crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
        ) {
            return Err(SyscallError::ESRCH);
        }
        let tc_arc = tproc.shared_credentials();
        let tc = tc_arc.try_read().ok_or(SyscallError::EAGAIN)?;
        let uns = alloc::sync::Arc::clone(&tproc.user_ns);
        let ids = (
            uns.map_uid_from_ns(tc.uid),
            uns.map_uid_from_ns(tc.euid),
            uns.map_uid_from_ns(tc.suid),
            uns.map_gid_from_ns(tc.gid),
            uns.map_gid_from_ns(tc.egid),
            uns.map_gid_from_ns(tc.sgid),
        );
        let t_cap_perm = tc.cap_permitted;
        drop(tc);
        let (dumpable, mm_uns) = {
            let mm = tproc.mm.lock();
            (mm.dumpable, alloc::sync::Arc::clone(&mm.user_ns))
        };
        (
            lsm_process_ctx_from(&tproc)?,
            alloc::sync::Arc::clone(&tproc.mm),
            uns,
            mm_uns,
            dumpable,
            ids,
            t_cap_perm,
        )
    };
    let same_mm = alloc::sync::Arc::ptr_eq(&caller_mm, &target_mm);
    if !same_mm {
        // Enforce Linux `PTRACE_MODE_READ_FSCREDS` authorization using the
        // existing ptrace DAC + mm-dumpability helpers:
        // - Privileged override requires `CAP_SYS_PTRACE` (or root-ns `CapRights::ADMIN`)
        //   in a same-or-ancestor user namespace covering BOTH `target.user_ns` and
        //   `target.mm.user_ns` (never bare `CAP_SYS_ADMIN` in a child user namespace).
        // - Unprivileged access requires matching `user_ns`, `mm.dumpable`,
        //   host-mapped `fsuid`/`fsgid` matching target `{uid,euid,suid}`/`{gid,egid,sgid}`,
        //   AND `caller.cap_permitted` covering `target.cap_permitted`.
        let permitted =
            crate::process::with_process_ref(caller_pid, |process| -> Result<bool, SyscallError> {
                let p = process.lock();
                let c_arc = p.shared_credentials();
                let c = c_arc.try_read().ok_or(SyscallError::EAGAIN)?;
                let caller_uns = &p.user_ns;
                const CAP_SYS_PTRACE: u32 = 19;
                const CAP_SYS_NICE: u32 = 23;
                let has_root_sys_nice = caller_uns.is_root()
                    && (c.has_cap(CAP_SYS_NICE) || p.has_cap_rights(cap::CapRights::ADMIN));
                if !has_root_sys_nice {
                    return Ok(false);
                }
                let has_ptrace_cap = c.has_cap(CAP_SYS_PTRACE)
                    || (caller_uns.is_root() && p.has_cap_rights(cap::CapRights::ADMIN));
                let same_user_ns = alloc::sync::Arc::ptr_eq(caller_uns, &target_user_ns);
                let ns_over_target = same_user_ns
                    || crate::signal::user_namespace_is_strict_ancestor(
                        caller_uns,
                        &target_user_ns,
                    );
                let ns_over_mm = alloc::sync::Arc::ptr_eq(caller_uns, &target_mm_user_ns)
                    || crate::signal::user_namespace_is_strict_ancestor(
                        caller_uns,
                        &target_mm_user_ns,
                    );
                let cfsuid = caller_uns.map_uid_from_ns(c.fsuid);
                let cfsgid = caller_uns.map_gid_from_ns(c.fsgid);
                let (t_uid, t_euid, t_suid, t_gid, t_egid, t_sgid) = target_ids;
                let (dac_ok, _) = super::ptrace::ptrace_dac_permits(
                    has_ptrace_cap,
                    ns_over_target,
                    same_user_ns,
                    target_dumpable,
                    cfsuid,
                    cfsgid,
                    c.cap_effective,
                    t_uid,
                    t_euid,
                    t_suid,
                    t_gid,
                    t_egid,
                    t_sgid,
                    target_cap_permitted,
                );
                let mm_ok = super::ptrace::ptrace_mm_access_permits(
                    target_dumpable,
                    has_ptrace_cap,
                    ns_over_mm,
                );
                Ok(dac_ok && mm_ok)
            })
            .ok_or(SyscallError::ESRCH)??;
        if !permitted {
            return Err(SyscallError::EPERM);
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_ptrace(&caller_ctx, &target_ctx, lsm::ptrace_op::READ)
                .map_err(lsm_error_to_syscall)?;
        }
    }

    if matches!(
        behavior,
        MADV_DONTNEED | MADV_POPULATE_READ | MADV_POPULATE_WRITE
    ) && !same_mm
    {
        return Err(SyscallError::EOPNOTSUPP);
    }

    if vlen == 0 {
        return Ok(0);
    }
    if vec.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut total = 0usize;
    for i in 0..vlen {
        let ptr = (vec as usize)
            .checked_add(i * 16)
            .ok_or(SyscallError::EFAULT)? as *const u8;
        let mut iov = [0u8; 16];
        if let Err(e) = copy_from_user(&mut iov, ptr) {
            return if total > 0 { Ok(total) } else { Err(e) };
        }
        let base = u64::from_ne_bytes(iov[0..8].try_into().unwrap_or([0; 8])) as usize;
        let len = u64::from_ne_bytes(iov[8..16].try_into().unwrap_or([0; 8])) as usize;
        if len == 0 {
            continue;
        }
        let step_res: Result<(), SyscallError> = (|| {
            if (base & 0xfff) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
            let end = base
                .checked_add(len_aligned)
                .filter(|&e| e <= USER_SPACE_TOP)
                .ok_or(SyscallError::ENOMEM)?;
            if matches!(
                behavior,
                MADV_DONTNEED | MADV_POPULATE_READ | MADV_POPULATE_WRITE
            ) {
                // Same-process target: delegate directly to `sys_madvise`.
                sys_madvise(base, len, behavior)?;
                return Ok(());
            }
            // Verify full VMA coverage in target_mm before counting advisory bytes.
            {
                let mm = target_mm.lock();
                let mut cur = base;
                while cur < end {
                    let Some((&vma_start, &entry)) = mm.mmap_regions.range(..=cur).next_back()
                    else {
                        return Err(SyscallError::ENOMEM);
                    };
                    let vma_end = vma_start.saturating_add(mmap_region_len(entry));
                    if vma_end <= cur {
                        return Err(SyscallError::ENOMEM);
                    }
                    cur = vma_end;
                }
            }
            if behavior == MADV_PAGEOUT {
                let _ = crate::swap::swap_out_user_range_for_mm(
                    &target_proc,
                    &target_mm,
                    base,
                    len_aligned,
                )?;
            }
            Ok(())
        })();
        match step_res {
            Ok(()) => total = total.saturating_add(len),
            Err(e) => return if total > 0 { Ok(total) } else { Err(e) },
        }
    }
    Ok(total)
}

/// process_mrelease(448) - expedite memory reclamation of a dying process via `pidfd`.
pub(super) fn sys_process_mrelease(pidfd: i32, flags: u32) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if pidfd < 0 {
        return Err(SyscallError::EBADF);
    }
    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let target_tgid =
        crate::process::with_process_ref(caller_pid, |process| -> Result<_, SyscallError> {
            let proc = process.lock();
            let fd_obj = proc.get_fd(pidfd).ok_or(SyscallError::EBADF)?;
            let pfd = fd_obj
                .as_any()
                .downcast_ref::<PidFdFile>()
                .ok_or(SyscallError::EBADF)?;
            Ok(pfd.target_tgid)
        })
        .ok_or(SyscallError::ESRCH)??;

    let Some(target_proc) = get_process(target_tgid) else {
        return Ok(0);
    };
    let dying = {
        let tproc = target_proc.lock();
        matches!(
            tproc.state,
            crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
        )
    };
    if !dying {
        return Err(SyscallError::EINVAL);
    }
    Ok(0)
}

/// Fast-leaf `cachestat(fd, cstat_range, cstat, flags)` (451) using
/// `copy_from_user_safe_on_cpu` + `try_cachestat_fd_from_files_ptr` +
/// `copy_to_user_safe_on_cpu` without VFS callback indirection.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_cachestat_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: u32,
    cstat_range_ptr: *const u8,
    cstat_ptr: *mut u8,
    flags: u32,
) -> Option<SyscallResult> {
    if flags != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 || cstat_range_ptr.is_null() || cstat_ptr.is_null() {
        return None;
    }
    let mut range_raw = [0u8; 16];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut range_raw, cstat_range_ptr)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let off = u64::from_ne_bytes(range_raw[0..8].try_into().unwrap());
    let len = u64::from_ne_bytes(range_raw[8..16].try_into().unwrap());
    let res = unsafe { crate::process::try_cachestat_fd_from_files_ptr(files_ptr, fd_i32) }?;
    let (file_size, is_regular, supports_ram_cache) = match res {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if !is_regular {
        return Some(Err(SyscallError::EINVAL));
    }
    if !supports_ram_cache {
        return Some(Err(SyscallError::EOPNOTSUPP));
    }
    let nr_cache = if off >= file_size {
        0
    } else {
        let end = if len == 0 {
            file_size
        } else {
            off.saturating_add(len).min(file_size)
        };
        if end <= off {
            0
        } else {
            let first_pg = off / 4096;
            let last_pg = (end - 1) / 4096;
            last_pg.saturating_sub(first_pg).saturating_add(1)
        }
    };
    let mut out_raw = [0u8; 40];
    out_raw[0..8].copy_from_slice(&nr_cache.to_ne_bytes());
    if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, cstat_ptr, &out_raw).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    Some(Ok(0))
}

/// cachestat(451) - query page cache residency statistics for a file range.
pub(super) fn sys_cachestat(
    fd: u32,
    cstat_range_ptr: *const u8,
    cstat_ptr: *mut u8,
    flags: u32,
) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    let fd_i32 = fd as i32;
    if fd_i32 < 0 {
        return Err(SyscallError::EBADF);
    }
    let range: CachestatRange = copy_struct_in(cstat_range_ptr)?;
    let cb = get_vfs_modern_mount_callbacks()?;
    let (nr_cache, nr_dirty, nr_writeback, nr_evicted, nr_recently_evicted) =
        (cb.cachestat)(fd_i32, range.off, range.len)?;
    let out = Cachestat {
        nr_cache,
        nr_dirty,
        nr_writeback,
        nr_evicted,
        nr_recently_evicted,
    };
    copy_struct_out(cstat_ptr, &out)?;
    Ok(0)
}

/// Fast-leaf `file_getattr(468)` using single-probe `on_cpu` usercopy.
#[inline(never)]
pub(super) fn sys_file_getattr_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    dfd: i32,
    filename: *const u8,
    ufsx: *mut u8,
    usize_arg: usize,
    at_flags: u32,
) -> Option<SyscallResult> {
    let attr_sz = core::mem::size_of::<VfsFileAttr>();
    if usize_arg < attr_sz || usize_arg > 4096 {
        return Some(Err(SyscallError::EINVAL));
    }
    if (at_flags & !(AT_EMPTY_PATH_U32 | AT_SYMLINK_NOFOLLOW_U32)) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if ufsx.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = match get_vfs_modern_mount_callbacks() {
        Ok(c) => c,
        Err(e) => return Some(Err(e)),
    };
    let attr = if filename.is_null() {
        if (at_flags & AT_EMPTY_PATH_U32) == 0 {
            return Some(Err(SyscallError::EFAULT));
        }
        match (cb.file_getattr)(dfd, None, at_flags) {
            Ok(a) => a,
            Err(e) => return Some(Err(e)),
        }
    } else {
        let addr = filename as usize;
        let probe_len = (4096 - (addr & 0xfff)).min(128);
        let mut pbuf = [0u8; 128];
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut pbuf[..probe_len], filename)
            .is_err()
        {
            return None;
        }
        let nul = pbuf[..probe_len].iter().position(|&b| b == 0)?;
        let pstr = core::str::from_utf8(&pbuf[..nul]).ok()?;
        match (cb.file_getattr)(dfd, Some(pstr), at_flags) {
            Ok(a) => a,
            Err(e) => return Some(Err(e)),
        }
    };
    // lint-repr-c-copy: allow (VfsFileAttr is dense Linux ABI struct)
    let raw =
        unsafe { core::slice::from_raw_parts(&attr as *const VfsFileAttr as *const u8, attr_sz) };
    if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, ufsx, raw).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    if usize_arg > attr_sz {
        let zeros = [0u8; 64];
        let mut off = attr_sz;
        while off < usize_arg {
            let chunk = (usize_arg - off).min(zeros.len());
            let Some(dst) = (ufsx as usize).checked_add(off) else {
                return Some(Err(SyscallError::EFAULT));
            };
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, dst as *mut u8, &zeros[..chunk])
                .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            off += chunk;
        }
    }
    Some(Ok(0))
}

/// file_getattr(468) - Linux 6.17 query extended inode attributes (`struct file_attr`).
pub(super) fn sys_file_getattr(
    dfd: i32,
    filename: *const u8,
    ufsx: *mut u8,
    usize_arg: usize,
    at_flags: u32,
) -> SyscallResult {
    if usize_arg < core::mem::size_of::<VfsFileAttr>() || usize_arg > 4096 {
        return Err(SyscallError::EINVAL);
    }
    if (at_flags & !(AT_EMPTY_PATH_U32 | AT_SYMLINK_NOFOLLOW_U32)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let cb = get_vfs_modern_mount_callbacks()?;
    let attr = if filename.is_null() {
        if (at_flags & AT_EMPTY_PATH_U32) == 0 {
            return Err(SyscallError::EFAULT);
        }
        (cb.file_getattr)(dfd, None, at_flags)?
    } else {
        with_user_path_str(filename, |p| (cb.file_getattr)(dfd, Some(p), at_flags))?
    };
    copy_struct_out(ufsx, &attr)?;
    if usize_arg > core::mem::size_of::<VfsFileAttr>() {
        let zeros = [0u8; 64];
        let mut off = core::mem::size_of::<VfsFileAttr>();
        while off < usize_arg {
            let chunk = (usize_arg - off).min(zeros.len());
            let dst = (ufsx as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            copy_to_user(dst, &zeros[..chunk])?;
            off += chunk;
        }
    }
    Ok(0)
}

/// file_setattr(469) - Linux 6.17 set extended inode attributes (`struct file_attr`).
pub(super) fn sys_file_setattr(
    dfd: i32,
    filename: *const u8,
    ufsx: *const u8,
    usize_arg: usize,
    at_flags: u32,
) -> SyscallResult {
    if (at_flags & !(AT_EMPTY_PATH_U32 | AT_SYMLINK_NOFOLLOW_U32)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let attr: VfsFileAttr =
        copy_extensible_struct_in(ufsx, usize_arg, core::mem::size_of::<VfsFileAttr>())?;
    let cb = get_vfs_modern_mount_callbacks()?;
    if filename.is_null() {
        if (at_flags & AT_EMPTY_PATH_U32) == 0 {
            return Err(SyscallError::EFAULT);
        }
        (cb.file_setattr)(dfd, None, at_flags, &attr)?;
    } else {
        with_user_path_str(filename, |p| {
            (cb.file_setattr)(dfd, Some(p), at_flags, &attr)
        })?;
    }
    Ok(0)
}

/// listns(470) - Linux 6.18 enumerate active namespaces visible to the caller.
pub(super) fn sys_listns(
    req_ptr: *const u8,
    ns_ids: *mut u64,
    nr_ns_ids: usize,
    flags: u32,
) -> SyscallResult {
    const CLONE_NEWTIME_U32: u32 = 0x0000_0080;
    const CLONE_NEWNS_U32: u32 = 0x0002_0000;
    const CLONE_NEWCGROUP_U32: u32 = 0x0200_0000;
    const CLONE_NEWUTS_U32: u32 = 0x0400_0000;
    const CLONE_NEWIPC_U32: u32 = 0x0800_0000;
    const CLONE_NEWUSER_U32: u32 = 0x1000_0000;
    const CLONE_NEWPID_U32: u32 = 0x2000_0000;
    const CLONE_NEWNET_U32: u32 = 0x4000_0000;
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if req_ptr.is_null() || (nr_ns_ids > 0 && ns_ids.is_null()) {
        return Err(SyscallError::EFAULT);
    }
    let mut size_bytes = [0u8; 4];
    copy_from_user(&mut size_bytes, req_ptr)?;
    let req_size = u32::from_ne_bytes(size_bytes) as usize;
    if req_size < 24 || req_size > 4096 {
        return Err(SyscallError::EINVAL);
    }
    let req: NsIdReq = copy_extensible_struct_in(req_ptr, req_size, 24)?;
    if req.spare != 0 || req.spare2 != 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (user_ns_ino, candidates) = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let own_pid_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        let user_ino = crate::namespace_proc_ino(crate::CLONE_NEWUSER, proc.user_ns.id().raw());
        (
            user_ino,
            [
                (
                    CLONE_NEWNS_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWNS, proc.mount_ns.id().raw()),
                ),
                (
                    CLONE_NEWCGROUP_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWCGROUP, proc.cgroup_ns.id().raw()),
                ),
                (
                    CLONE_NEWUTS_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWUTS, proc.uts_ns.id().raw()),
                ),
                (
                    CLONE_NEWIPC_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWIPC, proc.ipc_ns.id().raw()),
                ),
                (CLONE_NEWUSER_U32, user_ino),
                (
                    CLONE_NEWPID_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWPID, own_pid_ns.id().raw()),
                ),
                (
                    CLONE_NEWNET_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWNET, proc.net_ns.id().raw()),
                ),
                (
                    CLONE_NEWTIME_U32,
                    crate::namespace_proc_ino(crate::CLONE_NEWTIME, proc.time_ns.id().raw()),
                ),
            ],
        )
    })
    .ok_or(SyscallError::ESRCH)?;

    if req.user_ns_id != 0 && req.user_ns_id != user_ns_ino {
        return Ok(0);
    }

    let mut ids = [0u64; 8];
    let mut len = 0usize;
    for &(ns_type, id) in &candidates {
        if req.ns_type != 0 && (req.ns_type & ns_type) == 0 {
            continue;
        }
        if req.ns_id != 0 && id <= req.ns_id {
            continue;
        }
        if !ids[..len].contains(&id) {
            ids[len] = id;
            len += 1;
        }
    }
    ids[..len].sort_unstable();
    let count = len.min(nr_ns_ids);
    if count > 0 {
        let mut raw = [0u8; 64];
        for (i, &id) in ids[..count].iter().enumerate() {
            raw[i * 8..i * 8 + 8].copy_from_slice(&id.to_ne_bytes());
        }
        copy_to_user(ns_ids as *mut u8, &raw[..count * 8])?;
    }
    Ok(count)
}

/// rseq_slice_yield(471) - Linux 6.19 voluntarily end an rseq time-slice extension.
pub(super) fn sys_rseq_slice_yield() -> SyscallResult {
    if !crate::scheduler_hook::syscall_return_is_idle_gs_fast() {
        crate::scheduler_hook::force_reschedule();
    }
    Ok(0)
}

/// fchroot(472) - change root directory via an open directory descriptor.
pub(super) fn sys_fchroot(fd: i32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let cb = get_vfs_modern_mount_callbacks()?;
    (cb.fchroot)(fd)?;
    Ok(0)
}
