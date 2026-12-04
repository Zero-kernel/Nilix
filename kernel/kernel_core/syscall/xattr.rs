//! Extended attribute (`xattr`) syscall handlers (16 syscalls).
//!
//! Implements:
//! - Classic POSIX/Linux xattr: `setxattr(188)`, `lsetxattr(189)`, `fsetxattr(190)`,
//!   `getxattr(191)`, `lgetxattr(192)`, `fgetxattr(193)`, `listxattr(194)`,
//!   `llistxattr(195)`, `flistxattr(196)`, `removexattr(197)`, `lremovexattr(198)`,
//!   `fremovexattr(199)`.
//! - Linux 6.13 `*xattrat`: `setxattrat(463)`, `getxattrat(464)`,
//!   `listxattrat(465)`, `removexattrat(466)`.

use super::*;

const AT_SYMLINK_NOFOLLOW_XATTR: i32 = 0x100;
const AT_EMPTY_PATH_XATTR: i32 = 0x1000;
const XATTRAT_VALID_AT_FLAGS: i32 = AT_SYMLINK_NOFOLLOW_XATTR | AT_EMPTY_PATH_XATTR;

/// Linux `XATTR_SIZE_MAX` / `XATTR_LIST_MAX` (64 KiB).
const XATTR_MAX_IO_LEN: usize = 65_536;

/// Linux 6.13 `struct xattr_args` wire layout (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XattrArgs {
    value: u64,
    size: u32,
    flags: u32,
}

const _: () = assert!(core::mem::size_of::<XattrArgs>() == 16);

/// Stack buffer threshold for xattr value/list I/O before falling back to heap.
const XATTR_STACK_BUF_LEN: usize = 512;

/// Copy a NUL-terminated xattr name from user space onto an uninitialized stack buffer (zero memset/heap).
#[inline]
fn copy_xattr_name_stack<'a>(
    name: *const u8,
    buf: &'a mut [core::mem::MaybeUninit<u8>; 256],
) -> Result<&'a str, SyscallError> {
    if name.is_null() {
        return Err(SyscallError::EFAULT);
    }
    match crate::usercopy::copy_user_cstring_into_uninit(name, buf) {
        Ok(Some(bytes)) => {
            if bytes.is_empty() {
                return Err(SyscallError::ERANGE);
            }
            core::str::from_utf8(bytes).map_err(|_| SyscallError::EINVAL)
        }
        Ok(None) => Err(SyscallError::ERANGE),
        Err(()) => Err(SyscallError::EFAULT),
    }
}

fn do_setxattr(
    dirfd: i32,
    path: Option<*const u8>,
    at_flags: i32,
    name_ptr: *const u8,
    value_ptr: *const u8,
    size: usize,
    flags: u32,
) -> SyscallResult {
    if (at_flags & !XATTRAT_VALID_AT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if size > XATTR_MAX_IO_LEN {
        return Err(SyscallError::E2BIG);
    }
    if size > 0 && value_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut name_buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let name_str = copy_xattr_name_stack(name_ptr, &mut name_buf)?;
    let cb = get_vfs_xattr_notify_callbacks()?;

    let mut stack_val = [core::mem::MaybeUninit::<u8>::uninit(); XATTR_STACK_BUF_LEN];
    let heap_val: mm::AdmittedVec<u8>;
    let val_slice: &[u8] = if size == 0 {
        &[]
    } else if size <= XATTR_STACK_BUF_LEN {
        crate::usercopy::copy_from_user_uninit(&mut stack_val[..size], value_ptr)
            .map_err(|_| SyscallError::EFAULT)?;
        // SAFETY: `copy_from_user_uninit` initialized `stack_val[..size]`.
        // lint-repr-c-copy: allow (raw initialized xattr value byte buffer)
        unsafe { core::slice::from_raw_parts(stack_val.as_ptr().cast::<u8>(), size) }
    } else {
        let mut v = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, size)
            .map_err(|_| SyscallError::ENOMEM)?;
        crate::usercopy::copy_from_user_safe(v.as_mut_slice(), value_ptr)
            .map_err(|_| SyscallError::EFAULT)?;
        heap_val = v;
        heap_val.as_slice()
    };

    match path {
        Some(p) => with_user_path_str(p, |path_str| {
            (cb.setxattr)(dirfd, Some(path_str), at_flags, name_str, val_slice, flags)?;
            Ok(0)
        }),
        None => {
            (cb.setxattr)(dirfd, None, at_flags, name_str, val_slice, flags)?;
            Ok(0)
        }
    }
}

fn do_getxattr(
    dirfd: i32,
    path: Option<*const u8>,
    at_flags: i32,
    name_ptr: *const u8,
    value_ptr: *mut u8,
    size: usize,
) -> SyscallResult {
    if (at_flags & !XATTRAT_VALID_AT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if size > 0 && value_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut name_buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let name_str = copy_xattr_name_stack(name_ptr, &mut name_buf)?;
    let cb = get_vfs_xattr_notify_callbacks()?;
    let cap = size.min(XATTR_MAX_IO_LEN);

    if size == 0 {
        return match path {
            Some(p) => with_user_path_str(p, |path_str| {
                (cb.getxattr)(dirfd, Some(path_str), at_flags, name_str, None)
            }),
            None => (cb.getxattr)(dirfd, None, at_flags, name_str, None),
        };
    }

    if cap <= 64 {
        let mut small_out = [0u8; 64];
        let n = match path {
            Some(p) => with_user_path_str(p, |path_str| {
                (cb.getxattr)(
                    dirfd,
                    Some(path_str),
                    at_flags,
                    name_str,
                    Some(&mut small_out[..cap]),
                )
            })?,
            None => (cb.getxattr)(dirfd, None, at_flags, name_str, Some(&mut small_out[..cap]))?,
        };
        if n > 0 {
            crate::usercopy::copy_to_user_safe(value_ptr, &small_out[..n])
                .map_err(|_| SyscallError::EFAULT)?;
        }
        return Ok(n);
    }

    if cap <= XATTR_STACK_BUF_LEN {
        let mut stack_out = [0u8; XATTR_STACK_BUF_LEN];
        let n = match path {
            Some(p) => with_user_path_str(p, |path_str| {
                (cb.getxattr)(
                    dirfd,
                    Some(path_str),
                    at_flags,
                    name_str,
                    Some(&mut stack_out[..cap]),
                )
            })?,
            None => (cb.getxattr)(dirfd, None, at_flags, name_str, Some(&mut stack_out[..cap]))?,
        };
        if n > 0 {
            crate::usercopy::copy_to_user_safe(value_ptr, &stack_out[..n])
                .map_err(|_| SyscallError::EFAULT)?;
        }
        return Ok(n);
    }

    let mut out_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, cap)
        .map_err(|_| SyscallError::ENOMEM)?;
    let n = match path {
        Some(p) => with_user_path_str(p, |path_str| {
            (cb.getxattr)(
                dirfd,
                Some(path_str),
                at_flags,
                name_str,
                Some(out_buf.as_mut_slice()),
            )
        })?,
        None => (cb.getxattr)(
            dirfd,
            None,
            at_flags,
            name_str,
            Some(out_buf.as_mut_slice()),
        )?,
    };
    if n > 0 {
        crate::usercopy::copy_to_user_safe(value_ptr, &out_buf.as_slice()[..n])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(n)
}

fn do_listxattr(
    dirfd: i32,
    path: Option<*const u8>,
    at_flags: i32,
    list_ptr: *mut u8,
    size: usize,
) -> SyscallResult {
    if (at_flags & !XATTRAT_VALID_AT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if size > 0 && list_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let cb = get_vfs_xattr_notify_callbacks()?;
    let cap = size.min(XATTR_MAX_IO_LEN);

    if size == 0 {
        return match path {
            Some(p) => with_user_path_str(p, |path_str| {
                (cb.listxattr)(dirfd, Some(path_str), at_flags, None)
            }),
            None => (cb.listxattr)(dirfd, None, at_flags, None),
        };
    }

    if cap <= XATTR_STACK_BUF_LEN {
        let mut stack_out = [0u8; XATTR_STACK_BUF_LEN];
        let n = match path {
            Some(p) => with_user_path_str(p, |path_str| {
                (cb.listxattr)(dirfd, Some(path_str), at_flags, Some(&mut stack_out[..cap]))
            })?,
            None => (cb.listxattr)(dirfd, None, at_flags, Some(&mut stack_out[..cap]))?,
        };
        if n > 0 {
            crate::usercopy::copy_to_user_safe(list_ptr, &stack_out[..n])
                .map_err(|_| SyscallError::EFAULT)?;
        }
        return Ok(n);
    }

    let mut out_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, cap)
        .map_err(|_| SyscallError::ENOMEM)?;
    let n = match path {
        Some(p) => with_user_path_str(p, |path_str| {
            (cb.listxattr)(
                dirfd,
                Some(path_str),
                at_flags,
                Some(out_buf.as_mut_slice()),
            )
        })?,
        None => (cb.listxattr)(dirfd, None, at_flags, Some(out_buf.as_mut_slice()))?,
    };
    if n > 0 {
        crate::usercopy::copy_to_user_safe(list_ptr, &out_buf.as_slice()[..n])
            .map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(n)
}

fn do_removexattr(
    dirfd: i32,
    path: Option<*const u8>,
    at_flags: i32,
    name_ptr: *const u8,
) -> SyscallResult {
    if (at_flags & !XATTRAT_VALID_AT_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let mut name_buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let name_str = copy_xattr_name_stack(name_ptr, &mut name_buf)?;
    let cb = get_vfs_xattr_notify_callbacks()?;
    match path {
        Some(p) => with_user_path_str(p, |path_str| {
            (cb.removexattr)(dirfd, Some(path_str), at_flags, name_str)?;
            Ok(0)
        }),
        None => {
            (cb.removexattr)(dirfd, None, at_flags, name_str)?;
            Ok(0)
        }
    }
}

fn copy_xattr_args(uargs: *const u8, usize_arg: usize) -> Result<XattrArgs, SyscallError> {
    if usize_arg < core::mem::size_of::<XattrArgs>() || usize_arg > 4096 {
        return Err(SyscallError::EINVAL);
    }
    if uargs.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 16];
    crate::usercopy::copy_from_user_safe(&mut raw, uargs).map_err(|_| SyscallError::EFAULT)?;
    // Linux copy_struct_from_user: trailing bytes beyond known size must be zero.
    if usize_arg > 16 {
        let mut tail = [0u8; 64];
        let mut off = 16usize;
        while off < usize_arg {
            let chunk = (usize_arg - off).min(tail.len());
            let src = (uargs as usize)
                .checked_add(off)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            crate::usercopy::copy_from_user_safe(&mut tail[..chunk], src)
                .map_err(|_| SyscallError::EFAULT)?;
            if tail[..chunk].iter().any(|&b| b != 0) {
                return Err(SyscallError::E2BIG);
            }
            off += chunk;
        }
    }
    Ok(XattrArgs {
        value: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
        size: u32::from_ne_bytes(raw[8..12].try_into().unwrap()),
        flags: u32::from_ne_bytes(raw[12..16].try_into().unwrap()),
    })
}

pub(super) fn sys_setxattr(
    path: *const u8,
    name: *const u8,
    value: *const u8,
    size: usize,
    flags: u32,
) -> SyscallResult {
    do_setxattr(AT_FDCWD, Some(path), 0, name, value, size, flags)
}

pub(super) fn sys_lsetxattr(
    path: *const u8,
    name: *const u8,
    value: *const u8,
    size: usize,
    flags: u32,
) -> SyscallResult {
    do_setxattr(
        AT_FDCWD,
        Some(path),
        AT_SYMLINK_NOFOLLOW_XATTR,
        name,
        value,
        size,
        flags,
    )
}

pub(super) fn sys_fsetxattr(
    fd: i32,
    name: *const u8,
    value: *const u8,
    size: usize,
    flags: u32,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    do_setxattr(fd, None, AT_EMPTY_PATH_XATTR, name, value, size, flags)
}

pub(super) fn sys_getxattr(
    path: *const u8,
    name: *const u8,
    value: *mut u8,
    size: usize,
) -> SyscallResult {
    do_getxattr(AT_FDCWD, Some(path), 0, name, value, size)
}

pub(super) fn sys_lgetxattr(
    path: *const u8,
    name: *const u8,
    value: *mut u8,
    size: usize,
) -> SyscallResult {
    do_getxattr(
        AT_FDCWD,
        Some(path),
        AT_SYMLINK_NOFOLLOW_XATTR,
        name,
        value,
        size,
    )
}

pub(super) fn sys_fgetxattr(
    fd: i32,
    name: *const u8,
    value: *mut u8,
    size: usize,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    do_getxattr(fd, None, AT_EMPTY_PATH_XATTR, name, value, size)
}

pub(super) fn sys_listxattr(path: *const u8, list: *mut u8, size: usize) -> SyscallResult {
    do_listxattr(AT_FDCWD, Some(path), 0, list, size)
}

pub(super) fn sys_llistxattr(path: *const u8, list: *mut u8, size: usize) -> SyscallResult {
    do_listxattr(AT_FDCWD, Some(path), AT_SYMLINK_NOFOLLOW_XATTR, list, size)
}

pub(super) fn sys_flistxattr(fd: i32, list: *mut u8, size: usize) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    do_listxattr(fd, None, AT_EMPTY_PATH_XATTR, list, size)
}

pub(super) fn sys_removexattr(path: *const u8, name: *const u8) -> SyscallResult {
    do_removexattr(AT_FDCWD, Some(path), 0, name)
}

pub(super) fn sys_lremovexattr(path: *const u8, name: *const u8) -> SyscallResult {
    do_removexattr(AT_FDCWD, Some(path), AT_SYMLINK_NOFOLLOW_XATTR, name)
}

pub(super) fn sys_fremovexattr(fd: i32, name: *const u8) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    do_removexattr(fd, None, AT_EMPTY_PATH_XATTR, name)
}

pub(super) fn sys_setxattrat(
    dfd: i32,
    pathname: *const u8,
    at_flags: u32,
    name: *const u8,
    uargs: *const u8,
    usize_arg: usize,
) -> SyscallResult {
    let args = copy_xattr_args(uargs, usize_arg)?;
    do_setxattr(
        dfd,
        Some(pathname),
        at_flags as i32,
        name,
        args.value as *const u8,
        args.size as usize,
        args.flags,
    )
}

pub(super) fn sys_getxattrat(
    dfd: i32,
    pathname: *const u8,
    at_flags: u32,
    name: *const u8,
    uargs: *const u8,
    usize_arg: usize,
) -> SyscallResult {
    let args = copy_xattr_args(uargs, usize_arg)?;
    if args.flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    do_getxattr(
        dfd,
        Some(pathname),
        at_flags as i32,
        name,
        args.value as *mut u8,
        args.size as usize,
    )
}

pub(super) fn sys_listxattrat(
    dfd: i32,
    pathname: *const u8,
    at_flags: u32,
    list: *mut u8,
    size: usize,
) -> SyscallResult {
    do_listxattr(dfd, Some(pathname), at_flags as i32, list, size)
}

pub(super) fn sys_removexattrat(
    dfd: i32,
    pathname: *const u8,
    at_flags: u32,
    name: *const u8,
) -> SyscallResult {
    do_removexattr(dfd, Some(pathname), at_flags as i32, name)
}
