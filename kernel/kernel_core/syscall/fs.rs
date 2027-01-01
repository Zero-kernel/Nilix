//! Syscall family module: `fs` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// 文件I/O系统调用
// ============================================================================

/// sys_pipe - 创建匿名管道
///
/// 创建一个管道，返回两个文件描述符：
/// - fds[0]: 读端
/// - fds[1]: 写端
///
/// # Arguments
///
/// * `fds` - 指向用户空间的 i32[2] 数组，用于返回文件描述符
///
/// # Returns
///
/// 成功返回 0，失败返回错误码
pub(super) fn sys_pipe(fds: *mut i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    // Validate user pointer bounds; fault-tolerant `copy_to_user` catches
    // unmapped/read-only pages via the hardware exception table and rolls back
    // both FDs cleanly on EFAULT without a redundant 4-level software PT walk.
    if fds.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(fds as *mut u8, core::mem::size_of::<[i32; 2]>())?;

    // 获取回调函数指针（无锁原子读取）
    let create_fn = get_pipe_create_callback().ok_or(SyscallError::ENOSYS)?;

    // 在发布描述符前将预留的 [read_fd, write_fd] 写回用户空间，
    // copy_to_user 失败时直接取消预留，不与并发 CLONE_FILES 兄弟线程竞态。
    create_fn(
        0,
        &mut |read_fd, write_fd| {
            let fd_array = [read_fd, write_fd];
            // lint-repr-c-copy: allow (no-padding: [i32; 2] = 8 bytes, primitive array)
            let bytes = unsafe {
                core::slice::from_raw_parts(
                    fd_array.as_ptr() as *const u8,
                    core::mem::size_of::<[i32; 2]>(),
                )
            };
            copy_to_user(fds as *mut u8, bytes)
        },
        entry_proc,
    )?;

    Ok(0)
}

/// sys_pipe2 - 创建管道，带标志位
///
/// Extends sys_pipe with O_CLOEXEC and O_NONBLOCK flags.
///
/// # Arguments
///
/// * `fds` - 用户空间指针，写入 [read_fd, write_fd]
/// * `flags` - O_CLOEXEC (0x80000) and/or O_NONBLOCK (0x800)
///
/// # Returns
///
/// 0 on success, errno on failure
/// Tier-1 fast-leaf `pipe`/`pipe2` using pre-resolved `(cpu, pid)` and
/// `copy_to_user_safe_on_cpu` (single 8-byte `put_u64` store).
pub(super) fn sys_pipe2_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fds: *mut i32,
    flags: i32,
) -> SyscallResult {
    const O_CLOEXEC: i32 = 0x80000;
    const O_NONBLOCK: i32 = 0x800;
    const VALID_FLAGS: i32 = O_CLOEXEC | O_NONBLOCK;

    if flags & !VALID_FLAGS != 0 {
        return Err(SyscallError::EINVAL);
    }
    if fds.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(fds as *mut u8, core::mem::size_of::<[i32; 2]>())?;

    let create_fn = get_pipe_create_callback().ok_or(SyscallError::ENOSYS)?;
    create_fn(
        flags as u32,
        &mut |read_fd, write_fd| {
            let packed = (read_fd as u32 as u64) | ((write_fd as u32 as u64) << 32);
            crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                fds as *mut u8,
                &packed.to_ne_bytes(),
            )
            .map_err(|_| SyscallError::EFAULT)
        },
        None,
    )?;
    Ok(0)
}

pub(super) fn sys_pipe2(
    fds: *mut i32,
    flags: i32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // Validate flags (only O_CLOEXEC and O_NONBLOCK are supported)
    const O_CLOEXEC: i32 = 0x80000;
    const O_NONBLOCK: i32 = 0x800;
    const VALID_FLAGS: i32 = O_CLOEXEC | O_NONBLOCK;

    if flags & !VALID_FLAGS != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Validate user pointer bounds; fault-tolerant `copy_to_user` catches
    // unmapped/read-only pages via the hardware exception table and rolls back
    // both FDs cleanly on EFAULT without a redundant 4-level software PT walk.
    if fds.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(fds as *mut u8, core::mem::size_of::<[i32; 2]>())?;

    // Get pipe creation callback (lock-free)
    let create_fn = get_pipe_create_callback().ok_or(SyscallError::ENOSYS)?;

    // Prepare NONBLOCK and both CLOEXEC slots before publication.
    // The callback reserves both numeric descriptors within soft NOFILE,
    // copies them to user space before publication, and cancels both
    // reservations cleanly if copyout faults.
    create_fn(
        flags as u32,
        &mut |read_fd, write_fd| {
            let fd_array = [read_fd, write_fd];
            // lint-repr-c-copy: allow (no-padding: [i32; 2] = 8 bytes, primitive array)
            let bytes = unsafe {
                core::slice::from_raw_parts(
                    fd_array.as_ptr() as *const u8,
                    core::mem::size_of::<[i32; 2]>(),
                )
            };
            copy_to_user(fds as *mut u8, bytes)
        },
        entry_proc,
    )?;

    Ok(0)
}

/// sys_fcntl - 文件描述符控制操作
///
/// Minimal fcntl support for F_DUPFD, F_GETFD, F_SETFD, F_GETFL, F_SETFL.
///
/// # Arguments
///
/// * `fd` - 文件描述符
/// * `cmd` - 命令 (F_DUPFD, F_GETFD, F_SETFD, F_GETFL, F_SETFL)
/// * `arg` - 命令参数
///
/// # Returns
///
/// Command-dependent result or errno
/// Fast-leaf `fcntl(fd, F_GETFD | F_GETFL)` using lock-free per-CPU `FilesTable` pointer.
#[inline]
pub(super) fn sys_fcntl_get_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    cmd: i32,
) -> Option<SyscallResult> {
    const F_GETFD: i32 = 1;
    const FD_CLOEXEC: usize = 1;
    if files_ptr == 0 {
        return None;
    }
    Some(unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            if cmd == F_GETFD {
                if !files.fd_table.contains_key(&fd) {
                    return Err(SyscallError::EBADF);
                }
                Ok(if files.cloexec_fds.contains(&fd) {
                    FD_CLOEXEC
                } else {
                    0
                })
            } else {
                let descriptor = files.get_fd_direct(fd).ok_or(SyscallError::EBADF)?;
                descriptor.status_flags().map(|flags| flags as usize)
            }
        })
    })
}

/// Fast-leaf `ioctl(fd, FIOCLEX | FIONCLEX)` and `fcntl(fd, F_SETFD)` via `files_ptr`.
#[inline(never)]
pub(super) fn sys_ioctl_cloexec_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    cloexec: bool,
) -> Option<SyscallResult> {
    if files_ptr == 0 {
        return None;
    }
    Some(unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            if !files.fd_table.contains_key(&fd) {
                return Err(SyscallError::EBADF);
            }
            files
                .set_fd_cloexec(fd, cloexec)
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(0)
        })
    })
}

enum FionreadTarget {
    Immediate(usize),
    InetSocket {
        socket_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    UnixSocket {
        unix_id: u64,
        cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
        caller_ns_id: cap::NamespaceId,
    },
    PacketSocket {
        packet_id: u64,
        cached_sock: Option<Arc<crate::packet_sock::PacketSocketState>>,
        caller_ns_id: cap::NamespaceId,
    },
}

#[inline]
fn resolve_fionread_target_checked<F>(
    desc: &crate::process::FileDescriptor,
    caller_ns_id: cap::NamespaceId,
    mut check_cap: F,
) -> Result<Option<FionreadTarget>, SyscallError>
where
    F: FnMut(
        cap::CapId,
        &dyn Fn(&cap::CapEntry) -> Result<(), SyscallError>,
    ) -> Result<(), SyscallError>,
{
    if let Some(bytes) = desc.fionread_bytes_lockfree() {
        return Ok(Some(FionreadTarget::Immediate(bytes)));
    }
    let any = desc.as_any();
    if let Some(sf) = any.downcast_ref::<SocketFile>() {
        let cap_id = sf.cap_id_val();
        let socket_id = sf.socket_id;
        check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(()),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(Some(FionreadTarget::InetSocket {
            socket_id,
            caller_ns_id,
        }));
    }
    if let Some(usf) = any.downcast_ref::<UnixSocketFile>() {
        let cap_id = usf.cap_id_val();
        let unix_id = usf.unix_id;
        check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok(()),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(Some(FionreadTarget::UnixSocket {
            unix_id,
            cached_sock: usf.cached_sock_upgrade(),
            caller_ns_id,
        }));
    }
    if let Some(pkt) = any.downcast_ref::<PacketSocketFile>() {
        let cap_id = pkt.cap_id_val();
        let packet_id = pkt.packet_id;
        check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => Ok(()),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(Some(FionreadTarget::PacketSocket {
            packet_id,
            cached_sock: pkt.cached_sock_upgrade(),
            caller_ns_id,
        }));
    }
    Ok(None)
}

#[inline]
fn eval_fionread_target_opt(
    target: FionreadTarget,
    allow_yield: bool,
) -> Option<Result<i32, SyscallError>> {
    let bytes = match target {
        FionreadTarget::Immediate(n) => n,
        FionreadTarget::InetSocket {
            socket_id,
            caller_ns_id,
        } => {
            let Some(sock) = net::socket_table().get(socket_id) else {
                return Some(Err(SyscallError::EBADF));
            };
            if sock.net_ns_id != caller_ns_id {
                return Some(Err(SyscallError::EACCES));
            }
            match sock.fionread_bytes() {
                Ok(n) => n,
                Err(_) => return Some(Err(SyscallError::EINVAL)),
            }
        }
        FionreadTarget::UnixSocket {
            unix_id,
            cached_sock,
            caller_ns_id,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => match crate::unix_socket::get_unix_socket(unix_id) {
                    Some(s) => s,
                    None => return Some(Err(SyscallError::EBADF)),
                },
            };
            if sock.net_ns_id != caller_ns_id {
                return Some(Err(SyscallError::EACCES));
            }
            let res = if allow_yield {
                sock.fionread_bytes()
            } else {
                sock.try_fionread_bytes_nonblocking()?
            };
            match res {
                Ok(n) => n,
                Err(e) => return Some(Err(e)),
            }
        }
        FionreadTarget::PacketSocket {
            packet_id,
            cached_sock,
            caller_ns_id,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => match crate::packet_sock::get_packet_socket(packet_id) {
                    Some(s) => s,
                    None => return Some(Err(SyscallError::EBADF)),
                },
            };
            if sock.net_ns_id() != caller_ns_id {
                return Some(Err(SyscallError::EACCES));
            }
            match net::packet_sock::inet_raw_fionread_bytes(packet_id) {
                Ok(Some(n)) => n,
                Ok(None) => return Some(Err(SyscallError::ENOTTY)),
                Err(()) => return Some(Err(SyscallError::EBADF)),
            }
        }
    };
    Some(Ok(bytes.min(i32::MAX as usize) as i32))
}

#[inline]
fn eval_fionread_target(target: FionreadTarget) -> Result<i32, SyscallError> {
    eval_fionread_target_opt(target, true).expect("blocking eval_fionread_target always resolves")
}

/// Fast-leaf `ioctl(fd, FIONREAD, arg)` for pipes, AF_UNIX, INET, and IPv4 raw sockets.
///
/// Validates socket capability objects and captures the caller's network namespace
/// under `(files_ptr, cap_ptr)`, dropping both locks BEFORE acquiring any socket
/// sub-lock or performing usercopy.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_ioctl_fionread_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    caller_ns_id: cap::NamespaceId,
    fd: i32,
    arg: u64,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let target = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(desc) = files.get_fd_direct(fd) else {
                return Err(SyscallError::EBADF);
            };
            resolve_fionread_target_checked(&desc, caller_ns_id, |cap_id, check| {
                cap_table
                    .with_entry(cap_id, check)
                    .map_err(cap_error_to_syscall)?
            })
        })
    };
    let target = match target {
        Ok(Some(t)) => t,
        Ok(None) => return None,
        Err(e) => return Some(Err(e)),
    };
    // Non-yielding evaluation: if a contended AF_UNIX datagram ring would
    // require `cond_resched()`, fall back to full `sys_ioctl` so `cpu` never
    // goes stale before `copy_to_user_safe_on_cpu`.
    let bytes_i32 = match eval_fionread_target_opt(target, false)? {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if arg == 0 {
        return Some(Err(SyscallError::EFAULT));
    }
    let raw = bytes_i32.to_ne_bytes();
    if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, arg as *mut u8, &raw).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    Some(Ok(0))
}

pub(super) fn sys_fcntl(
    fd: i32,
    cmd: i32,
    arg: u64,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // fcntl command constants
    const F_DUPFD: i32 = 0;
    const F_GETFD: i32 = 1;
    const F_SETFD: i32 = 2;
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const F_GETLK: i32 = 5;
    const F_SETLK: i32 = 6;
    const F_SETLKW: i32 = 7;
    const F_SETOWN: i32 = 8;
    const F_GETOWN: i32 = 9;
    const F_OFD_GETLK: i32 = 36;
    const F_OFD_SETLK: i32 = 37;
    const F_OFD_SETLKW: i32 = 38;
    const F_DUPFD_CLOEXEC: i32 = 1030;
    const F_SETPIPE_SZ: i32 = 1031;
    const F_GETPIPE_SZ: i32 = 1032;
    const F_ADD_SEALS: i32 = 1033;
    const F_GET_SEALS: i32 = 1034;

    // FD_CLOEXEC flag
    const FD_CLOEXEC: i32 = 1;

    let with_current_proc = |f: &mut dyn FnMut(&ProcessArc) -> SyscallResult| -> SyscallResult {
        if let Some(proc_arc) = entry_proc {
            f(proc_arc)
        } else {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, f).ok_or(SyscallError::ESRCH)?
        }
    };

    match cmd {
        F_DUPFD | F_DUPFD_CLOEXEC => {
            // Duplicate fd to lowest-numbered fd >= arg.
            // PROPER FIX (supersedes the fail-closed EINVAL stopgap):
            // per-fd CLOEXEC tracking exists (Process::cloexec_fds, R39-4) —
            // F_DUPFD_CLOEXEC is F_DUPFD + set_fd_cloexec on the new fd,
            // mirroring sys_dup3's O_CLOEXEC handling.
            // Drop any rejected descriptor strictly OUTSIDE both the PCB lock
            // and `PROCESS_TABLE.read()` (R155-3 lock-order invariant).
            let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
            let res = with_current_proc(&mut |process_arc| {
                let mut proc = process_arc.lock();

                if arg >= proc.effective_fd_limit() as u64 {
                    return Err(SyscallError::EINVAL);
                }
                let min_fd = arg as i32;

                // One FilesTable transaction clones the descriptor, acquires its
                // capability refcount before publication, charges files.max, and
                // installs the FD + CLOEXEC marker atomically.
                let new_fd = proc.dup_fd_from_with_cloexec(
                    fd,
                    min_fd,
                    cmd == F_DUPFD_CLOEXEC,
                    &mut rejected_fd,
                )?;

                Ok(new_fd as usize)
            });
            drop(rejected_fd);
            res
        }

        F_GETFD => {
            // Get file descriptor flags (only FD_CLOEXEC is defined) under ONE
            // `files.lock()` acquisition.
            with_current_proc(&mut |process_arc| {
                let proc = process_arc.lock();
                let files = proc.files.lock();
                if !files.fd_table.contains_key(&fd) {
                    return Err(SyscallError::EBADF);
                }
                if files.cloexec_fds.contains(&fd) {
                    Ok(FD_CLOEXEC as usize)
                } else {
                    Ok(0)
                }
            })
        }

        F_SETFD => {
            // Set file descriptor flags (only FD_CLOEXEC is defined).
            let flags = arg as i32;

            // Only FD_CLOEXEC is valid
            if flags & !FD_CLOEXEC != 0 {
                return Err(SyscallError::EINVAL);
            }

            with_current_proc(&mut |process_arc| {
                let mut proc = process_arc.lock();

                // Check if fd exists (existence-gate BEFORE mutating the mark, so
                // cloexec_fds can never hold an entry for an absent fd —
                // INV: cloexec_fds ⊆ fd_table keys, relied on by exec's drain).
                proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

                proc.set_fd_cloexec(fd, flags & FD_CLOEXEC != 0)
                    .map_err(|_| SyscallError::ENOMEM)?;

                Ok(0)
            })
        }

        F_GETFL => {
            // Get file status flags
            with_current_proc(&mut |process_arc| {
                let proc = process_arc.lock();
                let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                descriptor.status_flags().map(|flags| flags as usize)
            })
        }

        F_SETFL => with_current_proc(&mut |process_arc| {
            let proc = process_arc.lock();
            let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            descriptor.set_status_flags(arg as u32)?;
            Ok(0)
        }),

        F_GETPIPE_SZ => {
            let cloned = with_current_proc(&mut |process_arc| {
                let proc = process_arc.lock();
                let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                let res = descriptor.pipe_size();
                res
            })?;
            Ok(cloned)
        }

        F_SETPIPE_SZ => {
            // Linux `fs/pipe.c`: reject negative `i32`/`long` and any 64-bit
            // size > `i32::MAX` without truncating upper 32 bits.
            if arg > i32::MAX as u64 {
                return Err(SyscallError::EINVAL);
            }
            let raw_size = arg as usize;
            // Clone the descriptor under PCB lock and perform heap-admitted pipe
            // buffer resize strictly outside the Process lock.
            let mut desc_opt: Option<crate::process::FileDescriptor> = None;
            with_current_proc(&mut |process_arc| {
                let proc = process_arc.lock();
                let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                desc_opt = Some(
                    descriptor
                        .try_clone_box()
                        .map_err(|_| SyscallError::ENOMEM)?,
                );
                Ok(0)
            })?;
            let desc = desc_opt.ok_or(SyscallError::EBADF)?;
            let new_size = desc.set_pipe_size(raw_size as usize)?;
            drop(desc);
            Ok(new_size)
        }

        F_GETLK | F_SETLK | F_SETLKW | F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW => {
            if fd < 0 {
                return Err(SyscallError::EBADF);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let cb = get_vfs_posix_lock_callbacks().ok_or(SyscallError::ENOSYS)?;
            let mut raw = [0u8; 32];
            crate::usercopy::copy_from_user_safe(&mut raw, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let write_back = (cb.fcntl_lock)(fd, cmd, &mut raw)?;
            if write_back {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &raw)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(0)
        }

        1024 | 1025 => {
            // F_SETLEASE (1024) / F_GETLEASE (1025)
            if fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let cb = get_vfs_lease_handle_callbacks()?;
            (cb.fcntl_lease)(fd, cmd, arg as i32)
        }

        F_SETOWN => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = process_arc.lock();
            proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let _owner = arg as i32;
            Ok(0)
        }

        F_GETOWN => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let proc = process_arc.lock();
            proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            Ok(0)
        }

        F_GET_SEALS => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let descriptor = {
                let proc = process_arc.lock();
                let d = proc
                    .get_fd(fd)
                    .ok_or(SyscallError::EBADF)?
                    .try_clone_box()
                    .map_err(|_| SyscallError::ENOMEM)?;
                d
            };
            descriptor.fcntl_get_seals().map(|seals| seals as usize)
        }

        F_ADD_SEALS => {
            if arg > u32::MAX as u64 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let process_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let descriptor = {
                let proc = process_arc.lock();
                let d = proc
                    .get_fd(fd)
                    .ok_or(SyscallError::EBADF)?
                    .try_clone_box()
                    .map_err(|_| SyscallError::ENOMEM)?;
                d
            };
            descriptor.fcntl_add_seals(arg as u32)?;
            Ok(0)
        }

        _ => {
            // Unsupported fcntl command
            Err(SyscallError::EINVAL)
        }
    }
}

/// `memfd_create(2)` (Linux x86-64 syscall 319) — create an anonymous
/// memory-backed regular file descriptor supporting `F_ADD_SEALS`/`F_GET_SEALS`,
/// `read`/`write`/`ftruncate`/`lseek`/`fstat`/`mmap`, `dup`/`fork`, and `SCM_RIGHTS`.
pub(super) fn sys_memfd_create(name: *const u8, flags: u32) -> SyscallResult {
    use crate::usercopy::copy_user_cstring;

    const MFD_CLOEXEC: u32 = 0x0001;
    const MFD_ALLOW_SEALING: u32 = 0x0002;
    const MFD_NOEXEC_SEAL: u32 = 0x0008;
    const MFD_EXEC: u32 = 0x0010;
    const MFD_SUPPORTED: u32 = MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_NOEXEC_SEAL | MFD_EXEC;
    const MFD_NAME_MAX_LEN: usize = 249;

    if (flags & !MFD_SUPPORTED) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MFD_NOEXEC_SEAL) != 0 && (flags & MFD_EXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if name.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let name_bytes = copy_user_cstring(name).map_err(|_| SyscallError::EFAULT)?;
    if name_bytes.len() > MFD_NAME_MAX_LEN {
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let vfs_cb = get_vfs_extended_callbacks()?;

    let cloexec = (flags & MFD_CLOEXEC) != 0;
    let allow_sealing = (flags & MFD_ALLOW_SEALING) != 0;
    let noexec_seal = (flags & MFD_NOEXEC_SEAL) != 0;
    let open_flags: u32 = 2 | if cloexec { 0x80000 } else { 0 };

    let credentials = process.lock().shared_credentials();
    let credential_authorization = credentials.begin_authorization();
    let cred_gen_before = credentials.generation();

    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let prepared = (vfs_cb.create_memfd)(allow_sealing, noexec_seal, &credential_authorization)?;
    publish_prepared_open(
        &process,
        open_flags,
        prepared,
        fd_reservation,
        credential_authorization,
        cred_gen_before,
    )
}

/// sys_pread64 - 从文件描述符在指定偏移量读取数据
///
/// Positioned read (does not change fd offset).
/// proper fix (supersedes the ENOSYS stopgap): wire to VFS_PREAD_CALLBACK.
///
/// # Arguments
///
/// * `fd` - 文件描述符
/// * `buf` - 用户缓冲区
/// * `count` - 要读取的字节数
/// * `offset` - 文件偏移量
///
/// # Returns
///
/// Number of bytes read or errno
/// Single-lock FD classifier for `pread64`/`pwrite64`: rejects `ConsoleFile`
/// with `ESPIPE`, returns an inline `OwnedDirectRw` when supported, or pins the
/// `FileDescriptor` for direct `pwrite_file` dispatch (never re-resolving `fd`).
enum PositionedFd {
    Direct(crate::poll::OwnedDirectRw),
    Fallback(crate::process::FileDescriptor),
}

#[inline]
fn classify_positioned_fd(fd: i32) -> Result<PositionedFd, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        if descriptor
            .as_any()
            .downcast_ref::<crate::process::ConsoleFile>()
            .is_some()
        {
            return Err(SyscallError::ESPIPE);
        }
        if let Some(direct) = descriptor.direct_rw_arm() {
            Ok(PositionedFd::Direct(direct))
        } else {
            let pinned = descriptor
                .try_clone_box()
                .map_err(|_| SyscallError::ENOMEM)?;
            Ok(PositionedFd::Fallback(pinned))
        }
    })
    .ok_or(SyscallError::ESRCH)?
}

#[inline]
fn fallback_pwrite_pinned(
    file: &crate::process::FileDescriptor,
    data: &[u8],
    offset: u64,
) -> Result<usize, SyscallError> {
    // VFS handles implement pwrite_file. Other descriptor types are not
    // seekable: a numeric VFS callback could instead find a replacement file.
    file.pwrite_file_chunk(offset, data)
        .unwrap_or(Err(SyscallError::ESPIPE))
}

#[inline]
fn fallback_fsync_pinned(
    file: &crate::process::FileDescriptor,
    rwf_flags: u32,
) -> Result<(), SyscallError> {
    file.sync_write_barrier(rwf_flags)
}

pub(super) fn sys_pread64(fd: i32, buf: *mut u8, count: usize, offset: i64) -> SyscallResult {
    let target = classify_positioned_fd(fd)?;

    // Validate offset (must be non-negative)
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }

    // Preserve unclamped count so O_DIRECT rejects unaligned sizes > MAX_RW_SIZE.
    let orig_count = count;
    // Linux/POSIX short-read semantics: clamp count to MAX_RW_SIZE instead of E2BIG.
    let count = match count {
        0 => return Ok(0),
        c if c > MAX_RW_SIZE => MAX_RW_SIZE,
        c => c,
    };

    // Validate user buffer early
    validate_user_ptr_mut(buf, count)?;

    if let PositionedFd::Direct(ref direct) = target {
        if let Some(align) = direct.direct_io_align() {
            if !(buf as usize).is_multiple_of(align)
                || !(offset as u64).is_multiple_of(align as u64)
                || !orig_count.is_multiple_of(align)
            {
                return Err(SyscallError::EINVAL);
            }
        }
    }

    // stack-inline <= 4 KiB (zero heap), admitted heap otherwise.
    // Stream large positioned reads (> 64 KiB) in 32 KiB chunks so a single
    // request never exceeds the per-thread-group BlockingIo scratch ceiling.
    const PREAD_CHUNK_TRIGGER: usize = 64 * 1024;
    const PREAD_CHUNK_BYTES: usize = 32 * 1024;
    if count > PREAD_CHUNK_TRIGGER {
        let mut tmp = IoScratchBuffer::try_zeroed(PREAD_CHUNK_BYTES)?;
        let mut total_read = 0usize;
        let mut cur_off = offset as u64;
        while total_read < count {
            let chunk = (count - total_read).min(PREAD_CHUNK_BYTES);
            let res = match &target {
                PositionedFd::Direct(direct) => {
                    direct.pread(cur_off, &mut tmp.as_mut_slice()[..chunk])
                }
                PositionedFd::Fallback(_) => match get_vfs_pread_callback() {
                    Some(pread_fn) => pread_fn(fd, &mut tmp.as_mut_slice()[..chunk], cur_off),
                    None => Err(SyscallError::ENOSYS),
                },
            };
            match res {
                Ok(0) => break,
                Ok(n) => {
                    let n = n.min(chunk);
                    let dst = (buf as usize)
                        .checked_add(total_read)
                        .ok_or(SyscallError::EFAULT)? as *mut u8;
                    if let Err(e) = copy_to_user(dst, &tmp.as_slice()[..n]) {
                        if total_read > 0 {
                            return Ok(total_read);
                        }
                        return Err(e);
                    }
                    total_read += n;
                    cur_off = cur_off
                        .checked_add(n as u64)
                        .ok_or(SyscallError::EOVERFLOW)?;
                    if n < chunk {
                        break;
                    }
                    if total_read < count {
                        crate::scheduler_hook::cond_resched();
                        if current_pid()
                            .and_then(crate::signal::pending_fatal_signal)
                            .is_some()
                        {
                            return Ok(total_read);
                        }
                    }
                }
                Err(e) => {
                    if total_read > 0 {
                        return Ok(total_read);
                    }
                    return Err(e);
                }
            }
        }
        return Ok(total_read);
    }

    let mut tmp = IoScratchBuffer::try_zeroed(count)?;

    // Call positioned read (does not mutate fd offset)
    let bytes_read = match target {
        PositionedFd::Direct(direct) => direct.pread(offset as u64, tmp.as_mut_slice())?,
        PositionedFd::Fallback(_) => {
            let pread_fn = get_vfs_pread_callback().ok_or(SyscallError::ENOSYS)?;
            pread_fn(fd, tmp.as_mut_slice(), offset as u64)?
        }
    };
    // Clamp reported count before slicing/copying.
    let bytes_read = bytes_read.min(tmp.len());

    // Copy result to user space
    if bytes_read > 0 {
        copy_to_user(buf, &tmp.as_slice()[..bytes_read])?;
    }

    Ok(bytes_read)
}

/// sys_pwrite64 - 向文件描述符在指定偏移量写入数据
///
/// Positioned write (does not change fd offset) via the pinned file description.
///
/// # Arguments
///
/// * `fd` - 文件描述符
/// * `buf` - 用户缓冲区
/// * `count` - 要写入的字节数
/// * `offset` - 文件偏移量
///
/// # Returns
///
/// Number of bytes written or errno
pub(super) fn sys_pwrite64(fd: i32, buf: *const u8, count: usize, offset: i64) -> SyscallResult {
    sys_pwrite64_with_flags(fd, buf, count, offset, 0)
}

pub(super) fn sys_pwrite64_with_flags(
    fd: i32,
    buf: *const u8,
    count: usize,
    offset: i64,
    rwf_flags: u32,
) -> SyscallResult {
    if (rwf_flags & !(0x02u32 | 0x04u32)) != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let target = classify_positioned_fd(fd)?;

    // Validate offset (must be non-negative)
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }

    // Preserve unclamped count so O_DIRECT rejects unaligned sizes > MAX_RW_SIZE.
    let orig_count = count;
    // Linux/POSIX short-write semantics: clamp count to MAX_RW_SIZE instead of E2BIG.
    let count = match count {
        0 => return Ok(0),
        c if c > MAX_RW_SIZE => MAX_RW_SIZE,
        c => c,
    };

    // Validate user buffer early
    validate_user_ptr(buf, count)?;

    if let PositionedFd::Direct(ref direct) = target {
        if let Some(align) = direct.direct_io_align() {
            if !(buf as usize).is_multiple_of(align) || !orig_count.is_multiple_of(align) {
                return Err(SyscallError::EINVAL);
            }
        }
    }

    pwrite_pinned_with_flags(
        &target,
        offset as u64,
        count,
        rwf_flags,
        |dst, off_in_buf| {
            let src = (buf as usize)
                .checked_add(off_in_buf)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            copy_from_user(dst, src)
        },
    )
}

/// Compute the effective byte budget for a regular-file positioned write
/// (`pwrite64` / `pwritev` / `pwritev2`) under the caller's `RLIMIT_FSIZE`.
fn check_rlimit_fsize_positioned_write(
    target: &PositionedFd,
    offset: u64,
    len: usize,
    rwf_flags: u32,
) -> Result<usize, SyscallError> {
    let rlim = crate::process::current_rlimit_fsize();
    if len == 0 || rlim == crate::process::RLIM_INFINITY {
        return Ok(len);
    }
    match target {
        PositionedFd::Direct(direct) => {
            if !direct.enforces_rlimit_fsize() {
                return Ok(len);
            }
            direct.preflight_write(Some(offset), len, rwf_flags)?;
            let append = (direct.is_append_mode() || (rwf_flags & RWF_APPEND != 0))
                && (rwf_flags & RWF_NOAPPEND == 0);
            let eff_off = if append {
                direct.current_write_offset(rwf_flags).unwrap_or(offset)
            } else {
                offset
            };
            crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                eff_off,
                len,
                direct.direct_io_align(),
                current_pid(),
            )
        }
        PositionedFd::Fallback(file) => {
            let Ok(st) = file.stat() else {
                return Ok(len);
            };
            if (st.mode & S_IFMT_MASK) != S_IFREG_MODE {
                return Ok(len);
            }
            let is_append = (file.status_flags().unwrap_or(0) & O_APPEND_FLAG) != 0
                || (rwf_flags & RWF_APPEND) != 0;
            let append = is_append && (rwf_flags & RWF_NOAPPEND == 0);
            let eff_off = if append {
                u64::try_from(st.size).unwrap_or(0)
            } else {
                offset
            };
            crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                eff_off,
                len,
                None,
                current_pid(),
            )
        }
    }
}

/// Compute the effective byte budget for a current-offset regular-file write
/// (`write` / `writev` / `pwritev2(..., -1)`) under the caller's `RLIMIT_FSIZE`.
fn check_rlimit_fsize_pinned_write(
    target: &PinnedWrite,
    len: usize,
    rwf_flags: u32,
) -> Result<usize, SyscallError> {
    let rlim = crate::process::current_rlimit_fsize();
    if len == 0 || rlim == crate::process::RLIM_INFINITY {
        return Ok(len);
    }
    match target {
        PinnedWrite::Console(_) => Ok(len),
        PinnedWrite::Direct { rw: direct, .. } => {
            if !direct.enforces_rlimit_fsize() {
                return Ok(len);
            }
            direct.preflight_write(None, len, rwf_flags)?;
            let Some(eff_off) = direct.current_write_offset(rwf_flags) else {
                return Ok(len);
            };
            crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                eff_off,
                len,
                direct.direct_io_align(),
                current_pid(),
            )
        }
        PinnedWrite::File(file) => {
            if file.fuse_dev_endpoint().is_some() || file.atomic_write_limit() > 0 {
                return Ok(len);
            }
            let Ok(st) = file.stat() else {
                return Ok(len);
            };
            if (st.mode & S_IFMT_MASK) != S_IFREG_MODE {
                return Ok(len);
            }
            let is_append = (file.status_flags().unwrap_or(0) & O_APPEND_FLAG) != 0
                || (rwf_flags & RWF_APPEND) != 0;
            let append = is_append && (rwf_flags & RWF_NOAPPEND == 0);
            let eff_off = if append {
                u64::try_from(st.size).unwrap_or(0)
            } else {
                seek_pinned_cur(file, 0)?
            };
            crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                eff_off,
                len,
                None,
                current_pid(),
            )
        }
    }
}

fn pwrite_pinned_with_flags(
    target: &PositionedFd,
    offset: u64,
    count: usize,
    rwf_flags: u32,
    mut copy_in: impl FnMut(&mut [u8], usize) -> Result<(), SyscallError>,
) -> SyscallResult {
    if count == 0 {
        return Ok(0);
    }
    let count = check_rlimit_fsize_positioned_write(target, offset, count, rwf_flags)?;
    // stack-inline <= 4 KiB (zero heap, no redundant pre-zeroing),
    // admitted heap otherwise. Stream > 64 KiB in 32 KiB chunks to stay
    // below the per-thread-group BlockingIo scratch ceiling.
    const PWRITE_CHUNK_TRIGGER: usize = 64 * 1024;
    const PWRITE_CHUNK_BYTES: usize = 32 * 1024;
    if count > PWRITE_CHUNK_TRIGGER {
        let mut tmp = IoScratchBuffer::try_zeroed(PWRITE_CHUNK_BYTES)?;
        let mut total_written = 0usize;
        let mut cur_off = offset;
        while total_written < count {
            let chunk = (count - total_written).min(PWRITE_CHUNK_BYTES);
            if let Err(e) = copy_in(&mut tmp.as_mut_slice()[..chunk], total_written) {
                if total_written > 0 {
                    crate::bdi_flush::balance_dirty_pages();
                    match target {
                        PositionedFd::Direct(direct) => direct.sync_barrier(rwf_flags)?,
                        PositionedFd::Fallback(file) => fallback_fsync_pinned(file, rwf_flags)?,
                    }
                    return Ok(total_written);
                }
                return Err(e);
            }
            let res = match target {
                PositionedFd::Direct(direct) => direct.pwrite_flags_with_rlimit(
                    cur_off,
                    &tmp.as_slice()[..chunk],
                    rwf_flags,
                    crate::process::current_rlimit_fsize(),
                    if total_written == 0 {
                        current_pid()
                    } else {
                        None
                    },
                ),
                PositionedFd::Fallback(file) => {
                    fallback_pwrite_pinned(file, &tmp.as_slice()[..chunk], cur_off)
                }
            };
            match res {
                Ok(0) => break,
                Ok(n) => {
                    let n = n.min(chunk);
                    total_written += n;
                    cur_off = cur_off
                        .checked_add(n as u64)
                        .ok_or(SyscallError::EOVERFLOW)?;
                    if n < chunk {
                        break;
                    }
                    if total_written < count {
                        crate::scheduler_hook::cond_resched();
                    }
                }
                Err(e) => {
                    if total_written > 0 {
                        crate::bdi_flush::balance_dirty_pages();
                        match target {
                            PositionedFd::Direct(direct) => direct.sync_barrier(rwf_flags)?,
                            PositionedFd::Fallback(file) => fallback_fsync_pinned(file, rwf_flags)?,
                        }
                        return Ok(total_written);
                    }
                    return Err(e);
                }
            }
        }
        if total_written > 0 {
            crate::bdi_flush::balance_dirty_pages();
            match target {
                PositionedFd::Direct(direct) => direct.sync_barrier(rwf_flags)?,
                PositionedFd::Fallback(file) => fallback_fsync_pinned(file, rwf_flags)?,
            }
        }
        return Ok(total_written);
    }

    let mut tmp = IoScratchBuffer::try_zeroed(count)?;
    copy_in(tmp.as_mut_slice(), 0)?;

    // Call positioned write (does not mutate fd offset)
    match target {
        PositionedFd::Direct(direct) => {
            let n = direct.pwrite_flags(offset, tmp.as_slice(), rwf_flags)?;
            if n > 0 {
                crate::bdi_flush::balance_dirty_pages();
                direct.sync_barrier(rwf_flags)?;
            }
            Ok(n)
        }
        PositionedFd::Fallback(file) => {
            let n = fallback_pwrite_pinned(file, tmp.as_slice(), offset)?;
            if n > 0 {
                crate::bdi_flush::balance_dirty_pages();
                fallback_fsync_pinned(file, rwf_flags)?;
            }
            Ok(n)
        }
    }
}

/// Reconstruct 64-bit signed file offset from Linux x86-64 `(pos_l, pos_h)` pair.
///
/// Matches Linux `fs/read_write.c::pos_from_hilo`: on 64-bit architectures,
/// `pos_l` carries the full 64-bit signed `off_t` and `pos_h` is shifted out.
#[inline]
pub(super) const fn preadv_pos_from_hilo(pos_l: u64, _pos_h: u64) -> i64 {
    pos_l as i64
}

/// Validate `RWF_*` flags for `preadv2`/`pwritev2`, returning `EOPNOTSUPP` on
/// any unknown flag bit (matching Linux `kiocb_set_rw_flags`).
#[inline]
pub(super) const fn validate_rwf_flags(flags: u32) -> Result<u32, SyscallError> {
    if flags & !RWF_SUPPORTED != 0 {
        Err(SyscallError::EOPNOTSUPP)
    } else {
        Ok(flags)
    }
}

/// Shared implementation for `preadv(295)` and `preadv2(327)`.
#[inline(never)]
fn preadv_small_buffered(
    fd: i32,
    iovs: &[Iovec],
    total_req: usize,
    offset: u64,
    target: PositionedFd,
) -> SyscallResult {
    validate_iovecs_writable(iovs, total_req)?;
    let mut tmp = IoScratchBuffer::try_zeroed(total_req)?;
    let bytes_read = match target {
        PositionedFd::Direct(direct) => direct.pread(offset, tmp.as_mut_slice())?,
        PositionedFd::Fallback(_) => {
            let pread_fn = get_vfs_pread_callback().ok_or(SyscallError::ENOSYS)?;
            pread_fn(fd, tmp.as_mut_slice(), offset)?
        }
    };
    let bytes_read = bytes_read.min(total_req);
    if bytes_read > 0 {
        let mut iter = UserIovIter::new(iovs)?;
        let _ = iter.copy_to_iter(&tmp.as_slice()[..bytes_read])?;
    }
    Ok(bytes_read)
}

#[inline(never)]
fn preadv_stream_iovecs(
    fd: i32,
    iovs: &[Iovec],
    total_req: usize,
    offset: u64,
    target: PositionedFd,
) -> SyscallResult {
    // Large multi-segment positioned read: lazily allocate ONE reusable admitted
    // chunk buffer on the first valid non-empty iovec and stream via `UserIovIter`.
    const PREADV_CHUNK_BYTES: usize = 32 * 1024;
    let buf_cap = total_req.min(PREADV_CHUNK_BYTES);
    let mut chunk_buf = None;
    let mut cur_off = offset;
    let mut total_read: usize = 0;

    for entry in iovs.iter() {
        if entry.iov_len == 0 {
            continue;
        }
        if entry.iov_len > MAX_RW_SIZE {
            if total_read > 0 {
                return Ok(total_read);
            }
            return Err(SyscallError::E2BIG);
        }
        if let Err(e) = validate_user_ptr_mut(entry.iov_base as *mut u8, entry.iov_len) {
            if total_read > 0 {
                return Ok(total_read);
            }
            return Err(e);
        }
        let buf = match chunk_buf.as_mut() {
            Some(buf) => buf,
            None => chunk_buf.insert(try_admitted_zeroed_io_buffer(buf_cap)?),
        };
        let mut iter = UserIovIter::new(core::slice::from_ref(entry))?;
        let mut short_read = false;
        while !iter.is_empty() {
            let chunk = iter.remaining().min(buf_cap);
            let res = match &target {
                PositionedFd::Direct(direct) => {
                    direct.pread(cur_off, &mut buf.as_mut_slice()[..chunk])
                }
                PositionedFd::Fallback(_) => match get_vfs_pread_callback() {
                    Some(pread_fn) => pread_fn(fd, &mut buf.as_mut_slice()[..chunk], cur_off),
                    None => Err(SyscallError::ENOSYS),
                },
            };
            match res {
                Ok(0) => {
                    short_read = true;
                    break;
                }
                Ok(n) => {
                    let n = n.min(chunk);
                    if let Err(e) = iter.copy_to_iter(&buf.as_slice()[..n]) {
                        if total_read > 0 {
                            return Ok(total_read);
                        }
                        return Err(e);
                    }
                    total_read = total_read.checked_add(n).ok_or(SyscallError::EOVERFLOW)?;
                    cur_off = cur_off
                        .checked_add(n as u64)
                        .ok_or(SyscallError::EOVERFLOW)?;
                    if n < chunk {
                        short_read = true;
                        break;
                    }
                    if total_read >= 65536 {
                        crate::scheduler_hook::cond_resched();
                        if current_pid()
                            .and_then(crate::signal::pending_fatal_signal)
                            .is_some()
                        {
                            return Ok(total_read);
                        }
                    }
                }
                Err(e) => {
                    if total_read > 0 {
                        return Ok(total_read);
                    }
                    return Err(e);
                }
            }
        }
        if short_read {
            break;
        }
    }
    Ok(total_read)
}

/// Validate every nonempty user iovec buffer address, length, and optional
/// positioned offset against an `O_DIRECT` alignment requirement before staging.
#[inline]
fn validate_direct_io_iovecs(
    align: usize,
    iovs: &[Iovec],
    offset: Option<u64>,
) -> Result<(), SyscallError> {
    if let Some(off) = offset {
        if !off.is_multiple_of(align as u64) {
            return Err(SyscallError::EINVAL);
        }
    }
    for entry in iovs.iter() {
        if entry.iov_len == 0 {
            continue;
        }
        if !(entry.iov_base as usize).is_multiple_of(align) || !entry.iov_len.is_multiple_of(align)
        {
            return Err(SyscallError::EINVAL);
        }
    }
    Ok(())
}

fn sys_preadv_common(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    offset: i64,
    allow_cur_offset: bool,
    flags: u32,
) -> SyscallResult {
    // Reject unsupported flags (`RWF_NOWAIT`, `RWF_HIPRI`, unknown bits) with
    // `EOPNOTSUPP`. The remaining supported flags (`RWF_DSYNC`, `RWF_SYNC`,
    // `RWF_APPEND`, `RWF_NOAPPEND`) are write-side modifiers that Linux accepts
    // as no-ops on read in `kiocb_set_rw_flags`.
    let _rwf_flags = validate_rwf_flags(flags)?;
    if allow_cur_offset && offset == -1 {
        return sys_readv(fd, iov, iovcnt);
    }
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }

    let iov_array = copy_iovec_array_from_user(iov, iovcnt)?;
    let total_req = iovec_total_len(&iov_array)?;
    let target = classify_positioned_fd(fd)?;
    if total_req == 0 {
        return Ok(0);
    }
    if let PositionedFd::Direct(ref direct) = target {
        if let Some(align) = direct.direct_io_align() {
            validate_direct_io_iovecs(align, &iov_array, Some(offset as u64))?;
        }
    }

    if total_req <= SMALL_IO_STACK_BUF {
        return preadv_small_buffered(fd, &iov_array, total_req, offset as u64, target);
    }
    preadv_stream_iovecs(fd, &iov_array, total_req, offset as u64, target)
}

#[inline(never)]
fn pwritev_small_buffered(
    iovs: &[Iovec],
    total_req: usize,
    offset: u64,
    target: PositionedFd,
    rwf_flags: u32,
) -> SyscallResult {
    let mut rem_validate = total_req;
    for entry in iovs.iter() {
        if rem_validate == 0 {
            break;
        }
        if entry.iov_len != 0 {
            let take = entry.iov_len.min(rem_validate);
            validate_user_ptr(entry.iov_base, take)?;
            rem_validate -= take;
        }
    }
    let tmp = IoScratchBuffer::try_from_user_iovecs(iovs, total_req)?;
    let written = match target {
        PositionedFd::Direct(direct) => {
            let n = direct
                .pwrite_flags(offset, tmp.as_slice(), rwf_flags)?
                .min(total_req);
            if n > 0 {
                crate::bdi_flush::balance_dirty_pages();
                direct.sync_barrier(rwf_flags)?;
            }
            n
        }
        PositionedFd::Fallback(ref file) => {
            if rwf_flags & (RWF_APPEND | RWF_NOAPPEND) != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let n = fallback_pwrite_pinned(file, tmp.as_slice(), offset)?.min(total_req);
            if n > 0 {
                crate::bdi_flush::balance_dirty_pages();
                fallback_fsync_pinned(file, rwf_flags)?;
            }
            n
        }
    };
    Ok(written)
}

#[inline(never)]
fn pwritev_stream_iovecs(
    iovs: &[Iovec],
    total_req: usize,
    offset: u64,
    target: PositionedFd,
    rwf_flags: u32,
) -> SyscallResult {
    // Large multi-segment positioned write: lazily allocate ONE reusable admitted
    // chunk buffer on the first valid non-empty iovec and stream via `UserIovIter`.
    const PWRITEV_CHUNK_BYTES: usize = 32 * 1024;
    let buf_cap = total_req.min(PWRITEV_CHUNK_BYTES);
    let mut chunk_buf = None;
    let mut cur_off = offset;
    let mut total_written: usize = 0;

    'iovs: for entry in iovs.iter() {
        if total_written >= total_req {
            break 'iovs;
        }
        if entry.iov_len == 0 {
            continue;
        }
        let budget_left = total_req - total_written;
        let seg_len = entry.iov_len.min(budget_left);
        if seg_len > MAX_RW_SIZE {
            if total_written > 0 {
                break 'iovs;
            }
            return Err(SyscallError::E2BIG);
        }
        if let Err(e) = validate_user_ptr(entry.iov_base, seg_len) {
            if total_written > 0 {
                break 'iovs;
            }
            return Err(e);
        }
        let buf = match chunk_buf.as_mut() {
            Some(buf) => buf,
            None => chunk_buf.insert(try_admitted_zeroed_io_buffer(buf_cap)?),
        };
        let capped_entry = Iovec {
            iov_base: entry.iov_base,
            iov_len: seg_len,
        };
        let mut iter = UserIovIter::new(core::slice::from_ref(&capped_entry))?;
        while !iter.is_empty() {
            let chunk = iter.remaining().min(buf_cap);
            let copied = match iter.copy_from_iter(&mut buf.as_mut_slice()[..chunk]) {
                Ok(n) => n,
                Err(e) => {
                    if total_written > 0 {
                        break 'iovs;
                    }
                    return Err(e);
                }
            };
            let res = match &target {
                PositionedFd::Direct(direct) => direct.pwrite_flags_with_rlimit(
                    cur_off,
                    &buf.as_slice()[..copied],
                    rwf_flags,
                    crate::process::current_rlimit_fsize(),
                    if total_written == 0 {
                        current_pid()
                    } else {
                        None
                    },
                ),
                PositionedFd::Fallback(file) => {
                    if rwf_flags & (RWF_APPEND | RWF_NOAPPEND) != 0 {
                        Err(SyscallError::EOPNOTSUPP)
                    } else {
                        fallback_pwrite_pinned(file, &buf.as_slice()[..copied], cur_off)
                    }
                }
            };
            match res {
                Ok(w) => {
                    let w = w.min(copied);
                    total_written = total_written
                        .checked_add(w)
                        .ok_or(SyscallError::EOVERFLOW)?;
                    cur_off = cur_off
                        .checked_add(w as u64)
                        .ok_or(SyscallError::EOVERFLOW)?;
                    if w < copied {
                        break 'iovs;
                    }
                    if total_written >= 65536 {
                        crate::scheduler_hook::cond_resched();
                    }
                }
                Err(e) => {
                    if total_written > 0 {
                        break 'iovs;
                    }
                    return Err(e);
                }
            }
        }
    }
    if total_written > 0 {
        crate::bdi_flush::balance_dirty_pages();
        match &target {
            PositionedFd::Direct(direct) => {
                direct.sync_barrier(rwf_flags)?;
            }
            PositionedFd::Fallback(file) => {
                fallback_fsync_pinned(file, rwf_flags)?;
            }
        }
    }
    Ok(total_written)
}

/// Shared implementation for `pwritev(296)` and `pwritev2(328)`.
fn sys_pwritev_common(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    offset: i64,
    allow_cur_offset: bool,
    flags: u32,
) -> SyscallResult {
    let rwf_flags = validate_rwf_flags(flags)?;
    if allow_cur_offset && offset == -1 {
        return sys_writev_with_flags(fd, iov, iovcnt, rwf_flags);
    }
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }

    let iov_array = copy_iovec_array_from_user(iov, iovcnt)?;
    let total_req = iovec_total_len(&iov_array)?;
    let target = classify_positioned_fd(fd)?;
    if total_req == 0 {
        return Ok(0);
    }
    if let PositionedFd::Direct(ref direct) = target {
        if let Some(align) = direct.direct_io_align() {
            validate_direct_io_iovecs(align, &iov_array, None)?;
        }
    }
    let write_budget =
        check_rlimit_fsize_positioned_write(&target, offset as u64, total_req, rwf_flags)?;

    if write_budget <= SMALL_IO_STACK_BUF {
        pwritev_small_buffered(&iov_array, write_budget, offset as u64, target, rwf_flags)
    } else {
        pwritev_stream_iovecs(&iov_array, write_budget, offset as u64, target, rwf_flags)
    }
}

/// sys_preadv(295) - vectored positioned read (does not modify fd offset).
pub(super) fn sys_preadv(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    pos_l: u64,
    pos_h: u64,
) -> SyscallResult {
    sys_preadv_common(
        fd,
        iov,
        iovcnt,
        preadv_pos_from_hilo(pos_l, pos_h),
        false,
        0,
    )
}

/// sys_pwritev(296) - vectored positioned write (does not modify fd offset).
pub(super) fn sys_pwritev(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    pos_l: u64,
    pos_h: u64,
) -> SyscallResult {
    sys_pwritev_common(
        fd,
        iov,
        iovcnt,
        preadv_pos_from_hilo(pos_l, pos_h),
        false,
        0,
    )
}

/// sys_preadv2(327) - vectored positioned read with RWF_* flags (offset == -1 uses/advances fd offset).
pub(super) fn sys_preadv2(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    pos_l: u64,
    pos_h: u64,
    flags: u32,
) -> SyscallResult {
    sys_preadv_common(
        fd,
        iov,
        iovcnt,
        preadv_pos_from_hilo(pos_l, pos_h),
        true,
        flags,
    )
}

/// sys_pwritev2(328) - vectored positioned write with RWF_* flags (offset == -1 uses/advances fd offset).
pub(super) fn sys_pwritev2(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    pos_l: u64,
    pos_h: u64,
    flags: u32,
) -> SyscallResult {
    sys_pwritev_common(
        fd,
        iov,
        iovcnt,
        preadv_pos_from_hilo(pos_l, pos_h),
        true,
        flags,
    )
}

/// sys_read - 从文件描述符读取数据
///
/// # Security (X-2 fix)
///
/// 限制单次读取大小为 MAX_RW_SIZE (1MB)，防止用户请求超大 count
/// 导致内核堆耗尽。在分配缓冲区前先验证用户指针有效性。
///
/// # Security (Z-4 fix)
///
/// 回调返回的 bytes_read 必须 clamp 到请求的 count，防止恶意/错误回调
/// 返回超大值导致切片越界 panic。
/// Resolve `fd` and report whether it names the console.
///
/// The result is a snapshot taken at syscall entry, the equivalent of
/// Linux `fdget()`. `ConsoleFile` is a stateless handle onto the one global
/// console, so finishing an in-flight read/write/ioctl on the console after
/// another thread `close`s or `dup2`s the descriptor is the same file-lifetime
/// behavior Linux gives a file reference taken at entry. Non-console
/// descriptors are re-resolved by the fd callbacks. `close(0/1/2)` has no
/// special case: `sys_close` removes the console entry like any other
/// descriptor (EBADF if absent), and later console I/O on that number fails
/// with EBADF.
pub(super) fn lookup_console_file(
    fd: i32,
) -> Result<Option<crate::process::ConsoleFile>, SyscallError> {
    lookup_console_file_with(fd, None)
}

pub(super) fn lookup_console_file_with(
    fd: i32,
    entry_proc: Option<&ProcessArc>,
) -> Result<Option<crate::process::ConsoleFile>, SyscallError> {
    let owned_process;
    let process = match entry_proc {
        Some(proc_arc) => proc_arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            owned_process = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &owned_process
        }
    };
    let proc = process.lock();
    let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    Ok(descriptor
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
        .copied())
}

/// Recognize both stdio `ConsoleFile` descriptors and VFS `/dev/console`
/// or `/dev/tty` handles for terminal `ioctl` handling. Returns `Some(readable)`.
fn lookup_tty_ioctl_target(fd: i32) -> Result<Option<bool>, SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    if let Some(console) = descriptor
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
    {
        return Ok(Some(console.readable));
    }
    if let crate::poll::PollArm::Console { readable, .. } = descriptor.poll_arm() {
        return Ok(Some(readable));
    }
    Ok(None)
}

const POSIX_READ_CHUNK_TRIGGER: usize = 64 * 1024;
const POSIX_READ_CHUNK_BYTES: usize = 32 * 1024;

/// Copyout sink abstraction shared by `read`/`readv` direct paths so production
/// usercopy and hosted tests share the exact chunk-loop vs single-chunk policy.
trait DirectReadSink {
    fn copy_chunk(&self, offset: usize, bytes: &[u8]) -> Result<(), SyscallError>;
    fn advance(&mut self, n: usize);
}

struct UserBufReadSink(*mut u8);

impl DirectReadSink for UserBufReadSink {
    #[inline]
    fn copy_chunk(&self, offset: usize, bytes: &[u8]) -> Result<(), SyscallError> {
        let dst = (self.0 as usize)
            .checked_add(offset)
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        copy_to_user(dst, bytes)
    }

    #[inline]
    fn advance(&mut self, _n: usize) {}
}

impl DirectReadSink for UserIovIter<'_> {
    #[inline]
    fn copy_chunk(&self, _offset: usize, bytes: &[u8]) -> Result<(), SyscallError> {
        let mut cursor = *self;
        cursor.copy_to_iter(bytes).map(|_| ())
    }

    #[inline]
    fn advance(&mut self, n: usize) {
        UserIovIter::advance(self, n);
    }
}

/// Unified direct-read dispatch for `read(2)` and `readv(2)`:
/// - Regular files with `count > 64 KiB` loop in 32 KiB chunks until `count`
///   bytes, EOF, partial read, error, or a pending fatal signal (calling
///   `cond_resched()` between chunks so large reads never return spurious
///   32 KiB short reads while keeping BlockingIo scratch bounded).
/// - Non-regular streams (pipes, char devices, TTYs) and requests `<= 64 KiB`
///   issue ONE single underlying `read_with_commit` (clamped to 32 KiB when
///   `> 64 KiB`), preserving POSIX non-blocking-after-progress semantics.
fn read_direct_dispatch_with_sink<S: DirectReadSink>(
    direct: &crate::poll::OwnedDirectRw,
    count: usize,
    sink: &mut S,
) -> SyscallResult {
    if count > POSIX_READ_CHUNK_TRIGGER && direct.is_regular_file() {
        let mut tmp = try_admitted_zeroed_io_buffer(POSIX_READ_CHUNK_BYTES)?;
        return direct.read_chunked_with_commit(tmp.as_mut_slice(), count, &mut |off, bytes| {
            sink.copy_chunk(off, bytes)?;
            sink.advance(bytes.len());
            Ok(())
        });
    }

    let effective_count = if count > POSIX_READ_CHUNK_TRIGGER {
        POSIX_READ_CHUNK_BYTES
    } else {
        count
    };
    let mut tmp = IoScratchBuffer::try_zeroed(effective_count)?;
    let n = direct.read_with_commit(tmp.as_mut_slice(), &mut |bytes| sink.copy_chunk(0, bytes))?;
    let n = n.min(effective_count);
    sink.advance(n);
    Ok(n)
}

#[inline(never)]
fn read_direct_buffered(
    direct: &crate::poll::OwnedDirectRw,
    buf: *mut u8,
    count: usize,
) -> SyscallResult {
    let mut sink = UserBufReadSink(buf);
    read_direct_dispatch_with_sink(direct, count, &mut sink)
}

#[inline(never)]
fn read_slow_buffered(
    fd: i32,
    buf: *mut u8,
    effective_count: usize,
    direct_rw: Option<crate::poll::OwnedDirectRw>,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let mut tmp = IoScratchBuffer::try_zeroed(effective_count)?;
    let bytes_read = if let Some(direct) = direct_rw {
        direct.read_with_commit(tmp.as_mut_slice(), &mut |bytes| copy_to_user(buf, bytes))?
    } else {
        // 获取回调函数指针（无锁原子读取）
        let read_fn = get_fd_read_callback().ok_or(SyscallError::EBADF)?;
        read_fn(
            fd,
            tmp.as_mut_slice(),
            &mut |bytes| copy_to_user(buf, bytes),
            entry_proc,
        )?
    };
    Ok(bytes_read.min(effective_count))
}

fn write_direct_flags_checked(
    direct: &crate::poll::OwnedDirectRw,
    slice: &[u8],
    rwf_flags: u32,
) -> SyscallResult {
    direct.write_flags(slice, rwf_flags).inspect_err(|&e| {
        deliver_sigpipe_if_epipe(e);
    })
}

enum PinnedWrite {
    Direct {
        rw: crate::poll::OwnedDirectRw,
        // The raw pipe arm owns the allocation, but only PipeHandle::duplicate
        // keeps the logical writer count nonzero between calls to write().
        _pipe: Option<FileDescriptor>,
    },
    File(FileDescriptor),
    Console(crate::process::ConsoleFile),
}

struct PinnedEventFd {
    _owner: FileDescriptor,
    event: Arc<crate::event_fd::EventFdInstance>,
    rights: cap::CapRights,
}

enum WriteFd {
    Buffered(PinnedWrite),
    Socket(ResolvedSocketFd, FileDescriptor),
    Vsock(super::vsock_sock::ResolvedVsockFd, FileDescriptor),
    EventFd(PinnedEventFd),
    Invalid,
}

fn pin_buffered_write(file: &FileDescriptor) -> Result<Option<PinnedWrite>, SyscallError> {
    if let Some(rw) = file.direct_rw_arm() {
        let pipe = if file.pipe_id().is_some() {
            Some(file.try_clone().map_err(|_| SyscallError::ENOMEM)?)
        } else {
            None
        };
        return Ok(Some(PinnedWrite::Direct { rw, _pipe: pipe }));
    }
    if file.supports_write_file() {
        return Ok(Some(PinnedWrite::File(
            file.try_clone().map_err(|_| SyscallError::ENOMEM)?,
        )));
    }
    Ok(file
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
        .copied()
        .map(PinnedWrite::Console))
}

fn pin_eventfd_write(
    proc: &crate::process::Process,
    file: &FileDescriptor,
    efd: &EventFdFile,
) -> Result<PinnedEventFd, SyscallError> {
    let rights = proc
        .capability_with_entry(efd.cap_id_val(), |entry| {
            if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd.eventfd_id) {
                return Err(SyscallError::EBADF);
            }
            Ok(entry.rights)
        })
        .map_err(|_| SyscallError::EBADF)??;
    let event = efd
        .upgrade_cached()
        .or_else(|| crate::event_fd::get_eventfd(efd.eventfd_id))
        .ok_or(SyscallError::EBADF)?;
    Ok(PinnedEventFd {
        _owner: file.try_clone().map_err(|_| SyscallError::ENOMEM)?,
        event,
        rights,
    })
}

/// Capture the arm and its counted owner under the same fd-table guard.
/// A cloned descriptor pins endpoint lifetime without installing a new fd
/// or granting a capability. Drop it outside all table locks, after I/O.
fn pin_write_fd(fd: i32, entry_proc: Option<&ProcessArc>) -> Result<WriteFd, SyscallError> {
    let current;
    let process = match entry_proc {
        Some(p) => p,
        None => {
            current = get_process(current_pid().ok_or(SyscallError::ESRCH)?)
                .ok_or(SyscallError::ESRCH)?;
            &current
        }
    };
    let (raw_socket, owner) = {
        let proc = process.lock();
        let file = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        if let Some(target) = pin_buffered_write(&file)? {
            return Ok(WriteFd::Buffered(target));
        }
        let any = file.as_any();
        if let Some(efd) = any.downcast_ref::<EventFdFile>() {
            return pin_eventfd_write(&proc, &file, efd).map(WriteFd::EventFd);
        }
        if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
            let resolved = super::vsock_sock::resolve_vsock_from_locked_proc(&proc, vf)?;
            return Ok(WriteFd::Vsock(
                resolved,
                file.try_clone().map_err(|_| SyscallError::ENOMEM)?,
            ));
        }
        // Capture capability, credentials, and counted endpoint ownership under
        // the SAME process/FD-table lock for ALL socket families (INET, AF_UNIX,
        // Netlink, Packet) so a concurrent final close cannot revoke the
        // capability between descriptor pinning and socket resolution.
        if let Some(raw) = capture_pinned_socket_from_locked_proc(&proc, &file, true)? {
            let owner = file.try_clone().map_err(|_| SyscallError::ENOMEM)?;
            (raw, owner)
        } else {
            let valid = if let Some(t) = any.downcast_ref::<TimerFdFile>() {
                proc.capability_with_entry(
                    t.cap_id_val(),
                    |e| matches!(e.object, cap::CapObject::TimerFd(id) if id == t.timerfd_id),
                )
            } else if let Some(s) = any.downcast_ref::<SignalFdFile>() {
                proc.capability_with_entry(
                    s.cap_id_val(),
                    |e| matches!(e.object, cap::CapObject::SignalFd(id) if id == s.signalfd_id),
                )
            } else if let Some(p) = any.downcast_ref::<PidFdFile>() {
                proc.capability_with_entry(
                    p.cap_id_val(),
                    |e| matches!(e.object, cap::CapObject::PidFd(id) if id == p.pidfd_id),
                )
            } else {
                return Err(SyscallError::EBADF);
            };
            return if matches!(valid, Ok(true)) {
                Ok(WriteFd::Invalid)
            } else {
                Err(SyscallError::EBADF)
            };
        }
    };
    // Finalize socket table lookup and user-namespace credential translation
    // strictly outside the process lock while `owner` keeps the endpoint live.
    let resolved = finalize_pinned_socket(raw_socket)?;
    Ok(WriteFd::Socket(resolved, owner))
}

fn write_eventfd_segments(
    pinned: &PinnedEventFd,
    iovs: &[Iovec],
    mut copy: impl FnMut(&mut [u8], *const u8) -> Result<(), SyscallError>,
) -> SyscallResult {
    write_segments(iovs, MAX_RW_SIZE, |ptr, len| {
        if !pinned.rights.contains(cap::CapRights::WRITE) {
            return Err(SyscallError::EACCES);
        }
        if len < 8 {
            return Err(SyscallError::EINVAL);
        }
        let mut value = [0; 8];
        copy(&mut value, ptr)?;
        pinned.event.write(&value)
    })
}

fn write_console_chunk(console: &crate::process::ConsoleFile, data: &[u8]) -> SyscallResult {
    if console.readable {
        return Err(SyscallError::EBADF);
    }
    if crate::tty::has_tostop() {
        crate::pty::check_console_write_job_control()?;
    }
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1011); // sys_write stdout/stderr path
    }
    let mut session = console_write_session();
    session.write_lossy_bytes(data);
    let written = session
        .finish_checked()
        .map_err(console_stop_to_syscall_err)?;
    // F11 diagnostic: console output is the stress runner's progress.
    #[cfg(feature = "stall_dump")]
    crate::process::LAST_CONSOLE_WRITE_TICK
        .store(crate::get_ticks(), core::sync::atomic::Ordering::Relaxed);
    Ok(written)
}

// The writer captures an open description, never an fd number. Ordinary
// writes up to 64 KiB stay whole (including device records). Larger writes
// yield between 32 KiB chunks to respect BlockingIo admission limits.
const WRITE_CHUNK_TRIGGER: usize = 64 * 1024;
const WRITE_CHUNK_BYTES: usize = 32 * 1024;

fn write_segments(
    iovs: &[Iovec],
    single_limit: usize,
    write: impl FnMut(*const u8, usize) -> SyscallResult,
) -> SyscallResult {
    write_segments_capped(iovs, single_limit, usize::MAX, write)
}

fn write_segments_capped(
    iovs: &[Iovec],
    single_limit: usize,
    max_total: usize,
    mut write: impl FnMut(*const u8, usize) -> SyscallResult,
) -> SyscallResult {
    let mut total = 0usize;
    let mut entries = iovs.iter().filter(|v| v.iov_len != 0).peekable();
    while let Some(entry) = entries.next() {
        if total >= max_total {
            break;
        }
        let budget_left = max_total - total;
        let len = entry.iov_len.min(MAX_RW_SIZE).min(budget_left);
        if let Err(e) = validate_user_ptr(entry.iov_base, len) {
            return if total == 0 { Err(e) } else { Ok(total) };
        }
        let limit = if len > single_limit {
            WRITE_CHUNK_BYTES
        } else {
            len
        };
        let mut offset = 0;
        while offset < len {
            let chunk = (len - offset).min(limit);
            let n = match write(entry.iov_base.wrapping_add(offset), chunk) {
                Ok(n) => n.min(chunk),
                Err(e) => {
                    // Linux delivers SIGPIPE on EPIPE even after partial progress,
                    // while returning the accepted prefix if `total > 0`.
                    deliver_sigpipe_if_epipe(e);
                    return if total == 0 { Err(e) } else { Ok(total) };
                }
            };
            total = total.checked_add(n).ok_or(SyscallError::EOVERFLOW)?;
            offset += n;
            if n < chunk {
                return Ok(total);
            }
            if offset < len
                || (total >= WRITE_CHUNK_TRIGGER && total < max_total && entries.peek().is_some())
            {
                crate::scheduler_hook::cond_resched();
                if current_pid()
                    .and_then(crate::signal::pending_fatal_signal)
                    .is_some()
                {
                    return Ok(total);
                }
            }
        }
        if len < entry.iov_len {
            break;
        }
    }
    Ok(total)
}

#[inline(never)]
fn write_pinned_buffers(
    target: &PinnedWrite,
    iovs: &[Iovec],
    rwf_flags: u32,
    stage: impl FnMut(*const u8, usize) -> Result<IoScratchBuffer, SyscallError>,
) -> SyscallResult {
    write_pinned_buffers_capped(target, iovs, rwf_flags, usize::MAX, stage)
}

#[inline(never)]
fn write_pinned_buffers_capped(
    target: &PinnedWrite,
    iovs: &[Iovec],
    rwf_flags: u32,
    max_total: usize,
    mut stage: impl FnMut(*const u8, usize) -> Result<IoScratchBuffer, SyscallError>,
) -> SyscallResult {
    // Short FIFO vectors have already been gathered into one record.
    let atomic_limit = match target {
        PinnedWrite::File(file) => file.atomic_write_limit(),
        _ => 0,
    };
    let large_fifo = atomic_limit > 0 && !matches!(iovs, [v] if v.iov_len <= atomic_limit);
    let limit = if large_fifo || rwf_flags & (RWF_SYNC | RWF_DSYNC) != 0 {
        WRITE_CHUNK_BYTES
    } else {
        WRITE_CHUNK_TRIGGER
    };
    let mut written_so_far = 0usize;
    let written = write_segments_capped(iovs, limit, max_total, |ptr, len| {
        let tmp = stage(ptr, len)?;
        let data = tmp.as_slice();
        #[cfg(feature = "kcov")]
        if !matches!(target, PinnedWrite::Console(_)) {
            coverage::trace_pc(1013);
        }
        // Current-offset operations preserve shared file_pos, O_APPEND and
        // O_NONBLOCK at each write. Never synthesize offsets between chunks.
        let (n, buffered) = match target {
            PinnedWrite::Console(console) => return write_console_chunk(console, data),
            PinnedWrite::Direct { rw: direct, .. } => (
                direct.write_flags_with_rlimit(
                    data,
                    rwf_flags,
                    crate::process::current_rlimit_fsize(),
                    if written_so_far == 0 {
                        current_pid()
                    } else {
                        None
                    },
                )?,
                direct.is_buffered_file(),
            ),
            PinnedWrite::File(file) => {
                if file.is_vfs_dir() == Some(true) {
                    return Err(SyscallError::EISDIR);
                }
                let result = if large_fifo {
                    file.write_file_nonatomic_chunk(data)
                } else {
                    file.write_file_chunk(data)
                };
                let n = result.ok_or(SyscallError::EBADF)??;
                (n, atomic_limit == 0)
            }
        };
        written_so_far = written_so_far.saturating_add(n);
        if n > 0 && buffered {
            crate::bdi_flush::balance_dirty_pages();
        }
        Ok(n)
    })?;
    if written > 0 {
        match target {
            PinnedWrite::Direct { rw: direct, .. } => direct.sync_barrier(rwf_flags)?,
            PinnedWrite::File(file) => fallback_fsync_pinned(file, rwf_flags)?,
            PinnedWrite::Console(_) => {}
        }
    }
    Ok(written)
}

pub(super) fn sys_read(
    fd: i32,
    buf: *mut u8,
    count: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let tramp_args = [fd as i64 as u64, buf as usize as u64, count as u64, 0, 0, 0];
    let tramp_active = bpf_trampoline_site_active(BpfTrampolineSite::VfsRead);
    if tramp_active {
        bpf_trampoline_fentry(BpfTrampolineSite::VfsRead, &tramp_args);
    }
    let res = sys_read_inner(fd, buf, count, entry_proc);
    if tramp_active || bpf_trampoline_site_active(BpfTrampolineSite::VfsRead) {
        let retval = match res {
            Ok(n) => n as u64,
            Err(e) => (e as i64) as u64,
        };
        bpf_trampoline_fexit(BpfTrampolineSite::VfsRead, &tramp_args, retval);
    }
    res
}

fn sys_read_inner(
    fd: i32,
    buf: *mut u8,
    count: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1000); // sys_read entry
    }

    // Preserve unclamped count so O_DIRECT rejects unaligned sizes > MAX_RW_SIZE.
    let orig_count = count;
    // Clamp oversized read counts BEFORE descriptor classification so sockets
    // retain short-I/O classification instead of falling through to `Other`.
    let count = count.min(MAX_RW_SIZE);

    // Single-lock compact classification: pipes, regular files, and
    // event/timer/signal FDs stay on the 40-byte `FastRwLookup` fast path;
    // sockets, consoles, and other descriptors populate `slow_slot` under
    // the same `Process` lock.
    let mut slow_slot = core::mem::MaybeUninit::<RwFdLookup>::uninit();
    if let Some(fast) =
        classify_rw_fd_fast_or_slow(fd, count, MAX_RW_SIZE, entry_proc, false, &mut slow_slot)?
    {
        validate_user_ptr_mut(buf, count)?;
        match fast {
            FastRwLookup::Direct(direct) => {
                #[cfg(feature = "kcov")]
                {
                    coverage::trace_pc(1003);
                }
                if let Some(align) = direct.direct_io_align() {
                    if orig_count > 0
                        && (!(buf as usize).is_multiple_of(align)
                            || !orig_count.is_multiple_of(align))
                    {
                        return Err(SyscallError::EINVAL);
                    }
                }
                if count <= 64 {
                    let mut small = [0u8; 64];
                    let n = direct.read_with_commit(&mut small[..count], &mut |bytes| {
                        copy_to_user(buf, bytes)
                    })?;
                    return Ok(n.min(count));
                }
                return read_direct_buffered(&direct, buf, count);
            }
            FastRwLookup::EventFd { id, rights, cached } => {
                if !rights.contains(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let efd = match cached {
                    Some(arc) => arc,
                    None => crate::event_fd::get_eventfd(id).ok_or(SyscallError::EBADF)?,
                };
                let n = efd.read_with_commit(count, &mut |bytes| copy_to_user(buf, bytes))?;
                return Ok(n.min(count));
            }
            FastRwLookup::TimerFd { id, rights, cached } => {
                if !rights.contains(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let tfd = match cached {
                    Some(arc) => arc,
                    None => crate::event_fd::get_timerfd(id).ok_or(SyscallError::EBADF)?,
                };
                let n = tfd.read_with_commit(count, &mut |bytes| copy_to_user(buf, bytes))?;
                return Ok(n.min(count));
            }
            FastRwLookup::SignalFd { id, rights, cached } => {
                if !rights.contains(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let sfd = match cached {
                    Some(arc) => arc,
                    None => crate::event_fd::get_signalfd(id).ok_or(SyscallError::EBADF)?,
                };
                let n = sfd.read_with_commit_proc(count, entry_proc, &mut |bytes| {
                    copy_to_user(buf, bytes)
                })?;
                return Ok(n.min(count));
            }
        }
    }

    // SAFETY: `classify_rw_fd_fast_or_slow` initialized `slow_slot` whenever it returns `Ok(None)`.
    let fd_kind = unsafe { slow_slot.assume_init() };

    // X-2 安全修复：限制大小并提前验证
    let count = match count {
        0 => {
            // Linux: read(fd, buf, 0) on eventfd/timerfd/signalfd enforces
            // capability validity + READ rights first, then returns EINVAL
            // (minimum buffer size is 8B / 128B).
            match fd_kind {
                RwFdLookup::EventFd { rights, .. }
                | RwFdLookup::TimerFd { rights, .. }
                | RwFdLookup::SignalFd { rights, .. } => {
                    if !rights.contains(cap::CapRights::READ) {
                        return Err(SyscallError::EACCES);
                    }
                    return Err(SyscallError::EINVAL);
                }
                RwFdLookup::PidFd => return Err(SyscallError::EINVAL),
                _ => return Ok(0),
            }
        }
        c if c > MAX_RW_SIZE => MAX_RW_SIZE,
        c => c,
    };

    // 预先验证用户缓冲区，避免在分配后发现指针无效
    validate_user_ptr_mut(buf, count)?;

    let (console, direct_rw) = match fd_kind {
        RwFdLookup::Console(c) => (Some(c), None),
        RwFdLookup::Socket(resolved) => {
            // POSIX: read() on a socket fd is equivalent to recv(fd, buf, count, 0).
            return sys_recvfrom_resolved(
                resolved,
                buf,
                count,
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            );
        }
        RwFdLookup::Vsock(resolved) => {
            return super::vsock_sock::sys_vsock_recvfrom(&resolved, buf, count, 0);
        }
        RwFdLookup::Direct(direct) => (None, Some(direct)),
        RwFdLookup::EventFd { id, rights, cached } => {
            if !rights.contains(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let efd = match cached {
                Some(arc) => arc,
                None => crate::event_fd::get_eventfd(id).ok_or(SyscallError::EBADF)?,
            };
            let n = efd.read_with_commit(count, &mut |bytes| copy_to_user(buf, bytes))?;
            return Ok(n.min(count));
        }
        RwFdLookup::TimerFd { id, rights, cached } => {
            if !rights.contains(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let tfd = match cached {
                Some(arc) => arc,
                None => crate::event_fd::get_timerfd(id).ok_or(SyscallError::EBADF)?,
            };
            let n = tfd.read_with_commit(count, &mut |bytes| copy_to_user(buf, bytes))?;
            return Ok(n.min(count));
        }
        RwFdLookup::SignalFd { id, rights, cached } => {
            if !rights.contains(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let sfd = match cached {
                Some(arc) => arc,
                None => crate::event_fd::get_signalfd(id).ok_or(SyscallError::EBADF)?,
            };
            let n = sfd
                .read_with_commit_proc(count, entry_proc, &mut |bytes| copy_to_user(buf, bytes))?;
            return Ok(n.min(count));
        }
        RwFdLookup::PidFd => return Err(SyscallError::EINVAL),
        RwFdLookup::Other { .. } => (None, None),
    };

    // stdin (fd 0): 从键盘缓冲区读取字符
    // 阻塞模式 - 如果没有输入则等待
    // 使用 prepare-check-finish 模式避免丢失唤醒竞态
    if let Some(console) = console {
        if !console.readable {
            return Err(SyscallError::EBADF);
        }
        crate::pty::check_console_job_control(true)?;
        if !crate::process::console_input_allowed() {
            return Err(SyscallError::EPERM);
        }
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1001); // sys_read stdin path
        }
        // Removed unconditional debug kprintln (log spam + info disclosure).

        // The reservation remains live across the indefinite
        // keyboard wait and transactional copyout.
        let mut tmp = try_admitted_zeroed_io_buffer(count)?;
        loop {
            crate::pty::check_console_job_control(true)?;
            if !crate::process::console_input_allowed() {
                return Err(SyscallError::EPERM);
            }
            // 先尝试读取（经控制台 TTY 规范/原始行规程）
            match crate::tty::console_read_with_commit(&mut tmp, |bytes| copy_to_user(buf, bytes))?
            {
                crate::tty::ConsoleReadOutcome::Ready(bytes_read) => return Ok(bytes_read),
                crate::tty::ConsoleReadOutcome::WouldBlock => {}
            }

            // 无数据：先入队再检查（避免丢失唤醒）
            match stdin_prepare_to_wait() {
                StdinWaitPrepare::Enqueued => {}
                StdinWaitPrepare::NoProcess => {
                    // 无当前进程，返回 0 (EOF)
                    return Ok(0);
                }
                StdinWaitPrepare::RegistryFull => {
                    // R2: registry at capacity for a new pid — no Blocked
                    // publish, no lost wakeup. Bounded busy-retry (yield the CPU).
                    // Unreachable while resident tasks <= WAITER_REGISTRY_MAX_ENTRIES.
                    yield_with_deferred_work();
                    continue;
                }
            }

            // Every exit from the post-enqueue second check must
            // dequeue and restore Blocked->Ready, including a copyout EFAULT.
            // The successful sleep/wake path is also safe: cancellation is
            // idempotent after the waker already popped this PID.
            struct StdinPreparedWaitGuard;
            impl Drop for StdinPreparedWaitGuard {
                fn drop(&mut self) {
                    stdin_cancel_wait();
                }
            }
            let _wait_guard = StdinPreparedWaitGuard;

            if !crate::process::console_input_allowed() {
                return Err(SyscallError::EPERM);
            }
            // 二次检查：入队后可能有新数据到达
            match crate::tty::console_read_with_commit(&mut tmp, |bytes| copy_to_user(buf, bytes))?
            {
                crate::tty::ConsoleReadOutcome::Ready(bytes_read) => return Ok(bytes_read),
                crate::tty::ConsoleReadOutcome::WouldBlock => {}
            }

            // 确实没有数据，完成等待（让出 CPU）
            // A pending kill interrupts the blocking stdin read (EINTR);
            // stdin_finish_wait() already dequeued us + restored Ready.
            if stdin_finish_wait() {
                return Err(SyscallError::EINTR);
            }
            // 被唤醒后继续循环尝试读取
        }
    }

    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1003); // sys_read fd callback path
    }

    if let Some(ref direct) = direct_rw {
        if let Some(align) = direct.direct_io_align() {
            if orig_count > 0
                && (!(buf as usize).is_multiple_of(align) || !orig_count.is_multiple_of(align))
            {
                return Err(SyscallError::EINVAL);
            }
        }
    }

    if let Some(ref direct) = direct_rw {
        if count <= 64 {
            let mut small = [0u8; 64];
            let n = direct
                .read_with_commit(&mut small[..count], &mut |bytes| copy_to_user(buf, bytes))?;
            return Ok(n.min(count));
        }
        return read_direct_buffered(direct, buf, count);
    }
    let effective_count = if count > POSIX_READ_CHUNK_TRIGGER {
        POSIX_READ_CHUNK_BYTES
    } else {
        count
    };
    if effective_count <= 64 {
        let mut small = [0u8; 64];
        let slice = &mut small[..effective_count];
        let read_fn = get_fd_read_callback().ok_or(SyscallError::EBADF)?;
        let bytes_read = read_fn(fd, slice, &mut |bytes| copy_to_user(buf, bytes), entry_proc)?;
        return Ok(bytes_read.min(effective_count));
    }
    read_slow_buffered(fd, buf, effective_count, None, entry_proc)
}

/// sys_write - 向文件描述符写入数据
///
/// # Security (X-2 fix)
///
/// 限制单次写入大小为 MAX_RW_SIZE (1MB)，防止用户请求超大 count
/// 导致内核堆耗尽。在分配缓冲区前先验证用户指针有效性。
///
/// # Security (Z-4 fix)
///
/// 回调返回的 bytes_written 必须 clamp 到请求的 count，防止恶意/错误回调
/// 返回超大值。
pub(super) fn sys_write(
    fd: i32,
    buf: *const u8,
    count: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    sys_write_traced(fd, buf, count, 0, entry_proc)
}

fn sys_write_traced(
    fd: i32,
    buf: *const u8,
    count: usize,
    rwf_flags: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let trace_active = super::uring_security::bpf_trampoline_site_active(
        super::uring_security::BpfTrampolineSite::VfsWrite,
    );
    let trace_args = [fd as i64 as u64, buf as usize as u64, count as u64, 0, 0, 0];
    if trace_active {
        super::uring_security::bpf_trampoline_fentry(
            super::uring_security::BpfTrampolineSite::VfsWrite,
            &trace_args,
        );
    }
    let res = sys_write_inner(fd, buf, count, rwf_flags, entry_proc);
    if trace_active
        || super::uring_security::bpf_trampoline_site_active(
            super::uring_security::BpfTrampolineSite::VfsWrite,
        )
    {
        let ret_u64 = match res {
            Ok(v) => v as u64,
            Err(e) => (e as i64) as u64,
        };
        super::uring_security::bpf_trampoline_fexit(
            super::uring_security::BpfTrampolineSite::VfsWrite,
            &trace_args,
            ret_u64,
        );
    }
    res
}

fn sys_write_inner(
    fd: i32,
    buf: *const u8,
    count: usize,
    rwf_flags: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1010); // sys_write entry
    }

    // Preserve unclamped count so O_DIRECT rejects unaligned sizes > MAX_RW_SIZE.
    let orig_count = count;
    let count = count.min(MAX_RW_SIZE);

    if count == 0 {
        // No transfer to pin. Keep the existing zero-length fd and rights checks.
        let mut slot = core::mem::MaybeUninit::uninit();
        let fast =
            classify_rw_fd_fast_or_slow(fd, 0, WRITE_CHUNK_TRIGGER, entry_proc, true, &mut slot)?;
        if fast.is_some() {
            return Err(SyscallError::EINVAL);
        }
        // SAFETY: Ok(None) guarantees the classifier initialized slot.
        return match unsafe { slot.assume_init() } {
            RwFdLookup::EventFd { rights, .. } if !rights.contains(cap::CapRights::WRITE) => {
                Err(SyscallError::EACCES)
            }
            RwFdLookup::EventFd { .. }
            | RwFdLookup::TimerFd { .. }
            | RwFdLookup::SignalFd { .. }
            | RwFdLookup::PidFd => Err(SyscallError::EINVAL),
            _ => Ok(0),
        };
    }
    let pinned = pin_write_fd(fd, entry_proc)?;
    validate_user_ptr(buf, count)?;
    dispatch_pinned_write_with_flags(pinned, buf, count, orig_count, rwf_flags, copy_from_user)
}

fn dispatch_pinned_write_with_flags(
    pinned: WriteFd,
    buf: *const u8,
    count: usize,
    orig_count: usize,
    rwf_flags: u32,
    mut copy_in: impl FnMut(&mut [u8], *const u8) -> Result<(), SyscallError>,
) -> SyscallResult {
    let entry = Iovec {
        iov_base: buf,
        iov_len: count,
    };
    let target = match pinned {
        WriteFd::Buffered(target) => target,
        WriteFd::Socket(resolved, _owner) => {
            return sys_sendto_resolved(resolved, buf, count, 0, core::ptr::null(), 0);
        }
        WriteFd::Vsock(resolved, _owner) => {
            let res = super::vsock_sock::sys_vsock_sendto(&resolved, buf, count, 0);
            if let Err(e) = res {
                deliver_sigpipe_if_epipe(e);
            }
            return res;
        }
        WriteFd::EventFd(event) => return write_eventfd_segments(&event, &[entry], copy_in),
        WriteFd::Invalid => return Err(SyscallError::EINVAL),
    };

    if let PinnedWrite::File(ref file) = target {
        // Preserve single-frame FUSE replies (up to 256 KiB, e.g. 64 KiB + 16 B
        // header) instead of splitting across 32 KiB chunks.
        if let Some(fuse_ep) = file.fuse_dev_endpoint() {
            let accmode = file.status_flags()? & 0x3;
            let writable = accmode == 1 || accmode == 2;
            if !writable {
                return Err(SyscallError::EBADF);
            }
            if count < crate::fuse_channel::FUSE_OUT_HEADER_LEN
                || count > crate::fuse_channel::FUSE_MAX_PACKET_SIZE
            {
                return Err(SyscallError::EINVAL);
            }
            let mut kbuf = mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::Device, count)
                .map_err(|_| SyscallError::ENOMEM)?;
            copy_in(kbuf.as_mut_slice(), buf)?;
            return fuse_ep.write(kbuf.as_slice());
        }
    }
    if let PinnedWrite::Direct { rw: direct, .. } = &target {
        if let Some(align) = direct.direct_io_align() {
            if !(buf as usize).is_multiple_of(align) || !orig_count.is_multiple_of(align) {
                return Err(SyscallError::EINVAL);
            }
        }
    }
    let count = check_rlimit_fsize_pinned_write(&target, count, rwf_flags)?;
    let entry = Iovec {
        iov_base: buf,
        iov_len: count,
    };
    if let PinnedWrite::Direct { rw: direct, .. } = &target {
        if count <= WRITE_CHUNK_TRIGGER {
            #[cfg(feature = "kcov")]
            coverage::trace_pc(1013);
            if count <= 64 {
                let mut small = [0u8; 64];
                copy_in(&mut small[..count], buf)?;
                let slice = &small[..count];
                let n = write_direct_flags_checked(direct, slice, rwf_flags)?.min(count);
                if n > 0 {
                    if direct.is_buffered_file() {
                        crate::bdi_flush::balance_dirty_pages();
                    }
                    direct.sync_barrier(rwf_flags)?;
                }
                return Ok(n);
            }
            let mut tmp = IoScratchBuffer::try_zeroed(count)?;
            copy_in(tmp.as_mut_slice(), buf)?;
            let n = write_direct_flags_checked(direct, tmp.as_slice(), rwf_flags)?.min(count);
            if n > 0 {
                if direct.is_buffered_file() {
                    crate::bdi_flush::balance_dirty_pages();
                }
                direct.sync_barrier(rwf_flags)?;
            }
            return Ok(n);
        }
    }
    write_pinned_buffers(&target, &[entry], rwf_flags, |ptr, len| {
        let mut tmp = IoScratchBuffer::try_zeroed(len)?;
        copy_in(tmp.as_mut_slice(), ptr)?;
        Ok(tmp)
    })
}

/// iovec 结构，用于 writev/readv 分散-聚集 I/O
#[repr(C)]
pub(super) struct Iovec {
    /// 缓冲区起始地址
    pub(super) iov_base: *const u8,
    /// 缓冲区长度
    pub(super) iov_len: usize,
}

// Compile-time ABI size assertion.
const _: [(); 16] = [(); core::mem::size_of::<Iovec>()];

/// writev 最大 iovec 数量
pub(super) const IOV_MAX: usize = 1024;

/// Maximum iovec count kept inline on the kernel stack (128 bytes) without
/// allocating an admitted `BlockingIo` heap vector.
const SMALL_IOVEC_INLINE: usize = 8;

/// Stack-or-heap `Iovec` array returned by [`copy_iovec_array_from_user`].
pub(super) enum SmallIovecVec {
    Inline {
        buf: [core::mem::MaybeUninit<Iovec>; SMALL_IOVEC_INLINE],
        len: usize,
    },
    Heap(AdmittedVec<Iovec>),
}

impl core::ops::Deref for SmallIovecVec {
    type Target = [Iovec];

    #[inline]
    fn deref(&self) -> &[Iovec] {
        match self {
            Self::Inline { buf, len } => {
                // SAFETY: `copy_iovec_array_from_user` initializes `buf[..*len]`.
                // lint-repr-c-copy: allow (typed &[Iovec] view over initialized MaybeUninit<Iovec> prefix, not byte serialization)
                unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<Iovec>(), *len) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Copy and validate a user-supplied `iovec[]` array into kernel memory.
///
/// Shared by `sys_writev`, `sys_readv`, `sendmsg`, and `recvmsg` so the
/// scatter/gather I/O ABI has a SINGLE hardened validation path.
///
/// Preserves the writev security history:
/// - R97-1: `checked_mul`/`checked_add` guard the array-size and per-entry
///   offset arithmetic against integer overflow.
/// - R24-11 / P1-6: copied with fault-tolerant `copy_from_user_safe` (its own
///   SMAP window). A concurrent user unmap degrades to `EFAULT`.
/// - R158-9: fallible admitted allocation when `iovcnt > SMALL_IOVEC_INLINE`.
pub(super) fn copy_iovec_array_from_user(
    iov: *const Iovec,
    iovcnt: usize,
) -> Result<SmallIovecVec, SyscallError> {
    use crate::usercopy::copy_from_user_safe;

    if iovcnt == 0 {
        return Ok(SmallIovecVec::Inline {
            buf: [const { core::mem::MaybeUninit::uninit() }; SMALL_IOVEC_INLINE],
            len: 0,
        });
    }
    if iovcnt > IOV_MAX {
        return Err(SyscallError::EINVAL);
    }
    if iov.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let iov_size = iovcnt
        .checked_mul(mem::size_of::<Iovec>())
        .ok_or(SyscallError::EFAULT)?;
    validate_user_ptr(iov as *const u8, iov_size)?;

    if iovcnt <= SMALL_IOVEC_INLINE {
        let mut raw = [0u8; SMALL_IOVEC_INLINE * mem::size_of::<Iovec>()];
        if copy_from_user_safe(&mut raw[..iov_size], iov as *const u8).is_err() {
            return Err(SyscallError::EFAULT);
        }
        let mut buf = [const { core::mem::MaybeUninit::uninit() }; SMALL_IOVEC_INLINE];
        for i in 0..iovcnt {
            let off = i * mem::size_of::<Iovec>();
            // SAFETY: `Iovec` is `#[repr(C)]` and every byte pattern is valid.
            let entry = unsafe { core::ptr::read_unaligned(raw.as_ptr().add(off) as *const Iovec) };
            buf[i].write(entry);
        }
        return Ok(SmallIovecVec::Inline { buf, len: iovcnt });
    }

    // readv/writev keep this descriptor array alive across the
    // underlying operation, which may block. Return its reservation with it.
    let mut iov_array = try_admitted_vec::<Iovec>(mm::HeapClass::BlockingIo, iovcnt)?;
    for i in 0..iovcnt {
        let entry_offset = i
            .checked_mul(mem::size_of::<Iovec>())
            .ok_or(SyscallError::EFAULT)?;
        let entry_ptr = (iov as usize)
            .checked_add(entry_offset)
            .ok_or(SyscallError::EFAULT)? as *const u8;

        // Fault-tolerant per-entry copy, then unaligned read (entry_bytes has
        // only 1-byte alignment).
        // SAFETY: Iovec is repr(C) and every byte pattern is a valid Iovec.
        let mut entry_bytes = [0u8; mem::size_of::<Iovec>()];
        if copy_from_user_safe(&mut entry_bytes, entry_ptr).is_err() {
            return Err(SyscallError::EFAULT);
        }
        let iov_entry: Iovec =
            unsafe { core::ptr::read_unaligned(entry_bytes.as_ptr() as *const Iovec) };
        iov_array.push(iov_entry);
    }

    Ok(SmallIovecVec::Heap(iov_array))
}

/// sys_write_with_flags - 向文件描述符写入数据并应用每次写入的 `RWF_*` 标志
pub(super) fn sys_write_with_flags(
    fd: i32,
    buf: *const u8,
    count: usize,
    rwf_flags: u32,
) -> SyscallResult {
    if (rwf_flags & !(0x02u32 | 0x04u32)) != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    sys_write_traced(fd, buf, count, rwf_flags, None)
}

/// sys_writev - 分散写入多个缓冲区
///
/// # Arguments
/// * `fd` - 文件描述符
/// * `iov` - iovec 数组指针
/// * `iovcnt` - iovec 数组元素个数
///
/// # Returns
/// 成功返回写入的总字节数，失败返回错误码
pub(super) fn sys_writev(fd: i32, iov: *const Iovec, iovcnt: usize) -> SyscallResult {
    sys_writev_with_flags(fd, iov, iovcnt, 0)
}

pub(super) fn sys_writev_with_flags(
    fd: i32,
    iov: *const Iovec,
    iovcnt: usize,
    rwf_flags: u32,
) -> SyscallResult {
    // Shared hardened validation/copy.
    let iov_array = copy_iovec_array_from_user(iov, iovcnt)?;
    if iov_array.is_empty() {
        return Ok(0);
    }

    let mut total_req: usize = 0;
    let mut any_nonempty = false;
    for entry in iov_array.iter() {
        if entry.iov_len != 0 {
            any_nonempty = true;
            total_req = total_req.saturating_add(entry.iov_len);
        }
    }
    if !any_nonempty {
        return Ok(0);
    }

    match pin_write_fd(fd, None)? {
        WriteFd::Buffered(PinnedWrite::Console(console)) => sys_writev_console(console, &iov_array),
        WriteFd::Buffered(PinnedWrite::Direct { rw: direct, _pipe }) => {
            if let Some(align) = direct.direct_io_align() {
                validate_direct_io_iovecs(align, &iov_array, None)?;
            }
            let rlim = crate::process::current_rlimit_fsize();
            let write_budget =
                if direct.enforces_rlimit_fsize() && rlim != crate::process::RLIM_INFINITY {
                    direct.preflight_write(None, total_req, rwf_flags)?;
                    match direct.current_write_offset(rwf_flags) {
                        Some(eff_off) => crate::process::check_rlimit_fsize_write_aligned(
                            rlim,
                            eff_off,
                            total_req,
                            direct.direct_io_align(),
                            current_pid(),
                        )?,
                        None => total_req,
                    }
                } else {
                    total_req
                };
            if write_budget <= SMALL_IO_STACK_BUF {
                writev_direct_small(&direct, &iov_array, write_budget, rwf_flags)
            } else if _pipe.is_some() && write_budget <= 4096 {
                // Preserve POSIX PIPE_BUF (4096 B) atomicity for anonymous-pipe
                // `writev` by gathering all non-empty iovecs into one record.
                for entry in iov_array.iter().filter(|v| v.iov_len != 0) {
                    validate_user_ptr(entry.iov_base, entry.iov_len)?;
                }
                let record = IoScratchBuffer::try_from_user_iovecs(&iov_array, write_budget)?;
                write_direct_flags_checked(&direct, record.as_slice(), rwf_flags)
            } else {
                writev_direct_stream(&direct, &iov_array, write_budget, rwf_flags)
            }
        }
        WriteFd::Socket(
            ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            },
            _owner,
        ) => {
            // Preserve packet boundaries on AF_UNIX SOCK_DGRAM / SOCK_SEQPACKET
            // (and coalesce cleanly on SOCK_STREAM) using the already-pinned
            // capability/credential snapshot without re-resolving the cap table.
            sys_unix_writev_resolved(cap_id, &entry, &sock, nonblock, cred, &ctx, &iov_array)
        }
        WriteFd::Socket(
            ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                ctx,
                ..
            },
            _owner,
        ) => {
            // Gather all iovecs into one atomic Netlink message (prevents splitting
            // `[nlmsghdr, payload, nlattrs]` across separate `handle_netlink_send` calls).
            if !entry.rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            if total_req == 0 {
                return Err(SyscallError::EINVAL);
            }
            if total_req > crate::netlink::MAX_NETLINK_REQ_BYTES {
                return Err(SyscallError::EMSGSIZE);
            }
            let lsm_ctx = sock.lsm_ctx(Some(cap_id));
            lsm::hook_net_send(&ctx, &lsm_ctx, total_req).map_err(lsm_error_to_syscall)?;
            let mut kbuf =
                mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::SocketPayload, total_req)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut off = 0usize;
            for iov in iov_array.iter() {
                if iov.iov_len == 0 {
                    continue;
                }
                validate_user_ptr(iov.iov_base as *const u8, iov.iov_len)?;
                copy_from_user(
                    &mut kbuf.as_mut_slice()[off..off + iov.iov_len],
                    iov.iov_base as *const u8,
                )?;
                off += iov.iov_len;
            }
            let caller_pid = netlink_sock::caller_ns_tgid();
            let caps = crate::netlink::NetlinkCallerCaps::from_current_process_for_socket(&sock);
            crate::netlink::handle_netlink_send_with_caps(&sock, kbuf.as_slice(), caller_pid, caps)
        }
        WriteFd::Socket(
            ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                ctx,
                ..
            },
            _owner,
        ) => {
            if !entry.rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            let total_req = iovec_total_len(&iov_array)?;
            if total_req == 0 || total_req > net::packet_sock::MAX_PACKET_FRAME_BYTES {
                return Err(SyscallError::EMSGSIZE);
            }
            let lsm_ctx = sock.lsm_ctx(Some(cap_id));
            lsm::hook_net_send(&ctx, &lsm_ctx, total_req).map_err(lsm_error_to_syscall)?;
            let mut kbuf =
                mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::SocketPayload, total_req)
                    .map_err(|_| SyscallError::ENOMEM)?;
            let mut off = 0usize;
            for iov in iov_array.iter() {
                if iov.iov_len == 0 {
                    continue;
                }
                validate_user_ptr(iov.iov_base as *const u8, iov.iov_len)?;
                copy_from_user(
                    &mut kbuf.as_mut_slice()[off..off + iov.iov_len],
                    iov.iov_base as *const u8,
                )?;
                off += iov.iov_len;
            }
            packet_sock::send_packet_buffer(&sock, kbuf.as_slice(), core::ptr::null(), 0)
        }
        WriteFd::Buffered(PinnedWrite::File(file)) => {
            // Standard libfuse daemons submit replies via `writev(fuse_fd, [hdr, payload])`.
            // Gather all iovecs into one contiguous FUSE reply frame so `write_reply`
            // receives header + payload atomically instead of splitting per iovec.
            if let Some(fuse_ep) = file.fuse_dev_endpoint() {
                let accmode = file.status_flags()? & 0x3;
                let writable = accmode == 1 || accmode == 2;
                if !writable {
                    return Err(SyscallError::EBADF);
                }
                if total_req < crate::fuse_channel::FUSE_OUT_HEADER_LEN
                    || total_req > crate::fuse_channel::FUSE_MAX_PACKET_SIZE
                {
                    return Err(SyscallError::EINVAL);
                }
                let mut kbuf = mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::Device, total_req)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let mut off = 0usize;
                for iov in iov_array.iter() {
                    if iov.iov_len == 0 {
                        continue;
                    }
                    validate_user_ptr(iov.iov_base as *const u8, iov.iov_len)?;
                    copy_from_user(
                        &mut kbuf.as_mut_slice()[off..off + iov.iov_len],
                        iov.iov_base as *const u8,
                    )?;
                    off += iov.iov_len;
                }
                return fuse_ep.write(kbuf.as_slice());
            }
            let atomic_limit = file.atomic_write_limit();
            if total_req <= atomic_limit {
                // A short FIFO writev is one record. Complete all fallible usercopy
                // before publishing any prefix to a reader.
                for entry in iov_array.iter().filter(|v| v.iov_len != 0) {
                    validate_user_ptr(entry.iov_base, entry.iov_len)?;
                }
                let record = IoScratchBuffer::try_from_user_iovecs(&iov_array, total_req)?;
                let written = match file
                    .write_file(record.as_slice())
                    .ok_or(SyscallError::EIO)?
                {
                    Ok(w) => w,
                    Err(e) => {
                        deliver_sigpipe_if_epipe(e);
                        return Err(e);
                    }
                };
                if written > 0 {
                    fallback_fsync_pinned(&file, rwf_flags)?;
                }
                return Ok(written);
            }
            let target = PinnedWrite::File(file);
            let write_budget = check_rlimit_fsize_pinned_write(&target, total_req, rwf_flags)?;
            write_pinned_buffers_capped(
                &target,
                &iov_array,
                rwf_flags,
                write_budget,
                IoScratchBuffer::try_from_user,
            )
        }
        WriteFd::Socket(
            ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            },
            _owner,
        ) => {
            // Preserve datagram boundaries for connected UDP `writev` by
            // gathering all iovecs into a single packet.
            if socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp {
                return send_connected_udp_writev(cap_id, &entry, &socket, &ctx, &iov_array);
            }
            // sendto consumes its argument. Copy the checked capability snapshot
            // and retain the same socket for every stream segment.
            write_segments(&iov_array, MAX_RW_SIZE, |ptr, len| {
                let resolved = ResolvedSocketFd::Inet {
                    cap_id,
                    entry: cap::CapEntry::with_flags(
                        entry.object.clone(),
                        entry.rights,
                        entry.flags,
                    ),
                    socket: socket.clone(),
                    nonblock,
                    ctx,
                };
                // Pass MSG_NOSIGNAL to inner sendto so write_segments owns
                // centralized SIGPIPE delivery on EPIPE (both total==0 and total>0).
                sys_sendto_resolved(
                    resolved,
                    ptr,
                    len,
                    MSG_NOSIGNAL as i32,
                    core::ptr::null(),
                    0,
                )
            })
        }
        WriteFd::Socket(ResolvedSocketFd::Vsock(resolved), _owner)
        | WriteFd::Vsock(resolved, _owner) => {
            write_segments(&iov_array, MAX_RW_SIZE, |ptr, len| {
                super::vsock_sock::sys_vsock_sendto(&resolved, ptr, len, 0)
            })
        }
        WriteFd::EventFd(event) => write_eventfd_segments(&event, &iov_array, copy_from_user),
        WriteFd::Invalid => {
            write_segments(&iov_array, MAX_RW_SIZE, |_, _| Err(SyscallError::EINVAL))
        }
    }
}

/// A console write session for the calling task (blocking).
pub(super) fn console_write_session() -> drivers::vga_buffer::ConsoleWrite {
    console_write_session_opt_nonblock(false)
}

/// A console write session for the calling task with explicit non-blocking
/// control (`O_NONBLOCK` / `SPLICE_F_NONBLOCK`).
#[inline]
pub(super) fn console_write_session_opt_nonblock(
    nonblock: bool,
) -> drivers::vga_buffer::ConsoleWrite {
    drivers::vga_buffer::ConsoleWrite::begin_opt_nonblock(current_pid().unwrap_or(0), nonblock)
}

#[inline]
pub(super) fn console_stop_to_syscall_err(stop: drivers::vga_buffer::ConsoleStop) -> SyscallError {
    match stop {
        drivers::vga_buffer::ConsoleStop::Interrupted => SyscallError::EINTR,
        drivers::vga_buffer::ConsoleStop::WouldBlock => SyscallError::EAGAIN,
    }
}

/// Write user console bytes to `session`.
///
/// Accept non-UTF-8 bytes (POSIX write(2) is byte-oriented).
/// Display valid UTF-8 as text; replace invalid sequences with U+FFFD.
/// Avoid infallible from_utf8_lossy which can allocate ~3x input
/// size on all-invalid bytes: write valid spans and one replacement character
/// per invalid sequence. R190-13: user stdout is TTY data, written byte-exact
/// to the serial console (kernel diagnostics use the sanitizing `print!`).
pub(super) fn write_console_lossy(session: &mut drivers::vga_buffer::ConsoleWrite, bytes: &[u8]) {
    session.write_lossy_bytes(bytes);
}

#[inline(never)]
fn writev_direct_small(
    direct: &crate::poll::OwnedDirectRw,
    iovs: &[Iovec],
    total_req: usize,
    rwf_flags: u32,
) -> SyscallResult {
    let mut rem_validate = total_req;
    for entry in iovs.iter() {
        if rem_validate == 0 {
            break;
        }
        if entry.iov_len != 0 {
            let take = entry.iov_len.min(rem_validate);
            validate_user_ptr(entry.iov_base, take)?;
            rem_validate -= take;
        }
    }
    let tmp = IoScratchBuffer::try_from_user_iovecs(iovs, total_req)?;
    let written = write_direct_flags_checked(direct, tmp.as_slice(), rwf_flags)?.min(total_req);
    if written > 0 {
        if direct.is_buffered_file() {
            crate::bdi_flush::balance_dirty_pages();
        }
        direct.sync_barrier(rwf_flags)?;
    }
    Ok(written)
}

#[inline(never)]
fn writev_direct_stream(
    direct: &crate::poll::OwnedDirectRw,
    iovs: &[Iovec],
    total_req: usize,
    rwf_flags: u32,
) -> SyscallResult {
    // Large multi-segment direct write: lazily allocate ONE reusable admitted
    // chunk buffer on the first valid non-empty iovec and stream via `UserIovIter`.
    // For VFS console devices (`/dev/console`, `/dev/tty`, ramfs `(5,0)/(5,1)`),
    // preserve incomplete trailing UTF-8 sequences across chunk and iovec
    // boundaries so split multibyte scalars never trigger Latin-1 expansion.
    const WRITEV_CHUNK_BYTES: usize = 32 * 1024;
    let buf_cap = total_req.min(WRITEV_CHUNK_BYTES);
    let is_console = direct.is_console_device();
    let mut chunk_buf = None;
    let mut total_written: usize = 0;
    let mut utf8_carry = [0u8; 4];
    let mut carry_len = 0usize;

    let mut non_empty = iovs.iter().filter(|entry| entry.iov_len != 0).peekable();
    'iovs: while let Some(entry) = non_empty.next() {
        if total_written >= total_req {
            break 'iovs;
        }
        let budget_left = total_req - total_written;
        let seg_len = entry.iov_len.min(budget_left);
        let has_more_iovecs = seg_len < budget_left && non_empty.peek().is_some();
        if seg_len > MAX_RW_SIZE {
            if total_written > 0 || carry_len > 0 {
                break 'iovs;
            }
            return Err(SyscallError::E2BIG);
        }
        if let Err(e) = validate_user_ptr(entry.iov_base, seg_len) {
            if total_written > 0 || carry_len > 0 {
                break 'iovs;
            }
            return Err(e);
        }
        let buf = match chunk_buf.as_mut() {
            Some(buf) => buf,
            None => chunk_buf.insert(try_admitted_zeroed_io_buffer(buf_cap)?),
        };
        let capped_entry = Iovec {
            iov_base: entry.iov_base,
            iov_len: seg_len,
        };
        let mut iter = UserIovIter::new(core::slice::from_ref(&capped_entry))?;
        while !iter.is_empty() {
            if carry_len > 0 {
                buf.as_mut_slice()[..carry_len].copy_from_slice(&utf8_carry[..carry_len]);
            }
            let chunk = iter.remaining().min(buf_cap - carry_len);
            let copied =
                match iter.copy_from_iter(&mut buf.as_mut_slice()[carry_len..carry_len + chunk]) {
                    Ok(n) => n,
                    Err(e) => {
                        if total_written > 0 || carry_len > 0 {
                            break 'iovs;
                        }
                        return Err(e);
                    }
                };
            let active_len = carry_len + copied;
            let mut flush_len = active_len;
            carry_len = 0;
            if is_console && (!iter.is_empty() || has_more_iovecs) {
                let active = &buf.as_slice()[..active_len];
                let tail_start = active_len.saturating_sub(3);
                let mut probe = tail_start;
                while probe < active_len {
                    match core::str::from_utf8(&active[probe..]) {
                        Ok(_) => break,
                        Err(err) if err.error_len().is_none() && err.valid_up_to() == 0 => {
                            let rem = active_len - probe;
                            utf8_carry[..rem].copy_from_slice(&active[probe..]);
                            carry_len = rem;
                            flush_len = probe;
                            break;
                        }
                        Err(_) => probe += 1,
                    }
                }
            }
            if flush_len > 0 {
                match direct.write_flags_with_rlimit(
                    &buf.as_slice()[..flush_len],
                    rwf_flags,
                    crate::process::current_rlimit_fsize(),
                    if total_written == 0 {
                        current_pid()
                    } else {
                        None
                    },
                ) {
                    Ok(w) => {
                        let w = w.min(flush_len);
                        total_written = total_written
                            .checked_add(w)
                            .ok_or(SyscallError::EOVERFLOW)?;
                        if w < flush_len {
                            carry_len = 0;
                            break 'iovs;
                        }
                        if total_written >= 65536 {
                            crate::scheduler_hook::cond_resched();
                        }
                    }
                    Err(e) => {
                        carry_len = 0;
                        deliver_sigpipe_if_epipe(e);
                        if total_written > 0 {
                            break 'iovs;
                        }
                        return Err(e);
                    }
                }
            }
        }
    }
    if carry_len > 0 {
        match direct.write_flags_with_rlimit(
            &utf8_carry[..carry_len],
            rwf_flags,
            crate::process::current_rlimit_fsize(),
            if total_written == 0 {
                current_pid()
            } else {
                None
            },
        ) {
            Ok(w) => {
                total_written = total_written
                    .checked_add(w.min(carry_len))
                    .ok_or(SyscallError::EOVERFLOW)?;
            }
            Err(e) => {
                deliver_sigpipe_if_epipe(e);
                if total_written == 0 {
                    return Err(e);
                }
            }
        }
    }
    if total_written > 0 {
        if direct.is_buffered_file() {
            crate::bdi_flush::balance_dirty_pages();
        }
        direct.sync_barrier(rwf_flags)?;
    }
    Ok(total_written)
}

/// Stream a single `Iovec` to the console via `UserIovIter` in 512 B uninitialized
/// chunks (zero heap allocation, preserves UTF-8 sequences split across chunks
/// AND across consecutive iovecs via `utf8_carry`/`carry_len`).
/// Returns `Ok(true)` if the entire iovec was fed into `session`, `Ok(false)` if
/// feeding stopped early (mid-iovec fault or console interruption) so the caller
/// must not advance to later iovecs, or `Err(err)` when this iovec failed before
/// feeding any byte. Exact emitted byte accounting is always owned by
/// `session.finish_checked()`.
#[inline(never)]
fn stream_iovec_to_console(
    session: &mut drivers::vga_buffer::ConsoleWrite,
    console_readable: bool,
    entry: &Iovec,
    utf8_carry: &mut [u8; 4],
    carry_len: &mut usize,
    has_more_iovecs: bool,
) -> Result<bool, SyscallError> {
    if entry.iov_len > MAX_RW_SIZE {
        return Err(SyscallError::E2BIG);
    }
    validate_user_ptr(entry.iov_base, entry.iov_len)?;

    const CONSOLE_CHUNK_BYTES: usize = 512;
    let mut chunk_buf = [core::mem::MaybeUninit::<u8>::uninit(); CONSOLE_CHUNK_BYTES];
    let mut iter = UserIovIter::new(core::slice::from_ref(entry))?;
    let mut seg_copied = 0usize;
    let mut hit_fault_after_progress = false;

    while !iter.is_empty() {
        let cur_carry = *carry_len;
        for (i, &b) in utf8_carry[..cur_carry].iter().enumerate() {
            chunk_buf[i].write(b);
        }
        let copied_len = match iter.copy_from_iter_uninit(&mut chunk_buf[cur_carry..]) {
            Ok(slice) => slice.len(),
            Err(_) if seg_copied > 0 => {
                hit_fault_after_progress = true;
                break;
            }
            Err(err) => return Err(err),
        };
        if console_readable {
            return Err(SyscallError::EBADF);
        }
        #[cfg(feature = "kcov")]
        if seg_copied == 0 {
            coverage::trace_pc(1011); // sys_write stdout/stderr path
        }
        let active_len = cur_carry + copied_len;
        // SAFETY: `chunk_buf[..cur_carry]` was written above and `chunk_buf[cur_carry..active_len]`
        // was initialized by `copy_from_iter_uninit`.
        // lint-repr-c-copy: allow (initialized u8 byte slice, zero padding)
        let active =
            unsafe { core::slice::from_raw_parts(chunk_buf.as_ptr().cast::<u8>(), active_len) };

        // Hold back an incomplete trailing UTF-8 sequence across chunks AND
        // across consecutive non-empty iovecs (<= 3 bytes) when more bytes remain.
        let mut flush_len = active_len;
        *carry_len = 0;
        if !iter.is_empty() || has_more_iovecs {
            let tail_start = active_len.saturating_sub(3);
            let mut probe = tail_start;
            while probe < active_len {
                match core::str::from_utf8(&active[probe..]) {
                    Ok(_) => break,
                    Err(err) if err.error_len().is_none() && err.valid_up_to() == 0 => {
                        let rem = active_len - probe;
                        utf8_carry[..rem].copy_from_slice(&active[probe..]);
                        *carry_len = rem;
                        flush_len = probe;
                        break;
                    }
                    Err(_) => probe += 1,
                }
            }
        }
        if flush_len > 0 {
            write_console_lossy(session, &active[..flush_len]);
            if session.is_stopped() {
                return Ok(false);
            }
        }
        seg_copied = seg_copied
            .checked_add(copied_len)
            .ok_or(SyscallError::EOVERFLOW)?;
    }

    Ok(!hit_fault_after_progress)
}

/// `writev` on a console descriptor, as one console write
/// session. Per iovec this keeps `sys_write`'s console contract (size cap,
/// pointer validation, streaming usercopy, then EBADF for a readable console); an
/// error after some bytes returns the exact count emitted so far.
pub(super) fn sys_writev_console(
    console: crate::process::ConsoleFile,
    iovs: &[Iovec],
) -> SyscallResult {
    if !console.readable && crate::tty::has_tostop() {
        crate::pty::check_console_write_job_control()?;
    }
    let mut session = console_write_session();
    let mut deferred_err: Option<SyscallError> = None;
    let mut utf8_carry = [0u8; 4];
    let mut carry_len = 0usize;
    let mut non_empty = iovs.iter().filter(|entry| entry.iov_len != 0).peekable();
    while let Some(entry) = non_empty.next() {
        let has_more = non_empty.peek().is_some();
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1010); // sys_write entry
        }
        match stream_iovec_to_console(
            &mut session,
            console.readable,
            entry,
            &mut utf8_carry,
            &mut carry_len,
            has_more,
        ) {
            Ok(true) => {}
            // Stop immediately on a short segment write (mid-iovec EFAULT or
            // signal interruption) so later iovecs are never concatenated past a hole.
            Ok(false) => break,
            Err(error) => {
                if session.has_pending_or_emitted() || carry_len > 0 {
                    break;
                }
                deferred_err = Some(error);
                break;
            }
        }
    }
    if let Some(error) = deferred_err {
        drop(session);
        return Err(error);
    }
    if carry_len > 0 && !session.is_stopped() {
        write_console_lossy(&mut session, &utf8_carry[..carry_len]);
    }
    let total_written = session
        .finish_checked()
        .map_err(console_stop_to_syscall_err)?;
    // F11 diagnostic: console output is the stress runner's progress.
    #[cfg(feature = "stall_dump")]
    crate::process::LAST_CONSOLE_WRITE_TICK
        .store(crate::get_ticks(), core::sync::atomic::Ordering::Relaxed);
    Ok(total_written)
}

/// Check whether `fd` currently refers to a `SocketFile` or `UnixSocketFile`.
pub(super) fn fd_is_socket(fd: i32, entry_proc: Option<&ProcessArc>) -> bool {
    let process = match entry_proc {
        Some(proc_arc) => proc_arc.clone(),
        None => match current_pid().and_then(get_process) {
            Some(proc_arc) => proc_arc,
            None => return false,
        },
    };
    let proc = process.lock();
    proc.get_fd(fd)
        .map(|obj| {
            obj.as_any().is::<SocketFile>()
                || obj.as_any().is::<UnixSocketFile>()
                || obj.as_any().is::<NetlinkSocketFile>()
                || obj.as_any().is::<PacketSocketFile>()
                || obj.as_any().is::<super::vsock_sock::VsockSocketFile>()
        })
        .unwrap_or(false)
}

/// Check whether `fd` refers to an `eventfd`, `timerfd`, or `signalfd`
/// (used on the cold `count == 0` path of `sys_read`/`sys_write`).
fn fd_is_event_timer_signal(fd: i32, entry_proc: Option<&ProcessArc>) -> bool {
    let process = match entry_proc {
        Some(proc_arc) => proc_arc.clone(),
        None => match current_pid().and_then(get_process) {
            Some(proc_arc) => proc_arc,
            None => return false,
        },
    };
    let proc = process.lock();
    proc.get_fd(fd)
        .map(|obj| {
            let a = obj.as_any();
            a.is::<EventFdFile>()
                || a.is::<TimerFdFile>()
                || a.is::<SignalFdFile>()
                || a.is::<PidFdFile>()
        })
        .unwrap_or(false)
}

/// Index of the first non-empty iovec — kept for M0 #2 self-test coverage.
pub(super) fn first_nonempty_iovec(iovs: &[Iovec]) -> Option<usize> {
    iovs.iter().position(|e| e.iov_len != 0)
}

/// Compute the total byte length of an `iovec` slice, rejecting `isize::MAX` overflow
/// per POSIX/Linux `readv`/`writev`/`sendmsg`/`recvmsg` rules.
pub(super) fn iovec_total_len(iovs: &[Iovec]) -> Result<usize, SyscallError> {
    let mut total: usize = 0;
    for entry in iovs {
        total = total
            .checked_add(entry.iov_len)
            .ok_or(SyscallError::EINVAL)?;
        if total > isize::MAX as usize {
            return Err(SyscallError::EINVAL);
        }
    }
    Ok(total)
}

/// Validate writable user pointers for all non-empty iovecs up to `max_bytes`.
pub(super) fn validate_iovecs_writable(
    iovs: &[Iovec],
    max_bytes: usize,
) -> Result<(), SyscallError> {
    let mut remaining = max_bytes;
    for entry in iovs {
        if remaining == 0 {
            break;
        }
        if entry.iov_len == 0 {
            continue;
        }
        let chunk = core::cmp::min(entry.iov_len, remaining);
        validate_user_ptr_mut(entry.iov_base as *mut u8, chunk)?;
        remaining -= chunk;
    }
    Ok(())
}

/// Scatter `data` sequentially across user `iovs` using fault-tolerant `copy_to_user`.
///
/// Shared by `sys_readv` and `sys_recvmsg`. Returns the exact number of bytes copied
/// (`min(data.len(), sum(iov_len))`). If any segment faults, returns `EFAULT` immediately
/// so transactional readers (pipes, VFS files, sockets) leave their source position
/// unchanged.
pub(super) fn copy_slice_to_iovecs(iovs: &[Iovec], data: &[u8]) -> Result<usize, SyscallError> {
    let mut offset = 0usize;
    for entry in iovs {
        if offset >= data.len() {
            break;
        }
        if entry.iov_len == 0 {
            continue;
        }
        let take = core::cmp::min(entry.iov_len, data.len() - offset);
        copy_to_user(entry.iov_base as *mut u8, &data[offset..offset + take])?;
        offset += take;
    }
    Ok(offset)
}

/// Gather all non-empty user `iovs` into a single admitted kernel buffer of class `class`,
/// enforcing `max_bytes` (returning `too_large_err` when exceeded).
///
/// Shared by `sys_sendmsg` (and available to other vectored writers).
pub(super) fn gather_iovecs_from_user(
    iovs: &[Iovec],
    class: mm::HeapClass,
    max_bytes: usize,
    too_large_err: SyscallError,
) -> Result<AdmittedVec<u8>, SyscallError> {
    let total = iovec_total_len(iovs)?;
    if total > max_bytes {
        return Err(too_large_err);
    }
    if total == 0 {
        return try_admitted_vec(class, 0);
    }
    for entry in iovs {
        if entry.iov_len != 0 {
            validate_user_ptr(entry.iov_base, entry.iov_len)?;
        }
    }
    let mut buf = try_admitted_zeroed_buffer(class, total)?;
    let mut offset = 0usize;
    for entry in iovs {
        if entry.iov_len == 0 {
            continue;
        }
        let end = offset + entry.iov_len;
        copy_from_user(&mut buf[offset..end], entry.iov_base)?;
        offset = end;
    }
    Ok(buf)
}

/// Gather up to `max_bytes` from user `iovs` for byte-stream sockets (`AF_UNIX`
/// `SOCK_STREAM`) where POSIX returns a short write instead of `EMSGSIZE`.
pub(super) fn gather_iovecs_from_user_clamped(
    iovs: &[Iovec],
    class: mm::HeapClass,
    max_bytes: usize,
) -> Result<AdmittedVec<u8>, SyscallError> {
    let total = iovec_total_len(iovs)?;
    let take_total = total.min(max_bytes);
    if take_total == 0 {
        return try_admitted_vec(class, 0);
    }
    let mut rem_validate = take_total;
    for entry in iovs {
        if rem_validate == 0 {
            break;
        }
        if entry.iov_len == 0 {
            continue;
        }
        let seg = entry.iov_len.min(rem_validate);
        validate_user_ptr(entry.iov_base, seg)?;
        rem_validate -= seg;
    }
    let mut buf = try_admitted_zeroed_buffer(class, take_total)?;
    let mut offset = 0usize;
    for entry in iovs {
        if offset >= take_total {
            break;
        }
        if entry.iov_len == 0 {
            continue;
        }
        let seg = entry.iov_len.min(take_total - offset);
        let end = offset + seg;
        copy_from_user(&mut buf[offset..end], entry.iov_base)?;
        offset = end;
    }
    Ok(buf)
}

/// sys_readv - 分散读取到多个缓冲区 (Linux x86_64 syscall 19)
///
/// True multi-iovec scatter read backed by a SINGLE transactional read
/// operation into a bounded staging buffer (`min(total_len, MAX_RW_SIZE)`), then
/// scattered across all iovecs via `copy_slice_to_iovecs`.
///
/// Because only ONE underlying read executes per `readv`, blocking sources (stdin,
/// pipes, sockets) never issue a second blocking read at a segment boundary, and
/// any usercopy fault on a later segment leaves the file offset / pipe queue /
/// socket queue untouched.
pub(super) fn sys_readv(fd: i32, iov: *const Iovec, iovcnt: usize) -> SyscallResult {
    // Shared hardened validation/copy.
    let iov_array = copy_iovec_array_from_user(iov, iovcnt)?;
    let total_len = iovec_total_len(&iov_array)?;

    // Validate fd even when total_len == 0? Match existing sys_read/readv:
    // empty vector or all zero-length segments reads nothing and returns 0.
    if total_len == 0 {
        return Ok(0);
    }

    let read_cap = core::cmp::min(total_len, MAX_RW_SIZE);
    validate_iovecs_writable(&iov_array, read_cap)?;

    let fd_kind = classify_rw_fd_unified(fd, read_cap, None, false)?;
    let direct_rw = match fd_kind {
        RwFdLookup::Console(console) => {
            if !console.readable {
                return Err(SyscallError::EBADF);
            }
            crate::pty::check_console_job_control(true)?;
            if !crate::process::console_input_allowed() {
                return Err(SyscallError::EPERM);
            }
            let mut tmp = try_admitted_zeroed_io_buffer(read_cap)?;
            loop {
                crate::pty::check_console_job_control(true)?;
                if !crate::process::console_input_allowed() {
                    return Err(SyscallError::EPERM);
                }
                match crate::tty::console_read_with_commit(&mut tmp, |bytes| {
                    copy_slice_to_iovecs(&iov_array, bytes).map(|_| ())
                })? {
                    crate::tty::ConsoleReadOutcome::Ready(bytes_read) => return Ok(bytes_read),
                    crate::tty::ConsoleReadOutcome::WouldBlock => {}
                }
                match stdin_prepare_to_wait() {
                    StdinWaitPrepare::Enqueued => {}
                    StdinWaitPrepare::NoProcess => return Ok(0),
                    StdinWaitPrepare::RegistryFull => {
                        yield_with_deferred_work();
                        continue;
                    }
                }
                struct StdinPreparedWaitGuard;
                impl Drop for StdinPreparedWaitGuard {
                    fn drop(&mut self) {
                        stdin_cancel_wait();
                    }
                }
                let _wait_guard = StdinPreparedWaitGuard;

                if !crate::process::console_input_allowed() {
                    return Err(SyscallError::EPERM);
                }
                match crate::tty::console_read_with_commit(&mut tmp, |bytes| {
                    copy_slice_to_iovecs(&iov_array, bytes).map(|_| ())
                })? {
                    crate::tty::ConsoleReadOutcome::Ready(bytes_read) => return Ok(bytes_read),
                    crate::tty::ConsoleReadOutcome::WouldBlock => {}
                }
                if stdin_finish_wait() {
                    return Err(SyscallError::EINTR);
                }
            }
        }
        RwFdLookup::Socket(resolved) => {
            // Socket descriptors scatter via the shared transactional socket recv path
            // using the already-resolved FD snapshot (zero redundant Process locks).
            return recv_socket_into_iovecs_resolved(
                &resolved, &iov_array, read_cap, 0, None, None,
            );
        }
        RwFdLookup::Vsock(resolved) => {
            // Single transactional scatter receive across the entire iovec array
            // so allocation/EFAULT failures never lose already-consumed bytes.
            return super::socket::recv_vsock_into_iovecs(
                &resolved, &iov_array, read_cap, 0, None, None,
            );
        }
        RwFdLookup::Direct(direct) => {
            if let Some(align) = direct.direct_io_align() {
                validate_direct_io_iovecs(align, &iov_array, None)?;
            }
            Some(direct)
        }
        RwFdLookup::EventFd { .. }
        | RwFdLookup::TimerFd { .. }
        | RwFdLookup::SignalFd { .. }
        | RwFdLookup::Other { .. } => None,
        RwFdLookup::PidFd => return Err(SyscallError::EINVAL),
    };

    if let Some(ref direct) = direct_rw {
        return readv_direct_buffered(direct, &iov_array, read_cap);
    }
    let effective_cap = if read_cap > POSIX_READ_CHUNK_TRIGGER {
        POSIX_READ_CHUNK_BYTES
    } else {
        read_cap
    };
    readv_buffered(fd, &iov_array, effective_cap, None)
}

#[inline(never)]
fn readv_direct_buffered(
    direct: &crate::poll::OwnedDirectRw,
    iovs: &[Iovec],
    read_cap: usize,
) -> SyscallResult {
    let mut iter = UserIovIter::new(iovs)?;
    let total_cap = read_cap.min(iter.remaining());
    read_direct_dispatch_with_sink(direct, total_cap, &mut iter)
}

#[inline(never)]
fn readv_buffered(
    fd: i32,
    iovs: &[Iovec],
    effective_cap: usize,
    direct_rw: Option<crate::poll::OwnedDirectRw>,
) -> SyscallResult {
    let mut tmp = IoScratchBuffer::try_zeroed(effective_cap)?;
    let bytes_read = if let Some(direct) = direct_rw {
        direct.read_with_commit(tmp.as_mut_slice(), &mut |bytes| {
            let mut iter = UserIovIter::new(iovs)?;
            iter.copy_to_iter(bytes).map(|_| ())
        })?
    } else {
        let read_fn = get_fd_read_callback().ok_or(SyscallError::EBADF)?;
        read_fn(
            fd,
            tmp.as_mut_slice(),
            &mut |bytes| {
                let mut iter = UserIovIter::new(iovs)?;
                iter.copy_to_iter(bytes).map(|_| ())
            },
            None,
        )?
    };

    Ok(bytes_read.min(effective_cap))
}

/// sys_open - 打开文件
///
/// # Arguments
/// * `path` - 文件路径（用户空间指针）
/// * `flags` - 打开标志 (O_RDONLY, O_WRONLY, O_RDWR, O_CREAT, etc.)
/// * `mode` - 创建文件时的权限模式
///
/// # Returns
/// 成功返回文件描述符，失败返回错误码
///
/// # Security (Z-3 fix)
/// 使用 fault-tolerant copy_user_cstring 复制用户路径，防止 TOCTOU 和内核 panic
pub(super) fn sys_open(
    path: *const u8,
    flags: i32,
    mode: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1020); // sys_open entry
    }

    use crate::usercopy::{copy_user_cstring, copy_user_cstring_into_uninit};

    // 验证路径指针
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // 安全复制路径字符串 (Z-3 fix: fault-tolerant usercopy，常见短路径走未清零栈快路径避免 256B memset 与堆分配)
    let mut path_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let heap_path: Option<alloc::string::String>;
    let path_str: &str = match copy_user_cstring_into_uninit(path, &mut path_stack)
        .map_err(|_| SyscallError::EFAULT)?
    {
        Some(bytes) => {
            if bytes.is_empty() {
                return Err(SyscallError::EINVAL);
            }
            core::str::from_utf8(bytes).map_err(|_| SyscallError::EINVAL)?
        }
        None => {
            let path_bytes = copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
            if path_bytes.is_empty() {
                return Err(SyscallError::EINVAL);
            }
            heap_path = Some(try_str_to_string(
                core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?,
            )?);
            heap_path.as_deref().unwrap_or("")
        }
    };

    // Delegate to internal helper to avoid TOCTOU in openat
    sys_open_internal(path_str, flags, mode, entry_proc)
}

/// creat(85) - equivalent to `open(pathname, O_CREAT | O_WRONLY | O_TRUNC, mode)`.
pub(super) fn sys_creat(
    path: *const u8,
    mode: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    const O_WRONLY_I32: i32 = 0o1;
    const O_CREAT_I32: i32 = 0o100;
    const O_TRUNC_I32: i32 = 0o1000;
    sys_open(
        path,
        O_CREAT_I32 | O_WRONLY_I32 | O_TRUNC_I32,
        mode,
        entry_proc,
    )
}

/// RAII ownership of one FD number plus its hierarchical
/// files.max charge while open/socket/accept/fanotify performs work before
/// publication. Pins both `process` (to serialize accounting with cgroup
/// migration under `Process -> FilesTable` lock order) and the exact
/// `FilesTable` where the slot was reserved (so concurrent `unshare(CLONE_FILES)`
/// or exit teardown cannot misroute or panic on an in-flight async reservation).
#[must_use = "dropping an uncommitted FD reservation cancels its files.max admission"]
pub(crate) struct FdPublicationReservation {
    pub(super) process: crate::process::ProcessArc,
    pub(super) files: Arc<crate::process::FilesTable>,
    pub(super) fd: i32,
    pub(super) active: bool,
}

impl FdPublicationReservation {
    #[inline]
    pub(crate) fn fd(&self) -> i32 {
        self.fd
    }

    #[inline]
    pub(crate) fn files(&self) -> &Arc<crate::process::FilesTable> {
        &self.files
    }

    pub(super) fn commit_with_guard(
        mut self,
        _process: &mut crate::process::Process,
        descriptor: FileDescriptor,
    ) -> i32 {
        self.files.lock().commit_reserved_fd(self.fd, descriptor);
        self.active = false;
        self.fd
    }

    pub(super) fn try_new_with_guard(
        process: crate::process::ProcessArc,
        proc_guard: &mut crate::process::Process,
        cloexec: bool,
    ) -> Result<Self, SyscallError> {
        let fd = proc_guard
            .reserve_fd_with_cloexec(cloexec)
            .ok_or(SyscallError::EMFILE)?;
        let files = Arc::clone(&proc_guard.files);
        Ok(Self {
            process,
            files,
            fd,
            active: true,
        })
    }

    pub(crate) fn try_new(
        process: crate::process::ProcessArc,
        cloexec: bool,
    ) -> Result<Self, SyscallError> {
        let (files, fd) = {
            let mut proc_guard = process.lock();
            let fd = proc_guard
                .reserve_fd_with_cloexec(cloexec)
                .ok_or(SyscallError::EMFILE)?;
            (Arc::clone(&proc_guard.files), fd)
        };
        Ok(Self {
            process,
            files,
            fd,
            active: true,
        })
    }

    /// Reserve another FD slot only if `process` still points at `expected_files`
    /// (preventing a multi-event fanotify read batch from splitting descriptors
    /// across two FD tables or emitting duplicate FD numbers across a concurrent
    /// `unshare(CLONE_FILES)`).
    pub(crate) fn try_new_same_table(
        process: crate::process::ProcessArc,
        expected_files: &Arc<crate::process::FilesTable>,
        cloexec: bool,
    ) -> Result<Self, SyscallError> {
        let (files, fd) = {
            let mut proc_guard = process.lock();
            if !Arc::ptr_eq(&proc_guard.files, expected_files) {
                return Err(SyscallError::EAGAIN);
            }
            let fd = proc_guard
                .reserve_fd_with_cloexec(cloexec)
                .ok_or(SyscallError::EMFILE)?;
            (Arc::clone(&proc_guard.files), fd)
        };
        Ok(Self {
            process,
            files,
            fd,
            active: true,
        })
    }

    /// Publish directly into the pinned `FilesTable` while the caller already
    /// holds its Process guard (respecting `Process -> FilesTable` lock order
    /// and serializing with cgroup charge migration).
    ///
    /// The returned `FileDescriptor` on error must be dropped only after the
    /// caller releases its Process guard (R170-6: `FileHandle::drop` may
    /// re-enter the VFS).
    pub(crate) fn install_with_guard(
        mut self,
        _proc: &mut crate::process::Process,
        desc: crate::process::FileDescriptor,
    ) -> Result<i32, crate::process::FileDescriptor> {
        let res = {
            let mut files = self.files.lock();
            match files.try_commit_reserved_fd(self.fd, desc) {
                Ok(()) => Ok(self.fd),
                Err(desc) => {
                    if files.owners() > 0 {
                        let _ = files.cancel_fd_reservation(self.fd);
                    }
                    Err(desc)
                }
            }
        };
        self.active = false;
        res
    }

    /// Publish for callers that hold NO Process guard. Acquires `Process ->
    /// FilesTable` to serialize with cgroup migration and releases both locks
    /// before returning any rejected descriptor.
    pub(crate) fn install(
        self,
        desc: crate::process::FileDescriptor,
    ) -> Result<i32, crate::process::FileDescriptor> {
        let process = Arc::clone(&self.process);
        let mut guard = process.lock();
        self.install_with_guard(&mut guard, desc)
    }
}

impl Drop for FdPublicationReservation {
    fn drop(&mut self) {
        if self.active {
            let _proc_guard = self.process.lock();
            let mut files = self.files.lock();
            if files.owners() > 0 && !files.cancel_fd_reservation(self.fd) {
                klog!(
                    Error,
                    "R180-23/RF180-37: stale or corrupt FD publication reservation rollback"
                );
            }
        }
    }
}

/// Zero-clone borrowed sibling of `FdPublicationReservation` for callers that
/// already hold `&'a ProcessArc` across the entire open transaction.
#[must_use = "dropping an uncommitted FD reservation cancels its files.max admission"]
struct ScopedFdReservation<'a> {
    process: &'a crate::process::ProcessArc,
    fd: i32,
    active: bool,
}

impl<'a> ScopedFdReservation<'a> {
    #[inline]
    fn try_new_with_guard(
        process: &'a crate::process::ProcessArc,
        proc_guard: &mut crate::process::Process,
        cloexec: bool,
    ) -> Result<Self, SyscallError> {
        let fd = proc_guard
            .reserve_fd_with_cloexec(cloexec)
            .ok_or(SyscallError::EMFILE)?;
        Ok(Self {
            process,
            fd,
            active: true,
        })
    }

    #[inline]
    fn commit_with_guard(
        mut self,
        process: &mut crate::process::Process,
        descriptor: FileDescriptor,
    ) -> i32 {
        process.commit_reserved_fd(self.fd, descriptor);
        self.active = false;
        self.fd
    }
}

impl Drop for ScopedFdReservation<'_> {
    fn drop(&mut self) {
        if self.active {
            let cancelled = self.process.lock().cancel_fd_reservation(self.fd);
            if !cancelled {
                klog!(
                    Error,
                    "R180-23/RF180-37: stale or corrupt scoped FD publication reservation rollback"
                );
            }
        }
    }
}

/// Internal helper for sys_open that works on already-copied path.
///
/// This eliminates TOCTOU window in sys_openat where the path could be modified
/// between checking the first byte and calling sys_open.
pub(super) fn sys_open_internal(
    path_str: &str,
    flags: i32,
    mode: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1021); // sys_open_internal entry
    }

    // 获取当前进程（直接借用 syscall_entry_prepare 的 ProcessArc，避免多余 Arc::clone/drop）
    let owned_process;
    let process: &ProcessArc = match entry_proc {
        Some(arc) => arc,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            owned_process = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &owned_process
        }
    };

    // Removed duplicate LSM hook_file_create / hook_file_open from
    // the syscall layer.  The VFS layer (manager.rs open_file / create_file)
    // already invokes both hooks with the authoritative inode metadata.
    // Keeping the hooks here caused:
    //   1. Double hook invocation per open, with inconsistent object identity
    //      (path_hash here vs real inode in VFS).
    //   2. Risk of policy desync if one layer is bypassed.
    let open_flags = flags as u32;

    // 获取 VFS 回调（无锁原子读取）
    let open_fn = get_vfs_open_callback().ok_or(SyscallError::ENOSYS)?;

    // + lock consolidation: acquire shared credentials, reserve both
    // the numeric FD slot and files.max credit, AND snapshot fs/mount_ns/user_ns
    // in ONE Process lock so VFS does not re-lock `Process` to build its
    // `OperationContext`. The guard rolls back on every `?` below.
    let need_cwd = !path_str.starts_with('/');
    let root_mnt_ns_id = crate::mount_namespace::ROOT_MNT_NAMESPACE.id();
    let (credentials, fd_reservation, open_snapshot) = {
        let mut proc = process.lock();
        let snapshot_seq = crate::process::fs_ctx_mutation_seq();
        let credentials = proc.shared_credentials();
        let fd_reservation =
            ScopedFdReservation::try_new_with_guard(process, &mut proc, open_flags & 0x80000 != 0)?;
        let (fs, umask, cwd_omitted) = proc.fs.snapshot_for_open(need_cwd);
        let mount_ns = if proc.mount_ns.id() == root_mnt_ns_id {
            None
        } else {
            Some(proc.mount_ns.clone())
        };
        let user_ns = if proc.user_ns.is_root() {
            None
        } else {
            Some(proc.user_ns.clone())
        };
        let snapshot = VfsOpenProcessSnapshot {
            pid: proc.pid,
            tgid: proc.tgid,
            process: None,
            mount_ns,
            user_ns,
            landlock_domain: proc.landlock_domain.clone(),
            fs,
            umask,
            snapshot_seq,
            cwd_omitted,
        };
        (credentials, fd_reservation, snapshot)
    };
    let credential_authorization = credentials.begin_authorization();
    let cred_gen_before = credentials.generation();

    // 调用 VFS 打开文件 — VFS enforces LSM hooks with real inode context
    // RUNG 2: VFS failure auto-rollback via Drop (fd_reservation + PreparedFileHandle)
    let prepared = open_fn(
        path_str,
        open_flags,
        mode,
        &credential_authorization,
        Some(open_snapshot),
    )?;
    publish_prepared_open_with_commit(
        process,
        open_flags,
        prepared,
        |proc_guard, descriptor| fd_reservation.commit_with_guard(proc_guard, descriptor),
        credential_authorization,
        cred_gen_before,
    )
}

pub(super) fn publish_prepared_open(
    process: &crate::process::ProcessArc,
    open_flags: u32,
    prepared: PreparedVfsOpen,
    fd_reservation: FdPublicationReservation,
    authorization: crate::process::CredentialAuthorization,
    credential_generation: u64,
) -> SyscallResult {
    publish_prepared_open_with_commit(
        process,
        open_flags,
        prepared,
        |proc_guard, descriptor| fd_reservation.commit_with_guard(proc_guard, descriptor),
        authorization,
        credential_generation,
    )
}

fn publish_prepared_open_with_commit<F>(
    process: &crate::process::ProcessArc,
    open_flags: u32,
    prepared: PreparedVfsOpen,
    commit_fd: F,
    authorization: crate::process::CredentialAuthorization,
    credential_generation: u64,
) -> SyscallResult
where
    F: FnOnce(&mut crate::process::Process, FileDescriptor) -> i32,
{
    #[cfg(feature = "open_fault_probe")]
    let probe = prepared.probe;
    #[cfg(feature = "open_fault_probe")]
    let credential_generation = if probe == OpenFaultProbe::StaleCredentials {
        credential_generation.wrapping_add(1)
    } else {
        credential_generation
    };
    // Fast path for non-truncate opens (O_RDONLY / O_WRONLY / O_RDWR without
    // O_TRUNC): `finalize` performs zero mutation, so run it first and complete
    // credential validation, capability allocation/installation, and FD commit
    // in ONE `Process` lock while reusing the verified `(dev, ino, mode)` stat.
    const O_TRUNC_FLAG: u32 = 0o1000;
    #[cfg(not(feature = "open_fault_probe"))]
    if (open_flags & O_TRUNC_FLAG) == 0 {
        let (descriptor, cached_stat) = prepared.finish_no_truncate()?;
        let (dev, ino, mode) = match cached_stat {
            Some(s) => s,
            None => {
                let st = descriptor.stat().map_err(|_| SyscallError::EIO)?;
                (st.dev, st.ino, st.mode)
            }
        };
        let (fd, grant, pty_ep) = {
            let mut proc = process.lock();
            if !proc.credentials_match_authorization(&authorization)
                || proc.cred_generation() != credential_generation
            {
                return Err(SyscallError::EAGAIN);
            }
            // Acquire the existing pipe's capability refcount strictly BEFORE
            // publishing the FD (verifying both `pipe_id` and `end_type` match
            // the caller's own `CapTable` entry so a foreign `/proc/<pid>/fd/<n>`
            // or opposite-end pipe cannot increment an unrelated capability
            // sharing the same numeric CapId).
            if let (Some(pipe_id), Some(cid)) = (descriptor.pipe_id(), descriptor.cap_id()) {
                let end_type = match descriptor.type_name() {
                    "PipeRead" => cap::PipeEndType::Read,
                    "PipeWrite" => cap::PipeEndType::Write,
                    _ => return Err(SyscallError::EBADF),
                };
                proc.capability_increment_pipe_refcount(cid, pipe_id, end_type)
                    .map_err(|_| SyscallError::EBADF)?;
            }
            let grant = if mode & S_IFMT == 0o100000
                && !descriptor.is_namespace_fd()
                && descriptor.pipe_id().is_none()
            {
                let mut rights = cap::CapRights::empty();
                let access_mode = open_flags & 0x3;
                if access_mode == 0 || access_mode == 2 {
                    rights |= cap::CapRights::READ;
                }
                if access_mode == 1 || access_mode == 2 {
                    rights |= cap::CapRights::WRITE;
                }
                let entry = cap::CapEntry::with_flags(
                    cap::CapObject::RegularFile(cap::RegularFile {
                        inode_id: ino,
                        fs_id: dev,
                    }),
                    rights,
                    cap::CapFlags::empty(),
                );
                let (cap_id, grant) =
                    proc.allocate_capability_authorized_in_place(authorization.derive(), entry)?;
                descriptor.set_cap_id(cap_id);
                Some(grant)
            } else {
                None
            };
            let pty_ep = descriptor.pty_endpoint();
            let fd = commit_fd(&mut proc, descriptor);
            (fd, grant, pty_ep)
        };
        if let Some(grant) = grant {
            grant.audit();
        }
        const O_NOCTTY_FLAG: u32 = 0o400;
        const O_PATH_FLAG: u32 = 0o10000000;
        if let Some(ep) = pty_ep {
            if !ep.is_master && (open_flags & (O_NOCTTY_FLAG | O_PATH_FLAG)) == 0 {
                crate::pty::maybe_auto_attach_ctty_by_ref(ep);
            }
        }
        return Ok(fd as usize);
    }

    let mut cap_authority_slot = None;
    let cached_stat = prepared.cached_stat;
    let (descriptor, prepared_cap) = prepared.finish_after(|descriptor| {
        let (dev, ino, mode) = match cached_stat {
            Some(s) => s,
            None => {
                let stat = descriptor.stat().map_err(|_| SyscallError::EIO)?;
                (stat.dev, stat.ino, stat.mode)
            }
        };
        let proc = process.lock();
        if !proc.credentials_match_authorization(&authorization)
            || proc.cred_generation() != credential_generation
        {
            #[cfg(feature = "open_fault_probe")]
            if probe == OpenFaultProbe::StaleCredentials {
                assert!(proc.credentials_match_authorization(&authorization));
                klog::klog_always!("KSA-004-INJECT stage=credential errno=11");
            }
            return Err(SyscallError::EAGAIN);
        }
        if mode & S_IFMT == 0o100000
            && !descriptor.is_namespace_fd()
            && descriptor.pipe_id().is_none()
        {
            let mut rights = cap::CapRights::empty();
            let access_mode = open_flags & 0x3;
            if access_mode == 0 || access_mode == 2 {
                rights |= cap::CapRights::READ;
            }
            if access_mode == 1 || access_mode == 2 {
                rights |= cap::CapRights::WRITE;
            }
            let entry = cap::CapEntry::with_flags(
                cap::CapObject::RegularFile(cap::RegularFile {
                    inode_id: ino,
                    fs_id: dev,
                }),
                rights,
                cap::CapFlags::empty(),
            );
            #[cfg(feature = "open_fault_probe")]
            if probe == OpenFaultProbe::CapabilityAllocation {
                klog::klog_always!("KSA-004-INJECT stage=capability errno=12");
                return Err(SyscallError::ENOMEM);
            }
            let cap_authority = cap_authority_slot.insert(proc.capability_table_authority());
            let reservation =
                prepare_cap_allocation_authorized(&proc, cap_authority, authorization.derive())?;
            descriptor.set_cap_id(reservation.cap_id());
            Ok(Some((reservation, entry)))
        } else {
            Ok(None)
        }
    })?;
    let (fd, grant, pty_ep) = {
        let mut proc = process.lock();
        // Acquire existing pipe refcount (verifying both `pipe_id` and
        // `end_type` match the caller's own `CapTable` entry) and install any
        // reserved capability strictly BEFORE `commit_fd` (which is infallible)
        // so a sibling thread closing the new FD immediately after publication
        // sees the live capability slot and never leaks it.
        if let (Some(pipe_id), Some(cid)) = (descriptor.pipe_id(), descriptor.cap_id()) {
            let end_type = match descriptor.type_name() {
                "PipeRead" => cap::PipeEndType::Read,
                "PipeWrite" => cap::PipeEndType::Write,
                _ => {
                    drop(prepared_cap);
                    return Err(SyscallError::EBADF);
                }
            };
            if proc
                .capability_increment_pipe_refcount(cid, pipe_id, end_type)
                .is_err()
            {
                drop(prepared_cap);
                return Err(SyscallError::EBADF);
            }
        }
        let grant = prepared_cap.map(|(reservation, entry)| reservation.install(entry));
        let pty_ep = descriptor.pty_endpoint();
        let fd = commit_fd(&mut proc, descriptor);
        (fd, grant, pty_ep)
    };
    if let Some(grant) = grant {
        grant.audit();
    }
    const O_NOCTTY_FLAG: u32 = 0o400;
    const O_PATH_FLAG: u32 = 0o10000000;
    if let Some(ep) = pty_ep {
        if !ep.is_master && (open_flags & (O_NOCTTY_FLAG | O_PATH_FLAG)) == 0 {
            crate::pty::maybe_auto_attach_ctty_by_ref(ep);
        }
    }
    Ok(fd as usize)
}

/// sys_stat - 获取文件状态
///
/// # Arguments
/// * `path` - 文件路径（用户空间指针）
/// * `statbuf` - 指向用户空间 VfsStat 结构体的指针
///
/// # Returns
/// 成功返回 0，失败返回错误码
///
/// # Security (Z-3 fix)
/// 使用 fault-tolerant copy_user_cstring 复制用户路径，防止 TOCTOU 和内核 panic
pub(super) fn sys_stat(
    path: *const u8,
    statbuf: *mut VfsStat,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    // 验证路径指针与 statbuf 指针
    if path.is_null() || statbuf.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // Zero-heap stack path copy (256B fast path, heap fallback for long paths)
    with_user_path_str(path, |path_str| {
        if path_str.is_empty() {
            return Err(SyscallError::EINVAL);
        }
        sys_stat_internal_ns(path_str, statbuf, fast_cache.map(|c| c.is_root_user_ns))
    })
}

/// Copy VfsStat to userspace via a zeroed byte buffer so that
/// every byte of the 144-byte Linux stat record is kernel-controlled.
/// The layout no longer has implicit padding (pad0 and
/// unused0..2 are explicit fields, serialized as 0 below); the zeroed staging
/// buffer is retained as defense-in-depth.
#[inline]
pub(super) fn copy_vfs_stat_to_user(
    user_dst: *mut VfsStat,
    stat: &VfsStat,
) -> Result<(), SyscallError> {
    copy_vfs_stat_to_user_fast(user_dst, stat, None)
}

#[inline]
pub(super) fn copy_vfs_stat_to_user_fast(
    user_dst: *mut VfsStat,
    stat: &VfsStat,
    is_root_user_ns: Option<bool>,
) -> Result<(), SyscallError> {
    let has_invalid_id = stat.uid == u32::MAX || stat.gid == u32::MAX;
    let mapped_storage;
    let stat = if is_root_user_ns == Some(true) && !has_invalid_id {
        // Root user namespace is the identity UID/GID mapping: skip
        // `PROCESS_TABLE.read()` + `Process.lock()` + `Arc::clone(&user_ns)`.
        stat
    } else if is_root_user_ns == Some(true) {
        // Unmapped ID sentinel from an idmapped mount translates to overflowid (65534).
        mapped_storage = VfsStat {
            uid: if stat.uid == u32::MAX {
                65534
            } else {
                stat.uid
            },
            gid: if stat.gid == u32::MAX {
                65534
            } else {
                stat.gid
            },
            ..*stat
        };
        &mapped_storage
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let (uid, gid) = crate::process::with_process_ref(pid, |process| {
            let ns = &process.lock().user_ns;
            if ns.is_root() {
                (
                    if stat.uid == u32::MAX {
                        65534
                    } else {
                        stat.uid
                    },
                    if stat.gid == u32::MAX {
                        65534
                    } else {
                        stat.gid
                    },
                )
            } else {
                (
                    if stat.uid == u32::MAX {
                        65534
                    } else {
                        ns.map_uid_to_ns(stat.uid).unwrap_or(65534)
                    },
                    if stat.gid == u32::MAX {
                        65534
                    } else {
                        ns.map_gid_to_ns(stat.gid).unwrap_or(65534)
                    },
                )
            }
        })
        .ok_or(SyscallError::ESRCH)?;
        mapped_storage = VfsStat { uid, gid, ..*stat };
        &mapped_storage
    };
    // lint-repr-c-copy: allow (no-padding: VfsStat is 144 bytes, align 8, all gaps explicit fields)
    let raw = unsafe {
        core::slice::from_raw_parts(
            stat as *const VfsStat as *const u8,
            mem::size_of::<VfsStat>(),
        )
    };
    copy_to_user(user_dst as *mut u8, raw)
}

#[inline]
fn copy_vfs_stat_to_user_on_cpu(
    cpu: usize,
    pid: ProcessId,
    user_dst: *mut VfsStat,
    stat: &VfsStat,
    is_root_user_ns: bool,
) -> Result<(), SyscallError> {
    if is_root_user_ns && stat.uid != u32::MAX && stat.gid != u32::MAX {
        // lint-repr-c-copy: allow (no-padding: VfsStat is 144 bytes, align 8, all gaps explicit fields)
        let raw = unsafe {
            core::slice::from_raw_parts(
                stat as *const VfsStat as *const u8,
                mem::size_of::<VfsStat>(),
            )
        };
        return crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, user_dst as *mut u8, raw)
            .map_err(|_| SyscallError::EFAULT);
    }
    copy_vfs_stat_to_user_fast(user_dst, stat, Some(is_root_user_ns))
}

/// Internal helper for sys_stat that works on already-copied path.
///
/// This eliminates TOCTOU window in sys_fstatat where the path could be modified
/// between checking the first byte and calling sys_stat.
pub(super) fn sys_stat_internal(path_str: &str, statbuf: *mut VfsStat) -> SyscallResult {
    sys_stat_internal_ns(path_str, statbuf, None)
}

pub(super) fn sys_stat_internal_ns(
    path_str: &str,
    statbuf: *mut VfsStat,
    is_root_user_ns: Option<bool>,
) -> SyscallResult {
    // 获取 VFS stat 回调（无锁原子读取）
    let stat_fn = get_vfs_stat_callback().ok_or(SyscallError::ENOSYS)?;

    // 调用 VFS stat
    let stat = stat_fn(path_str)?;

    // Copy via zeroed buffer to avoid padding info leak
    copy_vfs_stat_to_user_fast(statbuf, &stat, is_root_user_ns)?;

    Ok(0)
}

/// sys_fstat - 获取文件描述符状态
///
/// 现在返回真实的 inode 元数据，而非虚假数据。
/// - 标准流 (0/1/2) 返回字符设备模式 (S_IFCHR | 0666)
/// - FileHandle: 查询底层 inode.stat() 获取真实元数据
/// - PipeHandle: 返回 S_IFIFO | 0666 模式
/// - 其他类型: 返回 EBADF
///
/// # Arguments
/// * `fd` - 文件描述符
/// * `statbuf` - 指向用户空间 VfsStat 结构体的指针
///
/// # Returns
/// 成功返回 0，失败返回错误码
///
/// # Security
/// 此修复解决了 R41-1 安全漏洞：之前的实现返回虚假的 S_IFREG|0644
/// 给所有 fd>2，导致类型混淆和安全策略绕过。现在正确返回文件
/// 类型（普通文件、FIFO 等），使安全检查能够正确判断 fd 类型。
pub(super) fn sys_fstat(
    fd: i32,
    statbuf: *mut VfsStat,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    // 验证 statbuf 指针
    if statbuf.is_null() {
        return Err(SyscallError::EFAULT);
    }

    validate_user_ptr(statbuf as *const u8, mem::size_of::<VfsStat>())?;

    // 负数 fd 无效
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }

    enum FstatStep {
        Done(Result<VfsStat, SyscallError>),
        Slow(crate::process::FileDescriptor),
    }

    // Leaf-safe descriptors (RamFsInode under permissive LSM,
    // pipes, sockets, console, eventfd/timerfd/signalfd/epoll) compute metadata
    // inline without Box/Arc allocation. Any descriptor that may touch procfs,
    // blocking VFS locks, or enforcing LSM falls back to cloning out and calling
    // `stat()` strictly outside the Process lock.
    let (step, is_root_user_ns) = match entry_proc {
        Some(process) => {
            let proc = process.lock();
            let is_root = proc.user_ns.is_root();
            let fd_ref = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let step = if let Some(res) = fd_ref.try_stat_fast() {
                FstatStep::Done(res)
            } else {
                FstatStep::Slow(fd_ref.try_clone_box().map_err(|_| SyscallError::ENOMEM)?)
            };
            (step, is_root)
        }
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(
                pid,
                |process| -> Result<(FstatStep, bool), SyscallError> {
                    let proc = process.lock();
                    let is_root = proc.user_ns.is_root();
                    let fd_ref = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                    let step = if let Some(res) = fd_ref.try_stat_fast() {
                        FstatStep::Done(res)
                    } else {
                        FstatStep::Slow(fd_ref.try_clone_box().map_err(|_| SyscallError::ENOMEM)?)
                    };
                    Ok((step, is_root))
                },
            )
            .ok_or(SyscallError::ESRCH)??
        }
    };

    let stat = match step {
        FstatStep::Done(res) => res?,
        FstatStep::Slow(fd_obj) => fd_obj.stat()?,
    };

    // Copy via zeroed buffer to avoid padding info leak.
    // Pure read-only syscall: hardware exception table in `copy_to_user` handles
    // unmapped/read-only user pointers directly without a redundant page walk.
    copy_vfs_stat_to_user_fast(statbuf, &stat, Some(is_root_user_ns))?;

    Ok(0)
}

/// sys_lseek - 移动文件读写偏移
///
/// # Arguments
/// * `fd` - 文件描述符
/// * `offset` - 偏移量
/// * `whence` - 偏移起点：
///   - 0 (SEEK_SET): 从文件开头
///   - 1 (SEEK_CUR): 从当前位置
///   - 2 (SEEK_END): 从文件结尾
///
/// # Returns
/// 成功返回新的偏移位置，失败返回错误码
/// Fast-leaf `lseek(fd, offset, whence)` for SEEK_SET / SEEK_CUR using the
/// lock-free per-CPU `FilesTable` pointer. Returns `None` ONLY when the VFS slow path
/// (`SEEK_END` or non-direct fd) is required.
#[inline]
pub(super) fn sys_lseek_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    offset: i64,
    whence: i32,
) -> Option<SyscallResult> {
    if files_ptr == 0 {
        return None;
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            if let Some(res) = fd_obj.try_seek_fast(offset, whence) {
                return Some(res.map(|v| v as usize));
            }
            if !(0..=4).contains(&whence) {
                return Some(Err(SyscallError::EINVAL));
            }
            None
        })
    }
}

pub(super) fn sys_lseek(fd: i32, offset: i64, whence: i32) -> SyscallResult {
    enum SeekStep {
        Done(Result<u64, SyscallError>),
        Slow(crate::process::FileDescriptor),
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // Single-lock lookup: ConsoleFile returns ESPIPE immediately, SEEK_SET /
    // SEEK_CUR on seekable FileHandle update the leaf offset lock in place with
    // zero Box/Arc allocation, and SEEK_END / other descriptors clone out and
    // release Process lock before calling VFS (preserving R130-2 lock order).
    let step = crate::process::with_process_ref(pid, |process| -> Result<SeekStep, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        if fd_obj
            .as_any()
            .downcast_ref::<crate::process::ConsoleFile>()
            .is_some()
        {
            return Ok(SeekStep::Done(Err(SyscallError::ESPIPE)));
        }
        // Check descriptor-specific fast seek BEFORE whence bounds so
        // non-seekable descriptors (pipes, FIFOs, PTYs) always return ESPIPE
        // even for SEEK_DATA(3) / SEEK_HOLE(4), matching Linux `vfs_llseek`.
        if let Some(res) = fd_obj.try_seek_fast(offset, whence) {
            return Ok(SeekStep::Done(res));
        }
        if !(0..=4).contains(&whence) {
            return Ok(SeekStep::Done(Err(SyscallError::EINVAL)));
        }
        let cloned = fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)?;
        Ok(SeekStep::Slow(cloned))
    })
    .ok_or(SyscallError::ESRCH)??;

    match step {
        SeekStep::Done(Ok(new_offset)) => Ok(new_offset as usize),
        SeekStep::Done(Err(e)) => Err(e),
        SeekStep::Slow(file_ops) => {
            // Process lock released here — safe for VFS operations
            let lseek_fn = get_vfs_lseek_callback().ok_or(SyscallError::EINVAL)?;
            match lseek_fn(file_ops.as_any(), offset, whence) {
                Ok(new_offset) => Ok(new_offset as usize),
                Err(e) => Err(e),
            }
        }
    }
}

/// sys_close - 关闭文件描述符
pub(super) fn sys_close(fd: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1030); // sys_close entry
    }

    // Standard streams are ordinary fd-table entries (ConsoleFile).
    // The close callback removes them like any other descriptor and returns
    // EBADF for an unused number; there is no console special case.
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1032); // sys_close callback path
    }

    // 获取回调函数指针（无锁原子读取）
    let close_fn = get_fd_close_callback().ok_or(SyscallError::EBADF)?;

    // 在锁外执行关闭
    close_fn(fd, entry_proc)?;
    Ok(0)
}

/// sys_ioctl - I/O 控制
///
/// 为 musl libc 提供最小化 stub 实现。
/// musl 会在终端检测时调用 TCGETS 等 ioctl，返回 ENOTTY 表明不是终端。
///
/// # Arguments
/// * `fd` - 文件描述符
/// * `cmd` - ioctl 命令码
/// * `arg` - 命令参数
///
/// # Returns
/// 当前始终返回 ENOTTY（不是终端设备）
pub(super) fn sys_ioctl(fd: i32, cmd: u64, arg: u64) -> SyscallResult {
    // Generic file-descriptor ioctls valid on sockets, pipes, and regular fds.
    const FIONBIO: u64 = 0x5421; // Set/clear O_NONBLOCK
    const FIONCLEX: u64 = 0x5450; // Clear FD_CLOEXEC
    const FIOCLEX: u64 = 0x5451; // Set FD_CLOEXEC
    const FIOASYNC: u64 = 0x5452; // Set/clear async I/O notification
    const O_NONBLOCK_FLAG: u32 = 0o4000;

    match cmd {
        FIONBIO => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            crate::usercopy::copy_from_user_safe(&mut raw, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let enable = i32::from_ne_bytes(raw) != 0;
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            return crate::process::with_process_ref(pid, |process_arc| -> SyscallResult {
                let proc = process_arc.lock();
                let descriptor = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                let cur = descriptor.status_flags()?;
                let next = if enable {
                    cur | O_NONBLOCK_FLAG
                } else {
                    cur & !O_NONBLOCK_FLAG
                };
                descriptor.set_status_flags(next)?;
                Ok(0)
            })
            .ok_or(SyscallError::ESRCH)?;
        }
        FIOASYNC => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            crate::usercopy::copy_from_user_safe(&mut raw, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let _enable = i32::from_ne_bytes(raw) != 0;
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            return crate::process::with_process_ref(pid, |process_arc| -> SyscallResult {
                let proc = process_arc.lock();
                proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                Ok(0)
            })
            .ok_or(SyscallError::ESRCH)?;
        }
        FIOCLEX | FIONCLEX => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            return crate::process::with_process_ref(pid, |process_arc| -> SyscallResult {
                let mut proc = process_arc.lock();
                proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                proc.set_fd_cloexec(fd, cmd == FIOCLEX)
                    .map_err(|_| SyscallError::ENOMEM)?;
                Ok(0)
            })
            .ok_or(SyscallError::ESRCH)?;
        }
        _ => {}
    }

    // Dispatch socket interface-config and route-table SIOC* ioctls.
    if let Some(res) = super::net_ioctl::try_socket_ioctl(fd, cmd, arg) {
        return res;
    }
    // Dispatch userfaultfd (`UFFDIO_*`) and perf_event (`PERF_EVENT_IOC_*`) ioctls.
    if let Some(res) = super::uring_security::try_security_fd_ioctl(fd, cmd, arg) {
        return res;
    }
    // Dispatch PTY master/slave ioctls (`TIOCGPTN`, `TIOCSPTLCK`, `TC*`, `TIOC*`).
    if let Some(res) = super::pty_ioctl::try_pty_ioctl(fd, cmd, arg) {
        return res;
    }
    // Dispatch `FIONREAD` (`0x541B` / `SIOCINQ`) for pipes, AF_UNIX, INET, and IPv4 raw sockets.
    // Console/TTY descriptors return `None` here and fall through to `lookup_tty_ioctl_target`.
    if cmd == 0x541B {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let target = crate::process::with_process_ref(pid, |process_arc| {
            let proc = process_arc.lock();
            let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let caller_ns_id = proc.net_ns.id();
            resolve_fionread_target_checked(&desc, caller_ns_id, |cap_id, check| {
                let entry = proc
                    .capability_lookup(cap_id)
                    .map_err(cap_error_to_syscall)?;
                check(&entry)
            })
        })
        .ok_or(SyscallError::ESRCH)??;
        if let Some(target) = target {
            let bytes_i32 = eval_fionread_target(target)?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let raw = bytes_i32.to_ne_bytes();
            crate::usercopy::copy_to_user_safe(arg as *mut u8, &raw)
                .map_err(|_| SyscallError::EFAULT)?;
            return Ok(0);
        }
    }
    // Dispatch `/dev/net/tun` ioctls (`TUNSETIFF`, `TUNGETIFF`, `TUNSETPERSIST`, `TUNGETFEATURES`).
    if let Some(res) = super::packet_sock::try_tuntap_ioctl(fd, cmd, arg) {
        return res;
    }
    // Dispatch `/dev/input/event0` Linux evdev ioctls (`EVIOCGVERSION`, `EVIOCGID`, `EVIOCGNAME`, `EVIOCGBIT`, `EVIOCGKEY`).
    if let Some(res) = crate::evdev::try_evdev_ioctl(fd, cmd, arg) {
        return res;
    }
    // Dispatch VFS block/loop/FUSE device ioctls (`LOOP_*`, `LOOP_CTL_*`, `BLK*`, `FUSE_DEV_IOC_CLONE`).
    if let Some(cb) = super::helpers::get_vfs_device_ioctl_callback() {
        if let Some(res) = cb(fd, cmd, arg) {
            return res;
        }
    }

    let console = lookup_tty_ioctl_target(fd)?;

    // SLICE 5+: Basic termios support for stdin/stdout/stderr
    // Common ioctl commands for terminal control
    const TCGETS: u64 = 0x5401; // Get terminal attributes
    const TCSETS: u64 = 0x5402; // Set terminal attributes
    const TCSETSW: u64 = 0x5403; // Set after drain
    const TCSETSF: u64 = 0x5404; // Set after flush
    const TIOCGWINSZ: u64 = 0x5413; // Get window size
    const TIOCSWINSZ: u64 = 0x5414; // Set window size
    const FIONREAD: u64 = 0x541B; // Bytes available to read
                                  // Controlling terminal & foreground process group job control ioctls.
    const TIOCSCTTY: u64 = 0x540E; // Make controlling terminal
    const TIOCGPGRP: u64 = 0x540F; // Get foreground process group
    const TIOCSPGRP: u64 = 0x5410; // Set foreground process group
    const TIOCNOTTY: u64 = 0x5422; // Give up controlling terminal
    const TIOCGSID: u64 = 0x5429; // Get session ID of controlling terminal

    match cmd {
        TCGETS if console.is_some() => {
            // Return live console termios structure (36 bytes Linux UAPI on x86_64).
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let termios = crate::tty::get_termios_bytes();
            crate::usercopy::copy_to_user_safe(arg as *mut u8, &termios)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        TCSETS | TCSETSW | TCSETSF if console.is_some() => {
            crate::pty::check_console_job_control(false)?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut termios_buf = [0u8; crate::tty::TERMIOS_SIZE];
            crate::usercopy::copy_from_user_safe(&mut termios_buf, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            crate::tty::set_termios_bytes(&termios_buf, cmd == TCSETSF);
            Ok(0)
        }
        crate::pty::TCGETS2 if console.is_some() => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let termios2 = crate::tty::get_termios2_bytes();
            crate::usercopy::copy_to_user_safe(arg as *mut u8, &termios2)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        crate::pty::TCSETS2 | crate::pty::TCSETSW2 | crate::pty::TCSETSF2 if console.is_some() => {
            crate::pty::check_console_job_control(false)?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut termios2_buf = [0u8; crate::tty::TERMIOS2_SIZE];
            crate::usercopy::copy_from_user_safe(&mut termios2_buf, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            crate::tty::set_termios2_bytes(&termios2_buf, cmd == crate::pty::TCSETSF2);
            Ok(0)
        }
        crate::pty::TCSBRK if console.is_some() => {
            crate::pty::check_console_job_control(false)?;
            Ok(0)
        }
        crate::pty::TCXONC if console.is_some() => {
            if !matches!(
                arg,
                crate::pty::TCOOFF | crate::pty::TCOON | crate::pty::TCIOFF | crate::pty::TCION
            ) {
                return Err(SyscallError::EINVAL);
            }
            crate::pty::check_console_job_control(false)?;
            // Raw kernel console has no suspendable TX/RX flow-control queue;
            // report unsupported rather than silently succeeding as a no-op.
            Err(SyscallError::EOPNOTSUPP)
        }
        crate::pty::TCFLSH if console.is_some() => {
            crate::pty::check_console_job_control(false)?;
            crate::tty::flush_console_queues(arg)?;
            Ok(0)
        }
        crate::pty::TIOCOUTQ if console.is_some() => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let queued: i32 = 0;
            crate::usercopy::copy_to_user_safe(arg as *mut u8, &queued.to_ne_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        TIOCGWINSZ if console.is_some() => {
            // Return default window size (80x24)
            // struct winsize { ws_row, ws_col, ws_xpixel, ws_ypixel } = 8 bytes (4 u16s)
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let winsize: [u16; 4] = [24, 80, 0, 0]; // rows, cols, xpixel, ypixel
                                                    // lint-repr-c-copy: allow (winsize is [u16;4], no padding, deterministic layout)
            let winsize_bytes =
                unsafe { core::slice::from_raw_parts(winsize.as_ptr() as *const u8, 8) };
            crate::usercopy::copy_to_user_safe(arg as *mut u8, winsize_bytes)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        TIOCSWINSZ if console.is_some() => {
            // Accept window size but don't store it
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut winsize_buf = [0u8; 8];
            crate::usercopy::copy_from_user_safe(&mut winsize_buf, arg as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        FIONREAD if console.is_some_and(|readable| readable) => {
            // poll/select: report the real count of buffered stdin bytes
            // (non-consuming keyboard probe), consistent with poll(fd0, POLLIN).
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let bytes_available: i32 = crate::tty::console_bytes_readable() as i32;
            // lint-repr-c-copy: allow (i32 is a primitive, no padding)
            let bytes_slice = unsafe {
                core::slice::from_raw_parts(&bytes_available as *const i32 as *const u8, 4)
            };
            crate::usercopy::copy_to_user_safe(arg as *mut u8, bytes_slice)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        TIOCSCTTY if console.is_some() => {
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
            // Must be a session leader.
            if tgid != sid {
                return Err(SyscallError::EPERM);
            }
            let steal = arg == 1;
            // P-8: Stealing a controlling terminal via TIOCSCTTY(1) requires
            // root-ns CAP_SYS_ADMIN or root-ns CapRights::ADMIN (never bare euid == 0).
            let privileged =
                crate::process::current_has_root_cap_or_admin(crate::process::CAP_SYS_ADMIN);
            if ctty_raw == crate::process::ThreadGroup::CTTY_CONSOLE
                && crate::process::console_tty_get_sid(job, true).is_ok()
            {
                return Ok(0);
            }
            if ctty_raw != crate::process::ThreadGroup::CTTY_NONE {
                return Err(SyscallError::EPERM);
            }
            let stolen_sid = crate::process::console_tty_attach(job, steal, privileged)?;
            if let Some(prev_sid) = stolen_sid {
                crate::process::clear_session_ctty(
                    prev_sid,
                    crate::process::ThreadGroup::CTTY_CONSOLE,
                );
            }
            let claim = proc_arc.lock().thread_group.try_claim_ctty_console();
            match claim {
                Ok(()) => {
                    wake_all_stdin_waiters_on_handoff();
                    Ok(0)
                }
                Err(existing) if existing == crate::process::ThreadGroup::CTTY_CONSOLE => {
                    wake_all_stdin_waiters_on_handoff();
                    Ok(0)
                }
                Err(_) => {
                    let _ = crate::process::console_tty_release_session(job);
                    Err(SyscallError::EPERM)
                }
            }
        }
        TIOCNOTTY if console.is_some() => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (tgid, job, has_console_ctty) = {
                let p = proc_arc.lock();
                (
                    p.tgid,
                    p.thread_group.job(),
                    p.thread_group.has_console_ctty(),
                )
            };
            let sid = job.sid;
            // Verify this console is indeed the caller's controlling terminal.
            let _ = crate::process::console_tty_get_sid(job, has_console_ctty)?;
            proc_arc.lock().thread_group.set_has_ctty(false);
            if tgid == sid {
                if let Some((old_fg, drained_bits)) =
                    crate::process::console_tty_release_session_for_hangup(job)
                {
                    crate::process::clear_session_console_ctty(job);
                    wake_all_stdin_waiters_on_handoff();
                    // POSIX: notify former foreground process group with SIGHUP + SIGCONT
                    // before draining non-stop latched TTY signals so a latched Ctrl-Z
                    // cannot synchronously self-stop the session leader before hangup.
                    crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGHUP);
                    crate::tty::deliver_signal_to_job(old_fg, crate::signal::Signal::SIGCONT);
                    crate::tty::deliver_latched_signals_after_hangup(old_fg, drained_bits);
                }
            }
            Ok(0)
        }
        TIOCGPGRP if console.is_some() => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (caller, has_console_ctty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.job(),
                    p.thread_group.has_console_ctty(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            let fg_global = crate::process::console_tty_get_fg_pgid(caller, has_console_ctty)?;
            let fg_view = match owning_ns {
                Some(ns) if ns.is_root() => fg_global as i32,
                Some(ns) => ns.lookup_ns_pid(fg_global).unwrap_or(0) as i32,
                None => fg_global as i32,
            };
            copy_to_user(arg as *mut u8, &fg_view.to_ne_bytes())?;
            Ok(0)
        }
        TIOCSPGRP if console.is_some() => {
            crate::pty::check_console_job_control(false)?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user(&mut raw, arg as *const u8)?;
            let req_pgid = i32::from_ne_bytes(raw);
            if req_pgid <= 0 {
                return Err(SyscallError::EINVAL);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (caller, has_console_ctty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.job(),
                    p.thread_group.has_console_ctty(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            // Verify caller has console ctty first.
            let _ = crate::process::console_tty_get_sid(caller, has_console_ctty)?;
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
            crate::process::console_tty_set_fg_pgid(caller, has_console_ctty, target)?;
            wake_all_stdin_waiters_on_handoff();
            Ok(0)
        }
        TIOCGSID if console.is_some() => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            let (caller, has_console_ctty, owning_ns) = {
                let p = proc_arc.lock();
                (
                    p.thread_group.job(),
                    p.thread_group.has_console_ctty(),
                    crate::pid_namespace::owning_namespace(&p.pid_ns_chain),
                )
            };
            let tty_sid = crate::process::console_tty_get_sid(caller, has_console_ctty)?;
            let view_sid = match owning_ns {
                Some(ns) if ns.is_root() => tty_sid as i32,
                Some(ns) => ns.lookup_ns_pid(tty_sid).unwrap_or(0) as i32,
                None => tty_sid as i32,
            };
            copy_to_user(arg as *mut u8, &view_sid.to_ne_bytes())?;
            Ok(0)
        }
        _ => {
            // For non-standard streams or unknown commands, return ENOTTY
            Err(SyscallError::ENOTTY)
        }
    }
}

// ============================================================================
// 文件系统附加系统调用
// ============================================================================

/// sys_getcwd - 获取当前工作目录
///
/// Walk the process's owned root/cwd bindings and copy the exact NUL-terminated path.
pub(super) fn sys_getcwd(buf: *mut u8, size: usize) -> SyscallResult {
    if buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if size > 0 {
        // Validate the base pointer (rejecting < MMAP_MIN_ADDR and kernel
        // addresses before ERANGE) without failing valid buffers whose `size`
        // exceeds the distance to `USER_SPACE_TOP`; `copy_to_user` validates
        // the actual `[buf, buf + count)` range.
        validate_user_ptr_mut(buf, 1)?;
    }
    let mut cwd = (crate::fs_context::callbacks()?.getcwd)()?;
    let count = cwd.len().checked_add(1).ok_or(SyscallError::ERANGE)?;
    if size < count {
        return Err(SyscallError::ERANGE);
    }
    cwd.try_reserve_exact(1).map_err(|_| SyscallError::ENOMEM)?;
    cwd.push('\0');
    copy_to_user(buf, cwd.as_bytes())?;
    Ok(count)
}

pub(super) fn sys_chdir(path: *const u8) -> SyscallResult {
    sys_change_directory(path, false)
}

pub(super) fn sys_chroot(path: *const u8) -> SyscallResult {
    sys_change_directory(path, true)
}

pub(super) fn sys_pivot_root(new_root: *const u8, put_old: *const u8) -> SyscallResult {
    if new_root.is_null() || put_old.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let new_bytes =
        crate::usercopy::copy_user_cstring(new_root).map_err(|_| SyscallError::EFAULT)?;
    let old_bytes =
        crate::usercopy::copy_user_cstring(put_old).map_err(|_| SyscallError::EFAULT)?;
    let new_name = core::str::from_utf8(&new_bytes).map_err(|_| SyscallError::EINVAL)?;
    let old_name = core::str::from_utf8(&old_bytes).map_err(|_| SyscallError::EINVAL)?;
    (crate::fs_context::callbacks()?.pivot_root)(new_name, old_name)?;
    Ok(0)
}

pub(super) fn sys_change_directory(path: *const u8, root: bool) -> SyscallResult {
    with_user_path_str(path, |path_str| {
        (crate::fs_context::callbacks()?.change_directory)(path_str, root)?;
        Ok(0)
    })
}

/// sys_mkdir - 创建目录
pub(super) fn sys_mkdir(path: *const u8, mode: u32) -> SyscallResult {
    with_user_path_str(path, |path_str| {
        // VFS Manager::create fires hook_file_mkdir ONCE with the
        // REVALIDATED parent inode under the create lock.
        let create_fn = get_vfs_create_callback().ok_or(SyscallError::ENOSYS)?;
        create_fn(path_str, mode & 0o7777, true)?;
        Ok(0)
    })
}

/// sys_rmdir - 删除空目录
pub(super) fn sys_rmdir(path: *const u8) -> SyscallResult {
    with_user_path_str(path, |path_str| {
        // POSIX dir-vs-file gate is enforced atomically
        // inside VFS unlink via `must_be_dir = Some(true)`.
        let unlink_fn = get_vfs_unlink_callback().ok_or(SyscallError::ENOSYS)?;
        unlink_fn(path_str, Some(true))?;
        Ok(0)
    })
}

/// sys_link - 创建硬链接
///
/// Hard link stub (not supported in current VFS).
///
/// # Arguments
///
/// * `oldpath` - 源文件路径
/// * `newpath` - 新链接路径
///
/// # Returns
///
/// sys_link - 创建硬链接 (N2.3: wired to VFS link + LSM hook_file_link)
pub(super) fn sys_link(oldpath: *const u8, newpath: *const u8) -> SyscallResult {
    sys_linkat(AT_FDCWD, oldpath, AT_FDCWD, newpath, 0)
}

/// sys_linkat(265) - create hard link relative to directory fds.
pub(super) fn sys_linkat(
    olddirfd: i32,
    oldpath: *const u8,
    newdirfd: i32,
    newpath: *const u8,
    flags: i32,
) -> SyscallResult {
    const AT_SYMLINK_FOLLOW: i32 = 0x400;
    const AT_EMPTY_PATH: i32 = 0x1000;
    if flags & !(AT_SYMLINK_FOLLOW | AT_EMPTY_PATH) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if oldpath.is_null() || newpath.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(oldpath, |old_str| {
        with_user_path_str(newpath, |new_str| {
            (ext.link_at)(
                olddirfd,
                old_str,
                newdirfd,
                new_str,
                flags & AT_SYMLINK_FOLLOW != 0,
                flags & AT_EMPTY_PATH != 0,
            )?;
            Ok(0)
        })
    })
}

/// sys_symlink - create symbolic link
///
/// # M0-6 SLICE 3 - DEFERRED per plan
///
/// Blocked on:
/// 1. ramfs lacks Symlink NodeKind (only File/Directory)
/// 2. /proc/self is contradictory (is_dir()==true but file_type==Symlink)
/// 3. readlink resolver broken (lookup_path_with_flags(..,false) returns ELOOP for final symlink)
///
/// The readlink-resolver fix + ramfs Symlink node land together as one coherent change.
pub(super) fn sys_symlink(target: *const u8, linkpath: *const u8) -> SyscallResult {
    // Create symbolic link
    if target.is_null() || linkpath.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let symlink_fn = get_vfs_symlink_callback().ok_or(SyscallError::ENOSYS)?;
    with_user_path_str(target, |target_str| {
        with_user_path_str(linkpath, |linkpath_str| {
            symlink_fn(linkpath_str, target_str)?;
            Ok(0)
        })
    })
}

/// sys_readlink - read value of symbolic link (delegates to stack-buffered `sys_readlinkat`)
pub(super) fn sys_readlink(path: *const u8, buf: *mut u8, bufsiz: usize) -> SyscallResult {
    sys_readlinkat(AT_FDCWD, path, buf, bufsiz)
}

/// sys_unlink - 删除文件
pub(super) fn sys_unlink(path: *const u8) -> SyscallResult {
    let unlink_fn = get_vfs_unlink_callback().ok_or(SyscallError::ENOSYS)?;
    with_user_path_str(path, |path_str| {
        unlink_fn(path_str, Some(false))?;
        Ok(0)
    })
}

// ===== M0-6 slice 2: rename(82) / renameat(264) / renameat2(316) =====

/// renameat2 flags (Linux).
pub(super) const RENAME_NOREPLACE: u32 = 1;
pub(super) const RENAME_EXCHANGE: u32 = 2;
pub(super) const RENAME_WHITEOUT: u32 = 4;

/// Copy both rename pathnames from user space (EFAULT on null/bad ptr).
///
/// M0 path-length note: `copy_user_cstring` caps at `MAX_CSTRING_LEN` (4096) and returns a
/// generic Err for "no NUL within 4096 bytes", which is indistinguishable from a bad
/// pointer, so a whole-path that exceeds PATH_MAX surfaces here as EFAULT (not
/// ENAMETOOLONG) — a documented divergence shared by EVERY path syscall (open/stat/unlink/
/// …). A per-COMPONENT name > 255 bytes still surfaces as ENAMETOOLONG via the fs mapper.
pub(super) fn copy_rename_paths(
    oldp: *const u8,
    newp: *const u8,
) -> Result<(Vec<u8>, Vec<u8>), SyscallError> {
    if oldp.is_null() || newp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let map_err = |e: crate::usercopy::CopyCstringError| match e {
        crate::usercopy::CopyCstringError::Fault => SyscallError::EFAULT,
        crate::usercopy::CopyCstringError::TooLong => SyscallError::ENAMETOOLONG,
        crate::usercopy::CopyCstringError::NoMem => SyscallError::ENOMEM,
    };
    let old_bytes = crate::usercopy::copy_user_cstring_checked(oldp).map_err(map_err)?;
    let new_bytes = crate::usercopy::copy_user_cstring_checked(newp).map_err(map_err)?;
    Ok((old_bytes, new_bytes))
}

/// Shared rename core: copy the pathnames then invoke the VFS rename callback. R172-X-F4:
/// the rename MAC decision lives ONLY at the VFS layer (Manager::rename, keyed on the
/// REVALIDATED parent inodes under RAMFS_RENAME_LOCK — the coherent inode-identity object,
/// consistent with the R172-15 bind). The former syscall-layer path-hash prehook
/// double-keyed the decision (incoherent vs the VFS ino key) and double-emitted the audit
/// record on denial; a denial now surfaces as the VFS error (EACCES).
pub(super) fn do_rename_str(old_str: &str, new_str: &str, noreplace: bool) -> SyscallResult {
    let rename_fn = get_vfs_rename_callback().ok_or(SyscallError::ENOSYS)?;
    rename_fn(old_str, new_str, noreplace)?;
    Ok(0)
}

/// sys_rename(82): relative paths use the process's owned cwd.
pub(super) fn sys_rename(oldp: *const u8, newp: *const u8) -> SyscallResult {
    if oldp.is_null() || newp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    with_user_path_str(oldp, |old_str| {
        with_user_path_str(newp, |new_str| do_rename_str(old_str, new_str, false))
    })
}

/// sys_renameat(264) - N2.3: full general dirfd resolution.
pub(super) fn sys_renameat(
    olddirfd: i32,
    oldp: *const u8,
    newdirfd: i32,
    newp: *const u8,
) -> SyscallResult {
    if oldp.is_null() || newp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(oldp, |old_str| {
        with_user_path_str(newp, |new_str| {
            (ext.rename_at)(olddirfd, old_str, newdirfd, new_str, 0)?;
            Ok(0)
        })
    })
}

/// sys_renameat2(316). RENAME_NOREPLACE + RENAME_EXCHANGE + RENAME_WHITEOUT + general dirfd;
/// EXCHANGE combined with NOREPLACE/WHITEOUT, or unknown bits => EINVAL.
pub(super) fn sys_renameat2(
    olddirfd: i32,
    oldp: *const u8,
    newdirfd: i32,
    newp: *const u8,
    flags: u32,
) -> SyscallResult {
    if flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE | RENAME_WHITEOUT) != 0 {
        return Err(SyscallError::EINVAL); // unknown flag bit
    }
    if (flags & RENAME_EXCHANGE) != 0 && (flags & (RENAME_NOREPLACE | RENAME_WHITEOUT)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if oldp.is_null() || newp.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if (flags & RENAME_WHITEOUT) != 0
        && !crate::process::current_has_root_cap(crate::process::CAP_MKNOD)
    {
        return Err(SyscallError::EPERM);
    }
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(oldp, |old_str| {
        with_user_path_str(newp, |new_str| {
            (ext.rename_at)(olddirfd, old_str, newdirfd, new_str, flags)?;
            Ok(0)
        })
    })
}

/// sys_access - 检查文件访问权限
///
/// mode: R_OK(4) | W_OK(2) | X_OK(1) | F_OK(0)
pub(super) fn sys_access(path: *const u8, mode: i32) -> SyscallResult {
    if mode & !7 != 0 {
        return Err(SyscallError::EINVAL);
    }
    with_user_path_str(path, |path_str| {
        (crate::fs_context::callbacks()?.access)(path_str, mode)?;
        Ok(0)
    })
}

/// sys_lstat - 获取符号链接状态
///
/// lstat now stats the LINK itself (no-follow), not its target.
/// Falls back to sys_stat only if the no-follow callback is unregistered (e.g.
/// pre-VFS-init), preserving prior behavior.
pub(super) fn sys_lstat(
    path: *const u8,
    statbuf: *mut VfsStat,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if path.is_null() || statbuf.is_null() {
        return Err(SyscallError::EFAULT);
    }

    with_user_path_str(path, |path_str| {
        if path_str.is_empty() {
            return Err(SyscallError::EINVAL);
        }
        sys_lstat_internal_ns(path_str, statbuf, fast_cache.map(|c| c.is_root_user_ns))
    })
}

/// Shared lstat core: no-follow stat with fall-back to follow-stat if the
/// no-follow callback is not registered.
pub(super) fn sys_lstat_internal(path_str: &str, statbuf: *mut VfsStat) -> SyscallResult {
    sys_lstat_internal_ns(path_str, statbuf, None)
}

pub(super) fn sys_lstat_internal_ns(
    path_str: &str,
    statbuf: *mut VfsStat,
    is_root_user_ns: Option<bool>,
) -> SyscallResult {
    match get_vfs_stat_nofollow_callback() {
        Some(cb) => {
            let stat = cb(path_str)?;
            // padding-safe copy (same as sys_stat_internal).
            copy_vfs_stat_to_user_fast(statbuf, &stat, is_root_user_ns)?;
            Ok(0)
        }
        // No-follow unavailable (pre-init): fall back to follow-stat.
        None => sys_stat_internal_ns(path_str, statbuf, is_root_user_ns),
    }
}

/// sys_fstatat - 相对路径stat
pub(super) fn sys_fstatat(
    dirfd: i32,
    path: *const u8,
    statbuf: *mut VfsStat,
    flags: i32,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    if path.is_null() || statbuf.is_null() {
        return Err(SyscallError::EFAULT);
    }

    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    const AT_NO_AUTOMOUNT: i32 = 0x800;
    const AT_EMPTY_PATH: i32 = 0x1000;
    if flags & !(AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH) != 0 {
        return Err(SyscallError::EINVAL);
    }

    let ext = get_vfs_extended_callbacks()?;
    let (stat, _) = with_user_path_str(path, |path_str| {
        if path_str.is_empty() && (flags & AT_EMPTY_PATH == 0) {
            return Err(SyscallError::ENOENT);
        }
        (ext.stat_at)(
            dirfd,
            path_str,
            flags & AT_SYMLINK_NOFOLLOW == 0,
            flags & AT_EMPTY_PATH != 0,
        )
    })?;
    copy_vfs_stat_to_user_fast(statbuf, &stat, fast_cache.map(|c| c.is_root_user_ns))?;
    Ok(0)
}

/// Serialize a `VfsStat` + `mnt_id` into Linux x86_64 256-byte `struct statx`.
pub(super) fn serialize_statx(stat: &VfsStat, mnt_id: u64) -> [u8; 256] {
    const STATX_BASIC_STATS: u32 = 0x07ff;
    const STATX_MNT_ID: u32 = 0x1000;
    let mut out = [0u8; 256];
    let mask = STATX_BASIC_STATS | STATX_MNT_ID;
    let dev_major = (((stat.dev >> 8) & 0xfff) | ((stat.dev >> 32) & !0xfff)) as u32;
    let dev_minor = ((stat.dev & 0xff) | ((stat.dev >> 12) & !0xff)) as u32;
    let rdev_major = (((stat.rdev >> 8) & 0xfff) | ((stat.rdev >> 32) & !0xfff)) as u32;
    let rdev_minor = ((stat.rdev & 0xff) | ((stat.rdev >> 12) & !0xff)) as u32;

    out[0..4].copy_from_slice(&mask.to_le_bytes());
    out[4..8].copy_from_slice(&(stat.blksize as u32).to_le_bytes());
    // stx_attributes @ 8..16 = 0
    out[16..20].copy_from_slice(&(stat.nlink as u32).to_le_bytes());
    out[20..24].copy_from_slice(&stat.uid.to_le_bytes());
    out[24..28].copy_from_slice(&stat.gid.to_le_bytes());
    out[28..30].copy_from_slice(&(stat.mode as u16).to_le_bytes());
    // pad @ 30..32 = 0
    out[32..40].copy_from_slice(&stat.ino.to_le_bytes());
    out[40..48].copy_from_slice(&(stat.size as u64).to_le_bytes());
    out[48..56].copy_from_slice(&(stat.blocks as u64).to_le_bytes());
    // stx_attributes_mask @ 56..64 = 0
    // stx_atime @ 64..80
    out[64..72].copy_from_slice(&stat.atime_sec.to_le_bytes());
    out[72..76].copy_from_slice(&(stat.atime_nsec as u32).to_le_bytes());
    // stx_btime @ 80..96 = 0
    // stx_ctime @ 96..112
    out[96..104].copy_from_slice(&stat.ctime_sec.to_le_bytes());
    out[104..108].copy_from_slice(&(stat.ctime_nsec as u32).to_le_bytes());
    // stx_mtime @ 112..128
    out[112..120].copy_from_slice(&stat.mtime_sec.to_le_bytes());
    out[120..124].copy_from_slice(&(stat.mtime_nsec as u32).to_le_bytes());
    // stx_rdev_major/minor @ 128..136
    out[128..132].copy_from_slice(&rdev_major.to_le_bytes());
    out[132..136].copy_from_slice(&rdev_minor.to_le_bytes());
    // stx_dev_major/minor @ 136..144
    out[136..140].copy_from_slice(&dev_major.to_le_bytes());
    out[140..144].copy_from_slice(&dev_minor.to_le_bytes());
    // stx_mnt_id @ 144..152
    out[144..152].copy_from_slice(&mnt_id.to_le_bytes());
    out
}

/// sys_statx(332) - extended file status (N2.3: full 256-byte Linux struct statx).
pub(super) fn sys_statx(
    dirfd: i32,
    pathname: *const u8,
    flags: i32,
    _mask: u32,
    statxbuf: *mut u8,
) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    const AT_NO_AUTOMOUNT: i32 = 0x800;
    const AT_EMPTY_PATH: i32 = 0x1000;
    const AT_STATX_SYNC_TYPE: i32 = 0x6000;
    const ALLOWED_FLAGS: i32 =
        AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH | AT_STATX_SYNC_TYPE;

    if pathname.is_null() || statxbuf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if flags & !ALLOWED_FLAGS != 0 {
        return Err(SyscallError::EINVAL);
    }
    let ext = get_vfs_extended_callbacks()?;
    let (stat, mnt_id) = with_user_path_str(pathname, |path_str| {
        if path_str.is_empty() && (flags & AT_EMPTY_PATH == 0) {
            return Err(SyscallError::ENOENT);
        }
        (ext.stat_at)(
            dirfd,
            path_str,
            flags & AT_SYMLINK_NOFOLLOW == 0,
            flags & AT_EMPTY_PATH != 0,
        )
    })?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (uid, gid) = crate::process::with_process_ref(pid, |process| {
        let ns = &process.lock().user_ns;
        if ns.is_root() {
            (
                if stat.uid == u32::MAX {
                    65534
                } else {
                    stat.uid
                },
                if stat.gid == u32::MAX {
                    65534
                } else {
                    stat.gid
                },
            )
        } else {
            (
                if stat.uid == u32::MAX {
                    65534
                } else {
                    ns.map_uid_to_ns(stat.uid).unwrap_or(65534)
                },
                if stat.gid == u32::MAX {
                    65534
                } else {
                    ns.map_gid_to_ns(stat.gid).unwrap_or(65534)
                },
            )
        }
    })
    .ok_or(SyscallError::ESRCH)?;
    let mapped_stat = VfsStat { uid, gid, ..stat };
    let wire = serialize_statx(&mapped_stat, mnt_id);
    crate::usercopy::copy_to_user_safe(statxbuf, &wire).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// sys_openat - N2.3: full general dirfd open.
pub(super) fn sys_openat(
    dirfd: i32,
    path: *const u8,
    flags: i32,
    mode: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let tramp_args = [
        dirfd as i64 as u64,
        path as usize as u64,
        flags as i64 as u64,
        mode as u64,
        0,
        0,
    ];
    let tramp_active = bpf_trampoline_site_active(BpfTrampolineSite::SysOpenat);
    if tramp_active {
        bpf_trampoline_fentry(BpfTrampolineSite::SysOpenat, &tramp_args);
    }
    let res = sys_openat_inner(dirfd, path, flags, mode, entry_proc);
    if tramp_active || bpf_trampoline_site_active(BpfTrampolineSite::SysOpenat) {
        let retval = match res {
            Ok(n) => n as u64,
            Err(e) => (e as i64) as u64,
        };
        bpf_trampoline_fexit(BpfTrampolineSite::SysOpenat, &tramp_args, retval);
    }
    res
}

fn sys_openat_inner(
    dirfd: i32,
    path: *const u8,
    flags: i32,
    mode: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    use crate::usercopy::{copy_user_cstring, copy_user_cstring_into};

    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let mut path_stack = [0u8; 256];
    let heap_path: Option<alloc::string::String>;
    let path_str: &str =
        match copy_user_cstring_into(path, &mut path_stack).map_err(|_| SyscallError::EFAULT)? {
            Some(len) => {
                if len == 0 {
                    return Err(SyscallError::ENOENT);
                }
                core::str::from_utf8(&path_stack[..len]).map_err(|_| SyscallError::EINVAL)?
            }
            None => {
                let path_bytes = copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
                if path_bytes.is_empty() {
                    return Err(SyscallError::ENOENT);
                }
                heap_path = Some(try_str_to_string(
                    core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?,
                )?);
                heap_path.as_deref().unwrap_or("")
            }
        };

    if dirfd == AT_FDCWD || path_str.starts_with('/') {
        return sys_open_internal(path_str, flags, mode, entry_proc);
    }

    let process = match entry_proc {
        Some(arc) => arc.clone(),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            get_process(pid).ok_or(SyscallError::ESRCH)?
        }
    };
    let open_flags = flags as u32;
    let ext = get_vfs_extended_callbacks()?;
    let (credentials, fd_reservation) = {
        let mut proc = process.lock();
        let credentials = proc.shared_credentials();
        let fd_reservation = FdPublicationReservation::try_new_with_guard(
            process.clone(),
            &mut proc,
            open_flags & 0x80000 != 0,
        )?;
        (credentials, fd_reservation)
    };
    let credential_authorization = credentials.begin_authorization();
    let cred_gen_before = credentials.generation();
    let prepared = (ext.open_at)(
        dirfd,
        &path_str,
        open_flags,
        mode,
        0,
        &credential_authorization,
    )?;
    publish_prepared_open(
        &process,
        open_flags,
        prepared,
        fd_reservation,
        credential_authorization,
        cred_gen_before,
    )
}

const OPENAT2_O_CREAT: u64 = 0o100;
const OPENAT2_O_DIRECTORY: u64 = 0o200000;
const OPENAT2_O_NOFOLLOW: u64 = 0o400000;
const OPENAT2_O_CLOEXEC: u64 = 0o2000000;
const OPENAT2_O_PATH: u64 = 0o10000000;
const OPENAT2_O_TMPFILE_BIT: u64 = 0o20000000;
const OPENAT2_O_TMPFILE: u64 = OPENAT2_O_TMPFILE_BIT | OPENAT2_O_DIRECTORY;
const OPENAT2_O_TMPFILE_MASK: u64 = OPENAT2_O_TMPFILE_BIT | OPENAT2_O_DIRECTORY | OPENAT2_O_CREAT;
const OPENAT2_VALID_FLAGS: u64 = 0o3
    | OPENAT2_O_CREAT
    | 0o200 // O_EXCL
    | 0o400 // O_NOCTTY
    | 0o1000 // O_TRUNC
    | 0o2000 // O_APPEND
    | 0o4000 // O_NONBLOCK
    | 0o10000 // O_DSYNC
    | 0o20000 // FASYNC
    | 0o40000 // O_DIRECT
    | 0o100000 // O_LARGEFILE
    | OPENAT2_O_DIRECTORY
    | OPENAT2_O_NOFOLLOW
    | 0o1000000 // O_NOATIME
    | OPENAT2_O_CLOEXEC
    | 0o4000000 // __O_SYNC
    | OPENAT2_O_PATH
    | OPENAT2_O_TMPFILE_BIT;
const OPENAT2_O_PATH_FLAGS: u64 =
    OPENAT2_O_PATH | OPENAT2_O_DIRECTORY | OPENAT2_O_NOFOLLOW | OPENAT2_O_CLOEXEC;
const OPENAT2_RESOLVE_BENEATH: u64 = 0x08;
const OPENAT2_RESOLVE_IN_ROOT: u64 = 0x10;
const OPENAT2_KNOWN_RESOLVE: u64 = 0x3F;

fn validate_open_how(how: &OpenHow) -> Result<(), SyscallError> {
    if how.flags & !OPENAT2_VALID_FLAGS != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (how.flags & 0o3) == 0o3 {
        return Err(SyscallError::EINVAL);
    }
    if (how.flags & OPENAT2_O_PATH) != 0 && (how.flags & !OPENAT2_O_PATH_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let has_tmpfile_bit = (how.flags & OPENAT2_O_TMPFILE_BIT) != 0;
    if has_tmpfile_bit {
        let acc = how.flags & 0o3;
        if (how.flags & OPENAT2_O_TMPFILE_MASK) != OPENAT2_O_TMPFILE || (acc != 0o1 && acc != 0o2) {
            return Err(SyscallError::EINVAL);
        }
    }
    if (how.flags & OPENAT2_O_CREAT) != 0 || has_tmpfile_bit {
        if (how.mode & !0o7777) != 0 {
            return Err(SyscallError::EINVAL);
        }
    } else if how.mode != 0 {
        return Err(SyscallError::EINVAL);
    }
    if how.resolve & !OPENAT2_KNOWN_RESOLVE != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (how.resolve & OPENAT2_RESOLVE_BENEATH) != 0 && (how.resolve & OPENAT2_RESOLVE_IN_ROOT) != 0
    {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// sys_openat2 - N2.3: full general dirfd + RESOLVE_BENEATH / RESOLVE_IN_ROOT support.
pub(super) fn sys_openat2(
    dirfd: i32,
    path: *const u8,
    how: *const OpenHow,
    size: usize,
) -> SyscallResult {
    use crate::usercopy::{copy_from_user, copy_from_user_safe, copy_user_cstring, UserPtr};

    if path.is_null() || how.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let how_base_size = core::mem::size_of::<OpenHow>();
    if size < how_base_size {
        return Err(SyscallError::EINVAL);
    }
    if size > mm::PAGE_SIZE {
        return Err(SyscallError::E2BIG);
    }
    let mut how_local = OpenHow::default();
    let how_ptr = UserPtr::<OpenHow>::new(how as *mut OpenHow).map_err(|_| SyscallError::EFAULT)?;
    copy_from_user(&mut how_local, how_ptr).map_err(|_| SyscallError::EFAULT)?;

    // Linux `copy_struct_from_user`: trailing bytes beyond `sizeof(open_how)`
    // must be zero or fail with E2BIG.
    if size > how_base_size {
        let base_addr = how as usize;
        let mut offset = how_base_size;
        let mut chunk = [0u8; 64];
        while offset < size {
            let take = (size - offset).min(chunk.len());
            let src_addr = base_addr.checked_add(offset).ok_or(SyscallError::EFAULT)?;
            copy_from_user_safe(&mut chunk[..take], src_addr as *const u8)
                .map_err(|()| SyscallError::EFAULT)?;
            if chunk[..take].iter().any(|&b| b != 0) {
                return Err(SyscallError::E2BIG);
            }
            offset += take;
        }
    }

    validate_open_how(&how_local)?;

    let mut path_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let heap_path: Option<alloc::string::String>;
    let path_str: &str = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut path_stack)
        .map_err(|_| SyscallError::EFAULT)?
    {
        Some(slice) => {
            if slice.is_empty() {
                return Err(SyscallError::ENOENT);
            }
            core::str::from_utf8(slice).map_err(|_| SyscallError::EINVAL)?
        }
        None => {
            let path_bytes = copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
            if path_bytes.is_empty() {
                return Err(SyscallError::ENOENT);
            }
            heap_path = Some(try_str_to_string(
                core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?,
            )?);
            heap_path.as_deref().unwrap_or("")
        }
    };

    let open_flags = how_local.flags as u32;
    let mode = how_local.mode as u32;
    let resolve = how_local.resolve;
    if resolve == 0 && (dirfd == AT_FDCWD || path_str.starts_with('/')) {
        return sys_open_internal(path_str, open_flags as i32, mode, None);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    let credentials = process.lock().shared_credentials();
    let credential_authorization = credentials.begin_authorization();
    let cred_gen_before = credentials.generation();
    let ext = get_vfs_extended_callbacks()?;
    let fd_reservation =
        FdPublicationReservation::try_new(process.clone(), open_flags & 0x80000 != 0)?;
    let prepared = (ext.open_at)(
        dirfd,
        &path_str,
        open_flags,
        mode,
        resolve,
        &credential_authorization,
    )?;
    publish_prepared_open(
        &process,
        open_flags,
        prepared,
        fd_reservation,
        credential_authorization,
        cred_gen_before,
    )
}

// ============================================================================
// 文件描述符操作系统调用
// ============================================================================

/// sys_dup - 复制文件描述符
pub(super) fn sys_dup(oldfd: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    if oldfd < 0 {
        return Err(SyscallError::EBADF);
    }

    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let mut dup_in_proc = |proc_arc: &ProcessArc| -> SyscallResult {
        let mut proc = proc_arc.lock();
        let newfd = proc.dup_fd_from_with_cloexec(oldfd, 0, false, &mut rejected_fd)?;
        Ok(newfd as usize)
    };
    let res = if let Some(proc_arc) = entry_proc {
        dup_in_proc(proc_arc)
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, dup_in_proc).ok_or(SyscallError::ESRCH)?
    };
    drop(rejected_fd);
    res
}

/// sys_dup2 - 复制文件描述符到指定位置
pub(super) fn sys_dup2(oldfd: i32, newfd: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    if oldfd < 0 || newfd < 0 {
        return Err(SyscallError::EBADF);
    }

    // Reject newfd >= MAX_FD to prevent unbounded fd_table growth.
    if newfd >= crate::process::MAX_FD {
        return Err(SyscallError::EBADF);
    }

    if oldfd == newfd {
        let check_same = |proc_arc: &ProcessArc| -> SyscallResult {
            let proc = proc_arc.lock();
            proc.get_fd(oldfd).ok_or(SyscallError::EBADF)?;
            Ok(newfd as usize)
        };
        return if let Some(proc_arc) = entry_proc {
            check_same(proc_arc)
        } else {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, check_same).ok_or(SyscallError::ESRCH)?
        };
    }

    // Extract old or rejected fd under lock, drop strictly OUTSIDE
    // both PCB lock and `PROCESS_TABLE.read()` to prevent lock inversion.
    let epoll_active = crate::epoll::has_active_instances();
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let mut dup2_in_proc = |proc_arc: &ProcessArc| {
        let mut proc = proc_arc.lock();
        let displaced = proc.dup_fd_replace_with_cloexec(oldfd, newfd, false, &mut rejected_fd)?;
        let tgid = proc.tgid;
        let detach = if epoll_active {
            displaced.as_ref().and_then(|d| {
                let arm = d.poll_arm();
                let wk = arm.wait_key()?;
                let write_end = arm.is_write_end();
                (!proc.has_fd_with_wait_key(wk, write_end)).then_some((tgid, wk, write_end))
            })
        } else {
            None
        };
        Ok((displaced, detach, tgid))
    };
    let outcome: Result<_, SyscallError> = if let Some(proc_arc) = entry_proc {
        dup2_in_proc(proc_arc)
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, dup2_in_proc).ok_or(SyscallError::ESRCH)?
    };
    drop(rejected_fd);
    let (old_fd_entry, detach_info, owner_tgid) = outcome?;
    if let Some((tgid, wk, write_end)) = detach_info {
        crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
    }
    if let Some(ref displaced) = old_fd_entry {
        release_posix_locks_for_closed_fd(owner_tgid, displaced);
    }
    drop(old_fd_entry);

    Ok(newfd as usize)
}

/// sys_dup3 - 复制文件描述符(带flags)
///
/// flags: O_CLOEXEC(0x80000)
pub(super) fn sys_dup3(
    oldfd: i32,
    newfd: i32,
    flags: i32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if oldfd < 0 || newfd < 0 {
        return Err(SyscallError::EBADF);
    }

    if oldfd == newfd {
        return Err(SyscallError::EINVAL);
    }

    // Reject newfd >= MAX_FD (same gate as sys_dup2 above).
    if newfd >= crate::process::MAX_FD {
        return Err(SyscallError::EBADF);
    }

    // 仅接受O_CLOEXEC标志
    const O_CLOEXEC: i32 = 0x80000;
    if flags & !O_CLOEXEC != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Extract old or rejected fd under lock, drop strictly OUTSIDE
    // both PCB lock and `PROCESS_TABLE.read()` to prevent lock inversion.
    let epoll_active = crate::epoll::has_active_instances();
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let mut dup3_in_proc = |proc_arc: &ProcessArc| {
        let mut proc = proc_arc.lock();
        let removed = proc.dup_fd_replace_with_cloexec(
            oldfd,
            newfd,
            flags & O_CLOEXEC != 0,
            &mut rejected_fd,
        )?;

        let tgid = proc.tgid;
        let detach = if epoll_active {
            removed.as_ref().and_then(|d| {
                let arm = d.poll_arm();
                let wk = arm.wait_key()?;
                let write_end = arm.is_write_end();
                (!proc.has_fd_with_wait_key(wk, write_end)).then_some((tgid, wk, write_end))
            })
        } else {
            None
        };
        Ok((removed, detach, tgid))
    };
    let outcome: Result<_, SyscallError> = if let Some(proc_arc) = entry_proc {
        dup3_in_proc(proc_arc)
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, dup3_in_proc).ok_or(SyscallError::ESRCH)?
    };
    drop(rejected_fd);
    let (old_fd_entry, detach_info, owner_tgid) = outcome?;
    if let Some((tgid, wk, write_end)) = detach_info {
        crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
    }
    if let Some(ref displaced) = old_fd_entry {
        release_posix_locks_for_closed_fd(owner_tgid, displaced);
    }
    drop(old_fd_entry);

    Ok(newfd as usize)
}

/// sys_ftruncate - 截断文件
pub(super) fn sys_ftruncate(fd: i32, length: i64) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if length < 0 {
        return Err(SyscallError::EINVAL);
    }
    if let Some(res) = super::uring_security::try_secretmem_ftruncate(fd, length as u64) {
        res?;
        return Ok(0);
    }

    // 通过回调执行截断（无锁原子读取）
    let truncate_fn = get_vfs_truncate_callback().ok_or(SyscallError::ENOSYS)?;
    truncate_fn(fd, length as u64)?;
    Ok(0)
}

/// BSD `flock(2)` (syscall 73) — advisory open-file-description locking.
/// Non-blocking Tier-1 `flock(73)` probe (never sleeps; returns `None` when contended or slow).
#[inline(never)]
pub(super) fn sys_try_flock_nonblock_fast(fd: i32, operation: i32) -> Option<SyscallResult> {
    let cb = get_vfs_modern_mount_callbacks().ok()?;
    (cb.try_flock_nonblock)(fd, operation).map(|r| r.map(|()| 0))
}

#[inline(never)]
pub(super) fn sys_flock(fd: i32, operation: i32) -> SyscallResult {
    let flock_fn = get_vfs_flock_callback().ok_or(SyscallError::ENOSYS)?;
    flock_fn(fd, operation)?;
    Ok(0)
}

/// Linux `fallocate(2)` (syscall 285) — file space preallocation / hole punching / zero range.
#[inline(never)]
pub(super) fn sys_fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if offset < 0 || len <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let fallocate_fn = get_vfs_fallocate_callback().ok_or(SyscallError::ENOSYS)?;
    fallocate_fn(fd, mode, offset as u64, len as u64)?;
    Ok(0)
}

/// Linux `close_range(2)` flags (`uapi/linux/close_range.h`).
const CLOSE_RANGE_UNSHARE: u32 = 1 << 1;
const CLOSE_RANGE_CLOEXEC: u32 = 1 << 2;

#[inline]
pub(super) fn validate_close_range_args(
    first: u32,
    last: u32,
    flags: u32,
) -> Result<Option<(i32, i32)>, SyscallError> {
    if (flags & !(CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC)) != 0 || first > last {
        return Err(SyscallError::EINVAL);
    }
    if first > i32::MAX as u32 {
        return Ok(None);
    }
    Ok(Some((first as i32, last.min(i32::MAX as u32) as i32)))
}

/// Linux `close_range(2)` (syscall 436) — bulk close / CLOEXEC / unshare over `[first, last]`.
pub(super) fn sys_close_range(first: u32, last: u32, flags: u32) -> SyscallResult {
    let range = validate_close_range_args(first, last, flags)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let cloexec_only = (flags & CLOSE_RANGE_CLOEXEC) != 0;

    // Linux performs CLOSE_RANGE_UNSHARE whenever first <= last and flags
    // are valid, even if first > i32::MAX (which simply excludes no valid FDs).
    if (flags & CLOSE_RANGE_UNSHARE) != 0 {
        let exclude = (!cloexec_only).then_some(range).flatten();
        let unshare_res = {
            let mut proc = proc_arc.lock();
            proc.unshare_files_excluding(exclude)
        };
        let old_files = match unshare_res {
            Ok(old) => old,
            Err((err, rollback_fds, extra_drop)) => {
                // Drop any partially cloned descriptors strictly
                // outside Process.lock() to preserve R154-3 / R155-3 lock order.
                drop(extra_drop);
                drop(rollback_fds);
                return Err(err);
            }
        };
        if let Some(old_arc) = old_files {
            drop(old_arc);
            if !cloexec_only {
                // FDs in `range` were already excluded from the unshared table.
                return Ok(0);
            }
        }
    }

    let Some((lo, hi)) = range else {
        return Ok(0);
    };

    if cloexec_only {
        let mut proc = proc_arc.lock();
        proc.set_fd_cloexec_range(lo, hi)?;
        return Ok(0);
    }

    // Advance `cursor` monotonically past the highest FD
    // examined in each batch so concurrent `CLONE_FILES` opens cannot trap
    // `close_range` in an infinite loop, re-check `epoll::has_active_instances`
    // per batch, and yield/check fatal abort between batches.
    let mut cursor = lo;
    loop {
        let epoll_active = crate::epoll::has_active_instances();
        let mut batch: [Option<(
            crate::process::FileDescriptor,
            Option<(crate::wait_key::WaitKey, bool)>,
        )>; 32] = [const { None }; 32];
        let (count, highest_fd, tgid) = {
            let mut proc = proc_arc.lock();
            let tgid = proc.tgid;
            let (count, highest_fd) =
                proc.take_fds_in_range_batch(cursor, hi, &mut batch, epoll_active);
            (count, highest_fd, tgid)
        };
        for slot in batch.iter_mut().take(count) {
            if let Some((desc, detach)) = slot.take() {
                if let Some((wk, write_end)) = detach {
                    crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
                }
                release_posix_locks_for_closed_fd(tgid, &desc);
                drop(desc);
            }
        }
        let Some(last_seen) = highest_fd else {
            break;
        };
        if last_seen >= hi {
            break;
        }
        let Some(next_cursor) = last_seen.checked_add(1) else {
            break;
        };
        cursor = next_cursor;
        if crate::process::wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        crate::reschedule_if_needed();
    }
    Ok(0)
}

/// Linux `splice(2)` / `tee(2)` / `vmsplice(2)` flags (`uapi/linux/fcntl.h`).
const SPLICE_F_NONBLOCK: u32 = 0x02;
const SPLICE_F_ALL: u32 = 0x0F;
const MAX_KERNEL_TRANSFER: usize = 0x7fff_f000;
const O_APPEND_FLAG: u32 = 0o2000;
const O_PATH_FLAG: u32 = 0o10000000;
const S_IFMT_MASK: u32 = 0o170000;
const S_IFREG_MODE: u32 = 0o100000;
const S_IFDIR_MODE: u32 = 0o040000;

#[inline]
pub(super) fn ranges_overlap(off1: u64, off2: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let end1 = off1.saturating_add(len);
    let end2 = off2.saturating_add(len);
    off1 < end2 && off2 < end1
}

#[inline]
pub(super) fn validate_splice_flags(flags: u32) -> Result<bool, SyscallError> {
    if (flags & !SPLICE_F_ALL) != 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok((flags & SPLICE_F_NONBLOCK) != 0)
}

fn read_user_opt_offset(ptr: *mut i64) -> Result<Option<u64>, SyscallError> {
    if ptr.is_null() {
        return Ok(None);
    }
    validate_user_ptr_mut(ptr as *mut u8, 8)?;
    let mut raw = [0u8; 8];
    crate::usercopy::copy_from_user_safe(&mut raw, ptr as *const u8)
        .map_err(|_| SyscallError::EFAULT)?;
    let val = i64::from_ne_bytes(raw);
    if val < 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(Some(val as u64))
}

fn write_user_offset(ptr: *mut i64, off: u64) -> Result<(), SyscallError> {
    if off > i64::MAX as u64 {
        return Err(SyscallError::EOVERFLOW);
    }
    let bytes = (off as i64).to_ne_bytes();
    crate::usercopy::copy_to_user_safe(ptr as *mut u8, &bytes).map_err(|_| SyscallError::EFAULT)
}

/// Clone two file descriptors atomically under one `Process` lock while
/// guaranteeing that NO `FileDescriptor` is ever dropped while holding
/// `PROCESS_TABLE.read()` or `Process.lock()`.
fn clone_fd_pair(
    fd_in: i32,
    fd_out: i32,
) -> Result<
    (
        crate::process::FileDescriptor,
        crate::process::FileDescriptor,
    ),
    SyscallError,
> {
    if fd_in < 0 || fd_out < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    // Declared OUTSIDE `with_process_ref` so if `fd_out` fails, `in_slot` drops
    // strictly after releasing both `Process.lock()` and `PROCESS_TABLE.read()`.
    let mut in_slot: Option<crate::process::FileDescriptor> = None;
    let out_res = crate::process::with_process_ref(pid, |proc_arc| {
        let proc = proc_arc.lock();
        let in_desc = proc
            .get_fd(fd_in)
            .ok_or(SyscallError::EBADF)?
            .try_clone_box()
            .map_err(|_| SyscallError::ENOMEM)?;
        in_slot = Some(in_desc);
        let out_desc = proc
            .get_fd(fd_out)
            .ok_or(SyscallError::EBADF)?
            .try_clone_box()
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(out_desc)
    })
    .ok_or(SyscallError::ESRCH)?;
    let out_desc = match out_res {
        Ok(d) => d,
        Err(e) => {
            drop(in_slot);
            return Err(e);
        }
    };
    let in_desc = in_slot.expect("populated on Ok path");
    Ok((in_desc, out_desc))
}

#[inline]
fn check_fd_access(
    status_flags: u32,
    want_read: bool,
    want_write: bool,
) -> Result<(), SyscallError> {
    // O_PATH descriptors are never valid for I/O transfers (EBADF).
    if (status_flags & O_PATH_FLAG) != 0 {
        return Err(SyscallError::EBADF);
    }
    let acc = status_flags & 0o3;
    if want_read && acc == 1 {
        return Err(SyscallError::EBADF);
    }
    if want_write && acc == 0 {
        return Err(SyscallError::EBADF);
    }
    Ok(())
}

#[inline]
fn deliver_sigpipe_if_epipe(err: SyscallError) {
    if matches!(err, SyscallError::EPIPE) {
        if let Some(pid) = current_pid() {
            let _ = crate::signal::send_signal_kernel_thread(pid, crate::signal::Signal::SIGPIPE);
        }
    }
}

/// Pinned I/O target resolved ONCE from a cloned `FileDescriptor` so transfer
/// loops never re-lookup raw integer FD numbers (eliminating P1-1 FD TOCTOU).
enum PinnedIoTarget {
    Console(crate::process::ConsoleFile),
    Socket(ResolvedSocketFd),
    Direct(crate::poll::OwnedDirectRw),
}

impl PinnedIoTarget {
    fn from_desc(
        desc: &crate::process::FileDescriptor,
        need_unix_cred: bool,
    ) -> Result<Self, SyscallError> {
        if let Some(&console) = desc.as_any().downcast_ref::<crate::process::ConsoleFile>() {
            return Ok(Self::Console(console));
        }
        if let Some(sock) = resolve_pinned_socket_from_desc(desc, need_unix_cred)? {
            return Ok(Self::Socket(sock));
        }
        if let Some(direct) = desc.direct_rw_arm() {
            return Ok(Self::Direct(direct));
        }
        Err(SyscallError::EINVAL)
    }

    fn write_slice(&self, data: &[u8], nonblock_override: bool) -> Result<usize, SyscallError> {
        match self {
            Self::Console(console) => {
                if console.readable {
                    return Err(SyscallError::EBADF);
                }
                let mut session = console_write_session_opt_nonblock(nonblock_override);
                write_console_lossy(&mut session, data);
                session
                    .finish_checked()
                    .map_err(console_stop_to_syscall_err)
            }
            Self::Socket(sock) => sock.send_kernel_slice(data, nonblock_override),
            Self::Direct(direct) => direct.write(data).inspect_err(|&e| {
                deliver_sigpipe_if_epipe(e);
            }),
        }
    }

    fn write_slice_deferred_with_rlimit(
        &self,
        data: &[u8],
        nonblock_override: bool,
        rlimit_fsize: u64,
        sigxfsz_pid: Option<crate::process::ProcessId>,
    ) -> SyscallResult {
        match self {
            Self::Console(_) | Self::Socket(_) => self.write_slice(data, nonblock_override),
            Self::Direct(direct) => direct
                .write_flags_with_rlimit(data, 0, rlimit_fsize, sigxfsz_pid)
                .inspect_err(|&e| {
                    deliver_sigpipe_if_epipe(e);
                }),
        }
    }

    fn sync_barrier(&self) -> Result<(), SyscallError> {
        match self {
            Self::Direct(direct) => direct.sync_barrier(0),
            Self::Console(_) | Self::Socket(_) => Ok(()),
        }
    }
}

/// Seek a pinned descriptor relative to its current offset (`SEEK_CUR`),
/// never re-looking up the raw integer FD.
fn seek_pinned_cur(desc: &crate::process::FileDescriptor, delta: i64) -> Result<u64, SyscallError> {
    if let Some(res) = desc.try_seek_fast(delta, 1) {
        return res;
    }
    let lseek_fn = get_vfs_lseek_callback().ok_or(SyscallError::EINVAL)?;
    lseek_fn(desc.as_any(), delta, 1)
}

/// Linux `sendfile(2)` (syscall 40) — in-kernel zero-heap copy from regular file to fd/socket/pipe.
pub(super) fn sys_sendfile(
    out_fd: i32,
    in_fd: i32,
    offset_ptr: *mut i64,
    count: usize,
) -> SyscallResult {
    let user_off = read_user_opt_offset(offset_ptr)?;
    let (in_desc, out_desc) = clone_fd_pair(in_fd, out_fd)?;
    sys_sendfile_resolved(&in_desc, &out_desc, user_off, count, |off| {
        write_user_offset(offset_ptr, off)
    })
}

fn sys_sendfile_resolved(
    in_desc: &crate::process::FileDescriptor,
    out_desc: &crate::process::FileDescriptor,
    mut user_off: Option<u64>,
    count: usize,
    mut write_off: impl FnMut(u64) -> Result<(), SyscallError>,
) -> SyscallResult {
    let in_flags = in_desc.status_flags()?;
    let out_flags = out_desc.status_flags()?;
    check_fd_access(in_flags, true, false)?;
    check_fd_access(out_flags, false, true)?;
    if (out_flags & O_APPEND_FLAG) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if in_desc.pipe_id().is_some() {
        return Err(SyscallError::EINVAL);
    }
    // Preserve genuine LSM EACCES / permission errors from stat().
    let in_stat = in_desc.stat()?;
    if (in_stat.mode & S_IFMT_MASK) != S_IFREG_MODE {
        return Err(SyscallError::EINVAL);
    }

    let in_direct = in_desc.direct_rw_arm().ok_or(SyscallError::EINVAL)?;
    let out_is_pipe = out_desc.pipe_id().is_some();
    let out_target = if out_is_pipe {
        None
    } else {
        Some(PinnedIoTarget::from_desc(out_desc, true)?)
    };

    let out_is_console = matches!(out_target.as_ref(), Some(PinnedIoTarget::Console(_)))
        || (out_desc.pty_endpoint().is_none()
            && (matches!(out_desc.poll_arm(), crate::poll::PollArm::Console { .. })
                || out_desc.stat().is_ok_and(|st| {
                    (st.mode & S_IFMT_MASK) == 0o020000
                        && (st.rdev == ((5 << 8) | 0) || st.rdev == ((5 << 8) | 1))
                })));

    let out_is_buffered_file = matches!(
        out_target.as_ref(),
        Some(PinnedIoTarget::Direct(d)) if d.is_buffered_file() && d.is_regular_file()
    );

    let mut remaining = count.min(MAX_KERNEL_TRANSFER);
    if remaining == 0 {
        return Ok(0);
    }
    if let Some(PinnedIoTarget::Direct(ref d)) = out_target {
        let rlim = crate::process::current_rlimit_fsize();
        if d.enforces_rlimit_fsize() && rlim != crate::process::RLIM_INFINITY {
            d.preflight_write(None, remaining, 0)?;
            let out_off = match d.current_write_offset(0) {
                Some(off) => off,
                None => seek_pinned_cur(out_desc, 0)?,
            };
            remaining = crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                out_off,
                remaining,
                d.direct_io_align(),
                current_pid(),
            )?;
        }
    }

    let mut buf = [0u8; 4096];
    let mut total: usize = 0;
    let mut since_yield: usize = 0;
    while remaining > 0 {
        if out_is_console && crate::tty::has_tostop() {
            if let Err(e) = crate::pty::check_console_write_job_control() {
                if total > 0 {
                    break;
                }
                return Err(e);
            }
        }
        if let Some(pid) = current_pid() {
            if crate::process::wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid)
            {
                if total > 0 {
                    break;
                }
                return Err(SyscallError::EINTR);
            }
        }
        let chunk = remaining.min(buf.len());
        let read_res = match user_off {
            Some(off) => in_direct.pread(off, &mut buf[..chunk]),
            None => in_direct.read_with_commit(&mut buf[..chunk], &mut |_| Ok(())),
        };
        let n = match read_res {
            Ok(0) => break,
            Ok(n) => n.min(chunk),
            Err(e) => {
                if total > 0 {
                    break;
                }
                return Err(e);
            }
        };

        let mut written_chunk = 0usize;
        let mut write_err: Option<SyscallError> = None;
        while written_chunk < n {
            let slice = &buf[written_chunk..n];
            let w_nonblock = total > 0 || written_chunk > 0;
            let w_res = if out_is_pipe {
                out_desc
                    .pipe_write_partial_opt_nonblock(slice, w_nonblock)
                    .inspect_err(|&e| deliver_sigpipe_if_epipe(e))
            } else {
                out_target
                    .as_ref()
                    .expect("non-pipe out_target")
                    .write_slice_deferred_with_rlimit(
                        slice,
                        w_nonblock,
                        crate::process::current_rlimit_fsize(),
                        if total == 0 && written_chunk == 0 {
                            current_pid()
                        } else {
                            None
                        },
                    )
            };
            match w_res {
                Ok(0) => {
                    write_err = Some(SyscallError::EIO);
                    break;
                }
                Ok(w) => {
                    written_chunk += w.min(n - written_chunk);
                }
                Err(e) => {
                    write_err = Some(e);
                    break;
                }
            }
        }
        if written_chunk < n && user_off.is_none() {
            let rewind = -((n - written_chunk) as i64);
            let _ = seek_pinned_cur(in_desc, rewind);
        }
        total += written_chunk;
        remaining -= written_chunk;
        if let Some(ref mut off) = user_off {
            *off = off.saturating_add(written_chunk as u64);
        }
        if let Some(e) = write_err {
            if total > 0 {
                break;
            }
            return Err(e);
        }
        since_yield += written_chunk;
        if since_yield >= 65536 {
            since_yield = 0;
            if out_is_buffered_file {
                crate::bdi_flush::balance_dirty_pages();
            }
            crate::scheduler_hook::cond_resched();
        }
    }

    let mut off_err: Option<SyscallError> = None;
    if let Some(off) = user_off {
        if let Err(e) = write_off(off) {
            off_err = Some(e);
        }
    }
    if total > 0 {
        if out_is_buffered_file {
            crate::bdi_flush::balance_dirty_pages();
        }
        if let Some(ref target) = out_target {
            target.sync_barrier()?;
        }
    }
    if let Some(e) = off_err {
        return Err(e);
    }
    Ok(total)
}

/// Linux `copy_file_range(2)` (syscall 326) — in-kernel file-to-file copy.
pub(super) fn sys_copy_file_range(
    fd_in: i32,
    off_in_ptr: *mut i64,
    fd_out: i32,
    off_out_ptr: *mut i64,
    len: usize,
    flags: u32,
) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    let user_off_in = read_user_opt_offset(off_in_ptr)?;
    let user_off_out = read_user_opt_offset(off_out_ptr)?;
    let (in_desc, out_desc) = clone_fd_pair(fd_in, fd_out)?;
    sys_copy_file_range_resolved(
        &in_desc,
        &out_desc,
        user_off_in,
        user_off_out,
        len,
        |off| write_user_offset(off_in_ptr, off),
        |off| write_user_offset(off_out_ptr, off),
    )
}

fn sys_copy_file_range_resolved(
    in_desc: &crate::process::FileDescriptor,
    out_desc: &crate::process::FileDescriptor,
    mut user_off_in: Option<u64>,
    mut user_off_out: Option<u64>,
    len: usize,
    mut write_off_in: impl FnMut(u64) -> Result<(), SyscallError>,
    mut write_off_out: impl FnMut(u64) -> Result<(), SyscallError>,
) -> SyscallResult {
    let in_flags = in_desc.status_flags()?;
    let out_flags = out_desc.status_flags()?;
    check_fd_access(in_flags, true, false)?;
    check_fd_access(out_flags, false, true)?;
    if (out_flags & O_APPEND_FLAG) != 0 {
        return Err(SyscallError::EBADF);
    }
    if in_desc.pipe_id().is_some() || out_desc.pipe_id().is_some() {
        return Err(SyscallError::EINVAL);
    }
    // Preserve genuine LSM EACCES / permission errors from stat().
    let in_stat = in_desc.stat()?;
    let out_stat = out_desc.stat()?;
    if (in_stat.mode & S_IFMT_MASK) == S_IFDIR_MODE || (out_stat.mode & S_IFMT_MASK) == S_IFDIR_MODE
    {
        return Err(SyscallError::EISDIR);
    }
    if (in_stat.mode & S_IFMT_MASK) != S_IFREG_MODE || (out_stat.mode & S_IFMT_MASK) != S_IFREG_MODE
    {
        return Err(SyscallError::EINVAL);
    }

    let in_direct = in_desc.direct_rw_arm().ok_or(SyscallError::EINVAL)?;
    let out_direct = out_desc.direct_rw_arm().ok_or(SyscallError::EINVAL)?;

    let start_in = match user_off_in {
        Some(off) => off,
        None => seek_pinned_cur(in_desc, 0)?,
    };
    let start_out = match user_off_out {
        Some(off) => off,
        None => seek_pinned_cur(out_desc, 0)?,
    };

    // Clamp remaining length to available bytes in source file BEFORE
    // checking same-inode overlap or EFBIG (matching Linux generic_copy_file_checks).
    let in_size = u64::try_from(in_stat.size).unwrap_or(0);
    if start_in >= in_size {
        return Ok(0);
    }
    let avail_in = (in_size - start_in).min(MAX_KERNEL_TRANSFER as u64) as usize;
    let mut remaining = len.min(avail_in);
    if remaining == 0 {
        return Ok(0);
    }
    if in_stat.dev == out_stat.dev
        && in_stat.ino == out_stat.ino
        && ranges_overlap(start_in, start_out, remaining as u64)
    {
        return Err(SyscallError::EINVAL);
    }
    if start_out
        .checked_add(remaining as u64)
        .is_none_or(|e| e > i64::MAX as u64)
    {
        return Err(SyscallError::EFBIG);
    }
    if out_direct.enforces_rlimit_fsize() {
        let rlim = crate::process::current_rlimit_fsize();
        if rlim != crate::process::RLIM_INFINITY {
            out_direct.preflight_write(Some(start_out), remaining, 0)?;
            remaining = crate::process::check_rlimit_fsize_write_aligned(
                rlim,
                start_out,
                remaining,
                out_direct.direct_io_align(),
                current_pid(),
            )?;
        }
    }

    let out_is_buffered_file = out_direct.is_buffered_file();
    let mut buf = [0u8; 4096];
    let mut total: usize = 0;
    let mut since_yield: usize = 0;
    while remaining > 0 {
        if let Some(pid) = current_pid() {
            if crate::process::wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid)
            {
                if total > 0 {
                    break;
                }
                return Err(SyscallError::EINTR);
            }
        }
        let chunk = remaining.min(buf.len());
        let read_res = match user_off_in {
            Some(off) => in_direct.pread(off, &mut buf[..chunk]),
            None => in_direct.read_with_commit(&mut buf[..chunk], &mut |_| Ok(())),
        };
        let n = match read_res {
            Ok(0) => break,
            Ok(n) => n.min(chunk),
            Err(e) => {
                if total > 0 {
                    break;
                }
                return Err(e);
            }
        };

        let mut written_chunk = 0usize;
        let mut write_err: Option<SyscallError> = None;
        while written_chunk < n {
            let rlim = crate::process::current_rlimit_fsize();
            let sig_pid = if total == 0 && written_chunk == 0 {
                current_pid()
            } else {
                None
            };
            let w_res = match user_off_out {
                Some(off) => out_direct.pwrite_flags_with_rlimit(
                    off.saturating_add(written_chunk as u64),
                    &buf[written_chunk..n],
                    0,
                    rlim,
                    sig_pid,
                ),
                None => {
                    out_direct.write_flags_with_rlimit(&buf[written_chunk..n], 0, rlim, sig_pid)
                }
            };
            match w_res {
                Ok(0) => {
                    write_err = Some(SyscallError::EIO);
                    break;
                }
                Ok(w) => written_chunk += w.min(n - written_chunk),
                Err(e) => {
                    write_err = Some(e);
                    break;
                }
            }
        }
        if written_chunk < n && user_off_in.is_none() {
            let _ = seek_pinned_cur(in_desc, -((n - written_chunk) as i64));
        }
        total += written_chunk;
        remaining -= written_chunk;
        if let Some(ref mut off) = user_off_in {
            *off = off.saturating_add(written_chunk as u64);
        }
        if let Some(ref mut off) = user_off_out {
            *off = off.saturating_add(written_chunk as u64);
        }
        if let Some(e) = write_err {
            if total > 0 {
                break;
            }
            return Err(e);
        }
        since_yield += written_chunk;
        if since_yield >= 65536 {
            since_yield = 0;
            if out_is_buffered_file {
                crate::bdi_flush::balance_dirty_pages();
            }
            crate::scheduler_hook::cond_resched();
        }
    }

    let mut copyout_err: Option<SyscallError> = None;
    if let Some(off) = user_off_in {
        if let Err(e) = write_off_in(off) {
            copyout_err.get_or_insert(e);
        }
    }
    if let Some(off) = user_off_out {
        if let Err(e) = write_off_out(off) {
            copyout_err.get_or_insert(e);
        }
    }
    if total > 0 {
        if out_is_buffered_file {
            crate::bdi_flush::balance_dirty_pages();
        }
        out_direct.sync_barrier(0)?;
    }
    if let Some(e) = copyout_err {
        return Err(e);
    }
    Ok(total)
}

/// Linux `splice(2)` (syscall 275) — transactional data move between a pipe and another fd.
pub(super) fn sys_splice(
    fd_in: i32,
    off_in_ptr: *mut i64,
    fd_out: i32,
    off_out_ptr: *mut i64,
    len: usize,
    flags: u32,
) -> SyscallResult {
    let force_nonblock = validate_splice_flags(flags)?;
    let (in_desc, out_desc) = clone_fd_pair(fd_in, fd_out)?;

    let in_pipe = in_desc.pipe_id();
    let out_pipe = out_desc.pipe_id();
    if in_pipe.is_none() && out_pipe.is_none() {
        return Err(SyscallError::EINVAL);
    }
    if in_pipe.is_some() && in_pipe == out_pipe {
        return Err(SyscallError::EINVAL);
    }
    if in_pipe.is_some() && !off_in_ptr.is_null() {
        return Err(SyscallError::ESPIPE);
    }
    if out_pipe.is_some() && !off_out_ptr.is_null() {
        return Err(SyscallError::ESPIPE);
    }

    let user_off_in = read_user_opt_offset(off_in_ptr)?;
    let user_off_out = read_user_opt_offset(off_out_ptr)?;
    let (total, new_in, new_out, barrier_err) = sys_splice_resolved(
        in_desc,
        in_pipe,
        user_off_in,
        out_desc,
        out_pipe,
        user_off_out,
        len,
        force_nonblock,
    )?;
    let mut copyout_err: Option<SyscallError> = None;
    if total > 0 {
        if let Some(off) = new_in {
            if let Err(e) = write_user_offset(off_in_ptr, off) {
                copyout_err.get_or_insert(e);
            }
        }
        if let Some(off) = new_out {
            if let Err(e) = write_user_offset(off_out_ptr, off) {
                copyout_err.get_or_insert(e);
            }
        }
    }
    if let Some(e) = barrier_err {
        return Err(e);
    }
    if let Some(e) = copyout_err {
        return Err(e);
    }
    Ok(total)
}

/// Core `IORING_OP_SPLICE` entry point taking optional inline offsets.
pub(super) fn sys_splice_with_offsets(
    fd_in: i32,
    user_off_in: Option<u64>,
    fd_out: i32,
    user_off_out: Option<u64>,
    len: usize,
    flags: u32,
) -> Result<(usize, Option<u64>, Option<u64>), SyscallError> {
    let force_nonblock = validate_splice_flags(flags)?;
    let (in_desc, out_desc) = clone_fd_pair(fd_in, fd_out)?;

    let in_pipe = in_desc.pipe_id();
    let out_pipe = out_desc.pipe_id();
    if in_pipe.is_none() && out_pipe.is_none() {
        return Err(SyscallError::EINVAL);
    }
    if in_pipe.is_some() && in_pipe == out_pipe {
        return Err(SyscallError::EINVAL);
    }
    if in_pipe.is_some() && user_off_in.is_some() {
        return Err(SyscallError::ESPIPE);
    }
    if out_pipe.is_some() && user_off_out.is_some() {
        return Err(SyscallError::ESPIPE);
    }

    let (total, new_in, new_out, barrier_err) = sys_splice_resolved(
        in_desc,
        in_pipe,
        user_off_in,
        out_desc,
        out_pipe,
        user_off_out,
        len,
        force_nonblock,
    )?;
    if let Some(e) = barrier_err {
        return Err(e);
    }
    Ok((total, new_in, new_out))
}

#[allow(clippy::too_many_arguments)]
fn sys_splice_resolved(
    in_desc: crate::process::FileDescriptor,
    in_pipe: Option<u64>,
    mut user_off_in: Option<u64>,
    out_desc: crate::process::FileDescriptor,
    out_pipe: Option<u64>,
    mut user_off_out: Option<u64>,
    len: usize,
    force_nonblock: bool,
) -> Result<(usize, Option<u64>, Option<u64>, Option<SyscallError>), SyscallError> {
    if let Some(is_read) = in_desc.pipe_is_read_end() {
        if !is_read {
            return Err(SyscallError::EBADF);
        }
    } else {
        check_fd_access(in_desc.status_flags()?, true, false)?;
    }
    if let Some(is_read) = out_desc.pipe_is_read_end() {
        if is_read {
            return Err(SyscallError::EBADF);
        }
    } else {
        let out_flags = out_desc.status_flags()?;
        check_fd_access(out_flags, false, true)?;
        if (out_flags & O_APPEND_FLAG) != 0 {
            return Err(SyscallError::EINVAL);
        }
    }

    // Pin non-pipe endpoints ONCE so no loop iteration re-looks up raw FD ints.
    let in_target = if in_pipe.is_none() {
        Some(PinnedIoTarget::from_desc(&in_desc, false)?)
    } else {
        None
    };
    let out_target = if out_pipe.is_none() {
        Some(PinnedIoTarget::from_desc(&out_desc, true)?)
    } else {
        None
    };

    let out_is_console = matches!(out_target.as_ref(), Some(PinnedIoTarget::Console(_)))
        || (out_desc.pty_endpoint().is_none()
            && (matches!(out_desc.poll_arm(), crate::poll::PollArm::Console { .. })
                || out_desc.stat().is_ok_and(|st| {
                    (st.mode & S_IFMT_MASK) == 0o020000
                        && (st.rdev == ((5 << 8) | 0) || st.rdev == ((5 << 8) | 1))
                })));

    let out_is_buffered_file = matches!(
        out_target.as_ref(),
        Some(PinnedIoTarget::Direct(d)) if d.is_buffered_file() && d.is_regular_file()
    );

    if out_is_console && user_off_out.is_some() {
        return Err(SyscallError::ESPIPE);
    }

    let mut remaining = len.min(MAX_KERNEL_TRANSFER);
    if remaining == 0 {
        return Ok((0, user_off_in, user_off_out, None));
    }
    if out_pipe.is_none() {
        if let Some(PinnedIoTarget::Direct(ref d)) = out_target {
            let rlim = crate::process::current_rlimit_fsize();
            if d.enforces_rlimit_fsize() && rlim != crate::process::RLIM_INFINITY {
                d.preflight_write(user_off_out, remaining, 0)?;
                let out_off = match user_off_out {
                    Some(off) => off,
                    None => match d.current_write_offset(0) {
                        Some(off) => off,
                        None => seek_pinned_cur(&out_desc, 0)?,
                    },
                };
                remaining = crate::process::check_rlimit_fsize_write_aligned(
                    rlim,
                    out_off,
                    remaining,
                    d.direct_io_align(),
                    current_pid(),
                )?;
            }
        }
    }

    // R2-P0-1 & R2-P0-2 FIX: destination writes inside a read transaction are
    // ALWAYS strictly non-blocking so we never sleep while holding
    // `in_pipe.read_inflight`, `unix.rx_in_progress`, or `sock.operation`.
    // When blocking `splice` hits `EAGAIN` on a full destination with `total == 0`,
    // the read transaction aborts cleanly (0 bytes consumed) and we park outside
    // all locks/transactions on `dst_wait_guard` (lost-wakeup-free via `prepare_scan`).
    let dst_wait_guard = (!force_nonblock)
        .then(|| {
            out_desc
                .poll_arm()
                .wait_key()
                .and_then(|wk| crate::wait_key::PollWaitGuard::try_acquire(&[wk]))
        })
        .flatten();

    // Use `IoScratchBuffer` (1 KiB inline stack scratch for small transfers,
    // admitted 4 KiB heap buffer for larger transfers with 1 KiB stack fallback
    // under OOM) so `sys_splice_resolved` preserves 4 KiB chunks without pinning
    // 4 KiB on the 32 KiB per-task kernel stack across blocking pipe/socket paths.
    let mut scratch = match IoScratchBuffer::try_zeroed(remaining.min(4096)) {
        Ok(b) => b,
        Err(SyscallError::ENOMEM) if remaining > SMALL_IO_STACK_BUF => {
            IoScratchBuffer::try_zeroed(SMALL_IO_STACK_BUF)?
        }
        Err(e) => return Err(e),
    };
    let buf = scratch.as_mut_slice();
    let mut total: usize = 0;
    let mut since_yield: usize = 0;
    let mut splice_io_lease: Option<(crate::cgroup::IoChargeLease, usize)> = None;
    while remaining > 0 {
        // Check console TOSTOP job control strictly outside any pipe read transaction
        // so SIGTTOU stop waits never hold `in_pipe.read_inflight`.
        if out_is_console && crate::tty::has_tostop() {
            if let Err(e) = crate::pty::check_console_write_job_control() {
                if total > 0 {
                    break;
                }
                return Err(e);
            }
        }
        // Check signals/abort and yield periodically.
        if let Some(pid) = current_pid() {
            if crate::process::wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid)
            {
                if total > 0 {
                    break;
                }
                return Err(SyscallError::EINTR);
            }
        }
        if let Some(ref guard) = dst_wait_guard {
            guard.prepare_scan();
        }
        let had_splice_lease = splice_io_lease.is_some();
        let chunk = match splice_io_lease {
            Some((_, admitted_len)) => remaining.min(buf.len()).min(admitted_len),
            None => remaining.min(buf.len()),
        };
        // Never block in a pipe read while holding an admitted `io.max` lease:
        // if another reader drained the pipe while we waited on throttle admission,
        // release the unused lease immediately and retry without holding it.
        let nonblock_now = force_nonblock || total > 0 || had_splice_lease;

        if in_pipe.is_some() {
            // P0-3 + R2-P0-2 FIX: transactional partial-commit pipe read with
            // strictly non-blocking destination write (never holds `read_inflight`
            // across a blocking destination wait; SIGPIPE delivered outside).
            let mut commit_err: Option<SyscallError> = None;
            let mut needs_console_job_control = false;
            let out_fd_nonblock =
                out_pipe.is_none() && (out_desc.status_flags().unwrap_or(0) & 0o4000) != 0;
            let mut console_drain_seq = 0u64;
            let mut deferred_io_throttle_len: Option<usize> = None;
            let mut throttle_scope_err: Option<SyscallError> = None;
            let mut lease_used = false;
            let transferred = in_desc.pipe_read_with_partial_commit_opt_nonblock(
                &mut buf[..chunk],
                nonblock_now,
                &mut |data| {
                    let w_res = if out_pipe.is_some() {
                        out_desc.pipe_write_partial_opt_nonblock(data, true)
                    } else if out_is_console {
                        if matches!(
                            out_target.as_ref(),
                            Some(PinnedIoTarget::Console(c)) if c.readable
                        ) {
                            Err(SyscallError::EBADF)
                        } else if crate::pty::console_write_needs_job_control() {
                            // Foreground owner or TOSTOP changed while blocked in the
                            // pipe read: abort with 0 bytes consumed so SIGTTOU and any
                            // stop wait execute strictly outside `in_pipe.read_inflight`.
                            needs_console_job_control = true;
                            Err(SyscallError::EAGAIN)
                        } else {
                            // Sample drain sequence immediately before attempting
                            // non-blocking console admission so a blocking pipe read
                            // above cannot leave a stale sequence for the waiter.
                            console_drain_seq = drivers::vga_buffer::serial_tx_drain_seq();
                            // Strictly non-blocking inside the pipe read transaction:
                            // never sleep while `in_pipe.read_inflight` is active.
                            let mut session = console_write_session_opt_nonblock(true);
                            write_console_lossy(&mut session, data);
                            session
                                .finish_checked()
                                .map_err(console_stop_to_syscall_err)
                        }
                    } else {
                        // Never enter blocking `io.max` sleep while `in_pipe.read_inflight`
                        // is held: require `NonBlockingIoThrottleGuard` (plus any
                        // pre-acquired outer `splice_io_lease`) before invoking the
                        // destination write; abort cleanly with zero pipe consumption
                        // if the bounded throttle-scope table is exhausted (`EAGAIN`).
                        let nb_guard = match crate::cgroup::NonBlockingIoThrottleGuard::try_enter()
                        {
                            Ok(g) => Some(g),
                            Err(SyscallError::ESRCH) => None,
                            Err(e) => {
                                throttle_scope_err = Some(e);
                                commit_err = Some(e);
                                return Err(e);
                            }
                        };
                        let pre_scope = if let Some((ref lease, _)) = splice_io_lease {
                            match crate::cgroup::PreAdmittedIoScopeGuard::try_enter_for_device(
                                lease.dev(),
                            ) {
                                Ok(g) => Some(g),
                                Err(e) => {
                                    drop(nb_guard);
                                    throttle_scope_err = Some(e);
                                    commit_err = Some(e);
                                    return Err(e);
                                }
                            }
                        } else {
                            None
                        };
                        let rlim = crate::process::current_rlimit_fsize();
                        let sig_pid = if total == 0 { current_pid() } else { None };
                        let r = if let Some(off) = user_off_out {
                            match out_target.as_ref() {
                                Some(PinnedIoTarget::Direct(direct)) => {
                                    direct.pwrite_flags_with_rlimit(off, data, 0, rlim, sig_pid)
                                }
                                _ => Err(SyscallError::ESPIPE),
                            }
                        } else {
                            out_target
                                .as_ref()
                                .expect("non-pipe out_target")
                                .write_slice_deferred_with_rlimit(data, true, rlim, sig_pid)
                        };
                        if let Some(g) = pre_scope {
                            lease_used = !g.was_mismatched();
                            drop(g);
                        }
                        if let Some(ref g) = nb_guard {
                            if g.take_deferred().is_some() {
                                deferred_io_throttle_len = Some(data.len().max(1));
                            }
                        }
                        r
                    };
                    match w_res {
                        Ok(0) => {
                            commit_err = Some(SyscallError::EIO);
                            Err(SyscallError::EIO)
                        }
                        Ok(w) => Ok(w.min(data.len())),
                        Err(e) => {
                            commit_err = Some(e);
                            Err(e)
                        }
                    }
                },
            );
            if let Some((lease, _)) = splice_io_lease.take() {
                if let Ok(w) = transferred {
                    if w > 0 && lease_used {
                        lease.finish(w as u64);
                    }
                }
            }
            if let Some(err) = throttle_scope_err {
                if total > 0 {
                    break;
                }
                return Err(err);
            }
            if let Some(deferred_len) = deferred_io_throttle_len {
                if total > 0 {
                    break;
                }
                if force_nonblock || out_fd_nonblock {
                    return Err(SyscallError::EAGAIN);
                }
                let dev = out_desc.io_device_key(crate::cgroup::IoDirection::Write);
                match crate::cgroup::acquire_io_lease_current_for_device(
                    deferred_len as u64,
                    crate::cgroup::IoDirection::Write,
                    dev,
                    true,
                ) {
                    Ok(lease) => {
                        splice_io_lease = Some((lease, deferred_len));
                        continue;
                    }
                    Err(
                        crate::cgroup::IoThrottleStatus::Unlimited
                        | crate::cgroup::IoThrottleStatus::Allowed,
                    ) => {
                        continue;
                    }
                    Err(crate::cgroup::IoThrottleStatus::Interrupted) => {
                        return Err(SyscallError::EINTR);
                    }
                    Err(crate::cgroup::IoThrottleStatus::OutOfMemory) => {
                        return Err(SyscallError::ENOMEM);
                    }
                    Err(_) => {
                        return Err(SyscallError::EAGAIN);
                    }
                }
            }
            if needs_console_job_control {
                if let Err(e) = crate::pty::check_console_write_job_control() {
                    if total > 0 {
                        break;
                    }
                    return Err(e);
                }
                continue;
            }
            match transferred {
                Ok(0) => break,
                Ok(w) => {
                    total += w;
                    remaining -= w;
                    if let Some(ref mut off) = user_off_out {
                        *off = off.saturating_add(w as u64);
                    }
                    since_yield += w;
                }
                Err(e) => {
                    if had_splice_lease
                        && commit_err.is_none()
                        && matches!(e, SyscallError::EAGAIN)
                        && !force_nonblock
                        && total == 0
                    {
                        // Pipe was drained by another reader while we waited on outer
                        // `io.max` admission: the unused lease was already released above,
                        // so retry normally without holding any admission capacity.
                        continue;
                    }
                    let real_err = commit_err.unwrap_or(e);
                    if out_pipe.is_some() && matches!(real_err, SyscallError::EPIPE) {
                        deliver_sigpipe_if_epipe(real_err);
                    }
                    if matches!(real_err, SyscallError::EAGAIN)
                        && commit_err.is_some()
                        && !nonblock_now
                        && !out_fd_nonblock
                    {
                        // Destination is full on a blocking splice (total == 0):
                        // wait outside all locks/transactions, then retry.
                        // Regular/disk-backed `Direct` targets have no readiness
                        // wait key (`PollArm::AlwaysReady`), so `EAGAIN` means
                        // bounded storage submission retries already exhausted:
                        // propagate `EAGAIN` instead of spinning indefinitely.
                        if out_is_console {
                            if !crate::tty::wait_console_tx_space(console_drain_seq) {
                                return Err(SyscallError::EINTR);
                            }
                            continue;
                        } else if let Some(ref guard) = dst_wait_guard {
                            let _ = guard.wait_with_timeout(None);
                            continue;
                        } else if !matches!(out_target.as_ref(), Some(PinnedIoTarget::Direct(_))) {
                            crate::scheduler_hook::drain_and_force_reschedule();
                            continue;
                        }
                    }
                    if total > 0 {
                        break;
                    }
                    return Err(real_err);
                }
            }
        } else {
            // Non-pipe input -> pipe output (since at least one end is a pipe).
            debug_assert!(out_pipe.is_some());
            match in_target.as_ref().expect("non-pipe in_target") {
                PinnedIoTarget::Socket(sock) => {
                    // R2-P0-1 & R2-P0-2 FIX:
                    // - TCP drops `sock.tcp.lock()` before invoking `on_data` and
                    //   supports partial commit (`write_partial(..., true)`).
                    // - AF_UNIX stages outside spinlocks and uses atomic
                    //   `pipe_write_opt_nonblock(..., true)` bounded by `avail`.
                    // - In BOTH cases `on_data` is strictly non-blocking and NEVER
                    //   delivers signals while socket locks are held.
                    let avail = out_desc.pipe_available_write_space();
                    let sock_chunk = if avail > 0 { chunk.min(avail) } else { chunk };
                    let is_tcp = matches!(sock, ResolvedSocketFd::Inet { .. });
                    let mut commit_err: Option<SyscallError> = None;
                    let recv_res = sock.recv_kernel_slice_with_commit(
                        &mut buf[..sock_chunk],
                        nonblock_now,
                        |data| {
                            let w_res = if is_tcp {
                                out_desc.pipe_write_partial_opt_nonblock(data, true)
                            } else {
                                out_desc.pipe_write_opt_nonblock(data, true)
                            };
                            match w_res {
                                Ok(0) => {
                                    commit_err = Some(SyscallError::EIO);
                                    Err(SyscallError::EIO)
                                }
                                Ok(w) => Ok(w.min(data.len())),
                                Err(e) => {
                                    commit_err = Some(e);
                                    Err(e)
                                }
                            }
                        },
                    );
                    match recv_res {
                        Ok(0) => break,
                        Ok(n) => {
                            total += n;
                            remaining -= n;
                            since_yield += n;
                        }
                        Err(e) => {
                            let real_err = commit_err.unwrap_or(e);
                            if commit_err.is_some() && matches!(real_err, SyscallError::EPIPE) {
                                deliver_sigpipe_if_epipe(real_err);
                            }
                            if matches!(real_err, SyscallError::EAGAIN)
                                && commit_err.is_some()
                                && !nonblock_now
                            {
                                // Pipe full on blocking splice (total == 0):
                                // socket recv rolled back cleanly; park on pipe
                                // write readiness outside all locks and retry.
                                if let Some(ref guard) = dst_wait_guard {
                                    let _ = guard.wait_with_timeout(None);
                                } else {
                                    crate::scheduler_hook::drain_and_force_reschedule();
                                }
                                continue;
                            }
                            if total > 0 {
                                break;
                            }
                            return Err(real_err);
                        }
                    }
                }
                PinnedIoTarget::Direct(in_direct) => {
                    if in_direct.is_console_device() && user_off_in.is_none() {
                        // Transactional console input -> pipe splice: never consume
                        // keyboard bytes unless the pipe accepts them atomically,
                        // and still surface `EPIPE` if all pipe readers closed.
                        let out_pipe_nonblock =
                            (out_desc.status_flags().unwrap_or(0) & 0o4000) != 0;
                        let avail = out_desc.pipe_available_write_space();
                        let read_cap = if avail > 0 { chunk.min(avail) } else { 1 };
                        let mut commit_err: Option<SyscallError> = None;
                        let read_res =
                            in_direct.read_with_commit(&mut buf[..read_cap], &mut |data| {
                                match out_desc.pipe_write_opt_nonblock(data, true) {
                                    Ok(w) if w == data.len() => Ok(()),
                                    Ok(_) => {
                                        commit_err = Some(SyscallError::EAGAIN);
                                        Err(SyscallError::EAGAIN)
                                    }
                                    Err(e) => {
                                        commit_err = Some(e);
                                        Err(e)
                                    }
                                }
                            });
                        match read_res {
                            Ok(0) => break,
                            Ok(n) => {
                                let written_chunk = n.min(read_cap);
                                total += written_chunk;
                                remaining -= written_chunk;
                                since_yield += written_chunk;
                            }
                            Err(e) => {
                                let real_err = commit_err.unwrap_or(e);
                                if matches!(real_err, SyscallError::EPIPE) {
                                    deliver_sigpipe_if_epipe(real_err);
                                }
                                if matches!(real_err, SyscallError::EAGAIN)
                                    && commit_err.is_some()
                                    && !nonblock_now
                                    && !out_pipe_nonblock
                                {
                                    if let Some(ref guard) = dst_wait_guard {
                                        let _ = guard.wait_with_timeout(None);
                                    } else {
                                        crate::scheduler_hook::drain_and_force_reschedule();
                                    }
                                    continue;
                                }
                                if total > 0 {
                                    break;
                                }
                                return Err(real_err);
                            }
                        }
                        continue;
                    }
                    let read_res = match user_off_in {
                        Some(off) => in_direct.pread(off, &mut buf[..chunk]),
                        None => in_direct.read_with_commit(&mut buf[..chunk], &mut |_| Ok(())),
                    };
                    let n = match read_res {
                        Ok(0) => break,
                        Ok(n) => n.min(chunk),
                        Err(e) => {
                            if total > 0 {
                                break;
                            }
                            return Err(e);
                        }
                    };
                    let mut written_chunk = 0usize;
                    let mut write_err: Option<SyscallError> = None;
                    while written_chunk < n {
                        let w_nonblock = nonblock_now || written_chunk > 0;
                        match out_desc
                            .pipe_write_partial_opt_nonblock(&buf[written_chunk..n], w_nonblock)
                            .inspect_err(|&e| deliver_sigpipe_if_epipe(e))
                        {
                            Ok(0) => {
                                write_err = Some(SyscallError::EIO);
                                break;
                            }
                            Ok(w) => written_chunk += w.min(n - written_chunk),
                            Err(e) => {
                                write_err = Some(e);
                                break;
                            }
                        }
                    }
                    if written_chunk < n && user_off_in.is_none() {
                        let _ = seek_pinned_cur(&in_desc, -((n - written_chunk) as i64));
                    }
                    total += written_chunk;
                    remaining -= written_chunk;
                    if let Some(ref mut off) = user_off_in {
                        *off = off.saturating_add(written_chunk as u64);
                    }
                    since_yield += written_chunk;
                    if let Some(e) = write_err {
                        if total > 0 {
                            break;
                        }
                        return Err(e);
                    }
                }
                PinnedIoTarget::Console(_) => return Err(SyscallError::EINVAL),
            }
        }

        if since_yield >= 65536 {
            since_yield = 0;
            if out_is_buffered_file {
                crate::bdi_flush::balance_dirty_pages();
            }
            crate::reschedule_if_needed();
        }
    }

    let barrier_err = if total > 0 {
        if out_is_buffered_file {
            crate::bdi_flush::balance_dirty_pages();
        }
        if let Some(ref target) = out_target {
            target.sync_barrier().err()
        } else {
            None
        }
    } else {
        None
    };

    Ok((total, user_off_in, user_off_out, barrier_err))
}

/// Linux `tee(2)` (syscall 276) — duplicate data between two pipes without consuming input.
pub(super) fn sys_tee(fd_in: i32, fd_out: i32, len: usize, flags: u32) -> SyscallResult {
    let force_nonblock = validate_splice_flags(flags)?;
    let (in_desc, out_desc) = clone_fd_pair(fd_in, fd_out)?;

    let in_pipe = in_desc.pipe_id().ok_or(SyscallError::EINVAL)?;
    let out_pipe = out_desc.pipe_id().ok_or(SyscallError::EINVAL)?;
    if in_pipe == out_pipe {
        return Err(SyscallError::EINVAL);
    }
    // Wrong pipe end direction returns EBADF (matching Linux & sys_splice).
    if in_desc.pipe_is_read_end() != Some(true) || out_desc.pipe_is_read_end() != Some(false) {
        return Err(SyscallError::EBADF);
    }
    if len == 0 {
        return Ok(0);
    }

    let mut buf = [0u8; 4096];
    let chunk = len.min(buf.len());
    let n = in_desc.pipe_peek(&mut buf[..chunk], force_nonblock)?;
    if n == 0 {
        return Ok(0);
    }
    // non-atomic partial write transfers up to available pipe space
    // immediately instead of deadlocking or falsely returning EAGAIN when
    // 0 < free_space < n <= PIPE_BUF.
    out_desc
        .pipe_write_partial_opt_nonblock(&buf[..n], force_nonblock)
        .inspect_err(|&e| {
            deliver_sigpipe_if_epipe(e);
        })
}

/// Linux `vmsplice(2)` (syscall 278) — splice user iovecs into/from a pipe.
pub(super) fn sys_vmsplice(
    fd: i32,
    iov_ptr: *const u8,
    nr_segs: usize,
    flags: u32,
) -> SyscallResult {
    let force_nonblock = validate_splice_flags(flags)?;
    if nr_segs > IOV_MAX {
        return Err(SyscallError::EINVAL);
    }
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let desc = crate::process::with_process_ref(pid, |proc_arc| {
        proc_arc
            .lock()
            .get_fd(fd)
            .ok_or(SyscallError::EBADF)?
            .try_clone_box()
            .map_err(|_| SyscallError::ENOMEM)
    })
    .ok_or(SyscallError::ESRCH)??;
    let is_read_end = desc.pipe_is_read_end().ok_or(SyscallError::EBADF)?;
    if nr_segs == 0 {
        return Ok(0);
    }

    let iovecs = copy_iovec_array_from_user(iov_ptr as *const Iovec, nr_segs)?;
    let mut buf = [0u8; 4096];
    let mut total: usize = 0;
    let mut since_yield: usize = 0;

    if !is_read_end {
        // Pipe write end: copy from user iovecs into pipe.
        for iov in &*iovecs {
            if iov.iov_len == 0 {
                continue;
            }
            if let Err(e) = validate_user_ptr(iov.iov_base as *const u8, iov.iov_len) {
                return if total > 0 { Ok(total) } else { Err(e) };
            }
            let mut seg_off = 0usize;
            while seg_off < iov.iov_len {
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    return if total > 0 {
                        Ok(total)
                    } else {
                        Err(SyscallError::EINTR)
                    };
                }
                let chunk = (iov.iov_len - seg_off)
                    .min(buf.len())
                    .min(MAX_KERNEL_TRANSFER.saturating_sub(total));
                if chunk == 0 {
                    return Ok(total);
                }
                let Some(src_addr) = (iov.iov_base as usize).checked_add(seg_off) else {
                    return if total > 0 {
                        Ok(total)
                    } else {
                        Err(SyscallError::EFAULT)
                    };
                };
                if crate::usercopy::copy_from_user_safe(&mut buf[..chunk], src_addr as *const u8)
                    .is_err()
                {
                    return if total > 0 {
                        Ok(total)
                    } else {
                        Err(SyscallError::EFAULT)
                    };
                }
                match desc
                    .pipe_write_partial_opt_nonblock(&buf[..chunk], force_nonblock || total > 0)
                {
                    Ok(0) => return Ok(total),
                    Ok(w) => {
                        let w = w.min(chunk);
                        total += w;
                        seg_off += w;
                        since_yield += w;
                        if since_yield >= 65536 {
                            since_yield = 0;
                            crate::reschedule_if_needed();
                        }
                    }
                    Err(e) => {
                        deliver_sigpipe_if_epipe(e);
                        if total > 0 {
                            return Ok(total);
                        }
                        return Err(e);
                    }
                }
            }
        }
    } else {
        // Pipe read end: transactionally read from pipe into user iovecs so a
        // copy_to_user fault consumes ZERO pipe bytes.
        for iov in &*iovecs {
            if iov.iov_len == 0 {
                continue;
            }
            if let Err(e) = validate_user_ptr_mut(iov.iov_base as *mut u8, iov.iov_len) {
                return if total > 0 { Ok(total) } else { Err(e) };
            }
            let mut seg_off = 0usize;
            while seg_off < iov.iov_len {
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    return if total > 0 {
                        Ok(total)
                    } else {
                        Err(SyscallError::EINTR)
                    };
                }
                let chunk = (iov.iov_len - seg_off)
                    .min(buf.len())
                    .min(MAX_KERNEL_TRANSFER.saturating_sub(total));
                if chunk == 0 {
                    return Ok(total);
                }
                let Some(dst_addr) = (iov.iov_base as usize).checked_add(seg_off) else {
                    return if total > 0 {
                        Ok(total)
                    } else {
                        Err(SyscallError::EFAULT)
                    };
                };
                match desc.pipe_read_with_partial_commit_opt_nonblock(
                    &mut buf[..chunk],
                    force_nonblock || total > 0,
                    &mut |data| {
                        crate::usercopy::copy_to_user_safe(dst_addr as *mut u8, data)
                            .map_err(|_| SyscallError::EFAULT)?;
                        Ok(data.len())
                    },
                ) {
                    Ok(0) => return Ok(total),
                    Ok(n) => {
                        let n = n.min(chunk);
                        total += n;
                        seg_off += n;
                        since_yield += n;
                        if since_yield >= 65536 {
                            since_yield = 0;
                            crate::reschedule_if_needed();
                        }
                    }
                    Err(e) => {
                        if total > 0 {
                            return Ok(total);
                        }
                        return Err(e);
                    }
                }
            }
        }
    }

    Ok(total)
}

/// lock-free load of durability callbacks (registered once at boot).
#[inline]
pub(super) fn durability_callbacks() -> Result<VfsDurabilityCallbacks, SyscallError> {
    get_vfs_durability_callbacks().ok_or(SyscallError::ENOSYS)
}

/// Leaf-safe fast `fsync`/`fdatasync` probe under the caller's PCB lock:
/// resolves volatile in-memory files (`RamFs`) and invalid/O_PATH descriptors
/// without `Arc::clone` or VFS callback dispatch; returns `None` for persistent
/// filesystems so the caller releases the PCB lock before issuing the barrier.
#[inline]
fn try_fsync_fast_path(
    fd: i32,
    entry_proc: Option<&ProcessArc>,
) -> Option<Result<usize, SyscallError>> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let probe = |proc_arc: &ProcessArc| -> Option<Result<usize, SyscallError>> {
        let proc = proc_arc.lock();
        let Some(desc) = proc.get_fd(fd) else {
            return Some(Err(SyscallError::EBADF));
        };
        desc.try_fsync_fast().map(|r| r.map(|()| 0))
    };
    if let Some(proc_arc) = entry_proc {
        probe(proc_arc)
    } else {
        let pid = current_pid()?;
        crate::process::with_process_ref(pid, probe)?
    }
}

/// Fast-leaf `fsync(fd)` for in-memory / direct descriptors using the lock-free
/// per-CPU `FilesTable` pointer. Returns `None` when the block-device durability callback
/// is required.
#[inline]
pub(super) fn sys_fsync_fast_on_cpu(files_ptr: usize, fd: i32) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return None;
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(desc) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            desc.try_fsync_fast().map(|r| r.map(|()| 0))
        })
    }
}

/// Fast-leaf `sync_file_range(fd, offset, nbytes, flags)` (277) for memory-backed files.
#[inline(never)]
pub(super) fn sys_sync_file_range_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    offset: i64,
    nbytes: i64,
    flags: u32,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if offset < 0 || nbytes < 0 || (flags & !0x7) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if offset.checked_add(nbytes).is_none() {
        return Some(Err(SyscallError::EINVAL));
    }
    sys_fsync_fast_on_cpu(files_ptr, fd)
}

/// Fast-leaf `ftruncate(fd, length)` for leaf-safe RamFS files using the per-CPU
/// `FilesTable` pointer (zero `PROCESS_TABLE`/`Process`/`OperationContext` overhead).
#[inline(never)]
pub(super) fn sys_ftruncate_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    length: i64,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if length < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
        let Some(desc) = files.get_fd_direct(fd) else {
            return Some(Err(SyscallError::EBADF));
        };
        desc.try_ftruncate_fast(length as u64)
            .map(|r| r.map(|()| 0))
    })?
}

/// fsync(2): returns 0 only after a device barrier the device can stand behind.
pub(super) fn sys_fsync(fd: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1303); // sys_fsync entry
    }
    if let Some(res) = try_fsync_fast_path(fd, entry_proc) {
        return res;
    }
    (durability_callbacks()?.fsync)(fd)?;
    Ok(0)
}

/// fdatasync(2): durably flush file data and retrieval-critical metadata (size /
/// block map) without forcing non-essential timestamp-only journal transactions
/// on in-place overwrites (Linux `ext4_sync_file(datasync=1)` semantics).
pub(super) fn sys_fdatasync(fd: i32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1304); // sys_fdatasync entry
    }
    if let Some(res) = try_fsync_fast_path(fd, entry_proc) {
        return res;
    }
    (durability_callbacks()?.fdatasync)(fd)?;
    Ok(0)
}

/// sync(2) over the caller's mount namespace. Unlike Linux it reports failure;
/// libc's `sync()` returns void, so only raw callers can see the difference.
pub(super) fn sys_sync() -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1305); // sys_sync entry
    }
    (durability_callbacks()?.sync)()?;
    Ok(0)
}

/// sync_file_range(2). As on Linux this is not a durability barrier; under
/// write-through the range is already on the device.
pub(super) fn sys_sync_file_range(fd: i32, offset: i64, nbytes: i64, flags: u32) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1306); // sys_sync_file_range entry
    }
    (durability_callbacks()?.sync_file_range)(fd, offset, nbytes, flags)?;
    Ok(0)
}

/// syncfs(306) - sync the filesystem containing the open file descriptor `fd`.
pub(super) fn sys_syncfs(fd: i32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    // The callback resolves and pins the open description in one fd lookup.
    (durability_callbacks()?.syncfs)(fd)?;
    Ok(0)
}

/// The same volatile no-op and O_PATH checks apply to fsync and syncfs.
#[inline(never)]
pub(super) fn sys_syncfs_fast_on_cpu(files_ptr: usize, fd: i32) -> Option<SyscallResult> {
    sys_fsync_fast_on_cpu(files_ptr, fd)
}

/// Fast-leaf `fadvise64(fd, offset, len, advice)` (221) using `files_ptr`.
#[inline(never)]
pub(super) fn sys_fadvise64_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    offset: i64,
    len: i64,
    advice: i32,
) -> Option<SyscallResult> {
    const POSIX_FADV_WILLNEED: i32 = 3;
    const POSIX_FADV_DONTNEED: i32 = 4;
    const POSIX_FADV_NOREUSE: i32 = 5;
    const S_IFMT: u32 = 0o170000;
    const S_IFIFO: u32 = 0o010000;
    const S_IFSOCK: u32 = 0o140000;
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if offset < 0 || len < 0 || !(0..=POSIX_FADV_NOREUSE).contains(&advice) {
        return Some(Err(SyscallError::EINVAL));
    }
    // WILLNEED (readahead I/O) and DONTNEED (dirty flush + cache eviction) must
    // execute outside the `files_ptr` spinlock in full process context.
    if advice == POSIX_FADV_WILLNEED || advice == POSIX_FADV_DONTNEED {
        return None;
    }
    if files_ptr == 0 {
        return None;
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            if let Some((kind, _)) = fd_obj.try_fadvise_readahead_kind_fast() {
                if kind == 2 {
                    return Some(Err(SyscallError::ESPIPE));
                }
                return Some(fd_obj.fadvise(0, len as u64, advice).map(|()| 0));
            }
            if fd_obj.as_any().is::<SocketFile>()
                || fd_obj.as_any().is::<UnixSocketFile>()
                || fd_obj.as_any().is::<NetlinkSocketFile>()
                || fd_obj.as_any().is::<PacketSocketFile>()
                || fd_obj.as_any().is::<super::vsock_sock::VsockSocketFile>()
            {
                return Some(Err(SyscallError::ESPIPE));
            }
            let st = match fd_obj.try_stat_fast()? {
                Ok(st) => st,
                Err(e) => return Some(Err(e)),
            };
            let ftype = st.mode & S_IFMT;
            if ftype == S_IFIFO || ftype == S_IFSOCK {
                Some(Err(SyscallError::ESPIPE))
            } else {
                Some(fd_obj.fadvise(0, len as u64, advice).map(|()| 0))
            }
        })
    }
}

/// Fast-leaf `readahead(fd, offset, count)` (187) using `files_ptr`.
#[inline(never)]
pub(super) fn sys_readahead_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    offset: i64,
) -> Option<SyscallResult> {
    const O_ACCMODE: u32 = 0o3;
    const O_WRONLY_U32: u32 = 0o1;
    const S_IFMT: u32 = 0o170000;
    const S_IFREG: u32 = 0o100000;
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if offset < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0 {
        return None;
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            if let Some((kind, readable)) = fd_obj.try_fadvise_readahead_kind_fast() {
                if !readable {
                    return Some(Err(SyscallError::EBADF));
                }
                return match kind {
                    // In-memory RamFS/tmpfs regular file: `readahead` is an infallible no-op.
                    3 => Some(Ok(0)),
                    // Disk/other regular readable VFS file: fall through to `sys_readahead`
                    // so disk readahead executes outside the `files_ptr` spinlock.
                    0 => None,
                    _ => Some(Err(SyscallError::EINVAL)),
                };
            }
            if let Ok(flags) = fd_obj.status_flags() {
                if (flags & O_ACCMODE) == O_WRONLY_U32 {
                    return Some(Err(SyscallError::EBADF));
                }
            }
            if fd_obj.as_any().is::<SocketFile>()
                || fd_obj.as_any().is::<UnixSocketFile>()
                || fd_obj.as_any().is::<NetlinkSocketFile>()
                || fd_obj.as_any().is::<PacketSocketFile>()
                || fd_obj.as_any().is::<super::vsock_sock::VsockSocketFile>()
                || fd_obj.as_any().is::<crate::process::ConsoleFile>()
            {
                return Some(Err(SyscallError::EINVAL));
            }
            let st = match fd_obj.try_stat_fast()? {
                Ok(st) => st,
                Err(e) => return Some(Err(e)),
            };
            if (st.mode & S_IFMT) != S_IFREG {
                Some(Err(SyscallError::EINVAL))
            } else {
                None
            }
        })
    }
}

/// Fast-leaf `close_range(first, last, flags)` (436) operating directly on
/// `files_ptr` and `cap_ptr`.
///
/// - Any empty range (`!has_any_fd_in_range(lo, hi)`) for `flags == 0` or
///   `CLOSE_RANGE_CLOEXEC` returns `Ok(0)` immediately — even for wide ranges
///   (`span >= 32`) or while unrelated epoll watches are active.
/// - Non-empty small ranges (`flags == 0`, `span < 32`, no active epoll watches)
///   close descriptors directly under `files_ptr` / `(files_ptr, cap_ptr)`.
#[inline(never)]
pub(super) fn sys_close_range_fast_on_cpu(
    tgid: ProcessId,
    first: u32,
    last: u32,
    flags: u32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if (flags != 0 && flags != CLOSE_RANGE_CLOEXEC) || files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if first > last {
        return Some(Err(SyscallError::EINVAL));
    }
    if first > i32::MAX as u32 {
        return Some(Ok(0));
    }
    let lo = first as i32;
    let hi = last.min(i32::MAX as u32) as i32;
    let span = (hi - lo) as usize;
    if flags == CLOSE_RANGE_CLOEXEC || span >= 32 || crate::epoll::has_active_watches() {
        let has_any = unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                files.has_any_fd_in_range(lo, hi)
            })
        };
        return if has_any { None } else { Some(Ok(0)) };
    }
    if span < 8 {
        let mut removed =
            [const { core::mem::MaybeUninit::<crate::process::FileDescriptor>::uninit() }; 8];
        let (count, resume_fd) = unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                files.remove_fd_range_no_cap_fast(lo, hi, &mut removed)
            })
        };
        let posix_locks_active = has_active_posix_locks();
        for slot in removed.iter_mut().take(count) {
            // SAFETY: `remove_fd_range_no_cap_fast` initialized `removed[..count]`.
            let desc = unsafe { slot.assume_init_read() };
            if posix_locks_active {
                release_posix_locks_for_closed_fd(tgid, &desc);
            }
            drop(desc);
        }
        let Some(next_fd) = resume_fd else {
            return Some(Ok(0));
        };
        let mut cap_removed: [Option<crate::process::FileDescriptor>; 8] = [const { None }; 8];
        let mut cap_count = 0usize;
        unsafe {
            crate::process::with_files_and_cap_ptrs_locked(
                files_ptr,
                cap_ptr,
                |files, cap_table| {
                    for fd in next_fd..=hi {
                        if let Ok(desc) = files.remove_fd_fast(fd, cap_table) {
                            cap_removed[cap_count] = Some(desc);
                            cap_count += 1;
                        }
                    }
                },
            );
        }
        let posix_locks_active = has_active_posix_locks();
        for slot in cap_removed.iter_mut().take(cap_count) {
            if let Some(desc) = slot.take() {
                if posix_locks_active {
                    release_posix_locks_for_closed_fd(tgid, &desc);
                }
                drop(desc);
            }
        }
        return Some(Ok(0));
    }
    let mut removed: [Option<crate::process::FileDescriptor>; 32] = [const { None }; 32];
    let mut count = 0usize;
    unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            for fd in lo..=hi {
                if let Ok(desc) = files.remove_fd_fast(fd, cap_table) {
                    removed[count] = Some(desc);
                    count += 1;
                }
            }
        });
    }
    let posix_locks_active = has_active_posix_locks();
    for slot in removed.iter_mut().take(count) {
        if let Some(desc) = slot.take() {
            if posix_locks_active {
                release_posix_locks_for_closed_fd(tgid, &desc);
            }
            drop(desc);
        }
    }
    Some(Ok(0))
}

/// Fast-leaf `sendfile(out_fd, in_fd, offset_ptr, count)` (40) for `<= 4 KiB`
/// transfers between leaf-safe RamFS regular files or from RamFS into a ready pipe.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_sendfile_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    out_fd: i32,
    in_fd: i32,
    offset_ptr: *mut i64,
    count: usize,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if files_ptr == 0
        || out_fd < 0
        || in_fd < 0
        || count == 0
        || count > 4096
        || offset_ptr.is_null()
    {
        return None;
    }
    let mut off_raw = [0u8; 8];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut off_raw, offset_ptr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let off_signed = i64::from_ne_bytes(off_raw);
    if off_signed < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let user_off = off_signed as u64;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let in_desc = files.get_fd_direct(in_fd)?;
            let out_desc = files.get_fd_direct(out_fd)?;
            let in_flags = in_desc.status_flags().ok()?;
            let out_flags = out_desc.status_flags().ok()?;
            if let Err(e) = check_fd_access(in_flags, true, false) {
                return Some(Err(e));
            }
            if let Err(e) = check_fd_access(out_flags, false, true) {
                return Some(Err(e));
            }
            if (out_flags & O_APPEND_FLAG) != 0 {
                return Some(Err(SyscallError::EINVAL));
            }
            if out_desc.pipe_is_read_end() == Some(false) {
                if let Some(res) = out_desc.try_write_pipe_from_fn(count, &mut |dst| {
                    in_desc.try_pread_fast_uninit(user_off, dst)
                }) {
                    return Some(res);
                }
            }
            let n = match in_desc.try_pread_fast_uninit(user_off, &mut stack[..count])? {
                Ok(n) => n.min(count),
                Err(e) => return Some(Err(e)),
            };
            if n == 0 {
                return Some(Ok((0usize, 0u64)));
            }
            // SAFETY: `try_pread_fast_uninit` initialized `stack[..n]`.
            // lint-repr-c-copy: allow (raw initialized byte buffer)
            let bytes = core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n);
            if let Some(res) = out_desc.try_write_pipe_fast(bytes) {
                return Some(res);
            }
            match out_desc.try_write_fast(bytes)? {
                Ok(w) => Some(Ok((w, 0u64))),
                Err(e) => Some(Err(e)),
            }
        })
    }?;
    match step {
        Ok((written, pipe_id)) => {
            if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
            } else if pipe_id == 0 && written > 0 {
                crate::bdi_flush::balance_dirty_pages();
            }
            let next_off = user_off.saturating_add(written as u64);
            if next_off > i64::MAX as u64 {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                offset_ptr as *mut u8,
                &(next_off as i64).to_ne_bytes(),
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `copy_file_range(fd_in, off_in, fd_out, off_out, len, 0)` (326)
/// for `<= 4 KiB` copies between leaf-safe RamFS regular files with explicit offsets.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_copy_file_range_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd_in: i32,
    off_in_ptr: *mut i64,
    fd_out: i32,
    off_out_ptr: *mut i64,
    len: usize,
    flags: u32,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if flags != 0
        || files_ptr == 0
        || fd_in < 0
        || fd_out < 0
        || len == 0
        || len > 4096
        || off_in_ptr.is_null()
        || off_out_ptr.is_null()
    {
        return None;
    }
    let mut off_in_raw = [0u8; 8];
    if crate::usercopy::copy_from_user_safe_on_cpu(
        cpu,
        pid,
        &mut off_in_raw,
        off_in_ptr as *const u8,
    )
    .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let off_in_signed = i64::from_ne_bytes(off_in_raw);
    if off_in_signed < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let off_in = off_in_signed as u64;
    let mut off_out_raw = [0u8; 8];
    if crate::usercopy::copy_from_user_safe_on_cpu(
        cpu,
        pid,
        &mut off_out_raw,
        off_out_ptr as *const u8,
    )
    .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let off_out_signed = i64::from_ne_bytes(off_out_raw);
    if off_out_signed < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let off_out = off_out_signed as u64;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let in_desc = files.get_fd_direct(fd_in)?;
            let out_desc = files.get_fd_direct(fd_out)?;
            let in_id = in_desc.try_inode_identity_fast()?;
            let out_id = out_desc.try_inode_identity_fast()?;
            let in_flags = in_desc.status_flags().ok()?;
            let out_flags = out_desc.status_flags().ok()?;
            if let Err(e) = check_fd_access(in_flags, true, false) {
                return Some(Err(e));
            }
            if let Err(e) = check_fd_access(out_flags, false, true) {
                return Some(Err(e));
            }
            if (out_flags & O_APPEND_FLAG) != 0 {
                return Some(Err(SyscallError::EBADF));
            }
            let n = match in_desc.try_pread_fast_uninit(off_in, &mut stack[..len])? {
                Ok(n) => n.min(len),
                Err(e) => return Some(Err(e)),
            };
            if n == 0 {
                // Fall back to `sys_copy_file_range` so `out_desc` writability /
                // file-type checks still run on EOF copies.
                return None;
            }
            if in_id == out_id && ranges_overlap(off_in, off_out, n as u64) {
                return Some(Err(SyscallError::EINVAL));
            }
            if off_out
                .checked_add(n as u64)
                .is_none_or(|e| e > i64::MAX as u64)
            {
                return Some(Err(SyscallError::EFBIG));
            }
            if off_in
                .checked_add(n as u64)
                .is_none_or(|e| e > i64::MAX as u64)
            {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            // SAFETY: `try_pread_fast_uninit` initialized `stack[..n]`.
            // lint-repr-c-copy: allow (raw initialized byte buffer)
            let bytes = core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n);
            out_desc.try_pwrite_fast(off_out, bytes, true)
        })
    }?;
    match step {
        Ok(written) => {
            if written > 0 {
                crate::bdi_flush::balance_dirty_pages();
            }
            let next_in = off_in.saturating_add(written as u64);
            let next_out = off_out.saturating_add(written as u64);
            if next_in > i64::MAX as u64 || next_out > i64::MAX as u64 {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                off_in_ptr as *mut u8,
                &(next_in as i64).to_ne_bytes(),
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                off_out_ptr as *mut u8,
                &(next_out as i64).to_ne_bytes(),
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `splice(fd_in, off_in, fd_out, off_out, len, flags)` (275) for
/// `<= 4 KiB` non-blocking file->pipe transfers with zero-intermediate-copy
/// direct ring fill when contiguous space is available.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_splice_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd_in: i32,
    off_in_ptr: *mut i64,
    fd_out: i32,
    off_out_ptr: *mut i64,
    len: usize,
    flags: u32,
) -> Option<SyscallResult> {
    if validate_splice_flags(flags).is_err()
        || files_ptr == 0
        || fd_in < 0
        || fd_out < 0
        || len == 0
        || len > 4096
        || off_in_ptr.is_null()
        || !off_out_ptr.is_null()
    {
        return None;
    }
    let mut off_raw = [0u8; 8];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut off_raw, off_in_ptr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let off_signed = i64::from_ne_bytes(off_raw);
    if off_signed < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let off_in = off_signed as u64;
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let in_desc = files.get_fd_direct(fd_in)?;
            let out_desc = files.get_fd_direct(fd_out)?;
            if out_desc.pipe_is_read_end() != Some(false) {
                return None;
            }
            if let Some(res) = out_desc
                .try_write_pipe_from_fn(len, &mut |dst| in_desc.try_pread_fast_uninit(off_in, dst))
            {
                return Some(res);
            }
            let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
            let n = match in_desc.try_pread_fast_uninit(off_in, &mut stack[..len])? {
                Ok(n) => n.min(len),
                Err(e) => return Some(Err(e)),
            };
            if n == 0 {
                return Some(Ok((0usize, 0u64)));
            }
            // SAFETY: `try_pread_fast_uninit` initialized `stack[..n]`.
            // lint-repr-c-copy: allow (raw initialized byte buffer)
            let bytes = core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n);
            out_desc.try_write_pipe_fast(bytes)
        })
    }?;
    match step {
        Ok((written, pipe_id)) => {
            if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
            }
            let next_off = off_in.saturating_add(written as u64);
            if next_off > i64::MAX as u64 {
                return Some(Err(SyscallError::EOVERFLOW));
            }
            let next_bytes = (next_off as i64).to_ne_bytes();
            if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                off_in_ptr as *mut u8,
                &next_bytes,
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `tee(fd_in, fd_out, len, flags)` (276) for `<= 4 KiB` non-blocking
/// pipe-to-pipe duplication with zero-intermediate-copy direct ring fill.
#[inline(never)]
pub(super) fn sys_tee_fast_on_cpu(
    files_ptr: usize,
    fd_in: i32,
    fd_out: i32,
    len: usize,
    flags: u32,
) -> Option<SyscallResult> {
    if validate_splice_flags(flags).is_err()
        || files_ptr == 0
        || fd_in < 0
        || fd_out < 0
        || len == 0
        || len > 4096
    {
        return None;
    }
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let in_desc = files.get_fd_direct(fd_in)?;
            let out_desc = files.get_fd_direct(fd_out)?;
            let in_pipe = in_desc.pipe_id()?;
            let out_pipe = out_desc.pipe_id()?;
            if in_pipe == out_pipe {
                return Some(Err(SyscallError::EINVAL));
            }
            if let Some(res) = out_desc
                .try_write_pipe_from_fn(len, &mut |dst| in_desc.try_peek_pipe_fast_uninit(dst))
            {
                return Some(res);
            }
            let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
            let n = match in_desc.try_peek_pipe_fast_uninit(&mut stack[..len])? {
                Ok(n) => n.min(len),
                Err(e) => return Some(Err(e)),
            };
            if n == 0 {
                return Some(Ok((0usize, 0u64)));
            }
            // SAFETY: `try_peek_pipe_fast_uninit` initialized `stack[..n]`.
            // lint-repr-c-copy: allow (raw initialized byte buffer)
            let bytes = core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n);
            out_desc.try_write_pipe_fast(bytes)
        })
    }?;
    match step {
        Ok((written, pipe_id)) => {
            if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `vmsplice(fd, iov, nr_segs, flags)` (278) for `1..=8` iovecs
/// totaling `<= 4 KiB` written into a pipe without heap allocations.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_vmsplice_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    iov_ptr: *const u8,
    nr_segs: usize,
    flags: u32,
) -> Option<SyscallResult> {
    if validate_splice_flags(flags).is_err()
        || files_ptr == 0
        || fd < 0
        || nr_segs == 0
        || nr_segs > 8
        || iov_ptr.is_null()
    {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let off = if nr_segs == 1 {
        match crate::usercopy::copy_from_user_single_iov_uninit_on_cpu(
            cpu, pid, iov_ptr, &mut stack,
        ) {
            Ok(Some(len)) => len,
            Ok(None) | Err(()) => return None,
        }
    } else {
        match crate::usercopy::copy_from_user_iov_array_uninit_on_cpu(
            cpu, pid, iov_ptr, nr_segs, &mut stack,
        ) {
            Ok(Some(len)) => len,
            Ok(None) | Err(()) => return None,
        }
    };
    if off == 0 {
        return Some(Ok(0));
    }
    // SAFETY: `copy_from_user_uninit` initialized `stack[..off]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), off) };
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(fd)?;
            if desc.pipe_is_read_end() != Some(false) {
                return None;
            }
            desc.try_write_pipe_fast(bytes)
        })
    }?;
    match step {
        Ok((written, pipe_id)) => {
            if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// fadvise64(221) - predeclare an access pattern for file data.
pub(super) fn sys_fadvise64(fd: i32, offset: i64, len: i64, advice: i32) -> SyscallResult {
    const POSIX_FADV_NOREUSE: i32 = 5;
    const S_IFMT: u32 = 0o170000;
    const S_IFIFO: u32 = 0o010000;
    const S_IFSOCK: u32 = 0o140000;

    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if offset < 0 || len < 0 || !(0..=POSIX_FADV_NOREUSE).contains(&advice) {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (file_ops, fast_st) = crate::process::with_process_ref(
        pid,
        |process| -> Result<
            (
                crate::process::FileDescriptor,
                Option<Result<VfsStat, SyscallError>>,
            ),
            SyscallError,
        > {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            if fd_obj.as_any().is::<SocketFile>()
                || fd_obj.as_any().is::<UnixSocketFile>()
                || fd_obj.as_any().is::<NetlinkSocketFile>()
                || fd_obj.as_any().is::<PacketSocketFile>()
                || fd_obj.as_any().is::<super::vsock_sock::VsockSocketFile>()
            {
                return Err(SyscallError::ESPIPE);
            }
            let fast_st = fd_obj.try_stat_fast();
            let cloned = fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)?;
            Ok((cloned, fast_st))
        },
    )
    .ok_or(SyscallError::ESRCH)??;
    let st = match fast_st {
        Some(res) => res?,
        None => file_ops.stat()?,
    };
    let ftype = st.mode & S_IFMT;
    if ftype == S_IFIFO || ftype == S_IFSOCK {
        return Err(SyscallError::ESPIPE);
    }
    file_ops.fadvise(offset as u64, len as u64, advice)?;
    Ok(0)
}

/// readahead(187) - initiate file readahead into page cache.
pub(super) fn sys_readahead(fd: i32, offset: i64, count: usize) -> SyscallResult {
    const O_ACCMODE: u32 = 0o3;
    const O_WRONLY_U32: u32 = 0o1;
    const S_IFMT: u32 = 0o170000;
    const S_IFREG: u32 = 0o100000;

    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (file_ops, fast_st) = crate::process::with_process_ref(
        pid,
        |process| -> Result<
            (
                crate::process::FileDescriptor,
                Option<Result<VfsStat, SyscallError>>,
            ),
            SyscallError,
        > {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            if let Ok(flags) = fd_obj.status_flags() {
                if (flags & O_ACCMODE) == O_WRONLY_U32 {
                    return Err(SyscallError::EBADF);
                }
            }
            if fd_obj.as_any().is::<SocketFile>()
                || fd_obj.as_any().is::<UnixSocketFile>()
                || fd_obj.as_any().is::<NetlinkSocketFile>()
                || fd_obj.as_any().is::<PacketSocketFile>()
                || fd_obj.as_any().is::<super::vsock_sock::VsockSocketFile>()
                || fd_obj.as_any().is::<crate::process::ConsoleFile>()
            {
                return Err(SyscallError::EINVAL);
            }
            let fast_st = fd_obj.try_stat_fast();
            let cloned = fd_obj.try_clone_box().map_err(|_| SyscallError::ENOMEM)?;
            Ok((cloned, fast_st))
        },
    )
    .ok_or(SyscallError::ESRCH)??;
    let st = match fast_st {
        Some(res) => res?,
        None => file_ops.stat()?,
    };
    if (st.mode & S_IFMT) != S_IFREG {
        return Err(SyscallError::EINVAL);
    }
    file_ops.readahead(offset as u64, count)?;
    Ok(0)
}

/// sys_chmod - 修改文件权限
///
/// 当前VFS不支持chmod操作。
///
/// sys_chmod(90) - N2.3: wired to VFS setattr + LSM hook_file_chmod.
pub(super) fn sys_chmod(path: *const u8, mode: u32) -> SyscallResult {
    sys_fchmodat2(AT_FDCWD, path, mode, 0)
}

/// sys_fchmod(91) - N2.3: wired to VFS setattr + LSM hook_file_chmod.
pub(super) fn sys_fchmod(fd: i32, mode: u32) -> SyscallResult {
    let ext = get_vfs_extended_callbacks()?;
    (ext.fchmod)(fd, mode)?;
    Ok(0)
}

/// sys_fchmodat(268) - 3-arg Linux syscall (dirfd, path, mode).
pub(super) fn sys_fchmodat(dirfd: i32, path: *const u8, mode: u32) -> SyscallResult {
    sys_fchmodat2(dirfd, path, mode, 0)
}

/// sys_fchmodat2(452) - 4-arg Linux syscall supporting AT_SYMLINK_NOFOLLOW.
pub(super) fn sys_fchmodat2(dirfd: i32, path: *const u8, mode: u32, flags: i32) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    if flags & !AT_SYMLINK_NOFOLLOW != 0 {
        return Err(SyscallError::EINVAL);
    }
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let nofollow = (flags & AT_SYMLINK_NOFOLLOW) != 0;
    if dirfd == AT_FDCWD && lsm::is_permissive_noop() {
        if let (Some(cb), Some(pid)) = (get_vfs_fast_abs_callbacks(), current_pid()) {
            let cpu = cpu_local::current_cpu_id();
            if let Some(slot) = crate::process::try_borrow_fast_leaf_slot_on_cpu(cpu, pid) {
                if slot.root_abs_fast() {
                    let euid_egid = slot.euid_egid();
                    if slot.verify_seqlock() {
                        let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
                        match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
                            Ok(Some(slice)) if !slice.is_empty() && slice[0] == b'/' => {
                                let path_str = core::str::from_utf8(slice)
                                    .map_err(|_| SyscallError::EINVAL)?;
                                if (cb.fast_chmod_abs)(
                                    path_str,
                                    mode,
                                    nofollow,
                                    euid_egid as u32,
                                    (euid_egid >> 32) as u32,
                                    slot.event_seq,
                                )?
                                .is_some()
                                {
                                    return Ok(0);
                                }
                            }
                            Ok(_) => {}
                            Err(()) => return Err(SyscallError::EFAULT),
                        }
                    }
                }
            }
        }
    }
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(path, |path_str| {
        (ext.chmod_at)(dirfd, path_str, mode, nofollow)?;
        Ok(0)
    })
}

/// sys_umask - 设置文件创建掩码
/// Fast-leaf `umask(mask)` using the lock-free per-CPU PCB pointer.
#[inline]
pub(super) fn sys_umask_fast_on_cpu(cpu: usize, pid: ProcessId, mask: u32) -> SyscallResult {
    let masked = (mask & 0o777) as u16;
    let old = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        proc.fs.set_umask(masked)
    })
    .ok_or(SyscallError::ESRCH)?;
    Ok(old as usize)
}

pub(super) fn sys_umask(mask: u32, entry_proc: Option<&ProcessArc>) -> SyscallResult {
    let masked = (mask & 0o777) as u16;
    let old = if let Some(proc_arc) = entry_proc {
        proc_arc.lock().fs.set_umask(masked)
    } else {
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        crate::process::with_process_ref(pid, |p| p.lock().fs.set_umask(masked))
            .ok_or(SyscallError::ESRCH)?
    };
    Ok(old as usize)
}

/// sys_getdents64 - 读取目录项
pub(super) fn linux_dirent64_record_len(entry: &DirEntry) -> Result<usize, SyscallError> {
    let reclen = LINUX_DIRENT64_NAME_OFFSET
        .checked_add(entry.name.len())
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_add(7))
        .map(|value| value & !7)
        .ok_or(SyscallError::EINVAL)?;
    if reclen > u16::MAX as usize {
        return Err(SyscallError::EINVAL);
    }
    Ok(reclen)
}

pub(super) fn serialize_dirent_prefix(
    entries: &[DirEntry],
    wire: &mut [u8],
) -> Result<usize, SyscallError> {
    let mut written = 0usize;
    for entry in entries {
        let name = entry.name.as_bytes();
        let reclen = linux_dirent64_record_len(entry)?;
        let next = written.checked_add(reclen).ok_or(SyscallError::EINVAL)?;
        if next > wire.len() {
            break;
        }
        let d_type = match entry.file_type {
            FileType::Regular => 8,
            FileType::Directory => 4,
            FileType::CharDevice => 2,
            FileType::BlockDevice => 6,
            FileType::Symlink => 10,
            FileType::Fifo => 1,
            FileType::Socket => 12,
        };
        let record = &mut wire[written..next];
        record[0..8].copy_from_slice(&entry.ino.to_ne_bytes());
        // d_off is an opaque filesystem resume cookie.
        record[8..16].copy_from_slice(&entry.next_cookie.to_ne_bytes());
        record[16..18].copy_from_slice(&(reclen as u16).to_ne_bytes());
        record[18] = d_type;
        let name_start = LINUX_DIRENT64_NAME_OFFSET;
        record[name_start..name_start + name.len()].copy_from_slice(name);
        record[name_start + name.len()] = 0;
        written = next;
    }
    Ok(written)
}

pub(super) fn copy_dirents_to_user(
    dirp: *mut u8,
    count: usize,
    entries: &[DirEntry],
) -> Result<usize, SyscallError> {
    let mut total = 0usize;
    let mut included = 0usize;
    for entry in entries {
        let next = total
            .checked_add(linux_dirent64_record_len(entry)?)
            .ok_or(SyscallError::EINVAL)?;
        if next > count {
            break;
        }
        total = next;
        included += 1;
    }
    if total == 0 {
        return Ok(0);
    }

    // One zeroed wire buffer and one fault-tolerant copyout: directory offset
    // publication remains entirely after this operation in the VFS callback.
    // Use a zero-allocation stack buffer for the common <= 2 KiB case.
    if total <= 2048 {
        let mut stack = [0u8; 2048];
        let written = serialize_dirent_prefix(&entries[..included], &mut stack[..total])?;
        copy_to_user(dirp, &stack[..written])?;
        return Ok(written);
    }
    let mut wire = try_admitted_zeroed_io_buffer(total)?;

    let written = serialize_dirent_prefix(&entries[..included], &mut wire)?;

    copy_to_user(dirp, &wire)?;
    Ok(written)
}

#[cfg(test)]
mod getdents_cookie_tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn serializes_non_unit_resume_cookies_across_calls() {
        let entries = [
            DirEntry {
                name: "first".into(),
                ino: 11,
                file_type: FileType::Regular,
                next_cookie: 0x1_0000,
            },
            DirEntry {
                name: "second".into(),
                ino: 12,
                file_type: FileType::Directory,
                next_cookie: 0x7fff_1234,
            },
        ];
        let first_len = linux_dirent64_record_len(&entries[0]).unwrap();
        let mut first_call = vec![0u8; first_len];
        assert_eq!(
            serialize_dirent_prefix(&entries, &mut first_call).unwrap(),
            first_len
        );
        assert_eq!(
            i64::from_ne_bytes(first_call[8..16].try_into().unwrap()),
            entries[0].next_cookie
        );

        let second_len = linux_dirent64_record_len(&entries[1]).unwrap();
        let mut second_call = vec![0u8; second_len];
        assert_eq!(
            serialize_dirent_prefix(&entries[1..], &mut second_call).unwrap(),
            second_len
        );
        assert_eq!(
            i64::from_ne_bytes(second_call[8..16].try_into().unwrap()),
            entries[1].next_cookie
        );
        assert!(i64::try_from(usize::MAX).is_err());
    }
}

pub(super) fn sys_getdents64_with_cgroup(
    fd: i32,
    dirp: *mut u8,
    count: usize,
    vfs_cg: u64,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if dirp.is_null() || count == 0 {
        return Err(SyscallError::EINVAL);
    }

    let budget = count.min(MAX_RW_SIZE);
    let vfs_guard = crate::cgroup::VfsDirBudgetGuard::charge(vfs_cg, budget);
    let budget = vfs_guard.granted();

    let readdir_fn = get_vfs_readdir_callback().ok_or(SyscallError::ENOSYS)?;
    readdir_fn(fd, budget, dirp, copy_dirents_to_user)
}

pub(super) fn sys_getdents64(
    fd: i32,
    dirp: *mut u8,
    count: usize,
    fast_cache: Option<&crate::process::SyscallEntryFastCache>,
) -> SyscallResult {
    let vfs_cg = match fast_cache {
        Some(cache) => cache.cgroup_id,
        None => crate::process::current_cgroup_id().unwrap_or(0),
    };
    sys_getdents64_with_cgroup(fd, dirp, count, vfs_cg)
}

/// chown(92) - change file ownership (N2.3: VFS setattr + LSM hook_file_chown).
pub(super) fn sys_chown(path: *const u8, uid: u32, gid: u32) -> Result<usize, SyscallError> {
    sys_fchownat(AT_FDCWD, path, uid, gid, 0)
}

/// fchown(93) - change file ownership by fd.
pub(super) fn sys_fchown(fd: i32, uid: u32, gid: u32) -> Result<usize, SyscallError> {
    let ext = get_vfs_extended_callbacks()?;
    (ext.fchown)(fd, uid, gid)?;
    Ok(0)
}

/// lchown(94) - change symlink ownership (don't follow final symlink).
pub(super) fn sys_lchown(path: *const u8, uid: u32, gid: u32) -> Result<usize, SyscallError> {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    sys_fchownat(AT_FDCWD, path, uid, gid, AT_SYMLINK_NOFOLLOW)
}

/// fchownat(260) - change ownership relative to directory fd.
pub(super) fn sys_fchownat(
    dirfd: i32,
    path: *const u8,
    uid: u32,
    gid: u32,
    flags: i32,
) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    const AT_EMPTY_PATH: i32 = 0x1000;
    if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let path_bytes = crate::usercopy::copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
    let path_str = core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?;
    let ext = get_vfs_extended_callbacks()?;
    (ext.chown_at)(
        dirfd,
        path_str,
        uid,
        gid,
        flags & AT_SYMLINK_NOFOLLOW != 0,
        flags & AT_EMPTY_PATH != 0,
    )?;
    Ok(0)
}

/// truncate(76) - truncate a regular file by path.
pub(super) fn sys_truncate(path: *const u8, length: i64) -> SyscallResult {
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    if length < 0 {
        return Err(SyscallError::EINVAL);
    }
    let path_bytes = crate::usercopy::copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
    let path_str = core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?;
    let ext = get_vfs_extended_callbacks()?;
    (ext.truncate_path)(path_str, length as u64)?;
    Ok(0)
}

/// fchdir(81) - change current working directory by open directory fd.
pub(super) fn sys_fchdir(fd: i32) -> SyscallResult {
    let ext = get_vfs_extended_callbacks()?;
    (ext.fchdir)(fd)?;
    Ok(0)
}

/// mkdirat(258) - create directory relative to directory fd.
pub(super) fn sys_mkdirat(dirfd: i32, path: *const u8, mode: u32) -> SyscallResult {
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let path_bytes = crate::usercopy::copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
    let path_str = core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?;
    let ext = get_vfs_extended_callbacks()?;
    (ext.create_at)(dirfd, path_str, 0o040000 | (mode & 0o7777))?;
    Ok(0)
}

/// mknod(133) - create special or regular file (supports S_IFIFO and S_IFREG).
pub(super) fn sys_mknod(path: *const u8, mode: u32, dev: u64) -> SyscallResult {
    sys_mknodat(AT_FDCWD, path, mode, dev)
}

/// mknodat(259) - create special or regular file relative to directory fd.
pub(super) fn sys_mknodat(dirfd: i32, path: *const u8, mode: u32, dev: u64) -> SyscallResult {
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ftype = mode & 0o170000;
    let is_char_dev = match ftype {
        0 | 0o100000 | 0o010000 | 0o140000 => false, // S_IFREG (or 0 => S_IFREG), S_IFIFO, or S_IFSOCK
        0o020000 => {
            // S_IFCHR requires CAP_MKNOD (bit 27) in root user namespace (or CapRights::ADMIN).
            // Checking CAP_MKNOD directly ensures dropping CAP_MKNOD revokes mknod even for euid 0.
            let allowed = current_pid()
                .and_then(get_process)
                .map(|p| {
                    let proc = p.lock();
                    proc.user_ns.is_root()
                        && (proc.has_cap_rights(cap::CapRights::ADMIN)
                            || proc.try_credentials_read().is_some_and(|c| c.has_cap(27)))
                })
                .unwrap_or(false);
            if !allowed {
                return Err(SyscallError::EPERM);
            }
            true
        }
        0o060000 => {
            // S_IFBLK requires host root and custom block device nodes remain unsupported.
            if !crate::current_is_host_root() {
                return Err(SyscallError::EPERM);
            }
            return Err(SyscallError::EOPNOTSUPP);
        }
        _ => return Err(SyscallError::EINVAL),
    };
    let path_bytes = crate::usercopy::copy_user_cstring(path).map_err(|_| SyscallError::EFAULT)?;
    let path_str = core::str::from_utf8(&path_bytes).map_err(|_| SyscallError::EINVAL)?;
    let ext = get_vfs_extended_callbacks()?;
    if is_char_dev {
        (ext.mknod_at)(dirfd, path_str, mode, dev)?;
    } else {
        (ext.create_at)(dirfd, path_str, mode)?;
    }
    Ok(0)
}

/// unlinkat(263) - remove file or empty directory (with AT_REMOVEDIR).
pub(super) fn sys_unlinkat(dirfd: i32, path: *const u8, flags: i32) -> SyscallResult {
    const AT_REMOVEDIR: i32 = 0x200;
    if flags & !AT_REMOVEDIR != 0 {
        return Err(SyscallError::EINVAL);
    }
    if path.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let must_dir = Some(flags & AT_REMOVEDIR != 0);
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(path, |path_str| {
        (ext.unlink_at)(dirfd, path_str, must_dir)?;
        Ok(0)
    })
}

/// symlinkat(266) - create symbolic link at (newdirfd, linkpath) pointing to target.
pub(super) fn sys_symlinkat(
    target: *const u8,
    newdirfd: i32,
    linkpath: *const u8,
) -> SyscallResult {
    if target.is_null() || linkpath.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let target_bytes =
        crate::usercopy::copy_user_cstring(target).map_err(|_| SyscallError::EFAULT)?;
    let target_str = core::str::from_utf8(&target_bytes).map_err(|_| SyscallError::EINVAL)?;
    let link_bytes =
        crate::usercopy::copy_user_cstring(linkpath).map_err(|_| SyscallError::EFAULT)?;
    let link_str = core::str::from_utf8(&link_bytes).map_err(|_| SyscallError::EINVAL)?;
    let ext = get_vfs_extended_callbacks()?;
    (ext.symlink_at)(target_str, newdirfd, link_str)?;
    Ok(0)
}

/// readlinkat(267) - read symbolic link target relative to directory fd.
pub(super) fn sys_readlinkat(
    dirfd: i32,
    path: *const u8,
    buf: *mut u8,
    bufsiz: usize,
) -> SyscallResult {
    if path.is_null() || buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    // Linux readlink(2)/readlinkat(2) treat bufsiz as signed `ssize_t`: <= 0 is EINVAL.
    if (bufsiz as isize) <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let ext = get_vfs_extended_callbacks()?;
    // Single user-path fetch, single VFS traversal, single LSM check: targets
    // < 256 bytes stay completely on the stack (`Ok(copied)`); longer targets
    // return `Err(target)` using the already-resolved inode.
    const SMALL_LINK_BUF: usize = 256;
    let mut small = [0u8; SMALL_LINK_BUF];
    let probe_len = bufsiz.min(SMALL_LINK_BUF);
    match with_user_path_str(path, |path_str| {
        (ext.readlink_at_into)(dirfd, path_str, &mut small[..probe_len])
    })? {
        Ok(copied) => {
            if copied > 0 {
                crate::usercopy::copy_to_user_safe(buf, &small[..copied])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(copied)
        }
        Err(target) => {
            let copy_len = target.len().min(bufsiz);
            if copy_len > 0 {
                crate::usercopy::copy_to_user_safe(buf, &target.as_bytes()[..copy_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(copy_len)
        }
    }
}

/// faccessat(269) - 3-arg Linux syscall (dirfd, path, mode).
pub(super) fn sys_faccessat(dirfd: i32, path: *const u8, mode: i32) -> SyscallResult {
    sys_faccessat2(dirfd, path, mode, 0)
}

/// faccessat2(439) - check access permissions with AT_SYMLINK_NOFOLLOW / AT_EACCESS.
pub(super) fn sys_faccessat2(dirfd: i32, path: *const u8, mode: i32, flags: i32) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    const AT_EACCESS: i32 = 0x200;
    if mode & !7 != 0 || flags & !(AT_SYMLINK_NOFOLLOW | AT_EACCESS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(path, |path_str| {
        (ext.access_at)(dirfd, path_str, mode, flags)?;
        Ok(0)
    })
}

/// Parse one Linux `struct timespec` (16 bytes) for `utimensat(2)`.
pub(super) fn parse_utime_spec(sec: i64, nsec: i64) -> Result<VfsUtimeSpec, SyscallError> {
    const UTIME_NOW: i64 = 0x3fff_ffff;
    const UTIME_OMIT: i64 = 0x3fff_fffe;
    if nsec == UTIME_OMIT {
        Ok(VfsUtimeSpec::Omit)
    } else if nsec == UTIME_NOW {
        Ok(VfsUtimeSpec::Now)
    } else if (0..1_000_000_000).contains(&nsec) {
        Ok(VfsUtimeSpec::Set { sec, nsec })
    } else {
        Err(SyscallError::EINVAL)
    }
}

/// utimensat(280) - update file timestamps with nanosecond precision.
///
/// Linux `futimens(fd, times)` invokes `utimensat(fd, NULL, times, 0)`.
pub(super) fn sys_utimensat(
    dirfd: i32,
    path: *const u8,
    times: *const u8,
    flags: i32,
) -> SyscallResult {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    if flags & !AT_SYMLINK_NOFOLLOW != 0 {
        return Err(SyscallError::EINVAL);
    }
    if path.is_null() && (flags & AT_SYMLINK_NOFOLLOW != 0) {
        return Err(SyscallError::EINVAL);
    }
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 32];
        crate::usercopy::copy_from_user_safe(&mut raw, times).map_err(|_| SyscallError::EFAULT)?;
        let a_sec = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let a_nsec = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let m_sec = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        let m_nsec = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        (
            parse_utime_spec(a_sec, a_nsec)?,
            parse_utime_spec(m_sec, m_nsec)?,
        )
    };
    let ext = get_vfs_extended_callbacks()?;
    if path.is_null() {
        (ext.utimens_at)(dirfd, None, atime, mtime, flags & AT_SYMLINK_NOFOLLOW != 0)?;
        Ok(0)
    } else {
        with_user_path_str(path, |path_str| {
            (ext.utimens_at)(
                dirfd,
                Some(path_str),
                atime,
                mtime,
                flags & AT_SYMLINK_NOFOLLOW != 0,
            )?;
            Ok(0)
        })
    }
}

/// utime(132) - change file last access and modification times (second precision).
pub(super) fn sys_utime(filename: *const u8, times: *const u8) -> SyscallResult {
    if filename.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 16];
        crate::usercopy::copy_from_user_safe(&mut raw, times).map_err(|_| SyscallError::EFAULT)?;
        let actime = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let modtime = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        (
            VfsUtimeSpec::Set {
                sec: actime,
                nsec: 0,
            },
            VfsUtimeSpec::Set {
                sec: modtime,
                nsec: 0,
            },
        )
    };
    let ext = get_vfs_extended_callbacks()?;
    with_user_path_str(filename, |path_str| {
        (ext.utimens_at)(AT_FDCWD, Some(path_str), atime, mtime, false)?;
        Ok(0)
    })
}

/// utimes(235) - change file last access and modification times (microsecond precision).
pub(super) fn sys_utimes(filename: *const u8, times: *const u8) -> SyscallResult {
    if filename.is_null() {
        return Err(SyscallError::EFAULT);
    }
    sys_futimesat(AT_FDCWD, filename, times)
}

/// futimesat(261) - change timestamps of a file relative to a directory FD (microsecond precision).
pub(super) fn sys_futimesat(dirfd: i32, pathname: *const u8, times: *const u8) -> SyscallResult {
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 32];
        crate::usercopy::copy_from_user_safe(&mut raw, times).map_err(|_| SyscallError::EFAULT)?;
        let a_sec = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let a_usec = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let m_sec = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        let m_usec = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        if !(0..1_000_000).contains(&a_usec) || !(0..1_000_000).contains(&m_usec) {
            return Err(SyscallError::EINVAL);
        }
        (
            VfsUtimeSpec::Set {
                sec: a_sec,
                nsec: a_usec * 1_000,
            },
            VfsUtimeSpec::Set {
                sec: m_sec,
                nsec: m_usec * 1_000,
            },
        )
    };
    let ext = get_vfs_extended_callbacks()?;
    if pathname.is_null() {
        (ext.utimens_at)(dirfd, None, atime, mtime, false)?;
        Ok(0)
    } else {
        with_user_path_str(pathname, |path_str| {
            (ext.utimens_at)(dirfd, Some(path_str), atime, mtime, false)?;
            Ok(0)
        })
    }
}

/// statfs(137) - get filesystem statistics by path (120-byte Linux struct statfs).
pub(super) fn sys_statfs(path: *const u8, buf: *mut u8) -> SyscallResult {
    if path.is_null() || buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ext = get_vfs_extended_callbacks()?;
    let st = with_user_path_str(path, |path_str| (ext.statfs)(path_str))?;
    let wire = st.to_le_bytes();
    crate::usercopy::copy_to_user_safe(buf, &wire).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// fstatfs(138) - get filesystem statistics by open file descriptor.
pub(super) fn sys_fstatfs(fd: i32, buf: *mut u8) -> SyscallResult {
    if buf.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let ext = get_vfs_extended_callbacks()?;
    let st = (ext.fstatfs)(fd)?;
    let wire = st.to_le_bytes();
    crate::usercopy::copy_to_user_safe(buf, &wire).map_err(|_| SyscallError::EFAULT)?;
    Ok(0)
}

/// Fast-leaf `close(fd)` using the per-CPU `FilesTable -> CapTable` path for
/// both cap-free and cap-bearing FDs, including when epoll instances are active
/// (checking `poll_arm().wait_key()` and `files.has_fd_with_wait_key` directly
/// under `files_ptr` without taking `Process.lock()`).
#[inline(never)]
pub(super) fn sys_close_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    tgid: ProcessId,
    fd: i32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let epoll_active = crate::epoll::has_active_watches();
    if files_ptr != 0 && cap_ptr != 0 {
        // `with_files_and_cap_ptrs_locked` acquires ONLY `files_ptr` (borrowing
        // `&CapTable` without locking it unless `desc.cap_id().is_some()`), so
        // taking this branch first handles BOTH cap-free and cap-bearing FDs
        // under a single `files_ptr` lock instead of locking `files_ptr` twice.
        let fast_res = unsafe {
            crate::process::with_files_and_cap_ptrs_locked(
                files_ptr,
                cap_ptr,
                |files, cap_table| {
                    let removed = files.remove_fd_fast(fd, cap_table)?;
                    let detach = if epoll_active {
                        let arm = removed.poll_arm();
                        if let Some(wk) = arm.wait_key() {
                            let write_end = arm.is_write_end();
                            if !files.has_fd_with_wait_key(wk, write_end) {
                                Some((wk, write_end))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    Ok((removed, detach))
                },
            )
        };
        return match fast_res {
            Ok((removed, detach_info)) => {
                if let Some((wk, write_end)) = detach_info {
                    crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
                }
                release_posix_locks_for_closed_fd(tgid, &removed);
                drop(removed);
                Some(Ok(0))
            }
            Err(e) => Some(Err(e)),
        };
    }
    if !epoll_active && files_ptr != 0 {
        let no_cap = unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                files.remove_fd_no_cap_fast(fd)
            })
        };
        if let Some(res) = no_cap {
            return match res {
                Ok(removed) => {
                    release_posix_locks_for_closed_fd(tgid, &removed);
                    drop(removed);
                    Some(Ok(0))
                }
                Err(e) => Some(Err(e)),
            };
        }
    }
    let outcome = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let Some(removed) = proc.remove_fd(fd) else {
            return Err(SyscallError::EBADF);
        };
        let owner_tgid = proc.tgid;
        let detach = if epoll_active {
            let arm = removed.poll_arm();
            if let Some(wk) = arm.wait_key() {
                let write_end = arm.is_write_end();
                if !proc.has_fd_with_wait_key(wk, write_end) {
                    Some((owner_tgid, wk, write_end))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        Ok((removed, detach, owner_tgid))
    })?;
    match outcome {
        Ok((removed, detach_info, owner_tgid)) => {
            if let Some((tgid, wk, write_end)) = detach_info {
                crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
            }
            release_posix_locks_for_closed_fd(owner_tgid, &removed);
            drop(removed);
            Some(Ok(0))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `dup(oldfd)` using the pre-validated `FilesTable -> CapTable` pointers.
#[inline(never)]
pub(super) fn sys_dup_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    oldfd: i32,
    rlim_nofile_cur: u32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if oldfd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    if files_ptr != 0 && cap_ptr != 0 {
        let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
        let fast_res = unsafe {
            crate::process::with_files_and_cap_ptrs_locked(
                files_ptr,
                cap_ptr,
                |files, cap_table| files.dup_fast(oldfd, limit, cap_table, &mut rejected_fd),
            )
        };
        if rejected_fd.is_some() {
            drop(rejected_fd);
        }
        return Some(fast_res.map(|n| n as usize));
    }
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let res = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let newfd = proc.dup_fd_from_with_cloexec(oldfd, 0, false, &mut rejected_fd)?;
        Ok(newfd as usize)
    })?;
    drop(rejected_fd);
    Some(res)
}

/// Fast-leaf `dup` with `O_CLOEXEC` (used by self-target `pidfd_getfd`).
#[inline(never)]
pub(super) fn sys_dup_cloexec_fast_on_cpu(
    _cpu: usize,
    _pid: ProcessId,
    oldfd: i32,
    rlim_nofile_cur: u32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if oldfd < 0 || files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let fast_res = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            files.dup_cloexec_fast(oldfd, limit, cap_table, &mut rejected_fd)
        })
    };
    if rejected_fd.is_some() {
        drop(rejected_fd);
    }
    Some(fast_res.map(|n| n as usize))
}

/// Fast-leaf `dup2(oldfd, newfd)` / `dup3(oldfd, newfd, flags)` using the pre-validated
/// `FilesTable -> CapTable` pointers for non-displacing dups.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_dup_target_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    oldfd: i32,
    newfd: i32,
    flags: i32,
    is_dup3: bool,
    rlim_nofile_cur: u32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    const O_CLOEXEC: i32 = 0x80000;
    if oldfd < 0 || newfd < 0 || newfd >= crate::process::MAX_FD {
        return Some(Err(SyscallError::EBADF));
    }
    if is_dup3 {
        if oldfd == newfd {
            return Some(Err(SyscallError::EINVAL));
        }
        if flags & !O_CLOEXEC != 0 {
            return Some(Err(SyscallError::EINVAL));
        }
    } else if oldfd == newfd {
        if files_ptr != 0 {
            let res = unsafe {
                crate::process::with_files_ptr_locked(files_ptr, |files| {
                    files.get_fd_direct(oldfd).ok_or(SyscallError::EBADF)?;
                    Ok(newfd as usize)
                })
            };
            return Some(res);
        }
        let res = crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
            files.get_fd_direct(oldfd).ok_or(SyscallError::EBADF)?;
            Ok(newfd as usize)
        })?;
        return Some(res);
    }
    let cloexec = is_dup3 && (flags & O_CLOEXEC) != 0;
    let epoll_active = crate::epoll::has_active_watches();
    if !epoll_active && !has_active_posix_locks() && files_ptr != 0 {
        let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
        let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
        let no_cap_res = unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                files.dup_target_no_cap_fast(oldfd, newfd, cloexec, limit, &mut rejected_fd)
            })
        };
        if rejected_fd.is_some() {
            drop(rejected_fd);
        }
        if let Some(res) = no_cap_res {
            return Some(res.map(|n| n as usize));
        }
        if cap_ptr != 0 {
            let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
            let fast_res = unsafe {
                crate::process::with_files_and_cap_ptrs_locked(
                    files_ptr,
                    cap_ptr,
                    |files, cap_table| {
                        files.dup_target_fast(
                            oldfd,
                            newfd,
                            cloexec,
                            limit,
                            cap_table,
                            &mut rejected_fd,
                        )
                    },
                )
            };
            if rejected_fd.is_some() {
                drop(rejected_fd);
            }
            if let Some(res) = fast_res {
                return Some(res.map(|n| n as usize));
            }
        }
    }
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let outcome = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let displaced =
            proc.dup_fd_replace_with_cloexec(oldfd, newfd, cloexec, &mut rejected_fd)?;
        let owner_tgid = proc.tgid;
        let detach = if epoll_active {
            displaced.as_ref().and_then(|d| {
                let arm = d.poll_arm();
                let wk = arm.wait_key()?;
                let write_end = arm.is_write_end();
                (!proc.has_fd_with_wait_key(wk, write_end)).then_some((owner_tgid, wk, write_end))
            })
        } else {
            None
        };
        Ok((displaced, detach, owner_tgid))
    })?;
    drop(rejected_fd);
    match outcome {
        Ok((old_fd_entry, detach_info, owner_tgid)) => {
            if let Some((tgid, wk, write_end)) = detach_info {
                crate::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
            }
            if let Some(ref displaced) = old_fd_entry {
                release_posix_locks_for_closed_fd(owner_tgid, displaced);
            }
            drop(old_fd_entry);
            Some(Ok(newfd as usize))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `getdents64(fd, dirp, count)` for root-cgroup in-memory directories
/// (`RamFs`): serializes `linux_dirent64` directly under `files_ptr` lock with
/// zero `Arc<Inode>` / `Arc<SharedOffset>` clone/drop and zero VFS callback hop.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_getdents64_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    dirp: *mut u8,
    count: usize,
    vfs_cg: u64,
    files_ptr: usize,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if dirp.is_null() || count == 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if vfs_cg != 0 || files_ptr == 0 {
        return None;
    }
    const FAST_WIRE_CAP: usize = 4096;
    let fast_cap = count.min(FAST_WIRE_CAP);
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); FAST_WIRE_CAP];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_getdents64_fast(&mut stack[..fast_cap])
        })
    }?;
    match step {
        Ok((written, old_offset)) => {
            if written == 0 {
                return Some(Ok(0));
            }
            // SAFETY: `try_getdents64_fast` initialized `stack[..written]`.
            // lint-repr-c-copy: allow (raw initialized linux_dirent64 wire buffer)
            let bytes =
                unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), written) };
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, dirp, bytes).is_err() {
                unsafe {
                    crate::process::with_files_ptr_locked(files_ptr, |files| {
                        if let Some(fd_ref) = files.get_fd_direct(fd) {
                            fd_ref.try_rollback_read_offset(old_offset);
                        }
                    });
                }
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(written))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf legacy `getdents(fd, dirp, count)` (syscall 78) for root-cgroup
/// in-memory directories (`RamFs`): looks up the directory under `files_ptr`,
/// serializes `struct linux_dirent` on stack, and holds the shared directory
/// offset locked through `copy_to_user_safe_on_cpu` so the offset advances
/// strictly after copyout succeeds (safe across shared `fork()`/`dup()` FDs).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_getdents_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    dirp: *mut u8,
    count: usize,
    vfs_cg: u64,
    files_ptr: usize,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if dirp.is_null() || count == 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if vfs_cg != 0 || files_ptr == 0 {
        return None;
    }
    const FAST_WIRE_CAP: usize = 4096;
    let fast_cap = count.min(FAST_WIRE_CAP);
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); FAST_WIRE_CAP];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_getdents_legacy_fast(&mut stack[..fast_cap])
        })
    };
    if let Some(res) = step {
        return match res {
            Ok((written, old_offset)) => {
                if written == 0 {
                    return Some(Ok(0));
                }
                // SAFETY: `try_getdents_legacy_fast` initialized `stack[..written]`.
                // lint-repr-c-copy: allow (raw initialized linux_dirent wire buffer)
                let bytes =
                    unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), written) };
                if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, dirp, bytes).is_err() {
                    unsafe {
                        crate::process::with_files_ptr_locked(files_ptr, |files| {
                            if let Some(fd_ref) = files.get_fd_direct(fd) {
                                fd_ref.try_rollback_read_offset(old_offset);
                            }
                        });
                    }
                    return Some(Err(SyscallError::EFAULT));
                }
                Some(Ok(written))
            }
            Err(e) => Some(Err(e)),
        };
    }
    let cb = get_vfs_modern_mount_callbacks().ok()?;
    (cb.readdir_legacy_fast)(cpu, pid, files_ptr, fd, count, dirp)
}

/// Fast-leaf `fstat(fd, statbuf)` for leaf-safe descriptors.
/// Writes directly into a single stack `VfsStat` via `try_stat_into_fast`,
/// eliminating intermediate `Stat` + `Option<Result<VfsStat>>` `memcpy` copies.
#[inline(never)]
pub(super) fn sys_fstat_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    statbuf: *mut VfsStat,
    is_root_user_ns: bool,
) -> Option<SyscallResult> {
    if statbuf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return None;
    }
    let mut stat = VfsStat {
        dev: 0,
        ino: 0,
        nlink: 0,
        mode: 0,
        uid: 0,
        gid: 0,
        pad0: 0,
        rdev: 0,
        size: 0,
        blksize: 0,
        blocks: 0,
        atime_sec: 0,
        atime_nsec: 0,
        mtime_sec: 0,
        mtime_nsec: 0,
        ctime_sec: 0,
        ctime_nsec: 0,
        unused0: 0,
        unused1: 0,
        unused2: 0,
    };
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_stat_into_fast(&mut stat)
        })
    }?;
    match step {
        Ok(()) => Some(
            copy_vfs_stat_to_user_on_cpu(cpu, pid, statbuf, &stat, is_root_user_ns).map(|()| 0),
        ),
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `fstatfs(fd, buf)` for leaf-safe descriptors.
#[inline(never)]
pub(super) fn sys_fstatfs_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *mut u8,
) -> Option<SyscallResult> {
    if buf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let step = crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
        let Some(fd_ref) = files.get_fd_direct(fd) else {
            return Some(Err(SyscallError::EBADF));
        };
        fd_ref.try_statfs_fast()
    })??;
    match step {
        Ok(st) => {
            let wire = st.to_le_bytes();
            Some(
                crate::usercopy::copy_to_user_safe(buf, &wire)
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT),
            )
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `pread64(fd, buf, count, offset)` for `<= 4 KiB` leaf-safe RamFS files
/// with zero pre-zeroing and zero `IoScratchBuffer` return-by-value copy.
#[inline(never)]
pub(super) fn sys_pread64_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    buf: *mut u8,
    count: usize,
    offset: i64,
) -> Option<SyscallResult> {
    if fd < 0 || offset < 0 || count == 0 || count > 4096 || files_ptr == 0 {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_pread_fast_uninit(offset as u64, &mut stack[..count])
        })
    }?;
    match step {
        Ok(n) => {
            let n = n.min(count);
            if n > 0 {
                // SAFETY: `try_pread_fast_uninit` initialized `stack[..n]`.
                // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
                let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes).is_err() {
                    return Some(Err(SyscallError::EFAULT));
                }
            }
            Some(Ok(n))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `pwrite64(fd, buf, count, offset)` for `<= 4 KiB` leaf-safe RamFS files.
#[inline(never)]
pub(super) fn sys_pwrite64_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    buf: *const u8,
    count: usize,
    offset: i64,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if fd < 0 || offset < 0 || count == 0 || count > 4096 || files_ptr == 0 {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..count], buf).is_err() {
        return None;
    }
    // SAFETY: `copy_from_user_uninit_on_cpu` initialized `stack[..count]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), count) };
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_pwrite_fast(offset as u64, bytes, false)
        })
    }?;
    if matches!(step, Ok(n) if n > 0) {
        crate::bdi_flush::balance_dirty_pages();
    }
    Some(step)
}

/// Fast-leaf `newfstatat(fd, "", statbuf, AT_EMPTY_PATH)` (musl `fstat()`!).
/// Performs `path[0] == 0` verification and 144B `VfsStat` copyout under ONE
/// single `UserCopyScope` (`1× STAC` + `1× CLAC`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_fstat_empty_path_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    path: *const u8,
    statbuf: *mut VfsStat,
    is_root_user_ns: bool,
) -> Option<SyscallResult> {
    if path.is_null() || statbuf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if fd < 0 || files_ptr == 0 || !is_root_user_ns {
        let mut first = [0u8; 1];
        if copy_from_user(&mut first, path).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        if first[0] != 0 {
            return None;
        }
        return sys_fstat_fast_on_cpu(cpu, pid, files_ptr, fd, statbuf, is_root_user_ns);
    }
    // Look up `fd` first; if absent, return `None` so slow path checks whether
    // `path` is absolute (ignoring bad `dirfd`) vs empty (`EBADF`).
    let mut stat = VfsStat {
        dev: 0,
        ino: 0,
        nlink: 0,
        mode: 0,
        uid: 0,
        gid: 0,
        pad0: 0,
        rdev: 0,
        size: 0,
        blksize: 0,
        blocks: 0,
        atime_sec: 0,
        atime_nsec: 0,
        mtime_sec: 0,
        mtime_nsec: 0,
        ctime_sec: 0,
        ctime_nsec: 0,
        unused0: 0,
        unused1: 0,
        unused2: 0,
    };
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let fd_ref = files.get_fd_direct(fd)?;
            fd_ref.try_stat_into_fast(&mut stat)
        })
    }?;
    if step.is_err() {
        return None;
    }
    // lint-repr-c-copy: allow (no-padding: VfsStat is 144 bytes, align 8, all gaps explicit fields)
    let raw = unsafe {
        core::slice::from_raw_parts(
            &stat as *const VfsStat as *const u8,
            mem::size_of::<VfsStat>(),
        )
    };
    match crate::usercopy::check_empty_path_and_copy_to_user_on_cpu(
        cpu,
        pid,
        path,
        statbuf as *mut u8,
        raw,
    ) {
        Ok(true) => Some(Ok(0)),
        Ok(false) => None,
        Err(()) => Some(Err(SyscallError::EFAULT)),
    }
}

/// Fast-leaf `preadv(fd, iov, iovcnt, pos_l, pos_h)` (295) / `preadv2` (327) for
/// `1..=8` iovecs totaling `<= 4 KiB` on leaf-safe RamFS regular files.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_preadv_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    iov_ptr: *const Iovec,
    iovcnt: i32,
    pos_l: u64,
    pos_h: u64,
    rwf_flags: u32,
) -> Option<SyscallResult> {
    if rwf_flags != 0 {
        return None;
    }
    let offset = preadv_pos_from_hilo(pos_l, pos_h);
    if fd < 0 || offset < 0 || iovcnt <= 0 || iovcnt > 8 || iov_ptr.is_null() {
        return None;
    }
    let cnt = iovcnt as usize;
    let mut raw_iovs = [core::mem::MaybeUninit::<u8>::uninit(); 8 * 16];
    if crate::usercopy::copy_from_user_uninit_on_cpu(
        cpu,
        pid,
        &mut raw_iovs[..cnt * 16],
        iov_ptr as *const u8,
    )
    .is_err()
    {
        return None;
    }
    let mut iovs = [(0usize, 0usize); 8];
    let mut seg_cnt = 0usize;
    let mut total = 0usize;
    let raw_ptr = raw_iovs.as_ptr().cast::<u8>();
    for i in 0..cnt {
        // SAFETY: `copy_from_user_uninit_on_cpu` initialized `raw_iovs[..cnt * 16]`.
        let base = unsafe { core::ptr::read_unaligned(raw_ptr.add(i * 16).cast::<usize>()) };
        let len = unsafe { core::ptr::read_unaligned(raw_ptr.add(i * 16 + 8).cast::<usize>()) };
        if (len as isize) < 0 {
            return None;
        }
        if len == 0 {
            continue;
        }
        total = total.checked_add(len)?;
        if total > 4096 {
            return None;
        }
        if seg_cnt > 0 && iovs[seg_cnt - 1].0.wrapping_add(iovs[seg_cnt - 1].1) == base {
            iovs[seg_cnt - 1].1 += len;
        } else {
            iovs[seg_cnt] = (base, len);
            seg_cnt += 1;
        }
    }
    if total == 0 {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let step = if files_ptr != 0 {
        unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                let Some(fd_ref) = files.get_fd_direct(fd) else {
                    return Some(Err(SyscallError::EBADF));
                };
                fd_ref.try_pread_fast_uninit(offset as u64, &mut stack[..total])
            })
        }?
    } else {
        crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_pread_fast_uninit(offset as u64, &mut stack[..total])
        })??
    };
    match step {
        Ok(n) => {
            let n = n.min(total);
            if n > 0 {
                // SAFETY: `try_pread_fast_uninit` initialized `stack[..n]`.
                // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
                let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                let copy_res = if seg_cnt == 1 {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, iovs[0].0 as *mut u8, bytes)
                } else {
                    crate::usercopy::copy_to_user_iov_on_cpu(cpu, pid, &iovs[..seg_cnt], bytes)
                };
                if copy_res.is_err() {
                    return Some(Err(SyscallError::EFAULT));
                }
            }
            Some(Ok(n))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `pwritev(fd, iov, iovcnt, pos_l, pos_h)` (296) / `pwritev2` (328) for
/// `1..=8` iovecs totaling `<= 4 KiB` on leaf-safe RamFS regular files.
/// Musl `pwrite()` calls `SYS_pwritev2` (328) with `RWF_NOAPPEND = 0x20`!
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_pwritev_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    fd: i32,
    iov_ptr: *const Iovec,
    iovcnt: i32,
    pos_l: u64,
    pos_h: u64,
    rwf_flags: u32,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    const RWF_NOAPPEND: u32 = 0x20;
    if (rwf_flags & !RWF_NOAPPEND) != 0 {
        return None;
    }
    let noappend = (rwf_flags & RWF_NOAPPEND) != 0;
    let offset = preadv_pos_from_hilo(pos_l, pos_h);
    if fd < 0 || offset < 0 || iovcnt <= 0 || iovcnt > 8 || iov_ptr.is_null() {
        return None;
    }
    let cnt = iovcnt as usize;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let Ok(Some(off)) = crate::usercopy::copy_from_user_iov_array_uninit_on_cpu(
        cpu,
        pid,
        iov_ptr as *const u8,
        cnt,
        &mut stack,
    ) else {
        return None;
    };
    if off == 0 {
        return None;
    }
    // SAFETY: `copy_from_user_uninit` initialized `stack[..off]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), off) };
    let step = if files_ptr != 0 {
        unsafe {
            crate::process::with_files_ptr_locked(files_ptr, |files| {
                let Some(fd_ref) = files.get_fd_direct(fd) else {
                    return Some(Err(SyscallError::EBADF));
                };
                fd_ref.try_pwrite_fast(offset as u64, bytes, noappend)
            })
        }?
    } else {
        crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_pwrite_fast(offset as u64, bytes, noappend)
        })??
    };
    Some(step)
}

/// Fast-leaf `read(fd, buf, count)` for `<= 4 KiB` strictly non-blocking leaf-safe
/// RamFS regular files, ready pipes, ready `eventfd`s, and ready `signalfd`s.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_read_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *mut u8,
    count: usize,
    files_ptr: usize,
    cap_ptr: usize,
    tg_ptr: usize,
) -> Option<SyscallResult> {
    if fd < 0 || count == 0 {
        return None;
    }
    if count > 4096 {
        if count <= crate::unix_socket::UNIX_MAX_MSG_BYTES {
            let slot = crate::process::try_current_fast_leaf_slot()?;
            let net_ns_id = cap::NamespaceId(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            return sys_recvfrom_unix_fast_on_cpu(
                cpu, pid, files_ptr, cap_ptr, net_ns_id, fd, buf, count, 0,
            );
        }
        return None;
    }
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if count <= 64 {
        return sys_read_fast_small_on_cpu(cpu, pid, fd, buf, count, files_ptr, cap_ptr);
    }
    if count < 256 {
        return sys_read_fast_medium_on_cpu(cpu, pid, fd, buf, count, files_ptr, cap_ptr, tg_ptr);
    }
    // Lean RamFS + ready-pipe 256B..=4KiB fast path under ONE `FilesTable` lock.
    enum LargeReadFast {
        Leaf(Result<(usize, u64), SyscallError>),
        Pipe(crate::poll::OwnedDirectRw),
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let first_step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let fd_ref = files.get_fd_direct(fd)?;
            if let Some(res) = fd_ref.try_read_fast_uninit(&mut stack[..count]) {
                return Some(LargeReadFast::Leaf(res));
            }
            fd_ref.try_pipe_read_arm().map(LargeReadFast::Pipe)
        })
    };
    if let Some(step) = first_step {
        return match step {
            LargeReadFast::Leaf(Ok((n, old_offset))) => {
                let n = n.min(count);
                if n > 0 {
                    // SAFETY: `try_read_fast_uninit` initialized `stack[..n]`.
                    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
                    let bytes =
                        unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                    if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes).is_err() {
                        unsafe {
                            crate::process::with_files_ptr_locked(files_ptr, |files| {
                                if let Some(fd_ref) = files.get_fd_direct(fd) {
                                    fd_ref.try_rollback_read_offset(old_offset);
                                }
                            });
                        }
                        return Some(Err(SyscallError::EFAULT));
                    }
                }
                Some(Ok(n))
            }
            LargeReadFast::Leaf(Err(e)) => Some(Err(e)),
            LargeReadFast::Pipe(direct) => direct
                .try_read_nonblock_commit(&mut stack[..count], &mut |bytes| {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                        .map_err(|_| SyscallError::EFAULT)
                })
                .map(|r| r.map(|n| n.min(count))),
        };
    }
    sys_read_fast_large_nonleaf_on_cpu(cpu, pid, fd, buf, &mut stack[..count], files_ptr, cap_ptr)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sys_read_fast_large_nonleaf_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *mut u8,
    stack: &mut [core::mem::MaybeUninit<u8>],
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    let count = stack.len();
    enum ReadFastKind {
        LeafFile(crate::poll::OwnedDirectRw),
        PipeReady(crate::poll::OwnedDirectRw),
        EventFdClaimed {
            val: u64,
            efd_id: u64,
            wake: Option<(Arc<crate::event_fd::EventFdInstance>, bool, bool)>,
        },
        EventFd(Result<Arc<crate::event_fd::EventFdInstance>, SyscallError>),
    }
    let kind = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_ref = files.get_fd_direct(fd)?;
            if let Some(arm) = fd_ref.try_pipe_read_arm() {
                return Some(ReadFastKind::PipeReady(arm));
            }
            if fd_ref.is_leaf_safe_direct_rw() {
                return fd_ref.direct_rw_arm().map(ReadFastKind::LeafFile);
            }
            if let Some(efd_file) = fd_ref.as_any().downcast_ref::<EventFdFile>() {
                let efd_id = efd_file.eventfd_id;
                let rights = match cap_table.with_entry(efd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                }) {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => return Some(ReadFastKind::EventFd(Err(e))),
                    Err(_) => return Some(ReadFastKind::EventFd(Err(SyscallError::EBADF))),
                };
                if !rights.contains(cap::CapRights::READ) {
                    return Some(ReadFastKind::EventFd(Err(SyscallError::EACCES)));
                }
                if let Some(efd) = efd_file.cached_ref() {
                    return match efd.try_claim_u64_in_lock()? {
                        Ok((val, rx_w, tx_w)) => Some(ReadFastKind::EventFdClaimed {
                            val,
                            efd_id,
                            wake: (rx_w || tx_w)
                                .then(|| (efd_file.upgrade_cached().unwrap(), rx_w, tx_w)),
                        }),
                        Err(e) => Some(ReadFastKind::EventFd(Err(e))),
                    };
                }
                return Some(ReadFastKind::EventFd(
                    crate::event_fd::get_eventfd(efd_id).ok_or(SyscallError::EBADF),
                ));
            }
            None
        })
    }?;
    match kind {
        ReadFastKind::LeafFile(direct) => {
            let res = direct
                .read_uninit_with_commit(stack, &mut |bytes| {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                        .map_err(|_| SyscallError::EFAULT)
                })
                .map(|n| n.min(count));
            Some(res)
        }
        ReadFastKind::PipeReady(direct) => direct
            .try_read_nonblock_commit(stack, &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
            .map(|r| r.map(|n| n.min(count))),
        ReadFastKind::EventFdClaimed { val, efd_id, wake } => {
            let bytes = val.to_ne_bytes();
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &bytes).is_err() {
                if let Some((efd, _, _)) = wake {
                    efd.rollback_read_u64(val);
                } else if let Some(efd) = crate::event_fd::get_eventfd(efd_id) {
                    efd.rollback_read_u64(val);
                }
                return Some(Err(SyscallError::EFAULT));
            }
            if let Some((efd, rx_w, tx_w)) = wake {
                efd.finish_read_wakes(rx_w, tx_w);
            }
            if crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::EventFd(efd_id));
            }
            Some(Ok(8))
        }
        ReadFastKind::EventFd(efd_res) => {
            let efd = match efd_res {
                Ok(e) => e,
                Err(e) => return Some(Err(e)),
            };
            efd.try_read_nonblock_with_commit(count, &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
        }
    }
}

/// Medium-stack (256B) specialization of `sys_read_fast_on_cpu` for `65..256`
/// (including 128-byte `signalfd` reads) avoiding a 4 KiB stack frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sys_read_fast_medium_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *mut u8,
    count: usize,
    files_ptr: usize,
    cap_ptr: usize,
    tg_ptr: usize,
) -> Option<SyscallResult> {
    enum ReadMediumKind {
        LeafFileDone(Result<(usize, u64), SyscallError>),
        PipeReady(crate::poll::OwnedDirectRw),
        SignalFdDirect {
            sfd_id: u64,
            mask: u64,
            nonblock: bool,
        },
        SignalFd(Result<Arc<crate::event_fd::SignalFdInstance>, SyscallError>),
        EventFdClaimed {
            val: u64,
            efd_id: u64,
            wake: Option<(Arc<crate::event_fd::EventFdInstance>, bool, bool)>,
        },
        EventFd(Result<Arc<crate::event_fd::EventFdInstance>, SyscallError>),
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let kind = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_ref = files.get_fd_direct(fd)?;
            if let Some(res) = fd_ref.try_read_fast_uninit(&mut stack[..count]) {
                return Some(ReadMediumKind::LeafFileDone(res));
            }
            if let Some(arm) = fd_ref.try_pipe_read_arm() {
                return Some(ReadMediumKind::PipeReady(arm));
            }
            let any = fd_ref.as_any();
            if count >= crate::event_fd::SIGNALFD_SIGINFO_SIZE {
                if let Some(sfd_file) = any.downcast_ref::<SignalFdFile>() {
                    let sfd_id = sfd_file.signalfd_id;
                    let rights = match cap_table.with_entry(sfd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::SignalFd(id) if id == sfd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    }) {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => return Some(ReadMediumKind::SignalFd(Err(e))),
                        Err(_) => return Some(ReadMediumKind::SignalFd(Err(SyscallError::EBADF))),
                    };
                    if !rights.contains(cap::CapRights::READ) {
                        return Some(ReadMediumKind::SignalFd(Err(SyscallError::EACCES)));
                    }
                    if tg_ptr != 0 {
                        if let Some(sfd) = sfd_file.cached_ref() {
                            if sfd.is_closed() {
                                return Some(ReadMediumKind::SignalFd(Err(SyscallError::EBADF)));
                            }
                            return Some(ReadMediumKind::SignalFdDirect {
                                sfd_id,
                                mask: sfd.mask(),
                                nonblock: sfd.is_nonblock(),
                            });
                        }
                    }
                    return Some(ReadMediumKind::SignalFd(
                        sfd_file
                            .upgrade_cached()
                            .or_else(|| crate::event_fd::get_signalfd(sfd_id))
                            .ok_or(SyscallError::EBADF),
                    ));
                }
            }
            if let Some(efd_file) = any.downcast_ref::<EventFdFile>() {
                let efd_id = efd_file.eventfd_id;
                let rights = match cap_table.with_entry(efd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                }) {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => return Some(ReadMediumKind::EventFd(Err(e))),
                    Err(_) => return Some(ReadMediumKind::EventFd(Err(SyscallError::EBADF))),
                };
                if !rights.contains(cap::CapRights::READ) {
                    return Some(ReadMediumKind::EventFd(Err(SyscallError::EACCES)));
                }
                if let Some(efd) = efd_file.cached_ref() {
                    return match efd.try_claim_u64_in_lock()? {
                        Ok((val, rx_w, tx_w)) => Some(ReadMediumKind::EventFdClaimed {
                            val,
                            efd_id,
                            wake: (rx_w || tx_w)
                                .then(|| (efd_file.upgrade_cached().unwrap(), rx_w, tx_w)),
                        }),
                        Err(e) => Some(ReadMediumKind::EventFd(Err(e))),
                    };
                }
                return Some(ReadMediumKind::EventFd(
                    crate::event_fd::get_eventfd(efd_id).ok_or(SyscallError::EBADF),
                ));
            }
            None
        })
    }?;
    match kind {
        ReadMediumKind::LeafFileDone(Ok((n, old_offset))) => {
            let n = n.min(count);
            if n > 0 {
                // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
                let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes).is_err() {
                    unsafe {
                        crate::process::with_files_ptr_locked(files_ptr, |files| {
                            if let Some(fd_ref) = files.get_fd_direct(fd) {
                                fd_ref.try_rollback_read_offset(old_offset);
                            }
                        });
                    }
                    return Some(Err(SyscallError::EFAULT));
                }
            }
            Some(Ok(n))
        }
        ReadMediumKind::LeafFileDone(Err(e)) => Some(Err(e)),
        ReadMediumKind::PipeReady(direct) => direct
            .try_read_nonblock_commit(&mut stack[..count], &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
            .map(|r| r.map(|n| n.min(count))),
        ReadMediumKind::SignalFdDirect {
            sfd_id,
            mask,
            nonblock,
        } => {
            let tg = unsafe { &*(tg_ptr as *const crate::process::ThreadGroup) };
            let Some((sig, entry, more_matching)) = tg.claim_lowest_shared_entry(mask) else {
                if nonblock {
                    return Some(Err(SyscallError::EAGAIN));
                }
                return None;
            };
            let mut wire = [0u8; crate::event_fd::SIGNALFD_SIGINFO_SIZE];
            crate::event_fd::encode_signalfd_siginfo(sig, entry.info(), &mut wire);
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &wire).is_err() {
                tg.requeue_shared_front(sig, entry, false);
                if let Some(sfd) = crate::event_fd::get_signalfd(sfd_id) {
                    sfd.finish_read_fault_wake();
                }
                return Some(Err(SyscallError::EFAULT));
            }
            drop(entry);
            if more_matching {
                if let Some(sfd) = crate::event_fd::get_signalfd(sfd_id) {
                    sfd.finish_read_more_wake();
                }
            }
            Some(Ok(crate::event_fd::SIGNALFD_SIGINFO_SIZE))
        }
        ReadMediumKind::SignalFd(sfd_res) => {
            let sfd = match sfd_res {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            if tg_ptr != 0 {
                let tg = unsafe { &*(tg_ptr as *const crate::process::ThreadGroup) };
                sfd.try_read_one_shared_direct_with_commit(tg, count, &mut |bytes| {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                        .map_err(|_| SyscallError::EFAULT)
                })
            } else {
                sfd.try_read_one_nonblock_with_commit(cpu, pid, count, &mut |bytes| {
                    crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                        .map_err(|_| SyscallError::EFAULT)
                })
            }
        }
        ReadMediumKind::EventFdClaimed { val, efd_id, wake } => {
            let bytes = val.to_ne_bytes();
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &bytes).is_err() {
                if let Some((efd, _, _)) = wake {
                    efd.rollback_read_u64(val);
                } else if let Some(efd) = crate::event_fd::get_eventfd(efd_id) {
                    efd.rollback_read_u64(val);
                }
                return Some(Err(SyscallError::EFAULT));
            }
            if let Some((efd, rx_w, tx_w)) = wake {
                efd.finish_read_wakes(rx_w, tx_w);
            }
            if crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::EventFd(efd_id));
            }
            Some(Ok(8))
        }
        ReadMediumKind::EventFd(efd_res) => {
            let efd = match efd_res {
                Ok(e) => e,
                Err(e) => return Some(Err(e)),
            };
            efd.try_read_nonblock_with_commit(count, &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
        }
    }
}

/// Small-stack (64B) specialization of `sys_read_fast_on_cpu` for `count <= 64`
/// (1-byte pipe RTT, 8-byte eventfd read, small RamFS reads) avoiding a 4 KiB stack frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sys_read_fast_small_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *mut u8,
    count: usize,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    enum ReadSmallKind {
        LeafFileDone(Result<(usize, u64), SyscallError>),
        PipeReady(crate::poll::OwnedDirectRw),
        EventFdClaimed {
            val: u64,
            efd_id: u64,
            wake: Option<(Arc<crate::event_fd::EventFdInstance>, bool, bool)>,
        },
        EventFd(Result<Arc<crate::event_fd::EventFdInstance>, SyscallError>),
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 64];
    let kind = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_ref = files.get_fd_direct(fd)?;
            if let Some(res) = fd_ref.try_read_fast_uninit(&mut stack[..count]) {
                return Some(ReadSmallKind::LeafFileDone(res));
            }
            if let Some(arm) = fd_ref.try_pipe_read_arm() {
                return Some(ReadSmallKind::PipeReady(arm));
            }
            if count >= 8 {
                if let Some(efd_file) = fd_ref.as_any().downcast_ref::<EventFdFile>() {
                    let efd_id = efd_file.eventfd_id;
                    let rights = match cap_table.with_entry(efd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    }) {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => return Some(ReadSmallKind::EventFd(Err(e))),
                        Err(_) => return Some(ReadSmallKind::EventFd(Err(SyscallError::EBADF))),
                    };
                    if !rights.contains(cap::CapRights::READ) {
                        return Some(ReadSmallKind::EventFd(Err(SyscallError::EACCES)));
                    }
                    if let Some(efd) = efd_file.cached_ref() {
                        return match efd.try_claim_u64_in_lock()? {
                            Ok((val, rx_w, tx_w)) => Some(ReadSmallKind::EventFdClaimed {
                                val,
                                efd_id,
                                wake: (rx_w || tx_w)
                                    .then(|| (efd_file.upgrade_cached().unwrap(), rx_w, tx_w)),
                            }),
                            Err(e) => Some(ReadSmallKind::EventFd(Err(e))),
                        };
                    }
                    return Some(ReadSmallKind::EventFd(
                        crate::event_fd::get_eventfd(efd_id).ok_or(SyscallError::EBADF),
                    ));
                }
            }
            None
        })
    }?;
    match kind {
        ReadSmallKind::LeafFileDone(Ok((n, old_offset))) => {
            let n = n.min(count);
            if n > 0 {
                // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
                let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
                if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes).is_err() {
                    unsafe {
                        crate::process::with_files_ptr_locked(files_ptr, |files| {
                            if let Some(fd_ref) = files.get_fd_direct(fd) {
                                fd_ref.try_rollback_read_offset(old_offset);
                            }
                        });
                    }
                    return Some(Err(SyscallError::EFAULT));
                }
            }
            Some(Ok(n))
        }
        ReadSmallKind::LeafFileDone(Err(e)) => Some(Err(e)),
        ReadSmallKind::PipeReady(direct) => direct
            .try_read_nonblock_commit(&mut stack[..count], &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
            .map(|r| r.map(|n| n.min(count))),
        ReadSmallKind::EventFdClaimed { val, efd_id, wake } => {
            let bytes = val.to_ne_bytes();
            if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, &bytes).is_err() {
                if let Some((efd, _, _)) = wake {
                    efd.rollback_read_u64(val);
                } else if let Some(efd) = crate::event_fd::get_eventfd(efd_id) {
                    efd.rollback_read_u64(val);
                }
                return Some(Err(SyscallError::EFAULT));
            }
            if let Some((efd, rx_w, tx_w)) = wake {
                efd.finish_read_wakes(rx_w, tx_w);
            }
            if crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::EventFd(efd_id));
            }
            Some(Ok(8))
        }
        ReadSmallKind::EventFd(efd_res) => {
            let efd = match efd_res {
                Ok(e) => e,
                Err(e) => return Some(Err(e)),
            };
            efd.try_read_nonblock_with_commit(count, &mut |bytes| {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, bytes)
                    .map_err(|_| SyscallError::EFAULT)
            })
        }
    }
}

/// Fast-leaf `write(fd, buf, count)` for `<= 4 KiB` leaf-safe RamFS regular files,
/// ready pipes (zero-blocking, non-broken), and ready `eventfd`s (single `FilesTable` lock).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_write_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *const u8,
    count: usize,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if fd < 0 || count == 0 {
        return None;
    }
    if count > 4096 {
        if count <= crate::unix_socket::UNIX_MAX_MSG_BYTES {
            let slot = crate::process::try_current_fast_leaf_slot()?;
            let net_ns_id = cap::NamespaceId(slot.net_ns_id());
            if !slot.verify_seqlock() {
                return None;
            }
            return sys_sendto_unix_fast_on_cpu(
                cpu, pid, files_ptr, cap_ptr, net_ns_id, fd, buf, count, 0,
            );
        }
        return None;
    }
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if count <= 64 {
        return sys_write_fast_small_on_cpu(cpu, pid, fd, buf, count, files_ptr, cap_ptr);
    }
    // Stage user bytes first; on fault return `None` so slow path checks EBADF before EFAULT.
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..count], buf).is_err() {
        return None;
    }
    // SAFETY: `copy_from_user_uninit_on_cpu` initialized `stack[..count]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), count) };
    // Lean RamFS + ready-pipe fast path under ONE `FilesTable` lock (zero
    // second lock, zero `Arc<Pipe>` clone/drop for uncontended pipe writes).
    enum LargeWriteFast {
        Leaf(SyscallResult),
        Pipe(Result<(usize, u64), SyscallError>),
    }
    let leaf_step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(LargeWriteFast::Leaf(Err(SyscallError::EBADF)));
            };
            if let Some(res) = fd_ref.try_write_fast(bytes) {
                return Some(LargeWriteFast::Leaf(res));
            }
            fd_ref.try_write_pipe_fast(bytes).map(LargeWriteFast::Pipe)
        })
    };
    if let Some(step) = leaf_step {
        return match step {
            LargeWriteFast::Leaf(res) => Some(res),
            LargeWriteFast::Pipe(Ok((written, pipe_id))) => {
                if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                    crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
                }
                Some(Ok(written))
            }
            LargeWriteFast::Pipe(Err(e)) => Some(Err(e)),
        };
    }
    sys_write_fast_staged(fd, bytes, files_ptr, cap_ptr)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sys_write_fast_small_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    buf: *const u8,
    count: usize,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 64];
    if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..count], buf).is_err() {
        return None;
    }
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), count) };
    sys_write_fast_staged(fd, bytes, files_ptr, cap_ptr)
}

#[inline(always)]
fn sys_write_fast_staged(
    fd: i32,
    bytes: &[u8],
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    let count = bytes.len();
    enum WriteFastStep {
        Done(SyscallResult),
        PipeDone(usize, u64),
        PipeReady(crate::poll::OwnedDirectRw),
        EventFdDone {
            efd_id: u64,
            wake: Option<Arc<crate::event_fd::EventFdInstance>>,
        },
    }
    const POLLOUT: u16 = 0x0004;
    const POLLERR: u16 = 0x0008;
    let step = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(WriteFastStep::Done(Err(SyscallError::EBADF)));
            };
            if let Some(res) = fd_ref.try_write_fast(bytes) {
                return Some(WriteFastStep::Done(res));
            }
            if let Some(res) = fd_ref.try_write_pipe_fast(bytes) {
                return Some(match res {
                    Ok((written, pipe_id)) => WriteFastStep::PipeDone(written, pipe_id),
                    Err(e) => WriteFastStep::Done(Err(e)),
                });
            }
            if let Some(rev) = fd_ref.try_poll_ready_fast(POLLOUT) {
                if (rev & POLLOUT) != 0 && (rev & POLLERR) == 0 {
                    // If the in-lock pipe operation deferred, use the counted
                    // slow path. A raw pipe arm alone cannot prevent EOF.
                    if fd_ref.pipe_id().is_some() {
                        return None;
                    }
                    return fd_ref.direct_rw_arm().map(WriteFastStep::PipeReady);
                }
                return None;
            }
            if count >= 8 {
                if let Some(efd_file) = fd_ref.as_any().downcast_ref::<EventFdFile>() {
                    let efd_id = efd_file.eventfd_id;
                    let rights = match cap_table.with_entry(efd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    }) {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => return Some(WriteFastStep::Done(Err(e))),
                        Err(_) => return Some(WriteFastStep::Done(Err(SyscallError::EBADF))),
                    };
                    if !rights.contains(cap::CapRights::WRITE) {
                        return Some(WriteFastStep::Done(Err(SyscallError::EACCES)));
                    }
                    if let Some(efd) = efd_file.cached_ref() {
                        let add = u64::from_ne_bytes([
                            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                            bytes[7],
                        ]);
                        return match efd.try_write_u64_in_lock(add)? {
                            Ok(has_rx_waiters) => Some(WriteFastStep::EventFdDone {
                                efd_id: if add > 0 { efd_id } else { 0 },
                                wake: has_rx_waiters.then(|| efd_file.upgrade_cached().unwrap()),
                            }),
                            Err(e) => Some(WriteFastStep::Done(Err(e))),
                        };
                    }
                    // Uncached eventfds also need a counted owner outside this lock.
                    return None;
                }
            }
            None
        })
    }?;
    match step {
        WriteFastStep::Done(res) => {
            if matches!(res, Ok(n) if n > 0) {
                crate::bdi_flush::balance_dirty_pages();
            }
            Some(res)
        }
        WriteFastStep::PipeDone(written, pipe_id) => {
            if pipe_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::Pipe(pipe_id));
            }
            Some(Ok(written))
        }
        WriteFastStep::PipeReady(direct) => direct.try_write_nonblock(bytes),
        WriteFastStep::EventFdDone { efd_id, wake } => {
            if let Some(efd) = wake {
                efd.finish_write_rx_wake();
            }
            if efd_id != 0 && crate::wait_key::has_active_waiters() {
                crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::EventFd(efd_id));
            }
            Some(Ok(8))
        }
    }
}

/// Fast-leaf `readv(fd, iov, iovcnt)` for `1..=8` iovecs totaling `<= 4 KiB`
/// on strictly non-blocking leaf-safe RamFS regular files.
#[inline(never)]
pub(super) fn sys_readv_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    iov_ptr: *const Iovec,
    iovcnt: i32,
) -> Option<SyscallResult> {
    if fd < 0 || iovcnt <= 0 || iovcnt > 8 || iov_ptr.is_null() || files_ptr == 0 {
        return None;
    }
    let cnt = iovcnt as usize;
    let mut raw_iovs_uninit = [core::mem::MaybeUninit::<u8>::uninit(); 8 * 16];
    let byte_len = cnt * 16;
    if crate::usercopy::copy_from_user_uninit(
        &mut raw_iovs_uninit[..byte_len],
        iov_ptr as *const u8,
    )
    .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    // SAFETY: `copy_from_user_uninit` initialized `raw_iovs_uninit[..byte_len]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let raw_iovs =
        unsafe { core::slice::from_raw_parts(raw_iovs_uninit.as_ptr().cast::<u8>(), byte_len) };
    let mut iovs = [(0usize, 0usize); 8];
    let mut merged_cnt = 0usize;
    let mut total = 0usize;
    for i in 0..cnt {
        let base = usize::from_ne_bytes(raw_iovs[i * 16..i * 16 + 8].try_into().unwrap());
        let len = usize::from_ne_bytes(raw_iovs[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        if (len as isize) < 0 {
            return Some(Err(SyscallError::EINVAL));
        }
        total = total.checked_add(len)?;
        if total > 4096 {
            return None;
        }
        if len > 0 {
            if let Err(e) = validate_user_ptr_mut(base as *mut u8, len) {
                return Some(Err(e));
            }
            if merged_cnt > 0 && iovs[merged_cnt - 1].0.wrapping_add(iovs[merged_cnt - 1].1) == base
            {
                iovs[merged_cnt - 1].1 += len;
            } else {
                iovs[merged_cnt] = (base, len);
                merged_cnt += 1;
            }
        }
    }
    if total == 0 {
        return Some(Ok(0));
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let fd_ref = files.get_fd_direct(fd)?;
            if !fd_ref.is_leaf_safe_direct_rw() {
                return None;
            }
            fd_ref.try_read_fast_uninit(&mut stack[..total])
        })
    }?;
    let (n, old_offset) = match step {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let n = n.min(total);
    if n > 0 {
        // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
        let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), n) };
        let mut off = 0usize;
        for &(base, len) in &iovs[..merged_cnt] {
            if off >= n {
                break;
            }
            let take = len.min(n - off);
            if let Err(e) = copy_to_user(base as *mut u8, &bytes[off..off + take]) {
                unsafe {
                    crate::process::with_files_ptr_locked(files_ptr, |files| {
                        if let Some(fd_ref) = files.get_fd_direct(fd) {
                            fd_ref.try_rollback_read_offset(old_offset);
                        }
                    });
                }
                return Some(Err(e));
            }
            off += take;
        }
    }
    Some(Ok(n))
}

/// Fast-leaf `writev(fd, iov, iovcnt)` for `1..=8` iovecs totaling `<= 4 KiB`
/// on leaf-safe RamFS regular files (single `FilesTable` lock, contiguous iovec coalescing).
#[inline(never)]
pub(super) fn sys_writev_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    iov_ptr: *const Iovec,
    iovcnt: i32,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if fd < 0 || iovcnt <= 0 || iovcnt > 8 || iov_ptr.is_null() || files_ptr == 0 {
        return None;
    }
    let cnt = iovcnt as usize;
    let mut raw_iovs_uninit = [core::mem::MaybeUninit::<u8>::uninit(); 8 * 16];
    let byte_len = cnt * 16;
    if crate::usercopy::copy_from_user_uninit(
        &mut raw_iovs_uninit[..byte_len],
        iov_ptr as *const u8,
    )
    .is_err()
    {
        return None;
    }
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let raw_iovs =
        unsafe { core::slice::from_raw_parts(raw_iovs_uninit.as_ptr().cast::<u8>(), byte_len) };
    let mut iovs = [(0usize, 0usize); 8];
    let mut merged_cnt = 0usize;
    let mut total = 0usize;
    for i in 0..cnt {
        let base = usize::from_ne_bytes(raw_iovs[i * 16..i * 16 + 8].try_into().unwrap());
        let len = usize::from_ne_bytes(raw_iovs[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        if (len as isize) < 0 {
            return None;
        }
        total = total.checked_add(len)?;
        if total > 4096 {
            return None;
        }
        if len > 0 {
            if validate_user_ptr(base as *const u8, len).is_err() {
                return None;
            }
            if merged_cnt > 0 && iovs[merged_cnt - 1].0.wrapping_add(iovs[merged_cnt - 1].1) == base
            {
                iovs[merged_cnt - 1].1 += len;
            } else {
                iovs[merged_cnt] = (base, len);
                merged_cnt += 1;
            }
        }
    }
    if total == 0 {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let mut off = 0usize;
    for &(base, len) in &iovs[..merged_cnt] {
        if crate::usercopy::copy_from_user_uninit(&mut stack[off..off + len], base as *const u8)
            .is_err()
        {
            return None;
        }
        off += len;
    }
    // SAFETY: `copy_from_user_uninit` initialized `stack[..off]`.
    // lint-repr-c-copy: allow (raw initialized byte buffer, no struct padding)
    let bytes = unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), off) };
    let step = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            fd_ref.try_write_fast(bytes)
        })
    }?;
    Some(step)
}

#[inline]
fn clone_dirfd_for_fast_at(
    files_ptr: usize,
    dirfd: i32,
    is_abs_path: bool,
) -> Result<Option<crate::process::FileDescriptor>, Option<SyscallError>> {
    if is_abs_path {
        return Ok(None);
    }
    if dirfd == AT_FDCWD {
        return Err(None);
    }
    if dirfd < 0 {
        return Err(Some(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return Err(None);
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(fd_ref) = files.get_fd_direct(dirfd) else {
                return Err(Some(SyscallError::EBADF));
            };
            if fd_ref.as_any().is::<MountTreeFile>() {
                return Err(None);
            }
            if fd_ref.is_vfs_dir() != Some(true) {
                return Err(Some(SyscallError::ENOTDIR));
            }
            match fd_ref.try_clone_box() {
                Ok(cloned) => Ok(Some(cloned)),
                Err(_) => Err(None),
            }
        })
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_stat_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    statbuf: *mut VfsStat,
    follow: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() || statbuf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let res = (cb.fast_stat_at)(dir_desc.as_ref(), path_str, follow, euid, egid, event_seq);
    drop(dir_desc);
    match res {
        Ok(Some((stat, _mnt_id))) => {
            Some(copy_vfs_stat_to_user_fast(statbuf, &stat, Some(true)).map(|()| 0))
        }
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
pub(super) fn sys_stat_abs_fast(
    path: *const u8,
    statbuf: *mut VfsStat,
    follow: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    sys_stat_at_fast(0, AT_FDCWD, path, statbuf, follow, euid, egid, event_seq)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_statx_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    flags: i32,
    statxbuf: *mut u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    const AT_NO_AUTOMOUNT: i32 = 0x800;
    const AT_EMPTY_PATH: i32 = 0x1000;
    const AT_STATX_SYNC_MASK: i32 = 0x6000;
    if path.is_null() || statxbuf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if flags & !(AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH | AT_STATX_SYNC_MASK) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if flags & AT_EMPTY_PATH != 0 {
        return None;
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
    let res = (cb.fast_stat_at)(dir_desc.as_ref(), path_str, follow, euid, egid, event_seq);
    drop(dir_desc);
    match res {
        Ok(Some((stat, mnt_id))) => {
            let wire = serialize_statx(&stat, mnt_id);
            Some(
                crate::usercopy::copy_to_user_safe(statxbuf, &wire)
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT),
            )
        }
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_access_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    mode: i32,
    follow: bool,
    check_uid: u32,
    check_gid: u32,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if mode & !7 != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let res = (cb.fast_access_at)(
        dir_desc.as_ref(),
        path_str,
        mode,
        follow,
        check_uid,
        check_gid,
        euid,
        egid,
        event_seq,
    );
    drop(dir_desc);
    match res {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_access_abs_fast(
    path: *const u8,
    mode: i32,
    follow: bool,
    check_uid: u32,
    check_gid: u32,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    sys_access_at_fast(
        0, AT_FDCWD, path, mode, follow, check_uid, check_gid, euid, egid, event_seq,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_readlink_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    buf: *mut u8,
    bufsiz: usize,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() || buf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if bufsiz == 0 || (bufsiz as isize) < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let mut dst = [0u8; 256];
    let cap = bufsiz.min(dst.len());
    let res = (cb.fast_readlink_at_into)(
        dir_desc.as_ref(),
        path_str,
        &mut dst[..cap],
        euid,
        egid,
        event_seq,
    );
    drop(dir_desc);
    match res {
        Ok(Some(n)) => Some(
            crate::usercopy::copy_to_user_safe(buf, &dst[..n])
                .map(|()| n)
                .map_err(|_| SyscallError::EFAULT),
        ),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
pub(super) fn sys_readlink_abs_fast(
    path: *const u8,
    buf: *mut u8,
    bufsiz: usize,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    sys_readlink_at_fast(0, AT_FDCWD, path, buf, bufsiz, euid, egid, event_seq)
}

#[inline(never)]
pub(super) fn sys_statfs_abs_fast(
    path: *const u8,
    buf: *mut u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() || buf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_statfs_abs)(path_str, euid, egid, event_seq) {
        Ok(Some(st)) => {
            let wire = st.to_le_bytes();
            Some(
                crate::usercopy::copy_to_user_safe(buf, &wire)
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT),
            )
        }
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_utimensat_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    times: *const u8,
    flags: i32,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
    if flags & !AT_SYMLINK_NOFOLLOW != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if path.is_null() {
        return None;
    }
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 32];
        if crate::usercopy::copy_from_user_safe(&mut raw, times).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let a_sec = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let a_nsec = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let m_sec = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        let m_nsec = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        let a = match parse_utime_spec(a_sec, a_nsec) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let m = match parse_utime_spec(m_sec, m_nsec) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        (a, m)
    };
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let res = (cb.fast_utimens_at)(
        dir_desc.as_ref(),
        path_str,
        atime,
        mtime,
        (flags & AT_SYMLINK_NOFOLLOW) != 0,
        euid,
        egid,
        event_seq,
    );
    drop(dir_desc);
    match res {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `utime(filename, times)` (132) on absolute paths.
#[inline(never)]
pub(super) fn sys_utime_abs_fast(
    path: *const u8,
    times: *const u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 16];
        if crate::usercopy::copy_from_user_safe(&mut raw, times).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let actime = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let modtime = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        (
            VfsUtimeSpec::Set {
                sec: actime,
                nsec: 0,
            },
            VfsUtimeSpec::Set {
                sec: modtime,
                nsec: 0,
            },
        )
    };
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_utimens_at)(None, path_str, atime, mtime, false, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `utimes(235)` / `futimesat(261)` on absolute or `dirfd`-relative paths.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_utimes_at_fast(
    files_ptr: usize,
    dirfd: i32,
    path: *const u8,
    times: *const u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return None;
    }
    let (atime, mtime) = if times.is_null() {
        (VfsUtimeSpec::Now, VfsUtimeSpec::Now)
    } else {
        let mut raw = [0u8; 32];
        if crate::usercopy::copy_from_user_safe(&mut raw, times).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
        let a_sec = i64::from_le_bytes(raw[0..8].try_into().unwrap());
        let a_usec = i64::from_le_bytes(raw[8..16].try_into().unwrap());
        let m_sec = i64::from_le_bytes(raw[16..24].try_into().unwrap());
        let m_usec = i64::from_le_bytes(raw[24..32].try_into().unwrap());
        if !(0..1_000_000).contains(&a_usec) || !(0..1_000_000).contains(&m_usec) {
            return Some(Err(SyscallError::EINVAL));
        }
        (
            VfsUtimeSpec::Set {
                sec: a_sec,
                nsec: a_usec * 1_000,
            },
            VfsUtimeSpec::Set {
                sec: m_sec,
                nsec: m_usec * 1_000,
            },
        )
    };
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, slice[0] == b'/') {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let res = (cb.fast_utimens_at)(
        dir_desc.as_ref(),
        path_str,
        atime,
        mtime,
        false,
        euid,
        egid,
        event_seq,
    );
    drop(dir_desc);
    match res {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// Fast-leaf `utimes(235)` on absolute paths.
#[inline(never)]
pub(super) fn sys_utimes_abs_fast(
    path: *const u8,
    times: *const u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    sys_utimes_at_fast(0, AT_FDCWD, path, times, euid, egid, event_seq)
}

#[inline(never)]
pub(super) fn sys_unlink_abs_fast(
    path: *const u8,
    must_dir: Option<bool>,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_unlink_abs)(path_str, must_dir, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_link_abs_fast(
    oldpath: *const u8,
    newpath: *const u8,
    follow: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if oldpath.is_null() || newpath.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut old_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let old_slice = match crate::usercopy::copy_user_cstring_into_uninit(oldpath, &mut old_stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if old_slice.is_empty() || old_slice[0] != b'/' {
        return None;
    }
    let Ok(old_str) = core::str::from_utf8(old_slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let mut new_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let new_slice = match crate::usercopy::copy_user_cstring_into_uninit(newpath, &mut new_stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if new_slice.is_empty() || new_slice[0] != b'/' {
        return None;
    }
    let Ok(new_str) = core::str::from_utf8(new_slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_link_abs)(old_str, new_str, follow, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_rename_abs_fast(
    oldpath: *const u8,
    newpath: *const u8,
    noreplace: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if oldpath.is_null() || newpath.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut old_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let old_slice = match crate::usercopy::copy_user_cstring_into_uninit(oldpath, &mut old_stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if old_slice.is_empty() || old_slice[0] != b'/' {
        return None;
    }
    let Ok(old_str) = core::str::from_utf8(old_slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let mut new_stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let new_slice = match crate::usercopy::copy_user_cstring_into_uninit(newpath, &mut new_stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if new_slice.is_empty() || new_slice[0] != b'/' {
        return None;
    }
    let Ok(new_str) = core::str::from_utf8(new_slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_rename_abs)(old_str, new_str, noreplace, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// Reserve an FD slot BEFORE running `create_fn` (`O_CREAT` / `O_TRUNC` fast path),
/// committing on success and cancelling via RAII Drop on `Ok(None)` or `Err(_)`.
fn fast_open_create_with_reservation(
    files_ptr: usize,
    cloexec: bool,
    rlim_nofile_cur: u32,
    create_fn: impl FnOnce() -> Result<Option<crate::process::FileDescriptor>, SyscallError>,
) -> Option<SyscallResult> {
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let reserved_fd = match unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.reserve_fd_no_cap_fast(cloexec, limit)
        })
    } {
        Ok(fd) => fd,
        Err(Some(err)) => return Some(Err(err)),
        Err(None) => return None,
    };
    struct FastFdReservationGuard {
        files_ptr: usize,
        fd: i32,
        active: bool,
    }
    impl Drop for FastFdReservationGuard {
        fn drop(&mut self) {
            if self.active {
                unsafe {
                    crate::process::with_files_ptr_locked(self.files_ptr, |files| {
                        let _ = files.cancel_fd_reservation(self.fd);
                    });
                }
            }
        }
    }
    let mut guard = FastFdReservationGuard {
        files_ptr,
        fd: reserved_fd,
        active: true,
    };
    let fd_obj = match create_fn() {
        Ok(Some(fd)) => fd,
        Ok(None) => return None,
        Err(e) => return Some(Err(e)),
    };
    let mut rejected_fd: Option<crate::process::FileDescriptor> = None;
    let committed = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            match files.try_commit_reserved_fd(guard.fd, fd_obj) {
                Ok(()) => true,
                Err(rejected) => {
                    rejected_fd = Some(rejected);
                    false
                }
            }
        })
    };
    if committed {
        guard.active = false;
        return Some(Ok(guard.fd as usize));
    }
    drop(guard);
    drop(rejected_fd);
    Some(Err(SyscallError::EMFILE))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_open_at_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    cgroup_id: u64,
    dirfd: i32,
    path: *const u8,
    open_flags: u32,
    mode: u32,
    umask: u16,
    audit_uid_gid: u64,
    euid: u32,
    egid: u32,
    event_seq: u64,
    rlim_nofile_cur: u32,
) -> Option<SyscallResult> {
    const O_CREAT: u32 = 0o100;
    const RDONLY_ALLOWED: u32 = 0o2000000 | 0o4000 | 0o400000 | 0o1000000 | 0o100000;
    const CREAT_ALLOWED: u32 =
        0o3 | O_CREAT | 0o200 | 0o1000 | 0o2000 | 0o4000 | 0o400000 | 0o2000000 | 0o100000;
    if rlim_nofile_cur == u32::MAX {
        return None;
    }
    let is_creat = (open_flags & O_CREAT) != 0;
    if is_creat {
        if dirfd != AT_FDCWD
            || (open_flags & !CREAT_ALLOWED) != 0
            || files_ptr == 0
            || cgroup_id != 0
        {
            return None;
        }
    } else if (open_flags & !RDONLY_ALLOWED) != 0
        || files_ptr == 0
        || cap_ptr == 0
        || cgroup_id != 0
    {
        return None;
    }
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() {
        return None;
    }
    let is_abs = slice[0] == b'/';
    if is_creat && !is_abs {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let cloexec = (open_flags & 0o2000000) != 0;
    if is_creat {
        let _ = cpu;
        return fast_open_create_with_reservation(files_ptr, cloexec, rlim_nofile_cur, || {
            (cb.fast_open_create_abs)(path_str, open_flags, mode, umask, euid, egid, event_seq)
        });
    }
    let dir_desc = match clone_dirfd_for_fast_at(files_ptr, dirfd, is_abs) {
        Ok(d) => d,
        Err(opt_err) => return opt_err.map(Err),
    };
    let open_res = (cb.fast_open_rdonly_at)(
        dir_desc.as_ref(),
        path_str,
        open_flags,
        euid,
        egid,
        event_seq,
    );
    drop(dir_desc);
    let (fd_obj, dev, ino) = match open_res {
        Ok(Some(v)) => v,
        Ok(None) => return None,
        Err(e) => return Some(Err(e)),
    };
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::RegularFile(cap::RegularFile {
            inode_id: ino,
            fs_id: dev,
        }),
        cap::CapRights::READ,
        cap::CapFlags::empty(),
    );
    let mut fd_slot = Some(fd_obj);
    let res = super::event_fd::install_cap_fd_fast_on_cpu(
        pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_uid_gid,
        audit::AuditSubject::ROOT_USER_NS_ID,
        cloexec,
        cap_entry,
        |cap_id| {
            let mut d = fd_slot.take().expect("fast open descriptor");
            d.set_cap_id(cap_id);
            d
        },
    );
    drop(fd_slot);
    match res {
        Ok(fd) => Some(Ok(fd)),
        Err(SyscallError::EAGAIN) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_open_abs_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    cgroup_id: u64,
    path: *const u8,
    open_flags: u32,
    mode: u32,
    umask: u16,
    audit_uid_gid: u64,
    euid: u32,
    egid: u32,
    event_seq: u64,
    rlim_nofile_cur: u32,
) -> Option<SyscallResult> {
    sys_open_at_fast_on_cpu(
        cpu,
        pid,
        files_ptr,
        cap_ptr,
        cgroup_id,
        AT_FDCWD,
        path,
        open_flags,
        mode,
        umask,
        audit_uid_gid,
        euid,
        egid,
        event_seq,
        rlim_nofile_cur,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_mkdir_abs_fast(
    path: *const u8,
    mode: u32,
    umask: u16,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_mkdir_abs)(path_str, mode, umask, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_chmod_abs_fast(
    path: *const u8,
    mode: u32,
    nofollow: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_chmod_abs)(path_str, mode, nofollow, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_chown_abs_fast(
    path: *const u8,
    uid: u32,
    gid: u32,
    nofollow: bool,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_chown_abs)(path_str, uid, gid, nofollow, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
pub(super) fn sys_truncate_abs_fast(
    path: *const u8,
    length: i64,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if crate::process::current_rlimit_fsize() != crate::process::RLIM_INFINITY {
        return None;
    }
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if length < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_truncate_abs)(path_str, length as u64, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
pub(super) fn sys_chdir_abs_fast(
    path: *const u8,
    fs_ptr: usize,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if path.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 256];
    let slice = match crate::usercopy::copy_user_cstring_into_uninit(path, &mut stack) {
        Ok(Some(s)) => s,
        Ok(None) => return None,
        Err(()) => return Some(Err(SyscallError::EFAULT)),
    };
    if slice.is_empty() || slice[0] != b'/' {
        return None;
    }
    let Ok(path_str) = core::str::from_utf8(slice) else {
        return Some(Err(SyscallError::EINVAL));
    };
    match (cb.fast_chdir_abs)(path_str, fs_ptr, euid, egid, event_seq) {
        Ok(Some(())) => Some(Ok(0)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
pub(super) fn sys_fchmod_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    mode: u32,
    euid: u32,
    egid: u32,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return None;
    }
    let cloned = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.get_fd_direct(fd).map(|desc| desc.try_clone_box())
        })
    };
    let desc = match cloned {
        None => return Some(Err(SyscallError::EBADF)),
        Some(Ok(desc)) => desc,
        Some(Err(_)) => return None,
    };
    // Release `FilesTable.lock()` BEFORE calling `try_fchmod_fast` (which acquires
    // `TOPOLOGY`) so it can never form an ABBA cycle with `/proc/<pid>/fd/<fd>`
    // magic-link resolution (`TOPOLOGY` -> `Process` -> `FilesTable`).
    desc.try_fchmod_fast(mode, euid, egid)
        .map(|r| r.map(|()| 0))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_fchown_fast_on_cpu(
    files_ptr: usize,
    fd: i32,
    uid: u32,
    gid: u32,
    euid: u32,
    egid: u32,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 {
        return None;
    }
    let cloned = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            files.get_fd_direct(fd).map(|desc| desc.try_clone_box())
        })
    };
    let desc = match cloned {
        None => return Some(Err(SyscallError::EBADF)),
        Some(Ok(desc)) => desc,
        Some(Err(_)) => return None,
    };
    // Release `FilesTable.lock()` BEFORE calling `try_fchown_fast` (which acquires
    // `TOPOLOGY`) to prevent ABBA deadlock with magic-link resolution.
    desc.try_fchown_fast(uid, gid, euid, egid)
        .map(|r| r.map(|()| 0))
}

#[inline(never)]
pub(super) fn sys_fchdir_fast_on_cpu(
    files_ptr: usize,
    fs_ptr: usize,
    fd: i32,
    euid: u32,
    egid: u32,
) -> Option<SyscallResult> {
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    if files_ptr == 0 || fs_ptr == 0 {
        return None;
    }
    unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let Some(desc) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            desc.try_fchdir_same_cwd_fast(fs_ptr, euid, egid)
                .map(|r| r.map(|()| 0))
        })
    }
}

#[inline(never)]
pub(super) fn sys_ustat_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    dev: u32,
    ubuf: *mut u8,
    euid: u32,
    egid: u32,
    event_seq: u64,
) -> Option<SyscallResult> {
    if ubuf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if dev != 0 && dev != 1 {
        return Some(Err(SyscallError::EINVAL));
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    match (cb.fast_statfs_abs)("/", euid, egid, event_seq) {
        Ok(Some(st)) => {
            let mut raw = [0u8; 32];
            let free_blocks = (st.f_bfree.min(i32::MAX as u64)) as i32;
            raw[0..4].copy_from_slice(&free_blocks.to_ne_bytes());
            raw[8..16].copy_from_slice(&st.f_ffree.to_ne_bytes());
            Some(
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, ubuf, &raw)
                    .map(|()| 0)
                    .map_err(|_| SyscallError::EFAULT),
            )
        }
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_openat2_rdonly_at_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    cgroup_id: u64,
    dirfd: i32,
    path: *const u8,
    how: *const OpenHow,
    size: usize,
    audit_uid_gid: u64,
    euid: u32,
    egid: u32,
    event_seq: u64,
    rlim_nofile_cur: u32,
) -> Option<SyscallResult> {
    if path.is_null() || how.is_null() {
        return None;
    }
    if size != core::mem::size_of::<OpenHow>() {
        return None;
    }
    let mut raw_how = [0u8; 24];
    if copy_from_user(&mut raw_how, how as *const u8).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let flags = u64::from_ne_bytes(raw_how[0..8].try_into().unwrap());
    let mode = u64::from_ne_bytes(raw_how[8..16].try_into().unwrap());
    let resolve = u64::from_ne_bytes(raw_how[16..24].try_into().unwrap());
    if mode != 0 || resolve != 0 || flags > u32::MAX as u64 || (flags & 0o100) != 0 {
        return None;
    }
    sys_open_at_fast_on_cpu(
        cpu,
        pid,
        files_ptr,
        cap_ptr,
        cgroup_id,
        dirfd,
        path,
        flags as u32,
        0,
        0,
        audit_uid_gid,
        euid,
        egid,
        event_seq,
        rlim_nofile_cur,
    )
}

#[inline(never)]
pub(super) fn sys_getcwd_fast(buf: *mut u8, size: usize) -> Option<SyscallResult> {
    if buf.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if size > 0 {
        if let Err(err) = validate_user_ptr_mut(buf, 1) {
            return Some(Err(err));
        }
    }
    let cb = get_vfs_fast_abs_callbacks()?;
    let mut stack = [0u8; 256];
    let n = match (cb.fast_getcwd_into)(&mut stack[..255]) {
        Ok(n) => n,
        Err(SyscallError::ENAMETOOLONG) => return None,
        Err(e) => return Some(Err(e)),
    };
    let count = n + 1;
    if size < count {
        return Some(Err(SyscallError::ERANGE));
    }
    stack[n] = 0;
    Some(
        crate::usercopy::copy_to_user_safe(buf, &stack[..count])
            .map(|()| count)
            .map_err(|_| SyscallError::EFAULT),
    )
}

#[cfg(test)]
mod vfs_abi_tests {
    extern crate std;

    use super::*;

    #[test]
    fn syncfs_dispatches_the_fd_only_to_the_filesystem_callback() {
        let _durability = ScopedVfsDurabilityCallbacks::install(
            |_| Err(SyscallError::ENOSYS),
            |_| Err(SyscallError::ENOSYS),
            || Err(SyscallError::EIO),
            |fd| match fd {
                41 => Ok(()),
                42 => Err(SyscallError::ENOSPC),
                _ => Err(SyscallError::EBADF),
            },
            |_, _, _, _| Err(SyscallError::ENOSYS),
        );
        assert_eq!(sys_syncfs(-1), Err(SyscallError::EBADF));
        assert_eq!(sys_syncfs(41), Ok(0));
        assert_eq!(sys_syncfs(42), Err(SyscallError::ENOSPC));
        assert_eq!(sys_sync(), Err(SyscallError::EIO));

        // Thread-local isolation: a sibling test thread must not observe this
        // thread's scoped override while it is active.
        let sibling_saw_override = std::thread::spawn(|| sys_syncfs(41) == Ok(0))
            .join()
            .expect("sibling thread");
        assert!(!sibling_saw_override);
    }

    #[derive(Clone, Copy)]
    struct SyncfsFastProbe(Option<Result<(), SyscallError>>);

    impl crate::process::FileOps for SyncfsFastProbe {
        fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
            crate::process::FileDescriptor::try_new(*self, mm::HeapClass::Vfs)
        }

        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }

        fn type_name(&self) -> &'static str {
            "SyncfsFastProbe"
        }

        fn try_fsync_fast(&self) -> Option<Result<(), SyscallError>> {
            self.0
        }
    }

    #[test]
    fn syncfs_fast_on_cpu_matches_fsync_fast_path_for_volatile_opath_bad_and_slow_fds() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let process = write_test_process();
        let install = |probe: SyncfsFastProbe| {
            let desc = FileDescriptor::try_new(probe, mm::HeapClass::Vfs).unwrap();
            process.lock().allocate_fd(desc).unwrap()
        };
        let volatile_fd = install(SyncfsFastProbe(Some(Ok(()))));
        let opath_fd = install(SyncfsFastProbe(Some(Err(SyscallError::EBADF))));
        let slow_fd = install(SyncfsFastProbe(None));
        let files_arc = Arc::clone(&process.lock().files);
        let files_ptr = Arc::as_ptr(&files_arc) as usize;

        assert_eq!(
            sys_syncfs_fast_on_cpu(files_ptr, -1),
            Some(Err(SyscallError::EBADF))
        );
        assert_eq!(sys_syncfs_fast_on_cpu(0, volatile_fd), None);
        assert_eq!(
            sys_syncfs_fast_on_cpu(files_ptr, 999),
            Some(Err(SyscallError::EBADF))
        );
        assert_eq!(sys_syncfs_fast_on_cpu(files_ptr, volatile_fd), Some(Ok(0)));
        assert_eq!(
            sys_syncfs_fast_on_cpu(files_ptr, opath_fd),
            Some(Err(SyscallError::EBADF))
        );
        assert_eq!(sys_syncfs_fast_on_cpu(files_ptr, slow_fd), None);
    }

    #[derive(Clone)]
    struct WriteProbe {
        data: Arc<spin::Mutex<Vec<u8>>>,
        // Only descriptor clones carry this token, like PipeHandle writers.
        writer: Option<Arc<()>>,
    }

    impl crate::process::FileOps for WriteProbe {
        fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
            crate::process::FileDescriptor::try_new(self.clone(), mm::HeapClass::Vfs)
        }

        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }

        fn type_name(&self) -> &'static str {
            "WriteProbe"
        }

        fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
            self.writer.as_ref()?;
            Some(crate::poll::OwnedDirectRw::from_inline_ops(Self {
                data: self.data.clone(),
                writer: None,
            }))
        }

        fn pipe_id(&self) -> Option<u64> {
            self.writer.as_ref().map(|_| 1)
        }

        fn supports_write_file(&self) -> bool {
            self.writer.is_none()
        }

        fn write_file(&self, data: &[u8]) -> Option<SyscallResult> {
            assert!(self.writer.is_none());
            Some(crate::poll::DirectRwInline::write(self, data))
        }
    }

    impl crate::poll::DirectRwInline for WriteProbe {
        fn read_with_commit(
            &self,
            _: &mut [u8],
            _: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> SyscallResult {
            Err(SyscallError::EBADF)
        }

        fn write(&self, data: &[u8]) -> SyscallResult {
            self.data.lock().extend_from_slice(data);
            Ok(data.len())
        }
    }

    fn write_test_process() -> ProcessArc {
        crate::process::Process::try_new_pcb(
            53_444,
            1,
            crate::process::ProcessNameSnapshot::from_parts("write-pin", ""),
            120,
        )
        .expect("fixture pcb")
    }

    fn check_write_rebind(direct: bool, lengths: &[usize], first_write: usize) {
        use crate::process::FileOps;
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let process = write_test_process();
        let probe = || WriteProbe {
            data: Arc::new(spin::Mutex::new(Vec::new())),
            writer: direct.then(|| Arc::new(())),
        };
        let original = probe();
        let replacement = probe();
        let writer = original.writer.as_ref().map(Arc::downgrade);
        let original_data = original.data.clone();
        let file = FileDescriptor::try_new(original, mm::HeapClass::Vfs).unwrap();
        let fd = process.lock().allocate_fd(file).unwrap();
        let WriteFd::Buffered(target) = pin_write_fd(fd, Some(&process)).unwrap() else {
            panic!("expected buffered target");
        };

        // Model usercopy with distinct bytes at each offset. Rebind the real
        // table slot after the first write, before staging the next buffer.
        let input: Vec<u8> = (0..lengths.iter().sum::<usize>())
            .map(|i| (i % 251) as u8)
            .collect();
        let mut offset = 0;
        let iovs: Vec<Iovec> = lengths
            .iter()
            .map(|&len| {
                let base = input.as_ptr().wrapping_add(offset);
                offset += len;
                Iovec {
                    iov_base: base,
                    iov_len: len,
                }
            })
            .collect();
        let mut rebound = false;
        let result = write_pinned_buffers(&target, &iovs, 0, |ptr, len| {
            let start = ptr as usize - input.as_ptr() as usize;
            if start != 0 && !rebound {
                assert_eq!(start, first_write);
                assert_eq!(original_data.lock().len(), first_write);
                let new = replacement.clone_box().unwrap();
                let old = process.lock().replace_fd_charged(fd, new).unwrap().unwrap();
                drop(old);
                rebound = true;
            }
            if let Some(writer) = &writer {
                assert!(writer.upgrade().is_some(), "premature pipe EOF");
            }
            let mut tmp = IoScratchBuffer::try_zeroed(len)?;
            tmp.as_mut_slice()
                .copy_from_slice(&input[start..start + len]);
            Ok(tmp)
        });
        drop(target);
        if let Some(writer) = writer {
            assert!(writer.upgrade().is_none(), "leaked pipe writer");
        }
        let removed = process.lock().remove_fd(fd).unwrap();
        drop(removed);
        assert!(rebound);
        assert_eq!(result, Ok(input.len()));
        assert!(replacement.data.lock().is_empty());
        assert_eq!(*original_data.lock(), input);
    }

    #[test]
    fn large_write_stays_pinned_after_fd_rebind() {
        check_write_rebind(true, &[64 * 1024 + 17], 32 * 1024);
    }

    #[test]
    fn writev_fallback_stays_pinned_after_fd_rebind() {
        check_write_rebind(false, &[13, 0, 29, 11], 13);
    }

    #[test]
    fn writev_eventfd_final_close_waits_for_last_iovec() {
        struct EventFdCleanupGuard(Option<u64>);
        impl Drop for EventFdCleanupGuard {
            fn drop(&mut self) {
                if let Some(id) = self.0.take() {
                    crate::event_fd::close_eventfd(id);
                }
            }
        }

        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let process = write_test_process();
        let event = crate::event_fd::create_eventfd(0, false, true).unwrap();
        let mut setup_cleanup = EventFdCleanupGuard(Some(event.id));
        let credentials = process.lock().shared_credentials();
        let auth = credentials.begin_authorization();
        let (cap_id, grant) = process
            .lock()
            .allocate_capability_authorized_in_place(
                auth,
                cap::CapEntry::new(cap::CapObject::EventFd(event.id), cap::CapRights::WRITE),
            )
            .unwrap();
        grant.audit();
        let file = FileDescriptor::try_new(
            EventFdFile::new_with_cached(cap_id, event.id, Some(event.clone())),
            mm::HeapClass::SocketObject,
        )
        .unwrap();
        // Ownership transferred to `EventFdFile`; disarm setup guard.
        setup_cleanup.0 = None;
        let fd = process.lock().allocate_fd(file).unwrap();
        let WriteFd::EventFd(pinned) = pin_write_fd(fd, Some(&process)).unwrap() else {
            panic!("expected eventfd");
        };
        let values = [2u64.to_ne_bytes(), 3u64.to_ne_bytes()];
        let iovs = values.each_ref().map(|value| Iovec {
            iov_base: value.as_ptr(),
            iov_len: value.len(),
        });
        let mut index = 0;
        let result = write_eventfd_segments(&pinned, &iovs, |dst, src| {
            if index == 1 {
                // Close the last published descriptor after the first write.
                // The observer Arc alone cannot stop close_eventfd.
                let removed = process.lock().remove_fd(fd).unwrap();
                drop(removed);
                assert!(process.lock().get_fd(fd).is_none());
                assert!(crate::event_fd::get_eventfd(event.id).is_some());
            }
            assert_eq!(src, values[index].as_ptr());
            dst.copy_from_slice(&values[index]);
            index += 1;
            Ok(())
        });
        assert_eq!(result, Ok(16));
        let mut count = [0; 8];
        event
            .read_with_commit(8, &mut |bytes| {
                count.copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(u64::from_ne_bytes(count), 5);
        drop(pinned);
        assert!(crate::event_fd::get_eventfd(event.id).is_none());
        assert_eq!(event.write(&values[0]), Err(SyscallError::EBADF));
    }

    #[test]
    fn write_segments_stops_on_short_write_or_error() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let iovs = [Iovec {
            iov_base: crate::usercopy::MMAP_MIN_ADDR as *const u8,
            iov_len: 64 * 1024 + 1,
        }];
        for (second, accepted) in [
            (Ok(7), 7),
            (Ok(0), 0),
            (Err(SyscallError::EAGAIN), 0),
            (Err(SyscallError::EPIPE), 0),
        ] {
            let mut calls = 0;
            let result = write_segments(&iovs, WRITE_CHUNK_TRIGGER, |_, len| {
                calls += 1;
                match calls {
                    1 => Ok(len),
                    2 => second,
                    _ => panic!("write continued after a short transfer"),
                }
            });
            assert_eq!(result, Ok(32 * 1024 + accepted));
            assert_eq!(calls, 2);
        }
        assert_eq!(
            write_segments(&iovs, WRITE_CHUNK_TRIGGER, |_, _| Err(SyscallError::EINTR)),
            Err(SyscallError::EINTR)
        );
    }

    #[test]
    fn write_segments_delivers_sigpipe_both_before_and_after_partial_progress() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let (pid, process) = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let slot_pid = table.len().max(64);
            let proc_arc = crate::process::Process::try_new_pcb(
                slot_pid,
                1,
                crate::process::ProcessNameSnapshot::from_parts("write-sigpipe", ""),
                120,
            )
            .expect("fixture pcb");
            if table.len() <= slot_pid {
                let missing = slot_pid + 1 - table.len();
                table.try_reserve_exact(missing).expect("reserve table");
                while table.len() <= slot_pid {
                    table.push_reserved(None).expect("push slot");
                }
            }
            table[slot_pid] = Some(proc_arc.clone());
            (slot_pid, proc_arc)
        };
        let prev_pid = current_pid();
        crate::process::set_current_pid(Some(pid));

        struct ResetPid {
            pid: crate::process::ProcessId,
            prev: Option<crate::process::ProcessId>,
        }
        impl Drop for ResetPid {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev);
                let mut table = crate::process::PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(self.pid) {
                    *slot = None;
                }
            }
        }
        let _reset = ResetPid {
            pid,
            prev: prev_pid,
        };

        let iovs = [Iovec {
            iov_base: crate::usercopy::MMAP_MIN_ADDR as *const u8,
            iov_len: 64 * 1024 + 1,
        }];

        // 1. Initial EPIPE (`total == 0`) returns Err(EPIPE) AND queues SIGPIPE.
        assert_eq!(
            write_segments(&iovs, WRITE_CHUNK_TRIGGER, |_, _| Err(SyscallError::EPIPE)),
            Err(SyscallError::EPIPE)
        );
        assert!(
            process
                .lock()
                .pending_signals
                .is_pending(crate::signal::Signal::SIGPIPE),
            "initial EPIPE must deliver SIGPIPE"
        );

        // 2. Subsequent EPIPE after partial progress (`total > 0`) preserves
        //    the accepted prefix AND still delivers SIGPIPE (Linux fs/pipe.c).
        //    Install a pristine PCB at `pid` so Part 1's queued SIGPIPE does
        //    not trigger fatal-signal early exit between chunk 1 and chunk 2.
        let process2 = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("write-sigpipe2", ""),
            120,
        )
        .expect("fixture pcb 2");
        crate::process::PROCESS_TABLE.lock()[pid] = Some(process2.clone());
        let mut calls = 0usize;
        assert_eq!(
            write_segments(&iovs, WRITE_CHUNK_TRIGGER, |_, len| {
                calls += 1;
                if calls == 1 {
                    Ok(len)
                } else {
                    Err(SyscallError::EPIPE)
                }
            }),
            Ok(32 * 1024)
        );
        assert_eq!(calls, 2);
        assert!(
            process2
                .lock()
                .pending_signals
                .is_pending(crate::signal::Signal::SIGPIPE),
            "EPIPE after partial progress must still deliver SIGPIPE"
        );
    }

    #[test]
    fn unix_socket_pin_preserves_capability_and_endpoint_across_final_close() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let process = write_test_process();
        let (net_ns_id, creator_ctx) = {
            let p = process.lock();
            (p.net_ns.id(), lsm_process_ctx_from(&p).expect("lsm ctx"))
        };
        let (sock_a, sock_b) = crate::unix_socket::create_unix_socketpair(
            crate::unix_socket::UnixSockType::Stream,
            net_ns_id,
            creator_ctx,
            crate::unix_socket::UnixPeerCred::default(),
        )
        .expect("create unix socketpair");
        let id_a = sock_a.id;
        let id_b = sock_b.id;

        struct UnixCleanup(Option<u64>, Option<u64>);
        impl Drop for UnixCleanup {
            fn drop(&mut self) {
                if let Some(id) = self.0.take() {
                    crate::unix_socket::close_unix_socket(id);
                }
                if let Some(id) = self.1.take() {
                    crate::unix_socket::close_unix_socket(id);
                }
            }
        }
        let mut cleanup = UnixCleanup(Some(id_a), Some(id_b));

        let credentials = process.lock().shared_credentials();
        let auth = credentials.begin_authorization();
        let (cap_id, grant) = process
            .lock()
            .allocate_capability_authorized_in_place(
                auth,
                cap::CapEntry::new(
                    cap::CapObject::UnixSocket(cap::Socket::new(id_a, net_ns_id.raw())),
                    cap::CapRights::READ | cap::CapRights::WRITE,
                ),
            )
            .expect("alloc unix cap");
        grant.audit();

        let file = FileDescriptor::try_new(
            UnixSocketFile::new_with_sock(cap_id, &sock_a),
            mm::HeapClass::SocketObject,
        )
        .expect("unix fd");
        cleanup.0 = None;
        let fd = process.lock().allocate_fd(file).expect("alloc fd");

        // Pin socket + capability + counted owner under the single FD-table lock.
        let WriteFd::Socket(
            ResolvedSocketFd::Unix {
                cap_id: pinned_cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            },
            owner,
        ) = pin_write_fd(fd, Some(&process)).expect("pin unix write fd")
        else {
            panic!("expected pinned AF_UNIX socket");
        };

        // Immediately perform final close on `fd` (which revokes `cap_id` at refcount 0)!
        let removed = process.lock().remove_fd(fd).expect("remove fd");
        drop(removed);
        assert!(process.lock().get_fd(fd).is_none());
        assert!(
            process.lock().capability_lookup(cap_id).is_err(),
            "capability must be revoked after final close"
        );
        // Logical endpoint must STILL be live because `owner` is held!
        assert!(crate::unix_socket::get_unix_socket(id_a).is_some());

        // Sending via the captured snapshot succeeds with zero second cap lookup!
        let payload = b"pinned-unix-after-final-close";
        let data = mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::SocketPayload, payload)
            .expect("payload");
        let lsm_ctx = sock.lsm_ctx(Some(pinned_cap_id));
        assert!(entry.rights.allows(cap::CapRights::WRITE));
        lsm::hook_net_send(&ctx, &lsm_ctx, data.len()).expect("lsm send");
        assert_eq!(
            crate::unix_socket::send_unix_message(
                &sock,
                None,
                data,
                mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
                cred,
                super::unix_sock::resolve_unix_timeout(&sock, nonblock, 0, true),
            ),
            Ok(payload.len())
        );

        // Peer receives the full message cleanly.
        let staged =
            crate::unix_socket::begin_unix_recv(&sock_b, 64, false, None).expect("peer recv");
        assert_eq!(staged.chunk.data.as_slice(), payload);
        crate::unix_socket::commit_unix_recv(&sock_b, staged);

        // Dropping `owner` now performs the final logical close.
        drop(owner);
        drop(sock);
        assert!(crate::unix_socket::get_unix_socket(id_a).is_none());
    }

    #[test]
    fn fallback_pwrite_pinned_rejects_non_seekable_with_espipe() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let console = FileDescriptor::try_new(
            crate::process::ConsoleFile { readable: false },
            mm::HeapClass::Vfs,
        )
        .expect("console fd");
        assert_eq!(
            fallback_pwrite_pinned(&console, b"abc", 0),
            Err(SyscallError::ESPIPE)
        );
    }

    #[test]
    fn statx_and_statfs_wire_layouts_match_linux_x86_64() {
        let vstat = VfsStat {
            dev: (5 << 8) | 1,
            ino: 42,
            nlink: 2,
            mode: 0o100644,
            uid: 1000,
            gid: 1000,
            pad0: 0,
            rdev: (1 << 8) | 9,
            size: 1234,
            blksize: 4096,
            blocks: 8,
            atime_sec: 100,
            atime_nsec: 200,
            mtime_sec: 300,
            mtime_nsec: 400,
            ctime_sec: 500,
            ctime_nsec: 600,
            unused0: 0,
            unused1: 0,
            unused2: 0,
        };
        let stx = serialize_statx(&vstat, 77);
        assert_eq!(stx.len(), 256);
        assert_eq!(u32::from_le_bytes(stx[0..4].try_into().unwrap()), 0x17ff);
        assert_eq!(u32::from_le_bytes(stx[4..8].try_into().unwrap()), 4096);
        assert_eq!(u32::from_le_bytes(stx[16..20].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(stx[20..24].try_into().unwrap()), 1000);
        assert_eq!(
            u16::from_le_bytes(stx[28..30].try_into().unwrap()),
            0o100644u32 as u16
        );
        assert_eq!(u64::from_le_bytes(stx[32..40].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(stx[40..48].try_into().unwrap()), 1234);
        assert_eq!(i64::from_le_bytes(stx[64..72].try_into().unwrap()), 100);
        assert_eq!(u32::from_le_bytes(stx[72..76].try_into().unwrap()), 200);
        assert_eq!(i64::from_le_bytes(stx[96..104].try_into().unwrap()), 500);
        assert_eq!(i64::from_le_bytes(stx[112..120].try_into().unwrap()), 300);
        assert_eq!(u32::from_le_bytes(stx[128..132].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(stx[132..136].try_into().unwrap()), 9);
        assert_eq!(u32::from_le_bytes(stx[136..140].try_into().unwrap()), 5);
        assert_eq!(u32::from_le_bytes(stx[140..144].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(stx[144..152].try_into().unwrap()), 77);

        let fs = VfsStatFs {
            f_type: 0x8584_58f6,
            f_bsize: 4096,
            f_blocks: 1024,
            f_bfree: 512,
            f_bavail: 512,
            f_files: 65536,
            f_ffree: 65000,
            f_fsid: [1, 2],
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        };
        let wire = fs.to_le_bytes();
        assert_eq!(wire.len(), 120);
        assert_eq!(
            i64::from_le_bytes(wire[0..8].try_into().unwrap()),
            0x8584_58f6
        );
        assert_eq!(i64::from_le_bytes(wire[8..16].try_into().unwrap()), 4096);
        assert_eq!(u64::from_le_bytes(wire[16..24].try_into().unwrap()), 1024);
        assert_eq!(i32::from_le_bytes(wire[56..60].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(wire[60..64].try_into().unwrap()), 2);
        assert_eq!(i64::from_le_bytes(wire[64..72].try_into().unwrap()), 255);
        assert_eq!(i64::from_le_bytes(wire[72..80].try_into().unwrap()), 4096);
    }

    #[test]
    fn utime_spec_validation() {
        assert_eq!(parse_utime_spec(0, 0x3fff_fffe), Ok(VfsUtimeSpec::Omit));
        assert_eq!(parse_utime_spec(0, 0x3fff_ffff), Ok(VfsUtimeSpec::Now));
        assert_eq!(
            parse_utime_spec(123, 999_999_999),
            Ok(VfsUtimeSpec::Set {
                sec: 123,
                nsec: 999_999_999
            })
        );
        assert_eq!(parse_utime_spec(0, -1), Err(SyscallError::EINVAL));
        assert_eq!(
            parse_utime_spec(0, 1_000_000_000),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn preadv2_pwritev2_flags_and_offset_decoding() {
        assert_eq!(preadv_pos_from_hilo(0, 0), 0);
        assert_eq!(preadv_pos_from_hilo(4096, 0), 4096);
        assert_eq!(preadv_pos_from_hilo(u64::MAX, u64::MAX), -1);
        assert_eq!(preadv_pos_from_hilo((-2i64) as u64, u64::MAX), -2);
        assert_eq!(validate_rwf_flags(0), Ok(0));
        assert_eq!(validate_rwf_flags(RWF_NOAPPEND), Ok(RWF_NOAPPEND));
        assert_eq!(validate_rwf_flags(RWF_SUPPORTED), Ok(RWF_SUPPORTED));
        assert_eq!(
            validate_rwf_flags(RWF_NOWAIT),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(validate_rwf_flags(RWF_HIPRI), Err(SyscallError::EOPNOTSUPP));
        assert_eq!(
            validate_rwf_flags(RWF_DSYNC | RWF_NOWAIT),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(validate_rwf_flags(0x40), Err(SyscallError::EOPNOTSUPP));
        assert_eq!(validate_rwf_flags(u32::MAX), Err(SyscallError::EOPNOTSUPP));
    }

    #[test]
    fn close_range_overlap_and_splice_validation() {
        // close_range argument validation
        assert_eq!(validate_close_range_args(3, 10, 0), Ok(Some((3, 10))));
        assert_eq!(
            validate_close_range_args(3, u32::MAX, CLOSE_RANGE_CLOEXEC),
            Ok(Some((3, i32::MAX)))
        );
        assert_eq!(
            validate_close_range_args(i32::MAX as u32 + 1, u32::MAX, 0),
            Ok(None)
        );
        assert_eq!(
            validate_close_range_args(10, 3, 0),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_close_range_args(0, 10, 1),
            Err(SyscallError::EINVAL)
        );

        // copy_file_range overlap detection
        assert!(!ranges_overlap(0, 4096, 4096));
        assert!(!ranges_overlap(4096, 0, 4096));
        assert!(!ranges_overlap(100, 100, 0));
        assert!(ranges_overlap(0, 4095, 4096));
        assert!(ranges_overlap(100, 100, 1));

        // splice/tee/vmsplice flags validation
        assert_eq!(validate_splice_flags(0), Ok(false));
        assert_eq!(validate_splice_flags(SPLICE_F_NONBLOCK), Ok(true));
        assert_eq!(validate_splice_flags(SPLICE_F_ALL), Ok(true));
        assert_eq!(validate_splice_flags(0x10), Err(SyscallError::EINVAL));
    }

    #[test]
    fn fionread_enforces_cap_and_netns_isolation() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns_a = cap::NamespaceId(9911);
        let ns_b = cap::NamespaceId(9912);
        let cred = crate::unix_socket::UnixPeerCred::default();
        let ctx = lsm::ProcessCtx::new(1, 1, 1000, 1000, 1000, 1000);
        let (sa, sb) = crate::unix_socket::create_unix_socketpair(
            crate::unix_socket::UnixSockType::Stream,
            ns_a,
            ctx,
            cred,
        )
        .expect("unix socketpair");
        let sent =
            crate::unix_socket::send_unix_stream_direct(&sb, 5, cred, Some(0), |off, dst| {
                dst.copy_from_slice(&b"hello"[off..off + dst.len()]);
                Ok(())
            })
            .expect("send");
        assert_eq!(sent, Some(5));

        // Same netns succeeds; cross-netns fails with EACCES.
        assert_eq!(
            eval_fionread_target(FionreadTarget::UnixSocket {
                unix_id: sa.id,
                cached_sock: Some(Arc::clone(&sa)),
                caller_ns_id: ns_a,
            }),
            Ok(5)
        );
        assert_eq!(
            eval_fionread_target(FionreadTarget::UnixSocket {
                unix_id: sa.id,
                cached_sock: Some(Arc::clone(&sa)),
                caller_ns_id: ns_b,
            }),
            Err(SyscallError::EACCES)
        );

        // Capability mismatch / revocation on UnixSocketFile descriptor is rejected.
        let desc = crate::process::FileDescriptor::try_new(
            UnixSocketFile::new_with_sock(cap::CapId::from_parts(42, 1), &sa),
            mm::HeapClass::SocketObject,
        )
        .expect("descriptor");
        let denied = resolve_fionread_target_checked(&desc, ns_a, |_, _| Err(SyscallError::EBADF));
        assert!(matches!(denied, Err(SyscallError::EBADF)));

        let wrong_obj = resolve_fionread_target_checked(&desc, ns_a, |_, check| {
            let entry = cap::CapEntry::new(
                cap::CapObject::Socket(cap::Socket::new(sa.id, ns_a.raw())),
                cap::CapRights::READ,
            );
            check(&entry)
        });
        assert!(matches!(wrong_obj, Err(SyscallError::ENOTSOCK)));

        crate::unix_socket::close_unix_socket(sa.id);
        crate::unix_socket::close_unix_socket(sb.id);
    }

    #[test]
    fn close_range_has_any_fd_in_range_bounds() {
        let table = crate::process::FilesTable::new();
        let mut files = table.lock();
        assert!(!files.has_any_fd_in_range(0, i32::MAX));
        assert!(!files.has_any_fd_in_range(500, 505));

        let desc = crate::process::FileDescriptor::try_new(
            crate::process::ConsoleFile { readable: false },
            mm::HeapClass::SocketObject,
        )
        .expect("console desc");
        files.fd_table.try_insert(7, desc).expect("insert fd 7");

        assert!(!files.has_any_fd_in_range(0, 6));
        assert!(files.has_any_fd_in_range(7, 7));
        assert!(files.has_any_fd_in_range(0, 7));
        assert!(files.has_any_fd_in_range(7, 20));
        assert!(!files.has_any_fd_in_range(8, 30));
        assert!(!files.has_any_fd_in_range(8, i32::MAX));
        assert!(files.has_any_fd_in_range(0, i32::MAX));
    }

    #[test]
    fn openat2_validate_open_how_matches_linux_abi() {
        // Basic valid flags & modes.
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0,
                mode: 0,
                resolve: 0x04, // RESOLVE_NO_SYMLINKS
            }),
            Ok(())
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_CREAT | 0o2, // O_CREAT | O_RDWR
                mode: 0o644,
                resolve: OPENAT2_RESOLVE_BENEATH,
            }),
            Ok(())
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_PATH | OPENAT2_O_NOFOLLOW | OPENAT2_O_CLOEXEC,
                mode: 0,
                resolve: OPENAT2_RESOLVE_IN_ROOT | 0x04,
            }),
            Ok(())
        );

        // Nonzero mode without O_CREAT or out-of-range mode with O_CREAT -> EINVAL.
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0,
                mode: 0o644,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_CREAT,
                mode: 0o10000,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );

        // Reserved access mode 3, undefined flag bits (e.g. 0o4), and invalid O_PATH combos -> EINVAL.
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0o3,
                mode: 0,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0o4,
                mode: 0,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_PATH | 0o1, // O_PATH | O_WRONLY
                mode: 0,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_PATH | OPENAT2_O_CREAT,
                mode: 0o644,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );

        // Unknown resolve bits or RESOLVE_BENEATH | RESOLVE_IN_ROOT -> EINVAL.
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0,
                mode: 0,
                resolve: 0x40,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: 0,
                mode: 0,
                resolve: OPENAT2_RESOLVE_BENEATH | OPENAT2_RESOLVE_IN_ROOT,
            }),
            Err(SyscallError::EINVAL)
        );

        // O_TMPFILE validation in openat2.
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE | 0o2, // O_TMPFILE | O_RDWR
                mode: 0o600,
                resolve: 0,
            }),
            Ok(())
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE, // O_TMPFILE | O_RDONLY -> EINVAL
                mode: 0o600,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE_BIT | 0o2, // missing O_DIRECTORY -> EINVAL
                mode: 0o600,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE | OPENAT2_O_CREAT | 0o2, // O_CREAT forbidden -> EINVAL
                mode: 0o600,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE | OPENAT2_O_PATH, // O_PATH | O_TMPFILE -> EINVAL
                mode: 0,
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_open_how(&OpenHow {
                flags: OPENAT2_O_TMPFILE | 0o2,
                mode: 0o10000, // out-of-range mode -> EINVAL
                resolve: 0,
            }),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn getcwd_rejects_bad_user_pointers_before_range_and_renameat2_validates_exchange_flags() {
        // Bad/unmapped-low/kernel pointers with non-zero size must fail with EFAULT
        // before path length ERANGE checks (matching Linux access_ok ordering).
        assert_eq!(
            sys_getcwd(core::ptr::null_mut(), 10),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_getcwd(0x1usize as *mut u8, 10),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_getcwd(0xffff_8000_0000_1000usize as *mut u8, 10),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_getcwd_fast(0x1usize as *mut u8, 10),
            Some(Err(SyscallError::EFAULT))
        );
        assert_eq!(
            sys_getcwd_fast(0xffff_8000_0000_1000usize as *mut u8, 10),
            Some(Err(SyscallError::EFAULT))
        );

        // renameat2 rejects EXCHANGE|(NOREPLACE|WHITEOUT) and unknown bits with EINVAL,
        // rejects NULL paths with EFAULT for valid flags, and gates RENAME_WHITEOUT on
        // CAP_MKNOD (EPERM without capability).
        let p = 0x10000usize as *const u8;
        assert_eq!(
            sys_renameat2(AT_FDCWD, p, AT_FDCWD, p, RENAME_NOREPLACE | RENAME_EXCHANGE),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, p, AT_FDCWD, p, RENAME_EXCHANGE | RENAME_WHITEOUT),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_renameat2(
                AT_FDCWD,
                p,
                AT_FDCWD,
                p,
                RENAME_NOREPLACE | RENAME_EXCHANGE | RENAME_WHITEOUT
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, p, AT_FDCWD, p, 1 << 31),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, core::ptr::null(), AT_FDCWD, p, RENAME_EXCHANGE),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, core::ptr::null(), AT_FDCWD, p, RENAME_WHITEOUT),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, p, AT_FDCWD, p, RENAME_WHITEOUT),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            sys_renameat2(AT_FDCWD, p, AT_FDCWD, p, RENAME_WHITEOUT | RENAME_NOREPLACE),
            Err(SyscallError::EPERM)
        );
    }

    #[test]
    fn fallback_chunk_write_and_sync_barrier_semantics() {
        use crate::process::FileOps;

        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct FallbackSyncState {
            flags: u32,
            data: Vec<u8>,
            chunks: Vec<usize>,
            pwrite_calls: Vec<(u64, usize)>,
            barriers: Vec<(u32, u32)>,
            fail_after_chunks: Option<usize>,
            barrier_err: Option<SyscallError>,
        }

        struct FallbackSyncFile {
            state: Arc<spin::Mutex<FallbackSyncState>>,
        }

        impl FileOps for FallbackSyncFile {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    Self {
                        state: Arc::clone(&self.state),
                    },
                    mm::HeapClass::Vfs,
                )
                .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "FallbackSyncFile"
            }
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(self.state.lock().flags)
            }
            fn supports_write_file(&self) -> bool {
                true
            }
            fn write_file(&self, _data: &[u8]) -> Option<SyscallResult> {
                panic!("write_pinned_buffers must call write_file_chunk, not write_file");
            }
            fn write_file_chunk(&self, data: &[u8]) -> Option<SyscallResult> {
                let mut st = self.state.lock();
                if st
                    .fail_after_chunks
                    .is_some_and(|limit| st.chunks.len() >= limit)
                {
                    return Some(Err(SyscallError::ENOSPC));
                }
                st.chunks.push(data.len());
                st.data.extend_from_slice(data);
                Some(Ok(data.len()))
            }
            fn pwrite_file(&self, _offset: u64, _data: &[u8]) -> Option<SyscallResult> {
                panic!("fallback_pwrite_pinned must call pwrite_file_chunk, not pwrite_file");
            }
            fn pwrite_file_chunk(&self, offset: u64, data: &[u8]) -> Option<SyscallResult> {
                let mut st = self.state.lock();
                if st
                    .fail_after_chunks
                    .is_some_and(|limit| st.pwrite_calls.len() >= limit)
                {
                    return Some(Err(SyscallError::ENOSPC));
                }
                st.pwrite_calls.push((offset, data.len()));
                let end = (offset as usize).saturating_add(data.len());
                if st.data.len() < end {
                    st.data.resize(end, 0);
                }
                st.data[offset as usize..end].copy_from_slice(data);
                Some(Ok(data.len()))
            }
            fn sync_write_barrier(&self, rwf_flags: u32) -> Result<(), SyscallError> {
                let mut st = self.state.lock();
                let open_flags = st.flags;
                st.barriers.push((open_flags, rwf_flags));
                if let Some(err) = st.barrier_err {
                    Err(err)
                } else {
                    Ok(())
                }
            }
        }

        const O_RDWR_FLAG: u32 = 0o2;
        const O_DSYNC_BITS: u32 = 0o0010000;
        const O_SYNC_BITS: u32 = 0o4010000;
        const RWF_DSYNC_BIT: u32 = 0x0000_0002;
        const RWF_SYNC_BIT: u32 = 0x0000_0004;

        let make_fd = |flags: u32| {
            let st = Arc::new(spin::Mutex::new(FallbackSyncState {
                flags,
                data: Vec::new(),
                chunks: Vec::new(),
                pwrite_calls: Vec::new(),
                barriers: Vec::new(),
                fail_after_chunks: None,
                barrier_err: None,
            }));
            let fd = FileDescriptor::try_new(
                FallbackSyncFile {
                    state: Arc::clone(&st),
                },
                mm::HeapClass::Vfs,
            )
            .unwrap();
            (st, fd)
        };

        let copy_slice = |ptr: *const u8, len: usize| -> Result<IoScratchBuffer, SyscallError> {
            let mut buf = IoScratchBuffer::try_zeroed(len)?;
            // lint-repr-c-copy: allow (test-only initialized u8 byte slice)
            let src = unsafe { core::slice::from_raw_parts(ptr, len) };
            buf.as_mut_slice().copy_from_slice(src);
            Ok(buf)
        };

        // 1) Multi-chunk sequential fallback write with O_SYNC + RWF_DSYNC:
        //    executes multiple chunks, emits exactly ONE trailing barrier.
        let (st, fd) = make_fd(O_RDWR_FLAG | O_SYNC_BITS);
        let payload_a = [0x11u8; 2048];
        let payload_b = [0x22u8; 2048];
        let iovs = [
            Iovec {
                iov_base: payload_a.as_ptr(),
                iov_len: payload_a.len(),
            },
            Iovec {
                iov_base: payload_b.as_ptr(),
                iov_len: payload_b.len(),
            },
        ];
        assert!(fd.direct_rw_arm().is_none());
        let target = PinnedWrite::File(fd.try_clone().unwrap());
        assert_eq!(
            write_pinned_buffers(&target, &iovs, RWF_DSYNC_BIT, copy_slice),
            Ok(4096)
        );
        {
            let guard = st.lock();
            assert_eq!(guard.data.len(), 4096);
            assert_eq!(
                guard.barriers,
                alloc::vec![(O_RDWR_FLAG | O_SYNC_BITS, RWF_DSYNC_BIT)]
            );
        }

        // 2) Zero-progress sequential write must NOT invoke a barrier.
        let empty_iov = [Iovec {
            iov_base: payload_a.as_ptr(),
            iov_len: 0,
        }];
        st.lock().barriers.clear();
        assert_eq!(
            write_pinned_buffers(&target, &empty_iov, RWF_SYNC_BIT, copy_slice),
            Ok(0)
        );
        assert!(st.lock().barriers.is_empty());

        // 3) Partial progress (chunk 1 succeeds, chunk 2 errors): barrier still runs once!
        let (st_part, fd_part) = make_fd(O_RDWR_FLAG | O_DSYNC_BITS);
        st_part.lock().fail_after_chunks = Some(1);
        let big = alloc::vec![0x33u8; 65536];
        let big_iov = [Iovec {
            iov_base: big.as_ptr(),
            iov_len: big.len(),
        }];
        let target_part = PinnedWrite::File(fd_part);
        assert_eq!(
            write_pinned_buffers(&target_part, &big_iov, RWF_SYNC_BIT, copy_slice),
            Ok(32768)
        );
        assert_eq!(
            st_part.lock().barriers,
            alloc::vec![(O_RDWR_FLAG | O_DSYNC_BITS, RWF_SYNC_BIT)]
        );

        // 4) Failing final barrier propagates EIO even after all chunks succeeded.
        st.lock().barriers.clear();
        st.lock().barrier_err = Some(SyscallError::EIO);
        assert_eq!(
            write_pinned_buffers(&target, &iovs, 0, copy_slice),
            Err(SyscallError::EIO)
        );
        assert_eq!(st.lock().barriers.len(), 1);

        // 5) [C32] Positioned fallback multi-chunk streaming loop (`pwrite_pinned_with_flags`,
        //    >64 KiB payload split into 32 KiB chunks): asserts individual chunk offsets,
        //    exactly ONE trailing barrier, partial progress, zero progress, and barrier EIO.
        {
            let (st_pw, fd_pw) = make_fd(O_RDWR_FLAG | O_DSYNC_BITS);
            let target_pw = PositionedFd::Fallback(fd_pw);
            let payload_96k = alloc::vec![0x44u8; 96 * 1024];
            let copy_pw = |dst: &mut [u8], off_in_buf: usize| -> Result<(), SyscallError> {
                dst.copy_from_slice(&payload_96k[off_in_buf..off_in_buf + dst.len()]);
                Ok(())
            };
            assert_eq!(
                pwrite_pinned_with_flags(&target_pw, 128, payload_96k.len(), RWF_SYNC_BIT, copy_pw),
                Ok(96 * 1024)
            );
            {
                let g = st_pw.lock();
                assert_eq!(
                    g.pwrite_calls,
                    alloc::vec![
                        (128, 32 * 1024),
                        (128 + 32 * 1024, 32 * 1024),
                        (128 + 64 * 1024, 32 * 1024),
                    ]
                );
                assert_eq!(
                    g.barriers,
                    alloc::vec![(O_RDWR_FLAG | O_DSYNC_BITS, RWF_SYNC_BIT)]
                );
            }

            // Zero-length positioned write emits 0 barriers.
            st_pw.lock().barriers.clear();
            assert_eq!(
                pwrite_pinned_with_flags(&target_pw, 0, 0, RWF_SYNC_BIT, copy_pw),
                Ok(0)
            );
            assert!(st_pw.lock().barriers.is_empty());

            // Partial progress (chunk 1 succeeds, chunk 2 errors): still emits ONE barrier.
            {
                let mut g = st_pw.lock();
                g.pwrite_calls.clear();
                g.barriers.clear();
                g.fail_after_chunks = Some(1);
            }
            assert_eq!(
                pwrite_pinned_with_flags(
                    &target_pw,
                    256,
                    payload_96k.len(),
                    RWF_DSYNC_BIT,
                    copy_pw
                ),
                Ok(32 * 1024)
            );
            assert_eq!(
                st_pw.lock().barriers,
                alloc::vec![(O_RDWR_FLAG | O_DSYNC_BITS, RWF_DSYNC_BIT)]
            );

            // Failing final barrier propagates EIO across multi-chunk positioned fallback write.
            {
                let mut g = st_pw.lock();
                g.pwrite_calls.clear();
                g.barriers.clear();
                g.fail_after_chunks = None;
                g.barrier_err = Some(SyscallError::EIO);
            }
            assert_eq!(
                pwrite_pinned_with_flags(&target_pw, 0, payload_96k.len(), 0, copy_pw),
                Err(SyscallError::EIO)
            );
            assert_eq!(st_pw.lock().barriers.len(), 1);
        }
    }

    #[test]
    fn sendfile_splice_and_copy_file_range_post_publication_barrier_semantics() {
        use crate::process::FileOps;

        let _wait_key = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct RecordingMemState {
            ino: u64,
            buf: Vec<u8>,
            pos: usize,
            barriers: usize,
            barrier_err: Option<SyscallError>,
            write_err: Option<SyscallError>,
            write_attempts: usize,
        }

        struct RecordingMemDirect {
            state: Arc<spin::Mutex<RecordingMemState>>,
        }

        impl crate::poll::DirectRwInline for RecordingMemDirect {
            fn read_with_commit(
                &self,
                out: &mut [u8],
                commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                let mut st = self.state.lock();
                let avail = st.buf.len().saturating_sub(st.pos).min(out.len());
                out[..avail].copy_from_slice(&st.buf[st.pos..st.pos + avail]);
                commit(&out[..avail])?;
                st.pos += avail;
                Ok(avail)
            }
            fn pread(&self, offset: u64, out: &mut [u8]) -> SyscallResult {
                let st = self.state.lock();
                let start = offset as usize;
                let avail = st.buf.len().saturating_sub(start).min(out.len());
                out[..avail].copy_from_slice(&st.buf[start..start + avail]);
                Ok(avail)
            }
            fn write(&self, data: &[u8]) -> SyscallResult {
                let mut st = self.state.lock();
                st.write_attempts += 1;
                if let Some(err) = st.write_err {
                    return Err(err);
                }
                let start = st.pos;
                let end = start + data.len();
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[start..end].copy_from_slice(data);
                st.pos = end;
                Ok(data.len())
            }
            fn pwrite(&self, offset: u64, data: &[u8]) -> SyscallResult {
                let mut st = self.state.lock();
                st.write_attempts += 1;
                if let Some(err) = st.write_err {
                    return Err(err);
                }
                let start = offset as usize;
                let end = start + data.len();
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[start..end].copy_from_slice(data);
                Ok(data.len())
            }
            fn sync_barrier(&self, _rwf_flags: u32) -> Result<(), SyscallError> {
                let mut st = self.state.lock();
                st.barriers += 1;
                if let Some(err) = st.barrier_err {
                    Err(err)
                } else {
                    Ok(())
                }
            }
        }

        struct RecordingMemFile {
            state: Arc<spin::Mutex<RecordingMemState>>,
        }

        impl FileOps for RecordingMemFile {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    Self {
                        state: Arc::clone(&self.state),
                    },
                    mm::HeapClass::Vfs,
                )
                .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "RecordingMemFile"
            }
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(0o2 | 0o4010000) // O_RDWR | O_SYNC
            }
            fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
                let st = self.state.lock();
                Ok(crate::VfsStat {
                    dev: 1,
                    ino: st.ino,
                    nlink: 1,
                    mode: S_IFREG_MODE | 0o644,
                    uid: 0,
                    gid: 0,
                    pad0: 0,
                    rdev: 0,
                    size: st.buf.len() as i64,
                    blksize: 4096,
                    blocks: 0,
                    atime_sec: 0,
                    atime_nsec: 0,
                    mtime_sec: 0,
                    mtime_nsec: 0,
                    ctime_sec: 0,
                    ctime_nsec: 0,
                    unused0: 0,
                    unused1: 0,
                    unused2: 0,
                })
            }
            fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
                Some(crate::poll::OwnedDirectRw::from_inline_ops(
                    RecordingMemDirect {
                        state: Arc::clone(&self.state),
                    },
                ))
            }
            fn try_seek_fast(&self, offset: i64, whence: i32) -> Option<Result<u64, SyscallError>> {
                let mut st = self.state.lock();
                let base = match whence {
                    0 => 0i64,
                    1 => st.pos as i64,
                    2 => st.buf.len() as i64,
                    _ => return Some(Err(SyscallError::EINVAL)),
                };
                let next = base.checked_add(offset)?;
                if next < 0 {
                    return Some(Err(SyscallError::EINVAL));
                }
                st.pos = next as usize;
                Some(Ok(st.pos as u64))
            }
        }

        let make_reg = |ino: u64, initial: Vec<u8>| {
            let st = Arc::new(spin::Mutex::new(RecordingMemState {
                ino,
                buf: initial,
                pos: 0,
                barriers: 0,
                barrier_err: None,
                write_err: None,
                write_attempts: 0,
            }));
            let fd = FileDescriptor::try_new(
                RecordingMemFile {
                    state: Arc::clone(&st),
                },
                mm::HeapClass::Vfs,
            )
            .unwrap();
            (st, fd)
        };

        // 1) `sendfile` (C24-A / B-R5-2): 8 KiB (2 chunks) into an O_SYNC destination
        //    whose trailing barrier fails with EIO must NOT rewind the source offset,
        //    must invoke exactly 1 barrier, must return EIO, and retrying must NOT
        //    duplicate bytes.
        {
            let mut src_bytes = alloc::vec![0xAAu8; 4096];
            src_bytes.extend_from_slice(&[0xBBu8; 4096]);
            let (src_st, src_fd) = make_reg(100, src_bytes.clone());
            let (dst_st, dst_fd) = make_reg(101, Vec::new());
            dst_st.lock().barrier_err = Some(SyscallError::EIO);

            let res = sys_sendfile_resolved(&src_fd, &dst_fd, None, 8192, |_| Ok(()));
            assert_eq!(res, Err(SyscallError::EIO));
            assert_eq!(src_st.lock().pos, 8192, "source offset must not rewind");
            assert_eq!(dst_st.lock().pos, 8192, "destination offset accepted 8 KiB");
            assert_eq!(dst_st.lock().barriers, 1);
            assert_eq!(dst_st.lock().buf, src_bytes);

            // Clearing barrier failure and retrying sendfile reads EOF (0 bytes, no duplicates).
            dst_st.lock().barrier_err = None;
            assert_eq!(
                sys_sendfile_resolved(&src_fd, &dst_fd, None, 8192, |_| Ok(())),
                Ok(0)
            );
            assert_eq!(dst_st.lock().buf, src_bytes);

            // Explicit source offset is also advanced accurately before returning EIO.
            let (src2_st, src2_fd) = make_reg(102, src_bytes.clone());
            let (dst2_st, dst2_fd) = make_reg(103, Vec::new());
            dst2_st.lock().barrier_err = Some(SyscallError::EIO);
            let mut reported_off = 0u64;
            assert_eq!(
                sys_sendfile_resolved(&src2_fd, &dst2_fd, Some(0), 4096, |off| {
                    reported_off = off;
                    Ok(())
                }),
                Err(SyscallError::EIO)
            );
            assert_eq!(reported_off, 4096);
            assert_eq!(src2_st.lock().pos, 0);
            assert_eq!(dst2_st.lock().barriers, 1);
        }

        // 2) `splice` (C24-B / B-R5-1 / B-R5-8): pipe -> O_SYNC file (both shared
        //    offset and explicit `user_off_out`), first and second chunk barrier EIO:
        //    pipe MUST consume exact accepted bytes so retry never duplicates data,
        //    and blocking splice hitting storage EAGAIN on AlwaysReady direct file
        //    MUST propagate EAGAIN immediately without spinning.
        {
            struct PipeReadTestFd {
                data: Arc<spin::Mutex<Vec<u8>>>,
            }
            impl FileOps for PipeReadTestFd {
                fn clone_box(&self) -> Result<FileDescriptor, ()> {
                    FileDescriptor::try_new(
                        Self {
                            data: Arc::clone(&self.data),
                        },
                        mm::HeapClass::Vfs,
                    )
                    .map_err(|_| ())
                }
                fn as_any(&self) -> &dyn core::any::Any {
                    self
                }
                fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                    self
                }
                fn type_name(&self) -> &'static str {
                    "PipeReadTestFd"
                }
                fn status_flags(&self) -> Result<u32, SyscallError> {
                    Ok(0) // O_RDONLY
                }
                fn pipe_id(&self) -> Option<u64> {
                    Some(999)
                }
                fn pipe_is_read_end(&self) -> Option<bool> {
                    Some(true)
                }
                fn pipe_read_with_partial_commit_opt_nonblock(
                    &self,
                    buf: &mut [u8],
                    _force_nonblock: bool,
                    on_data: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
                ) -> SyscallResult {
                    let avail = {
                        let q = self.data.lock();
                        if q.is_empty() {
                            return Ok(0);
                        }
                        let n = q.len().min(buf.len());
                        buf[..n].copy_from_slice(&q[..n]);
                        n
                    };
                    match on_data(&buf[..avail]) {
                        Ok(w) => {
                            let consumed = w.min(avail);
                            self.data.lock().drain(..consumed);
                            Ok(consumed)
                        }
                        Err(e) => Err(e),
                    }
                }
            }

            let mut payload = alloc::vec![0xCCu8; 4096];
            payload.extend_from_slice(&[0xDDu8; 4096]);
            let pipe_q = Arc::new(spin::Mutex::new(payload.clone()));
            let pipe_fd = FileDescriptor::try_new(
                PipeReadTestFd {
                    data: Arc::clone(&pipe_q),
                },
                mm::HeapClass::Vfs,
            )
            .unwrap();
            let (dst_st, dst_fd) = make_reg(104, Vec::new());
            dst_st.lock().barrier_err = Some(SyscallError::EIO);

            let (total, _, new_out, barrier_err) = sys_splice_resolved(
                pipe_fd.try_clone().unwrap(),
                Some(999),
                None,
                dst_fd.try_clone().unwrap(),
                None,
                Some(0),
                8192,
                false,
            )
            .expect("splice publishes accepted bytes and surfaces barrier_err separately");
            assert_eq!(total, 8192);
            assert_eq!(new_out, Some(8192));
            assert_eq!(barrier_err, Some(SyscallError::EIO));
            assert!(
                pipe_q.lock().is_empty(),
                "pipe MUST consume all 8 KiB already accepted by destination"
            );
            assert_eq!(dst_st.lock().buf, payload);
            assert_eq!(dst_st.lock().barriers, 1);

            // Retrying splice sees empty pipe (0 bytes, zero duplicates).
            dst_st.lock().barrier_err = None;
            let (retry_total, _, _, retry_barrier) = sys_splice_resolved(
                pipe_fd.try_clone().unwrap(),
                Some(999),
                None,
                dst_fd.try_clone().unwrap(),
                None,
                new_out,
                8192,
                false,
            )
            .unwrap();
            assert_eq!(retry_total, 0);
            assert_eq!(retry_barrier, None);
            assert_eq!(dst_st.lock().buf, payload);

            // [C33] Shared-offset (`user_off_out = None`) 8 KiB splice with failing
            // barrier EIO: pipe MUST consume all 8 KiB, destination offset and data
            // advance accurately, 1 barrier runs, and retry produces 0 duplicates.
            let mut shared_payload = alloc::vec![0x12u8; 4096];
            shared_payload.extend_from_slice(&[0x34u8; 4096]);
            pipe_q.lock().extend_from_slice(&shared_payload);
            let (sh_st, sh_fd) = make_reg(108, Vec::new());
            sh_st.lock().barrier_err = Some(SyscallError::EIO);
            let (sh_total, _, sh_out, sh_bar_err) = sys_splice_resolved(
                pipe_fd.try_clone().unwrap(),
                Some(999),
                None,
                sh_fd.try_clone().unwrap(),
                None,
                None,
                8192,
                false,
            )
            .expect("shared-offset splice commits accepted bytes and surfaces barrier_err");
            assert_eq!(sh_total, 8192);
            assert_eq!(sh_out, None);
            assert_eq!(sh_bar_err, Some(SyscallError::EIO));
            assert!(pipe_q.lock().is_empty());
            assert_eq!(sh_st.lock().pos, 8192);
            assert_eq!(sh_st.lock().buf, shared_payload);
            assert_eq!(sh_st.lock().barriers, 1);
            sh_st.lock().barrier_err = None;
            let (sh_retry, _, _, sh_retry_err) = sys_splice_resolved(
                pipe_fd.try_clone().unwrap(),
                Some(999),
                None,
                sh_fd,
                None,
                None,
                8192,
                false,
            )
            .unwrap();
            assert_eq!(sh_retry, 0);
            assert_eq!(sh_retry_err, None);
            assert_eq!(sh_st.lock().buf, shared_payload);

            // [B-R6-4 / B-R7-3 / B-R7-4 / C36 / C41] Throttled pipe-to-file splice:
            // - Destination callback runs under `NonBlockingIoThrottleGuard` (shared & explicit off).
            // - Exhausting the 128-slot guard table fails closed with `EAGAIN`, zero destination
            //   calls, and zero pipe consumption.
            // - Deferred outer admission reserves the exact deferred byte count (not `chunk`),
            //   caps retry chunk to `admitted_len`, forces nonblock while holding the lease, and
            //   releases unused admission if another reader drains the pipe before retry.
            {
                let _cg_lock = crate::cgroup::HOSTED_CGROUP_REGISTRY_TEST_LOCK.lock();
                let [sp_pid] = crate::process::reserve_test_pids::<1>();
                let sp_proc = crate::process::Process::try_new_pcb(
                    sp_pid,
                    1,
                    crate::process::ProcessNameSnapshot::from_parts("splice-nb", ""),
                    120,
                )
                .unwrap();
                let prev_pid = crate::process::current_pid();
                crate::process::insert_process_for_test(sp_pid, Arc::clone(&sp_proc));
                struct RestoreSpPid {
                    prev: Option<crate::process::ProcessId>,
                    pid: crate::process::ProcessId,
                    proc_arc: ProcessArc,
                }
                impl Drop for RestoreSpPid {
                    fn drop(&mut self) {
                        crate::process::set_current_pid(self.prev);
                        crate::process::remove_process_for_test(self.pid, &self.proc_arc);
                    }
                }
                crate::process::set_current_pid(Some(sp_pid));
                let _restore_sp = RestoreSpPid {
                    prev: prev_pid,
                    pid: sp_pid,
                    proc_arc: Arc::clone(&sp_proc),
                };
                struct NonBlockCheckDirect(Arc<core::sync::atomic::AtomicUsize>);
                impl crate::poll::DirectRwInline for NonBlockCheckDirect {
                    fn read_with_commit(
                        &self,
                        _: &mut [u8],
                        _: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
                    ) -> SyscallResult {
                        Err(SyscallError::EBADF)
                    }
                    fn write(&self, data: &[u8]) -> SyscallResult {
                        assert!(
                            crate::cgroup::in_nonblocking_io_throttle_scope(),
                            "pipe-to-file splice write must run under NonBlockingIoThrottleGuard"
                        );
                        // lint-fetch-add: allow (test invocation counter)
                        self.0.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                        Ok(data.len())
                    }
                    fn pwrite(&self, _off: u64, data: &[u8]) -> SyscallResult {
                        assert!(
                            crate::cgroup::in_nonblocking_io_throttle_scope(),
                            "pipe-to-file splice pwrite must run under NonBlockingIoThrottleGuard"
                        );
                        // lint-fetch-add: allow (test invocation counter)
                        self.0.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                        Ok(data.len())
                    }
                }
                struct NonBlockCheckFile(Arc<core::sync::atomic::AtomicUsize>);
                impl FileOps for NonBlockCheckFile {
                    fn clone_box(&self) -> Result<FileDescriptor, ()> {
                        FileDescriptor::try_new(Self(Arc::clone(&self.0)), mm::HeapClass::Vfs)
                            .map_err(|_| ())
                    }
                    fn as_any(&self) -> &dyn core::any::Any {
                        self
                    }
                    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                        self
                    }
                    fn type_name(&self) -> &'static str {
                        "NonBlockCheckFile"
                    }
                    fn status_flags(&self) -> Result<u32, SyscallError> {
                        Ok(0o2)
                    }
                    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
                        Some(crate::poll::OwnedDirectRw::from_inline_ops(
                            NonBlockCheckDirect(Arc::clone(&self.0)),
                        ))
                    }
                }
                for out_off in [None, Some(0u64)] {
                    let calls = Arc::new(core::sync::atomic::AtomicUsize::new(0));
                    let nb_fd = FileDescriptor::try_new(
                        NonBlockCheckFile(Arc::clone(&calls)),
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    pipe_q.lock().extend_from_slice(&[0x77u8; 64]);
                    let (n, _, _, err) = sys_splice_resolved(
                        pipe_fd.try_clone().unwrap(),
                        Some(999),
                        None,
                        nb_fd,
                        None,
                        out_off,
                        64,
                        false,
                    )
                    .unwrap();
                    assert_eq!(n, 64);
                    assert_eq!(err, None);
                    assert_eq!(calls.load(core::sync::atomic::Ordering::Acquire), 1);
                }

                // [C36 / B-R7-3] Exhaust all 128 NonBlockingIoThrottleGuard slots:
                // splice MUST fail closed with EAGAIN, NEVER invoke destination write,
                // and leave all pipe bytes unconsumed for both shared and explicit offsets.
                let mut held_guards = Vec::new();
                while let Ok(g) = crate::cgroup::NonBlockingIoThrottleGuard::try_enter() {
                    held_guards.push(g);
                }
                assert!(
                    !held_guards.is_empty(),
                    "must hold all active throttle scope slots"
                );
                for out_off in [None, Some(0u64)] {
                    let calls = Arc::new(core::sync::atomic::AtomicUsize::new(0));
                    let nb_fd = FileDescriptor::try_new(
                        NonBlockCheckFile(Arc::clone(&calls)),
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    pipe_q.lock().clear();
                    pipe_q.lock().extend_from_slice(&[0x88u8; 32]);
                    let res = sys_splice_resolved(
                        pipe_fd.try_clone().unwrap(),
                        Some(999),
                        None,
                        nb_fd,
                        None,
                        out_off,
                        32,
                        false,
                    );
                    assert_eq!(res, Err(SyscallError::EAGAIN));
                    assert_eq!(
                        calls.load(core::sync::atomic::Ordering::Acquire),
                        0,
                        "destination write must never run when NonBlockingIoThrottleGuard table is full"
                    );
                    assert_eq!(
                        pipe_q.lock().len(),
                        32,
                        "pipe bytes must remain unconsumed on throttle guard exhaustion"
                    );
                }
                pipe_q.lock().clear();
                drop(held_guards);

                // [B-R7-4 / C45] Deferred splice admission with tight 40-byte / 4-IOPS burst:
                // 1) Pipe has 1 byte, caller asks for 4096 -> outer admission MUST reserve
                //    exact 1 byte (verified via live unsettled token-budget probes: 39 B fits,
                //    40 B returns WouldBlock!), retry MUST pass `nonblock=true` and `buf.len()==1`.
                // 2) If another reader drains the pipe during outer admission, retry gets
                //    nonblock EAGAIN, drops/refunds the unused lease (verified via full 40 B +
                //    4 IOPS burst restoration probe!), and re-enters blocking pipe read with
                //    `nonblock=false` and full `buf.len()==4096`.
                let sp_cg = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::IO)
                    .expect("create splice-defer cgroup");
                sp_cg
                    .set_limit(crate::cgroup::CgroupLimits {
                        io_max_bytes_per_sec: Some(10), // burst = 40 bytes (< 4096!)
                        io_max_iops_per_sec: Some(1),   // burst = 4 IOPS
                        ..crate::cgroup::CgroupLimits::default()
                    })
                    .expect("set splice-defer limit");
                sp_proc.lock().cgroup_id = sp_cg.id();

                fn probe_io_lease_retry_contention(
                    bytes: u64,
                    dev: crate::cgroup::IoDeviceKey,
                ) -> Result<crate::cgroup::IoChargeLease, (crate::cgroup::IoThrottleStatus, u64)>
                {
                    extern crate std;
                    // Only retry the 1 us trylock-contention backoff (`now_ns + 1_000`)
                    // caused by an unrelated parallel hosted test holding `PROCESS_TABLE.lock()`;
                    // any genuine 10 B/s or 1 IOPS throttle (`>= 100 ms`) fails immediately.
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    loop {
                        let before_ns = crate::time::monotonic_ns();
                        match crate::cgroup::try_acquire_io_lease_nonblocking_current_for_device(
                            bytes,
                            crate::cgroup::IoDirection::Write,
                            dev,
                        ) {
                            Ok(lease) => return Ok(lease),
                            Err((crate::cgroup::IoThrottleStatus::WouldBlock, wait_until))
                                if wait_until.saturating_sub(before_ns) <= 10_000_000
                                    && std::time::Instant::now() < deadline =>
                            {
                                std::thread::yield_now();
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }
                struct DeferLogPipe {
                    calls: spin::Mutex<Vec<(bool, usize)>>,
                    drain_on_second: bool,
                }
                impl FileOps for DeferLogPipe {
                    fn clone_box(&self) -> Result<FileDescriptor, ()> {
                        Err(())
                    }
                    fn as_any(&self) -> &dyn core::any::Any {
                        self
                    }
                    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                        self
                    }
                    fn type_name(&self) -> &'static str {
                        "DeferLogPipe"
                    }
                    fn pipe_id(&self) -> Option<u64> {
                        Some(998)
                    }
                    fn pipe_is_read_end(&self) -> Option<bool> {
                        Some(true)
                    }
                    fn pipe_read_with_partial_commit_opt_nonblock(
                        &self,
                        buf: &mut [u8],
                        nonblock: bool,
                        commit: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
                    ) -> Result<usize, SyscallError> {
                        let idx = {
                            let mut log = self.calls.lock();
                            let i = log.len();
                            log.push((nonblock, buf.len()));
                            i
                        };
                        if self.drain_on_second && idx == 1 {
                            // Simulate concurrent reader draining the pipe while we waited.
                            return Err(SyscallError::EAGAIN);
                        }
                        if idx >= if self.drain_on_second { 3 } else { 2 } {
                            return Ok(0);
                        }
                        buf[0] = 0x42;
                        commit(&buf[..1])
                    }
                }
                struct DeferOnceDirect {
                    deferred_once: core::sync::atomic::AtomicBool,
                    probe_live_reservation: bool,
                    writes: spin::Mutex<Vec<usize>>,
                }
                impl crate::poll::DirectRwInline for DeferOnceDirect {
                    fn read_with_commit(
                        &self,
                        _: &mut [u8],
                        _: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
                    ) -> SyscallResult {
                        Err(SyscallError::EBADF)
                    }
                    fn write(&self, data: &[u8]) -> SyscallResult {
                        if !self
                            .deferred_once
                            .swap(true, core::sync::atomic::Ordering::AcqRel)
                        {
                            assert!(crate::cgroup::in_nonblocking_io_throttle_scope());
                            crate::cgroup::note_nonblocking_io_throttle_deferred(1);
                            return Err(SyscallError::EAGAIN);
                        }
                        if self.probe_live_reservation {
                            // While `splice_io_lease` is STILL LIVE AND UNSETTLED, probe
                            // the 40-byte / 4-IOPS burst: exactly 1 byte and 1 IOPS must
                            // be reserved (so 39 B fits, 40 B fails with WouldBlock, and
                            // 3 more IOPS fit while a 4th fails with WouldBlock).
                            let dev = crate::cgroup::IoDeviceKey::WILDCARD;
                            assert!(
                                matches!(
                                    probe_io_lease_retry_contention(40, dev),
                                    Err((crate::cgroup::IoThrottleStatus::WouldBlock, _))
                                ),
                                "1 byte must be reserved from 40-byte burst while lease is live"
                            );
                            let p39 = probe_io_lease_retry_contention(39, dev)
                                .expect("remaining 39 bytes of 40-byte burst must be available (proving exact 1-byte reservation)");
                            assert_eq!(p39.reserved_bytes(), 39);
                            drop(p39);
                            let i1 = probe_io_lease_retry_contention(1, dev)
                                .expect("2nd IOPS slot available");
                            let i2 = probe_io_lease_retry_contention(1, dev)
                                .expect("3rd IOPS slot available");
                            let i3 = probe_io_lease_retry_contention(1, dev)
                                .expect("4th IOPS slot available");
                            assert!(matches!(
                                probe_io_lease_retry_contention(1, dev),
                                Err((crate::cgroup::IoThrottleStatus::WouldBlock, _))
                            ));
                            drop((i1, i2, i3));
                        }
                        self.writes.lock().push(data.len());
                        Ok(data.len())
                    }
                }
                struct DeferOnceFile(Arc<DeferOnceDirect>);
                impl FileOps for DeferOnceFile {
                    fn clone_box(&self) -> Result<FileDescriptor, ()> {
                        FileDescriptor::try_new(Self(Arc::clone(&self.0)), mm::HeapClass::Vfs)
                            .map_err(|_| ())
                    }
                    fn as_any(&self) -> &dyn core::any::Any {
                        self
                    }
                    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                        self
                    }
                    fn type_name(&self) -> &'static str {
                        "DeferOnceFile"
                    }
                    fn status_flags(&self) -> Result<u32, SyscallError> {
                        Ok(0o2)
                    }
                    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
                        struct Wrap(Arc<DeferOnceDirect>);
                        impl crate::poll::DirectRwInline for Wrap {
                            fn read_with_commit(
                                &self,
                                b: &mut [u8],
                                c: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
                            ) -> SyscallResult {
                                self.0.read_with_commit(b, c)
                            }
                            fn write(&self, data: &[u8]) -> SyscallResult {
                                self.0.write(data)
                            }
                        }
                        Some(crate::poll::OwnedDirectRw::from_inline_ops(Wrap(
                            Arc::clone(&self.0),
                        )))
                    }
                }

                // Sub-case A: 1 byte deferred -> outer admission reserves exact 1 byte
                // (probed live against 40-byte burst), retry enforces nonblock=true & chunk=1.
                {
                    let st0 = sp_cg.get_stats();
                    let p_in = FileDescriptor::try_new(
                        DeferLogPipe {
                            calls: spin::Mutex::new(Vec::new()),
                            drain_on_second: false,
                        },
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    let dst_inner = Arc::new(DeferOnceDirect {
                        deferred_once: core::sync::atomic::AtomicBool::new(false),
                        probe_live_reservation: true,
                        writes: spin::Mutex::new(Vec::new()),
                    });
                    let dst_fd = FileDescriptor::try_new(
                        DeferOnceFile(Arc::clone(&dst_inner)),
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    let (n, _, _, err) = sys_splice_resolved(
                        p_in.try_clone().unwrap_or_else(|_| {
                            FileDescriptor::try_new(
                                DeferLogPipe {
                                    calls: spin::Mutex::new(Vec::new()),
                                    drain_on_second: false,
                                },
                                mm::HeapClass::Vfs,
                            )
                            .unwrap()
                        }),
                        Some(998),
                        None,
                        dst_fd,
                        None,
                        None,
                        4096,
                        false,
                    )
                    .unwrap();
                    assert_eq!(n, 1);
                    assert_eq!(err, None);
                    assert_eq!(*dst_inner.writes.lock(), alloc::vec![1]);
                    let st1 = sp_cg.get_stats();
                    assert_eq!(
                        st1.io_write_bytes - st0.io_write_bytes,
                        1,
                        "deferred outer admission must reserve/charge exact 1 byte, not 4096"
                    );
                    assert_eq!(st1.io_write_ios - st0.io_write_ios, 1);
                }

                // Sub-case B: fresh 40-byte / 4-IOPS cgroup + pipe drained before nonblocking
                // retry -> unused lease is released/refunded, restoring ALL 40 bytes and ALL 4
                // IOPS before call 3 blocks normally without a lease.
                let sp_cg_b = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::IO)
                    .expect("create splice-drain cgroup");
                sp_cg_b
                    .set_limit(crate::cgroup::CgroupLimits {
                        io_max_bytes_per_sec: Some(10), // burst = 40 bytes
                        io_max_iops_per_sec: Some(1),   // burst = 4 IOPS
                        ..crate::cgroup::CgroupLimits::default()
                    })
                    .expect("set splice-drain limit");
                sp_proc.lock().cgroup_id = sp_cg_b.id();
                {
                    let st0 = sp_cg_b.get_stats();
                    let calls_log = Arc::new(spin::Mutex::new(Vec::new()));
                    struct TrackedDrainPipe(Arc<spin::Mutex<Vec<(bool, usize)>>>);
                    impl FileOps for TrackedDrainPipe {
                        fn clone_box(&self) -> Result<FileDescriptor, ()> {
                            Err(())
                        }
                        fn as_any(&self) -> &dyn core::any::Any {
                            self
                        }
                        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                            self
                        }
                        fn type_name(&self) -> &'static str {
                            "TrackedDrainPipe"
                        }
                        fn pipe_id(&self) -> Option<u64> {
                            Some(997)
                        }
                        fn pipe_is_read_end(&self) -> Option<bool> {
                            Some(true)
                        }
                        fn pipe_read_with_partial_commit_opt_nonblock(
                            &self,
                            buf: &mut [u8],
                            nonblock: bool,
                            commit: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
                        ) -> Result<usize, SyscallError> {
                            let idx = {
                                let mut log = self.0.lock();
                                let i = log.len();
                                log.push((nonblock, buf.len()));
                                i
                            };
                            match idx {
                                0 => {
                                    buf[0] = 0x42;
                                    commit(&buf[..1])
                                }
                                1 => Err(SyscallError::EAGAIN),
                                2 => {
                                    // Verify ALL 40 bytes and ALL 4 IOPS of burst capacity
                                    // were restored when the unused lease was cancelled!
                                    let dev = crate::cgroup::IoDeviceKey::WILDCARD;
                                    let full_b = probe_io_lease_retry_contention(40, dev).expect(
                                        "full 40-byte burst must be restored after lease cancel",
                                    );
                                    drop(full_b);
                                    let mut iops = Vec::new();
                                    for _ in 0..4 {
                                        iops.push(
                                            probe_io_lease_retry_contention(1, dev)
                                                .expect("all 4 IOPS burst slots must be restored"),
                                        );
                                    }
                                    drop(iops);
                                    buf[0] = 0x43;
                                    commit(&buf[..1])
                                }
                                _ => Ok(0),
                            }
                        }
                    }
                    let p_in = FileDescriptor::try_new(
                        TrackedDrainPipe(Arc::clone(&calls_log)),
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    let dst_inner = Arc::new(DeferOnceDirect {
                        deferred_once: core::sync::atomic::AtomicBool::new(false),
                        probe_live_reservation: false,
                        writes: spin::Mutex::new(Vec::new()),
                    });
                    let dst_fd = FileDescriptor::try_new(
                        DeferOnceFile(Arc::clone(&dst_inner)),
                        mm::HeapClass::Vfs,
                    )
                    .unwrap();
                    let (n, _, _, err) =
                        sys_splice_resolved(p_in, Some(997), None, dst_fd, None, None, 4096, false)
                            .unwrap();
                    assert_eq!(n, 1);
                    assert_eq!(err, None);
                    let recorded = calls_log.lock().clone();
                    assert_eq!(
                        recorded[0],
                        (false, 4096),
                        "first attempt uses full requested chunk"
                    );
                    assert_eq!(
                        recorded[1],
                        (true, 1),
                        "lease-holding retry MUST be nonblocking and capped to admitted 1 byte"
                    );
                    assert_eq!(
                        recorded[2],
                        (false, 4096),
                        "after concurrent drain refunds lease, retry blocks normally with full chunk"
                    );
                    let st1 = sp_cg_b.get_stats();
                    assert_eq!(
                        st1.io_write_bytes - st0.io_write_bytes,
                        0,
                        "unused lease must be 100% refunded when pipe drains before retry"
                    );
                }
                sp_proc.lock().cgroup_id = 0;
                let _ = crate::cgroup::delete_cgroup(sp_cg_b.id());

                // [B-R7-5 / B-R7-6 / B-R7-7] Unified `sys_write_with_flags`:
                // 1) Zero-length flagged write validates unsupported flags and fd rights.
                // 2) Single-lookup `EventFd` write with `RWF_DSYNC` updates counter cleanly.
                // 3) Single-frame `/dev/fuse` reply > 32 KiB (64 KiB + 16 B header) with
                //    `RWF_DSYNC` is delivered atomically without 32 KiB chunk splitting.
                {
                    assert_eq!(
                        sys_write_with_flags(999, core::ptr::null(), 0, 0x100),
                        Err(SyscallError::EOPNOTSUPP)
                    );
                    assert_eq!(
                        sys_write_with_flags(999, core::ptr::null(), 0, 0x02),
                        Err(SyscallError::EBADF)
                    );

                    // Zero-length flagged write on valid writable regular fd returns Ok(0)
                    // with 0 sync barriers.
                    let (z_st, z_file) = make_reg(108, Vec::new());
                    let z_fd = sp_proc.lock().allocate_fd(z_file).unwrap();
                    assert_eq!(
                        sys_write_with_flags(z_fd, core::ptr::null(), 0, 0x02),
                        Ok(0)
                    );
                    assert_eq!(z_st.lock().barriers, 0);
                    let _ = sp_proc.lock().remove_fd(z_fd);

                    // EventFd with RWF_DSYNC: pin EventFd, replace the fd table slot with
                    // a regular file BEFORE dispatch (B-R7-5), and verify dispatch writes
                    // to the already-pinned EventFd without touching the replacement file.
                    let ev = crate::event_fd::create_eventfd(0, false, true).unwrap();
                    let ev_id = ev.id;
                    let creds = sp_proc.lock().shared_credentials();
                    let auth = creds.begin_authorization();
                    let (cap_id, grant) = sp_proc
                        .lock()
                        .allocate_capability_authorized_in_place(
                            auth,
                            cap::CapEntry::new(
                                cap::CapObject::EventFd(ev_id),
                                cap::CapRights::WRITE,
                            ),
                        )
                        .unwrap();
                    grant.audit();
                    let ev_file = FileDescriptor::try_new(
                        EventFdFile::new_with_cached(cap_id, ev_id, Some(ev.clone())),
                        mm::HeapClass::SocketObject,
                    )
                    .unwrap();
                    let ev_keep = ev_file.try_clone().unwrap();
                    let ev_fd = sp_proc.lock().allocate_fd(ev_file).unwrap();
                    let pinned_ev = pin_write_fd(ev_fd, Some(&sp_proc)).unwrap();
                    assert!(matches!(pinned_ev, WriteFd::EventFd(_)));
                    let (repl_st, repl_file) = make_reg(109, Vec::new());
                    let old_ev_fd = sp_proc
                        .lock()
                        .replace_fd_charged(ev_fd, repl_file)
                        .unwrap()
                        .unwrap();
                    drop(old_ev_fd);
                    let val = 7u64.to_ne_bytes();
                    assert_eq!(
                        dispatch_pinned_write_with_flags(
                            pinned_ev,
                            val.as_ptr(),
                            8,
                            8,
                            0x02,
                            |dst, src| {
                                assert_eq!(src, val.as_ptr());
                                dst.copy_from_slice(&val);
                                Ok(())
                            },
                        ),
                        Ok(8)
                    );
                    assert!(
                        repl_st.lock().buf.is_empty() && repl_st.lock().barriers == 0,
                        "concurrent fd replacement must never redirect pinned EventFd dispatch"
                    );
                    let mut read_back = [0u8; 8];
                    ev.read_with_commit(8, &mut |b| {
                        read_back.copy_from_slice(b);
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(u64::from_ne_bytes(read_back), 7);
                    drop(ev_keep);
                    let _ = sp_proc.lock().remove_fd(ev_fd);

                    // Single-frame FUSE reply (64 KiB + 16 B header) with RWF_DSYNC (B-R7-6).
                    let ep = crate::fuse_channel::FuseDevEndpoint::open_new().unwrap();
                    let ch = ep.channel();
                    ch.bind_mount().unwrap();
                    let mut init_buf = [0u8; 256];
                    let n_init = ep.read(&mut init_buf, true).unwrap();
                    assert_eq!(n_init, crate::fuse_channel::FUSE_IN_HEADER_LEN + 64);
                    let init_unique = u64::from_le_bytes(init_buf[8..16].try_into().unwrap());
                    let mut init_rep = [0u8; crate::fuse_channel::FUSE_OUT_HEADER_LEN + 64];
                    let init_rep_len = init_rep.len() as u32;
                    init_rep[0..4].copy_from_slice(&init_rep_len.to_le_bytes());
                    init_rep[8..16].copy_from_slice(&init_unique.to_le_bytes());
                    init_rep[16..20]
                        .copy_from_slice(&crate::fuse_channel::FUSE_KERNEL_VERSION.to_le_bytes());
                    init_rep[20..24].copy_from_slice(
                        &crate::fuse_channel::FUSE_KERNEL_MINOR_VERSION.to_le_bytes(),
                    );
                    ep.write(&init_rep).unwrap();

                    ch.enqueue_async(crate::fuse_channel::FUSE_READ, 42, 0, 0, 0, &[]);
                    let mut req_in = [0u8; 256];
                    let n_req = ep.read(&mut req_in, true).unwrap();
                    assert!(n_req >= crate::fuse_channel::FUSE_IN_HEADER_LEN);
                    let req_unique = u64::from_le_bytes(req_in[8..16].try_into().unwrap());

                    struct MockFuseDevFile(crate::fuse_channel::FuseDevEndpoint);
                    impl FileOps for MockFuseDevFile {
                        fn clone_box(&self) -> Result<FileDescriptor, ()> {
                            FileDescriptor::try_new(Self(self.0.clone()), mm::HeapClass::Vfs)
                                .map_err(|_| ())
                        }
                        fn as_any(&self) -> &dyn core::any::Any {
                            self
                        }
                        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                            self
                        }
                        fn type_name(&self) -> &'static str {
                            "MockFuseDevFile"
                        }
                        fn status_flags(&self) -> Result<u32, SyscallError> {
                            Ok(0o2)
                        }
                        fn supports_write_file(&self) -> bool {
                            true
                        }
                        fn fuse_dev_endpoint(
                            &self,
                        ) -> Option<crate::fuse_channel::FuseDevEndpoint> {
                            Some(self.0.clone())
                        }
                    }
                    let fuse_fd = sp_proc
                        .lock()
                        .allocate_fd(
                            FileDescriptor::try_new(
                                MockFuseDevFile(ep.clone()),
                                mm::HeapClass::Vfs,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    let pinned_fuse = pin_write_fd(fuse_fd, Some(&sp_proc)).unwrap();
                    let frame_len = crate::fuse_channel::FUSE_OUT_HEADER_LEN + 65536;
                    let mut reply_frame = alloc::vec![0x5au8; frame_len];
                    reply_frame[0..4].copy_from_slice(&(frame_len as u32).to_le_bytes());
                    reply_frame[4..8].fill(0);
                    reply_frame[8..16].copy_from_slice(&req_unique.to_le_bytes());
                    assert_eq!(
                        dispatch_pinned_write_with_flags(
                            pinned_fuse,
                            reply_frame.as_ptr(),
                            frame_len,
                            frame_len,
                            0x02,
                            |dst, src| {
                                assert_eq!(src, reply_frame.as_ptr());
                                assert_eq!(dst.len(), frame_len);
                                dst.copy_from_slice(&reply_frame);
                                Ok(())
                            },
                        ),
                        Ok(frame_len),
                        "64 KiB + 16 B FUSE reply with RWF_DSYNC must stay single-frame"
                    );
                    let _ = sp_proc.lock().remove_fd(fuse_fd);
                    ch.abort();
                }

                sp_proc.lock().cgroup_id = 0;
                let _ = crate::cgroup::delete_cgroup(sp_cg.id());
            }

            // Blocking splice hitting exhausted storage EAGAIN on AlwaysReady direct file
            // must return EAGAIN in 1 attempt (never spin indefinitely).
            pipe_q.lock().extend_from_slice(&[0xEEu8; 64]);
            let (busy_st, busy_fd) = make_reg(105, Vec::new());
            busy_st.lock().write_err = Some(SyscallError::EAGAIN);
            let res = sys_splice_resolved(pipe_fd, Some(999), None, busy_fd, None, None, 64, false);
            assert_eq!(res, Err(SyscallError::EAGAIN));
            assert_eq!(busy_st.lock().write_attempts, 1);
            assert_eq!(
                pipe_q.lock().len(),
                64,
                "EAGAIN write leaves pipe bytes unconsumed"
            );
        }

        // 3) `copy_file_range` (C26 / B-R5-7): offset-copyout EFAULT after positive
        //    progress MUST still execute `sync_barrier(0)` exactly once.
        {
            let (src_st, src_fd) = make_reg(106, alloc::vec![0x55u8; 4096]);
            let (dst_st, dst_fd) = make_reg(107, Vec::new());
            let mut in_written = None;
            let res = sys_copy_file_range_resolved(
                &src_fd,
                &dst_fd,
                Some(0),
                Some(0),
                4096,
                |off| {
                    in_written = Some(off);
                    Ok(())
                },
                |_off| Err(SyscallError::EFAULT),
            );
            assert_eq!(res, Err(SyscallError::EFAULT));
            assert_eq!(in_written, Some(4096));
            assert_eq!(src_st.lock().pos, 0);
            assert_eq!(dst_st.lock().buf.len(), 4096);
            assert_eq!(
                dst_st.lock().barriers,
                1,
                "copy_file_range must execute sync_barrier even when offset copyout fails"
            );

            // When both copyout fails (EFAULT) and barrier fails (EIO), EIO takes precedence.
            dst_st.lock().barriers = 0;
            dst_st.lock().barrier_err = Some(SyscallError::EIO);
            let res2 = sys_copy_file_range_resolved(
                &src_fd,
                &dst_fd,
                Some(0),
                Some(0),
                4096,
                |_| Err(SyscallError::EFAULT),
                |_| Err(SyscallError::EFAULT),
            );
            assert_eq!(res2, Err(SyscallError::EIO));
            assert_eq!(dst_st.lock().barriers, 1);
        }
    }

    #[test]
    fn audit_444_large_read_and_readv_loop_regular_files_only() {
        use crate::process::{FileDescriptor, FileOps, Process, ProcessNameSnapshot};
        use core::sync::atomic::{AtomicUsize, Ordering};

        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct MemFileState {
            data: Vec<u8>,
            pos: usize,
            read_calls: usize,
            is_regular: bool,
        }
        struct MemFileDirect(Arc<spin::Mutex<MemFileState>>);
        impl crate::poll::DirectRwInline for MemFileDirect {
            fn is_regular_file(&self) -> bool {
                self.0.lock().is_regular
            }
            fn read_with_commit(
                &self,
                out: &mut [u8],
                commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                let mut st = self.0.lock();
                st.read_calls += 1;
                let avail = st.data.len().saturating_sub(st.pos).min(out.len());
                out[..avail].copy_from_slice(&st.data[st.pos..st.pos + avail]);
                commit(&out[..avail])?;
                st.pos += avail;
                Ok(avail)
            }
            fn write(&self, _buf: &[u8]) -> SyscallResult {
                Err(SyscallError::EBADF)
            }
        }
        struct MemFile(Arc<spin::Mutex<MemFileState>>);
        impl FileOps for MemFile {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(Self(Arc::clone(&self.0)), mm::HeapClass::Vfs)
                    .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "Audit444MemFile"
            }
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(0) // O_RDONLY
            }
            fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
                Some(crate::poll::OwnedDirectRw::from_inline_ops(MemFileDirect(
                    Arc::clone(&self.0),
                )))
            }
        }

        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("read-loop", ""),
            120,
        )
        .unwrap();
        let prev_pid = crate::process::current_pid();
        crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Restore {
            prev: Option<ProcessId>,
            pid: ProcessId,
            proc_arc: ProcessArc,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev);
                crate::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        crate::process::set_current_pid(Some(pid));
        let _restore = Restore {
            prev: prev_pid,
            pid,
            proc_arc: Arc::clone(&proc_arc),
        };

        struct HostSliceSink<'a>(core::cell::RefCell<&'a mut [u8]>);
        impl DirectReadSink for HostSliceSink<'_> {
            fn copy_chunk(&self, offset: usize, bytes: &[u8]) -> Result<(), SyscallError> {
                let mut buf = self.0.borrow_mut();
                buf[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            fn advance(&mut self, _n: usize) {}
        }

        struct HostScatterSink<'a> {
            segs: core::cell::RefCell<[&'a mut [u8]; 2]>,
            pos: usize,
        }
        impl DirectReadSink for HostScatterSink<'_> {
            fn copy_chunk(&self, _offset: usize, bytes: &[u8]) -> Result<(), SyscallError> {
                let mut segs = self.segs.borrow_mut();
                let mut cursor = self.pos;
                let mut rem = bytes;
                for seg in segs.iter_mut() {
                    if cursor >= seg.len() {
                        cursor -= seg.len();
                        continue;
                    }
                    let take = rem.len().min(seg.len() - cursor);
                    seg[cursor..cursor + take].copy_from_slice(&rem[..take]);
                    rem = &rem[take..];
                    cursor = 0;
                    if rem.is_empty() {
                        break;
                    }
                }
                Ok(())
            }
            fn advance(&mut self, n: usize) {
                self.pos += n;
            }
        }

        // 1) Regular 1 MiB file: read(256 KiB) returns full 262144 bytes (8 x 32 KiB chunks).
        let payload: Vec<u8> = (0..(1024 * 1024))
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let reg_st = Arc::new(spin::Mutex::new(MemFileState {
            data: payload.clone(),
            pos: 0,
            read_calls: 0,
            is_regular: true,
        }));
        let reg_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MemFileDirect(Arc::clone(&reg_st)));
        let reg_fd = proc_arc
            .lock()
            .allocate_fd(
                FileDescriptor::try_new(MemFile(Arc::clone(&reg_st)), mm::HeapClass::Vfs).unwrap(),
            )
            .unwrap();
        let mut out_256k = alloc::vec![0u8; 256 * 1024];
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out_256k.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&reg_direct, 256 * 1024, &mut sink),
                Ok(256 * 1024)
            );
        }
        assert_eq!(out_256k.as_slice(), &payload[..256 * 1024]);
        assert_eq!(reg_st.lock().pos, 256 * 1024);
        assert_eq!(reg_st.lock().read_calls, 8);

        // 2) Regular file: readv(100 KiB + 156 KiB = 256 KiB) returns full 262144 bytes.
        let mut seg_a = alloc::vec![0u8; 100 * 1024];
        let mut seg_b = alloc::vec![0u8; 156 * 1024];
        {
            let mut scatter = HostScatterSink {
                segs: core::cell::RefCell::new([seg_a.as_mut_slice(), seg_b.as_mut_slice()]),
                pos: 0,
            };
            assert_eq!(
                read_direct_dispatch_with_sink(&reg_direct, 256 * 1024, &mut scatter),
                Ok(256 * 1024)
            );
        }
        assert_eq!(seg_a.as_slice(), &payload[256 * 1024..356 * 1024]);
        assert_eq!(seg_b.as_slice(), &payload[356 * 1024..512 * 1024]);

        // 3) Regular file shorter than request (100 KiB): read(256 KiB) stops cleanly at EOF.
        let short_st = Arc::new(spin::Mutex::new(MemFileState {
            data: payload[..100 * 1024].to_vec(),
            pos: 0,
            read_calls: 0,
            is_regular: true,
        }));
        let short_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MemFileDirect(Arc::clone(&short_st)));
        let short_fd = proc_arc
            .lock()
            .allocate_fd(
                FileDescriptor::try_new(MemFile(Arc::clone(&short_st)), mm::HeapClass::Vfs)
                    .unwrap(),
            )
            .unwrap();
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out_256k.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&short_direct, 256 * 1024, &mut sink),
                Ok(100 * 1024)
            );
        }
        assert_eq!(&out_256k[..100 * 1024], &payload[..100 * 1024]);

        // 4) Non-regular stream (char dev / pipe-like): read(256 KiB) and readv(256 KiB)
        //    must NOT loop past the first 32 KiB chunk (prevents blocking after progress).
        let stream_st = Arc::new(spin::Mutex::new(MemFileState {
            data: payload[..128 * 1024].to_vec(),
            pos: 0,
            read_calls: 0,
            is_regular: false,
        }));
        let stream_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MemFileDirect(Arc::clone(&stream_st)));
        let stream_fd = proc_arc
            .lock()
            .allocate_fd(
                FileDescriptor::try_new(MemFile(Arc::clone(&stream_st)), mm::HeapClass::Vfs)
                    .unwrap(),
            )
            .unwrap();
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out_256k.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&stream_direct, 256 * 1024, &mut sink),
                Ok(32 * 1024)
            );
        }
        assert_eq!(
            stream_st.lock().read_calls,
            1,
            "non-regular stream read must issue only ONE underlying read"
        );
        {
            let mut scatter = HostScatterSink {
                segs: core::cell::RefCell::new([seg_a.as_mut_slice(), seg_b.as_mut_slice()]),
                pos: 0,
            };
            assert_eq!(
                read_direct_dispatch_with_sink(&stream_direct, 256 * 1024, &mut scatter),
                Ok(32 * 1024)
            );
        }
        assert_eq!(
            stream_st.lock().read_calls,
            2,
            "non-regular stream readv must issue only ONE underlying read"
        );

        // 5) kc-fs-syscalls-8: preadv2 / pwritev2 with RWF_NOWAIT or RWF_HIPRI must fail
        //    closed with EOPNOTSUPP immediately without invoking the descriptor.
        let calls_before = reg_st.lock().read_calls;
        let single_iov = [Iovec {
            iov_base: out_256k.as_mut_ptr() as *const u8,
            iov_len: 4096,
        }];
        for unsupported in [RWF_NOWAIT, RWF_HIPRI, RWF_NOWAIT | RWF_DSYNC] {
            assert_eq!(
                sys_preadv2(reg_fd, single_iov.as_ptr(), 1, 0, 0, unsupported),
                Err(SyscallError::EOPNOTSUPP)
            );
            assert_eq!(
                sys_preadv2(
                    reg_fd,
                    single_iov.as_ptr(),
                    1,
                    (-1i64) as u64,
                    u64::MAX,
                    unsupported
                ),
                Err(SyscallError::EOPNOTSUPP)
            );
            assert_eq!(
                sys_pwritev2(reg_fd, single_iov.as_ptr(), 1, 0, 0, unsupported),
                Err(SyscallError::EOPNOTSUPP)
            );
        }
        assert_eq!(
            reg_st.lock().read_calls,
            calls_before,
            "unsupported RWF_* flags must fail closed before touching the file"
        );

        // 6) kc-fs-syscalls-11: fast_open_create_with_reservation must reserve the fd slot
        //    BEFORE calling fast_open_create_abs, preventing orphaned files on EMFILE and
        //    cancelling reservations cleanly on create error / Ok(None).
        let files_ptr = {
            let proc = proc_arc.lock();
            Arc::as_ptr(&proc.files) as usize
        };
        let occupied = proc_arc.lock().total_fd_charge_count();
        let full_limit = occupied as u32;
        let create_calls = AtomicUsize::new(0);
        let res_full = fast_open_create_with_reservation(files_ptr, true, full_limit, || {
            // lint-fetch-add: allow (test invocation counter)
            create_calls.fetch_add(1, Ordering::AcqRel);
            Ok(Some(
                FileDescriptor::try_new(MemFile(Arc::clone(&short_st)), mm::HeapClass::Vfs)
                    .unwrap(),
            ))
        });
        assert_eq!(res_full, Some(Err(SyscallError::EMFILE)));
        assert_eq!(
            create_calls.load(Ordering::Acquire),
            0,
            "EMFILE must return BEFORE creating the file on disk"
        );
        assert_eq!(proc_arc.lock().total_fd_charge_count(), occupied);

        // With 1 free slot, EEXIST and Ok(None) must cancel the reservation cleanly.
        let one_free_limit = (occupied + 1) as u32;
        assert_eq!(
            fast_open_create_with_reservation(files_ptr, true, one_free_limit, || {
                Err(SyscallError::EEXIST)
            }),
            Some(Err(SyscallError::EEXIST))
        );
        assert_eq!(proc_arc.lock().total_fd_charge_count(), occupied);

        assert_eq!(
            fast_open_create_with_reservation(files_ptr, true, one_free_limit, || Ok(None)),
            None
        );
        assert_eq!(proc_arc.lock().total_fd_charge_count(), occupied);

        // Successful creation commits into the reserved slot with CLOEXEC honored.
        let ok_fd = fast_open_create_with_reservation(files_ptr, true, one_free_limit, || {
            Ok(Some(
                FileDescriptor::try_new(MemFile(Arc::clone(&short_st)), mm::HeapClass::Vfs)
                    .unwrap(),
            ))
        })
        .expect("fast open must return Some")
        .expect("fast open must succeed") as i32;
        assert_eq!(proc_arc.lock().total_fd_charge_count(), occupied + 1);
        assert!(proc_arc.lock().is_fd_cloexec(ok_fd));
        let _ = proc_arc.lock().remove_fd(ok_fd);
        let _ = proc_arc.lock().remove_fd(reg_fd);
        let _ = proc_arc.lock().remove_fd(short_fd);
        let _ = proc_arc.lock().remove_fd(stream_fd);
    }

    #[test]
    fn audit_444_large_read_signal_partial_and_error_semantics() {
        use crate::process::{Process, ProcessNameSnapshot};
        use crate::signal::Signal;

        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct MockReadState {
            data: Vec<u8>,
            pos: usize,
            read_calls: usize,
            max_per_call: Option<usize>,
            second_call_max: Option<usize>,
            fail_on_call: Option<usize>,
        }
        struct MockReadDirect(Arc<spin::Mutex<MockReadState>>);
        impl crate::poll::DirectRwInline for MockReadDirect {
            fn is_regular_file(&self) -> bool {
                true
            }
            fn read_with_commit(
                &self,
                out: &mut [u8],
                commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                let mut st = self.0.lock();
                st.read_calls += 1;
                let call = st.read_calls;
                if st.fail_on_call == Some(call) {
                    return Err(SyscallError::EIO);
                }
                let cap = if call == 2 {
                    st.second_call_max.or(st.max_per_call).unwrap_or(out.len())
                } else {
                    st.max_per_call.unwrap_or(out.len())
                };
                let avail = st.data.len().saturating_sub(st.pos).min(out.len()).min(cap);
                out[..avail].copy_from_slice(&st.data[st.pos..st.pos + avail]);
                commit(&out[..avail])?;
                st.pos += avail;
                Ok(avail)
            }
            fn write(&self, _buf: &[u8]) -> SyscallResult {
                Err(SyscallError::EBADF)
            }
        }

        struct HostSliceSink<'a>(core::cell::RefCell<&'a mut [u8]>);
        impl DirectReadSink for HostSliceSink<'_> {
            fn copy_chunk(&self, offset: usize, bytes: &[u8]) -> Result<(), SyscallError> {
                let mut buf = self.0.borrow_mut();
                buf[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            fn advance(&mut self, _n: usize) {}
        }

        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("read-edge", ""),
            120,
        )
        .unwrap();
        let prev_pid = crate::process::current_pid();
        crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct Restore {
            prev: Option<ProcessId>,
            pid: ProcessId,
            proc_arc: ProcessArc,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev);
                crate::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        crate::process::set_current_pid(Some(pid));
        let _restore = Restore {
            prev: prev_pid,
            pid,
            proc_arc: Arc::clone(&proc_arc),
        };

        let payload: Vec<u8> = (0..(128 * 1024))
            .map(|i| ((i * 29 + 13) & 0xff) as u8)
            .collect();
        let mut out = alloc::vec![0u8; 128 * 1024];

        // 1) Pending SIGKILL breaks after chunk 1 returning partial Ok(32 KiB) with read_calls == 1.
        proc_arc.lock().pending_signals.set(Signal::SIGKILL);
        let sig_st = Arc::new(spin::Mutex::new(MockReadState {
            data: payload.clone(),
            pos: 0,
            read_calls: 0,
            max_per_call: None,
            second_call_max: None,
            fail_on_call: None,
        }));
        let sig_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MockReadDirect(Arc::clone(&sig_st)));
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&sig_direct, 128 * 1024, &mut sink),
                Ok(32 * 1024)
            );
        }
        assert_eq!(sig_st.lock().read_calls, 1);
        assert_eq!(&out[..32 * 1024], &payload[..32 * 1024]);
        proc_arc.lock().pending_signals.clear(Signal::SIGKILL);

        // 2) Partial chunk (n < chunk) stops early without issuing extra reads.
        out.fill(0);
        let partial_st = Arc::new(spin::Mutex::new(MockReadState {
            data: payload.clone(),
            pos: 0,
            read_calls: 0,
            max_per_call: Some(16 * 1024),
            second_call_max: None,
            fail_on_call: None,
        }));
        let partial_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MockReadDirect(Arc::clone(&partial_st)));
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&partial_direct, 128 * 1024, &mut sink),
                Ok(16 * 1024)
            );
        }
        assert_eq!(partial_st.lock().read_calls, 1);
        assert_eq!(&out[..16 * 1024], &payload[..16 * 1024]);

        out.fill(0);
        let partial2_st = Arc::new(spin::Mutex::new(MockReadState {
            data: payload.clone(),
            pos: 0,
            read_calls: 0,
            max_per_call: None,
            second_call_max: Some(12 * 1024),
            fail_on_call: None,
        }));
        let partial2_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MockReadDirect(Arc::clone(&partial2_st)));
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&partial2_direct, 128 * 1024, &mut sink),
                Ok(44 * 1024)
            );
        }
        assert_eq!(partial2_st.lock().read_calls, 2);
        assert_eq!(&out[..44 * 1024], &payload[..44 * 1024]);

        // 3) Err(EIO) on chunk 2 returns partial progress Ok(32 KiB); Err(EIO) on chunk 1 returns Err(EIO).
        out.fill(0);
        let err2_st = Arc::new(spin::Mutex::new(MockReadState {
            data: payload.clone(),
            pos: 0,
            read_calls: 0,
            max_per_call: None,
            second_call_max: None,
            fail_on_call: Some(2),
        }));
        let err2_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MockReadDirect(Arc::clone(&err2_st)));
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&err2_direct, 128 * 1024, &mut sink),
                Ok(32 * 1024)
            );
        }
        assert_eq!(err2_st.lock().read_calls, 2);
        assert_eq!(&out[..32 * 1024], &payload[..32 * 1024]);

        let err1_st = Arc::new(spin::Mutex::new(MockReadState {
            data: payload,
            pos: 0,
            read_calls: 0,
            max_per_call: None,
            second_call_max: None,
            fail_on_call: Some(1),
        }));
        let err1_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(MockReadDirect(Arc::clone(&err1_st)));
        {
            let mut sink = HostSliceSink(core::cell::RefCell::new(out.as_mut_slice()));
            assert_eq!(
                read_direct_dispatch_with_sink(&err1_direct, 128 * 1024, &mut sink),
                Err(SyscallError::EIO)
            );
        }
        assert_eq!(err1_st.lock().read_calls, 1);
    }

    #[test]
    fn audit_444_copy_loops_dirty_throttle_and_rlimit_fsize_enforcement() {
        use crate::process::{FileDescriptor, FileOps, Process, ProcessNameSnapshot, RLIMIT_FSIZE};

        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct MemRwState {
            ino: u64,
            buf: Vec<u8>,
            pos: usize,
            is_regular: bool,
        }
        struct MemRwDirect(Arc<spin::Mutex<MemRwState>>);
        impl crate::poll::DirectRwInline for MemRwDirect {
            fn is_regular_file(&self) -> bool {
                self.0.lock().is_regular
            }
            fn current_write_offset(&self, _rwf_flags: u32) -> Option<u64> {
                let st = self.0.lock();
                if st.is_regular {
                    Some(st.pos as u64)
                } else {
                    None
                }
            }
            fn read_with_commit(
                &self,
                out: &mut [u8],
                commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                let mut st = self.0.lock();
                let avail = st.buf.len().saturating_sub(st.pos).min(out.len());
                out[..avail].copy_from_slice(&st.buf[st.pos..st.pos + avail]);
                commit(&out[..avail])?;
                st.pos += avail;
                Ok(avail)
            }
            fn pread(&self, offset: u64, out: &mut [u8]) -> SyscallResult {
                let st = self.0.lock();
                let start = offset as usize;
                let avail = st.buf.len().saturating_sub(start).min(out.len());
                out[..avail].copy_from_slice(&st.buf[start..start + avail]);
                Ok(avail)
            }
            fn write(&self, data: &[u8]) -> SyscallResult {
                let mut st = self.0.lock();
                let start = st.pos;
                let end = start + data.len();
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[start..end].copy_from_slice(data);
                st.pos = end;
                Ok(data.len())
            }
            fn write_flags(&self, data: &[u8], _rwf_flags: u32) -> SyscallResult {
                self.write(data)
            }
            fn pwrite(&self, offset: u64, data: &[u8]) -> SyscallResult {
                let mut st = self.0.lock();
                let start = offset as usize;
                let end = start + data.len();
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[start..end].copy_from_slice(data);
                Ok(data.len())
            }
            fn pwrite_flags(&self, offset: u64, data: &[u8], _rwf_flags: u32) -> SyscallResult {
                self.pwrite(offset, data)
            }
        }
        struct MemRwFile(Arc<spin::Mutex<MemRwState>>);
        impl FileOps for MemRwFile {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(Self(Arc::clone(&self.0)), mm::HeapClass::Vfs)
                    .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "Audit444MemRwFile"
            }
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(0o2) // O_RDWR
            }
            fn stat(&self) -> Result<crate::VfsStat, SyscallError> {
                let st = self.0.lock();
                let mode = if st.is_regular {
                    S_IFREG_MODE | 0o644
                } else {
                    0o020000 | 0o666
                };
                Ok(crate::VfsStat {
                    dev: 1,
                    ino: st.ino,
                    nlink: 1,
                    mode,
                    uid: 0,
                    gid: 0,
                    pad0: 0,
                    rdev: 0,
                    size: st.buf.len() as i64,
                    blksize: 4096,
                    blocks: st.buf.len().div_ceil(512) as i64,
                    atime_sec: 0,
                    atime_nsec: 0,
                    mtime_sec: 0,
                    mtime_nsec: 0,
                    ctime_sec: 0,
                    ctime_nsec: 0,
                    unused0: 0,
                    unused1: 0,
                    unused2: 0,
                })
            }
            fn try_seek_fast(&self, delta: i64, whence: i32) -> Option<Result<u64, SyscallError>> {
                if whence != 1 {
                    return None;
                }
                let mut st = self.0.lock();
                let next = (st.pos as i64).saturating_add(delta).max(0) as usize;
                st.pos = next;
                Some(Ok(next as u64))
            }
            fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
                Some(crate::poll::OwnedDirectRw::from_inline_ops(MemRwDirect(
                    Arc::clone(&self.0),
                )))
            }
        }
        struct MockPipeRead {
            id: u64,
            queue: Arc<spin::Mutex<Vec<u8>>>,
        }
        impl FileOps for MockPipeRead {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    Self {
                        id: self.id,
                        queue: Arc::clone(&self.queue),
                    },
                    mm::HeapClass::Vfs,
                )
                .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "Audit444MockPipeRead"
            }
            fn pipe_id(&self) -> Option<u64> {
                Some(self.id)
            }
            fn pipe_is_read_end(&self) -> Option<bool> {
                Some(true)
            }
            fn pipe_read_with_partial_commit_opt_nonblock(
                &self,
                buf: &mut [u8],
                _nonblock: bool,
                commit: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
            ) -> Result<usize, SyscallError> {
                let take = {
                    let q = self.queue.lock();
                    if q.is_empty() {
                        return Ok(0);
                    }
                    let n = q.len().min(buf.len());
                    buf[..n].copy_from_slice(&q[..n]);
                    n
                };
                let accepted = commit(&buf[..take])?;
                let mut q = self.queue.lock();
                let drop_n = accepted.min(q.len());
                q.drain(..drop_n);
                Ok(accepted)
            }
        }
        struct MockPipeWrite {
            id: u64,
            written: Arc<spin::Mutex<Vec<u8>>>,
        }
        impl FileOps for MockPipeWrite {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    Self {
                        id: self.id,
                        written: Arc::clone(&self.written),
                    },
                    mm::HeapClass::Vfs,
                )
                .map_err(|_| ())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "Audit444MockPipeWrite"
            }
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(0o1) // O_WRONLY
            }
            fn pipe_id(&self) -> Option<u64> {
                Some(self.id)
            }
            fn pipe_is_read_end(&self) -> Option<bool> {
                Some(false)
            }
            fn pipe_write_partial_opt_nonblock(
                &self,
                data: &[u8],
                _nonblock: bool,
            ) -> Result<usize, SyscallError> {
                self.written.lock().extend_from_slice(data);
                Ok(data.len())
            }
        }

        let make_reg = |ino: u64, data: Vec<u8>, is_regular: bool| {
            let st = Arc::new(spin::Mutex::new(MemRwState {
                ino,
                buf: data,
                pos: 0,
                is_regular,
            }));
            let fd =
                FileDescriptor::try_new(MemRwFile(Arc::clone(&st)), mm::HeapClass::Vfs).unwrap();
            (st, fd)
        };

        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("fsize-bdi", ""),
            120,
        )
        .unwrap();
        let prev_pid = crate::process::current_pid();
        crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        struct RestoreProc {
            prev: Option<ProcessId>,
            pid: ProcessId,
            proc_arc: ProcessArc,
        }
        impl Drop for RestoreProc {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.prev);
                crate::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        crate::process::set_current_pid(Some(pid));
        let _restore_proc = RestoreProc {
            prev: prev_pid,
            pid,
            proc_arc: Arc::clone(&proc_arc),
        };

        // ---- Part A (kc-fs-syscalls-9): sendfile, copy_file_range, splice invoke balance_dirty_pages ----
        {
            fn noop_wb(_target: usize, _nonblocking: bool) -> usize {
                0
            }
            let _restore_wb = mm::page_cache::ScopedWritebackHookGuard::replace(noop_wb);
            let max_pages = mm::page_cache::PAGE_CACHE.max_pages().max(1);
            mm::page_cache::add_external_dirty_pages(max_pages);
            struct CleanupDirty(u64);
            impl Drop for CleanupDirty {
                fn drop(&mut self) {
                    mm::page_cache::sub_external_dirty_pages(self.0);
                }
            }
            let _cleanup_dirty = CleanupDirty(max_pages);
            assert!(mm::page_cache::needs_dirty_throttle());

            let big = alloc::vec![0x7Au8; 128 * 1024];

            // 1. copy_file_range -> buffered regular file triggers dirty throttling (>= 2: yield + exit)
            let (_, src_cfr) = make_reg(501, big.clone(), true);
            let (_, dst_cfr) = make_reg(502, Vec::new(), true);
            let t0 = mm::page_cache::dirty_throttle_events();
            assert_eq!(
                sys_copy_file_range_resolved(
                    &src_cfr,
                    &dst_cfr,
                    Some(0),
                    Some(0),
                    big.len(),
                    |_| Ok(()),
                    |_| Ok(()),
                ),
                Ok(big.len())
            );
            let t1 = mm::page_cache::dirty_throttle_events();
            assert!(
                t1 >= t0 + 2,
                "copy_file_range(128 KiB) must invoke balance_dirty_pages at 64 KiB yield and exit (delta={})",
                t1 - t0
            );

            // 2. sendfile -> buffered regular file triggers dirty throttling
            let (_, src_sf) = make_reg(503, big.clone(), true);
            let (_, dst_sf) = make_reg(504, Vec::new(), true);
            let t2 = mm::page_cache::dirty_throttle_events();
            assert_eq!(
                sys_sendfile_resolved(&src_sf, &dst_sf, Some(0), big.len(), |_| Ok(())),
                Ok(big.len())
            );
            let t3 = mm::page_cache::dirty_throttle_events();
            assert!(
                t3 >= t2 + 2,
                "sendfile(128 KiB) to regular file must invoke balance_dirty_pages (delta={})",
                t3 - t2
            );

            // 3. sendfile -> pipe does NOT trigger dirty-page throttling
            let (_, src_sf_pipe) = make_reg(505, big.clone(), true);
            let pipe_sink = FileDescriptor::try_new(
                MockPipeWrite {
                    id: 777,
                    written: Arc::new(spin::Mutex::new(Vec::new())),
                },
                mm::HeapClass::Vfs,
            )
            .unwrap();
            let t4 = mm::page_cache::dirty_throttle_events();
            assert_eq!(
                sys_sendfile_resolved(&src_sf_pipe, &pipe_sink, Some(0), big.len(), |_| Ok(())),
                Ok(big.len())
            );
            assert_eq!(
                mm::page_cache::dirty_throttle_events(),
                t4,
                "sendfile to a pipe must not trigger file dirty-page throttling"
            );

            // 4. splice (pipe -> buffered regular file) triggers dirty throttling
            let pipe_src = FileDescriptor::try_new(
                MockPipeRead {
                    id: 778,
                    queue: Arc::new(spin::Mutex::new(big.clone())),
                },
                mm::HeapClass::Vfs,
            )
            .unwrap();
            let (_, dst_sp) = make_reg(506, Vec::new(), true);
            let t5 = mm::page_cache::dirty_throttle_events();
            let (sp_n, _, _, sp_err) = sys_splice_resolved(
                pipe_src,
                Some(778),
                None,
                dst_sp,
                None,
                Some(0),
                big.len(),
                false,
            )
            .unwrap();
            assert_eq!(sp_n, big.len());
            assert_eq!(sp_err, None);
            let t6 = mm::page_cache::dirty_throttle_events();
            assert!(
                t6 >= t5 + 2,
                "splice(128 KiB) to regular file must invoke balance_dirty_pages (delta={})",
                t6 - t5
            );
        }

        // ---- Part B (kc-fs-syscalls-10): RLIMIT_FSIZE enforcement (SIGXFSZ + EFBIG) ----
        assert_eq!(crate::signal::Signal::SIGXFSZ.as_i32(), 25);
        assert_eq!(
            crate::signal::signal_name(crate::signal::Signal::SIGXFSZ),
            "SIGXFSZ"
        );

        // Block SIGXFSZ during multi-step assertions so `pending_kill` does not
        // abort subsequent sub-cases with EINTR; unblocked default-Terminate
        // behavior (`term_sig == 25`, `pending_kill == true`) is verified below.
        proc_arc.lock().blocked |= crate::signal::Signal::SIGXFSZ.bit();
        let clear_sigxfsz = || {
            let mut p = proc_arc.lock();
            p.discard_pending(crate::signal::Signal::SIGXFSZ);
            p.pending_kill
                .store(false, core::sync::atomic::Ordering::Release);
            p.group_fatal = false;
            p.term_sig = 0;
        };
        let is_sigxfsz_pending = || {
            proc_arc
                .lock()
                .pending_signals
                .is_pending(crate::signal::Signal::SIGXFSZ)
        };

        // Safe host-memory copy_in helper matching the hosted test harness pattern
        // (no active user CR3 in hosted unit tests).
        fn copy_from_host_slice(
            backing: &[u8],
        ) -> impl FnMut(&mut [u8], *const u8) -> Result<(), SyscallError> + '_ {
            move |dst, src| {
                let off = (src as usize).saturating_sub(backing.as_ptr() as usize);
                dst.copy_from_slice(&backing[off..off + dst.len()]);
                Ok(())
            }
        }

        // 1. Classic regression test from issue #444:
        //    RLIMIT_FSIZE = 4096 -> write(8192) returns 4096 (no SIGXFSZ),
        //    next write returns EFBIG with SIGXFSZ pending.
        let set_fsize = |limit: u64| {
            let proc = proc_arc.lock();
            let mut rlim = proc.effective_rlimit(RLIMIT_FSIZE);
            rlim.rlim_cur = limit;
            proc.set_rlimit(RLIMIT_FSIZE, rlim);
        };
        set_fsize(4096);
        clear_sigxfsz();
        let (w_st, w_file) = make_reg(601, Vec::new(), true);
        let w_fd = proc_arc.lock().allocate_fd(w_file).unwrap();
        let buf_8k = alloc::vec![0xABu8; 8192];
        assert_eq!(
            dispatch_pinned_write_with_flags(
                pin_write_fd(w_fd, Some(&proc_arc)).unwrap(),
                buf_8k.as_ptr(),
                buf_8k.len(),
                buf_8k.len(),
                0,
                copy_from_host_slice(&buf_8k),
            ),
            Ok(4096)
        );
        assert_eq!(w_st.lock().buf.len(), 4096);
        assert!(
            !is_sigxfsz_pending(),
            "partial write clamped to RLIMIT_FSIZE must not raise SIGXFSZ yet"
        );
        assert_eq!(
            dispatch_pinned_write_with_flags(
                pin_write_fd(w_fd, Some(&proc_arc)).unwrap(),
                buf_8k.as_ptr(),
                16,
                16,
                0,
                copy_from_host_slice(&buf_8k),
            ),
            Err(SyscallError::EFBIG)
        );
        assert!(
            is_sigxfsz_pending(),
            "write starting at/past RLIMIT_FSIZE must raise SIGXFSZ"
        );
        let _ = proc_arc.lock().remove_fd(w_fd);

        // 2. Multi-chunk boundary case: RLIMIT_FSIZE == 32768 (exact WRITE_CHUNK_BYTES),
        //    write(96 KiB) and pwrite(0, 96 KiB) must return 32768 WITHOUT spurious SIGXFSZ.
        set_fsize(32 * 1024);
        clear_sigxfsz();
        let (w32_st, w32_file) = make_reg(602, Vec::new(), true);
        let w32_fd = proc_arc.lock().allocate_fd(w32_file).unwrap();
        let buf_96k = alloc::vec![0xCDu8; 96 * 1024];
        assert_eq!(
            dispatch_pinned_write_with_flags(
                pin_write_fd(w32_fd, Some(&proc_arc)).unwrap(),
                buf_96k.as_ptr(),
                buf_96k.len(),
                buf_96k.len(),
                0,
                copy_from_host_slice(&buf_96k),
            ),
            Ok(32 * 1024)
        );
        assert_eq!(w32_st.lock().buf.len(), 32 * 1024);
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            dispatch_pinned_write_with_flags(
                pin_write_fd(w32_fd, Some(&proc_arc)).unwrap(),
                buf_96k.as_ptr(),
                1,
                1,
                0,
                copy_from_host_slice(&buf_96k),
            ),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());
        clear_sigxfsz();
        let w32_pos = classify_positioned_fd(w32_fd).unwrap();
        assert_eq!(
            pwrite_pinned_with_flags(&w32_pos, 0, buf_96k.len(), 0, |dst, off| {
                dst.copy_from_slice(&buf_96k[off..off + dst.len()]);
                Ok(())
            }),
            Ok(32 * 1024)
        );
        assert!(!is_sigxfsz_pending());
        let _ = proc_arc.lock().remove_fd(w32_fd);

        // 3. writev, pwrite64, pwritev2 enforce RLIMIT_FSIZE
        set_fsize(4096);
        clear_sigxfsz();
        let (wv_st, wv_file) = make_reg(603, Vec::new(), true);
        let wv_fd = proc_arc.lock().allocate_fd(wv_file).unwrap();
        let seg_3k = alloc::vec![0x11u8; 3000];
        let wv_iovs = [
            Iovec {
                iov_base: seg_3k.as_ptr(),
                iov_len: seg_3k.len(),
            },
            Iovec {
                iov_base: seg_3k.as_ptr(),
                iov_len: seg_3k.len(),
            },
        ];
        {
            let WriteFd::Buffered(target) = pin_write_fd(wv_fd, Some(&proc_arc)).unwrap() else {
                panic!("expected buffered write target");
            };
            let budget = check_rlimit_fsize_pinned_write(&target, 6000, 0).unwrap();
            assert_eq!(budget, 4096);
            assert_eq!(
                write_pinned_buffers_capped(&target, &wv_iovs, 0, budget, |ptr, len| {
                    let mut tmp = IoScratchBuffer::try_zeroed(len)?;
                    copy_from_host_slice(&seg_3k)(tmp.as_mut_slice(), ptr)?;
                    Ok(tmp)
                }),
                Ok(4096)
            );
            assert_eq!(wv_st.lock().buf.len(), 4096);
            assert!(!is_sigxfsz_pending());
            assert_eq!(
                check_rlimit_fsize_pinned_write(&target, 3000, 0),
                Err(SyscallError::EFBIG)
            );
            assert!(is_sigxfsz_pending());
        }

        let wv_pos = classify_positioned_fd(wv_fd).unwrap();
        clear_sigxfsz();
        assert_eq!(
            pwrite_pinned_with_flags(&wv_pos, 2048, 4096, 0, |dst, off| {
                dst.copy_from_slice(&buf_8k[off..off + dst.len()]);
                Ok(())
            }),
            Ok(2048)
        );
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            pwrite_pinned_with_flags(&wv_pos, 4096, 100, 0, |dst, off| {
                dst.copy_from_slice(&buf_8k[off..off + dst.len()]);
                Ok(())
            }),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());

        clear_sigxfsz();
        assert_eq!(
            check_rlimit_fsize_positioned_write(&wv_pos, 3000, 6000, 0),
            Ok(1096)
        );
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            check_rlimit_fsize_positioned_write(&wv_pos, 4096, 3000, 0),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());
        let _ = proc_arc.lock().remove_fd(wv_fd);

        // 4. sendfile, copy_file_range, splice enforce RLIMIT_FSIZE on regular-file destinations
        let (_, src_8k) = make_reg(604, buf_8k.clone(), true);
        let (dst_sf_st, dst_sf_fd) = make_reg(605, Vec::new(), true);
        clear_sigxfsz();
        assert_eq!(
            sys_sendfile_resolved(&src_8k, &dst_sf_fd, Some(0), 8192, |_| Ok(())),
            Ok(4096)
        );
        assert_eq!(dst_sf_st.lock().buf.len(), 4096);
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            sys_sendfile_resolved(&src_8k, &dst_sf_fd, Some(0), 8192, |_| Ok(())),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());

        let (dst_cfr_st, dst_cfr_fd) = make_reg(606, Vec::new(), true);
        clear_sigxfsz();
        assert_eq!(
            sys_copy_file_range_resolved(
                &src_8k,
                &dst_cfr_fd,
                Some(0),
                Some(1024),
                8192,
                |_| Ok(()),
                |_| Ok(()),
            ),
            Ok(3072)
        );
        assert_eq!(dst_cfr_st.lock().buf.len(), 4096);
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            sys_copy_file_range_resolved(
                &src_8k,
                &dst_cfr_fd,
                Some(0),
                Some(4096),
                64,
                |_| Ok(()),
                |_| Ok(()),
            ),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());

        let sp_queue = Arc::new(spin::Mutex::new(buf_8k.clone()));
        let sp_pipe = FileDescriptor::try_new(
            MockPipeRead {
                id: 779,
                queue: Arc::clone(&sp_queue),
            },
            mm::HeapClass::Vfs,
        )
        .unwrap();
        let (dst_sp_st, dst_sp_fd) = make_reg(607, Vec::new(), true);
        clear_sigxfsz();
        let (sp_n, _, _, _) = sys_splice_resolved(
            sp_pipe.try_clone().unwrap(),
            Some(779),
            None,
            dst_sp_fd.try_clone().unwrap(),
            None,
            Some(0),
            8192,
            false,
        )
        .unwrap();
        assert_eq!(sp_n, 4096);
        assert_eq!(dst_sp_st.lock().buf.len(), 4096);
        assert_eq!(sp_queue.lock().len(), 4096);
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            sys_splice_resolved(
                sp_pipe,
                Some(779),
                None,
                dst_sp_fd,
                None,
                Some(4096),
                64,
                false
            ),
            Err(SyscallError::EFBIG)
        );
        assert_eq!(
            sp_queue.lock().len(),
            4096,
            "splice failing with EFBIG must not consume pipe bytes"
        );
        assert!(is_sigxfsz_pending());

        // 5. Non-regular file writes ignore RLIMIT_FSIZE (matching Linux S_ISREG check)
        clear_sigxfsz();
        let (_, dev_file) = make_reg(608, Vec::new(), false);
        let dev_fd = proc_arc.lock().allocate_fd(dev_file).unwrap();
        assert_eq!(
            dispatch_pinned_write_with_flags(
                pin_write_fd(dev_fd, Some(&proc_arc)).unwrap(),
                buf_8k.as_ptr(),
                buf_8k.len(),
                buf_8k.len(),
                0,
                copy_from_host_slice(&buf_8k),
            ),
            Ok(8192)
        );
        assert!(!is_sigxfsz_pending());
        let _ = proc_arc.lock().remove_fd(dev_fd);

        // 6. Fast-leaf write/truncate/copy entry points bail out (`None`) under finite RLIMIT_FSIZE
        let files_ptr = {
            let proc = proc_arc.lock();
            Arc::as_ptr(&proc.files) as usize
        };
        assert!(sys_write_fast_on_cpu(0, pid, 0, buf_8k.as_ptr(), 64, files_ptr, 1).is_none());
        assert!(sys_pwrite64_fast_on_cpu(0, pid, files_ptr, 0, buf_8k.as_ptr(), 64, 0).is_none());
        assert!(sys_writev_fast_on_cpu(files_ptr, 0, wv_iovs.as_ptr(), 1).is_none());
        assert!(
            sys_pwritev_fast_on_cpu(0, pid, files_ptr, 0, wv_iovs.as_ptr(), 1, 0, 0, 0).is_none()
        );
        assert!(sys_ftruncate_fast_on_cpu(0, pid, 0, 8192).is_none());
        assert!(sys_truncate_abs_fast(b"/tmp/x\0".as_ptr(), 8192, 0, 0, 0).is_none());
        let mut off0 = 0i64;
        assert!(sys_sendfile_fast_on_cpu(0, pid, files_ptr, 0, 1, &mut off0, 64).is_none());
        let mut off1 = 0i64;
        assert!(sys_copy_file_range_fast_on_cpu(
            0, pid, files_ptr, 0, &mut off0, 1, &mut off1, 64, 0
        )
        .is_none());

        // 7. Helper newsize check: growing > limit fails with SIGXFSZ + EFBIG; shrinking succeeds.
        clear_sigxfsz();
        assert_eq!(
            crate::process::check_rlimit_fsize_newsize(8192, 6000),
            Ok(())
        );
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            crate::process::check_rlimit_fsize_newsize(1024, 4096),
            Ok(())
        );
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            crate::process::check_rlimit_fsize_newsize(1024, 4097),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());

        // 8. Unblocked default SIGXFSZ disposition triggers fatal termination
        //    metadata (`term_sig == 25`, `pending_kill == true`) alongside EFBIG.
        clear_sigxfsz();
        proc_arc.lock().blocked &= !crate::signal::Signal::SIGXFSZ.bit();
        assert_eq!(
            crate::process::check_rlimit_fsize_newsize(1024, 4097),
            Err(SyscallError::EFBIG)
        );
        {
            let p = proc_arc.lock();
            assert!(p.pending_signals.is_pending(crate::signal::Signal::SIGXFSZ));
            assert!(p.pending_kill.load(core::sync::atomic::Ordering::Acquire));
            assert_eq!(p.term_sig, 25);
        }

        // 9. O_DIRECT aligned RLIMIT_FSIZE clamping: rounds down to alignment
        //    instead of returning an unaligned length (which would trigger EINVAL),
        //    and returns EFBIG + SIGXFSZ when remaining headroom < align.
        clear_sigxfsz();
        proc_arc.lock().blocked |= crate::signal::Signal::SIGXFSZ.bit();
        assert_eq!(
            crate::process::check_rlimit_fsize_write_aligned(5000, 0, 8192, Some(4096), Some(pid)),
            Ok(4096)
        );
        assert!(!is_sigxfsz_pending());
        assert_eq!(
            crate::process::check_rlimit_fsize_write_aligned(
                5000,
                4096,
                4096,
                Some(4096),
                Some(pid),
            ),
            Err(SyscallError::EFBIG)
        );
        assert!(is_sigxfsz_pending());

        // 10. Pseudo-filesystem regular files (`enforces_rlimit_fsize() == false`)
        //     remain writable even when `RLIMIT_FSIZE == 0` (e.g. `/proc/<pid>/mem`).
        clear_sigxfsz();
        set_fsize(0);
        struct PseudoRegDirect(Arc<spin::Mutex<MemRwState>>);
        impl crate::poll::DirectRwInline for PseudoRegDirect {
            fn read_with_commit(
                &self,
                _buf: &mut [u8],
                _copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                Err(SyscallError::ENOSYS)
            }
            fn is_regular_file(&self) -> bool {
                true
            }
            fn enforces_rlimit_fsize(&self) -> bool {
                false
            }
            fn current_write_offset(&self, _rwf_flags: u32) -> Option<u64> {
                Some(self.0.lock().pos as u64)
            }
            fn write(&self, data: &[u8]) -> SyscallResult {
                let mut st = self.0.lock();
                st.buf.extend_from_slice(data);
                st.pos += data.len();
                Ok(data.len())
            }
            fn write_flags(&self, data: &[u8], _rwf_flags: u32) -> SyscallResult {
                self.write(data)
            }
            fn pwrite(&self, offset: u64, data: &[u8]) -> SyscallResult {
                let mut st = self.0.lock();
                let end = offset as usize + data.len();
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[offset as usize..end].copy_from_slice(data);
                Ok(data.len())
            }
            fn pwrite_flags(&self, offset: u64, data: &[u8], _rwf_flags: u32) -> SyscallResult {
                self.pwrite(offset, data)
            }
        }
        let pseudo_st = Arc::new(spin::Mutex::new(MemRwState {
            ino: 699,
            buf: Vec::new(),
            pos: 0,
            is_regular: true,
        }));
        let pseudo_direct =
            crate::poll::OwnedDirectRw::from_inline_ops(PseudoRegDirect(Arc::clone(&pseudo_st)));
        assert!(!pseudo_direct.enforces_rlimit_fsize());
        let pseudo_target = PinnedWrite::Direct {
            rw: pseudo_direct,
            _pipe: None,
        };
        assert_eq!(
            check_rlimit_fsize_pinned_write(&pseudo_target, 128, 0),
            Ok(128)
        );
        assert!(!is_sigxfsz_pending());

        // 11. Multi-chunk continuation write hitting RLIMIT_FSIZE after partial
        //     progress returns `Ok(partial)` WITHOUT delivering `SIGXFSZ`.
        clear_sigxfsz();
        set_fsize(96 * 1024);
        struct ChunkLimitDirect(Arc<spin::Mutex<MemRwState>>);
        impl crate::poll::DirectRwInline for ChunkLimitDirect {
            fn read_with_commit(
                &self,
                _buf: &mut [u8],
                _copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
            ) -> SyscallResult {
                Err(SyscallError::ENOSYS)
            }
            fn write(&self, _data: &[u8]) -> SyscallResult {
                Err(SyscallError::ENOSYS)
            }
            fn is_regular_file(&self) -> bool {
                true
            }
            fn current_write_offset(&self, _rwf_flags: u32) -> Option<u64> {
                Some(self.0.lock().pos as u64)
            }
            fn pwrite_flags_with_rlimit(
                &self,
                offset: u64,
                data: &[u8],
                _rwf_flags: u32,
                rlimit_fsize: u64,
                sigxfsz_pid: Option<crate::process::ProcessId>,
            ) -> SyscallResult {
                // Simulate a concurrent limit drop after the first 32 KiB chunk.
                let eff_limit = if offset >= 32 * 1024 {
                    32 * 1024
                } else {
                    rlimit_fsize
                };
                let allowed = crate::process::check_rlimit_fsize_write_aligned(
                    eff_limit,
                    offset,
                    data.len(),
                    None,
                    sigxfsz_pid,
                )?;
                let mut st = self.0.lock();
                let end = offset as usize + allowed;
                if st.buf.len() < end {
                    st.buf.resize(end, 0);
                }
                st.buf[offset as usize..end].copy_from_slice(&data[..allowed]);
                Ok(allowed)
            }
            fn pwrite(&self, offset: u64, data: &[u8]) -> SyscallResult {
                self.pwrite_flags_with_rlimit(
                    offset,
                    data,
                    0,
                    crate::process::current_rlimit_fsize(),
                    current_pid(),
                )
            }
        }
        let chunk_st = Arc::new(spin::Mutex::new(MemRwState {
            ino: 700,
            buf: Vec::new(),
            pos: 0,
            is_regular: true,
        }));
        let chunk_pos = PositionedFd::Direct(crate::poll::OwnedDirectRw::from_inline_ops(
            ChunkLimitDirect(Arc::clone(&chunk_st)),
        ));
        let buf_96k = alloc::vec![0x5Au8; 96 * 1024];
        assert_eq!(
            pwrite_pinned_with_flags(&chunk_pos, 0, buf_96k.len(), 0, |dst, off| {
                dst.copy_from_slice(&buf_96k[off..off + dst.len()]);
                Ok(())
            }),
            Ok(32 * 1024)
        );
        assert!(
            !is_sigxfsz_pending(),
            "continuation chunk hitting RLIMIT_FSIZE after partial progress must not raise SIGXFSZ"
        );

        // Restore RLIMIT_FSIZE to RLIM_INFINITY cleanly.
        set_fsize(crate::process::RLIM_INFINITY);
    }
}
