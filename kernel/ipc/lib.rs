#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::new_without_default)]
#![allow(clippy::type_complexity)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::result_unit_err)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::drop_non_drop)]
#![allow(clippy::int_plus_one)]
#![allow(clippy::manual_saturating_arithmetic)]
#![allow(clippy::manual_bits)]
#![no_std]
#![feature(abi_x86_interrupt)]
#![feature(allocator_api)]
extern crate alloc;

// 导入 drivers crate 的宏
#[macro_use]
extern crate drivers;
#[macro_use]
extern crate klog;

pub use kernel_core::process;
use kernel_core::{NamespaceId, SyscallError};

pub mod futex;
pub mod ipc;
pub mod pipe;
pub mod sync;

/// Serializes hosted tests that assert exact snapshots of the shared heap
/// admission ledger.  A module-local lock is insufficient because endpoint,
/// pipe, and RAMFS-backed IPC tests execute in parallel within one test binary.
#[cfg(test)]
pub(crate) static HEAP_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

pub use ipc::{
    cleanup_process_endpoints, destroy_endpoint, get_queue_length, grant_access, receive_message,
    receive_message_blocking, receive_message_with_retries, register_endpoint, revoke_access,
    send_message, send_message_notify, EndpointId, IpcError, Message, ReceivedMessage,
};

pub use sync::{
    init_waitqueue_timers, run_blocking_sync_failure_self_test,
    run_futex_lost_wake_prepare_self_test, run_process_gen_stamp_self_test,
    run_wq_timeout_drain_self_test, CondVar, KMutex, KRwSem, KRwSemReadGuard, KRwSemWriteGuard,
    Semaphore, WaitOutcome, WaitQueue,
};

pub use pipe::{
    create_pipe, create_pipe_with_capacity, PipeEndType, PipeError, PipeFlags, PipeHandle, PipeId,
    PipeStatus, DEFAULT_PIPE_CAPACITY,
};

pub use futex::{
    active_futex_count, cleanup_process_futexes, exit_robust_futexes, futex_cmp_requeue_pi,
    futex_cmp_requeue_pi_with_keys, futex_drop_space, futex_lock_pi, futex_lock_pi_with_key,
    futex_requeue, futex_requeue_with_keys, futex_unlock_pi, futex_unlock_pi_with_key, futex_wait,
    futex_wait_requeue_pi, futex_wait_requeue_pi_with_keys, futex_wait_with_key, futex_waitv,
    futex_waitv_with_keys, futex_wake, futex_wake_bitset, futex_wake_op, futex_wake_op_with_keys,
    run_robust_futex_self_test, FutexError, FutexSpace, FutexTable, PiCaller,
    FUTEX_BITSET_MATCH_ANY, SHARED_FUTEX_SPACE_ID,
};

/// Reserve both unpublished pipe capability identities as one rollback-safe
/// preparation step. If the second reservation fails, Rust drops the first
/// token before returning the error; `PreparedCapAllocation` and the
/// authorization-bearing kernel-core wrapper both use that Drop edge to cancel
/// the exact reservation without publishing or arbitrary-ID revocation. If it
/// was the table's sole use, cancellation also releases the empty backing.
fn prepare_pipe_capability_pair<T, E>(
    reserve_read: impl FnOnce() -> Result<T, E>,
    reserve_write: impl FnOnce() -> Result<T, E>,
) -> Result<(T, T), E> {
    let read = reserve_read()?;
    let write = reserve_write()?;
    Ok((read, write))
}

/// Cancel the two FD reservations owned by one failed pipe publication. Reverse
/// order mirrors stack rollback and makes a stale/double-cancel a fail-stop
/// invariant violation instead of silently leaking a `files.max` charge.
fn cancel_pipe_fd_pair(proc: &mut process::Process, read_fd: i32, write_fd: i32) {
    assert!(proc.cancel_fd_reservation(write_fd));
    assert!(proc.cancel_fd_reservation(read_fd));
}

/// review-fix regression: a deterministic failure of the SECOND pipe
/// capability reservation must unwind the first capability slot and both FD
/// reservations. The fixture is never registered in `PROCESS_TABLE`; root
/// cgroup FD charging is explicitly exempt, and every local reservation is
/// cancelled before return.
pub fn run_pipe_second_cap_failure_self_test() {
    use core::cell::Cell;

    let mut fixture = process::Process::new(
        0x186_5001,
        1,
        alloc::string::String::from("rf186-pipe-cap-rollback"),
        120,
    );
    assert_eq!(fixture.total_fd_charge_count(), 0);
    assert_eq!(fixture.capability_count(), 0);

    let read_fd = fixture.reserve_fd().expect("RF186 pipe read FD reserve");
    let write_fd = fixture.reserve_fd().expect("RF186 pipe write FD reserve");
    assert_eq!(fixture.total_fd_charge_count(), 2);

    let foreign = process::Process::new(
        0x186_5002,
        1,
        alloc::string::String::from("rf186-pipe-cap-foreign"),
        120,
    );
    let cap_authority = fixture.capability_table_authority();
    let foreign_authority = foreign.capability_table_authority();
    let credentials = fixture.shared_credentials();
    let first_id = Cell::new(cap::CapId::INVALID);
    let result = prepare_pipe_capability_pair(
        || {
            let reservation = kernel_core::prepare_process_cap_allocation_authorized(
                &fixture,
                &cap_authority,
                credentials.begin_authorization(),
            )?;
            first_id.set(reservation.cap_id());
            Ok(reservation)
        },
        || {
            // Deterministically fail at the same identity-bound broker call
            // used by production, after the first real fixture-table slot has
            // been reserved. The foreign authority must be rejected before it
            // can reserve or publish anything in either table.
            kernel_core::prepare_process_cap_allocation_authorized(
                &fixture,
                &foreign_authority,
                credentials.begin_authorization(),
            )
        },
    );
    assert!(matches!(result, Err(SyscallError::EPERM)));

    // This is the same error arm used by `pipe_create_callback` below.
    cancel_pipe_fd_pair(&mut fixture, read_fd, write_fd);

    assert_eq!(
        fixture.total_fd_charge_count(),
        0,
        "second cap-reservation failure leaked an FD/files.max charge"
    );
    // One fd-table guard at a time: `FdRef` holds the table lock.
    assert!(fixture.get_fd(read_fd).is_none());
    assert!(fixture.get_fd(write_fd).is_none());
    assert_eq!(fixture.capability_count(), 0);
    assert_eq!(foreign.capability_count(), 0);

    // The cancelled reservation was the table's sole use, so
    // rollback must reclaim its empty backing. A later reservation therefore
    // regrows at index 0, consumes the next generation, and cannot alias the
    // abandoned identity. Exact index reuse is only valid while other live or
    // reserved capabilities pin the old backing.
    let recovered = kernel_core::prepare_process_cap_allocation_authorized(
        &fixture,
        &cap_authority,
        credentials.begin_authorization(),
    )
    .expect("cancelled pipe capability capacity must remain available");
    let abandoned_id = first_id.get();
    let recovered_id = recovered.cap_id();
    assert_eq!(
        recovered_id.index(),
        0,
        "sole reservation rollback must reclaim empty capability backing"
    );
    assert_eq!(
        recovered_id.generation(),
        abandoned_id
            .generation()
            .checked_add(1)
            .expect("RF186 capability generation must be incrementable"),
        "rollback must consume exactly one generation and rejected authority must consume none"
    );
    assert_ne!(recovered_id, abandoned_id);
    drop(recovered);

    let recovered_read_fd = fixture.reserve_fd().expect("recovered read FD reserve");
    let recovered_write_fd = fixture.reserve_fd().expect("recovered write FD reserve");
    assert_eq!((recovered_read_fd, recovered_write_fd), (read_fd, write_fd));
    cancel_pipe_fd_pair(&mut fixture, recovered_read_fd, recovered_write_fd);
    assert_eq!(fixture.total_fd_charge_count(), 0);
    assert_eq!(fixture.capability_count(), 0);
}

// ============================================================================
// 系统调用回调实现
// ============================================================================

/// 创建管道的系统调用回调
///
/// 创建一个管道，分配两个文件描述符给当前进程
///
/// # U.S2-SLICE-3: pipe CapId allocation (design-v3, adversarially converged)
///
/// Both pipe-end capabilities are allocated at THIS install site — the only
/// place that owns the concrete `PipeHandle`s pre-boxing — mirroring the
/// sys_socket model:
///
/// - **CRITICAL-1/2**: every cap operation happens under the ONE `proc.lock()`
///   acquisition below (allocate, set_cap_id, rollback decrement/revoke) —
///   no pre-lock orphan window, no double-lock.
/// - **CRITICAL-3**: the LSM subject is built from the LOCKED proc's CURRENT
///   credentials (`lsm_process_ctx_from`), never from cached values.
/// - **CRITICAL-5**: `CapObject::Pipe` carries plain `{pipe_id, end_type}`
///   data — the `Arc<Pipe>` stays exclusively in the `PipeHandle`s, so a
///   revoke can never double-close the pipe.
/// - **CRITICAL-6/7 + LEAK FIX (deviation from design-v2/v3)**: BOTH
///   capability identities are prepared before EITHER fd or capability is
///   visible. Any pre-publication failure drops the prepared reservations,
///   cancelling their exact generation-bound ownership by RAII and reclaiming
///   empty table backing; no arbitrary-ID revocation path exists. Once
///   installed, each fd's capability rolls back only through the `remove_fd`
///   funnel.
/// - **R170-6**: every rollback `PipeHandle` Drop (close → wake) runs OUTSIDE
///   the Process lock via `rollback_outside`.
fn resolve_current_process(
    entry_proc: Option<&process::ProcessArc>,
) -> Result<process::ProcessArc, SyscallError> {
    if let Some(proc_arc) = entry_proc {
        return Ok(proc_arc.clone());
    }
    let pid = process::current_pid().ok_or(SyscallError::ESRCH)?;
    process::get_process(pid).ok_or(SyscallError::ESRCH)
}

fn pipe_create_callback(
    flags: u32,
    entry_proc: Option<&process::ProcessArc>,
) -> Result<(i32, i32), SyscallError> {
    // MAC-mediate pipe creation (both pipe and pipe2 land here)
    // before any pipe object, capability or descriptor exists.
    if !lsm::is_permissive_noop() {
        let process = resolve_current_process(entry_proc)?;
        let subject = kernel_core::lsm_process_ctx_from(&process.lock())?;
        lsm::hook_ipc_pipe(&subject).map_err(kernel_core::lsm_error_to_syscall)?;
    }

    // 创建管道（锁外 — 对象创建没有 cap/fd 副作用）
    let pipe_flags = PipeFlags {
        nonblock: flags & process::FILE_STATUS_NONBLOCK != 0,
        cloexec: flags & 0x80000 != 0,
    };
    let (read_handle, write_handle) = create_pipe(pipe_flags).map_err(pipe_error_to_syscall)?;

    // Admit and physically allocate both exact-lifetime descriptor owners
    // before any cap/fd state is created. Finalization below is infallible.
    let read_prepared = match PipeHandle::try_prepare_descriptor() {
        Ok(prepared) => prepared,
        Err(()) => {
            drop(read_handle);
            drop(write_handle);
            return Err(SyscallError::ENOMEM);
        }
    };
    let write_prepared = match PipeHandle::try_prepare_descriptor() {
        Ok(prepared) => prepared,
        Err(()) => {
            drop(read_prepared);
            drop(read_handle);
            drop(write_handle);
            return Err(SyscallError::ENOMEM);
        }
    };
    let mut read_handle = Some(read_handle);
    let mut write_handle = Some(write_handle);
    let mut read_prepared = Some(read_prepared);
    let mut write_prepared = Some(write_prepared);

    // Every rollback object is bound
    // OUTSIDE the lock scope so its Drop (PipeHandle close → wake paths)
    // never runs while the Process lock is held — mirroring the sys_close
    // extract-then-drop pattern in `fd_close_callback` below. The
    // `remove_fd` uncharge itself stays under the lock (it reverses THIS
    // call's charge); only the object teardown is deferred.
    let mut rollback_outside: [Option<PipeHandle>; 2] = [None, None];
    let mut install_on_proc = |proc: &mut process::Process| -> Result<(i32, i32), SyscallError> {
        // Keep the exact credential identity read-locked
        // through mediation and both cap/FD publications, and route every raw
        // production-table mutation through the kernel-core broker.
        let credentials = proc.shared_credentials();
        let read_authorization = credentials
            .try_begin_authorization()
            .ok_or(kernel_core::SyscallError::EAGAIN)?;
        let write_authorization = read_authorization.derive();
        let pipe_id = read_handle.as_ref().expect("private read handle").pipe_id();

        // Reserve both admitted FD-table slots and files.max charges under ONE
        // `FilesTable` lock before allocating either capability. Both later
        // publications are therefore allocation-free and cannot partially fail.
        let Some((read_fd, write_fd)) = proc.reserve_fd_pair_with_cloexec(pipe_flags.cloexec)
        else {
            rollback_outside[0] = read_handle.take();
            rollback_outside[1] = write_handle.take();
            return Err(SyscallError::EMFILE);
        };

        // Reserve BOTH capability identities before either becomes visible.
        // Each reservation owns its exact credential authorization and rolls
        // back by RAII, so a second-reservation failure can never leave an
        // orphaned first CapId or rely on arbitrary-id revocation.
        let cap_authority = proc.capability_table_authority();
        let (read_capability, write_capability) = match prepare_pipe_capability_pair(
            || {
                kernel_core::prepare_process_cap_allocation_authorized(
                    proc,
                    &cap_authority,
                    read_authorization,
                )
            },
            || {
                kernel_core::prepare_process_cap_allocation_authorized(
                    proc,
                    &cap_authority,
                    write_authorization,
                )
            },
        ) {
            Ok(reservations) => reservations,
            Err(e) => {
                cancel_pipe_fd_pair(proc, read_fd, write_fd);
                rollback_outside[0] = read_handle.take();
                rollback_outside[1] = write_handle.take();
                return Err(e);
            }
        };
        let read_cap = read_capability.cap_id();
        let write_cap = write_capability.cap_id();

        // Attach the CapIds BEFORE install (CRITICAL-7: from the moment an fd
        // carries the cap, the remove_fd funnel is its ONLY teardown edge).
        read_handle
            .as_mut()
            .expect("private read handle")
            .set_cap_id(read_cap);
        write_handle
            .as_mut()
            .expect("private write handle")
            .set_cap_id(write_cap);

        let read_descriptor = read_prepared
            .take()
            .expect("prepared read descriptor")
            .finalize(read_handle.take().expect("private read handle"));
        let write_descriptor = write_prepared
            .take()
            .expect("prepared write descriptor")
            .finalize(write_handle.take().expect("private write handle"));

        // Publish both reserved capabilities strictly BEFORE installing the
        // pipe FDs (which is infallible) so a concurrent sibling close() or
        // fork() can never observe published pipe FDs whose CapIds are absent
        // from CapTable.
        let read_grant = read_capability.install(cap::CapEntry::new(
            cap::CapObject::Pipe(cap::Pipe {
                pipe_id,
                end_type: cap::PipeEndType::Read,
            }),
            cap::CapRights::READ,
        ));
        let write_grant = write_capability.install(cap::CapEntry::new(
            cap::CapObject::Pipe(cap::Pipe {
                pipe_id,
                end_type: cap::PipeEndType::Write,
            }),
            cap::CapRights::WRITE,
        ));
        proc.install_reserved_fd_pair(read_fd, read_descriptor, write_fd, write_descriptor);
        let audited_read_cap = read_grant.audit();
        let audited_write_cap = write_grant.audit();
        debug_assert_eq!(audited_read_cap, read_cap);
        debug_assert_eq!(audited_write_cap, write_cap);

        Ok((read_fd, write_fd))
    };
    let alloc_result: Result<(i32, i32), SyscallError> = match entry_proc {
        Some(proc_arc) => {
            let mut proc = proc_arc.lock();
            install_on_proc(&mut proc)
        }
        None => {
            let pid = process::current_pid().ok_or(SyscallError::ESRCH)?;
            match process::with_current_process_locked(pid, |proc| install_on_proc(proc)) {
                Some(res) => res,
                None => {
                    let proc_arc = process::get_process(pid).ok_or(SyscallError::ESRCH)?;
                    let mut proc = proc_arc.lock();
                    install_on_proc(&mut proc)
                }
            }
        }
    };
    // Process lock released — rollback PipeHandles (if any) drop HERE.
    drop(rollback_outside);
    drop(read_prepared);
    drop(write_prepared);
    let (read_fd, write_fd) = alloc_result?;

    kprintln!(
        "sys_pipe: created pipe (read_fd={}, write_fd={})",
        read_fd,
        write_fd
    );
    Ok((read_fd, write_fd))
}

/// 文件描述符读取回调
///
/// 从指定的文件描述符读取数据（管道 + VFS 文件）
///
/// Single lookup to avoid TOCTOU - determine fd type and
/// get handle in one lock acquisition.
///
/// Clone file handle and drop process lock before I/O.
/// This prevents holding the lock during potentially blocking device I/O,
/// avoiding DoS vectors and deadlock risks.
fn fd_read_callback(
    fd: i32,
    buf: &mut [u8],
    copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    entry_proc: Option<&process::ProcessArc>,
) -> Result<usize, SyscallError> {
    use vfs::traits::FileHandle;

    let process = resolve_current_process(entry_proc)?;

    // Single lock acquisition for both type checks
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

    // Check for pipe first (needs clone for out-of-lock I/O to avoid deadlock)
    if let Some(pipe_handle) = fd_obj.as_any().downcast_ref::<PipeHandle>() {
        let pipe_clone = pipe_handle.clone();
        drop(fd_obj); // The fd-table guard goes first
        drop(proc); // Release lock before potentially blocking pipe I/O
        return pipe_clone
            .read_with_commit(buf, |bytes| copyout(bytes))
            .map_err(|error| match error {
                pipe::PipeReadTransactionError::Pipe(error) => pipe_error_to_syscall(error),
                pipe::PipeReadTransactionError::Commit(error) => error,
            });
    }

    // Clone FileHandle and drop lock before I/O
    if let Some(file) = fd_obj.as_any().downcast_ref::<FileHandle>() {
        let file_clone = file.clone();
        drop(fd_obj); // The fd-table guard goes first
        drop(proc); // Release lock before VFS I/O
                    // KSA-011/014: even this metadata query can call procfs, which resolves
                    // the current viewer through its PCB. No inode callback may run under it.
        if file_clone.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        if !file_clone.flags().is_readable() {
            return Err(SyscallError::EBADF);
        }
        if file_clone.is_fifo() {
            let mut commit_error = None;
            let mut commit = |bytes: &[u8]| match copyout(bytes) {
                Ok(()) => Ok(()),
                Err(error) => {
                    commit_error = Some(error);
                    Err(vfs::types::FsError::Io)
                }
            };
            let res = file_clone.fifo_read_with_commit(buf, &mut commit);
            drop(commit);
            if let Some(error) = commit_error {
                return Err(error);
            }
            return res.map_err(fs_error_to_syscall);
        }
        if file_clone.is_pty() {
            return file_clone.pty_read_with_commit(buf, copyout);
        }
        if file_clone.is_tuntap() {
            return file_clone.tuntap_read_with_commit(buf, copyout);
        }
        if file_clone.is_fuse_dev() {
            return file_clone.fuse_dev_read_with_commit(buf, copyout);
        }
        if file_clone.is_evdev() {
            return file_clone.evdev_read_with_commit(buf, copyout);
        }
        if file_clone.is_drm_client() {
            return file_clone.drm_read_with_commit(buf, copyout);
        }
        // Never hold the `SharedFileOffset` spinlock across `read_at_with_commit_for_handle`
        // or `copyout()` (usercopy `#PF` acquires Level-5 `Process`/`MmState` and
        // Level-4 PT/buddy locks, and can block on swap-in/userfaultfd). Snapshot
        // `start_offset` under a brief lock, copy out unlocked, and advance the
        // shared offset only after a successful commit (leaving it byte-exact on fault).
        let start_offset = *file_clone.offset.lock();
        let mut commit_error = None;
        let mut committed_len = None;
        let mut committed_advance = None;
        let staging_capacity = buf.len();
        let mut commit = |bytes: &[u8]| {
            // The transaction contract is exactly one output commit. Reject a
            // buggy device's second callback before it can duplicate user-visible
            // side effects; the first successful length remains authoritative.
            if committed_len.is_some() {
                return Err(vfs::types::FsError::Io);
            }
            // An inode may expose at most the caller-provided staging capacity.
            // Check before copyout: clamping only the returned count afterwards
            // would still let a broken device overwrite beyond the validated user
            // destination and would turn an internal contract bug into memory
            // corruption.
            if bytes.len() > staging_capacity {
                commit_error = Some(SyscallError::EIO);
                return Err(vfs::types::FsError::Io);
            }
            // Resolve offset overflow before copyout and therefore before a
            // consuming inode dequeues its source.
            let advance = match u64::try_from(bytes.len()) {
                Ok(advance) => advance,
                Err(_) => {
                    commit_error = Some(SyscallError::EOVERFLOW);
                    return Err(vfs::types::FsError::Io);
                }
            };
            if start_offset.checked_add(advance).is_none() {
                commit_error = Some(SyscallError::EOVERFLOW);
                return Err(vfs::types::FsError::Io);
            }
            match copyout(bytes) {
                Ok(()) => {
                    committed_len = Some(bytes.len());
                    committed_advance = Some(advance);
                    Ok(())
                }
                Err(error) => {
                    commit_error = Some(error);
                    Err(vfs::types::FsError::Io)
                }
            }
        };
        let count_result =
            file_clone.read_at_with_commit_for_handle(start_offset, buf, &mut commit);
        drop(commit);
        if let Some(error) = commit_error {
            return Err(error);
        }

        // Once copyout succeeded it is too late to report a later device error:
        // the caller already owns those bytes and a consuming source may already
        // have dequeued them. Treat the committed byte count as authoritative.
        // Conversely, a positive count without a commit is an invalid inode
        // implementation and must not advance the shared offset silently.
        let count = match (count_result, committed_len) {
            (Ok(0), None) => 0,
            (Ok(_), Some(committed)) | (Err(_), Some(committed)) => committed.min(buf.len()),
            (Ok(_), None) => return Err(fs_error_to_syscall(vfs::types::FsError::Io)),
            (Err(error), None) => return Err(fs_error_to_syscall(error)),
        };
        if let Some(advance) = committed_advance {
            if file_clone.seekable {
                let mut offset = file_clone.offset.lock();
                if *offset == start_offset {
                    *offset = start_offset.saturating_add(advance);
                }
            }
        }
        return Ok(count);
    }

    // Eventfd / timerfd / signalfd read paths (cap-verified under Process
    // lock, then dropped before blocking I/O and transactional copyout).
    if let Some(efd_file) = fd_obj
        .as_any()
        .downcast_ref::<kernel_core::syscall::EventFdFile>()
    {
        let efd_id = efd_file.eventfd_id;
        let entry = proc
            .capability_lookup(efd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        if !entry.rights.contains(cap::CapRights::READ) {
            return Err(SyscallError::EACCES);
        }
        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
            return Err(SyscallError::EBADF);
        }
        drop(fd_obj);
        drop(proc);
        let efd = kernel_core::event_fd::get_eventfd(efd_id).ok_or(SyscallError::EBADF)?;
        return efd.read_with_commit(buf.len(), copyout);
    }

    if let Some(tfd_file) = fd_obj
        .as_any()
        .downcast_ref::<kernel_core::syscall::TimerFdFile>()
    {
        let tfd_id = tfd_file.timerfd_id;
        let entry = proc
            .capability_lookup(tfd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        if !entry.rights.contains(cap::CapRights::READ) {
            return Err(SyscallError::EACCES);
        }
        if !matches!(entry.object, cap::CapObject::TimerFd(id) if id == tfd_id) {
            return Err(SyscallError::EBADF);
        }
        drop(fd_obj);
        drop(proc);
        let tfd = kernel_core::event_fd::get_timerfd(tfd_id).ok_or(SyscallError::EBADF)?;
        return tfd.read_with_commit(buf.len(), copyout);
    }

    if let Some(sfd_file) = fd_obj
        .as_any()
        .downcast_ref::<kernel_core::syscall::SignalFdFile>()
    {
        let sfd_id = sfd_file.signalfd_id;
        let entry = proc
            .capability_lookup(sfd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        if !entry.rights.contains(cap::CapRights::READ) {
            return Err(SyscallError::EACCES);
        }
        if !matches!(entry.object, cap::CapObject::SignalFd(id) if id == sfd_id) {
            return Err(SyscallError::EBADF);
        }
        drop(fd_obj);
        drop(proc);
        let sfd = kernel_core::event_fd::get_signalfd(sfd_id).ok_or(SyscallError::EBADF)?;
        return sfd.read_with_commit(buf.len(), copyout);
    }

    Err(SyscallError::EBADF)
}

/// 文件描述符写入回调
///
/// 向指定的文件描述符写入数据（管道 + VFS 文件）
///
/// Single lookup to avoid TOCTOU - determine fd type and
/// get handle in one lock acquisition.
///
/// Clone file handle and drop process lock before I/O.
/// This prevents holding the lock during potentially blocking device I/O,
/// avoiding DoS vectors and deadlock risks.
fn fd_write_callback(
    fd: i32,
    buf: &[u8],
    entry_proc: Option<&process::ProcessArc>,
) -> Result<usize, SyscallError> {
    use vfs::traits::FileHandle;

    let process = resolve_current_process(entry_proc)?;

    // Single lock acquisition for both type checks
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;

    // Check for pipe first (needs clone for out-of-lock I/O to avoid deadlock)
    if let Some(pipe_handle) = fd_obj.as_any().downcast_ref::<PipeHandle>() {
        let pipe_clone = pipe_handle.clone();
        drop(fd_obj); // The fd-table guard goes first
        drop(proc); // Release lock before potentially blocking pipe I/O
        return pipe_clone.write(buf).map_err(pipe_error_to_syscall);
    }

    // Clone FileHandle and drop lock before I/O
    if let Some(file) = fd_obj.as_any().downcast_ref::<FileHandle>() {
        let file_clone = file.clone();
        drop(fd_obj); // The fd-table guard goes first
        drop(proc); // Release lock before VFS I/O
                    // Match the read path: is_dir() may execute a reentrant inode stat().
        if file_clone.inode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        return file_clone.write(buf).map_err(fs_error_to_syscall);
    }

    // Eventfd write (cap-verified under Process lock, then unlocked).
    if let Some(efd_file) = fd_obj
        .as_any()
        .downcast_ref::<kernel_core::syscall::EventFdFile>()
    {
        let efd_id = efd_file.eventfd_id;
        let entry = proc
            .capability_lookup(efd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        if !entry.rights.contains(cap::CapRights::WRITE) {
            return Err(SyscallError::EACCES);
        }
        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
            return Err(SyscallError::EBADF);
        }
        drop(fd_obj);
        drop(proc);
        let efd = kernel_core::event_fd::get_eventfd(efd_id).ok_or(SyscallError::EBADF)?;
        return efd.write(buf);
    }

    // Linux: write(2) on timerfd or signalfd returns EINVAL.
    if fd_obj.as_any().is::<kernel_core::syscall::TimerFdFile>()
        || fd_obj.as_any().is::<kernel_core::syscall::SignalFdFile>()
    {
        return Err(SyscallError::EINVAL);
    }

    Err(SyscallError::EBADF)
}

/// 文件描述符关闭回调
///
/// 关闭指定的文件描述符（触发 Drop 清理资源）
fn fd_close_callback(
    fd: i32,
    entry_proc: Option<&process::ProcessArc>,
) -> Result<(), SyscallError> {
    // Extract the FileDescriptor under lock, then drop OUTSIDE
    // to avoid lock inversion (Process → socket waiters → Process).
    let epoll_active = kernel_core::epoll::has_active_watches();
    let extract_fd = |process: &process::ProcessArc| -> Result<_, SyscallError> {
        let mut proc = process.lock();
        let removed = proc.remove_fd(fd).ok_or(SyscallError::EBADF)?;
        let owner_tgid = proc.tgid;
        let detach = if epoll_active {
            let arm = removed.poll_arm();
            if let Some(wk) = arm.wait_key() {
                let write_end = arm.is_write_end();
                // Keep epoll watch alive if another dup'd FD in this process
                // still references the exact same (WaitKey, write_end) open
                // file description (isolating pipe read vs write ends).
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
    };
    let (removed, detach_info, owner_tgid) = match entry_proc {
        Some(process) => extract_fd(process)?,
        None => {
            let pid = process::current_pid().ok_or(SyscallError::ESRCH)?;
            process::with_process_ref(pid, extract_fd).ok_or(SyscallError::ESRCH)??
        }
    };
    if let Some((tgid, wk, write_end)) = detach_info {
        kernel_core::epoll::detach_watches_for_closed_fd(tgid, wk, write_end);
    }
    kernel_core::syscall::release_posix_locks_for_closed_fd(owner_tgid, &removed);
    drop(removed);

    Ok(())
}

/// PipeError 到 SyscallError 的转换
pub(crate) fn pipe_error_to_syscall(err: PipeError) -> SyscallError {
    match err {
        PipeError::WouldBlock => SyscallError::EAGAIN,
        PipeError::BrokenPipe => SyscallError::EPIPE,
        PipeError::Closed => SyscallError::EPIPE,
        PipeError::InvalidPipe | PipeError::InvalidOperation => SyscallError::EBADF,
        PipeError::PipeIdExhausted => SyscallError::ENOMEM,
        PipeError::InvalidCapacity => SyscallError::EINVAL,
        PipeError::Busy => SyscallError::EBUSY,
        PipeError::NoMemory => SyscallError::ENOMEM,
        PipeError::NoCurrentProcess => SyscallError::ESRCH,
        // Pending kill interrupted the blocking pipe op -> EINTR.
        PipeError::Interrupted => SyscallError::EINTR,
    }
}

/// 1b-1b: IpcError → SyscallError. `receive_message_blocking` has NO caller in the
/// tree today (only the re-export), so IpcError has no other errno-mapping site — this is
/// the FUTURE home for its errno AND the guard (pinned by `run_ipc_eintr_self_test`) that a
/// future wiring maps `Interrupted` to EINTR rather than silently inheriting the legacy
/// `NoCurrentProcess` → ESRCH. Colocated with the `IpcError::Interrupted` variant.
pub fn ipc_error_to_syscall(err: IpcError) -> SyscallError {
    match err {
        IpcError::NoCurrentProcess | IpcError::ProcessNotFound => SyscallError::ESRCH,
        IpcError::EndpointNotFound => SyscallError::ENOENT,
        IpcError::AccessDenied => SyscallError::EACCES,
        IpcError::QueueFull => SyscallError::EAGAIN,
        IpcError::MessageTooLarge => SyscallError::ENOMEM,
        IpcError::TooManySenders => SyscallError::E2BIG,
        IpcError::TooManyEndpoints | IpcError::EndpointIdExhausted => SyscallError::EMFILE,
        IpcError::NoMemory => SyscallError::ENOMEM,
        // 1b-1b: a pending kill or a deliverable HANDLER signal interrupted the
        // blocking receive (the M0-5 1b wake) → EINTR, not the imprecise ESRCH.
        IpcError::Interrupted => SyscallError::EINTR,
    }
}

/// 1b-1b PURE self-test. A REAL-blocking receive/futex test would HANG at boot
/// (single-CPU, no second schedulable task to send the wake), so instead of exercising the
/// blocking path this pins the only mis-wire a green boot cannot catch: the precise-EINTR
/// ERRNO mapping. The kill-first OR decision at the two bail sites (ipc.rs
/// `receive_message_blocking` + futex.rs `futex_lock_pi`) is by-construction congruent with
/// the already-converged sync.rs wait epilogue (same `wait_should_abort` /
/// `has_deliverable_signal` predicates, kill checked first), so its correctness rides that
/// pattern; the NEW surface is the errno home, which this guards.
pub fn run_ipc_eintr_self_test() {
    assert_eq!(
        ipc_error_to_syscall(IpcError::Interrupted),
        SyscallError::EINTR,
        "1b-1b: IpcError::Interrupted MUST map to EINTR (a future receive_message_blocking caller must not inherit ESRCH)"
    );
    assert_eq!(
        ipc_error_to_syscall(IpcError::NoCurrentProcess),
        SyscallError::ESRCH,
        "1b-1b: a genuine no-current-process bail stays ESRCH (the non-interrupted case)"
    );
    assert_eq!(
        ipc_error_to_syscall(IpcError::EndpointNotFound),
        SyscallError::ENOENT,
        "1b-1b: EndpointNotFound errno unchanged"
    );
    assert_eq!(
        ipc_error_to_syscall(IpcError::TooManySenders),
        SyscallError::E2BIG,
        "oversized IPC sender allowlists must map to E2BIG"
    );
    assert_eq!(
        ipc_error_to_syscall(IpcError::NoMemory),
        SyscallError::ENOMEM,
        "IPC sender allowlist allocation failure must map to ENOMEM"
    );
}

/// FsError 到 SyscallError 的转换（用于 VFS FileHandle）
fn fs_error_to_syscall(err: vfs::types::FsError) -> SyscallError {
    use vfs::types::FsError;
    match err {
        FsError::NotFound => SyscallError::ENOENT,
        FsError::NotDir => SyscallError::ENOTDIR,
        FsError::IsDir => SyscallError::EISDIR,
        FsError::Exists => SyscallError::EEXIST,
        FsError::PermDenied => SyscallError::EACCES,
        FsError::NotPermitted => SyscallError::EPERM,
        FsError::BadFd => SyscallError::EBADF,
        // Errno fidelity, matching FsError::to_errno + the VFS mappers —
        // ReadOnly=>EROFS, NameTooLong=>ENAMETOOLONG, NotEmpty=>ENOTEMPTY.
        FsError::ReadOnly => SyscallError::EROFS,
        FsError::NoSpace | FsError::NoMem => SyscallError::ENOMEM,
        FsError::Io => SyscallError::EIO,
        FsError::NameTooLong => SyscallError::ENAMETOOLONG,
        FsError::Invalid | FsError::Seek => SyscallError::EINVAL,
        FsError::CrossDev => SyscallError::EXDEV,
        FsError::SymlinkLoop => SyscallError::ELOOP,
        FsError::NotSupported => SyscallError::ENOSYS,
        FsError::Pipe => SyscallError::EPIPE,
        FsError::NotEmpty => SyscallError::ENOTEMPTY,
        FsError::Busy => SyscallError::EBUSY,
        FsError::Again => SyscallError::EAGAIN,
        FsError::NoDevice => SyscallError::ENXIO,
        FsError::Interrupted => SyscallError::EINTR,
        FsError::OpNotSupp => SyscallError::EOPNOTSUPP,
        FsError::Range => SyscallError::ERANGE,
        FsError::Overflow => SyscallError::EOVERFLOW,
    }
}

/// Futex 操作回调
///
/// 执行 `sys_futex` 解码后的请求（见 `kernel_core::syscall::FutexRequest`）。
///
/// # Arguments
///
/// * `uaddr` - 用户空间 futex 地址
/// * `request` - 解码后的操作及其参数
///
/// # Returns
///
/// WAIT: 成功返回 0，值不匹配返回 EAGAIN，超时返回 ETIMEDOUT
/// WAKE/REQUEUE/WAKE_OP: 返回唤醒（及重排）的进程数量
///
/// # Security
///
/// Validates that uaddr is properly aligned and points to a user-accessible page.
/// This prevents using kernel addresses or unmapped memory as futex keys.
/// Resolve a futex `(FutexSpace, key_addr)` for user virtual address `uaddr`.
///
/// - When `private` is true (`FUTEX_PRIVATE_FLAG`), always returns the caller's
///   private `MmState` space and `uaddr` (fast path, zero VMA/page-table work).
/// - When `private` is false, checks whether `uaddr` resides in a `MAP_SHARED`
///   VMA (shared anonymous, SysV SHM, or shared file such as `/dev/shm`). If so,
///   keys on the backing object's stable identity and byte offset rather than an
///   unpinned physical address (N-24), so page migration/reclaim/reuse never
///   aliases unrelated waiters and shared PI ownership can be verified against
///   the exact backing object (N-21). Non-shared VMAs fall back to the caller's
///   private space.
fn resolve_futex_key(
    mm_arc: &alloc::sync::Arc<process::MmLock>,
    private_space: &futex::FutexSpace,
    uaddr: usize,
    private: bool,
) -> Result<(futex::FutexSpace, usize), SyscallError> {
    if private {
        return Ok((private_space.clone(), uaddr));
    }
    enum SharedResolved {
        Anon {
            space_id: usize,
            byte_offset: usize,
        },
        File {
            fs_id: u64,
            ino: u64,
            byte_offset: usize,
        },
        /// Read-only `MAP_PRIVATE` file-backed mapping: inspect the leaf PTE
        /// outside the `mm` lock to distinguish a clean read-only file page
        /// (`DIRTY == 0` -> uses `(inode, offset)` matching `MAP_SHARED`) from
        /// a written private copy (`DIRTY == 1`, preserved across
        /// `mprotect(PROT_READ)` -> rejects with `EFAULT`). Writable
        /// `MAP_PRIVATE` file mappings always route through
        /// `PrivateAnonNeedsWriteCheck` so the first user store cannot shift a
        /// waiter's key from the inode bucket to `(mm, uaddr | 1)`.
        ReadOnlyPrivateFile {
            fs_id: u64,
            ino: u64,
            byte_offset: usize,
        },
        /// Non-shared, non-file-backed address (private anonymous VMA or heap/
        /// `brk`/stack/ELF mapping): check effective write access outside the
        /// `mm` lock before forming the MMSHARED key.
        PrivateAnonNeedsWriteCheck,
    }
    let resolved = {
        let mm = mm_arc.lock();
        let vma = mm
            .mmap_regions
            .range(..=uaddr)
            .next_back()
            .and_then(|(&base, &entry)| {
                let len = entry.len();
                (len > 0 && uaddr < base.saturating_add(len)).then_some(entry)
            });
        let is_shared_vma = vma.is_some_and(|entry| entry.is_shared());
        if !is_shared_vma {
            let vma_writable = vma.is_some_and(|entry| entry.prot_write());
            if let Some(private_file) =
                mm.file_regions
                    .range(..=uaddr)
                    .next_back()
                    .and_then(|(&base, fr)| {
                        (!fr.shared && fr.len > 0 && uaddr < base.saturating_add(fr.len)).then(
                            || {
                                if vma_writable {
                                    Ok(SharedResolved::PrivateAnonNeedsWriteCheck)
                                } else {
                                    let off_u64 =
                                        fr.file_offset.saturating_add((uaddr - base) as u64);
                                    let byte_offset = usize::try_from(off_u64)
                                        .map_err(|_| SyscallError::EINVAL)?;
                                    let (fs_id, ino) = fr.backing.dev_ino();
                                    Ok(SharedResolved::ReadOnlyPrivateFile {
                                        fs_id,
                                        ino,
                                        byte_offset,
                                    })
                                }
                            },
                        )
                    })
            {
                Some(private_file)
            } else if vma.is_some_and(|entry| !entry.prot_write()) {
                Some(Err(SyscallError::EFAULT))
            } else {
                Some(Ok(SharedResolved::PrivateAnonNeedsWriteCheck))
            }
        } else if let Some(anon) =
            mm.shared_regions
                .range(..=uaddr)
                .next_back()
                .and_then(|(&base, region)| {
                    let len = region.page_count.saturating_mul(0x1000);
                    (len > 0 && uaddr < base.saturating_add(len)).then(|| {
                        let byte_offset = region
                            .page_offset
                            .saturating_mul(0x1000)
                            .saturating_add(uaddr - base);
                        SharedResolved::Anon {
                            space_id: region.backing_futex_space_id(),
                            byte_offset,
                        }
                    })
                })
        {
            Some(Ok(anon))
        } else if let Some(file) =
            mm.file_regions
                .range(..=uaddr)
                .next_back()
                .and_then(|(&base, fr)| {
                    (fr.shared && fr.len > 0 && uaddr < base.saturating_add(fr.len)).then(|| {
                        let off_u64 = fr.file_offset.saturating_add((uaddr - base) as u64);
                        let byte_offset =
                            usize::try_from(off_u64).map_err(|_| SyscallError::EINVAL)?;
                        let (fs_id, ino) = fr.backing.dev_ino();
                        Ok(SharedResolved::File {
                            fs_id,
                            ino,
                            byte_offset,
                        })
                    })
                })
        {
            Some(file)
        } else {
            None
        }
    };
    match resolved {
        // Read-only `MAP_PRIVATE` regular-file mapping: inspect the leaf PTE
        // outside the `mm` lock. A clean page (`DIRTY == 0`) shares the backing
        // file's `(inode, offset)` key with `MAP_SHARED` mappings per Linux
        // `get_futex_key`; a written private copy (`DIRTY == 1`, preserved
        // across `mprotect(PROT_READ)`) is rejected with `EFAULT`.
        Some(Ok(SharedResolved::ReadOnlyPrivateFile {
            fs_id,
            ino,
            byte_offset,
        })) => {
            let pte_flags = unsafe {
                mm::page_table::with_current_manager(x86_64::VirtAddr::new(0), |mgr| {
                    mgr.translate_with_flags(x86_64::VirtAddr::new(uaddr as u64))
                        .map(|(_, flags)| flags)
                })
            };
            let Some(flags) = pte_flags else {
                return Err(SyscallError::EFAULT);
            };
            if flags.contains(x86_64::structures::paging::PageTableFlags::DIRTY) {
                return Err(SyscallError::EFAULT);
            }
            let space =
                futex::FutexSpace::try_shared_file(fs_id, ino).map_err(futex_error_to_syscall)?;
            Ok((space, byte_offset))
        }
        // Non-private futex on a private/anonymous page remains keyed in the
        // process's `mm` space, but carries `FUTEX_KEY_MMSHARED_BIT` (matching
        // Linux `FUT_OFF_MMSHARED`) so it is distinct from a `FUTEX_PRIVATE`
        // queue at the same 4-byte-aligned user address.
        Some(Ok(SharedResolved::PrivateAnonNeedsWriteCheck)) => {
            kernel_core::usercopy::fault_in_user_page(
                kernel_core::usercopy::UserAddr::new(uaddr),
                true,
            )
            .map_err(|()| SyscallError::EFAULT)?;
            Ok((private_space.clone(), uaddr | futex::FUTEX_KEY_MMSHARED_BIT))
        }
        None => Ok((private_space.clone(), uaddr | futex::FUTEX_KEY_MMSHARED_BIT)),
        Some(Err(e)) => Err(e),
        Some(Ok(SharedResolved::Anon {
            space_id,
            byte_offset,
        })) => Ok((futex::FutexSpace::shared_anon(space_id), byte_offset)),
        Some(Ok(SharedResolved::File {
            fs_id,
            ino,
            byte_offset,
        })) => {
            let space =
                futex::FutexSpace::try_shared_file(fs_id, ino).map_err(futex_error_to_syscall)?;
            Ok((space, byte_offset))
        }
    }
}

fn futex_callback(
    uaddr: usize,
    private: bool,
    request: kernel_core::syscall::FutexRequest,
) -> Result<usize, SyscallError> {
    use kernel_core::syscall::FutexRequest;
    use kernel_core::usercopy::{fault_in_user_page, UserAddr, MMAP_MIN_ADDR, USER_SPACE_TOP};
    use process::current_pid;

    let validate_futex_uaddr = |addr: usize| -> Result<(), SyscallError> {
        if addr & 0x3 != 0 {
            return Err(SyscallError::EINVAL);
        }
        if addr < MMAP_MIN_ADDR
            || addr
                .checked_add(core::mem::size_of::<u32>())
                .is_none_or(|end| end > USER_SPACE_TOP)
        {
            return Err(SyscallError::EFAULT);
        }
        Ok(())
    };

    // Validate alignment (u32 must be 4-byte aligned) and user-space bounds
    // [MMAP_MIN_ADDR, USER_SPACE_TOP] (inclusive of the final 4-byte word at
    // USER_SPACE_TOP - 4), non-boot CR3, and PRESENT | USER_ACCESSIBLE mapping
    // via hardware SMAP + exception-table probe instead of acquiring exclusive
    // `AS_PT_LOCKS[shard]` (`with_current_manager`) on every futex call.
    validate_futex_uaddr(uaddr)?;
    let uaddr_write_intent = matches!(
        request,
        FutexRequest::LockPi { .. } | FutexRequest::UnlockPi
    );
    fault_in_user_page(UserAddr::new(uaddr), uaddr_write_intent)
        .map_err(|()| SyscallError::EFAULT)?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // futex parity: private futexes key by the caller's address space (`MmState`);
    // shared futexes (`!private` on a `MAP_SHARED` VMA) key by physical address
    // in `SHARED_FUTEX_SPACE_ID` so distinct processes sharing memory wake each
    // other across `fork()` and independent `mmap()` calls.
    //
    // PI parity: a PI request also needs the caller's TID as user space
    // sees it (what `gettid` returns, which user space stores in the word) and
    // the PID namespace a TID read from the word is resolved in.
    let is_pi = matches!(
        request,
        FutexRequest::LockPi { .. }
            | FutexRequest::UnlockPi
            | FutexRequest::WaitRequeuePi { .. }
            | FutexRequest::CmpRequeuePi { .. }
    );
    let (mm_arc, private_space, pi_caller) = {
        let proc_arc = process::get_process(pid).ok_or(SyscallError::ESRCH)?;
        let proc = proc_arc.lock();
        let pi_caller = if is_pi {
            let tid = kernel_core::pid_in_owning_namespace(&proc.pid_ns_chain)
                .ok_or(SyscallError::ESRCH)?;
            Some(futex::PiCaller {
                pid,
                tid: u32::try_from(tid).map_err(|_| SyscallError::ESRCH)?,
                ns: kernel_core::owning_namespace(&proc.pid_ns_chain),
            })
        } else {
            None
        };
        (
            alloc::sync::Arc::clone(&proc.mm),
            futex::FutexSpace::of_process(&proc),
            pi_caller,
        )
    };

    let (space, key_addr) = resolve_futex_key(&mm_arc, &private_space, uaddr, private)?;

    let result = match request {
        FutexRequest::Wait {
            expected,
            current,
            timeout_ns,
            bitset,
        } => futex_wait_with_key(
            &space, key_addr, uaddr, expected, current, timeout_ns, bitset,
        ),
        FutexRequest::Wake { count, bitset } => {
            futex_wake_bitset(space.id(), key_addr, count as usize, bitset)
        }
        FutexRequest::Requeue {
            nr_wake,
            nr_requeue,
            uaddr2,
            uaddr2_private,
            compare,
        } => {
            validate_futex_uaddr(uaddr2)?;
            if !uaddr2_private {
                fault_in_user_page(UserAddr::new(uaddr2), false)
                    .map_err(|()| SyscallError::EFAULT)?;
            }
            let (space2, key_addr2) =
                resolve_futex_key(&mm_arc, &private_space, uaddr2, uaddr2_private)?;
            futex_requeue_with_keys(
                &space,
                key_addr,
                uaddr,
                &space2,
                key_addr2,
                nr_wake as usize,
                nr_requeue as usize,
                compare,
            )
        }
        FutexRequest::WakeOp {
            nr_wake,
            nr_wake2,
            uaddr2,
            op,
        } => {
            validate_futex_uaddr(uaddr2)?;
            if !private {
                fault_in_user_page(UserAddr::new(uaddr2), true)
                    .map_err(|()| SyscallError::EFAULT)?;
            }
            let (space2, key_addr2) = resolve_futex_key(&mm_arc, &private_space, uaddr2, private)?;
            futex_wake_op_with_keys(
                (space.id(), key_addr),
                (space2.id(), key_addr2),
                uaddr2,
                nr_wake as usize,
                nr_wake2 as usize,
                op,
            )
        }
        // PI / GAP-5 PI parity: the Linux PI user-word protocol.
        FutexRequest::LockPi {
            timeout_ns,
            trylock,
        } => match pi_caller.as_ref() {
            Some(caller) => {
                futex_lock_pi_with_key(&space, key_addr, uaddr, caller, timeout_ns, trylock)
            }
            None => Err(FutexError::NoProcess),
        },
        FutexRequest::UnlockPi => match pi_caller.as_ref() {
            Some(caller) => futex_unlock_pi_with_key(space.id(), key_addr, uaddr, caller),
            None => Err(FutexError::NoProcess),
        },
        FutexRequest::WaitRequeuePi {
            expected,
            current,
            timeout_ns,
            uaddr2,
        } => {
            validate_futex_uaddr(uaddr2)?;
            if !private {
                fault_in_user_page(UserAddr::new(uaddr2), false)
                    .map_err(|()| SyscallError::EFAULT)?;
            }
            let (space2, key_addr2) = resolve_futex_key(&mm_arc, &private_space, uaddr2, private)?;
            match pi_caller.as_ref() {
                Some(caller) => futex_wait_requeue_pi_with_keys(
                    &space, key_addr, uaddr, expected, current, timeout_ns, &space2, key_addr2,
                    uaddr2, caller,
                ),
                None => Err(FutexError::NoProcess),
            }
        }
        FutexRequest::CmpRequeuePi {
            nr_requeue,
            uaddr2,
            expected,
        } => {
            validate_futex_uaddr(uaddr2)?;
            if !private {
                fault_in_user_page(UserAddr::new(uaddr2), true)
                    .map_err(|()| SyscallError::EFAULT)?;
            }
            let (space2, key_addr2) = resolve_futex_key(&mm_arc, &private_space, uaddr2, private)?;
            match pi_caller.as_ref() {
                Some(caller) => futex_cmp_requeue_pi_with_keys(
                    &space,
                    key_addr,
                    uaddr,
                    &space2,
                    key_addr2,
                    uaddr2,
                    nr_requeue as usize,
                    expected,
                    caller,
                ),
                None => Err(FutexError::NoProcess),
            }
        }
        FutexRequest::WaitV {
            entries,
            len,
            timeout_ns,
        } => {
            if len == 0 || len > 128 {
                return Err(SyscallError::EINVAL);
            }
            // lint-repr-c-copy: allow (caller-owned live slice of (usize, u32, bool) for synchronous futex_op)
            let slice = unsafe { core::slice::from_raw_parts(entries, len) };
            let mut resolved: mm::AdmittedVec<(futex::FutexSpace, usize, usize, u32)> =
                mm::AdmittedVec::new(mm::HeapClass::Futex);
            resolved
                .try_reserve(len)
                .map_err(|_| SyscallError::ENOMEM)?;
            for (idx, &(entry_uaddr, expected, entry_private)) in slice.iter().enumerate() {
                if idx > 0 || entry_uaddr != uaddr {
                    validate_futex_uaddr(entry_uaddr)?;
                    if !entry_private {
                        fault_in_user_page(UserAddr::new(entry_uaddr), false)
                            .map_err(|()| SyscallError::EFAULT)?;
                    }
                }
                let (es, ek) =
                    resolve_futex_key(&mm_arc, &private_space, entry_uaddr, entry_private)?;
                resolved
                    .try_push((es, ek, entry_uaddr, expected))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            futex_waitv_with_keys(resolved.as_slice(), timeout_ns)
        }
    };
    // The namespace reference the PI caller holds is dropped here, with no
    // lock held.
    drop(pi_caller);
    result.map_err(futex_error_to_syscall)
}

fn futex_error_to_syscall(error: FutexError) -> SyscallError {
    match error {
        FutexError::WouldBlock => SyscallError::EAGAIN,
        FutexError::Fault => SyscallError::EFAULT,
        FutexError::NoProcess => SyscallError::ESRCH,
        FutexError::InvalidOperation => SyscallError::EINVAL,
        FutexError::TimedOut => SyscallError::ETIMEDOUT,
        FutexError::OwnerDied => SyscallError::EOWNERDEAD,
        // Pending kill interrupted the futex wait -> EINTR.
        FutexError::Interrupted => SyscallError::EINTR,
        // Handler signal interrupted a PI wait -> kernel-internal ERESTARTNOINTR.
        FutexError::RestartNoIntr => SyscallError::ERESTARTNOINTR,
        // per-space futex-bucket budget exhausted -> ENOMEM.
        FutexError::TooManyBuckets => SyscallError::ENOMEM,
        // PI parity: FUTEX_UNLOCK_PI by a task the word does not name.
        FutexError::NotOwner => SyscallError::EPERM,
        FutexError::Deadlock => SyscallError::EDEADLK,
        // PI review D2-1: internal (fault the word in and retry); never
        // expected here.
        FutexError::WordFault => SyscallError::EFAULT,
    }
}

/// 进程退出时的 IPC 清理（端点 + futex 表）
///
/// 注册到 kernel_core 的进程清理回调，确保进程退出时自动清理所有 IPC 资源
///
/// Accept TGID directly to avoid re-locking the process.
/// The caller (free_process_resources) already holds the process lock.
/// Accept IPC namespace ID for per-namespace endpoint cleanup.
/// Accept reaped generation so delayed cleanup cannot target a
/// recycled PID's endpoints / waiters / PI state after the table slot is free.
fn ipc_cleanup(
    pid: process::ProcessId,
    tgid: process::ProcessId,
    ipc_ns_id: NamespaceId,
    generation: u64,
) {
    // (iteration-2): always run generation-filtered endpoint drain —
    // never skip the entire purge based on a TOCTOU get_process sample. The
    // registry removes only endpoints whose owner_generation matches `generation`.
    cleanup_process_endpoints(ipc_ns_id, pid, generation);
    cleanup_process_futexes(pid, tgid, generation);
    // Drain wait-queue entries stamped with this process
    // generation (or plain wait counters for this pid when no live successor).
    ipc::cleanup_waitqueues_for_pid(pid, generation);
}

/// Futex 唤醒回调（用于线程退出时的 clear_child_tid 机制）
///
/// 唤醒等待在指定地址上的进程，键为退出任务的地址空间（GAP-5 futex
/// parity），所以线程组内的线程和共享地址空间的 CLONE_VM 子进程都能被唤醒。
///
/// # Arguments
///
/// * `tgid` - 退出任务的线程组ID，用于找到它的地址空间
/// * `uaddr` - 用户空间 futex 地址
/// * `max_wake` - 最大唤醒数量
///
/// # Returns
///
/// 实际唤醒的进程数量
fn futex_wake_callback(tgid: process::ProcessId, uaddr: usize, max_wake: usize) -> usize {
    // Reject unaligned clear_child_tid addresses before forming a futex key
    // (matching Linux `do_futex` -> EINVAL, waking 0 waiters) so an odd
    // address like `x + 1` cannot collide with `(mm, x | FUTEX_KEY_MMSHARED_BIT)`.
    if uaddr & 0x3 != 0 {
        return 0;
    }
    // The process subsystem calls this from `terminate_process` for a task
    // that may not be current (a deferred kill), passing only its TGID. The
    // group leader shares the task's address space and stays in the process
    // table while any member lives (GAP-5 G1: a zombie leader is reaped only
    // as the last member), and RF180-3 keeps the TGID number pinned, so the
    // leader's `mm` names the exiting task's key space.
    let space = match process::get_process(tgid) {
        Some(leader) => futex::FutexSpace::id_of_mm(&leader.lock().mm),
        None => return 0,
    };
    // Linux `mm_release` issues a non-private `FUTEX_WAKE` on `clear_child_tid`,
    // which lands on `(mm, uaddr | FUTEX_KEY_MMSHARED_BIT)` for private VMAs.
    // Wake that key first, then fall back to private `(mm, uaddr)` for any
    // remaining budget so both `FUTEX_WAIT` and `FUTEX_WAIT_PRIVATE` joiners wake.
    let mut woken = futex_wake(space, uaddr | futex::FUTEX_KEY_MMSHARED_BIT, max_wake);
    if woken < max_wake {
        woken += futex_wake(space, uaddr, max_wake - woken);
    }
    woken
}

/// 初始化IPC子系统
///
/// 注册进程清理回调，确保进程退出时自动清理其IPC端点。
/// 同时注册系统调用回调，使 kernel_core 的 sys_pipe/sys_read/sys_write/sys_close
/// 能够操作管道。
pub fn init() {
    // 初始化 WaitQueue 超时定时器
    sync::init_waitqueue_timers();

    // 注册IPC清理回调到进程管理子系统（包括端点和 futex 清理）
    kernel_core::register_ipc_cleanup(ipc_cleanup);

    // robust-list cleanup must run while the dying task's
    // address space is still mapped, before the post-reap IPC drain.
    process::register_robust_futex_cleanup(futex::exit_robust_futexes_with_tid);

    // 注册 futex 唤醒回调，用于线程退出时的 clear_child_tid 机制
    process::register_futex_wake(futex_wake_callback);

    // futex parity (review F7): exec drops the old image's buckets.
    process::register_futex_exec(futex::futex_drop_space);

    // 注册系统调用回调
    kernel_core::register_pipe_callback(pipe_create_callback);
    kernel_core::register_fd_read_callback(fd_read_callback);
    kernel_core::register_fd_write_callback(fd_write_callback);
    kernel_core::register_fd_close_callback(fd_close_callback);
    kernel_core::register_futex_callback(futex_callback);
    mm::heap_admission::register_cache_reclaim_callback(pipe::drain_all_recycled_pipe_storage);
    mm::heap_admission::register_owner_cache_drain_callback(
        pipe::drain_recycled_pipe_storage_for_owner,
    );

    ipc::init();
    klog_always!("  Synchronization primitives loaded (WaitQueue, KMutex, Semaphore, CondVar)");
    klog_always!("  Pipe support loaded (anonymous pipes with blocking I/O)");
    klog_always!("  Futex support loaded (user-space fast mutex with timeout)");
    klog_always!("  Syscall callbacks registered (pipe, read, write, close, futex)");
}
