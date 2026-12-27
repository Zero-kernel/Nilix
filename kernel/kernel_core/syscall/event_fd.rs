//! Syscall family module: `eventfd*`, `timerfd_*`, and `signalfd*`.
//!
//! Implements Linux x86-64:
//! - `eventfd(284)`, `eventfd2(290)`
//! - `timerfd_create(283)`, `timerfd_settime(286)`, `timerfd_gettime(287)`
//! - `signalfd(282)`, `signalfd4(289)`
//!
//! Preserves Nilix's exact `RF180-37` FD/capability preflight publication,
//! capability rights enforcement, and zero-lock-held usercopy discipline.

use super::*;
use crate::event_fd::{
    self, TimerFdInstance, EFD_CLOEXEC, EFD_NONBLOCK, EFD_SEMAPHORE, EFD_VALID_FLAGS, SFD_CLOEXEC,
    SFD_NONBLOCK, SFD_VALID_FLAGS, TFD_CLOEXEC, TFD_NONBLOCK, TFD_VALID_CREATE_FLAGS,
};
use alloc::sync::Arc;
use mm::HeapClass;

const ITIMERSPEC_WIRE_SIZE: usize = core::mem::size_of::<ItimerSpec>(); // 32
const SIGSET_WIRE_SIZE: usize = 8;

/// Read a 32-byte Linux `struct itimerspec` (`it_interval`, `it_value`) from
/// userspace without unaligned struct references (`lint-repr-c-copy` clean).
fn read_itimerspec_from_user(ptr: *const u8) -> Result<(u64, u64), SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(ptr, ITIMERSPEC_WIRE_SIZE)?;
    let mut raw = [0u8; ITIMERSPEC_WIRE_SIZE];
    copy_from_user(&mut raw, ptr)?;
    let it_interval_sec = i64::from_ne_bytes(raw[0..8].try_into().unwrap());
    let it_interval_nsec = i64::from_ne_bytes(raw[8..16].try_into().unwrap());
    let it_value_sec = i64::from_ne_bytes(raw[16..24].try_into().unwrap());
    let it_value_nsec = i64::from_ne_bytes(raw[24..32].try_into().unwrap());
    let interval_ns = TimerFdInstance::timespec_to_ns(it_interval_sec, it_interval_nsec)?;
    let value_ns = TimerFdInstance::timespec_to_ns(it_value_sec, it_value_nsec)?;
    Ok((interval_ns, value_ns))
}

/// Write a 32-byte Linux `struct itimerspec` (`it_interval`, `it_value`) to
/// userspace without unaligned struct references (`lint-repr-c-copy` clean).
fn write_itimerspec_to_user(
    ptr: *mut u8,
    interval_ns: u64,
    remaining_ns: u64,
) -> Result<(), SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(ptr, ITIMERSPEC_WIRE_SIZE)?;
    let (isec, insec) = TimerFdInstance::ns_to_timespec(interval_ns);
    let (vsec, vnsec) = TimerFdInstance::ns_to_timespec(remaining_ns);
    let mut raw = [0u8; ITIMERSPEC_WIRE_SIZE];
    raw[0..8].copy_from_slice(&isec.to_ne_bytes());
    raw[8..16].copy_from_slice(&insec.to_ne_bytes());
    raw[16..24].copy_from_slice(&vsec.to_ne_bytes());
    raw[24..32].copy_from_slice(&vnsec.to_ne_bytes());
    copy_to_user(ptr, &raw)
}

/// Resolve and capability-verify a `TimerFdInstance` from `fd`.
fn resolve_timerfd(
    fd: i32,
    required_rights: cap::CapRights,
) -> Result<Arc<TimerFdInstance>, SyscallError> {
    let cpu = cpu_local::current_cpu_id();
    let pid = crate::process::current_pid_on_cpu(cpu).ok_or(SyscallError::ESRCH)?;
    let fast = crate::process::with_current_files_and_cap_locked_on_cpu(
        cpu,
        pid,
        |files, cap_table, _ns| {
            let fd_obj = files.get_fd_direct(fd).ok_or(SyscallError::EBADF)?;
            let Some(tfd_file) = fd_obj.as_any().downcast_ref::<TimerFdFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let expected_id = tfd_file.timerfd_id;
            cap_table
                .with_entry(tfd_file.cap_id_val(), |entry| {
                    if !entry.rights.contains(required_rights) {
                        return Err(SyscallError::EACCES);
                    }
                    match entry.object {
                        cap::CapObject::TimerFd(id) if id == expected_id => Ok(()),
                        _ => Err(SyscallError::EBADF),
                    }
                })
                .map_err(cap_error_to_syscall)??;
            Ok((expected_id, tfd_file.upgrade_cached()))
        },
    );
    let (timerfd_id, cached) = match fast {
        Some(res) => res?,
        None => crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let Some(tfd_file) = fd_obj.as_any().downcast_ref::<TimerFdFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let expected_id = tfd_file.timerfd_id;
            proc.capability_with_entry(tfd_file.cap_id_val(), |entry| {
                if !entry.rights.contains(required_rights) {
                    return Err(SyscallError::EACCES);
                }
                match entry.object {
                    cap::CapObject::TimerFd(id) if id == expected_id => Ok(()),
                    _ => Err(SyscallError::EBADF),
                }
            })
            .map_err(cap_error_to_syscall)??;
            Ok((expected_id, tfd_file.upgrade_cached()))
        })
        .ok_or(SyscallError::ESRCH)??,
    };
    if let Some(tfd) = cached {
        return Ok(tfd);
    }
    event_fd::get_timerfd(timerfd_id).ok_or(SyscallError::EBADF)
}

// ============================================================================
// eventfd(284) & eventfd2(290)
// ============================================================================

/// Shared single-lock Tier-1 fast installer for capability-backed FDs
/// (`epoll`, `eventfd`, `timerfd`, `signalfd`, `pidfd`) when LSM is permissive
/// and the process is in the root cgroup (`cgroup_id == 0`).
///
/// Locks `(files_ptr, cap_ptr)` ONCE, validates FD limit & map capacity before
/// allocating the capability, installs the descriptor, and emits the exact
/// `AuditCapOperation::Allocate` audit event outside the lock.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn install_cap_fd_fast_on_cpu<F>(
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cloexec: bool,
    cap_entry: cap::CapEntry,
    make_desc: F,
) -> Result<usize, SyscallError>
where
    F: FnOnce(cap::CapId) -> crate::process::FileDescriptor,
{
    let limit = (rlim_nofile_cur.min(crate::process::MAX_FD as u32)) as i32;
    let (fd, cap_id) = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            files.allocate_fd_with_cap_fast(cap_table, cloexec, limit, cap_entry, make_desc)
        })
    }?;
    if audit::is_active() {
        let subject = audit::AuditSubject::new_in_user_ns(
            pid as u32,
            audit_host_euid_egid as u32,
            (audit_host_euid_egid >> 32) as u32,
            None,
            audit_user_ns_id,
        );
        let _ = audit::emit_capability_event(
            audit::AuditOutcome::Success,
            subject,
            cap_id.raw(),
            audit::AuditCapOperation::Allocate,
            None,
            0,
            crate::time::get_ticks(),
        );
    }
    Ok(fd as usize)
}

/// Fast-leaf `eventfd2(initval, flags)` (284 / 290) using single-lock
/// `(files_ptr, cap_ptr)` publication.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_eventfd2_fast_on_cpu(
    pid: ProcessId,
    initval: u32,
    flags: u32,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !EFD_VALID_FLAGS) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0 || cap_ptr == 0 || cgroup_id != 0 {
        return None;
    }
    let semaphore = (flags & EFD_SEMAPHORE) != 0;
    let nonblock = (flags & EFD_NONBLOCK) != 0;
    let cloexec = (flags & EFD_CLOEXEC) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let efd = match event_fd::create_eventfd(initval, semaphore, nonblock) {
        Ok(e) => e,
        Err(err) => return Some(Err(err)),
    };
    let efd_id = efd.id;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::EventFd(efd_id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    match install_cap_fd_fast_on_cpu(
        pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_host_euid_egid,
        audit_user_ns_id,
        cloexec,
        cap_entry,
        |cap_id| descriptor.finalize(EventFdFile::new_with_cached(cap_id, efd_id, Some(efd))),
    ) {
        Ok(fd) => Some(Ok(fd)),
        Err(err) => {
            event_fd::close_eventfd(efd_id);
            Some(Err(err))
        }
    }
}

/// Fast-leaf `timerfd_create(clockid, flags)` (283) using single-lock
/// `(files_ptr, cap_ptr)` publication.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_timerfd_create_fast_on_cpu(
    pid: ProcessId,
    clockid: i32,
    flags: u32,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !TFD_VALID_CREATE_FLAGS) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if !matches!(
        clockid,
        event_fd::CLOCK_REALTIME | event_fd::CLOCK_MONOTONIC | event_fd::CLOCK_BOOTTIME
    ) {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0 || cap_ptr == 0 || cgroup_id != 0 {
        return None;
    }
    let nonblock = (flags & TFD_NONBLOCK) != 0;
    let cloexec = (flags & TFD_CLOEXEC) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let tfd = match event_fd::create_timerfd(clockid, nonblock) {
        Ok(t) => t,
        Err(err) => return Some(Err(err)),
    };
    let tfd_id = tfd.id;
    let tfd_weak = Arc::downgrade(&tfd);
    drop(tfd);
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::TimerFd(tfd_id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    match install_cap_fd_fast_on_cpu(
        pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_host_euid_egid,
        audit_user_ns_id,
        cloexec,
        cap_entry,
        |cap_id| descriptor.finalize(TimerFdFile::new_with_cached(cap_id, tfd_id, tfd_weak)),
    ) {
        Ok(fd) => Some(Ok(fd)),
        Err(err) => {
            event_fd::close_timerfd(tfd_id);
            Some(Err(err))
        }
    }
}

/// Fast-leaf `signalfd4(-1, mask, sigsetsize, flags)` (282 / 289) using
/// `copy_from_user_safe_on_cpu` + single-lock `(files_ptr, cap_ptr)` publication.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_signalfd4_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fd: i32,
    mask_ptr: *const u8,
    sigsetsize: usize,
    flags: u32,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !SFD_VALID_FLAGS) != 0 || sigsetsize != SIGSET_WIRE_SIZE {
        return Some(Err(SyscallError::EINVAL));
    }
    if mask_ptr.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    if fd != -1 || files_ptr == 0 || cap_ptr == 0 || cgroup_id != 0 {
        return None;
    }
    let mut raw_bytes = [0u8; SIGSET_WIRE_SIZE];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut raw_bytes, mask_ptr).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let raw_mask = u64::from_ne_bytes(raw_bytes);
    let nonblock = (flags & SFD_NONBLOCK) != 0;
    let cloexec = (flags & SFD_CLOEXEC) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let sfd = match event_fd::create_signalfd(raw_mask, nonblock) {
        Ok(s) => s,
        Err(err) => return Some(Err(err)),
    };
    let sfd_id = sfd.id;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::SignalFd(sfd_id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    match install_cap_fd_fast_on_cpu(
        pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_host_euid_egid,
        audit_user_ns_id,
        cloexec,
        cap_entry,
        |cap_id| descriptor.finalize(SignalFdFile::new_with_cached(cap_id, sfd_id, Some(sfd))),
    ) {
        Ok(new_fd) => Some(Ok(new_fd)),
        Err(err) => {
            event_fd::close_signalfd(sfd_id);
            Some(Err(err))
        }
    }
}

/// Fast-leaf `pidfd_open(target_pid, flags)` (434) for self (`target_pid == ns_tgid`)
/// using single-lock `(files_ptr, cap_ptr)` publication.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_pidfd_open_fast_on_cpu(
    cpu: usize,
    caller_pid: ProcessId,
    target_pid: i32,
    flags: u32,
    ns_tgid: u64,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !event_fd::PIDFD_VALID_FLAGS) != 0 || target_pid <= 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0
        || cap_ptr == 0
        || cgroup_id != 0
        || ns_tgid == 0
        || (target_pid as u64) != ns_tgid
    {
        return None;
    }
    let (target_tgid, target_generation, is_leader) =
        crate::process::with_current_process_locked_on_cpu(cpu, caller_pid, |p| {
            (p.tgid, p.generation, p.pid == p.tgid)
        })?;
    if !is_leader {
        return None;
    }
    let nonblock = (flags & event_fd::PIDFD_NONBLOCK) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let pfd = match event_fd::create_pidfd(target_tgid, target_generation, nonblock) {
        Ok(p) => p,
        Err(err) => return Some(Err(err)),
    };
    let pfd_id = pfd.id;
    drop(pfd);
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::PidFd(pfd_id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    match install_cap_fd_fast_on_cpu(
        caller_pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_host_euid_egid,
        audit_user_ns_id,
        true,
        cap_entry,
        |cap_id| descriptor.finalize(PidFdFile::new(cap_id, pfd_id, target_tgid)),
    ) {
        Ok(fd) => Some(Ok(fd)),
        Err(err) => {
            event_fd::close_pidfd(pfd_id);
            Some(Err(err))
        }
    }
}

/// Linux `eventfd(2)` (syscall 284).
pub(super) fn sys_eventfd(initval: u32) -> SyscallResult {
    sys_eventfd2(initval, 0)
}

/// Linux `eventfd2(2)` (syscall 290).
pub(super) fn sys_eventfd2(initval: u32, flags: u32) -> SyscallResult {
    if (flags & !EFD_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let semaphore = (flags & EFD_SEMAPHORE) != 0;
    let nonblock = (flags & EFD_NONBLOCK) != 0;
    let cloexec = (flags & EFD_CLOEXEC) != 0;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };

    // Preflight FileDescriptor, FD slot, and LSM-gated capability
    // BEFORE allocating the kernel EventFdInstance.
    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, &cap_authority, authorization)?
    };

    let efd = event_fd::create_eventfd(initval, semaphore, nonblock)?;

    let cap_id = capability.cap_id();
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::EventFd(efd.id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    let grant = capability.install(cap_entry);
    let desc = descriptor.finalize(EventFdFile::new_with_cached(
        cap_id,
        efd.id,
        Some(Arc::clone(&efd)),
    ));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared eventfd FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(fd as usize)
}

// ============================================================================
// timerfd_create(283), timerfd_settime(286), timerfd_gettime(287)
// ============================================================================

/// Linux `timerfd_create(2)` (syscall 283).
pub(super) fn sys_timerfd_create(clockid: i32, flags: u32) -> SyscallResult {
    if (flags & !TFD_VALID_CREATE_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if !matches!(
        clockid,
        event_fd::CLOCK_REALTIME | event_fd::CLOCK_MONOTONIC | event_fd::CLOCK_BOOTTIME
    ) {
        return Err(SyscallError::EINVAL);
    }
    let nonblock = (flags & TFD_NONBLOCK) != 0;
    let cloexec = (flags & TFD_CLOEXEC) != 0;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };

    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, &cap_authority, authorization)?
    };

    let tfd = event_fd::create_timerfd(clockid, nonblock)?;

    let cap_id = capability.cap_id();
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::TimerFd(tfd.id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    let grant = capability.install(cap_entry);
    let desc = descriptor.finalize(TimerFdFile::new_with_cached(
        cap_id,
        tfd.id,
        Arc::downgrade(&tfd),
    ));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared timerfd FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(fd as usize)
}

/// Linux `timerfd_settime(2)` (syscall 286).
pub(super) fn sys_timerfd_settime(
    fd: i32,
    flags: u32,
    new_value: *const u8,
    old_value: *mut u8,
) -> SyscallResult {
    let tfd = resolve_timerfd(fd, cap::CapRights::WRITE)?;
    let (new_interval_ns, new_value_ns) = read_itimerspec_from_user(new_value)?;
    if !old_value.is_null() {
        validate_user_ptr_mut(old_value, ITIMERSPEC_WIRE_SIZE)?;
        verify_user_memory(old_value as *const u8, ITIMERSPEC_WIRE_SIZE, true)?;
    }

    let (old_interval, old_remaining) = tfd.settime(flags, new_interval_ns, new_value_ns)?;

    if !old_value.is_null() {
        write_itimerspec_to_user(old_value, old_interval, old_remaining)?;
    }
    Ok(0)
}

/// Linux `timerfd_gettime(2)` (syscall 287).
pub(super) fn sys_timerfd_gettime(fd: i32, curr_value: *mut u8) -> SyscallResult {
    let tfd = resolve_timerfd(fd, cap::CapRights::READ)?;
    if curr_value.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(curr_value, ITIMERSPEC_WIRE_SIZE)?;
    let (interval_ns, remaining_ns) = tfd.gettime()?;
    write_itimerspec_to_user(curr_value, interval_ns, remaining_ns)?;
    Ok(0)
}

// ============================================================================
// signalfd(282) & signalfd4(289)
// ============================================================================

/// Linux `signalfd(2)` (syscall 282).
pub(super) fn sys_signalfd(fd: i32, mask_ptr: *const u8, sigsetsize: usize) -> SyscallResult {
    sys_signalfd4(fd, mask_ptr, sigsetsize, 0)
}

/// Linux `signalfd4(2)` (syscall 289).
pub(super) fn sys_signalfd4(
    fd: i32,
    mask_ptr: *const u8,
    sigsetsize: usize,
    flags: u32,
) -> SyscallResult {
    if (flags & !SFD_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if sigsetsize != SIGSET_WIRE_SIZE {
        return Err(SyscallError::EINVAL);
    }
    if mask_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(mask_ptr, SIGSET_WIRE_SIZE)?;
    let mut raw_bytes = [0u8; SIGSET_WIRE_SIZE];
    copy_from_user(&mut raw_bytes, mask_ptr)?;
    let raw_mask = u64::from_ne_bytes(raw_bytes);

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Update mask of an existing signalfd when fd != -1.
    if fd != -1 {
        let signalfd_id = {
            let proc = process.lock();
            let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            let Some(sfd_file) = fd_obj.as_any().downcast_ref::<SignalFdFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let entry = proc
                .capability_lookup(sfd_file.cap_id_val())
                .map_err(cap_error_to_syscall)?;
            if !entry.rights.contains(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            match entry.object {
                cap::CapObject::SignalFd(id) if id == sfd_file.signalfd_id => id,
                _ => return Err(SyscallError::EBADF),
            }
        };
        let sfd = event_fd::get_signalfd(signalfd_id).ok_or(SyscallError::EBADF)?;
        sfd.update_mask(raw_mask);
        return Ok(fd as usize);
    }

    // Create a new signalfd when fd == -1.
    let nonblock = (flags & SFD_NONBLOCK) != 0;
    let cloexec = (flags & SFD_CLOEXEC) != 0;

    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };

    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, &cap_authority, authorization)?
    };

    let sfd = event_fd::create_signalfd(raw_mask, nonblock)?;

    let cap_id = capability.cap_id();
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::SignalFd(sfd.id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    let grant = capability.install(cap_entry);
    let desc = descriptor.finalize(SignalFdFile::new_with_cached(
        cap_id,
        sfd.id,
        Some(Arc::clone(&sfd)),
    ));
    let new_fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared signalfd FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(new_fd as usize)
}

// ============================================================================
// pidfd_open(434), pidfd_send_signal(424), pidfd_getfd(438)
// ============================================================================

/// Resolve and capability-verify a `PidFdInstance` from `pidfd`.
///
/// Linux contract: invalid FD -> `EBADF`; valid FD that is not a pidfd -> `EINVAL`.
pub(super) fn resolve_pidfd(pidfd: i32) -> Result<Arc<event_fd::PidFdInstance>, SyscallError> {
    if pidfd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let pidfd_id = {
        let proc = process.lock();
        let fd_obj = proc.get_fd(pidfd).ok_or(SyscallError::EBADF)?;
        let Some(pfd_file) = fd_obj.as_any().downcast_ref::<PidFdFile>() else {
            return Err(SyscallError::EINVAL);
        };
        let entry = proc
            .capability_lookup(pfd_file.cap_id_val())
            .map_err(|_| SyscallError::EBADF)?;
        match entry.object {
            cap::CapObject::PidFd(id) if id == pfd_file.pidfd_id => id,
            _ => return Err(SyscallError::EBADF),
        }
    };
    event_fd::get_pidfd(pidfd_id).ok_or(SyscallError::EBADF)
}

/// `pidfd_open(pid, flags)` (Linux x86_64 syscall 434).
///
/// Opens a race-free file descriptor bound to thread-group leader `(tgid, generation)`
/// with `O_CLOEXEC` unconditionally set (per Linux ABI).
pub(super) fn sys_pidfd_open(pid: i32, flags: u32) -> SyscallResult {
    if (flags & !event_fd::PIDFD_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if pid <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let nonblock = (flags & event_fd::PIDFD_NONBLOCK) != 0;

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_process = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;
    let (owning_ns, cap_authority, credentials) = {
        let proc = caller_process.lock();
        (
            crate::pid_namespace::owning_namespace(&proc.pid_ns_chain),
            proc.capability_table_authority(),
            proc.shared_credentials(),
        )
    };

    let target_global_pid = match &owning_ns {
        Some(ns) => crate::pid_namespace::resolve_pid_in_namespace(ns, pid as ProcessId)
            .ok_or(SyscallError::ESRCH)?,
        None => pid as ProcessId,
    };
    drop(owning_ns);

    let (target_tgid, target_generation) = {
        let target_arc = get_process(target_global_pid).ok_or(SyscallError::ESRCH)?;
        let t = target_arc.lock();
        if t.state == crate::process::ProcessState::Terminated {
            return Err(SyscallError::ESRCH);
        }
        // Linux pidfd_open(2): target must be a thread-group leader.
        if t.pid != t.tgid {
            return Err(SyscallError::EINVAL);
        }
        (t.tgid, t.generation)
    };

    // Preflight FileDescriptor, O_CLOEXEC FD slot, and capability BEFORE
    // creating the kernel PidFdInstance.
    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(caller_process.clone(), true)?;
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = caller_process.lock();
        prepare_cap_allocation_authorized(&proc, &cap_authority, authorization)?
    };

    let pfd = event_fd::create_pidfd(target_tgid, target_generation, nonblock)?;

    let cap_id = capability.cap_id();
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::PidFd(pfd.id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    let grant = capability.install(cap_entry);
    let desc = descriptor.finalize(PidFdFile::new(cap_id, pfd.id, target_tgid));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared pidfd FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(fd as usize)
}

/// Fast-leaf `pidfd_send_signal(pidfd, 0, NULL, 0)` (424) targeting the caller's own
/// thread group (liveness check). Caller emits `audit::emit_syscall_fast` on `Ok`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_pidfd_send_signal_self0_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    self_tgid: ProcessId,
    pidfd: i32,
    sig: i32,
    uinfo: *const u8,
    flags: u32,
) -> Option<SyscallResult> {
    if sig != 0 || !uinfo.is_null() || flags != 0 || pidfd < 0 || files_ptr == 0 {
        return None;
    }
    let pidfd_id = unsafe {
        crate::process::with_files_ptr_locked(files_ptr, |files| {
            let desc = files.get_fd_direct(pidfd)?;
            let pfd = desc.as_any().downcast_ref::<PidFdFile>()?;
            if pfd.target_tgid != self_tgid {
                return None;
            }
            Some(pfd.pidfd_id)
        })
    }?;
    // Verify `target_generation` outside `with_files_ptr_locked` so a stale
    // pidfd whose TGID was recycled to `self_tgid` falls back to slow path (`ESRCH`).
    let pfd_inst = event_fd::get_pidfd(pidfd_id)?;
    let live_gen = if pid == self_tgid {
        crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| p.generation)?
    } else {
        crate::process::with_process_ref(self_tgid, |p| p.lock().generation)?
    };
    if pfd_inst.target_tgid != self_tgid || live_gen != pfd_inst.target_generation {
        return None;
    }
    Some(Ok(0))
}

/// Fast-leaf `pidfd_getfd(pidfd, targetfd, 0)` (438) when `pidfd` targets the caller's
/// own thread group under permissive LSM. Duplicates `targetfd` with `O_CLOEXEC`.
/// Caller emits `audit::emit_syscall_fast` on `Ok`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_pidfd_getfd_self_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    self_tgid: ProcessId,
    pidfd: i32,
    targetfd: i32,
    flags: u32,
    nofile: u32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if flags != 0 || pidfd < 0 || targetfd < 0 || files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    let pidfd_id = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let pdesc = files.get_fd_direct(pidfd)?;
            let pfd = pdesc.as_any().downcast_ref::<PidFdFile>()?;
            if pfd.target_tgid != self_tgid {
                return None;
            }
            let tdesc = files.get_fd_direct(targetfd)?;
            if let Some(cid) = tdesc.cap_id() {
                let noxfer = cap_table
                    .with_entry(cid, |e| e.flags.contains(cap::CapFlags::NOXFER))
                    .unwrap_or(true);
                if noxfer {
                    return None;
                }
            }
            Some(pfd.pidfd_id)
        })
    }?;
    // Verify `target_generation` strictly outside `with_files_and_cap_ptrs_locked`
    // (preserving Process -> FilesTable lock order) so a stale pidfd for an exited
    // process whose TGID was recycled to `self_tgid` falls back to slow path (`ESRCH`).
    let pfd_inst = event_fd::get_pidfd(pidfd_id)?;
    let live_gen = if pid == self_tgid {
        crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| p.generation)?
    } else {
        // The leader and this thread can have different Landlock domains.
        // Confined non-leaders need the slow path's target authorization.
        if crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
            p.landlock_domain.is_some()
        })? {
            return None;
        }
        crate::process::with_process_ref(self_tgid, |p| p.lock().generation)?
    };
    if pfd_inst.target_tgid != self_tgid || live_gen != pfd_inst.target_generation {
        return None;
    }
    // Duplicate `targetfd` with `O_CLOEXEC` using the existing fast dup path.
    super::fs::sys_dup_cloexec_fast_on_cpu(cpu, pid, targetfd, nofile, files_ptr, cap_ptr)
}

/// `pidfd_send_signal(pidfd, sig, info, flags)` (Linux x86_64 syscall 424).
///
/// Delivers `sig` (with optional `siginfo_t`) to the process referenced by
/// `pidfd`, immune to PID recycling via generation verification, and reusing
/// the full `kill_global_target` DAC/init/anti-spoofing/LSM path.
pub(super) fn sys_pidfd_send_signal(
    pidfd: i32,
    sig: i32,
    uinfo: *const u8,
    flags: u32,
) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if sig != 0 {
        let _ = crate::signal::Signal::from_raw(sig)?;
    }

    let explicit_info = if !uinfo.is_null() {
        let mut raw = [0u8; 128];
        copy_from_user(&mut raw, uinfo)?;
        Some(crate::signal::SigInfo::from_wire_bytes(sig, &raw))
    } else {
        None
    };

    let pfd = resolve_pidfd(pidfd)?;
    let target_tgid = pfd.target_tgid;
    let target_gen = pfd.target_generation;
    drop(pfd);

    // Verify generation and live state and pin the target's `ThreadGroup` Arc
    // so PID recycling can never divert the signal to a newly spawned process.
    let target_group = {
        let target_arc = get_process(target_tgid).ok_or(SyscallError::ESRCH)?;
        let t = target_arc.lock();
        if t.generation != target_gen
            || t.pid != t.tgid
            || t.thread_group.live() == 0
            || t.state == crate::process::ProcessState::Terminated
        {
            return Err(SyscallError::ESRCH);
        }
        Arc::clone(&t.thread_group)
    };

    // Never pass raw global `target_tgid` as `log_pid` into kprintln!.
    kill_global_target(
        target_tgid,
        0,
        sig,
        KillTarget::Process,
        explicit_info,
        Some(&target_group),
    )
}

/// `pidfd_getfd(pidfd, targetfd, flags)` (Linux x86_64 syscall 438).
///
/// Duplicates file descriptor `targetfd` from the process identified by `pidfd`
/// into the caller's FD table (with `O_CLOEXEC` always set). Enforces Linux
/// `PTRACE_MODE_ATTACH_REALCREDS` DAC (including `mm.dumpable` & `mm.user_ns`) +
/// mandatory `lsm::hook_ptrace(..., ATTACH)` + `CapFlags::NOXFER` +
/// `lsm::hook_task_cap_modify(..., DELEGATE)` + atomic `RF180-37` FD/cap
/// publication, with Phase 2 credential/exec TOCTOU re-verification.
pub(super) fn sys_pidfd_getfd(pidfd: i32, targetfd: i32, flags: u32) -> SyscallResult {
    if flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    if targetfd < 0 {
        return Err(SyscallError::EBADF);
    }

    let pfd = resolve_pidfd(pidfd)?;
    let target_tgid = pfd.target_tgid;
    let target_gen = pfd.target_generation;
    drop(pfd);

    let caller_pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let caller_process = get_process(caller_pid).ok_or(SyscallError::ESRCH)?;

    // Snapshot caller identity & authority BEFORE locking target (never hold
    // two PCB locks simultaneously).
    let (
        caller_group,
        caller_user_ns,
        caller_ruid,
        caller_rgid,
        caller_has_cap_ptrace,
        caller_cap_permitted,
        caller_domain,
        cap_authority,
        credentials,
    ) = {
        let proc = caller_process.lock();
        let creds = proc.shared_credentials();
        let (ruid, rgid, has_cap_ptrace, cap_permitted) = {
            let c = creds.try_read().ok_or(SyscallError::EAGAIN)?;
            (
                proc.user_ns.map_uid_from_ns(c.uid),
                proc.user_ns.map_gid_from_ns(c.gid),
                c.has_cap(crate::process::CAP_SYS_PTRACE),
                c.cap_permitted,
            )
        };
        (
            Arc::clone(&proc.thread_group),
            proc.user_ns.clone(),
            ruid,
            rgid,
            has_cap_ptrace,
            cap_permitted,
            proc.landlock_domain.clone(),
            proc.capability_table_authority(),
            creds,
        )
    };
    // P-5: Do not allow bare euid == 0 to bypass PTRACE_MODE_ATTACH_REALCREDS;
    // require root-ns CapRights::ADMIN or namespace-scoped CAP_SYS_PTRACE.
    let root_admin = caller_user_ns.is_root() && current_has_cap_rights(cap::CapRights::ADMIN);

    let target_arc = get_process(target_tgid).ok_or(SyscallError::ESRCH)?;

    struct TargetAuthSnapshot {
        uid: u32,
        euid: u32,
        suid: u32,
        gid: u32,
        egid: u32,
        sgid: u32,
        cap_permitted: u64,
        user_ns: Arc<crate::user_namespace::UserNamespace>,
        mm_ptr: usize,
        mm_exec_gen: u64,
        mm_dumpable: bool,
        mm_user_ns: Arc<crate::user_namespace::UserNamespace>,
    }

    let capture_target_auth = |t: &crate::process::Process| -> Result<
        (bool, lsm::ProcessCtx, TargetAuthSnapshot, bool),
        SyscallError,
    > {
        if t.generation != target_gen
            || t.pid != t.tgid
            || t.thread_group.live() == 0
            || t.state == crate::process::ProcessState::Terminated
        {
            return Err(SyscallError::ESRCH);
        }
        if t.exec_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if !LandlockDomain::is_same_or_ancestor(caller_domain.as_ref(), t.landlock_domain.as_ref())
        {
            return Err(SyscallError::EPERM);
        }
        let same_group = Arc::ptr_eq(&t.thread_group, &caller_group);
        let target_ctx = lsm_process_ctx_from(t)?;
        let (raw_uid, raw_euid, raw_suid, raw_gid, raw_egid, raw_sgid, raw_cap_permitted) = {
            let t_creds = t.shared_credentials();
            let tc = t_creds.try_read().ok_or(SyscallError::EAGAIN)?;
            (
                tc.uid,
                tc.euid,
                tc.suid,
                tc.gid,
                tc.egid,
                tc.sgid,
                tc.cap_permitted,
            )
        };
        // Lock order: Process -> MmState (canonical across process.rs).
        let (mm_dumpable, mm_user_ns, mm_exec_gen) = {
            let mm = t.mm.lock();
            (mm.dumpable, Arc::clone(&mm.user_ns), mm.mm_exec_gen)
        };
        let mm_ptr = Arc::as_ptr(&t.mm) as usize;
        let same_user_ns =
            Arc::ptr_eq(&caller_user_ns, &t.user_ns) && Arc::ptr_eq(&caller_user_ns, &mm_user_ns);
        let ns_ok = (Arc::ptr_eq(&caller_user_ns, &t.user_ns)
            || crate::signal::user_namespace_is_strict_ancestor(&caller_user_ns, &t.user_ns))
            && (Arc::ptr_eq(&caller_user_ns, &mm_user_ns)
                || crate::signal::user_namespace_is_strict_ancestor(&caller_user_ns, &mm_user_ns));
        let dac_ok = if same_group || root_admin {
            true
        } else {
            // Delegate to Linux `cap_ptrace_access_check` / `ptrace_dac_permits`:
            // requires `CAP_SYS_PTRACE` over `ns_ok`, OR (`mm_dumpable`, `same_user_ns`,
            // matching real/effective/saved UID/GIDs, and permitted capability superset).
            let tu = t.user_ns.map_uid_from_ns(raw_uid);
            let teu = t.user_ns.map_uid_from_ns(raw_euid);
            let tsu = t.user_ns.map_uid_from_ns(raw_suid);
            let tg = t.user_ns.map_gid_from_ns(raw_gid);
            let teg = t.user_ns.map_gid_from_ns(raw_egid);
            let tsg = t.user_ns.map_gid_from_ns(raw_sgid);
            super::ptrace::ptrace_dac_permits(
                caller_has_cap_ptrace,
                ns_ok,
                same_user_ns,
                mm_dumpable,
                caller_ruid,
                caller_rgid,
                caller_cap_permitted,
                tu,
                teu,
                tsu,
                tg,
                teg,
                tsg,
                raw_cap_permitted,
            )
            .0
        };
        let snap = TargetAuthSnapshot {
            uid: raw_uid,
            euid: raw_euid,
            suid: raw_suid,
            gid: raw_gid,
            egid: raw_egid,
            sgid: raw_sgid,
            cap_permitted: raw_cap_permitted,
            user_ns: Arc::clone(&t.user_ns),
            mm_ptr,
            mm_exec_gen,
            mm_dumpable,
            mm_user_ns,
        };
        Ok((same_group, target_ctx, snap, dac_ok))
    };

    // Phase 1: Snapshot target state + credentials for PTRACE_MODE_ATTACH_REALCREDS + LSM.
    let (same_group, target_ctx, snap1, dac_allowed) = {
        let t = target_arc.lock();
        capture_target_auth(&t)?
    };

    if !dac_allowed {
        return Err(SyscallError::EPERM);
    }

    // Mandatory LSM mediation (R191-3 / PTRACE_MODE_ATTACH): always outside PCB locks.
    let tracer_ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
    if !same_group {
        lsm::hook_ptrace(&tracer_ctx, &target_ctx, lsm::ptrace_op::ATTACH)
            .map_err(lsm_error_to_syscall)?;
    }

    // Phase 2: Re-verify credentials/mm/dumpable (P0-3 TOCTOU fix), enforce
    // CapFlags::NOXFER, and clone a detached FileDescriptor + CapEntry.
    let (detached, cap_entry_opt, delegate_cid) = {
        let t = target_arc.lock();
        let (same_group2, target_ctx2, snap2, dac_allowed2) = capture_target_auth(&t)?;
        if !dac_allowed2
            || same_group2 != same_group
            || snap2.uid != snap1.uid
            || snap2.euid != snap1.euid
            || snap2.suid != snap1.suid
            || snap2.gid != snap1.gid
            || snap2.egid != snap1.egid
            || snap2.sgid != snap1.sgid
            || snap2.cap_permitted != snap1.cap_permitted
            || snap2.mm_ptr != snap1.mm_ptr
            || snap2.mm_exec_gen != snap1.mm_exec_gen
            || snap2.mm_dumpable != snap1.mm_dumpable
            || !Arc::ptr_eq(&snap2.user_ns, &snap1.user_ns)
            || !Arc::ptr_eq(&snap2.mm_user_ns, &snap1.mm_user_ns)
            || target_ctx2.uid != target_ctx.uid
            || target_ctx2.euid != target_ctx.euid
            || target_ctx2.gid != target_ctx.gid
            || target_ctx2.egid != target_ctx.egid
        {
            return Err(SyscallError::EPERM);
        }
        let fd_obj = t.get_fd(targetfd).ok_or(SyscallError::EBADF)?;
        let (cap_entry_opt, delegate_cid) = match fd_obj.cap_id() {
            Some(cid) => {
                let entry = t.capability_lookup(cid).map_err(cap_error_to_syscall)?;
                // Honor CapFlags::NOXFER just like SCM_RIGHTS / CapTable::delegate.
                if entry.flags.contains(cap::CapFlags::NOXFER) {
                    return Err(SyscallError::EPERM);
                }
                (
                    Some(cap::CapEntry::with_flags(
                        entry.object.clone(),
                        entry.rights,
                        entry.flags,
                    )),
                    Some(cid),
                )
            }
            None => (None, None),
        };
        let detached = fd_obj
            .try_clone_detached_for_transfer()
            .map_err(|_| SyscallError::ENOMEM)?;
        (detached, cap_entry_opt, delegate_cid)
    };

    // Mandatory LSM capability delegation hook outside all PCB locks.
    if let Some(cid) = delegate_cid {
        if let Err(e) = lsm::hook_task_cap_modify(&tracer_ctx, cid, lsm::cap_op::DELEGATE) {
            drop(detached);
            return Err(lsm_error_to_syscall(e));
        }
    }

    // Phase 3: Preflight caller's O_CLOEXEC FD slot + optional capability reservation.
    let fd_res = match FdPublicationReservation::try_new(caller_process.clone(), true) {
        Ok(r) => r,
        Err(e) => {
            drop(detached);
            return Err(e);
        }
    };
    let cap_res = if cap_entry_opt.is_some() {
        let auth = credentials.begin_authorization();
        let proc = caller_process.lock();
        match prepare_cap_allocation_authorized(&proc, &cap_authority, auth) {
            Ok(c) => Some(c),
            Err(e) => {
                drop(proc);
                drop(fd_res);
                drop(detached);
                return Err(e);
            }
        }
    } else {
        None
    };

    // Infallible commit point.
    if let (Some(cap_entry), Some(cap_res)) = (cap_entry_opt, cap_res) {
        let new_cap_id = cap_res.cap_id();
        let grant = cap_res.install(cap_entry);
        detached.set_cap_id(new_cap_id);
        let _ = grant.audit();
    }
    let new_fd = match fd_res.install(detached) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared pidfd_getfd FD publication invariant failed"),
    };
    Ok(new_fd as usize)
}
