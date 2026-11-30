//! Syscall family module: `eventfd*`, `timerfd_*`, and `signalfd*` (N4.3).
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
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let timerfd_id = {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let Some(tfd_file) = fd_obj.as_any().downcast_ref::<TimerFdFile>() else {
            return Err(SyscallError::EINVAL);
        };
        let entry = proc
            .capability_lookup(tfd_file.cap_id_val())
            .map_err(cap_error_to_syscall)?;
        if !entry.rights.contains(required_rights) {
            return Err(SyscallError::EACCES);
        }
        match entry.object {
            cap::CapObject::TimerFd(id) if id == tfd_file.timerfd_id => id,
            _ => return Err(SyscallError::EBADF),
        }
    };
    event_fd::get_timerfd(timerfd_id).ok_or(SyscallError::EBADF)
}

// ============================================================================
// eventfd(284) & eventfd2(290)
// ============================================================================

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

    // RF180-37: preflight FileDescriptor, FD slot, and LSM-gated capability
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
    let desc = descriptor.finalize(EventFdFile::new(cap_id, efd.id));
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
    let desc = descriptor.finalize(TimerFdFile::new(cap_id, tfd.id));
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
    let desc = descriptor.finalize(SignalFdFile::new(cap_id, sfd.id));
    let new_fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared signalfd FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(new_fd as usize)
}
