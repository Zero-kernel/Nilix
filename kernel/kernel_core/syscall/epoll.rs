//! Syscall family module: `epoll*`.
//!
//! Implements Linux x86_64:
//! - `epoll_create(213)`
//! - `epoll_create1(291)`
//! - `epoll_ctl(233)`
//! - `epoll_wait(232)`
//! - `epoll_pwait(281)`
//!
//! Preserves Nilix's exact `RF180-37` FD/capability preflight publication,
//! capability + LSM enforcement, `TIF_RESTORE_SIGMASK` signal-mask semantics,
//! and strict usercopy-outside-locks discipline.

use super::*;
use crate::epoll::{
    self, EpollInstance, EpollTarget, ReadyEpollEvent, EPOLL_CLOEXEC, EPOLL_CTL_ADD, EPOLL_CTL_DEL,
    EPOLL_CTL_MOD, EPOLL_MAX_RETURN_EVENTS,
};
use crate::wait_key::WaitKey;
use alloc::sync::Arc;
use mm::HeapClass;

const EPOLL_EVENT_WIRE_SIZE: usize = core::mem::size_of::<EpollEvent>(); // 12

/// Resolve and capability-verify an `EpollInstance` from `epfd`, enforcing
/// `required_rights` (`WRITE` for `epoll_ctl`, `READ` for `epoll_wait`/`epoll_pwait`).
fn resolve_epoll_fd_with_proc(
    epfd: i32,
    required_rights: cap::CapRights,
    entry_proc: Option<&ProcessArc>,
) -> Result<Arc<EpollInstance>, SyscallError> {
    let lookup_locked = |proc: &crate::process::Process| {
        let fd_obj = proc.get_fd(epfd).ok_or(SyscallError::EBADF)?;
        let Some(ep_file) = fd_obj.as_any().downcast_ref::<EpollFile>() else {
            return Err(SyscallError::EINVAL);
        };
        let cap_id = ep_file.cap_id_val();
        let expected_id = ep_file.epoll_id;
        proc.capability_with_entry(cap_id, |entry| {
            if !entry.rights.contains(required_rights) {
                return Err(SyscallError::EACCES);
            }
            match entry.object {
                cap::CapObject::Epoll(id) if id == expected_id => Ok(()),
                _ => Err(SyscallError::EBADF),
            }
        })
        .map_err(cap_error_to_syscall)??;
        Ok((expected_id, ep_file.upgrade_cached()))
    };
    let (epoll_id, cached) = match entry_proc {
        Some(p) => {
            let proc = p.lock();
            lookup_locked(&proc)?
        }
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_current_process_locked(pid, |proc| lookup_locked(proc))
                .ok_or(SyscallError::ESRCH)??
        }
    };
    if let Some(ep) = cached {
        return Ok(ep);
    }
    epoll::get_epoll_instance(epoll_id).ok_or(SyscallError::EBADF)
}

fn resolve_epoll_fd(
    epfd: i32,
    required_rights: cap::CapRights,
) -> Result<Arc<EpollInstance>, SyscallError> {
    resolve_epoll_fd_with_proc(epfd, required_rights, None)
}

/// Temporary ownership pin acquired from the exact same FD-table snapshot as
/// `EpollTarget` during `EPOLL_CTL_ADD` so a racing final `close(target_fd)`
/// cannot run its destructor / watch detachment until `epoll_ctl_add()` has
/// finished installing the watch and released `EPOLL_GRAPH_LOCK`.
enum EpollTargetOwnerPin {
    File(crate::process::FileDescriptor),
    Perf(Arc<crate::syscall::uring_security::PerfEventFdOwner>),
    Evdev(crate::evdev::EvdevEndpoint),
    PidFd(crate::event_fd::PidFdOwnerPin),
}

type ClassifiedEpollTarget = (ProcessId, WaitKey, EpollTarget, Option<EpollTargetOwnerPin>);

/// Finish classification while the original FD is still locked. Both syscall
/// paths do this *after* validation, so no error can drop a pin under a files
/// or capability lock. Keep the specialized non-allocating pins where present.
/// A dynamic probe (e.g. a weak io_uring probe) need not own an open handle.
fn pin_epoll_target_for_add(
    fd: &crate::process::FileDescriptor,
    (owner, key, target, pin): ClassifiedEpollTarget,
    add: bool,
) -> Result<ClassifiedEpollTarget, SyscallError> {
    let pin = if add && pin.is_none() && !matches!(target, EpollTarget::Console { .. }) {
        Some(EpollTargetOwnerPin::File(
            fd.try_clone_box().map_err(|_| SyscallError::ENOMEM)?,
        ))
    } else {
        pin
    };
    Ok((owner, key, target, pin))
}

fn classify_epoll_target_from_files(
    owner_tgid: ProcessId,
    net_ns_id: cap::NamespaceId,
    files: &crate::process::FdState,
    cap_table: &cap::CapTable,
    target_fd: i32,
    pin_target_owner: bool,
) -> Result<ClassifiedEpollTarget, SyscallError> {
    let fd_obj = files.get_fd_direct(target_fd).ok_or(SyscallError::EBADF)?;
    // Linux `fs/eventpoll.c`: `O_PATH` descriptors are rejected with `EBADF`, not `EPERM`.
    const O_PATH_FLAG: u32 = 0o10000000;
    if fd_obj
        .status_flags()
        .is_ok_and(|flags| (flags & O_PATH_FLAG) != 0)
    {
        return Err(SyscallError::EBADF);
    }

    if let Some(console) = fd_obj
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
        .copied()
    {
        let key = if console.readable {
            WaitKey::ConsoleStdin
        } else {
            WaitKey::ConsoleOut
        };
        return Ok((
            owner_tgid,
            key,
            EpollTarget::Console {
                readable: console.readable,
                writable: !console.readable,
            },
            None,
        ));
    }

    let classified = match fd_obj.poll_arm() {
        crate::poll::PollArm::AlwaysReady => Err(SyscallError::EPERM),
        crate::poll::PollArm::Console { readable, writable } => {
            let key = if readable {
                WaitKey::ConsoleStdin
            } else {
                WaitKey::ConsoleOut
            };
            Ok((
                owner_tgid,
                key,
                EpollTarget::Console { readable, writable },
                None,
            ))
        }
        crate::poll::PollArm::Dyn {
            probe,
            write_end,
            wait_key,
        } => {
            let key = wait_key.ok_or(SyscallError::EPERM)?;
            // Extract `PerfEventFdOwner` from the exact same `fd_obj` snapshot
            // and only on the `Ok` path so a shared-files sibling cannot swap
            // FDs between pin and probe, and no error path can drop the owner
            // while holding the files-table or PCB lock.
            let target_owner_pin = if pin_target_owner {
                fd_obj
                    .as_any()
                    .downcast_ref::<crate::syscall::uring_security::PerfEventFile>()
                    .map(|pf| EpollTargetOwnerPin::Perf(Arc::clone(&pf.owner)))
            } else {
                None
            };
            Ok((
                owner_tgid,
                key,
                EpollTarget::Dyn { probe, write_end },
                target_owner_pin,
            ))
        }
        crate::poll::PollArm::Socket { cap_id, socket_id } => cap_table
            .with_entry(cap_id, |entry| match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok((
                    owner_tgid,
                    WaitKey::InetSocket(socket_id),
                    EpollTarget::InetSocket {
                        socket_id,
                        caller_ns_id: net_ns_id,
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::UnixSocket { cap_id, unix_id } => cap_table
            .with_entry(cap_id, |entry| match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok((
                    owner_tgid,
                    WaitKey::UnixSocket(unix_id),
                    EpollTarget::UnixSocket {
                        unix_id,
                        caller_ns_id: net_ns_id,
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::NetlinkSocket { cap_id, netlink_id } => cap_table
            .with_entry(cap_id, |entry| match &entry.object {
                cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => Ok((
                    owner_tgid,
                    WaitKey::NetlinkSocket(netlink_id),
                    EpollTarget::NetlinkSocket { netlink_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::PacketSocket { cap_id, packet_id } => cap_table
            .with_entry(cap_id, |entry| match &entry.object {
                cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => Ok((
                    owner_tgid,
                    WaitKey::PacketSocket(packet_id),
                    EpollTarget::PacketSocket {
                        packet_id,
                        caller_ns_id: net_ns_id,
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::TunTap {
            dev_id,
            ns_id,
            ifindex,
        } => {
            if dev_id == 0 || ifindex == 0 {
                return Err(SyscallError::EINVAL);
            }
            Ok((
                owner_tgid,
                WaitKey::TunTap(dev_id),
                EpollTarget::TunTap {
                    dev_id,
                    ns_id,
                    ifindex,
                },
                None,
            ))
        }
        crate::poll::PollArm::Pty(ep) => {
            Ok((owner_tgid, ep.wait_key(), EpollTarget::Pty(ep), None))
        }
        crate::poll::PollArm::PosixMq {
            probe,
            mq_id,
            open_id,
        } => Ok((
            owner_tgid,
            WaitKey::PosixMq(mq_id),
            EpollTarget::PosixMq { probe, open_id },
            None,
        )),
        crate::poll::PollArm::FuseDev { conn_id } => Ok((
            owner_tgid,
            WaitKey::FuseDev(conn_id),
            EpollTarget::FuseDev { conn_id },
            None,
        )),
        crate::poll::PollArm::Evdev { client_id } => {
            let target_owner_pin = if pin_target_owner {
                let ep =
                    crate::evdev::try_pin_evdev_client(client_id).ok_or(SyscallError::EBADF)?;
                Some(EpollTargetOwnerPin::Evdev(ep))
            } else {
                None
            };
            Ok((
                owner_tgid,
                WaitKey::Evdev(0),
                EpollTarget::Evdev { client_id },
                target_owner_pin,
            ))
        }
        crate::poll::PollArm::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        } => Ok((
            owner_tgid,
            WaitKey::CgroupPsi(trigger_id),
            EpollTarget::CgroupPsi {
                cgroup_id,
                resource,
                trigger_id,
            },
            None,
        )),
        crate::poll::PollArm::Epoll { cap_id, epoll_id } => cap_table
            .with_entry(cap_id, |entry| match entry.object {
                cap::CapObject::Epoll(id) if id == epoll_id => Ok((
                    owner_tgid,
                    WaitKey::Epoll(epoll_id),
                    EpollTarget::Epoll { epoll_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::EventFd { cap_id, eventfd_id } => cap_table
            .with_entry(cap_id, |entry| match entry.object {
                cap::CapObject::EventFd(id) if id == eventfd_id => Ok((
                    owner_tgid,
                    WaitKey::EventFd(eventfd_id),
                    EpollTarget::EventFd { eventfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::TimerFd { cap_id, timerfd_id } => cap_table
            .with_entry(cap_id, |entry| match entry.object {
                cap::CapObject::TimerFd(id) if id == timerfd_id => Ok((
                    owner_tgid,
                    WaitKey::TimerFd(timerfd_id),
                    EpollTarget::TimerFd { timerfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::SignalFd {
            cap_id,
            signalfd_id,
        } => cap_table
            .with_entry(cap_id, |entry| match entry.object {
                cap::CapObject::SignalFd(id) if id == signalfd_id => Ok((
                    owner_tgid,
                    WaitKey::SignalFd(signalfd_id),
                    EpollTarget::SignalFd { signalfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
        crate::poll::PollArm::PidFd {
            cap_id,
            pidfd_id,
            target_tgid,
        } => cap_table
            .with_entry(cap_id, |entry| match entry.object {
                cap::CapObject::PidFd(id) if id == pidfd_id => {
                    let target_owner_pin = if pin_target_owner {
                        let pin =
                            crate::event_fd::try_pin_pidfd(pidfd_id).ok_or(SyscallError::EBADF)?;
                        Some(EpollTargetOwnerPin::PidFd(pin))
                    } else {
                        None
                    };
                    Ok((
                        owner_tgid,
                        WaitKey::PidFd(target_tgid as u64),
                        EpollTarget::PidFd { pidfd_id },
                        target_owner_pin,
                    ))
                }
                _ => Err(SyscallError::EBADF),
            })
            .map_err(cap_error_to_syscall)?,
    }?;
    pin_epoll_target_for_add(fd_obj, classified, pin_target_owner)
}

/// Zero-PCB-lock Tier-1 fast path for `epoll_ctl(2)` resolving BOTH `epfd` and
/// `target_fd` under a single `FilesTable -> CapTable` lock acquisition.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_epoll_ctl_fast_on_cpu(
    epfd: i32,
    op: i32,
    target_fd: i32,
    event_ptr: *const u8,
    tgid: ProcessId,
    net_ns_id: u64,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    let user_event = match op {
        EPOLL_CTL_ADD | EPOLL_CTL_MOD => match read_epoll_event_from_user(event_ptr) {
            Ok(ev) => Some(ev),
            Err(_) => return None,
        },
        EPOLL_CTL_DEL => None,
        _ => return None,
    };
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let ep_fd_obj = files.get_fd_direct(epfd).ok_or(SyscallError::EBADF)?;
            let Some(ep_file) = ep_fd_obj.as_any().downcast_ref::<EpollFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let cap_id = ep_file.cap_id_val();
            let expected_id = ep_file.epoll_id;
            cap_table
                .with_entry(cap_id, |entry| {
                    if !entry.rights.contains(cap::CapRights::WRITE) {
                        return Err(SyscallError::EACCES);
                    }
                    match entry.object {
                        cap::CapObject::Epoll(id) if id == expected_id => Ok(()),
                        _ => Err(SyscallError::EBADF),
                    }
                })
                .map_err(cap_error_to_syscall)??;
            let cached_ep = ep_file.upgrade_cached();
            if epfd == target_fd {
                return Err(SyscallError::EINVAL);
            }
            if op != EPOLL_CTL_ADD {
                if let Some(target_fd_obj) = files.get_fd_direct(target_fd) {
                    if let Some((wk, write_end)) = target_fd_obj.try_poll_wait_key_fast() {
                        return Ok((expected_id, cached_ep, Some((wk, write_end)), None, None));
                    }
                }
            }
            let (owner_tgid, wait_key, target, target_owner_pin) =
                classify_epoll_target_from_files(
                    tgid,
                    cap::NamespaceId(net_ns_id),
                    files,
                    cap_table,
                    target_fd,
                    op == EPOLL_CTL_ADD,
                )?;
            Ok((
                expected_id,
                cached_ep,
                None,
                Some((owner_tgid, wait_key, target)),
                target_owner_pin,
            ))
        })
    };
    let (epoll_id, cached_ep, fast_key, full_target, target_owner_pin) = match resolved {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let ep = match cached_ep {
        Some(ep) => ep,
        None => match epoll::get_epoll_instance(epoll_id) {
            Some(ep) => ep,
            None => return Some(Err(SyscallError::EBADF)),
        },
    };
    let res = match op {
        EPOLL_CTL_ADD => {
            let (owner_tgid, wait_key, target) = full_target.expect("ADD full target");
            let (events, data) = user_event.expect("ADD parsed event");
            let r =
                epoll::epoll_ctl_add(&ep, target_fd, wait_key, owner_tgid, target, events, data)
                    .map(|()| 0);
            drop(target_owner_pin);
            r
        }
        EPOLL_CTL_MOD => {
            let (events, data) = user_event.expect("MOD parsed event");
            let (wait_key, write_end, instance_id) = match fast_key {
                Some((wk, we)) => (wk, we, None),
                None => {
                    let (_owner_tgid, wk, target) = full_target.expect("MOD full target");
                    let we = target.is_write_end();
                    let iid = target.watch_instance_id();
                    drop(target);
                    (wk, we, iid)
                }
            };
            epoll::epoll_ctl_mod_for_target(
                &ep,
                target_fd,
                wait_key,
                write_end,
                instance_id,
                events,
                data,
            )
            .map(|()| 0)
        }
        EPOLL_CTL_DEL => {
            let (wait_key, write_end, instance_id) = match fast_key {
                Some((wk, we)) => (wk, we, None),
                None => {
                    let (_owner_tgid, wk, target) = full_target.expect("DEL full target");
                    let we = target.is_write_end();
                    let iid = target.watch_instance_id();
                    drop(target);
                    (wk, we, iid)
                }
            };
            epoll::epoll_ctl_del_for_target(&ep, target_fd, wait_key, write_end, instance_id)
                .map(|()| 0)
        }
        _ => Err(SyscallError::EINVAL),
    };
    Some(res)
}

fn classify_epoll_target_locked(
    proc: &crate::process::Process,
    target_fd: i32,
    pin_target_owner: bool,
) -> Result<ClassifiedEpollTarget, SyscallError> {
    let owner_tgid = proc.tgid;
    let fd_obj = proc.get_fd(target_fd).ok_or(SyscallError::EBADF)?;
    // Linux `fs/eventpoll.c`: `O_PATH` descriptors are rejected with `EBADF`, not `EPERM`.
    const O_PATH_FLAG: u32 = 0o10000000;
    if fd_obj
        .status_flags()
        .is_ok_and(|flags| (flags & O_PATH_FLAG) != 0)
    {
        return Err(SyscallError::EBADF);
    }

    if let Some(console) = fd_obj
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
        .copied()
    {
        let key = if console.readable {
            WaitKey::ConsoleStdin
        } else {
            WaitKey::ConsoleOut
        };
        return Ok((
            owner_tgid,
            key,
            EpollTarget::Console {
                readable: console.readable,
                writable: !console.readable,
            },
            None,
        ));
    }

    let classified = match fd_obj.poll_arm() {
        crate::poll::PollArm::AlwaysReady => Err(SyscallError::EPERM),
        crate::poll::PollArm::Console { readable, writable } => {
            let key = if readable {
                WaitKey::ConsoleStdin
            } else {
                WaitKey::ConsoleOut
            };
            Ok((
                owner_tgid,
                key,
                EpollTarget::Console { readable, writable },
                None,
            ))
        }
        crate::poll::PollArm::Dyn {
            probe,
            write_end,
            wait_key,
        } => {
            let key = wait_key.ok_or(SyscallError::EPERM)?;
            // Extract `PerfEventFdOwner` from the exact same `FdRef` snapshot
            // and only on the `Ok` path so a shared-files sibling cannot swap
            // FDs between pin and probe, and no error path can drop the owner
            // while holding the PCB lock.
            let target_owner_pin = if pin_target_owner {
                fd_obj
                    .as_any()
                    .downcast_ref::<crate::syscall::uring_security::PerfEventFile>()
                    .map(|pf| EpollTargetOwnerPin::Perf(Arc::clone(&pf.owner)))
            } else {
                None
            };
            Ok((
                owner_tgid,
                key,
                EpollTarget::Dyn { probe, write_end },
                target_owner_pin,
            ))
        }
        crate::poll::PollArm::Socket { cap_id, socket_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok((
                    owner_tgid,
                    WaitKey::InetSocket(socket_id),
                    EpollTarget::InetSocket {
                        socket_id,
                        caller_ns_id: proc.net_ns.id(),
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::UnixSocket { cap_id, unix_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok((
                    owner_tgid,
                    WaitKey::UnixSocket(unix_id),
                    EpollTarget::UnixSocket {
                        unix_id,
                        caller_ns_id: proc.net_ns.id(),
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::NetlinkSocket { cap_id, netlink_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => Ok((
                    owner_tgid,
                    WaitKey::NetlinkSocket(netlink_id),
                    EpollTarget::NetlinkSocket { netlink_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::PacketSocket { cap_id, packet_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => Ok((
                    owner_tgid,
                    WaitKey::PacketSocket(packet_id),
                    EpollTarget::PacketSocket {
                        packet_id,
                        caller_ns_id: proc.net_ns.id(),
                    },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::TunTap {
            dev_id,
            ns_id,
            ifindex,
        } => {
            if dev_id == 0 || ifindex == 0 {
                return Err(SyscallError::EINVAL);
            }
            Ok((
                owner_tgid,
                WaitKey::TunTap(dev_id),
                EpollTarget::TunTap {
                    dev_id,
                    ns_id,
                    ifindex,
                },
                None,
            ))
        }
        crate::poll::PollArm::Pty(ep) => {
            Ok((owner_tgid, ep.wait_key(), EpollTarget::Pty(ep), None))
        }
        crate::poll::PollArm::PosixMq {
            probe,
            mq_id,
            open_id,
        } => Ok((
            owner_tgid,
            WaitKey::PosixMq(mq_id),
            EpollTarget::PosixMq { probe, open_id },
            None,
        )),
        crate::poll::PollArm::FuseDev { conn_id } => Ok((
            owner_tgid,
            WaitKey::FuseDev(conn_id),
            EpollTarget::FuseDev { conn_id },
            None,
        )),
        crate::poll::PollArm::Evdev { client_id } => {
            let target_owner_pin = if pin_target_owner {
                let ep =
                    crate::evdev::try_pin_evdev_client(client_id).ok_or(SyscallError::EBADF)?;
                Some(EpollTargetOwnerPin::Evdev(ep))
            } else {
                None
            };
            Ok((
                owner_tgid,
                WaitKey::Evdev(0),
                EpollTarget::Evdev { client_id },
                target_owner_pin,
            ))
        }
        crate::poll::PollArm::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        } => Ok((
            owner_tgid,
            WaitKey::CgroupPsi(trigger_id),
            EpollTarget::CgroupPsi {
                cgroup_id,
                resource,
                trigger_id,
            },
            None,
        )),
        crate::poll::PollArm::Epoll { cap_id, epoll_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match entry.object {
                cap::CapObject::Epoll(id) if id == epoll_id => Ok((
                    owner_tgid,
                    WaitKey::Epoll(epoll_id),
                    EpollTarget::Epoll { epoll_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::EventFd { cap_id, eventfd_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match entry.object {
                cap::CapObject::EventFd(id) if id == eventfd_id => Ok((
                    owner_tgid,
                    WaitKey::EventFd(eventfd_id),
                    EpollTarget::EventFd { eventfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::TimerFd { cap_id, timerfd_id } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match entry.object {
                cap::CapObject::TimerFd(id) if id == timerfd_id => Ok((
                    owner_tgid,
                    WaitKey::TimerFd(timerfd_id),
                    EpollTarget::TimerFd { timerfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::SignalFd {
            cap_id,
            signalfd_id,
        } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match entry.object {
                cap::CapObject::SignalFd(id) if id == signalfd_id => Ok((
                    owner_tgid,
                    WaitKey::SignalFd(signalfd_id),
                    EpollTarget::SignalFd { signalfd_id },
                    None,
                )),
                _ => Err(SyscallError::EBADF),
            }
        }
        crate::poll::PollArm::PidFd {
            cap_id,
            pidfd_id,
            target_tgid,
        } => {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match entry.object {
                cap::CapObject::PidFd(id) if id == pidfd_id => {
                    let target_owner_pin = if pin_target_owner {
                        let pin =
                            crate::event_fd::try_pin_pidfd(pidfd_id).ok_or(SyscallError::EBADF)?;
                        Some(EpollTargetOwnerPin::PidFd(pin))
                    } else {
                        None
                    };
                    Ok((
                        owner_tgid,
                        WaitKey::PidFd(target_tgid as u64),
                        EpollTarget::PidFd { pidfd_id },
                        target_owner_pin,
                    ))
                }
                _ => Err(SyscallError::EBADF),
            }
        }
    }?;
    pin_epoll_target_for_add(&fd_obj, classified, pin_target_owner)
}

/// Read one 12-byte packed `struct epoll_event` from userspace without
/// unaligned struct references (`lint-repr-c-copy` clean).
fn read_epoll_event_from_user(ptr: *const u8) -> Result<(u32, u64), SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(ptr, EPOLL_EVENT_WIRE_SIZE)?;
    let mut raw = [0u8; EPOLL_EVENT_WIRE_SIZE];
    copy_from_user(&mut raw, ptr)?;
    let events = u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let data = u64::from_ne_bytes([
        raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10], raw[11],
    ]);
    Ok((events, data))
}

/// Write `ready` events into userspace `struct epoll_event[ready.len()]`
/// (12 bytes per packed entry, zero unaligned struct references).
///
/// Uses a zero-allocation stack staging buffer for up to 32 events (384 B),
/// avoiding a heap admission + allocation + free on every `epoll_wait`.
fn write_epoll_events_to_user(
    user_events: *mut u8,
    ready: &[ReadyEpollEvent],
) -> Result<(), SyscallError> {
    if ready.is_empty() {
        return Ok(());
    }
    if ready.len() == 1 {
        let ev = ready[0];
        let mut wire = [0u8; EPOLL_EVENT_WIRE_SIZE];
        wire[0..4].copy_from_slice(&ev.events.to_ne_bytes());
        wire[4..12].copy_from_slice(&ev.data.to_ne_bytes());
        return copy_to_user(user_events, &wire);
    }
    const STACK_WIRE_EVENTS: usize = 32;
    let total_bytes = ready
        .len()
        .checked_mul(EPOLL_EVENT_WIRE_SIZE)
        .ok_or(SyscallError::EINVAL)?;
    if ready.len() <= STACK_WIRE_EVENTS {
        let mut wire = [0u8; STACK_WIRE_EVENTS * EPOLL_EVENT_WIRE_SIZE];
        for (i, ev) in ready.iter().enumerate() {
            let off = i * EPOLL_EVENT_WIRE_SIZE;
            wire[off..off + 4].copy_from_slice(&ev.events.to_ne_bytes());
            wire[off + 4..off + 12].copy_from_slice(&ev.data.to_ne_bytes());
        }
        return copy_to_user(user_events, &wire[..total_bytes]);
    }
    validate_user_ptr_mut(user_events, total_bytes)?;
    let mut wire = try_admitted_zeroed_buffer(HeapClass::BlockingIo, total_bytes)?;
    for (i, ev) in ready.iter().enumerate() {
        let off = i * EPOLL_EVENT_WIRE_SIZE;
        wire[off..off + 4].copy_from_slice(&ev.events.to_ne_bytes());
        wire[off + 4..off + 12].copy_from_slice(&ev.data.to_ne_bytes());
    }
    copy_to_user(user_events, wire.as_slice())
}

// ============================================================================
// Syscall Handlers
// ============================================================================

/// Linux `epoll_create(2)` (syscall 213).
/// Fast-leaf `epoll_create1(flags)` (213 / 291) using single-lock
/// `(files_ptr, cap_ptr)` publication.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_epoll_create1_fast_on_cpu(
    pid: ProcessId,
    flags: u32,
    files_ptr: usize,
    cap_ptr: usize,
    rlim_nofile_cur: u32,
    audit_host_euid_egid: u64,
    audit_user_ns_id: u64,
    cgroup_id: u64,
) -> Option<SyscallResult> {
    if (flags & !EPOLL_CLOEXEC) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if files_ptr == 0 || cap_ptr == 0 || cgroup_id != 0 {
        return None;
    }
    let cloexec = (flags & EPOLL_CLOEXEC) != 0;
    let descriptor = match crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject) {
        Ok(d) => d,
        Err(_) => return Some(Err(SyscallError::ENOMEM)),
    };
    let ep = match epoll::create_epoll_instance() {
        Ok(e) => e,
        Err(err) => return Some(Err(err)),
    };
    let ep_id = ep.id;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::Epoll(ep_id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    match super::event_fd::install_cap_fd_fast_on_cpu(
        pid,
        files_ptr,
        cap_ptr,
        rlim_nofile_cur,
        audit_host_euid_egid,
        audit_user_ns_id,
        cloexec,
        cap_entry,
        |cap_id| descriptor.finalize(EpollFile::new_with_cached(cap_id, ep_id, Some(ep))),
    ) {
        Ok(fd) => Some(Ok(fd)),
        Err(err) => {
            epoll::close_epoll_instance(ep_id);
            Some(Err(err))
        }
    }
}

pub(super) fn sys_epoll_create(size: i32) -> SyscallResult {
    if size <= 0 {
        return Err(SyscallError::EINVAL);
    }
    sys_epoll_create1(0)
}

/// Linux `epoll_create1(2)` (syscall 291).
pub(super) fn sys_epoll_create1(flags: u32) -> SyscallResult {
    if (flags & !EPOLL_CLOEXEC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let cloexec = (flags & EPOLL_CLOEXEC) != 0;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };

    // Preflight FileDescriptor, FD slot, and LSM-gated capability
    // BEFORE allocating the kernel EpollInstance.
    let descriptor = crate::process::FileDescriptor::try_prepare(HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, &cap_authority, authorization)?
    };

    let ep = epoll::create_epoll_instance()?;

    let cap_id = capability.cap_id();
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::Epoll(ep.id),
        cap::CapRights::READ | cap::CapRights::WRITE,
        cap::CapFlags::empty(),
    );
    let grant = capability.install(cap_entry);
    let desc = descriptor.finalize(EpollFile::new_with_cached(
        cap_id,
        ep.id,
        Some(Arc::clone(&ep)),
    ));
    let fd = match fd_reservation.install(desc) {
        Ok(fd) => fd,
        Err(_) => panic!("RF180-37: prepared epoll FD publication invariant failed"),
    };
    let audited = grant.audit();
    debug_assert_eq!(cap_id, audited);
    Ok(fd as usize)
}

/// Linux `epoll_ctl(2)` (syscall 233).
///
/// Perf Phase 6: Resolves `epfd` and classifies `target_fd` under ONE `Process`
/// lock (zero `Arc<Process>` clone, zero double `PROCESS_TABLE` lookup).
pub(super) fn sys_epoll_ctl(
    epfd: i32,
    op: i32,
    target_fd: i32,
    event_ptr: *const u8,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let event_res = match op {
        EPOLL_CTL_ADD | EPOLL_CTL_MOD => read_epoll_event_from_user(event_ptr).map(Some),
        EPOLL_CTL_DEL => Ok(None),
        _ => Err(SyscallError::EINVAL),
    };
    sys_epoll_ctl_inner(epfd, op, target_fd, event_res, entry_proc)
}

/// Process-scoped `epoll_ctl` for deferred non-SQPOLL `io_uring` link chains.
pub(super) fn sys_epoll_ctl_for_process(
    proc: &ProcessArc,
    epfd: i32,
    op: i32,
    target_fd: i32,
    event_res: Result<Option<(u32, u64)>, SyscallError>,
) -> SyscallResult {
    sys_epoll_ctl_inner(epfd, op, target_fd, event_res, Some(proc))
}

fn sys_epoll_ctl_inner(
    epfd: i32,
    op: i32,
    target_fd: i32,
    event_res: Result<Option<(u32, u64)>, SyscallError>,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let user_event = match op {
        EPOLL_CTL_ADD | EPOLL_CTL_MOD => match event_res {
            Ok(Some(ev)) => Some(ev),
            Ok(None) => return Err(SyscallError::EFAULT),
            Err(err) => {
                // Preserve Linux error precedence: invalid `epfd` or `epfd == target_fd`
                // takes priority over `event_ptr` `EFAULT`.
                let _ = resolve_epoll_fd_with_proc(epfd, cap::CapRights::WRITE, entry_proc)?;
                if epfd == target_fd {
                    return Err(SyscallError::EINVAL);
                }
                return Err(err);
            }
        },
        EPOLL_CTL_DEL => None,
        _ => {
            // Preserve Linux error precedence: invalid `epfd` returns EBADF/EINVAL
            // before rejecting unknown `op` with EINVAL.
            let _ = resolve_epoll_fd_with_proc(epfd, cap::CapRights::WRITE, entry_proc)?;
            return Err(SyscallError::EINVAL);
        }
    };

    let resolve_both_locked = |proc: &crate::process::Process| {
        // Drop the `FdRef` guard on `proc.files` before `classify_epoll_target_locked`
        // calls `proc.get_fd(target_fd)` to avoid re-locking `proc.files`.
        let (expected_id, cached_ep) = {
            let ep_fd_obj = proc.get_fd(epfd).ok_or(SyscallError::EBADF)?;
            let Some(ep_file) = ep_fd_obj.as_any().downcast_ref::<EpollFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let cap_id = ep_file.cap_id_val();
            let expected_id = ep_file.epoll_id;
            proc.capability_with_entry(cap_id, |entry| {
                if !entry.rights.contains(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                match entry.object {
                    cap::CapObject::Epoll(id) if id == expected_id => Ok(()),
                    _ => Err(SyscallError::EBADF),
                }
            })
            .map_err(cap_error_to_syscall)??;
            (expected_id, ep_file.upgrade_cached())
        };
        if epfd == target_fd {
            return Err(SyscallError::EINVAL);
        }
        let (owner_tgid, wait_key, target, target_owner_pin) =
            classify_epoll_target_locked(proc, target_fd, op == EPOLL_CTL_ADD)?;
        Ok((
            expected_id,
            cached_ep,
            (owner_tgid, wait_key, target),
            target_owner_pin,
        ))
    };

    let (epoll_id, cached_ep, (owner_tgid, wait_key, target), target_owner_pin) = match entry_proc {
        Some(p) => {
            let proc = p.lock();
            resolve_both_locked(&proc)?
        }
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_current_process_locked(pid, |proc| resolve_both_locked(proc))
                .ok_or(SyscallError::ESRCH)??
        }
    };
    let ep = match cached_ep {
        Some(ep) => ep,
        None => epoll::get_epoll_instance(epoll_id).ok_or(SyscallError::EBADF)?,
    };

    match op {
        EPOLL_CTL_ADD => {
            let (events, data) = user_event.expect("ADD parsed event");
            let r =
                epoll::epoll_ctl_add(&ep, target_fd, wait_key, owner_tgid, target, events, data);
            drop(target_owner_pin);
            r?;
            Ok(0)
        }
        EPOLL_CTL_MOD => {
            let (events, data) = user_event.expect("MOD parsed event");
            let write_end = target.is_write_end();
            let instance_id = target.watch_instance_id();
            drop(target);
            epoll::epoll_ctl_mod_for_target(
                &ep,
                target_fd,
                wait_key,
                write_end,
                instance_id,
                events,
                data,
            )?;
            Ok(0)
        }
        EPOLL_CTL_DEL => {
            let write_end = target.is_write_end();
            let instance_id = target.watch_instance_id();
            drop(target);
            epoll::epoll_ctl_del_for_target(&ep, target_fd, wait_key, write_end, instance_id)?;
            Ok(0)
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Shared event-driven wait core for `epoll_wait` and `epoll_pwait`.
fn epoll_wait_core(
    pid: ProcessId,
    ep: &Arc<EpollInstance>,
    events_ptr: *mut u8,
    maxevents: i32,
    timeout_ns: Option<u64>,
) -> SyscallResult {
    if maxevents <= 0 {
        return Err(SyscallError::EINVAL);
    }
    if events_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let cap = (maxevents as usize).min(EPOLL_MAX_RETURN_EVENTS);
    let total_bytes = cap
        .checked_mul(EPOLL_EVENT_WIRE_SIZE)
        .ok_or(SyscallError::EINVAL)?;
    validate_user_ptr_mut(events_ptr, total_bytes)?;

    // Consume any preserved `PTRACE_INTERRUPT` restart deadline once on entry
    // before either immediate-ready fast path can return so ready events
    // arriving during the stop never leave a stale deadline for a later wait.
    let saved_restart_deadline = super::ptrace::take_ptrace_restart_deadline(pid, 232);

    // Immediate single-event fast path: avoid zero-initializing a 32-slot
    // stack array (512 B), skip `ACTIVE_EPOLL_WAITERS` RMW, and skip `get_ticks()`
    // when an event is ready now.
    if cap == 1 {
        let mut one = [ReadyEpollEvent::default(); 1];
        let count = ep.collect_ready_events_with_commit(1, &mut one, |ready| {
            write_epoll_events_to_user(events_ptr, ready)
        })?;
        if count > 0 {
            return Ok(count);
        }

        // Nothing ready immediately: arm Dekker waiter count BEFORE `begin_scan()`
        // and re-scan so concurrent `notify_wait_key` cannot skip our wake.
        let waiter_guard = crate::wait_key::enter_epoll_wait();
        let mut deadline_ns: Option<Option<u64>> = None;
        loop {
            let scan_seq = ep.begin_scan_armed(&waiter_guard);
            let count = ep.collect_ready_events_with_commit(1, &mut one, |ready| {
                write_epoll_events_to_user(events_ptr, ready)
            })?;
            if count > 0 {
                return Ok(count);
            }

            let dl = *deadline_ns.get_or_insert_with(|| {
                timeout_ns.map(|ns| {
                    if ns == 0 {
                        0
                    } else {
                        let fresh = crate::time::monotonic_ns().saturating_add(ns);
                        saved_restart_deadline.map_or(fresh, |saved| saved.min(fresh))
                    }
                })
            });

            // EINTR gate BEFORE timeout expiry (Linux order).
            if wait_should_abort(pid) {
                return Err(SyscallError::EINTR);
            }
            match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                super::ptrace::WaitPtraceAction::None => {}
                super::ptrace::WaitPtraceAction::ContinueWait => continue,
                super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                    if let Some(d) = dl.filter(|&v| v > 0) {
                        super::ptrace::save_ptrace_restart_deadline(pid, 232, d);
                    }
                    return Err(SyscallError::EINTR);
                }
            }
            if crate::signal::has_deliverable_signal(pid) {
                return Err(SyscallError::EINTR);
            }

            let wait_ns: Option<u64> = match dl {
                Some(0) => return Ok(0),
                Some(dl) => {
                    let now = crate::time::monotonic_ns();
                    if now >= dl {
                        return Ok(0);
                    }
                    Some(dl - now)
                }
                None => None,
            };

            crate::reschedule_if_needed();

            match ep.wait_for_events(scan_seq, wait_ns) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => {
                    let final_count =
                        ep.collect_ready_events_with_commit(1, &mut one, |ready| {
                            write_epoll_events_to_user(events_ptr, ready)
                        })?;
                    if final_count > 0 {
                        return Ok(final_count);
                    }
                    if let Some(d) = dl {
                        if d > 0 && crate::time::monotonic_ns() < d {
                            continue;
                        }
                    }
                    return Ok(0);
                }
                net::WaitOutcome::Interrupted => {
                    let act = super::ptrace::maybe_handle_ptrace_stop_in_wait(pid);
                    if matches!(act, super::ptrace::WaitPtraceAction::ContinueWait)
                        && !wait_should_abort(pid)
                        && !crate::signal::has_deliverable_signal(pid)
                    {
                        continue;
                    }
                    if matches!(act, super::ptrace::WaitPtraceAction::AbortToSyscallExit) {
                        if let Some(d) = dl.filter(|&v| v > 0) {
                            super::ptrace::save_ptrace_restart_deadline(pid, 232, d);
                        }
                    }
                    return Err(SyscallError::EINTR);
                }
                net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }

    const EPOLL_STACK_READY_CAP: usize = 32;
    let mut stack_ready = [ReadyEpollEvent::default(); EPOLL_STACK_READY_CAP];
    let mut heap_ready = if cap > EPOLL_STACK_READY_CAP {
        let mut v = try_admitted_vec::<ReadyEpollEvent>(HeapClass::BlockingIo, cap)?;
        v.resize(cap, ReadyEpollEvent::default());
        Some(v)
    } else {
        None
    };
    let ready_slice: &mut [ReadyEpollEvent] = match heap_ready.as_mut() {
        Some(v) => v.as_mut_slice(),
        None => &mut stack_ready[..cap],
    };

    let count = ep.collect_ready_events_with_commit(cap, ready_slice, |ready| {
        write_epoll_events_to_user(events_ptr, ready)
    })?;
    if count > 0 {
        return Ok(count);
    }

    let waiter_guard = crate::wait_key::enter_epoll_wait();
    let mut deadline_ns: Option<Option<u64>> = None;

    loop {
        // Snapshot monotonic notify_seq BEFORE scanning (read-only, so sibling
        // epoll_wait threads never clobber each other's notifications).
        let scan_seq = ep.begin_scan_armed(&waiter_guard);
        let count = ep.collect_ready_events_with_commit(cap, ready_slice, |ready| {
            write_epoll_events_to_user(events_ptr, ready)
        })?;
        if count > 0 {
            return Ok(count);
        }

        let dl = *deadline_ns.get_or_insert_with(|| {
            timeout_ns.map(|ns| {
                if ns == 0 {
                    0
                } else {
                    let fresh = crate::time::monotonic_ns().saturating_add(ns);
                    saved_restart_deadline.map_or(fresh, |saved| saved.min(fresh))
                }
            })
        });

        // EINTR gate BEFORE timeout expiry (Linux order).
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
            super::ptrace::WaitPtraceAction::None => {}
            super::ptrace::WaitPtraceAction::ContinueWait => continue,
            super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                if let Some(d) = dl.filter(|&v| v > 0) {
                    super::ptrace::save_ptrace_restart_deadline(pid, 232, d);
                }
                return Err(SyscallError::EINTR);
            }
        }
        if crate::signal::has_deliverable_signal(pid) {
            return Err(SyscallError::EINTR);
        }

        let wait_ns: Option<u64> = match dl {
            Some(0) => return Ok(0),
            Some(dl) => {
                let now = crate::time::monotonic_ns();
                if now >= dl {
                    return Ok(0);
                }
                Some(dl - now)
            }
            None => None,
        };

        // Drain deferred work (TCP timers, deferred stdin wakes) before blocking.
        crate::reschedule_if_needed();

        match ep.wait_for_events(scan_seq, wait_ns) {
            net::WaitOutcome::Woken => continue,
            net::WaitOutcome::TimedOut => {
                // Re-check once after timeout in case an event arrived right at expiry.
                let final_count =
                    ep.collect_ready_events_with_commit(cap, ready_slice, |ready| {
                        write_epoll_events_to_user(events_ptr, ready)
                    })?;
                if final_count > 0 {
                    return Ok(final_count);
                }
                if let Some(d) = dl {
                    if d > 0 && crate::time::monotonic_ns() < d {
                        continue;
                    }
                }
                return Ok(0);
            }
            net::WaitOutcome::Interrupted => {
                let act = super::ptrace::maybe_handle_ptrace_stop_in_wait(pid);
                if matches!(act, super::ptrace::WaitPtraceAction::ContinueWait)
                    && !wait_should_abort(pid)
                    && !crate::signal::has_deliverable_signal(pid)
                {
                    continue;
                }
                if matches!(act, super::ptrace::WaitPtraceAction::AbortToSyscallExit) {
                    if let Some(d) = dl.filter(|&v| v > 0) {
                        super::ptrace::save_ptrace_restart_deadline(pid, 232, d);
                    }
                }
                return Err(SyscallError::EINTR);
            }
            net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
            net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
        }
    }
}

#[inline]
fn epoll_timeout_ms_to_ns(timeout_ms: i32) -> Option<u64> {
    if timeout_ms < 0 {
        None
    } else if timeout_ms == 0 {
        Some(0)
    } else {
        Some((timeout_ms as u64).saturating_mul(1_000_000))
    }
}

/// Linux `epoll_wait(2)` (syscall 232).
/// Fast-leaf non-blocking `epoll_wait` / `epoll_pwait(sigmask == NULL)`:
/// resolves the epoll instance via per-CPU PCB pointer and returns immediately
/// when at least 1 event is already ready (or `timeout == 0`). Falls back to
/// `syscall_dispatcher_full` whenever blocking is required.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_epoll_wait_fast_on_cpu(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout: i32,
    files_ptr: usize,
    cap_ptr: usize,
) -> Option<SyscallResult> {
    if epfd < 0 || maxevents <= 0 || events.is_null() || files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    let cap = (maxevents as usize).min(16);
    if validate_user_ptr_mut(events, cap * 12).is_err() {
        return Some(Err(SyscallError::EFAULT));
    }
    let (epoll_id, cached) = match unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_obj = files.get_fd_direct(epfd).ok_or(SyscallError::EBADF)?;
            let Some(ep_file) = fd_obj.as_any().downcast_ref::<EpollFile>() else {
                return Err(SyscallError::EINVAL);
            };
            let cap_id = ep_file.cap_id_val();
            let expected_id = ep_file.epoll_id;
            cap_table
                .with_entry(cap_id, |entry| {
                    if !entry.rights.contains(cap::CapRights::READ) {
                        return Err(SyscallError::EACCES);
                    }
                    match entry.object {
                        cap::CapObject::Epoll(id) if id == expected_id => Ok(()),
                        _ => Err(SyscallError::EBADF),
                    }
                })
                .map_err(cap_error_to_syscall)??;
            Ok((expected_id, ep_file.upgrade_cached()))
        })
    } {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let ep = match cached {
        Some(ep) => ep,
        None => match epoll::get_epoll_instance(epoll_id) {
            Some(ep) => ep,
            None => return Some(Err(SyscallError::EBADF)),
        },
    };
    let mut ready_buf = [epoll::ReadyEpollEvent { events: 0, data: 0 }; 16];
    match ep.collect_ready_events_mode(cap, &mut ready_buf[..cap], true, |ready| {
        write_epoll_events_to_user(events, ready)
    }) {
        Ok(n) if n > 0 || timeout == 0 => Some(Ok(n)),
        Ok(_) | Err(SyscallError::EAGAIN) => None,
        Err(e) => Some(Err(e)),
    }
}

pub(super) fn sys_epoll_wait(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout: i32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let ep = resolve_epoll_fd_with_proc(epfd, cap::CapRights::READ, entry_proc)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    epoll_wait_core(pid, &ep, events, maxevents, epoll_timeout_ms_to_ns(timeout))
}

fn epoll_pwait_common(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout_ns: Option<u64>,
    sigmask_ptr: *const u64,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let ep = resolve_epoll_fd_with_proc(epfd, cap::CapRights::READ, entry_proc)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    let new_mask = if !sigmask_ptr.is_null() {
        if sigsetsize != 8 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(sigmask_ptr as *const u8, 8)?;
        let mut bytes = [0u8; 8];
        copy_from_user(&mut bytes, sigmask_ptr as *const u8)?;
        let raw = u64::from_ne_bytes(bytes);
        // SIGKILL (9) and SIGSTOP (19) can never be masked.
        Some(raw & !((1u64 << 8) | (1u64 << 18)))
    } else {
        None
    };

    let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let old_mask = new_mask.map(|mask| {
        let (old, retarget) = {
            let mut p = proc_arc.lock();
            let old = p.blocked;
            p.blocked = mask;
            p.bump_task_slow_event_seq();
            let released = p.recalc_shared_signals_mask(true);
            let retarget = (released != 0).then(|| (Arc::clone(&p.thread_group), released));
            (old, retarget)
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
        old
    });

    let res = epoll_wait_core(pid, &ep, events, maxevents, timeout_ns);

    if let Some(old) = old_mask {
        let retarget = {
            let mut p = proc_arc.lock();
            if matches!(res, Err(SyscallError::EINTR))
                && crate::signal::has_deliverable_signal_locked(&p)
            {
                p.poll_restore_blocked = Some(old);
                p.bump_task_slow_event_seq();
                None
            } else {
                p.blocked = old;
                p.bump_task_slow_event_seq();
                if p.thread_group.members() > 1 {
                    let released = p.recalc_shared_signals_mask(false);
                    (released != 0).then(|| (Arc::clone(&p.thread_group), released))
                } else {
                    None
                }
            }
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
    }

    res
}

/// Linux `epoll_pwait(2)` (syscall 281).
pub(super) fn sys_epoll_pwait(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout: i32,
    sigmask_ptr: *const u64,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    epoll_pwait_common(
        epfd,
        events,
        maxevents,
        epoll_timeout_ms_to_ns(timeout),
        sigmask_ptr,
        sigsetsize,
        entry_proc,
    )
}

/// Linux `epoll_pwait2(2)` (syscall 441): nanosecond-timeout `epoll_pwait`.
pub(super) fn sys_epoll_pwait2(
    epfd: i32,
    events: *mut u8,
    maxevents: i32,
    timeout_ptr: *const u8,
    sigmask_ptr: *const u64,
    sigsetsize: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let timeout_ns = if timeout_ptr.is_null() {
        None
    } else {
        let mut raw = [0u8; 16];
        crate::usercopy::copy_from_user_safe(&mut raw, timeout_ptr)
            .map_err(|_| SyscallError::EFAULT)?;
        let tv_sec = i64::from_ne_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let tv_nsec = i64::from_ne_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Err(SyscallError::EINVAL);
        }
        Some(
            (tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(tv_nsec as u64),
        )
    };
    epoll_pwait_common(
        epfd,
        events,
        maxevents,
        timeout_ns,
        sigmask_ptr,
        sigsetsize,
        entry_proc,
    )
}

#[cfg(all(test, feature = "host_harness"))]
mod tests {
    use super::*;
    use crate::process::{FileDescriptor, FilesTable, Process, ProcessNameSnapshot};

    #[test]
    fn issue_908_add_pins_id_target_through_install_in_both_lookup_paths() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = epoll::create_epoll_instance().unwrap();
        for fast in [true, false] {
            let event = crate::event_fd::create_eventfd(1, false, true).unwrap();
            let entry = cap::CapEntry::new(cap::CapObject::EventFd(event.id), cap::CapRights::READ);
            let file = |id| {
                FileDescriptor::try_new(
                    EventFdFile::new_with_cached(id, event.id, Some(event.clone())),
                    HeapClass::SocketObject,
                )
                .unwrap()
            };

            // Interleave a final close exactly between classification and ADD.
            let (fd, (owner, key, target, pin)) = if fast {
                let files = FilesTable::new();
                let caps = cap::CapTable::new();
                let desc = file(caps.allocate(entry).unwrap());
                let fd = files
                    .lock()
                    .allocate_fd_from_with_cloexec(desc, 0, true, 64)
                    .unwrap();
                let classify = |add| {
                    classify_epoll_target_from_files(
                        908,
                        cap::NamespaceId(0),
                        &files.lock(),
                        &caps,
                        fd,
                        add,
                    )
                    .unwrap()
                };
                assert!(classify(false).3.is_none());
                let classified = classify(true);
                let removed = files.lock().remove_fd(fd, &caps).unwrap();
                drop(removed);
                (fd, classified)
            } else {
                let process = Process::try_new_pcb(
                    53_908,
                    1,
                    ProcessNameSnapshot::from_parts("epoll-pin", ""),
                    120,
                )
                .unwrap();
                let auth = process.lock().shared_credentials().begin_authorization();
                let (id, grant) = process
                    .lock()
                    .allocate_capability_authorized_in_place(auth, entry)
                    .unwrap();
                grant.audit();
                let fd = process.lock().allocate_fd(file(id)).unwrap();
                assert!(classify_epoll_target_locked(&process.lock(), fd, false)
                    .unwrap()
                    .3
                    .is_none());
                let classified = classify_epoll_target_locked(&process.lock(), fd, true).unwrap();
                let removed = process.lock().remove_fd(fd).unwrap();
                drop(removed);
                (fd, classified)
            };
            assert!(crate::event_fd::get_eventfd(event.id).is_some());
            epoll::epoll_ctl_add(&ep, fd, key, owner, target, epoll::EPOLLIN, 1).unwrap();
            assert!(ep.poll_readiness().readable);
            drop(pin);
            assert!(crate::event_fd::get_eventfd(event.id).is_none());
            assert_eq!(
                epoll::epoll_ctl_del(&ep, fd, key, false),
                Err(SyscallError::ENOENT)
            );
        }
        epoll::close_epoll_instance(ep.id);
    }
}
