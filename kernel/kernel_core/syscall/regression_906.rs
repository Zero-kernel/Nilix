//! Hosted syscall regressions for #906. Use real PCB, descriptor, capability
//! and usercopy paths, including the fast paths normally entered from Ring 3.
use super::*;
use crate::process::{self, Process, ProcessNameSnapshot};
use core::ptr::{null, null_mut};

struct Task {
    pid: ProcessId,
    pcb: ProcessArc,
    prev_pid: Option<ProcessId>,
    prev_boot: u64,
    prev_cr3: u64,
}

#[cfg(test)]
impl Task {
    // Caller serializes the simulated CPU with HOSTED_CPU_CONTEXT_TEST_LOCK.
    fn install() -> Self {
        mm::publish_heap_budgets();
        let [pid] = process::reserve_test_pids();
        let pcb = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("issue-906", ""),
            120,
        )
        .unwrap();
        pcb.lock().state = ProcessState::Running;
        process::insert_process_for_test(pid, Arc::clone(&pcb));
        let task = Self {
            pid,
            pcb,
            prev_pid: current_pid(),
            prev_boot: process::swap_boot_cr3_phys_for_test(0x1000_0000),
            prev_cr3: mm::tlb_shootdown::current_cpu_cr3(),
        };
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);
        process::set_current_pid(Some(pid));
        task
    }

    fn tables(&self) -> (usize, usize) {
        let p = self.pcb.lock();
        let caps = p.share_capability_table().clone_table();
        // The published task pins both tables through each fast call.
        (Arc::as_ptr(&p.files) as usize, Arc::as_ptr(&caps) as usize)
    }

    fn revoke(&self, fd: i32) -> cap::CapEntry {
        let p = self.pcb.lock();
        let cid = p.get_fd(fd).unwrap().cap_id().unwrap();
        p.share_capability_table()
            .clone_table()
            .revoke(cid)
            .unwrap()
    }

    fn event_id(&self, fd: i32) -> u64 {
        let p = self.pcb.lock();
        let desc = p.get_fd(fd).unwrap();
        desc.as_any()
            .downcast_ref::<EventFdFile>()
            .unwrap()
            .eventfd_id
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        // Test PCBs bypass normal exit. Use the close path to balance FD
        // charges and capability references, dropping files outside the lock.
        loop {
            let file = {
                let mut task = self.pcb.lock();
                task.next_open_fd_from(0).and_then(|fd| task.remove_fd(fd))
            };
            let Some(file) = file else { break };
            drop(file);
        }
        process::set_current_pid(self.prev_pid);
        process::remove_process_for_test(self.pid, &self.pcb);
        mm::tlb_shootdown::track_cr3_switch(self.prev_cr3);
        process::swap_boot_cr3_phys_for_test(self.prev_boot);
    }
}

#[test]
fn issue_906_pidfd_identity_capability_and_descriptor_errors() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let pid = task.pid;
    let fd = sys_eventfd(0).unwrap() as i32;
    let pidfd = sys_pidfd_open(pid as i32, 0).unwrap() as i32;
    let (files, caps) = task.tables();
    let probe = || {
        sys_pidfd_send_signal_self0_fast_on_cpu(
            current_cpu_id(),
            pid,
            files,
            caps,
            pid,
            pidfd,
            0,
            null(),
            0,
        )
    };
    let dup = || {
        sys_pidfd_getfd_self_fast_on_cpu(
            current_cpu_id(),
            pid,
            pid,
            pidfd,
            fd,
            0,
            1024,
            files,
            caps,
        )
    };
    let check_mm_err = |fd, err| {
        assert_eq!(sys_process_madvise(fd, null(), 0, 3, 0), Err(err));
        assert_eq!(sys_process_mrelease(fd, 0), Err(err));
    };
    check_mm_err(-1, SyscallError::EBADF);
    check_mm_err(fd, SyscallError::EINVAL);
    assert_eq!(sys_process_madvise(pidfd, null(), 0, 3, 0), Ok(0));
    assert_eq!(sys_process_mrelease(pidfd, 0), Err(SyscallError::EINVAL));
    assert_eq!(probe(), Some(Ok(0)));
    let copy = dup().unwrap().unwrap() as i32;
    assert_eq!(task.event_id(copy), task.event_id(fd));

    let instance = resolve_pidfd(pidfd).unwrap();
    assert!(!instance.poll_readiness().hup);
    let generation = task.pcb.lock().generation;
    task.pcb.lock().generation = generation.wrapping_add(1);
    check_mm_err(pidfd, SyscallError::ESRCH);
    assert!(instance.poll_readiness().hup);
    assert_eq!(probe(), None);
    assert_eq!(dup(), None);
    assert_eq!(sys_pidfd_getfd(pidfd, fd, 0), Err(SyscallError::ESRCH));
    task.pcb.lock().generation = generation;

    // An unrelated group with the same numeric PID and generation must fail too.
    let other =
        Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("other", ""), 120).unwrap();
    let other_group = Arc::clone(&other.lock().thread_group);
    let original = core::mem::replace(&mut task.pcb.lock().thread_group, other_group);
    check_mm_err(pidfd, SyscallError::ESRCH);
    assert!(instance.poll_readiness().hup);
    assert_eq!(probe(), None);
    assert_eq!(dup(), None);
    task.pcb.lock().thread_group = original;

    // A live descriptor and cap must still name a registered instance.
    let stale = sys_pidfd_open(pid as i32, 0).unwrap() as i32;
    crate::event_fd::close_pidfd(resolve_pidfd(stale).unwrap().id);
    check_mm_err(stale, SyscallError::EBADF);
    assert_eq!(
        sys_pidfd_send_signal_self0_fast_on_cpu(
            current_cpu_id(),
            pid,
            files,
            caps,
            pid,
            stale,
            0,
            null(),
            0,
        ),
        None
    );
    assert_eq!(
        sys_pidfd_getfd_self_fast_on_cpu(
            current_cpu_id(),
            pid,
            pid,
            stale,
            fd,
            0,
            1024,
            files,
            caps,
        ),
        None
    );

    task.revoke(pidfd);
    check_mm_err(pidfd, SyscallError::EBADF);
    assert_eq!(probe(), None);
    assert_eq!(dup(), None);
    assert_eq!(sys_pidfd_getfd(pidfd, fd, 0), Err(SyscallError::EBADF));
    assert_eq!(
        sys_pidfd_send_signal(pidfd, 0, null(), 0),
        Err(SyscallError::EBADF)
    );
}

#[test]
fn issue_906_pidfd_getfd_after_files_unshare_reads_leader() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    // pidfd_getfd mediates the transfer using the current LSM subject.
    lsm::register_context_provider(
        crate::lsm_get_pid,
        crate::lsm_get_credentials,
        crate::lsm_get_ticks,
    );
    lsm::register_tgid_provider(crate::lsm_get_tgid);
    lsm::register_subject_provider(crate::lsm_get_subject);
    let leader = Task::install();
    let pidfd = sys_pidfd_open(leader.pid as i32, 0).unwrap() as i32;
    let target = sys_eventfd(0).unwrap() as i32;
    let worker = Task::install();
    let (files, caps, group) = {
        let l = leader.pcb.lock();
        l.files.lock().add_owner();
        (
            Arc::clone(&l.files),
            l.share_capability_table(),
            Arc::clone(&l.thread_group),
        )
    };
    {
        let mut w = worker.pcb.lock();
        w.tgid = leader.pid;
        w.thread_group = group;
        w.files = files;
        w.install_capability_table(caps);
    }
    // Split the real shared table, retaining all descriptors, then replace
    // the worker's target with an unrelated object at the same FD number.
    let old = Arc::clone(&worker.pcb.lock().files);
    assert_eq!(sys_unshare(CLONE_FILES), Ok(0));
    assert!(!Arc::ptr_eq(&worker.pcb.lock().files, &old));
    let removed = worker.pcb.lock().remove_fd(target).unwrap();
    drop(removed);
    assert_eq!(sys_eventfd(42), Ok(target as usize));
    assert_ne!(worker.event_id(target), leader.event_id(target));
    let (files, caps) = worker.tables();
    assert_eq!(
        sys_pidfd_getfd_self_fast_on_cpu(
            current_cpu_id(),
            worker.pid,
            leader.pid,
            pidfd,
            target,
            0,
            1024,
            files,
            caps,
        ),
        None
    );
    let copy = sys_pidfd_getfd(pidfd, target, 0).unwrap() as i32;
    assert_eq!(worker.event_id(copy), leader.event_id(target));
}

#[test]
fn issue_906_io_submit_header_offsets_and_resfd() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let mut ctx = 0;
    assert_eq!(sys_io_setup(1, &mut ctx), Ok(0));
    let (files, _) = task.tables();
    let submit = |cb: IoCb| {
        let ptr = (&cb as *const IoCb) as usize;
        sys_io_submit(ctx, 1, &ptr)
    };
    let invalid = |cb: IoCb| {
        let ptr = (&cb as *const IoCb) as usize;
        assert_eq!(
            sys_io_submit_fast_on_cpu(current_cpu_id(), task.pid, files, ctx, 1, &ptr),
            Some(Err(SyscallError::EINVAL))
        );
        assert_eq!(submit(cb), Err(SyscallError::EINVAL));
    };
    for opcode in [0, 1, 7, 8] {
        invalid(IoCb {
            aio_lio_opcode: opcode,
            aio_offset: -1,
            ..IoCb::default()
        });
    }
    let noop = IoCb {
        aio_lio_opcode: 6,
        ..IoCb::default()
    };
    invalid(IoCb { aio_key: 1, ..noop });
    invalid(IoCb {
        aio_reqprio: -1,
        ..noop
    });
    let fd = sys_eventfd(0).unwrap() as i32;
    let resfd = IoCb {
        aio_flags: 1,
        aio_resfd: fd as u32,
        ..noop
    };
    assert_eq!(
        submit(IoCb {
            aio_resfd: u32::MAX,
            ..resfd
        }),
        Err(SyscallError::EBADF)
    );
    assert_eq!(submit(resfd), Ok(1));
    let mut ev = IoEvent::default();
    let out = (&mut ev as *mut IoEvent).cast();
    assert_eq!(
        sys_io_pgetevents(ctx, 0, 1, usize::MAX as *mut u8, null(), null()),
        Err(SyscallError::EFAULT)
    );
    assert_eq!(submit(noop), Err(SyscallError::EAGAIN));
    assert_eq!(sys_io_getevents(ctx, 0, 1, out, null()), Ok(1));
    let entry = task.revoke(fd);
    assert_eq!(submit(resfd), Err(SyscallError::EBADF));
    let caps = task.pcb.lock().share_capability_table().clone_table();
    let readonly = caps
        .allocate(cap::CapEntry::with_flags(
            entry.object,
            cap::CapRights::READ,
            cap::CapFlags::empty(),
        ))
        .unwrap();
    let transferred = task
        .pcb
        .lock()
        .get_fd(fd)
        .unwrap()
        .try_clone_detached_for_transfer()
        .unwrap();
    transferred.set_cap_id(readonly);
    let restricted_fd = task.pcb.lock().allocate_fd(transferred).unwrap();
    assert_eq!(
        submit(IoCb {
            aio_resfd: restricted_fd as u32,
            ..resfd
        }),
        Err(SyscallError::EACCES)
    );
    assert_eq!(
        submit(IoCb {
            aio_reqprio: -1,
            aio_flags: 2,
            ..noop
        }),
        Ok(1)
    );
    assert_eq!(sys_io_destroy(ctx), Ok(0));
}

#[test]
fn issue_906_msgrcv_copy_fault_preserves_message_and_accounting() {
    use crate::ipc_sysv as ipc;
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let ns = task.pcb.lock().ipc_ns.id().raw();
    let id = ipc::msg_get(ns, ipc::IPC_PRIVATE, 0o666, 0, 0, false).unwrap();
    let data = [42; ipc::INLINE_IPC_PAYLOAD_CAP + 5];
    ipc::msg_send(ns, id, 1, b"a", 0, 13, 0, 0, false).unwrap();
    ipc::msg_send(ns, id, 2, &data, 0, 13, 0, 0, false).unwrap();
    let stats = || {
        let ds = ipc::msg_ctl_stat(ns, id, 0, 0, false).unwrap();
        (ds.msg_qnum, ds.msg_cbytes, ds.msg_rtime, ds.msg_lrpid)
    };
    let before = stats();
    let flags = ipc::IPC_NOWAIT | ipc::MSG_NOERROR;
    // The second destination has room for mtype but the two-byte payload
    // crosses the upper user address bound. Range validation precedes stores.
    let header_only = (crate::usercopy::USER_SPACE_TOP - 9) as *mut u8;
    for bad in [usize::MAX as *mut u8, header_only] {
        assert_eq!(sys_msgrcv(id, bad, 2, 2, flags), Err(SyscallError::EFAULT));
        assert_eq!(
            sys_msgrcv_fast_on_cpu(
                current_cpu_id(),
                task.pid,
                ns,
                task.pid,
                0,
                0,
                false,
                id,
                bad,
                2,
                2,
                flags,
            ),
            Some(Err(SyscallError::EFAULT))
        );
        assert_eq!(stats(), before);
    }

    let mut buf = [0u8; 256];
    assert_eq!(
        sys_msgrcv(
            id,
            buf.as_mut_ptr(),
            data.len(),
            1,
            ipc::MSG_COPY | ipc::IPC_NOWAIT
        ),
        Ok(data.len())
    );
    assert_eq!(&buf[8..8 + data.len()], &data);
    assert_eq!(stats(), before);
    assert_eq!(
        sys_msgrcv_fast_on_cpu(
            current_cpu_id(),
            task.pid,
            ns,
            task.pid,
            0,
            0,
            false,
            id,
            buf.as_mut_ptr(),
            8,
            0,
            flags
        ),
        Some(Ok(1))
    );
    assert_eq!(buf[8], b'a');
    assert_eq!(
        sys_msgrcv(id, buf.as_mut_ptr(), data.len(), 0, ipc::IPC_NOWAIT),
        Ok(data.len())
    );
    assert_eq!(&buf[..8], &2i64.to_ne_bytes());
    assert_eq!(&buf[8..8 + data.len()], &data);
    assert_eq!(stats().0, 0);
    assert_eq!(stats().1, 0);
    assert_eq!(stats().3, task.pid as i32);
    ipc::msg_ctl_rmid(ns, id, 0, false).unwrap();
}

#[test]
fn issue_906_mq_receive_payload_and_priority_faults_preserve_fifo() {
    use crate::ipc_sysv as ipc;
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let ns = task.pcb.lock().ipc_ns.id().raw();
    let attr = ipc::MqAttr {
        mq_maxmsg: 3,
        mq_msgsize: 256,
        ..Default::default()
    };
    let name = "issue-906-fault";
    let (id, mq) = ipc::mq_open_arc(
        ns,
        name,
        ipc::O_CREAT_MQ | ipc::O_RDWR_MQ,
        0o600,
        0,
        Some(attr),
        4906,
        4906,
        false,
    )
    .unwrap();
    let open_desc = super::abi::MqOpenDesc::try_prepare().unwrap();
    let file = MqFile::from_arc_with_desc(id, Arc::clone(&mq), open_desc, true, true, true);
    let fd = task
        .pcb
        .lock()
        .allocate_fd(FileDescriptor::try_new(file, mm::HeapClass::CoreProcess).unwrap())
        .unwrap();
    let (files, _) = task.tables();
    let mut buf = [0u8; 256];
    let mut prio = 0;
    for fast in [false, true] {
        let receive = |dst: *mut u8, priority| {
            if fast {
                sys_mq_timedreceive_fast_on_cpu(
                    current_cpu_id(),
                    task.pid,
                    files,
                    fd,
                    dst,
                    256,
                    priority,
                    null(),
                )
                .unwrap()
            } else {
                sys_mq_timedreceive(fd, dst, 256, priority, null())
            }
        };
        let heap_payload = [0xab; 180];
        mq.timedsend(b"low", 1, true, None).unwrap();
        mq.timedsend(&heap_payload, 7, true, None).unwrap();
        mq.timedsend(b"next", 7, true, None).unwrap();
        assert_eq!(
            receive(usize::MAX as *mut u8, &mut prio),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            receive(buf.as_mut_ptr(), usize::MAX as *mut u32),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(mq.getattr(true).mq_curmsgs, 3);
        assert_eq!(
            mq.timedsend(b"full", 1, true, None),
            Err(SyscallError::EAGAIN)
        );
        for (want, bytes) in [(7, heap_payload.as_slice()), (7, b"next"), (1, b"low")] {
            assert_eq!(receive(buf.as_mut_ptr(), &mut prio), Ok(bytes.len()));
            assert_eq!(prio, want);
            assert_eq!(&buf[..bytes.len()], bytes);
        }
        mq.timedsend(&[], 13, true, None).unwrap();
        assert_eq!(
            receive(buf.as_mut_ptr(), usize::MAX as *mut u32),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(receive(buf.as_mut_ptr(), &mut prio), Ok(0));
        assert_eq!(prio, 13);
    }

    // `mq_notify` must track ready-slot transitions across in-flight claims:
    // both sending while the sole message is claimed and rolling back a claim
    // when zero other messages are ready transition `ready_len` from 0 -> 1.
    let sig_id = crate::process::current_signal_identity().unwrap();
    let (group_id, exec_gen) = (sig_id.group_id, sig_id.mm_exec_gen);
    let arm_notify = || {
        mq.set_notify(
            task.pid,
            group_id,
            exec_gen,
            Some(ipc::SigEvent {
                sigev_value: 0x906,
                sigev_signo: 0,
                sigev_notify: ipc::SIGEV_NONE,
                _pad: [0; 6],
            }),
        )
    };
    // Case 1: send while the only existing slot is claimed.
    mq.timedsend(b"first", 3, true, None).unwrap();
    let claim1 = mq.claim_receive(256, true, None, false).unwrap().unwrap();
    assert!(!mq.poll_status(true, true).readable);
    assert_eq!(mq.getattr(true).mq_curmsgs, 1);
    arm_notify().unwrap();
    assert_eq!(arm_notify(), Err(SyscallError::EBUSY));
    assert!(mq.try_send_fast_in_fd_lock(b"second", 3, true).is_none());
    assert_eq!(mq.try_send_nonblock(b"second", 3, true), Some(Ok(())));
    // Notification fired and disarmed; re-arming succeeds.
    arm_notify().unwrap();
    // Committing claim1 while "second" is still ready leaves notify armed.
    let _ = claim1.commit();
    assert_eq!(arm_notify(), Err(SyscallError::EBUSY));

    // Case 2: rollback transitions ready_len 0 -> 1 and fires notify.
    let claim2 = mq.claim_receive(256, true, None, false).unwrap().unwrap();
    assert!(!mq.poll_status(true, true).readable);
    drop(claim2);
    assert!(mq.poll_status(true, true).readable);
    // Notify fired on rollback; re-arming succeeds.
    arm_notify().unwrap();

    // Case 3: committing the last claim keeps ready_len at 0 and notify armed.
    let claim3 = mq.claim_receive(256, true, None, false).unwrap().unwrap();
    let _ = claim3.commit();
    assert_eq!(mq.getattr(true).mq_curmsgs, 0);
    assert_eq!(arm_notify(), Err(SyscallError::EBUSY));
    assert_eq!(mq.try_send_nonblock(b"third", 1, true), Some(Ok(())));
    arm_notify().unwrap();
    let _ = mq.set_notify(task.pid, group_id, exec_gen, None);
    let _ = mq.timedreceive(256, true, None).unwrap();
    ipc::mq_unlink(ns, name, 4906, false).unwrap();
}

#[test]
fn issue_906_ipc_ids_and_caps_follow_owning_user_namespace() {
    use crate::ipc_namespace::{root_ipc_namespace, IpcNamespace};
    use crate::ipc_sysv as ipc;
    use crate::user_namespace::{root_user_namespace, UserNamespace};
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let owner = UserNamespace::new_child(root_user_namespace()).unwrap();
    let sibling = UserNamespace::new_child(root_user_namespace()).unwrap();
    let ipc_ns = IpcNamespace::new_child_in_user_ns(root_ipc_namespace(), &owner, 0).unwrap();
    let ns = ipc_ns.id().raw();
    let creds = {
        let mut p = task.pcb.lock();
        p.user_ns = Arc::clone(&owner);
        p.ipc_ns = ipc_ns;
        p.shared_credentials()
    };
    creds.hosted_mutate_credentials(|c| {
        c.euid = 9;
        c.egid = 10;
        c.cap_effective = 0;
    });
    let nobody = ipc::msg_get(ns, ipc::IPC_PRIVATE, 0o640, 65534, 65534, false).unwrap();
    let stat =
        |id, ds: &mut ipc::MsqidDs| sys_msgctl(id, ipc::IPC_STAT, (ds as *mut ipc::MsqidDs).cast());
    let remove = |id| sys_msgctl(id, ipc::IPC_RMID, null_mut());
    let mut ds = ipc::MsqidDs::default();
    assert_eq!(stat(nobody, &mut ds), Err(SyscallError::EACCES));
    assert_eq!(remove(nobody), Err(SyscallError::EPERM));
    let unmapped = sys_msgget(ipc::IPC_PRIVATE, 0o660).unwrap() as i32;
    assert_eq!(stat(unmapped, &mut ds), Err(SyscallError::EACCES));
    assert_eq!(remove(unmapped), Err(SyscallError::EPERM));
    assert_eq!(
        ipc::msg_ctl_stat(ns, unmapped, 65534, 65534, false).err(),
        Some(SyscallError::EACCES)
    );
    assert_eq!(
        ipc::msg_ctl_rmid(ns, unmapped, 65534, false),
        Err(SyscallError::EPERM)
    );

    creds.hosted_mutate_credentials(|c| c.cap_effective = 1 << 15); // CAP_IPC_OWNER
    assert_eq!(stat(unmapped, &mut ds), Ok(0));
    assert_eq!(
        (
            ds.msg_perm.uid,
            ds.msg_perm.gid,
            ds.msg_perm.cuid,
            ds.msg_perm.cgid
        ),
        (65534, 65534, 65534, 65534)
    );
    assert_eq!(remove(nobody), Err(SyscallError::EPERM));
    creds.hosted_mutate_credentials(|c| c.cap_effective |= 1 << 21); // CAP_SYS_ADMIN
    task.pcb.lock().user_ns = sibling;
    assert_eq!(stat(nobody, &mut ds), Err(SyscallError::EACCES));
    assert_eq!(remove(nobody), Err(SyscallError::EPERM));
    task.pcb.lock().user_ns = root_user_namespace();
    assert_eq!(
        sys_msgctl_fast_on_cpu(
            current_cpu_id(),
            task.pid,
            ns,
            0,
            0,
            true,
            true,
            unmapped,
            ipc::IPC_STAT,
            (&mut ds as *mut ipc::MsqidDs).cast()
        ),
        Some(Ok(0))
    );
    assert_eq!((ds.msg_perm.uid, ds.msg_perm.cgid), (65534, 65534));
    assert_eq!(remove(unmapped), Ok(0));
    task.pcb.lock().user_ns = owner;
    assert_eq!(remove(nobody), Ok(0));
}

#[test]
fn issue_906_mount_request_versions_and_fd_selectors() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::install();
    let first = sys_eventfd(0).unwrap() as u32;
    let eventfd = sys_eventfd(0).unwrap() as u32;
    assert_ne!(eventfd, 0);
    let child = crate::MountNamespace::new_child(crate::ROOT_MNT_NAMESPACE.clone()).unwrap();
    let ns_file = crate::mount_namespace::MountNamespaceFd::new(child.clone());
    let ns_fd = task
        .pcb
        .lock()
        .allocate_fd(FileDescriptor::try_new(ns_file, mm::HeapClass::CoreProcess).unwrap())
        .unwrap();
    let mut req = MntIdReq {
        size: 32,
        mnt_ns_fd: ns_fd as u32,
        ..Default::default()
    };
    let decode = |r: &MntIdReq| {
        copy_mnt_id_req(current_cpu_id(), task.pid, core::ptr::from_ref(r).cast())
            .unwrap()
            .target(task.pid, false)
            .unwrap()
    };
    assert!(matches!(decode(&req), MountQueryTarget::Namespace(ns) if Arc::ptr_eq(&ns, &child)));
    req.mnt_ns_fd = 0;
    req.mnt_ns_id = child.id().raw();
    assert!(matches!(decode(&req), MountQueryTarget::NamespaceId(id) if id == child.id().raw()));
    req.size = 24;
    assert!(matches!(decode(&req), MountQueryTarget::Current));
    for fast in [false, true] {
        let stat = |req: &MntIdReq, flags| {
            let mut buf = [0u8; 512];
            let ptr = core::ptr::from_ref(req).cast();
            if fast {
                sys_statmount_fast_on_cpu(
                    current_cpu_id(),
                    task.pid,
                    ptr,
                    buf.as_mut_ptr(),
                    buf.len(),
                    flags,
                )
            } else {
                sys_statmount(ptr, buf.as_mut_ptr(), buf.len(), flags)
            }
        };
        let list = |req: &MntIdReq, flags| {
            let ptr = core::ptr::from_ref(req).cast();
            if fast {
                sys_listmount_fast_on_cpu(current_cpu_id(), task.pid, ptr, null_mut(), 0, flags)
            } else {
                sys_listmount(ptr, null_mut(), 0, flags)
            }
        };
        let invalid = Err(SyscallError::EINVAL);
        let mut req = MntIdReq {
            size: 24,
            mnt_id: u64::MAX,
            mnt_ns_id: 123,
            ..Default::default()
        };
        // The byte immediately after VER0 is not part of the request.
        assert_eq!(list(&req, 1), Ok(0));
        req.mnt_ns_fd = eventfd;
        assert_eq!(stat(&req, 0), invalid);
        assert_eq!(list(&req, 0), invalid);
        req.mnt_id = 0;
        assert_eq!(stat(&req, 1), invalid);
        req.size = 32;
        req.mnt_ns_fd = u32::MAX;
        assert_eq!(stat(&req, 0), invalid);
        assert_eq!(list(&req, 1), invalid);
        req.mnt_ns_fd = 0;
        assert_eq!(stat(&req, 1), invalid);
        req.mnt_ns_id = 0;
        req.mnt_id = 7;
        assert_eq!(stat(&req, 1), invalid);
        assert_eq!(list(&req, 1), Ok(0));
        req.mnt_id = 0;
        let expected_zero = if task.pcb.lock().get_fd(0).is_some() {
            SyscallError::EOPNOTSUPP
        } else {
            SyscallError::EBADF
        };
        assert_eq!(stat(&req, 1), Err(expected_zero));
        req.mnt_ns_fd = u32::MAX;
        assert_eq!(stat(&req, 1), Err(SyscallError::EBADF));
        assert_eq!(stat(&req, 0), Err(SyscallError::EBADF));
        assert_eq!(list(&req, 0), Err(SyscallError::EBADF));
        req.mnt_ns_fd = eventfd;
        assert_eq!(stat(&req, 1), Err(SyscallError::EOPNOTSUPP));
        assert_eq!(stat(&req, 0), invalid);
        assert_eq!(list(&req, 1), invalid);
        req.mnt_ns_fd = first;
        assert_eq!(stat(&req, 1), Err(SyscallError::EOPNOTSUPP));
        req.size = 23;
        assert_eq!(stat(&req, 0), invalid);
        assert_eq!(list(&req, 0), invalid);
    }
}
