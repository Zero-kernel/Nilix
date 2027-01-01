// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2027 Zero-kernel Contributors

//! Hosted syscall regressions for perf, io_uring and BPF (#905).

use super::uring_wave4_tests::{
    make_test_ring_with_owner, IO_URING_TEST_LOCK, PERF_WAKE_TEST_LOCK,
};
use super::*;
use crate::process::{self, Process, ProcessArc, ProcessNameSnapshot};

struct IrqPollCleanupGuard;
impl Drop for IrqPollCleanupGuard {
    fn drop(&mut self) {
        drain_deferred_perf_wakes();
        drain_deferred_bpf_ringbuf_wakes();
        crate::softirq::clear_pending_softirq_for_test(crate::softirq::SoftirqVec::IrqPoll);
    }
}

/// Hold HOSTED_CPU_CONTEXT_TEST_LOCK while borrowing the CPU's hosted usercopy context.
struct Task {
    pid: ProcessId,
    pcb: ProcessArc,
    saved_pid: Option<ProcessId>,
    saved_boot: u64,
    saved_cr3: u64,
}

impl Task {
    fn new(ns: &PidNamespaceArc) -> Self {
        mm::publish_heap_budgets();
        let [pid] = process::reserve_test_pids();
        let pcb = Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("syscall", ""), 120)
            .expect("test pcb");
        let chain = pid_namespace::assign_pid_chain(Arc::clone(ns), pid).unwrap();
        {
            let mut p = pcb.lock();
            p.pid_ns_chain = chain;
            p.replace_credentials_arc(Arc::new(process::SharedCredentials::new(
                process::Credentials::with_ids(0, 0, 0, 0),
            )));
        }
        process::insert_process_for_test(pid, Arc::clone(&pcb));
        let saved_pid = current_pid();
        let saved_cr3 = mm::tlb_shootdown::current_cpu_cr3();
        let saved_boot = process::swap_boot_cr3_phys_for_test(0x1000_0000);
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);
        process::set_current_pid(Some(pid));
        Self {
            pid,
            pcb,
            saved_pid,
            saved_boot,
            saved_cr3,
        }
    }

    fn close(&self, fd: usize) {
        let file = self.pcb.lock().remove_fd(fd as i32).expect("installed fd");
        drop(file);
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        process::set_current_pid(self.saved_pid);
        mm::tlb_shootdown::track_cr3_switch(self.saved_cr3);
        process::swap_boot_cr3_phys_for_test(self.saved_boot);
        process::remove_process_for_test(self.pid, &self.pcb);
        let chain = core::mem::replace(
            &mut self.pcb.lock().pid_ns_chain,
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
        );
        pid_namespace::detach_pid_chain(&chain, self.pid);
    }
}

#[test]
fn perf_open_resolves_local_threads_and_samples_in_the_openers_pid_namespace() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _perf_wake = PERF_WAKE_TEST_LOCK.lock();
    let _irq_poll_cleanup = IrqPollCleanupGuard;
    mm::publish_heap_budgets();
    lsm::init();
    let ns =
        pid_namespace::PidNamespace::new_child(pid_namespace::ROOT_PID_NAMESPACE.clone()).unwrap();
    let opener = Task::new(&ns);
    let thread = Task::new(&ns);
    let host = Task::new(&pid_namespace::ROOT_PID_NAMESPACE);
    {
        let mut t = thread.pcb.lock();
        t.tgid = opener.pid;
        t.ns_tgid = 1;
    }
    let mut attr = [0u8; 64];
    attr[..4].copy_from_slice(&PERF_TYPE_SOFTWARE.to_ne_bytes());
    attr[4..8].copy_from_slice(&64u32.to_ne_bytes());
    attr[8..16].copy_from_slice(&PERF_COUNT_SW_TASK_CLOCK.to_ne_bytes());
    attr[16..24].copy_from_slice(&1u64.to_ne_bytes());
    attr[24..32].copy_from_slice(&PERF_SAMPLE_TID.to_ne_bytes());
    attr[40..48].copy_from_slice(&(1u64 << 5).to_ne_bytes());
    let open = |pid, cpu| sys_perf_event_open(attr.as_ptr(), pid, cpu, -1, 0);
    let system_fd = open(-1, 0).expect("initial namespace");
    host.close(system_fd);
    let root_fd = open(thread.pid as i32, -1).expect("ancestor sees the global TID");
    {
        let p = host.pcb.lock();
        let file = p.get_fd(root_fd as i32).unwrap();
        let event = &file
            .as_any()
            .downcast_ref::<PerfEventFile>()
            .unwrap()
            .owner
            .state;
        assert_eq!(
            event.sample_pids(thread.pid as u64, None),
            (opener.pid as u32, thread.pid as u32)
        );
    }
    host.close(root_fd);
    process::set_current_pid(Some(opener.pid));
    assert_eq!(open(host.pid as i32, -1), Err(SyscallError::ESRCH));
    assert_eq!(open(-1, 0), Err(SyscallError::EACCES));
    assert_eq!(
        authorize_perf_cross_task(opener.pid, &ns, host.pid),
        Err(SyscallError::ESRCH)
    );
    opener.close(open(0, -1).expect("self"));
    let fd = open(2, -1).expect("namespace-local TID");
    let event = {
        let p = opener.pcb.lock();
        let file = p.get_fd(fd as i32).unwrap();
        Arc::clone(
            &file
                .as_any()
                .downcast_ref::<PerfEventFile>()
                .unwrap()
                .owner
                .state,
        )
    };
    assert_eq!(event.target_pid, Some(thread.pid));
    assert_eq!(
        event.sample_pids(host.pid as u64, Some(host.pid as u64)),
        (0, 0)
    );
    event.publish_mapped_ring(PerfRingBacking::try_new_hosted_for_test(1).unwrap());
    assert!(register_active_perf_sampler(&event).unwrap());
    let ring = event.ring.get().unwrap();
    process::set_current_pid(Some(host.pid));
    perf_on_timer_tick_sample(10, host.pid as u64, 0x1000, 0);
    assert_eq!(ring.head.load(Ordering::Acquire), 0);
    crate::retry_hosted_contention(|| {
        perf_on_timer_tick_sample(11, thread.pid as u64, 0x1000, 0);
        (ring.head.load(Ordering::Acquire) != 0).then_some(())
    });
    // Skip the 8-byte perf header and inspect the actual PERF_SAMPLE_TID pair.
    let sample = ring._hosted_backing.as_ref().unwrap()[4096 / 8 + 1].to_ne_bytes();
    assert_eq!(u32::from_ne_bytes(sample[..4].try_into().unwrap()), 1);
    assert_eq!(u32::from_ne_bytes(sample[4..].try_into().unwrap()), 2);
    opener.close(fd);
}

#[test]
fn uring_exec_and_dead_owner_revoke_files_and_reject_enable_and_enter() {
    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _rings = IO_URING_TEST_LOCK.lock();
    let task = Task::new(&pid_namespace::ROOT_PID_NAMESPACE);
    let owner = IoUringOwnerCtx::from_process(task.pid, &task.pcb);
    for (dead_owner, start_disabled) in [(false, false), (false, true), (true, false), (true, true)]
    {
        let ring =
            make_test_ring_with_owner(next_security_obj_id().unwrap(), 4, 8, Some(owner.clone()));
        ring.submission_state
            .store(URING_START_DISABLED, Ordering::Release);
        let fd = install_anon_security_fd(
            IoUringFile {
                state: Arc::clone(&ring),
            },
            false,
        )
        .unwrap();
        let enable = || {
            sys_io_uring_register(
                fd as u32,
                IORING_REGISTER_ENABLE_RINGS,
                core::ptr::null_mut(),
                0,
            )
        };
        let enter = |count| sys_io_uring_enter(fd as u32, count, 0, 0, core::ptr::null(), 0);
        assert_eq!(enter(0), Err(SyscallError::EBADF));
        if !start_disabled {
            assert_eq!(enable(), Ok(0));
            assert_eq!(enable(), Err(SyscallError::EINVAL));
            assert_eq!(enter(0), Ok(0));
        }
        let id = crate::fs_notify::create_inotify(0).unwrap();
        let file_fd = install_anon_security_fd(InotifyFile::new_detached(id), false).unwrap();
        let mut arg = (file_fd as i32).to_ne_bytes();
        let mut register =
            || sys_io_uring_register(fd as u32, IORING_REGISTER_FILES, arg.as_mut_ptr(), 1);
        assert_eq!(register(), Ok(0));
        task.close(file_fd);
        assert!(crate::fs_notify::get_inotify(id).is_some());
        let mut reg_buf_mem = [0u8; 64];
        let mut iov = [0u8; 16];
        iov[..8].copy_from_slice(&(reg_buf_mem.as_mut_ptr() as u64).to_ne_bytes());
        iov[8..].copy_from_slice(&(reg_buf_mem.len() as u64).to_ne_bytes());
        let mut register_buf =
            || sys_io_uring_register(fd as u32, IORING_REGISTER_BUFFERS, iov.as_mut_ptr(), 1);
        assert_eq!(register_buf(), Ok(0));
        let evfd_id = crate::event_fd::create_eventfd(0, false, false).unwrap().id;
        let evfd_fd = install_anon_security_fd(EventFdFile::new_detached(evfd_id), false).unwrap();
        let mut evfd_arg = (evfd_fd as i32).to_ne_bytes();
        let mut register_evfd =
            || sys_io_uring_register(fd as u32, IORING_REGISTER_EVENTFD, evfd_arg.as_mut_ptr(), 1);
        assert_eq!(register_evfd(), Ok(0));
        let evfd_weak = Arc::downgrade(ring.registered_eventfd.lock().as_ref().unwrap());
        task.close(evfd_fd);
        assert!(evfd_weak.upgrade().is_some());
        let waiter =
            crate::wait_key::PollWaitGuard::try_acquire(&[crate::wait_key::WaitKey::IoUring(
                ring.id,
            )])
            .unwrap();
        waiter.prepare_scan();
        let epoch = waiter.wake_epoch();
        if dead_owner {
            task.pcb.lock().state = process::ProcessState::Zombie;
            assert_eq!(sqpoll_poll_once(&ring), 0);
            task.pcb.lock().state = process::ProcessState::Ready;
        } else {
            cancel_io_uring_for_exec(owner.pid, owner.pid_gen, owner.mm_ptr, owner.mm_exec_gen);
        }
        assert!(ring.is_revoked());
        assert!(waiter.wake_epoch() > epoch);
        assert!(ring.registered_files.lock().is_empty());
        assert!(ring.registered_buffers.lock().is_empty());
        assert!(ring.registered_eventfd.lock().is_none());
        assert!(evfd_weak.upgrade().is_none());
        assert_eq!(register(), Err(SyscallError::EBADF));
        assert_eq!(register_buf(), Err(SyscallError::EBADF));
        assert_eq!(register_evfd(), Err(SyscallError::EBADF));
        assert!(crate::fs_notify::get_inotify(id).is_none());
        assert_eq!(enable(), Err(SyscallError::EBADF));
        assert_eq!(enter(0), Err(SyscallError::EBADF));
        assert_eq!(enter(1), Err(SyscallError::EBADF));
        assert!(ring.is_revoked());
        task.close(fd);
    }
}

fn load_cgroup_prog(name: &[u8; 16]) -> SyscallResult {
    let insns = [[0xb7u8, 0, 0, 0, 1, 0, 0, 0], [0x95, 0, 0, 0, 0, 0, 0, 0]];
    let mut attr = [0u8; 72];
    attr[..4].copy_from_slice(&BPF_PROG_TYPE_CGROUP_SKB.to_ne_bytes());
    attr[4..8].copy_from_slice(&2u32.to_ne_bytes());
    attr[8..16].copy_from_slice(&(insns.as_ptr() as u64).to_ne_bytes());
    attr[48..64].copy_from_slice(name);
    sys_bpf(BPF_PROG_LOAD, attr.as_mut_ptr(), attr.len() as u32)
}

#[test]
fn bpf_object_name_offsets_termination_and_padding() {
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let task = Task::new(&pid_namespace::ROOT_PID_NAMESPACE);
    let map = |name: &[u8; 16]| {
        let mut attr = [0u8; 64];
        attr[..4].copy_from_slice(&BPF_MAP_TYPE_HASH.to_ne_bytes());
        attr[4..8].copy_from_slice(&4u32.to_ne_bytes());
        attr[8..12].copy_from_slice(&8u32.to_ne_bytes());
        attr[12..16].copy_from_slice(&4u32.to_ne_bytes());
        attr[28..44].copy_from_slice(name);
        // map_ifindex, btf_fd and btf_key_type_id must not bleed into map_name.
        attr[44..56].fill(0xff);
        sys_bpf(BPF_MAP_CREATE, attr.as_mut_ptr(), attr.len() as u32)
    };
    let mut name = [0xff; 16];
    name[..7].copy_from_slice(b"events\0");
    let fd = map(&name).expect("short name");
    let mut expected = [0; 16];
    expected[..6].copy_from_slice(b"events");
    assert_eq!(
        get_bpf_map_state_with_access(fd as i32, true, false)
            .unwrap()
            .name,
        expected
    );
    task.close(fd);

    let longest = b"Az_9.abcdefghij\0";
    let prog = load_cgroup_prog(longest).expect("valid program name");
    assert_eq!(&get_bpf_prog_state(prog as i32).unwrap().name, longest);
    task.close(prog);
    task.close(map(&[0; 16]).expect("empty name"));
    for bad in [
        *b"abcdefghijklmnop",
        *b"foo-bar\0\0\0\0\0\0\0\0\0",
        [0x80; 16],
    ] {
        assert_eq!(map(&bad), Err(SyscallError::EINVAL));
        assert_eq!(load_cgroup_prog(&bad), Err(SyscallError::EINVAL));
    }
}

#[test]
fn cgroup_deletion_drains_legacy_and_link_attachments_and_closes_admission() {
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _registry = crate::cgroup::HOSTED_CGROUP_REGISTRY_TEST_LOCK.lock();
    let task = Task::new(&pid_namespace::ROOT_PID_NAMESPACE);
    let node = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::IO).unwrap();
    let ingress = BpfAttachTarget::CgroupInet {
        cgroup_id: node.id(),
        attach_type: BPF_CGROUP_INET_INGRESS,
    };
    let egress = BpfAttachTarget::CgroupInet {
        cgroup_id: node.id(),
        attach_type: BPF_CGROUP_INET_EGRESS,
    };
    let fd = load_cgroup_prog(&[0; 16]).unwrap();
    let prog = get_bpf_prog_state(fd as i32).unwrap();
    task.close(fd);
    let link = Arc::new(BpfLinkState {
        id: next_bpf_id().unwrap(),
        link_type: BPF_LINK_TYPE_CGROUP,
        target: egress,
        prog: spin::RwLock::new(Arc::clone(&prog)),
        detached: AtomicBool::new(false),
        published: AtomicBool::new(true),
    });
    register_weak_bpf_obj(&BPF_LINK_REGISTRY, link.id, &link).unwrap();
    let baseline = ACTIVE_CGROUP_BPF_COUNT.load(Ordering::Acquire);
    let refs = Arc::strong_count(&prog);
    for _ in 0..2 {
        attach_bpf_entry(ingress, Arc::clone(&prog), None, BPF_F_ALLOW_MULTI).unwrap();
    }
    attach_bpf_entry(egress, Arc::clone(&prog), Some(link.id), 0).unwrap();
    assert_eq!(
        ACTIVE_CGROUP_BPF_COUNT.load(Ordering::Acquire),
        baseline + 3
    );
    assert!(link.is_attached());
    crate::cgroup::delete_cgroup(node.id()).unwrap();
    assert!(node.is_deleted());
    assert_eq!(ACTIVE_CGROUP_BPF_COUNT.load(Ordering::Acquire), baseline);
    assert_eq!(Arc::strong_count(&prog), refs);
    assert!(!link.is_attached());
    assert!(link.detached.load(Ordering::Acquire));
    assert_eq!(
        link.update_prog(Arc::clone(&prog), None),
        Err(SyscallError::EINVAL)
    );
    for target in [ingress, egress] {
        assert!(query_bpf_attachments(target, 0).unwrap().1.is_empty());
        // Both BPF_PROG_ATTACH and BPF_LINK_CREATE share this insertion path.
        for link_id in [None, Some(next_bpf_id().unwrap())] {
            assert_eq!(
                attach_bpf_entry(target, Arc::clone(&prog), link_id, 0),
                Err(SyscallError::ENOENT)
            );
        }
    }
    unregister_weak_bpf_obj(&BPF_LINK_REGISTRY, link.id);
}

#[test]
fn bpf_ringbuf_epoll_wakes_on_commit_and_detaches_per_open_description() {
    use crate::ebpf::BpfMapRuntime;
    use crate::epoll::{EPOLLIN, EPOLL_CTL_ADD};
    use crate::wait_key::{PollWaitGuard, WaitKey};

    let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let _perf_wake = PERF_WAKE_TEST_LOCK.lock();
    let _irq_poll_cleanup = IrqPollCleanupGuard;
    let task = Task::new(&pid_namespace::ROOT_PID_NAMESPACE);
    lsm::init();
    let map = super::uring_wave4_tests::make_test_bpf_ringbuf(next_bpf_id().unwrap(), 4096);
    let open = || {
        install_anon_security_fd(
            BpfMapFile::try_new(Arc::clone(&map), true, true).unwrap(),
            true,
        )
        .unwrap()
    };
    let fd = open();
    let key = WaitKey::BpfRingBuf(u64::from(map.id));
    let (tag, id) = key.encode_tag_id();
    assert_eq!(WaitKey::decode_tag_id(tag, id), Some(key));
    let epfd = sys_epoll_create1(0).unwrap();
    let add = |target: usize, cookie: u64| {
        let mut event = [0u8; 12];
        event[..4].copy_from_slice(&EPOLLIN.to_ne_bytes());
        event[4..].copy_from_slice(&cookie.to_ne_bytes());
        sys_epoll_ctl(
            epfd as i32,
            EPOLL_CTL_ADD,
            target as i32,
            event.as_ptr(),
            None,
        )
    };
    let ready = |count| {
        let mut events = [0u8; 24];
        assert_eq!(
            sys_epoll_wait(epfd as i32, events.as_mut_ptr(), 2, 0, None),
            Ok(count)
        );
        u64::from_ne_bytes(events[4..12].try_into().unwrap())
    };
    assert_eq!(add(fd, 11), Ok(0));
    assert_eq!(add(fd, 11), Err(SyscallError::EEXIST));
    ready(0);
    let waiter = PollWaitGuard::try_acquire(&[key]).unwrap();
    waiter.prepare_scan();
    let initial = waiter.wake_epoch();
    let first = map.ringbuf_reserve(8, 0).unwrap();
    assert_eq!(map.ringbuf_output(b"later", 0), 0);
    assert_eq!(waiter.wake_epoch(), initial);
    ready(0);
    map.ringbuf_commit(first, b"first123", 0);
    assert!(waiter.wake_epoch() > initial);
    assert_eq!(ready(1), 11);
    let awake = waiter.wake_epoch();
    assert_eq!(map.ringbuf_output(b"more", 0), 0);
    assert_eq!(waiter.wake_epoch(), awake);
    assert_eq!(map.ringbuf_output(b"forced", BPF_RB_FORCE_WAKEUP), 0);
    assert!(waiter.wake_epoch() > awake);
    while map.ringbuf_pop().is_some() {}
    let before_silent = waiter.wake_epoch();
    assert_eq!(map.ringbuf_output(b"silent", BPF_RB_NO_WAKEUP), 0);
    assert_eq!(waiter.wake_epoch(), before_silent);
    assert_eq!(ready(1), 11);
    map.ringbuf_pop().unwrap();

    let head = map.ringbuf_reserve(4, 0).unwrap();
    assert_eq!(map.ringbuf_output(b"next", 0), 0);
    map.ringbuf_discard(head, 4, 0);
    assert!(waiter.wake_epoch() > before_silent);
    assert_eq!(map.ringbuf_pop().unwrap().as_slice(), b"next");
    let discarded = map.ringbuf_reserve(4, 0).unwrap();
    map.ringbuf_discard(discarded, 4, 0);
    assert_eq!(ready(1), 11);
    assert!(map.ringbuf_pop().is_none());
    ready(0);

    let before_irq = waiter.wake_epoch();
    assert_eq!(map.ringbuf_output_irq(b"irq", 0), 0);
    assert_eq!(waiter.wake_epoch(), before_irq);
    // A contended hub must defer the epoll wake again without spinning.
    crate::wait_key::with_epoll_subscribers_write_locked_for_test(drain_deferred_bpf_ringbuf_wakes);
    assert!(BPF_RING_WAKE_GROUPS.load(Ordering::Acquire) != 0);
    drain_deferred_bpf_ringbuf_wakes();
    assert!(waiter.wake_epoch() > before_irq);
    assert_eq!(ready(1), 11);

    // A dup keeps the original watch alive. An independent open shares
    // the map and wake key but must not keep that watch alive on final close.
    let alias = task
        .pcb
        .lock()
        .get_fd(fd as i32)
        .unwrap()
        .try_clone_box()
        .unwrap();
    task.close(fd);
    crate::epoll::detach_watches_for_closed_fd(task.pid, key, false);
    assert_eq!(ready(1), 11);
    let reopened = open();
    assert_eq!(add(reopened, 22), Ok(0));
    ready(2);
    drop(alias);
    assert_eq!(ready(1), 22);
    task.close(reopened);
    ready(0);
    task.close(epfd);
}
