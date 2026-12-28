//! Exercise real cgroupfs inode operations and current-process UID mapping.
//! This integration binary owns its process table (no parallel unit fixtures).
#![cfg(feature = "host_harness")]

use kernel_core::cgroup::{self, CgroupControllers, CgroupLimits};
use kernel_core::process::{self, Process, ProcessNameSnapshot, PROCESS_TABLE};
use kernel_core::user_namespace::{UidGidMapping, UserNamespace, ROOT_USER_NAMESPACE};
use std::sync::Arc;
use vfs::cgroupfs::CgroupFs;
use vfs::traits::{FileHandle, FileSystem, Inode, PreparedFileHandle};
use vfs::types::{FsError, OpenFlags};

fn mapped_namespace(host_uid: u32) -> Arc<UserNamespace> {
    let ns = UserNamespace::new_child(ROOT_USER_NAMESPACE.clone()).unwrap();
    ns.set_uid_map_from_parent(
        vec![UidGidMapping {
            ns_id: 65534,
            host_id: host_uid,
            count: 1,
        }],
        &ROOT_USER_NAMESPACE,
        0,
        true,
        true,
    )
    .unwrap();
    ns
}

fn open(
    fs: &Arc<CgroupFs>,
    inode: &Arc<dyn Inode>,
) -> Result<kernel_core::FileDescriptor, FsError> {
    inode.clone().open(
        OpenFlags::new(OpenFlags::O_RDONLY),
        PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone()),
    )
}

fn read(inode: &Arc<dyn Inode>) -> Result<String, FsError> {
    let mut buf = [0; 128];
    let len = inode.read_at(0, &mut buf)?;
    Ok(String::from_utf8(buf[..len].to_vec()).unwrap())
}

#[test]
fn control_files_enforce_live_delegation_and_mapped_identity() {
    mm::publish_heap_budgets();
    process::force_init_current_pid();
    let task = Process::try_new_pcb(
        1,
        0,
        ProcessNameSnapshot::from_parts("cgroup-access", ""),
        120,
    )
    .unwrap();
    {
        let mut table = PROCESS_TABLE.lock();
        assert!(table.is_empty());
        table.try_reserve_exact(2).unwrap();
        assert!(table.push_reserved(None).is_ok());
        assert!(table.push_reserved(Some(task.clone())).is_ok());
    }
    process::set_current_pid(Some(1));
    assert_eq!(process::current_host_euid(), Some(65534));
    assert!(!process::current_has_cap_rights(
        kernel_core::CapRights::ADMIN
    ));

    let controllers = CgroupControllers::all();
    let parent = cgroup::create_cgroup(0, controllers).unwrap();
    let child = cgroup::create_cgroup(parent.id(), controllers).unwrap();
    let foreign = cgroup::create_cgroup(0, controllers).unwrap();
    child
        .set_limit(CgroupLimits {
            memory_max: Some(8192),
            ..Default::default()
        })
        .unwrap();
    let fs = CgroupFs::new();
    let parent_dir = fs
        .lookup(&fs.root_inode(), &parent.id().to_string())
        .unwrap();
    let child_dir = fs.lookup(&parent_dir, &child.id().to_string()).unwrap();
    let foreign_dir = fs
        .lookup(&fs.root_inode(), &foreign.id().to_string())
        .unwrap();
    let names = [
        "memory.current",
        "pids.current",
        "io.stat",
        "memory.max",
        "pids.max",
        "files.current",
        "ports.current",
        "vfs_dir.current",
        "cgroup.controllers",
    ];
    let controls: Vec<_> = names
        .iter()
        .map(|name| fs.lookup(&child_dir, name).unwrap())
        .collect();
    let memory_max = fs.lookup(&child_dir, "memory.max").unwrap();

    // Non-delegates cannot open or read even when they already hold the inode.
    for inode in &controls {
        assert_eq!(read(inode), Err(FsError::PermDenied));
        assert_eq!(inode.stat().unwrap().mode.perm, 0);
        assert_eq!(open(&fs, inode).err(), Some(FsError::PermDenied));
    }
    assert_eq!(memory_max.write_at(0, b"4096"), Err(FsError::PermDenied));

    // Real host UID 65534 remains a valid delegate, inherited by descendants.
    cgroup::delegate_cgroup(parent.id(), Some(65534), true).unwrap();
    for (name, value) in [
        ("memory.max", "max"),
        ("cpu.weight", "200"),
        ("cgroup.freeze", "0"),
        ("cpuset.cpus", "0"),
    ] {
        let control = fs.lookup(&parent_dir, name).unwrap();
        assert_eq!(control.stat().unwrap().uid, 0, "{name}");
        assert_eq!(
            control.write_at(0, value.as_bytes()),
            Err(FsError::PermDenied),
            "{name}"
        );
    }
    assert_eq!(
        fs.lookup(&parent_dir, "cgroup.procs")
            .unwrap()
            .stat()
            .unwrap()
            .uid,
        65534
    );
    assert_eq!(memory_max.stat().unwrap().uid, 65534);
    for (name, inode) in names.iter().zip(controls.iter()) {
        assert_ne!(inode.stat().unwrap().mode.perm & 0o444, 0);
        assert!(open(&fs, inode).is_ok());
        let content = read(inode).unwrap();
        if *name == "io.stat" {
            assert!(
                content.is_empty(),
                "empty cgroup with zero device activity must emit empty io.stat"
            );
        } else {
            assert!(!content.is_empty(), "{name}");
        }
    }
    assert_eq!(read(&memory_max).unwrap(), "8192\n");
    assert_eq!(memory_max.write_at(0, b"4096").unwrap(), 4);
    let child_cpuset_cpus = fs.lookup(&child_dir, "cpuset.cpus").unwrap();
    let child_cpuset_eff = fs.lookup(&child_dir, "cpuset.cpus.effective").unwrap();
    let child_cpuset_mems = fs.lookup(&child_dir, "cpuset.mems").unwrap();
    assert_eq!(child_cpuset_cpus.write_at(0, b"0\n").unwrap(), 2);
    assert_eq!(read(&child_cpuset_eff).unwrap(), "0\n");
    assert_eq!(
        child_cpuset_cpus.write_at(0, b"63\n"),
        Err(FsError::Invalid)
    );
    assert_eq!(child_cpuset_mems.write_at(0, b"0\n").unwrap(), 2);
    assert_eq!(child_cpuset_mems.write_at(0, b"1\n"), Err(FsError::Invalid));
    assert_eq!(child_cpuset_cpus.write_at(0, b"\n").unwrap(), 1);
    let foreign_stats = fs.lookup(&foreign_dir, "memory.current").unwrap();
    assert_eq!(read(&foreign_stats), Err(FsError::PermDenied));
    let fd = open(&fs, &controls[0]).unwrap();
    let handle = fd.as_any().downcast_ref::<FileHandle>().unwrap();

    // An empty uid_map must not borrow the real nobody user's delegation.
    task.lock().user_ns = UserNamespace::new_child(ROOT_USER_NAMESPACE.clone()).unwrap();
    assert_eq!(process::current_host_euid(), None);
    assert!(!process::current_is_host_root());
    for inode in &controls {
        assert_eq!(open(&fs, inode).err(), Some(FsError::PermDenied));
        assert_eq!(read(inode), Err(FsError::PermDenied));
    }
    let mut buf = [0xa5; 16];
    assert_eq!(handle.read(&mut buf), Err(FsError::PermDenied));
    assert_eq!(buf, [0xa5; 16], "denied reads must not copy content");
    assert_eq!(memory_max.write_at(0, b"2048"), Err(FsError::PermDenied));
    assert_eq!(child.limits().memory_max, Some(4096));

    // Mapping to a different host UID still cannot read the delegated subtree.
    task.lock().user_ns = mapped_namespace(1000);
    assert_eq!(process::current_host_euid(), Some(1000));
    assert_eq!(read(&controls[0]), Err(FsError::PermDenied));
    task.lock().user_ns = mapped_namespace(65534);
    assert_eq!(process::current_host_euid(), Some(65534));
    assert!(handle.read(&mut buf).unwrap() > 0);

    // Revocation affects existing descriptors, including EOF and empty reads.
    cgroup::delegate_cgroup(parent.id(), None, true).unwrap();
    assert_eq!(handle.read(&mut buf), Err(FsError::PermDenied));
    assert_eq!(controls[0].read_at(100, &mut []), Err(FsError::PermDenied));
    assert_eq!(memory_max.write_at(0, b"2048"), Err(FsError::PermDenied));

    // N-5: Bare host UID 0 without root-ns CAP_SYS_ADMIN (whether mapped via a
    // child user_ns or in root user_ns with dropped caps) must NOT grant cgroup
    // governance access.
    task.lock().user_ns = mapped_namespace(0);
    assert!(process::current_is_host_root());
    assert!(
        !process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
            .unwrap()
            .is_host_root
    );
    assert_eq!(read(&memory_max), Err(FsError::PermDenied));
    assert_eq!(read(&foreign_stats), Err(FsError::PermDenied));

    // Granting root-ns CAP_SYS_ADMIN (without CapRights::ADMIN) restores cgroup
    // governance access.
    task.lock().user_ns = ROOT_USER_NAMESPACE.clone();
    task.lock()
        .shared_credentials()
        .hosted_mutate_credentials(|c| c.cap_effective |= 1u64 << process::CAP_SYS_ADMIN);
    assert!(
        process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
            .unwrap()
            .is_host_root
    );
    assert_eq!(read(&memory_max).unwrap(), "4096\n");
    assert!(read(&foreign_stats).is_ok());
    assert_eq!(controls[0].stat().unwrap().mode.perm, 0o444);
    assert_eq!(controls[0].write_at(0, b"0"), Err(FsError::PermDenied));
    // Revoke CAP_SYS_ADMIN again before testing CapRights::ADMIN independently.
    task.lock()
        .shared_credentials()
        .hosted_mutate_credentials(|c| c.cap_effective &= !(1u64 << process::CAP_SYS_ADMIN));
    assert!(
        !process::current_cgroup_governance_auth(kernel_core::CapRights::ADMIN)
            .unwrap()
            .is_host_root
    );

    // ADMIN is an independent grant, including for a task without a UID map.
    let authority = task.lock().capability_table_authority();
    let credentials = task.lock().shared_credentials();
    let reservation = task
        .lock()
        .prepare_capability_allocation_authorized(&authority, credentials.begin_authorization())
        .unwrap();
    reservation
        .install(cap::CapEntry::new(
            cap::CapObject::Process(1),
            cap::CapRights::ADMIN,
        ))
        .audit();
    // N-18: ADMIN object capability is restricted to the root user namespace.
    for ns in [
        mapped_namespace(1000),
        UserNamespace::new_child(ROOT_USER_NAMESPACE.clone()).unwrap(),
    ] {
        task.lock().user_ns = ns;
        assert!(!process::current_is_host_root());
        assert!(!process::current_has_cap_rights(
            kernel_core::CapRights::ADMIN
        ));
        assert_eq!(open(&fs, &foreign_stats).err(), Some(FsError::PermDenied));
        assert_eq!(read(&foreign_stats), Err(FsError::PermDenied));
        assert_eq!(memory_max.write_at(0, b"2048"), Err(FsError::PermDenied));
    }
    // In the root user namespace, ADMIN grants access even without UID 0.
    task.lock().user_ns = ROOT_USER_NAMESPACE.clone();
    assert!(!process::current_is_host_root());
    assert!(process::current_has_cap_rights(
        kernel_core::CapRights::ADMIN
    ));
    assert!(open(&fs, &foreign_stats).is_ok());
    assert!(read(&foreign_stats).is_ok());
    assert_eq!(memory_max.write_at(0, b"2048").unwrap(), 4);
    assert_eq!(read(&memory_max).unwrap(), "2048\n");

    // Exercise Module 5 cgroup v2 control files (cgroup.kill, cgroup.stat,
    // cgroup.freeze, *.pressure, memory.{stat,events,peak,min,low,oom.group},
    // pids.{peak,events}, cpu.weight.nice) under live ADMIN/root credentials.
    {
        let root_dir = fs.root_inode();
        let read_big = |inode: &Arc<dyn Inode>| -> String {
            let mut buf = [0u8; 512];
            let len = inode.read_at(0, &mut buf).unwrap();
            String::from_utf8(buf[..len].to_vec()).unwrap()
        };

        // 1. `cgroup.kill` & `memory.{min,low,oom.group}` are hidden on root (CFTYPE_NOT_ON_ROOT).
        for hidden in [
            "cgroup.kill",
            "memory.min",
            "memory.low",
            "memory.oom.group",
        ] {
            assert_eq!(
                fs.lookup(&root_dir, hidden).err(),
                Some(FsError::NotFound),
                "{hidden} must not exist on root cgroup"
            );
        }
        // Root `cpu.pressure` emits Linux 6.1+ zero-valued compatibility `full` line
        // and still rejects `full` trigger writes & oversized payloads.
        let root_cpu_psi = fs.lookup(&root_dir, "cpu.pressure").unwrap();
        let root_cpu_txt = read_big(&root_cpu_psi);
        assert!(root_cpu_txt.contains("some avg10="));
        assert!(root_cpu_txt.contains("full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"));
        assert_eq!(
            root_cpu_psi.write_at(0, b"full 100000 1000000\n"),
            Err(FsError::Invalid)
        );
        assert_eq!(root_cpu_psi.write_at(0, &[b' '; 65]), Err(FsError::Invalid));
        assert!(root_cpu_psi.write_at(0, b"some 100000 1000000\n").is_ok());
        assert_eq!(
            root_cpu_psi.write_at(1, b"some 100000 1000000\n"),
            Err(FsError::Invalid)
        );
        // Owned PSI trigger registration happens through an opened descriptor
        // and cleans up cleanly on drop (never orphaning triggers on raw writes).
        {
            let psi_fd = root_cpu_psi
                .clone()
                .open(
                    OpenFlags::new(OpenFlags::O_RDWR),
                    PreparedFileHandle::try_new()
                        .unwrap()
                        .bind_filesystem(fs.clone()),
                )
                .unwrap();
            let psi_handle = psi_fd.as_any().downcast_ref::<FileHandle>().unwrap();
            assert_eq!(
                psi_handle.write(b"some 100000 1000000\n").unwrap(),
                b"some 100000 1000000\n".len()
            );
        }

        // 2. Child cgroup control files via `child_dir`.
        let root_stat = fs.lookup(&root_dir, "cgroup.stat").unwrap();
        assert!(read_big(&root_stat).contains("nr_descendants "));

        let kill_f = fs.lookup(&child_dir, "cgroup.kill").unwrap();
        assert_eq!(kill_f.stat().unwrap().mode.perm, 0o200);
        assert_eq!(open(&fs, &kill_f).err(), Some(FsError::PermDenied));
        assert_eq!(kill_f.read_at(0, &mut [0u8; 16]), Err(FsError::PermDenied));
        assert_eq!(kill_f.write_at(0, b"0\n"), Err(FsError::Invalid));
        assert_eq!(kill_f.write_at(1, b"1\n"), Err(FsError::Invalid));

        // Self-in-subtree cgroup.kill must post deferred SIGKILL cleanly without diverging!
        child.attach_task(1).unwrap();
        assert!(kill_f.write_at(0, b"1\n").is_ok());
        assert!(task
            .lock()
            .pending_kill
            .load(core::sync::atomic::Ordering::Acquire));
        task.lock()
            .pending_kill
            .store(false, core::sync::atomic::Ordering::Release);
        child.detach_task(1).unwrap();

        // cgroup.freeze + cgroup.events
        let freeze_f = fs.lookup(&child_dir, "cgroup.freeze").unwrap();
        let events_f = fs.lookup(&child_dir, "cgroup.events").unwrap();
        assert_eq!(read_big(&freeze_f), "0\n");
        assert!(read_big(&events_f).contains("frozen 0\n"));
        freeze_f.write_at(0, b"1\n").unwrap();
        assert_eq!(read_big(&freeze_f), "1\n");
        assert!(read_big(&events_f).contains("frozen 1\n"));
        freeze_f.write_at(0, b"0\n").unwrap();
        assert_eq!(read_big(&freeze_f), "0\n");
        assert!(read_big(&events_f).contains("frozen 0\n"));

        // Non-root cpu.pressure exposes both `some` and `full` and accepts `full` trigger.
        let child_cpu_psi = fs.lookup(&child_dir, "cpu.pressure").unwrap();
        let child_cpu_txt = read_big(&child_cpu_psi);
        assert!(child_cpu_txt.contains("some avg10="));
        assert!(child_cpu_txt.contains("full avg10="));
        assert!(child_cpu_psi.write_at(0, b"full 100000 1000000\n").is_ok());
        {
            let psi_fd = child_cpu_psi
                .clone()
                .open(
                    OpenFlags::new(OpenFlags::O_RDWR),
                    PreparedFileHandle::try_new()
                        .unwrap()
                        .bind_filesystem(fs.clone()),
                )
                .unwrap();
            let psi_handle = psi_fd.as_any().downcast_ref::<FileHandle>().unwrap();
            assert_eq!(
                psi_handle.write(b"full 100000 1000000\n").unwrap(),
                b"full 100000 1000000\n".len()
            );
        }

        // memory.stat / memory.events / memory.min / memory.low / memory.oom.group / peak
        let mem_stat = fs.lookup(&child_dir, "memory.stat").unwrap();
        assert!(read_big(&mem_stat).contains("anon "));
        let mem_ev = fs.lookup(&child_dir, "memory.events").unwrap();
        let mem_ev_txt = read_big(&mem_ev);
        assert!(mem_ev_txt.contains("low "));
        assert!(mem_ev_txt.contains("oom_kill "));

        let mem_min = fs.lookup(&child_dir, "memory.min").unwrap();
        mem_min.write_at(0, b"4096\n").unwrap();
        assert_eq!(read_big(&mem_min), "4096\n");
        let mem_low = fs.lookup(&child_dir, "memory.low").unwrap();
        mem_low.write_at(0, b"max\n").unwrap();
        assert_eq!(read_big(&mem_low), "max\n");
        let mem_oom_grp = fs.lookup(&child_dir, "memory.oom.group").unwrap();
        assert_eq!(read_big(&mem_oom_grp), "0\n");
        mem_oom_grp.write_at(0, b"1\n").unwrap();
        assert_eq!(read_big(&mem_oom_grp), "1\n");

        let mem_peak = fs.lookup(&child_dir, "memory.peak").unwrap();
        mem_peak.write_at(0, b"reset\n").unwrap();
        assert_eq!(read_big(&mem_peak), "0\n");
        let pids_peak = fs.lookup(&child_dir, "pids.peak").unwrap();
        pids_peak.write_at(0, b"reset\n").unwrap();
        assert_eq!(read_big(&pids_peak), "0\n");

        // cpu.weight.nice valid round-trip + ERANGE on out-of-range
        let nice_f = fs.lookup(&child_dir, "cpu.weight.nice").unwrap();
        assert_eq!(read_big(&nice_f), "0\n");
        nice_f.write_at(0, b"-5\n").unwrap();
        assert_eq!(read_big(&nice_f), "-5\n");
        assert_eq!(nice_f.write_at(0, b"-21\n"), Err(FsError::Range));
        assert_eq!(nice_f.write_at(0, b"20\n"), Err(FsError::Range));
    }

    process::set_current_pid(None);
    assert_eq!(read(&controls[0]), Err(FsError::PermDenied));
    *PROCESS_TABLE.lock().get_mut(1).unwrap() = None;
    cgroup::delete_cgroup(child.id()).unwrap();
    cgroup::delete_cgroup(parent.id()).unwrap();
    cgroup::delete_cgroup(foreign.id()).unwrap();
}
