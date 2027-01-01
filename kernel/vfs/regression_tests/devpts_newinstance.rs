// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for per-instance `devpts` isolation, mount/remount options,
//! child user-namespace opens, `TIOCGPTPEER` lifetime, sibling `pts` validation,
//! and `<devpts>/ptmx` `setattr`.

use super::tests::context_at;
use super::*;
use crate::devpts::open_slave_peer;
use crate::path::FinalLink;
use crate::traits::FileSystem;
use crate::types::{FileMode, FsError, OpenFlags, ResolveFlags, SetAttr};
use kernel_core::pty;
use kernel_core::syscall::SyscallError;

/// Peer opens authorize the current process. Install a complete caller with
/// real fsuid/fsgid, namespace roots and a place to attach Landlock policy.
pub(super) struct PeerCaller {
    pid: kernel_core::ProcessId,
    previous: Option<kernel_core::ProcessId>,
    task: kernel_core::process::ProcessArc,
}

impl PeerCaller {
    pub(super) fn new(vfs: &Vfs, uid: u32) -> Self {
        use kernel_core::process::{self, Process, ProcessNameSnapshot};
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("pty-peer", "");
        let task = Process::try_new_pcb(pid, 1, name, 120).unwrap();
        let context = context_at(vfs, "/", "/", uid);
        task.lock().fs.replace(context.fs);
        #[cfg(feature = "host_harness")]
        task.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|creds| {
                creds.uid = uid;
                creds.gid = uid;
                creds.euid = uid;
                creds.egid = uid;
                creds.fsuid = uid;
                creds.fsgid = uid;
                creds.cap_effective = context.cap_effective;
            });
        let previous = kernel_core::current_pid();
        process::insert_process_for_test(pid, Arc::clone(&task));
        process::set_current_pid(Some(pid));
        Self {
            pid,
            previous,
            task,
        }
    }
}

impl Drop for PeerCaller {
    fn drop(&mut self) {
        kernel_core::process::set_current_pid(self.previous);
        kernel_core::process::remove_process_for_test(self.pid, &self.task);
    }
}

#[cfg(feature = "host_harness")]
#[test]
fn devpts_tiocgptpeer_checks_flags_nodev_dac_landlock_and_lsm() {
    use kernel_core::syscall::{
        LandlockDomain, LandlockLayer, LandlockPathRule, LANDLOCK_ACCESS_FS_READ_FILE,
        LANDLOCK_ACCESS_FS_WRITE_FILE,
    };
    const CLOEXEC: u32 = 0o2000000;
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    for flags in [
        3,
        3 | CLOEXEC,
        OpenFlags::O_CREAT,
        OpenFlags::O_TRUNC,
        OpenFlags::O_PATH,
        1 << 31,
    ] {
        assert_eq!(
            open_slave_peer(0, 0, 0, flags).err(),
            Some(SyscallError::EINVAL)
        );
    }
    // The production Landlock walk observes the global namespace table.
    // Mount the test slave in that same view and remove it on teardown.
    super::tests::global_namespace_fixture();
    let vfs = &*VFS;
    const PTS: &str = "/pts-peer-check";
    vfs.create_trusted(PTS, FileMode::directory(0o755)).unwrap();
    let fs = crate::devpts::DevPtsFs::try_new().unwrap();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, PTS, fs.clone())
        .unwrap();
    let mount = vfs
        .lookup_using(
            PTS,
            ResolveFlags::empty(),
            FinalLink::Follow,
            &context_at(vfs, "/", "/", 0),
        )
        .unwrap()
        .mount;
    let caller = PeerCaller::new(vfs, 1000);
    let master = fs
        .allocate_master_direct_mount(1000, 1001, Some(mount.clone()))
        .unwrap();
    let generation = master.generation();
    let index = master.index();
    pty::get_pty_by_generation(generation)
        .unwrap()
        .set_locked(false);
    let peer = |flags| open_slave_peer(fs.fs_id(), index, generation, flags);
    let denied = |flags| assert_eq!(peer(flags).err(), Some(SyscallError::EACCES));

    let flags = mount.flags();
    mount
        .try_set_flags(flags | crate::path::MOUNT_FLAG_NODEV, true)
        .unwrap();
    denied(OpenFlags::O_RDWR);
    mount.try_set_flags(flags, true).unwrap();
    drop(peer(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY | OpenFlags::O_NONBLOCK | CLOEXEC).unwrap());

    let chmod = |mode| {
        pty::set_slave_attrs_in_instance(
            fs.fs_id(),
            index,
            generation,
            Some(mode),
            None,
            None,
            false,
        )
        .unwrap()
    };
    chmod(0o400);
    drop(peer(OpenFlags::O_RDONLY).unwrap());
    denied(OpenFlags::O_WRONLY);
    denied(OpenFlags::O_RDWR);
    chmod(0o200);
    drop(peer(OpenFlags::O_WRONLY).unwrap());
    denied(OpenFlags::O_RDONLY);
    chmod(0o600);

    let slave = fs
        .lookup(&fs.root_inode(), &alloc::format!("{index}"))
        .unwrap();
    let restrict = |allowed: u64, target: &Arc<dyn Inode>| {
        let mut rules = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        rules
            .try_push(LandlockPathRule::new(
                target.fs_id(),
                target.ino(),
                target.landlock_generation().unwrap(),
                allowed,
                Arc::try_new(0u8).unwrap(),
            ))
            .unwrap();
        caller.task.lock().landlock_domain = Some(
            LandlockDomain::try_new(
                None,
                1,
                LandlockLayer {
                    handled_access_fs: LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE,
                    handled_access_net: 0,
                    path_rules: rules,
                    net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                },
            )
            .unwrap(),
        );
    };
    restrict(LANDLOCK_ACCESS_FS_READ_FILE, &slave);
    drop(peer(OpenFlags::O_RDONLY).unwrap());
    denied(OpenFlags::O_WRONLY);
    denied(OpenFlags::O_RDWR);
    restrict(LANDLOCK_ACCESS_FS_WRITE_FILE, &fs.root_inode());
    drop(peer(OpenFlags::O_WRONLY).unwrap());
    denied(OpenFlags::O_RDONLY);
    denied(OpenFlags::O_RDWR);
    caller.task.lock().landlock_domain = None;

    struct DenyPeer;
    impl lsm::LsmPolicy for DenyPeer {
        fn name(&self) -> &'static str {
            "deny-peer"
        }
        fn file_open(
            &self,
            subject: &lsm::ProcessCtx,
            ino: u64,
            flags: lsm::OpenFlags,
            file: &lsm::FileCtx,
        ) -> lsm::LsmResult {
            if subject.euid == 1000
                && file.inode == ino
                && file.mode == 0o020600
                && flags.0 == OpenFlags::O_RDWR
            {
                return Err(lsm::LsmError::Denied);
            }
            Ok(())
        }

        fn file_permission(
            &self,
            subject: &lsm::ProcessCtx,
            _ino: u64,
            mask: u32,
        ) -> lsm::LsmResult {
            if subject.euid == 1000 && mask == 2 {
                return Err(lsm::LsmError::Denied);
            }
            Ok(())
        }
    }
    struct ResetPolicy;
    impl Drop for ResetPolicy {
        fn drop(&mut self) {
            lsm::init();
        }
    }
    let _reset = ResetPolicy;
    lsm::set_policy(&DenyPeer);
    denied(OpenFlags::O_RDWR);
    denied(OpenFlags::O_WRONLY);
    drop(peer(OpenFlags::O_RDONLY).unwrap());
    drop(_reset);
    drop(slave);
    drop(master);
    drop(caller);
    drop(mount);
    vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, PTS).unwrap();
    vfs.unlink_trusted(PTS, Some(true)).unwrap();
}

#[test]
fn devpts_tiocgptpeer_pins_instance_across_umount_and_fails_closed_when_missing() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
        .expect("mount /");
    vfs.create_trusted("/pts_ephemeral", FileMode::directory(0o755))
        .expect("mkdir /pts_ephemeral");

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let _caller = PeerCaller::new(&vfs, 1000);

    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_ephemeral",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,mode=0620"),
        true,
        Some(root_ctx()),
    )
    .expect("mount ephemeral devpts");

    // 1. Live TIOCGPTPEER slave peer descriptor must pin the mount against ordinary
    // umount (`EBUSY`) even after the master descriptor is closed.
    let master_busy = vfs
        .open_trusted(
            "/pts_ephemeral/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open ephemeral ptmx for busy check");
    let busy_ep = master_busy.pty_endpoint().expect("busy master ep");
    let busy_pair = pty::get_pty_by_generation(busy_ep.generation).expect("busy pty pair");
    let busy_inst = busy_pair.devpts_instance();
    busy_pair.set_locked(false);
    let busy_slave_peer = open_slave_peer(
        busy_inst,
        busy_ep.index,
        busy_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER slave peer succeeds while mounted");
    drop(busy_pair);
    drop(master_busy);
    assert_eq!(
        vfs.umount2_syscall_with_context("/pts_ephemeral", 0, true, Some(root_ctx())),
        Err(SyscallError::EBUSY),
        "open TIOCGPTPEER slave peer must pin devpts mount against ordinary umount"
    );
    drop(busy_slave_peer);

    // 2. Legacy DEFAULT_DEVPTS_INSTANCE (0) peer opening must not trip fs_id mismatch assertion.
    let legacy_master = pty::allocate_pty(1000, 1000).expect("allocate legacy pty");
    let legacy_pair =
        pty::get_pty_by_generation(legacy_master.generation()).expect("legacy pty pair");
    legacy_pair.set_locked(false);
    let legacy_peer = open_slave_peer(
        pty::DEFAULT_DEVPTS_INSTANCE,
        legacy_master.index(),
        legacy_master.generation(),
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("legacy DEFAULT_DEVPTS_INSTANCE TIOCGPTPEER must succeed");
    assert_eq!(
        legacy_peer.pty_endpoint().expect("legacy slave ep").index,
        legacy_master.index()
    );
    drop(legacy_peer);
    drop(legacy_pair);
    drop(legacy_master);

    // 3. Lazy-detach/unmount `/pts_ephemeral` while master fd is still open; the
    // master PTY pair pins `DevPtsFs` + mount so `TIOCGPTPEER` still has a live owner.
    let master_fd = vfs
        .open_trusted(
            "/pts_ephemeral/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open ephemeral ptmx");
    let ep = master_fd.pty_endpoint().expect("master ep");
    let pair = pty::get_pty_by_generation(ep.generation).expect("pty pair");
    let inst_id = pair.devpts_instance();
    pair.set_locked(false);

    const MNT_DETACH: u32 = 2;
    vfs.umount2_syscall_with_context("/pts_ephemeral", MNT_DETACH, true, Some(root_ctx()))
        .expect("lazy umount ephemeral devpts");

    let slave_peer = open_slave_peer(
        inst_id,
        ep.index,
        ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER succeeds while master pins devpts instance");
    assert_eq!(slave_peer.pty_endpoint().expect("slave ep").index, ep.index);
    drop(slave_peer);
    drop(pair);
    drop(master_fd);

    // Unknown/expired instance ID must fail closed with ENODEV (never construct
    // an unowned file descriptor).
    assert_eq!(
        open_slave_peer(
            0xDEAD_BEEF_CAFE_0001,
            0,
            1,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV)
    );
}

#[test]
fn devpts_child_userns_mount_allows_device_opens_and_maps_root_owner() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
        .expect("mount /");
    vfs.create_trusted("/pts_userns", FileMode::directory(0o755))
        .expect("mkdir /pts_userns");

    let root_user_ns = kernel_core::user_namespace::root_user_namespace();
    let child_user_ns = kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
        .expect("child userns");
    child_user_ns
        .set_uid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 0,
                host_id: 100_000,
                count: 65536,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("uid_map");
    child_user_ns
        .set_gid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 0,
                host_id: 100_000,
                count: 65536,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("gid_map");

    let child_mnt_ns = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("child mnt ns");
    vfs.materialize_namespace(&child_mnt_ns)
        .expect("materialize child mnt ns");

    let child_ctx = || {
        let mut ctx = vfs.trusted_context(&child_mnt_ns).expect("child ctx");
        ctx.set_user_namespace(Some(child_user_ns.clone()));
        ctx.uid = Some(100_000);
        ctx.gid = Some(100_000);
        ctx.fsuid = Some(100_000);
        ctx.fsgid = Some(100_000);
        ctx.real_uid = Some(100_000);
        ctx.real_gid = Some(100_000);
        ctx.has_cap_sys_admin = true;
        ctx.cap_effective = 1u64 << kernel_core::process::CAP_SYS_ADMIN;
        ctx
    };

    let test_pid: kernel_core::ProcessId = 0x55AB_467B;
    let prev_pid = kernel_core::current_pid();
    kernel_core::process::set_current_pid(Some(test_pid));
    let _creds_guard = crate::context::ActiveOpCredsGuard::register_for_test(
        test_pid,
        Some(100_000),
        Some(100_000),
    )
    .expect("register creds");

    // Mounting devpts inside a child userns must NOT implicitly force MS_NODEV,
    // and root/ptmx must be owned by userns root (host 100_000:100_000).
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_userns",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0600,mode=0620,gid=5"),
        true,
        Some(child_ctx()),
    )
    .expect("mount devpts in child userns");

    let root_res = vfs
        .lookup_using(
            "/pts_userns",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx(),
        )
        .expect("lookup /pts_userns");
    let root_st = root_res.inode.stat().expect("stat /pts_userns");
    assert_eq!(root_st.uid, 100_000);
    assert_eq!(root_st.gid, 100_000);
    drop(root_res);

    let ptmx_res = vfs
        .lookup_using(
            "/pts_userns/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx(),
        )
        .expect("lookup /pts_userns/ptmx");
    let ptmx_st = ptmx_res.inode.stat().expect("stat /pts_userns/ptmx");
    assert_eq!(ptmx_st.uid, 100_000);
    assert_eq!(ptmx_st.gid, 100_000);
    assert_eq!(ptmx_st.mode.perm, 0o600);
    drop(ptmx_res);

    // Container root (host 100_000) opens ptmx (mode 0600) and unlocked slave 0.
    let master = vfs
        .open_with_resolve_using(
            "/pts_userns/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            child_ctx(),
        )
        .expect("child userns open /pts_userns/ptmx must not fail with EACCES");
    let ep = master.pty_endpoint().expect("master ep");
    let pair = pty::get_pty_by_generation(ep.generation).expect("pair");
    pair.set_locked(false);
    let slave_st = vfs
        .lookup_using(
            "/pts_userns/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx(),
        )
        .expect("lookup /pts_userns/0")
        .inode
        .stat()
        .expect("stat slave 0");
    assert_eq!(slave_st.uid, 100_000);
    assert_eq!(slave_st.gid, 100_005);
    assert_eq!(slave_st.mode.perm, 0o620);

    let slave = vfs
        .open_with_resolve_using(
            "/pts_userns/0",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            child_ctx(),
        )
        .expect("child userns open /pts_userns/0 must succeed");
    drop(slave);
    drop(pair);
    drop(master);

    vfs.umount2_syscall_with_context("/pts_userns", 0, true, Some(child_ctx()))
        .expect("umount /pts_userns");
    drop(_creds_guard);
    kernel_core::process::set_current_pid(prev_pid);
}

#[test]
fn devpts_remount_option_validation_special_modes_and_ptmx_setattr() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
        .expect("mount /");
    vfs.create_trusted("/pts_cfg", FileMode::directory(0o755))
        .expect("mkdir /pts_cfg");

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let test_pid: kernel_core::ProcessId = 0x55AB_467C;
    let prev_pid = kernel_core::current_pid();
    kernel_core::process::set_current_pid(Some(test_pid));
    let _creds_guard =
        crate::context::ActiveOpCredsGuard::register_for_test(test_pid, Some(1000), Some(1000))
            .expect("register creds");

    // 1. Reject max=0, sentinel uid/gid u32::MAX, non-octal modes, invalid base digits,
    // negative values, and trailing/standalone spaces (Linux rejects trailing spaces).
    for bad in [
        "max=0",
        "uid=4294967295",
        "gid=4294967295",
        "mode=999",
        "ptmxmode=888",
        "gid=08",
        "max=-1",
        "uid=0x",
        "mode=0620 ",
        " ",
    ] {
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("devpts"),
                "/pts_cfg",
                Some("devpts"),
                0,
                Some(bad),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL),
            "invalid devpts option `{bad}` must return EINVAL"
        );
    }

    // 1b. Linux base autodetection (`010` octal, `0x10` hex, leading `+`),
    // single trailing newline per numeric token (`mode=10620\n,gid=010`), and
    // `S_IALLUGO` (`& 0o7777`) masking for `mode=10620` / `ptmxmode=10000`.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_cfg",
        Some("devpts"),
        0,
        Some("newinstance,uid=+12\n,gid=010\n,max=0x10\n,mode=10620\n,ptmxmode=10000\n"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /pts_cfg with Linux base-autodetect, trailing newline, and masked mode options");
    let masked_ptmx_st = vfs
        .lookup_using(
            "/pts_cfg/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_cfg/ptmx")
        .inode
        .stat()
        .expect("stat /pts_cfg/ptmx");
    assert_eq!(
        masked_ptmx_st.mode.perm, 0o0000,
        "ptmxmode=10000 must mask with S_IALLUGO to 0000"
    );
    let masked_master = vfs
        .open_trusted(
            "/pts_cfg/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open masked ptmx");
    let masked_slave_st = vfs
        .lookup_using(
            "/pts_cfg/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_cfg/0")
        .inode
        .stat()
        .expect("stat /pts_cfg/0");
    assert_eq!(masked_slave_st.uid, 12);
    assert_eq!(masked_slave_st.gid, 8, "gid=010 must parse as octal 8");
    assert_eq!(
        masked_slave_st.mode.perm, 0o620,
        "mode=10620 must mask with S_IALLUGO to 0620"
    );
    drop(masked_master);
    vfs.umount2_syscall_with_context("/pts_cfg", 0, true, Some(root_ctx()))
        .expect("umount /pts_cfg after base-autodetect check");

    // 2. Mount with default ptmxmode=0000, then configure via MS_REMOUNT (including S_IALLUGO bits).
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_cfg",
        Some("devpts"),
        0,
        Some("newinstance"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /pts_cfg");

    const MS_REMOUNT: u64 = 32;
    vfs.mount_syscall_with_context(
        None,
        "/pts_cfg",
        None,
        MS_REMOUNT,
        Some("ptmxmode=01666,mode=02620,gid=7,max=1"),
        true,
        Some(root_ctx()),
    )
    .expect("remount /pts_cfg with devpts options");

    let ptmx = vfs
        .lookup_using(
            "/pts_cfg/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_cfg/ptmx");
    assert_eq!(ptmx.inode.stat().expect("stat ptmx").mode.perm, 0o1666);

    let master0 = vfs
        .open_trusted(
            "/pts_cfg/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open remounted ptmx #0");
    let slave0_st = vfs
        .lookup_using(
            "/pts_cfg/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup slave 0")
        .inode
        .stat()
        .expect("stat slave 0");
    assert_eq!(slave0_st.gid, 7);
    assert_eq!(slave0_st.mode.perm, 0o2620);

    // max=1 applied by remount rejects a second allocation.
    assert_eq!(
        vfs.open_trusted(
            "/pts_cfg/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .err(),
        Some(FsError::NoSpace)
    );

    // 3. `chmod`/`chown` (`setattr`) on `<devpts>/ptmx` updates live mode & ownership.
    let ctx = root_ctx();
    let topo = crate::topology::write();
    let mut_ctx = topo.context(&ctx);
    ptmx.inode
        .setattr(
            &SetAttr {
                mode: Some(0o660),
                uid: Some(42),
                gid: Some(43),
                atime: None,
                mtime: None,
                clear_setid: false,
            },
            &mut_ctx,
        )
        .expect("setattr on devpts ptmx");
    drop(topo);
    let updated_st = ptmx.inode.stat().expect("stat updated ptmx");
    assert_eq!(updated_st.mode.perm, 0o660);
    assert_eq!(updated_st.uid, 42);
    assert_eq!(updated_st.gid, 43);

    drop(ptmx);
    drop(master0);
    vfs.umount2_syscall_with_context("/pts_cfg", 0, true, Some(root_ctx()))
        .expect("umount /pts_cfg");
    drop(_creds_guard);
    kernel_core::process::set_current_pid(prev_pid);
}

#[test]
fn devpts_sibling_ptmx_enodev_cached_ramfs_and_non_root_bind_rejection() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    lsm::init();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs.clone())
        .expect("mount /");
    vfs.create_trusted("/box", FileMode::directory(0o755))
        .expect("mkdir /box");
    vfs.create_trusted("/box/pts", FileMode::directory(0o755))
        .expect("mkdir /box/pts");
    vfs.create_trusted("/isolated", FileMode::directory(0o755))
        .expect("mkdir /isolated");
    vfs.create_trusted("/badbind", FileMode::directory(0o755))
        .expect("mkdir /badbind");
    vfs.create_trusted("/badbind/pts", FileMode::regular(0o644))
        .expect("create /badbind/pts file");
    vfs.create_trusted("/badsym", FileMode::directory(0o755))
        .expect("mkdir /badsym");

    // Create RamFS (5,2) ptmx nodes in `/box/ptmx`, `/isolated/ptmx`, `/badbind/ptmx`, `/badsym/ptmx`.
    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let ptmx_rdev: u64 = (((pty::PTMX_MAJOR & 0xFFF) << 8)
        | (pty::PTMX_MINOR & 0xFF)
        | ((pty::PTMX_MINOR & 0xFFF00) << 12)) as u64;
    for dir in ["/box", "/isolated", "/badbind", "/badsym"] {
        let parent = vfs
            .lookup_using(dir, ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .expect("lookup dir");
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .mknod_device(
                &parent.inode,
                "ptmx",
                FileMode::char_device(0o666),
                ptmx_rdev,
                &mut_ctx,
            )
            .expect("mknod ptmx");
        drop(topo);
    }

    let _caller = PeerCaller::new(&vfs, 1000);

    // 1. Missing sibling `pts` returns FsError::NotFound (ENOENT), matching Linux `path_pts()`.
    let err = vfs
        .open_trusted(
            "/isolated/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect_err("missing sibling pts must fail");
    assert_eq!(err, FsError::NotFound);
    assert_eq!(SyscallError::from(err), SyscallError::ENOENT);

    // 2. Mount devpts at `/box/pts` and verify cached open (`RESOLVE_CACHED`) succeeds.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/box/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=99"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /box/pts");

    // Warm dcache/icache for `/box/ptmx`, then open with `RESOLVE_CACHED`:
    // non-`O_PATH` external `ptmx` opens require sibling `pts` lookup so
    // `RESOLVE_CACHED` must return `EAGAIN` (never `ENODEV` or an uncached walk),
    // and retrying without `RESOLVE_CACHED` must bind the sibling `devpts`.
    let _warm_stat = vfs
        .stat_using("/box/ptmx", true, root_ctx())
        .expect("warm stat /box/ptmx");
    let _warm_opath = vfs
        .open_trusted("/box/ptmx", OpenFlags::new(OpenFlags::O_PATH), 0)
        .expect("warm open O_PATH /box/ptmx");
    drop(_warm_opath);
    let cached_err = vfs
        .open_at_authorized_with_stat(
            None,
            "/box/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
            ResolveFlags::from_bits(ResolveFlags::RESOLVE_CACHED),
            PreparedFileHandle::try_new,
            root_ctx(),
            true,
            |_, _, _| Ok(()),
        )
        .err();
    assert_eq!(
        cached_err,
        Some(FsError::Again),
        "RESOLVE_CACHED open of external RamFS ptmx must return EAGAIN rather than performing an uncached walk"
    );
    let (cached_master, _) = vfs
        .open_at_authorized_with_stat(
            None,
            "/box/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            root_ctx(),
            true,
            |_, _, _| Ok(()),
        )
        .expect(
            "retry open of external RamFS ptmx without RESOLVE_CACHED must find sibling devpts",
        );
    let slave0_st = vfs
        .lookup_using(
            "/box/pts/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /box/pts/0")
        .inode
        .stat()
        .expect("stat /box/pts/0");
    assert_eq!(slave0_st.gid, 99);
    // 2b. External master must NOT pin the sibling devpts mount against ordinary umount,
    // and overmounting `/box/pts` with a different devpts instance must cause TIOCGPTPEER
    // on the old external master to fail with ENODEV (Linux `devpts_mntget()` revalidation).
    let cached_ep = cached_master.pty_endpoint().expect("cached ep");
    let cached_pair = pty::get_pty_by_generation(cached_ep.generation).expect("cached pair");
    let cached_inst = cached_pair.devpts_instance();
    cached_pair.set_locked(false);
    // Overmount `/box/pts` with a second devpts instance -> TIOCGPTPEER on old external master returns ENODEV.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/box/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=77"),
        true,
        Some(root_ctx()),
    )
    .expect("overmount /box/pts");
    assert_eq!(
        open_slave_peer(
            cached_inst,
            cached_ep.index,
            cached_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER on external master must fail with ENODEV after sibling pts is overmounted"
    );
    // Unmount the overmount -> sibling `/box/pts` is the original instance again -> TIOCGPTPEER succeeds!
    vfs.umount2_syscall_with_context("/box/pts", 0, true, Some(root_ctx()))
        .expect("umount overmounted /box/pts");
    let revalidated_peer = open_slave_peer(
        cached_inst,
        cached_ep.index,
        cached_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER succeeds when sibling pts matches original devpts instance");
    drop(revalidated_peer);
    // Ordinary umount of `/box/pts` succeeds even while external `cached_master` is still open!
    vfs.umount2_syscall_with_context("/box/pts", 0, true, Some(root_ctx()))
        .expect(
            "ordinary umount of sibling /box/pts must succeed while only external master is open",
        );
    assert_eq!(
        open_slave_peer(
            cached_inst,
            cached_ep.index,
            cached_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER on external master must fail with ENODEV after sibling pts is unmounted"
    );
    drop(cached_pair);
    drop(cached_master);

    // Remount `/box/pts` for subsequent bind-mount and symlink tests.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/box/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=99"),
        true,
        Some(root_ctx()),
    )
    .expect("remount /box/pts");

    // 3. File bind-mount of `/box/pts/ptmx` onto `/badbind/pts` must be rejected (not devpts root dir).
    const MS_BIND: u64 = 4096;
    vfs.mount_syscall_with_context(
        Some("/box/pts/ptmx"),
        "/badbind/pts",
        None,
        MS_BIND,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("file bind-mount devpts ptmx onto /badbind/pts");
    assert_eq!(
        vfs.open_trusted(
            "/badbind/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .err(),
        Some(FsError::NoSuchDevice)
    );

    // 4. Symlink `/badsym/pts -> /box/pts` must be rejected by FinalLink::Reject.
    let badsym = vfs
        .lookup_using(
            "/badsym",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /badsym");
    let ctx = root_ctx();
    let topo = crate::topology::write();
    let mut_ctx = topo.context(&ctx);
    root_ramfs
        .symlink(&badsym.inode, "pts", "/box/pts", &mut_ctx)
        .expect("symlink /badsym/pts -> /box/pts");
    drop(topo);
    drop(badsym);
    assert_eq!(
        vfs.open_trusted(
            "/badsym/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .err(),
        Some(FsError::NoSuchDevice)
    );

    vfs.umount2_syscall_with_context("/badbind/pts", 0, true, Some(root_ctx()))
        .expect("umount /badbind/pts");
    vfs.umount2_syscall_with_context("/box/pts", 0, true, Some(root_ctx()))
        .expect("umount /box/pts");
}

#[test]
fn devpts_remount_resets_omitted_options_and_lowered_max_allocates_free_slots() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
        .expect("mount /");
    vfs.create_trusted("/pts_remount", FileMode::directory(0o755))
        .expect("mkdir /pts_remount");

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let test_pid: kernel_core::ProcessId = 0x55AB_467E;
    let prev_pid = kernel_core::current_pid();
    kernel_core::process::set_current_pid(Some(test_pid));
    let _creds_guard =
        crate::context::ActiveOpCredsGuard::register_for_test(test_pid, Some(1000), Some(2000))
            .expect("register creds");

    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_remount",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,mode=0620,gid=7,max=4"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /pts_remount");

    // Allocate PTY 0 and PTY 1, then release PTY 0 so only index 1 survives.
    let master0 = vfs
        .open_trusted(
            "/pts_remount/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open master 0");
    assert_eq!(master0.pty_endpoint().expect("ep0").index, 0);
    let master1 = vfs
        .open_trusted(
            "/pts_remount/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open master 1");
    assert_eq!(master1.pty_endpoint().expect("ep1").index, 1);
    drop(master0);

    // Partial MS_REMOUNT: lower max=1 and omit mode/gid.
    // - Omitted options must reset to defaults (mode=0600, gid=caller 2000).
    // - Surviving index 1 must NOT block allocating free index 0 under max=1.
    const MS_REMOUNT: u64 = 32;
    vfs.mount_syscall_with_context(
        None,
        "/pts_remount",
        None,
        MS_REMOUNT,
        Some("ptmxmode=0666,max=1"),
        true,
        Some(root_ctx()),
    )
    .expect("partial remount /pts_remount");

    let master0_again = vfs
        .open_trusted(
            "/pts_remount/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("free slot 0 must allocate even while surviving slot 1 >= max=1");
    assert_eq!(master0_again.pty_endpoint().expect("ep0_again").index, 0);
    let slave0_st = vfs
        .lookup_using(
            "/pts_remount/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_remount/0")
        .inode
        .stat()
        .expect("stat /pts_remount/0");
    assert_eq!(slave0_st.uid, 1000);
    assert_eq!(slave0_st.gid, 2000, "omitted gid= must reset to caller gid");
    assert_eq!(
        slave0_st.mode.perm, 0o600,
        "omitted mode= must reset to default 0600"
    );

    // All indices in 0..1 are now occupied, so another open must fail with ENOSPC.
    assert_eq!(
        vfs.open_trusted(
            "/pts_remount/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .err(),
        Some(FsError::NoSpace)
    );

    drop(master0_again);
    drop(master1);

    // Space-only or ignored access-time remount data (e.g. "noatime") must fail with
    // EINVAL and MUST NOT reset existing options (ptmxmode, max).
    for bad_remount in [" ", "noatime", "nodiratime", "nosuid"] {
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/pts_remount",
                None,
                MS_REMOUNT,
                Some(bad_remount),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL),
            "invalid remount data `{bad_remount}` must return EINVAL without resetting options"
        );
    }
    assert_eq!(
        vfs.lookup_using(
            "/pts_remount/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_remount/ptmx after rejected remount")
        .inode
        .stat()
        .expect("stat")
        .mode
        .perm,
        0o666,
        "rejected remount must not reset ptmxmode"
    );

    // Empty-data MS_REMOUNT must reset ptmxmode back to default 0000 while preserving ownership.
    vfs.mount_syscall_with_context(
        None,
        "/pts_remount",
        None,
        MS_REMOUNT,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("empty-data remount /pts_remount");
    let ptmx_st = vfs
        .lookup_using(
            "/pts_remount/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_remount/ptmx")
        .inode
        .stat()
        .expect("stat /pts_remount/ptmx");
    assert_eq!(
        ptmx_st.mode.perm, 0o000,
        "empty-data MS_REMOUNT must reset ptmxmode to default 0000"
    );

    vfs.umount2_syscall_with_context("/pts_remount", 0, true, Some(root_ctx()))
        .expect("umount /pts_remount");
    drop(_creds_guard);
    kernel_core::process::set_current_pid(prev_pid);
}

#[test]
fn devpts_fsuid_ownership_child_userns_remount_and_foreign_bind_rejection() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
        .expect("mount /");
    for dir in ["/pts_fsuid", "/host_pts", "/bound_host_pts", "/child_tmpfs"] {
        vfs.create_trusted(dir, FileMode::directory(0o755))
            .expect("mkdir");
    }

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    // Mount a host-owned devpts before cloning into the child user namespace.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/host_pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0000"),
        true,
        Some(root_ctx()),
    )
    .expect("mount host /host_pts");

    let root_user_ns = kernel_core::user_namespace::root_user_namespace();
    let child_user_ns = kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
        .expect("child userns");
    child_user_ns
        .set_uid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 0,
                host_id: 100_000,
                count: 65536,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("uid_map");
    child_user_ns
        .set_gid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 0,
                host_id: 100_000,
                count: 65536,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("gid_map");

    let child_mnt_ns = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("child mnt ns");
    vfs.materialize_namespace(&child_mnt_ns)
        .expect("materialize child mnt ns");

    let child_ctx_fsuid = |fsuid: u32, fsgid: u32| {
        let mut ctx = vfs.trusted_context(&child_mnt_ns).expect("child ctx");
        ctx.set_user_namespace(Some(child_user_ns.clone()));
        ctx.uid = Some(fsuid);
        ctx.gid = Some(fsgid);
        ctx.fsuid = Some(fsuid);
        ctx.fsgid = Some(fsgid);
        ctx.real_uid = Some(fsuid);
        ctx.real_gid = Some(fsgid);
        ctx.has_cap_sys_admin = true;
        ctx.cap_effective = 1u64 << kernel_core::process::CAP_SYS_ADMIN;
        ctx
    };

    // 1. Mount devpts with non-zero mapped fsuid/fsgid (42:43 -> host 100_042:100_043):
    // Linux initializes root dir to userns 0:0 (host 100_000:100_000), while `<devpts>/ptmx`
    // inherits the mounter's fsuid/fsgid (host 100_042:100_043).
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_fsuid",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0000"),
        true,
        Some(child_ctx_fsuid(100_042, 100_043)),
    )
    .expect("mount /pts_fsuid in child userns");

    let root_st = vfs
        .lookup_using(
            "/pts_fsuid",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx_fsuid(100_042, 100_043),
        )
        .expect("lookup /pts_fsuid")
        .inode
        .stat()
        .expect("stat /pts_fsuid");
    assert_eq!(root_st.uid, 100_000);
    assert_eq!(root_st.gid, 100_000);
    let ptmx_st = vfs
        .lookup_using(
            "/pts_fsuid/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx_fsuid(100_042, 100_043),
        )
        .expect("lookup /pts_fsuid/ptmx")
        .inode
        .stat()
        .expect("stat /pts_fsuid/ptmx");
    assert_eq!(ptmx_st.uid, 100_042);
    assert_eq!(ptmx_st.gid, 100_043);

    // 2. Child userns may non-bind MS_REMOUNT its own unlocked devpts mount
    // (even with an ignored fstype such as `Some("none")`, and including toggling
    // self-imposed MS_RDONLY back to rw), preserving root/ptmx ownership and MS_NOSUID.
    const MS_RDONLY: u64 = 1;
    const MS_REMOUNT: u64 = 32;
    const MS_BIND: u64 = 4096;
    vfs.mount_syscall_with_context(
        None,
        "/pts_fsuid",
        Some("none"),
        MS_REMOUNT | MS_RDONLY,
        Some("ptmxmode=0666,mode=0620,gid=5"),
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("child userns must be able to remount its own devpts even with fstype='none'");
    let ro_root = vfs
        .lookup_using(
            "/pts_fsuid",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx_fsuid(100_000, 100_000),
        )
        .expect("lookup ro /pts_fsuid");
    assert!(ro_root.mount.is_readonly());
    assert!(ro_root.mount.is_nosuid());
    drop(ro_root);
    vfs.mount_syscall_with_context(
        None,
        "/pts_fsuid",
        None,
        MS_REMOUNT,
        Some("ptmxmode=0666,mode=0620,gid=5"),
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("child userns must be able to relax self-imposed MS_RDONLY on its own devpts");
    let remounted_root = vfs
        .lookup_using(
            "/pts_fsuid",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx_fsuid(100_000, 100_000),
        )
        .expect("lookup remounted /pts_fsuid");
    assert!(
        !remounted_root.mount.is_readonly(),
        "self-imposed MS_RDONLY must be cleared after rw remount"
    );
    assert!(
        remounted_root.mount.is_nosuid(),
        "MS_NOSUID must remain enforced after child userns devpts remount"
    );
    drop(remounted_root);
    let remounted_ptmx_st = vfs
        .lookup_using(
            "/pts_fsuid/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &child_ctx_fsuid(100_000, 100_000),
        )
        .expect("lookup remounted ptmx")
        .inode
        .stat()
        .expect("stat remounted ptmx");
    assert_eq!(remounted_ptmx_st.mode.perm, 0o666);
    assert_eq!(remounted_ptmx_st.uid, 100_042);
    assert_eq!(remounted_ptmx_st.gid, 100_043);

    // 3. Child userns must NOT non-bind MS_REMOUNT an inherited host devpts
    // (either directly or through a newly created unlocked bind mount of it).
    assert_eq!(
        vfs.mount_syscall_with_context(
            None,
            "/host_pts",
            None,
            MS_REMOUNT,
            Some("ptmxmode=0666"),
            true,
            Some(child_ctx_fsuid(100_000, 100_000)),
        ),
        Err(SyscallError::EPERM),
        "child userns must NOT remount inherited host devpts"
    );
    vfs.mount_syscall_with_context(
        Some("/host_pts"),
        "/bound_host_pts",
        None,
        MS_BIND,
        None,
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("bind-mount /host_pts onto /bound_host_pts");
    assert_eq!(
        vfs.mount_syscall_with_context(
            None,
            "/bound_host_pts",
            None,
            MS_REMOUNT,
            Some("ptmxmode=0666"),
            true,
            Some(child_ctx_fsuid(100_000, 100_000)),
        ),
        Err(SyscallError::EPERM),
        "child userns must NOT remount host devpts superblock via unlocked bind mount"
    );

    // 4. Child userns non-bind MS_REMOUNT on non-devpts (e.g. tmpfs) still returns EPERM.
    vfs.mount_syscall_with_context(
        Some("tmpfs"),
        "/child_tmpfs",
        Some("tmpfs"),
        0,
        None,
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("mount /child_tmpfs");
    assert_eq!(
        vfs.mount_syscall_with_context(
            None,
            "/child_tmpfs",
            None,
            MS_REMOUNT,
            Some("ro"),
            true,
            Some(child_ctx_fsuid(100_000, 100_000)),
        ),
        Err(SyscallError::EPERM),
        "child userns non-bind MS_REMOUNT on tmpfs must return EPERM"
    );

    vfs.umount2_syscall_with_context(
        "/child_tmpfs",
        0,
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("umount /child_tmpfs");
    vfs.umount2_syscall_with_context(
        "/bound_host_pts",
        0,
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("umount /bound_host_pts");
    vfs.umount2_syscall_with_context(
        "/pts_fsuid",
        0,
        true,
        Some(child_ctx_fsuid(100_000, 100_000)),
    )
    .expect("umount /pts_fsuid");
    vfs.umount2_syscall_with_context("/host_pts", 0, true, Some(root_ctx()))
        .expect("umount /host_pts");
}

#[test]
fn devpts_external_ptmx_open_by_handle_at_resolves_sibling_and_fails_closed() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs.clone())
        .expect("mount /");
    for dir in [
        "/dev",
        "/dev/pts",
        "/isolated",
        "/nondevpts",
        "/nondevpts/pts",
        "/box",
        "/box/pts",
    ] {
        vfs.create_trusted(dir, FileMode::directory(0o755))
            .expect("mkdir");
    }

    let root_ctx_with_dac_read_search = || {
        let mut ctx = context_at(&vfs, "/", "/", 0);
        const CAP_DAC_READ_SEARCH: u32 = 2;
        ctx.cap_effective |= 1u64 << CAP_DAC_READ_SEARCH;
        ctx
    };

    // Mount live devpts instances at `/dev/pts` and `/box/pts`.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/dev/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx_with_dac_read_search()),
    )
    .expect("mount /dev/pts");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/box/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=77"),
        true,
        Some(root_ctx_with_dac_read_search()),
    )
    .expect("mount /box/pts");

    // Create external RamFS 5:2 ptmx nodes in `/isolated`, `/nondevpts`, and `/box`.
    let ptmx_rdev: u64 = (((pty::PTMX_MAJOR & 0xFFF) << 8)
        | (pty::PTMX_MINOR & 0xFF)
        | ((pty::PTMX_MINOR & 0xFFF00) << 12)) as u64;
    for dir in ["/isolated", "/nondevpts", "/box"] {
        let parent = vfs
            .lookup_using(
                dir,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx_with_dac_read_search(),
            )
            .expect("lookup dir");
        let ctx = root_ctx_with_dac_read_search();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .mknod_device(
                &parent.inode,
                "ptmx",
                FileMode::char_device(0o666),
                ptmx_rdev,
                &mut_ctx,
            )
            .expect("mknod ptmx");
        drop(topo);
    }

    let _caller = PeerCaller::new(&vfs, 1000);

    const AT_FDCWD: i32 = -100;
    // 1. Missing sibling `pts` fails closed with ENOENT (never primary_devpts).
    let (ext_fs_id, ext_ino, ext_gen, _) = vfs
        .export_file_handle_using(
            AT_FDCWD,
            Some("/isolated/ptmx"),
            true,
            false,
            true,
            &root_ctx_with_dac_read_search(),
        )
        .expect("export handle for /isolated/ptmx");
    assert_eq!(
        vfs.open_exported_file_handle_using(
            None,
            ext_fs_id,
            ext_ino,
            ext_gen,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
            root_ctx_with_dac_read_search(),
        )
        .err(),
        Some(SyscallError::ENOENT),
        "open_by_handle_at on /isolated/ptmx without sibling pts must fail closed with ENOENT"
    );

    // 2. Non-devpts sibling `pts` directory fails closed with ENODEV.
    let (nd_fs_id, nd_ino, nd_gen, _) = vfs
        .export_file_handle_using(
            AT_FDCWD,
            Some("/nondevpts/ptmx"),
            true,
            false,
            true,
            &root_ctx_with_dac_read_search(),
        )
        .expect("export handle for /nondevpts/ptmx");
    assert_eq!(
        vfs.open_exported_file_handle_using(
            None,
            nd_fs_id,
            nd_ino,
            nd_gen,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
            root_ctx_with_dac_read_search(),
        )
        .err(),
        Some(SyscallError::ENODEV),
        "open_by_handle_at on /nondevpts/ptmx with non-devpts sibling pts must fail with ENODEV"
    );

    // 3. Valid sibling `/box/pts` devpts mount succeeds via open_by_handle_at and binds `/box/pts`.
    let (box_fs_id, box_ino, box_gen, _) = vfs
        .export_file_handle_using(
            AT_FDCWD,
            Some("/box/ptmx"),
            true,
            false,
            true,
            &root_ctx_with_dac_read_search(),
        )
        .expect("export handle for /box/ptmx");
    let box_master = vfs
        .open_exported_file_handle_using(
            None,
            box_fs_id,
            box_ino,
            box_gen,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
            root_ctx_with_dac_read_search(),
        )
        .expect("open_by_handle_at on /box/ptmx with valid sibling /box/pts must succeed");
    let box_ep = box_master.pty_endpoint().expect("box ep");
    let box_pair = pty::get_pty_by_generation(box_ep.generation).expect("box pair");
    let box_inst = box_pair.devpts_instance();
    let box_pts_root = vfs
        .lookup_using(
            "/box/pts",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx_with_dac_read_search(),
        )
        .expect("lookup /box/pts");
    assert_eq!(
        box_inst,
        box_pts_root.inode.fs_id(),
        "open_by_handle_at must allocate on sibling /box/pts, not /dev/pts"
    );
    box_pair.set_locked(false);
    let peer_ok = open_slave_peer(
        box_inst,
        box_ep.index,
        box_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER must succeed for handle-opened /box/ptmx");
    drop(peer_ok);

    // 4. Moving `/box/ptmx` to `/isolated/ptmx_moved` invalidates both TIOCGPTPEER and
    // subsequent open_by_handle_at (stale verified_parent -> ENODEV).
    let box_dir = vfs
        .lookup_using(
            "/box",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx_with_dac_read_search(),
        )
        .expect("lookup /box");
    let iso_dir = vfs
        .lookup_using(
            "/isolated",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx_with_dac_read_search(),
        )
        .expect("lookup /isolated");
    {
        let ctx = root_ctx_with_dac_read_search();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .rename(
                &box_dir.inode,
                "ptmx",
                &iso_dir.inode,
                "ptmx_moved",
                false,
                box_ino,
                None,
                &mut_ctx,
            )
            .expect("rename /box/ptmx -> /isolated/ptmx_moved");
    }
    assert_eq!(
        open_slave_peer(
            box_inst,
            box_ep.index,
            box_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER must reject stale /box/pts after handle-opened /box/ptmx is moved away"
    );
    assert_eq!(
        vfs.open_exported_file_handle_using(
            None,
            box_fs_id,
            box_ino,
            box_gen,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
            root_ctx_with_dac_read_search(),
        )
        .err(),
        Some(SyscallError::ENODEV),
        "open_by_handle_at must fail closed with ENODEV when exported parent no longer contains ptmx"
    );
    drop(box_pair);
    drop(box_master);
    drop(box_pts_root);
    drop(box_dir);
    drop(iso_dir);

    // 5. Virtual `devpts` does not export file handles (returns EOPNOTSUPP).
    assert_eq!(
        vfs.export_file_handle_using(
            AT_FDCWD,
            Some("/dev/pts/ptmx"),
            true,
            false,
            true,
            &root_ctx_with_dac_read_search(),
        )
        .err(),
        Some(SyscallError::EOPNOTSUPP),
        "devpts does not export file handles"
    );

    vfs.umount2_syscall_with_context("/box/pts", 0, true, Some(root_ctx_with_dac_read_search()))
        .expect("umount /box/pts");
    vfs.umount2_syscall_with_context("/dev/pts", 0, true, Some(root_ctx_with_dac_read_search()))
        .expect("umount /dev/pts");
}

#[test]
fn devpts_single_file_bind_rename_unmapped_root_and_master_close_cleanup() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs.clone())
        .expect("mount /");
    for dir in [
        "/pts_a",
        "/box_b",
        "/box_b/pts",
        "/dir_a",
        "/dir_a/pts",
        "/dir_b",
        "/dir_b/pts",
        "/unmapped_pts",
    ] {
        vfs.create_trusted(dir, FileMode::directory(0o755))
            .expect("mkdir");
    }
    vfs.create_trusted("/box_b/ptmx", FileMode::regular(0o644))
        .expect("create /box_b/ptmx mountpoint");

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let _caller = PeerCaller::new(&vfs, 1000);

    // 1. Single-file bind mount of instance A's `ptmx` onto `/box_b/ptmx` where `/box_b/pts`
    // is instance B: allocation MUST target instance A (gid=11, mode=0620), NOT B (gid=22),
    // and TIOCGPTPEER MUST fail with ENODEV because sibling `/box_b/pts` is instance B.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/pts_a",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=11,mode=0620"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /pts_a");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/box_b/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=22,mode=0600"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /box_b/pts");
    const MS_BIND: u64 = 4096;
    vfs.mount_syscall_with_context(
        Some("/pts_a/ptmx"),
        "/box_b/ptmx",
        None,
        MS_BIND,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("single-file bind mount /pts_a/ptmx -> /box_b/ptmx");

    let bind_master = vfs
        .open_trusted(
            "/box_b/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open single-file bind-mounted /box_b/ptmx");
    let bind_ep = bind_master.pty_endpoint().expect("bind ep");
    let bind_pair = pty::get_pty_by_generation(bind_ep.generation).expect("bind pair");
    let inst_a_id = vfs
        .lookup_using(
            "/pts_a",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_a")
        .mount
        .fs
        .fs_id();
    assert_eq!(
        bind_pair.devpts_instance(),
        inst_a_id,
        "single-file bind-mounted ptmx must allocate in instance A, not sibling instance B"
    );
    let slave_a0 = vfs
        .lookup_using(
            "/pts_a/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("slave 0 must appear in /pts_a");
    assert_eq!(slave_a0.inode.stat().expect("stat").gid, 11);
    assert_eq!(
        vfs.lookup_using(
            "/box_b/pts/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .err(),
        Some(FsError::NotFound),
        "slave 0 must NOT appear in sibling instance B"
    );
    bind_pair.set_locked(false);
    assert_eq!(
        open_slave_peer(
            inst_a_id,
            bind_ep.index,
            bind_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER on single-file bind mount must fail with ENODEV when sibling pts is instance B"
    );

    // 2. Slave directory entry vanishes immediately when last master closes while slave FD
    // remains open (`lookup` -> NotFound, `readdir` omits it, open slave `stat.nlink == 0`).
    let open_slave = vfs
        .open_trusted(
            "/pts_a/0",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /pts_a/0");
    assert_eq!(
        slave_a0
            .inode
            .stat()
            .expect("stat before master close")
            .nlink,
        1
    );
    drop(bind_pair);
    drop(bind_master);
    assert_eq!(
        vfs.lookup_using(
            "/pts_a/0",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .err(),
        Some(FsError::NotFound),
        "closing last master must immediately remove /pts_a/0 from lookup"
    );
    let pts_a_root = vfs
        .lookup_using(
            "/pts_a",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /pts_a");
    let (next_off, first) = pts_a_root
        .inode
        .readdir(0)
        .expect("readdir")
        .expect("ptmx entry");
    assert_eq!(first.name, "ptmx");
    assert!(
        pts_a_root
            .inode
            .readdir(next_off)
            .expect("readdir")
            .is_none(),
        "closing last master must immediately omit /pts_a/0 from readdir"
    );
    drop(pts_a_root);
    let closed_master_slave_st = slave_a0
        .inode
        .stat()
        .expect("stat open slave after master close");
    assert_eq!(
        closed_master_slave_st.nlink, 0,
        "surviving open slave inode must report nlink=0 after master close"
    );
    assert_eq!(closed_master_slave_st.gid, 11);
    drop(slave_a0);
    drop(open_slave);

    // 3. Moving an opened external RamFS `ptmx` from `/dir_a/ptmx` to `/dir_b/ptmx`
    // invalidates stale `/dir_a/pts` peer lookup (TIOCGPTPEER returns ENODEV).
    let ptmx_rdev: u64 = (((pty::PTMX_MAJOR & 0xFFF) << 8)
        | (pty::PTMX_MINOR & 0xFF)
        | ((pty::PTMX_MINOR & 0xFFF00) << 12)) as u64;
    let dir_a = vfs
        .lookup_using(
            "/dir_a",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /dir_a");
    let dir_b = vfs
        .lookup_using(
            "/dir_b",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /dir_b");
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .mknod_device(
                &dir_a.inode,
                "ptmx",
                FileMode::char_device(0o666),
                ptmx_rdev,
                &mut_ctx,
            )
            .expect("mknod /dir_a/ptmx");
    }
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/dir_a/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /dir_a/pts");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/dir_b/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /dir_b/pts");

    let ext_master = vfs
        .open_trusted(
            "/dir_a/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /dir_a/ptmx");
    let ext_ep = ext_master.pty_endpoint().expect("ext ep");
    let ext_pair = pty::get_pty_by_generation(ext_ep.generation).expect("ext pair");
    let ext_inst = ext_pair.devpts_instance();
    ext_pair.set_locked(false);
    let ext_ptmx_ino = vfs
        .lookup_using(
            "/dir_a/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /dir_a/ptmx")
        .inode
        .ino();
    // 3b. Same-directory rename (`/dir_a/ptmx` -> `/dir_a/ptmx_renamed`, nlink=1) MUST
    // still permit TIOCGPTPEER against `/dir_a/pts`, whereas moving it to `/dir_b/ptmx`
    // invalidates `/dir_a/pts` (ENODEV).
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .rename(
                &dir_a.inode,
                "ptmx",
                &dir_a.inode,
                "ptmx_renamed",
                false,
                ext_ptmx_ino,
                None,
                &mut_ctx,
            )
            .expect("same-dir rename /dir_a/ptmx -> /dir_a/ptmx_renamed");
    }
    let same_dir_peer = open_slave_peer(
        ext_inst,
        ext_ep.index,
        ext_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("same-directory rename with nlink=1 must still allow TIOCGPTPEER");
    drop(same_dir_peer);

    // Rename `/dir_a/ptmx_renamed` -> `/dir_b/ptmx` while `ext_master` is open.
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .rename(
                &dir_a.inode,
                "ptmx_renamed",
                &dir_b.inode,
                "ptmx",
                false,
                ext_ptmx_ino,
                None,
                &mut_ctx,
            )
            .expect("rename /dir_a/ptmx_renamed -> /dir_b/ptmx");
    }
    assert_eq!(
        open_slave_peer(
            ext_inst,
            ext_ep.index,
            ext_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER must reject stale /dir_a/pts after /dir_a/ptmx is renamed to /dir_b/ptmx"
    );
    drop(ext_pair);
    drop(ext_master);
    drop(dir_a);
    drop(dir_b);

    // 4. Child userns without UID/GID 0 mapped must store u32::MAX (INVALID_UID/GID)
    // for devpts root owner, NEVER host root 0.
    let root_user_ns = kernel_core::user_namespace::root_user_namespace();
    let unmapped_user_ns =
        kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
            .expect("unmapped child userns");
    unmapped_user_ns
        .set_uid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 1000,
                host_id: 200_000,
                count: 1,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("uid_map without 0");
    unmapped_user_ns
        .set_gid_map_from_parent(
            alloc::vec![kernel_core::user_namespace::UidGidMapping {
                ns_id: 1000,
                host_id: 200_000,
                count: 1,
            }],
            &root_user_ns,
            0,
            true,
            true,
        )
        .expect("gid_map without 0");
    let unmapped_mnt_ns = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        unmapped_user_ns.clone(),
    )
    .expect("unmapped mnt ns");
    vfs.materialize_namespace(&unmapped_mnt_ns)
        .expect("materialize unmapped mnt ns");
    let unmapped_ctx = || {
        let mut ctx = vfs.trusted_context(&unmapped_mnt_ns).expect("unmapped ctx");
        ctx.set_user_namespace(Some(unmapped_user_ns.clone()));
        ctx.uid = Some(200_000);
        ctx.gid = Some(200_000);
        ctx.fsuid = Some(200_000);
        ctx.fsgid = Some(200_000);
        ctx.real_uid = Some(200_000);
        ctx.real_gid = Some(200_000);
        ctx.has_cap_sys_admin = true;
        ctx.cap_effective = 1u64 << kernel_core::process::CAP_SYS_ADMIN;
        ctx
    };
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/unmapped_pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(unmapped_ctx()),
    )
    .expect("mount /unmapped_pts");
    let unmapped_root_st = vfs
        .lookup_using(
            "/unmapped_pts",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &unmapped_ctx(),
        )
        .expect("lookup /unmapped_pts")
        .inode
        .stat()
        .expect("stat /unmapped_pts");
    assert_eq!(
        unmapped_root_st.uid,
        u32::MAX,
        "unmapped userns root UID must be u32::MAX (INVALID_UID), never host root 0"
    );
    assert_eq!(
        unmapped_root_st.gid,
        u32::MAX,
        "unmapped userns root GID must be u32::MAX (INVALID_GID), never host root 0"
    );
    let unmapped_ptmx_st = vfs
        .lookup_using(
            "/unmapped_pts/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &unmapped_ctx(),
        )
        .expect("lookup /unmapped_pts/ptmx")
        .inode
        .stat()
        .expect("stat /unmapped_pts/ptmx");
    assert_eq!(unmapped_ptmx_st.uid, 200_000);
    assert_eq!(unmapped_ptmx_st.gid, 200_000);

    vfs.umount2_syscall_with_context("/unmapped_pts", 0, true, Some(unmapped_ctx()))
        .expect("umount /unmapped_pts");
    for target in [
        "/dir_b/pts",
        "/dir_a/pts",
        "/box_b/ptmx",
        "/box_b/pts",
        "/pts_a",
    ] {
        vfs.umount2_syscall_with_context(target, 0, true, Some(root_ctx()))
            .expect("umount");
    }
}

#[test]
fn devpts_dir_bind_ms_move_hardlink_rename_missing_sibling_and_opath_meta() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_ramfs = crate::RamFs::try_new().expect("ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs.clone())
        .expect("mount /");
    for dir in [
        "/sub_src",
        "/sub_src/pts",
        "/sub_bind",
        "/move_a",
        "/move_a/pts",
        "/move_b",
        "/move_b/pts",
        "/hl_a",
        "/hl_a/pts",
        "/hl_b",
        "/hl_b/pts",
        "/opath_pts",
    ] {
        vfs.create_trusted(dir, FileMode::directory(0o755))
            .expect("mkdir");
    }
    vfs.create_trusted("/move_a/ptmx", FileMode::regular(0o644))
        .expect("create /move_a/ptmx");
    vfs.create_trusted("/move_b/ptmx", FileMode::regular(0o644))
        .expect("create /move_b/ptmx");

    let root_ctx = || context_at(&vfs, "/", "/", 0);
    let _caller = PeerCaller::new(&vfs, 1000);

    let ptmx_rdev: u64 = (((pty::PTMX_MAJOR & 0xFFF) << 8)
        | (pty::PTMX_MINOR & 0xFF)
        | ((pty::PTMX_MINOR & 0xFFF00) << 12)) as u64;
    for dir in ["/sub_src", "/hl_a"] {
        let parent = vfs
            .lookup_using(dir, ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .expect("lookup dir");
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .mknod_device(
                &parent.inode,
                "ptmx",
                FileMode::char_device(0o666),
                ptmx_rdev,
                &mut_ctx,
            )
            .expect("mknod ptmx");
    }

    const MS_BIND: u64 = 4096;
    const MS_MOVE: u64 = 8192;
    const MS_REC: u64 = 16384;

    // 1. Directory bind mount of a RamFS subdirectory must NOT be misclassified as a
    // single-file bind mount: TIOCGPTPEER must succeed, and removing sibling `pts`
    // must return ENOENT (not ENODEV).
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/sub_src/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,gid=33"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /sub_src/pts");
    vfs.mount_syscall_with_context(
        Some("/sub_src"),
        "/sub_bind",
        None,
        MS_BIND | MS_REC,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("dir bind-mount /sub_src -> /sub_bind");

    let dir_bind_master = vfs
        .open_trusted(
            "/sub_bind/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /sub_bind/ptmx");
    let dir_bind_ep = dir_bind_master.pty_endpoint().expect("ep");
    let dir_bind_pair = pty::get_pty_by_generation(dir_bind_ep.generation).expect("pair");
    let dir_bind_inst = dir_bind_pair.devpts_instance();
    dir_bind_pair.set_locked(false);
    let dir_bind_peer = open_slave_peer(
        dir_bind_inst,
        dir_bind_ep.index,
        dir_bind_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER must succeed on directory bind mount");
    drop(dir_bind_peer);

    // Unmount and remove `/sub_bind/pts` -> missing sibling must return ENOENT.
    vfs.umount2_syscall_with_context("/sub_bind/pts", 0, true, Some(root_ctx()))
        .expect("umount /sub_bind/pts");
    vfs.umount2_syscall_with_context("/sub_src/pts", 0, true, Some(root_ctx()))
        .expect("umount /sub_src/pts");
    {
        let sub_src_dir = vfs
            .lookup_using(
                "/sub_src",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /sub_src");
        let sub_pts_ino = vfs
            .lookup_using(
                "/sub_src/pts",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /sub_src/pts")
            .inode
            .ino();
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .unlink(&sub_src_dir.inode, "pts", sub_pts_ino, Some(true), &mut_ctx)
            .expect("rmdir /sub_src/pts");
    }
    assert_eq!(
        open_slave_peer(
            dir_bind_inst,
            dir_bind_ep.index,
            dir_bind_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENOENT),
        "TIOCGPTPEER must propagate ENOENT when sibling pts directory is absent"
    );
    drop(dir_bind_pair);
    drop(dir_bind_master);

    // 2. MS_MOVE of a single-file bound ptmx between directories on the same parent mount
    // must invalidate stale `/move_a/pts` peer lookup (ENODEV).
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/move_a/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /move_a/pts");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/move_b/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /move_b/pts");
    vfs.mount_syscall_with_context(
        Some("/move_a/pts/ptmx"),
        "/move_a/ptmx",
        None,
        MS_BIND,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("bind /move_a/pts/ptmx -> /move_a/ptmx");
    let move_master = vfs
        .open_trusted(
            "/move_a/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /move_a/ptmx");
    let move_ep = move_master.pty_endpoint().expect("ep");
    let move_pair = pty::get_pty_by_generation(move_ep.generation).expect("pair");
    let move_inst = move_pair.devpts_instance();
    move_pair.set_locked(false);
    // Move the single-file bind mount from `/move_a/ptmx` to `/move_b/ptmx` (same parent mount!).
    vfs.mount_syscall_with_context(
        Some("/move_a/ptmx"),
        "/move_b/ptmx",
        None,
        MS_MOVE,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("MS_MOVE /move_a/ptmx -> /move_b/ptmx");
    assert_eq!(
        open_slave_peer(
            move_inst,
            move_ep.index,
            move_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "TIOCGPTPEER must reject stale /move_a/pts after MS_MOVE to /move_b/ptmx"
    );
    drop(move_pair);
    drop(move_master);

    // 3. Sibling hard link in `/hl_a/ptmx_link` must NOT defeat rename revalidation when
    // `/hl_a/ptmx` is renamed to `/hl_b/ptmx`.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/hl_a/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /hl_a/pts");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/hl_b/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /hl_b/pts");
    let hl_a = vfs
        .lookup_using(
            "/hl_a",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /hl_a");
    let hl_b = vfs
        .lookup_using(
            "/hl_b",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /hl_b");
    let hl_ptmx = vfs
        .lookup_using(
            "/hl_a/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /hl_a/ptmx");
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .link(&hl_a.inode, "ptmx_link", &hl_ptmx.inode, &mut_ctx)
            .expect("hardlink /hl_a/ptmx_link");
    }
    let hl_master = vfs
        .open_trusted(
            "/hl_a/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /hl_a/ptmx");
    let hl_ep = hl_master.pty_endpoint().expect("ep");
    let hl_pair = pty::get_pty_by_generation(hl_ep.generation).expect("pair");
    let hl_inst = hl_pair.devpts_instance();
    hl_pair.set_locked(false);
    // 3a. Same-directory rename of a hard-linked external ptmx (`/hl_a/ptmx` -> `/hl_a/ptmx_renamed`)
    // keeps the opened link in `/hl_a`, even after unlinking the sibling hard link `/hl_a/ptmx_link`.
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .rename(
                &hl_a.inode,
                "ptmx",
                &hl_a.inode,
                "ptmx_renamed",
                false,
                hl_ptmx.inode.ino(),
                None,
                &mut_ctx,
            )
            .expect("rename /hl_a/ptmx -> /hl_a/ptmx_renamed");
        root_ramfs
            .unlink(
                &hl_a.inode,
                "ptmx_link",
                hl_ptmx.inode.ino(),
                Some(false),
                &mut_ctx,
            )
            .expect("unlink sibling /hl_a/ptmx_link");
    }
    let hl_same_peer = open_slave_peer(
        hl_inst,
        hl_ep.index,
        hl_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("same-directory rename of hard-linked ptmx + unlinking other hard link must allow TIOCGPTPEER");
    drop(hl_same_peer);
    // 3b. Adding a hard link AFTER opening (`/hl_a/ptmx_after`) and then moving the opened
    // entry (`/hl_a/ptmx_renamed` -> `/hl_b/ptmx`) must STILL reject stale `/hl_a/pts` with ENODEV.
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .link(&hl_a.inode, "ptmx_after", &hl_ptmx.inode, &mut_ctx)
            .expect("hardlink /hl_a/ptmx_after after open");
        root_ramfs
            .rename(
                &hl_a.inode,
                "ptmx_renamed",
                &hl_b.inode,
                "ptmx",
                false,
                hl_ptmx.inode.ino(),
                None,
                &mut_ctx,
            )
            .expect("rename /hl_a/ptmx_renamed -> /hl_b/ptmx");
    }
    assert_eq!(
        open_slave_peer(
            hl_inst,
            hl_ep.index,
            hl_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "post-open hardlink /hl_a/ptmx_after must not defeat cross-directory rename revalidation"
    );
    // 3c. `pty::list_active_ptys` must only report DEFAULT_DEVPTS_INSTANCE PTYs,
    // excluding PTYs allocated on non-default `newinstance` devpts mounts.
    let mut active_default = [u32::MAX; 32];
    let default_count = pty::list_active_ptys(&mut active_default);
    assert!(
        !active_default[..default_count].contains(&hl_ep.index)
            || pty::lookup_active_pty(hl_ep.index).is_some(),
        "list_active_ptys must not leak non-default devpts instance PTYs"
    );
    assert_eq!(
        default_count, 0,
        "only non-default instance PTYs are open here; list_active_ptys must return 0"
    );
    drop(hl_pair);
    drop(hl_master);
    drop(hl_ptmx);
    drop(hl_a);
    drop(hl_b);

    // 4. O_PATH descriptor on a slave preserves original uid/gid/mode with nlink=0
    // even after master closes and the PTY registry slot is reclaimed.
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/opath_pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666,uid=777,gid=888,mode=0620"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /opath_pts");
    let opath_master = vfs
        .open_trusted(
            "/opath_pts/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /opath_pts/ptmx");
    let opath_slave = vfs
        .open_trusted("/opath_pts/0", OpenFlags::new(OpenFlags::O_PATH), 0)
        .expect("open O_PATH /opath_pts/0");
    let opath_fh = opath_slave
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let before_st = opath_fh.inode.stat().expect("stat before master close");
    assert_eq!(
        (
            before_st.uid,
            before_st.gid,
            before_st.mode.perm,
            before_st.nlink
        ),
        (777, 888, 0o620, 1)
    );
    // Mutate permissions & ownership via a separate pathname lookup before master closes.
    {
        let separate_slave = vfs
            .lookup_using(
                "/opath_pts/0",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("separate lookup /opath_pts/0");
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        separate_slave
            .inode
            .setattr(
                &SetAttr {
                    mode: Some(0o600),
                    uid: Some(779),
                    gid: Some(889),
                    atime: None,
                    mtime: None,
                    clear_setid: false,
                },
                &mut_ctx,
            )
            .expect("setattr via separate lookup");
    }
    drop(opath_master);
    let after_st = opath_fh
        .inode
        .stat()
        .expect("stat O_PATH after master close");
    assert_eq!(
        (
            after_st.uid,
            after_st.gid,
            after_st.mode.perm,
            after_st.nlink
        ),
        (779, 889, 0o600, 0),
        "O_PATH slave descriptor must reflect separate-path chmod/chown with nlink=0 after master close"
    );
    drop(opath_slave);

    // 5. Stacked single-file bind mounts of `<devpts>/ptmx` onto the same mountpoint
    // must still allow TIOCGPTPEER when sibling `pts` matches.
    vfs.create_trusted("/stack_box", FileMode::directory(0o755))
        .expect("mkdir /stack_box");
    vfs.create_trusted("/stack_box/pts", FileMode::directory(0o755))
        .expect("mkdir /stack_box/pts");
    vfs.create_trusted("/stack_box/ptmx", FileMode::regular(0o644))
        .expect("create /stack_box/ptmx");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/stack_box/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /stack_box/pts");
    vfs.mount_syscall_with_context(
        Some("/stack_box/pts/ptmx"),
        "/stack_box/ptmx",
        None,
        MS_BIND,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("first single-file bind mount onto /stack_box/ptmx");
    vfs.mount_syscall_with_context(
        Some("/stack_box/pts/ptmx"),
        "/stack_box/ptmx",
        None,
        MS_BIND,
        None,
        true,
        Some(root_ctx()),
    )
    .expect("second stacked single-file bind mount onto /stack_box/ptmx");
    let stacked_master = vfs
        .open_trusted(
            "/stack_box/ptmx",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open stacked single-file bind-mounted /stack_box/ptmx");
    let stacked_ep = stacked_master.pty_endpoint().expect("stacked ep");
    let stacked_pair = pty::get_pty_by_generation(stacked_ep.generation).expect("stacked pair");
    let stacked_inst = stacked_pair.devpts_instance();
    stacked_pair.set_locked(false);
    let stacked_peer = open_slave_peer(
        stacked_inst,
        stacked_ep.index,
        stacked_ep.generation,
        OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
    )
    .expect("TIOCGPTPEER must succeed on stacked single-file bind mounts");
    drop(stacked_peer);
    drop(stacked_pair);
    drop(stacked_master);

    // 6. Opening an external `ptmx` through a differently-named symlink must still
    // record the resolved leaf name so a sibling hard link cannot defeat rename revalidation.
    vfs.create_trusted("/sym_a", FileMode::directory(0o755))
        .expect("mkdir /sym_a");
    vfs.create_trusted("/sym_a/pts", FileMode::directory(0o755))
        .expect("mkdir /sym_a/pts");
    vfs.create_trusted("/sym_b", FileMode::directory(0o755))
        .expect("mkdir /sym_b");
    vfs.create_trusted("/sym_b/pts", FileMode::directory(0o755))
        .expect("mkdir /sym_b/pts");
    let sym_a = vfs
        .lookup_using(
            "/sym_a",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /sym_a");
    let sym_b = vfs
        .lookup_using(
            "/sym_b",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /sym_b");
    let root_dir = vfs
        .lookup_using("/", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
        .expect("lookup /");
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .mknod_device(
                &sym_a.inode,
                "ptmx",
                FileMode::char_device(0o666),
                ptmx_rdev,
                &mut_ctx,
            )
            .expect("mknod /sym_a/ptmx");
        root_ramfs
            .symlink(&root_dir.inode, "ptmx_alias", "/sym_a/ptmx", &mut_ctx)
            .expect("symlink /ptmx_alias -> /sym_a/ptmx");
    }
    let sym_ptmx = vfs
        .lookup_using(
            "/sym_a/ptmx",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &root_ctx(),
        )
        .expect("lookup /sym_a/ptmx");
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .link(&sym_a.inode, "ptmx_keep", &sym_ptmx.inode, &mut_ctx)
            .expect("hardlink /sym_a/ptmx_keep");
    }
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/sym_a/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /sym_a/pts");
    vfs.mount_syscall_with_context(
        Some("devpts"),
        "/sym_b/pts",
        Some("devpts"),
        0,
        Some("newinstance,ptmxmode=0666"),
        true,
        Some(root_ctx()),
    )
    .expect("mount /sym_b/pts");
    let sym_master = vfs
        .open_trusted(
            "/ptmx_alias",
            OpenFlags::new(OpenFlags::O_RDWR | OpenFlags::O_NOCTTY),
            0,
        )
        .expect("open /ptmx_alias symlink");
    let sym_ep = sym_master.pty_endpoint().expect("sym ep");
    let sym_pair = pty::get_pty_by_generation(sym_ep.generation).expect("sym pair");
    let sym_inst = sym_pair.devpts_instance();
    sym_pair.set_locked(false);
    {
        let ctx = root_ctx();
        let topo = crate::topology::write();
        let mut_ctx = topo.context(&ctx);
        root_ramfs
            .rename(
                &sym_a.inode,
                "ptmx",
                &sym_b.inode,
                "ptmx",
                false,
                sym_ptmx.inode.ino(),
                None,
                &mut_ctx,
            )
            .expect("rename /sym_a/ptmx -> /sym_b/ptmx");
    }
    assert_eq!(
        open_slave_peer(
            sym_inst,
            sym_ep.index,
            sym_ep.generation,
            OpenFlags::O_RDWR | OpenFlags::O_NOCTTY,
        )
        .err(),
        Some(SyscallError::ENODEV),
        "symlink-opened external ptmx must still reject stale /sym_a/pts after rename with surviving hard link"
    );
    drop(sym_pair);
    drop(sym_master);
    drop(sym_ptmx);
    drop(sym_a);
    drop(sym_b);
    drop(root_dir);

    for target in [
        "/sym_b/pts",
        "/sym_a/pts",
        "/stack_box/ptmx",
        "/stack_box/ptmx",
        "/stack_box/pts",
        "/opath_pts",
        "/hl_b/pts",
        "/hl_a/pts",
        "/move_b/ptmx",
        "/move_b/pts",
        "/move_a/pts",
        "/sub_bind",
    ] {
        vfs.umount2_syscall_with_context(target, 0, true, Some(root_ctx()))
            .expect("umount");
    }
}
