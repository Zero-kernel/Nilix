// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for all 11 remaining open findings from audit issue #464
//! (`[Audit]: vfs core (lookup, mounts, locks)`):
//! - `vfs-core-3`: indexed mount crossing, O(subtree) `MS_BIND | MS_REC`,
//!   `MAX_MOUNTS_PER_NS == 4096`, and O(M log F) filesystem dedup.
//! - `vfs-core-10`: `proc` `subset=pid` & option validation, plus unprivileged
//!   userns `proc`/`sysfs` namespace ownership and `mount_too_revealing`.
//! - `vfs-core-13`: disk-backed filesystem mutations (`create`, `unlink`,
//!   `link`, `rename`) execute without holding global `TOPOLOGY` write lock.
//! - `vfs-core-14`: open-FD `(parent, leaf)` breadcrumb replaces bounded BFS
//!   and tracks deep directories, renames, exchanges, and unlinks cleanly.
//! - `vfs-core-15`: fast-path xattr pins target inode across store mutation
//!   (preventing unlink + last-drop orphan leaks) and enforces per-UID budget.
//! - `vfs-core-16`: mount, bind-mount, and umount perform targeted cache
//!   invalidation instead of flushing unrelated filesystems.
//! - `vfs-core-17`: cross-parent directory rename / `RENAME_EXCHANGE` requires
//!   write permission on every reparented directory.
//! - `vfs-core-18`: two-pass `open` retries internal `FsError::Again` races a
//!   bounded number of times while still returning `Again` for `RESOLVE_CACHED`.
//! - `vfs-core-19`: execute-only `0711` binaries execute across all three exec
//!   entry points and set `ExecSetid::non_readable == true`.
//! - `vfs-core-20`: chrooted unprivileged callers cannot enumerate or inspect
//!   unreachable mounts via `listmount` / `statmount`.
//! - `crypto-compliance-4`: path hashing is skipped when the active LSM policy
//!   has `has_path_hash_hooks() == false` and runs when `true`.

use super::tests::context_at;
use super::*;
use crate::path::FinalLink;
use crate::traits::{FileSystem, Inode, VfsCacheMode};
use crate::types::{FileMode, FsError, OpenFlags, ResolveFlags};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use kernel_core::pid_namespace::PidNamespaceArc;
use kernel_core::process::{
    insert_process_for_test, remove_process_for_test, set_current_pid, Process, ProcessArc,
    ProcessNameSnapshot,
};
use kernel_core::syscall::SyscallError;

fn lookup(vfs: &Vfs, path: &str, ctx: &OperationContext) -> Result<ResolvedPath, FsError> {
    vfs.lookup_using(path, ResolveFlags::empty(), FinalLink::Follow, ctx)
}

struct CurrentProcessGuard {
    pid: kernel_core::ProcessId,
    proc_arc: ProcessArc,
    prev: Option<kernel_core::ProcessId>,
}

impl CurrentProcessGuard {
    fn install(vfs: &Vfs, pid: kernel_core::ProcessId, uid: u32, gid: u32) -> Self {
        let proc_arc =
            Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("audit464", ""), 120)
                .expect("pcb");
        {
            let mut p = proc_arc.lock();
            p.fs.replace(vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap().fs);
            p.mount_ns = ROOT_MNT_NAMESPACE.clone();
            p.shared_credentials().hosted_mutate_credentials(|w| {
                w.euid = uid;
                w.uid = uid;
                w.suid = uid;
                w.fsuid = uid;
                w.egid = gid;
                w.gid = gid;
                w.sgid = gid;
                w.fsgid = gid;
                if uid != 0 {
                    w.cap_effective = 0;
                    w.cap_permitted = 0;
                }
            });
        }
        insert_process_for_test(pid, Arc::clone(&proc_arc));
        let prev = kernel_core::current_pid();
        set_current_pid(Some(pid));
        Self {
            pid,
            proc_arc,
            prev,
        }
    }
}

impl Drop for CurrentProcessGuard {
    fn drop(&mut self) {
        set_current_pid(self.prev);
        remove_process_for_test(self.pid, &self.proc_arc);
    }
}

// ============================================================================
// vfs-core-3: Indexed mount lookup, O(subtree) rbind, MAX_MOUNTS_PER_NS, dedup
// ============================================================================

#[test]
fn vfs_core_3_indexed_mount_crossing_rbind_limit_and_sync_dedup() {
    extern crate std;
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    assert_eq!(
        crate::mount_namespace::MAX_MOUNTS_PER_NS,
        4096,
        "MAX_MOUNTS_PER_NS must match documented 4096 ceiling"
    );

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");

    // Populate 128 independent child mounts under `/`.
    const MOUNT_COUNT: usize = 128;
    for i in 0..MOUNT_COUNT {
        let dir = alloc::format!("/m{i}");
        vfs.create_trusted(&dir, FileMode::directory(0o755))
            .expect("mkdir mountpoint");
        let sub = crate::RamFs::try_new().expect("sub ramfs");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, &dir, sub)
            .expect("mount sub");
        let file = alloc::format!("/m{i}/f");
        vfs.create_trusted(&file, FileMode::regular(0o644))
            .expect("create file");
    }

    let root_ctx = context_at(&vfs, "/", "/", 0);

    // Indexed mount crossing must stay O(1)/O(log N) instead of O(MOUNT_COUNT).
    path::TEST_MOUNT_CROSS_ITER_STEPS.store(0, Ordering::SeqCst);
    for idx in [0usize, 63, 127] {
        let p = alloc::format!("/m{idx}/f");
        let resolved = lookup(&vfs, &p, &root_ctx).expect("lookup mounted file");
        assert!(resolved.inode.is_file());
    }
    let cross_steps = path::TEST_MOUNT_CROSS_ITER_STEPS.load(Ordering::SeqCst);
    assert!(
        cross_steps <= 16,
        "indexed mount crossing scanned {cross_steps} entries across {MOUNT_COUNT} mounts (expected O(1) <= 16)"
    );

    // Build a small 3-mount subtree `/src` -> `/src/a` -> `/src/a/b` and
    // verify `MS_BIND | MS_REC` traverses O(subtree), NOT O(MOUNT_COUNT).
    vfs.create_trusted("/src", FileMode::directory(0o755))
        .expect("mkdir /src");
    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/src",
        crate::RamFs::try_new().expect("src fs"),
    )
    .expect("mount /src");
    vfs.create_trusted("/src/a", FileMode::directory(0o755))
        .expect("mkdir /src/a");
    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/src/a",
        crate::RamFs::try_new().expect("a fs"),
    )
    .expect("mount /src/a");
    vfs.create_trusted("/src/a/b", FileMode::directory(0o755))
        .expect("mkdir /src/a/b");
    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/src/a/b",
        crate::RamFs::try_new().expect("b fs"),
    )
    .expect("mount /src/a/b");
    vfs.create_trusted("/src/a/b/leaf", FileMode::regular(0o644))
        .expect("create leaf");
    vfs.create_trusted("/dst", FileMode::directory(0o755))
        .expect("mkdir /dst");

    const MS_BIND: u64 = 4096;
    const MS_REC: u64 = 16384;
    TEST_RBIND_SCAN_STEPS.store(0, Ordering::SeqCst);
    vfs.mount_syscall_with_context(
        Some("/src"),
        "/dst",
        None,
        MS_BIND | MS_REC,
        None,
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("rbind /src -> /dst");
    let rbind_steps = TEST_RBIND_SCAN_STEPS.load(Ordering::SeqCst);
    assert!(
        rbind_steps <= 16,
        "MS_BIND | MS_REC scanned {rbind_steps} child mounts across {MOUNT_COUNT}+ mounts (expected O(subtree) <= 16)"
    );
    assert!(
        lookup(&vfs, "/dst/a/b/leaf", &root_ctx).is_ok(),
        "recursively bound leaf must be reachable at /dst/a/b/leaf"
    );

    // Verify deduplicated filesystem enumeration returns each `fs_id` at most once
    // even with bind aliases sharing the same underlying `FileSystem`.
    let visible = vfs
        .visible_filesystems(&ROOT_MNT_NAMESPACE)
        .expect("visible filesystems");
    let mut ids = std::vec::Vec::with_capacity(visible.len());
    for fs in visible.as_slice() {
        ids.push(fs.fs_id());
    }
    ids.sort_unstable();
    let total = ids.len();
    ids.dedup();
    assert_eq!(
        total,
        ids.len(),
        "visible_filesystems must deduplicate bind-mounted filesystems"
    );
    // 1 root + MOUNT_COUNT + 3 unique subtree filesystems (not duplicated by /dst rbind).
    assert_eq!(total, 1 + MOUNT_COUNT + 3);
    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-10: proc subset=pid + option validation + unpriv userns isolation
// ============================================================================

#[test]
fn vfs_core_10_proc_subset_pid_options_and_unpriv_userns_mount_too_revealing() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    for dir in [
        "/proc",
        "/proc_pid",
        "/proc_bad",
        "/proc_new",
        "/sys",
        "/sys_new",
    ] {
        vfs.create_trusted(dir, FileMode::directory(0o755))
            .expect("mkdir");
    }

    // 1. Invalid proc mount options fail closed with EINVAL.
    for bad in [
        "subset=bogus",
        "hidepid=0",
        "hidepid=1",
        "hidepid=off",
        "gid=100",
    ] {
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("proc"),
                "/proc_bad",
                Some("proc"),
                0,
                Some(bad),
                true,
                Some(context_at(&vfs, "/", "/", 0)),
            ),
            Err(SyscallError::EINVAL),
            "invalid proc option `{bad}` must return EINVAL"
        );
    }

    // 2. `subset=pid` hides non-PID root entries (`/proc/meminfo`, `/proc/sys`, etc.)
    //    from both lookup and readdir while keeping `/proc/self` accessible.
    vfs.mount_syscall_with_context(
        Some("proc"),
        "/proc_pid",
        Some("proc"),
        0,
        Some("subset=pid,hidepid=2"),
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("mount proc subset=pid");

    let root_ctx = context_at(&vfs, "/", "/", 0);
    assert_eq!(
        lookup(&vfs, "/proc_pid/meminfo", &root_ctx).err(),
        Some(FsError::NotFound),
        "subset=pid must hide /proc/meminfo"
    );
    assert_eq!(
        lookup(&vfs, "/proc_pid/sys", &root_ctx).err(),
        Some(FsError::NotFound),
        "subset=pid must hide /proc/sys"
    );
    assert_eq!(
        lookup(&vfs, "/proc_pid/uptime", &root_ctx).err(),
        Some(FsError::NotFound),
        "subset=pid must hide /proc/uptime"
    );
    let proc_pid_root = lookup(&vfs, "/proc_pid", &root_ctx)
        .expect("lookup /proc_pid")
        .inode;
    let mut off = 0usize;
    let mut saw_non_pid_static = false;
    while let Some((next, entry)) = proc_pid_root.readdir(off).expect("readdir /proc_pid") {
        off = next;
        if matches!(
            entry.name.as_str(),
            "meminfo" | "sys" | "uptime" | "cpuinfo" | "version" | "stat"
        ) {
            saw_non_pid_static = true;
        }
    }
    assert!(
        !saw_non_pid_static,
        "readdir on subset=pid proc must omit non-PID static entries"
    );
    vfs.umount2_syscall_with_context("/proc_pid", 0, true, Some(context_at(&vfs, "/", "/", 0)))
        .expect("umount /proc_pid");

    // 3. Unprivileged userns proc/sysfs namespace ownership & mount_too_revealing.
    let root_user_ns = kernel_core::user_namespace::root_user_namespace();
    let child_user_ns = kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
        .expect("child user_ns");
    let map0 = kernel_core::user_namespace::UidGidMapping {
        ns_id: 0,
        host_id: 0,
        count: 1,
    };
    // lint-fallible: BOUNDED(hosted test fixture with 1 UID/GID map entry)
    child_user_ns
        .set_uid_map_from_parent(alloc::vec![map0], &root_user_ns, 0, true, true)
        .expect("uid map");
    // lint-fallible: BOUNDED(hosted test fixture with 1 UID/GID map entry)
    child_user_ns
        .set_gid_map_from_parent(alloc::vec![map0], &root_user_ns, 0, true, true)
        .expect("gid map");

    let child_pid_ns = kernel_core::pid_namespace::PidNamespace::new_child_in_user_ns(
        kernel_core::pid_namespace::ROOT_PID_NAMESPACE.clone(),
        &child_user_ns,
        0,
    )
    .expect("child pid_ns");
    let child_net_ns = kernel_core::net_namespace::NetNamespace::new_child_in_user_ns(
        kernel_core::net_namespace::root_net_namespace(),
        child_user_ns.clone(),
    )
    .expect("child net_ns");

    let make_userns_ctx =
        |vfs: &Vfs,
         mnt_ns: &Arc<MountNamespace>,
         net_ns: Arc<kernel_core::net_namespace::NetNamespace>| {
            let trusted = vfs.trusted_context(mnt_ns).expect("trusted context");
            let pid: kernel_core::ProcessId = 463;
            let proc_arc =
                Process::try_new_pcb(pid, 0, ProcessNameSnapshot::from_parts("u464", ""), 120)
                    .expect("pcb");
            {
                let mut p = proc_arc.lock();
                p.fs.replace(trusted.fs);
                p.user_ns = child_user_ns.clone();
                p.net_ns = net_ns;
                p.mount_ns = mnt_ns.clone();
                p.shared_credentials().hosted_mutate_credentials(|w| {
                    w.uid = 0;
                    w.euid = 0;
                    w.suid = 0;
                    w.fsuid = 0;
                    w.gid = 0;
                    w.egid = 0;
                    w.sgid = 0;
                    w.fsgid = 0;
                    w.cap_effective = kernel_core::process::CAP_VALID_MASK;
                    w.cap_permitted = kernel_core::process::CAP_VALID_MASK;
                });
            }
            OperationContext::from_process(pid, proc_arc, None).expect("from_process")
        };

    let mount_in_userns =
        |vfs: &Vfs,
         mnt_ns: &Arc<MountNamespace>,
         target: &str,
         fstype: &str,
         flags: u64,
         data: Option<&str>,
         pid_ns: PidNamespaceArc,
         net_ns: Arc<kernel_core::net_namespace::NetNamespace>| {
            vfs.mount_syscall_with_context_and_attrs(
                Some(fstype),
                target,
                Some(fstype),
                flags,
                data,
                true,
                Some(make_userns_ctx(vfs, mnt_ns, net_ns)),
                None,
                None,
                Some(pid_ns),
                None,
            )
        };

    // Case A: NO existing proc mount at all -> mount_too_revealing rejects proc even
    // when PID namespace is owned by child_user_ns.
    let mnt_ns_no_proc = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("clone mnt_ns_no_proc");
    vfs.materialize_namespace(&mnt_ns_no_proc)
        .expect("materialize mnt_ns_no_proc");
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_no_proc,
            "/proc_new",
            "proc",
            0,
            None,
            child_pid_ns.clone(),
            child_net_ns.clone(),
        ),
        Err(SyscallError::EPERM),
        "unpriv userns proc mount must fail EPERM when no visible proc mount exists"
    );

    // Mount unmasked root proc & sysfs in parent namespace.
    vfs.mount_syscall_with_context(
        Some("proc"),
        "/proc",
        Some("proc"),
        0,
        None,
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("mount parent /proc");
    vfs.mount_syscall_with_context(
        Some("sysfs"),
        "/sys",
        Some("sysfs"),
        0,
        None,
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("mount parent /sys");

    let mnt_ns_visible = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("clone mnt_ns_visible");
    vfs.materialize_namespace(&mnt_ns_visible)
        .expect("materialize mnt_ns_visible");

    // Case B: Caller's PID ns is owned by ROOT_USER_NAMESPACE -> EPERM!
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_visible,
            "/proc_new",
            "proc",
            0,
            None,
            kernel_core::pid_namespace::ROOT_PID_NAMESPACE.clone(),
            child_net_ns.clone(),
        ),
        Err(SyscallError::EPERM),
        "unpriv userns proc mount must require CAP_SYS_ADMIN over PID ns owner_user_ns"
    );
    // Case C: Caller's Net ns is owned by ROOT_USER_NAMESPACE -> EPERM for sysfs!
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_visible,
            "/sys_new",
            "sysfs",
            0,
            None,
            child_pid_ns.clone(),
            kernel_core::net_namespace::root_net_namespace(),
        ),
        Err(SyscallError::EPERM),
        "unpriv userns sysfs mount must require CAP_SYS_ADMIN over net ns owner_user_ns"
    );
    // Case D: Owned PID ns + unmasked proc mount -> SUCCEEDS!
    mount_in_userns(
        &vfs,
        &mnt_ns_visible,
        "/proc_new",
        "proc",
        0,
        None,
        child_pid_ns.clone(),
        child_net_ns.clone(),
    )
    .expect("unpriv userns proc mount with owned pid_ns and visible proc must succeed");
    // Case E: Owned Net ns + unmasked sysfs mount -> SUCCEEDS!
    mount_in_userns(
        &vfs,
        &mnt_ns_visible,
        "/sys_new",
        "sysfs",
        0,
        None,
        child_pid_ns.clone(),
        child_net_ns.clone(),
    )
    .expect("unpriv userns sysfs mount with owned net_ns and visible sysfs must succeed");

    // Case F: Parent masks `/proc/sys` (a non-empty directory) with a child mount
    // before cloning into `child_user_ns` (which marks the child mount `MNT_LOCKED`).
    // Mounting a fresh `proc` in `child_user_ns` would unmask `/proc/sys` -> EPERM!
    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/proc/sys",
        crate::RamFs::try_new().expect("mask ramfs"),
    )
    .expect("mask /proc/sys");
    let mnt_ns_masked = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("clone mnt_ns_masked");
    vfs.materialize_namespace(&mnt_ns_masked)
        .expect("materialize mnt_ns_masked");
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_masked,
            "/proc_new",
            "proc",
            0,
            None,
            child_pid_ns.clone(),
            child_net_ns.clone(),
        ),
        Err(SyscallError::EPERM),
        "mount_too_revealing must deny fresh proc mount when existing proc has locked mask over non-empty /proc/sys"
    );

    // Case G: Locked MS_RDONLY & subset=pid on existing proc must be preserved.
    vfs.umount2_syscall_with_context("/proc/sys", 0, true, Some(context_at(&vfs, "/", "/", 0)))
        .expect("umount /proc/sys");
    vfs.umount2_syscall_with_context("/proc", 0, true, Some(context_at(&vfs, "/", "/", 0)))
        .expect("umount /proc");
    const MS_RDONLY: u64 = 1;
    vfs.mount_syscall_with_context(
        Some("proc"),
        "/proc",
        Some("proc"),
        MS_RDONLY,
        Some("subset=pid"),
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("mount ro subset=pid proc");
    let mnt_ns_ro_sub = kernel_core::clone_mount_namespace_with_owner(
        ROOT_MNT_NAMESPACE.clone(),
        child_user_ns.clone(),
    )
    .expect("clone mnt_ns_ro_sub");
    vfs.materialize_namespace(&mnt_ns_ro_sub)
        .expect("materialize mnt_ns_ro_sub");
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_ro_sub,
            "/proc_new",
            "proc",
            0,
            Some("subset=pid"),
            child_pid_ns.clone(),
            child_net_ns.clone(),
        ),
        Err(SyscallError::EPERM),
        "must reject proc mount dropping locked MS_RDONLY flag"
    );
    assert_eq!(
        mount_in_userns(
            &vfs,
            &mnt_ns_ro_sub,
            "/proc_new",
            "proc",
            MS_RDONLY,
            None,
            child_pid_ns.clone(),
            child_net_ns.clone(),
        ),
        Err(SyscallError::EPERM),
        "must reject full proc mount when existing proc is subset=pid"
    );
    mount_in_userns(
        &vfs,
        &mnt_ns_ro_sub,
        "/proc_new",
        "proc",
        MS_RDONLY,
        Some("subset=pid"),
        child_pid_ns,
        child_net_ns,
    )
    .expect("preserving locked MS_RDONLY and subset=pid must succeed");

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-13: Disk-backed FS mutations do not hold global TOPOLOGY write lock
// ============================================================================

struct MockDiskFs {
    inner: Arc<crate::RamFs>,
    entered: AtomicBool,
    release: AtomicBool,
    observed_write_locked: AtomicBool,
    ops_count: AtomicUsize,
}

impl MockDiskFs {
    fn new() -> Arc<Self> {
        Arc::try_new(Self {
            inner: crate::RamFs::try_new().expect("ramfs"),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(true),
            observed_write_locked: AtomicBool::new(false),
            ops_count: AtomicUsize::new(0),
        })
        .expect("mock disk fs")
    }

    fn arm_pause(&self) {
        self.entered.store(false, Ordering::SeqCst);
        self.release.store(false, Ordering::SeqCst);
    }

    fn wait_in_backend(&self) {
        extern crate std;
        if topology::is_write_locked() {
            self.observed_write_locked.store(true, Ordering::SeqCst);
        }
        // Test-only counter, never an identity. lint-fetch-add: allow
        self.ops_count.fetch_add(1, Ordering::SeqCst);
        self.entered.store(true, Ordering::SeqCst);
        while !self.release.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
}

impl FileSystem for MockDiskFs {
    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }
    fn fs_type(&self) -> &'static str {
        "ext2"
    }
    fn is_disk_backed_fs(&self) -> bool {
        true
    }
    fn vfs_cache_mode(&self) -> VfsCacheMode {
        VfsCacheMode::StrongInode
    }
    fn root_inode(&self) -> Arc<dyn Inode> {
        self.inner.root_inode()
    }
    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.inner.lookup(parent, name)
    }
    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.wait_in_backend();
        self.inner.create(parent, name, mode, ctx)
    }
    fn supports_tmpfile(&self) -> bool {
        self.inner.supports_tmpfile()
    }
    fn create_tmpfile(
        &self,
        parent: &Arc<dyn Inode>,
        mode: FileMode,
        linkable: bool,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.wait_in_backend();
        self.inner.create_tmpfile(parent, mode, linkable, ctx)
    }
    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.wait_in_backend();
        self.inner.symlink(parent, name, target, ctx)
    }
    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.wait_in_backend();
        self.inner
            .unlink(parent, name, expected_ino, must_be_dir, ctx)
    }
    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.wait_in_backend();
        self.inner.link(parent, name, target, ctx)
    }
    fn rename(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        ctx: &topology::MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.wait_in_backend();
        self.inner.rename(
            old_parent,
            old_name,
            new_parent,
            new_name,
            noreplace,
            expected_src_ino,
            expected_dest_ino,
            ctx,
        )
    }
}

#[test]
fn vfs_core_13_disk_backed_mutations_run_without_holding_topology_write_lock() {
    extern crate std;
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = Arc::new(crate::manager::Vfs::new());
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/disk", FileMode::directory(0o755))
        .expect("mkdir /disk");
    vfs.create_trusted("/other", FileMode::directory(0o755))
        .expect("mkdir /other");
    vfs.create_trusted("/other/existing", FileMode::regular(0o644))
        .expect("create /other/existing");

    let disk = MockDiskFs::new();
    let disk_trait: Arc<dyn FileSystem> = disk.clone();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/disk", disk_trait)
        .expect("mount /disk");
    assert!(
        topology::has_active_disk_fs_mounts(),
        "mounting a disk-backed FS must increment ACTIVE_DISK_FS_MOUNTS"
    );

    let run_concurrent_check = |label: &str, op: std::boxed::Box<dyn FnOnce(&Vfs) + Send>| {
        disk.arm_pause();
        let vfs_bg = Arc::clone(&vfs);
        let handle = std::thread::spawn(move || op(&vfs_bg));
        while !disk.entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert!(
            !topology::is_write_locked(),
            "TOPOLOGY write lock must NOT be held during disk `{label}`"
        );
        // Perform BOTH a lookup and a mutation on an unrelated mount while the
        // disk mutation is blocked in its backend!
        let ctx = context_at(&vfs, "/", "/", 0);
        lookup(&vfs, "/other/existing", &ctx)
            .expect("concurrent lookup on unrelated mount must not stall");
        let probe = alloc::format!("/other/probe_{label}");
        vfs.create_trusted(&probe, FileMode::regular(0o644))
            .expect("concurrent mutation on unrelated mount must not stall");
        disk.release.store(true, Ordering::Release);
        handle.join().expect("worker thread finished cleanly");
    };

    // 1. create
    run_concurrent_check(
        "create",
        std::boxed::Box::new(|v| {
            v.create_trusted("/disk/a", FileMode::regular(0o644))
                .expect("disk create");
        }),
    );
    let ctx = context_at(&vfs, "/", "/", 0);
    assert!(lookup(&vfs, "/disk/a", &ctx).is_ok());

    // 2. open(O_CREAT)
    run_concurrent_check(
        "open_creat",
        std::boxed::Box::new(|v| {
            v.open_with_resolve_using(
                "/disk/b",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDWR),
                0o644,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                context_at(v, "/", "/", 0),
            )
            .expect("disk O_CREAT");
        }),
    );
    assert!(lookup(&vfs, "/disk/b", &ctx).is_ok());

    // 3. link_at
    {
        let _proc_guard = CurrentProcessGuard::install(&vfs, 464, 0, 0);
        run_concurrent_check(
            "link",
            std::boxed::Box::new(|v| {
                v.link_at(-100, "/disk/b", -100, "/disk/b_link", false, false)
                    .expect("disk link_at");
            }),
        );
    }
    assert!(lookup(&vfs, "/disk/b_link", &ctx).is_ok());

    // 4. rename
    run_concurrent_check(
        "rename",
        std::boxed::Box::new(|v| {
            v.rename_trusted("/disk/a", "/disk/a_renamed", false)
                .expect("disk rename");
        }),
    );
    assert_eq!(lookup(&vfs, "/disk/a", &ctx).err(), Some(FsError::NotFound));
    assert!(lookup(&vfs, "/disk/a_renamed", &ctx).is_ok());

    // 5. unlink
    run_concurrent_check(
        "unlink",
        std::boxed::Box::new(|v| {
            v.unlink_trusted("/disk/a_renamed", Some(false))
                .expect("disk unlink");
        }),
    );
    assert_eq!(
        lookup(&vfs, "/disk/a_renamed", &ctx).err(),
        Some(FsError::NotFound)
    );

    // 6. symlink
    run_concurrent_check(
        "symlink",
        std::boxed::Box::new(|v| {
            v.symlink_trusted("/disk/b_sym", "/disk/b")
                .expect("disk symlink");
        }),
    );
    {
        let sym_nofollow = vfs
            .lookup_using(
                "/disk/b_sym",
                ResolveFlags::empty(),
                FinalLink::Return,
                &ctx,
            )
            .expect("lookup /disk/b_sym without following");
        assert!(sym_nofollow.inode.is_symlink());
        let target_b = lookup(&vfs, "/disk/b", &ctx).expect("lookup /disk/b");
        let sym_followed = lookup(&vfs, "/disk/b_sym", &ctx).expect("follow /disk/b_sym");
        assert_eq!(sym_followed.inode.ino(), target_b.inode.ino());
    }

    // 7. open(O_TMPFILE)
    run_concurrent_check(
        "o_tmpfile",
        std::boxed::Box::new(|v| {
            let tmp_fd = v
                .open_with_resolve_using(
                    "/disk",
                    OpenFlags::new(OpenFlags::O_TMPFILE | OpenFlags::O_RDWR),
                    0o644,
                    ResolveFlags::empty(),
                    PreparedFileHandle::try_new,
                    context_at(v, "/", "/", 0),
                )
                .expect("disk O_TMPFILE");
            let handle = tmp_fd
                .as_any()
                .downcast_ref::<FileHandle>()
                .expect("O_TMPFILE FileHandle");
            assert_eq!(
                handle
                    .inode()
                    .write_at(0, b"tmpdata")
                    .expect("write O_TMPFILE"),
                7
            );
            let mut buf = [0u8; 7];
            assert_eq!(
                handle.inode().read_at(0, &mut buf).expect("read O_TMPFILE"),
                7
            );
            assert_eq!(&buf, b"tmpdata");
        }),
    );

    assert!(
        !disk.observed_write_locked.load(Ordering::SeqCst),
        "MockDiskFs observed TOPOLOGY write-locked during a disk mutation"
    );
    assert_eq!(disk.ops_count.load(Ordering::SeqCst), 7);

    vfs.umount2_syscall_with_context("/disk", 0, true, Some(context_at(&vfs, "/", "/", 0)))
        .expect("umount /disk");
    vfs.drain_pending_fs_shutdowns();
    assert!(
        !topology::has_active_disk_fs_mounts(),
        "unmounting disk FS must decrement ACTIVE_DISK_FS_MOUNTS back to zero"
    );
}

// ============================================================================
// vfs-core-14: Open-FD breadcrumb tracks deep dirs (>256), renames, unlinks
// ============================================================================

#[test]
fn vfs_core_14_open_fd_breadcrumb_tracks_deep_dirs_renames_and_deletes() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");

    // Create 300 sibling directories (strictly exceeding the old 256-dir BFS limit).
    for i in 0..300 {
        let d = alloc::format!("/d{i}");
        vfs.create_trusted(&d, FileMode::directory(0o755))
            .expect("mkdir");
    }
    vfs.create_trusted("/d299/target.txt", FileMode::regular(0o644))
        .expect("create target");
    vfs.create_trusted("/d1/other.txt", FileMode::regular(0o644))
        .expect("create other");

    let root_ctx = context_at(&vfs, "/", "/", 0);

    // Open via normal open path (not O_PATH, not Landlock).
    let fd = vfs
        .open_with_resolve_using(
            "/d299/target.txt",
            OpenFlags::new(OpenFlags::O_RDONLY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context_at(&vfs, "/", "/", 0),
        )
        .expect("open /d299/target.txt");
    let handle = fd
        .as_any()
        .downcast_ref::<FileHandle>()
        .expect("FileHandle");
    assert_eq!(
        vfs.render_fd_handle_path_with_context(&root_ctx, handle)
            .expect("render initial"),
        Some(String::from("/d299/target.txt")),
        "breadcrumb must resolve file in 300th directory without BFS"
    );

    // Live rename updates breadcrumb immediately.
    vfs.rename_trusted("/d299/target.txt", "/d0/moved.txt", false)
        .expect("rename");
    assert_eq!(
        vfs.render_fd_handle_path_with_context(&root_ctx, handle)
            .expect("render after rename"),
        Some(String::from("/d0/moved.txt")),
        "breadcrumb must track live rename"
    );

    // Live RENAME_EXCHANGE updates breadcrumb immediately.
    vfs.rename_at_exchange_using(
        -100,
        "/d0/moved.txt",
        -100,
        "/d1/other.txt",
        context_at(&vfs, "/", "/", 0),
    )
    .expect("rename_exchange");
    assert_eq!(
        vfs.render_fd_handle_path_with_context(&root_ctx, handle)
            .expect("render after exchange"),
        Some(String::from("/d1/other.txt")),
        "breadcrumb must track live RENAME_EXCHANGE"
    );

    // Unlink marks path as ` (deleted)`.
    vfs.unlink_trusted("/d1/other.txt", Some(false))
        .expect("unlink");
    assert_eq!(
        vfs.render_fd_handle_path_with_context(&root_ctx, handle)
            .expect("render after unlink"),
        Some(String::from("/d1/other.txt (deleted)")),
        "unlinked open FD must render with ` (deleted)` suffix"
    );

    // Closing the FD unregisters its breadcrumb cleanly.
    drop(fd);
    if let Some(shared) = vfs.shared_if_init() {
        assert!(
            shared.open_fd_locations.read().is_empty(),
            "dropping open FD must clean up open_fd_locations registry"
        );
    }
    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-15: Xattr fast-path pins inode against unlink+purge orphan leaks
// ============================================================================

#[test]
fn vfs_core_15_xattr_fast_path_pins_inode_and_prevents_unlink_orphan_leak() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    let fs_id = root_fs.fs_id();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");

    vfs.create_trusted("/xfile", FileMode::regular(0o644))
        .expect("create /xfile");
    let root_ctx = context_at(&vfs, "/", "/", 0);
    let ino = lookup(&vfs, "/xfile", &root_ctx).unwrap().inode.ino();

    let event_seq = kernel_core::process::syscall_slow_event_seq();
    let fast = vfs
        .resolve_xattr_abs_root_fast("/xfile", true, 0, 0, true, event_seq)
        .expect("fast resolve ok")
        .expect("fast resolve hit");
    assert_eq!(fast.fs_id, fs_id);
    assert_eq!(fast.ino, ino);
    assert!(
        fast._inode_pin.is_some(),
        "fast path-based xattr resolution must pin the resolved Arc<dyn Inode>"
    );

    // Concurrently unlink `/xfile` while `fast` still holds `_inode_pin`.
    // `RamFsInode::drop` MUST NOT fire until `fast` drops after `store_setxattr_for_uid`!
    vfs.unlink_trusted("/xfile", Some(false))
        .expect("unlink /xfile while pinned");
    crate::xattr::store_setxattr_for_uid(fs_id, ino, "user.k", b"val", 0, 0)
        .expect("setxattr while pinned");
    let mut buf = [0u8; 16];
    assert_eq!(
        crate::xattr::store_getxattr(fs_id, ino, "user.k", Some(&mut buf)),
        Ok(3)
    );

    // Now drop `fast` (releasing the final `Arc<RamFsInode>`) -> `RamFsInode::drop`
    // purges `xattr` store so ZERO orphaned xattr entries remain!
    drop(fast);
    assert_eq!(
        crate::xattr::store_getxattr(fs_id, ino, "user.k", Some(&mut buf)),
        Err(SyscallError::ENODATA),
        "dropping pinned FastXattrTarget after unlink must purge xattrs with zero orphan leak"
    );

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-16: Mount / bind-mount / umount keep unrelated FS caches warm
// ============================================================================

#[test]
fn vfs_core_16_mount_bind_umount_use_targeted_cache_invalidation() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/fs_a", FileMode::directory(0o755))
        .expect("mkdir /fs_a");
    vfs.create_trusted("/fs_b", FileMode::directory(0o755))
        .expect("mkdir /fs_b");

    let fs_a = crate::RamFs::try_new().expect("fs_a");
    let fs_a_id = fs_a.fs_id();
    let fs_a_root_ino = fs_a.root_inode().ino();
    let fs_b = crate::RamFs::try_new().expect("fs_b");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/fs_a", fs_a)
        .expect("mount /fs_a");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/fs_b", fs_b)
        .expect("mount /fs_b");

    vfs.create_trusted("/fs_a/hot", FileMode::regular(0o644))
        .expect("create /fs_a/hot");
    vfs.create_trusted("/fs_b/sub", FileMode::directory(0o755))
        .expect("mkdir /fs_b/sub");
    vfs.create_trusted("/fs_b/bind_dst", FileMode::directory(0o755))
        .expect("mkdir /fs_b/bind_dst");

    let root_ctx = context_at(&vfs, "/", "/", 0);
    let hot_ino = lookup(&vfs, "/fs_a/hot", &root_ctx)
        .expect("warm /fs_a/hot")
        .inode
        .ino();

    let assert_fs_a_cached = |stage: &str| {
        assert!(
            matches!(
                crate::cache::probe_dcache_rcu(fs_a_id, fs_a_root_ino, b"hot"),
                crate::cache::RcuDcacheResult::Positive(ino) if ino == hot_ino
            ),
            "unrelated filesystem A dcache entry evicted after {stage}"
        );
        assert!(
            crate::cache::probe_icache(fs_a_id, hot_ino).is_some(),
            "unrelated filesystem A icache entry evicted after {stage}"
        );
    };
    assert_fs_a_cached("initial warmup");

    // 1. Mount a brand-new filesystem on unrelated `/fs_b/sub`.
    let sub_fs = crate::RamFs::try_new().expect("sub_fs");
    let sub_fs_id = sub_fs.fs_id();
    let sub_root_ino = sub_fs.root_inode().ino();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/fs_b/sub", sub_fs)
        .expect("mount /fs_b/sub");
    vfs.create_trusted("/fs_b/sub/item", FileMode::regular(0o644))
        .expect("create /fs_b/sub/item");
    let sub_item_ino = lookup(&vfs, "/fs_b/sub/item", &root_ctx)
        .expect("warm sub item")
        .inode
        .ino();
    assert_fs_a_cached("mount on /fs_b/sub");

    // 2. Bind-mount `/fs_b/sub` -> `/fs_b/bind_dst`.
    const MS_BIND: u64 = 4096;
    vfs.mount_syscall_with_context(
        Some("/fs_b/sub"),
        "/fs_b/bind_dst",
        None,
        MS_BIND,
        None,
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("bind mount");
    assert_fs_a_cached("MS_BIND on /fs_b/bind_dst");

    // 3. Unmount bind alias `/fs_b/bind_dst` (sub_fs still mounted at /fs_b/sub).
    vfs.umount2_syscall_with_context(
        "/fs_b/bind_dst",
        0,
        true,
        Some(context_at(&vfs, "/", "/", 0)),
    )
    .expect("umount bind_dst");
    assert_fs_a_cached("umount /fs_b/bind_dst");

    // 4. Unmount `/fs_b/sub` -> sub_fs cache evicted, fs_a STILL warm!
    vfs.umount2_syscall_with_context("/fs_b/sub", 0, true, Some(context_at(&vfs, "/", "/", 0)))
        .expect("umount /fs_b/sub");
    assert_fs_a_cached("umount /fs_b/sub");
    assert!(
        matches!(
            crate::cache::probe_dcache_rcu(sub_fs_id, sub_root_ino, b"item"),
            crate::cache::RcuDcacheResult::Miss
        ),
        "unmounted sub_fs dcache must be evicted"
    );
    assert!(
        crate::cache::probe_icache(sub_fs_id, sub_item_ino).is_none(),
        "unmounted sub_fs icache must be evicted"
    );

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-17: Cross-parent directory rename / exchange requires write on dir
// ============================================================================

#[test]
fn vfs_core_17_cross_parent_dir_rename_requires_write_permission_on_dir() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");

    vfs.create_trusted("/p1", FileMode::directory(0o777))
        .expect("mkdir /p1");
    vfs.create_trusted("/p2", FileMode::directory(0o777))
        .expect("mkdir /p2");
    vfs.create_trusted("/p1/ro_dir", FileMode::directory(0o755))
        .expect("mkdir /p1/ro_dir");
    vfs.create_trusted("/p2/ro_dir2", FileMode::directory(0o755))
        .expect("mkdir /p2/ro_dir2");
    vfs.create_trusted("/p1/rw_dir", FileMode::directory(0o777))
        .expect("mkdir /p1/rw_dir");
    vfs.create_trusted("/p1/f1", FileMode::regular(0o644))
        .expect("create /p1/f1");
    vfs.create_trusted("/p2/f2", FileMode::regular(0o644))
        .expect("create /p2/f2");

    let user_ctx = || context_at(&vfs, "/", "/", 1000);

    // 1. Cross-parent `rename_using` on non-writable dir -> EACCES.
    assert_eq!(
        vfs.rename_using("/p1/ro_dir", "/p2/moved", false, user_ctx()),
        Err(FsError::PermDenied),
        "cross-parent rename of non-writable dir must return PermDenied"
    );

    // 2. Cross-parent `rename_at_replace_using` on non-writable dir -> EACCES.
    assert_eq!(
        vfs.rename_at_replace_using(
            -100,
            "/p1/ro_dir",
            -100,
            "/p2/moved",
            false,
            false,
            user_ctx(),
        ),
        Err(FsError::PermDenied),
        "cross-parent renameat2 replace of non-writable dir must return PermDenied"
    );

    // 3. Cross-parent `RENAME_EXCHANGE`: either moved directory lacking write -> EACCES.
    assert_eq!(
        vfs.rename_at_exchange_using(-100, "/p1/ro_dir", -100, "/p2/f2", user_ctx()),
        Err(FsError::PermDenied),
        "cross-parent RENAME_EXCHANGE with non-writable source dir must return PermDenied"
    );
    assert_eq!(
        vfs.rename_at_exchange_using(-100, "/p1/f1", -100, "/p2/ro_dir2", user_ctx()),
        Err(FsError::PermDenied),
        "cross-parent RENAME_EXCHANGE with non-writable dest dir must return PermDenied"
    );

    // 4. Same-parent rename of non-writable dir (.. does NOT change) -> Ok!
    vfs.rename_using("/p1/ro_dir", "/p1/ro_dir_same", false, user_ctx())
        .expect("same-parent rename of 0755 dir must succeed");

    // 5. Cross-parent rename of writable 0777 dir -> Ok!
    vfs.rename_using("/p1/rw_dir", "/p2/rw_dir_moved", false, user_ctx())
        .expect("cross-parent rename of writable dir must succeed");

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-18: Two-pass open retries internal Again, preserves RESOLVE_CACHED
// ============================================================================

#[test]
fn vfs_core_18_two_pass_open_retries_internal_again_and_honors_resolve_cached() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/dir", FileMode::directory(0o777))
        .expect("mkdir /dir");
    vfs.create_trusted("/dir/target", FileMode::regular(0o644))
        .expect("create /dir/target");

    // 1. Transient inode-replacement race between Pass 1 and Pass 2 must retry
    //    internally and succeed instead of leaking `FsError::Again`.
    let attempts = AtomicUsize::new(0);
    let fd = vfs
        .open_authorized(
            "/dir/target",
            OpenFlags::new(OpenFlags::O_RDONLY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context_at(&vfs, "/", "/", 1000),
            |_, _, _| {
                // Test-only counter, never an identity. lint-fetch-add: allow
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                if n < 3 {
                    let backup = alloc::format!("/dir/old_{n}");
                    vfs.rename_trusted("/dir/target", &backup, false)?;
                    let _ = vfs.create_trusted("/dir/target", FileMode::regular(0o644))?;
                }
                Ok(())
            },
        )
        .expect("transient replacement race must retry cleanly and succeed");
    assert!(
        attempts.load(Ordering::SeqCst) >= 4,
        "open_authorized must have retried through the 3 transient races"
    );
    drop(fd);

    // 2. `RESOLVE_CACHED` must NOT silently retry `FsError::Again` (warm dcache/icache
    //    first so Pass 1 succeeds and Pass 2 hits the replacement `Again` without retrying).
    let _ = lookup(&vfs, "/dir/target", &context_at(&vfs, "/", "/", 1000)).expect("warm target");
    let cached_attempts = AtomicUsize::new(0);
    let res = vfs.open_authorized(
        "/dir/target",
        OpenFlags::new(OpenFlags::O_RDONLY),
        0,
        ResolveFlags::from_bits(ResolveFlags::RESOLVE_CACHED),
        PreparedFileHandle::try_new,
        context_at(&vfs, "/", "/", 1000),
        |_, _, _| {
            // Test-only counter, never an identity. lint-fetch-add: allow
            cached_attempts.fetch_add(1, Ordering::SeqCst);
            vfs.rename_trusted("/dir/target", "/dir/old_cached", false)?;
            vfs.create_trusted("/dir/target", FileMode::regular(0o644))?;
            Ok(())
        },
    );
    assert_eq!(
        res.err(),
        Some(FsError::Again),
        "RESOLVE_CACHED must preserve FsError::Again without retrying"
    );
    assert!(
        cached_attempts.load(Ordering::SeqCst) <= 1,
        "RESOLVE_CACHED must not retry after FsError::Again"
    );

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-19: Execute-only 0711 binaries execute & set non_readable == true
// ============================================================================

#[test]
fn vfs_core_19_exec_only_0711_binary_allowed_and_marked_non_readable() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/bin", FileMode::directory(0o755))
        .expect("mkdir /bin");

    let secret = vfs
        .create_trusted("/bin/secret_0711", FileMode::regular(0o711))
        .expect("create 0711");
    secret.write_at(0, b"\x7fELF_SECRET").expect("write 0711");
    let public = vfs
        .create_trusted("/bin/public_0755", FileMode::regular(0o755))
        .expect("create 0755");
    public.write_at(0, b"\x7fELF_PUBLIC").expect("write 0755");
    let private = vfs
        .create_trusted("/bin/private_0700", FileMode::regular(0o700))
        .expect("create 0700");
    private.write_at(0, b"\x7fELF_PRIV").expect("write 0700");

    // 1. Direct O_RDONLY open by uid 1000 on 0711 MUST fail EACCES.
    assert_eq!(
        vfs.open_with_resolve_using(
            "/bin/secret_0711",
            OpenFlags::new(OpenFlags::O_RDONLY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context_at(&vfs, "/", "/", 1000),
        )
        .err(),
        Some(FsError::PermDenied),
        "non-owner must not open 0711 binary for reading"
    );

    // 2. `read_exec_using_sink` on 0711 succeeds and sets `non_readable == true`.
    let mut bytes = alloc::vec::Vec::new();
    let (setid_secret, _, _) = vfs
        .read_exec_using_sink("/bin/secret_0711", context_at(&vfs, "/", "/", 1000), |c| {
            bytes
                .try_reserve(c.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            bytes.extend_from_slice(c);
            Ok(())
        })
        .expect("uid 1000 must be able to exec 0711 binary");
    assert_eq!(bytes.as_slice(), b"\x7fELF_SECRET");
    assert!(
        setid_secret.non_readable,
        "0711 binary executed by non-owner must set ExecSetid::non_readable"
    );

    // 3. `read_file_for_exec_image` & `read_file_for_exec_at_image` (all 3 exec entry points).
    {
        let _proc_guard = CurrentProcessGuard::install(&vfs, 465, 1000, 1000);
        let res1 = vfs
            .read_file_for_exec_image("/bin/secret_0711", 4096)
            .expect("read_file_for_exec_image must allow 0711");
        assert!(
            res1.image.setid().non_readable,
            "read_file_for_exec_image must mark 0711 non_readable"
        );
        let res2 = vfs
            .read_file_for_exec_at_image(-100, "/bin/secret_0711", true, false, 4096)
            .expect("read_file_for_exec_at_image must allow 0711");
        assert!(
            res2.image.setid().non_readable,
            "read_file_for_exec_at_image must mark 0711 non_readable"
        );
        let res_pub = vfs
            .read_file_for_exec_image("/bin/public_0755", 4096)
            .expect("read_file_for_exec_image 0755");
        assert!(
            !res_pub.image.setid().non_readable,
            "readable 0755 binary must leave non_readable == false"
        );
        assert_eq!(
            vfs.read_file_for_exec_image("/bin/private_0700", 4096)
                .err(),
            Some(SyscallError::EACCES),
            "0700 binary without execute bit must return EACCES"
        );
    }

    // 4. `read_exec_using_sink` on 0755 succeeds with `non_readable == false`.
    let (setid_public, _, _) = vfs
        .read_exec_using_sink("/bin/public_0755", context_at(&vfs, "/", "/", 1000), |_| {
            Ok(())
        })
        .expect("uid 1000 exec 0755");
    assert!(
        !setid_public.non_readable,
        "readable 0755 binary must leave ExecSetid::non_readable == false"
    );

    // 5. `read_exec_using_sink` on 0700 -> EACCES.
    assert_eq!(
        vfs.read_exec_using_sink(
            "/bin/private_0700",
            context_at(&vfs, "/", "/", 1000),
            |_| { Ok(()) }
        )
        .err(),
        Some(SyscallError::EACCES),
        "0700 binary without execute bit for uid 1000 must return EACCES"
    );

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// vfs-core-20: Chroot hides unreachable mounts from listmount & statmount
// ============================================================================

#[test]
fn vfs_core_20_chroot_hides_unreachable_mounts_from_listmount_and_statmount() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/outside", FileMode::directory(0o755))
        .expect("mkdir /outside");
    vfs.create_trusted("/jail", FileMode::directory(0o755))
        .expect("mkdir /jail");
    vfs.create_trusted("/jail/sub", FileMode::directory(0o755))
        .expect("mkdir /jail/sub");

    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/outside",
        crate::RamFs::try_new().expect("outside fs"),
    )
    .expect("mount /outside");
    vfs.mount_in_namespace(
        &ROOT_MNT_NAMESPACE,
        "/jail/sub",
        crate::RamFs::try_new().expect("jail sub fs"),
    )
    .expect("mount /jail/sub");

    let root_ctx = context_at(&vfs, "/", "/", 0);
    let outside_id = lookup(&vfs, "/outside", &root_ctx).unwrap().mount.id;
    let jail_sub_id = lookup(&vfs, "/jail/sub", &root_ctx).unwrap().mount.id;

    // Unprivileged chrooted caller at `/jail`.
    let chroot_unpriv = context_at(&vfs, "/jail", "/jail", 1000);
    let mut ids = [0u64; 32];
    let n = vfs
        .listmount_ns_with_context(&chroot_unpriv, u64::MAX, 0, false, &mut ids)
        .expect("listmount LSMT_ROOT in chroot");
    let listed = &ids[..n];
    assert!(
        listed.contains(&jail_sub_id),
        "reachable mount /jail/sub must appear in chrooted listmount"
    );
    assert!(
        !listed.contains(&outside_id),
        "unreachable mount /outside must be hidden from chrooted listmount"
    );

    // Explicitly querying `/outside` by mount ID must fail ENOENT / NotFound.
    assert_eq!(
        vfs.listmount_ns_with_context(&chroot_unpriv, outside_id, 0, false, &mut ids),
        Err(FsError::NotFound),
        "listmount targeting mount outside chroot must return NotFound"
    );
    let mut stat_buf = [0u8; 1024];
    const STATMOUNT_MNT_BASIC: u64 = 0x0000_0002;
    assert_eq!(
        vfs.statmount_ns_with_context(
            &chroot_unpriv,
            outside_id,
            STATMOUNT_MNT_BASIC,
            &mut stat_buf
        ),
        Err(SyscallError::ENOENT),
        "statmount targeting mount outside chroot must return ENOENT"
    );
    vfs.statmount_ns_with_context(
        &chroot_unpriv,
        jail_sub_id,
        STATMOUNT_MNT_BASIC,
        &mut stat_buf,
    )
    .expect("statmount targeting reachable /jail/sub must succeed");

    // Privileged CAP_SYS_ADMIN caller over mount namespace still sees `/outside`.
    let mut chroot_priv = context_at(&vfs, "/jail", "/jail", 0);
    chroot_priv.has_cap_sys_admin = true;
    chroot_priv.cap_effective = kernel_core::process::CAP_VALID_MASK;
    let n_priv = vfs
        .listmount_ns_with_context(&chroot_priv, u64::MAX, 0, false, &mut ids)
        .expect("privileged listmount");
    assert!(
        ids[..n_priv].contains(&outside_id),
        "CAP_SYS_ADMIN over mount ns must still see /outside"
    );
    vfs.statmount_ns_with_context(&chroot_priv, outside_id, STATMOUNT_MNT_BASIC, &mut stat_buf)
        .expect("CAP_SYS_ADMIN statmount on /outside must succeed");

    vfs.drain_pending_fs_shutdowns();
}

// ============================================================================
// crypto-compliance-4: Skip SHA-256 path hashing unless LSM policy opts in
// ============================================================================

struct PathHashObserverPolicy;

static OBSERVER_LOOKUPS: AtomicUsize = AtomicUsize::new(0);
static OBSERVER_OPENS: AtomicUsize = AtomicUsize::new(0);

impl lsm::LsmPolicy for PathHashObserverPolicy {
    fn name(&self) -> &'static str {
        "test-path-hash-observer"
    }
    fn has_path_hash_hooks(&self) -> bool {
        true
    }
    fn file_lookup(
        &self,
        _ctx: &lsm::ProcessCtx,
        _parent_ino: u64,
        path_hash: u64,
    ) -> lsm::LsmResult {
        if path_hash != 0 {
            // Test-only counter, never an identity. lint-fetch-add: allow
            OBSERVER_LOOKUPS.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
    fn file_open(
        &self,
        _ctx: &lsm::ProcessCtx,
        _inode: u64,
        _flags: lsm::OpenFlags,
        file: &lsm::FileCtx,
    ) -> lsm::LsmResult {
        if file.path_hash != 0 {
            // Test-only counter, never an identity. lint-fetch-add: allow
            OBSERVER_OPENS.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
}

static PATH_HASH_OBSERVER: PathHashObserverPolicy = PathHashObserverPolicy;

#[test]
fn crypto_compliance_4_path_hashing_skipped_unless_lsm_policy_requests_it() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    struct RestorePolicy;
    impl Drop for RestorePolicy {
        fn drop(&mut self) {
            lsm::init();
        }
    }
    let _restore = RestorePolicy;

    let vfs = crate::manager::Vfs::new();
    let root_fs = crate::RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/a", FileMode::directory(0o755))
        .expect("mkdir /a");
    vfs.create_trusted("/a/b", FileMode::directory(0o755))
        .expect("mkdir /a/b");
    vfs.create_trusted("/a/b/c", FileMode::directory(0o755))
        .expect("mkdir /a/b/c");
    vfs.create_trusted("/a/b/c/file", FileMode::regular(0o644))
        .expect("create /a/b/c/file");

    // 1. Under SecureBaselinePolicy (`has_path_hash_hooks() == false`), resolving
    //    `/a/b/c/file`, opening it, and creating a sibling MUST perform ZERO
    //    SHA-256 `hash_path()` computations.
    lsm::set_policy(&lsm::policy::SECURE_BASELINE);
    assert!(!lsm::has_path_hash_hooks());
    let before = crate::manager::TEST_HASH_PATH_CALLS.load(Ordering::SeqCst);
    let ctx = context_at(&vfs, "/", "/", 0);
    let _ = lookup(&vfs, "/a/b/c/file", &ctx).expect("lookup under baseline");
    let fd = vfs
        .open_with_resolve_using(
            "/a/b/c/file",
            OpenFlags::new(OpenFlags::O_RDONLY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context_at(&vfs, "/", "/", 0),
        )
        .expect("open under baseline");
    drop(fd);
    let _ = vfs
        .create_using(
            "/a/b/c/created",
            FileMode::regular(0o644),
            context_at(&vfs, "/", "/", 0),
        )
        .expect("create under baseline");
    let after = crate::manager::TEST_HASH_PATH_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "SecureBaselinePolicy must not compute SHA-256 path hashes during lookup/open/create"
    );

    // 2. Under a policy with `has_path_hash_hooks() == true`, component lookup
    //    and file open compute and pass non-zero `hash_path()` digests.
    OBSERVER_LOOKUPS.store(0, Ordering::SeqCst);
    OBSERVER_OPENS.store(0, Ordering::SeqCst);
    lsm::set_policy(&PATH_HASH_OBSERVER);
    assert!(lsm::has_path_hash_hooks());
    let before_obs = crate::manager::TEST_HASH_PATH_CALLS.load(Ordering::SeqCst);
    let _ = lookup(&vfs, "/a/b/c/file", &ctx).expect("lookup under observer");
    let fd2 = vfs
        .open_with_resolve_using(
            "/a/b/c/file",
            OpenFlags::new(OpenFlags::O_RDONLY),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context_at(&vfs, "/", "/", 0),
        )
        .expect("open under observer");
    drop(fd2);
    let after_obs = crate::manager::TEST_HASH_PATH_CALLS.load(Ordering::SeqCst);
    assert!(
        after_obs - before_obs >= 4,
        "path-hash-observing policy must trigger hash_path() for each walked component"
    );
    assert!(
        OBSERVER_LOOKUPS.load(Ordering::SeqCst) >= 4,
        "file_lookup hook must receive non-zero path hashes when enabled"
    );
    assert!(
        OBSERVER_OPENS.load(Ordering::SeqCst) >= 1,
        "file_open hook must receive non-zero path hash when enabled"
    );

    drop(_restore);
    vfs.drain_pending_fs_shutdowns();
}
